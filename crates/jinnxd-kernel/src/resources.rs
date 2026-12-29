use crate::{KernelError, ProcessError};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Resource {
    Memory,
    Thread,
    Event,
    TransferMemory,
    Session,
}
impl TryFrom<u32> for Resource {
    type Error = KernelError;
    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Memory),
            1 => Ok(Self::Thread),
            2 => Ok(Self::Event),
            3 => Ok(Self::TransferMemory),
            4 => Ok(Self::Session),
            _ => Err(KernelError::InvalidEnumValue),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceValues {
    pub limit: i64,
    pub current: i64,
    /// Exited objects release admission before their last retained handle closes.
    pub available_current: i64,
    pub peak: i64,
}

#[derive(Debug, Default)]
struct ResourceState {
    values: [ResourceValues; 5],
    waiting_count: usize,
}

pub struct ResourceLimit {
    values: Mutex<ResourceState>,
    waiting: Arc<crate::synchronization::ThreadConditionList>,
    wake: crate::SchedulerWake,
}
impl ResourceLimit {
    pub fn new(wake: &crate::SchedulerWake) -> Self {
        Self {
            values: Mutex::default(),
            waiting: Arc::default(),
            wake: wake.clone(),
        }
    }
    pub fn values(&self, resource: Resource) -> ResourceValues {
        self.values.lock().unwrap().values[resource as usize]
    }
    pub fn set_limit(&self, resource: Resource, limit: i64) -> Result<(), KernelError> {
        let mut values = self.values.lock().unwrap();
        let value = &mut values.values[resource as usize];
        if value.current > limit {
            return Err(KernelError::InvalidState);
        }
        value.limit = limit;
        value.peak = value.current;
        Ok(())
    }
    pub fn reserve(
        self: &Arc<Self>,
        resource: Resource,
        amount: i64,
    ) -> Result<ResourceReservation, ProcessError> {
        self.reserve_timeout(resource, amount, DEFAULT_TIMEOUT)
    }
    pub(crate) fn reserve_timeout(
        self: &Arc<Self>,
        resource: Resource,
        amount: i64,
        timeout: Duration,
    ) -> Result<ResourceReservation, ProcessError> {
        if amount < 0 {
            return Err(KernelError::InvalidSize.into());
        }
        let end_ms = u128::from(self.wake.elapsed_ns() / 1_000_000) + timeout.as_millis();
        let timeout_ns = timeout.as_nanos().min(i64::MAX as u128) as i64;
        let mut values = self.values.lock().unwrap();
        let index = resource as usize;
        if values.values[index].available_current >= values.values[index].limit {
            return Err(KernelError::ResourceLimitExceeded.into());
        }
        let mut current = values.values[index].current.wrapping_add(amount);
        while current > values.values[index].limit
            && values.values[index].available_current.wrapping_add(amount)
                <= values.values[index].limit
        {
            let caller = crate::runtime::current::current();
            values.waiting_count += 1;
            // The condition wait enters the scheduler, releases the resource
            // mutex, then links/pauses the caller before the outer leave.
            let result = self.wake.with_scheduler(|scheduler| {
                drop(values);
                // A caller without a current guest thread faults the wait.
                let caller = caller.as_ref().ok_or(ProcessError::NoCurrentThread)?;
                let result = scheduler.wait_condition(
                    caller.slot.identity.id,
                    self.waiting.clone(),
                    timeout_ns,
                    &|| self.wake.elapsed_ns(),
                );
                match result {
                    Ok(waited) => Ok(waited),
                    Err(crate::SchedulerError::Kernel(error)) => Err(error.into()),
                    Err(error) => {
                        // A typed native error must be selected before RAII leave
                        // can park the already-paused caller on its native stack.
                        Err(ProcessError::Termination(
                            caller.process.halt_scheduler_fault(error),
                        ))
                    }
                }
            });
            let result = result.and_then(|waited| {
                let caller = caller.as_ref().ok_or(ProcessError::NoCurrentThread)?;
                caller.process.poll_scheduler_fault();
                if let Some(halt) = caller.process.halt() {
                    return Err(ProcessError::Termination(halt));
                }
                if waited {
                    caller
                        .process
                        .scheduler
                        .lock()
                        .unwrap()
                        .take_completion(caller.slot.identity.id)?;
                }
                Ok(())
            });
            // The waiting count is restored for every result, because a typed error
            // leaves the limit in use by other callers. The scheduler is left before
            // locking.
            values = self.values.lock().unwrap();
            values.waiting_count -= 1;
            result?;
            current = values.values[index].current.wrapping_add(amount);
            // Elapsed milliseconds are checked strictly after each complete wait,
            // and a charge that fits by then is admitted after this break.
            if u128::from(self.wake.elapsed_ns() / 1_000_000) > end_ms {
                break;
            }
        }
        if current > values.values[index].limit {
            return Err(KernelError::ResourceLimitExceeded.into());
        }
        let value = &mut values.values[index];
        value.current = current;
        value.available_current = value.available_current.wrapping_add(amount);
        value.peak = value.peak.max(current);
        Ok(ResourceReservation {
            limit: self.clone(),
            resource,
            amounts: Mutex::new((amount, amount)),
            release_admission_on_drop: AtomicBool::new(true),
        })
    }
    fn release(&self, resource: Resource, current: i64, available: i64) {
        let mut values = self.values.lock().unwrap();
        let value = &mut values.values[resource as usize];
        value.current -= current;
        value.available_current -= available;
        if values.waiting_count != 0 {
            self.wake
                .with_scheduler(|scheduler| scheduler.notify_condition(&self.waiting));
        }
    }
    pub(crate) fn release_unreserved(&self, resource: Resource, amount: i64) {
        self.release(resource, amount, amount);
    }
    pub(crate) fn release_available_raw(&self, resource: Resource, amount: i64) {
        self.release(resource, 0, amount);
    }
}
impl std::fmt::Debug for ResourceLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResourceLimit")
            .field("values", &self.values)
            .finish_non_exhaustive()
    }
}

/// Kept by the retained object; ordinary owner rollback uses Drop.
#[derive(Debug)]
pub struct ResourceReservation {
    limit: Arc<ResourceLimit>,
    resource: Resource,
    amounts: Mutex<(i64, i64)>,
    release_admission_on_drop: AtomicBool,
}
impl ResourceReservation {
    /// For objects that never release their charge: keeps the ledger values
    /// without leaking the host reference used to make the reservation.
    pub fn detach(mut self) {
        *self.amounts.get_mut().unwrap() = (0, 0);
    }
    pub(crate) fn detach_charge(&self) {
        self.abandon();
    }
    /// Keeps remaining numerical charges after the native owner retires.
    pub fn abandon(&self) {
        *self.amounts.lock().unwrap() = (0, 0);
    }
    /// Destroying an initialized owned thread releases no admission unless Exit
    /// already released it. Failed handle creation retains that count.
    pub fn preserve_admission_on_drop(&self) {
        self.release_admission_on_drop
            .store(false, Ordering::Release);
    }
    pub fn amount(&self) -> i64 {
        self.amounts.lock().unwrap().0
    }
    pub fn release_available(&self) {
        let mut amounts = self.amounts.lock().unwrap();
        let available = std::mem::replace(&mut amounts.1, 0);
        drop(amounts);
        self.limit.release(self.resource, 0, available);
    }
    pub fn release_amount(&self, amount: i64) -> Result<(), KernelError> {
        let mut amounts = self.amounts.lock().unwrap();
        if amount < 0 || amount > amounts.0 {
            return Err(KernelError::InvalidSize);
        }
        let available = amount.min(amounts.1);
        amounts.0 -= amount;
        amounts.1 -= available;
        drop(amounts);
        self.limit.release(self.resource, amount, available);
        Ok(())
    }
    pub fn release(&self) {
        let mut amounts = self.amounts.lock().unwrap();
        let released = std::mem::take(&mut *amounts);
        drop(amounts);
        self.limit.release(self.resource, released.0, released.1);
    }
}
impl Drop for ResourceReservation {
    fn drop(&mut self) {
        let amounts = self.amounts.get_mut().unwrap();
        let available = if self.release_admission_on_drop.load(Ordering::Acquire) {
            amounts.1
        } else {
            0
        };
        self.limit.release(self.resource, amounts.0, available);
    }
}
