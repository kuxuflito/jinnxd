use crate::{
    KernelError,
    scheduler::{Scheduler, SchedulerError, WaitKind},
    thread::ThreadId,
};
use jinnxd_memory::GuestMemory;

pub(crate) const LISTENERS: u32 = 0x4000_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArbitrationType {
    LessThan,
    DecrementAndLessThan,
    Equal,
    /// Waits while the aligned 64-bit word equals the whole value.
    Equal64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SignalType {
    Signal,
    IncrementIfEqual,
    ModifyIfEqual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserMutex {
    pub address: u64,
    pub handle: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddressWait {
    pub kind: ArbitrationType,
    /// Compared as a 32-bit value, except by [`ArbitrationType::Equal64`].
    pub value: i64,
}

fn read(memory: &dyn GuestMemory, address: u64) -> Result<u32, KernelError> {
    memory
        .atomic_read(address, 4)
        .map(|v| v as u32)
        .map_err(|_| KernelError::InvalidMemoryState)
}
fn read_wide(memory: &dyn GuestMemory, address: u64) -> Result<u64, KernelError> {
    memory
        .atomic_read(address, 8)
        .map(|v| v as u64)
        .map_err(|_| KernelError::InvalidMemoryState)
}
fn write(memory: &dyn GuestMemory, address: u64, value: u32) -> Result<(), KernelError> {
    memory
        .write(address, &value.to_le_bytes())
        .map_err(|_| KernelError::InvalidMemoryState)
}
fn update(
    memory: &dyn GuestMemory,
    address: u64,
    mut change: impl FnMut(u32) -> Result<u32, KernelError>,
) -> Result<u32, KernelError> {
    loop {
        let value = read(memory, address)?;
        let next = change(value)?;
        let previous = memory
            .compare_exchange(address, 4, u128::from(value), u128::from(next))
            .map_err(|_| KernelError::InvalidMemoryState)? as u32;
        if previous == value {
            return Ok(value);
        }
    }
}

impl Scheduler {
    pub(super) fn check_terminating(&self, id: ThreadId) -> Result<(), KernelError> {
        if self.thread(id)?.termination_requested {
            Err(KernelError::ThreadTerminating)
        } else {
            Ok(())
        }
    }

    pub(crate) fn detach_mutex_waiter(&mut self, id: ThreadId) -> Result<(), SchedulerError> {
        let owner = self.threads.get_mut(&id).and_then(|t| t.mutex_owner.take());
        if let Some(owner) = owner {
            if let Some(t) = self.threads.get_mut(&owner) {
                t.mutex_waiters.retain(|other| *other != id);
            }
            self.update_inheritance(owner, Some(id))?;
        }
        Ok(())
    }

    fn attach_mutex_waiter(
        &mut self,
        owner: ThreadId,
        id: ThreadId,
        current: Option<ThreadId>,
    ) -> Result<(), SchedulerError> {
        self.thread(owner)?;
        self.detach_mutex_waiter(id)?;
        self.thread_mut(id)?.mutex_owner = Some(owner);
        self.thread_mut(owner)?.mutex_waiters.push(id);
        self.sort_mutex_waiters(owner);
        self.update_inheritance(owner, current)
    }

    fn sort_mutex_waiters(&mut self, id: ThreadId) {
        let mut list = std::mem::take(&mut self.threads.get_mut(&id).unwrap().mutex_waiters);
        list.sort_by_key(|waiter| self.threads[waiter].dynamic_priority);
        self.threads.get_mut(&id).unwrap().mutex_waiters = list;
    }

    pub(crate) fn update_inheritance(
        &mut self,
        mut id: ThreadId,
        current: Option<ThreadId>,
    ) -> Result<(), SchedulerError> {
        loop {
            let t = &self.threads[&id];
            let priority = t.mutex_waiters.first().map_or(t.base_priority, |w| {
                self.threads[w].dynamic_priority.min(t.base_priority)
            });
            if t.dynamic_priority == priority {
                return Ok(());
            }
            let owner = t.mutex_owner;
            let old_priority = t.dynamic_priority;
            self.threads.get_mut(&id).unwrap().dynamic_priority = priority;
            if self.runnable(id) {
                self.remove_running_queues(id, old_priority)?;
                self.enqueue(id, current == Some(id))?;
                self.thread_reselection_requested = true;
            }
            let Some(owner) = owner else {
                return Ok(());
            };
            let waiters = &mut self.thread_mut(owner)?.mutex_waiters;
            waiters.retain(|waiter| *waiter != id);
            waiters.push(id);
            self.sort_mutex_waiters(owner);
            id = owner;
        }
    }

    pub fn arbitrate_lock(
        &mut self,
        id: ThreadId,
        owner: Option<ThreadId>,
        owner_handle: u32,
        mutex: UserMutex,
        memory: &dyn GuestMemory,
        now: &dyn Fn() -> u64,
    ) -> Result<bool, SchedulerError> {
        let UserMutex {
            address,
            handle: requester_handle,
        } = mutex;
        self.check_terminating(id)?;
        if read(memory, address)? != (owner_handle | LISTENERS) {
            return Ok(false);
        }
        let owner = owner.ok_or(KernelError::InvalidHandle)?;
        self.thread(owner)?;
        {
            let t = self.thread_mut(id)?;
            t.mutex_address = address;
            t.mutex_handle = requester_handle;
        }
        self.begin_wait(id, WaitKind::Mutex, Vec::new(), -1, now)?;
        self.attach_mutex_waiter(owner, id, Some(id))?;
        Ok(true)
    }

    fn relinquish_mutex(
        &mut self,
        id: ThreadId,
        address: u64,
    ) -> Result<(u32, Option<ThreadId>), SchedulerError> {
        let waiters: Vec<_> = self
            .thread(id)?
            .mutex_waiters
            .iter()
            .copied()
            .filter(|w| self.threads[w].mutex_address == address)
            .collect();
        let Some(new_owner) = waiters.first().copied() else {
            return Ok((0, None));
        };
        self.thread_mut(id)?
            .mutex_waiters
            .retain(|w| !waiters.contains(w));
        self.thread_mut(new_owner)?.mutex_owner = None;
        for waiter in waiters.iter().copied().skip(1) {
            self.thread_mut(waiter)?.mutex_owner = Some(new_owner);
            self.thread_mut(new_owner)?.mutex_waiters.push(waiter);
        }
        self.sort_mutex_waiters(new_owner);
        self.update_inheritance(id, Some(id))?;
        self.update_inheritance(new_owner, Some(id))?;
        let value =
            self.thread(new_owner)?.mutex_handle | if waiters.len() >= 2 { LISTENERS } else { 0 };
        self.complete_wait(new_owner, Ok(()), -1)?;
        Ok((value, Some(new_owner)))
    }

    pub fn arbitrate_unlock(
        &mut self,
        id: ThreadId,
        address: u64,
        memory: &dyn GuestMemory,
    ) -> Result<(), SchedulerError> {
        let (value, new_owner) = self.relinquish_mutex(id, address)?;
        let result = write(memory, address, value);
        if let (Err(error), Some(owner)) = (result, new_owner) {
            self.thread_mut(owner)?.completion = Some(crate::scheduler::WaitCompletion {
                result: Err(error),
                index: -1,
            });
        }
        result.map_err(SchedulerError::from)
    }

    fn ordered_insert(&self, list: &mut Vec<ThreadId>, id: ThreadId) {
        // A binary search inserts at the first equal-priority midpoint it finds, so
        // equal priorities do not always keep arrival order.
        let priority = self.threads[&id].dynamic_priority;
        let mut low = 0;
        let mut high = list.len();
        while low < high {
            let mid = low + (high - low - 1) / 2;
            match self.threads[&list[mid]].dynamic_priority.cmp(&priority) {
                std::cmp::Ordering::Less => low = mid + 1,
                std::cmp::Ordering::Greater => high = mid,
                std::cmp::Ordering::Equal => {
                    low = mid;
                    break;
                }
            }
        }
        list.insert(low, id);
    }

    pub fn wait_process_wide_key(
        &mut self,
        id: ThreadId,
        mutex: UserMutex,
        condition: u64,
        timeout: i64,
        memory: &dyn GuestMemory,
        now: &dyn Fn() -> u64,
    ) -> Result<bool, SchedulerError> {
        let UserMutex {
            address: mutex,
            handle,
        } = mutex;
        self.check_terminating(id)?;
        let (value, _) = self.relinquish_mutex(id, mutex)?;
        // A failed condition marker store is ignored; the mutex release continues.
        let _ = write(memory, condition, 1);
        write(memory, mutex, value)?;
        {
            let t = self.thread_mut(id)?;
            t.mutex_address = mutex;
            t.mutex_handle = handle;
        }
        if timeout == 0 {
            return Err(KernelError::TimedOut.into());
        }
        let key = (self.thread(id)?.process_id, condition);
        let mut list = self.conditions.remove(&key).unwrap_or_default();
        self.ordered_insert(&mut list, id);
        self.conditions.insert(key, list);
        self.begin_wait(id, WaitKind::Condition(condition), Vec::new(), timeout, now)?;
        Ok(true)
    }

    pub fn signal_process_wide_key(
        &mut self,
        process_id: u64,
        address: u64,
        count: i32,
        memory: &dyn GuestMemory,
        resolve: impl Fn(u32) -> Option<ThreadId>,
    ) -> Result<(), SchedulerError> {
        self.signal_process_wide_key_from(process_id, None, address, count, memory, resolve)
    }

    pub fn signal_process_wide_key_from(
        &mut self,
        process_id: u64,
        current: Option<ThreadId>,
        address: u64,
        count: i32,
        memory: &dyn GuestMemory,
        resolve: impl Fn(u32) -> Option<ThreadId>,
    ) -> Result<(), SchedulerError> {
        let key = (process_id, address);
        let mut list = self.conditions.remove(&key).unwrap_or_default();
        let amount = if count <= 0 {
            list.len()
        } else {
            (count as usize).min(list.len())
        };
        let chosen: Vec<_> = list.drain(..amount).collect();
        self.conditions.insert(key, list);
        if amount == 0 {
            let _ = write(memory, address, 0);
        }
        for id in chosen {
            let t = self.thread(id)?;
            let mutex = t.mutex_address;
            let handle = t.mutex_handle;
            let old = match update(memory, mutex, |v| {
                Ok(if v == 0 { handle } else { v | LISTENERS })
            }) {
                Ok(value) => value,
                Err(error) => {
                    // The failure becomes the requester's result, but the requester
                    // is not resumed.
                    self.thread_mut(id)?.completion = Some(crate::scheduler::WaitCompletion {
                        result: Err(error),
                        index: -1,
                    });
                    continue;
                }
            };
            if old == 0 {
                self.complete_wait(id, Ok(()), -1)?;
            } else if let Some(owner) = resolve(old & !LISTENERS) {
                self.attach_mutex_waiter(owner, id, current)?;
            } else {
                self.complete_wait(id, Err(KernelError::InvalidHandle), -1)?;
            }
        }
        Ok(())
    }

    pub fn wait_address(
        &mut self,
        id: ThreadId,
        address: u64,
        condition: AddressWait,
        timeout: i64,
        memory: &dyn GuestMemory,
        now: &dyn Fn() -> u64,
    ) -> Result<bool, SchedulerError> {
        let AddressWait { kind, value } = condition;
        self.check_terminating(id)?;
        let matches = match kind {
            ArbitrationType::LessThan => (read(memory, address)? as i32) < value as i32,
            ArbitrationType::DecrementAndLessThan => {
                (update(memory, address, |v| Ok(v.wrapping_sub(1)))? as i32) < value as i32
            }
            ArbitrationType::Equal => read(memory, address)? as i32 == value as i32,
            ArbitrationType::Equal64 => read_wide(memory, address)? as i64 == value,
        };
        if !matches {
            return Err(KernelError::InvalidState.into());
        }
        if timeout == 0 {
            return Err(KernelError::TimedOut.into());
        }
        let key = (self.thread(id)?.process_id, address);
        let mut list = self.addresses.remove(&key).unwrap_or_default();
        self.ordered_insert(&mut list, id);
        self.addresses.insert(key, list);
        self.thread_mut(id)?.mutex_address = address;
        self.begin_wait(id, WaitKind::Address(address), Vec::new(), timeout, now)?;
        Ok(true)
    }

    pub(crate) fn signal_address(
        &mut self,
        process_id: u64,
        address: u64,
        kind: SignalType,
        value: i32,
        count: i32,
        memory: &dyn GuestMemory,
    ) -> Result<(), SchedulerError> {
        let key = (process_id, address);
        let waiting = self.addresses.get(&key).map_or(0, Vec::len);
        if kind != SignalType::Signal {
            let addend = if kind == SignalType::IncrementIfEqual || waiting == 0 {
                1
            } else if count <= 0 {
                -2
            } else if waiting < count as usize {
                -1
            } else {
                0
            };
            update(memory, address, |current| {
                if current as i32 == value {
                    Ok(current.wrapping_add(addend as u32))
                } else {
                    Err(KernelError::InvalidState)
                }
            })?;
        }
        let mut list = self.addresses.remove(&key).unwrap_or_default();
        let amount = if count <= 0 {
            list.len()
        } else {
            (count as usize).min(list.len())
        };
        let chosen: Vec<_> = list.drain(..amount).collect();
        self.addresses.insert(key, list);
        for id in chosen {
            self.complete_wait(id, Ok(()), -1)?;
        }
        Ok(())
    }
}
