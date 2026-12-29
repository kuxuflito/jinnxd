use crate::{KernelError, OwnedObject, ProcessError};
use std::{
    any::Any,
    marker::PhantomData,
    ops::{Deref, DerefMut},
    rc::Rc,
    sync::{Arc, Condvar, LockResult, Mutex, MutexGuard, PoisonError},
};

pub const SELF_THREAD_HANDLE: u32 = 0xffff8000;
pub const SELF_PROCESS_HANDLE: u32 = 0xffff8001;

/// Safe backing retention does not acquire a kernel reference.
pub type RetainedObject = Arc<dyn Any + Send + Sync>;

struct Slot {
    generation: u16,
    reserved: bool,
    next_free: Option<usize>,
    object: Option<OwnedObject>,
}

/// Entries own counted references where kernel destruction is observable.
/// Lookups only retain backing; callers acquire wait or transfer owners explicitly.
pub struct HandleTable {
    slots: Vec<Slot>,
    free: Option<usize>,
    next_generation: u16,
    active_slots: i32,
}
impl HandleTable {
    pub fn new(capacity: u32) -> Result<Self, ProcessError> {
        if capacity > 1024 {
            return Err(KernelError::OutOfMemory.into());
        }
        let capacity = if capacity == 0 {
            1024
        } else {
            capacity as usize
        };
        let mut slots = Vec::new();
        slots.try_reserve_exact(capacity)?;
        slots.resize_with(capacity, || Slot {
            generation: 0,
            reserved: false,
            next_free: None,
            object: None,
        });
        for (index, slot) in slots.iter_mut().enumerate() {
            slot.next_free = (index + 1 < capacity).then_some(index + 1);
        }
        Ok(Self {
            slots,
            free: Some(0),
            next_generation: 1,
            active_slots: 0,
        })
    }
    pub fn reserve(&mut self) -> Result<u32, KernelError> {
        if self.active_slots >= self.slots.len() as i32 {
            return Err(KernelError::HandleTableFull);
        }
        let index = self.free.ok_or(KernelError::HandleTableFull)?;
        self.free = self.slots[index].next_free;
        self.active_slots = self.active_slots.wrapping_add(1);
        let generation = self.next_generation;
        self.next_generation = if generation == 0x7fff {
            1
        } else {
            generation + 1
        };
        let slot = &mut self.slots[index];
        slot.generation = generation;
        slot.reserved = true;
        Ok((u32::from(generation) << 15) | index as u32)
    }
    pub fn commit(&mut self, handle: u32, object: RetainedObject) -> Result<(), KernelError> {
        let slot = self.slot_mut(handle).ok_or(KernelError::InvalidHandle)?;
        if !slot.reserved || slot.object.is_some() {
            return Err(KernelError::InvalidHandle);
        }
        slot.reserved = false;
        slot.object = Some(retain_object(object));
        Ok(())
    }
    pub fn cancel(&mut self, handle: u32) -> Result<(), KernelError> {
        let slot = self.slot_mut(handle).ok_or(KernelError::InvalidHandle)?;
        if !slot.reserved {
            return Err(KernelError::InvalidHandle);
        }
        slot.reserved = false;
        self.active_slots = self.active_slots.wrapping_sub(1);
        self.link_free((handle & 0x7fff) as usize);
        Ok(())
    }
    pub fn insert(&mut self, object: RetainedObject) -> Result<u32, KernelError> {
        let handle = self.reserve()?;
        let slot = &mut self.slots[(handle & 0x7fff) as usize];
        slot.reserved = false;
        slot.object = Some(retain_object(object));
        Ok(handle)
    }
    pub fn get(&self, handle: u32) -> Option<RetainedObject> {
        Some(self.slot(handle)?.object.as_ref()?.backing())
    }
    pub fn get_typed<T: Any + Send + Sync>(&self, handle: u32) -> Option<Arc<T>> {
        self.get(handle)?.downcast().ok()
    }
    pub fn retain_lookup(&self, handle: u32) -> Option<OwnedObject> {
        Some(retain_object(self.get(handle)?))
    }
    pub fn remove(&mut self, handle: u32) -> Option<OwnedObject> {
        let object = self.slot_mut(handle)?.object.take()?;
        self.active_slots = self.active_slots.wrapping_sub(1);
        self.link_free((handle & 0x7fff) as usize);
        Some(object)
    }
    fn link_free(&mut self, index: usize) {
        self.slots[index].next_free = self.free;
        self.free = Some(index);
    }
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }
    pub fn len(&self) -> usize {
        // Reentrant Destroy can link an entry more than once.
        // Visible entries are independent of that free-list topology.
        self.slots
            .iter()
            .filter(|slot| slot.reserved || slot.object.is_some())
            .count()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Return retained objects so shared callers can release them after unlocking.
    pub fn drain(&mut self) -> Vec<OwnedObject> {
        let mut objects = Vec::with_capacity(self.len());
        for slot in &mut self.slots {
            if let Some(object) = slot.object.take() {
                objects.push(object);
            }
            slot.reserved = false;
        }
        let capacity = self.slots.len();
        for (index, slot) in self.slots.iter_mut().enumerate() {
            slot.next_free = (index + 1 < capacity).then_some(index + 1);
        }
        self.free = Some(0);
        objects
    }
    fn slot(&self, handle: u32) -> Option<&Slot> {
        if handle >> 30 != 0 {
            return None;
        }
        let generation = (handle >> 15) as u16;
        let slot = self.slots.get((handle & 0x7fff) as usize)?;
        (generation != 0 && slot.generation == generation).then_some(slot)
    }
    fn slot_mut(&mut self, handle: u32) -> Option<&mut Slot> {
        if handle >> 30 != 0 {
            return None;
        }
        let generation = (handle >> 15) as u16;
        let slot = self.slots.get_mut((handle & 0x7fff) as usize)?;
        (generation != 0 && slot.generation == generation).then_some(slot)
    }
}

macro_rules! counted_owner {
    ($object:ident, $acquisition:ident; $($kind:ty),+ $(,)?) => {
            $(if $object.is::<$kind>() {
                return OwnedObject::$acquisition($object.downcast::<$kind>().unwrap());
            })+
    };
}
macro_rules! known_owner {
    ($object:ident, $acquisition:ident) => {
        counted_owner!($object, $acquisition;
        crate::ThreadSlot,
        crate::ProcessIdentity,
        crate::CodeMemory,
        crate::TransferMemory,
        crate::ipc::ClientSession,
        crate::ipc::ServerSession,
        );
    };
}
fn retain_object(object: RetainedObject) -> OwnedObject {
    known_owner!(object, retain);
    OwnedObject::uncounted(object)
}

// A TLS address identifies this live native caller without cloning std::Thread.
thread_local! { static MONITOR_CALLER: u8 = const { 0 }; }
fn monitor_caller() -> usize {
    MONITOR_CALLER.with(|token| std::ptr::from_ref(token) as usize)
}

/// A recursive lock: its owner keeps ownership across nested destruction; short
/// data borrows share its single mutex and end before invoking a destructor.
pub(crate) struct HandleTableLock {
    ownership: Mutex<TableOwner>,
    changed: Condvar,
}
struct TableOwner {
    thread: Option<usize>,
    depth: usize,
    table: HandleTable,
}
impl TableOwner {
    fn release(&mut self, changed: &Condvar) {
        assert_eq!(self.thread, Some(monitor_caller()));
        self.depth -= 1;
        if self.depth == 0 {
            self.thread = None;
            changed.notify_all();
        }
    }
}
pub(crate) struct HandleTableMonitor<'a> {
    table: &'a HandleTableLock,
    _thread_bound: PhantomData<Rc<()>>,
}
impl Drop for HandleTableMonitor<'_> {
    fn drop(&mut self) {
        self.table
            .ownership
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .release(&self.table.changed);
    }
}
pub(crate) struct HandleTableGuard<'a> {
    data: MutexGuard<'a, TableOwner>,
    changed: &'a Condvar,
}
impl Deref for HandleTableGuard<'_> {
    type Target = HandleTable;
    fn deref(&self) -> &HandleTable {
        &self.data.table
    }
}
impl DerefMut for HandleTableGuard<'_> {
    fn deref_mut(&mut self) -> &mut HandleTable {
        &mut self.data.table
    }
}
impl Drop for HandleTableGuard<'_> {
    fn drop(&mut self) {
        self.data.release(self.changed);
    }
}
impl HandleTableLock {
    pub(crate) fn new(table: HandleTable) -> Self {
        Self {
            ownership: Mutex::new(TableOwner {
                thread: None,
                depth: 0,
                table,
            }),
            changed: Condvar::new(),
        }
    }
    fn acquire(&self) -> LockResult<MutexGuard<'_, TableOwner>> {
        let current = monitor_caller();
        let (mut owner, mut poisoned) = match self.ownership.lock() {
            Ok(owner) => (owner, false),
            Err(error) => (error.into_inner(), true),
        };
        while owner.thread.is_some_and(|thread| thread != current) {
            owner = match self.changed.wait(owner) {
                Ok(owner) => owner,
                Err(error) => {
                    poisoned = true;
                    error.into_inner()
                }
            };
        }
        owner.thread = Some(current);
        owner.depth = owner
            .depth
            .checked_add(1)
            .expect("handle monitor depth exhausted");
        if poisoned {
            Err(PoisonError::new(owner))
        } else {
            Ok(owner)
        }
    }
    pub(crate) fn enter_monitor(&self) -> HandleTableMonitor<'_> {
        let acquired = self.acquire();
        let monitor = HandleTableMonitor {
            table: self,
            _thread_bound: PhantomData,
        };
        // Even a poisoned acquisition owns one depth until its guard unwinds.
        drop(acquired.unwrap());
        monitor
    }
    pub(crate) fn lock(&self) -> LockResult<HandleTableGuard<'_>> {
        let guard = |data| HandleTableGuard {
            data,
            changed: &self.changed,
        };
        self.acquire()
            .map(guard)
            .map_err(|error| PoisonError::new(guard(error.into_inner())))
    }
    /// Destroy decrements each visible raw entry before clearing it. No table
    /// data borrow spans a destructor, and a fault skips all later slots.
    pub(crate) fn destroy(&self, context: &crate::RetirementContext) -> crate::RetirementResult {
        let _monitor = self.enter_monitor();
        let capacity = self.lock().unwrap().capacity();
        for index in 0..capacity {
            let owner = self.lock().unwrap().slots[index]
                .object
                .as_ref()
                .map(OwnedObject::raw_lookup);
            if let Some(owner) = owner {
                owner.release(context)?;
                let removed = {
                    let mut table = self.lock().unwrap();
                    let owner = table.slots[index].object.take();
                    table.link_free(index);
                    // Destroy leaves the admission counter unchanged.
                    owner
                };
                if let Some(owner) = removed {
                    owner.abandon();
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RetirementContext;

    #[test]
    fn bulk_destroy_keeps_admission_count_after_clearing_entries() {
        let table = HandleTableLock::new(HandleTable::new(1).unwrap());
        table.lock().unwrap().insert(Arc::new(42u64)).unwrap();
        table.destroy(&RetirementContext::native()).unwrap();
        assert!(table.lock().unwrap().is_empty());
        assert_eq!(
            table.lock().unwrap().insert(Arc::new(7u64)),
            Err(KernelError::HandleTableFull)
        );
    }
}
