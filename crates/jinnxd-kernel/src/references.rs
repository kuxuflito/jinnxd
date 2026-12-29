//! Kernel reference counting is separate from safe retention of object backing.
use crate::{MemoryRetirementFault, ProcessError, RetainedObject, ThreadRetirementFault};
use std::{
    any::Any,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicI32, Ordering},
    },
};

#[derive(Debug)]
pub enum KernelRetirementFault {
    Memory(MemoryRetirementFault),
    Ipc(crate::ipc::IpcError),
    Thread(ThreadRetirementFault),
    Process(ProcessError),
    ProcessListNode { thread_id: u64 },
}

#[derive(Default)]
pub struct KernelRetirementOwner {
    backing: Mutex<RetainedBackings>,
}
#[derive(Default)]
struct RetainedBackings {
    sealed: bool,
    objects: Vec<Arc<dyn CountedObject>>,
}
impl KernelRetirementOwner {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
    pub fn retain_backing(&self, object: Arc<dyn CountedObject>) {
        let mut backing = self.backing.lock().unwrap();
        if backing.sealed {
            drop(backing);
            drop(object);
        } else {
            backing.objects.push(object);
        }
    }
    /// Native teardown drops host backing without restarting kernel destruction.
    pub fn seal_and_drain_backing(&self) {
        let objects = {
            let mut backing = self
                .backing
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            backing.sealed = true;
            std::mem::take(&mut backing.objects)
        };
        drop(objects);
    }
}

/// Safe backing for the actual release caller, independent of logical lifetime.
#[derive(Clone)]
pub struct RetirementCaller {
    pub thread: Arc<crate::runtime::ThreadSlot>,
    pub process: Arc<crate::ProcessIdentity>,
    pub core: i32,
}

#[derive(Clone)]
pub struct RetirementContext {
    caller: Option<RetirementCaller>,
}
impl RetirementContext {
    pub fn guest(caller: RetirementCaller) -> Self {
        Self {
            caller: Some(caller),
        }
    }
    /// Only callers outside guest execution may have no current thread.
    pub fn native() -> Self {
        Self { caller: None }
    }
    pub fn caller(&self) -> Option<&RetirementCaller> {
        self.caller.as_ref()
    }
    pub(crate) fn refreshed(&self) -> Self {
        let Some(caller) = &self.caller else {
            return Self::native();
        };
        let mut caller = caller.clone();
        caller.core = caller
            .thread
            .identity
            .scheduling
            .current_core
            .load(Ordering::Acquire);
        Self::guest(caller)
    }
}

pub type RetirementResult = Result<(), KernelRetirementFault>;

/// The constructor owns the initial kernel reference until a caller adopts it.
pub struct KernelReferences {
    count: AtomicI32,
    initial_adopted: AtomicBool,
}
impl Default for KernelReferences {
    fn default() -> Self {
        Self::new()
    }
}
impl KernelReferences {
    pub const fn new() -> Self {
        Self {
            count: AtomicI32::new(1),
            initial_adopted: AtomicBool::new(false),
        }
    }
    pub fn count(&self) -> i32 {
        self.count.load(Ordering::Acquire)
    }
    fn adopt_initial(&self) {
        assert!(
            !self.initial_adopted.swap(true, Ordering::AcqRel),
            "constructor reference was already adopted"
        );
    }
    fn increment(&self) {
        // Increments are not bounds-checked: a count of zero can be acquired again
        // and the signed count wraps.
        self.count.fetch_add(1, Ordering::AcqRel);
    }
    fn decrement(&self) -> bool {
        self.count.fetch_sub(1, Ordering::AcqRel).wrapping_sub(1) == 0
    }
}

/// Implemented only by objects with observable kernel destruction behaviour.
pub trait CountedObject: Any + Send + Sync {
    fn references(&self) -> &KernelReferences;
    fn retire(&self, context: &RetirementContext) -> RetirementResult;
    /// Incidental drops retain backing without a kernel decrement or callback.
    fn retain_retirement_backing(&self, object: Arc<dyn CountedObject>);
}

/// One kernel reference owner. Cloning a backing Arc never clones this value.
pub struct KernelReference {
    object: Option<Arc<dyn CountedObject>>,
}
impl KernelReference {
    pub fn initial<T: CountedObject>(object: Arc<T>) -> Self {
        object.references().adopt_initial();
        Self {
            object: Some(object),
        }
    }
    pub fn retain<T: CountedObject>(object: Arc<T>) -> Self {
        Self::retain_dyn(object)
    }
    pub fn retain_dyn(object: Arc<dyn CountedObject>) -> Self {
        object.references().increment();
        Self {
            object: Some(object),
        }
    }
    /// An explicit new counted owner, including copied handles and wait refs.
    pub fn retain_another(&self) -> Self {
        let object = self.object.as_ref().expect("live kernel reference").clone();
        object.references().increment();
        Self {
            object: Some(object),
        }
    }
    pub fn release(mut self, context: &RetirementContext) -> RetirementResult {
        let object = self.object.take().expect("live kernel reference");
        release_raw(object, context)
    }
    /// Retain canonical object backing alongside this counted owner.
    pub fn into_owned(self) -> OwnedObject {
        let object: RetainedObject = self.object.as_ref().expect("live kernel reference").clone();
        OwnedObject {
            object,
            reference: Some(self),
        }
    }
    /// Dispose native ownership while preserving a kernel owner that was never
    /// decremented by its caller (for example an abandoned port queue).
    pub fn abandon(mut self) {
        self.object.take();
    }
}
impl Drop for KernelReference {
    fn drop(&mut self) {
        if let Some(object) = self.object.take() {
            object.retain_retirement_backing(object.clone());
        }
    }
}

/// Kernel callers can decrement a raw lookup without first incrementing it.
pub fn release_raw(
    object: Arc<dyn CountedObject>,
    context: &RetirementContext,
) -> RetirementResult {
    if object.references().decrement() {
        object.retire(&context.refreshed())
    } else {
        Ok(())
    }
}

/// A table, queue or scoped kernel owner and its canonical backing object.
pub struct OwnedObject {
    object: RetainedObject,
    reference: Option<KernelReference>,
}
impl std::fmt::Debug for OwnedObject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnedObject")
            .field("counted", &self.reference.is_some())
            .finish_non_exhaustive()
    }
}
impl OwnedObject {
    /// A raw kernel decrement, without adopting or incrementing a reference.
    pub(crate) fn raw_release<T: CountedObject>(object: Arc<T>) -> Self {
        Self {
            reference: Some(KernelReference {
                object: Some(object.clone()),
            }),
            object,
        }
    }
    pub fn initial<T: CountedObject>(object: Arc<T>) -> Self {
        Self {
            reference: Some(KernelReference::initial(object.clone())),
            object,
        }
    }
    pub fn retain<T: CountedObject>(object: Arc<T>) -> Self {
        Self {
            reference: Some(KernelReference::retain(object.clone())),
            object,
        }
    }
    pub fn uncounted(object: RetainedObject) -> Self {
        Self {
            object,
            reference: None,
        }
    }
    pub fn backing(&self) -> RetainedObject {
        self.object.clone()
    }
    pub fn retain_another(&self) -> Self {
        Self {
            object: self.backing(),
            reference: self.reference.as_ref().map(KernelReference::retain_another),
        }
    }
    pub fn get_typed<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        self.backing().downcast().ok()
    }
    pub(crate) fn raw_lookup(&self) -> Self {
        Self {
            object: self.backing(),
            reference: self.reference.as_ref().map(|reference| KernelReference {
                object: reference.object.clone(),
            }),
        }
    }
    pub fn release(mut self, context: &RetirementContext) -> RetirementResult {
        self.reference
            .take()
            .map_or(Ok(()), |reference| reference.release(context))
    }
    pub fn abandon(mut self) {
        if let Some(reference) = self.reference.take() {
            reference.abandon();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct Object {
        references: KernelReferences,
        retired: Arc<AtomicUsize>,
        retention: Arc<KernelRetirementOwner>,
    }
    impl Object {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                references: KernelReferences::new(),
                retired: Arc::new(AtomicUsize::new(0)),
                retention: KernelRetirementOwner::new(),
            })
        }
    }
    impl CountedObject for Object {
        fn references(&self) -> &KernelReferences {
            &self.references
        }
        fn retire(&self, _: &RetirementContext) -> RetirementResult {
            if self.retired.fetch_add(1, Ordering::AcqRel) != 0 {
                Err(KernelRetirementFault::ProcessListNode { thread_id: 7 })
            } else {
                Ok(())
            }
        }
        fn retain_retirement_backing(&self, object: Arc<dyn CountedObject>) {
            self.retention.retain_backing(object);
        }
    }

    #[test]
    fn raw_backing_keeps_zero_retirement_and_copies_own_separately() {
        let object = Object::new();
        let initial = OwnedObject::initial(object.clone());
        let copied = OwnedObject::retain(object.clone());
        let raw = initial.get_typed::<Object>().unwrap();
        initial.release(&RetirementContext::native()).unwrap();
        assert_eq!(object.references.count(), 1);
        assert_eq!(object.retired.load(Ordering::Acquire), 0);
        let owner = copied;
        assert_eq!(object.references.count(), 1);
        assert_eq!(raw.retired.load(Ordering::Acquire), 0);
        owner.release(&RetirementContext::native()).unwrap();
        assert_eq!(raw.references.count(), 0);
        assert_eq!(raw.retired.load(Ordering::Acquire), 1);
    }
    #[test]
    fn repeated_zero_surfaces_returned_fault() {
        let object = Object::new();
        KernelReference::initial(object.clone())
            .release(&RetirementContext::native())
            .unwrap();
        let copied = KernelReference::retain(object.clone());
        assert_eq!(object.references.count(), 1);
        assert!(matches!(
            copied.release(&RetirementContext::native()),
            Err(KernelRetirementFault::ProcessListNode { thread_id: 7 })
        ));
    }
    #[test]
    fn incidental_drop_keeps_kernel_count_until_backing_disposal() {
        for drop_action in [false, true] {
            let object = Object::new();
            let retention = object.retention.clone();
            let retired = object.retired.clone();
            let weak = Arc::downgrade(&object);
            let reference = KernelReference::initial(object.clone());
            if drop_action {
                drop(reference.into_owned());
            } else {
                drop(reference);
            }
            assert_eq!(object.references.count(), 1);
            assert_eq!(retired.load(Ordering::Acquire), 0);
            drop(object);
            assert!(weak.upgrade().is_some());
            retention.seal_and_drain_backing();
            assert!(weak.upgrade().is_none());
            assert_eq!(retired.load(Ordering::Acquire), 0);
            retention.seal_and_drain_backing();

            let late = Object::new();
            let weak_late = Arc::downgrade(&late);
            retention.retain_backing(late.clone());
            assert_eq!(late.references.count(), 1);
            drop(late);
            assert!(weak_late.upgrade().is_none());
        }
    }
    #[test]
    fn abandoned_owner_keeps_kernel_count_without_host_backing() {
        let object = Object::new();
        let weak = Arc::downgrade(&object);
        KernelReference::initial(object.clone()).abandon();
        assert_eq!(object.references.count(), 1);
        assert_eq!(object.retired.load(Ordering::Acquire), 0);
        drop(object);
        assert!(weak.upgrade().is_none());
    }
    #[test]
    fn signed_overflow_and_negative_counts_retire_only_at_zero() {
        let object = Object::new();
        object.references.count.store(i32::MAX, Ordering::Release);
        let reference = KernelReference::retain_dyn(object.clone());
        assert_eq!(object.references.count(), i32::MIN);
        reference.release(&RetirementContext::native()).unwrap();
        assert_eq!(object.references.count(), i32::MAX);
        assert_eq!(object.retired.load(Ordering::Acquire), 0);
        object.references.count.store(0, Ordering::Release);
        release_raw(object.clone(), &RetirementContext::native()).unwrap();
        assert_eq!(object.references.count(), -1);
        assert_eq!(object.retired.load(Ordering::Acquire), 0);
    }
}
