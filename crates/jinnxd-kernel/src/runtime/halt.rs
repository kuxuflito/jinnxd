use super::ProcessHalt;
use std::{
    ops::Deref,
    sync::{
        Arc, LockResult, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

// Halt payload destructors can enter resource release and the scheduler.
#[derive(Default)]
pub(super) struct HaltState {
    value: Mutex<Option<Arc<ProcessHalt>>>,
    present: AtomicBool,
}
impl HaltState {
    pub(super) fn is_present(&self) -> bool {
        self.present.load(Ordering::Acquire)
    }
    pub(super) fn lock(&self) -> LockResult<HaltGuard<'_>> {
        let guard = |value| HaltGuard {
            value,
            present: &self.present,
        };
        self.value
            .lock()
            .map(guard)
            .map_err(|error| PoisonError::new(guard(error.into_inner())))
    }
    #[must_use = "drop the displaced payload after releasing scheduler ownership"]
    pub(super) fn replace(&self, value: Arc<ProcessHalt>) -> Option<Arc<ProcessHalt>> {
        let mut guard = self.lock().unwrap();
        guard.value.replace(value)
    }
    pub(super) fn select(&self, value: Arc<ProcessHalt>) -> Arc<ProcessHalt> {
        let selected = self.lock().unwrap().selected(&value);
        drop(value);
        selected
    }
    pub(super) fn select_after_panic(&self, value: Arc<ProcessHalt>) -> Arc<ProcessHalt> {
        let selected = self
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .selected(&value);
        drop(value);
        selected
    }
    pub(super) fn get_mut(&mut self) -> LockResult<&mut Option<Arc<ProcessHalt>>> {
        self.value.get_mut()
    }
}
pub(super) struct HaltGuard<'a> {
    value: MutexGuard<'a, Option<Arc<ProcessHalt>>>,
    present: &'a AtomicBool,
}
impl Deref for HaltGuard<'_> {
    type Target = Option<Arc<ProcessHalt>>;
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}
impl HaltGuard<'_> {
    fn selected(&mut self, value: &Arc<ProcessHalt>) -> Arc<ProcessHalt> {
        self.insert_if_empty(value);
        self.value.as_ref().unwrap().clone()
    }
    pub(super) fn insert_if_empty(&mut self, value: &Arc<ProcessHalt>) {
        if self.value.is_none() {
            *self.value = Some(value.clone());
        }
    }
}
impl Drop for HaltGuard<'_> {
    fn drop(&mut self) {
        // Publish presence before the owned payload becomes available to readers.
        self.present.store(self.value.is_some(), Ordering::Release);
    }
}
