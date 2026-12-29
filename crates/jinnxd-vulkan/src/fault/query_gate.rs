use super::SubmissionGate;
use crate::{Device, Result};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
static NEXT: Mutex<Option<Arc<SubmissionGate>>> = Mutex::new(None);
/// Hold the owning native fence after its command buffer has executed. The
/// second ordered queue submission waits on this controller's semaphore.
/// This proves mapped-query readiness without substituting an unrelated fence.
pub struct QueryCopyGate(Arc<SubmissionGate>, AtomicBool);
impl QueryCopyGate {
    pub fn arm(device: Arc<Device>) -> Result<Self> {
        let owner = SubmissionGate::new(device, Arc::new(AtomicUsize::new(0)))?;
        let mut next = NEXT.lock().unwrap();
        assert!(next.is_none());
        *next = Some(owner.clone());
        Ok(Self(owner, AtomicBool::new(false)))
    }
    pub fn release(&self) -> Result<()> {
        if !self.1.swap(true, Ordering::AcqRel) {
            self.0.release();
        }
        Ok(())
    }
}
impl Drop for QueryCopyGate {
    fn drop(&mut self) {
        let _ = self.release();
        let mut next = NEXT.lock().unwrap();
        if next
            .as_ref()
            .is_some_and(|owner| Arc::ptr_eq(owner, &self.0))
        {
            next.take();
        }
    }
}
pub(super) fn take_after_gate(device: &Arc<Device>) -> Option<Arc<SubmissionGate>> {
    let mut next = NEXT.lock().unwrap();
    if next
        .as_ref()
        .is_none_or(|owner| !Arc::ptr_eq(&owner.device, device))
    {
        return None;
    }
    next.take()
}
