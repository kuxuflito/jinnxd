use super::{Process, ThreadSlot};
use crate::SchedulerLock;
use std::{cell::RefCell, rc::Rc, sync::Arc};

/// A native thread shares its own binding by `Rc`: every system call takes it,
/// and counting the process's references would pass that cache line between
/// all of the guest's threads.
pub(crate) struct CurrentThread {
    pub(crate) process: Arc<Process>,
    pub(crate) slot: Arc<ThreadSlot>,
    stop: Arc<std::sync::atomic::AtomicBool>,
}
thread_local! {
    static CURRENT: RefCell<Option<Rc<CurrentThread>>> = const { RefCell::new(None) };
}

pub(crate) struct CurrentBinding {
    previous: Option<Rc<CurrentThread>>,
}
impl CurrentBinding {
    pub(crate) fn enter(process: Arc<Process>, slot: Arc<ThreadSlot>) -> Self {
        let stop = process.environment.lock().unwrap().stop.clone();
        Self {
            previous: CURRENT.replace(Some(Rc::new(CurrentThread {
                process,
                slot,
                stop,
            }))),
        }
    }
}
impl Drop for CurrentBinding {
    fn drop(&mut self) {
        CURRENT.replace(self.previous.take());
    }
}
pub(crate) fn current() -> Option<Rc<CurrentThread>> {
    CURRENT.with(|current| current.borrow().clone())
}
/// Runs `operation` with this native thread's guest thread when it belongs to
/// `scheduler`, borrowing the thread-local current thread.
pub(crate) fn with_belonging<R>(
    scheduler: &SchedulerLock,
    operation: impl FnOnce(Option<&CurrentThread>) -> R,
) -> R {
    CURRENT.with_borrow(|current| {
        operation(
            current
                .as_deref()
                .filter(|current| std::ptr::eq(Arc::as_ptr(&current.process.scheduler), scheduler)),
        )
    })
}

pub(super) fn stop_requested(process: &Process) -> Option<bool> {
    CURRENT.with_borrow(|current| {
        current
            .as_ref()
            .filter(|current| std::ptr::eq(&*current.process, process))
            .map(|current| current.stop.load(std::sync::atomic::Ordering::Acquire))
    })
}
