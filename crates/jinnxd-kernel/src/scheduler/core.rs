//! Per-core selection and accounting. The short owner lock keeps the selected
//! thread's `Arc`s alive while a publisher replaces a selection. A critical-section
//! leave that changed nothing reads only `needs_scheduling`.
use crate::{ThreadId, thread::SchedulingContext};
use jinnxd_cpu::dispatch::lifecycle::ExecutionControl;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

#[derive(Clone)]
pub(crate) struct CoreThread {
    pub(crate) id: ThreadId,
    pub(crate) context: Arc<SchedulingContext>,
    pub(crate) control: Arc<ExecutionControl>,
    pub(super) cpu_time: Arc<AtomicU64>,
}
#[derive(Default)]
pub(crate) struct CoreState {
    pub(crate) needs_scheduling: AtomicBool,
    pub(crate) owner: Mutex<CoreOwner>,
}
#[derive(Default)]
pub(crate) struct CoreOwner {
    pub(crate) selected: Option<CoreThread>,
    pub(crate) current: Option<CoreThread>,
    pub(super) last_switch: u64,
    pub(super) idle_time: u64,
}
impl CoreOwner {
    pub(crate) fn switch_to(&mut self, next: Option<CoreThread>, now: &dyn Fn() -> u64) {
        if self.current.as_ref().map(|thread| thread.id) == next.as_ref().map(|thread| thread.id) {
            return;
        }
        let now = now().max(self.last_switch);
        let elapsed = now - self.last_switch;
        if let Some(previous) = &self.current {
            previous
                .cpu_time
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                    Some(value.saturating_add(elapsed))
                })
                .expect("the saturating update always returns Some");
        } else {
            self.idle_time = self.idle_time.saturating_add(elapsed);
        }
        self.current = next;
        self.last_switch = now;
    }
}
