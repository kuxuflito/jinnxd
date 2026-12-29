//! Native submissions preserve queue order while recording stays on the renderer.
use crate::{
    Error, GpuQueue, Result,
    channel_queues::SubmitOrder,
    device::{QueueTarget, TimelineWait},
    resources::Fence,
};
use ash::vk;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU8, Ordering},
    },
    thread::{self, JoinHandle},
};

const QUEUED: u8 = 0;
const SUBMITTED: u8 = 1;
const COMPLETE: u8 = 2;
const FAILED: u8 = 3;

pub(crate) struct SubmissionStatus {
    state: AtomicU8,
    accepted: AtomicBool,
    failure: Mutex<Option<vk::Result>>,
    changed: Condvar,
}
impl SubmissionStatus {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: AtomicU8::new(QUEUED),
            accepted: AtomicBool::new(false),
            failure: Mutex::new(None),
            changed: Condvar::new(),
        })
    }
    fn submitted(&self, result: std::result::Result<(), vk::Result>) {
        let mut failure = self.failure.lock().unwrap();
        match result {
            Ok(()) => {
                self.accepted.store(true, Ordering::Release);
                self.state.store(SUBMITTED, Ordering::Release);
            }
            Err(error) => {
                *failure = Some(error);
                self.state.store(FAILED, Ordering::Release);
            }
        }
        self.changed.notify_all();
    }
    pub(crate) fn failed_before_submit(&self) -> bool {
        self.state.load(Ordering::Acquire) == FAILED && !self.accepted.load(Ordering::Acquire)
    }
    pub(crate) fn wait_submitted(&self) -> Result<()> {
        let mut failure = self.failure.lock().unwrap();
        while self.state.load(Ordering::Acquire) == QUEUED {
            failure = self.changed.wait(failure).unwrap();
        }
        if self.accepted.load(Ordering::Acquire) {
            Ok(())
        } else {
            failure.map_or(Ok(()), |error| Err(error.into()))
        }
    }
    pub(crate) fn wait_submitted_timeout(&self, timeout: std::time::Duration) -> Result<bool> {
        let failure = self.failure.lock().unwrap();
        let (failure, _) = self
            .changed
            .wait_timeout_while(failure, timeout, |_| {
                self.state.load(Ordering::Acquire) == QUEUED
            })
            .unwrap();
        if !self.accepted.load(Ordering::Acquire)
            && let Some(error) = *failure
        {
            return Err(error.into());
        }
        Ok(self.state.load(Ordering::Acquire) != QUEUED)
    }
    pub(crate) fn ready(&self) -> Result<bool> {
        match self.state.load(Ordering::Acquire) {
            COMPLETE => Ok(true),
            FAILED => Err(self.failure.lock().unwrap().unwrap().into()),
            _ => Ok(false),
        }
    }
    /// Records a completion that a waiter saw on the native fence, which can
    /// return before the completion thread's wait does. Without it `ready`
    /// could report work unfinished after a wait for it returned.
    pub(crate) fn completed_natively(&self) {
        match self
            .state
            .compare_exchange(SUBMITTED, COMPLETE, Ordering::Release, Ordering::Relaxed)
        {
            // What the completion thread recorded first stays, a failure too.
            Ok(_) | Err(COMPLETE | FAILED) => {}
            Err(_) => unreachable!("a native wait returned for an unsubmitted submission"),
        }
    }
    /// Records the completion thread's wait. A completion a waiter recorded
    /// first stays: its fence signalled, so the work finished, and a lost
    /// device reaches the renderer through its next Vulkan call.
    fn completed(&self, result: std::result::Result<(), vk::Result>) {
        let mut failure = self.failure.lock().unwrap();
        let state = if result.is_ok() { COMPLETE } else { FAILED };
        // Readers of FAILED take the failure lock, held until the failure is stored.
        if self
            .state
            .compare_exchange(SUBMITTED, state, Ordering::Release, Ordering::Relaxed)
            .is_ok()
        {
            *failure = result.err();
        }
        self.changed.notify_all();
    }
}
/// A render submission: its command buffer, the timeline values it waits
/// for and the value it signals.
pub(crate) struct Submission {
    pub(crate) queue: GpuQueue,
    pub(crate) command: vk::CommandBuffer,
    /// The sparse bind wait (`Queue::binding_wait`) and the wait for the
    /// other queue's timeline.
    pub(crate) waits: [Option<TimelineWait>; 2],
    /// The value it signals on its queue's timeline, with a compute queue.
    pub(crate) signal: Option<TimelineWait>,
}
struct Item {
    submission: Submission,
    fence: Arc<Fence>,
    status: Arc<SubmissionStatus>,
}
#[derive(Default)]
struct SubmitQueue {
    items: VecDeque<Item>,
    enqueued: u64,
    submitted: u64,
    stopping: bool,
}
#[derive(Default)]
struct WatchQueue {
    items: VecDeque<Item>,
    stopping: bool,
}
#[derive(Default)]
struct Shared {
    submit: Mutex<SubmitQueue>,
    submit_changed: Condvar,
    watch: Mutex<WatchQueue>,
    watch_changed: Condvar,
}
/// The submit and completion threads of one native queue. Each queue has its
/// own, so a submission to one does not wait behind the other's native
/// submit calls, and completions of the two, which finish out of order with
/// each other, are each watched in their queue's order.
struct QueueThreads {
    shared: Arc<Shared>,
    submit_thread: Option<JoinHandle<()>>,
    completion_thread: Option<JoinHandle<()>>,
}
impl QueueThreads {
    /// Threads for `target`, the native queue of `queue`. With a compute
    /// queue, `order` holds a submission that waits for the other queue's
    /// value until that value's submission reached its native queue.
    fn new(
        queue: GpuQueue,
        target: QueueTarget,
        order: Option<Arc<SubmitOrder>>,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Self> {
        let (submit_name, complete_name) = match queue {
            GpuQueue::Graphics => ("GPU.VkSubmit", "GPU.VkComplete"),
            GpuQueue::Compute => ("GPU.CsSubmit", "GPU.CsComplete"),
        };
        let shared = Arc::new(Shared::default());
        let submission = shared.clone();
        let submit_wake = wake.clone();
        let submit_thread = thread::Builder::new()
            .name(submit_name.into())
            .spawn(move || {
                loop {
                    let item = {
                        let mut items = submission.submit.lock().unwrap();
                        while items.items.is_empty() && !items.stopping {
                            items = submission.submit_changed.wait(items).unwrap();
                        }
                        match items.items.pop_front() {
                            Some(item) => item,
                            None => break,
                        }
                    };
                    let native = &item.submission;
                    // A submission whose wait the other queue can no longer
                    // signal fails without reaching the driver.
                    let ordered = match (&order, native.waits[1]) {
                        (Some(order), Some(wait)) => {
                            order.wait_submitted(queue.other(), wait.value)
                        }
                        _ => Ok(()),
                    };
                    let result = ordered.and_then(|()| {
                        target.submit(
                            native.command,
                            item.fence.handle,
                            &native.waits,
                            native.signal,
                        )
                    });
                    if let (Some(order), Some(signal)) = (&order, native.signal) {
                        match result {
                            Ok(()) => order.submitted(queue, signal.value),
                            Err(error) => order.failed(queue, error),
                        }
                    }
                    item.status.submitted(result);
                    if result.is_err() {
                        submit_wake();
                    }
                    if result.is_ok() {
                        submission.watch.lock().unwrap().items.push_back(item);
                        submission.watch_changed.notify_one();
                    }
                    // Publish the watch item before satisfying a drain: the caller
                    // can then append a semaphore submission without overtaking it.
                    let mut items = submission.submit.lock().unwrap();
                    items.submitted = items.submitted.wrapping_add(1);
                    submission.submit_changed.notify_all();
                }
            })
            .map_err(Error::Worker)?;
        let completion = shared.clone();
        let completion_thread =
            match thread::Builder::new()
                .name(complete_name.into())
                .spawn(move || {
                    loop {
                        let item = {
                            let mut items = completion.watch.lock().unwrap();
                            while items.items.is_empty() && !items.stopping {
                                items = completion.watch_changed.wait(items).unwrap();
                            }
                            match items.items.pop_front() {
                                Some(item) => item,
                                None => break,
                            }
                        };
                        item.status.completed(item.fence.wait_native());
                        wake();
                    }
                }) {
                Ok(thread) => thread,
                Err(error) => {
                    shared.submit.lock().unwrap().stopping = true;
                    shared.submit_changed.notify_one();
                    let _ = submit_thread.join();
                    return Err(Error::Worker(error));
                }
            };
        Ok(Self {
            shared,
            submit_thread: Some(submit_thread),
            completion_thread: Some(completion_thread),
        })
    }
    fn enqueue(&self, submission: Submission, fence: Arc<Fence>) {
        let status = SubmissionStatus::new();
        fence.set_submission(status.clone());
        let mut items = self.shared.submit.lock().unwrap();
        items.enqueued = items.enqueued.wrapping_add(1);
        items.items.push_back(Item {
            submission,
            fence,
            status,
        });
        self.shared.submit_changed.notify_one();
    }
    fn drain(&self) {
        let mut items = self.shared.submit.lock().unwrap();
        while items.enqueued != items.submitted {
            items = self.shared.submit_changed.wait(items).unwrap();
        }
    }
    fn watch(&self, queue: GpuQueue, fence: Arc<Fence>) {
        let status = SubmissionStatus::new();
        status.submitted(Ok(()));
        fence.set_submission(status.clone());
        self.shared.watch.lock().unwrap().items.push_back(Item {
            submission: Submission {
                queue,
                command: vk::CommandBuffer::null(),
                waits: [None; 2],
                signal: None,
            },
            fence,
            status,
        });
        self.shared.watch_changed.notify_one();
    }
}
impl Drop for QueueThreads {
    fn drop(&mut self) {
        self.drain();
        self.shared.submit.lock().unwrap().stopping = true;
        self.shared.submit_changed.notify_one();
        if let Some(thread) = self.submit_thread.take() {
            let _ = thread.join();
        }
        self.shared.watch.lock().unwrap().stopping = true;
        self.shared.watch_changed.notify_one();
        if let Some(thread) = self.completion_thread.take() {
            let _ = thread.join();
        }
    }
}
pub(crate) struct AsyncSubmitter {
    /// The graphics queue's threads, then the compute queue's when the
    /// renderer has one.
    queues: [Option<QueueThreads>; 2],
    policy: Policy,
}
impl AsyncSubmitter {
    /// A submitter for the graphics queue `graphics` and, with its submit
    /// order, the compute queue `compute`.
    pub(crate) fn new(
        graphics: QueueTarget,
        compute: Option<(QueueTarget, Arc<SubmitOrder>)>,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Option<Self>> {
        let Some(policy) = Policy::new()? else {
            return Ok(None);
        };
        let order = compute.as_ref().map(|(_, order)| order.clone());
        let graphics = QueueThreads::new(GpuQueue::Graphics, graphics, order, wake.clone())?;
        let compute = compute
            .map(|(target, order)| QueueThreads::new(GpuQueue::Compute, target, Some(order), wake))
            .transpose()?;
        Ok(Some(Self {
            queues: [Some(graphics), compute],
            policy,
        }))
    }
    pub(crate) fn enabled(&self) -> bool {
        self.policy.mode.load(Ordering::Acquire) == 1
    }
    fn threads(&self, queue: GpuQueue) -> &QueueThreads {
        self.queues[queue.index()]
            .as_ref()
            .expect("a submission's queue has submit threads")
    }
    pub(crate) fn enqueue(&self, submission: Submission, fence: Arc<Fence>) {
        self.threads(submission.queue).enqueue(submission, fence);
    }
    /// Waits until every queued submission of both queues reached its native
    /// queue.
    pub(crate) fn drain(&self) {
        for threads in self.queues.iter().flatten() {
            threads.drain();
        }
    }
    pub(crate) fn watch(&self, queue: GpuQueue, fence: Arc<Fence>) {
        self.threads(queue).watch(queue, fence);
    }
}

struct Policy {
    mode: Arc<AtomicU8>,
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}
impl Policy {
    fn new() -> Result<Option<Self>> {
        let control = std::env::var_os("JINNXD_VK_SUBMIT_CONTROL").filter(|path| !path.is_empty());
        let enabled = control.is_some()
            || std::env::var("JINNXD_VK_SUBMIT_THREAD").ok().as_deref() != Some("0");
        if !enabled {
            return Ok(None);
        }
        let mode = Arc::new(AtomicU8::new(u8::from(control.is_none())));
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let thread = if let Some(control) = control {
            let mode = mode.clone();
            let stop = stop.clone();
            Some(
                thread::Builder::new()
                    .name("GPU.SubmitPolicy".into())
                    .spawn(move || {
                        let (lock, changed) = &*stop;
                        loop {
                            if let Ok(value) = std::fs::read_to_string(&control)
                                && let Ok(value @ 0..=1) = value.trim().parse::<u8>()
                            {
                                mode.store(value, Ordering::Release);
                            }
                            let stopped = lock.lock().unwrap();
                            if *stopped {
                                break;
                            }
                            let (stopped, _) = changed
                                .wait_timeout(stopped, std::time::Duration::from_millis(200))
                                .unwrap();
                            if *stopped {
                                break;
                            }
                        }
                    })
                    .map_err(Error::Worker)?,
            )
        } else {
            None
        };
        Ok(Some(Self { mode, stop, thread }))
    }
}
impl Drop for Policy {
    fn drop(&mut self) {
        *self.stop.0.lock().unwrap() = true;
        self.stop.1.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn queued_submit_is_not_ready_and_failure_unblocks_wait() {
        let status = SubmissionStatus::new();
        assert!(!status.ready().unwrap());
        status.submitted(Err(vk::Result::ERROR_DEVICE_LOST));
        assert!(matches!(
            status.wait_submitted(),
            Err(Error::Vulkan(vk::Result::ERROR_DEVICE_LOST))
        ));
        assert!(matches!(
            status.ready(),
            Err(Error::Vulkan(vk::Result::ERROR_DEVICE_LOST))
        ));
    }
    #[test]
    fn submission_and_native_completion_are_distinct() {
        let status = SubmissionStatus::new();
        status.submitted(Ok(()));
        status.wait_submitted().unwrap();
        assert!(!status.ready().unwrap());
        status.completed(Ok(()));
        assert!(status.ready().unwrap());
    }
}
