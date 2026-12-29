use crate::{Device, Error, Queue, Result, graphics::RenderResults};
use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex, OnceLock, Weak},
    time::Duration,
};

#[derive(Clone)]
pub struct SubmissionService {
    shared: Arc<Shared>,
}
struct Shared {
    device: Arc<Device>,
    admission: Mutex<Admission>,
    owner: Mutex<()>,
}
struct Admission {
    queued: VecDeque<Arc<ReadbackRequest>>,
    inflight: Vec<Arc<ReadbackRequest>>,
    next_order: u64,
    closed: bool,
    failed_head: Option<u64>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Queued,
    Submitted,
    Complete,
}
struct RequestState {
    compute: Option<crate::compute::submission::Submission>,
    phase: Phase,
    error: Option<Arc<Error>>,
    blocked: Option<Arc<Error>>,
    cancelled: bool,
}
pub(crate) struct ReadbackRequest {
    state: Mutex<RequestState>,
    results: OnceLock<RenderResults>,
    changed: Condvar,
    service: Weak<Shared>,
    order: u64,
    cancelled_error: Arc<Error>,
}
impl SubmissionService {
    pub fn new(device: Arc<Device>) -> Self {
        Self {
            shared: Arc::new(Shared {
                device,
                admission: Mutex::new(Admission {
                    queued: VecDeque::new(),
                    inflight: Vec::new(),
                    next_order: 1,
                    closed: false,
                    failed_head: None,
                }),
                owner: Mutex::new(()),
            }),
        }
    }
    pub(crate) fn same_service(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }
    pub(crate) fn device(&self) -> &Arc<Device> {
        &self.shared.device
    }
    pub(crate) fn is_closed(&self) -> bool {
        self.shared.admission.lock().unwrap().closed
    }
    pub fn pending(&self) -> bool {
        let admission = self.shared.admission.lock().unwrap();
        !admission.queued.is_empty() || !admission.inflight.is_empty()
    }
    /// Queues `compute` behind the requests before it.
    pub(crate) fn try_submit_compute(
        &self,
        mut compute: crate::compute::submission::Submission,
    ) -> Result<Arc<ReadbackRequest>> {
        if !Arc::ptr_eq(compute.device(), self.device()) {
            return Err(Error::Unsupported("foreign prepared compute device"));
        }
        let mut admission = self.shared.admission.lock().unwrap();
        if admission.closed {
            return Err(Error::Unsupported("submission service closed"));
        }
        let Some(next) = admission.next_order.checked_add(1) else {
            return Err(Error::Unsupported("native admission order exhausted"));
        };
        compute.prepare_results()?;
        let request = Arc::new(ReadbackRequest {
            state: Mutex::new(RequestState {
                compute: Some(compute),
                phase: Phase::Queued,
                error: None,
                blocked: admission
                    .failed_head
                    .map(|_| Arc::new(Error::Unsupported("earlier native request failed"))),
                cancelled: false,
            }),
            results: OnceLock::new(),
            changed: Condvar::new(),
            service: Arc::downgrade(&self.shared),
            order: admission.next_order,
            cancelled_error: Arc::new(Error::Unsupported("native request cancelled")),
        });
        admission.next_order = next;
        admission.queued.push_back(request.clone());
        Ok(request)
    }
    pub fn poll(&self, queue: &mut Queue) -> Result<usize> {
        if !Arc::ptr_eq(queue.device(), self.device()) {
            return Err(Error::Unsupported("foreign submission queue"));
        }
        let _owner = self.shared.owner.lock().unwrap();
        let mut progress = self.shared.retire()?;
        loop {
            let request = self
                .shared
                .admission
                .lock()
                .unwrap()
                .queued
                .front()
                .cloned();
            let Some(request) = request else {
                break;
            };
            let mut state = request.state.lock().unwrap();
            if state.cancelled {
                state.compute = None;
                state.phase = Phase::Complete;
                request.changed.notify_all();
                drop(state);
                let mut admission = self.shared.admission.lock().unwrap();
                let removed = admission.queued.pop_front();
                if admission.failed_head == Some(request.order) {
                    admission.failed_head = None;
                }
                drop(admission);
                drop(removed);
                progress += 1;
                continue;
            }
            if state.error.is_some() || state.blocked.is_some() {
                break;
            }
            match state.compute.as_mut().unwrap().enqueue(queue) {
                Ok(()) => {
                    state.phase = Phase::Submitted;
                    request.changed.notify_all();
                    drop(state);
                    let mut admission = self.shared.admission.lock().unwrap();
                    admission.queued.pop_front();
                    admission.inflight.push(request);
                    progress += 1;
                }
                Err(error) => {
                    let terminal =
                        matches!(error, Error::Vulkan(ash::vk::Result::ERROR_DEVICE_LOST));
                    let error = Arc::new(error);
                    state.error = Some(error.clone());
                    request.changed.notify_all();
                    drop(state);
                    if terminal {
                        self.shared.device_lost();
                        return Err(ash::vk::Result::ERROR_DEVICE_LOST.into());
                    }
                    let mut admission = self.shared.admission.lock().unwrap();
                    admission.failed_head = Some(request.order);
                    for dependent in admission.queued.iter().skip(1) {
                        dependent.state.lock().unwrap().blocked = Some(error.clone());
                        dependent.changed.notify_all();
                    }
                    break;
                }
            }
        }
        Ok(progress)
    }
    pub fn shutdown(&self, queue: &mut Queue) -> Result<()> {
        self.shared.close();
        let mut failure = None;
        while self.pending() {
            if let Err(error) = self.poll(queue) {
                failure.get_or_insert(error);
            }
            let fence = self
                .shared
                .admission
                .lock()
                .unwrap()
                .inflight
                .first()
                .and_then(|request| {
                    request
                        .state
                        .lock()
                        .unwrap()
                        .compute
                        .as_ref()
                        .and_then(|compute| compute.fence())
                });
            if let Some(fence) = fence
                && let Err(error) = fence.wait_timeout(Duration::from_millis(100))
            {
                if matches!(error, Error::Vulkan(ash::vk::Result::ERROR_DEVICE_LOST)) {
                    self.shared.device_lost();
                }
                failure.get_or_insert(error);
            }
        }
        failure.map_or(Ok(()), Err)
    }
}
impl Shared {
    fn retire(&self) -> Result<usize> {
        let mut visited = 0;
        let mut retired = 0;
        loop {
            let request = self
                .admission
                .lock()
                .unwrap()
                .inflight
                .iter()
                .find(|request| request.order > visited)
                .cloned();
            let Some(request) = request else {
                return Ok(retired);
            };
            visited = request.order;
            let mut state = request.state.lock().unwrap();
            if state.phase == Phase::Complete {
                drop(state);
                let mut admission = self.admission.lock().unwrap();
                if let Some(index) = admission
                    .inflight
                    .iter()
                    .position(|old| Arc::ptr_eq(old, &request))
                {
                    let removed = admission.inflight.remove(index);
                    drop(admission);
                    drop(removed);
                    retired += 1;
                }
                continue;
            }
            let completion = if state.cancelled {
                state
                    .compute
                    .as_ref()
                    .unwrap()
                    .fence()
                    .map_or(Ok(true), |fence| fence.ready())
                    .map(|ready| {
                        ready.then(|| RenderResults {
                            readbacks: vec![],
                            query_storage: None,
                        })
                    })
            } else {
                state.compute.as_mut().unwrap().try_complete()
            };
            match completion {
                Ok(Some(results)) => {
                    if request.results.get().is_none() {
                        request.results.set(results).unwrap();
                    }
                    state.compute = None;
                    state.phase = Phase::Complete;
                    request.changed.notify_all();
                    drop(state);
                    let mut admission = self.admission.lock().unwrap();
                    if admission.failed_head == Some(request.order) {
                        admission.failed_head = None;
                    }
                    if let Some(index) = admission
                        .inflight
                        .iter()
                        .position(|old| Arc::ptr_eq(old, &request))
                    {
                        let removed = admission.inflight.remove(index);
                        drop(admission);
                        drop(removed);
                        retired += 1;
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    let terminal =
                        matches!(error, Error::Vulkan(ash::vk::Result::ERROR_DEVICE_LOST));
                    let returned = match &error {
                        Error::Vulkan(result) => Error::Vulkan(*result),
                        _ => {
                            Error::Unsupported("native completion failed; inspect retained request")
                        }
                    };
                    state.error = Some(Arc::new(error));
                    request.changed.notify_all();
                    drop(state);
                    if terminal {
                        self.device_lost();
                    }
                    return Err(returned);
                }
            }
        }
    }
    fn close(&self) {
        let mut admission = self.admission.lock().unwrap();
        admission.closed = true;
        for request in admission.queued.iter().chain(&admission.inflight) {
            request.cancel_retained();
        }
    }
    fn device_lost(&self) {
        self.close();
        let (queued, inflight) = {
            let mut admission = self.admission.lock().unwrap();
            (
                std::mem::take(&mut admission.queued),
                std::mem::take(&mut admission.inflight),
            )
        };
        for request in queued.into_iter().chain(inflight) {
            let mut state = request.state.lock().unwrap();
            state.error = Some(Arc::new(Error::Vulkan(ash::vk::Result::ERROR_DEVICE_LOST)));
            state.compute = None;
            state.phase = Phase::Complete;
            request.changed.notify_all();
        }
    }
}
impl Drop for Shared {
    fn drop(&mut self) {
        let admission = self.admission.get_mut().unwrap();
        for request in admission.queued.iter().chain(&admission.inflight) {
            request.cancel_retained();
        }
    }
}
impl ReadbackRequest {
    pub(crate) fn was_submitted(&self) -> bool {
        let state = self.state.lock().unwrap();
        self.results.get().is_some()
            || state
                .compute
                .as_ref()
                .is_some_and(|compute| compute.submitted())
    }
    pub(crate) fn try_results(&self) -> std::result::Result<Option<&RenderResults>, Arc<Error>> {
        let state = self.state.lock().unwrap();
        if state.cancelled {
            return Err(self.cancelled_error.clone());
        }
        if let Some(error) = state.error.as_ref().or(state.blocked.as_ref()) {
            return Err(error.clone());
        }
        Ok(self.results.get())
    }
    pub(crate) fn wait(&self) -> std::result::Result<&RenderResults, Arc<Error>> {
        let mut state = self.state.lock().unwrap();
        loop {
            if state.cancelled {
                return Err(self.cancelled_error.clone());
            }
            if let Some(error) = state.error.as_ref().or(state.blocked.as_ref()) {
                return Err(error.clone());
            }
            if let Some(results) = self.results.get() {
                return Ok(results);
            }
            if state.phase == Phase::Submitted {
                let fence = state.compute.as_ref().unwrap().fence();
                drop(state);
                let ready = fence
                    .map_or(Ok(true), |fence| {
                        fence.wait_timeout(Duration::from_millis(10))
                    })
                    .map_err(Arc::new)?;
                if ready && let Some(shared) = self.service.upgrade() {
                    shared.retire().map_err(Arc::new)?;
                }
                state = self.state.lock().unwrap();
            } else {
                state = self.changed.wait(state).unwrap();
            }
        }
    }
    pub(crate) fn retry(&self) -> Result<()> {
        let service = self
            .service
            .upgrade()
            .ok_or(Error::Unsupported("submission service closed"))?;
        let mut admission = service.admission.lock().unwrap();
        let mut state = self.state.lock().unwrap();
        if state.cancelled || admission.closed {
            return Err(Error::Unsupported("native request cancelled"));
        }
        if state.blocked.is_some() && admission.failed_head.is_some() {
            return Err(Error::Unsupported(
                "earlier native request needs retry or cancellation",
            ));
        }
        if admission.failed_head == Some(self.order) {
            admission.failed_head = None;
        }
        state.error = None;
        state.blocked = None;
        Ok(())
    }
    pub(crate) fn cancel(&self) {
        if let Some(service) = self.service.upgrade() {
            let admission = service.admission.lock().unwrap();
            if let Some(index) = admission
                .queued
                .iter()
                .position(|request| std::ptr::eq(request.as_ref(), self))
            {
                for request in admission.queued.iter().skip(index) {
                    request.cancel_retained();
                }
                return;
            }
        }
        self.cancel_retained();
    }
    fn cancel_retained(&self) {
        self.state.lock().unwrap().cancelled = true;
        self.changed.notify_all();
    }
}
