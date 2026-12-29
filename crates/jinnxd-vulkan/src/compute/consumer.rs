use super::{
    BufferKind, CompileLimits, CompileRejectReason, CompileTicket, ComputeCompiler,
    HostComputeSource, Priority, ShaderStatus,
    buffer::{Allocation, ComputeBuffer, MappedReadback},
};
use crate::{Device, Error, Queue, Result};
use ash::vk;
use std::{collections::VecDeque, sync::Arc};

#[derive(Clone, Debug)]
pub struct BufferBinding {
    pub set: u32,
    pub binding: u32,
    pub buffer: Arc<ComputeBuffer>,
    pub offset: u64,
    pub size: u64,
}
#[derive(Clone, Debug)]
pub struct ReadbackRange {
    pub buffer: Arc<ComputeBuffer>,
    pub offset: u64,
    pub size: u64,
}
#[derive(Debug)]
pub struct Dispatch {
    source: HostComputeSource,
    data: DispatchData,
}
#[derive(Debug)]
pub(super) struct DispatchData {
    pub groups: [u32; 3],
    pub bindings: Vec<BufferBinding>,
    pub readbacks: Vec<ReadbackRange>,
}
impl Dispatch {
    pub fn new(
        source: HostComputeSource,
        groups: [u32; 3],
        bindings: Vec<BufferBinding>,
        readbacks: Vec<ReadbackRange>,
    ) -> Result<Self> {
        let layout = &source.layout;
        if bindings.len() != layout.bindings().len()
            || bindings
                .windows(2)
                .any(|b| (b[0].set, b[0].binding) >= (b[1].set, b[1].binding))
            || bindings.iter().any(|b| b.set >= 4)
            || bindings
                .iter()
                .zip(layout.bindings())
                .any(|(b, d)| (b.set, b.binding) != (d.set, d.binding))
            || bindings.iter().any(|b| b.size == 0)
            || readbacks.iter().any(|b| b.size == 0)
        {
            return Err(Error::InvalidComputeInput(
                "dispatch layout or range count mismatch",
            ));
        }
        Ok(Self {
            source,
            data: DispatchData {
                groups,
                bindings,
                readbacks,
            },
        })
    }
    pub fn bindings(&self) -> &[BufferBinding] {
        &self.data.bindings
    }
    pub fn groups(&self) -> [u32; 3] {
        self.data.groups
    }
}
#[derive(Debug)]
pub enum ComputeOp {
    Dispatch(Dispatch),
    CompletionPoint,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OperationId(u64);
#[derive(Clone, Debug)]
pub enum OperationStatus {
    Pending,
    Complete,
    Failed(Arc<Error>),
    Cancelled,
}
#[derive(Debug, Default)]
pub struct ComputeProgress {
    /// Operations submitted by this poll (zero or one).
    pub submitted: usize,
    /// Native submissions retired by this poll (at most four).
    pub retired: usize,
    /// More polling is needed; undrained completed results do not set this flag.
    pub pending: bool,
}
#[derive(Debug)]
pub struct ComputeCompletion {
    pub id: OperationId,
    pub status: OperationStatus,
    pub readbacks: Vec<Box<[u8]>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpRejectReason {
    Closed,
    InvalidInput,
    IdsExhausted,
    Resource(vk::Result),
    Unsupported(&'static str),
    Compiler(CompileRejectReason),
}
#[derive(Debug)]
pub struct OpRejected {
    pub reason: OpRejectReason,
    pub op: ComputeOp,
}
struct Pending {
    ticket: Option<CompileTicket>,
    data: Option<DispatchData>,
    staging: Vec<Allocation>,
}
enum State {
    Pending(Pending),
    Submitted(super::submission::Submission),
    Ordered {
        request: Arc<crate::ReadbackRequest>,
        retry: bool,
    },
    DoneOrdered(OperationStatus, Arc<crate::ReadbackRequest>),
    Done(OperationStatus, Vec<MappedReadback>),
}
struct Entry {
    id: OperationId,
    state: State,
    discard_result: bool,
}
/// An ordered stream using the presentation Device and sole mutable Queue.
/// Its submissions in flight are bounded by the queue's command buffers.
pub struct ComputeConsumer {
    device: Arc<Device>,
    compiler: ComputeCompiler,
    identity: Arc<()>,
    entries: VecDeque<Entry>,
    next_id: Option<u64>,
    closed: bool,
    ordered_service: Option<crate::SubmissionService>,
}
impl ComputeConsumer {
    pub fn new(device: Arc<Device>, limits: CompileLimits) -> Result<Self> {
        let compiler = ComputeCompiler::new(device.clone(), limits)?;
        Ok(Self {
            device,
            compiler,
            identity: Arc::new(()),
            entries: VecDeque::new(),
            next_id: Some(1),
            closed: false,
            ordered_service: None,
        })
    }
    /// Enable compiler stage traces for a host diagnostic.
    pub fn enable_diagnostics(&self) {
        self.compiler.enable_diagnostics();
    }
    pub fn create_buffer(&mut self, initial: &[u8]) -> Result<Arc<ComputeBuffer>> {
        if self.closed || initial.is_empty() {
            return Err(Error::InvalidComputeInput(
                "closed consumer or empty buffer",
            ));
        }
        let allocation = Allocation::new(
            self.device.clone(),
            initial.len() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        allocation.buffer.write(initial)?;
        Ok(Arc::new(ComputeBuffer {
            allocation,
            consumer: self.identity.clone(),
        }))
    }
    fn valid_range(&self, b: &ComputeBuffer, offset: u64, size: u64, alignment: u64) -> bool {
        Arc::ptr_eq(&b.consumer, &self.identity)
            && Arc::ptr_eq(&b.allocation.buffer.device, &self.device)
            && size != 0
            && offset.is_multiple_of(alignment)
            && offset.checked_add(size).is_some_and(|end| end <= b.size())
    }
    fn validate(&self, d: &Dispatch) -> bool {
        let limits = self.device.limits();
        d.data
            .groups
            .iter()
            .zip(limits.max_compute_work_group_count)
            .all(|(n, max)| *n <= max)
            && self.validate_bindings(&d.data, &d.source.layout)
            && d.data.readbacks.iter().all(|b| {
                self.valid_range(&b.buffer, b.offset, b.size, 4) && b.size.is_multiple_of(4)
            })
    }
    fn validate_bindings(&self, data: &DispatchData, layout: &super::ComputeLayout) -> bool {
        let limits = self.device.limits();
        data.bindings.len() == layout.bindings().len()
            && data.bindings.iter().zip(layout.bindings()).all(|(b, d)| {
                let (alignment, maximum) = match d.kind {
                    BufferKind::Uniform => (
                        limits.min_uniform_buffer_offset_alignment,
                        limits.max_uniform_buffer_range,
                    ),
                    BufferKind::Storage => (
                        limits.min_storage_buffer_offset_alignment,
                        limits.max_storage_buffer_range,
                    ),
                };
                (b.set, b.binding) == (d.set, d.binding)
                    && self.valid_range(&b.buffer, b.offset, b.size, alignment.max(1))
                    && b.size >= d.min_size
                    && b.size <= u64::from(maximum)
            })
    }
    #[expect(
        clippy::result_large_err,
        reason = "rejection returns the complete unaccepted operation to the caller"
    )]
    pub fn try_push(&mut self, op: ComputeOp) -> std::result::Result<OperationId, OpRejected> {
        let reject = if self.closed {
            Some(OpRejectReason::Closed)
        } else if self.next_id.is_none() {
            Some(OpRejectReason::IdsExhausted)
        } else if matches!(&op,ComputeOp::Dispatch(d) if !self.validate(d)) {
            Some(OpRejectReason::InvalidInput)
        } else {
            None
        };
        if let Some(reason) = reject {
            return Err(OpRejected { reason, op });
        }
        let mut staging = Vec::new();
        if let ComputeOp::Dispatch(d) = &op {
            for range in &d.data.readbacks {
                match Allocation::new(
                    self.device.clone(),
                    range.size,
                    vk::BufferUsageFlags::TRANSFER_DST,
                ) {
                    Ok(allocation) => staging.push(allocation),
                    Err(error) => {
                        return Err(OpRejected {
                            reason: match error {
                                Error::Vulkan(error) => OpRejectReason::Resource(error),
                                Error::Unsupported(reason) => OpRejectReason::Unsupported(reason),
                                _ => OpRejectReason::InvalidInput,
                            },
                            op,
                        });
                    }
                }
            }
        }
        let pending = match op {
            ComputeOp::CompletionPoint => Pending {
                ticket: None,
                data: None,
                staging,
            },
            ComputeOp::Dispatch(Dispatch { source, data }) => {
                match self.compiler.try_compile(source, Priority::Demand) {
                    Ok(ticket) => Pending {
                        ticket: Some(ticket),
                        data: Some(data),
                        staging,
                    },
                    Err(rejected) => {
                        return Err(OpRejected {
                            reason: OpRejectReason::Compiler(rejected.reason),
                            op: ComputeOp::Dispatch(Dispatch {
                                source: rejected.source,
                                data,
                            }),
                        });
                    }
                }
            }
        };
        let value = self.next_id.unwrap();
        self.next_id = value.checked_add(1);
        let id = OperationId(value);
        self.entries.push_back(Entry {
            id,
            state: State::Pending(pending),
            discard_result: false,
        });
        Ok(id)
    }
    fn check_queue(&self, queue: &Queue) -> Result<()> {
        if self.ordered_service.is_some() {
            return Err(Error::Unsupported(
                "ordered compute requires its native service",
            ));
        }
        if Arc::ptr_eq(&self.device, queue.device()) {
            Ok(())
        } else {
            Err(Error::InvalidComputeInput("foreign compute queue"))
        }
    }
    fn fail(&mut self, index: usize, error: Arc<Error>) {
        self.entries[index].state = State::Done(OperationStatus::Failed(error), vec![]);
        self.closed = true;
        self.cancel_pending();
        for entry in self.entries.iter_mut().skip(index + 1) {
            entry.discard_result = true;
        }
    }
    fn retire(&mut self, index: usize) {
        let State::Submitted(submission) = &mut self.entries[index].state else {
            unreachable!()
        };
        submission.completed = true;
        let staging = std::mem::take(&mut submission.staging);
        if self.entries[index].discard_result {
            self.entries[index].state = State::Done(OperationStatus::Cancelled, vec![]);
            return;
        }
        match staging
            .into_iter()
            .map(MappedReadback::new)
            .collect::<Result<Vec<_>>>()
        {
            Ok(mapped) => {
                self.entries[index].state = State::Done(OperationStatus::Complete, mapped)
            }
            Err(error) => self.fail(index, Arc::new(error)),
        }
    }
    /// Query fences and submit at most one ready operation. Never waits for
    /// compilation or GPU completion; unexpected fence errors preserve owners.
    pub fn poll(&mut self, queue: &mut Queue) -> Result<ComputeProgress> {
        self.check_queue(queue)?;
        let mut progress = ComputeProgress::default();
        for index in 0..self.entries.len() {
            let State::Submitted(submission) = &mut self.entries[index].state else {
                continue;
            };
            if progress.retired >= 4 {
                break;
            }
            match submission.ready() {
                Ok(false) => break,
                Ok(true) => {
                    self.retire(index);
                    progress.retired += 1;
                }
                Err(error) => {
                    if matches!(error, Error::Vulkan(vk::Result::ERROR_DEVICE_LOST)) {
                        for entry in &mut self.entries {
                            if let State::Submitted(s) = &mut entry.state {
                                s.completed = true;
                                entry.state = State::Done(
                                    OperationStatus::Failed(Arc::new(Error::Vulkan(
                                        vk::Result::ERROR_DEVICE_LOST,
                                    ))),
                                    vec![],
                                );
                            }
                        }
                    }
                    self.closed = true;
                    self.cancel_pending();
                    return Err(error);
                }
            }
        }
        if let Some((index, mut submission)) = self.prepare_next(&mut progress) {
            match submission.enqueue(queue) {
                Ok(()) => {
                    self.entries[index].state = State::Submitted(submission);
                    progress.submitted = 1;
                }
                Err(error) => self.fail(index, Arc::new(error)),
            }
        }
        progress.pending = self
            .entries
            .iter()
            .any(|e| !matches!(e.state, State::Done(_, _)));
        Ok(progress)
    }
    fn prepare_next(
        &mut self,
        progress: &mut ComputeProgress,
    ) -> Option<(usize, super::submission::Submission)> {
        let index = self
            .entries
            .iter()
            .position(|entry| matches!(entry.state, State::Pending(_)))?;
        let State::Pending(pending) = &self.entries[index].state else {
            unreachable!()
        };
        let shader = match pending.ticket.as_ref().map(CompileTicket::poll) {
            Some(ShaderStatus::Pending) => {
                progress.pending = true;
                return None;
            }
            Some(ShaderStatus::Failed(error)) => {
                self.fail(index, error);
                return None;
            }
            Some(ShaderStatus::Cancelled) => {
                self.closed = true;
                self.cancel_pending();
                return None;
            }
            Some(ShaderStatus::Ready(shader)) => Some(shader),
            None => None,
        };
        if let (Some(shader), Some(data)) = (&shader, &pending.data)
            && !self.validate_bindings(data, shader.layout())
        {
            self.fail(
                index,
                Arc::new(Error::InvalidComputeInput(
                    "compiled dispatch layout or range mismatch",
                )),
            );
            return None;
        }
        let State::Pending(pending) = std::mem::replace(
            &mut self.entries[index].state,
            State::Done(OperationStatus::Cancelled, vec![]),
        ) else {
            unreachable!()
        };
        Some((
            index,
            super::submission::Submission::capture(
                self.device.clone(),
                shader,
                pending.data,
                pending.staging,
            ),
        ))
    }
    /// Poll the existing scheduler through shared native admission. Ready work
    /// reserves output storage before admission; only the native owner records it.
    /// submitted counts FIFO admissions for this transport (zero or one).
    pub fn poll_ordered(&mut self, service: &crate::SubmissionService) -> Result<ComputeProgress> {
        self.check_service(service)?;
        let mut progress = ComputeProgress::default();
        for index in 0..self.entries.len() {
            let State::Ordered { request, retry } = &mut self.entries[index].state else {
                continue;
            };
            if progress.retired >= 4 {
                break;
            }
            if *retry {
                request.retry()?;
                *retry = false;
            }
            match request.try_results() {
                Ok(None) => break,
                Ok(Some(_)) => {
                    let status = if self.entries[index].discard_result {
                        OperationStatus::Cancelled
                    } else {
                        OperationStatus::Complete
                    };
                    let State::Ordered { request, .. } = std::mem::replace(
                        &mut self.entries[index].state,
                        State::Done(OperationStatus::Cancelled, vec![]),
                    ) else {
                        unreachable!()
                    };
                    self.entries[index].state = State::DoneOrdered(status, request);
                    progress.retired += 1;
                }
                Err(error) => {
                    if request.was_submitted() && !service.is_closed() {
                        *retry = true;
                        self.closed = true;
                        self.cancel_pending();
                        return Err(match error.as_ref() {
                            Error::Vulkan(result) => Error::Vulkan(*result),
                            _ => Error::Unsupported("ordered native compute completion failed"),
                        });
                    }
                    request.cancel();
                    self.fail(index, error);
                    progress.retired += 1;
                }
            }
        }
        if let Some((index, submission)) = self.prepare_next(&mut progress) {
            match service.try_submit_compute(submission) {
                Ok(request) => {
                    self.entries[index].state = State::Ordered {
                        request,
                        retry: false,
                    };
                    progress.submitted = 1;
                }
                Err(error) => self.fail(index, Arc::new(error)),
            }
        }
        progress.pending = self
            .entries
            .iter()
            .any(|entry| !matches!(entry.state, State::Done(_, _) | State::DoneOrdered(_, _)));
        Ok(progress)
    }
    fn check_service(&mut self, service: &crate::SubmissionService) -> Result<()> {
        if !Arc::ptr_eq(&self.device, service.device())
            || self
                .ordered_service
                .as_ref()
                .is_some_and(|selected| !selected.same_service(service))
            || self
                .entries
                .iter()
                .any(|entry| matches!(entry.state, State::Submitted(_)))
        {
            return Err(Error::Unsupported("foreign ordered compute service"));
        }
        if self.ordered_service.is_none() {
            self.ordered_service = Some(service.clone());
        }
        Ok(())
    }
    /// Drain the native service on its sole owner before this blocking teardown.
    /// This joins only the existing compiler and consumes retained completions.
    pub fn shutdown_ordered(&mut self, service: &crate::SubmissionService) -> Result<()> {
        self.check_service(service)?;
        self.close();
        self.compiler.shutdown();
        for index in 0..self.entries.len() {
            let State::Ordered { request, .. } = &self.entries[index].state else {
                continue;
            };
            let status = match request.wait() {
                Ok(_) if !self.entries[index].discard_result => OperationStatus::Complete,
                Ok(_) => OperationStatus::Cancelled,
                Err(error) => OperationStatus::Failed(error),
            };
            let State::Ordered { request, .. } = std::mem::replace(
                &mut self.entries[index].state,
                State::Done(OperationStatus::Cancelled, vec![]),
            ) else {
                unreachable!()
            };
            self.entries[index].state = State::DoneOrdered(status, request);
        }
        Ok(())
    }
    pub fn status(&self, id: OperationId) -> Option<OperationStatus> {
        self.entries
            .iter()
            .find(|e| e.id == id)
            .map(|e| match &e.state {
                State::Done(_, _) | State::DoneOrdered(_, _) if e.discard_result => {
                    OperationStatus::Cancelled
                }
                State::Done(status, _) | State::DoneOrdered(status, _) => status.clone(),
                _ => OperationStatus::Pending,
            })
    }
    /// Deliver the oldest retired result, releasing its slot and staging.
    /// Copies use ordinary Rust allocation semantics, including abort on OOM.
    pub fn take_completed(&mut self) -> Option<ComputeCompletion> {
        if !matches!(
            self.entries.front()?.state,
            State::Done(_, _) | State::DoneOrdered(_, _)
        ) {
            return None;
        }
        let entry = self.entries.pop_front().unwrap();
        let (mut status, readbacks) = match entry.state {
            State::Done(status, staging) => {
                let readbacks =
                    if matches!(status, OperationStatus::Complete) && !entry.discard_result {
                        staging
                            .into_iter()
                            .map(MappedReadback::into_bytes)
                            .collect()
                    } else {
                        vec![]
                    };
                (status, readbacks)
            }
            State::DoneOrdered(status, request) => {
                let readbacks =
                    if matches!(status, OperationStatus::Complete) && !entry.discard_result {
                        request
                            .try_results()
                            .ok()
                            .flatten()
                            .unwrap()
                            .readbacks
                            .iter()
                            .map(|bytes| bytes.clone().into_boxed_slice())
                            .collect()
                    } else {
                        vec![]
                    };
                (status, readbacks)
            }
            _ => unreachable!(),
        };
        if entry.discard_result {
            status = OperationStatus::Cancelled;
        }
        Some(ComputeCompletion {
            id: entry.id,
            status,
            readbacks,
        })
    }
    /// Cancel unsubmitted work. Cancelling any operation closes admission so a
    /// later completion point cannot cross that cancelled dependency.
    pub fn cancel_pending(&mut self) {
        for entry in &mut self.entries {
            if let State::Ordered { request, .. } = &entry.state
                && !request.was_submitted()
            {
                request.cancel();
                self.closed = true;
            }
            if matches!(entry.state, State::Pending(_)) {
                self.closed = true;
                entry.state = State::Done(OperationStatus::Cancelled, vec![]);
            }
        }
    }
    pub fn close(&mut self) {
        self.closed = true;
        self.cancel_pending();
        self.compiler.close();
    }
    /// Blocking teardown: join compilers and wait for submitted fences.
    /// Unexpected wait errors leave the affected submission owned for retry.
    pub fn shutdown(&mut self, queue: &mut Queue) -> Result<()> {
        self.check_queue(queue)?;
        self.close();
        self.compiler.shutdown();
        for index in 0..self.entries.len() {
            let State::Submitted(s) = &mut self.entries[index].state else {
                continue;
            };
            match s.wait() {
                Ok(()) => self.retire(index),
                Err(Error::Vulkan(vk::Result::ERROR_DEVICE_LOST)) => {
                    s.completed = true;
                    self.fail(
                        index,
                        Arc::new(Error::Vulkan(vk::Result::ERROR_DEVICE_LOST)),
                    );
                }
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
    #[cfg(feature = "fault-injection")]
    pub(crate) fn submitted_shaders(&self) -> Vec<std::sync::Weak<super::ComputeShader>> {
        self.entries
            .iter()
            .filter_map(|e| {
                if let State::Submitted(s) = &e.state {
                    s.shader_weak()
                } else {
                    None
                }
            })
            .collect()
    }
    #[cfg(feature = "fault-injection")]
    pub(crate) fn set_last_id(&mut self) {
        self.next_id = Some(u64::MAX);
    }
    #[cfg(feature = "fault-injection")]
    pub(crate) fn ready_operations(&self) -> usize {
        self.entries.iter().filter(|e|matches!(&e.state,State::Pending(p) if p.ticket.as_ref().is_some_and(|t|matches!(t.poll(),ShaderStatus::Ready(_))))).count()
    }
}
impl Drop for ComputeConsumer {
    fn drop(&mut self) {
        self.close();
        self.compiler.shutdown();
    }
}
