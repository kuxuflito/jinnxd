#[path = "support/compute.rs"]
mod support;
use jinnxd_vulkan::{
    Device, Presenter,
    compute::*,
    fault::{self, FaultPoint, SubmissionGate},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use jinnxd_host::compute_probe::source;
fn dispatch(buffer: &Arc<ComputeBuffer>, add: bool) -> ComputeOp {
    ComputeOp::Dispatch(
        Dispatch::new(
            source(add),
            [64, 1, 1],
            vec![BufferBinding {
                set: 0,
                binding: 0,
                buffer: buffer.clone(),
                offset: 0,
                size: 256,
            }],
            vec![ReadbackRange {
                buffer: buffer.clone(),
                offset: 0,
                size: 256,
            }],
        )
        .unwrap(),
    )
}
fn drain(
    c: &mut ComputeConsumer,
    _p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    count: usize,
) -> Vec<ComputeCompletion> {
    let end = Instant::now() + Duration::from_secs(20);
    let mut results = Vec::new();
    while results.len() < count {
        c.poll(queue).unwrap();
        while let Some(result) = c.take_completed() {
            results.push(result);
        }
        assert!(Instant::now() < end, "consumer completion watchdog");
        std::thread::yield_now();
    }
    results
}
fn values(result: &ComputeCompletion) -> Vec<u32> {
    assert!(
        matches!(result.status, OperationStatus::Complete),
        "{:?}",
        result.status
    );
    result.readbacks[0]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn readback_preserves_submission_version(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    let mut c = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    let a = c.try_push(dispatch(&buffer, false)).unwrap();
    let b = c.try_push(dispatch(&buffer, true)).unwrap();
    let marker = c.try_push(ComputeOp::CompletionPoint).unwrap();
    let r = drain(&mut c, p, queue, 3);
    assert_eq!(r.iter().map(|r| r.id).collect::<Vec<_>>(), [a, b, marker]);
    assert_eq!(
        values(&r[0]),
        (0..64).map(|i| 3 * i + 7).collect::<Vec<_>>()
    );
    assert_eq!(
        values(&r[1]),
        (0..64).map(|i| 3 * i + 18).collect::<Vec<_>>()
    );
    assert!(matches!(r[2].status, OperationStatus::Complete));
    assert!(c.status(a).is_none());
    c.shutdown(queue).unwrap();
}
fn duplicate_shader_two_dispatches(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    let before = fault::compute_native_calls();
    let mut c = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    let a = c.try_push(dispatch(&buffer, true)).unwrap();
    let b = c.try_push(dispatch(&buffer, true)).unwrap();
    let r = drain(&mut c, p, queue, 2);
    assert_eq!([r[0].id, r[1].id], [a, b]);
    assert_eq!(values(&r[0]), vec![11; 64]);
    assert_eq!(values(&r[1]), vec![22; 64]);
    assert_eq!(fault::compute_native_calls() - before, 1);
}
fn foreign_buffer_rejected(
    _p: &mut Presenter<'_>,
    _queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    let mut a = ComputeConsumer::new(device.clone(), CompileLimits::default()).unwrap();
    let mut b = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let buffer = a.create_buffer(&[0; 256]).unwrap();
    let err = b.try_push(dispatch(&buffer, false)).unwrap_err();
    assert_eq!(err.reason, OpRejectReason::InvalidInput);
    assert_eq!(Arc::strong_count(&buffer), 3);
}
fn cancel_does_not_release_submitted_owners(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    retained_after_error(p, queue, device, false);
}
fn fence_error_keeps_owners(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    retained_after_error(p, queue, device, true);
}
struct ReleaseGate(Arc<SubmissionGate>);
impl Drop for ReleaseGate {
    fn drop(&mut self) {
        self.0.release();
    }
}
fn retained_after_error(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
    inject: bool,
) {
    let before = fault::compute_submission_counts();
    let mut c = ComputeConsumer::new(
        device.clone(),
        CompileLimits {
            max_cached_shaders: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    let weak = Arc::downgrade(&buffer);
    let id = c.try_push(dispatch(&buffer, false)).unwrap();
    drop(buffer);
    let drops = Arc::new(AtomicUsize::new(0));
    let gate = SubmissionGate::new(device, drops.clone()).unwrap();
    gate.arm();
    let release_on_drop = ReleaseGate(gate.clone());
    let end = Instant::now() + Duration::from_secs(20);
    while c.poll(queue).unwrap().submitted == 0 {
        assert!(Instant::now() < end);
        std::thread::yield_now();
    }
    let shader = fault::consumer_submitted_shaders(&c).pop().unwrap();
    let buffer = weak.upgrade().unwrap();
    let b = c.try_push(dispatch(&buffer, true)).unwrap();
    drop(buffer);
    while fault::consumer_ready_operations(&c) != 1 {
        assert!(Instant::now() < end);
        std::thread::yield_now();
    }
    let marker = c.try_push(ComputeOp::CompletionPoint).unwrap();
    c.cancel_pending();
    c.close();
    if inject {
        fault::fail_once(FaultPoint::ComputePoll);
        assert!(c.poll(queue).is_err());
    }
    assert!(weak.upgrade().is_some());
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert!(c.take_completed().is_none());
    assert!(matches!(c.status(id), Some(OperationStatus::Pending)));
    assert!(shader.upgrade().is_some());
    let held = fault::compute_submission_counts();
    assert_eq!(
        held.1, before.1,
        "no native owners destroyed while GPU gate is held"
    );
    for i in 0..3 {
        assert_eq!(held.0[i] - before.0[i], 1);
    }
    drop(release_on_drop);
    drop(gate);
    let r = drain(&mut c, p, queue, 3);
    assert_eq!([r[0].id, r[1].id, r[2].id], [id, b, marker]);
    assert_eq!(
        values(&r[0]),
        (0..64).map(|i| 3 * i + 7).collect::<Vec<_>>()
    );
    assert!(matches!(r[1].status, OperationStatus::Cancelled));
    assert!(matches!(r[2].status, OperationStatus::Cancelled));
    assert!(shader.upgrade().is_none());
    let after = fault::compute_submission_counts();
    for i in 0..3 {
        assert_eq!(after.0[i] - before.0[i], after.1[i] - before.1[i]);
    }
    assert!(weak.upgrade().is_none());
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}
fn later_ready_does_not_pass_head_or_marker(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    let mut c = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    let gate = fault::ComputeBuildGate::arm();
    let a = c.try_push(dispatch(&buffer, false)).unwrap();
    gate.wait_entered(1);
    let b = c.try_push(dispatch(&buffer, true)).unwrap();
    gate.wait_entered(2);
    gate.release(1);
    gate.wait_finished(1);
    let end = Instant::now() + Duration::from_secs(20);
    while fault::consumer_ready_operations(&c) != 1 {
        assert!(Instant::now() < end);
        std::thread::yield_now();
    }
    let marker = c.try_push(ComputeOp::CompletionPoint).unwrap();
    let native_before = fault::compute_native_calls();
    let submissions_before = fault::compute_submission_counts();
    for _ in 0..20 {
        let progress = c.poll(queue).unwrap();
        assert_eq!(progress.submitted, 0);
        assert!(c.take_completed().is_none());
        assert!(matches!(c.status(marker), Some(OperationStatus::Pending)));
    }
    assert_eq!(fault::compute_native_calls(), native_before);
    assert_eq!(fault::compute_submission_counts(), submissions_before);
    gate.release(0);
    let r = drain(&mut c, p, queue, 3);
    assert_eq!(r.iter().map(|r| r.id).collect::<Vec<_>>(), [a, b, marker]);
    assert_eq!(
        values(&r[1]),
        (0..64).map(|i| 3 * i + 18).collect::<Vec<_>>()
    );
}
fn readback_failure_prevents_marker_success(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    let mut c = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    let id = c.try_push(dispatch(&buffer, false)).unwrap();
    let marker = c.try_push(ComputeOp::CompletionPoint).unwrap();
    fault::fail_once(FaultPoint::ComputeReadback);
    let end = Instant::now() + Duration::from_secs(20);
    while matches!(c.status(id), Some(OperationStatus::Pending)) {
        c.poll(queue).unwrap();
        assert!(
            !matches!(c.status(marker), Some(OperationStatus::Complete)),
            "marker success crossed unresolved readback failure"
        );
        assert!(Instant::now() < end);
        std::thread::yield_now();
    }
    assert!(matches!(c.status(id), Some(OperationStatus::Failed(_))));
    let r = drain(&mut c, p, queue, 2);
    assert!(matches!(r[0].status, OperationStatus::Failed(_)));
    assert!(matches!(r[1].status, OperationStatus::Cancelled));
}
fn cancellation_closes_the_ordered_stream(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    let mut c = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let id = c.try_push(ComputeOp::CompletionPoint).unwrap();
    c.cancel_pending();
    assert!(matches!(c.status(id), Some(OperationStatus::Cancelled)));
    assert_eq!(
        c.try_push(ComputeOp::CompletionPoint).unwrap_err().reason,
        OpRejectReason::Closed
    );
    drain(&mut c, p, queue, 1);
}
fn native_faults_release_unsubmitted_owners(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    for point in [
        FaultPoint::ComputeDescriptor,
        FaultPoint::ComputeRecord,
        FaultPoint::ComputeSubmit,
    ] {
        let before = fault::compute_submission_counts();
        let mut c = ComputeConsumer::new(device.clone(), CompileLimits::default()).unwrap();
        let buffer = c.create_buffer(&[0; 256]).unwrap();
        c.try_push(dispatch(&buffer, false)).unwrap();
        c.try_push(ComputeOp::CompletionPoint).unwrap();
        drop(buffer);
        fault::fail_once(point);
        let r = drain(&mut c, p, queue, 2);
        assert!(
            matches!(&r[0].status,OperationStatus::Failed(error) if matches!(**error,jinnxd_vulkan::Error::Vulkan(ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY)))
        );
        assert!(matches!(r[1].status, OperationStatus::Cancelled));
        assert_eq!(fault::remaining(point), 0);
        let after = fault::compute_submission_counts();
        for i in 0..3 {
            assert_eq!(after.0[i] - before.0[i], after.1[i] - before.1[i]);
        }
        assert_eq!(after.0[0] - before.0[0], 1);
        assert_eq!(after.0[2] - before.0[2], 1);
        c.shutdown(queue).unwrap();
    }
    let mut c = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    fault::fail_once(FaultPoint::BufferBind);
    assert!(matches!(
        c.create_buffer(&[0; 256]),
        Err(jinnxd_vulkan::Error::Vulkan(
            ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY
        ))
    ));
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    fault::fail_once(FaultPoint::BufferBind);
    let rejected = c.try_push(dispatch(&buffer, false)).unwrap_err();
    assert_eq!(
        rejected.reason,
        OpRejectReason::Resource(ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY)
    );
    c.try_push(rejected.op).unwrap();
    assert_eq!(
        values(&drain(&mut c, p, queue, 1)[0]),
        (0..64).map(|i| 3 * i + 7).collect::<Vec<_>>()
    );
}
fn invalid_ranges_groups_and_exhausted_ids(
    p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    let mut c = ComputeConsumer::new(device.clone(), CompileLimits::default()).unwrap();
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    let alignment = device.limits().min_storage_buffer_offset_alignment.max(1);
    let overflowing_offset = u64::MAX - (u64::MAX % alignment);
    for (offset, size) in [
        (overflowing_offset, alignment + 4),
        (256, 4),
        (0, 260),
        (1, 4),
    ] {
        let op = ComputeOp::Dispatch(
            Dispatch::new(
                source(false),
                [1; 3],
                vec![BufferBinding {
                    set: 0,
                    binding: 0,
                    buffer: buffer.clone(),
                    offset,
                    size,
                }],
                vec![],
            )
            .unwrap(),
        );
        assert_eq!(
            c.try_push(op).unwrap_err().reason,
            OpRejectReason::InvalidInput
        );
    }
    assert!(Dispatch::new(source(false), [1; 3], vec![], vec![]).is_err());
    // Only an axis whose limit is below u32::MAX has a count above the limit.
    let limits = device.limits().max_compute_work_group_count;
    for (axis, limit) in limits.into_iter().enumerate() {
        let Some(over_limit) = limit.checked_add(1) else {
            continue;
        };
        let mut invalid_group = [1; 3];
        invalid_group[axis] = over_limit;
        let op = ComputeOp::Dispatch(
            Dispatch::new(
                source(false),
                invalid_group,
                vec![BufferBinding {
                    set: 0,
                    binding: 0,
                    buffer: buffer.clone(),
                    offset: 0,
                    size: 256,
                }],
                vec![],
            )
            .unwrap(),
        );
        assert_eq!(
            c.try_push(op).unwrap_err().reason,
            OpRejectReason::InvalidInput
        );
    }
    let op = ComputeOp::Dispatch(
        Dispatch::new(
            source(false),
            [0, 1, 1],
            vec![BufferBinding {
                set: 0,
                binding: 0,
                buffer: buffer.clone(),
                offset: 0,
                size: 256,
            }],
            vec![ReadbackRange {
                buffer: buffer.clone(),
                offset: 0,
                size: 256,
            }],
        )
        .unwrap(),
    );
    c.try_push(op).unwrap();
    assert_eq!(values(&drain(&mut c, p, queue, 1)[0]), vec![0; 64]);
    fault::consumer_exhaust_ids(&mut c);
    c.try_push(ComputeOp::CompletionPoint).unwrap();
    assert_eq!(
        c.try_push(ComputeOp::CompletionPoint).unwrap_err().reason,
        OpRejectReason::IdsExhausted
    );
    drain(&mut c, p, queue, 1);
}
fn drop_waits_for_submitted_work(
    _p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    let mut c = ComputeConsumer::new(device.clone(), CompileLimits::default()).unwrap();
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    let weak = Arc::downgrade(&buffer);
    c.try_push(dispatch(&buffer, false)).unwrap();
    drop(buffer);
    let gate = SubmissionGate::new(device, Arc::new(AtomicUsize::new(0))).unwrap();
    gate.arm();
    let release = ReleaseGate(gate);
    let end = Instant::now() + Duration::from_secs(20);
    while c.poll(queue).unwrap().submitted == 0 {
        assert!(Instant::now() < end);
        std::thread::yield_now();
    }
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let thread = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        drop(c);
        done_tx.send(()).unwrap();
    });
    started_rx.recv_timeout(Duration::from_secs(20)).unwrap();
    assert!(matches!(
        done_rx.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Empty)
    ));
    assert!(weak.upgrade().is_some());
    drop(release);
    done_rx.recv_timeout(Duration::from_secs(20)).unwrap();
    thread.join().unwrap();
    assert!(weak.upgrade().is_none());
}
fn ordered_service_preserves_compute_output_and_completion_order(
    _p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    use jinnxd_vulkan::SubmissionService;
    let service = SubmissionService::new(device.clone());
    let mut c = ComputeConsumer::new(device.clone(), CompileLimits::default()).unwrap();
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    let first = c.try_push(dispatch(&buffer, false)).unwrap();
    let second = c.try_push(dispatch(&buffer, true)).unwrap();
    let marker = c.try_push(ComputeOp::CompletionPoint).unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while fault::consumer_ready_operations(&c) == 0 {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    let mut results = Vec::new();
    while results.len() != 3 {
        c.poll_ordered(&service).unwrap();
        service.poll(queue).unwrap();
        while let Some(result) = c.take_completed() {
            results.push(result);
        }
        assert!(Instant::now() < deadline);
    }
    assert_eq!(
        results.iter().map(|result| result.id).collect::<Vec<_>>(),
        [first, second, marker]
    );
    assert_eq!(
        values(&results[0]),
        (0..64).map(|i| 3 * i + 7).collect::<Vec<_>>()
    );
    assert_eq!(
        values(&results[1]),
        (0..64).map(|i| 3 * i + 18).collect::<Vec<_>>()
    );
    assert!(matches!(results[2].status, OperationStatus::Complete));
    let foreign = SubmissionService::new(device);
    assert!(c.poll_ordered(&foreign).is_err());
    assert!(
        c.poll(queue).is_err(),
        "ordered consumer regained a direct queue bypass"
    );
    service.shutdown(queue).unwrap();
    c.shutdown_ordered(&service).unwrap();
}

fn ordered_completion_error_retries_without_resubmission(
    _p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
    read_error: bool,
) {
    use jinnxd_vulkan::SubmissionService;
    let service = SubmissionService::new(device.clone());
    let mut c = ComputeConsumer::new(device.clone(), CompileLimits::default()).unwrap();
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    let weak = Arc::downgrade(&buffer);
    let first = c.try_push(dispatch(&buffer, false)).unwrap();
    let marker = c.try_push(ComputeOp::CompletionPoint).unwrap();
    drop(buffer);
    let gate = SubmissionGate::new(device, Arc::new(AtomicUsize::new(0))).unwrap();
    if !read_error {
        gate.arm();
    }
    let release = ReleaseGate(gate);
    let deadline = Instant::now() + Duration::from_secs(20);
    while c.poll_ordered(&service).unwrap().submitted == 0 {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    service.poll(queue).unwrap();
    let created = fault::compute_submission_counts().0;
    fault::fail_once(if read_error {
        FaultPoint::ComputeReadback
    } else {
        FaultPoint::ComputePoll
    });
    while service.poll(queue).is_ok() {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert!(c.poll_ordered(&service).is_err());
    assert!(weak.upgrade().is_some());
    assert!(c.take_completed().is_none());
    assert!(matches!(c.status(first), Some(OperationStatus::Pending)));
    drop(release);
    let mut results = Vec::new();
    while results.len() < 2 {
        c.poll_ordered(&service).unwrap();
        service.poll(queue).unwrap();
        while let Some(result) = c.take_completed() {
            results.push(result);
        }
        assert!(Instant::now() < deadline);
    }
    assert_eq!(
        results.iter().map(|result| result.id).collect::<Vec<_>>(),
        [first, marker]
    );
    assert_eq!(
        values(&results[0]),
        (0..64).map(|i| 3 * i + 7).collect::<Vec<_>>()
    );
    assert!(matches!(results[1].status, OperationStatus::Cancelled));
    assert_eq!(
        fault::compute_submission_counts().0,
        created,
        "successful native work was replayed"
    );
    assert!(weak.upgrade().is_none());
    service.shutdown(queue).unwrap();
    c.shutdown_ordered(&service).unwrap();
}
fn ordered_enqueue_failure_cancels_its_completion_marker(
    _p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    use jinnxd_vulkan::SubmissionService;
    let service = SubmissionService::new(device.clone());
    let mut c = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    let weak = Arc::downgrade(&buffer);
    let first = c.try_push(dispatch(&buffer, false)).unwrap();
    let marker = c.try_push(ComputeOp::CompletionPoint).unwrap();
    drop(buffer);
    let deadline = Instant::now() + Duration::from_secs(20);
    while c.poll_ordered(&service).unwrap().submitted == 0 {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    fault::fail_once(FaultPoint::ComputeSubmit);
    service.poll(queue).unwrap();
    c.poll_ordered(&service).unwrap();
    let results: Vec<_> = std::iter::from_fn(|| c.take_completed()).collect();
    assert_eq!(
        results.iter().map(|result| result.id).collect::<Vec<_>>(),
        [first, marker]
    );
    assert!(matches!(results[0].status, OperationStatus::Failed(_)));
    assert!(matches!(results[1].status, OperationStatus::Cancelled));
    assert!(
        weak.upgrade().is_some(),
        "failed capture released before owner cancellation"
    );
    while service.pending() {
        service.poll(queue).unwrap();
    }
    assert!(weak.upgrade().is_none());
    service.shutdown(queue).unwrap();
    c.shutdown_ordered(&service).unwrap();
}

fn ordered_output_preparation_failure_is_terminal(
    _p: &mut Presenter<'_>,
    queue: &mut jinnxd_vulkan::Queue,
    device: Arc<Device>,
) {
    use jinnxd_vulkan::SubmissionService;
    let service = SubmissionService::new(device.clone());
    let mut c = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let buffer = c.create_buffer(&[0; 256]).unwrap();
    let weak = Arc::downgrade(&buffer);
    let first = c.try_push(dispatch(&buffer, false)).unwrap();
    let marker = c.try_push(ComputeOp::CompletionPoint).unwrap();
    drop(buffer);
    let deadline = Instant::now() + Duration::from_secs(20);
    while fault::consumer_ready_operations(&c) == 0 {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    let before = fault::compute_submission_counts();
    fault::fail_once(FaultPoint::ComputeOutputPreparation);
    let progress = c.poll_ordered(&service).unwrap();
    let failed = matches!(c.status(first), Some(OperationStatus::Failed(_)));
    let cancelled = matches!(c.status(marker), Some(OperationStatus::Cancelled));
    service.shutdown(queue).unwrap();
    c.shutdown_ordered(&service).unwrap();
    assert!(failed, "output preparation failure remained pending");
    assert!(cancelled);
    assert!(!progress.pending);
    assert_eq!(progress.submitted, 0);
    assert_eq!(fault::compute_submission_counts(), before);
    assert!(weak.upgrade().is_none());
}
#[test]
#[ignore = "requires X11 and validation layers"]
fn native_ordered_ssbo_output() {
    support::with_presenter(|p, queue, d| {
        ordered_output_preparation_failure_is_terminal(p, queue, d.clone());
        ordered_service_preserves_compute_output_and_completion_order(p, queue, d.clone());
        ordered_completion_error_retries_without_resubmission(p, queue, d.clone(), false);
        ordered_completion_error_retries_without_resubmission(p, queue, d.clone(), true);
        ordered_enqueue_failure_cancels_its_completion_marker(p, queue, d.clone());
        drop_waits_for_submitted_work(p, queue, d.clone());
        native_faults_release_unsubmitted_owners(p, queue, d.clone());
        invalid_ranges_groups_and_exhausted_ids(p, queue, d.clone());
        readback_failure_prevents_marker_success(p, queue, d.clone());
        cancellation_closes_the_ordered_stream(p, queue, d.clone());
        readback_preserves_submission_version(p, queue, d.clone());
        duplicate_shader_two_dispatches(p, queue, d.clone());
        foreign_buffer_rejected(p, queue, d.clone());
        cancel_does_not_release_submitted_owners(p, queue, d.clone());
        fence_error_keeps_owners(p, queue, d.clone());
        later_ready_does_not_pass_head_or_marker(p, queue, d);
    });
}
