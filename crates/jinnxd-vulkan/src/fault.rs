//! Deterministic errors at native-call boundaries for lifecycle regression tests.
use crate::{Error, Result};
use std::sync::atomic::{AtomicUsize, Ordering};
#[derive(Clone, Copy)]
#[repr(u8)]
pub enum FaultPoint {
    Swapchain = 1,
    ImageView = 2,
    Submit = 3,
    Present = 4,
    AcquireTimeout = 5,
    AcquireOutOfDate = 6,
    UploadWait = 7,
    RenderWait = 9,
    PresentWait = 10,
    PresentOutOfDate = 11,
    PresentSurfaceLost = 12,
    RenderNotReady = 13,
    ComputeDescriptor = 15,
    ComputeRecord = 16,
    ComputeSubmit = 17,
    ComputePoll = 18,
    ComputeReadback = 19,
    ComputeDiagnosticPanic = 20,
    ComputeDiagnosticWrite = 21,
    SamplerCreate = 22,
    ComputeOutputPreparation = 26,
    ImageCreate = 28,
    UnormSurface = 29,
    SrgbSurface = 30,
    MemoryAllocate = 31,
    MemoryMap = 32,
    BufferBind = 33,
    /// Trusted helper program preparation on a compiler worker.
    TrustedProgram = 34,
    /// Compute shader creation after an optional worker gate.
    ComputeShaderCreate = 37,
    /// A memory block allocation is refused as larger than its heap.
    HeapTooSmall = 39,
    /// The ASTC conversion scratch cannot grow.
    AstcScratch = 40,
    /// An ASTC conversion on the CPU cannot allocate its texels.
    AstcCpuConversion = 41,
}
static NEXT: [AtomicUsize; 42] = [const { AtomicUsize::new(0) }; 42];
type PresentCheckpoint = Box<dyn FnOnce(bool) + Send>;
static BEFORE_PRESENT: std::sync::Mutex<Option<PresentCheckpoint>> = std::sync::Mutex::new(None);

/// Observe the real render fence immediately before QueuePresent. A test can
/// release a gated render here before entering a WSI driver that waits internally.
pub fn before_present_once(action: impl FnOnce(bool) + Send + 'static) {
    let mut next = BEFORE_PRESENT.lock().unwrap();
    assert!(next.is_none());
    *next = Some(Box::new(action));
}
pub(crate) fn present_checkpoint(device: &Device, render: vk::Fence) -> Result<()> {
    let action = BEFORE_PRESENT.lock().unwrap().take();
    if let Some(action) = action {
        action(unsafe { device.raw.get_fence_status(render) }?);
    }
    Ok(())
}

pub(crate) fn render_submit_checkpoint() -> Result<()> {
    check(FaultPoint::Submit)
}

/// Creates an actual device without sparse binding or aliased sparse residency.
pub fn device_without_sparse_buffers(
    instance: &Arc<crate::Instance>,
) -> Result<(Arc<crate::Device>, crate::Queue)> {
    crate::Device::headless_without_sparse_buffers(instance)
}

/// Creates a Vulkan 1.3 device without the legacy unformatted storage-image features.
/// Shader capability reports remain unchanged.
pub fn device_without_legacy_storage_image_features(
    instance: &Arc<crate::Instance>,
) -> Result<(Arc<crate::Device>, crate::Queue)> {
    crate::Device::headless_without_legacy_storage_image_features(instance)
}

/// Disables selected logical graphics features and reports the matching shader host policy.
pub fn device_for_graphics_transforms(
    instance: &Arc<crate::Instance>,
    vertex_store_and_atomics: bool,
    geometry_shaders: bool,
    layer_vertex_tessellation: bool,
) -> Result<(Arc<crate::Device>, crate::Queue)> {
    crate::Device::headless_for_graphics_transform_tests(
        instance,
        vertex_store_and_atomics,
        geometry_shaders,
        layer_vertex_tessellation,
    )
}

/// Creates an actual device without transform feedback or primitives
/// generated queries.
pub fn device_without_feedback_and_primitive_queries(
    instance: &Arc<crate::Instance>,
) -> Result<(Arc<crate::Device>, crate::Queue)> {
    crate::Device::headless_without_feedback_and_primitive_queries(instance)
}

/// Creates an actual device without optional sampler features or extensions.
pub fn device_without_optional_sampler_features(
    instance: &Arc<crate::Instance>,
) -> Result<(Arc<crate::Device>, crate::Queue)> {
    crate::Device::headless_without_optional_sampler_features(instance)
}

/// Creates an actual device without either optional 4444 image format feature.
pub fn device_without_image_4444_formats(
    instance: &Arc<crate::Instance>,
) -> Result<(Arc<crate::Device>, crate::Queue)> {
    crate::Device::headless_without_image_4444_formats(instance)
}

pub fn fail_once(point: FaultPoint) {
    fail_times(point, 1);
}
pub fn fail_times(point: FaultPoint, count: usize) {
    NEXT[point as usize].store(count, Ordering::SeqCst);
}
pub(crate) fn take(point: FaultPoint) -> bool {
    NEXT[point as usize]
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
        .is_ok()
}
pub(crate) fn check(point: FaultPoint) -> Result<()> {
    if take(point) {
        Err(Error::Vulkan(ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY))
    } else {
        Ok(())
    }
}

// A real GPU wait controlled by the test, rather than a fabricated fence state.
// Its timeline semaphore is retained by the same owner as the submitted commands.
use crate::Device;
use ash::vk;
use std::sync::{Arc, Mutex};
pub struct SubmissionGate {
    device: Arc<Device>,
    semaphore: vk::Semaphore,
    drops: Arc<AtomicUsize>,
}
static GATE: Mutex<Vec<Arc<SubmissionGate>>> = Mutex::new(Vec::new());
impl SubmissionGate {
    pub fn new(device: Arc<Device>, drops: Arc<AtomicUsize>) -> Result<Arc<Self>> {
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let semaphore = unsafe {
            device.raw.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                None,
            )
        }?;
        Ok(Arc::new(Self {
            device,
            semaphore,
            drops,
        }))
    }
    pub fn arm(self: &Arc<Self>) {
        let mut next = GATE.lock().unwrap();
        assert!(
            !next
                .iter()
                .any(|gate| Arc::ptr_eq(&gate.device, &self.device))
        );
        next.push(self.clone());
    }
    pub fn release(&self) {
        unsafe {
            self.device.raw.signal_semaphore(
                &vk::SemaphoreSignalInfo::default()
                    .semaphore(self.semaphore)
                    .value(1),
            )
        }
        .unwrap();
    }
}
impl Drop for SubmissionGate {
    fn drop(&mut self) {
        unsafe { self.device.raw.destroy_semaphore(self.semaphore, None) };
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}
pub(crate) unsafe fn submit(
    queue: &crate::Queue,
    info: &vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> Result<Option<Arc<SubmissionGate>>> {
    unsafe { submit_impl(queue, None, info, fence) }
}
pub(crate) unsafe fn submit_render(
    queue: &crate::Queue,
    command: vk::CommandBuffer,
    fence: Arc<crate::resources::Fence>,
) -> Result<Option<Arc<SubmissionGate>>> {
    let buffers = [command];
    let info = vk::SubmitInfo::default().command_buffers(&buffers);
    unsafe { submit_impl(queue, Some((command, fence.clone())), &info, fence.handle) }
}
/// `info` with the wait of `binding`, which it must not already carry.
fn with_binding_wait<'a>(
    info: vk::SubmitInfo<'a>,
    binding: &'a Option<crate::device::TimelineWait>,
    semaphores: &'a mut Vec<vk::Semaphore>,
    values: &'a mut Vec<u64>,
    timeline: &'a mut vk::TimelineSemaphoreSubmitInfo<'a>,
) -> vk::SubmitInfo<'a> {
    const STAGES: [vk::PipelineStageFlags; 1] = [vk::PipelineStageFlags::ALL_COMMANDS];
    let Some(binding) = binding else {
        return info;
    };
    semaphores.push(binding.semaphore);
    values.push(binding.value);
    *timeline = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(values);
    info.wait_semaphores(semaphores)
        .wait_dst_stage_mask(&STAGES)
        .push_next(timeline)
}
unsafe fn submit_impl(
    queue: &crate::Queue,
    asynchronous: Option<(vk::CommandBuffer, Arc<crate::resources::Fence>)>,
    info: &vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> Result<Option<Arc<SubmissionGate>>> {
    // Render submissions follow the queue's sparse binds; the others carry
    // their own waits.
    let binding = asynchronous.as_ref().and_then(|_| queue.binding_wait());
    if let Some(gate) = query_gate::take_after_gate(queue.device()) {
        let waits = [gate.semaphore];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let values = [1];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
        let tail = vk::SubmitInfo::default()
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)
            .push_next(&mut timeline);
        let submit = |native_queue, infos: &[vk::SubmitInfo<'_>]| -> Result<()> {
            unsafe {
                queue
                    .device
                    .raw
                    .queue_submit(native_queue, infos, vk::Fence::null())
            }?;
            if let Err(error) =
                unsafe { queue.device.raw.queue_submit(native_queue, &[tail], fence) }
            {
                // Test-only partial enqueue failure retains the first commands
                // until execution finishes.
                let _ = unsafe { queue.device.raw.queue_wait_idle(native_queue) };
                return Err(error.into());
            }
            Ok(())
        };
        let (mut semaphores, mut values) = (Vec::new(), Vec::new());
        let mut binding_timeline = vk::TimelineSemaphoreSubmitInfo::default();
        let info = with_binding_wait(
            *info,
            &binding,
            &mut semaphores,
            &mut values,
            &mut binding_timeline,
        );
        submit(*queue.lock(), &[info])?;
        return Ok(Some(gate));
    }
    let gate = {
        let mut gates = GATE.lock().unwrap();
        gates
            .iter()
            .position(|gate| Arc::ptr_eq(&queue.device, &gate.device))
            .map(|index| gates.swap_remove(index))
    };
    let Some(gate) = gate else {
        if let Some((command, retained_fence)) = asynchronous {
            queue.submit_buffer(command, retained_fence, 0)?;
        } else {
            unsafe {
                queue
                    .device
                    .raw
                    .queue_submit(*queue.lock(), &[*info], fence)
            }?;
        }
        return Ok(None);
    };
    assert!(Arc::ptr_eq(&queue.device, &gate.device));
    let (mut waits, mut stages) = if info.wait_semaphore_count == 0 {
        (vec![], vec![])
    } else {
        unsafe {
            (
                std::slice::from_raw_parts(
                    info.p_wait_semaphores,
                    info.wait_semaphore_count as usize,
                )
                .to_vec(),
                std::slice::from_raw_parts(
                    info.p_wait_dst_stage_mask,
                    info.wait_semaphore_count as usize,
                )
                .to_vec(),
            )
        }
    };
    let mut values = vec![0; waits.len()];
    if let Some(binding) = binding {
        waits.push(binding.semaphore);
        stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
        values.push(binding.value);
    }
    waits.push(gate.semaphore);
    stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
    values.push(1);
    let signals = vec![0; info.signal_semaphore_count as usize];
    let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
        .wait_semaphore_values(&values)
        .signal_semaphore_values(&signals);
    let info = (*info)
        .wait_semaphores(&waits)
        .wait_dst_stage_mask(&stages)
        .push_next(&mut timeline);
    unsafe { queue.device.raw.queue_submit(*queue.lock(), &[info], fence) }?;
    Ok(Some(gate))
}

pub fn remaining(point: FaultPoint) -> usize {
    NEXT[point as usize].load(Ordering::SeqCst)
}

pub use crate::compute::native::checks::{
    ComputeCleanupReport, ComputeDiagnosticReport, compute_diagnostic_cleanup,
    compute_failure_cleanup,
};

pub fn compute_native_calls() -> usize {
    COMPUTE_CREATIONS.load(Ordering::SeqCst)
}
static COMPUTE_CREATIONS: AtomicUsize = AtomicUsize::new(0);
pub(crate) fn compute_created() {
    COMPUTE_CREATIONS.fetch_add(1, Ordering::SeqCst);
}
pub fn consumer_exhaust_ids(c: &mut crate::compute::ComputeConsumer) {
    c.set_last_id();
}
pub fn consumer_ready_operations(c: &crate::compute::ComputeConsumer) -> usize {
    c.ready_operations()
}

struct BuildState {
    state: Mutex<BuildProgress>,
    changed: std::sync::Condvar,
    translation: bool,
}
#[derive(Default)]
struct BuildProgress {
    threads: Vec<std::thread::ThreadId>,
    layouts: Vec<crate::compute::ComputeLayout>,
    released: [bool; 2],
    finished: [bool; 2],
    /// Set when the session that runs the gated compiles starts its teardown
    /// or returns: compiles that have not arrived can no longer arrive, so a
    /// wait for them fails.
    session_ended: bool,
}
static BUILD_GATE: Mutex<Option<Arc<BuildState>>> = Mutex::new(None);
/// Two independent worker gates at shader processing or the native-call wrapper.
/// Dropping the controller releases both,
/// including during a failed test, so worker shutdown cannot remain stranded.
pub struct ComputeBuildGate(Arc<BuildState>);
impl ComputeBuildGate {
    pub fn arm() -> Self {
        Self::at(false)
    }
    pub fn arm_translation() -> Self {
        Self::at(true)
    }
    fn at(translation: bool) -> Self {
        let inner = Arc::new(BuildState {
            state: Mutex::new(BuildProgress::default()),
            translation,
            changed: std::sync::Condvar::new(),
        });
        let mut active = BUILD_GATE.lock().unwrap();
        assert!(active.is_none());
        *active = Some(inner.clone());
        Self(inner)
    }
    /// Waits until `done` holds, or fails once the session that runs the
    /// gated compiles ended before it did.
    fn wait(&self, done: impl Fn(&BuildProgress) -> bool) {
        let state = self.0.state.lock().unwrap();
        let state = self
            .0
            .changed
            .wait_while(state, |state| !done(state) && !state.session_ended)
            .unwrap();
        let reached = done(&state);
        // Unlocked before the panic, so dropping the gate can release workers.
        drop(state);
        assert!(reached, "the session ended before the build gate's event");
    }
    pub fn layouts(&self) -> Vec<crate::compute::ComputeLayout> {
        self.0.state.lock().unwrap().layouts.clone()
    }
    pub fn wait_entered(&self, count: usize) {
        self.wait(|s| s.threads.len() >= count);
    }
    pub fn wait_finished(&self, index: usize) {
        self.wait(|s| s.finished[index]);
    }
    pub fn release(&self, index: usize) {
        self.0.state.lock().unwrap().released[index] = true;
        self.0.changed.notify_all();
    }
}
impl Drop for ComputeBuildGate {
    fn drop(&mut self) {
        // Disarm before waking arrivals: a released worker can immediately enter
        // another build, which belongs outside this controller's lifetime.
        BUILD_GATE.lock().unwrap().take();
        self.0.state.lock().unwrap().released = [true; 2];
        self.0.changed.notify_all();
    }
}
pub(crate) struct BuildArrival(Arc<BuildState>, usize);
impl Drop for BuildArrival {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().finished[self.1] = true;
        self.0.changed.notify_all();
    }
}
/// Fails the armed build gate's waits that have not completed, because the
/// session that runs the gated compiles started its teardown or returned.
pub fn build_gate_session_ended() {
    let Some(inner) = BUILD_GATE.lock().unwrap().clone() else {
        return;
    };
    inner.state.lock().unwrap().session_ended = true;
    inner.changed.notify_all();
}
pub(crate) fn compute_build_arrive(layout: &crate::compute::ComputeLayout) -> Option<BuildArrival> {
    compute_arrive(false, Some(layout))
}
pub(crate) fn compute_translation_arrive(
    layout: &crate::compute::ComputeLayout,
) -> Option<BuildArrival> {
    compute_arrive(true, Some(layout))
}
pub(crate) fn program_build_arrive() -> Option<BuildArrival> {
    compute_arrive(false, None)
}
fn compute_arrive(
    translation: bool,
    layout: Option<&crate::compute::ComputeLayout>,
) -> Option<BuildArrival> {
    let inner = BUILD_GATE.lock().unwrap().clone()?;
    if inner.translation != translation {
        return None;
    }
    let mut state = inner.state.lock().unwrap();
    let index = state.threads.len();
    if index >= 2 {
        return None;
    }
    let thread = std::thread::current().id();
    if state.threads.contains(&thread) {
        return None;
    }
    state.threads.push(thread);
    if let Some(layout) = layout {
        state.layouts.push(layout.clone());
    }
    inner.changed.notify_all();
    while !state.released[index] {
        state = inner.changed.wait(state).unwrap();
    }
    drop(state);
    Some(BuildArrival(inner, index))
}

static COMPUTE_CREATED: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static COMPUTE_DESTROYED: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
/// Command pools, descriptor pools and fences, respectively. Native tests run
/// serially on one presentation Device and compare each scenario's deltas.
pub fn compute_submission_counts() -> ([usize; 3], [usize; 3]) {
    (
        std::array::from_fn(|i| COMPUTE_CREATED[i].load(Ordering::SeqCst)),
        std::array::from_fn(|i| COMPUTE_DESTROYED[i].load(Ordering::SeqCst)),
    )
}
pub(crate) fn compute_submission_created(kind: usize) {
    COMPUTE_CREATED[kind].fetch_add(1, Ordering::SeqCst);
}
pub(crate) fn compute_submission_destroyed(kind: usize) {
    COMPUTE_DESTROYED[kind].fetch_add(1, Ordering::SeqCst);
}

pub fn consumer_submitted_shaders(
    c: &crate::compute::ComputeConsumer,
) -> Vec<std::sync::Weak<crate::compute::ComputeShader>> {
    c.submitted_shaders()
}
static COMPOSITOR_SHADER_CREATIONS: AtomicUsize = AtomicUsize::new(0);
pub(crate) fn compositor_shader_creation() {
    COMPOSITOR_SHADER_CREATIONS.fetch_add(1, Ordering::SeqCst);
}
/// Counts driver shader creation calls for fixed presentation shaders.
pub fn compositor_shader_creations() -> usize {
    COMPOSITOR_SHADER_CREATIONS.load(Ordering::SeqCst)
}

mod query_gate;
pub use query_gate::QueryCopyGate;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_gate_counts_distinct_reentrant_workers() {
        let gate = ComputeBuildGate::arm();
        let first = std::thread::spawn(|| {
            drop(program_build_arrive().unwrap());
            assert!(program_build_arrive().is_none());
        });
        gate.wait_entered(1);
        gate.release(0);
        first.join().unwrap();
        let second = std::thread::spawn(|| drop(program_build_arrive().unwrap()));
        gate.wait_entered(2);
        gate.release(1);
        second.join().unwrap();
        gate.wait_finished(1);
    }
}
