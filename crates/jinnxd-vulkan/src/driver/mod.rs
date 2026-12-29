//! The host graphics driver's own recording and submission. The driver's executor calls
//! `DriverRecorder` (`encode`), which sends each call with its arguments through the queue
//! (`queue`) to the recorder thread. That thread records the calls into parts: a main primary
//! command buffer and, when the part loads images, an upload command buffer before it
//! (`images`). Each epoch the executor hands over ends a part, and the recorder thread ends parts
//! inside an epoch where the GPU is about to run dry (`cut`). The submit thread submits each part
//! with its value on the driver's timeline (`parts`). Copies, clears and conversions of the
//! driver's images record through the renderer's helpers (`helpers`).
//!
//! The buffers, views, samplers and heaps the driver's commands use sit in tables (`objects`),
//! named by plain indices the executor allocates; each use stores the epoch of the part that
//! uses it, and a released object is dropped once that epoch completed.
//!
//! Each Vulkan object that needs external synchronization has one owner thread. The recorder
//! thread owns the command pool (allocating, beginning, recording and ending its command buffers,
//! and reusing them once their part completed), the descriptor set cache and its pools, and every
//! heap set once created: it alone writes, binds and destroys them. The submit thread holds the
//! queue only while it submits. The executor creates a heap's set from the heap's own pool before
//! it sends it, and samplers and the upload ring's buffers, which no other thread touches
//! meanwhile.
mod barrier;
mod blocks;
mod capture;
mod clear;
mod cut;
mod descriptor_buffer;
mod draw;
mod encode;
mod heap;
mod helpers;
mod image_copy;
mod image_operations;
mod images;
mod mesh_counts;
mod objects;
mod parts;
mod queue;
mod reports;
mod set_cache;
mod shading_rate;
mod sparse;
mod staging;
mod state;
mod task_stage;
mod topology;
mod transfer;
mod upload;
mod vertices;
pub use crate::graphics::{
    DispatchCommand, DrawCommand, Fsr3Config, Fsr3Images, Fsr3Parameters, rect_corners, texel_bytes,
};
pub use barrier::GameBarrierScope;
pub use blocks::{DriverPushed, DriverWord, PushedValues};
pub use capture::{CAPTURE_BUFFERS, DriverCapture};
pub use clear::clear_area;
pub use draw::{
    BufferIndex, BufferViewIndex, DriverBinding, DriverDescriptor, DriverDraw, DriverDrawCommand,
    DriverRange, SamplerIndex, TargetSet, ViewIndex,
};
pub use encode::{DriverPoolBuffer, PoolBufferPlacement};
pub use heap::HeapIndex;
pub use helpers::{BufferImageDirection, PackedTexels};
pub use image_copy::DriverImageCopy;
pub use image_operations::LightEncoding;
pub use images::LoadOrder;
pub use parts::{PartState, Parts};
pub(crate) use reports::ReportObjects;
pub use reports::{ConditionWord, DriverComparison, DriverOperands, WordWriters};
pub use sparse::{
    AddressSegment, BindOrder, ImageRegionRead, PendingImageRead, SegmentShows, SharedTile,
    SparseBufferBinding, TileBinding, UnitBind, UnitMemory,
};
pub use staging::{StagedBytes, TransferBytes};
pub use task_stage::INDIRECT_TASK_GROUPS;
pub use vertices::{DriverVertexBuffer, VertexChange};

use crate::{
    Device, Result,
    gal::ThreadedRenderer,
    graphics::{self, ImageView, NativeBuffer, NativeBufferView, NativeSampler},
};
use ash::vk;
use draw::KeptResources;
use objects::{Indices, Objects};
use std::{
    collections::VecDeque,
    sync::{Arc, atomic::AtomicBool},
    thread::JoinHandle,
};

/// The parts in flight at which a part's beginning reads the timeline whatever the progress
/// word shows: about four frames of parts.
const PARTS_BEFORE_COMPLETION_QUERY: usize = 32;

/// What a part keeps until its command buffers complete.
struct Kept {
    command: vk::CommandBuffer,
    /// The command buffer of the part's image loads, submitted before `command`.
    upload: Option<vk::CommandBuffer>,
    /// Resources the part's commands use.
    resources: KeptResources,
}

/// Direct-mapped slots mirrored between `DriverRecorder` and `Recorder` so repeated binds of
/// a cached program pass only its slot index without cloning `Arc`s across threads.
pub(super) const PROGRAM_SLOTS: usize = 256;

/// A cached program paired with the optional compute companion that runs its task stage.
type ProgramSlot = (crate::gal::Program, Option<crate::gal::Program>);

/// The executor's recorder: encodes each call into the queue to the recorder thread, and owns
/// what calls return: the indices of the driver's tables, the upload ring, the epoch and the
/// counter reports' numbers.
pub struct DriverRecorder {
    device: Arc<Device>,
    renderer: ThreadedRenderer,
    sparse: Option<Arc<graphics::sparse_image::TilePool>>,
    queue: queue::Sender,
    thread: Option<JoinHandle<()>>,
    parts: Arc<Parts>,
    /// Commands were sent since the last hand-over.
    recorded: bool,
    /// The last command sent was an ASTC conversion in command order, which may wait in the
    /// recorder's batch.
    ordered_conversions: bool,
    /// The epoch the commands sent go into, counted from one.
    epoch: u64,
    buffers: Indices,
    /// The times each buffer index was freed, by index: a range kept while its index's count is
    /// unchanged names the buffer it named when it was kept.
    buffer_releases: Vec<u32>,
    /// The memory of the buffers that can back a sparse alias, by buffer index.
    alias_sources: sparse::AliasSources,
    buffer_views: Indices,
    views: Indices,
    samplers: Indices,
    heaps: Indices,
    uploads: upload::UploadRing,
    transfer_staging: staging::ChunkRing,
    /// The number of the next counter report.
    counter_reports: u64,
    /// Mirrored program cache slots shared by index with `Recorder::program_slots`.
    /// Each slot pairs a program with the optional compute companion that runs its task stage.
    program_slots: Box<[Option<ProgramSlot>; PROGRAM_SLOTS]>,
    /// Slot of the program last sent, cleared when state changes require re-checking provoking.
    active_program: Option<usize>,
    /// The bindings of a `retire` call, gathered for its packet.
    retired: Vec<DriverBinding>,
    sent: encode::SentState,
    /// A render condition was sent since the last end of one.
    condition_open: bool,
    /// The renderer's block-linear load program, which `load_block_linear` records with.
    block_linear: Arc<graphics::BlockLinearProgram>,
    /// Whether `create_image` places full optimal images into the evictable image pool.
    evictable_images: bool,
    /// The scratch image of the last scaled copy that wrote the subresources it read.
    blit_scratch: Option<encode::BlitScratch>,
    /// The device was found unable to run FSR, which is logged once.
    fsr3_refusal_logged: bool,
}
impl DriverRecorder {
    /// Starts the recorder and submit threads. The submit thread calls `wake` once it handled
    /// an epoch a present waits for (`Parts::handled_or_wake`). Once `stopping` is set, because
    /// the game stops, it submits nothing more (`Parts::stopped`).
    pub fn new(
        renderer: &ThreadedRenderer,
        wake: Box<dyn Fn() + Send + Sync>,
        stopping: Arc<AtomicBool>,
    ) -> Result<Self> {
        let device = renderer.device().clone();
        let shared = renderer.driver_shared();
        let block_linear = shared.block_linear.clone();
        let submitter =
            parts::Submitter::new(device.clone(), shared.queue.clone(), wake, stopping)?;
        let parts = submitter.parts.clone();
        let mut recorder = Recorder::new(
            device.clone(),
            descriptor_defaults(&shared)?,
            submitter,
            shared,
        )?;
        let (sender, mut receiver) = queue::queue();
        let thread = std::thread::Builder::new()
            .name("GPU.Record".into())
            .spawn(move || receiver.run(&mut recorder))
            .map_err(crate::Error::Worker)?;
        Ok(Self {
            device,
            renderer: renderer.clone(),
            sparse: None,
            queue: sender,
            thread: Some(thread),
            parts,
            recorded: false,
            ordered_conversions: false,
            epoch: 1,
            buffers: Indices::starting_at(mesh_counts::RESERVED_BUFFERS),
            buffer_releases: Vec::new(),
            alias_sources: sparse::AliasSources::default(),
            buffer_views: Indices::default(),
            views: Indices::starting_at(draw::HELPER_VIEWS),
            samplers: Indices::starting_at(draw::HELPER_SAMPLERS),
            heaps: Indices::default(),
            uploads: upload::UploadRing::default(),
            transfer_staging: staging::transfer_staging(),
            counter_reports: 0,
            program_slots: Box::new(std::array::from_fn(|_| None)),
            active_program: None,
            retired: Vec::new(),
            sent: encode::SentState::default(),
            condition_open: false,
            block_linear,
            evictable_images: false,
            blit_scratch: None,
            fsr3_refusal_logged: false,
        })
    }
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }
    /// The free device-local bytes in the image memory a running title holds; none where empty
    /// memory returns to the device.
    pub fn held_free_image_bytes(&self) -> Option<u64> {
        self.renderer.image_domain().held_free_bytes()
    }
    /// Has the allocation profile's worker return the blocks a running title holds that stayed
    /// empty since the last call to the device, where the device's held memory returns them.
    pub fn release_unused_memory(&self) {
        self.renderer.image_domain().release_unused_blocks();
        self.renderer.buffer_domain().release_unused_blocks();
    }
    /// The driver's timeline, which completions wait on.
    pub fn parts(&self) -> &Arc<Parts> {
        &self.parts
    }
    #[inline]
    fn send<F>(&mut self, call: F)
    where
        F: FnOnce(&mut Recorder) -> Result<()> + Send + 'static,
    {
        self.end_ordered_conversions();
        self.recorded = true;
        self.queue.send(call);
    }
    /// Runs `publish` on the recorder thread with the timeline value of the part that holds
    /// the last command sent so far, whose progress `Parts::state` tells. It records
    /// no command, so conversions in command order around it still share their passes.
    pub fn publish_part(&mut self, publish: impl FnOnce(u64) + Send + 'static) {
        self.queue.send(move |recorder| {
            publish(recorder.newest_part());
            Ok(())
        });
    }
    /// Opens a part unless one is open, so that one follows the sparse binds sent before.
    pub fn open_part(&mut self) {
        self.send(|recorder| recorder.command().map(drop));
    }
    /// Sends an ASTC conversion in command order. It shares its passes and barriers with the
    /// ones sent directly before and after it, with no other command between: a reload of a
    /// texture array converts hundreds of small levels, and each wait for the GPU between them
    /// costs far more than their texels.
    fn send_ordered_conversion<F>(&mut self, call: F)
    where
        F: FnOnce(&mut Recorder) -> Result<()> + Send + 'static,
    {
        self.recorded = true;
        self.ordered_conversions = true;
        self.queue.send(call);
    }
    /// Before a command other than a conversion in command order: the conversions sent before it
    /// record first, so that it reads and overwrites their texels.
    #[inline]
    fn end_ordered_conversions(&mut self) {
        if self.ordered_conversions {
            self.record_ordered_conversions();
        }
    }
    #[cold]
    fn record_ordered_conversions(&mut self) {
        self.ordered_conversions = false;
        self.queue.send(Recorder::record_conversions);
    }
    #[inline]
    fn send_with<F, A, B>(&mut self, first: &[A], second: &[B], call: F)
    where
        F: FnOnce(&mut Recorder, &[A], &[B]) -> Result<()> + Send + 'static,
        A: Copy + Send + 'static,
        B: Copy + Send + 'static,
    {
        self.end_ordered_conversions();
        self.recorded = true;
        self.queue.send_with(first, second, call);
    }
}
impl Drop for DriverRecorder {
    /// Ends the recorder thread after the commands sent and waits for it.
    fn drop(&mut self) {
        self.queue.send_always(|recorder| {
            recorder.exit = true;
            Ok(())
        });
        self.queue.publish();
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            log::error!(target: "Gpu", "The host driver's recorder thread panicked");
        }
    }
}

/// The driver's default descriptors, for bindings a draw leaves missing, initialized before the
/// recorder thread starts, so before any part reads them.
fn descriptor_defaults(
    shared: &crate::gal::DriverShared,
) -> Result<Arc<graphics::DescriptorDefaults>> {
    let mut queue = shared.queue.background()?;
    let (defaults, initialize) =
        graphics::DescriptorDefaults::prepare_native(&mut queue, &shared.images, &shared.buffers)?;
    initialize.wait()?;
    Ok(defaults)
}

/// Buffer table pairing [`Objects`] retention with a dense per-index `(device_address, last_used)`
/// cache so stage-block and descriptor-key address lookups avoid dereferencing `Arc<NativeBuffer>`
/// and `OnceLock` per word.
#[derive(Default)]
pub(super) struct BufferTable {
    objects: Objects<Arc<NativeBuffer>>,
    /// Per-index `(device_address, last_used)` cache; zero address marks an unqueried or empty
    /// slot.
    addresses: Vec<(u64, u64)>,
}
impl BufferTable {
    pub(super) fn insert(&mut self, index: u32, object: Arc<NativeBuffer>) {
        self.objects.insert(index, object);
        let slot = index as usize;
        if self.addresses.len() <= slot {
            self.addresses.resize(slot + 1, (0, 0));
        }
        self.addresses[slot] = (0, 0);
    }
    pub(super) fn replace(&mut self, index: u32, object: Arc<NativeBuffer>) {
        if self.objects.find(index).is_some() {
            self.release_after(index, 0);
        }
        self.insert(index, object);
    }
    pub(super) fn replace_shared(&mut self, index: u32, object: &Arc<NativeBuffer>) {
        if let Some(previous) = self.objects.find(index) {
            if Arc::ptr_eq(previous, object) {
                return;
            }
            self.release_after(index, 0);
        }
        self.objects.replace_shared(index, object);
        let slot = index as usize;
        if self.addresses.len() <= slot {
            self.addresses.resize(slot + 1, (0, 0));
        }
        self.addresses[slot] = (0, 0);
    }
    /// The device address of the buffer at `index`, recorded as used by part `part`.
    #[inline]
    pub(super) fn address_used(&mut self, index: u32, part: u64) -> Result<u64> {
        let entry = &mut self.addresses[index as usize];
        if entry.0 != 0 {
            entry.1 = part;
            return Ok(entry.0);
        }
        self.resolve_address(index, part)
    }
    /// The device address of the buffer at `index` when it has device-address usage, recorded as
    /// used by part `part`, or zero otherwise.
    #[inline]
    pub(super) fn try_address_used(&mut self, index: u32, part: u64) -> u64 {
        let entry = &mut self.addresses[index as usize];
        if entry.0 != 0 {
            entry.1 = part;
            return entry.0;
        }
        self.resolve_address_if_supported(index, part)
    }
    #[cold]
    fn resolve_address(&mut self, index: u32, part: u64) -> Result<u64> {
        let address = self.objects.used(index, part).inner.device_address()?;
        debug_assert_ne!(address, 0, "valid Vulkan device addresses are non-zero");
        self.addresses[index as usize] = (address, part);
        Ok(address)
    }
    #[cold]
    fn resolve_address_if_supported(&mut self, index: u32, part: u64) -> u64 {
        let buffer = self.objects.used(index, part);
        if !buffer
            .inner
            .usage
            .contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        {
            return 0;
        }
        match buffer.inner.device_address() {
            Ok(address) => {
                debug_assert_ne!(address, 0, "valid Vulkan device addresses are non-zero");
                self.addresses[index as usize] = (address, part);
                address
            }
            Err(_) => 0,
        }
    }
    pub(super) fn used(&mut self, index: u32, part: u64) -> &mut Arc<NativeBuffer> {
        self.objects.used(index, part)
    }
    pub(super) fn find(&self, index: u32) -> Option<&Arc<NativeBuffer>> {
        self.objects.find(index)
    }
    pub(super) fn get(&self, index: u32) -> &Arc<NativeBuffer> {
        self.objects.get(index)
    }
    pub(super) fn release_after(&mut self, index: u32, part: u64) {
        let slot = index as usize;
        let cached_used = self.addresses.get(slot).map_or(0, |&(_, used)| used);
        if let Some(entry) = self.addresses.get_mut(slot) {
            *entry = (0, 0);
        }
        self.objects.release_after(index, part.max(cached_used));
    }
    pub(super) fn retire(&mut self, completed: u64) {
        self.objects.retire(completed);
    }
}

/// The recorder thread's state: the open part and the pool its command buffers come from, the
/// parts in flight, the state, targets and program of the following draws, and what the part
/// last emitted.
struct Recorder {
    device: Arc<Device>,
    pool: vk::CommandPool,
    /// Command buffers of completed parts, to begin again.
    free: Vec<vk::CommandBuffer>,
    /// The emptied resource lists of completed parts, to fill again.
    free_resources: Vec<KeptResources>,
    open: Option<Kept>,
    /// Submitted parts, oldest first, with the timeline value each signals.
    in_flight: VecDeque<(u64, Kept)>,
    /// The epoch of the newest part begun.
    epoch: u64,
    /// The newest epoch handed over.
    handed: u64,
    submitter: parts::Submitter,
    /// When to end parts inside an epoch.
    cuts: cut::Cuts,
    state: graphics::RenderState,
    /// The requested front and back polygon modes and the depth bias, which the effective
    /// polygon mode and bias follow.
    polygon_modes: [vk::PolygonMode; 2],
    depth_bias: (crate::gal::PolygonModeMask, [f32; 3]),
    emitted: graphics::EmittedState,
    targets: draw::Targets,
    rates: shading_rate::Rates,
    index_pattern: Option<graphics::IndexPattern>,
    patterns: [graphics::RepeatingBuffer; graphics::IndexPattern::COUNT],
    /// The line loop indices staged in the open part: vertex count, staging buffer and offset.
    line_loops: Vec<(u32, Arc<NativeBuffer>, u64)>,
    index_helper: Option<graphics::IndexConversions>,
    compiler: Arc<crate::compute::ComputeCompiler>,
    /// The driver's default descriptors, taken while a call uses them.
    defaults: Option<Arc<graphics::DescriptorDefaults>>,
    scratch: draw::Scratch,
    /// The texture, image and heap bindings each stage was last sent.
    stage_bindings: draw::StageBindings,
    /// The pushed block of each bind point and the stage blocks they name.
    blocks: blocks::BlockRing,
    heap_descriptors: Vec<heap::HeapDescriptor>,
    /// The runs of elements a heap write changes.
    heap_runs: Vec<std::ops::Range<usize>>,
    /// The buffer ranges transfers wrote and read since the last barrier.
    run: transfer::Run,
    /// Reports, counters and render conditions, from `start_reports`.
    reports: Option<reports::Reports>,
    /// How report values reach memory, chosen from the device's extensions.
    value_writes: reports::ValueWrites,
    /// The thread's own staging, for loads, conversions and helper parameters.
    staging: images::StagingRing,
    /// Where staging and conversion scratch come from: the renderer's buffer domain.
    domain: Arc<graphics::MemoryAllocationDomain>,
    /// Where the recorder thread's own images, such as the FSR history surfaces, come from.
    images: Arc<graphics::MemoryAllocationDomain>,
    /// The FSR upscaler, created at the first evaluation.
    fsr3: Option<graphics::Fsr3Upscaler>,
    /// The programs of the FSR 1 upscale and the converted copy, created at the first of either.
    image_operations: Option<image_operations::ImageOperations>,
    /// The ASTC conversions of the open part not recorded yet, all in `astc_order`: those before
    /// the part record at its end, those in command order before the next other command
    /// (`DriverRecorder::end_ordered_conversions`).
    astc: graphics::AstcBatch,
    astc_order: images::LoadOrder,
    /// The renderer's programs for ASTC conversion and image helpers, shared.
    astc_programs: Arc<graphics::AstcPrograms>,
    block_linear: Arc<graphics::BlockLinearProgram>,
    /// The linear rows of block-linear loads.
    block_linear_scratch: graphics::BlockLinearScratch,
    helpers: Arc<crate::gal::ImageHelpers>,
    /// Where the transfers of helpers and conversions record.
    transfers: images::TransferTarget,
    buffers: BufferTable,
    buffer_views: Objects<Arc<NativeBufferView>>,
    views: Objects<Arc<ImageView>>,
    samplers: Objects<Arc<NativeSampler>>,
    heaps: Objects<heap::PoolHeap>,
    /// The all-missing heap of each pool array set layout, by set layout, for draws without
    /// the pool on the descriptor-buffer path.
    missing_heaps: set_cache::WordMap<u64, heap::PoolHeap>,
    retired_heap_epoch: u64,
    /// The newest timeline value the recorder thread read (`completed_through`).
    completed_part: u64,
    /// The index buffer and the pool heap sets bound in the open part.
    bound: draw::Bound,
    /// Leased non-pushed descriptor sets cached for the open part.
    leased_sets: set_cache::PartSetCache<vk::DescriptorSet>,
    /// Mapped descriptor ring buffer and per-part byte cache for `VK_EXT_descriptor_buffer`.
    descriptor_ring: descriptor_buffer::DescriptorBufferRing,
    descriptor_byte_cache: descriptor_buffer::DescriptorSetByteCache,
    vertices: vertices::Vertices,
    /// Mirrored program cache slots populated by `DriverRecorder::send_program`.
    program_slots: Box<[Option<ProgramSlot>; PROGRAM_SLOTS]>,
    /// Active slot in `program_slots` for the following draws and dispatches.
    active_program: usize,
    /// A call failed: the following calls only drop their arguments.
    failed: bool,
    /// The error recorded by the failing packet, taken by the queue receiver.
    failure: Option<crate::Error>,
    /// The executor ended the thread.
    exit: bool,
    /// The address segments of the virtual pool window, sorted.
    virtual_segments: Vec<BufferIndex>,
    /// The launch records of mesh draws whose count the GPU reads.
    mesh_counts: mesh_counts::MeshCounts,
    /// The payloads and launch records of task programs run as compute.
    task_payloads: task_stage::TaskPayloads,
    /// The transform feedback capture of the open rendering instance.
    captures: capture::Captures,
}
impl Recorder {
    fn new(
        device: Arc<Device>,
        defaults: Arc<graphics::DescriptorDefaults>,
        submitter: parts::Submitter,
        shared: crate::gal::DriverShared,
    ) -> Result<Self> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(device.family);
        // SAFETY: A valid create info for this device.
        let pool = unsafe { device.raw.create_command_pool(&info, None)? };
        let value_writes = reports::ValueWrites::of(&device);
        Ok(Self {
            pool,
            device,
            free: Vec::new(),
            free_resources: Vec::new(),
            open: None,
            in_flight: VecDeque::new(),
            epoch: 0,
            handed: 0,
            submitter,
            cuts: cut::Cuts::default(),
            state: graphics::RenderState::new([1, 1], 0),
            polygon_modes: [vk::PolygonMode::FILL; 2],
            depth_bias: Default::default(),
            emitted: graphics::EmittedState::default(),
            targets: draw::Targets::default(),
            rates: shading_rate::Rates::new(shared.compiler.clone()),
            compiler: shared.compiler,
            index_helper: None,
            index_pattern: None,
            patterns: Default::default(),
            line_loops: Vec::new(),
            defaults: Some(defaults),
            scratch: draw::Scratch::default(),
            stage_bindings: draw::StageBindings::default(),
            blocks: blocks::BlockRing::default(),
            heap_descriptors: Vec::new(),
            heap_runs: Vec::new(),
            run: transfer::Run::default(),
            value_writes,
            reports: None,
            staging: images::StagingRing::default(),
            domain: shared.buffers,
            images: shared.images,
            fsr3: None,
            image_operations: None,
            astc: graphics::AstcBatch::default(),
            astc_order: images::LoadOrder::BeforePart,
            astc_programs: shared.astc,
            block_linear: shared.block_linear,
            block_linear_scratch: graphics::BlockLinearScratch::default(),
            helpers: shared.helpers,
            transfers: images::TransferTarget::Main,
            buffers: BufferTable::default(),
            buffer_views: Objects::default(),
            views: Objects::default(),
            samplers: Objects::default(),
            heaps: Objects::default(),
            missing_heaps: Default::default(),
            retired_heap_epoch: 0,
            completed_part: 0,
            bound: draw::Bound::default(),
            leased_sets: set_cache::PartSetCache::default(),
            descriptor_ring: descriptor_buffer::DescriptorBufferRing::default(),
            descriptor_byte_cache: descriptor_buffer::DescriptorSetByteCache::default(),
            vertices: vertices::Vertices::default(),
            program_slots: Box::new(std::array::from_fn(|_| None)),
            active_program: 0,
            failed: false,
            failure: None,
            exit: false,
            virtual_segments: Vec::new(),
            mesh_counts: mesh_counts::MeshCounts::default(),
            task_payloads: task_stage::TaskPayloads::default(),
            captures: capture::Captures::default(),
        })
    }
    /// Records the first error from a ring packet; subsequent packets drop their arguments unrun.
    #[cold]
    pub(super) fn record_failure(&mut self, error: crate::Error) {
        if !self.failed {
            self.failed = true;
            self.failure = Some(error);
        }
    }
    /// The open part's main command buffer, beginning a part if none is open.
    pub(crate) fn command(&mut self) -> Result<vk::CommandBuffer> {
        if let Some(open) = &self.open {
            return Ok(open.command);
        }
        self.begin()
    }
    /// Begins a part. The completed parts free their command buffers. The timeline is read when
    /// the progress word shows that an epoch's last part ran (`Parts::refresh_completed`), and
    /// for parts that end no epoch when `PARTS_BEFORE_COMPLETION_QUERY` parts are in flight or one
    /// that ran keeps chunks of the transfer staging.
    #[cold]
    fn begin(&mut self) -> Result<vk::CommandBuffer> {
        let parts = &self.submitter.parts;
        let mut reached = parts.refresh_completed()?;
        if self.in_flight.len() >= PARTS_BEFORE_COMPLETION_QUERY || self.staging_part_ran() {
            reached = reached.max(parts.reached()?);
        }
        let completed = parts.completed();
        self.free_parts_through(reached);
        let command = self.begin_primary()?;
        self.order_batch_reads(command);
        self.buffers.retire(completed);
        self.buffer_views.retire(completed);
        let views_retired = self.views.retire(completed);
        let samplers_retired = self.samplers.retire(completed);
        if views_retired || samplers_retired {
            self.descriptor_byte_cache.invalidate_images();
        }
        self.heaps.retire(completed);
        if completed != self.retired_heap_epoch {
            for heap in self.heaps.live_mut() {
                heap.retire_versions(completed);
            }
            self.retired_heap_epoch = completed;
        }
        self.emitted.reset();
        self.bound = draw::Bound::default();
        self.targets.kept_in_part = false;
        self.vertices.part_started();
        self.run.barrier_recorded();
        self.staging.part_started();
        self.descriptor_ring.part_started(completed);
        self.descriptor_byte_cache.part_ended();
        self.line_loops.clear();
        self.epoch = self.handed + 1;
        self.cuts.part_started();
        self.open = Some(Kept {
            command,
            upload: None,
            resources: self.free_resources.pop().unwrap_or_default(),
        });
        Ok(command)
    }
    /// The timeline value through which every part is known to have completed, from the recorder
    /// thread's reads and the epochs any thread saw completed.
    fn completed_through(&self) -> u64 {
        let epochs = parts::epoch_end(self.submitter.parts.completed());
        self.completed_part.max(epochs)
    }
    /// Frees the command buffers of the parts through timeline value `reached`, which completed,
    /// and drops what they kept.
    fn free_parts_through(&mut self, reached: u64) {
        self.completed_part = self.completed_part.max(reached);
        while (self.in_flight.front()).is_some_and(|(value, _)| *value <= reached) {
            let (_, mut part) = self.in_flight.pop_front().expect("checked above");
            self.free.push(part.command);
            self.free.extend(part.upload);
            part.resources.clear();
            self.free_resources.push(part.resources);
        }
    }
    /// A primary command buffer of the pool, begun: one of a completed part, or a new one.
    /// Beginning keeps the command buffer's memory; on RADV, beginning one that recorded task
    /// shader draws frees its compute stream, which the next such part allocates again.
    fn begin_primary(&mut self) -> Result<vk::CommandBuffer> {
        let command = match self.free.pop() {
            Some(command) => command,
            None => {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: Only the recorder thread allocates from the pool.
                unsafe { self.device.raw.allocate_command_buffers(&info)?[0] }
            }
        };
        let info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: The command buffer is new or its part completed; beginning resets it.
        unsafe { self.device.raw.begin_command_buffer(command, &info)? };
        Ok(command)
    }
    /// What the open part keeps.
    fn kept(&mut self) -> &mut KeptResources {
        &mut self.open.as_mut().expect("a part is open").resources
    }
    /// The driver's default descriptors, for bindings a draw leaves missing, taken until the
    /// caller puts them back.
    fn take_defaults(&mut self) -> Arc<graphics::DescriptorDefaults> {
        self.defaults
            .take()
            .expect("the defaults are put back after each use")
    }
    /// Ends epoch `epoch`: its last part, if it recorded one, goes to the submit thread. An
    /// epoch with nothing recorded is submitted empty when `signal` asks for its completion.
    fn hand_over(&mut self, epoch: u64, signal: bool) -> Result<()> {
        self.handed = epoch;
        self.cuts.epoch_ended();
        self.hand_part(parts::epoch_end(epoch), signal)
    }
    /// Hands the open part, if any, to the submit thread with timeline value `value`. After a
    /// failure, the open part is dropped; a completion's value is still signalled, so its wait
    /// ends and the executor meets the failure.
    fn hand_part(&mut self, value: u64, signal: bool) -> Result<()> {
        let mut record = parts::PartRecord {
            value,
            commands: [vk::CommandBuffer::null(); parts::PART_COMMANDS],
            count: 0,
            signal,
            texture_work: self.cuts.take_texture_work(),
        };
        let finished = if self.failed {
            self.open = None;
            self.targets.clear_pending();
            self.leased_sets.clear();
            self.descriptor_byte_cache.clear();
            Ok(None)
        } else {
            self.finish(value)
        };
        let result = finished.map(|part| {
            if let Some(part) = part {
                for command in part.upload.into_iter().chain([part.command]) {
                    record.commands[record.count] = command;
                    record.count += 1;
                }
                self.cuts.handed(value);
                self.submitter.parts.mark_part_handed(value);
                self.end_predicate_words();
                self.in_flight.push_back((value, part));
            }
        });
        self.submitter.send(record);
        result
    }
    /// Ends the open part, if any: the upload command buffer, which evaluates the part's
    /// condition batch last, with a barrier before the main one, the main one with a barrier
    /// before everything submitted after it and the write of its timeline value `value` into
    /// the progress word.
    fn finish(&mut self, value: u64) -> Result<Option<Kept>> {
        if self.open.is_none() && !self.targets.has_pending_clears() {
            return Ok(None);
        }
        self.end_rendering()?;
        if self.open.is_none() {
            return Ok(None);
        }
        self.record_conversions()?;
        self.finish_condition_batch()?;
        let command = self.open.as_ref().unwrap().command;
        self.finish_reports(command, value)?;
        let kept = self.open.take().unwrap();
        self.leased_sets.clear();
        self.descriptor_byte_cache.part_ended();
        // SAFETY: The command buffers are recording and no rendering is open in them.
        unsafe {
            if let Some(upload) = kept.upload {
                self.full_barrier(upload);
                self.device.raw.end_command_buffer(upload)?;
            }
            graphics::memory_barrier(&self.device, kept.command);
            self.write_progress(kept.command, value);
            self.device.raw.end_command_buffer(kept.command)?;
        }
        Ok(Some(kept))
    }
}
impl Drop for Recorder {
    /// The thread's end, by exit or panic: the parts handed over are submitted and waited
    /// for, then the command buffers and the resources they used are dropped.
    fn drop(&mut self) {
        self.open = None;
        self.submitter.close();
        crate::resources::complete_before_drop(|| self.submitter.parts.wait_submitted());
        self.in_flight.clear();
        // SAFETY: Every part completed or failed to submit, so no command buffer of the pool is
        // pending.
        unsafe { self.device.raw.destroy_command_pool(self.pool, None) };
    }
}
