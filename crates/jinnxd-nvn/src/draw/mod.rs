//! Draws: the command buffer's bindings and state objects as the executor replays them (here),
//! and what each draw sends the renderer: its program (`programs`), its resource bindings
//! (`resources`), and its fixed-function state and vertex input (`pipeline`).
mod blocks;
mod buffers;
mod cold_slots;
mod compute;
mod condition;
mod created_programs;
mod pipeline;
mod pool_arrays;
mod programs;
mod replacements;
mod resources;
mod target_reads;
mod transform_feedback;
mod translation;
pub(crate) use created_programs::CreatedPrograms;
pub(crate) use resources::RootTables;
pub use translation::prepared_translation;

use pipeline::topology;
use programs::Changed;

use super::{
    descriptor_tables::{DescriptorTables, SamplerVariant},
    groups::targets::{self, Targets},
    images::{Access, HostImages, Refresh, UnsavedSurfaces},
    pools::{Containment, HostPools, IndexRange, PoolSpan, RangeAccess, UniformPages},
    record::Command,
    rectangles::Origin,
    reports::ReportRegistry,
    state,
    unsupported::unsupported,
};
use crate::release::family::{Family, HandleBinding, HandleBuffer, STAGES};
use ash::vk;
use jinnxd_common::host_time::HostInstant;
use jinnxd_gpu::{FinalizedPools, HostDriverContext, HostDriverError, OpenSaves};
use jinnxd_kernel::{MemorySize, RetainedProcessMemory};
use jinnxd_shader::{
    HostCapabilities, Stage,
    device_address::{SEGMENT_BYTES, SEGMENT_STRIDE},
};
use jinnxd_vulkan::{
    Format,
    driver::{
        DispatchCommand, DrawCommand, DriverBinding, DriverComparison, DriverDescriptor,
        DriverDraw, DriverDrawCommand, DriverPushed, DriverRange, DriverRecorder,
        DriverVertexBuffer, DriverWord, Parts, PushedValues, SamplerIndex,
    },
    gal::BufferAccess,
    graphics::DepthMode,
};
use std::{
    collections::HashMap,
    sync::{Arc, atomic::AtomicBool},
};

/// Graphics stages in NVN stage order, excluding compute at index 5.
const GRAPHICS_STAGES: usize = 7;
/// The bytes from its index address that an indirect indexed draw, whose index count the GPU
/// holds, may read through its address segment.
const INDIRECT_INDEX_BYTES: u64 = 64 << 20;
/// The vertex, fragment, geometry and tessellation stages, which precede compute in NVN stage
/// order.
const CLASSIC_STAGES: usize = 5;
const COMPUTE: usize = crate::program::Stage::Compute as usize;
const FRAGMENT: usize = crate::program::Stage::Fragment as usize;
const TASK: usize = crate::program::Stage::Task as usize;
const MESH: usize = crate::program::Stage::Mesh as usize;
pub(crate) use jinnxd_shader::nvn_control::{
    IMAGE_BINDINGS, STORAGE_BINDINGS, TEXTURE_BINDINGS, UNIFORM_BINDINGS,
};
const VERTEX_ATTRIBUTES: usize = 32;
pub(crate) const VERTEX_STREAMS: usize = 32;
pub(crate) const COLOR_TARGETS: usize = 8;
/// The bytes of a stage's driver constant buffer and texture buffer (`resources`).
const DRIVER_BUFFER_BYTES: usize = 0x900;
/// The contents of a stage's driver constant buffer or texture buffer.
type DriverBytes = [u8; DRIVER_BUFFER_BYTES];
const HANDLE_WORDS: usize = DRIVER_BUFFER_BYTES / size_of::<u32>();
/// The base vertex and first instance a vertex-pipeline stage reads from its driver constants.
type DrawWords = [u32; 2];
/// A driver buffer's upload: the epoch it was placed for, the draw parameter words in it and its
/// place.
#[derive(Clone, Copy)]
struct PlacedDriverBuffer {
    epoch: u64,
    words: Option<DrawWords>,
    range: DriverRange,
}
const DRAW_ARRAYS_INDIRECT_BYTES: u64 = size_of::<vk::DrawIndirectCommand>() as u64;
const WORKGROUP_COUNT_BYTES: u64 = size_of::<u32>() as u64;
const DRAW_ELEMENTS_INDIRECT_BYTES: u64 = size_of::<vk::DrawIndexedIndirectCommand>() as u64;
const DRAW_PARAMETER_BYTES: u64 = 2 * size_of::<u32>() as u64;

/// How a draw or dispatch ended.
#[must_use]
pub(crate) enum Outcome {
    Recorded,
    /// Its resolution created a host image again for a storage view and recorded nothing:
    /// views made of the old image, its own and the bound targets', are refreshed before it
    /// runs again.
    Widened,
    /// Its resolution waited for the GPU to save or load a surface's texels, and recorded
    /// nothing. The wait ended the writes the command had registered and the epoch its ranges
    /// were placed in, so it runs again. Each wait leaves one surface less to save or load.
    Waited,
}

#[derive(Clone, Copy)]
pub(crate) enum MeshLaunch {
    Direct(u32),
    /// The 32-bit word the GPU reads the workgroup count from.
    Indirect(DriverRange),
}
/// A compute dispatch's workgroup counts.
type Dispatch = DispatchCommand<DriverRange>;
/// Parameters for `nvnCommandBufferMultiDraw*IndirectCount`.
#[derive(Clone, Copy)]
pub(crate) struct CountedIndirect {
    pub(crate) commands: u64,
    pub(crate) count: u64,
    pub(crate) maximum: u32,
    pub(crate) stride: i32,
}
/// An indexed draw's `NVNindexType` and index buffer address.
#[derive(Clone, Copy)]
pub(crate) struct Indices {
    pub(crate) kind: u64,
    pub(crate) address: u64,
}
/// A draw's vertex and instance counts, or the record in a pool the GPU reads them from, and
/// the indices of an indexed draw.
#[derive(Clone, Copy)]
pub(crate) enum Draw {
    MeshTasks {
        launch: MeshLaunch,
    },
    Direct {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    Indexed {
        indices: Indices,
        count: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    Indirect {
        commands: DriverRange,
        command_span: PoolSpan,
        gpu_count: Option<DriverRange>,
        count: u32,
        stride: u32,
        indices: Option<Indices>,
    },
}
/// The code words a stage capture starts from; translation reads further code through queries.
const CAPTURED_CODE_WORDS: usize = 64;

/// What the bound state objects hold, in the driver's packing (`state`).
#[derive(Clone, Copy, PartialEq)]
struct States {
    color: u32,
    blend: [[u8; state::blend::SIZE]; COLOR_TARGETS],
    channel_mask: u32,
    depth_stencil: [u8; state::depth_stencil::SIZE],
    polygon: u32,
    multisample: pipeline::Multisample,
}
impl Default for States {
    fn default() -> Self {
        let blend = state::blend::DEFAULT.to_le_bytes();
        Self {
            color: state::color::DEFAULT as u32,
            blend: std::array::from_fn(|target| {
                let mut bytes = blend;
                bytes[0] = (bytes[0] & !7) | target as u8;
                bytes
            }),
            channel_mask: state::channel_mask::DEFAULT as u32,
            depth_stencil: state::depth_stencil::DEFAULT.to_le_bytes(),
            polygon: state::polygon::DEFAULT as u32,
            multisample: pipeline::Multisample::default(),
        }
    }
}

/// The graphics stages, as NVN stage and translator stage.
const GRAPHICS: [(usize, Stage); GRAPHICS_STAGES] = [
    (0, Stage::Vertex),
    (FRAGMENT, Stage::Fragment),
    (2, Stage::Geometry),
    (3, Stage::TessellationControl),
    (4, Stage::TessellationEvaluation),
    (TASK, Stage::Task),
    (MESH, Stage::Mesh),
];

/// The pipelines selected by the NVN geometry processing mode.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GeometryMode {
    Classic,
    TaskMesh,
    Mesh,
}
impl GeometryMode {
    fn resource_stages(self) -> &'static [(usize, Stage)] {
        const MESH_STAGES: [(usize, Stage); 3] = [
            (TASK, Stage::Task),
            (MESH, Stage::Mesh),
            (FRAGMENT, Stage::Fragment),
        ];
        match self {
            Self::Classic => &GRAPHICS[..CLASSIC_STAGES],
            Self::TaskMesh => &MESH_STAGES,
            Self::Mesh => &MESH_STAGES[1..],
        }
    }
}

/// The graphics or compute pipeline a command uses.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BindPoint {
    Graphics,
    Compute,
}

/// The stencil value a `SetStencil*` command sets.
#[derive(Clone, Copy)]
pub(crate) enum Stencil {
    Reference,
    WriteMask,
    CompareMask,
}
/// `NVNface`: the front face, the back face, or both.
const FACE_FRONT: u64 = 1;
const FACE_BACK: u64 = 2;

/// Maximum time a low-pressure VRAM budget reading is reused before re-querying the kernel.
const BUDGET_REFRESH_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);
/// Device-local allocation change that forces a fresh VRAM budget reading on present.
const BUDGET_REFRESH_DELTA_BYTES: u64 = 16 << 20;
/// The memory of the console a Switch 1 title runs on.
const SWITCH1_CONSOLE_MEMORY: MemorySize = MemorySize::GiB4;
/// The memory of the console a Switch 2 title runs on.
const SWITCH2_CONSOLE_MEMORY: MemorySize = MemorySize::GiB12;
/// The share of the console's memory, and at most of the budget, that a GPU sharing the
/// processor's memory leaves free of the budget the present path uses, since where the shared
/// memory ends the kernel takes seconds for each block. A third of the console's memory is what
/// a Switch 2 title was measured to create in images within one present; a Switch 1 title gets
/// the same share of its console's memory, not a measurement of its own.
const LOAD_ROOM_DIVISOR: u64 = 3;
/// The presents between two returns of a title's unused memory.
const UNUSED_MEMORY_INTERVAL_FRAMES: u64 = 128;
/// Device-local budget usage percentage above which every present queries the kernel directly.
const BUDGET_PRESSURE_REFRESH_PERCENT: u64 = 78;

/// Cached VRAM budget reading used across low-pressure presents to avoid per-frame kernel ioctls.
struct CachedBudget {
    budget: Option<(u64, u64)>,
    device_local_bytes: u64,
    queried_at: HostInstant,
}

/// The executor's view of the command stream between draws.
pub(crate) struct DrawState {
    /// The API family of the game's driver: its driver constants and handle buffer.
    family: &'static Family,
    /// The pools whose storage the game finalized; the images' accesses to storage hold it.
    finalized_pools: FinalizedPools,
    /// Where the images' saves list storage that event polls protect.
    open_saves: Arc<OpenSaves>,
    /// The program contents that no draw has used, which guest threads add.
    created_programs: Arc<CreatedPrograms>,
    /// The threads that make them ready, once the executor starts.
    created_program_workers: Option<created_programs::Workers>,
    /// The family's constant buffer slots, resolved at bind.
    constant_slots: resources::ConstantSlots,
    indirect_first_instance: bool,
    max_indirect_draws: u32,
    mesh_draw_limits: [u32; 2],
    common_mesh_draw_limit: u32,
    index_type_uint8: bool,
    /// Whether the device enables the depth bounds test.
    depth_bounds: bool,
    /// How programs are translated on the device, from the start.
    translation_parameters: Option<jinnxd_gpu::HostDriverTranslation>,
    /// The alignment of storage buffer offsets and of any buffer binding's offset.
    storage_alignment: u64,
    resource_alignment: u64,
    /// The texture and sampler pools' registrations.
    pub(crate) descriptors: DescriptorTables,
    /// The descriptor arrays that programs index by texture handle.
    pool_arrays: pool_arrays::PoolArrays,
    /// The bound render targets that draws read as textures.
    target_reads: target_reads::BoundTargetReads,
    queue: Box<QueueDrawState>,
    programs: programs::Programs,
    samplers: HashMap<([u8; crate::sampler::STATE_SIZE], SamplerVariant), SamplerIndex>,
    /// The Texture filtering level, limited to the device's from the start; `None` keeps each
    /// sampler's own level. With a level, programs and sampler arrays hold each sampler twice
    /// (`jinnxd_shader::blocks::PoolHeaps::with_forced_anisotropy`), and the start drops the
    /// level where the device's sampler limit cannot hold them.
    forced_anisotropy: Option<f32>,
    /// The rules of the game's enabled mods for its program stages (`replacements`).
    program_replacements: jinnxd_mods::ProgramReplacements,
    /// What each translated module of a named stage runs as, for every program of the session
    /// (`jinnxd_vulkan::compute::StageReplacements`).
    replacement_outcomes: Arc<jinnxd_vulkan::compute::ReplacementOutcomes>,
    /// The Task stage setting; how programs run their task stage on the device is
    /// `HostDriverTranslation::task_stage`.
    requested_task_stage: crate::TaskStage,
    /// When loaded textures' large levels convert.
    large_level_conversion: jinnxd_gpu::LargeLevelConversion,
    /// The task programs, by code address, that a warning named for the room of their indirect
    /// draws.
    indirect_task_warnings: rustc_hash::FxHashSet<u64>,
    /// The buffer of zeros for unbound resources, and its range.
    zeros: Option<(jinnxd_vulkan::gal::OwnedBuffer, DriverRange)>,
    /// The buffer that takes the stores of storage bindings without a buffer, and its range.
    discards: Option<(jinnxd_vulkan::gal::OwnedBuffer, DriverRange)>,
    /// The bound buffers outside every pool that a warning named, up to `UNHELD_WARNINGS`.
    unheld_warnings: rustc_hash::FxHashSet<resources::BoundBuffer>,
    /// Snapshot used when a draw can overwrite its own indirect parameter words, and the
    /// buffer that holds it.
    indirect_parameters: Option<(jinnxd_vulkan::gal::OwnedBuffer, DriverRange)>,
    /// Each stage's compiler constants range, by address and size, resolved under a pool
    /// generation.
    constant_ranges: [Option<((u64, u64), ResolvedRange)>; STAGES],
    /// On a device with address segments, each stage's storage bindings' pool spans, by place
    /// among its program's storage buffers.
    storage_extents: [[Option<resources::StorageExtent>; STORAGE_BINDINGS]; STAGES],
    /// What lies over the pool bytes each stage's written storage buffers reach, by place among
    /// its program's storage buffers.
    storage_claims: [[Option<crate::images::StorageClaim>; STORAGE_BINDINGS]; STAGES],
    /// The textures' host images.
    pub(crate) images: HostImages,
    /// The Vulkan buffers and imports that hold the memory pools' bytes.
    pub(crate) pools: HostPools,
    /// Coordinates GPU address-store writeback tracking before fences unblock guest waits.
    address_store_gate: Arc<crate::executor::AddressStoreGate>,
    /// The reports in flight that render conditions read.
    pub(crate) reports: ReportRegistry,
    /// The GPU writes in flight over the pool words that render conditions read.
    pub(crate) operand_writes: condition::OperandWrites,
    packed_compute: compute::PackedConstants,
    /// Each stage's driver constants and texture handles (slots 0 and 2) as the console's driver
    /// writes them. A bind that changes what they hold forgets them.
    driver_buffers: [[Option<PlacedDriverBuffer>; 2]; STAGES],
    /// Each stage's driver constant bytes that binds write, which a draw's own words overwrite
    /// in place.
    driver_constants_cache: resources::DriverConstantsCache,
    graphics_constant_buffer_size: Option<usize>,
    /// The draw and the dispatch support data's placement, by epoch.
    support: [Option<(u64, DriverRange)>; 2],
    /// What the recorder holds of each stage's block and texture bindings, and what changed.
    blocks: blocks::BlockShadows,
    /// The driver's own recording, from the executor's start.
    recorder: Option<DriverRecorder>,
    /// What a draw fills and the renderer copies, kept between draws.
    scratch: Scratch,
    /// The pages retired address stores wrote, kept between retirements.
    address_writes: Vec<u64>,
    /// The bytes of the uniform version being made, kept so that versions allocate nothing once
    /// it has grown.
    version_bytes: Vec<u8>,
    /// The draw state last sent to the renderer, which keeps it between draws of one
    /// executor run.
    sent: SentDrawState,
    /// Last kernel VRAM budget reading, reused while VRAM usage stays well below pressure.
    cached_budget: Option<CachedBudget>,
}
/// The primitive mode of the last draw, and what the next draw sends again because a command
/// changed it.
struct SentDrawState {
    mode: Option<u64>,
    pending: Pending,
    /// Color targets whose blend descriptor changed since the last draw sent them, one bit each.
    dirty_blends: u8,
    /// The pool generation the sent vertex buffer ranges were resolved under.
    vertex_generation: u64,
    /// The uniform updates so far when the sent vertex buffer ranges were last found standing.
    vertex_updates: u64,
    /// The attention events when the sent vertex buffers' segment ranges were last checked:
    /// each was read at this stamp or later.
    vertex_attention: crate::pools::AttentionStamp,
    /// Last recorder epoch in which the sent vertex buffers' segment ranges were marked read.
    vertex_read_epoch: u64,
}
impl Default for SentDrawState {
    fn default() -> Self {
        Self {
            mode: None,
            pending: Pending::ALL,
            dirty_blends: u8::MAX,
            vertex_generation: 0,
            vertex_updates: 0,
            vertex_attention: crate::pools::AttentionStamp::default(),
            vertex_read_epoch: 0,
        }
    }
}
/// Draw state a command changed since the last draw sent it, one bit each.
#[derive(Clone, Copy)]
struct Pending(u8);
impl Pending {
    /// Depth mode, depth test, depth bounds and stencil test.
    const DEPTH_STENCIL: Self = Self(1);
    /// Patch size, provoking vertex, face culling, front face, polygon mode and depth bias.
    const RASTER: Self = Self(2);
    /// Multisample state, sample mask and target sample count.
    const MULTISAMPLE: Self = Self(4);
    /// Color write masks, logic operation and per-target blend descriptors.
    const COLOR_BLEND: Self = Self(8);
    /// All fixed-function pipeline state groups sent by `set_pipeline_state`.
    const PIPELINE: Self =
        Self(Self::DEPTH_STENCIL.0 | Self::RASTER.0 | Self::MULTISAMPLE.0 | Self::COLOR_BLEND.0);
    /// The bound targets' formats and blending in the draw support data.
    const SUPPORT: Self = Self(16);
    /// The vertex attributes and the streams' strides and divisors.
    const VERTEX_INPUT: Self = Self(32);
    /// The vertex buffers.
    const VERTEX_BUFFERS: Self = Self(64);
    const ALL: Self = Self(u8::MAX);
    fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }
    /// Whether any group of `other` is pending.
    fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
    fn is_empty(self) -> bool {
        self.0 == 0
    }
    /// Whether `other` was pending, which it no longer is.
    fn take(&mut self, other: Self) -> bool {
        let pending = self.0 & other.0 != 0;
        self.0 &= !other.0;
        pending
    }
    /// Returns the bits in `mask` that were pending, clearing them from `self`.
    fn take_bits(&mut self, mask: Self) -> Self {
        let taken = Self(self.0 & mask.0);
        self.0 &= !mask.0;
        taken
    }
}
/// A binding's range in the driver's buffers and the pool generation it was resolved under; a
/// later generation, or an update waiting for its commit over the bytes it holds, resolves it
/// again. A composite range's views change only with the generation.
#[derive(Clone, Copy)]
struct ResolvedRange {
    range: DriverRange,
    /// The pool storage, or for a composite range the virtual address, of the binding.
    storage: u64,
    /// The physical pool of a range that is not composite, which the range's next resolution
    /// reads without a lookup.
    pool: Option<u32>,
    composite: bool,
    generation: u64,
    /// The bytes of the binding the range holds, from its start.
    held: u64,
    /// The bytes of the binding, from its start, whose updates the binding's reader follows: the
    /// held ones, or all a program reads through an update window.
    followed: u64,
    /// The uniform updates so far when the range was last found standing.
    updates: u64,
    /// For a uniform version, the version generation it was made under.
    version: Option<u64>,
}
impl ResolvedRange {
    /// `range`, which holds `held` bytes of its binding, resolved now.
    fn new(
        range: DriverRange,
        (storage, held): (u64, u64),
        pool: Option<u32>,
        version: Option<u64>,
        pools: &HostPools,
    ) -> Self {
        Self {
            range,
            storage,
            pool,
            composite: false,
            generation: pools.generation(),
            held,
            followed: held,
            updates: pools.updates(),
            version,
        }
    }
    /// Whether the range still holds its binding's bytes in command order:
    /// no pool or version generation passed and no update waiting for its commit writes its
    /// bytes. With no update since the last check, it costs three comparisons.
    fn stands(&mut self, pools: &HostPools) -> bool {
        if self.generation != pools.generation()
            || self
                .version
                .is_some_and(|version| version != pools.version_generation())
        {
            return false;
        }
        let updates = pools.updates();
        if self.updates != updates {
            if self.updated_since(pools, self.updates) {
                return false;
            }
            self.updates = updates;
        }
        true
    }
    /// Uploads the resident CPU writes to the pool storage the range holds; a composite range
    /// and a uniform version read no pool storage directly.
    fn sync_resident(
        &self,
        pools: &mut HostPools,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        if self.composite || self.version.is_some() {
            return Ok(());
        }
        match self.pool {
            Some(id) => pools.sync_placed_in_pool(id, self.storage, self.held, recorder),
            None => pools.sync_placed(self.storage, self.held, recorder),
        }
    }
    /// `range`, the pool storage of the `followed` bytes at `storage` that a program reads around
    /// an update window. It serves no other resolution, as it lacks the window's bytes.
    fn windowed(range: DriverRange, (storage, followed): (u64, u64), pools: &HostPools) -> Self {
        Self {
            followed,
            ..Self::new(range, (storage, 0), None, None, pools)
        }
    }
    /// `range`, a placed composite span's sparse alias, resolved now.
    fn composite(range: DriverRange, span: PoolSpan, pools: &HostPools) -> Self {
        Self {
            composite: true,
            ..Self::new(range, span.storage(), None, None, pools)
        }
    }
    /// Whether an update after the first `updates`, waiting for its commit, writes the bytes
    /// the range's reader follows.
    fn updated_since(&self, pools: &HostPools, updates: u64) -> bool {
        let (start, size) = (self.storage, self.followed);
        match self.composite {
            true => pools.virtual_updated_since((start, size), updates),
            false => pools.updated_since(&(start..start + size), updates),
        }
    }
}
/// The words of a stage's handle buffer. Each separate range is scanned only through its
/// highest written word.
struct StageHandles {
    words: [u32; HANDLE_WORDS],
    /// One past the highest separate texture word written, or zero before the first write.
    separate_texture_end: usize,
    /// One past the highest separate sampler word written, or zero before the first write.
    separate_sampler_end: usize,
}
impl StageHandles {
    fn empty() -> Self {
        Self {
            words: [0; HANDLE_WORDS],
            separate_texture_end: 0,
            separate_sampler_end: 0,
        }
    }

    fn texture_words(
        &self,
        layout: HandleBuffer,
    ) -> impl Iterator<Item = (usize, u32)> + Clone + '_ {
        let stride = layout.stride_words();
        let separate = layout.handle_words(HandleBinding::SeparateTexture).start;
        layout
            .handle_words(HandleBinding::Combined)
            .step_by(stride)
            .chain((separate..self.separate_texture_end).step_by(stride))
            .map(move |word| (word, self.words[word]))
    }

    /// Word `word` of the stage's handle buffer, as `DrawState::handles_buffer` lays it out:
    /// binds write only the words that layout copies, so every other word is zero.
    fn word(&self, word: usize) -> u32 {
        self.words.get(word).copied().unwrap_or(0)
    }

    fn image_words(&self, layout: HandleBuffer) -> impl Iterator<Item = (usize, u32)> + '_ {
        layout
            .handle_words(HandleBinding::Image)
            .map(|word| (word, self.words[word]))
    }

    fn sampler_words(&self, layout: HandleBuffer) -> impl Iterator<Item = (usize, u32)> + '_ {
        let separate = layout.handle_words(HandleBinding::SeparateSampler).start;
        (separate..self.separate_sampler_end)
            .step_by(layout.stride_words())
            .map(move |word| (word, self.words[word]))
    }
}

/// A storage buffer at an address a shader reads from a game uniform buffer, resolved at an
/// earlier draw: it stands while the address is the same and its range stands.
#[derive(Clone, Copy)]
struct GameStorage {
    address: u64,
    span: PoolSpan,
    resolved: ResolvedRange,
}
/// Bindings and render state retained by one NVN queue.
pub(crate) struct QueueDrawState {
    programs: programs::ProgramBindings,
    compute_push:
        [[u8; crate::program::compute_bank::PUSH_BYTES]; crate::program::compute_bank::PUSH_BLOCKS],
    uniforms: [[Option<(u64, u64)>; UNIFORM_BINDINGS]; STAGES],
    /// Compute buffer bindings resolved as storage descriptors, uniform slots followed by storage slots.
    compute_storage: [Option<(u64, resources::StorageRange)>; UNIFORM_BINDINGS + STORAGE_BINDINGS],
    /// Each uniform binding's range, resolved at the first draw that reads it after its bind.
    uniform_ranges: [[Option<ResolvedRange>; UNIFORM_BINDINGS]; STAGES],
    /// The pool generation a uniform binding's pool was last looked up under, and the bytes of the
    /// buffer the pool holds, for the storage buffer addresses a stage reads there.
    uniform_held: [[Option<(u64, u64)>; UNIFORM_BINDINGS]; STAGES],
    storage: [[Option<(u64, u64)>; STORAGE_BINDINGS]; STAGES],
    /// The game storage buffers resolved at earlier draws, by stage and by the descriptor's
    /// place among the program's storage buffers.
    game_storage: [[Option<GameStorage>; STORAGE_BINDINGS]; STAGES],
    // Exchange the handle allocation with its queue without copying its words.
    handles: Box<[StageHandles; STAGES]>,
    root_tables: resources::RootTables,
    vertex_buffers: [Option<(u64, u64)>; VERTEX_STREAMS],
    /// Each vertex buffer's range, resolved at the first draw that reads it after its bind.
    vertex_ranges: [Option<ResolvedRange>; VERTEX_STREAMS],
    attributes: [u32; VERTEX_ATTRIBUTES],
    streams: [(u32, u32); VERTEX_STREAMS],
    texture_pool: Option<u32>,
    sampler_pool: Option<u32>,
    states: States,
    render_enabled: bool,
    render_condition: Option<(u64, DriverComparison)>,
    resolution: condition::Resolution,
    /// The pool operands of the current gated run.
    condition_storage: Option<[PoolSpan; 2]>,
    condition_written: bool,
    primitive_restart: Option<u32>,
    provoking: vk::ProvokingVertexModeEXT,
    patch_size: u32,
    geometry_mode: GeometryMode,
    /// Each `Stencil` value of the front and back faces.
    stencil: [[u32; 2]; 3],
    /// The inclusive depth bounds, or none when the test is disabled.
    depth_bounds: Option<[f32; 2]>,
    alpha_test_value: f32,
    point_size: f32,
    /// The constant factor, clamp and slope factor of the polygon offset.
    polygon_offset: [f32; 3],
    depth_mode: DepthMode,
    origin: Origin,
    /// Each bound color target's format.
    target_formats: [Option<Format>; COLOR_TARGETS],
    target_samples: u32,
    /// The graphics state translations read, which state binds keep current.
    graphics: pipeline::IncrementalGraphics,
    transform_feedback: transform_feedback::TransformFeedbackState,
}
/// The bindings, vertex input and vertex buffers a draw sends, kept so that they allocate
/// nothing once they have grown.
#[derive(Default)]
struct Scratch {
    buffer_writes: Vec<PoolSpan>,
    image_writes: resources::ImageWrites,
    bindings: Vec<DriverDescriptor>,
    /// The words of the changed stage blocks, which `pushed` divides by stage.
    words: Vec<DriverWord>,
    /// The words of one part of a stage's block being resolved.
    resolved: Vec<DriverWord>,
    /// The stages of the draw's program, one bit each by stage index.
    bound_stages: u8,
    pushed: DriverPushed,
    array_elements: Vec<DriverBinding>,
    vertex_input: pipeline::VertexInput,
    vertex_buffers: Vec<DriverVertexBuffer>,
    /// Sent vertex bindings read through scratch copies, gathered again before each draw.
    gathered_vertices: Vec<(u32, PoolSpan)>,
}
impl Default for QueueDrawState {
    fn default() -> Self {
        let states = States::default();
        let depth_mode = DepthMode::MinusOneToOne;
        let target_formats = [None; COLOR_TARGETS];
        Self {
            graphics: pipeline::IncrementalGraphics::new(&states, depth_mode, &target_formats),
            programs: programs::ProgramBindings::default(),
            compute_push: [[0; crate::program::compute_bank::PUSH_BYTES];
                crate::program::compute_bank::PUSH_BLOCKS],
            uniforms: Default::default(),
            compute_storage: Default::default(),
            uniform_ranges: Default::default(),
            uniform_held: Default::default(),
            storage: Default::default(),
            game_storage: Default::default(),
            handles: Box::new(std::array::from_fn(|_| StageHandles::empty())),
            root_tables: resources::RootTables::default(),
            vertex_buffers: Default::default(),
            vertex_ranges: Default::default(),
            attributes: [0; VERTEX_ATTRIBUTES],
            streams: [(0, 0); VERTEX_STREAMS],
            texture_pool: None,
            sampler_pool: None,
            states,
            render_enabled: true,
            render_condition: None,
            resolution: condition::Resolution::Unresolved,
            condition_storage: None,
            condition_written: false,
            primitive_restart: None,
            provoking: vk::ProvokingVertexModeEXT::LAST_VERTEX,
            patch_size: 3,
            geometry_mode: GeometryMode::Classic,
            stencil: [[0, 0], [0xff, 0xff], [0xff, 0xff]],
            depth_bounds: None,
            alpha_test_value: 0.0,
            point_size: 1.0,
            polygon_offset: [0.0; 3],
            depth_mode,
            origin: Origin::LowerLeft,
            target_formats,
            target_samples: 1,
            transform_feedback: transform_feedback::TransformFeedbackState::default(),
        }
    }
}
impl DrawState {
    pub(crate) fn set_provoking_vertex(&mut self, value: u32) -> Result<(), HostDriverError> {
        let provoking = match value {
            0 => vk::ProvokingVertexModeEXT::FIRST_VERTEX,
            1 => vk::ProvokingVertexModeEXT::LAST_VERTEX,
            _ => {
                return Err(unsupported(
                    "nvnCommandBufferSetProvokingVertexMode",
                    format!("provoking vertex mode {value}"),
                ));
            }
        };
        if provoking != self.queue.provoking {
            self.queue.provoking = provoking;
            self.sent.pending.insert(Pending::RASTER);
        }
        Ok(())
    }
    pub(crate) fn set_geometry_mode(&mut self, value: u32) -> Result<(), HostDriverError> {
        let mode = match value {
            0 => GeometryMode::Classic,
            1 => GeometryMode::TaskMesh,
            2 => GeometryMode::Mesh,
            _ => {
                return Err(unsupported(
                    "nvnCommandBufferSetGeometryProcessingMode",
                    format!("geometry mode {value}"),
                ));
            }
        };
        if mode != self.queue.geometry_mode {
            self.queue.geometry_mode = mode;
            self.queue.graphics.generation = 0;
            self.program_input_changed(Changed::GRAPHICS);
        }
        Ok(())
    }

    /// Makes the surface of `texture` admit views in the format `view` shows it in, before its
    /// views are made. True when its host image was created again, whose views the bound
    /// targets may hold.
    ///
    /// # Errors
    /// Returns the format or device error when the host image cannot be created again.
    pub(crate) fn admit_view(
        &mut self,
        (texture, view): (&crate::texture::Texture, &crate::texture::View),
    ) -> Result<bool, HostDriverError> {
        let noted = self.images.note_view((texture, view));
        match (noted, &mut self.recorder) {
            (Some((surface, format)), Some(recorder)) => {
                self.images.widen_unless_admitted(surface, format, recorder)
            }
            _ => Ok(false),
        }
    }
    /// Makes the surface of image `image` admit image load and store, before a resolve from
    /// `source` writes it through a storage view. True when its host image was created again.
    ///
    /// # Errors
    /// Returns the format or device error when the host image cannot be created again.
    pub(crate) fn admit_resolve(
        &mut self,
        source: &jinnxd_vulkan::graphics::ImageView,
        image: u32,
    ) -> Result<bool, HostDriverError> {
        match &mut self.recorder {
            Some(recorder) if jinnxd_vulkan::graphics::resolves_through_storage(source) => {
                self.images.admit_storage(image, recorder)
            }
            _ => Ok(false),
        }
    }
    /// Copies `regions` of `source` into `destination`, scaled and converted as their formats
    /// need, filtering linearly where the device can filter `source`'s format.
    pub(crate) fn copy_filtered(
        &mut self,
        source: &Arc<jinnxd_vulkan::graphics::ImageView>,
        destination: &Arc<jinnxd_vulkan::graphics::ImageView>,
        regions: ([[i32; 2]; 2], [[i32; 2]; 2]),
    ) -> Result<(), HostDriverError> {
        let linear = Format::from_vulkan(source.format()).is_some_and(|format| {
            source.image().device().formats().optimal(
                vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
                &[format],
            )
        });
        self.recorder()
            .copy_image_scaled(source, destination, regions, linear)?;
        Ok(())
    }
    /// Makes the surface the display reads at process address `address` admit views in
    /// `format`. True when its host image was created again.
    ///
    /// # Errors
    /// Returns the format or device error when the host image cannot be created again.
    pub(crate) fn admit_presented(
        &mut self,
        address: u64,
        format: jinnxd_gpu::TextureFormatInfo,
    ) -> Result<bool, HostDriverError> {
        match (self.images.presented_surface(address), &mut self.recorder) {
            (Some(surface), Some(recorder)) => self.images.admit_format(surface, format, recorder),
            _ => Ok(false),
        }
    }
    /// Applies a registration or pool change to the tables and the arrays indexed by handle.
    /// True when a host image ended, whose views the bound targets may hold.
    pub(crate) fn apply_descriptors(
        &mut self,
        change: crate::descriptor_tables::DescriptorChange,
    ) -> bool {
        let ended = self.rename(&change);
        self.pool_arrays.changed(change.target());
        self.descriptors.apply(change);
        self.textures_changed();
        self.release_dropped();
        ended
    }
    /// Restores the registrations a pending batch needs, or the live registrations after it.
    /// Arrays and the program's texture properties follow the selected pools.
    #[cold]
    pub(crate) fn exchange_descriptors(
        &mut self,
        saved: &mut crate::descriptor_tables::DescriptorSnapshot,
    ) {
        use crate::descriptor_tables::DescriptorPool;
        for &change in saved.exchange(&mut self.descriptors) {
            self.pool_arrays.changed(change);
            if let (DescriptorPool::Textures(pool), slot) = change {
                if let Some(slot) = slot {
                    if let Some(texture) = self.descriptors.texture(pool, slot)
                        && self.images.dormant(texture.texture.image)
                    {
                        self.pool_arrays.cold.set(pool, slot);
                    }
                } else {
                    for (slot, image) in self.descriptors.registered_images(pool) {
                        if self.images.dormant(image) {
                            self.pool_arrays.cold.set(pool, slot);
                        }
                    }
                }
            }
        }
        self.textures_changed();
        self.release_dropped();
    }
    /// Counts the slots that name each surface across a texture registration or pool change,
    /// before the tables apply it. True when a host image ended.
    fn rename(&mut self, change: &crate::descriptor_tables::DescriptorChange) -> bool {
        use crate::descriptor_tables::DescriptorChange;
        match change {
            DescriptorChange::RegisterTexture {
                pool,
                slot,
                registration,
            } => {
                self.target_reads.registrations_changed();
                // Naming first keeps a surface registered again at its own slot from ending.
                let replaced = self.descriptors.texture(*pool, *slot);
                self.images.name(registration.texture.image, (*pool, *slot));
                replaced.is_some_and(|replaced| {
                    self.images.unname(replaced.texture.image, (*pool, *slot))
                })
            }
            DescriptorChange::AddTexturePool { id, .. }
            | DescriptorChange::ReleaseTexturePool(id) => {
                self.target_reads.registrations_changed();
                let mut ended = false;
                for (slot, image) in self.descriptors.registered_images(*id) {
                    ended |= self.images.unname(image, (*id, slot));
                }
                ended
            }
            _ => false,
        }
    }
    /// Drops the images of a finalized memory pool, `images`, which this sorts, and the texture
    /// registrations that name them. A registration outlives its texture's pool where the game
    /// leaves it in a texture pool; once the pool retires its image ids name new images, so its
    /// element reads as missing, as an unregistered one does, until the game makes the texture
    /// again (`returned_registrations`). Returns the registrations of the dropped ones whose
    /// textures the game made again before this release. The pool's storage is finalized, so its
    /// images write nothing into it; a virtual image's writes go to the physical pages it leaves.
    pub(crate) fn release_images(
        &mut self,
        images: &mut [u32],
    ) -> Result<Vec<crate::descriptor_tables::DescriptorChange>, HostDriverError> {
        self.images
            .flush_pending_eviction_saves_for_images(images)?;
        if let Some(recorder) = &mut self.recorder {
            self.images
                .store_released_pages(images.iter().copied(), &mut self.pools, recorder)?;
        }
        self.images.release(images);
        images.sort_unstable();
        let dropped = self.descriptors.drop_textures_of(images);
        if dropped.is_empty() {
            return Ok(Vec::new());
        }
        for (pool, slot) in dropped {
            self.pool_arrays.texture_changed(pool, slot);
        }
        self.textures_changed();
        self.release_dropped();
        Ok(self
            .images
            .placed()
            .flat_map(|(image, address, description)| {
                self.returned_registrations(image, address, description)
            })
            .collect())
    }
    /// The registrations that show image `image` of `description`, new at GPU address `address`:
    /// those of the textures that lay there with its layout until their memory pool ended.
    pub(crate) fn returned_registrations(
        &self,
        image: u32,
        address: u64,
        description: &crate::texture::Description,
    ) -> Vec<crate::descriptor_tables::DescriptorChange> {
        self.descriptors
            .ended
            .served_by(image, address, description)
            .into_iter()
            .map(|((pool, slot), registration)| {
                crate::descriptor_tables::DescriptorChange::RegisterTexture {
                    pool,
                    slot,
                    registration,
                }
            })
            .collect()
    }
    /// Releases the views and heap elements the descriptor tables and arrays dropped.
    fn release_dropped(&mut self) {
        // Views exist only once the recorder does.
        let Some(recorder) = &mut self.recorder else {
            return;
        };
        for view in self.descriptors.dropped_views.drain(..) {
            recorder.release_view(view);
        }
        for view in self.descriptors.dropped_buffer_views.drain(..) {
            recorder.release_buffer_view(view);
        }
        recorder.retire(self.pool_arrays.removed.drain(..));
        for heap in self.pool_arrays.removed_heaps.drain(..) {
            recorder.release_heap(heap);
        }
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a part of the executor's state that draws own or share"
    )]
    pub(crate) fn new(
        memory: RetainedProcessMemory,
        uniform_pages: Arc<UniformPages>,
        family: &'static Family,
        unsaved_surfaces: Arc<UnsavedSurfaces>,
        finalized_pools: FinalizedPools,
        open_saves: Arc<OpenSaves>,
        created_programs: Arc<CreatedPrograms>,
        address_store_gate: Arc<crate::executor::AddressStoreGate>,
        graphics_constant_buffer_size: Option<usize>,
        forced_anisotropy: Option<f32>,
        program_replacements: jinnxd_mods::ProgramReplacements,
        replacement_outcomes: Arc<jinnxd_vulkan::compute::ReplacementOutcomes>,
        task_stage: crate::TaskStage,
        large_level_conversion: jinnxd_gpu::LargeLevelConversion,
    ) -> Self {
        Self {
            finalized_pools,
            open_saves,
            created_programs,
            created_program_workers: None,
            family,
            constant_slots: resources::ConstantSlots::new(family),
            indirect_first_instance: false,
            max_indirect_draws: 0,
            mesh_draw_limits: [0; 2],
            common_mesh_draw_limit: 0,
            index_type_uint8: false,
            depth_bounds: false,
            translation_parameters: None,
            storage_alignment: 1,
            resource_alignment: 1,
            descriptors: DescriptorTables::default(),
            pool_arrays: pool_arrays::PoolArrays::default(),
            target_reads: target_reads::BoundTargetReads::default(),
            queue: Box::default(),
            programs: programs::Programs::default(),
            samplers: HashMap::new(),
            forced_anisotropy,
            program_replacements,
            replacement_outcomes,
            requested_task_stage: task_stage,
            large_level_conversion,
            indirect_task_warnings: rustc_hash::FxHashSet::default(),
            zeros: None,
            discards: None,
            unheld_warnings: rustc_hash::FxHashSet::default(),
            indirect_parameters: None,
            constant_ranges: [None; STAGES],
            storage_extents: [[None; STORAGE_BINDINGS]; STAGES],
            storage_claims: [[None; STORAGE_BINDINGS]; STAGES],
            images: HostImages::new(unsaved_surfaces),
            pools: HostPools::new(memory, uniform_pages),
            address_store_gate,
            reports: ReportRegistry::default(),
            operand_writes: condition::OperandWrites::default(),
            packed_compute: Default::default(),
            driver_buffers: std::array::from_fn(|_| [None, None]),
            driver_constants_cache: resources::DriverConstantsCache::default(),
            graphics_constant_buffer_size,
            support: [None, None],
            blocks: blocks::BlockShadows::default(),
            recorder: None,
            scratch: Scratch::default(),
            address_writes: Vec::new(),
            version_bytes: Vec::new(),
            sent: SentDrawState::default(),
            cached_budget: None,
        }
    }
    /// Exchanges only the queue's bindings and render state.
    pub(crate) fn exchange_bindings(&mut self, other: &mut Box<QueueDrawState>) {
        std::mem::swap(&mut self.queue, other);
        self.queue.graphics.generation = 0;
        self.target_reads.handles_replaced();
        self.forget_found_program();
        self.programs.note_memory_change();
        self.packed_compute.invalidate();
        self.pool_arrays.invalidate_materialized();
        self.driver_buffers = Default::default();
        self.driver_constants_cache.invalidate_all();
        self.blocks.mark_every(blocks::Dirty::ALL);
        self.sent.pending = Pending::ALL;
        self.sent.dirty_blends = u8::MAX;
    }
    /// Starts the recorder and submit threads; `wake` wakes the executor once a present's
    /// epoch is submitted, and `stopping` is set once the game is stopping. Returns the
    /// driver's timeline.
    pub(crate) fn start(
        &mut self,
        wake: Box<dyn Fn() + Send + Sync>,
        stopping: Arc<AtomicBool>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Arc<Parts>, HostDriverError> {
        let device = context.gal().device().clone();
        if let Some(size) = &mut self.graphics_constant_buffer_size {
            *size = (*size).min(device.limits().max_uniform_buffer_range as usize);
        }
        self.indirect_first_instance = device.features().draw_indirect_first_instance != 0;
        self.index_type_uint8 = device.enabled_features().index_type_uint8;
        self.depth_bounds = device.enabled_features().depth_bounds;
        let (translation, applied) = translation::translation(
            &device,
            self.family.handles.slot,
            self.forced_anisotropy,
            self.requested_task_stage,
        );
        let task_stage = translation.task_stage;
        if task_stage != self.requested_task_stage {
            log::warn!(target: "Nvn", "the Task stage setting is not applied: the device lacks indirect draw counts, multiple indirect draws, or shader draw parameters");
        }
        self.translation_parameters = Some(translation);
        self.created_program_workers = Some(created_programs::Workers::start(
            self.created_programs.clone(),
            &created_programs::Preparation {
                compiler: context.created_program_compiler(translation),
                isa: self.family.control.isa(),
                replacements: self.program_replacements.clone(),
                outcomes: self.replacement_outcomes.clone(),
            },
        ));
        if applied.is_none()
            && self.forced_anisotropy.is_some()
            && device.features().sampler_anisotropy != 0
        {
            log::warn!(target: "Nvn", "the Texture filtering level is not applied: the device's sampler limit cannot hold each sampler twice");
        }
        self.forced_anisotropy = applied;
        let capabilities = device.capabilities();
        let [mesh, mut task] = capabilities.mesh_draw_limits();
        if task_stage == crate::TaskStage::Compute {
            // A task draw is a dispatch and one indirect draw per task workgroup.
            let limits = device.limits();
            task = task
                .min(limits.max_compute_work_group_count[0])
                .min(limits.max_draw_indirect_count);
        }
        self.mesh_draw_limits = [mesh, task];
        self.common_mesh_draw_limit = mesh.min(task);
        self.max_indirect_draws = if self.indirect_first_instance
            && capabilities.draw_indirect_count
            && device.features().multi_draw_indirect != 0
            && device.enabled_features().shader_draw_parameters
        {
            device.limits().max_draw_indirect_count
        } else {
            0
        };
        self.storage_alignment = capabilities.storage_buffer_offset_alignment;
        self.resource_alignment = capabilities.min_resource_alignment;
        let gal = context.gal();
        // Programs reach buffers through the device addresses of their stage blocks.
        gal.address_guest_buffers()?;
        let mut recorder = DriverRecorder::new(gal, wake, stopping)?;
        let buffer = gal.create_owned_buffer(DRAW_PARAMETER_BYTES as i32, BufferAccess::DEFAULT)?;
        let range = DriverRange {
            buffer: recorder.add_buffer(*buffer)?,
            offset: 0,
            size: DRAW_PARAMETER_BYTES,
        };
        self.indirect_parameters = Some((buffer, range));
        let parts = recorder.parts().clone();
        // Only integrated GPUs with verified guest-memory imports for all pool buffer bindings
        // use the import path; other devices keep pools resident, with the import as fallback.
        // Where address segments bind device memory only, every pool is resident in the homes
        // of its units, without an import.
        match crate::guest_memory_import(&device).filter(|_| !device.segment_unit_homes()) {
            Some(import) if device.is_integrated() => {
                self.pools.start_imported(import, (**gal).clone())
            }
            fallback => self.pools.start_resident(
                device.clone(),
                (**gal).clone(),
                parts.clone(),
                self.finalized_pools.clone(),
                fallback,
            ),
        }
        self.recorder = Some(recorder);
        self.images.start(
            context.guest_images(
                self.finalized_pools.clone(),
                self.open_saves.clone(),
                self.large_level_conversion,
            ),
            parts.clone(),
        );
        Ok(parts)
    }
    /// How programs are translated on the device.
    fn translation_parameters(&self) -> &jinnxd_gpu::HostDriverTranslation {
        self.translation_parameters
            .as_ref()
            .expect("the executor starts before drawing")
    }
    /// The device's capabilities that translation reads.
    fn shader_host(&self) -> HostCapabilities {
        self.translation_parameters().host
    }
    /// Removes a finalized pool, as `HostPools::release`.
    pub(crate) fn release_pool(
        &mut self,
        id: u32,
    ) -> Result<Vec<jinnxd_vulkan::gal::OwnedBuffer>, HostDriverError> {
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before pools release");
        self.pools.release(id, recorder)
    }
    /// Stages hot GPU-written resident pool pages into the host-cached readback ring.
    pub(crate) fn stage_hot_pool_readbacks(&mut self) -> Result<(), HostDriverError> {
        let recorder = self.recorder.as_mut().expect("an active executor");
        self.pools.stage_hot_readbacks(recorder)?;
        self.images.send_writes(recorder);
        self.images.stage_cpu_read_surfaces(recorder)
    }
    /// Tells saves which part holds the writes to images sent so far.
    pub(crate) fn send_writes(&mut self) {
        let recorder = self.recorder.as_mut().expect("an active executor");
        self.images.send_writes(recorder);
    }
    /// Protects pool pages and texture storage again when a fault on them came before their GPU
    /// write was handed over.
    pub(crate) fn rearm_incomplete_saves(&mut self) -> Result<(), HostDriverError> {
        self.images.rearm_incomplete_saves()?;
        self.pools.rearm_incomplete_saves()
    }
    /// Starts a submission's CPU write syncs of the resident pools.
    pub(crate) fn begin_submission_sync(&mut self) {
        self.pools.begin_submission_sync();
        self.programs.note_memory_change();
    }
    /// Returns the current device-local `(usage, budget)`, the budget less the load room
    /// (`load_room`), reusing a recent low-pressure reading adjusted by tracked device-local
    /// allocations so steady-state presents avoid kernel ioctls.
    fn device_local_budget(&mut self, device: &jinnxd_vulkan::Device) -> Option<(u64, u64)> {
        let current_bytes = device.memory_stats().device_local_bytes;
        if let Some(cached) = &self.cached_budget {
            let (usage, budget) = cached.budget?;
            let adjusted_usage = if current_bytes >= cached.device_local_bytes {
                usage.saturating_add(current_bytes - cached.device_local_bytes)
            } else {
                usage.saturating_sub(cached.device_local_bytes - current_bytes)
            };
            // Measured against the budget less the load room, which eviction compares with.
            let pressure_limit = budget.saturating_mul(BUDGET_PRESSURE_REFRESH_PERCENT) / 100;
            if adjusted_usage < pressure_limit
                && current_bytes.abs_diff(cached.device_local_bytes) < BUDGET_REFRESH_DELTA_BYTES
                && cached.queried_at.elapsed() < BUDGET_REFRESH_INTERVAL
            {
                return Some((adjusted_usage, budget));
            }
        }
        let budget = device
            .device_local_budget()
            .map(|(usage, budget)| (usage, budget - self.load_room(device, budget)));
        self.cached_budget = Some(CachedBudget {
            budget,
            device_local_bytes: current_bytes,
            queried_at: HostInstant::now(),
        });
        budget
    }
    /// The bytes of `budget` left free for an area load (`LOAD_ROOM_DIVISOR`), on a GPU that
    /// shares the processor's memory.
    fn load_room(&self, device: &jinnxd_vulkan::Device, budget: u64) -> u64 {
        if !device.is_integrated() {
            return 0;
        }
        let console_memory = match self.family.switch2 {
            true => SWITCH2_CONSOLE_MEMORY,
            false => SWITCH1_CONSOLE_MEMORY,
        };
        (console_memory.bytes() / LOAD_ROOM_DIVISOR).min(budget / LOAD_ROOM_DIVISOR)
    }
    /// Present-time residency upkeep: demotes and evicts resident pool chunks and evicts idle
    /// host images under VRAM pressure. True when a host image was evicted.
    pub(crate) fn on_present(&mut self) -> Result<bool, HostDriverError> {
        let device = {
            let recorder = self
                .recorder
                .as_mut()
                .expect("the executor starts before present");
            recorder.presented();
            recorder.device().clone()
        };
        let budget = self.device_local_budget(&device);
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before present");
        if self
            .images
            .current_frame()
            .is_multiple_of(UNUSED_MEMORY_INTERVAL_FRAMES)
        {
            recorder.release_unused_memory();
        }
        let held_free = recorder.held_free_image_bytes();
        // Free ranges of held memory take new images without the device.
        let budget =
            budget.map(|(usage, budget)| (usage.saturating_sub(held_free.unwrap_or(0)), budget));
        self.pools.on_present(budget, recorder)?;
        // Idle arrays leave eager materialization before the eviction below.
        if self.pool_arrays.demote_idle_eager(HostInstant::now()) {
            self.images.invalidate_eviction_cooldown();
        }
        let pool_arrays = &self.pool_arrays;
        let (evicted_slots, evicted_any) = self.images.evict_under_budget_pressure(
            &device,
            budget,
            held_free,
            &mut self.pools,
            recorder,
            |id| pool_arrays.holds_surface(id),
        )?;
        if !evicted_slots.is_empty() {
            if let Some(recorder) = &mut self.recorder {
                self.pool_arrays
                    .dematerialize_slots(&evicted_slots, recorder);
            }
            for (pool, slot) in evicted_slots {
                self.descriptors.drop_resolution(pool, slot);
            }
            self.textures_changed();
            self.release_dropped();
        }
        if let Some(recorder) = &mut self.recorder {
            self.images.convert_waiting_levels(recorder);
        }
        if self.pools.has_deferred_binds() {
            self.send_deferred_binds()?;
        }
        Ok(evicted_any)
    }
    /// Saves the GPU writes of `address..address + size` in pool `pool_id` into process memory
    /// before a CPU read, waiting for them where they are in flight.
    pub(crate) fn ensure_pool_host_readable(
        &mut self,
        pool_id: Option<u32>,
        address: u64,
        size: u64,
    ) -> Result<(), HostDriverError> {
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before host readback");
        self.pools
            .ensure_host_readable(pool_id, address, size, recorder)
    }
    /// Saves the completed GPU writes of `address..address + size` in pool `pool_id` into
    /// process memory, without waiting for work in flight.
    pub(crate) fn sync_pool_host_readable_completed(
        &self,
        pool_id: Option<u32>,
        address: u64,
        size: u64,
    ) -> Result<(), HostDriverError> {
        self.pools
            .sync_host_readable_completed(pool_id, address, size)
    }
    /// The epoch the driver records into.
    fn recording_epoch(&self) -> u64 {
        self.recorder
            .as_ref()
            .expect("the executor starts before recording")
            .epoch()
    }
    /// The driver's recording.
    pub(crate) fn recorder(&mut self) -> &mut DriverRecorder {
        self.recorder
            .as_mut()
            .expect("the executor starts before recording")
    }
    /// Ends the epoch: the commands recorded so far are submitted as one part, after the
    /// parts before it; work recorded after follows them.
    pub(crate) fn hand_over(&mut self) -> Result<(), HostDriverError> {
        self.images.flush_active_render_targets();
        self.commit_updates()?;
        // The copies belong to the epoch of the draws: a save counts these stored after its end.
        self.copy_out_block_targets()?;
        if self.pools.has_arrivals() {
            let recorder = self.recorder.as_mut().expect("an active executor");
            self.pools.materialize_arrivals(recorder)?;
        }
        let recorder = self.recorder.as_mut().expect("an active executor");
        self.pools.stage_hot_readbacks(recorder)?;
        self.images.send_writes(recorder);
        self.images.stage_cpu_read_surfaces(recorder)?;
        recorder.hand_over()?;
        if self.pools.has_deferred_binds() {
            let recorder = self.recorder.as_mut().expect("an active executor");
            self.pools.send_deferred_binds(recorder)?;
        }
        self.rearm_incomplete_saves()
    }

    /// Hands the work over and sends the binds that waited for the command that queued them,
    /// which change the memory bound units show.
    #[cold]
    pub(crate) fn send_deferred_binds(&mut self) -> Result<(), HostDriverError> {
        self.hand_over()
    }
    /// Loads image regions in command order at a refresh point, which follows submitted work;
    /// `entry` is the entry whose work reached the refresh point, named in errors.
    pub(crate) fn refresh_images(
        &mut self,
        refresh: Refresh,
        entry: &'static str,
    ) -> Result<(), HostDriverError> {
        let recorder = self
            .recorder
            .as_mut()
            .expect("the executor starts before drawing");
        self.images
            .refresh(recorder, refresh, (&mut self.pools, entry))
    }
    pub(crate) fn set_render_enable(&mut self, enable: u8) {
        self.queue.render_enabled = enable != 0;
        self.queue.render_condition = None;
    }
    pub(crate) fn set_render_condition(&mut self, address: u64, comparison: DriverComparison) {
        self.queue.render_enabled = true;
        self.queue.render_condition = Some((address, comparison));
    }
    /// `SetStencilRef(face, value)` and the masks' equivalents.
    pub(crate) fn set_stencil(&mut self, kind: Stencil, faces: u64, value: u64) {
        let values = &mut self.queue.stencil[kind as usize];
        let before = *values;
        for (face, bit) in [FACE_FRONT, FACE_BACK].into_iter().enumerate() {
            if faces & bit != 0 {
                values[face] = value as u32;
            }
        }
        if *values != before {
            self.sent.pending.insert(Pending::DEPTH_STENCIL);
        }
    }
    /// The alpha test value and the point size are pushed (`pushed_values`); no translation
    /// reads them.
    pub(crate) fn set_alpha_test_value(&mut self, value: f32) {
        self.queue.alpha_test_value = value;
    }
    pub(crate) fn set_point_size(&mut self, size: f32) {
        self.queue.point_size = size;
    }
    /// The constant factor, clamp and slope factor.
    pub(crate) fn set_polygon_offset(&mut self, offset: [f32; 3]) {
        if self.queue.polygon_offset.map(f32::to_bits) != offset.map(f32::to_bits) {
            self.queue.polygon_offset = offset;
            self.sent.pending.insert(Pending::RASTER);
        }
    }
    /// The API family of the game's driver.
    pub(crate) fn family(&self) -> &'static Family {
        self.family
    }
    pub(crate) fn set_viewport_swizzle(&mut self, swizzle: u32) {
        if self.queue.graphics.set_viewport_swizzle(swizzle) {
            self.program_input_changed(Changed::GRAPHICS);
        }
    }
    pub(crate) fn set_device_modes(&mut self, depth_mode: DepthMode, origin: Origin) {
        if self.queue.depth_mode != depth_mode {
            self.queue.depth_mode = depth_mode;
            if self.queue.graphics.set_depth_mode(depth_mode) {
                self.program_input_changed(Changed::GRAPHICS);
            }
            self.sent.pending.insert(Pending::DEPTH_STENCIL);
        }
        if self.queue.origin != origin {
            self.queue.origin = origin;
            self.sent.pending.insert(Pending::RASTER);
        }
    }
    pub(crate) fn set_target_formats(&mut self, formats: [Option<Format>; COLOR_TARGETS]) {
        if self.queue.target_formats != formats {
            self.queue.target_formats = formats;
            if self.queue.graphics.set_target_formats(&formats) {
                self.program_input_changed(Changed::GRAPHICS);
            }
            self.sent.pending.insert(Pending::SUPPORT);
        }
    }
    pub(crate) fn set_target_samples(&mut self, samples: u32) {
        if self.queue.target_samples != samples {
            self.queue.target_samples = samples;
            self.sent.pending.insert(Pending::MULTISAMPLE);
            self.sent.pending.insert(Pending::SUPPORT);
        }
    }
    /// `BindUniformBuffer(stage, index, address, size)` and the storage equivalent.
    pub(crate) fn bind_buffer(
        &mut self,
        command: &Command,
        storage: bool,
    ) -> Result<(), HostDriverError> {
        let [stage, index, address, size] = command.arguments();
        self.set_buffer(command, storage, stage, index, address, size)
    }
    /// `BindUniformBuffers(stage, first, count, ranges)`: 16 bytes per range.
    pub(crate) fn bind_buffers(
        &mut self,
        command: &Command,
        data: &[u8],
        storage: bool,
    ) -> Result<(), HostDriverError> {
        let [stage, first] = command.arguments();
        for (offset, range) in data.chunks_exact(16).enumerate() {
            let address = u64::from_le_bytes(range[..8].try_into().unwrap());
            let size = u64::from_le_bytes(range[8..].try_into().unwrap());
            self.set_buffer(
                command,
                storage,
                stage,
                first.saturating_add(offset as u64),
                address,
                size,
            )?;
        }
        Ok(())
    }
    fn set_buffer(
        &mut self,
        command: &Command,
        storage: bool,
        stage: u64,
        index: u64,
        address: u64,
        size: u64,
    ) -> Result<(), HostDriverError> {
        let range = (address != 0 && size != 0).then_some((address, size));
        let slot = match storage {
            true => slot(&mut self.queue.storage, stage, index),
            false => slot(&mut self.queue.uniforms, stage, index),
        };
        let slot = slot.ok_or_else(|| out_of_range(command, "stage or binding", [stage, index]))?;
        if *slot == range {
            return Ok(());
        }
        let size_changed = slot.map(|(_, size)| size) != range.map(|(_, size)| size);
        *slot = range;
        if stage == COMPUTE as u64 {
            if !storage {
                self.packed_compute.invalidate();
            }
            self.queue.compute_storage
                [index as usize + if storage { UNIFORM_BINDINGS } else { 0 }] = None;
        }
        // The slot exists, so both indices are in range.
        let (stage, index) = (stage as usize, index as usize);
        if storage {
            self.blocks.stages[stage].mark(blocks::Dirty::part(blocks::Dirty::STORAGE));
            self.blocks
                .bank_changed(stage, usize::from(self.family.constants.slot));
            self.forget_driver_buffer(stage, resources::DriverBuffer::Constants);
        } else {
            self.queue.uniform_ranges[stage][index] = None;
            self.queue.uniform_held[stage][index] = None;
            if let Some(slot) = self.constant_slots.uniform_slot(index) {
                self.blocks.bank_changed(stage, slot);
            }
            if stage == COMPUTE {
                // A compute program can read a uniform binding's record as a storage address.
                self.blocks.stages[stage].mark(blocks::Dirty::part(blocks::Dirty::STORAGE));
                self.forget_driver_buffer(COMPUTE, resources::DriverBuffer::Constants);
            }
            if size_changed {
                self.program_input_changed(Changed::BUFFER_SIZES);
            }
        }
        Ok(())
    }
    /// Binds a single handle into the chosen range of a stage's handle buffer.
    pub(crate) fn bind_handle(
        &mut self,
        command: &Command,
        binding: HandleBinding,
    ) -> Result<(), HostDriverError> {
        let [stage, index, handle] = command.arguments();
        self.set_handle(command, binding, stage, index, handle)
    }
    /// Binds consecutive handles from the copied or submit-time array.
    pub(crate) fn bind_handles(
        &mut self,
        command: &Command,
        data: &[u8],
        binding: HandleBinding,
    ) -> Result<(), HostDriverError> {
        let [stage, first] = command.arguments();
        for (offset, handle) in data.chunks_exact(8).enumerate() {
            let handle = u64::from_le_bytes(handle.try_into().unwrap());
            self.set_handle(
                command,
                binding,
                stage,
                first.saturating_add(offset as u64),
                handle,
            )?;
        }
        Ok(())
    }
    fn set_handle(
        &mut self,
        command: &Command,
        binding: HandleBinding,
        stage: u64,
        index: u64,
        handle: u64,
    ) -> Result<(), HostDriverError> {
        let layout = self.family.handles;
        let stride = layout.stride_words();
        let mut words = layout.handle_words(binding);
        let word = (index as usize)
            .checked_mul(stride)
            .and_then(|index| words.nth(index))
            .filter(|_| (stage as usize) < STAGES)
            .ok_or_else(|| out_of_range(command, "stage or binding", [stage, index]))?;
        let handles = &mut self.queue.handles[stage as usize];
        let low = handle as u32;
        // An image handle fills both words of its binding where the layout gives it two.
        let words = [low, (handle >> u32::BITS) as u32];
        let width = match binding {
            HandleBinding::Image => stride.min(words.len()),
            HandleBinding::Combined
            | HandleBinding::SeparateTexture
            | HandleBinding::SeparateSampler => 1,
        };
        let slot = &mut handles.words[word..word + width];
        if slot == &words[..width] {
            // The same handle bound again wakes a texture placed over since it was bound.
            let names_cold = !matches!(binding, HandleBinding::SeparateSampler)
                && low != 0
                && self.queue.texture_pool.is_some_and(|pool| {
                    let slot = low & self.family.encoding.texture_id_mask;
                    self.pool_arrays.cold.wakes(pool, slot)
                });
            if !names_cold {
                return Ok(());
            }
        }
        let previous = slot[0];
        slot.copy_from_slice(&words[..width]);
        match binding {
            HandleBinding::Combined | HandleBinding::Image => {}
            HandleBinding::SeparateTexture => {
                handles.separate_texture_end = handles.separate_texture_end.max(word + 1);
            }
            HandleBinding::SeparateSampler => {
                handles.separate_sampler_end = handles.separate_sampler_end.max(word + 1);
            }
        }
        let shadow = &mut self.blocks.stages[stage as usize];
        shadow.mark(blocks::Dirty::bank(usize::from(layout.slot)));
        shadow.mark(blocks::Dirty::part(
            blocks::Dirty::HANDLES | blocks::Dirty::TEXTURES,
        ));
        self.program_input_changed(Changed::stage_textures(stage as usize));
        self.forget_driver_buffer(stage as usize, resources::DriverBuffer::Handles);
        if matches!(
            binding,
            HandleBinding::Combined | HandleBinding::SeparateTexture
        ) {
            let pool = self.queue.texture_pool;
            let mask = self.family.encoding.texture_id_mask;
            self.target_reads
                .handle_changed(stage as usize, pool, [previous, low], mask);
            if let Some(cold) =
                self.pool_arrays
                    .handle_changed(stage as usize, pool, [previous, low], mask)
            {
                self.wake_slot(cold)?;
            }
        } else if matches!(binding, HandleBinding::Image)
            && low != 0
            && let Some(pool) = self.queue.texture_pool
        {
            let slot = low & self.family.encoding.texture_id_mask;
            if self.pool_arrays.cold.wakes(pool, slot) {
                self.wake_slot((pool, slot))?;
            }
        }
        Ok(())
    }
    /// A bound handle names cold slot `slot` of texture pool `pool` that is not refused: the
    /// surface its registration names wakes if dormant, and the slot is no longer cold.
    #[cold]
    fn wake_slot(&mut self, (pool, slot): (u32, u32)) -> Result<(), HostDriverError> {
        self.pool_arrays.cold.clear(pool, slot);
        let (Some(registration), Some(recorder)) =
            (self.descriptors.texture(pool, slot), self.recorder.as_mut())
        else {
            return Ok(());
        };
        self.images
            .wake_named(registration.texture.image, &mut self.pools, recorder)
    }
    /// Learns of a new image. The slots naming surfaces it absorbed show it from their next
    /// use; the slots naming surfaces it turned dormant become cold. True when a host image
    /// ended, whose views the bound targets may hold.
    ///
    /// # Errors
    /// Returns the error of an absorbed surface's save.
    pub(crate) fn add_image(
        &mut self,
        image: crate::image_table::NewImage,
    ) -> Result<bool, HostDriverError> {
        self.pools.note_image_backing(&image);
        if !image.absorbed.is_empty()
            && let Some(recorder) = &mut self.recorder
        {
            self.images.store_released_pages(
                image.absorbed.iter().map(|&(id, _)| id),
                &mut self.pools,
                recorder,
            )?;
        }
        let ended = self.images.add(image)?;
        let moved = !self.images.moved_slots.is_empty();
        if moved {
            self.target_reads.registrations_changed();
        }
        for (pool, slot) in self.images.moved_slots.drain(..) {
            self.pool_arrays.texture_changed(pool, slot);
            self.descriptors.drop_resolution(pool, slot);
        }
        self.cool_dormant_slots();
        if moved {
            self.textures_changed();
            self.release_dropped();
        }
        Ok(ended)
    }
    /// The game made a texture of image `id` again, which owns its storage again
    /// (`HostImages::place_again`). True when a host image ended, whose views the bound targets
    /// may hold.
    pub(crate) fn place_image_again(&mut self, id: u32) -> bool {
        let ended = self.images.place_again(id);
        self.cool_dormant_slots();
        ended
    }
    /// The slots naming surfaces that a placement turned dormant become cold.
    fn cool_dormant_slots(&mut self) {
        for (pool, slot) in self.images.dormant_slots.drain(..) {
            self.pool_arrays.cold.set(pool, slot);
        }
    }
    /// `BindVertexBuffer(index, address, size)`.
    pub(crate) fn bind_vertex_buffer(&mut self, command: &Command) -> Result<(), HostDriverError> {
        let [index, address, size] = command.arguments();
        self.set_vertex_buffer(command, index, address, size)
    }
    /// `BindVertexBuffers(first, count, ranges)`.
    pub(crate) fn bind_vertex_buffers(
        &mut self,
        command: &Command,
        data: &[u8],
    ) -> Result<(), HostDriverError> {
        let first = command.argument(0);
        for (offset, range) in data.chunks_exact(16).enumerate() {
            let address = u64::from_le_bytes(range[..8].try_into().unwrap());
            let size = u64::from_le_bytes(range[8..].try_into().unwrap());
            self.set_vertex_buffer(command, first.saturating_add(offset as u64), address, size)?;
        }
        Ok(())
    }
    fn set_vertex_buffer(
        &mut self,
        command: &Command,
        index: u64,
        address: u64,
        size: u64,
    ) -> Result<(), HostDriverError> {
        let slot = usize::try_from(index)
            .ok()
            .and_then(|index| self.queue.vertex_buffers.get_mut(index))
            .ok_or_else(|| out_of_range(command, "vertex buffer", [index, 0]))?;
        let range = (address != 0).then_some((address, size));
        if *slot != range {
            // The vertex input describes only the streams with a buffer.
            let change = if slot.is_some() == range.is_some() {
                Pending::VERTEX_BUFFERS
            } else {
                Pending::VERTEX_INPUT
            };
            *slot = range;
            self.queue.vertex_ranges[index as usize] = None;
            self.sent.pending.insert(change);
        }
        Ok(())
    }
    /// `BindVertexAttribState(count, attributes)`: the attributes it does not name are disabled.
    pub(crate) fn bind_attributes(
        &mut self,
        command: &Command,
        data: &[u8],
    ) -> Result<(), HostDriverError> {
        let count = data.len() / 4;
        if count > VERTEX_ATTRIBUTES {
            return Err(out_of_range(command, "attribute count", [count as u64, 0]));
        }
        let mut attributes = [0; VERTEX_ATTRIBUTES];
        for (slot, word) in attributes.iter_mut().zip(data.chunks_exact(4)) {
            *slot = u32::from_le_bytes(word.try_into().unwrap());
        }
        if attributes != self.queue.attributes {
            let old = self.queue.attributes;
            self.queue.attributes = attributes;
            if self.queue.graphics.set_attributes(
                &old,
                &self.queue.attributes,
                self.translation_parameters
                    .as_ref()
                    .map(|parameters| &parameters.host),
            ) {
                self.program_input_changed(Changed::GRAPHICS);
            }
            self.sent.pending.insert(Pending::VERTEX_INPUT);
        }
        Ok(())
    }
    /// `BindVertexStreamState(count, streams)`.
    pub(crate) fn bind_streams(
        &mut self,
        command: &Command,
        data: &[u8],
    ) -> Result<(), HostDriverError> {
        let count = data.len() / 8;
        if count > VERTEX_STREAMS {
            return Err(out_of_range(command, "stream count", [count as u64, 0]));
        }
        let mut streams = self.queue.streams;
        for (slot, stream) in streams.iter_mut().zip(data.chunks_exact(8)) {
            *slot = (
                u32::from_le_bytes(stream[..4].try_into().unwrap()),
                u32::from_le_bytes(stream[4..].try_into().unwrap()),
            );
        }
        if streams != self.queue.streams {
            self.queue.streams = streams;
            self.sent.pending.insert(Pending::VERTEX_INPUT);
        }
        Ok(())
    }
    pub(crate) fn set_texture_pool(&mut self, pool: Option<u32>) {
        if pool.is_some() && pool != self.queue.texture_pool {
            self.queue.texture_pool = pool;
            self.pool_arrays.texture_pool_changed();
            self.target_reads.handles_replaced();
            self.pool_arrays.invalidate_materialized();
            self.textures_changed();
        }
    }
    pub(crate) fn set_sampler_pool(&mut self, pool: Option<u32>) {
        if pool.is_some() && pool != self.queue.sampler_pool {
            self.queue.sampler_pool = pool;
            self.textures_changed();
        }
    }
    pub(crate) fn bind_color(&mut self, data: &[u8]) {
        let color = word(data, 0);
        if color != self.queue.states.color {
            let changed_enables =
                ((self.queue.states.color ^ color) >> state::color::BLEND_ENABLE_SHIFT) as u8;
            self.queue.states.color = color;
            if self.queue.graphics.set_color(color) {
                self.program_input_changed(Changed::GRAPHICS);
            }
            self.sent.pending.insert(Pending::COLOR_BLEND);
            if changed_enables != 0 {
                self.sent.dirty_blends |= changed_enables;
                self.sent.pending.insert(Pending::SUPPORT);
            }
        }
    }
    pub(crate) fn bind_blend(&mut self, data: &[u8]) {
        if let Ok(bytes) = <[u8; state::blend::SIZE]>::try_from(data) {
            let target = (state::blend::TARGET.of(word(data, 0)) as usize) % COLOR_TARGETS;
            let blend = &mut self.queue.states.blend[target];
            if *blend != bytes {
                *blend = bytes;
                if self.queue.graphics.set_blend(target, &bytes) {
                    self.program_input_changed(Changed::GRAPHICS);
                }
                self.sent.dirty_blends |= 1 << target;
                self.sent.pending.insert(Pending::COLOR_BLEND);
            }
        }
    }
    pub(crate) fn bind_channel_mask(&mut self, data: &[u8]) {
        let mask = word(data, 0);
        if self.queue.states.channel_mask != mask {
            self.queue.states.channel_mask = mask;
            self.sent.pending.insert(Pending::COLOR_BLEND);
        }
    }
    pub(crate) fn bind_depth_stencil(&mut self, data: &[u8]) {
        if let Ok(bytes) = data.try_into()
            && self.queue.states.depth_stencil != bytes
        {
            self.queue.states.depth_stencil = bytes;
            self.sent.pending.insert(Pending::DEPTH_STENCIL);
        }
    }
    pub(crate) fn bind_polygon(&mut self, data: &[u8]) {
        let polygon = word(data, 0);
        if self.queue.states.polygon != polygon {
            self.queue.states.polygon = polygon;
            self.sent.pending.insert(Pending::RASTER);
        }
    }
    pub(crate) fn bind_multisample(&mut self, data: &[u8]) {
        let before = self.queue.states.multisample;
        self.queue.states.multisample.bind(data);
        if self.queue.states.multisample != before {
            let flags = self.queue.states.multisample.flags();
            if self.queue.graphics.set_multisample(flags) {
                self.program_input_changed(Changed::GRAPHICS);
            }
            self.sent.pending.insert(Pending::MULTISAMPLE);
        }
    }
    /// `SetPrimitiveRestart(enable, index)`.
    pub(crate) fn set_primitive_restart(&mut self, command: &Command) {
        let [enable, index] = command.arguments();
        self.queue.primitive_restart = (enable as u8 != 0).then_some(index as u32);
    }

    /// Resolves the indirect record's buffer range without reading its contents.
    pub(crate) fn indirect_draw(
        &mut self,
        address: u64,
        indices: Option<Indices>,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Draw, HostDriverError> {
        if !self.indirect_first_instance {
            return Err(unsupported(entry, "indirect first instances on this host"));
        }
        let bytes = match indices {
            Some(_) => DRAW_ELEMENTS_INDIRECT_BYTES,
            None => DRAW_ARRAYS_INDIRECT_BYTES,
        };
        let (command_span, commands) = self.indirect_range(address, bytes, entry, context)?;
        Ok(Draw::Indirect {
            commands,
            command_span,
            gpu_count: None,
            count: 1,
            stride: bytes as u32,
            indices,
        })
    }

    pub(crate) fn mesh_tasks(
        &self,
        first: u32,
        groups: u32,
        entry: &'static str,
    ) -> Result<Draw, HostDriverError> {
        if first != 0 {
            return Err(unsupported(entry, "a nonzero first task workgroup"));
        }
        if groups > self.common_mesh_draw_limit {
            let task = self.queue.geometry_mode == GeometryMode::TaskMesh
                && self.queue.programs.shaders[crate::program::Stage::Task as usize].is_some();
            let limit = self.mesh_draw_limits[usize::from(task)];
            if groups > limit {
                return Err(unsupported(
                    entry,
                    format!("{groups} mesh workgroups, host limit {limit}"),
                ));
            }
        }
        Ok(Draw::MeshTasks {
            launch: MeshLaunch::Direct(groups),
        })
    }

    pub(crate) fn mesh_tasks_indirect(
        &mut self,
        address: u64,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Draw, HostDriverError> {
        // The record's first word is the workgroup count. The words after it are not
        // established and are not read; the draw starts at workgroup zero.
        if !address.is_multiple_of(align_of::<u32>() as u64) {
            return Err(unsupported(entry, "an unaligned indirect address"));
        }
        if let Some(groups) = self.known_workgroup_count(address, entry)? {
            return self.mesh_tasks(0, groups, entry);
        }
        // The GPU writes the count before the draw; the recorder stages it into a launch
        // record.
        let (_, count) = self.indirect_range(address, WORKGROUP_COUNT_BYTES, entry, context)?;
        if self.translation_parameters().task_stage == crate::TaskStage::Compute {
            self.warn_indirect_task_room(entry);
        }
        Ok(Draw::MeshTasks {
            launch: MeshLaunch::Indirect(count),
        })
    }

    /// Warns once per task program that its draws whose count the GPU reads run at most
    /// `INDIRECT_TASK_GROUPS` task workgroups, when the bound task stage runs as compute.
    #[cold]
    fn warn_indirect_task_room(&mut self, entry: &'static str) {
        let task = self.queue.programs.shaders[crate::program::Stage::Task as usize]
            .filter(|_| self.queue.geometry_mode == GeometryMode::TaskMesh);
        if let Some(task) = task
            && self.indirect_task_warnings.insert(task.code)
        {
            log::warn!(target: "Nvn", "{entry}: indirect draws of the task program at {:#x} run at most {} task workgroups", task.code, jinnxd_vulkan::driver::INDIRECT_TASK_GROUPS);
        }
    }
    /// The workgroup count at `address` when the CPU knows it in command order: no report,
    /// recorded GPU write or device-address store ordered before the read that can reach it is
    /// unfinished, and no host image holds newer bytes there.
    fn known_workgroup_count(
        &mut self,
        address: u64,
        entry: &'static str,
    ) -> Result<Option<u32>, HostDriverError> {
        if !self.operand_writes.ordered_address_stores_retired() {
            return Ok(None);
        }
        let span = self
            .pools
            .resolve_range((address, WORKGROUP_COUNT_BYTES), 1, entry)?;
        if span.is_composite() {
            return Ok(None);
        }
        let (start, size) = span.storage();
        if self.reports.read_in_flight(start, size) || self.images.has_native_storage(start, size) {
            return Ok(None);
        }
        let mut count = [0; WORKGROUP_COUNT_BYTES as usize];
        Ok(self
            .pools
            .read_in_command_order(start, &mut count)?
            .then(|| u32::from_le_bytes(count)))
    }

    pub(crate) fn counted_indirect_draw(
        &mut self,
        counted: CountedIndirect,
        indices: Option<Indices>,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Draw, HostDriverError> {
        if counted.maximum > self.max_indirect_draws {
            return Err(unsupported(entry, "the host's counted indirect draw limit"));
        }
        let indexed = indices.is_some();
        let record_bytes = if indexed {
            DRAW_ELEMENTS_INDIRECT_BYTES
        } else {
            DRAW_ARRAYS_INDIRECT_BYTES
        };
        let stride = if counted.maximum == 1 || counted.stride <= 0 {
            record_bytes as u32
        } else {
            let stride = counted.stride as u32;
            if u64::from(stride) < record_bytes || !stride.is_multiple_of(4) {
                return Err(unsupported(entry, "an invalid indirect stride"));
            }
            stride
        };
        let bytes = u64::from(counted.maximum - 1) * u64::from(stride) + record_bytes;
        let (command_span, commands) =
            self.indirect_range(counted.commands, bytes, entry, context)?;
        let (_, count) =
            self.indirect_range(counted.count, size_of::<u32>() as u64, entry, context)?;
        Ok(Draw::Indirect {
            commands,
            command_span,
            gpu_count: Some(count),
            count: counted.maximum,
            stride,
            indices,
        })
    }

    fn indirect_range(
        &mut self,
        address: u64,
        bytes: u64,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(PoolSpan, DriverRange), HostDriverError> {
        if !address.is_multiple_of(align_of::<u32>() as u64) {
            return Err(unsupported(entry, "an unaligned indirect address"));
        }
        let span = self.pools.resolve_range((address, bytes), 1, entry)?;
        if let Some(range) = self.segment_buffer_range(
            (address, bytes),
            Containment::Whole,
            RangeAccess::Read,
            entry,
            context,
        )? {
            return Ok((span, range));
        }
        if span.is_composite() {
            self.save_buffer_storage(span)?;
        }
        self.read_buffer_storage(span);
        let range = self.place_buffer(span, RangeAccess::Read, entry, context)?;
        Ok((span, range))
    }

    /// Runs a draw: `mode` is its `NVNdrawPrimitive`.
    pub(crate) fn draw(
        &mut self,
        mode: u64,
        draw: Draw,
        entry: &'static str,
        targets: &mut Targets,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Outcome, HostDriverError> {
        let program = self.program(BindPoint::Graphics, Some((mode, draw)), entry, context)?;
        let mut scratch = std::mem::take(&mut self.scratch);
        let drawn = self.draw_with(
            &program,
            &mut scratch,
            (mode, draw),
            entry,
            targets,
            context,
        );
        self.scratch = scratch;
        self.return_program(program);
        if !matches!(drawn, Ok(Outcome::Recorded)) {
            // The draw's pushed block changes may not have reached the recorder.
            self.blocks.mark_all();
        }
        drawn
    }
    fn draw_with(
        &mut self,
        program: &programs::FoundProgram,
        scratch: &mut Scratch,
        (mode, draw): (u64, Draw),
        entry: &'static str,
        targets: &mut Targets,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Outcome, HostDriverError> {
        scratch.bindings.clear();
        scratch.array_elements.clear();
        let finishes = self.pools.finishes();
        self.send_draw_state(mode, entry)?;
        if self.sent.pending.take(Pending::SUPPORT) {
            self.set_support(context);
        }
        let values = self.pushed_values(mode);
        self.resource_bindings(
            program,
            (
                BindPoint::Graphics,
                resources::Parameters::Draw(draw),
                values,
            ),
            scratch,
            entry,
            context,
        )?;
        if self.images.widened() {
            return Ok(Outcome::Widened);
        }
        if !matches!(draw, Draw::MeshTasks { .. }) {
            self.send_vertices(entry, scratch, context)?;
        }
        let (command, restart) = self.draw_command(draw, entry, context)?;
        let capture = self.draw_capture(&mut scratch.buffer_writes, entry, context)?;
        if self.pools.finishes() != finishes {
            return Ok(Outcome::Waited);
        }
        targets::write_use(self, targets)?;
        if self.pools.finishes() != finishes {
            return Ok(Outcome::Waited);
        }
        self.mark_shader_image_writes(scratch)?;
        targets.rendered(self)?;
        let recorder = self.recorder();
        recorder.set_primitive_restart(restart);
        recorder.draw(DriverDraw {
            program: program.linked.program(),
            task_program: program.linked.task_as_compute().map(|task| task.program()),
            command,
            stages: scratch.bound_stages,
            pushed: scratch.pushed,
            words: &scratch.words,
            capture,
        });
        self.store_access_images(scratch);
        self.finish_shader_buffer_writes(scratch)?;
        Ok(Outcome::Recorded)
    }

    fn indirect_index_range(
        &mut self,
        address: u64,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<DriverRange, HostDriverError> {
        let indices = (
            address,
            INDIRECT_INDEX_BYTES.min(SEGMENT_BYTES - (address & (SEGMENT_STRIDE - 1))),
        );
        if let Some(range) = self.segment_buffer_range(
            indices,
            Containment::Start,
            RangeAccess::Read,
            entry,
            context,
        )? {
            return Ok(range);
        }
        let recorder = self.recorder.as_mut().expect("an active executor");
        match self.pools.index_range(address, entry, recorder, context)? {
            IndexRange::Placed(range) => Ok(range),
            IndexRange::Composite(span) => self.place_draw_buffer(span, entry, context),
        }
    }
    /// The recorder's command for `draw`, with its indices placed, and whether it restarts
    /// primitives.
    fn draw_command(
        &mut self,
        draw: Draw,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(DriverDrawCommand, bool), HostDriverError> {
        let unindexed_restart = self.queue.primitive_restart.is_some();
        let (command, restart) = match draw {
            Draw::MeshTasks { launch } => {
                let command = match launch {
                    MeshLaunch::Direct(groups) => DrawCommand::MeshTasks { groups },
                    MeshLaunch::Indirect(count) => {
                        let command = DriverDrawCommand::CountedMeshTasks { count };
                        return Ok((command, unindexed_restart));
                    }
                };
                (command, unindexed_restart)
            }
            Draw::Direct {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => (
                DrawCommand::Direct {
                    vertices,
                    instances,
                    first_vertex,
                    first_instance,
                },
                unindexed_restart,
            ),
            Draw::Indexed {
                indices,
                count,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                let (index_type, bytes, restart) = self.index_type(indices, false, entry)?;
                let read = u64::from(count) + u64::from(first_index);
                let span = (indices.address, read.max(1) * bytes);
                let indices = self.buffer_range(span, 1, Access::Read, entry, context)?;
                let command = DrawCommand::Indexed {
                    indices,
                    index_type,
                    count,
                    instances,
                    first_index,
                    vertex_offset,
                    first_instance,
                };
                (command, restart)
            }
            Draw::Indirect {
                commands,
                gpu_count,
                count,
                stride,
                indices: None,
                ..
            } => (
                match gpu_count {
                    Some(gpu_count) => DrawCommand::IndirectCount {
                        commands,
                        count: gpu_count,
                        max_count: count,
                        stride,
                    },
                    None => DrawCommand::Indirect {
                        commands,
                        count,
                        stride,
                    },
                },
                unindexed_restart,
            ),
            Draw::Indirect {
                commands,
                gpu_count,
                count,
                stride,
                indices: Some(indices),
                ..
            } => {
                let (index_type, _, restart) = self.index_type(indices, true, entry)?;
                let indices = self.indirect_index_range(indices.address, entry, context)?;
                let command = match gpu_count {
                    Some(gpu_count) => DrawCommand::IndexedIndirectCount {
                        indices,
                        index_type,
                        commands,
                        count: gpu_count,
                        max_count: count,
                        stride,
                    },
                    None => DrawCommand::IndexedIndirect {
                        indices,
                        index_type,
                        commands,
                        count,
                        stride,
                    },
                };
                (command, restart)
            }
        };
        Ok((DriverDrawCommand::Command(command), restart))
    }
    /// The host index type of `indices`, its bytes per index, and whether the bound restart
    /// index restarts primitives with it. `indirect` draws need native byte indices.
    fn index_type(
        &self,
        indices: Indices,
        indirect: bool,
        entry: &'static str,
    ) -> Result<(vk::IndexType, u64, bool), HostDriverError> {
        if indirect && indices.kind == 0 && !self.index_type_uint8 {
            return Err(unsupported(
                entry,
                "indirect byte indices without native byte indices",
            ));
        }
        let (index_type, bytes, largest) = match indices.kind {
            0 => (vk::IndexType::UINT8_EXT, 1, u32::from(u8::MAX)),
            1 => (vk::IndexType::UINT16, 2, u32::from(u16::MAX)),
            2 => (vk::IndexType::UINT32, 4, u32::MAX),
            kind => return Err(unsupported(entry, format!("index type {kind}"))),
        };
        let restart = match self.queue.primitive_restart {
            Some(index) if index == largest => true,
            // The console compares the zero-extended index with the 32-bit restart index, which
            // no index of this type can match.
            Some(index) if index > largest => false,
            Some(index) => {
                return Err(unsupported(
                    "nvnCommandBufferSetPrimitiveRestart",
                    format!("restart index {index:#x} with {}-bit indices", bytes * 8),
                ));
            }
            None => false,
        };
        Ok((index_type, bytes, restart))
    }
    /// Sends the draw's primitive topology and pipeline state where they differ from the last
    /// draw's.
    fn send_draw_state(&mut self, mode: u64, entry: &'static str) -> Result<(), HostDriverError> {
        if self.sent.mode != Some(mode) {
            let topology = known(topology(mode), entry, "primitive", mode)?;
            self.recorder().set_topology(topology);
            self.sent.mode = Some(mode);
        }
        let pipeline = self.sent.pending.take_bits(Pending::PIPELINE);
        if !pipeline.is_empty()
            && let Err(error) = self.set_pipeline_state(pipeline)
        {
            self.sent.pending.insert(pipeline);
            return Err(error);
        }
        Ok(())
    }
    /// Records an indirect dispatch whose counts the GPU reads from the pool at execution.
    pub(crate) fn dispatch_indirect(
        &mut self,
        address: u64,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Outcome, HostDriverError> {
        let (_, commands) = self.indirect_range(
            address,
            size_of::<vk::DispatchIndirectCommand>() as u64,
            entry,
            context,
        )?;
        self.dispatch(Dispatch::Indirect { commands }, entry, context)
    }

    /// Updates a queue push block for later compute dispatches. The console's driver stores
    /// the data at 0x100 bytes per block plus the byte offset, and no bound it applies is
    /// known, so a push outside its block faults.
    pub(crate) fn push_compute(
        &mut self,
        command: &Command,
        data: &[u8],
    ) -> Result<(), HostDriverError> {
        let [block, offset] = command.arguments();
        let offset = offset as u32 as usize;
        let Some(target) = self
            .queue
            .compute_push
            .get_mut(block as usize)
            .and_then(|bytes| bytes.get_mut(offset..)?.get_mut(..data.len()))
        else {
            return Err(out_of_range(
                command,
                "compute push block or byte offset",
                [block, offset as u64],
            ));
        };
        target.copy_from_slice(data);
        self.packed_compute.invalidate();
        self.programs.note_memory_change();
        self.blocks
            .bank_changed(COMPUTE, usize::from(self.family.constants.slot));
        Ok(())
    }

    /// Runs a dispatch of the bound program's compute stage.
    pub(crate) fn dispatch(
        &mut self,
        dispatch: Dispatch,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Outcome, HostDriverError> {
        if matches!(dispatch, Dispatch::Direct { groups } if groups.contains(&0)) {
            return Ok(Outcome::Recorded);
        }
        if !self.program_replacements.is_empty() && self.skips_dispatch() {
            return Ok(Outcome::Recorded);
        }
        self.images.flush_active_render_targets();
        self.packed_compute
            .prepare(&self.queue, self.family.handles);
        let program = self.program(BindPoint::Compute, None, entry, context)?;
        let dispatched = self.dispatch_replaced(&program, dispatch, entry, context);
        self.return_program(program);
        dispatched
    }
    fn dispatch_program(
        &mut self,
        program: &programs::FoundProgram,
        dispatch: Dispatch,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Outcome, HostDriverError> {
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.bindings.clear();
        scratch.array_elements.clear();
        let finishes = self.pools.finishes();
        let dispatched = self
            .resource_bindings(
                program,
                (
                    BindPoint::Compute,
                    resources::Parameters::Dispatch(dispatch),
                    PushedValues::default(),
                ),
                &mut scratch,
                entry,
                context,
            )
            .and_then(|()| {
                if self.images.widened() {
                    return Ok(Outcome::Widened);
                }
                if self.pools.finishes() != finishes {
                    return Ok(Outcome::Waited);
                }
                self.mark_shader_image_writes(&mut scratch)?;
                self.recorder().dispatch(
                    program.linked.program(),
                    (scratch.pushed, &scratch.words),
                    dispatch,
                );
                self.store_access_images(&scratch);
                self.finish_shader_buffer_writes(&mut scratch)?;
                Ok(Outcome::Recorded)
            });
        self.scratch = scratch;
        if !matches!(dispatched, Ok(Outcome::Recorded)) {
            // The dispatch's pushed block changes may not have reached the recorder.
            self.blocks.mark_all();
        }
        dispatched
    }
}

/// The slot of binding `index` of `stage`; none for either out of range.
fn slot<T, const STAGE: usize>(slots: &mut [[T; STAGE]], stage: u64, index: u64) -> Option<&mut T> {
    slots
        .get_mut(usize::try_from(stage).ok()?)?
        .get_mut(usize::try_from(index).ok()?)
}
/// The fault for a command whose `what` argument is out of range.
#[cold]
fn out_of_range(command: &Command, what: &str, values: [u64; 2]) -> HostDriverError {
    unsupported(
        crate::entries::name(usize::from(command.entry())),
        format!("{what} out of range: {values:?}"),
    )
}
/// `value`, or a fault naming `entry` for an argument the host driver has no conversion for.
fn known<T>(
    value: Option<T>,
    entry: &'static str,
    what: &str,
    raw: impl std::fmt::Debug,
) -> Result<T, HostDriverError> {
    value.ok_or_else(|| unsupported(entry, format!("{what} {raw:?}")))
}
fn word(data: &[u8], at: usize) -> u32 {
    data.get(at..at + 4)
        .map_or(0, |bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
}
