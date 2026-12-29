#![deny(unsafe_code)]
#![cfg_attr(
    test,
    expect(
        clippy::duplicate_mod,
        reason = "unit test modules include the same stateless fixture files by path"
    )
)]

pub mod shader_capture;
mod shader_inline;
pub mod shader_live;
pub mod shader_prewarm;
pub mod shader_session;

mod buffers;
mod channel;
mod code_watch;
mod command;
mod compute;
mod compute_qmd;
mod compute_schedule;
mod registers;
#[cfg(test)]
mod test_allocations;
// One instance for the whole library test binary: the log crate takes one
// logger per process, so a second copy of this module would never see events.
#[cfg(test)]
#[path = "../tests/common/failure_log.rs"]
mod failure_log;
pub use registers::{RegisterError, RegisterState, RegisterWrite};
mod counter_reports;
mod macro_engine;
mod macro_hle;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[expect(
    unsafe_code,
    reason = "native macro execution registers executable code and calls its ABI entry points"
)]
mod macro_native;
mod macro_turing;
mod macro_values;
mod memory;
mod physical_memory;
mod program_reuse;
mod report_semaphore;
mod semaphore;
pub use semaphore::{SYNCPOINT_SHIM, SYNCPOINT_SHIM_STRIDE, Unsupported as UnsupportedSemaphore};
mod shader_hash_table;
mod virtual_range_cache;
pub use macro_hle::{KnownMacro, recognize_macro};
pub(crate) use physical_memory::PhysicalMemory;
mod native_transfer_context;
mod transfer_engine;
mod transfer_native;
pub use jinnxd_texture::GobArrangement;
pub use macro_engine::{MacroArgument, MacroDevice, MacroEngine, MacroError, MacroSymbol};
pub(crate) use native_transfer_context::NativeTransferContext;
pub use transfer_engine::TransferError;
pub(crate) use transfer_engine::{
    CopySurface, DmaCopy, DmaEngine, InlineEngine, InlineUpload, TransferRelease, TransferSink,
    TwodBlit, TwodEngine, TwodSurface,
};
pub(crate) use transfer_native::NativeTransferSink;
pub(crate) use transfer_native::TransferOrdering;
mod pool_sequence;
mod resource_policy;
pub use resource_policy::CacheBudgetSettings;
mod sampler;
mod sampler_pool;
pub mod shader_buffers;
mod submission;
mod synchronization;
mod texture_array_cache;
mod texture_depth_stencil;
mod texture_descriptor;
mod texture_format;
mod texture_handle;
mod texture_info;
mod texture_multisample;
mod texture_pool;
mod texture_scale;
mod texture_texel;
mod texture_upload;
mod tracking_ids;

pub use channel::{
    ChannelContext, ChannelError, ChannelId, EntryFetch, FAST_GPU_TIME_DIVISOR, GpuRuntime,
    GpuTime, QueueOwner,
};
pub use command::CommandWords;
pub(crate) use command::{
    ChannelClasses, CommandStream, Engine, MacroCall, MacroOperation, StreamClasses,
};
pub use counter_reports::GuestCounterReports;
pub use submission::Entry;
pub use synchronization::{
    CounterOrdering, CounterReportId, MAX_SYNCPOINTS, SyncpointError, SyncpointManager,
    SyncpointWaiter,
};

pub use buffers::BufferCacheError;
pub(crate) use buffers::{BufferBounds, BufferCache};
pub use memory::{
    BackedBlock, GpuAddressSpace, MapError, MappingKind, RetainedRange, SparseBacker,
};
pub use sampler::{GuestSampler, forced_anisotropy};
pub use sampler_pool::{SamplerError, SamplerPool, SamplerPoolCache};
pub use texture_descriptor::{TextureDescriptor, TextureDescriptorError};
pub use texture_format::{TextureFormatInfo, lookup_texture_format};
pub use texture_handle::{SamplerIndex, TextureHandle, TextureHandleIds};
pub use texture_info::{DepthStencilMode, SwizzleComponent, TextureInfo, TextureTarget};
pub use texture_scale::TextureScaleMode;
pub(crate) use texture_texel::GuestTexelSelection;

pub(crate) use texture_array_cache::GuestTextureArrayCache;
pub use texture_array_cache::TextureArrayBinding;
mod image;
pub(crate) use image::TextureCache;
pub use image::{
    DeclaredViews, FinalizedPools, GpuLoad, GuestImage, GuestImages, ImagePageMapping,
    ImageTracking, LargeLevelConversion, LargeLevels, LoadedBytes, OpenSaves, PageMark, PageMarks,
    PendingEvictionSave, PendingLoad, PitchCopy, PoolAddress, PoolRegistration, RawBlockCopy,
    ReplacedTexels, StagedRead, StagedWriteBack, SurfaceSave, TextureCacheError, UnsentWrites,
    ViewUse, VirtualInitialLoad, WriteBatch, WrittenLoads, for_each_difference, guest_sampled_view,
};
pub(crate) use shader_buffers::capture_uniform;
pub use shader_buffers::{BufferAddress, CapturedUniform};
pub use texture_pool::TextureArraySource;
pub(crate) use texture_pool::{TexturePool, TexturePoolCache};

mod advanced_blend;
pub mod guest_resources;
#[expect(
    unsafe_code,
    reason = "the GPU owner ends action-list borrows before callbacks"
)]
mod host_sync;
pub use host_sync::HostSyncFlags;
mod created_program;
mod host_driver;
mod host_program;
pub use created_program::{CreatedProgram, CreatedProgramCompiler};
pub use host_driver::{
    HostDriverCallFailed, HostDriverContext, HostDriverError, HostDriverExecutor,
    HostDriverFailure, HostDriverUnsupported, host_driver_cause,
};
pub use host_program::{HostDriverTranslation, host_driver_initial_state};
mod render_scale;
pub use render_scale::RenderScale;
mod inline_indices;
mod root_table_buffer;
mod shader_textures;
mod support_buffer;
mod threed;
mod threed_ampere;
mod threed_buffers;
mod threed_callbacks;
mod threed_compute_draw;
mod threed_defaults;
mod threed_dirty;
mod threed_formats;
mod threed_images;
mod threed_native;
mod threed_rects;
mod threed_registers;
mod threed_root_tables;
mod threed_state;
mod threed_targets;
pub use guest_resources::PoolConfig;
pub(crate) use guest_resources::{ChannelMemoryManager, ChannelResources, GuestResources};
pub use threed::{
    BufferDrawState, CapturedIndirect, GpuAccessError, GuestDraw, ThreedBackend, ThreedEngine,
    ThreedError, ThreedOperation, ThreedSnapshot, UniformBinding,
};
pub use threed_formats::{
    color_format, depth_format, vertex_format, vertex_input, vertex_scalar_format,
};
pub use threed_images::ClearInfo;
pub(crate) use threed_images::{ThreedImageTargets, ThreedImages};
pub(crate) use threed_native::{
    GraphicsPrograms, ShaderCacheHashTable, ThreedEffects, ThreedExecutor,
};

pub(crate) use compute::{ComputeClass, ComputeExecutor, ComputeMethod};

#[expect(
    unsafe_code,
    reason = "executor transfer moves one private owner graph"
)]
mod native_router;
pub use native_router::{
    GpuArchitecture, GpuBack, GpuFront, NativeEngineExecutor, NativeEngineSettings,
    TextureConversion,
};

pub mod display_frame;
pub use display_frame::{
    DisplayCrop, DisplayError, DisplayFormat, DisplayFrame, DisplayFrameInfo, DisplayFrameLease,
    DisplayFrameSource,
};

mod guest_frame;

#[cfg(test)]
#[path = "../tests/unit/compute_execution.rs"]
mod compute_execution_tests;
#[cfg(test)]
#[path = "../tests/unit/gal_inline_stream.rs"]
mod gal_inline_stream_tests;
#[cfg(test)]
#[path = "../tests/unit/native_transfers.rs"]
mod native_transfers_tests;
#[cfg(test)]
#[path = "../tests/common/router.rs"]
mod router;
#[cfg(test)]
mod test_support;
#[cfg(test)]
#[path = "../tests/unit/texture_handles.rs"]
mod texture_handles_tests;
#[cfg(test)]
#[path = "../tests/unit/threed_buffers.rs"]
mod threed_buffers_tests;
#[cfg(test)]
#[path = "../tests/unit/threed_compute_draw.rs"]
mod threed_compute_draw_tests;
#[cfg(test)]
#[path = "../tests/unit/threed_images.rs"]
mod threed_images_tests;
#[cfg(test)]
#[path = "../tests/unit/threed_native.rs"]
mod threed_native_tests;
#[cfg(test)]
#[path = "../tests/unit/threed_render_state.rs"]
mod threed_render_state_tests;

#[cfg(test)]
#[path = "../tests/unit/gpu_memory.rs"]
mod gpu_memory_tests;

#[cfg(test)]
#[path = "../tests/unit/gpu_memory_reference.rs"]
mod gpu_memory_reference_tests;

#[cfg(test)]
#[path = "../tests/unit/shader_capture.rs"]
mod shader_capture_tests;

#[cfg(test)]
#[path = "../tests/unit/transfer_engines.rs"]
mod transfer_engine_tests;
