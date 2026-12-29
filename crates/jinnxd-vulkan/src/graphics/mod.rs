//! Shader objects, render state and completion-owned graphics/compute commands.
pub(crate) mod auto_flush;
mod state;
pub use state::{AdvancedBlendState, DepthMode};
pub(crate) use state::{
    DrawState, EffectiveState, EmittedState, RenderState, RenderStateRef, SampleLocationProperties,
    equation_equal,
};

mod buffer_mirrors;
mod buffer_uses;
mod image_format;
mod image_queue_uses;
mod render_access;
mod resource;
pub use crate::allocation_domain::MemoryAllocationDomain;
pub use crate::allocation_policy::log_uma_vram_cap;
pub use crate::buffer_memory::BufferMemoryClass;
pub(crate) use crate::memory_pool::NativeMemoryPool;
pub use crate::memory_pool::{AllocationSettings, MemoryPoolClass, UmaVramCap};
pub(crate) use resource::{ImageAllocation, ImageDescriptor};
pub use resource::{
    ImageInfo, ImageResidency, ImageView, NativeBuffer, NativeBufferView, NativeImage,
    NativeSampler, SamplerBorderColor, SamplerInfo, ViewFormats, ViewInfo,
};

/// Bytes per texel of an uncompressed `format`; none for compressed or unknown formats.
pub fn texel_bytes(format: ash::vk::Format) -> Option<u32> {
    image_format::block(format)
        .ok()
        .filter(|&[width, height, _]| width == 1 && height == 1)
        .map(|[_, _, bytes]| bytes)
}
pub use submission::ImageCreation;
pub(crate) use submission::initialize_background_image;

pub(crate) mod feedback;
pub(crate) use feedback::TransformFeedbackBufferDeclaration;
pub(crate) use feedback::{TransformFeedbackCursor, TransformFeedbackSpan};
mod fragment_inputs;
mod program;
mod stage_interface;
mod vertex_inputs;
pub(crate) use program::LayoutKind;
pub use program::{
    DescriptorDeclaration, PreparedTextureBinding, ProgramMetadata, ShaderLayout, ShaderProgram,
    StageSource,
};
mod draw;
mod push_descriptors;
pub(crate) use draw::{BufferRange, bound_vertex_size};
pub(crate) use draw::{
    ColorAttachment, DepthAttachment, DepthAttachmentRef, DescriptorBinding, DescriptorElement,
    Draw, DrawRef, DrawsRef, PushConstants, RenderPass, RenderPassRef, VertexAttribute,
    VertexBindingsRef, VertexBufferState, VertexDescriptions,
};
pub use draw::{DrawCommand, VertexBinding};
pub(crate) use push_descriptors::uses_descriptor_buffer;
mod bindings;
pub(crate) mod descriptor;
pub(crate) use bindings::{BindingsRef, DescriptorBindings};
mod buffer_staging;
mod descriptor_defaults;
pub(crate) use descriptor_defaults::DescriptorDefaults;
mod dispatch;
pub(crate) use dispatch::Dispatch;
pub use dispatch::DispatchCommand;
pub(crate) use dispatch::DispatchRef;
mod copy_to;
pub use copy_to::{rect_corners, resolves_through_storage};
mod helper_commands;
pub(crate) use copy_to::{
    CopyToRegions, CopyToTarget, NativeCopy, NativeCopyCommands, ShaderBlit, copy_flush_to, copy_to,
};
pub(crate) use helper_commands::{
    EffectCommands, HelperBinding, HelperCommands, HelperPipeline, HelperSubmissions,
    QueueRecording,
};
mod fsr3;
pub(crate) use fsr3::{Fsr3Commands, Fsr3Upscaler};
pub use fsr3::{Fsr3Config, Fsr3Images, Fsr3Parameters};
mod image_ops;
pub(crate) use image_ops::{
    HelperSamplers, ImageHelper, ImageHelperPrepareError, record_aspect_passes, single_layer_view,
    views_overlap,
};
pub use image_ops::{ImageHelperKind, PlanarGuestMode, SampleCopy};
mod postprocessing;
pub use postprocessing::SmaaQuality;
pub(crate) use postprocessing::{
    Postprocess, PostprocessKind, PostprocessPrepareError, PostprocessRect, PostprocessStatus,
    PostprocessTicket,
};
mod astc_conversion;
pub(crate) use astc_conversion::{
    AstcBatch, AstcProgramPair, AstcPrograms, BatchBlocks as AstcBatchBlocks, ConversionRecorder,
    Placement as AstcPlacement, blocks_are_zero as astc_blocks_are_zero,
    record_converted as record_converted_astc,
};
pub use astc_conversion::{
    AstcFallback, AstcOutput, AstcPlane, AstcSource, AstcTarget, ResultProgress, ResultState,
};
mod block_linear_load;
pub use block_linear_load::{BLOCK_LINEAR_SOURCE_ALIGNMENT, BlockLinearSlice};
pub(crate) use block_linear_load::{
    BlockLinearProgram, BlockLinearScratch, commands as block_linear_load_commands,
};
mod conversion;
mod index_conversion;
pub(crate) use index_conversion::{
    ConvertedIndices, ConvertedIndirectIndices, IndexConversionTicket, IndexConversions,
};
pub(crate) use index_conversion::{IndexPattern, IndirectIndexRequest, RepeatingBuffer};
pub(crate) mod sparse;
pub(crate) use sparse::SparseBinding;
mod sparse_bindings;
pub(crate) use sparse_bindings::{ImageBinds, SparseBindings};
pub(crate) mod sparse_image;
pub use sparse_image::ImageRegion;
pub(crate) mod counter;
mod submission;
pub use counter::{CounterKind, CounterRead, CounterResult, CounterStatus};
pub(crate) use render_access::RenderAccess;
pub(crate) use submission::{
    DescriptorState, MainQueries, RecordingState, RenderRecorder, finish_main_helper, render_access,
};
pub(crate) mod transfer;
pub(crate) mod transfer_record;
pub(crate) use conversion::{BufferConversionTicket, BufferConversions, IndexRestart};
pub(crate) use submission::{
    HelperQueryParticipation, RenderBatch, RenderCommand, RenderResults, RenderSubmission,
    memory_barrier,
};

mod attachment_feedback;
pub(crate) use attachment_feedback::AttachmentFeedbackLoopInfo;
mod hazards;
mod record;
pub use hazards::GuestBarrier;
pub(crate) use hazards::{MAX_SHARED_COPIES, transfer_ranges_overlap};
pub(crate) use record::record_depth_stencil_resolve;

pub(crate) use program::PreparedShaderProgram;

mod vertex_state;
pub(crate) use vertex_state::{ConvertedVertex, VertexBufferStates, VertexSource, VertexState};

mod report_counters;
mod report_pass;
mod timestamps;
pub(crate) use report_counters::{
    ConditionPredicate, CounterLedger, CounterSums, DrawCapture, DriverCounter, DriverSegments,
    InstanceSegments, PREDICATE_READERS, PartialTotal, ReportCounters, SegmentRange, SumOperand,
};
pub(crate) use report_pass::{INLINE_UPDATE_LIMIT, ReportPass};
pub(crate) use timestamps::{DriverTimestamps, ReportRecord, report_timestamps};
