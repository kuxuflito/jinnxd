//! Bounded native compute compilation, retained dispatch and fence retirement.
pub(crate) mod cache;
pub(crate) mod compiler;
pub use cache::{
    CachedProgram, CachedPrograms, CodeDigest, CodeKey, PreparedProgram, PrewarmRecord,
    PrewarmStore, PrewarmTranslation, ProgramLookupKey, SHADER_CAPTURE_FORMAT, ShaderCacheArtifact,
    ShaderCacheConfig, ShaderCacheHandle, ShaderCacheStats, StageCodeKey, StageHead, StoredProgram,
    StoredProgramError, StoredPrograms, export_shader_capture, merge_prewarm_store,
    prewarm_input_identity, shader_binary_key, shader_translation_key, validate_shader_cache_file,
    validate_shader_capture, validate_shader_store,
};
/// The shader translator's output version; cached translations of another
/// version are not read.
pub use jinnxd_shader::GENERATOR_VERSION;
mod linked_program;
mod program_source;
mod translated;
pub use linked_program::LinkedProgram;
pub use program_source::ProgramSource;
pub use translated::{GeneratingProgram, InlineProgram, PreparedGeneration, TranslatedProgram};
pub(crate) mod native;
mod program_plan;
mod replacement;
pub use replacement::{GuestStage, ReplacementOutcomes, StageModules, StageReplacements};
mod resource_layout;
mod source;
pub use compiler::{
    AdmittedProgram, BackgroundProgram, CompileLimits, CompileRejectReason, CompileRejected,
    CompileTicket, ComputeCompiler, LiftThread, LiveFailureCandidate, Priority,
    ProgramCompileRejected, ProgramCompileTicket, ProgramLookup, ProgramPreparationInfo,
    ProgramSelection, ProgramStatus, ShaderStatus, SourcesPrepared, SourcesRejected,
};
pub use native::ComputeShader;
pub use native::guest_image_format as native_image_format;
pub(crate) use resource_layout::pushed_block_range;
/// Resolve the production guest typed-image declaration to a native format.
pub(crate) fn guest_image_format(
    format: rspirv::spirv::ImageFormat,
) -> crate::Result<Option<crate::Format>> {
    let native = native::guest_image_format(format)?;
    Ok(native.and_then(|native| {
        crate::Format::ALL
            .iter()
            .copied()
            .find(|format| format.vulkan() == native)
    }))
}
pub use source::{BufferAccess, BufferDeclaration, BufferKind, ComputeLayout, HostComputeSource};

mod buffer;
mod consumer;
pub(crate) mod submission;
pub use buffer::ComputeBuffer;
pub use consumer::{
    BufferBinding, ComputeCompletion, ComputeConsumer, ComputeOp, ComputeProgress, Dispatch,
    OpRejectReason, OpRejected, OperationId, OperationStatus, ReadbackRange,
};

mod diagnostics;
