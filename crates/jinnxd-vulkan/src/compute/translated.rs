//! Owned guest translation handed to native workers without a second translation.
use super::{ProgramSource, ShaderCacheHandle, StoredProgram};
use jinnxd_shader::{
    Stage,
    spirv::{CompiledShaderMetadata, ComputeShader, GraphicsProgram, ShaderMetadata},
};
use std::sync::Arc;

#[derive(Debug)]
pub enum TranslatedProgram {
    Compute(Arc<ComputeShader>),
    Graphics(Arc<GraphicsProgram>),
}
impl CompiledShaderMetadata for TranslatedProgram {
    fn stage_metadata(&self, stage: Stage) -> Option<&ShaderMetadata> {
        match self {
            Self::Compute(shader) => shader.stage_metadata(stage),
            Self::Graphics(shader) => shader.stage_metadata(stage),
        }
    }
}
/// An inline translation: a program translated at the draw or dispatch that
/// needs it, or before any does, and not yet created natively.
#[derive(Debug)]
pub struct InlineProgram {
    pub(crate) source: ProgramSource,
    pub(crate) translated: Arc<TranslatedProgram>,
}
impl InlineProgram {
    pub fn source(&self) -> &ProgramSource {
        &self.source
    }
    /// Names the program's guest stages and the modules that replace them
    /// ([`ProgramSource::with_replacements`]).
    pub fn with_replacements(mut self, replacements: super::StageReplacements) -> Self {
        self.source = self.source.with_replacements(replacements);
        self
    }
    pub fn translated(&self) -> &TranslatedProgram {
        &self.translated
    }
}

/// A translation kept for the disk cache to save.
#[derive(Clone)]
pub(super) enum HeldTranslation {
    Whole(Arc<TranslatedProgram>),
    /// The prewarm store holds it.
    Stored(StoredProgram),
}
impl HeldTranslation {
    /// The translation, read from the prewarm store of `cache` where that holds it.
    pub(super) fn read(self, cache: Option<&ShaderCacheHandle>) -> Option<Arc<TranslatedProgram>> {
        match self {
            Self::Whole(translated) => Some(translated),
            Self::Stored(stored) => cache?
                .stored_translation(&stored)
                .inspect_err(|error| {
                    log::warn!(target: "Gpu", "Shader disk cache skipped used program {}: {error}", stored.name());
                })
                .ok()
                .map(|inline| inline.translated),
        }
    }
    /// The bytes of the SPIR-V held in memory.
    pub(super) fn held_bytes(&self) -> usize {
        match self {
            Self::Whole(translated) => match &**translated {
                TranslatedProgram::Compute(shader) => size_of_val(shader.words()),
                TranslatedProgram::Graphics(program) => program
                    .stages()
                    .iter()
                    .map(|shader| size_of_val(shader.words()))
                    .sum(),
            },
            Self::Stored(_) => 0,
        }
    }
}

/// Owner-only shader preparation has ended; generation consumes immutable IR.
#[expect(
    clippy::large_enum_variant,
    reason = "generation consumes the owned compute shader or graphics program preparation"
)]
pub enum PreparedGeneration {
    Compute(jinnxd_shader::spirv::PreparedComputeShader),
    Graphics(jinnxd_shader::spirv::PreparedGraphicsProgram),
}
impl PreparedGeneration {
    pub(super) fn generate(self) -> crate::Result<Arc<TranslatedProgram>> {
        Ok(Arc::new(match self {
            Self::Compute(shader) => TranslatedProgram::Compute(Arc::new(
                shader.generate().map_err(crate::Error::GuestShader)?,
            )),
            Self::Graphics(program) => TranslatedProgram::Graphics(Arc::new(
                program.generate().map_err(crate::Error::GuestShader)?,
            )),
        }))
    }
}
impl CompiledShaderMetadata for PreparedGeneration {
    fn stage_metadata(&self, stage: Stage) -> Option<&ShaderMetadata> {
        match self {
            Self::Compute(s) => s.stage_metadata(stage),
            Self::Graphics(p) => p.stage_metadata(stage),
        }
    }
}
pub struct GeneratingProgram {
    pub(super) source: ProgramSource,
    pub(super) prepared: PreparedGeneration,
}
impl GeneratingProgram {
    pub fn source(&self) -> &ProgramSource {
        &self.source
    }
}
