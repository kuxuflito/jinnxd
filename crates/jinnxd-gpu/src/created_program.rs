//! Programs of the host driver made ready before their first draw. A program is translated from
//! its code alone, with the state and resources that preparing shaders uses, and a draw takes it
//! only when what the translation read of them matches the draw's own.
use crate::{
    HostDriverContext, HostDriverTranslation,
    shader_prewarm::{Prewarmer, StaticProgram, host_driver_source},
};
use jinnxd_shader::{CompilationInput, CompilationView, QueryResult, TransformFeedback};
use jinnxd_vulkan::{
    compute::{
        BackgroundProgram, ComputeCompiler, InlineProgram, LiftThread, PrewarmRecord,
        ProgramCompileTicket, ProgramSource, ShaderCacheHandle, StageReplacements, StoredProgram,
    },
    graphics::ProgramMetadata,
};
use std::sync::Arc;

/// Makes programs ready on the caller's threads.
#[derive(Clone)]
pub struct CreatedProgramCompiler {
    compiler: Arc<ComputeCompiler>,
    shader_cache: Option<ShaderCacheHandle>,
    prewarmer: Option<Arc<Prewarmer>>,
    translation: HostDriverTranslation,
}

/// A program translated before its first draw. Its native creation may still run.
pub struct CreatedProgram(BackgroundProgram);

impl HostDriverContext<'_> {
    /// Makes programs of the process ready with the parameters its draws translate with.
    pub fn created_program_compiler(
        &self,
        translation: HostDriverTranslation,
    ) -> CreatedProgramCompiler {
        CreatedProgramCompiler {
            compiler: self.compiler.clone(),
            shader_cache: self.shader_cache.clone(),
            prewarmer: self.prewarmer.cloned(),
            translation,
        }
    }
}

impl CreatedProgramCompiler {
    /// Translates `program`, which captures `feedback` where the device can and whose guest stages
    /// `replacements` names, for [`Self::compile`] and with the record for [`Self::store`], or
    /// takes the translation that an earlier session or preparing shaders stored. None when the
    /// program table holds the program, and when it needs what only a draw knows.
    pub fn translate(
        &self,
        program: &StaticProgram,
        feedback: Option<TransformFeedback>,
        replacements: StageReplacements,
    ) -> Option<(CreatedProgram, Option<PrewarmRecord>)> {
        let feedback = feedback
            .filter(|_| self.translation.host.transform_feedback)
            .unwrap_or(TransformFeedback::Disabled);
        let source = host_driver_source(program, self.translation, feedback)
            .ok()?
            .with_cache_handle(self.shader_cache.clone());
        // The stored translation is the one without modules.
        let replaced = source.clone().with_replacements(replacements.clone());
        if self.compiler.holds_code(&replaced) {
            return None;
        }
        let translated = match self.stored(&source) {
            Some((stored, inline)) => Ok((inline, Some(stored), None)),
            None => self
                .compiler
                .translate_background(&source)
                .map(|(inline, record)| (inline, None, record)),
        };
        translated
            .and_then(|(inline, stored, record)| {
                self.compiler
                    .admit_background(inline.with_replacements(replacements), stored)
                    .map(|program| (CreatedProgram(program), record))
            })
            .inspect_err(|error| {
                log::debug!(target: "Nvn", "a created program waits for its first draw: {error}");
            })
            .ok()
    }
    /// The stored translation of `source`.
    fn stored(&self, source: &ProgramSource) -> Option<(StoredProgram, InlineProgram)> {
        let input = source.captured_input().expect("guest source");
        self.prewarmer.as_ref()?.translation_of(input)
    }
    /// Creates `program` natively on the calling thread, which `lift` lifts, from the driver's
    /// saved binaries where the disk cache has them.
    pub fn compile(&self, program: &CreatedProgram, lift: &LiftThread) {
        self.compiler.create_background(&program.0, lift);
    }
    /// Stores the translation of `program` as `record`, which a later draw or session then finds,
    /// and lets the program's own copy go.
    pub fn store(&self, program: &CreatedProgram, record: PrewarmRecord) {
        if let Some(prewarmer) = &self.prewarmer
            && let Some(stored) = prewarmer.store_created(record)
        {
            program.0.keep_stored(stored);
        }
    }
    /// Ends the creation of `program`, which no draw can ask for, as soon as the driver allows.
    pub fn withdraw(&self, program: &CreatedProgram) {
        self.compiler.withdraw_background(&program.0);
    }
}

impl CreatedProgram {
    /// The bytes the program holds in memory besides the driver's shaders.
    pub fn held_bytes(&self) -> usize {
        self.0.held_bytes()
    }
    /// What the program was translated from.
    pub(crate) fn input(&self) -> &CompilationInput {
        self.0.source().captured_input().expect("guest source")
    }
    pub(crate) fn metadata(&self) -> &ProgramMetadata {
        self.0.metadata()
    }
    /// The stored program that holds the translation, once one does.
    pub(crate) fn stored(&self) -> Option<StoredProgram> {
        self.0.stored()
    }
    /// The program's ticket when it serves the draw that `view` describes, whose creation then
    /// precedes other work.
    pub(crate) fn demand<E>(
        &self,
        compiler: &ComputeCompiler,
        view: &CompilationView<'_, E>,
    ) -> QueryResult<Option<ProgramCompileTicket>, E> {
        let serves = view.matches(self.input(), self.metadata())?;
        Ok(serves
            .then(|| compiler.demand_background(&self.0))
            .flatten())
    }
}

#[cfg(test)]
#[path = "../tests/unit/created_program.rs"]
mod tests;
