//! Replacement modules: SPIR-V modules from mods that run in place of guest stages'
//! translations.
//!
//! The host driver names each guest stage of a program it translates by its stage hash and gives
//! the module a mod replaces the stage with ([`StageReplacements`], carried by the program's
//! [`super::ProgramSource`]). When the workers create the program, each translated module of a
//! named stage is reported once per session: at `debug` under `Nvn`, with the stage hash and the
//! hash of the translated module, which names the module's file in the shader dump directory. A
//! mod's module that passes the checks against that translation (`declarations`) runs in place of
//! the translated module, with the translation's pipeline layout and stage parameters; one that
//! fails leaves the translation to run, with one warning naming the failed check. A module whose
//! program the workers or the device refuse is recorded as refused, with a warning, and the
//! translation runs from then on. Translations, prepared programs and their records keep the
//! translated modules only: a replacement applies to the native program alone, so a mod turned
//! off needs no fresh cache. The shader cache saves the hashes of replaced stages beside the
//! translations, so the next start creates their programs with the modules (`cache`).
//!
//! Mods' modules are trusted code: the checks establish that a module fits its stage's
//! interface, not that its accesses stay in bounds.
mod cooperative_matrix;
mod declarations;
mod device_support;
mod reader;

use crate::graphics::{ProgramMetadata, StageSource};
use declarations::{Declarations, Mismatch};
use jinnxd_shader::{HashText, Stage, StageHash, StageModule, spirv::ShaderMetadata};
use sha2::{Digest, Sha256};
use smallvec::SmallVec;
use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex, MutexGuard},
};

/// One guest stage of a program: its kind, its stage hash and the module a mod replaces it with.
#[derive(Clone, Debug)]
pub struct GuestStage {
    pub stage: Stage,
    pub hash: StageHash,
    pub module: Option<StageModule>,
}

/// The modules a session's mods replace guest stages with, by stage hash, and the session's
/// record of what they run as, which its loaded programs and its draws share.
#[derive(Clone, Debug, Default)]
pub struct StageModules {
    pub modules: HashMap<StageHash, StageModule>,
    pub outcomes: Arc<ReplacementOutcomes>,
}

/// The guest stages of one program, and the session's record of what each translated module of a
/// named stage runs as. Shared, so the program sources and compile errors that carry it stay
/// small.
#[derive(Clone, Debug)]
pub struct StageReplacements(Arc<ProgramStages>);
#[derive(Debug)]
struct ProgramStages {
    stages: Box<[GuestStage]>,
    outcomes: Arc<ReplacementOutcomes>,
}

/// What each translated module of a session's named stages runs as: the words of the mod's module
/// that replaces it, or none for the translation; so each is reported and checked once. Compile
/// workers create programs concurrently, so the record is shared behind a lock, which a worker
/// takes to look a module up and to record it. Two workers that reach a new module at once both
/// check it, and the first record stands.
#[derive(Debug, Default)]
pub struct ReplacementOutcomes(Mutex<HashMap<OutcomeKey, Option<Arc<[u32]>>>>);
/// A guest stage's hash and the hash of one of its translated modules.
type OutcomeKey = (StageHash, StageHash);

impl ReplacementOutcomes {
    fn lock(&self) -> MutexGuard<'_, HashMap<OutcomeKey, Option<Arc<[u32]>>>> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Where a translated module runs in its program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Target {
    /// The program's pipeline stage at this index of its stages.
    Stage(usize),
    /// The companion that runs this graphics stage as a compute program.
    Companion(Stage),
}

/// A mod's module that runs in place of one translated module.
pub(super) struct Swap {
    pub(super) target: Target,
    /// The translated stage with the module's words.
    pub(super) source: StageSource,
    pub(super) replaced: Replaced,
}

/// A translated module a mod's module replaces in a program, so a refusal of the program can be
/// recorded against it.
pub(super) struct Replaced {
    stage: Stage,
    key: OutcomeKey,
    name: Arc<str>,
    outcomes: Arc<ReplacementOutcomes>,
}
impl Replaced {
    /// Records that the program that runs the module failed with `error`: the translation runs
    /// from then on.
    #[cold]
    pub(super) fn refuse(&self, error: &crate::Error) {
        log::warn!(
            target: "Nvn",
            "{} stage {}: module '{}' does not run in place of translated module {}: its program failed ({error})",
            self.stage.name(),
            HashText(&self.key.0),
            self.name,
            HashText(&self.key.1),
        );
        self.outcomes.lock().insert(self.key, None);
    }
}

/// Why a mod's module does not run in place of its stage's translation.
enum Refusal {
    /// The rule names another stage kind than the stage with its hash.
    StageKind(Stage),
    /// The translated stage writes transform feedback, which a module cannot declare the same way.
    TransformFeedback,
    /// The checks cannot read the translated module.
    Translation(Mismatch),
    Mismatch(Mismatch),
}
impl fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StageKind(stage) => {
                write!(formatter, "the rule names a {} stage", stage.name())
            }
            Self::TransformFeedback => {
                formatter.write_str("the translation writes transform feedback")
            }
            Self::Translation(mismatch) => {
                write!(
                    formatter,
                    "the checks cannot read the translation, as {mismatch}"
                )
            }
            Self::Mismatch(mismatch) => mismatch.fmt(formatter),
        }
    }
}

/// The SHA-256 of `words` in little-endian byte order: the hash of the module's file.
pub(super) fn module_hash(words: &[u32]) -> StageHash {
    let mut hasher = Sha256::new();
    for word in words {
        hasher.update(word.to_le_bytes());
    }
    hasher.finalize().into()
}

/// A translated module of a program: where it runs, its stage and its translation's metadata.
type Translated<'a> = (Target, &'a StageSource, &'a ShaderMetadata);

impl StageReplacements {
    /// The guest stages `stages` of one program, with the session's record `outcomes`.
    pub fn new(
        stages: impl IntoIterator<Item = GuestStage>,
        outcomes: Arc<ReplacementOutcomes>,
    ) -> Self {
        Self(Arc::new(ProgramStages {
            stages: stages.into_iter().collect(),
            outcomes,
        }))
    }

    /// The stages a mod names a module for, with the module.
    pub(super) fn replaced(&self) -> impl Iterator<Item = (&GuestStage, &StageModule)> {
        self.0
            .stages
            .iter()
            .filter_map(|guest| Some((guest, guest.module.as_ref()?)))
    }

    /// Whether a mod names a module to replace stage `stage` with, which the checks can still
    /// refuse.
    pub fn names_module(&self, stage: Stage) -> bool {
        self.replaced().any(|(guest, _)| guest.stage == stage)
    }

    /// Whether `a` and `b` replace the same stages with the same modules, so one program serves
    /// both.
    pub(super) fn same_modules(a: Option<&Self>, b: Option<&Self>) -> bool {
        let modules = |replacements: Option<&Self>| {
            replacements
                .into_iter()
                .flat_map(Self::replaced)
                .map(|(guest, module)| (guest.stage, module.words.as_ptr()))
                .collect::<SmallVec<[_; 3]>>()
        };
        modules(a) == modules(b)
    }

    /// The modules that run in place of the translated modules of the named stages, in a
    /// program's pipeline stages `stages` with metadata `metadata` or in its `companions`, the
    /// compute programs that run graphics stages by their roles, where the checks for `device`
    /// pass. Reports each translated module once when `debug` logging or the dump directory of
    /// `cache` wants it.
    pub(super) fn apply(
        &self,
        (stages, metadata): (&[StageSource], &ProgramMetadata),
        companions: &[(Stage, &StageSource, &ProgramMetadata)],
        device: &crate::Device,
        cache: Option<&super::cache::ShaderDiskCache>,
    ) -> Vec<Swap> {
        let reports = log::log_enabled!(target: "Nvn", log::Level::Debug)
            || cache.is_some_and(super::cache::ShaderDiskCache::dumps);
        let mut swaps = Vec::new();
        for guest in self.0.stages.iter() {
            if guest.module.is_none() && !reports {
                continue;
            }
            let Some(translated) = translated_module(guest.stage, (stages, metadata), companions)
            else {
                continue;
            };
            let (target, source, _) = translated;
            let key = (guest.hash, module_hash(&source.words));
            let recorded = self.0.outcomes.lock().get(&key).cloned();
            let outcome = recorded.unwrap_or_else(|| {
                let outcome = report(guest, translated, &key, device, cache);
                self.0.outcomes.lock().entry(key).or_insert(outcome).clone()
            });
            let (Some(words), Some(module)) = (outcome, &guest.module) else {
                continue;
            };
            swaps.push(Swap {
                target,
                // SAFETY: mods' modules are trusted code. The checks established that the
                // module's declarations, writes and execution modes match the translation's,
                // which the stage's layout, specialization, transform feedback and subgroup
                // size were built for; they do not establish that its accesses stay in bounds.
                source: unsafe { source.with_words(words) },
                replaced: Replaced {
                    stage: guest.stage,
                    key,
                    name: module.name.clone(),
                    outcomes: self.0.outcomes.clone(),
                },
            });
        }
        swaps
    }
}

/// The translated module of guest stage `stage`: the companion that runs it as a compute program,
/// where it has one, or the pipeline stage of its kind. With a companion, the pipeline stage of
/// the same kind, if any, is generated to read the companion's results.
fn translated_module<'a>(
    stage: Stage,
    (stages, metadata): (&'a [StageSource], &'a ProgramMetadata),
    companions: &[(Stage, &'a StageSource, &'a ProgramMetadata)],
) -> Option<Translated<'a>> {
    if let Some(&(role, source, metadata)) = companions.iter().find(|(role, ..)| *role == stage) {
        let stage_metadata = metadata.guest_metadata(Stage::Compute)?;
        return Some((Target::Companion(role), source, stage_metadata));
    }
    let flag = super::native::shader_stage(stage).ok()?;
    let index = stages.iter().position(|source| source.stage == flag)?;
    Some((
        Target::Stage(index),
        &stages[index],
        metadata.guest_metadata(stage)?,
    ))
}

/// Reports `translated`, the translated module of `guest` whose outcome key is `key`, and returns
/// the words of the mod's module that replaces it.
#[cold]
fn report(
    guest: &GuestStage,
    (target, source, metadata): Translated<'_>,
    key: &OutcomeKey,
    device: &crate::Device,
    cache: Option<&super::cache::ShaderDiskCache>,
) -> Option<Arc<[u32]>> {
    let kind = guest.stage.name();
    let (stage, module_text) = (HashText(&key.0), HashText(&key.1));
    log::debug!(
        target: "Nvn",
        "{kind} stage {stage}: translated module {module_text}{}",
        if matches!(target, Target::Companion(_)) { ", run as a compute program" } else { "" }
    );
    if let Some(cache) = cache {
        cache.dump_module(&module_text.to_string(), &source.words);
    }
    let module = guest.module.as_ref()?;
    match check(guest, module, source, metadata, device) {
        Ok(()) => {
            log::info!(
                target: "Nvn",
                "{kind} stage {stage}: module '{}' runs in place of translated module {module_text}",
                module.name
            );
            Some(module.words.clone())
        }
        Err(refusal) => {
            log::warn!(
                target: "Nvn",
                "{kind} stage {stage}: module '{}' does not run in place of translated module {module_text}: {refusal}",
                module.name
            );
            None
        }
    }
}

/// Checks that `module` can run in place of `source`, the translated module of `guest` with
/// stage metadata `metadata`, on `device`.
fn check(
    guest: &GuestStage,
    module: &StageModule,
    source: &StageSource,
    metadata: &ShaderMetadata,
    device: &crate::Device,
) -> Result<(), Refusal> {
    if module.stage != guest.stage {
        return Err(Refusal::StageKind(module.stage));
    }
    if source.transform_feedback.is_some() {
        return Err(Refusal::TransformFeedback);
    }
    let translation = Declarations::read(&source.words).map_err(Refusal::Translation)?;
    Declarations::read(&module.words)
        .and_then(|declarations| declarations.check(&translation, metadata, device))
        .map_err(Refusal::Mismatch)
}
