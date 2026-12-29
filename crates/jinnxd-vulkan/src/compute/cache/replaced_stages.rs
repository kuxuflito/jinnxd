//! The stages mods replaced, kept from one session to the next.
//!
//! A mod names a stage by its stage hash, which covers constant data a translation does not
//! read, so a translation record cannot give it. A program saved with a replaced stage therefore
//! also saves the stage's hash with a digest of its code. The next start also creates every
//! program that has that code with the mod's module in place of the stage.
//!
//! Stages that differ only in constant data share their code and their translation record, and
//! mods can replace one of them and not another. So a program is created once for each module
//! that a stage with its code runs, and once without modules. A draw takes the one that runs the
//! modules it names.
use super::{CodeDigest, ShaderDiskCache, record_files, storage::PreparedWrite};
use crate::compute::{GuestStage, StageModules, StageReplacements};
use jinnxd_shader::{CompilationInput, Stage, StageCapture, StageHash};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, sync::Arc};

/// The directory of the replaced stages' records, next to the translation records.
pub(super) const DIRECTORY: &str = "replaced_stages";

/// A stage's kind and the digest of the code its translation read.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct StageCode {
    stage: Stage,
    digest: CodeDigest,
}
impl StageCode {
    fn of(capture: &StageCapture) -> Self {
        Self {
            stage: capture.stage(),
            digest: CodeDigest::of(capture.discovery().code_words()),
        }
    }
}

/// The key of a replaced stage's record, which has no payload.
#[derive(Serialize, Deserialize)]
struct ReplacedStage {
    code: StageCode,
    hash: StageHash,
}

/// The saved stages that a session's mods replace, by their code.
#[derive(Default)]
pub(super) struct ReplacedStages {
    stages: HashMap<StageCode, Vec<GuestStage>>,
    outcomes: Arc<crate::compute::ReplacementOutcomes>,
}
impl ReplacedStages {
    /// The saved stages that `modules` replaces.
    pub(super) fn read(cache: &ShaderDiskCache, modules: StageModules) -> Self {
        let StageModules { modules, outcomes } = modules;
        let mut stages: HashMap<StageCode, Vec<GuestStage>> = HashMap::new();
        if let Some(storage) = cache.storage.as_ref().filter(|_| !modules.is_empty()) {
            for path in record_files(&cache.replaced_stages) {
                let Some(record) = storage.read_capture(&path) else {
                    continue;
                };
                let Ok(ReplacedStage { code, hash }) = serde_json::from_slice(&record.key) else {
                    continue;
                };
                if let Some(module) = modules.get(&hash) {
                    stages.entry(code).or_default().push(GuestStage {
                        stage: code.stage,
                        hash,
                        module: Some(module.clone()),
                    });
                }
            }
        }
        Self { stages, outcomes }
    }
    /// Every choice of modules for the stages of the program `input`, except no module at all.
    pub(super) fn of_program(&self, input: &CompilationInput) -> Vec<StageReplacements> {
        if self.stages.is_empty() {
            return Vec::new();
        }
        let mut choices: Vec<Vec<GuestStage>> = vec![Vec::new()];
        for capture in input.stages() {
            let Some(replaced) = self.stages.get(&StageCode::of(capture)) else {
                continue;
            };
            for index in 0..choices.len() {
                for guest in replaced {
                    let mut choice = choices[index].clone();
                    choice.push(guest.clone());
                    choices.push(choice);
                }
            }
        }
        choices
            .into_iter()
            .skip(1)
            .map(|stages| StageReplacements::new(stages, self.outcomes.clone()))
            .collect()
    }
}

impl ShaderDiskCache {
    /// The records of the stages `replacements` replaces in the program whose canonical input is
    /// `canonical`.
    pub(super) fn prepare_replaced_stages(
        &self,
        canonical: &CompilationInput,
        replacements: &StageReplacements,
    ) -> Vec<PreparedWrite> {
        replacements
            .replaced()
            .filter_map(|(guest, _)| {
                let capture = canonical
                    .stages()
                    .iter()
                    .find(|capture| capture.stage() == guest.stage)?;
                let replaced = ReplacedStage {
                    code: StageCode::of(capture),
                    hash: guest.hash,
                };
                let key = serde_json::to_vec(&replaced).ok()?;
                Some(self.prepare_write(&self.replaced_stages, &key, &[], None, None))
            })
            .collect()
    }
}
