//! A guest stage's name across mods, the host driver and the shader workers: its stage hash, and
//! the module a mod ships to run in place of the stage's translation.
use crate::Stage;
use std::{fmt, sync::Arc};

/// The SHA-256 of a program stage's code and constant data, or of a module's words.
pub type StageHash = [u8; 32];

/// A hash as 64 lower-case hex digits.
pub struct HashText<'a>(pub &'a StageHash);
impl fmt::Display for HashText<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0
            .iter()
            .try_for_each(|byte| write!(formatter, "{byte:02x}"))
    }
}

/// The SPIR-V module a mod's `shader` rule names for one guest stage, read at launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageModule {
    /// The stage kind the rule names.
    pub stage: Stage,
    /// The mod's name and the module's file name, as warnings name the module.
    pub name: Arc<str>,
    /// The module's SPIR-V words.
    pub words: Arc<[u32]>,
}
