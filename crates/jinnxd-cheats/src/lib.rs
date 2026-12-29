//! Atmosphere cheats: the cheat-text compiler, the virtual machine that runs a
//! compiled cheat against guest memory, and the tamper machine that runs every
//! installed cheat periodically.
//!
//! The kernel side is behind [`TamperedProcess`]; the loader supplies the
//! region bases and the cheat text, and the input path supplies the pressed
//! buttons. Diagnostics go through the `log` facade under the target
//! `"TamperMachine"`, worded as the recorded reference logs that the tests
//! replay.
//!
//! A leaf crate without workspace dependencies.

mod compiler;
mod instruction;
mod machine;
mod process;
mod program;

pub use machine::{PlayerIndex, TamperMachine};
pub use process::{MemoryFault, RegionBases, TamperedProcess};

/// The log target of every message here.
const LOG_TARGET: &str = "TamperMachine";

#[cfg(test)]
mod reference_tests;
