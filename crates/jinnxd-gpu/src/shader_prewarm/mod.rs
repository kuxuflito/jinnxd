//! Static shader extraction for the prepare-shaders launch action, and the
//! programs it prepared.
mod archive;
mod bnsh;
mod containers;
mod glslc;
mod ndsr;
pub(crate) mod preparation;
mod prepared;
mod program_file;
pub(crate) mod scanner;
mod unreal;
mod zip_archive;
pub use preparation::PrewarmProgress;
pub(crate) use preparation::{
    PrewarmBounds, PrewarmObservations, PrewarmState, StaticShaderPrewarmer, default_prewarm_state,
    host_driver_source, static_prewarm,
};
pub use prepared::PrewarmLookupActivity;
pub(crate) use prepared::Prewarmer;
pub use program_file::StaticProgramFile;
pub use scanner::{
    ScanLimits, ScanProgress, ShaderScanFile, ShaderScanStream, ShaderScanner, StaticProgram,
    StaticStage,
};
#[cfg(test)]
mod tests;
