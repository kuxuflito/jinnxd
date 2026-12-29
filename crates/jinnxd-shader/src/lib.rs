//! Guest shader translation and SPIR-V generation.
mod ampere;
pub mod anisotropy;
mod bindings;
pub mod blocks;
pub(crate) mod cfg;
mod code_capture;
mod constant_bank;
pub(crate) mod context;
pub mod device_address;
mod float_ops;
mod integer_compare;
pub(crate) mod ir;
mod local_table;
mod logical;
mod maxwell;
pub(crate) mod mesh;
pub mod nvn_control;
mod resource_types;
pub(crate) mod ssa;
mod stage;
mod stage_module;
mod stage_program;
mod subgroup_mask;
pub use bank_reads::PACKED_GROUP_COUNT_WORDS;
pub use bindings::{
    Binding, BindingError, BindingLimitWarning, BindingLimits, BindingPolicy, ROOT_TABLE_BANKS,
    ReservedBindings, stage_index,
};
pub use cfg::GraphError;
pub use code_capture::{CodeRange, DiscoveryError, DiscoveryInput};
pub use resource_types::{CaptureError, ResourceError, TextureKey, TextureShape};
pub use stage::Stage;
pub use stage_module::{HashText, StageHash, StageModule};

pub(crate) use bindings::{
    BindingAllocator, ROOT_TABLE_BYTES, readable_constant_bank, readable_constant_word,
};

mod bank_reads;
mod capture;
mod draw_parameters;
mod fixed_function;
mod functions;
mod global_memory;
mod hoisted_derivatives;
mod input_usage;
mod optimizer;
mod queries;
mod resources;
pub mod spirv;
mod state;
mod texture;
mod transform_feedback;
pub use capture::*;
pub(crate) use fixed_function::FixedFunctionAttributes;
pub(crate) use functions::{HelperFunctionManager, IrFunction, ShaderIrProgram};
pub use global_memory::GlobalMemoryError;
pub(crate) use global_memory::legalize_global_memory;
pub use maxwell::{AssemblyError, Encoding, LoweringError};
use maxwell::{assemble_program_with_context, finalize_program};
pub use mesh::{MeshLimits, MeshStage, MeshState};
pub use queries::*;
pub use resources::*;
use stage_program::{InstructionContext, PreparedStage, StageLinkage, Usage};
pub use state::*;
/// Version of the translation output. Bump it for every change in discovery,
/// lowering, optimization or emission that alters the SPIR-V or metadata
/// produced for an unchanged input, or whether its translation fails.
/// Persisted translations record it; one written by another version is
/// ignored and its capture translated again.
pub const GENERATOR_VERSION: u32 = 140;

/// Version of the shader resource interface: how a translation assigns constant banks, guest
/// memory, texture handles, stage inputs and stage outputs to its declarations. A mod's
/// replacement module names the version it is written against, and runs only while it is this
/// one. Bump it for every change to that assignment.
pub const SHADER_INTERFACE_VERSION: u32 = 1;

/// The invocations of a guest warp.
pub const WARP_SIZE: u32 = 32;

#[cfg(test)]
#[path = "../tests/mod.rs"]
mod tests;
