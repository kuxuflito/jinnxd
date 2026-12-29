//! Ampere instructions lowered into shared control flow and register IR.
//!
//! Decoding reads every field of the 128-bit encoding through [`fields::Fields`];
//! a set bit that no decoder reads makes the instruction unsupported. Each
//! family module owns its decoding and lowering. Lowering reads every source
//! before the first destination write, so destinations may alias sources.
mod alu;
mod at_exit;
mod atomic;
mod attribute;
mod conversion;
mod decode;
mod double;
mod fields;
mod floating;
mod flow;
mod frames;
mod half;
mod integer;
mod jump_table;
mod matrix;
mod memory;
mod predicate;
mod shift;
mod stage_buffer;
mod subgroup;
mod system;
mod texture;

use crate::context::AssembledProgram;
use crate::queries::ResourceQueries;
use crate::spirv::ShaderError;
use crate::stage_program::ConcurrentWrites;
use crate::{ComputeState, HostCapabilities, InstructionContext, ShaderIsa, Stage};

const INSTRUCTION_BYTES: u64 = 16;

/// Translation inputs other than the instruction words.
#[derive(Clone, Copy)]
pub(crate) struct Context<'a> {
    pub(crate) host: &'a HostCapabilities,
    /// Captured texture state, which tells buffer fetches from 1D fetches.
    pub(crate) resources: &'a dyn ResourceQueries,
    pub(crate) stage: StageContext<'a>,
}

/// What the translation knows of the stage beyond its resources.
#[derive(Clone, Copy)]
pub(crate) enum StageContext<'a> {
    /// Discovery, which decodes instructions and lowers none.
    Discovery,
    /// A compute program; the cell is set when the translation reads the
    /// mask of the bound constant banks.
    Compute {
        constant_buffer_use_read: &'a std::cell::Cell<bool>,
        writes: ConcurrentWrites,
    },
    /// A graphics stage: its header, state and attribute map. Its context
    /// records the reads of the bound-bank mask.
    Graphics {
        context: &'a InstructionContext<'a>,
        writes: ConcurrentWrites,
    },
}

impl<'a> Context<'a> {
    /// The graphics stage's context; none for discovery and compute.
    fn graphics(&self) -> Option<&'a InstructionContext<'a>> {
        match self.stage {
            StageContext::Graphics { context, .. } => Some(context),
            StageContext::Discovery | StageContext::Compute { .. } => None,
        }
    }

    fn concurrent_writes(&self) -> ConcurrentWrites {
        match self.stage {
            StageContext::Graphics { writes, .. } | StageContext::Compute { writes, .. } => writes,
            // Discovery lowers an instruction only to find the registers it
            // writes, which both forms of a strong load share.
            StageContext::Discovery => ConcurrentWrites::Possible,
        }
    }

    /// The mask of the stage's bound constant banks, recording that the
    /// translation depends on it.
    fn constant_buffer_use(&self) -> u32 {
        match self.stage {
            StageContext::Graphics { context, .. } => context.constant_buffer_use(),
            StageContext::Compute {
                constant_buffer_use_read,
                ..
            } => {
                constant_buffer_use_read.set(true);
                self.resources.constant_buffer_use()
            }
            StageContext::Discovery => unreachable!("discovery lowers no instruction"),
        }
    }
}

pub(crate) use flow::Program;
pub(crate) use matrix::{
    Accumulation, FragmentMovement, HalfRounding, SubgroupWidth, fragment_exchange_words,
    multiply_add,
};

/// Discovers, translates and completes a compute program. The cell is set
/// when the translation reads the mask of the bound constant banks.
pub(crate) fn assemble(
    queries: &dyn crate::queries::InputQueries,
    host: &HostCapabilities,
    state: &ComputeState,
    constant_buffer_use_read: &std::cell::Cell<bool>,
) -> Result<(AssembledProgram, Program, SubgroupWidth), ShaderError> {
    let context = |host, writes| Context {
        host,
        resources: queries,
        stage: StageContext::Compute {
            constant_buffer_use_read,
            writes,
        },
    };
    // Discovery lowers the instructions before a jump table to find the
    // registers they write, which may read the bound-bank mask. Both forms
    // of a strong load write the same registers, as do both subgroup widths.
    // A host whose reported subgroups are narrower than the warp is rejected
    // here, before the width is chosen, even if it could create warp-wide
    // ones.
    let program = Program::discover(
        queries,
        context(host, ConcurrentWrites::Possible),
        Stage::Compute,
        0,
    )?;
    queries
        .complete_code(program.code_size())
        .map_err(ShaderError::Discovery)?;
    let width = SubgroupWidth::of(program.usage(), state, host);
    // Only other invocations of the program itself run in its dispatch.
    let writes = ConcurrentWrites::of(program.usage().features & crate::Usage::STORE != 0);
    let assembled = program.assemble(context(&width.host(host), writes))?;
    Ok((assembled, program, width))
}

/// Whether `code`, whole instructions from a program's first, contains a
/// matrix multiply-add (`HMMA`).
pub(crate) fn has_matrix_multiply_add(code: &[u8]) -> bool {
    code.chunks_exact(INSTRUCTION_BYTES as usize)
        .any(|instruction| {
            let word = |half: &[u8]| u64::from_le_bytes(half.try_into().unwrap());
            let (low, high) = instruction.split_at(size_of::<u64>());
            decode::is_matrix_multiply_add([word(low), word(high)])
        })
}

fn unsupported(address: u64, words: [u64; 2]) -> ShaderError {
    ShaderError::UnsupportedInstruction {
        isa: ShaderIsa::Ampere,
        address,
        words,
    }
}
