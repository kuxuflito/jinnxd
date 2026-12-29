//! Instruction decoding: scheduling controls, the execution guard, control
//! flow and dispatch to the instruction families.
//!
//! Families decode by the opcode's base (bits 0..9) and read the operand form
//! (bits 9..12) themselves; memory, atomic, subgroup, system and control
//! instructions decode by the full 12-bit opcode.
use super::Context;
use super::fields::{Fields, Predicate};
use super::integer::Destination;
use super::{
    INSTRUCTION_BYTES, atomic, attribute, conversion, double, floating, half, integer, matrix,
    memory, predicate, stage_buffer, subgroup, system, texture, unsupported,
};
use crate::ShaderIsa;
use crate::ir::{Register, Value};
use crate::spirv::{GuestFeature, ShaderError};

const DELAY: std::ops::Range<u32> = 105..109;
const YIELD: u32 = 109;
const DEPENDENCY_BARRIERS: [u32; 2] = [110, 113];
const RESERVED_DEPENDENCY_BARRIER: u32 = 6;
const MAX_YIELD_DELAY: u32 = 11;
const BRANCH_OFFSET_BYTES: i64 = 4;
const BRANCH_OFFSET_BITS: u32 = 48;

#[derive(Clone)]
pub(super) struct Decoded {
    pub(super) guard: Predicate,
    pub(super) instruction: Instruction,
}

#[derive(Clone)]
pub(super) enum Instruction {
    /// `BRA`: taken when the execution guard, `condition` and, for `.DIV`
    /// and `.CONV`, the warp's convergence all hold.
    Branch {
        target: u64,
        condition: Predicate,
        convergence: Option<Convergence>,
    },
    /// `EXIT`: ends the invocation when its execution guard and condition hold.
    Exit {
        condition: Predicate,
    },
    /// `CALL.REL`: a jump to the callee. With `.NOINC` the caller places the
    /// return address in a register itself; without it the call also pushes
    /// its return site for a stack-form return. Translation gives each call
    /// its own copy of the callee, which knows its call, so both are jumps.
    Call {
        target: u64,
        no_increment: bool,
    },
    /// `RET.REL.NODEC`: a jump to the program offset in a register pair,
    /// `base` bytes from the program start. `RET.REL` without `.NODEC`
    /// (`register` is `None`) pops the return site of the innermost call.
    Return {
        register: Option<u8>,
        base: i64,
    },
    /// `BRX`, or `BRXU` with a uniform register: a jump to the program
    /// offset in a register pair plus `base`. Discovery resolves the offsets
    /// from the jump table the register is loaded from.
    IndirectBranch {
        register: Register,
        base: i64,
    },
    /// `KILL`: ends a fragment invocation without its outputs.
    Kill,
    /// `BMOV.64 ATEXIT_PC`: installs the at-exit handler from a register pair
    /// (`install`) or clears it with zero. Discovery resolves the handler from
    /// the program's prologue ([`super::at_exit`]) and admits only the
    /// installation there and the clearing in the handler.
    AtExit {
        install: bool,
    },
    /// `BAR.SYNC 0`: a workgroup execution and shared-memory barrier. It
    /// keeps its place in the control flow, as for Maxwell; invocations that
    /// exited before it still reach it with their work skipped (see
    /// `spirv::exited_invocations`).
    Barrier,
    /// Reconvergence and scheduling controls, which order no memory and
    /// change no register in a per-invocation execution model.
    Nop,
    Operation(Operation),
}

/// The convergence test of `BRA.DIV` and `BRA.CONV`: whether every lane
/// the mask names is active at the branch.
#[derive(Clone, Copy)]
pub(super) struct Convergence {
    /// The uniform register holding the lane mask.
    pub(super) mask: u8,
    /// The mask is the register's complement.
    pub(super) complement: bool,
    /// `.DIV` branches when the active lanes are not the mask, `.CONV`
    /// when they are.
    pub(super) diverged: bool,
}

#[derive(Clone)]
pub(super) enum Operation {
    Integer(integer::Instruction),
    Floating(floating::Instruction),
    Double(double::Instruction),
    Half(half::Instruction),
    Conversion(conversion::Instruction),
    Predicate(predicate::Instruction),
    Memory(memory::Instruction),
    Atomic(atomic::Instruction),
    Subgroup(subgroup::Instruction),
    Matrix(matrix::Instruction),
    System(system::Instruction),
    Texture(texture::Instruction),
    Attribute(attribute::Instruction),
}

impl Operation {
    /// Records the stage features and attributes the operation uses, in a
    /// stage whose header declares `declared_inputs`.
    pub(super) fn usage(
        &self,
        usage: &mut crate::Usage,
        stage: crate::Stage,
        declared_inputs: u128,
    ) {
        usage.features |= match self {
            Self::Floating(instruction) => instruction.usage(),
            Self::Conversion(instruction) => instruction.usage(),
            Self::Memory(instruction) => instruction.usage(),
            Self::Atomic(instruction) => instruction.usage(),
            Self::Subgroup(instruction) => instruction.usage(),
            Self::Matrix(instruction) => instruction.usage(),
            Self::System(instruction) => instruction.usage(stage),
            Self::Texture(instruction) => instruction.usage(),
            Self::Attribute(instruction) => {
                instruction.usage(usage, stage, declared_inputs);
                0
            }
            _ => 0,
        };
    }

    /// Whether the operation reads other lanes of the warp or its lane
    /// numbering, beyond the subgroup operations [`Self::usage`] records.
    pub(super) fn reads_warp(&self) -> bool {
        match self {
            Self::System(instruction) => instruction.reads_warp(),
            _ => false,
        }
    }
}

impl Operation {
    /// Lowers the operation in one block. A retried atomic retries across
    /// blocks and is lowered by the caller instead.
    pub(super) fn lower(
        self,
        builder: &mut crate::ir::Builder,
        context: Context<'_>,
    ) -> Result<(), crate::stage_program::InvalidAttribute> {
        match self {
            Self::Integer(instruction) => instruction.lower(builder),
            Self::Floating(instruction) => instruction.lower(builder),
            Self::Double(instruction) => instruction.lower(builder),
            Self::Half(instruction) => instruction.lower(builder),
            Self::Conversion(instruction) => instruction.lower(builder),
            Self::Predicate(instruction) => instruction.lower(builder),
            Self::Memory(instruction) => instruction.lower(builder, context),
            Self::Atomic(instruction) => instruction.lower(builder),
            Self::Subgroup(instruction) => instruction.lower(builder, context),
            Self::Matrix(instruction) => instruction.lower(builder),
            Self::System(instruction) => instruction.lower(builder, context),
            Self::Texture(instruction) => instruction.lower(builder),
            Self::Attribute(instruction) => return instruction.lower(builder, context.graphics()),
        }
        Ok(())
    }

    /// The registers and predicates the operation writes. Instructions
    /// that need the graphics stage or its bound banks report their decoded
    /// destinations during discovery. A retrying atomic needs more than one
    /// block and ends the walk.
    pub(super) fn written(&self, context: Context<'_>) -> Option<Vec<crate::ir::Register>> {
        match self {
            Self::Atomic(atomic) if atomic.retries() => return None,
            Self::Attribute(instruction) => return Some(instruction.written()),
            Self::Memory(instruction)
                if matches!(context.stage, super::StageContext::Discovery) =>
            {
                if let Some(written) = instruction.segmented_constant_destinations() {
                    return Some(written);
                }
            }
            _ => {}
        }
        let mut builder = crate::ir::Builder::new();
        self.clone().lower(&mut builder, context).ok()?;
        Some(
            builder
                .operations
                .iter()
                .flat_map(|operation| operation.destinations.iter())
                .filter_map(|destination| match *destination {
                    crate::ir::Value::Register(register) => Some(register),
                    _ => None,
                })
                .collect(),
        )
    }
}

/// Whether the instruction `words` is a matrix multiply-add (`HMMA`) of
/// any form.
pub(super) fn is_matrix_multiply_add(words: [u64; 2]) -> bool {
    Fields::new(words).get(0..12) == MULTIPLY_ADD_OPCODE
}

pub(super) fn decode(
    address: u64,
    words: [u64; 2],
    context: Context<'_>,
) -> Result<Decoded, ShaderError> {
    let mut fields = Fields::new(words);
    let opcode = fields.get(0..12);
    let matrix = || ShaderError::UnsupportedFeature {
        isa: ShaderIsa::Ampere,
        address,
        words,
        feature: GuestFeature::MatrixMultiply,
    };
    if UNLOWERED_MATRIX_OPCODES.contains(&opcode) {
        return Err(matrix());
    }
    // A matrix form the lowering does not cover fails as the feature.
    let failure = || {
        if MATRIX_OPCODES.contains(&opcode) {
            matrix()
        } else {
            unsupported(address, words)
        }
    };
    scheduling(&mut fields).ok_or_else(failure)?;
    let guard = if uniform_guard(opcode) {
        fields.uniform_predicate(12, 15)
    } else {
        fields.predicate(12, 15)
    };
    let instruction = instruction(address, opcode, &mut fields, context)
        .and_then(|instruction| fields.finish(instruction))
        .ok_or_else(failure)?;
    Ok(Decoded { guard, instruction })
}

/// Rejects the reserved scheduling encodings; the valid ones constrain only
/// hardware issue, which the shared IR's in-order effects already satisfy.
/// Bits 122..126 are operand reuse hints and bits 126..128 are reserved.
fn scheduling(fields: &mut Fields) -> Option<()> {
    let delay = fields.get(DELAY);
    if fields.bit(YIELD) && !(1..=MAX_YIELD_DELAY).contains(&delay) {
        return None;
    }
    if DEPENDENCY_BARRIERS
        .into_iter()
        .any(|start| fields.get(start..start + 3) == RESERVED_DEPENDENCY_BARRIER)
    {
        return None;
    }
    fields.expect(126..128, 0)
}

/// Instructions on the uniform datapath take a uniform predicate guard.
fn uniform_guard(opcode: u32) -> bool {
    let base = opcode & 0x1ff;
    (super::alu::UNIFORM_OPCODES.contains(&base) && opcode != 0x886) || opcode == 0x9c3
}

/// `HMMA`, the matrix multiply-add.
const MULTIPLY_ADD_OPCODE: u32 = 0x23c;
/// `MOVM`, `HMMA` and `LDSM`, which [`matrix`] lowers in their
/// half-precision forms.
const MATRIX_OPCODES: [u32; 3] = [0x23a, MULTIPLY_ADD_OPCODE, 0x83b];
/// Integer, binary and double-precision matrix multiply-adds (`IMMA`,
/// `BMMA`, `DMMA`).
const UNLOWERED_MATRIX_OPCODES: [u32; 3] = [0x237, 0x23d, 0x23f];

fn instruction(
    address: u64,
    opcode: u32,
    fields: &mut Fields,
    context: Context<'_>,
) -> Option<Instruction> {
    Some(match opcode {
        0x947 => {
            // The branch is taken when the guard and the condition predicate
            // both hold, as Mesa's NAK encodes `BRA`.
            let condition = fields.predicate(87, 90);
            // `.U` (1) says the branch is uniform across the warp, a hint.
            // `.DIV` (2) and `.CONV` (3) test the lanes of a uniform-register
            // mask (bits 24..30, complemented by bit 30, present with bit
            // 91).
            let convergence = match fields.get(32..34) {
                0 | 1 => None,
                mode => {
                    fields.expect(91..92, 1)?;
                    let mask = fields.get(24..30) as u8;
                    let complement = fields.bit(30);
                    fields.expect(31..32, 0)?;
                    Some(Convergence {
                        mask,
                        complement,
                        diverged: mode == 2,
                    })
                }
            };
            let target = relative_target(address, fields)?;
            if condition.is_constant(false) {
                Instruction::Nop
            } else {
                Instruction::Branch {
                    target,
                    condition,
                    convergence,
                }
            }
        }
        0x944 => {
            condition(fields)?;
            // `.NOINC` (bit 86) keeps no stack entry.
            Instruction::Call {
                target: relative_target(address, fields)?,
                no_increment: fields.bit(86),
            }
        }
        0x950 => {
            condition(fields)?;
            let register = fields.gpr(24);
            // The register pair is aligned and ends before `RZ`.
            (register.is_multiple_of(2) && register < 254).then_some(())?;
            let base = branch_offset(fields)
                .checked_add_unsigned(address.checked_add(INSTRUCTION_BYTES)?)?;
            // Bit 85 selects the absolute forms, which address the program
            // region and are unsupported; bit 86 the stack-free form. A
            // stack-form return takes its site from the stack, not from the
            // register pair or offset it encodes.
            fields.expect(85..86, 0)?;
            let register = fields.bit(86).then_some(register);
            Instruction::Return { register, base }
        }
        0x949 => {
            condition(fields)?;
            let register = fields.gpr(24);
            (register.is_multiple_of(2) && register < 254).then_some(())?;
            let base = branch_offset(fields)
                .checked_add_unsigned(address.checked_add(INSTRUCTION_BYTES)?)?;
            Instruction::IndirectBranch {
                register: Register::Gpr(register),
                base,
            }
        }
        0x958 => {
            condition(fields)?;
            // The uniform register pair is aligned and ends before `URZ`.
            let register = fields.uniform(24)?;
            (register.is_multiple_of(2) && register < 62).then_some(())?;
            fields.expect(91..92, 1)?;
            let base = branch_offset(fields)
                .checked_add_unsigned(address.checked_add(INSTRUCTION_BYTES)?)?;
            Instruction::IndirectBranch {
                register: Register::Uniform(register),
                base,
            }
        }
        0x94d => {
            let condition = fields.predicate(87, 90);
            // `.NO_ATEXIT` (bit 85) skips an installed at-exit handler,
            // which discovery resolves from the encoding.
            fields.bit(85);
            if condition.is_constant(false) {
                Instruction::Nop
            } else {
                Instruction::Exit { condition }
            }
        }
        0x34e => {
            // `LEPC` writes the address of its instruction. The capture has
            // no record of the program's address in the program region, so
            // the pair holds the offset in the program, which gives the same
            // differences, the only use the guest compiler makes of it.
            let destination = Destination::decode(fields, super::alu::File::Ordinary)?;
            destination.is_aligned(2).then_some(())?;
            Instruction::Operation(Operation::System(system::Instruction::Move {
                destination,
                sources: [
                    Value::Constant(address as u32),
                    Value::Constant((address >> 32) as u32),
                ],
                count: 2,
            }))
        }
        0x357 => {
            fields.expect(16..32, 0)?;
            fields.gpr(32);
            Instruction::AtExit { install: true }
        }
        0x957 => {
            fields.expect(16..105, 0)?;
            Instruction::AtExit { install: false }
        }
        0x95b => {
            condition(fields)?;
            Instruction::Kill
        }
        0xb1d => {
            // Barrier 0 for the whole workgroup; the deferred-blocking form
            // differs only in scheduling.
            fields.bit(80);
            Instruction::Barrier
        }
        // `ERRBAR` orders error reporting only.
        0x918 | 0x9ab => Instruction::Nop,
        0x941 | 0x942 | 0x945 | 0x946 | 0x948 | 0x348 | 0x91a | 0x9af => {
            // Every field of these controls is a reconvergence or scheduling
            // operand without effect on results. `DEPBAR` waits for a
            // scoreboard count, which in-order execution already satisfies;
            // `LDGDEPBAR` groups asynchronous copies for it.
            fields.get(16..105);
            Instruction::Nop
        }
        _ => Instruction::Operation(operation(opcode, fields, context)?),
    })
}

/// The signed byte offset at bits 34..82, in words.
fn branch_offset(fields: &mut Fields) -> i64 {
    let low = u64::from(fields.get(34..64));
    let high = u64::from(fields.get(64..82));
    let offset = (high << 30) | low;
    let shift = 64 - BRANCH_OFFSET_BITS;
    ((offset << shift) as i64 >> shift) * BRANCH_OFFSET_BYTES
}

/// The instruction a relative branch or call reaches from the next one.
fn relative_target(address: u64, fields: &mut Fields) -> Option<u64> {
    let offset = branch_offset(fields);
    address
        .checked_add(INSTRUCTION_BYTES)
        .and_then(|next| next.checked_add_signed(offset))
        .filter(|target| target.is_multiple_of(INSTRUCTION_BYTES))
}

/// The second predicate of `CALL`, `RET` and `KILL`; only true is supported,
/// so the execution guard alone conditions the instruction.
fn condition(fields: &mut Fields) -> Option<()> {
    fields.predicate(87, 90).is_constant(true).then_some(())
}

fn operation(opcode: u32, fields: &mut Fields, context: Context<'_>) -> Option<Operation> {
    Some(match opcode {
        0xb60 | 0x361 | 0xb63 | 0x364 | 0xb66 | 0x367 | 0xb69 | 0x36a | 0xb6c | 0x36d | 0xb6f
        | 0x370 | 0xf60 | 0xf63 | 0xf66 | 0xf69 | 0xf6c | 0xf6f | 0x593 | 0x595 | 0x59f | 0xb97
        | 0xb99 | 0xb9b | 0xb9d | 0xf93 | 0xf95 | 0xf97 | 0xf99 | 0xf9b | 0xf9d | 0xf9f | 0x394
        | 0x396 | 0x3a0 | 0x998 | 0x99a | 0x99c | 0x99e => {
            Operation::Texture(texture::decode(opcode, fields, context)?)
        }
        0x381 | 0x383 | 0x384 | 0x386 | 0x387 | 0x388 | 0x981 | 0x983 | 0x984 | 0x986 | 0x987
        | 0x988 | 0xb82 | 0xabb => Operation::Memory(memory::decode(opcode, fields)?),
        0x38c | 0x38d | 0x3a8 | 0x3a9 | 0x98c | 0x98e | 0x98f | 0x992 | 0x9a8 | 0xf8c => {
            Operation::Atomic(atomic::decode(opcode, fields)?)
        }
        0x389 | 0x589 | 0x989 | 0xf89 | 0x806 | 0x886 | 0x3a1 | 0x3c4 => {
            Operation::Subgroup(subgroup::decode(opcode, fields)?)
        }
        0x23a | 0x23c | 0x83b => Operation::Matrix(matrix::decode(opcode, fields)?),
        0x919 | 0x9c3 | 0x805 | 0x882 | 0xc82 | 0xab9 | 0x3c2 => {
            Operation::System(system::decode(opcode, fields)?)
        }
        0x321 => Operation::Attribute(attribute::load(fields)?),
        0x322 => Operation::Attribute(attribute::store(fields)?),
        0x326 | 0x526 => Operation::Attribute(attribute::interpolate(opcode, fields)?),
        0x923 => Operation::Attribute(attribute::Instruction::StageBuffer(stage_buffer::read(
            fields,
        )?)),
        0x927 => Operation::Attribute(attribute::Instruction::StageBuffer(stage_buffer::write(
            fields,
        )?)),
        0x324 | 0x924 => Operation::Attribute(attribute::output(opcode, fields)?),
        _ => family(opcode & 0x1ff, fields)?,
    })
}

fn family(base: u32, fields: &mut Fields) -> Option<Operation> {
    Some(match base {
        0x00c | 0x08c | 0x01c | 0x09c | 0x003 | 0x083 | 0x004 => {
            Operation::Predicate(predicate::decode(base, fields)?)
        }
        0x008..=0x00b | 0x020..=0x023 | 0x108 => {
            Operation::Floating(floating::decode(base, fields)?)
        }
        0x028..=0x02b => Operation::Double(double::decode(base, fields)?),
        0x030..=0x034 | 0x040 => Operation::Half(half::decode(base, fields)?),
        0x03e | 0x043 | 0x045 | 0x104..=0x107 | 0x110..=0x113 => {
            Operation::Conversion(conversion::decode(base, fields)?)
        }
        _ => Operation::Integer(integer::decode(base, fields)?),
    })
}
