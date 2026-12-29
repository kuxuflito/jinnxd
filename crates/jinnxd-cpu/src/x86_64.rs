//! Native x86-64 instruction emitters and executable storage.

use crate::a64::{A64State, AddSubImmediate, Instruction, Nzcv, Operation, Width};
use compiler::encoding::{self, Arithmetic, Condition, R11, RAX, Size};

pub mod compiler;
mod control_flow;
mod fp;
pub(crate) mod fp_environment;
mod integer;
pub(crate) mod memory;
mod scalar;
mod simd;
mod system;
use dynasmrt::dynasm;
use std::{io, mem::offset_of};

type NativeAssembler = dynasmrt::VecAssembler<dynasmrt::x64::X64Relocation>;

mod storage;
#[cfg(target_os = "windows")]
mod windows;
pub(crate) use storage::CodeStorage;
use storage::ExecutableCode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Abi {
    SystemV,
    Windows,
}

/// Compilation fails before any executable block is published.
#[derive(Debug)]
pub enum CompileError {
    /// Persisted code failed bounded emission-template validation.
    Artifact(String),
    /// Platform continuation registration requires checked access recompilation.
    NativeLandingUnavailable,
    /// Required native instruction or OS register-state support is absent.
    HostFeature(&'static str),
    /// SSA allocation or machine-operand verification failed.
    Allocation(String),
    /// Captured guest control flow is not a valid instruction layout.
    ControlFlow { address: u64, reason: &'static str },
    /// Internal label resolution failed before executable publication.
    Assembly(dynasmrt::DynasmError),
    /// Guest address, execution mode and original unsupported word in a graph.
    UnsupportedAt {
        address: u64,
        mode: crate::guest::ExecutionMode,
        word: u32,
    },
    /// Host allocation, protection or instruction-cache operation failed.
    Memory(io::Error),
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NativeLandingUnavailable => f.write_str("native memory landing unavailable"),
            Self::Artifact(error) => write!(f, "native artifact: {error}"),
            Self::HostFeature(required) => write!(f, "native code requires host {required}"),
            Self::Allocation(error) => write!(f, "register allocation: {error}"),
            Self::ControlFlow { address, reason } => {
                write!(f, "guest control flow at {address:#x}: {reason}")
            }
            Self::Assembly(error) => write!(f, "native assembly: {error}"),
            Self::UnsupportedAt {
                address,
                mode,
                word,
            } => {
                write!(
                    f,
                    "unsupported {mode:?} instruction {word:08x} at {address:#x}"
                )
            }
            Self::Memory(error) => write!(f, "executable memory: {error}"),
        }
    }
}

impl std::error::Error for CompileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Artifact(_) | Self::NativeLandingUnavailable => None,
            Self::HostFeature(_)
            | Self::Allocation(_)
            | Self::ControlFlow { .. }
            | Self::UnsupportedAt { .. } => None,
            Self::Assembly(error) => Some(error),
            Self::Memory(error) => Some(error),
        }
    }
}

fn emit_instruction(asm: &mut NativeAssembler, instruction: Instruction, pc: u64) {
    match instruction {
        Instruction::AddSub(value) => emit(asm, value),
        Instruction::Move(value) => control_flow::emit_move(asm, value),
        Instruction::Integer(value) => integer::emit(asm, value),
        Instruction::Scalar(value) => scalar::emit(asm, value, pc),
        Instruction::Fp(value) => fp::emit(asm, value),
        Instruction::Tls(value) => system::emit(asm, value),
        Instruction::Simd(value) => simd::emit(asm, value),
        Instruction::Branch(value) => control_flow::emit_branch(asm, value, pc),
    }
}

fn register_offset(register: u8) -> i32 {
    compiler::layout::registers(if register == 31 {
        offset_of!(A64State, sp)
    } else {
        offset_of!(A64State, x) + usize::from(register) * size_of::<u64>()
    })
}

fn emit(asm: &mut NativeAssembler, instruction: AddSubImmediate) {
    let source = register_offset(instruction.source());
    // A64's largest shifted immediate is 0xfff000, so x86 imm32 sign
    // extension cannot turn an accepted positive immediate into a negative one.
    let immediate = instruction.immediate() as i32;
    match instruction.width() {
        Width::X64 => {
            encoding::load(asm, Size::Qword, encoding::RAX, R11, source);
            match instruction.operation() {
                Operation::Add => {
                    encoding::arithmetic_immediate(asm, Arithmetic::Add, true, RAX, immediate)
                }
                Operation::Subtract => {
                    encoding::arithmetic_immediate(asm, Arithmetic::Subtract, true, RAX, immediate)
                }
            }
        }
        Width::W32 => {
            encoding::load(asm, Size::Dword, encoding::RAX, R11, source);
            match instruction.operation() {
                Operation::Add => {
                    encoding::arithmetic_immediate(asm, Arithmetic::Add, false, RAX, immediate)
                }
                Operation::Subtract => {
                    encoding::arithmetic_immediate(asm, Arithmetic::Subtract, false, RAX, immediate)
                }
            }
        }
    }
    if instruction.sets_flags() {
        emit_flags(asm, instruction.operation() == Operation::Subtract);
    }

    if instruction.destination() != 31 || !instruction.sets_flags() {
        let destination = register_offset(instruction.destination());
        // EAX arithmetic cleared RAX's high half, including for WSP writes.
        encoding::store(asm, Size::Qword, R11, destination, encoding::RAX);
    }
}

fn emit_flags(asm: &mut NativeAssembler, subtract: bool) {
    let flag = |field| compiler::layout::registers(offset_of!(A64State, nzcv) + field);
    let n = flag(offset_of!(Nzcv, negative));
    let z = flag(offset_of!(Nzcv, zero));
    let c = flag(offset_of!(Nzcv, carry));
    let v = flag(offset_of!(Nzcv, overflow));
    // SETcc preserves flags. A64 subtraction C is the inverse of x86 borrow.
    // Native AND clears CF/OF, giving the required logical C/V values too.
    encoding::set_memory(asm, Condition::Sign, encoding::Address::based(R11, n));
    encoding::set_memory(asm, Condition::Equal, encoding::Address::based(R11, z));
    if subtract {
        encoding::set_memory(
            asm,
            Condition::AboveOrEqual,
            encoding::Address::based(R11, c),
        );
    } else {
        encoding::set_memory(asm, Condition::Below, encoding::Address::based(R11, c));
    }
    encoding::set_memory(asm, Condition::Overflow, encoding::Address::based(R11, v));
}

#[cfg(test)]
pub(crate) mod tests;
