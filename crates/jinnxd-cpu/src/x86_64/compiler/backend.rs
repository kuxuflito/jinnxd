use super::super::{NativeAssembler, emit_flags};
use super::encoding::{self, Arithmetic, Condition, Extension, RSP, Size};
use super::ir::{Binary, Operation};
use crate::a64::{Shift, Width};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm};
use regalloc2::Allocation;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    Register(u8),
    Stack(u32),
    VectorRegister(u8),
    VectorStack(u32),
}
impl Place {
    pub fn is_register(self) -> bool {
        matches!(self, Self::Register(_) | Self::VectorRegister(_))
    }
    pub fn allocation(value: Allocation, class: regalloc2::RegClass) -> Self {
        match (value.as_reg(), class) {
            (Some(value), regalloc2::RegClass::Float) => Self::VectorRegister(value.hw_enc() as u8),
            (Some(value), _) => Self::Register(value.hw_enc() as u8),
            (None, regalloc2::RegClass::Float) => {
                Self::VectorStack(value.as_stack().unwrap().index() as u32)
            }
            (None, _) => Self::Stack(value.as_stack().unwrap().index() as u32),
        }
    }
    pub fn edit(from: Allocation, to: Allocation) -> (Self, Self) {
        let class = from
            .as_reg()
            .or_else(|| to.as_reg())
            .expect("move scratch register")
            .class();
        (Self::allocation(from, class), Self::allocation(to, class))
    }
}

#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
pub(super) fn emit_node(
    asm: &mut NativeAssembler,
    operation: Operation,
    registers: &[u8],
    frame: u32,
) {
    let reg = |index: usize| registers[index];
    match operation {
        Operation::MemoryBase
        | Operation::GuestAccess { .. }
        | Operation::GuestExclusiveStore { .. }
        | Operation::GuestAtomicRmw { .. } => {
            unreachable!("native memory requires graph emission")
        }
        Operation::CryptoCall { kind, abi } => {
            super::crypto_call::emit(asm, kind, abi, registers, frame)
        }
        Operation::Sha256 { kind } => super::crypto_call::emit_sha(asm, kind, registers),
        Operation::IntegerToFloat { width, double, vex } => {
            super::fp_allocated::from_integer(asm, width, double, vex, registers)
        }
        Operation::FloatToInteger { width, double } => {
            super::fp_allocated::to_integer(asm, width, double, registers)
        }
        Operation::FpControl => super::fp_mode::set_fpcr(asm, reg(1)),
        Operation::FpMathCall {
            mode,
            double,
            bits,
            signed,
            abi,
        } => super::fp_math::emit(asm, double, bits, signed, abi, mode),
        Operation::FloatingMultiplyAdd {
            double,
            scalar,
            subtract,
            negate,
        } => super::fp_allocated::emit(asm, double, scalar, subtract, negate, registers),
        Operation::VectorTable { length, bytes } => {
            super::simd_table::emit(asm, length, bytes, registers, frame)
        }
        Operation::VectorBlend { vex } => {
            let n = registers[0];
            let m = registers[1];
            let mask = registers[2];
            let d = registers[3];
            if vex {
                encoding::vex_immediate(asm, encoding::sse::VPBLENDVB, d, n, m, mask << 4);
            } else {
                encoding::sse(asm, encoding::sse::PBLENDVB, d, m);
            }
        }
        Operation::LaneGreater { signed } => {
            let n = registers[0];
            let m = registers[1];
            let d = registers[2];
            let greater = if signed {
                Condition::Greater
            } else {
                Condition::Above
            };
            encoding::arithmetic(asm, Arithmetic::Compare, true, n, m);
            encoding::set(asm, greater, d);
            encoding::zero_extend(asm, Extension::Byte, d, d);
            dynasm!(asm; .arch x64; neg Rq(d));
        }
        Operation::LaneShift {
            bytes,
            signed,
            round,
            saturating,
        } => super::simd_shift::emit(asm, bytes, signed, round, saturating, registers),
        Operation::VectorAny { .. } | Operation::VectorGet { .. } | Operation::VectorPut { .. } => {
            super::simd_lane::emit(asm, operation, registers)
        }
        Operation::Packed {
            kind,
            vex,
            immediate,
        } => super::packed::emit(asm, kind, vex, immediate, registers),
        Operation::Crc32(_)
        | Operation::CrcCall { .. }
        | Operation::VectorFromInteger { .. }
        | Operation::VectorXor { .. }
        | Operation::VectorZero { .. }
        | Operation::VectorInsertLow { .. }
        | Operation::VectorShift { .. }
        | Operation::CarrylessMultiply { .. }
        | Operation::VectorExtract32 { .. } => super::crc::emit(asm, operation, registers),
        Operation::Carry { .. }
        | Operation::Multiply(_)
        | Operation::MultiplyImmediate { .. }
        | Operation::MultiplyHigh { .. }
        | Operation::Divide { .. }
        | Operation::VariableShift { .. }
        | Operation::LeadingZeros(_)
        | Operation::ByteSwap(_) => {
            super::scalar_backend::emit(asm, operation, registers);
        }
        Operation::MemoryFence => dynasm!(asm; .arch x64; .bytes &[0xf0, 0x83, 0x0c, 0x24, 0x00]),
        Operation::MonitorStore(field) => {
            let offset = super::memory::monitor_offset(field);
            encoding::store(asm, Size::Qword, registers[0], offset, registers[1]);
        }
        Operation::SystemRead { .. } => unreachable!("counter call requires graph fault state"),
        Operation::ContextArgument => {}
        Operation::PinnedRead(source) => {
            let destination = reg(0);
            dynasm!(asm; .arch x64; mov Rq(destination), Rq(source));
        }
        Operation::PinnedWrite(destination) => {
            let source = reg(0);
            dynasm!(asm; .arch x64; mov Rq(destination), Rq(source));
        }
        Operation::ContextLoad => {
            unreachable!("chain pointer outside graph")
        }
        Operation::Constant(value) => {
            let dest = reg(0);
            if value == 0 {
                encoding::zero(asm, dest);
            } else {
                move_immediate(asm, dest, value);
            }
        }
        Operation::LoadVector(offset) => encoding::load_vector(asm, reg(1), reg(0), offset),
        Operation::StoreVector(offset) => encoding::store_vector(asm, reg(0), offset, reg(1)),
        Operation::Load(offset) => encoding::load(asm, Size::Qword, reg(1), reg(0), offset),
        Operation::Store(offset) => encoding::store(asm, Size::Qword, reg(0), offset, reg(1)),
        Operation::Load8(offset) => encoding::load(asm, Size::Byte, reg(1), reg(0), offset),
        Operation::Store8(offset) => encoding::store(asm, Size::Byte, reg(0), offset, reg(1)),
        Operation::Load32(offset) => encoding::load(asm, Size::Dword, reg(1), reg(0), offset),
        Operation::Store32(offset) => {
            let mut value = reg(1);
            if super::lower::HomeStore::of(offset) == super::lower::HomeStore::Flags {
                dynasm!(asm; .arch x64; mov r10d, Rd(value); and r10d, super::lower::FLAG_BYTES);
                value = 10;
            }
            encoding::store(asm, Size::Dword, reg(0), offset, value);
        }
        Operation::IntegerCompare {
            width,
            condition,
            immediate,
        } => {
            let n = reg(0);
            let d = reg(if immediate.is_some() { 1 } else { 2 });
            super::flags::compare(
                asm,
                Binary::Subtract,
                width,
                n,
                if immediate.is_some() { 0 } else { reg(1) },
                immediate,
            );
            super::flags::set_condition(asm, condition, d, false);
        }
        Operation::CompareSelect {
            operation,
            width,
            condition,
            immediate,
        } => {
            let taken = if immediate.is_some() { 1 } else { 2 };
            super::flags::compare(
                asm,
                operation,
                width,
                reg(0),
                if immediate.is_some() { 0 } else { reg(1) },
                immediate,
            );
            super::flags::select_condition(asm, condition, reg(taken + 2), reg(taken));
        }

        Operation::AdvanceIt => {
            let dest = reg(1);
            let clear = asm.new_dynamic_label();
            let done = asm.new_dynamic_label();
            encoding::test_immediate(asm, dest, 7);
            dynasm!(asm; .arch x64; jz =>clear; mov r10d, Rd(dest); shl r10d, 1; and r10d, 0x1f);
            encoding::arithmetic_immediate(asm, Arithmetic::And, false, dest, 0xe0);
            encoding::arithmetic(asm, Arithmetic::Or, false, dest, encoding::R10);
            dynasm!(asm; .arch x64; jmp =>done; =>clear);
            encoding::move_immediate32(asm, dest, 0);
            dynasm!(asm; .arch x64; =>done);
        }
        Operation::ShiftA32(kind) => {
            dynasm!(asm; .arch x64; mov r8d, r8d; and ecx, 255; and r9d, 1);
            super::a32::shift_register_body(asm, kind);
            dynasm!(asm; .arch x64; shl r9, 32; or r8, r9);
        }
        Operation::ThumbCondition(condition) => {
            let dest = reg(2);
            let it = reg(1);
            let explicit = asm.new_dynamic_label();
            let done = asm.new_dynamic_label();
            let labels: Vec<_> = (0..16).map(|_| asm.new_dynamic_label()).collect();
            dynasm!(asm; .arch x64; mov r10d, Rd(it); test r10d, r10d; jz =>explicit; shr r10d, 4);
            for (condition, label) in labels.iter().enumerate() {
                encoding::arithmetic_immediate(
                    asm,
                    Arithmetic::Compare,
                    false,
                    encoding::R10,
                    condition as i32,
                );
                dynasm!(asm; .arch x64; je =>*label);
            }
            for (condition, label) in labels.into_iter().enumerate() {
                dynasm!(asm; .arch x64; =>label);
                emit_condition_value(asm, condition as u8, dest);
                dynasm!(asm; .arch x64; jmp =>done);
            }
            dynasm!(asm; .arch x64; =>explicit);
            emit_condition_value(asm, condition, dest);
            dynasm!(asm; .arch x64; =>done);
        }

        Operation::PackedFlags(operation) => super::flags::emit(asm, operation, registers),
        Operation::ArithmeticFlags { operation, width } => {
            let left = reg(0);
            let right = reg(1);
            match (operation, width) {
                (Binary::Add, Width::X64) => {
                    dynasm!(asm; .arch x64; mov r10, Rq(left); add r10, Rq(right))
                }
                (Binary::Subtract, Width::X64) => {
                    dynasm!(asm; .arch x64; mov r10, Rq(left); sub r10, Rq(right))
                }
                (Binary::Add, Width::W32) => {
                    dynasm!(asm; .arch x64; mov r10d, Rd(left); add r10d, Rd(right))
                }
                (Binary::Subtract, Width::W32) => {
                    dynasm!(asm; .arch x64; mov r10d, Rd(left); sub r10d, Rd(right))
                }
                (Binary::And, Width::X64) => {
                    dynasm!(asm; .arch x64; mov r10, Rq(left); and r10, Rq(right))
                }
                (Binary::Or, Width::X64) => {
                    dynasm!(asm; .arch x64; mov r10, Rq(left); or r10, Rq(right))
                }
                (Binary::Xor, Width::X64) => {
                    dynasm!(asm; .arch x64; mov r10, Rq(left); xor r10, Rq(right))
                }
                (Binary::And, Width::W32) => {
                    dynasm!(asm; .arch x64; mov r10d, Rd(left); and r10d, Rd(right))
                }
                (Binary::Or, Width::W32) => {
                    dynasm!(asm; .arch x64; mov r10d, Rd(left); or r10d, Rd(right))
                }
                (Binary::Xor, Width::W32) => {
                    dynasm!(asm; .arch x64; mov r10d, Rd(left); xor r10d, Rd(right))
                }
            }
            dynasm!(asm; .arch x64; sets dl; sete r8b; seto r10b);
            if operation == Binary::Subtract {
                dynasm!(asm; .arch x64; setnc r9b);
            } else {
                dynasm!(asm; .arch x64; setc r9b);
            }
            dynasm!(asm; .arch x64; movzx edx, dl; movzx r8d, r8b; shl r8d, 8; or edx, r8d
                ; movzx r9d, r9b; shl r9d, 16; or edx, r9d; movzx r10d, r10b; shl r10d, 24; or edx, r10d);
        }
        Operation::Condition(condition) => emit_condition_value(asm, condition, reg(1)),
        Operation::Select => {
            let condition = reg(0);
            let taken = reg(1);
            let dest = reg(3);
            dynasm!(asm; .arch x64; test Rq(condition), Rq(condition); cmovne Rq(dest), Rq(taken));
        }
        Operation::BinaryImmediate {
            operation: Binary::Add,
            width,
            immediate,
        } if reg(0) != reg(1) => {
            let operand = encoding::Address {
                base: reg(0),
                index: None,
                displacement: immediate,
            };
            encoding::load_address(asm, width == Width::X64, reg(1), operand);
        }
        Operation::BinaryImmediate {
            operation,
            width,
            immediate,
        } => {
            super::encoding::arithmetic_immediate(
                asm,
                operation.into(),
                width == Width::X64,
                reg(1),
                immediate,
            );
        }
        Operation::Binary {
            operation,
            width,
            flags,
        } => {
            let dest = reg(2);
            let right = reg(1);
            let left = reg(0);
            let wide = width == Width::X64;
            match operation {
                Binary::Add if !flags && dest != left && dest != right => {
                    let operand = encoding::Address {
                        base: left,
                        index: Some((right, 1)),
                        displacement: 0,
                    };
                    encoding::load_address(asm, wide, dest, operand);
                }
                Binary::Add => {
                    let other = if dest == right { left } else { right };
                    encoding::arithmetic(asm, Arithmetic::Add, wide, dest, other);
                }
                _ => encoding::arithmetic(asm, operation.into(), wide, dest, right),
            }
            if flags {
                emit_flags(asm, operation == Binary::Subtract);
            }
        }
        Operation::Shift {
            shift,
            amount,
            width,
        } => {
            encoding::shift_immediate(asm, shift, width == Width::X64, reg(1), amount);
        }
        Operation::Extend {
            bits,
            signed,
            width,
        } => {
            let source = reg(0);
            let dest = reg(1);
            let wide = width == Width::X64;
            match (bits, signed, width) {
                (8 | 16, true, _) | (32, true, Width::X64) => {
                    encoding::sign_extend(asm, Extension::of(bits), wide, dest, source)
                }
                (32, _, _) | (8 | 16, false, Width::X64) => {
                    encoding::zero_extend(asm, Extension::of(bits), dest, source)
                }
                (64, _, Width::X64) => {}
                _ => {
                    let size = if wide { 64 } else { 32 };
                    let amount = size - bits;
                    let right = if signed {
                        Shift::SignedRight
                    } else {
                        Shift::Right
                    };
                    encoding::shift_immediate(asm, Shift::Left, wide, dest, amount);
                    encoding::shift_immediate(asm, right, wide, dest, amount);
                }
            }
        }
        Operation::Inline {
            instruction, pc, ..
        } => super::flags::inline(asm, instruction, pc),
    }
}

/// Loads `value` with its shortest encoding that leaves host flags intact:
/// a zero-extending 32-bit move, a sign-extended 32-bit immediate, or full 64 bits.
#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
pub(super) fn move_immediate(asm: &mut NativeAssembler, dest: u8, value: u64) {
    if let Ok(value) = u32::try_from(value) {
        encoding::move_immediate32(asm, dest, value);
    } else if let Some(value) = sign_extended_immediate(value) {
        dynasm!(asm; .arch x64; mov Rq(dest), DWORD value);
    } else {
        dynasm!(asm; .arch x64; mov Rq(dest), QWORD value as i64);
    }
}
/// The 32-bit immediate whose sign extension is `value`, if one exists.
pub(super) fn sign_extended_immediate(value: u64) -> Option<i32> {
    i32::try_from(value as i64).ok()
}

#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
pub(super) fn emit_move(asm: &mut NativeAssembler, from: Place, to: Place, base: i32) {
    if from == to {
        return;
    }
    match (from, to) {
        (Place::Register(from), Place::Register(to)) => {
            dynasm!(asm; .arch x64; mov Rq(to), Rq(from));
        }
        (Place::Register(from), Place::Stack(to)) => {
            let offset = base + to as i32 * 8;
            encoding::store(asm, Size::Qword, RSP, offset, from);
        }
        (Place::Stack(from), Place::Register(to)) => {
            let offset = base + from as i32 * 8;
            encoding::load(asm, Size::Qword, to, RSP, offset);
        }
        (Place::VectorRegister(from), Place::VectorRegister(to)) => {
            encoding::move_vector(asm, to, from);
        }
        (Place::VectorRegister(from), Place::VectorStack(to)) => {
            let offset = base + to as i32 * 8;
            encoding::store_vector(asm, RSP, offset, from);
        }
        (Place::VectorStack(from), Place::VectorRegister(to)) => {
            let offset = base + from as i32 * 8;
            encoding::load_vector(asm, to, RSP, offset);
        }
        _ => unreachable!("allocator move requires matching classes and a scratch register"),
    }
}

/// The unpacked flag bit that A64 condition pairs 0-3 test: Z, C, N and V.
const FLAG_BITS: [u32; 4] = [0x100, 0x10000, 1, 0x1000000];

#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
pub(super) fn emit_condition_value(asm: &mut NativeAssembler, condition: u8, dest: u8) {
    let set = match condition >> 1 {
        pair @ 0..=3 => {
            encoding::test_immediate(asm, dest, FLAG_BITS[usize::from(pair)]);
            Condition::NotEqual
        }
        4 => {
            encoding::arithmetic_immediate(asm, Arithmetic::And, false, dest, 0x10100);
            encoding::arithmetic_immediate(asm, Arithmetic::Compare, false, dest, 0x10000);
            Condition::Equal
        }
        5 | 6 => {
            dynasm!(asm; .arch x64; mov r10d, Rd(dest); shr r10d, 24);
            encoding::arithmetic(asm, Arithmetic::Xor, false, dest, encoding::R10);
            let mask = if condition >> 1 == 6 { 0x101 } else { 1 };
            encoding::test_immediate(asm, dest, mask);
            Condition::Equal
        }
        _ => return encoding::move_immediate32(asm, dest, 1),
    };
    encoding::set(asm, set, dest);
    encoding::zero_extend(asm, Extension::Byte, dest, dest);
    if condition & 1 != 0 {
        encoding::arithmetic_immediate(asm, Arithmetic::Xor, false, dest, 1);
    }
}
