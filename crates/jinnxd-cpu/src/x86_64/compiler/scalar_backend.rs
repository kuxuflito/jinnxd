use super::super::NativeAssembler;
use super::encoding::{self, Arithmetic, Unary};
use super::ir::Operation;
use crate::a64::Width;
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm};

#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
pub(super) fn emit(asm: &mut NativeAssembler, operation: Operation, registers: &[u8]) {
    match operation {
        Operation::Carry {
            width,
            subtract,
            flags,
        } => {
            let left = registers[0];
            let right = registers[1];
            let carry = registers[2];
            let dest = if flags { 10 } else { registers[3] };
            dynasm!(asm; .arch x64; bt Rq(carry), 16);
            if flags {
                dynasm!(asm; .arch x64; mov Rq(dest), Rq(left));
            }
            if subtract {
                dynasm!(asm; .arch x64; cmc);
            }
            let arithmetic = if subtract {
                Arithmetic::SubtractWithBorrow
            } else {
                Arithmetic::AddWithCarry
            };
            encoding::arithmetic(asm, arithmetic, width == Width::X64, dest, right);
            if flags {
                dynasm!(asm; .arch x64; sets dl; sete r8b; seto r10b);
                if subtract {
                    dynasm!(asm; .arch x64; setnc r9b);
                } else {
                    dynasm!(asm; .arch x64; setc r9b);
                }
                dynasm!(asm; .arch x64; movzx edx, dl; movzx r8d, r8b; shl r8d, 8; or edx, r8d
                    ; movzx r9d, r9b; shl r9d, 16; or edx, r9d; movzx r10d, r10b; shl r10d, 24; or edx, r10d);
            }
        }
        Operation::Multiply(width) => {
            let dest = registers[2];
            let right = registers[1];
            encoding::multiply(asm, width == Width::X64, dest, right);
        }
        Operation::MultiplyImmediate { width, immediate } => {
            let input = registers[0];
            let dest = registers[1];
            encoding::multiply_immediate(asm, width == Width::X64, dest, input, immediate);
        }
        Operation::MultiplyHigh { signed } => {
            let right = registers[1];
            if signed {
                dynasm!(asm; .arch x64; imul Rq(right));
            } else {
                dynasm!(asm; .arch x64; mul Rq(right));
            }
        }
        Operation::Divide { width, signed } => {
            let right = registers[1];
            let wide = width == Width::X64;
            let zero = asm.new_dynamic_label();
            let divide = asm.new_dynamic_label();
            let done = asm.new_dynamic_label();
            if !wide {
                dynasm!(asm; .arch x64; mov eax, eax);
            }
            encoding::test(asm, width.into(), right, right);
            dynasm!(asm; .arch x64; jz =>zero);
            if signed {
                let minimum = if wide {
                    i64::MIN
                } else {
                    i64::from(i32::MIN as u32)
                };
                dynasm!(asm; .arch x64; mov r10, QWORD minimum; cmp rax, r10; jne =>divide);
                encoding::arithmetic_immediate(asm, Arithmetic::Compare, wide, right, -1);
                dynasm!(asm; .arch x64; je =>done);
            }
            dynasm!(asm; .arch x64; =>divide);
            match (wide, signed) {
                (true, true) => dynasm!(asm; .arch x64; cqo),
                (false, true) => dynasm!(asm; .arch x64; cdq),
                (_, false) => dynasm!(asm; .arch x64; xor edx, edx),
            }
            let division = if signed {
                Unary::SignedDivide
            } else {
                Unary::Divide
            };
            encoding::unary(asm, division, wide, right);
            dynasm!(asm; .arch x64; jmp =>done; =>zero; xor eax, eax; =>done);
        }
        Operation::VariableShift { width, shift } => {
            let dest = registers[2];
            encoding::shift_count(asm, shift, width == Width::X64, dest);
            // A zero count leaves x86's destination untouched, including its upper half.
            if width == Width::W32 {
                encoding::move_register(asm, false, dest, dest);
            }
        }
        Operation::LeadingZeros(width) => {
            let dest = registers[1];
            let bits = if width == Width::X64 { 64 } else { 32 };
            let nonzero = asm.new_dynamic_label();
            encoding::bit_scan_reverse(asm, width == Width::X64, dest, registers[0]);
            dynasm!(asm; .arch x64; jnz =>nonzero);
            encoding::move_immediate32(asm, dest, bits | (bits - 1));
            dynasm!(asm; .arch x64; =>nonzero);
            encoding::arithmetic_immediate(asm, Arithmetic::Xor, false, dest, bits as i32 - 1);
        }
        Operation::ByteSwap(width) => {
            let dest = registers[1];
            encoding::byte_swap(asm, width == Width::X64, dest);
        }
        _ => unreachable!("scalar backend operation"),
    }
}
