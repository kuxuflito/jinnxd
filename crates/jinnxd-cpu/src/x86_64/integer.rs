use super::compiler::encoding::{self, R8, R9, R11, RAX, Size};
use super::{A64State, NativeAssembler, Nzcv, Width, dynasm, offset_of, register_offset};
use crate::a64::{AluOperation, IntegerAlu, Operand, Shift};
use dynasmrt::DynasmApi;

pub(super) fn emit(asm: &mut NativeAssembler, instruction: IntegerAlu) {
    let source = register_offset(instruction.source());
    let wide = instruction.width() == Width::X64;
    if instruction.source() == 31 && !instruction.source_is_sp() {
        dynasm!(asm; .arch x64; xor eax, eax);
    } else if wide {
        encoding::load(asm, Size::Qword, RAX, R11, source);
    } else {
        encoding::load(asm, Size::Dword, RAX, R11, source);
    }
    match instruction.operand() {
        Operand::Immediate(value) => dynasm!(asm; .arch x64; mov r8, QWORD value as i64),
        operand => {
            let register = match operand {
                Operand::Shifted { register, .. }
                | Operand::Extended { register, .. }
                | Operand::Carry { register } => register,
                Operand::Immediate(_) => unreachable!(),
            };
            let source = register_offset(register);
            if register == 31 {
                dynasm!(asm; .arch x64; xor r8d, r8d);
            } else if wide {
                encoding::load(asm, Size::Qword, R8, R11, source);
            } else {
                encoding::load(asm, Size::Dword, R8, R11, source);
            }
            match operand {
                Operand::Shifted {
                    shift,
                    amount,
                    invert,
                    ..
                } => {
                    match (wide, shift) {
                        (true, Shift::Left) => dynasm!(asm; .arch x64; shl r8, amount as i8),
                        (true, Shift::Right) => dynasm!(asm; .arch x64; shr r8, amount as i8),
                        (true, Shift::SignedRight) => dynasm!(asm; .arch x64; sar r8, amount as i8),
                        (true, Shift::RotateRight) => dynasm!(asm; .arch x64; ror r8, amount as i8),
                        (false, Shift::Left) => dynasm!(asm; .arch x64; shl r8d, amount as i8),
                        (false, Shift::Right) => dynasm!(asm; .arch x64; shr r8d, amount as i8),
                        (false, Shift::SignedRight) => {
                            dynasm!(asm; .arch x64; sar r8d, amount as i8)
                        }
                        (false, Shift::RotateRight) => {
                            dynasm!(asm; .arch x64; ror r8d, amount as i8)
                        }
                    }
                    if invert {
                        dynasm!(asm; .arch x64; not r8);
                    }
                }
                Operand::Extended {
                    bits,
                    signed,
                    amount,
                    ..
                } => {
                    if bits < 64 {
                        let shift = 64 - bits;
                        dynasm!(asm; .arch x64; shl r8, shift as i8);
                        if signed {
                            dynasm!(asm; .arch x64; sar r8, shift as i8);
                        } else {
                            dynasm!(asm; .arch x64; shr r8, shift as i8);
                        }
                    }
                    dynasm!(asm; .arch x64; shl r8, amount as i8);
                }
                _ => {}
            }
        }
    }
    let with_carry = matches!(instruction.operand(), Operand::Carry { .. });
    if with_carry {
        let c = super::compiler::layout::registers(
            offset_of!(A64State, nzcv) + offset_of!(Nzcv, carry),
        );
        // Operand preparation may change host flags. Load guest carry last.
        encoding::load(asm, Size::Byte, R9, R11, c);
        dynasm!(asm; .arch x64; bt r9d, 0);
        if instruction.operation() == AluOperation::Subtract {
            dynasm!(asm; .arch x64; cmc);
        }
    }
    match (wide, instruction.operation(), with_carry) {
        (true, AluOperation::Add, false) => dynasm!(asm; .arch x64; add rax, r8),
        (true, AluOperation::Add, true) => dynasm!(asm; .arch x64; adc rax, r8),
        (true, AluOperation::Subtract, false) => dynasm!(asm; .arch x64; sub rax, r8),
        (true, AluOperation::Subtract, true) => dynasm!(asm; .arch x64; sbb rax, r8),
        (true, AluOperation::And, _) => dynasm!(asm; .arch x64; and rax, r8),
        (true, AluOperation::Or, _) => dynasm!(asm; .arch x64; or rax, r8),
        (true, AluOperation::Xor, _) => dynasm!(asm; .arch x64; xor rax, r8),
        (false, AluOperation::Add, false) => dynasm!(asm; .arch x64; add eax, r8d),
        (false, AluOperation::Add, true) => dynasm!(asm; .arch x64; adc eax, r8d),
        (false, AluOperation::Subtract, false) => dynasm!(asm; .arch x64; sub eax, r8d),
        (false, AluOperation::Subtract, true) => dynasm!(asm; .arch x64; sbb eax, r8d),
        (false, AluOperation::And, _) => dynasm!(asm; .arch x64; and eax, r8d),
        (false, AluOperation::Or, _) => dynasm!(asm; .arch x64; or eax, r8d),
        (false, AluOperation::Xor, _) => dynasm!(asm; .arch x64; xor eax, r8d),
    }
    if instruction.sets_flags() {
        super::emit_flags(asm, instruction.operation() == AluOperation::Subtract);
    }
    if instruction.destination() != 31 || instruction.destination_is_sp() {
        let destination = register_offset(instruction.destination());
        encoding::store(asm, Size::Qword, R11, destination, RAX);
    }
}
