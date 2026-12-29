use super::compiler::encoding::{self, R10, R11, RAX, Size};
use super::{NativeAssembler, compiler::fp_mode, register_offset};
use crate::a64::fp::Sign;
use crate::a64::{A64State, FpInstruction};
use dynasmrt::{DynasmApi, dynasm};
use std::mem::offset_of;

pub(super) fn vector_offset(register: u8) -> i32 {
    super::compiler::layout::registers(offset_of!(A64State, v) + usize::from(register) * 16)
}

pub(super) fn emit(asm: &mut NativeAssembler, instruction: FpInstruction) {
    match instruction {
        FpInstruction::Scalar {
            source,
            destination,
            double,
            sign,
        } => {
            let source = vector_offset(source);
            if double {
                encoding::load(asm, Size::Qword, RAX, R11, source);
            } else {
                encoding::load(asm, Size::Dword, RAX, R11, source);
            }
            match sign {
                Sign::Preserve => {}
                Sign::Clear | Sign::Toggle => {
                    let sign_bit = if double { 63 } else { 31 };
                    if matches!(sign, Sign::Clear) {
                        dynasm!(asm; .arch x64; btr rax, BYTE sign_bit);
                    } else {
                        dynasm!(asm; .arch x64; btc rax, BYTE sign_bit);
                    }
                }
            }
            scalar_store(asm, destination);
        }
        FpInstruction::Immediate { destination, bits } => {
            dynasm!(asm; .arch x64; mov rax, QWORD bits as i64);
            scalar_store(asm, destination);
        }
        FpInstruction::ToInteger {
            source,
            destination,
            double,
            high,
        } => {
            if destination == 31 {
                return;
            }
            let source = vector_offset(source) + i32::from(high) * 8;
            let destination = register_offset(destination);
            if double {
                encoding::load(asm, Size::Qword, RAX, R11, source);
            } else {
                encoding::load(asm, Size::Dword, RAX, R11, source);
            }
            encoding::store(asm, Size::Qword, R11, destination, RAX);
        }
        FpInstruction::FromInteger {
            source,
            destination,
            double,
            high,
        } => {
            if source == 31 {
                dynasm!(asm; .arch x64; xor eax, eax);
            } else {
                let source = register_offset(source);
                if double {
                    encoding::load(asm, Size::Qword, RAX, R11, source);
                } else {
                    encoding::load(asm, Size::Dword, RAX, R11, source);
                }
            }
            if high {
                let destination = vector_offset(destination) + 8;
                encoding::store(asm, Size::Qword, R11, destination, RAX);
            } else {
                scalar_store(asm, destination);
            }
        }
        FpInstruction::System {
            register,
            status,
            write,
            mask,
        } => {
            let field = super::compiler::layout::registers(if status {
                offset_of!(A64State, fpsr)
            } else {
                A64State::FPCR_OFFSET
            });
            let mask = mask as i32;
            if write {
                if register == 31 {
                    dynasm!(asm; .arch x64; xor r10d, r10d);
                } else {
                    let source = register_offset(register);
                    encoding::load(asm, Size::Dword, R10, R11, source);
                    dynasm!(asm; .arch x64; and r10d, mask);
                }
                if status {
                    encoding::store(asm, Size::Dword, R11, field, R10);
                } else {
                    fp_mode::set_fpcr(asm, 11);
                }
            } else if register != 31 {
                let destination = register_offset(register);
                encoding::load(asm, Size::Dword, RAX, R11, field);
                dynasm!(asm; .arch x64; and eax, mask);
                encoding::store(asm, Size::Qword, R11, destination, RAX);
            }
        }
    }
}

fn scalar_store(asm: &mut NativeAssembler, register: u8) {
    let destination = vector_offset(register);
    encoding::store(asm, Size::Qword, R11, destination, RAX);
    encoding::store_immediate(asm, Size::Qword, R11, destination + 8, 0);
}
