use super::encoding::{self, Arithmetic, R9, R11, RCX, Size};
use super::{super::NativeAssembler, a32};
use crate::guest::a32::dsp::Operation::*;
use crate::guest::{A32Status, ExecutionMode, GuestState, a32::dsp::Dsp};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rq};
use std::mem::offset_of;

pub(super) fn emit(asm: &mut NativeAssembler, value: Dsp, pc: u64, mode: ExecutionMode) {
    a32::read(asm, value.rn, Rq::RAX, pc, mode);
    a32::read(asm, value.rm, Rq::R8, pc, mode);
    macro_rules! packed { ($opcode:ident) => { dynasm!(asm; .arch x64; movd xmm0, eax; movd xmm1, r8d; $opcode xmm0, xmm1; movd eax, xmm0) }; }
    match value.operation {
        Bfc | Bfi => {
            let mask =
                (u32::MAX >> (31 - value.second)) & u32::MAX.wrapping_shl(value.first.into());
            if value.operation == Bfc {
                dynasm!(asm; .arch x64; xor eax, eax);
            } else {
                dynasm!(asm; .arch x64; shl eax, value.first as i8);
            }
            a32::read(asm, value.rd, Rq::R8, pc, mode);
            encoding::arithmetic_immediate(asm, Arithmetic::And, false, encoding::RAX, mask as i32);
            encoding::arithmetic_immediate(asm, Arithmetic::And, false, encoding::R8, !mask as i32);
            dynasm!(asm; .arch x64; or eax, r8d);
        }
        Sbfx | Ubfx => {
            let left = 31_u32.wrapping_sub(u32::from(value.first) + u32::from(value.second)) & 31;
            dynasm!(asm; .arch x64; shl eax, left as i8);
            if value.operation == Sbfx {
                dynasm!(asm; .arch x64; sar eax, (31 - value.second) as i8);
            } else {
                dynasm!(asm; .arch x64; shr eax, (31 - value.second) as i8);
            }
        }
        Sxtb | Sxth | Uxtb | Uxth => {
            dynasm!(asm; .arch x64; ror r8d, value.first as i8);
            match value.operation {
                Sxtb => dynasm!(asm; .arch x64; movsx r8d, r8b),
                Sxth => dynasm!(asm; .arch x64; movsx r8d, r8w),
                Uxtb => dynasm!(asm; .arch x64; and r8d, 255),
                _ => dynasm!(asm; .arch x64; and r8d, 65535),
            }
            if value.rn == 15 {
                dynasm!(asm; .arch x64; mov eax, r8d);
            } else {
                dynasm!(asm; .arch x64; add eax, r8d);
            }
        }
        Sxtb16 | Uxtb16 => {
            dynasm!(asm; .arch x64; mov r10d, eax; ror r8d, value.first as i8; xor eax, eax);
            for shift in [0, 16] {
                dynasm!(asm; .arch x64; mov ecx, r8d; shr ecx, shift);
                if value.operation == Sxtb16 {
                    dynasm!(asm; .arch x64; movsx ecx, cl);
                } else {
                    dynasm!(asm; .arch x64; and ecx, 255);
                }
                if value.rn != 15 {
                    dynasm!(asm; .arch x64; mov r9d, r10d; shr r9d, shift; add ecx, r9d);
                }
                dynasm!(asm; .arch x64; and ecx, 65535; shl ecx, shift; or eax, ecx);
            }
        }
        Ssat | Usat | Ssat16 | Usat16 => {
            let signed = matches!(value.operation, Ssat | Ssat16);
            let limit = 1_i32.wrapping_shl(value.first.into());
            let (min, max) = if signed {
                (limit.wrapping_neg(), limit.wrapping_sub(1))
            } else {
                (0, limit.wrapping_sub(1))
            };
            if matches!(value.operation, Ssat16 | Usat16) {
                dynasm!(asm; .arch x64; mov r10d, eax; movsx eax, ax);
                saturate(asm, min, max);
                if value.rd == 15 {
                    dynasm!(asm; .arch x64; and eax, 65535);
                    a32::write(asm, 15, Rq::RAX);
                    return;
                }
                dynasm!(asm; .arch x64; and eax, 65535; mov r8d, eax; mov eax, r10d; sar eax, 16);
                saturate(asm, min, max);
                dynasm!(asm; .arch x64; shl eax, 16; or eax, r8d);
            } else {
                if value.arithmetic_shift {
                    dynasm!(asm; .arch x64; sar eax, (if value.second == 0 { 31 } else { value.second }) as i8);
                } else {
                    dynasm!(asm; .arch x64; shl eax, value.second as i8);
                }
                saturate(asm, min, max);
            }
        }
        Pkh => {
            if value.arithmetic_shift {
                dynasm!(asm; .arch x64; sar r8d, (if value.first == 0 { 31 } else { value.first }) as i8; and r8d, 65535; and eax, -65536; or eax, r8d);
            } else {
                dynasm!(asm; .arch x64; shl r8d, value.first as i8; and r8d, -65536; and eax, 65535; or eax, r8d);
            }
        }
        Sel => {
            let ge = a32::relative(offset_of!(GuestState, a32) + offset_of!(A32Status, ge));
            dynasm!(asm; .arch x64; mov r10d, eax; xor eax, eax);
            encoding::load(asm, Size::Byte, R9, R11, ge);
            for shift in [0, 8, 16, 24] {
                let other = asm.new_dynamic_label();
                let done = asm.new_dynamic_label();
                dynasm!(asm; .arch x64; bt r9d, (shift / 8) as i8; jnc =>other; mov ecx, r10d; jmp =>done; =>other; mov ecx, r8d; =>done; and ecx, (255_u32 << shift) as i32; or eax, ecx);
            }
        }
        Sadd8 | Ssub8 | Uadd8 | Usub8 => {
            let ge = a32::relative(offset_of!(GuestState, a32) + offset_of!(A32Status, ge));
            let unsigned = matches!(value.operation, Uadd8 | Usub8);
            let add = matches!(value.operation, Sadd8 | Uadd8);
            dynasm!(asm; .arch x64; mov r10d, eax; xor eax, eax);
            encoding::store_immediate(asm, Size::Byte, R11, ge, 0);
            for shift in [0, 8, 16, 24] {
                dynasm!(asm; .arch x64; mov ecx, r10d; shr ecx, shift; mov r9d, r8d; shr r9d, shift);
                if unsigned {
                    dynasm!(asm; .arch x64; and ecx, 255; and r9d, 255);
                } else {
                    dynasm!(asm; .arch x64; movsx ecx, cl; movsx r9d, r9b);
                }
                if add {
                    dynasm!(asm; .arch x64; add ecx, r9d);
                } else {
                    dynasm!(asm; .arch x64; sub ecx, r9d);
                }
                let no_ge = asm.new_dynamic_label();
                encoding::arithmetic_immediate(
                    asm,
                    Arithmetic::Compare,
                    false,
                    RCX,
                    if unsigned && add { 256 } else { 0 },
                );
                dynasm!(asm; .arch x64; jl =>no_ge);
                encoding::arithmetic_memory(
                    asm,
                    Arithmetic::Or,
                    Size::Byte,
                    encoding::Address::based(R11, ge),
                    1 << (shift / 8),
                );
                dynasm!(asm; .arch x64; =>no_ge; and ecx, 255; shl ecx, shift; or eax, ecx);
            }
        }
        Shadd8 | Uhadd8 | Shsub8 | Uhsub8 => {
            dynasm!(asm; .arch x64; mov r9d, eax; xor r9d, r8d; mov r10d, r9d; shr r10d, 1);
            if matches!(value.operation, Shadd8 | Uhadd8) {
                dynasm!(asm; .arch x64; and eax, r8d; and r10d, 0x7f7f7f7f; add eax, r10d);
            } else {
                dynasm!(asm; .arch x64; or r10d, 0x80808080_u32 as i32; and r8d, r9d; sub r10d, r8d; xor r10d, 0x80808080_u32 as i32; mov eax, r10d);
            }
            if matches!(value.operation, Shadd8 | Shsub8) {
                dynasm!(asm; .arch x64; and r9d, 0x80808080_u32 as i32; xor eax, r9d);
            }
        }
        Qadd16 => packed!(paddsw),
        Uqadd16 => packed!(paddusw),
        Uqsub16 => packed!(psubusw),
        Uqadd8 => packed!(paddusb),
        Uqsub8 => packed!(psubusb),
        Crc32b | Crc32h | Crc32w | Crc32cb | Crc32ch | Crc32cw => {
            let polynomial = if matches!(value.operation, Crc32cb | Crc32ch | Crc32cw) {
                0x82f63b78_u32
            } else {
                0xedb88320
            };
            let bytes = if matches!(value.operation, Crc32b | Crc32cb) {
                1
            } else if matches!(value.operation, Crc32h | Crc32ch) {
                2
            } else {
                4
            };
            for byte in 0..bytes {
                dynasm!(asm; .arch x64; mov ecx, r8d; shr ecx, (byte * 8) as i8; and ecx, 255; xor eax, ecx);
                for _ in 0..8 {
                    dynasm!(asm; .arch x64; mov ecx, eax; and ecx, 1; neg ecx; and ecx, polynomial as i32; shr eax, 1; xor eax, ecx);
                }
            }
        }
    }
    a32::write(asm, value.rd, Rq::RAX);
}
fn saturate(asm: &mut NativeAssembler, min: i32, max: i32) {
    let upper = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    let q = a32::relative(offset_of!(GuestState, a32) + offset_of!(A32Status, q));
    encoding::arithmetic_immediate(asm, Arithmetic::Compare, false, encoding::RAX, max);
    dynasm!(asm; .arch x64; jle =>upper; mov eax, max);
    encoding::store_immediate(asm, Size::Byte, R11, q, 1);
    dynasm!(asm; .arch x64; jmp =>done; =>upper);
    encoding::arithmetic_immediate(asm, Arithmetic::Compare, false, encoding::RAX, min);
    dynasm!(asm; .arch x64; jge =>done; mov eax, min);
    encoding::store_immediate(asm, Size::Byte, R11, q, 1);
    dynasm!(asm; .arch x64; =>done);
}
