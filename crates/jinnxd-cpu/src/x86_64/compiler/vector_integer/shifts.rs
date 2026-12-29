use super::super::encoding::{self, Arithmetic, R11, Size};
use super::{lane, mask, narrowing, offset, sign_extend, snapshot};
use crate::{
    a64::A64State,
    guest::vector_integer::{Narrowing, Shift, VectorInteger},
    x86_64::NativeAssembler,
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rq};
use std::mem::offset_of;

fn set_qc(asm: &mut NativeAssembler) {
    let fpsr = crate::x86_64::compiler::layout::registers(offset_of!(A64State, fpsr));
    encoding::arithmetic_memory(
        asm,
        Arithmetic::Or,
        Size::Dword,
        encoding::Address::based(R11, fpsr),
        1 << 27,
    );
}

fn limit(asm: &mut NativeAssembler, width: u8, signed: bool, input: Rq) {
    let bits = width * 8;
    let maximum = if signed {
        (u64::MAX >> (65 - bits)) as i64
    } else {
        (u64::MAX >> (64 - bits)) as i64
    };
    if signed {
        let minimum = (1u64 << (bits - 1)).wrapping_neg() as i64;
        dynasm!(asm; .arch x64; mov r9, QWORD maximum; mov r10, QWORD minimum
            ; test Rq(input), Rq(input); cmovs r9, r10; mov rax, r9);
    } else {
        dynasm!(asm; .arch x64; mov rax, QWORD maximum);
    }
    set_qc(asm);
}

// A fixed count is emitted as an immediate; register shifts use the guarded CL.
fn left(asm: &mut NativeAssembler, width: u8, signed: bool, count: Option<u8>, saturating: bool) {
    if count == Some(0) {
        return;
    }
    if let Some(count) = count
        && count >= width * 8
    {
        if saturating {
            let done = asm.new_dynamic_label();
            dynasm!(asm; .arch x64; test rax, rax; jz =>done);
            limit(asm, width, signed, Rq::RAX);
            dynasm!(asm; .arch x64; =>done);
        } else {
            dynasm!(asm; .arch x64; xor eax, eax);
        }
        return;
    }
    if saturating {
        dynasm!(asm; .arch x64; mov r8, rax);
    }
    if let Some(count) = count {
        dynasm!(asm; .arch x64; shl rax, count as i8);
    } else {
        dynasm!(asm; .arch x64; shl rax, cl);
    }
    if saturating {
        // Reverse the lane-width result to detect lost unsigned bits and signed
        // overflow while keeping RDX intact.
        mask(asm, Rq::RAX, width);
        if signed {
            sign_extend(asm, Rq::RAX, width);
        }
        dynasm!(asm; .arch x64; mov r9, rax);
        match (signed, count) {
            (true, Some(count)) => dynasm!(asm; .arch x64; sar r9, count as i8),
            (false, Some(count)) => dynasm!(asm; .arch x64; shr r9, count as i8),
            (true, None) => dynasm!(asm; .arch x64; sar r9, cl),
            (false, None) => dynasm!(asm; .arch x64; shr r9, cl),
        }
        let done = asm.new_dynamic_label();
        dynasm!(asm; .arch x64; cmp r9, r8; je =>done);
        limit(asm, width, signed, Rq::R8);
        dynasm!(asm; .arch x64; =>done);
    }
}

fn right(asm: &mut NativeAssembler, width: u8, signed: bool, count: Option<u8>, round: bool) {
    if let Some(count) = count
        && count >= width * 8
    {
        if !signed && round && count == width * 8 {
            dynasm!(asm; .arch x64; shr rax, (width * 8 - 1) as i8; and eax, 1);
        } else if signed && !round {
            dynasm!(asm; .arch x64; sar rax, BYTE 63);
        } else {
            dynasm!(asm; .arch x64; xor eax, eax);
        }
        return;
    }
    if round {
        // Add the discarded high bit after shifting. This preserves the carry
        // of a rounded 64-bit unsigned input and avoids signed addition overflow.
        dynasm!(asm; .arch x64; mov r8, rax);
        if let Some(count) = count {
            dynasm!(asm; .arch x64; shr r8, (count - 1) as i8);
        } else {
            dynasm!(asm; .arch x64; dec ecx; shr r8, cl; inc ecx);
        }
        dynasm!(asm; .arch x64; and r8d, 1);
    }
    match (signed, count) {
        (true, Some(count)) => dynasm!(asm; .arch x64; sar rax, count as i8),
        (false, Some(count)) => dynasm!(asm; .arch x64; shr rax, count as i8),
        (true, None) => dynasm!(asm; .arch x64; sar rax, cl),
        (false, None) => dynasm!(asm; .arch x64; shr rax, cl),
    }
    if round {
        dynasm!(asm; .arch x64; add rax, r8);
    }
}

fn register(asm: &mut NativeAssembler, width: u8, signed: bool, round: bool, saturating: bool) {
    let right_label = asm.new_dynamic_label();
    let ordinary_left = asm.new_dynamic_label();
    let zero = asm.new_dynamic_label();
    let done = asm.new_dynamic_label();
    encoding::arithmetic_immediate(asm, Arithmetic::Compare, false, encoding::RCX, 0);
    dynasm!(asm; .arch x64; jl =>right_label);
    encoding::arithmetic_immediate(
        asm,
        Arithmetic::Compare,
        false,
        encoding::RCX,
        (width * 8) as i32,
    );
    dynasm!(asm; .arch x64; jl =>ordinary_left);
    if saturating {
        dynasm!(asm; .arch x64; test rax, rax; jz =>done);
        limit(asm, width, signed, Rq::RAX);
        dynasm!(asm; .arch x64; jmp =>done);
    } else {
        dynasm!(asm; .arch x64; jmp =>zero);
    }
    dynasm!(asm; .arch x64; =>ordinary_left);
    left(asm, width, signed, None, saturating);
    dynasm!(asm; .arch x64; jmp =>done; =>right_label; neg ecx);
    let in_range = asm.new_dynamic_label();
    encoding::arithmetic_immediate(
        asm,
        Arithmetic::Compare,
        false,
        encoding::RCX,
        (width * 8) as i32,
    );
    dynasm!(asm; .arch x64; jl =>in_range);
    if round && !signed {
        dynasm!(asm; .arch x64; jg =>zero; shr rax, (width * 8 - 1) as i8; and eax, 1; jmp =>done);
    } else if !round && signed {
        dynasm!(asm; .arch x64; sar rax, BYTE 63; jmp =>done);
    } else {
        dynasm!(asm; .arch x64; jmp =>zero);
    }
    dynasm!(asm; .arch x64; =>in_range);
    right(asm, width, signed, None, round);
    dynasm!(asm; .arch x64; jmp =>done; =>zero; xor eax, eax; =>done);
}

pub(super) fn emit(asm: &mut NativeAssembler, value: VectorInteger, kind: Shift) {
    snapshot(asm, value.n, 0);
    snapshot(asm, value.m, 1);
    snapshot(asm, value.destination, 2);
    dynasm!(asm; .arch x64; pxor xmm3, xmm3);
    let width = value.element_bytes;
    for index in 0..value.destination.bytes / width {
        match kind {
            Shift::Widen { count } => {
                lane(asm, 0, index, width / 2, Rq::RAX);
                if value.signed {
                    sign_extend(asm, Rq::RAX, width / 2);
                }
                dynasm!(asm; .arch x64; shl rax, count as i8);
            }
            Shift::Narrow { count, round, mode } => {
                let signed = matches!(mode, Narrowing::Signed | Narrowing::SignedToUnsigned);
                lane(asm, 0, index, width * 2, Rq::RAX);
                if signed {
                    sign_extend(asm, Rq::RAX, width * 2);
                }
                right(asm, width * 2, signed, Some(count), round);
                if !matches!(mode, Narrowing::Plain) {
                    narrowing::clamp(asm, width, mode);
                }
            }
            Shift::Register { round, saturating } => {
                lane(asm, 0, index, width, Rq::RAX);
                if value.signed {
                    sign_extend(asm, Rq::RAX, width);
                }
                lane(asm, 1, index, width, Rq::RCX);
                dynasm!(asm; .arch x64; movsx ecx, cl);
                register(asm, width, value.signed, round, saturating);
            }
            Shift::Immediate {
                count,
                round,
                accumulate,
                insert,
                saturating,
            } => {
                lane(asm, 0, index, width, Rq::RAX);
                if value.signed {
                    sign_extend(asm, Rq::RAX, width);
                }
                if count < 0 {
                    right(
                        asm,
                        width,
                        value.signed,
                        Some(count.unsigned_abs() as u8),
                        round,
                    );
                } else {
                    left(asm, width, value.signed, Some(count as u8), saturating);
                }
                if accumulate {
                    lane(asm, 2, index, width, Rq::R8);
                    dynasm!(asm; .arch x64; add rax, r8);
                }
                if insert {
                    let lane_mask = u64::MAX >> (64 - width * 8);
                    let keep = if count >= 0 {
                        if count == 0 { 0 } else { (1u64 << count) - 1 }
                    } else if count.unsigned_abs() >= u16::from(width * 8) {
                        lane_mask
                    } else {
                        lane_mask ^ (lane_mask >> count.unsigned_abs())
                    };
                    lane(asm, 2, index, width, Rq::R9);
                    dynasm!(asm; .arch x64; mov r8, QWORD keep as i64; and r9, r8; or rax, r9);
                }
            }
        }
        mask(asm, Rq::RAX, width);
        dynasm!(asm; .arch x64; movq xmm4, rax);
        if index != 0 {
            dynasm!(asm; .arch x64; pslldq xmm4, (index * width) as i8);
        }
        dynasm!(asm; .arch x64; por xmm3, xmm4);
    }
    let address = offset(value.destination);
    if value.destination.bytes == 8 && (!value.a64 || value.destination.offset != 0) {
        encoding::sse_memory(
            asm,
            encoding::sse::MOVQ_STORE,
            3,
            encoding::Address::based(R11, address),
        );
    } else {
        encoding::store_vector(asm, R11, address, 3);
    }
}
