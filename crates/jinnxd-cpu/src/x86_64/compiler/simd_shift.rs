//! Variable lane shifts with allocated operands and temporaries.
#![expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
use super::super::NativeAssembler;
use super::encoding::{self, Arithmetic, Extension};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm};

fn mask(asm: &mut NativeAssembler, r: u8, bytes: u8) {
    match bytes {
        1 | 2 => dynasm!(asm; .arch x64; and Rq(r),(1i32<<(bytes*8))-1),
        4 => encoding::move_register(asm, false, r, r),
        8 => {}
        _ => unreachable!(),
    }
}
fn sign_extend(asm: &mut NativeAssembler, r: u8, bytes: u8) {
    if bytes != 8 {
        encoding::sign_extend(asm, Extension::of(bytes * 8), true, r, r);
    }
}
fn set_qc(asm: &mut NativeAssembler, s: &[u8]) {
    encoding::arithmetic_immediate(asm, Arithmetic::Or, false, s[4], 1 << 27);
}

fn limit(asm: &mut NativeAssembler, s: &[u8], width: u8, signed: bool, input: u8) {
    let bits = width * 8;
    let maximum = if signed {
        (u64::MAX >> (65 - bits)) as i64
    } else {
        (u64::MAX >> (64 - bits)) as i64
    };
    if signed {
        let minimum = (1u64 << (bits - 1)).wrapping_neg() as i64;
        dynasm!(asm; .arch x64; mov Rq(s[6]), QWORD maximum; mov Rq(s[7]), QWORD minimum
            ; test Rq(input), Rq(input); cmovs Rq(s[6]), Rq(s[7]); mov Rq(s[3]), Rq(s[6]));
    } else {
        dynasm!(asm; .arch x64; mov Rq(s[3]), QWORD maximum);
    }
    set_qc(asm, s);
}

fn left(asm: &mut NativeAssembler, s: &[u8], width: u8, signed: bool, saturating: bool) {
    if saturating {
        dynasm!(asm; .arch x64; mov Rq(s[5]),Rq(s[3]));
    }
    dynasm!(asm; .arch x64; shl Rq(s[3]),cl);
    if saturating {
        // Reversing the lane-width shift detects lost bits and signed overflow.
        mask(asm, s[3], width);
        if signed {
            sign_extend(asm, s[3], width);
        }
        dynasm!(asm; .arch x64; mov Rq(s[6]),Rq(s[3]));
        if signed {
            dynasm!(asm; .arch x64; sar Rq(s[6]),cl);
        } else {
            dynasm!(asm; .arch x64; shr Rq(s[6]),cl);
        }
        let done = asm.new_dynamic_label();
        dynasm!(asm; .arch x64; cmp Rq(s[6]),Rq(s[5]);je =>done);
        limit(asm, s, width, signed, s[5]);
        dynasm!(asm; .arch x64; =>done);
    }
}
fn right(asm: &mut NativeAssembler, s: &[u8], signed: bool, round: bool) {
    if round {
        // Add the discarded bit after shifting to retain unsigned carry.
        dynasm!(asm; .arch x64; mov Rq(s[5]),Rq(s[3]);dec ecx;shr Rq(s[5]),cl;inc ecx);
        encoding::arithmetic_immediate(asm, Arithmetic::And, false, s[5], 1);
    }
    if signed {
        dynasm!(asm; .arch x64; sar Rq(s[3]),cl);
    } else {
        dynasm!(asm; .arch x64; shr Rq(s[3]),cl);
    }
    if round {
        dynasm!(asm; .arch x64; add Rq(s[3]),Rq(s[5]));
    }
}

fn register(
    asm: &mut NativeAssembler,
    s: &[u8],
    width: u8,
    signed: bool,
    round: bool,
    saturating: bool,
) {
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
        dynasm!(asm; .arch x64; test Rq(s[3]), Rq(s[3]); jz =>done);
        limit(asm, s, width, signed, s[3]);
        dynasm!(asm; .arch x64; jmp =>done);
    } else {
        dynasm!(asm; .arch x64; jmp =>zero);
    }
    dynasm!(asm; .arch x64; =>ordinary_left);
    left(asm, s, width, signed, saturating);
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
        dynasm!(asm; .arch x64; jg =>zero; shr Rq(s[3]), (width * 8 - 1) as i8);
        encoding::arithmetic_immediate(asm, Arithmetic::And, false, s[3], 1);
        dynasm!(asm; .arch x64; jmp =>done);
    } else if !round && signed {
        dynasm!(asm; .arch x64; sar Rq(s[3]), BYTE 63; jmp =>done);
    } else {
        dynasm!(asm; .arch x64; jmp =>zero);
    }
    dynasm!(asm; .arch x64; =>in_range);
    right(asm, s, signed, round);
    dynasm!(asm; .arch x64; jmp =>done; =>zero);
    encoding::zero(asm, s[3]);
    dynasm!(asm; .arch x64; =>done);
}

pub(super) fn emit(
    asm: &mut NativeAssembler,
    bytes: u8,
    signed: bool,
    round: bool,
    saturating: bool,
    registers: &[u8],
) {
    let mut mapped = [0; 8];
    if saturating {
        mapped[..registers.len()].copy_from_slice(registers);
    } else {
        mapped[0] = registers[0];
        mapped[1] = registers[1];
        mapped[3] = registers[2];
        if round {
            mapped[5] = registers[3];
        }
    }
    let s = &mapped;
    dynasm!(asm; .arch x64; mov Rq(s[3]),Rq(s[0]));
    if saturating {
        encoding::move_register(asm, false, s[4], s[2]);
    }
    dynasm!(asm; .arch x64; movsx ecx,cl);
    if signed {
        sign_extend(asm, s[3], bytes);
    }
    register(asm, s, bytes, signed, round, saturating);
    mask(asm, s[3], bytes);
}
