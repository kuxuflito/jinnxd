use super::scalar;
use crate::{
    guest::floating::{
        Floating,
        round::{Mode, Round},
    },
    x86_64::NativeAssembler,
};
use dynasmrt::{DynasmApi, dynasm};

pub(super) fn emit(asm: &mut NativeAssembler, value: Floating, round: Round) {
    let control = match round.mode {
        Mode::Nearest => 0,
        Mode::Minus => 1,
        Mode::Plus => 2,
        Mode::Zero => 3,
        Mode::Away => unreachable!("ties-away rounding uses the specialized bit helper"),
        Mode::Guest => 4,
    } | if round.exact { 0 } else { 8 };
    match (scalar(value), value.double()) {
        (true, false) => dynasm!(asm; .arch x64; roundss xmm0, xmm0, control),
        (true, true) => dynasm!(asm; .arch x64; roundsd xmm0, xmm0, control),
        (false, false) => dynasm!(asm; .arch x64; roundps xmm0, xmm0, control),
        (false, true) => dynasm!(asm; .arch x64; roundpd xmm0, xmm0, control),
    }
}
