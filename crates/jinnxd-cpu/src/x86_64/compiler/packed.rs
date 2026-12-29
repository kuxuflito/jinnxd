//! Allocatable packed integer and floating-point primitives for SIMD lowering.
use super::super::NativeAssembler;
use super::encoding::{self, sse};

pub(super) const SELECT_HIGH_QWORD: u8 = 0b10;
pub(super) const SWAP_ADJACENT_DWORDS: u8 = 0b10_11_00_01;

macro_rules! independent {
    (unary) => {
        true
    };
    (shuffle) => {
        true
    };
    (vex_unary) => {
        true
    };
    (vex_shuffle) => {
        true
    };
    ($shape:ident) => {
        false
    };
}
macro_rules! emit_primitive {
    (binary_immediate, $asm:ident, $v:ident, $d:ident, $n:ident, $m:ident, $i:ident, $op:expr) => {
        if $v {
            encoding::vex_immediate($asm, $op, $d, $n, $m, $i)
        } else {
            encoding::sse_immediate($asm, $op, $d, $m, $i)
        }
    };
    (binary, $asm:ident, $v:ident, $d:ident, $n:ident, $m:ident, $i:ident, $op:expr) => {
        if $v {
            encoding::vex($asm, $op, $d, $n, $m)
        } else {
            encoding::sse($asm, $op, $d, $m)
        }
    };
    (shift, $asm:ident, $v:ident, $d:ident, $n:ident, $m:ident, $i:ident, $op:expr) => {
        if $v {
            encoding::vex_shift($asm, $op, $d, $n, $i)
        } else {
            encoding::sse_shift($asm, $op, $d, $i)
        }
    };
    (shuffle, $asm:ident, $v:ident, $d:ident, $n:ident, $m:ident, $i:ident, $op:expr) => {
        if $v {
            encoding::vex_unary_immediate($asm, $op, $d, $n, $i)
        } else {
            encoding::sse_immediate($asm, $op, $d, $n, $i)
        }
    };
    (unary, $asm:ident, $v:ident, $d:ident, $n:ident, $m:ident, $i:ident, $op:expr) => {
        if $v {
            encoding::vex_unary($asm, $op, $d, $n)
        } else {
            encoding::sse($asm, $op, $d, $n)
        }
    };
    // F16C forms exist only with VEX; the half-precision store form takes
    // its source in ModRM.reg.
    (vex_shuffle, $asm:ident, $v:ident, $d:ident, $n:ident, $m:ident, $i:ident, $op:expr) => {
        encoding::vex_unary_immediate($asm, $op, $n, $d, $i)
    };
    (vex_unary, $asm:ident, $v:ident, $d:ident, $n:ident, $m:ident, $i:ident, $op:expr) => {
        encoding::vex_unary($asm, $op, $d, $n)
    };
}
macro_rules! primitives {
    ($($kind:ident = $id:literal, $shape:ident, $opcode:expr;)*) => {
        #[derive(Clone, Copy, Debug)]
        #[repr(u8)]
        pub(super) enum Packed {
            $($kind = $id,)*
            Movq = 86,
            Gfni = 87,
            TernaryLogic = 88,
            Clear32 = 89,
        }
        impl Packed {
            pub fn independent(self, vex: bool) -> bool {
                match self {
                    $(Self::$kind => vex || independent!($shape),)*
                    Self::Movq | Self::Clear32 | Self::TernaryLogic => true,
                    // GF2P8AFFINEQB is emitted without a VEX form, so its destination stays tied.
                    Self::Gfni => false,
                }
            }
        }
        pub(super) fn emit(
            asm: &mut NativeAssembler,
            kind: Packed,
            vex: bool,
            immediate: u8,
            registers: &[u8],
        ) {
            let n = registers[0];
            let m = registers[1];
            let d = registers[registers.len() - 1];
            match kind {
                $(Packed::$kind => emit_primitive!($shape, asm, vex, d, n, m, immediate, $opcode),)*
                Packed::Movq => {
                    if vex {
                        encoding::vex_unary(asm, sse::MOVQ, d, n);
                    } else {
                        encoding::sse(asm, sse::MOVQ, d, n);
                    }
                }
                Packed::Clear32 => {
                    if vex {
                        encoding::vex_immediate(asm, sse::INSERTPS, d, n, n, 0x0e);
                    } else {
                        encoding::sse_immediate(asm, sse::INSERTPS, d, n, 0x0e);
                    }
                }
                Packed::Gfni => encoding::sse_immediate(asm, sse::GF2P8AFFINEQB, d, m, immediate),
                Packed::TernaryLogic => {
                    // The admitted truth tables ignore the implicit destination input.
                    asm.extend([
                        0x62, 0xf3 ^ ((d & 8) << 4) ^ ((m & 8) << 2),
                        ((!n & 15) << 3) | 5, 0x08, 0x25,
                        0xc0 | ((d & 7) << 3) | (m & 7), immediate,
                    ]);
                }
            }
        }
    }
}
primitives! {
    Aesenclast = 100, binary, sse::AESENCLAST;
    Aesdeclast = 101, binary, sse::AESDECLAST;
    Aesenc = 102, binary, sse::AESENC;
    Aesimc = 103, unary, sse::AESIMC;
    Shufps = 104, binary_immediate, sse::SHUFPS;
    Palignr = 105, binary_immediate, sse::PALIGNR;
    Paddb = 0, binary, sse::PADDB;
    Paddw = 1, binary, sse::PADDW;
    Paddd = 2, binary, sse::PADDD;
    Paddq = 3, binary, sse::PADDQ;
    Psubb = 4, binary, sse::PSUBB;
    Psubw = 5, binary, sse::PSUBW;
    Psubd = 6, binary, sse::PSUBD;
    Psubq = 7, binary, sse::PSUBQ;
    Pand = 8, binary, sse::PAND;
    Pandn = 9, binary, sse::PANDN;
    Por = 10, binary, sse::POR;
    Pcmpeqb = 12, binary, sse::PCMPEQB;
    Pcmpeqw = 13, binary, sse::PCMPEQW;
    Pcmpeqd = 14, binary, sse::PCMPEQD;
    Pcmpgtb = 15, binary, sse::PCMPGTB;
    Pcmpgtw = 16, binary, sse::PCMPGTW;
    Pcmpgtd = 17, binary, sse::PCMPGTD;
    Pmullw = 18, binary, sse::PMULLW;
    Pmuludq = 19, binary, sse::PMULUDQ;
    Pmulhw = 20, binary, sse::PMULHW;
    Pavgb = 22, binary, sse::PAVGB;
    Pavgw = 23, binary, sse::PAVGW;
    Pminub = 24, binary, sse::PMINUB;
    Pminsw = 25, binary, sse::PMINSW;
    Pmaxub = 26, binary, sse::PMAXUB;
    Pmaxsw = 27, binary, sse::PMAXSW;
    Punpcklbw = 28, binary, sse::PUNPCKLBW;
    Punpcklwd = 29, binary, sse::PUNPCKLWD;
    Punpckldq = 30, binary, sse::PUNPCKLDQ;
    Punpcklqdq = 31, binary, sse::PUNPCKLQDQ;
    Punpckhbw = 32, binary, sse::PUNPCKHBW;
    Punpckhwd = 33, binary, sse::PUNPCKHWD;
    Punpckhdq = 34, binary, sse::PUNPCKHDQ;
    Punpckhqdq = 35, binary, sse::PUNPCKHQDQ;
    Paddsb = 39, binary, sse::PADDSB;
    Paddsw = 40, binary, sse::PADDSW;
    Paddusb = 41, binary, sse::PADDUSB;
    Paddusw = 42, binary, sse::PADDUSW;
    Psubsb = 43, binary, sse::PSUBSB;
    Psubsw = 44, binary, sse::PSUBSW;
    Psubusb = 45, binary, sse::PSUBUSB;
    Psubusw = 46, binary, sse::PSUBUSW;
    Pshufb = 47, binary, sse::PSHUFB;
    Pmulld = 51, binary, sse::PMULLD;
    Pmuldq = 52, binary, sse::PMULDQ;
    Pcmpeqq = 53, binary, sse::PCMPEQQ;
    Pminsb = 54, binary, sse::PMINSB;
    Pminuw = 55, binary, sse::PMINUW;
    Pminsd = 56, binary, sse::PMINSD;
    Pminud = 57, binary, sse::PMINUD;
    Pmaxsb = 58, binary, sse::PMAXSB;
    Pmaxuw = 59, binary, sse::PMAXUW;
    Pmaxsd = 60, binary, sse::PMAXSD;
    Pmaxud = 61, binary, sse::PMAXUD;
    Pcmpgtq = 63, binary, sse::PCMPGTQ;
    Psllw = 64, shift, sse::PSLLW;
    Pslld = 65, shift, sse::PSLLD;
    Psllq = 66, shift, sse::PSLLQ;
    Psrlw = 67, shift, sse::PSRLW;
    Psrld = 68, shift, sse::PSRLD;
    Psrlq = 69, shift, sse::PSRLQ;
    Psraw = 70, shift, sse::PSRAW;
    Psrad = 71, shift, sse::PSRAD;
    Pslldq = 72, shift, sse::PSLLDQ;
    Psrldq = 73, shift, sse::PSRLDQ;
    Pshufd = 74, shuffle, sse::PSHUFD;
    Pabsb = 77, unary, sse::PABSB;
    Pabsw = 78, unary, sse::PABSW;
    Pabsd = 79, unary, sse::PABSD;
    Pmovsxbw = 80, unary, sse::PMOVSXBW;
    Pmovsxwd = 81, unary, sse::PMOVSXWD;
    Pmovsxdq = 82, unary, sse::PMOVSXDQ;
    Pmovzxbw = 83, unary, sse::PMOVZXBW;
    Pmovzxwd = 84, unary, sse::PMOVZXWD;
    Insertps = 91, binary_immediate, sse::INSERTPS;
    Movss = 92, binary, sse::MOVSS;
    Shufpd = 90, binary_immediate, sse::SHUFPD;
    Pmovzxdq = 85, unary, sse::PMOVZXDQ;
    Addss = 128, binary, sse::ADDSS;
    Addsd = 129, binary, sse::ADDSD;
    Addps = 130, binary, sse::ADDPS;
    Addpd = 131, binary, sse::ADDPD;
    Subss = 132, binary, sse::SUBSS;
    Subsd = 133, binary, sse::SUBSD;
    Subps = 134, binary, sse::SUBPS;
    Subpd = 135, binary, sse::SUBPD;
    Mulss = 136, binary, sse::MULSS;
    Mulsd = 137, binary, sse::MULSD;
    Mulps = 138, binary, sse::MULPS;
    Mulpd = 139, binary, sse::MULPD;
    Divss = 140, binary, sse::DIVSS;
    Divsd = 141, binary, sse::DIVSD;
    Divps = 142, binary, sse::DIVPS;
    Divpd = 143, binary, sse::DIVPD;
    Minss = 144, binary, sse::MINSS;
    Minsd = 145, binary, sse::MINSD;
    Minps = 146, binary, sse::MINPS;
    Minpd = 147, binary, sse::MINPD;
    Maxss = 148, binary, sse::MAXSS;
    Maxsd = 149, binary, sse::MAXSD;
    Maxps = 150, binary, sse::MAXPS;
    Maxpd = 151, binary, sse::MAXPD;
    Sqrtss = 152, binary, sse::SQRTSS;
    Sqrtsd = 153, binary, sse::SQRTSD;
    Sqrtps = 154, unary, sse::SQRTPS;
    Sqrtpd = 155, unary, sse::SQRTPD;
    Cmpss = 156, binary_immediate, sse::CMPSS;
    Cmpsd = 157, binary_immediate, sse::CMPSD;
    Cmpps = 158, binary_immediate, sse::CMPPS;
    Cmppd = 159, binary_immediate, sse::CMPPD;
    Roundss = 160, binary_immediate, sse::ROUNDSS;
    Roundsd = 161, binary_immediate, sse::ROUNDSD;
    Roundps = 162, shuffle, sse::ROUNDPS;
    Roundpd = 163, shuffle, sse::ROUNDPD;
    Cvtss2sd = 164, binary, sse::CVTSS2SD;
    Cvtsd2ss = 165, binary, sse::CVTSD2SS;
    Cvtps2pd = 166, unary, sse::CVTPS2PD;
    Cvtpd2ps = 167, unary, sse::CVTPD2PS;
    Vcvtps2ph = 168, vex_shuffle, sse::VCVTPS2PH;
    Vcvtph2ps = 169, vex_unary, sse::VCVTPH2PS;
    Movlhps = 170, binary, sse::MOVLHPS;
    Movhlps = 171, binary, sse::MOVHLPS;
    Rcpss = 172, binary, sse::RCPSS;
    Rcpps = 173, unary, sse::RCPPS;
    Haddps = 174, binary, sse::HADDPS;
    Haddpd = 175, binary, sse::HADDPD;
    Cvtdq2ps = 178, unary, sse::CVTDQ2PS;
    Cvtps2dq = 179, unary, sse::CVTPS2DQ;
    Rsqrtps = 180, unary, sse::RSQRTPS;

}

impl Packed {
    /// Lanes copied from source zero by scalar FP encodings (SSE and VEX).
    /// The arithmetic result lane is never inferred from its operands.
    pub fn preserved_zero_lanes(self, source0: u8) -> u8 {
        match self {
            Self::Addss
            | Self::Subss
            | Self::Mulss
            | Self::Divss
            | Self::Minss
            | Self::Maxss
            | Self::Sqrtss
            | Self::Cmpss
            | Self::Roundss
            | Self::Rcpss
            | Self::Cvtsd2ss => source0 & 14,
            Self::Addsd
            | Self::Subsd
            | Self::Mulsd
            | Self::Divsd
            | Self::Minsd
            | Self::Maxsd
            | Self::Sqrtsd
            | Self::Cmpsd
            | Self::Roundsd
            | Self::Cvtss2sd => source0 & 12,
            _ => 0,
        }
    }
}
