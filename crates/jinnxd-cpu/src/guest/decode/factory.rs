//! Decode-factory exclusions shared by semantic and compiler admission.
use super::Entry;

pub(super) fn undefined(entry: &Entry, word: u32) -> bool {
    let q = word & 64 != 0;
    let vd = ((word >> 18) & 16) | ((word >> 12) & 15);
    let vm = ((word >> 1) & 16) | (word & 15);
    let vn = ((word >> 3) & 16) | ((word >> 16) & 15);
    let size = (word >> 20) & 3;
    let odd = |registers: &[u32]| q && registers.iter().any(|register| register & 1 != 0);
    match entry.factory {
        "OpCodeAtomicRmw" if entry.name == "Casp" => word & 0x0001_0001 != 0,
        "OpCodeAluImm" if (word >> 24) & 3 == 2 => invalid_bitmask(word, true),
        "OpCodeBfm" => invalid_bitmask(word, false),
        "OpCodeAluRs" => (word >> 31 == 0) && ((word >> 10) & 63) >= 32,
        "OpCodeBImmCond" | "OpCodeCcmpImm" | "OpCodeCcmpReg" => word & 16 != 0,
        "OpCodeBReg" => word & 31 != 0 || ((word >> 16) & 31) != 31,
        "OpCodeMov" => word >> 31 == 0 && word & (1 << 22) != 0,
        "OpCodeSimdIns" => ((word >> 16) & 31) == 16,
        "OpCodeSimdMemImm" | "OpCodeSimdMemReg" => ((word >> 30) | ((word >> 21) & 4)) > 4,
        "OpCodeSimdMemLit" => word >> 30 == 3,
        "OpCodeSimdMemMs" => {
            let op = (word >> 12) & 15;
            !matches!(op, 0 | 2 | 4 | 6 | 7 | 8 | 10)
                || (word & (1 << 30) == 0 && ((word >> 10) & 3) == 3 && matches!(op, 0 | 4 | 8))
        }
        "OpCodeSimdMemSs" => {
            let size = (word >> 10) & 3;
            let s = (word >> 12) & 1;
            match (word >> 14) & 3 {
                1 => size & 1 != 0,
                2 => size & 2 != 0 || (size & 1 != 0 && s != 0),
                3 => word & (1 << 22) == 0 || s != 0,
                _ => false,
            }
        }
        "OpCodeSimdRegElem" => !matches!((word >> 22) & 3, 1 | 2),
        "OpCodeSimdRegElemF" => ((word >> 21) & 3) == 3,
        "OpCode32MsrReg" => word & 15 == 15 || word & 0xf0000 == 0,
        "OpCode32Simd" | "OpCode32SimdCmpZ" | "OpCode32SimdCvtFFixed" | "OpCode32SimdSqrte" => {
            odd(&[vd, vm])
        }
        "OpCode32SimdReg" | "OpCode32SimdBinary" => odd(&[vd, vm, vn]),
        "OpCode32SimdRegLong" => vd & 1 != 0,
        "OpCode32SimdRegWide" => (vd | vn) & 1 != 0,
        "OpCode32SimdRegElem" => {
            let elem_q = word
                & (1 << if entry.mode == super::ExecutionMode::Thumb {
                    28
                } else {
                    24
                })
                != 0;
            (elem_q && (vd | vn) & 1 != 0) || size == 0 || (size == 1 && word & 256 != 0)
        }
        "OpCode32SimdRegElemLong" => size == 0 || (size == 1 && word & 256 != 0),
        "OpCode32SimdDupElem" => word & 0x70000 == 0 || odd(&[vd]),
        "OpCode32SimdDupGP" => {
            let reg = ((word >> 3) & 16) | ((word >> 16) & 15);
            (((word >> 21) & 2) | ((word >> 5) & 1)) == 3 || (word & (1 << 21) != 0 && reg & 1 != 0)
        }
        "OpCode32SimdExt" => odd(&[vd, vm, vn]) || (!q && ((word >> 8) & 15) > 7),
        "OpCode32SimdImm" => odd(&[vd]),
        "OpCode32SimdMemMult" => {
            let p = word & (1 << 24) != 0;
            let u = word & (1 << 23) != 0;
            let w = word & (1 << 21) != 0;
            let double = word & 256 != 0;
            let start = if double {
                vd
            } else {
                ((word >> 22) & 1) | ((word >> 11) & 30)
            };
            let range = word & 255;
            (p == u && w)
                || range == 0
                || range > 32
                || start + if double { range / 2 } else { range } > 32
        }
        "OpCode32SimdMovGpElem" => {
            let opc = (((word >> 23) & 1) << 4) | (((word >> 21) & 3) << 2) | ((word >> 5) & 3);
            opc & 8 != 8 && opc & 9 != 1 && opc & 27 != 0
        }
        "OpCode32SimdRev" => odd(&[vd, vm]) || ((word >> 7) & 3) + ((word >> 18) & 3) >= 3,
        "OpCode32SimdShImm" => {
            let imm = ((word >> 1) & 64) | ((word >> 16) & 63);
            imm < 8 || odd(&[vd, vm])
        }
        "OpCode32SimdShImmLong" => ((word >> 16) & 63) < 8 || vd & 1 != 0,
        "OpCode32SimdTbl" => vn + ((word >> 8) & 3) + 1 > 32,
        _ => false,
    }
}

fn invalid_bitmask(word: u32, immediate: bool) -> bool {
    let imms = (word >> 10) & 63;
    let n = (word >> 22) & 1;
    let bits = (!imms & 63) | (n << 6);
    if bits < 2 || (word >> 31 == 0 && n != 0) {
        return true;
    }
    let levels = (1 << (31 - bits.leading_zeros())) - 1;
    immediate && imms & levels == levels
}
