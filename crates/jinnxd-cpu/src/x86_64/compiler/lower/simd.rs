//! Integer SIMD lowering into allocated packed values.
use super::super::{ir::Operation as IrOp, packed::Packed as P};
use super::Builder;
use crate::{
    a64::Width,
    guest::{
        DecodedInstruction, Semantics,
        vector_integer::{
            Binary, Comparison, Logical, Narrowing, Operation, Shift, Traversal, Unary,
            VectorInteger,
        },
    },
};
use regalloc2::VReg;

impl Builder {
    pub(super) fn packed(&mut self, kind: P, n: VReg, m: VReg) -> VReg {
        if let Some(result) = self.packed_fallback(kind, n, m) {
            return result;
        }
        self.ir.vector_binary(
            IrOp::Packed {
                kind,
                vex: self.simd_features.avx,
                immediate: 0,
            },
            n,
            m,
        )
    }
    pub(super) fn vector_xor(&mut self, n: VReg, m: VReg) -> VReg {
        self.ir.vector_binary(
            IrOp::VectorXor {
                vex: self.simd_features.avx,
            },
            n,
            m,
        )
    }
    pub(super) fn packed_unary(&mut self, kind: P, n: VReg, immediate: u8) -> VReg {
        self.ir.vector_unary(
            IrOp::Packed {
                kind,
                vex: self.simd_features.avx,
                immediate,
            },
            Some(n),
        )
    }
    pub(super) fn vector_zero(&mut self) -> VReg {
        self.ir.vector_unary(
            IrOp::VectorZero {
                vex: self.simd_features.avx,
            },
            None,
        )
    }
    pub(super) fn vector_constant(&mut self, lo: u64, hi: u64) -> VReg {
        if hi == 0 {
            let lo = self.constant(lo);
            return self.ir.vector_from_integer(lo, Width::X64);
        }
        if lo == hi {
            return self.splat(lo, 8);
        }
        let lo = self.constant(lo);
        let hi = self.constant(hi);
        let lo = self.ir.vector_from_integer(lo, Width::X64);
        let hi = self.ir.vector_from_integer(hi, Width::X64);
        self.packed(P::Punpcklqdq, lo, hi)
    }
    pub(super) fn splat(&mut self, value: u64, bytes: u8) -> VReg {
        let mut pattern = value & (u64::MAX >> (64 - bytes * 8));
        let mut shift = bytes * 8;
        while shift < 64 {
            pattern |= pattern << shift;
            shift *= 2;
        }
        let value = self.constant(pattern);
        let value = self.ir.vector_from_integer(value, Width::X64);
        self.packed(P::Punpcklqdq, value, value)
    }
    pub(super) fn packed_immediate(&mut self, kind: P, n: VReg, m: VReg, immediate: u8) -> VReg {
        self.ir.vector_binary(
            IrOp::Packed {
                kind,
                vex: self.simd_features.avx,
                immediate,
            },
            n,
            m,
        )
    }
    pub(super) fn vector_not(&mut self, value: VReg) -> VReg {
        if self.simd_features.ternary {
            return self.packed_immediate(P::TernaryLogic, value, value, 0x55);
        }
        let one = self.splat(u64::MAX, 8);
        self.packed(P::Pandn, value, one)
    }
    pub(super) fn vector_or_not(&mut self, n: VReg, m: VReg) -> VReg {
        if self.simd_features.ternary {
            self.packed_immediate(P::TernaryLogic, n, m, 0xdd)
        } else {
            let m = self.vector_not(m);
            self.packed(P::Por, n, m)
        }
    }
    pub(super) fn vector_clear(&mut self, value: VReg, bytes: u8) -> VReg {
        if bytes == 16 {
            return value;
        }
        if bytes == 8 {
            return self.packed_unary(P::Movq, value, 0);
        }
        if bytes == 4 {
            if self.simd_features.sse41 {
                return self.packed_unary(P::Clear32, value, 0);
            }
            let low = self.packed_unary(P::Movq, value, 0);
            return self.packed_unary(P::Pshufd, low, 0xfc);
        }
        let value = self.packed_unary(P::Pslldq, value, 16 - bytes);
        self.packed_unary(P::Psrldq, value, 16 - bytes)
    }
    pub(super) fn vector_add(&mut self, n: VReg, m: VReg, bytes: u8, subtract: bool) -> VReg {
        let op = match (bytes, subtract) {
            (1, false) => P::Paddb,
            (2, false) => P::Paddw,
            (4, false) => P::Paddd,
            (8, false) => P::Paddq,
            (1, true) => P::Psubb,
            (2, true) => P::Psubw,
            (4, true) => P::Psubd,
            (8, true) => P::Psubq,
            _ => unreachable!(),
        };
        self.packed(op, n, m)
    }
    pub(super) fn vector_compare(
        &mut self,
        n: VReg,
        m: VReg,
        bytes: u8,
        signed: bool,
        kind: Comparison,
    ) -> VReg {
        if matches!(kind, Comparison::Test) {
            let value = self.packed(P::Pand, n, m);
            let zero = self.vector_zero();
            let value = self.vector_compare(value, zero, bytes, false, Comparison::Equal);
            return self.vector_not(value);
        }
        let (mut n, mut m) = (n, m);
        if !signed && !matches!(kind, Comparison::Equal) {
            let bias = self.splat(1 << (bytes * 8 - 1), bytes);
            n = self.vector_xor(n, bias);
            m = self.vector_xor(m, bias);
        }
        let equal = matches!(kind, Comparison::Equal);
        if matches!(kind, Comparison::Less | Comparison::GreaterEqual) {
            std::mem::swap(&mut n, &mut m);
        }
        let op = match (bytes, equal) {
            (1, true) => P::Pcmpeqb,
            (2, true) => P::Pcmpeqw,
            (4, true) => P::Pcmpeqd,
            (8, true) => P::Pcmpeqq,
            (1, false) => P::Pcmpgtb,
            (2, false) => P::Pcmpgtw,
            (4, false) => P::Pcmpgtd,
            (8, false) => P::Pcmpgtq,
            _ => unreachable!(),
        };
        let result = self.packed(op, n, m);
        if matches!(kind, Comparison::GreaterEqual | Comparison::LessEqual) {
            self.vector_not(result)
        } else {
            result
        }
    }
    pub(super) fn vector_select(&mut self, mask: VReg, n: VReg, m: VReg) -> VReg {
        let delta = self.vector_xor(n, m);
        let delta = self.packed(P::Pand, delta, mask);
        self.vector_xor(delta, m)
    }
    pub(super) fn shuffle_bytes(&mut self, value: VReg, mask: [u8; 16]) -> VReg {
        if !self.simd_features.ssse3 {
            let mut result = self.vector_zero();
            let mut index = 0usize;
            while index < 16 {
                if mask[index] & 128 != 0 {
                    index += 1;
                    continue;
                }
                let size = [8, 4, 2, 1]
                    .into_iter()
                    .find(|size| {
                        index.is_multiple_of(*size)
                            && usize::from(mask[index]) % size == 0
                            && index + size <= 16
                            && (0..*size).all(|i| mask[index + i] == mask[index] + i as u8)
                    })
                    .unwrap();
                let lane = self.vector_get(value, size as u8, mask[index] / size as u8);
                let part = self.ir.vector_from_integer(lane, Width::X64);
                let part = if index == 0 {
                    part
                } else {
                    self.packed_unary(P::Pslldq, part, index as u8)
                };
                result = self.packed(P::Por, result, part);
                index += size;
            }
            return result;
        }
        let mask = self.vector_constant(
            u64::from_le_bytes(mask[..8].try_into().unwrap()),
            u64::from_le_bytes(mask[8..].try_into().unwrap()),
        );
        self.packed(P::Pshufb, value, mask)
    }
    pub(super) fn broadcast_lane(&mut self, value: VReg, bytes: u8, lane: u8) -> VReg {
        if bytes == 4 {
            return self.packed_unary(P::Pshufd, value, lane * 0x55);
        }
        if bytes == 8 {
            return self.packed_unary(P::Pshufd, value, if lane == 0 { 0x44 } else { 0xee });
        }
        self.shuffle_bytes(
            value,
            std::array::from_fn(|i| lane * bytes + i as u8 % bytes),
        )
    }
    pub(super) fn vector_pair(&mut self, n: VReg, m: VReg, bytes: u8, view: u8) -> (VReg, VReg) {
        if bytes == 8 {
            return (
                self.packed(P::Punpcklqdq, n, m),
                self.packed(P::Punpckhqdq, n, m),
            );
        }
        if view == 8 {
            let pair = self.packed(P::Punpcklqdq, n, m);
            let even = std::array::from_fn(|i| {
                if i < 8 {
                    (i as u8 / bytes) * bytes * 2 + i as u8 % bytes
                } else {
                    0x80
                }
            });
            let odd = std::array::from_fn(|i| {
                if i < 8 {
                    (i as u8 / bytes) * bytes * 2 + i as u8 % bytes + bytes
                } else {
                    0x80
                }
            });
            (
                self.shuffle_bytes(pair, even),
                self.shuffle_bytes(pair, odd),
            )
        } else {
            let mask = std::array::from_fn(|i| {
                ((i as u8 % 8) / bytes) * bytes * 2
                    + i as u8 % bytes
                    + if i >= 8 { bytes } else { 0 }
            });
            let n = self.shuffle_bytes(n, mask);
            let m = self.shuffle_bytes(m, mask);
            (
                self.packed(P::Punpcklqdq, n, m),
                self.packed(P::Punpckhqdq, n, m),
            )
        }
    }
    pub(super) fn vector_minmax(
        &mut self,
        n: VReg,
        m: VReg,
        bytes: u8,
        signed: bool,
        minimum: bool,
    ) -> VReg {
        let kind = match (bytes, signed, minimum) {
            (1, false, true) => P::Pminub,
            (1, false, false) => P::Pmaxub,
            (1, true, true) => P::Pminsb,
            (1, true, false) => P::Pmaxsb,
            (2, false, true) => P::Pminuw,
            (2, false, false) => P::Pmaxuw,
            (2, true, true) => P::Pminsw,
            (2, true, false) => P::Pmaxsw,
            (4, false, true) => P::Pminud,
            (4, false, false) => P::Pmaxud,
            (4, true, true) => P::Pminsd,
            (4, true, false) => P::Pmaxsd,
            _ => {
                let mask = self.vector_compare(n, m, bytes, signed, Comparison::Greater);
                return if minimum {
                    self.vector_select(mask, m, n)
                } else {
                    self.vector_select(mask, n, m)
                };
            }
        };
        if !self.simd_features.sse41
            && !matches!(kind, P::Pminub | P::Pmaxub | P::Pminsw | P::Pmaxsw)
        {
            let cmp = self.vector_compare(n, m, bytes, signed, Comparison::Greater);
            return if minimum {
                self.vector_select(cmp, m, n)
            } else {
                self.vector_select(cmp, n, m)
            };
        }
        self.packed(kind, n, m)
    }
    pub(super) fn vector_multiply(&mut self, n: VReg, m: VReg, bytes: u8) -> VReg {
        if bytes == 2 {
            return self.packed(P::Pmullw, n, m);
        }
        if bytes == 4 {
            return self.packed(P::Pmulld, n, m);
        }
        assert_eq!(bytes, 1);
        let nh = self.packed_unary(P::Psrlw, n, 8);
        let mh = self.packed_unary(P::Psrlw, m, 8);
        let high = self.packed(P::Pmullw, nh, mh);
        let high = self.packed_unary(P::Psllw, high, 8);
        let low = self.packed(P::Pmullw, n, m);
        let mask = self.splat(0xff, 2);
        if self.simd_features.sse41 {
            use regalloc2::{Operand, PReg, PRegSet, RegClass};
            let result = self.ir.vector_value();
            let vex = self.simd_features.avx;
            self.ir.nodes.push(super::super::ir::Node {
                operation: IrOp::VectorBlend { vex },
                operands: vec![
                    Operand::reg_use(high),
                    Operand::reg_use(low),
                    if vex {
                        Operand::reg_use(mask)
                    } else {
                        Operand::reg_fixed_use(mask, PReg::new(0, RegClass::Float))
                    },
                    if vex {
                        Operand::reg_def(result)
                    } else {
                        Operand::reg_reuse_def(result, 0)
                    },
                ],
                clobbers: PRegSet::empty(),
            });
            return result;
        }
        let low = self.packed(P::Pand, low, mask);
        self.packed(P::Por, low, high)
    }
    pub(super) fn vector_right(&mut self, n: VReg, bytes: u8, signed: bool, count: u8) -> VReg {
        if bytes == 1 && self.simd_features.gfni {
            let matrix = if count >= 8 {
                if signed { 0x8080808080808080 } else { 0 }
            } else {
                (0x0102040810204080u64 << (count * 8))
                    | if signed && count != 0 {
                        0x8080808080808080u64 >> (64 - count * 8)
                    } else {
                        0
                    }
            };
            let matrix = self.splat(matrix, 8);
            return self.packed(P::Gfni, n, matrix);
        }
        if bytes == 1 {
            let shifted = self.packed_unary(P::Psrlw, n, count);
            let mask = self.splat(0xffu64 >> count.min(8), 1);
            let shifted = self.packed(P::Pand, shifted, mask);
            if !signed {
                return shifted;
            }
            let zero = self.vector_zero();
            let sign = self.vector_compare(n, zero, 1, true, Comparison::Less);
            let fill = self.splat((0xffu64 << (8 - count.min(8))) & 255, 1);
            let sign = self.packed(P::Pand, sign, fill);
            return self.packed(P::Por, shifted, sign);
        }
        if bytes == 8 && signed {
            let logical = self.packed_unary(P::Psrlq, n, count);
            let zero = self.vector_zero();
            let sign = self.vector_compare(n, zero, 8, true, Comparison::Less);
            let sign = self.packed_unary(P::Psllq, sign, 64 - count.min(64));
            return self.packed(P::Por, logical, sign);
        }
        self.packed_unary(
            match (bytes, signed) {
                (2, false) => P::Psrlw,
                (2, true) => P::Psraw,
                (4, false) => P::Psrld,
                (4, true) => P::Psrad,
                (8, false) => P::Psrlq,
                _ => unreachable!(),
            },
            n,
            count,
        )
    }
    pub(super) fn vector_half(
        &mut self,
        n: VReg,
        m: VReg,
        bytes: u8,
        signed: bool,
        subtract: bool,
        round: bool,
    ) -> VReg {
        if bytes < 4 && (round || subtract) {
            let (n, m) = if signed {
                let bias = self.splat(1 << (bytes * 8 - 1), bytes);
                (self.vector_xor(n, bias), self.vector_xor(m, bias))
            } else {
                (n, m)
            };
            let avg = self.packed(if bytes == 1 { P::Pavgb } else { P::Pavgw }, n, m);
            if subtract {
                return self.vector_add(n, avg, bytes, true);
            }
            if signed {
                let bias = self.splat(1 << (bytes * 8 - 1), bytes);
                return self.vector_xor(avg, bias);
            }
            return avg;
        }
        let delta = self.vector_xor(n, m);
        let shifted = self.vector_right(delta, bytes, signed, 1);
        if subtract {
            let inverted = self.vector_not(n);
            let mask = self.packed(P::Pand, inverted, m);
            self.vector_add(shifted, mask, bytes, true)
        } else {
            let common = self.packed(if round { P::Por } else { P::Pand }, n, m);
            self.vector_add(common, shifted, bytes, round)
        }
    }
    pub(super) fn vector_count(&mut self, n: VReg, leading: bool) -> VReg {
        if !self.simd_features.ssse3 {
            let mut n = n;
            if leading {
                for count in [1, 2, 4] {
                    let shifted = self.vector_right(n, 1, false, count);
                    n = self.packed(P::Por, n, shifted);
                }
                n = self.vector_not(n);
            }
            let mask = self.splat(0x55, 1);
            let shifted = self.packed_unary(P::Psrlw, n, 1);
            let shifted = self.packed(P::Pand, shifted, mask);
            let n = self.packed(P::Psubb, n, shifted);
            let mask = self.splat(0x33, 1);
            let shifted = self.packed_unary(P::Psrlw, n, 2);
            let shifted = self.packed(P::Pand, shifted, mask);
            let n = self.packed(P::Pand, n, mask);
            let n = self.packed(P::Paddb, n, shifted);
            let shifted = self.packed_unary(P::Psrlw, n, 4);
            let n = self.packed(P::Paddb, n, shifted);
            let mask = self.splat(15, 1);
            return self.packed(P::Pand, n, mask);
        }
        let table = if leading {
            self.vector_constant(0x0101010102020304, 0)
        } else {
            self.vector_constant(0x0302020102010100, 0x0403030203020201)
        };
        let mask = self.splat(15, 1);
        let low = if leading {
            n
        } else {
            self.packed(P::Pand, n, mask)
        };
        let high = self.packed_unary(P::Psrlw, n, 4);
        let high = self.packed(P::Pand, high, mask);
        let mut low = self.packed(P::Pshufb, table, low);
        let high = self.packed(P::Pshufb, table, high);
        if leading {
            let four = self.splat(4, 1);
            let keep = self.packed(P::Pcmpeqb, high, four);
            low = self.packed(P::Pand, low, keep);
        }
        self.packed(P::Paddb, low, high)
    }
    pub(super) fn vector_clz(&mut self, n: VReg, bytes: u8) -> VReg {
        if bytes == 4 {
            // Dword propagation and population count also work on SSE2.
            let mut result = n;
            for count in [1, 2, 4, 8, 16] {
                let high = self.packed_unary(P::Psrld, result, count);
                result = self.packed(P::Por, result, high);
            }
            let ones = self.packed(P::Pcmpeqd, n, n);
            result = self.packed(P::Pandn, result, ones);
            let mask = self.splat(0x55555555, 4);
            let high = self.packed_unary(P::Psrld, result, 1);
            let high = self.packed(P::Pand, high, mask);
            result = self.packed(P::Psubd, result, high);
            let mask = self.splat(0x33333333, 4);
            let high = self.packed_unary(P::Psrld, result, 2);
            let high = self.packed(P::Pand, high, mask);
            let low = self.packed(P::Pand, result, mask);
            result = self.packed(P::Paddd, high, low);
            let high = self.packed_unary(P::Psrld, result, 4);
            result = self.packed(P::Paddd, result, high);
            let mask = self.splat(0x0f0f0f0f, 4);
            result = self.packed(P::Pand, result, mask);
            for count in [8, 16] {
                let high = self.packed_unary(P::Psrld, result, count);
                result = self.packed(P::Paddd, result, high);
            }
            let mask = self.splat(0x3f, 4);
            return self.packed(P::Pand, result, mask);
        }
        let mut result = self.vector_count(n, true);
        let mut width = 1;
        while width < bytes {
            let mask = self.splat(u64::MAX >> (64 - width * 8), width * 2);
            let low = self.packed(P::Pand, result, mask);
            let high = if self.simd_features.ssse3 {
                let indices = std::array::from_fn(|index| {
                    let lane = index as u8 % (width * 2);
                    if lane < width {
                        index as u8 + width
                    } else {
                        0x80
                    }
                });
                self.shuffle_bytes(result, indices)
            } else {
                let high = self.packed_unary(P::Psrldq, result, width);
                self.packed(P::Pand, high, mask)
            };
            let max = self.splat(u64::from(width * 8), width * 2);
            let keep = self.vector_compare(high, max, width * 2, false, Comparison::Equal);
            let low = self.packed(P::Pand, low, keep);
            result = self.vector_add(low, high, width * 2, false);
            width *= 2;
        }
        result
    }
    pub(super) fn vector_reverse_bits(&mut self, n: VReg) -> VReg {
        if self.simd_features.gfni {
            let matrix = self.splat(0x8040201008040201, 8);
            return self.packed(P::Gfni, n, matrix);
        }
        if !self.simd_features.ssse3 {
            let mut n = n;
            for (shift, mask) in [(1, 0x55), (2, 0x33), (4, 0x0f)] {
                let mask = self.splat(mask, 1);
                let low = self.packed(P::Pand, n, mask);
                let low = self.packed_unary(P::Psllw, low, shift);
                let high = self.packed_unary(P::Psrlw, n, shift);
                let high = self.packed(P::Pand, high, mask);
                n = self.packed(P::Por, low, high);
            }
            return n;
        }
        let lo = self.vector_constant(0xe060a020c0408000, 0xf070b030d0509010);
        let hi = self.vector_constant(0x0e060a020c040800, 0x0f070b030d050901);
        let mask = self.splat(15, 1);
        let l = self.packed(P::Pand, n, mask);
        let h = self.packed_unary(P::Psrlw, n, 4);
        let h = self.packed(P::Pand, h, mask);
        let l = self.packed(P::Pshufb, lo, l);
        let h = self.packed(P::Pshufb, hi, h);
        self.packed(P::Por, l, h)
    }
    pub(super) fn simd_integer(&mut self, decoded: DecodedInstruction) -> bool {
        let Semantics::VectorInteger(value) = decoded.semantics() else {
            return false;
        };
        let bytes = value.element_bytes;

        if matches!(
            value.operation,
            Operation::Widen(_)
                | Operation::Narrow(Narrowing::Plain)
                | Operation::HighNarrow { .. }
                | Operation::Shift(Shift::Widen { .. })
        ) {
            return self.simd_widen(value);
        }
        if matches!(value.operation, Operation::Shift(_) | Operation::Narrow(_)) {
            return self.simd_shift(value);
        }
        if !matches!(
            value.operation,
            Operation::Binary(_)
                | Operation::Logical(_)
                | Operation::Compare(_)
                | Operation::Unary(_)
                | Operation::MinMax { .. }
                | Operation::Saturating(_)
                | Operation::MultiplyAccumulate { .. }
                | Operation::DotProduct
                | Operation::AbsoluteDifference { .. }
                | Operation::Half { .. }
        ) {
            return false;
        }
        if self.simd_a32_multiply64(value) || self.simd_a32_parallel(value) {
            return true;
        }
        let mut n = self.vector_view(value.n);
        let mut m = if matches!(
            value.operation,
            Operation::Unary(_) | Operation::Logical(Logical::Not)
        ) {
            n
        } else if value.zero {
            self.vector_zero()
        } else {
            self.vector_view(value.m)
        };
        if let Some(lane) = value.m_element {
            m = self.broadcast_lane(m, bytes, lane);
        }
        if matches!(value.traversal, Traversal::Pair) {
            (n, m) = self.vector_pair(n, m, bytes, value.n.bytes);
        }
        if matches!(value.traversal, Traversal::Across) {
            let mut span = value.n.bytes / 2;
            while span >= bytes {
                let high = self.packed_unary(P::Psrldq, n, span);
                n = self.vector_ordinary(value, n, high);
                span /= 2;
            }
            self.write_integer_view(value, n);
            return true;
        }
        let result = self.vector_ordinary(value, n, m);
        self.write_integer_view(value, result);
        true
    }
    pub(super) fn vector_ordinary(&mut self, value: VectorInteger, n: VReg, m: VReg) -> VReg {
        let bytes = value.element_bytes;
        match value.operation {
            Operation::Saturating(kind) => self.vector_saturating(value, n, m, kind),
            Operation::Binary(Binary::Multiply) => self.vector_multiply(n, m, bytes),
            Operation::Binary(kind) => {
                self.vector_add(n, m, bytes, matches!(kind, Binary::Subtract))
            }
            Operation::MultiplyAccumulate { subtract } => {
                let product = self.vector_multiply(n, m, bytes);
                let d = self.vector_view(value.destination);
                self.vector_add(d, product, bytes, subtract)
            }
            Operation::DotProduct => self.vector_dot_product(value, n, m),
            Operation::Unary(Unary::PopulationCount) => self.vector_count(n, false),
            Operation::Unary(Unary::LeadingZero) => self.vector_clz(n, bytes),
            Operation::Unary(Unary::LeadingSign) => {
                let zero = self.vector_zero();
                let sign = self.vector_compare(n, zero, bytes, true, Comparison::Less);
                let n = self.vector_xor(n, sign);
                let count = self.vector_clz(n, bytes);
                let one = self.splat(1, bytes);
                self.vector_add(count, one, bytes, true)
            }
            Operation::Unary(Unary::ReverseBits) => self.vector_reverse_bits(n),
            Operation::Unary(Unary::Absolute) => {
                if bytes < 8 && self.simd_features.ssse3 {
                    self.packed_unary(
                        match bytes {
                            1 => P::Pabsb,
                            2 => P::Pabsw,
                            _ => P::Pabsd,
                        },
                        n,
                        0,
                    )
                } else {
                    let zero = self.vector_zero();
                    let neg = self.vector_add(zero, n, bytes, true);
                    let sign = self.vector_compare(n, zero, bytes, true, Comparison::Less);
                    self.vector_select(sign, neg, n)
                }
            }
            Operation::AbsoluteDifference { accumulate } => {
                let max = self.vector_minmax(n, m, bytes, value.signed, false);
                let min = self.vector_minmax(n, m, bytes, value.signed, true);
                let result = self.vector_add(max, min, bytes, true);
                if accumulate {
                    let d = self.vector_view(value.destination);
                    self.vector_add(d, result, bytes, false)
                } else {
                    result
                }
            }
            Operation::Half { subtract, round } => {
                self.vector_half(n, m, bytes, value.signed, subtract, round)
            }
            Operation::Unary(Unary::Negate) => {
                let zero = self.vector_zero();
                self.vector_add(zero, n, bytes, true)
            }
            Operation::Compare(kind) => self.vector_compare(n, m, bytes, value.signed, kind),
            Operation::MinMax { minimum } => self.vector_minmax(n, m, bytes, value.signed, minimum),
            Operation::Logical(kind) => match kind {
                Logical::And => self.packed(P::Pand, n, m),
                Logical::AndNot => self.packed(P::Pandn, m, n),
                Logical::Or => self.packed(P::Por, n, m),
                Logical::Xor => self.vector_xor(n, m),
                Logical::Not => self.vector_not(n),
                Logical::OrNot => self.vector_or_not(n, m),
                Logical::Select | Logical::Insert | Logical::InsertNot => {
                    let d = self.vector_view(value.destination);
                    match kind {
                        Logical::Select => self.vector_select(d, n, m),
                        Logical::Insert => self.vector_select(m, n, d),
                        _ => self.vector_select(m, d, n),
                    }
                }
            },
            _ => unreachable!(),
        }
    }

    fn vector_dot_product(&mut self, value: VectorInteger, n: VReg, m: VReg) -> VReg {
        let mut result = self.vector_view(value.destination);
        for byte in 0..4 {
            let mut extend = |source| {
                let high = self.packed_unary(P::Pslld, source, 24 - byte * 8);
                self.packed_unary(if value.signed { P::Psrad } else { P::Psrld }, high, 24)
            };
            let n = extend(n);
            let m = extend(m);
            let product = self.vector_multiply(n, m, 4);
            result = self.vector_add(result, product, 4, false);
        }
        result
    }
}
