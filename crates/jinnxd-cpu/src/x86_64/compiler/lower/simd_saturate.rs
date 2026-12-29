use super::super::{
    ir::{Binary, Node, Operation as IrOp},
    packed::Packed as P,
};
use super::Builder;
use crate::{
    a64::{A64State, Width},
    guest::vector_integer::{Comparison, Saturating, VectorInteger},
};
use regalloc2::{Operand, PRegSet, VReg};
use std::mem::offset_of;

impl Builder {
    pub(super) fn vector_qc(&mut self, mask: VReg, bytes: u8) {
        let mask = self.vector_clear(mask, bytes);
        let qc = self.ir.value();
        self.ir.nodes.push(Node {
            operation: IrOp::VectorAny {
                vex: self.simd_features.avx,
            },
            operands: vec![Operand::reg_use(mask), Operand::reg_def(qc)],
            clobbers: PRegSet::empty(),
        });
        let offset = crate::x86_64::compiler::layout::registers(offset_of!(A64State, fpsr));
        let old = self.snapshots(&[offset])[0];
        let fpsr = self.ir.binary(Binary::Or, Width::W32, false, old, qc);
        self.write_home(offset, fpsr);
    }
    pub(super) fn vector_saturating(
        &mut self,
        value: VectorInteger,
        n: VReg,
        m: VReg,
        kind: Saturating,
    ) -> VReg {
        let bytes = value.element_bytes;
        let (result, overflow) = match kind {
            Saturating::Add | Saturating::Subtract => {
                let subtract = matches!(kind, Saturating::Subtract);
                let raw = self.vector_add(n, m, bytes, subtract);
                if bytes <= 2 {
                    let op = match (bytes, value.signed, subtract) {
                        (1, false, false) => P::Paddusb,
                        (1, true, false) => P::Paddsb,
                        (2, false, false) => P::Paddusw,
                        (2, true, false) => P::Paddsw,
                        (1, false, true) => P::Psubusb,
                        (1, true, true) => P::Psubsb,
                        (2, false, true) => P::Psubusw,
                        (2, true, true) => P::Psubsw,
                        _ => unreachable!(),
                    };
                    let result = self.packed(op, n, m);
                    let same = self.vector_compare(raw, result, bytes, false, Comparison::Equal);
                    (result, self.vector_not(same))
                } else if value.signed {
                    let zero = self.vector_zero();
                    let maximum = self.splat(u64::MAX >> (65 - bytes * 8), bytes);
                    let a = self.vector_xor(n, raw);
                    let b = self.vector_xor(n, m);
                    let overflow = if subtract {
                        self.packed(P::Pand, a, b)
                    } else {
                        self.packed(P::Pandn, b, a)
                    };
                    let overflow =
                        self.vector_compare(overflow, zero, bytes, true, Comparison::Less);
                    let sign = self.vector_compare(n, zero, bytes, true, Comparison::Less);
                    let limit = self.vector_xor(maximum, sign);
                    (self.vector_select(overflow, limit, raw), overflow)
                } else {
                    let overflow = if subtract {
                        self.vector_compare(n, m, bytes, false, Comparison::Less)
                    } else {
                        self.vector_compare(raw, n, bytes, false, Comparison::Less)
                    };
                    let limit = if subtract {
                        self.vector_zero()
                    } else {
                        self.splat(u64::MAX >> (64 - bytes * 8), bytes)
                    };
                    (self.vector_select(overflow, limit, raw), overflow)
                }
            }
            Saturating::Absolute | Saturating::Negate => {
                let zero = self.vector_zero();
                let maximum = self.splat(u64::MAX >> (65 - bytes * 8), bytes);
                let minimum = self.splat(1 << (bytes * 8 - 1), bytes);
                let overflow = self.vector_compare(n, minimum, bytes, false, Comparison::Equal);
                let neg = self.vector_add(zero, n, bytes, true);
                let raw = if matches!(kind, Saturating::Absolute) {
                    let sign = self.vector_compare(n, zero, bytes, true, Comparison::Less);
                    self.vector_select(sign, neg, n)
                } else {
                    neg
                };
                (self.vector_select(overflow, maximum, raw), overflow)
            }
            Saturating::MixedAccumulate => {
                let d = self.vector_view(value.destination);
                let raw = self.vector_add(d, n, bytes, false);
                if value.signed {
                    let maximum = self.splat(u64::MAX >> (65 - bytes * 8), bytes);
                    let room = self.vector_add(maximum, d, bytes, true);
                    let overflow = self.vector_compare(n, room, bytes, false, Comparison::Greater);
                    (self.vector_select(overflow, maximum, raw), overflow)
                } else {
                    let zero = self.vector_zero();
                    let maximum = self.splat(u64::MAX >> (64 - bytes * 8), bytes);
                    let negative = self.vector_compare(n, zero, bytes, true, Comparison::Less);
                    let carry = self.vector_compare(raw, d, bytes, false, Comparison::Less);
                    let overflow = self.vector_xor(negative, carry);
                    let limit = self.packed(P::Pandn, negative, maximum);
                    (self.vector_select(overflow, limit, raw), overflow)
                }
            }
            Saturating::DoublingMultiplyHigh { round } => {
                let maximum = self.splat(u64::MAX >> (65 - bytes * 8), bytes);
                let minimum = self.splat(1 << (bytes * 8 - 1), bytes);
                let a = self.vector_compare(n, minimum, bytes, false, Comparison::Equal);
                let b = self.vector_compare(m, minimum, bytes, false, Comparison::Equal);
                let overflow = self.packed(P::Pand, a, b);
                let raw = if bytes == 2 {
                    let high = self.packed(P::Pmulhw, n, m);
                    let high = self.vector_left(high, 2, 1);
                    let low = self.packed(P::Pmullw, n, m);
                    let low = self.vector_right(low, 2, false, if round { 14 } else { 15 });
                    let low = if round {
                        let one = self.splat(1, 2);
                        let low = self.vector_add(low, one, 2, false);
                        self.vector_right(low, 2, false, 1)
                    } else {
                        low
                    };
                    self.vector_add(high, low, 2, false)
                } else {
                    let even = self.packed(P::Pmuldq, n, m);
                    let nh = self.packed_unary(P::Psrlq, n, 32);
                    let mh = self.packed_unary(P::Psrlq, m, 32);
                    let odd = self.packed(P::Pmuldq, nh, mh);
                    let (even, odd) = if round {
                        let bias = self.splat(1 << 30, 8);
                        (
                            self.vector_add(even, bias, 8, false),
                            self.vector_add(odd, bias, 8, false),
                        )
                    } else {
                        (even, odd)
                    };
                    let even = self.vector_right(even, 8, false, 31);
                    let odd = self.vector_right(odd, 8, false, 31);
                    let odd = self.vector_left(odd, 8, 32);
                    let mask = self.splat(u64::from(u32::MAX), 8);
                    let even = self.packed(P::Pand, even, mask);
                    self.packed(P::Por, even, odd)
                };
                (self.vector_select(overflow, maximum, raw), overflow)
            }
        };
        self.vector_qc(overflow, value.destination.bytes);
        result
    }
}
