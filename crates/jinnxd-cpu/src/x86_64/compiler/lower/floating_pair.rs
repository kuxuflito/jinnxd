//! Pairwise and across-lane reduction order on allocated vectors.
use super::{super::packed::Packed as P, Builder};
use crate::{
    guest::{
        SemanticOptions,
        floating::{Floating, LaneOperation, Operation, View},
    },
    x86_64::fp_environment::Arithmetic,
};
use regalloc2::VReg;
impl Builder {
    pub(super) fn floating_pair(&mut self, value: Floating, options: SemanticOptions) -> bool {
        let View::A64 { scalar, quad } = value.view else {
            return false;
        };
        let add = matches!(value.operation, Operation::Native(Arithmetic::Add));
        if !options.fast_fp || !(add || matches!(value.operation, Operation::MinMax(_))) {
            return false;
        }
        if add && scalar {
            if !options.sse3 {
                return false;
            }
            let n = self.read_vector(value.rn);
            let result = self.packed(if value.double() { P::Haddpd } else { P::Haddps }, n, n);
            let result = self.vector_clear(result, if value.double() { 8 } else { 4 });
            self.write_vector(value.rd, result);
            return true;
        }
        if !options.sse41 {
            return false;
        }
        let n = self.read_vector(value.rn);
        let result = if matches!(value.lanes, LaneOperation::Across) {
            let p0 = self.packed_immediate(P::Shufps, n, n, 0);
            let p1 = self.packed_immediate(P::Shufps, n, n, 0x55);
            let p2 = self.packed_immediate(P::Shufps, n, n, 0xaa);
            let p3 = self.packed_immediate(P::Shufps, n, n, 0xff);
            let lo = self.floating_reduce(value, p0, p1);
            let hi = self.floating_reduce(value, p2, p3);
            let result = self.floating_reduce(value, lo, hi);
            self.vector_clear(result, 4)
        } else {
            let (even, odd) = if scalar {
                if value.double() {
                    let zero = self.vector_zero();
                    (
                        self.packed(P::Movlhps, n, zero),
                        self.packed(P::Movhlps, zero, n),
                    )
                } else {
                    let n = self.vector_clear(n, 8);
                    (
                        self.packed_unary(P::Pshufd, n, 0xa8),
                        self.packed_unary(P::Pshufd, n, 0xa9),
                    )
                }
            } else {
                let m = self.read_vector(value.rm);
                if value.double() {
                    (
                        self.packed(P::Punpcklqdq, n, m),
                        self.packed(P::Punpckhqdq, n, m),
                    )
                } else if quad {
                    (
                        self.packed_immediate(P::Shufps, n, m, 0x88),
                        self.packed_immediate(P::Shufps, n, m, 0xdd),
                    )
                } else {
                    let combined = self.packed(P::Punpckldq, n, m);
                    let zero = self.vector_zero();
                    (
                        self.packed(P::Movlhps, combined, zero),
                        self.packed(P::Movhlps, zero, combined),
                    )
                }
            };
            self.floating_reduce(value, even, odd)
        };
        self.write_vector(value.rd, result);
        true
    }
    fn floating_reduce(&mut self, value: Floating, n: VReg, m: VReg) -> VReg {
        match value.operation {
            Operation::Native(Arithmetic::Add) => {
                let result = self.packed(if value.double() { P::Addpd } else { P::Addps }, n, m);
                self.floating_process_nan(n, m, value.double(), result)
            }
            Operation::MinMax(op) => {
                self.floating_minmax(n, m, value.double(), op.number, op.maximum)
            }
            _ => unreachable!(),
        }
    }
}
