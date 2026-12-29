//! SSE2 paths retain vector SSA when later packed extensions are unavailable.
use super::super::packed::SWAP_ADJACENT_DWORDS;
use super::super::{
    ir::{Node, Operation},
    packed::Packed as P,
};
use super::Builder;
use crate::a64::Width;
use regalloc2::{Operand, PRegSet, VReg};
impl Builder {
    pub(super) fn table_sse2(
        &mut self,
        destination: u8,
        table: u8,
        indices: VReg,
        length: u8,
        bytes: u8,
        extension: bool,
    ) -> VReg {
        let old = if extension {
            self.read_vector(destination)
        } else {
            self.vector_zero()
        };
        let tables: Vec<_> = (0..length)
            .map(|index| self.read_vector((table + index) & 31))
            .collect();
        self.table_values(old, indices, &tables, bytes)
    }
    pub(super) fn a32_table_sse2(
        &mut self,
        value: crate::guest::vector_permutation::VectorPermutation,
        indices: VReg,
        length: u8,
        extension: bool,
    ) -> VReg {
        use crate::guest::{vector_integer::Comparison, vector_permutation::VectorOperand};
        let old = if extension {
            self.vector_view(value.destination)
        } else {
            self.vector_zero()
        };
        let base = value.n.register * 2 + value.n.offset / 8;
        let mut tables = Vec::new();
        for index in (0..length).step_by(2) {
            let lo = self.vector_view(VectorOperand::a32((base + index) & 31, false));
            let hi = if index + 1 < length {
                self.vector_view(VectorOperand::a32((base + index + 1) & 31, false))
            } else {
                self.vector_zero()
            };
            tables.push(self.packed(P::Punpcklqdq, lo, hi));
        }
        let limit = self.splat(u64::from(length * 8 - 1), 1);
        let invalid = self.vector_compare(indices, limit, 1, false, Comparison::Greater);
        let indices = self.packed(P::Por, indices, invalid);
        self.table_values(old, indices, &tables, 8)
    }
    fn table_values(&mut self, old: VReg, indices: VReg, tables: &[VReg], bytes: u8) -> VReg {
        let length = tables.len() as u8;
        let mut operands = vec![Operand::reg_use(old), Operand::reg_use(indices)];
        operands.extend(tables.iter().copied().map(Operand::reg_use));
        let result = self.ir.vector_value();
        let temporary = self.ir.vector_value();
        operands.push(Operand::reg_def_at_start(result));
        operands.push(Operand::reg_def_at_start(temporary));
        for _ in 0..3 {
            let temporary = self.ir.value();
            operands.push(Operand::reg_def_at_start(temporary));
        }
        self.ir.nodes.push(Node {
            operation: Operation::VectorTable { length, bytes },
            operands,
            clobbers: PRegSet::empty(),
        });
        result
    }
    fn scalar_greater(&mut self, n: VReg, m: VReg, signed: bool) -> VReg {
        let result = self.ir.value();
        self.ir.nodes.push(Node {
            operation: Operation::LaneGreater { signed },
            operands: vec![
                Operand::reg_use(n),
                Operand::reg_use(m),
                Operand::reg_reuse_def(result, 0),
            ],
            clobbers: PRegSet::empty(),
        });
        result
    }
    pub(super) fn packed_fallback(&mut self, kind: P, n: VReg, m: VReg) -> Option<VReg> {
        match kind {
            P::Pcmpeqq if !self.simd_features.sse41 => {
                let eq = self.packed(P::Pcmpeqd, n, m);
                let swap = self.packed_unary(P::Pshufd, eq, SWAP_ADJACENT_DWORDS);
                Some(self.packed(P::Pand, eq, swap))
            }
            P::Pcmpgtq if !self.simd_features.sse42 => {
                let mut result = self.vector_zero();
                for lane in 0..2 {
                    let n = self.vector_get(n, 8, lane);
                    let m = self.vector_get(m, 8, lane);
                    let cmp = self.scalar_greater(n, m, true);
                    result = self.vector_put(result, cmp, 8, lane);
                }
                Some(result)
            }
            P::Pmulld if !self.simd_features.sse41 => {
                let even = self.packed(P::Pmuludq, n, m);
                let nh = self.packed_unary(P::Psrlq, n, 32);
                let mh = self.packed_unary(P::Psrlq, m, 32);
                let odd = self.packed(P::Pmuludq, nh, mh);
                let mask = self.splat(u64::from(u32::MAX), 8);
                let even = self.packed(P::Pand, even, mask);
                let odd = self.packed_unary(P::Psllq, odd, 32);
                Some(self.packed(P::Por, even, odd))
            }
            P::Pmuldq if !self.simd_features.sse41 => {
                let mut result = self.vector_zero();
                for lane in 0..2 {
                    let n = self.vector_get(n, 4, lane * 2);
                    let m = self.vector_get(m, 4, lane * 2);
                    let n = self.ir.unary(
                        Operation::Extend {
                            width: Width::X64,
                            bits: 32,
                            signed: true,
                        },
                        Some(n),
                    );
                    let m = self.ir.unary(
                        Operation::Extend {
                            width: Width::X64,
                            bits: 32,
                            signed: true,
                        },
                        Some(m),
                    );
                    let product = self.ir.scalar_binary(Operation::Multiply(Width::X64), n, m);
                    result = self.vector_put(result, product, 8, lane);
                }
                Some(result)
            }
            _ => None,
        }
    }
}
