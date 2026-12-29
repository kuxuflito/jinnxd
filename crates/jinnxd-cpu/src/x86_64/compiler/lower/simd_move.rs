use super::super::{
    ir::{Node, Operation},
    packed::Packed as P,
};
use super::Builder;
use crate::a64::{
    Width,
    simd::{LaneSource, Logical, SimdInstruction},
};
use regalloc2::{Operand, PRegSet, VReg};

impl Builder {
    pub(super) fn vector_get(&mut self, n: VReg, bytes: u8, lane: u8) -> VReg {
        if !self.simd_features.sse41 && (bytes != 8 || lane != 0) {
            let n = if lane == 0 {
                n
            } else {
                self.packed_unary(P::Psrldq, n, lane * bytes)
            };
            let n = self.vector_get(n, 8, 0);
            return self.ir.unary(
                Operation::Extend {
                    width: Width::X64,
                    bits: bytes * 8,
                    signed: false,
                },
                Some(n),
            );
        }
        let result = self.ir.value();
        self.ir.nodes.push(Node {
            operation: Operation::VectorGet {
                bytes,
                lane,
                vex: self.simd_features.avx,
            },
            operands: vec![Operand::reg_use(n), Operand::reg_def(result)],
            clobbers: PRegSet::empty(),
        });
        result
    }
    pub(super) fn vector_put(&mut self, n: VReg, m: VReg, bytes: u8, lane: u8) -> VReg {
        if !self.simd_features.sse41 {
            let m = self.ir.unary(
                Operation::Extend {
                    width: Width::X64,
                    bits: bytes * 8,
                    signed: false,
                },
                Some(m),
            );
            let m = self.ir.vector_from_integer(m, Width::X64);
            let m = if lane == 0 {
                m
            } else {
                self.packed_unary(P::Pslldq, m, bytes * lane)
            };
            let mask = (u128::MAX >> (128 - bytes * 8)) << (bytes * lane * 8);
            let keep = !mask;
            let keep = self.vector_constant(keep as u64, (keep >> 64) as u64);
            let n = self.packed(P::Pand, n, keep);
            return self.packed(P::Por, n, m);
        }
        self.ir.vector_binary(
            Operation::VectorPut {
                bytes,
                lane,
                vex: self.simd_features.avx,
            },
            n,
            m,
        )
    }
    fn vector_source_lane(&mut self, source: LaneSource, bytes: u8) -> VReg {
        match source {
            LaneSource::General(register) => self.read(register, false),
            LaneSource::Vector { register, lane } => {
                let n = self.read_vector(register);
                self.vector_get(n, bytes, lane)
            }
        }
    }
    pub(super) fn simd_move(&mut self, value: SimdInstruction) -> bool {
        match value {
            SimdInstruction::Arithmetic {
                subtract,
                size,
                destination,
                n,
                m,
                q,
            } => {
                let n = self.read_vector(n);
                let m = self.read_vector(m);
                let result = self.vector_add(n, m, 1 << size, subtract);
                let result = self.vector_clear(result, if q { 16 } else { 8 });
                self.write_vector(destination, result);
            }
            SimdInstruction::Logical {
                operation,
                destination,
                n,
                m,
                q,
            } => {
                let n = self.read_vector(n);
                let m = self.read_vector(m);
                let result = match operation {
                    Logical::And => self.packed(P::Pand, n, m),
                    Logical::Bic => self.packed(P::Pandn, m, n),
                    Logical::Orr => self.packed(P::Por, n, m),
                    Logical::Eor => self.vector_xor(n, m),
                    Logical::Not => self.vector_not(n),
                    Logical::Orn => self.vector_or_not(n, m),
                    Logical::Bsl | Logical::Bit | Logical::Bif => {
                        let d = self.read_vector(destination);
                        match operation {
                            Logical::Bsl => self.vector_select(d, n, m),
                            Logical::Bit => self.vector_select(m, n, d),
                            _ => self.vector_select(m, d, n),
                        }
                    }
                };
                let result = self.vector_clear(result, if q { 16 } else { 8 });
                self.write_vector(destination, result);
            }
            SimdInstruction::Duplicate {
                source,
                destination,
                size,
                q,
                scalar,
            } => {
                let bytes = 1 << size;
                let result = match source {
                    LaneSource::Vector { register, lane } => {
                        let n = self.read_vector(register);
                        if scalar {
                            self.packed_unary(P::Psrldq, n, lane * bytes)
                        } else {
                            self.broadcast_lane(n, bytes, lane)
                        }
                    }
                    LaneSource::General(register) => {
                        let n = self.read(register, false);
                        let n = self.ir.vector_from_integer(
                            n,
                            if bytes == 8 { Width::X64 } else { Width::W32 },
                        );
                        if scalar {
                            n
                        } else {
                            self.broadcast_lane(n, bytes, 0)
                        }
                    }
                };
                let result = self.vector_clear(
                    result,
                    if scalar {
                        bytes
                    } else if q {
                        16
                    } else {
                        8
                    },
                );
                self.write_vector(destination, result);
            }
            SimdInstruction::Insert {
                source,
                destination,
                size,
                lane,
            } => {
                let bytes = 1 << size;
                let n = self.vector_source_lane(source, bytes);
                let old = self.read_vector(destination);
                let result = self.vector_put(old, n, bytes, lane);
                self.write_vector(destination, result);
            }
            SimdInstruction::ToGeneral {
                source,
                destination,
                size,
                lane,
                signed,
                x,
            } => {
                let n = self.read_vector(source);
                let n = self.vector_get(n, 1 << size, lane);
                let n = self.ir.unary(
                    Operation::Extend {
                        width: if x { Width::X64 } else { Width::W32 },
                        bits: if x { 8 << size } else { (8 << size).min(32) },
                        signed,
                    },
                    Some(n),
                );
                self.write(destination, false, n);
            }
        }
        true
    }
}

impl Builder {
    pub(super) fn simd_vector_move(
        &mut self,
        value: crate::guest::vector_move::VectorMove,
    ) -> bool {
        use crate::guest::vector_move::{ImmediateOperation, VectorMove};
        match value {
            VectorMove::Immediate {
                destination,
                pattern,
                operation,
                clear_upper,
            } => {
                let pattern = if matches!(
                    operation,
                    ImmediateOperation::Not | ImmediateOperation::Clear
                ) {
                    !pattern
                } else {
                    pattern
                };
                let immediate = if destination.bits == 128 {
                    self.splat(pattern, 8)
                } else {
                    let immediate = self.constant(pattern);
                    self.ir.vector_from_integer(immediate, Width::X64)
                };
                let result = match operation {
                    ImmediateOperation::Copy | ImmediateOperation::Not => immediate,
                    ImmediateOperation::Or | ImmediateOperation::Clear => {
                        let old = self.read_vector(destination.vector);
                        self.packed(
                            if matches!(operation, ImmediateOperation::Or) {
                                P::Por
                            } else {
                                P::Pand
                            },
                            old,
                            immediate,
                        )
                    }
                };
                let result = if clear_upper {
                    self.vector_clear(result, 8)
                } else {
                    result
                };
                self.write_vector(destination.vector, result);
                true
            }
            VectorMove::Select {
                destination,
                n,
                m,
                double,
                condition,
            } => {
                let condition = self.condition(condition);
                let zero = self.constant(0);
                let mask = self.ir.binary(
                    super::super::ir::Binary::Subtract,
                    Width::X64,
                    false,
                    zero,
                    condition,
                );
                let mask = self.ir.vector_from_integer(mask, Width::X64);
                let n = self.read_vector(n);
                let m = self.read_vector(m);
                let result = self.vector_select(mask, n, m);
                let result = self.vector_clear(result, if double { 8 } else { 4 });
                self.write_vector(destination, result);
                true
            }
            _ => false,
        }
    }
}

impl Builder {
    pub(super) fn simd_fp_move(&mut self, value: crate::a64::fp::FpInstruction) -> bool {
        use crate::a64::fp::{FpInstruction, Sign};
        match value {
            FpInstruction::Scalar {
                source,
                destination,
                double,
                sign,
            } => {
                let n = self.read_vector(source);
                let n = match sign {
                    Sign::Preserve => n,
                    Sign::Clear | Sign::Toggle => {
                        let mask = self.splat(
                            1 << if double { 63 } else { 31 },
                            if double { 8 } else { 4 },
                        );
                        if matches!(sign, Sign::Clear) {
                            self.packed(P::Pandn, mask, n)
                        } else {
                            self.vector_xor(n, mask)
                        }
                    }
                };
                let n = self.vector_clear(n, if double { 8 } else { 4 });
                self.write_vector(destination, n);
            }
            FpInstruction::Immediate { destination, bits } => {
                let value = self.constant(bits);
                let value = self.ir.vector_from_integer(value, Width::X64);
                self.write_vector(destination, value);
            }
            FpInstruction::ToInteger {
                source,
                destination,
                double,
                high,
            } => {
                let value = self.read_vector(source);
                let value = self.vector_get(value, if double { 8 } else { 4 }, u8::from(high));
                self.write(destination, false, value);
            }
            FpInstruction::FromInteger {
                source,
                destination,
                double,
                high,
            } => {
                let value = self.read(source, false);
                let result = if high {
                    let old = self.read_vector(destination);
                    self.vector_put(old, value, 8, 1)
                } else {
                    self.ir
                        .vector_from_integer(value, if double { Width::X64 } else { Width::W32 })
                };
                self.write_vector(destination, result);
            }
            _ => return false,
        }
        true
    }
}
