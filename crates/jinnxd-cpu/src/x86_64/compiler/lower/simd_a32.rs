//! A32 physical vector views and whole-instruction predicates.
use super::super::packed::SELECT_HIGH_QWORD;
use super::super::{ir::Operation as IrOp, packed::Packed as P};
use super::{Builder, GuardedInstruction};
use crate::{
    a64::Width,
    guest::{
        DecodedInstruction, ExecutionMode, Semantics,
        vector_integer::VectorInteger,
        vector_move::{ImmediateOperation, Lane, Source, VectorMove},
        vector_permutation::VectorOperand,
    },
};
use regalloc2::VReg;

impl Builder {
    pub(super) fn write_integer_view(&mut self, instruction: VectorInteger, value: VReg) {
        if instruction.a64 {
            self.write_vector_view(instruction.destination, value);
        } else {
            self.write_a32_vector_view(instruction.destination, value);
        }
    }

    /// D registers share a Q home; only the selected half is replaced.
    pub(super) fn write_a32_vector_view(&mut self, operand: VectorOperand, value: VReg) {
        let result = if operand.bytes == 16 {
            value
        } else {
            let old = self.read_vector(operand.register);
            if operand.offset == 8 {
                self.packed(P::Punpcklqdq, old, value)
            } else {
                self.packed_immediate(P::Shufpd, value, old, SELECT_HIGH_QWORD)
            }
        };
        self.write_vector(operand.register, result);
    }

    pub fn guarded_simd(
        &mut self,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> Option<GuardedInstruction> {
        if decoded.mode() == ExecutionMode::A64 {
            return None;
        }
        let supported = match decoded.semantics() {
            Semantics::VectorInteger(_) | Semantics::VectorPermutation(_) => true,
            Semantics::VectorMove(value) => !value.ends_block(),
            Semantics::Floating(value) => {
                matches!(value.operation, crate::guest::floating::Operation::Move)
                    && matches!(value.view, crate::guest::floating::View::A32Scalar)
            }
            _ => false,
        };
        if !supported {
            return None;
        }
        let predicate = self.predicate(decoded)?;
        let mut body = self.guarded_body();
        if !(body.simd_integer(decoded)
            || body.simd_permutation(decoded)
            || body.simd_a32_move(decoded, pc)
            || body.simd_a32_scalar_move(decoded))
        {
            return None;
        }
        self.finish_guarded(predicate, body)
    }

    fn simd_read_lane(&mut self, lane: Lane, signed: bool) -> VReg {
        let vector = self.read_vector(lane.vector);
        let value = self.vector_get(vector, lane.bits / 8, lane.offset / lane.bits);
        self.ir.unary(
            IrOp::Extend {
                width: if lane.bits == 64 {
                    Width::X64
                } else {
                    Width::W32
                },
                bits: lane.bits,
                signed,
            },
            Some(value),
        )
    }
    fn simd_write_lane(&mut self, lane: Lane, value: VReg) {
        let old = self.read_vector(lane.vector);
        let result = self.vector_put(old, value, lane.bits / 8, lane.offset / lane.bits);
        self.write_vector(lane.vector, result);
    }
    pub(super) fn simd_a32_move(&mut self, decoded: DecodedInstruction, pc: u64) -> bool {
        if decoded.mode() == ExecutionMode::A64 {
            return false;
        }
        let Semantics::VectorMove(value) = decoded.semantics() else {
            return false;
        };
        if value.ends_block() {
            return false;
        }
        match value {
            VectorMove::Immediate {
                destination,
                pattern,
                operation,
                ..
            } => {
                let operand = VectorOperand {
                    register: destination.vector,
                    offset: destination.offset / 8,
                    bytes: destination.bits / 8,
                };
                let pattern = if matches!(
                    operation,
                    ImmediateOperation::Not | ImmediateOperation::Clear
                ) {
                    !pattern
                } else {
                    pattern
                };
                if destination.bits <= 64
                    && self.simd_features.sse41
                    && matches!(
                        operation,
                        ImmediateOperation::Copy | ImmediateOperation::Not
                    )
                {
                    let immediate = self.constant(pattern);
                    self.simd_write_lane(destination, immediate);
                    return true;
                }
                let immediate = self
                    .vector_constant(pattern, if destination.bits == 128 { pattern } else { 0 });
                let result = match operation {
                    ImmediateOperation::Copy | ImmediateOperation::Not => immediate,
                    ImmediateOperation::Or | ImmediateOperation::Clear => {
                        let old = self.vector_view(operand);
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
                if destination.bits == 32 {
                    let value = self.vector_get(result, 4, 0);
                    self.simd_write_lane(destination, value);
                } else {
                    self.write_a32_vector_view(operand, result);
                }
            }
            VectorMove::General {
                to_gp,
                signed,
                register,
                lane,
            } => {
                if to_gp {
                    let value = self.simd_read_lane(lane, signed);
                    self.write_a32(register, value, None);
                } else {
                    let value = self.read_a32(register, pc, decoded.mode());
                    self.simd_write_lane(lane, value);
                }
            }
            VectorMove::PairGeneral {
                to_gp,
                single,
                register,
                second,
                vector,
            } => {
                let lane = |index| {
                    if single {
                        Lane {
                            vector: index / 4,
                            offset: (index % 4) * 32,
                            bits: 32,
                        }
                    } else {
                        Lane {
                            vector: index / 2,
                            offset: (index % 2) * 64,
                            bits: 32,
                        }
                    }
                };
                let first_lane = lane(vector);
                let second_lane = if single {
                    lane(vector + 1)
                } else {
                    Lane {
                        offset: first_lane.offset + 32,
                        ..first_lane
                    }
                };
                if to_gp {
                    let first = self.simd_read_lane(first_lane, false);
                    let second_value = self.simd_read_lane(second_lane, false);
                    self.write_a32(register, first, None);
                    self.write_a32(second, second_value, None);
                } else {
                    let first = self.read_a32(register, pc, decoded.mode());
                    let second = self.read_a32(second, pc, decoded.mode());
                    self.simd_write_lane(first_lane, first);
                    self.simd_write_lane(second_lane, second);
                }
            }
            VectorMove::Duplicate {
                source,
                destination,
                size,
                quad,
            } => {
                let value = match source {
                    Source::General(register) => {
                        let value = self.read_a32(register, pc, decoded.mode());
                        let value = self.ir.vector_from_integer(value, Width::W32);
                        self.broadcast_lane(value, 1 << size, 0)
                    }
                    Source::Lane(lane) => {
                        let value = self.read_vector(lane.vector);
                        self.broadcast_lane(value, 1 << size, lane.offset / (8 << size))
                    }
                };
                self.write_a32_vector_view(VectorOperand::a32(destination, quad), value);
            }
            VectorMove::SelectA32 {
                destination,
                n,
                m,
                condition,
            } => {
                let flags = self.flags();
                let condition = self.ir.unary(IrOp::Condition(condition), Some(flags));
                let n = self.simd_read_lane(n, false);
                let m = self.simd_read_lane(m, false);
                let result = self.ir.select(condition, n, m);
                self.simd_write_lane(destination, result);
            }
            VectorMove::Select { .. } => return false,
        }
        true
    }
}

impl Builder {
    pub(super) fn simd_a32_scalar_move(&mut self, decoded: DecodedInstruction) -> bool {
        use crate::guest::floating::{Operation, View};
        if decoded.mode() == ExecutionMode::A64 {
            return false;
        }
        let Semantics::Floating(value) = decoded.semantics() else {
            return false;
        };
        if !matches!(value.operation, Operation::Move) || !matches!(value.view, View::A32Scalar) {
            return false;
        }
        if value.double() {
            let source = self.vector_view(VectorOperand::a32(value.rn, false));
            self.write_a32_vector_view(VectorOperand::a32(value.rd, false), source);
        } else {
            let source = self.read_vector(value.rn / 4);
            let old = self.read_vector(value.rd / 4);
            let result = if self.simd_features.sse41 {
                self.packed_immediate(
                    P::Insertps,
                    old,
                    source,
                    ((value.rn % 4) << 6) | ((value.rd % 4) << 4),
                )
            } else {
                let swap = |index: u8| {
                    (0..4).fold(0, |mask, i| {
                        mask | (if i == 0 {
                            index
                        } else if i == index {
                            0
                        } else {
                            i
                        }) << (i * 2)
                    })
                };
                let source = if value.rn % 4 == 0 {
                    source
                } else {
                    self.packed_unary(P::Pshufd, source, swap(value.rn % 4))
                };
                let old = if value.rd % 4 == 0 {
                    old
                } else {
                    self.packed_unary(P::Pshufd, old, swap(value.rd % 4))
                };
                let result = self.packed(P::Movss, old, source);
                if value.rd % 4 == 0 {
                    result
                } else {
                    self.packed_unary(P::Pshufd, result, swap(value.rd % 4))
                }
            };
            self.write_vector(value.rd / 4, result);
        }
        true
    }
}

impl Builder {
    pub(super) fn simd_a32_parallel(&mut self, mut value: VectorInteger) -> bool {
        use crate::guest::vector_integer::{Binary, Logical, Operation, Traversal};
        if value.a64
            || value.destination.bytes != 8
            || value.destination.offset != 8
            || !matches!(value.traversal, Traversal::Parallel)
            || value.m_element.is_some()
            || matches!(value.operation, Operation::Saturating(_))
            || value.element_bytes == 8
                && matches!(
                    value.operation,
                    Operation::Binary(Binary::Multiply) | Operation::MultiplyAccumulate { .. }
                )
        {
            return false;
        }
        // Ordinary packed operands align to the destination D half.
        // Keeping high-half operations there avoids two needless input shifts.
        let mut read = |operand: VectorOperand| {
            let input = self.read_vector(operand.register);
            if operand.offset == 8 {
                input
            } else {
                self.packed(P::Punpcklqdq, input, input)
            }
        };
        let n = read(value.n);
        let m = if matches!(
            value.operation,
            Operation::Unary(_) | Operation::Logical(Logical::Not)
        ) {
            n
        } else if value.zero {
            self.vector_zero()
        } else {
            read(value.m)
        };
        let destination = value.destination;
        value.destination.offset = 0; // Accumulators use the full physical Q home.
        let result = self.vector_ordinary(value, n, m);
        let old = self.read_vector(destination.register);
        let result = self.packed_immediate(P::Shufpd, old, result, SELECT_HIGH_QWORD);
        self.write_vector(destination.register, result);
        true
    }
}

impl Builder {
    pub(super) fn simd_a32_multiply64(&mut self, value: VectorInteger) -> bool {
        use crate::guest::vector_integer::{Binary, Operation};
        if value.a64
            || value.element_bytes != 8
            || !matches!(
                value.operation,
                Operation::Binary(Binary::Multiply) | Operation::MultiplyAccumulate { .. }
            )
        {
            return false;
        }
        // 64-bit lane multiplication runs as scalar I64 multiplication.
        // Extract physical lanes directly and insert into the destination home.
        let n = self.read_vector(value.n.register);
        let m = self.read_vector(value.m.register);
        let mut result = self.read_vector(value.destination.register);
        for lane in 0..value.destination.bytes / 8 {
            let n = self.vector_get(n, 8, value.n.offset / 8 + lane);
            let m = self.vector_get(m, 8, value.m.offset / 8 + value.m_element.unwrap_or(lane));
            let product = self.ir.scalar_binary(IrOp::Multiply(Width::X64), n, m);
            let product = if let Operation::MultiplyAccumulate { subtract } = value.operation {
                let old = self.vector_get(result, 8, value.destination.offset / 8 + lane);
                self.ir.binary(
                    if subtract {
                        super::super::ir::Binary::Subtract
                    } else {
                        super::super::ir::Binary::Add
                    },
                    Width::X64,
                    false,
                    old,
                    product,
                )
            } else {
                product
            };
            result = self.vector_put(result, product, 8, value.destination.offset / 8 + lane);
        }
        self.write_vector(value.destination.register, result);
        true
    }
}
