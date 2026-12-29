use super::super::packed::Packed as P;
use super::Builder;
use crate::guest::vector_integer::{Comparison, Narrowing, Operation, Shift, VectorInteger};
use regalloc2::VReg;

impl Builder {
    fn simd_register_shift(&mut self, value: VectorInteger, round: bool, saturating: bool) {
        use super::super::ir::{Node, Operation as IrOp};
        use regalloc2::{Operand, PReg, PRegSet, RegClass};
        let n = self.vector_view(value.n);
        let m = self.vector_view(value.m);
        let offset = crate::x86_64::compiler::layout::registers(std::mem::offset_of!(
            crate::a64::A64State,
            fpsr
        ));
        let mut qc = if saturating {
            Some(self.snapshots(&[offset])[0])
        } else {
            None
        };
        let mut result = self.vector_zero();
        for lane in 0..value.destination.bytes / value.element_bytes {
            let n = self.vector_get(n, value.element_bytes, lane);
            let count = self.vector_get(m, 1, lane * value.element_bytes);
            let out = self.ir.value();
            let mut operands = vec![
                Operand::reg_use(n),
                Operand::reg_fixed_use(count, PReg::new(1, RegClass::Int)),
            ];
            if let Some(old) = qc {
                operands.push(Operand::reg_use(old));
            }
            operands.push(Operand::reg_def_at_start(out));
            if saturating {
                let next = self.ir.value();
                operands.push(Operand::reg_def_at_start(next));
                qc = Some(next);
            }
            let temps = if saturating {
                2 + usize::from(value.signed)
            } else {
                usize::from(round)
            };
            for _ in 0..temps {
                let temp = self.ir.value();
                operands.push(Operand::reg_def_at_start(temp));
            }
            self.ir.nodes.push(Node {
                operation: IrOp::LaneShift {
                    bytes: value.element_bytes,
                    signed: value.signed,
                    round,
                    saturating,
                },
                operands,
                clobbers: [PReg::new(1, RegClass::Int)]
                    .into_iter()
                    .collect::<PRegSet>(),
            });
            result = self.vector_put(result, out, value.element_bytes, lane);
        }
        if let Some(qc) = qc {
            self.write_home(offset, qc);
        }
        self.write_integer_view(value, result);
    }

    fn vector_round_right(
        &mut self,
        n: VReg,
        bytes: u8,
        signed: bool,
        count: u8,
        round: bool,
    ) -> VReg {
        if count == 0 {
            return n;
        }
        if count >= bytes * 8 && round {
            return if signed || count > bytes * 8 {
                self.vector_zero()
            } else {
                self.vector_right(n, bytes, false, bytes * 8 - 1)
            };
        }
        let result = self.vector_right(n, bytes, signed, count);
        if !round {
            return result;
        }
        let bit = self.vector_right(n, bytes, false, count - 1);
        let one = self.splat(1, bytes);
        let bit = self.packed(P::Pand, bit, one);
        self.vector_add(result, bit, bytes, false)
    }
    fn vector_clamp_narrow(&mut self, n: VReg, bytes: u8, mode: Narrowing, active: u8) -> VReg {
        if matches!(mode, Narrowing::Plain) {
            return self.vector_narrow(n, bytes);
        }
        let signed = matches!(mode, Narrowing::Signed | Narrowing::SignedToUnsigned);
        let minimum = if matches!(mode, Narrowing::Signed) {
            (-(1i64 << (bytes * 8 - 1))) as u64
        } else {
            0
        };
        let maximum = if matches!(mode, Narrowing::Signed) {
            (1u64 << (bytes * 8 - 1)) - 1
        } else {
            (1u64 << (bytes * 8)) - 1
        };
        let low = self.splat(minimum, bytes * 2);
        let high = self.splat(maximum, bytes * 2);
        let clamped = self.vector_minmax(n, low, bytes * 2, signed, false);
        let clamped = self.vector_minmax(clamped, high, bytes * 2, signed, true);
        let same = self.vector_compare(n, clamped, bytes * 2, false, Comparison::Equal);
        let overflow = self.vector_not(same);
        self.vector_qc(overflow, active * 2);
        self.vector_narrow(clamped, bytes)
    }
    pub(super) fn simd_shift(&mut self, value: VectorInteger) -> bool {
        if let Operation::Shift(Shift::Register { round, saturating }) = value.operation {
            self.simd_register_shift(value, round, saturating);
            return true;
        }
        let bytes = value.element_bytes;
        let n = self.vector_view(value.n);
        let result = match value.operation {
            Operation::Narrow(mode) => {
                self.vector_clamp_narrow(n, bytes, mode, value.destination.bytes)
            }
            Operation::Shift(Shift::Narrow { count, round, mode }) => {
                let signed = matches!(mode, Narrowing::Signed | Narrowing::SignedToUnsigned);
                let n = self.vector_round_right(n, bytes * 2, signed, count, round);
                self.vector_clamp_narrow(n, bytes, mode, value.destination.bytes)
            }
            Operation::Shift(Shift::Immediate {
                count,
                round,
                accumulate,
                insert,
                saturating,
            }) => {
                let mut result = if count < 0 {
                    self.vector_round_right(
                        n,
                        bytes,
                        value.signed,
                        count.unsigned_abs() as u8,
                        round,
                    )
                } else {
                    let result = self.vector_left(n, bytes, count as u8);
                    if saturating && count != 0 {
                        let reverse = self.vector_right(result, bytes, value.signed, count as u8);
                        let same = self.vector_compare(reverse, n, bytes, false, Comparison::Equal);
                        let overflow = self.vector_not(same);
                        self.vector_qc(overflow, value.destination.bytes);
                        let limit = self.splat(
                            if value.signed {
                                u64::MAX >> (65 - bytes * 8)
                            } else {
                                u64::MAX >> (64 - bytes * 8)
                            },
                            bytes,
                        );
                        let limit = if value.signed {
                            let zero = self.vector_zero();
                            let sign = self.vector_compare(n, zero, bytes, true, Comparison::Less);
                            self.vector_xor(limit, sign)
                        } else {
                            limit
                        };
                        self.vector_select(overflow, limit, result)
                    } else {
                        result
                    }
                };
                if accumulate {
                    let d = self.vector_view(value.destination);
                    result = self.vector_add(d, result, bytes, false);
                }
                if insert {
                    let lane_mask = u64::MAX >> (64 - bytes * 8);
                    let keep = if count >= 0 {
                        if count == 0 { 0 } else { (1u64 << count) - 1 }
                    } else if count.unsigned_abs() >= u16::from(bytes * 8) {
                        lane_mask
                    } else {
                        lane_mask ^ (lane_mask >> count.unsigned_abs())
                    };
                    let mask = self.splat(keep, bytes);
                    let d = self.vector_view(value.destination);
                    let d = self.packed(P::Pand, d, mask);
                    result = self.packed(P::Por, result, d);
                }
                result
            }
            _ => return false,
        };
        self.write_integer_view(value, result);
        true
    }
}
