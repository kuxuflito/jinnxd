mod dsp;
mod multiply;
mod system;

use super::super::ir::{Binary, Operation};
use super::Builder;
use crate::{
    a64::{Branch, Shift, Width},
    guest::{
        DecodedInstruction, ExecutionMode, Semantics,
        a32::{A32Instruction, alu, flow::Flow},
    },
};
use regalloc2::VReg;

impl Builder {
    pub fn guarded_a32(
        &mut self,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> Option<super::GuardedInstruction> {
        if !matches!(
            decoded.semantics(),
            Semantics::Barrier
                | Semantics::ClearExclusive
                | Semantics::A32(
                    A32Instruction::Multiply(_)
                        | A32Instruction::Dsp(_)
                        | A32Instruction::System(_)
                )
        ) {
            return None;
        }
        let predicate = self.predicate(decoded)?;
        let mut body = self.guarded_body();
        body.unconditional_instruction = true;
        if !body.system_instruction(decoded, pc) && !body.a32_instruction(decoded, pc) {
            return None;
        }
        body.unconditional_instruction = false;
        self.finish_guarded(predicate, body)
    }
    /// Immediate flow preserves predication while its target stays symbolic.
    pub fn a32_branch(
        &mut self,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> Option<(Branch, Option<VReg>, bool)> {
        let Semantics::A32(A32Instruction::Flow(flow)) = decoded.semantics() else {
            return None;
        };
        if !matches!(flow, Flow::Direct { .. } | Flow::Compare { .. }) {
            return None;
        }
        let mut predicate = self.predicate(decoded);
        let visible = (pc as u32).wrapping_add(if decoded.mode() == ExecutionMode::Thumb {
            4
        } else {
            8
        });
        let mut nonzero = true;
        let (target, call) = match flow {
            Flow::Direct {
                offset,
                link,
                aligned,
                exchange,
            } => {
                if exchange {
                    let offset = super::super::a32::mode_offset();
                    let changed = self.constant(if decoded.mode() == ExecutionMode::Thumb {
                        ExecutionMode::Arm as u64
                    } else {
                        ExecutionMode::Thumb as u64
                    });
                    let value = if let Some(predicate) = predicate {
                        let unchanged = self.load(Operation::Load8(offset), false);
                        self.ir.select(predicate, changed, unchanged)
                    } else {
                        changed
                    };
                    let context = self.context();
                    self.ir.nodes.push(super::super::ir::Node {
                        operation: Operation::Store8(offset),
                        operands: vec![
                            regalloc2::Operand::reg_use_at_end(context),
                            regalloc2::Operand::reg_use_at_end(value),
                        ],
                        clobbers: regalloc2::PRegSet::empty(),
                    });
                }
                if link {
                    let lr = if decoded.mode() == ExecutionMode::Thumb {
                        visible | 1
                    } else {
                        visible.wrapping_sub(4)
                    };
                    let lr = self.constant(u64::from(lr));
                    self.write_a32(14, lr, predicate);
                }
                let base = if aligned { visible & !3 } else { visible };
                ((i64::from(base) + i64::from(offset)) as u64, link)
            }
            Flow::Compare {
                offset,
                register,
                nonzero: branch_nonzero,
            } => {
                nonzero = branch_nonzero;
                let value = self.read_a32(register, pc, decoded.mode());
                predicate = Some(if let Some(condition) = predicate {
                    let skipped = self.constant(u64::from(!nonzero));
                    self.ir.select(condition, value, skipped)
                } else {
                    value
                });
                (
                    i64::from((visible as i32).wrapping_add(offset as i32)) as u64,
                    false,
                )
            }
            _ => unreachable!(),
        };
        if decoded.mode() == ExecutionMode::Thumb {
            let offset = super::super::a32::it_offset();
            let it = self.snapshots(&[offset])[0];
            let next = self.ir.unary(Operation::AdvanceIt, Some(it));
            self.write_home(offset, next);
        }
        let offset = target.wrapping_sub(pc) as i64;
        let branch = if predicate.is_some() {
            Branch::Compare {
                offset,
                register: 0,
                width: Width::W32,
                nonzero,
            }
        } else {
            Branch::Direct { offset, link: call }
        };
        Some((branch, predicate, call))
    }
    /// An Arm-state BLX (register) made a guest call: writes LR and returns the target value,
    /// read before the LR write so that BLX LR calls the old LR. The call itself publishes the
    /// target's PC and instruction set.
    pub(crate) fn a32_register_call(
        &mut self,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> (Branch, VReg) {
        let Semantics::A32(A32Instruction::Flow(Flow::Register {
            register,
            link: true,
        })) = decoded.semantics()
        else {
            unreachable!("register calls are Arm-state BLX (register)");
        };
        debug_assert_eq!(decoded.mode(), ExecutionMode::Arm);
        let target = self.read_a32(register, pc, decoded.mode());
        let lr = self.constant(pc.wrapping_add(4));
        self.write_a32(14, lr, None);
        (
            Branch::Register {
                register,
                link: true,
            },
            target,
        )
    }

    pub(super) fn a32_instruction(&mut self, decoded: DecodedInstruction, pc: u64) -> bool {
        use alu::Operation::*;
        let value = match decoded.semantics() {
            Semantics::A32(A32Instruction::Alu(value)) => value,
            Semantics::A32(A32Instruction::Multiply(value)) => {
                return self.a32_multiply(value, decoded, pc);
            }
            Semantics::A32(A32Instruction::Dsp(value)) => return self.a32_dsp(value, decoded, pc),
            Semantics::A32(A32Instruction::System(value)) => {
                return self.a32_system(value, decoded, pc);
            }
            Semantics::A32(A32Instruction::Flow(Flow::Adr {
                destination,
                offset,
            })) => {
                let predicate = self.predicate(decoded);
                let visible = (pc as u32).wrapping_add(4) & !3;
                let value = self.constant(u64::from(visible.wrapping_add(offset)));
                self.write_a32(destination, value, predicate);
                return true;
            }
            Semantics::A32(A32Instruction::Flow(Flow::It(it))) => {
                let predicate = self.predicate(decoded);
                let mut value = self.constant(u64::from(it));
                let offset = super::super::a32::it_offset();
                if let Some(p) = predicate {
                    let old = self.snapshots(&[offset])[0];
                    let skipped = self.ir.unary(Operation::AdvanceIt, Some(old));
                    value = self.ir.select(p, value, skipped);
                }
                self.write_home(offset, value);
                return true;
            }
            _ => return false,
        };
        let compare = matches!(value.operation, Cmp | Cmn | Tst | Teq);
        let predicate = self.predicate(decoded);
        let flags = (value.flags != Some(false) || compare)
            && !matches!(value.operation, Movt | Clz | Rbit | Rev | Rev16 | Revsh);
        let previous_flags = if flags || matches!(value.operation, Adc | Sbc | Rsc) {
            self.flags()
        } else {
            self.constant(0)
        };
        let mut left = if matches!(
            value.operation,
            Mov | Mvn | Clz | Rbit | Rev | Rev16 | Revsh
        ) {
            self.constant(0)
        } else {
            self.read_a32(
                if value.operation == Movt {
                    value.destination
                } else {
                    value.source
                },
                pc,
                decoded.mode(),
            )
        };
        if value.aligned_pc {
            let mask = self.constant(!3);
            left = self.ir.binary(Binary::And, Width::W32, false, left, mask);
        }
        let (mut right, shift_carry) = self.a32_operand(value.operand, pc, decoded.mode());
        if matches!(value.operation, Bic | Orn | Mvn) {
            let mask = self.constant(u64::from(u32::MAX));
            right = self.ir.binary(Binary::Xor, Width::W32, false, right, mask);
        }
        let operation = match value.operation {
            Add | Adc | Cmn => Some(Binary::Add),
            Sub | Sbc | Cmp | Rsb | Rsc => Some(Binary::Subtract),
            And | Bic | Tst => Some(Binary::And),
            Orr | Orn => Some(Binary::Or),
            Eor | Teq => Some(Binary::Xor),
            _ => None,
        };
        if matches!(value.operation, Rsb | Rsc) {
            std::mem::swap(&mut left, &mut right);
        }
        let carry = if matches!(value.operation, Adc | Sbc | Rsc) {
            let mut carry = self.flag_bit(previous_flags, 16);
            if value.operation != Adc {
                let one = self.constant(1);
                carry = self.ir.binary(Binary::Xor, Width::W32, false, carry, one);
            }
            Some(carry)
        } else {
            None
        };
        let first = if matches!(value.operation, Clz | Rbit | Rev | Rev16 | Revsh | Mul) {
            match value.operation {
                Mul => self
                    .ir
                    .scalar_binary(Operation::Multiply(Width::W32), left, right),
                Clz => self
                    .ir
                    .unary(Operation::LeadingZeros(Width::W32), Some(right)),
                Rev => self.ir.unary(Operation::ByteSwap(Width::W32), Some(right)),
                Rbit => {
                    let n = self.swap_bits(right, 1, 0x5555_5555, Width::W32);
                    let n = self.swap_bits(n, 2, 0x3333_3333, Width::W32);
                    let n = self.swap_bits(n, 4, 0x0f0f_0f0f, Width::W32);
                    self.ir.unary(Operation::ByteSwap(Width::W32), Some(n))
                }
                Rev16 | Revsh => {
                    let n = self.swap_bits(right, 8, 0x00ff_00ff, Width::W32);
                    if value.operation == Revsh {
                        self.a32_extend(n, 16, true, Width::W32)
                    } else {
                        n
                    }
                }
                _ => unreachable!(),
            }
        } else if value.operation == Movt {
            let mask = self.constant(65535);
            let low = self.ir.binary(Binary::And, Width::W32, false, left, mask);
            let high = self.shift(right, Shift::Left, 16, Width::W32);
            self.ir.binary(Binary::Or, Width::W32, false, low, high)
        } else if let Some(operation) = operation {
            self.ir.binary(operation, Width::W32, false, left, right)
        } else {
            right
        };
        let result = if let Some(carry) = carry {
            self.ir
                .binary(operation.unwrap(), Width::W32, false, first, carry)
        } else {
            first
        };
        if flags {
            let mut next = if matches!(
                value.operation,
                Add | Adc | Sub | Sbc | Rsb | Rsc | Cmp | Cmn
            ) {
                let first_flags =
                    self.ir
                        .arithmetic_flags(operation.unwrap(), Width::W32, left, right);
                if let Some(carry) = carry {
                    let second_flags =
                        self.ir
                            .arithmetic_flags(operation.unwrap(), Width::W32, first, carry);
                    let combine = if value.operation == Adc {
                        Binary::Or
                    } else {
                        Binary::And
                    };
                    let combined_carry =
                        self.ir
                            .binary(combine, Width::X64, false, first_flags, second_flags);
                    let carry_mask = self.constant(0x10000);
                    let combined_carry =
                        self.ir
                            .binary(Binary::And, Width::X64, false, combined_carry, carry_mask);
                    let overflow =
                        self.ir
                            .binary(Binary::Xor, Width::X64, false, first_flags, second_flags);
                    let overflow_mask = self.constant(0x1000000);
                    let overflow =
                        self.ir
                            .binary(Binary::And, Width::X64, false, overflow, overflow_mask);
                    let nz_mask = self.constant(0x101);
                    let nz = self
                        .ir
                        .binary(Binary::And, Width::X64, false, second_flags, nz_mask);
                    let cv =
                        self.ir
                            .binary(Binary::Or, Width::X64, false, combined_carry, overflow);
                    self.ir.binary(Binary::Or, Width::X64, false, nz, cv)
                } else {
                    first_flags
                }
            } else {
                let n = self.ir.integer_compare_immediate(Width::W32, 11, result, 0);
                let z = self.ir.integer_compare_immediate(Width::W32, 0, result, 0);
                let z = self.shift(z, Shift::Left, 8, Width::W32);
                let nz = self.ir.binary(Binary::Or, Width::W32, false, n, z);
                let mask = self.constant(if shift_carry.is_some() && value.operation != Mul {
                    0x1000000
                } else {
                    0x1010000
                });
                let kept = self
                    .ir
                    .binary(Binary::And, Width::X64, false, previous_flags, mask);
                let mut next = self.ir.binary(Binary::Or, Width::X64, false, nz, kept);
                if let Some(carry) = shift_carry.filter(|_| value.operation != Mul) {
                    let carry = self.shift(carry, Shift::Left, 16, Width::X64);
                    next = self.ir.binary(Binary::Or, Width::X64, false, next, carry);
                }
                next
            };
            if value.flags.is_none() && !compare {
                let it = self.snapshots(&[super::super::a32::it_offset()])[0];
                let update = self.ir.integer_compare_immediate(Width::W32, 0, it, 0);
                next = self.ir.select(update, next, previous_flags);
            }
            next = predicate.map_or(next, |predicate| {
                self.ir.select(predicate, next, previous_flags)
            });
            self.write_home(Self::flags_offset(), next);
        }
        if !compare {
            self.memory_write_a32(value.destination, result, predicate, decoded, pc);
        }
        true
    }
    fn flag_bit(&mut self, flags: VReg, bit: u8) -> VReg {
        let flag = self.shift(flags, Shift::Right, bit, Width::X64);
        let one = self.constant(1);
        self.ir.binary(Binary::And, Width::X64, false, flag, one)
    }
    pub(super) fn a32_operand(
        &mut self,
        operand: alu::Operand,
        pc: u64,
        mode: ExecutionMode,
    ) -> (VReg, Option<VReg>) {
        match operand {
            alu::Operand::Immediate { value, rotated } => (
                self.constant(u64::from(value)),
                rotated.then(|| self.constant(u64::from(value >> 31))),
            ),
            alu::Operand::Register(register) => (self.read_a32(register, pc, mode), None),
            alu::Operand::Shift {
                register,
                kind,
                amount: alu::Amount::Immediate(amount),
            } => {
                let value = self.read_a32(register, pc, mode);
                if amount == 0 && kind == 0 {
                    return (value, None);
                }
                if amount == 0 && kind == 3 {
                    let flags = self.flags();
                    let carry = self.flag_bit(flags, 16);
                    let high = self.shift(carry, Shift::Left, 31, Width::W32);
                    let low = self.shift(value, Shift::Right, 1, Width::W32);
                    let result = self.ir.binary(Binary::Or, Width::W32, false, high, low);
                    let carry = self.flag_bit(value, 0);
                    return (result, Some(carry));
                }
                let amount = if amount == 0 { 32 } else { amount };
                let result = match kind {
                    0 => self.shift(value, Shift::Left, amount, Width::W32),
                    1 if amount == 32 => self.constant(0),
                    1 => self.shift(value, Shift::Right, amount, Width::W32),
                    2 => self.shift(value, Shift::SignedRight, amount.min(31), Width::W32),
                    _ => self.shift(value, Shift::RotateRight, amount, Width::W32),
                };
                let bit = match kind {
                    0 => 32 - amount,
                    1 | 2 => amount - 1,
                    _ => 31,
                };
                let carry = self.flag_bit(if kind == 3 { result } else { value }, bit);
                (result, Some(carry))
            }
            alu::Operand::Shift {
                register,
                kind,
                amount: alu::Amount::Register(amount),
            } => {
                let value = self.read_a32(register, pc, mode);
                let amount = self.read_a32(amount, pc, mode);
                let flags = self.flags();
                let carry = self.flag_bit(flags, 16);
                let packed = self.ir.shift_a32(kind, value, amount, carry);
                let result = self.ir.unary(
                    Operation::Extend {
                        width: Width::X64,
                        bits: 32,
                        signed: false,
                    },
                    Some(packed),
                );
                let carry = self.shift(packed, Shift::Right, 32, Width::X64);
                (result, Some(carry))
            }
        }
    }
}
