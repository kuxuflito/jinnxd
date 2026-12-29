//! FPSCR control/status and comparison flags remain sparse allocated homes.
use super::{
    super::ir::{Binary, Node, Operation as IrOp},
    Builder,
};
use crate::{
    a64::{A64State, FPCR_MASK, FPSR_MASK, Shift, Width},
    guest::{
        DecodedInstruction, ExecutionMode, Semantics,
        a32::{A32Instruction, system::System},
        floating::Operation,
    },
};
use regalloc2::{Operand, PReg, RegClass, VReg};
use std::mem::offset_of;

use super::super::a32::fp_flags_offset;

impl Builder {
    fn floating_a32_mask(&mut self, value: VReg, mask: u32) -> VReg {
        let mask = self.constant(u64::from(mask));
        self.ir.binary(Binary::And, Width::W32, false, value, mask)
    }

    pub(super) fn floating_a32_compare(&mut self, decoded: DecodedInstruction) -> bool {
        if decoded.mode() == ExecutionMode::A64 {
            return false;
        }
        let Semantics::Floating(value) = decoded.semantics() else {
            return false;
        };
        let Operation::Flags(signaling) = value.operation else {
            return false;
        };
        if !decoded.options().fast_fp || signaling && !decoded.options().avx {
            return false;
        }
        let n = self.floating_a32_scalar(value.rn, value.double());
        let m = if value.zero {
            self.vector_zero()
        } else {
            self.floating_a32_scalar(value.rm, value.double())
        };
        let flags = self.ir.fp_canonical_flags(n, m, value.double());
        self.write_home(fp_flags_offset(), flags);
        true
    }

    pub(super) fn floating_a32_system(&mut self, decoded: DecodedInstruction, pc: u64) -> bool {
        let Semantics::A32(A32Instruction::System(system)) = decoded.semantics() else {
            return false;
        };
        let fpcr = crate::x86_64::compiler::layout::registers(A64State::FPCR_OFFSET);
        let fpsr = crate::x86_64::compiler::layout::registers(offset_of!(A64State, fpsr));
        match system {
            System::ReadFpStatus(15) => {
                let flags = self.snapshots(&[fp_flags_offset()])[0];
                self.write_home(Self::flags_offset(), flags);
            }
            System::ReadFpStatus(rt) => {
                let flags = self.snapshots(&[fp_flags_offset()])[0];
                let mut bits = self.constant(0);
                for (source, destination) in [(0, 31), (8, 30), (16, 29), (24, 28)] {
                    let bit = self.shift(flags, Shift::Right, source, Width::W32);
                    let bit = self.floating_a32_mask(bit, 1);
                    let bit = self.shift(bit, Shift::Left, destination, Width::W32);
                    bits = self.ir.binary(Binary::Or, Width::W32, false, bits, bit);
                }
                let control = self.snapshots(&[fpcr])[0];
                let status = self.snapshots(&[fpsr])[0];
                let bits = self.ir.binary(Binary::Or, Width::W32, false, bits, control);
                let bits = self.ir.binary(Binary::Or, Width::W32, false, bits, status);
                self.write_a32(rt, bits, None);
            }
            System::WriteFpStatus(rt) => {
                let bits = self.read_a32(rt, pc, decoded.mode());
                let control = self.floating_a32_mask(bits, FPCR_MASK);
                let status = self.floating_a32_mask(bits, FPSR_MASK & 0x0fff_ffff);
                let mut flags = self.constant(0);
                for (source, destination) in [(31, 0), (30, 8), (29, 16), (28, 24)] {
                    let bit = self.shift(bits, Shift::Right, source, Width::W32);
                    let bit = self.floating_a32_mask(bit, 1);
                    let bit = self.shift(bit, Shift::Left, destination, Width::W32);
                    flags = self.ir.binary(Binary::Or, Width::W32, false, flags, bit);
                }
                self.write_home(fp_flags_offset(), flags);
                self.write_home(fpcr, control);
                self.write_home(fpsr, status);
                let context = self.context();
                self.ir.nodes.push(Node {
                    operation: IrOp::FpControl,
                    operands: vec![
                        Operand::reg_fixed_use(control, PReg::new(10, RegClass::Int)),
                        Operand::reg_use(context),
                    ],
                    clobbers: [0, 8, 10]
                        .into_iter()
                        .map(|r| PReg::new(r, RegClass::Int))
                        .collect(),
                });
            }
            _ => return false,
        }
        true
    }
}
