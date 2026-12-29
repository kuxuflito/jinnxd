//! FP control and status stay in SSA homes; only the control write touches MXCSR.
use super::{
    super::ir::{Binary, Node, Operation},
    Builder,
};
use crate::{
    a64::{A64State, FPSR_MASK, Width},
    guest::{DecodedInstruction, ExecutionMode, Semantics, system::SystemInstruction},
};
use regalloc2::{Operand, PReg, RegClass};
impl Builder {
    pub(super) fn floating_system(&mut self, decoded: DecodedInstruction) -> bool {
        if decoded.mode() != ExecutionMode::A64 {
            return false;
        }
        let Semantics::System(SystemInstruction::Register {
            id,
            register,
            write,
        }) = decoded.semantics()
        else {
            return false;
        };
        if !matches!(id, 0xda20 | 0xda21) {
            return false;
        }
        self.floating_system_register(
            register,
            id == 0xda21,
            write,
            decoded.options().guest_features.fpcr_mask(),
        );
        true
    }
    pub(super) fn floating_system_register(
        &mut self,
        register: u8,
        status: bool,
        write: bool,
        control_mask: u32,
    ) {
        let (offset, mask) = if status {
            (
                crate::x86_64::compiler::layout::registers(std::mem::offset_of!(A64State, fpsr)),
                FPSR_MASK,
            )
        } else {
            (
                crate::x86_64::compiler::layout::registers(A64State::FPCR_OFFSET),
                control_mask,
            )
        };
        let mask = self.constant(u64::from(mask));
        if write {
            let value = self.read(register, false);
            let value = self.ir.binary(Binary::And, Width::W32, false, value, mask);
            self.write_home(offset, value);
            if !status {
                let context = self.context();
                self.ir.nodes.push(Node {
                    operation: Operation::FpControl,
                    operands: vec![
                        Operand::reg_fixed_use(value, PReg::new(10, RegClass::Int)),
                        Operand::reg_use(context),
                    ],
                    clobbers: [0, 8, 10]
                        .into_iter()
                        .map(|r| PReg::new(r, RegClass::Int))
                        .collect(),
                });
            }
        } else {
            let value = self.snapshots(&[offset])[0];
            let value = self.ir.binary(Binary::And, Width::W32, false, value, mask);
            self.write(register, false, value);
        }
    }
}
