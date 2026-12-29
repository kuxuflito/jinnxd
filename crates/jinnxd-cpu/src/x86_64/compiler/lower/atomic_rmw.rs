use super::{Binary, Builder, Node, Operation};
use crate::{
    a64::{Shift, Width},
    guest::atomic_rmw::AtomicRmw,
};
use regalloc2::{Operand, PReg, PRegSet, RegClass, VReg};

impl Builder {
    /// Lowers an LSE operation to a locked access of directly mapped guest
    /// memory. A pair of 64-bit registers (16-byte CASP) keeps the checked
    /// helper: CMPXCHG16B takes four fixed registers.
    pub(super) fn atomic_rmw_memory(&mut self, value: AtomicRmw) -> bool {
        if value.bytes == 16 {
            return false;
        }
        let address = self.read(value.base, true);
        let compares = value.operation.compares();
        let (operand, result_register) = if compares {
            (value.destination, value.source)
        } else {
            (value.source, value.destination)
        };
        let operand = self.atomic_rmw_operand(value, operand);
        let expected = compares.then(|| self.atomic_rmw_operand(value, value.source));
        let pointer = self.guest_pointer(address);
        let result = (result_register != 31).then(|| self.ir.value());
        let mut operands = vec![
            Operand::reg_use_at_end(address),
            Operand::reg_use_at_end(pointer),
            Operand::reg_use_at_end(operand),
        ];
        operands.extend(expected.map(Operand::reg_use_at_end));
        operands.extend(result.map(Operand::reg_def));
        let clobbers: PRegSet = [PReg::new(0, RegClass::Int), PReg::new(1, RegClass::Int)]
            .into_iter()
            .collect();
        self.ir.nodes.push(Node {
            operation: Operation::GuestAtomicRmw {
                pc: self.memory_pc,
                operation: value.operation,
                bytes: value.bytes,
                result: result.is_some(),
            },
            operands,
            clobbers,
        });
        // The access clears the exclusive monitor, as a store by this core may.
        // A faulting access leaves it.
        let empty = self.constant(u64::MAX);
        self.monitor_store(0, empty);
        if let Some(prior) = result {
            self.atomic_rmw_result(value, result_register, prior);
        }
        true
    }

    /// The operand in `register`, or in `register` and the next one for a
    /// pair, whose words are packed low word first.
    fn atomic_rmw_operand(&mut self, value: AtomicRmw, register: u8) -> VReg {
        let low = self.read(register, false);
        if value.registers() == 1 {
            return low;
        }
        let low = self.narrow(low, Width::W32);
        let high = self.read(register + 1, false);
        let high = self.shift(high, Shift::Left, 32, Width::X64);
        self.ir.binary(Binary::Or, Width::X64, false, low, high)
    }

    /// Writes the zero-extended prior value to `register`, or its words to
    /// `register` and the next one for a pair.
    fn atomic_rmw_result(&mut self, value: AtomicRmw, register: u8, prior: VReg) {
        if value.registers() == 1 {
            self.write(register, false, prior);
            return;
        }
        let low = self.narrow(prior, Width::W32);
        let high = self.shift(prior, Shift::Right, 32, Width::X64);
        self.write(register, false, low);
        self.write(register + 1, false, high);
    }
}
