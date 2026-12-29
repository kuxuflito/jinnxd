use super::{Binary, Builder};
use crate::{
    a64::{A64State, Shift, Width},
    guest::{DecodedInstruction, GuestState, Semantics, system::SystemInstruction},
};
use regalloc2::VReg;
use std::mem::offset_of;

impl Builder {
    /// IC IVAU uses the raw register operand, reading register 31 as SP, matching the recorded
    /// runs.
    pub(crate) fn invalidate_cache_address(&mut self, register: u8) -> VReg {
        self.read(register, true)
    }

    pub(super) fn system_read(&mut self, pc: u64, frequency: bool) -> VReg {
        use super::super::ir::{Node, Operation};
        use regalloc2::{Operand, PReg, RegClass};
        let result = self.ir.value();
        // Only bounded diagnostics preserve the exact prefix for missing or
        // panicking providers. Admitted production calls have no failure operands.
        let mut homes: Vec<_> = if self.precise_system_calls {
            self.dirty
                .iter()
                .map(|(o, v)| {
                    (
                        if *o == super::super::flags::OFFSET {
                            super::Home::Nzcv
                        } else {
                            super::Home::Scalar(*o)
                        },
                        *v,
                    )
                })
                .chain(
                    self.dirty_vectors
                        .iter()
                        .map(|(o, v)| (super::Home::Vector(*o), *v)),
                )
                .collect()
        } else {
            Vec::new()
        };
        homes.sort_unstable_by_key(|(home, _)| *home);
        self.system_snapshots.insert(result, homes);
        let mut clobbers = super::super::crypto_call::clobbers(self.abi);
        clobbers.remove(PReg::new(0, RegClass::Int));
        self.ir.nodes.push(Node {
            operation: Operation::SystemRead { pc, frequency },
            operands: vec![Operand::reg_fixed_def(result, PReg::new(0, RegClass::Int))],
            clobbers,
        });
        result
    }
    pub(super) fn system_instruction(&mut self, decoded: DecodedInstruction, pc: u64) -> bool {
        match decoded.semantics() {
            Semantics::Noop => return true,
            Semantics::ClearExclusive => {
                let cleared = self.constant(u64::MAX);
                let predicate = self.predicate(decoded);
                self.monitor_store_if(0, cleared, predicate);
                return true;
            }
            Semantics::Barrier => {
                self.memory_fence();
                return true;
            }
            _ => {}
        }
        let Semantics::System(SystemInstruction::Register {
            id,
            register,
            write,
        }) = decoded.semantics()
        else {
            return false;
        };
        if matches!(id, 0xda20 | 0xda21) {
            return false;
        }
        if write {
            let value = self.read(register, false);
            match id {
                0xda10 => {
                    let packed = super::super::flags::enabled();
                    let mut flags = self.constant(0);
                    for (source, destination) in if packed {
                        [(31, 15), (30, 14), (29, 8), (28, 0)]
                    } else {
                        [(31, 0), (30, 8), (29, 16), (28, 24)]
                    } {
                        let bit = self.shift(value, Shift::Right, source, Width::W32);
                        let one = self.constant(1);
                        let bit = self.ir.binary(Binary::And, Width::W32, false, bit, one);
                        let bit = self.shift(bit, Shift::Left, destination, Width::W32);
                        flags = self.ir.binary(Binary::Or, Width::W32, false, flags, bit);
                    }
                    self.write_packed(flags);
                }
                0xde82 | 0xde85 => self.write_home(
                    super::super::a32::relative(if id == 0xde82 {
                        offset_of!(GuestState, tpidr_el0)
                    } else {
                        offset_of!(GuestState, tpidr2_el0)
                    }),
                    value,
                ),
                _ => return false,
            }
        } else {
            // Dynamic inputs are observable even with an XZR destination.
            if register == 31 && !matches!(id, 0xdf00..=0xdf02) {
                return true;
            }
            let value = match id {
                0xd801 => self.constant(0x8444c004),
                0xd807 => self.constant(4),
                crate::guest::system::PMUSERENR_EL0 => self.constant(0),
                0xde82 | 0xde85 => {
                    self.snapshots(&[super::super::a32::relative(if id == 0xde82 {
                        offset_of!(GuestState, tpidr_el0)
                    } else {
                        offset_of!(GuestState, tpidr2_el0)
                    })])[0]
                }
                0xde83 => self.snapshots(&[crate::x86_64::compiler::layout::registers(
                    offset_of!(A64State, tpidrro_el0),
                )])[0],
                0xdf00..=0xdf02 => self.system_read(pc, id == 0xdf00),
                0xda10 => {
                    let packed = super::super::flags::enabled();
                    let flags = self.packed_flags();
                    let mut value = self.constant(0);
                    for (source, destination) in if packed {
                        [(15, 31), (14, 30), (8, 29), (0, 28)]
                    } else {
                        [(0, 31), (8, 30), (16, 29), (24, 28)]
                    } {
                        let bit = self.shift(flags, Shift::Right, source, Width::W32);
                        let one = self.constant(1);
                        let bit = self.ir.binary(Binary::And, Width::W32, false, bit, one);
                        let bit = self.shift(bit, Shift::Left, destination, Width::W32);
                        value = self.ir.binary(Binary::Or, Width::W32, false, value, bit);
                    }
                    value
                }
                _ => return false,
            };
            self.write(register, false, value);
        }
        true
    }
}
