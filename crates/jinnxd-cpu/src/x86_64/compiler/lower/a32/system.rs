use super::{Binary, Builder, Shift, Width};
use crate::{
    a64::A64State,
    guest::{DecodedInstruction, GuestState, a32::system::System},
};
use regalloc2::VReg;
use std::mem::offset_of;

impl Builder {
    fn a32_status_read(&mut self) -> VReg {
        let flags = self.flags();
        let mut result = self.constant(0);
        for (source, destination) in [(0, 31), (8, 30), (16, 29), (24, 28)] {
            let bit = self.flag_bit(flags, source);
            let bit = self.shift(bit, Shift::Left, destination, Width::W32);
            result = self.ir.binary(Binary::Or, Width::W32, false, result, bit);
        }
        result
    }
    fn a32_status_write(&mut self, value: VReg, predicate: Option<VReg>) {
        let mut result = self.constant(0);
        for (source, destination) in [(31, 0), (30, 8), (29, 16), (28, 24)] {
            let bit = self.flag_bit(value, source);
            let bit = self.shift(bit, Shift::Left, destination, Width::W32);
            result = self.ir.binary(Binary::Or, Width::W32, false, result, bit);
        }
        if let Some(p) = predicate {
            let old = self.flags();
            result = self.ir.select(p, result, old);
        }
        self.write_home(Self::flags_offset(), result);
    }
    pub(super) fn a32_system(
        &mut self,
        value: System,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> bool {
        if matches!(value, System::ReadFpStatus(_) | System::WriteFpStatus(_)) {
            return false;
        }
        let predicate = self.predicate(decoded);
        match value {
            System::ReadCounter { low, high } => {
                let result = self.system_read(pc, false);
                let upper = self.shift(result, Shift::Right, 32, Width::X64);
                self.memory_write_a32(low, result, predicate, decoded, pc);
                if low != 15 {
                    self.memory_write_a32(high, upper, predicate, decoded, pc);
                }
            }
            System::ReadTls { rt, readonly } => {
                let offset = if readonly {
                    crate::x86_64::compiler::layout::registers(offset_of!(A64State, tpidrro_el0))
                } else {
                    super::super::super::a32::relative(offset_of!(GuestState, tpidr_el0))
                };
                let value = self.snapshots(&[offset])[0];
                if rt == 15 {
                    self.a32_status_write(value, predicate);
                } else {
                    self.write_a32(rt, value, predicate);
                }
            }
            System::WriteTls(rt) => {
                let offset = super::super::super::a32::relative(offset_of!(GuestState, tpidr_el0));
                let mut value = self.read_a32(rt, pc, decoded.mode());
                if let Some(p) = predicate {
                    let old = self.snapshots(&[offset])[0];
                    value = self.ir.select(p, value, old);
                }
                self.write_home(offset, value);
            }
            System::ReadStatus(rt) => {
                let mut value = self.a32_status_read();
                let q = self.snapshots(&[super::super::super::a32::q_offset()])[0];
                let q = self.shift(q, Shift::Left, 27, Width::W32);
                value = self.ir.binary(Binary::Or, Width::W32, false, value, q);
                if rt != 15 {
                    let ge = self.snapshots(&[super::super::super::a32::ge_offset()])[0];
                    let mask = self.constant(15);
                    let ge = self.ir.binary(Binary::And, Width::W32, false, ge, mask);
                    let ge = self.shift(ge, Shift::Left, 16, Width::W32);
                    value = self.ir.binary(Binary::Or, Width::W32, false, value, ge);
                }
                self.memory_write_a32(rt, value, predicate, decoded, pc);
            }
            System::WriteStatus(rt) => {
                let value = self.read_a32(rt, pc, decoded.mode());
                self.a32_status_write(value, predicate);
                let mut q = self.flag_bit(value, 27);
                let offset = super::super::super::a32::q_offset();
                if let Some(p) = predicate {
                    let old = self.snapshots(&[offset])[0];
                    q = self.ir.select(p, q, old);
                }
                self.write_home(offset, q);
            }
            _ => unreachable!(),
        }
        true
    }
}
