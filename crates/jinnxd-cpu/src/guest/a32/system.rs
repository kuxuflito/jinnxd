use super::super::{DecodeError, GuestState, SystemRegisters, decode::Entry};
use crate::a64::{FPCR_MASK, FPSR_MASK, Nzcv};

#[derive(Clone, Copy, Debug)]
pub(crate) enum System {
    ReadTls { rt: u8, readonly: bool },
    WriteTls(u8),
    ReadCounter { low: u8, high: u8 },
    ReadStatus(u8),
    WriteStatus(u8),
    ReadFpStatus(u8),
    WriteFpStatus(u8),
}

pub(in crate::guest) fn undefined(entry: &Entry, raw: u32) -> bool {
    match entry.name {
        "Mcr" | "Mrc" => (raw >> 8) & 15 != 15 || (raw >> 21) & 7 != 0,
        "Mrrc" => (raw >> 8) & 15 != 15,
        _ => false,
    }
}

/// Whether an MCR writes CP15DMB, the data memory barrier from before DMB. The
/// value written is ignored.
pub(in crate::guest) fn is_data_memory_barrier(raw: u32) -> bool {
    let (crn, crm, opc2) = ((raw >> 16) & 15, raw & 15, (raw >> 5) & 7);
    (crn, crm, opc2) == (7, 10, 5)
}

impl System {
    pub(super) fn decode(raw: u32, entry: &Entry) -> Option<Result<Self, DecodeError>> {
        let rt = ((raw >> 12) & 15) as u8;
        let crn = ((raw >> 16) & 15) as u8;
        let crm = raw & 15;
        let opc2 = (raw >> 5) & 7;
        let value = match entry.name {
            "Mrc" if crn == 13 && crm == 0 && matches!(opc2, 2 | 3) => Self::ReadTls {
                rt,
                readonly: opc2 == 3,
            },
            "Mcr" if crn == 13 && crm == 0 && opc2 == 2 => Self::WriteTls(rt),
            "Mrrc" if crm == 14 && (raw >> 4) & 15 == 0 => Self::ReadCounter { low: rt, high: crn },
            "Mrs" if raw & (1 << 22) == 0 => Self::ReadStatus(rt),
            "Msr" if raw & (1 << 22) == 0 && crn == 8 => Self::WriteStatus((raw & 15) as u8),
            "Vmrs" if crn == 1 => Self::ReadFpStatus(rt),
            "Vmsr" if crn == 1 => Self::WriteFpStatus(rt),
            "Mrc" | "Mcr" | "Mrrc" | "Mrs" | "Msr" | "Vmrs" | "Vmsr" => {
                return Some(Err(DecodeError::NotImplemented { word: raw }));
            }
            _ => return None,
        };
        Some(Ok(value))
    }

    pub(super) fn execute(self, state: &mut GuestState, system: SystemRegisters) -> Option<u64> {
        let pc = state.pc;
        match self {
            Self::ReadTls { rt, readonly } => {
                let value = if readonly {
                    state.registers.tpidrro_el0
                } else {
                    state.tpidr_el0
                } as u32;
                if rt == 15 {
                    state.registers.set_nzcv(Nzcv::from_bits(value));
                } else {
                    state.write_r(rt, value);
                }
            }
            Self::WriteTls(rt) => state.tpidr_el0 = u64::from(state.read_r(rt)),
            Self::ReadCounter { low, high } => {
                state.write_r(low, system.counter as u32);
                // A PC low register exits before the high register is written.
                if low != 15 {
                    state.write_r(high, (system.counter >> 32) as u32);
                }
            }
            Self::ReadStatus(rt) => {
                let ge = if rt == 15 {
                    0
                } else {
                    u32::from(state.a32.ge & 15) << 16
                };
                // User-mode control fields are UNKNOWN and read as zero. The unpredictable Rd = PC
                // form also reads GE as zero and exits to the written PC.
                state.write_r(
                    rt,
                    state.registers.nzcv().bits() | (u32::from(state.a32.q) << 27) | ge,
                );
            }
            Self::WriteStatus(rn) => {
                let value = state.read_r(rn);
                state.registers.set_nzcv(Nzcv::from_bits(value));
                state.a32.q = value & (1 << 27) != 0;
            }
            Self::ReadFpStatus(15) => state.registers.set_nzcv(state.a32.fp_nzcv),
            Self::ReadFpStatus(rt) => state.write_r(
                rt,
                state.registers.fpcr() | state.registers.fpsr | state.a32.fp_nzcv.bits(),
            ),
            Self::WriteFpStatus(rt) => {
                let value = state.read_r(rt);
                state.registers.set_fpcr(value & FPCR_MASK);
                state.registers.fpsr = value & (FPSR_MASK & 0x0fff_ffff);
                state.a32.fp_nzcv = Nzcv::from_bits(value);
            }
        }
        (state.pc != pc).then_some(state.pc)
    }
}
