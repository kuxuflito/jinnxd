use super::{DecodeError, GuestEvent, GuestState, SemanticFault, SystemRegisters};
use crate::a64::{FPSR_MASK, Nzcv};
use jinnxd_memory::GuestMemory;

/// DCZID_EL0 block size, as log2 of the word count.
const DCZ_SIZE_LOG2: u32 = 4;
/// Bytes DC ZVA stores and IC IVAU invalidates from the register address.
pub const DCZ_SIZE_IN_BYTES: u64 = 4 << DCZ_SIZE_LOG2;

/// The system register id of PMUSERENR_EL0, which EL0 reads but does not write.
pub(crate) const PMUSERENR_EL0: u16 = 0xdcf0;

/// Whether `word` accesses a performance monitor register that traps at EL0 while
/// PMUSERENR_EL0.EN is zero, as user processes under Horizon run: PMCR to PMXEVCNTR (CRn 9,
/// CRm 12 and 13), PMOVSSET, the event counters and types (CRn 14, CRm 8 to 15), and a write of
/// PMUSERENR_EL0.
pub(super) fn pmu_traps_at_el0(word: u32) -> bool {
    let id = ((word >> 5) & 0xffff) as u16;
    let write = word & (1 << 21) == 0;
    matches!(id, 0xdce0..=0xdcea | 0xdcf3 | 0xdf40..=0xdf7f) || (id == PMUSERENR_EL0 && write)
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SystemInstruction {
    Register { id: u16, register: u8, write: bool },
    Cache { id: u16, register: u8 },
}
impl SystemInstruction {
    pub(super) fn decode(word: u32) -> Result<Self, DecodeError> {
        let id = ((word >> 5) & 0xffff) as u16;
        let register = (word & 31) as u8;
        if word & 0xfff8_0000 == 0xd508_0000 {
            return Ok(Self::Cache { id, register });
        }
        let write = word & (1 << 21) == 0;
        let supported = if write {
            matches!(id, 0xda10 | 0xda20 | 0xda21 | 0xde82 | 0xde85)
        } else {
            matches!(
                id,
                0xd801
                    | 0xd807
                    | PMUSERENR_EL0
                    | 0xda10
                    | 0xda20
                    | 0xda21
                    | 0xde82
                    | 0xde83
                    | 0xde85
                    | 0xdf00
                    | 0xdf01
                    | 0xdf02
            )
        };
        if !supported {
            return Err(DecodeError::NotImplemented { word });
        }
        Ok(Self::Register {
            id,
            register,
            write,
        })
    }
    pub(super) fn execute(
        self,
        state: &mut GuestState,
        memory: &dyn GuestMemory,
        system: SystemRegisters,
        features: super::GuestFeatures,
    ) -> Result<Option<GuestEvent>, SemanticFault> {
        match self {
            Self::Register {
                id,
                register,
                write,
            } => {
                if write {
                    let value = if register == 31 {
                        0
                    } else {
                        state.registers.x[usize::from(register)]
                    };
                    match id {
                        0xda10 => state.registers.set_nzcv(Nzcv::from_bits(value as u32)),
                        0xda20 => state
                            .registers
                            .set_fpcr(value as u32 & features.fpcr_mask()),
                        0xda21 => state.registers.fpsr = value as u32 & FPSR_MASK,
                        0xde82 => state.tpidr_el0 = value,
                        0xde85 => state.tpidr2_el0 = value,
                        _ => unreachable!(),
                    }
                } else {
                    let value = match id {
                        0xd801 => 0x8444_c004,
                        0xd807 => 4,
                        // User access to the performance monitors is off.
                        PMUSERENR_EL0 => 0,
                        0xda10 => u64::from(state.registers.nzcv().bits()),
                        0xda20 => u64::from(state.registers.fpcr() & features.fpcr_mask()),
                        0xda21 => u64::from(state.registers.fpsr & FPSR_MASK),
                        0xde82 => state.tpidr_el0,
                        0xde83 => state.registers.tpidrro_el0,
                        0xde85 => state.tpidr2_el0,
                        0xdf00 => system.frequency,
                        0xdf01 | 0xdf02 => system.counter,
                        _ => unreachable!(),
                    };
                    if register != 31 {
                        state.registers.x[usize::from(register)] = value;
                    }
                }
            }
            Self::Cache { id, register } => {
                let target = if register == 31 && id == 0x5ba9 {
                    // IC IVAU reads register 31 as SP rather than XZR, matching the recorded runs.
                    state.registers.sp
                } else if register == 31 {
                    0
                } else {
                    state.registers.x[usize::from(register)]
                };
                if id == 0x5ba1 {
                    for index in 0..DCZ_SIZE_IN_BYTES / 8 {
                        let address = target.wrapping_add(index * 8);
                        memory.write(address, &[0; 8]).map_err(|error| {
                            SemanticFault::memory_access(memory, address, 8, true, error)
                        })?;
                    }
                } else if id == 0x5ba9 {
                    return Ok(Some(GuestEvent::InvalidateCacheLine { address: target }));
                }
            }
        }
        Ok(None)
    }
}
