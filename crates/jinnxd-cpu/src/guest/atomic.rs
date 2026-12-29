use super::{ExecutionMode, GuestState, SemanticFault, decode::Entry};
use jinnxd_memory::GuestMemory;
use std::sync::atomic::{Ordering, fence};

/// A 16-byte exclusive or ordered pair access that is not 16-byte aligned
/// raises an alignment fault. It stops before the access and the reservation
/// change, as an LSE access crossing its 16-byte region does. Narrower accesses
/// keep their host behaviour.
pub(crate) fn check_pair_alignment(pc: u64, address: u64, bytes: u8) -> Result<(), SemanticFault> {
    if bytes == 16 {
        super::atomic_rmw::check_alignment(pc, address, bytes)?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AtomicInstruction {
    pub(crate) base: u8,
    pub(crate) registers: [u8; 2],
    pub(crate) status: u8,
    pub(crate) bytes: u8,
    pub(crate) pair: bool,
    pub(crate) load: bool,
    pub(crate) exclusive: bool,
    /// A store-release, which a full fence follows on the host. x86 lets only a
    /// load pass an older store, and that fence keeps a later load-acquire
    /// behind the store-release, so a load-acquire needs no fence of its own.
    pub(crate) release: bool,
}
impl AtomicInstruction {
    pub(super) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<Self> {
        if !matches!(
            entry.factory,
            "OpCodeMemEx"
                | "OpCode32MemLdEx"
                | "OpCode32MemStEx"
                | "OpCodeT32MemLdEx"
                | "OpCodeT32MemStEx"
        ) {
            return None;
        }
        let name = entry.name;
        let load = name.starts_with("Ld");
        let exclusive = name.contains('x');
        let release = name.starts_with("Stl");
        let pair = if mode == ExecutionMode::A64 {
            name.ends_with('p')
        } else {
            name.ends_with('d')
        };
        let (registers, status, bytes) = if mode == ExecutionMode::A64 {
            (
                [(word & 31) as u8, ((word >> 10) & 31) as u8],
                ((word >> 16) & 31) as u8,
                (1u8 << (word >> 30)) * if pair { 2 } else { 1 },
            )
        } else {
            let bytes = if pair {
                8
            } else if name.ends_with('b') {
                1
            } else if name.ends_with('h') {
                2
            } else {
                4
            };
            if mode == ExecutionMode::Thumb {
                (
                    [((word >> 12) & 15) as u8, ((word >> 8) & 15) as u8],
                    (word & 15) as u8,
                    bytes,
                )
            } else if load {
                let rt = ((word >> 12) & 15) as u8;
                ([rt, rt | 1], (word & 15) as u8, bytes)
            } else {
                let rt = (word & 15) as u8;
                ([rt, rt | 1], ((word >> 12) & 15) as u8, bytes)
            }
        };
        Some(Self {
            base: ((word >> if mode == ExecutionMode::A64 { 5 } else { 16 })
                & if mode == ExecutionMode::A64 { 31 } else { 15 }) as u8,
            registers,
            status,
            bytes,
            pair,
            load,
            exclusive,
            release,
        })
    }
    pub(super) fn execute(
        self,
        state: &mut GuestState,
        memory: &dyn GuestMemory,
    ) -> Result<Option<u64>, SemanticFault> {
        let a32 = state.mode != ExecutionMode::A64;
        let address = if a32 {
            u64::from(state.read_r(self.base))
        } else if self.base == 31 {
            state.registers.sp
        } else {
            state.registers.x[usize::from(self.base)]
        };
        check_pair_alignment(state.pc, address, self.bytes)?;
        // Big-endian A32 exclusive pairs swap their words; exclusive and ordered
        // accesses never reverse bytes.
        let mut regs = self.registers;
        if a32 && self.pair && state.a32.big_endian {
            regs.swap(0, 1);
        }
        let read = |register| {
            if a32 {
                u64::from(state.read_r(register))
            } else if register == 31 {
                0
            } else {
                state.registers.x[usize::from(register)]
            }
        };
        let bits = self.bytes * 8;
        let mask = if self.bytes == 16 {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        };
        // Pair halves are whole registers: a W pair ORs the second register,
        // shifted to the upper word, over all 64 bits of the first.
        let value = if self.pair {
            (u128::from(read(regs[0])) | (u128::from(read(regs[1])) << (bits / 2))) & mask
        } else {
            u128::from(read(regs[0])) & mask
        };
        let mut target = None;
        let mut write = |state: &mut GuestState, register: u8, value: u64| {
            if a32 {
                state.write_r(register, value as u32);
                if register == 15 {
                    target = Some(state.pc);
                }
            } else if register != 31 {
                state.registers.x[usize::from(register)] = value;
            }
            a32 && register == 15
        };
        if self.load {
            let loaded = memory.atomic_read(address, self.bytes).map_err(|error| {
                SemanticFault::memory_access(memory, address, self.bytes, false, error)
            })? & mask;
            if self.exclusive {
                state.exclusive.reserve(address, a32, loaded);
            }
            if self.pair {
                let half = bits / 2;
                if !write(state, regs[0], (loaded & ((1u128 << half) - 1)) as u64) {
                    write(state, regs[1], (loaded >> half) as u64);
                }
            } else {
                write(state, regs[0], loaded as u64);
            }
        } else {
            if self.exclusive {
                let reserved = state.exclusive.consume(address, a32);
                // Complete the access before writing the status.
                if a32 && self.status == 15 {
                    write(state, self.status, 1);
                    return Ok(target);
                }
                let status = if reserved {
                    let expected = state.exclusive.value & mask;
                    let observed = memory
                        .compare_exchange(address, self.bytes, expected, value)
                        .map_err(|error| {
                            SemanticFault::memory_access(memory, address, self.bytes, true, error)
                        })?;
                    u64::from(observed != expected)
                } else {
                    1
                };
                write(state, self.status, status);
            } else {
                memory
                    .write(address, &value.to_le_bytes()[..usize::from(self.bytes)])
                    .map_err(|error| {
                        SemanticFault::memory_access(memory, address, self.bytes, true, error)
                    })?;
            }
            if self.release {
                fence(Ordering::SeqCst);
            }
        }
        Ok(target)
    }
}
