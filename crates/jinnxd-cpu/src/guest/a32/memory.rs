use super::super::{GuestState, SemanticFault, decode::Entry};
use super::alu::{Amount, Operand, operand};
use jinnxd_memory::GuestMemory;

#[derive(Clone, Copy, Debug)]
pub(crate) enum MemoryInstruction {
    Single {
        base: u8,
        registers: [u8; 2],
        operand: Operand,
        add: bool,
        index: bool,
        writeback: bool,
        bytes: u8,
        pair: bool,
        load: bool,
        signed: bool,
    },
    Multiple {
        base: u8,
        mask: u16,
        offset: i32,
        post_offset: i32,
        load: bool,
        first_base_store_defined: bool,
    },
    Table {
        base: u8,
        index: u8,
        halfword: bool,
    },
}
impl MemoryInstruction {
    pub(super) fn writes_pc(self) -> bool {
        match self {
            Self::Single {
                base,
                registers,
                writeback,
                pair,
                load,
                ..
            } => {
                base == 15 && writeback
                    || load && (registers[0] == 15 || pair && registers[1] == 15)
            }
            Self::Multiple {
                base,
                mask,
                post_offset,
                load,
                ..
            } => base == 15 && post_offset != 0 || load && mask & (1 << 15) != 0,
            Self::Table { .. } => true,
        }
    }

    pub(super) fn decode(word: u32, entry: &Entry) -> Option<Self> {
        if matches!(entry.name, "Tbb" | "Tbh") {
            return Some(Self::Table {
                base: ((word >> 16) & 15) as u8,
                index: (word & 15) as u8,
                halfword: entry.name == "Tbh",
            });
        }
        if matches!(
            entry.factory,
            "OpCode32MemMult" | "OpCodeT32MemMult" | "OpCodeT16MemStack" | "OpCodeT16MemMult"
        ) {
            let (base, mask, offset, post_offset) = match entry.factory {
                "OpCode32MemMult" | "OpCodeT32MemMult" => {
                    let mask = word as u16;
                    let size = mask.count_ones() as i32 * 4;
                    let up = word & (1 << 23) != 0;
                    let pre = word & (1 << 24) != 0;
                    (
                        ((word >> 16) & 15) as u8,
                        mask,
                        if up { 0 } else { -size } + if up == pre { 4 } else { 0 },
                        if word & (1 << 21) == 0 {
                            0
                        } else if up {
                            size
                        } else {
                            -size
                        },
                    )
                }
                "OpCodeT16MemStack" => {
                    let push = entry.name == "Push";
                    let mask = (word & 255) as u16
                        | (((word >> 8) & 1) << if push { 14 } else { 15 }) as u16;
                    let size = mask.count_ones() as i32 * 4;
                    (
                        13,
                        mask,
                        if push { -size } else { 0 },
                        if push { -size } else { size },
                    )
                }
                _ => {
                    let mask = (word & 255) as u16;
                    (
                        ((word >> 8) & 7) as u8,
                        mask,
                        0,
                        mask.count_ones() as i32 * 4,
                    )
                }
            };
            return Some(Self::Multiple {
                base,
                mask,
                offset,
                post_offset,
                load: matches!(entry.name, "Ldm" | "Pop"),
                first_base_store_defined: matches!(
                    entry.factory,
                    "OpCode32MemMult" | "OpCodeT16MemMult"
                ),
            });
        }
        let (load, signed, bytes, pair) = match entry.name {
            "Ldr" => (true, false, 4, false),
            "Ldrb" => (true, false, 1, false),
            "Ldrh" => (true, false, 2, false),
            "Ldrsb" => (true, true, 1, false),
            "Ldrsh" => (true, true, 2, false),
            "Ldrd" => (true, false, 4, true),
            "Str" => (false, false, 4, false),
            "Strb" => (false, false, 1, false),
            "Strh" => (false, false, 2, false),
            "Strd" => (false, false, 4, true),
            _ => return None,
        };
        let mut rt = ((word >> 12) & 15) as u8;
        let mut rt2 = rt | 1;
        let mut base = ((word >> 16) & 15) as u8;
        let mut add = word & (1 << 23) != 0;
        let mut index = word & (1 << 24) != 0;
        let mut writeback = !index || word & (1 << 21) != 0;
        let imm = |value| Operand::Immediate {
            value,
            rotated: false,
        };
        let offset = match entry.factory {
            "OpCode32MemImm" => imm(word & 4095),
            "OpCode32MemImm8" => imm((word & 15) | ((word >> 4) & 240)),
            "OpCode32MemReg" => Operand::Register((word & 15) as u8),
            "OpCode32MemRsImm" => Operand::Shift {
                register: (word & 15) as u8,
                kind: ((word >> 5) & 3) as u8,
                amount: Amount::Immediate(((word >> 7) & 31) as u8),
            },
            "OpCodeT32MemImm8" => {
                index = word & (1 << 10) != 0;
                add = word & (1 << 9) != 0;
                writeback = word & (1 << 8) != 0;
                imm(word & 255)
            }
            "OpCodeT32MemImm8D" => {
                rt2 = ((word >> 8) & 15) as u8;
                imm((word & 255) * 4)
            }
            "OpCodeT32MemImm12" => {
                index = true;
                writeback = false;
                add = true;
                imm(word & 4095)
            }
            "OpCodeT32MemRsImm" => {
                index = true;
                writeback = false;
                add = true;
                Operand::Shift {
                    register: (word & 15) as u8,
                    kind: 0,
                    amount: Amount::Immediate(((word >> 4) & 3) as u8),
                }
            }
            "OpCodeT16MemImm5" => {
                rt = (word & 7) as u8;
                base = ((word >> 3) & 7) as u8;
                index = true;
                add = true;
                writeback = false;
                imm(((word >> 6) & 31) * u32::from(bytes))
            }
            "OpCodeT16MemLit" | "OpCodeT16MemSp" => {
                rt = ((word >> 8) & 7) as u8;
                base = if entry.factory == "OpCodeT16MemLit" {
                    15
                } else {
                    13
                };
                index = true;
                add = true;
                writeback = false;
                imm((word & 255) * 4)
            }
            "OpCodeT16MemReg" => {
                rt = (word & 7) as u8;
                base = ((word >> 3) & 7) as u8;
                index = true;
                add = true;
                writeback = false;
                Operand::Register(((word >> 6) & 7) as u8)
            }
            _ => return None,
        };
        Some(Self::Single {
            base,
            registers: [rt, rt2],
            operand: offset,
            add,
            index,
            writeback,
            bytes,
            pair,
            load,
            signed,
        })
    }
    pub(super) fn execute(
        self,
        state: &mut GuestState,
        memory: &dyn GuestMemory,
    ) -> Result<Option<u64>, SemanticFault> {
        let mut next_pc = None;
        match self {
            Self::Single {
                base,
                registers,
                operand: offset,
                add,
                index,
                writeback,
                bytes,
                pair,
                load,
                signed,
            } => {
                let n = state.read_r(base) & if base == 15 { !3 } else { u32::MAX };
                let m = operand(offset, state).0;
                let adjusted = if add {
                    n.wrapping_add(m)
                } else {
                    n.wrapping_sub(m)
                };
                let deferred = base != 15
                    && registers[0] != base
                    && (!pair || (registers[1] != base && !registers.contains(&15)));
                // Unpredictable base/destination aliases take these effects, matching the recorded
                // runs.
                if writeback && !deferred {
                    state.write_r(base, adjusted);
                    if base == 15 {
                        return Ok(Some(state.pc));
                    }
                }
                let address = if index { adjusted } else { n };
                for access in 0u8..if pair { 2 } else { 1 } {
                    let rt = registers[usize::from(access)];
                    let address = address.wrapping_add(u32::from(access) * u32::from(bytes));
                    transfer(
                        memory,
                        state,
                        address,
                        rt,
                        Transfer {
                            width: bytes,
                            load,
                            signed,
                        },
                    )?;
                    if load && rt == 15 {
                        if writeback && deferred {
                            state.write_r(base, adjusted);
                        }
                        // A load to PC exits at this first PC destination.
                        return Ok(Some(state.pc));
                    }
                }
                if writeback && deferred {
                    state.write_r(base, adjusted);
                }
            }
            Self::Multiple {
                base,
                mask,
                offset,
                post_offset,
                load,
                first_base_store_defined,
            } => {
                let n = state.read_r(base);
                let address = n.wrapping_add_signed(offset);
                let deferred = base != 15
                    && (mask & (1 << base) == 0
                        || (!load
                            && first_base_store_defined
                            && mask.trailing_zeros() == u32::from(base)));
                if !deferred && load && post_offset != 0 && (base != 15 || mask & (1 << 15) == 0) {
                    state.write_r(base, n.wrapping_add_signed(post_offset));
                    if base == 15 {
                        return Ok(Some(state.pc));
                    }
                }
                let mut completed = 0u8;
                for register in 0..16 {
                    if mask & (1 << register) == 0 {
                        continue;
                    }
                    transfer(
                        memory,
                        state,
                        address.wrapping_add(u32::from(completed) * 4),
                        register,
                        Transfer {
                            width: 4,
                            load,
                            signed: false,
                        },
                    )?;
                    if load && register == 15 {
                        next_pc = Some(state.pc);
                    }
                    if !deferred && !load && completed == 0 && post_offset != 0 {
                        state.write_r(base, n.wrapping_add_signed(post_offset));
                        if base == 15 {
                            return Ok(Some(state.pc));
                        }
                    }
                    completed += 1;
                }
                if deferred && post_offset != 0 {
                    state.write_r(base, n.wrapping_add_signed(post_offset));
                }
            }
            Self::Table {
                base,
                index,
                halfword,
            } => {
                let address = state
                    .read_r(base)
                    .wrapping_add(state.read_r(index) << u32::from(halfword));
                let mut bytes = [0; 2];
                let width: u8 = if halfword { 2 } else { 1 };
                memory
                    .read(u64::from(address), &mut bytes[..usize::from(width)])
                    .map_err(|error| {
                        SemanticFault::memory_access(
                            memory,
                            u64::from(address),
                            width,
                            false,
                            error,
                        )
                    })?;
                if state.a32.big_endian {
                    bytes[..usize::from(width)].reverse();
                }
                next_pc = Some(u64::from(
                    state
                        .read_r(15)
                        .wrapping_add(u32::from(u16::from_le_bytes(bytes)) * 2),
                ));
            }
        }
        Ok(next_pc)
    }
}
struct Transfer {
    width: u8,
    load: bool,
    signed: bool,
}
fn transfer(
    memory: &dyn GuestMemory,
    state: &mut GuestState,
    address: u32,
    register: u8,
    transfer: Transfer,
) -> Result<(), SemanticFault> {
    let Transfer {
        width,
        load,
        signed,
    } = transfer;
    let mut bytes = state.read_r(register).to_le_bytes();
    if !load && state.a32.big_endian {
        bytes[..usize::from(width)].reverse();
    }
    let result = if load {
        bytes.fill(0);
        memory.read(u64::from(address), &mut bytes[..usize::from(width)])
    } else {
        memory.write(u64::from(address), &bytes[..usize::from(width)])
    };
    result.map_err(|error| {
        SemanticFault::memory_access(memory, u64::from(address), width, !load, error)
    })?;
    if load {
        if state.a32.big_endian {
            bytes[..usize::from(width)].reverse();
        }
        let value = u32::from_le_bytes(bytes);
        // A signed load to PC (unpredictable) is not sign-extended.
        state.write_r(
            register,
            if signed && register != 15 {
                match width {
                    1 => value as i8 as i32 as u32,
                    2 => value as i16 as i32 as u32,
                    _ => value,
                }
            } else {
                value
            },
        );
    }
    Ok(())
}
