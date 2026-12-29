//! Validated ordinary register memory operands for checked native dispatch.

use super::UnsupportedInstruction;

/// Bytes covered by one memory-tagging allocation tag.
pub(crate) const TAG_GRANULE: i64 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    Store,
    LoadZero,
    LoadSigned32,
    LoadSigned64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisterBank {
    Integer,
    Vector,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Index {
    Offset,
    Pre,
    Post,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Address {
    Immediate {
        base: u8,
        offset: i64,
        mode: Index,
    },
    Register {
        base: u8,
        index: u8,
        extension: u8,
        shift: u8,
    },
    Literal(i64),
}

/// Fields are private to decoding and emission; no unchecked guest operand can
/// reach a native register index or shift. Structure, ordered/atomic and
/// prefetch operations use their separate shared semantic forms.
///
/// An integer store of 16-byte elements always stores XZR: only STZ2G
/// decodes to one, and emitters rely on its elements being zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadStore {
    transfer: Transfer,
    address: Address,
    registers: [u8; 2],
    count: u8,
    size: u8,
    bank: RegisterBank,
}

impl LoadStore {
    pub(crate) fn decode_raw(word: u32) -> Result<Self, UnsupportedInstruction> {
        let invalid = UnsupportedInstruction(word);
        let rt = (word & 31) as u8;
        let base = ((word >> 5) & 31) as u8;
        let size = (word >> 30) as u8;
        if word & (1 << 26) != 0 {
            let pair = word & 0x3e00_0000 == 0x2c00_0000;
            let literal = word & 0x3f00_0000 == 0x1c00_0000;
            let size = if pair || literal {
                size + 2
            } else {
                size | ((word >> 21) & 4) as u8
            };
            if size > 4 {
                return Err(invalid);
            }
            let address = if literal {
                Address::Literal(i64::from((word << 8) as i32 >> 13) * 4)
            } else if pair {
                Address::Immediate {
                    base,
                    offset: i64::from((word << 10) as i32 >> 25) * (1 << size),
                    mode: index((word >> 23) & 3),
                }
            } else if word & 0x3f00_0000 == 0x3d00_0000 {
                Address::Immediate {
                    base,
                    offset: i64::from((word >> 10) & 4095) << size,
                    mode: Index::Offset,
                }
            } else if word & 0x3f20_0000 == 0x3c00_0000 {
                Address::Immediate {
                    base,
                    offset: i64::from((word << 11) as i32 >> 23),
                    mode: index((word >> 10) & 3),
                }
            } else if word & 0x3f20_0c00 == 0x3c20_0800 {
                let extension = ((word >> 13) & 7) as u8;
                if !matches!(extension, 2 | 3 | 6 | 7) {
                    return Err(invalid);
                }
                Address::Register {
                    base,
                    index: ((word >> 16) & 31) as u8,
                    extension,
                    shift: if word & (1 << 12) != 0 { size } else { 0 },
                }
            } else {
                return Err(invalid);
            };
            return Ok(Self {
                transfer: if !literal && word & (1 << 22) == 0 {
                    Transfer::Store
                } else {
                    Transfer::LoadZero
                },
                address,
                registers: [rt, if pair { ((word >> 10) & 31) as u8 } else { 31 }],
                count: if pair { 2 } else { 1 },
                size,
                bank: RegisterBank::Vector,
            });
        }
        let (address, transfer, size, count) = if word & 0xff20_0400 == 0xf820_0400 {
            // LDRAA and LDRAB: with the keys disabled the base is not authenticated, leaving a
            // doubleword load at the base plus S:imm9 scaled by 8, written back when W = 1.
            let field = ((word >> 13) & 0x200) | ((word >> 12) & 0x1ff);
            (
                Address::Immediate {
                    base,
                    offset: i64::from((field << 22) as i32 >> 22) * 8,
                    mode: if word & (1 << 11) != 0 {
                        Index::Pre
                    } else {
                        Index::Offset
                    },
                },
                Transfer::LoadZero,
                3,
                1,
            )
        } else if word & 0x3f00_0000 == 0x1800_0000 {
            let (size, transfer) = match size {
                0 => (2, Transfer::LoadZero),
                1 => (3, Transfer::LoadZero),
                2 => (2, Transfer::LoadSigned64),
                _ => return Err(invalid),
            };
            (
                Address::Literal(i64::from((word << 8) as i32 >> 13) * 4),
                transfer,
                size,
                1,
            )
        } else if word & 0x3e00_0000 == 0x2800_0000 {
            let load = word & (1 << 22) != 0;
            let mode = (word >> 23) & 3;
            let transfer = match (size, load, mode) {
                (0 | 2, false, _) => Transfer::Store,
                (0 | 2, true, _) => Transfer::LoadZero,
                (1, true, _) => Transfer::LoadSigned64,
                _ => return Err(invalid),
            };
            let size = if size == 2 { 3 } else { 2 };
            let offset = i64::from((word << 10) as i32 >> 25) * (1 << size);
            (
                Address::Immediate {
                    base,
                    offset,
                    mode: index(mode),
                },
                transfer,
                size,
                2,
            )
        } else {
            let opc = (word >> 22) & 3;
            let transfer = match (opc, size) {
                (0, _) => Transfer::Store,
                (1, _) => Transfer::LoadZero,
                (2, 0..=2) => Transfer::LoadSigned64,
                (3, 0..=1) => Transfer::LoadSigned32,
                _ => return Err(invalid),
            };
            let address = if word & 0x3f00_0000 == 0x3900_0000 {
                Address::Immediate {
                    base,
                    offset: i64::from((word >> 10) & 4095) << size,
                    mode: Index::Offset,
                }
            } else if word & 0x3f20_0000 == 0x3800_0000 {
                Address::Immediate {
                    base,
                    offset: i64::from((word << 11) as i32 >> 23),
                    mode: index((word >> 10) & 3),
                }
            } else if word & 0x3f20_0c00 == 0x3820_0800 {
                let extension = ((word >> 13) & 7) as u8;
                Address::Register {
                    base,
                    index: ((word >> 16) & 31) as u8,
                    extension,
                    shift: if word & (1 << 12) != 0 { size } else { 0 },
                }
            } else {
                return Err(invalid);
            };
            (address, transfer, size, 1)
        };
        Ok(Self {
            transfer,
            address,
            registers: [
                rt,
                if count == 2 {
                    ((word >> 10) & 31) as u8
                } else {
                    31
                },
            ],
            count,
            size,
            bank: RegisterBank::Integer,
        })
    }

    /// Decodes the memory-tagging stores that write data with allocation tags
    /// taken as 0: STGP stores its pair, and STZG and STZ2G zero one or two
    /// 16-byte granules. The address is the base plus a signed offset scaled by
    /// 16, written back in the pre- and post-index forms.
    pub(crate) fn decode_tag(word: u32) -> Result<Self, UnsupportedInstruction> {
        let base = ((word >> 5) & 31) as u8;
        let (offset, mode, registers, size) = if word & 0xfe40_0000 == 0x6800_0000 {
            let offset = i64::from((word << 10) as i32 >> 25);
            let registers = [(word & 31) as u8, ((word >> 10) & 31) as u8];
            (offset, (word >> 23) & 3, registers, 3)
        } else if word & 0xff60_0000 == 0xd960_0000 {
            let offset = i64::from((word << 11) as i32 >> 23);
            let size = if word & (1 << 23) == 0 { 3 } else { 4 };
            (offset, (word >> 10) & 3, [31, 31], size)
        } else {
            return Err(UnsupportedInstruction(word));
        };
        if mode == 0 {
            return Err(UnsupportedInstruction(word));
        }
        Ok(Self {
            transfer: Transfer::Store,
            address: Address::Immediate {
                base,
                offset: offset * TAG_GRANULE,
                mode: index(mode),
            },
            registers,
            count: 2,
            size,
            bank: RegisterBank::Integer,
        })
    }

    pub fn transfer(self) -> Transfer {
        self.transfer
    }
    pub fn address(self) -> Address {
        self.address
    }
    pub fn registers(self) -> [u8; 2] {
        self.registers
    }
    pub fn count(self) -> u8 {
        self.count
    }

    pub fn bytes(self) -> u8 {
        1 << self.size
    }
    pub fn bank(self) -> RegisterBank {
        self.bank
    }
}

fn index(mode: u32) -> Index {
    match mode {
        1 => Index::Post,
        3 => Index::Pre,
        _ => Index::Offset,
    }
}

#[cfg(test)]
mod tests;
