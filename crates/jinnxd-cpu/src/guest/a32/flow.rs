use super::super::{ExecutionMode, GuestState, decode::Entry};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Flow {
    Direct {
        offset: i32,
        link: bool,
        exchange: bool,
        aligned: bool,
    },
    Register {
        register: u8,
        link: bool,
    },
    Compare {
        offset: u32,
        register: u8,
        nonzero: bool,
    },
    It(u8),
    Adr {
        destination: u8,
        offset: u32,
    },
}
impl Flow {
    pub(super) fn decode(word: u32, entry: &Entry) -> Option<Self> {
        let name = entry.name;
        if name == "It" {
            return Some(Self::It(word as u8));
        }
        if name == "Adr" {
            return Some(Self::Adr {
                destination: ((word >> 8) & 7) as u8,
                offset: (word & 255) * 4,
            });
        }
        if matches!(name, "Cbz" | "Cbnz") {
            return Some(Self::Compare {
                offset: ((word >> 2) & 0x3e) | ((word >> 3) & 0x40),
                register: (word & 7) as u8,
                nonzero: name == "Cbnz",
            });
        }
        if !matches!(name, "B" | "Bl" | "Blx" | "Bx") {
            return None;
        }
        if matches!(entry.factory, "OpCode32BReg" | "OpCodeT16BReg") {
            return Some(Self::Register {
                register: if entry.factory == "OpCode32BReg" {
                    (word & 15) as u8
                } else {
                    ((word >> 3) & 15) as u8
                },
                link: name == "Blx",
            });
        }
        let (offset, aligned) = match entry.factory {
            "OpCode32BImm" => {
                let offset = (word << 8) as i32 >> 6;
                (
                    if word >> 28 == 15 {
                        offset | ((word >> 23) & 2) as i32
                    } else {
                        offset
                    },
                    word >> 28 != 15,
                )
            }
            "OpCodeT16BImm8" => ((word << 24) as i32 >> 23, false),
            "OpCodeT16BImm11" => ((word << 21) as i32 >> 20, false),
            "OpCodeT32BImm20" => {
                let value = (word & 0x7ff)
                    | ((word >> 5) & 0x1f800)
                    | ((word << 4) & 0x20000)
                    | ((word << 7) & 0x40000)
                    | ((word >> 7) & 0x80000);
                // S:J2:J1:imm6:imm11, sign-extended and doubled.
                ((value << 13) as i32 >> 12, false)
            }
            "OpCodeT32BImm24" => {
                let s = (word >> 26) & 1;
                let i1 = ((word >> 13) & 1) ^ s ^ 1;
                let i2 = ((word >> 11) & 1) ^ s ^ 1;
                let value =
                    (word & 0x7ff) | ((word >> 5) & 0x1ff800) | (i2 << 21) | (i1 << 22) | (s << 23);
                ((value << 8) as i32 >> 7, name == "Blx")
            }
            _ => return None,
        };
        Some(Self::Direct {
            offset,
            link: name != "B",
            exchange: name == "Blx",
            aligned,
        })
    }
    pub(super) fn execute(self, state: &mut GuestState) -> Option<u64> {
        let pc = state.read_r(15);
        match self {
            Self::It(it) => {
                state.a32.it = it;
                None
            }
            Self::Adr {
                destination,
                offset,
            } => {
                state.write_r(destination, (pc & !3).wrapping_add(offset));
                None
            }
            Self::Direct {
                offset,
                link,
                exchange,
                aligned,
            } => {
                let base = if aligned { pc & !3 } else { pc };
                let target = i64::from(base) + i64::from(offset);
                if link {
                    state.write_r(
                        14,
                        if state.mode == ExecutionMode::Thumb {
                            pc | 1
                        } else {
                            pc.wrapping_sub(4)
                        },
                    );
                }
                if exchange {
                    state.mode = if state.mode == ExecutionMode::Thumb {
                        ExecutionMode::Arm
                    } else {
                        ExecutionMode::Thumb
                    };
                }
                Some(target as u64)
            }
            Self::Register { register, link } => {
                let target = state.read_r(register);
                if link {
                    state.write_r(
                        14,
                        if state.mode == ExecutionMode::Thumb {
                            pc.wrapping_sub(2) | 1
                        } else {
                            pc.wrapping_sub(4)
                        },
                    );
                }
                state.write_r(15, target);
                Some(state.pc)
            }
            Self::Compare {
                offset,
                register,
                nonzero,
            } => {
                if (state.read_r(register) != 0) == nonzero {
                    Some(i64::from((pc as i32).wrapping_add(offset as i32)) as u64)
                } else {
                    None
                }
            }
        }
    }
}
