use super::{A64State, UnsupportedInstruction};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Logical {
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Not,
    Bsl,
    Bit,
    Bif,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum LaneSource {
    General(u8),
    Vector { register: u8, lane: u8 },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SimdInstruction {
    Duplicate {
        source: LaneSource,
        destination: u8,
        size: u8,
        q: bool,
        scalar: bool,
    },
    Insert {
        source: LaneSource,
        destination: u8,
        size: u8,
        lane: u8,
    },
    ToGeneral {
        source: u8,
        destination: u8,
        size: u8,
        lane: u8,
        signed: bool,
        x: bool,
    },
    Logical {
        operation: Logical,
        destination: u8,
        n: u8,
        m: u8,
        q: bool,
    },
    Arithmetic {
        subtract: bool,
        size: u8,
        destination: u8,
        n: u8,
        m: u8,
        q: bool,
    },
}

impl SimdInstruction {
    pub(crate) fn decode(word: u32) -> Result<Self, UnsupportedInstruction> {
        let destination = (word & 31) as u8;
        let n = ((word >> 5) & 31) as u8;
        let m = ((word >> 16) & 31) as u8;
        let q = word & (1 << 30) != 0;
        let operation = match word & 0xbfe0_fc00 {
            0x0e20_1c00 => Some(Logical::And),
            0x0e60_1c00 => Some(Logical::Bic),
            0x0ea0_1c00 => Some(Logical::Orr),
            0x0ee0_1c00 => Some(Logical::Orn),
            0x2e20_1c00 => Some(Logical::Eor),
            0x2e60_1c00 => Some(Logical::Bsl),
            0x2ea0_1c00 => Some(Logical::Bit),
            0x2ee0_1c00 => Some(Logical::Bif),
            _ if word & 0xbfff_fc00 == 0x2e20_5800 => Some(Logical::Not),
            _ => None,
        };
        if let Some(operation) = operation {
            return Ok(Self::Logical {
                operation,
                destination,
                n,
                m,
                q,
            });
        }
        let family = word & 0xbf20_fc00;
        if matches!(family, 0x0e20_8400 | 0x2e20_8400) {
            let size = ((word >> 22) & 3) as u8;
            if size == 3 && !q {
                return Err(UnsupportedInstruction(word));
            }
            return Ok(Self::Arithmetic {
                subtract: family == 0x2e20_8400,
                size,
                destination,
                n,
                m,
                q,
            });
        }
        let family = word & 0xbfe0_fc00;
        let scalar = word & 0xffe0_fc00 == 0x5e00_0400;
        let insert_vector = word & 0xffe0_8400 == 0x6e00_0400;
        if scalar
            || insert_vector
            || matches!(
                family,
                0x0e00_0400 | 0x0e00_0c00 | 0x0e00_1c00 | 0x0e00_2c00 | 0x0e00_3c00
            )
        {
            let imm5 = (word >> 16) & 31;
            // An imm5 of 16 is rejected, but the reserved zero decodes with size 0, matching the
            // recorded decodes.
            if imm5 == 16 {
                return Err(UnsupportedInstruction(word));
            }
            let size = if imm5 == 0 {
                0
            } else {
                imm5.trailing_zeros() as u8
            };
            let lane = (imm5 >> (size + 1)) as u8;
            if scalar {
                return Ok(Self::Duplicate {
                    source: LaneSource::Vector { register: n, lane },
                    destination,
                    size,
                    q: true,
                    scalar: true,
                });
            }
            if insert_vector {
                let imm4 = ((word >> 11) & 15) as u8;
                // Bits below the source element size are ignored by this encoding.
                return Ok(Self::Insert {
                    source: LaneSource::Vector {
                        register: n,
                        lane: imm4 >> size,
                    },
                    destination,
                    size,
                    lane,
                });
            }
            match family {
                0x0e00_0400 | 0x0e00_0c00 if q || size < 3 => {
                    let source = if family == 0x0e00_0c00 {
                        LaneSource::General(n)
                    } else {
                        LaneSource::Vector { register: n, lane }
                    };
                    return Ok(Self::Duplicate {
                        source,
                        destination,
                        size,
                        q,
                        scalar: false,
                    });
                }
                0x0e00_1c00 if q => {
                    return Ok(Self::Insert {
                        source: LaneSource::General(n),
                        destination,
                        size,
                        lane,
                    });
                }
                0x0e00_2c00 => {
                    return Ok(Self::ToGeneral {
                        source: n,
                        destination,
                        size,
                        lane,
                        signed: true,
                        x: q,
                    });
                }
                0x0e00_3c00 => {
                    return Ok(Self::ToGeneral {
                        source: n,
                        destination,
                        size,
                        lane,
                        signed: false,
                        x: q || size == 3,
                    });
                }
                _ => {}
            }
        }
        Err(UnsupportedInstruction(word))
    }

    pub(crate) fn execute(self, state: &mut A64State) {
        let (destination, q, result) = match self {
            Self::Duplicate {
                source,
                destination,
                size,
                q,
                scalar,
            } => {
                let value = source.extract(state, size);
                let bits = 8_u32 << size;
                let mut low = value;
                if !scalar {
                    for shift in (bits..64).step_by(bits as usize) {
                        low |= value << shift;
                    }
                }
                (destination, q && !scalar, [low, low])
            }
            Self::Insert {
                source,
                destination,
                size,
                lane,
            } => {
                let value = source.extract(state, size);
                let bits = 8_u32 << size;
                let shift = u32::from(lane) * bits;
                let mask = u64::MAX >> (64 - bits);
                let target = &mut state.v[usize::from(destination)][(shift / 64) as usize];
                *target = (*target & !(mask << (shift % 64))) | (value << (shift % 64));
                return;
            }
            Self::ToGeneral {
                source,
                destination,
                size,
                lane,
                signed,
                x,
            } => {
                if destination != 31 {
                    let mut value = LaneSource::Vector {
                        register: source,
                        lane,
                    }
                    .extract(state, size);
                    if signed {
                        let shift = 64 - (8_u32 << size);
                        value = ((value << shift) as i64 >> shift) as u64;
                    }
                    state.x[usize::from(destination)] = if x { value } else { value as u32 as u64 };
                }
                return;
            }
            Self::Logical {
                operation,
                destination,
                n,
                m,
                q,
            } => {
                // Snapshot all operands before an alias can overwrite one.
                let n = state.v[usize::from(n)];
                let m = state.v[usize::from(m)];
                let d = state.v[usize::from(destination)];
                let result = std::array::from_fn(|i| match operation {
                    Logical::And => n[i] & m[i],
                    Logical::Bic => n[i] & !m[i],
                    Logical::Orr => n[i] | m[i],
                    Logical::Orn => n[i] | !m[i],
                    Logical::Eor => n[i] ^ m[i],
                    Logical::Not => !n[i],
                    Logical::Bsl => (n[i] & d[i]) | (m[i] & !d[i]),
                    Logical::Bit => (n[i] & m[i]) | (d[i] & !m[i]),
                    Logical::Bif => (n[i] & !m[i]) | (d[i] & m[i]),
                });
                (destination, q, result)
            }
            Self::Arithmetic {
                subtract,
                size,
                destination,
                n,
                m,
                q,
            } => {
                let n = state.v[usize::from(n)];
                let m = state.v[usize::from(m)];
                let bits = 8_u32 << size;
                let mask = u64::MAX >> (64 - bits);
                let mut result = [0; 2];
                for i in 0..if q { 2 } else { 1 } {
                    for shift in (0..64).step_by(bits as usize) {
                        let left = (n[i] >> shift) & mask;
                        let right = (m[i] >> shift) & mask;
                        let lane = if subtract {
                            left.wrapping_sub(right)
                        } else {
                            left.wrapping_add(right)
                        };
                        result[i] |= (lane & mask) << shift;
                    }
                }
                (destination, q, result)
            }
        };
        state.v[usize::from(destination)] = [result[0], if q { result[1] } else { 0 }];
    }
}

impl LaneSource {
    fn extract(self, state: &A64State, size: u8) -> u64 {
        let bits = 8_u32 << size;
        let value = match self {
            Self::General(31) => 0,
            Self::General(register) => state.x[usize::from(register)],
            Self::Vector { register, lane } => {
                let shift = u32::from(lane) * bits;
                state.v[usize::from(register)][(shift / 64) as usize] >> (shift % 64)
            }
        };
        value & (u64::MAX >> (64 - bits))
    }
}
