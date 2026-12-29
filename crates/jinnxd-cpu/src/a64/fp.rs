use super::{A64State, UnsupportedInstruction};

pub(crate) const FPCR_MASK: u32 = 0x07c0_9f00;
pub(crate) const FPSR_MASK: u32 = 0xf800_009f;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Sign {
    Preserve,
    Clear,
    Toggle,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum FpInstruction {
    Scalar {
        source: u8,
        destination: u8,
        double: bool,
        sign: Sign,
    },
    Immediate {
        destination: u8,
        bits: u64,
    },
    ToInteger {
        source: u8,
        destination: u8,
        double: bool,
        high: bool,
    },
    FromInteger {
        source: u8,
        destination: u8,
        double: bool,
        high: bool,
    },
    System {
        register: u8,
        status: bool,
        write: bool,
        mask: u32,
    },
}

impl FpInstruction {
    pub(crate) fn decode(word: u32) -> Result<Self, UnsupportedInstruction> {
        let source = ((word >> 5) & 31) as u8;
        let destination = (word & 31) as u8;
        let double = word & (1 << 22) != 0;
        let scalar = match word & 0xffbf_fc00 {
            0x1e20_4000 => Some(Sign::Preserve),
            0x1e20_c000 => Some(Sign::Clear),
            0x1e21_4000 => Some(Sign::Toggle),
            _ => None,
        };
        if let Some(sign) = scalar {
            return Ok(Self::Scalar {
                source,
                destination,
                double,
                sign,
            });
        }
        if word & 0xffa0_1fe0 == 0x1e20_1000 {
            return Ok(Self::Immediate {
                destination,
                bits: expand_immediate(u64::from((word >> 13) & 255), double),
            });
        }

        match word & 0xffff_fc00 {
            0x1e26_0000 | 0x9e66_0000 => {
                return Ok(Self::ToInteger {
                    source,
                    destination,
                    double,
                    high: false,
                });
            }
            0x1e27_0000 | 0x9e67_0000 => {
                return Ok(Self::FromInteger {
                    source,
                    destination,
                    double,
                    high: false,
                });
            }
            0x9eae_0000 => {
                return Ok(Self::ToInteger {
                    source,
                    destination,
                    double: true,
                    high: true,
                });
            }
            0x9eaf_0000 => {
                return Ok(Self::FromInteger {
                    source,
                    destination,
                    double: true,
                    high: true,
                });
            }
            _ => {}
        }
        match word & 0xffff_ffe0 {
            0xd53b_4400 | 0xd53b_4420 | 0xd51b_4400 | 0xd51b_4420 => Ok(Self::System {
                register: destination,
                status: word & 32 != 0,
                write: word & (1 << 21) == 0,
                mask: if word & 32 != 0 { FPSR_MASK } else { FPCR_MASK },
            }),
            _ => Err(UnsupportedInstruction(word)),
        }
    }

    pub(crate) fn execute(self, state: &mut A64State) {
        match self {
            Self::Scalar {
                source,
                destination,
                double,
                sign,
            } => {
                let mut bits = state.v[usize::from(source)][0];
                let sign_bit = 1 << if double { 63 } else { 31 };
                match sign {
                    Sign::Preserve => {}
                    Sign::Clear => bits &= !sign_bit,
                    Sign::Toggle => bits ^= sign_bit,
                }
                state.v[usize::from(destination)] =
                    [if double { bits } else { bits & 0xffff_ffff }, 0];
            }
            Self::Immediate { destination, bits } => state.v[usize::from(destination)] = [bits, 0],
            Self::ToInteger {
                source,
                destination,
                double,
                high,
            } => {
                if destination != 31 {
                    let bits = state.v[usize::from(source)][usize::from(high)];
                    state.x[usize::from(destination)] =
                        if double { bits } else { bits & 0xffff_ffff };
                }
            }
            Self::FromInteger {
                source,
                destination,
                double,
                high,
            } => {
                let bits = if source == 31 {
                    0
                } else {
                    state.x[usize::from(source)]
                };
                if high {
                    state.v[usize::from(destination)][1] = bits;
                } else {
                    state.v[usize::from(destination)] =
                        [if double { bits } else { bits & 0xffff_ffff }, 0];
                }
            }
            Self::System {
                register,
                status,
                write,
                mask,
            } => {
                if write {
                    let value = if register == 31 {
                        0
                    } else {
                        state.x[usize::from(register)] as u32 & mask
                    };
                    if status {
                        state.fpsr = value;
                    } else {
                        state.set_fpcr(value);
                    }
                } else if register != 31 {
                    let value = if status { state.fpsr } else { state.fpcr() };
                    state.x[usize::from(register)] = u64::from(value & mask);
                }
            }
        }
    }
}

/// Expand the 8-bit scalar/vector FP immediate encoding into raw IEEE bits.
pub(crate) fn expand_immediate(value: u64, double: bool) -> u64 {
    let fraction = if double { 52 } else { 23 };
    let exponent = if double { 11 } else { 8 };
    let b = (value >> 6) & 1;
    ((value >> 7) << (fraction + exponent))
        | ((((!b & 1) << (exponent - 1))
            | ((b * ((1 << (exponent - 3)) - 1)) << 2)
            | ((value >> 4) & 3))
            << fraction)
        | ((value & 15) << (fraction - 4))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decoded_operands_and_immediates_match_the_recorded_decodes() {
        for line in crate::test_fixture("a64-fp-decode.tsv").lines() {
            let fields: Vec<_> = line.split('\t').collect();
            let word = u32::from_str_radix(fields[0], 16).unwrap();
            let Ok(instruction) = FpInstruction::decode(word) else {
                continue;
            };
            match instruction {
                FpInstruction::Scalar {
                    source,
                    destination,
                    double,
                    sign,
                } => {
                    assert_eq!(
                        fields[1],
                        match sign {
                            Sign::Preserve => "Fmov_S",
                            Sign::Clear => "Fabs_S",
                            Sign::Toggle => "Fneg_S",
                        }
                    );
                    assert_eq!(fields[2], if double { "1" } else { "0" });
                    assert_eq!(source, fields[3].parse().unwrap());
                    assert_eq!(destination, fields[4].parse().unwrap());
                }
                FpInstruction::Immediate { destination, bits } => {
                    assert_eq!(fields[1], "Fmov_Si");
                    assert_eq!(destination, fields[4].parse().unwrap());
                    assert_eq!(bits, u64::from_str_radix(fields[5], 16).unwrap());
                }
                FpInstruction::ToInteger {
                    source,
                    destination,
                    ..
                }
                | FpInstruction::FromInteger {
                    source,
                    destination,
                    ..
                } => {
                    assert!(matches!(
                        fields[1],
                        "Fmov_Ftoi" | "Fmov_Ftoi1" | "Fmov_Itof" | "Fmov_Itof1"
                    ));
                    assert_eq!(source, fields[3].parse().unwrap());
                    assert_eq!(destination, fields[4].parse().unwrap());
                }
                FpInstruction::System {
                    register, write, ..
                } => {
                    assert_eq!(fields[1], if write { "Msr" } else { "Mrs" });
                    assert_eq!(register, fields[4].parse().unwrap());
                }
            }
        }
    }
}
