use super::super::{GuestState, decode::Entry};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operation {
    Mul,
    Mla,
    Mls,
    Sdiv,
    Udiv,
    Smmla,
    Smmls,
    SmulHalf,
    SmlaHalf,
    Smlaw,
    Smulw,
    Smull,
    Umull,
    Umaal,
    Smlal,
    Umlal,
    SmlalHalf,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Multiply {
    pub(crate) operation: Operation,
    pub(crate) rn: u8,
    pub(crate) rm: u8,
    pub(crate) rd: u8,
    pub(crate) ra: u8,
    pub(crate) high: u8,
    pub(crate) n_high: bool,
    pub(crate) m_high: bool,
    pub(crate) round: bool,
    pub(crate) flags: bool,
}
impl Multiply {
    pub(super) fn decode(word: u32, entry: &Entry) -> Option<Self> {
        let operation = match entry.name {
            "Mul" => Operation::Mul,
            "Mla" => Operation::Mla,
            "Mls" => Operation::Mls,
            "Sdiv" => Operation::Sdiv,
            "Udiv" => Operation::Udiv,
            "Smmla" => Operation::Smmla,
            "Smmls" => Operation::Smmls,
            "Smul__" => Operation::SmulHalf,
            "Smla__" => Operation::SmlaHalf,
            "Smlaw_" => Operation::Smlaw,
            "Smulw_" => Operation::Smulw,
            "Smull" => Operation::Smull,
            "Umull" => Operation::Umull,
            "Umaal" => Operation::Umaal,
            "Smlal" => Operation::Smlal,
            "Umlal" => Operation::Umlal,
            "Smlal__" => Operation::SmlalHalf,
            _ => return None,
        };
        let thumb = entry.factory.starts_with("OpCodeT32");
        let long = match entry.factory {
            "OpCode32AluMla" | "OpCodeT32AluMla" => false,
            "OpCode32AluUmull" | "OpCodeT32AluUmull" => true,
            _ => return None,
        };
        Some(Self {
            operation,
            rn: ((word >> if thumb { 16 } else { 0 }) & 15) as u8,
            rm: ((word >> if thumb { 0 } else { 8 }) & 15) as u8,
            rd: ((word
                >> if long {
                    12
                } else if thumb {
                    8
                } else {
                    16
                })
                & 15) as u8,
            ra: ((word >> 12) & 15) as u8,
            high: ((word >> if thumb { 8 } else { 16 }) & 15) as u8,
            n_high: word & (1 << 5) != 0,
            m_high: word & (1 << if thumb { 4 } else { 6 }) != 0,
            round: word & (1 << if thumb { 4 } else { 5 }) != 0,
            flags: !thumb && word & (1 << 20) != 0,
        })
    }
    pub(super) fn writes_pc(self) -> bool {
        self.rd == 15
            || (matches!(
                self.operation,
                Operation::Smull
                    | Operation::Umull
                    | Operation::Smlal
                    | Operation::SmlalHalf
                    | Operation::Umlal
                    | Operation::Umaal
            ) && self.high == 15)
    }
    pub(super) fn execute(self, state: &mut GuestState) -> Option<u64> {
        let pc = state.pc;
        let n = state.read_r(self.rn);
        let m = state.read_r(self.rm);
        let a = state.read_r(self.ra);
        let half = |x: u32, high: bool| i64::from((x >> if high { 16 } else { 0 }) as i16);
        let nh = half(n, self.n_high);
        let mh = half(m, self.m_high);
        let signed_product = (n as i32 as i64).wrapping_mul(m as i32 as i64) as u64;
        let long = matches!(
            self.operation,
            Operation::Smull
                | Operation::Umull
                | Operation::Smlal
                | Operation::SmlalHalf
                | Operation::Umlal
                | Operation::Umaal
        );
        let value = match self.operation {
            Operation::Mul => u64::from(n.wrapping_mul(m)),
            Operation::Mla => u64::from(n.wrapping_mul(m).wrapping_add(a)),
            Operation::Mls => u64::from(a.wrapping_sub(n.wrapping_mul(m))),
            Operation::Sdiv => u64::from(if m == 0 {
                0
            } else {
                (n as i32).wrapping_div(m as i32) as u32
            }),
            Operation::Udiv => u64::from(if m == 0 { 0 } else { n / m }),
            Operation::Smmla | Operation::Smmls => {
                let accumulator = u64::from(a) << 32;
                let product = if self.operation == Operation::Smmls {
                    accumulator.wrapping_sub(signed_product)
                } else if self.ra == 15 {
                    signed_product
                } else {
                    accumulator.wrapping_add(signed_product)
                };
                product.wrapping_add(if self.round { 0x8000_0000 } else { 0 }) >> 32
            }
            Operation::SmulHalf => nh.wrapping_mul(mh) as u64,
            Operation::SmlaHalf | Operation::Smlaw => {
                let value = if self.operation == Operation::SmlaHalf {
                    nh * mh + a as i32 as i64
                } else {
                    ((n as i32 as i64) * mh + ((a as i32 as i64) << 16)) >> 16
                };
                state.a32.q |= value != value as i32 as i64;
                value as u64
            }
            Operation::Smulw => ((n as i32 as i64 * mh) >> 16) as u64,
            Operation::Smull => signed_product,
            Operation::Umull => u64::from(n) * u64::from(m),
            Operation::Umaal => (u64::from(n) * u64::from(m))
                .wrapping_add(u64::from(state.read_r(self.rd)))
                .wrapping_add(u64::from(state.read_r(self.high))),
            Operation::Smlal | Operation::Umlal | Operation::SmlalHalf => {
                let accumulator =
                    u64::from(state.read_r(self.rd)) | (u64::from(state.read_r(self.high)) << 32);
                let product = if self.operation == Operation::Smlal {
                    signed_product
                } else if self.operation == Operation::SmlalHalf {
                    (nh * mh) as u64
                } else {
                    u64::from(n) * u64::from(m)
                };
                product.wrapping_add(accumulator)
            }
        };
        if self.flags
            && matches!(
                self.operation,
                Operation::Mul
                    | Operation::Mla
                    | Operation::Smull
                    | Operation::Umull
                    | Operation::Smlal
                    | Operation::Umlal
            )
        {
            state.registers.update_nzcv(|flags| {
                flags.negative = if long {
                    value >> 63 != 0
                } else {
                    value as u32 >> 31 != 0
                }
            });
            state.registers.update_nzcv(|flags| {
                flags.zero = if long { value == 0 } else { value as u32 == 0 }
            });
        }
        // The high register is written first; a PC high register exits before the low register is
        // written.
        if long {
            state.write_r(self.high, (value >> 32) as u32);
            if self.high == 15 {
                return Some(state.pc);
            }
        }
        state.write_r(self.rd, value as u32);
        self.writes_pc()
            .then_some(if state.pc == pc { pc } else { state.pc })
    }
}
