use super::super::{GuestState, decode::Entry};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operation {
    Bfc,
    Bfi,
    Sbfx,
    Ubfx,
    Sxtb,
    Sxtb16,
    Sxth,
    Uxtb,
    Uxtb16,
    Uxth,
    Ssat,
    Usat,
    Ssat16,
    Usat16,
    Sel,
    Sadd8,
    Ssub8,
    Uadd8,
    Usub8,
    Shadd8,
    Shsub8,
    Uhadd8,
    Uhsub8,
    Uqadd8,
    Uqsub8,
    Uqadd16,
    Uqsub16,
    Qadd16,
    Pkh,
    Crc32b,
    Crc32h,
    Crc32w,
    Crc32cb,
    Crc32ch,
    Crc32cw,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Dsp {
    pub(crate) operation: Operation,
    pub(crate) rd: u8,
    pub(crate) rn: u8,
    pub(crate) rm: u8,
    pub(crate) first: u8,
    pub(crate) second: u8,
    pub(crate) arithmetic_shift: bool,
}
impl Dsp {
    pub(super) fn decode(word: u32, entry: &Entry) -> Option<Self> {
        let operation = match entry.name {
            "Bfc" => Operation::Bfc,
            "Bfi" => Operation::Bfi,
            "Sbfx" => Operation::Sbfx,
            "Ubfx" => Operation::Ubfx,
            "Sxtb" => Operation::Sxtb,
            "Sxtb16" => Operation::Sxtb16,
            "Sxth" => Operation::Sxth,
            "Uxtb" => Operation::Uxtb,
            "Uxtb16" => Operation::Uxtb16,
            "Uxth" => Operation::Uxth,
            "Ssat" => Operation::Ssat,
            "Usat" => Operation::Usat,
            "Ssat16" => Operation::Ssat16,
            "Usat16" => Operation::Usat16,
            "Sel" => Operation::Sel,
            "Sadd8" => Operation::Sadd8,
            "Ssub8" => Operation::Ssub8,
            "Uadd8" => Operation::Uadd8,
            "Usub8" => Operation::Usub8,
            "Shadd8" => Operation::Shadd8,
            "Shsub8" => Operation::Shsub8,
            "Uhadd8" => Operation::Uhadd8,
            "Uhsub8" => Operation::Uhsub8,
            "Uqadd8" => Operation::Uqadd8,
            "Uqsub8" => Operation::Uqsub8,
            "Uqadd16" => Operation::Uqadd16,
            "Uqsub16" => Operation::Uqsub16,
            "Qadd16" => Operation::Qadd16,
            "Pkh" => Operation::Pkh,
            "Crc32b" => Operation::Crc32b,
            "Crc32h" => Operation::Crc32h,
            "Crc32w" => Operation::Crc32w,
            "Crc32cb" => Operation::Crc32cb,
            "Crc32ch" => Operation::Crc32ch,
            "Crc32cw" => Operation::Crc32cw,
            _ => return None,
        };
        let thumb = entry.factory.starts_with("OpCodeT32");
        let mut value = Self {
            operation,
            rd: ((word >> if thumb { 8 } else { 12 }) & 15) as u8,
            rn: ((word >> 16) & 15) as u8,
            rm: (word & 15) as u8,
            first: 0,
            second: 0,
            arithmetic_shift: false,
        };
        match entry.factory {
            "OpCode32AluBf" | "OpCodeT32AluBf" => {
                value.rn = ((word >> if thumb { 16 } else { 0 }) & 15) as u8;
                value.first = if thumb {
                    (((word >> 6) & 3) | ((word >> 10) & 28)) as u8
                } else {
                    ((word >> 7) & 31) as u8
                };
                value.second = ((word >> if thumb { 0 } else { 16 }) & 31) as u8;
            }
            "OpCode32AluUx" | "OpCodeT32AluUx" => {
                value.first = (((word >> if thumb { 4 } else { 10 }) & 3) * 8) as u8
            }
            "OpCodeT16AluUx" => {
                value.rd = (word & 7) as u8;
                value.rm = ((word >> 3) & 7) as u8;
                value.rn = 15;
            }
            "OpCode32Sat" | "OpCode32Sat16" => {
                value.rn = (word & 15) as u8;
                value.first = ((word >> 16)
                    & if entry.factory == "OpCode32Sat" {
                        31
                    } else {
                        15
                    }) as u8;
                value.second = ((word >> 7) & 31) as u8;
                value.arithmetic_shift = word & 64 != 0;
            }
            "OpCode32AluRsImm" => {
                value.first = ((word >> 7) & 31) as u8;
                value.arithmetic_shift = word & 64 != 0;
            }
            "OpCode32AluReg" | "OpCodeT32AluReg" => {}
            _ => return None,
        }
        Some(value)
    }
    pub(super) fn writes_pc(self) -> bool {
        self.rd == 15
    }
    pub(super) fn execute(self, state: &mut GuestState) -> Option<u64> {
        let n = state.read_r(self.rn);
        let m = state.read_r(self.rm);
        let d = state.read_r(self.rd);
        let value = match self.operation {
            Operation::Bfc | Operation::Bfi => {
                let mask =
                    (u32::MAX >> (31 - self.second)) & u32::MAX.wrapping_shl(u32::from(self.first));
                let part = if self.operation == Operation::Bfc {
                    0
                } else {
                    n.wrapping_shl(u32::from(self.first))
                };
                (d & !mask) | (part & mask)
            }
            Operation::Sbfx | Operation::Ubfx => {
                // For the unpredictable lsb + width beyond bit 31, the left shift amount wraps
                // modulo 32.
                let left = n.wrapping_shl(
                    (31u32.wrapping_sub(u32::from(self.first) + u32::from(self.second))) & 31,
                );
                let shift = 31 - self.second;
                if self.operation == Operation::Sbfx {
                    (left as i32 >> shift) as u32
                } else {
                    left >> shift
                }
            }
            Operation::Sxtb | Operation::Sxth | Operation::Uxtb | Operation::Uxth => {
                let rotated = m.rotate_right(u32::from(self.first));
                let extended = if self.operation == Operation::Sxtb {
                    rotated as i8 as i32 as u32
                } else if self.operation == Operation::Sxth {
                    rotated as i16 as i32 as u32
                } else if self.operation == Operation::Uxtb {
                    rotated & 255
                } else {
                    rotated & 65535
                };
                extended.wrapping_add(if self.rn == 15 { 0 } else { n })
            }
            Operation::Sxtb16 | Operation::Uxtb16 => {
                let rotated = m.rotate_right(u32::from(self.first));
                let signed = self.operation == Operation::Sxtb16;
                let mut value = 0;
                for shift in [0, 16] {
                    let byte = rotated >> shift;
                    let extended = if signed {
                        byte as i8 as i32 as u32
                    } else {
                        byte & 255
                    };
                    let sum = extended.wrapping_add(if self.rn == 15 { 0 } else { n >> shift });
                    value |= (sum & 65535) << shift;
                }
                value
            }
            Operation::Ssat | Operation::Usat | Operation::Ssat16 | Operation::Usat16 => {
                let signed = matches!(self.operation, Operation::Ssat | Operation::Ssat16);
                let (min, max) = if signed {
                    (
                        1i32.wrapping_shl(u32::from(self.first)).wrapping_neg(),
                        1i32.wrapping_shl(u32::from(self.first)).wrapping_sub(1),
                    )
                } else {
                    (0, 1i32.wrapping_shl(u32::from(self.first)).wrapping_sub(1))
                };
                let mut saturate = |value: i32| {
                    (if value > max {
                        state.a32.q = true;
                        max
                    } else if value < min {
                        state.a32.q = true;
                        min
                    } else {
                        value
                    }) as u32
                };
                if matches!(self.operation, Operation::Ssat16 | Operation::Usat16) {
                    let low = saturate(n as i16 as i32) & 65535;
                    if self.rd == 15 {
                        low
                    } else {
                        low | (saturate(n as i32 >> 16) << 16)
                    }
                } else {
                    let shifted = if self.arithmetic_shift {
                        (n as i32 >> if self.second == 0 { 31 } else { self.second }) as u32
                    } else {
                        n.wrapping_shl(u32::from(self.second))
                    };
                    saturate(shifted as i32)
                }
            }
            Operation::Pkh => {
                let shifted = if self.arithmetic_shift {
                    (m as i32 >> if self.first == 0 { 31 } else { self.first }) as u32
                } else {
                    m << self.first
                };
                if self.arithmetic_shift {
                    (n & 0xffff0000) | (shifted & 65535)
                } else {
                    (n & 65535) | (shifted & 0xffff0000)
                }
            }
            Operation::Sel => {
                let mut mask = 0;
                for lane in 0..4 {
                    if state.a32.ge & (1 << lane) != 0 {
                        mask |= 255 << (lane * 8);
                    }
                }
                (n & mask) | (m & !mask)
            }
            Operation::Sadd8 | Operation::Ssub8 | Operation::Uadd8 | Operation::Usub8 => {
                let unsigned = matches!(self.operation, Operation::Uadd8 | Operation::Usub8);
                let add = matches!(self.operation, Operation::Sadd8 | Operation::Uadd8);
                let mut value = 0;
                state.a32.ge = 0;
                for lane in 0..4 {
                    let a = if unsigned {
                        ((n >> (lane * 8)) & 255) as i32
                    } else {
                        (n >> (lane * 8)) as i8 as i32
                    };
                    let b = if unsigned {
                        ((m >> (lane * 8)) & 255) as i32
                    } else {
                        (m >> (lane * 8)) as i8 as i32
                    };
                    let result = if add { a + b } else { a - b };
                    value |= ((result as u32) & 255) << (lane * 8);
                    if if unsigned && add {
                        result >= 256
                    } else {
                        result >= 0
                    } {
                        state.a32.ge |= 1 << lane;
                    }
                }
                value
            }
            Operation::Shadd8 | Operation::Uhadd8 => {
                let carry = n ^ m;
                let value = (n & m).wrapping_add((carry >> 1) & 0x7f7f7f7f);
                value
                    ^ if self.operation == Operation::Shadd8 {
                        carry & 0x80808080
                    } else {
                        0
                    }
            }
            Operation::Shsub8 | Operation::Uhsub8 => {
                // Halving subtraction of all four bytes at once: the bit 7 guards stop borrows from
                // crossing into the next byte.
                let carry = n ^ m;
                let value = ((carry >> 1) | 0x80808080).wrapping_sub(carry & m) ^ 0x80808080;
                value
                    ^ if self.operation == Operation::Shsub8 {
                        carry & 0x80808080
                    } else {
                        0
                    }
            }
            Operation::Qadd16
            | Operation::Uqadd16
            | Operation::Uqsub16
            | Operation::Uqadd8
            | Operation::Uqsub8 => {
                let bits = if matches!(
                    self.operation,
                    Operation::Qadd16 | Operation::Uqadd16 | Operation::Uqsub16
                ) {
                    16
                } else {
                    8
                };
                let mask = (1u32 << bits) - 1;
                let signed = self.operation == Operation::Qadd16;
                let mut value = 0;
                for shift in (0..32).step_by(bits as usize) {
                    let a = if signed {
                        (n >> shift) as i16 as i32
                    } else {
                        ((n >> shift) & mask) as i32
                    };
                    let b = if signed {
                        (m >> shift) as i16 as i32
                    } else {
                        ((m >> shift) & mask) as i32
                    };
                    let result = if matches!(self.operation, Operation::Uqsub8 | Operation::Uqsub16)
                    {
                        a - b
                    } else {
                        a + b
                    };
                    let result = if signed {
                        result.clamp(-32768, 32767)
                    } else {
                        result.clamp(0, mask as i32)
                    };
                    value |= ((result as u32) & mask) << shift;
                }
                // Unlike SSAT, these packed saturating operations do not set Q.
                value
            }
            Operation::Crc32b
            | Operation::Crc32h
            | Operation::Crc32w
            | Operation::Crc32cb
            | Operation::Crc32ch
            | Operation::Crc32cw => {
                let polynomial = if matches!(
                    self.operation,
                    Operation::Crc32cb | Operation::Crc32ch | Operation::Crc32cw
                ) {
                    0x82f63b78
                } else {
                    0xedb88320
                };
                let bytes = if matches!(self.operation, Operation::Crc32b | Operation::Crc32cb) {
                    1
                } else if matches!(self.operation, Operation::Crc32h | Operation::Crc32ch) {
                    2
                } else {
                    4
                };
                let mut crc = n;
                for byte in 0..bytes {
                    crc ^= (m >> (byte * 8)) & 255;
                    for _ in 0..8 {
                        crc = (crc >> 1) ^ if crc & 1 != 0 { polynomial } else { 0 };
                    }
                }
                crc
            }
        };
        state.write_r(self.rd, value);
        self.writes_pc().then_some(state.pc)
    }
}
