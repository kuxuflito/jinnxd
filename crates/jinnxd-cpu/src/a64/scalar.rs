use super::{A64State, Nzcv, Shift, UnsupportedInstruction, Width, block::condition_holds};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitfieldOperation {
    Signed,
    Insert,
    Unsigned,
}

// `ReverseOperation` and `SelectTransform` are public, though not re-exported, because callers
// outside the crate name the `ScalarOperation` variants that carry them, and a pattern naming a
// variant needs its payload's type visible. `Semantics` and `Instruction` keep the payloads of
// variants no outside caller names crate-private instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReverseOperation {
    Bits,
    HalfwordBytes,
    WordBytes,
    DoublewordBytes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectTransform {
    None,
    Increment,
    Invert,
    Negate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarOperation {
    Multiply {
        accumulator: u8,
        subtract: bool,
        signed: Option<bool>,
    },
    MultiplyHigh {
        signed: bool,
    },
    Divide {
        signed: bool,
    },
    Shift(Shift),
    Bitfield {
        kind: BitfieldOperation,
        rotate: u8,
        end: u8,
    },
    Extract(u8),
    Reverse(ReverseOperation),
    Count {
        signed: bool,
    },
    Select {
        condition: u8,
        transform: SelectTransform,
    },
    Compare {
        condition: u8,
        flags: u8,
        immediate: bool,
        subtract: bool,
    },
    Address {
        displacement: i64,
        page: bool,
    },
    Crc {
        bytes: u8,
        castagnoli: bool,
    },
    /// PACGA's generic authentication code: bits 63:32 of Xn XOR the modifier, with bits 31:0
    /// zero. Games only compare a code with one recomputed from the same inputs, so any
    /// deterministic function of them serves; the modifier register 31 is SP.
    GenericCode,
}

/// Validated ordinary A64 scalar data processing. Register 31 means ZR, except
/// PACGA's modifier, which is SP. Only conditional compare sets NZCV.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarInteger {
    width: Width,
    source: u8,
    second: u8,
    destination: u8,
    operation: ScalarOperation,
}

impl ScalarInteger {
    pub fn decode(word: u32) -> Result<Self, UnsupportedInstruction> {
        let wide = word >> 31 != 0;
        let width = if wide { Width::X64 } else { Width::W32 };
        let bits = if wide { 64 } else { 32 };
        let amount = ((word >> 10) & 63) as u8;
        let operation = if word & 0x7fe0_0000 == 0x1b00_0000 {
            ScalarOperation::Multiply {
                accumulator: ((word >> 10) & 31) as u8,
                subtract: word & 0x8000 != 0,
                signed: None,
            }
        } else if matches!(word & 0xffe0_0000, 0x9b20_0000 | 0x9ba0_0000) {
            ScalarOperation::Multiply {
                accumulator: ((word >> 10) & 31) as u8,
                subtract: word & 0x8000 != 0,
                signed: Some(word & 0x800000 == 0),
            }
        } else if matches!(word & 0xffe0_8000, 0x9b40_0000 | 0x9bc0_0000) {
            // High multiply ignores Ra, including an Ra other than 31, matching the recorded
            // decodes.
            ScalarOperation::MultiplyHigh {
                signed: word & 0x800000 == 0,
            }
        } else if matches!(word & 0x7fe0_fc00, 0x1ac0_0800 | 0x1ac0_0c00) {
            ScalarOperation::Divide {
                signed: word & 0x400 != 0,
            }
        } else if word & 0x7fe0_f000 == 0x1ac0_2000 {
            ScalarOperation::Shift(match (word >> 10) & 3 {
                0 => Shift::Left,
                1 => Shift::Right,
                2 => Shift::SignedRight,
                _ => Shift::RotateRight,
            })
        } else if word & 0x1f80_0000 == 0x1300_0000 && word & 0x6000_0000 != 0x6000_0000 {
            if ((word >> 22) & 1 != u32::from(wide))
                || amount >= bits
                || ((word >> 16) & 63) >= u32::from(bits)
            {
                return Err(UnsupportedInstruction(word));
            }
            ScalarOperation::Bitfield {
                kind: match (word >> 29) & 3 {
                    0 => BitfieldOperation::Signed,
                    1 => BitfieldOperation::Insert,
                    _ => BitfieldOperation::Unsigned,
                },
                rotate: ((word >> 16) & 63) as u8,
                end: amount,
            }
        } else if word & 0x7fa0_0000 == 0x1380_0000 {
            if ((word >> 22) & 1 != u32::from(wide)) || amount >= bits {
                return Err(UnsupportedInstruction(word));
            }
            ScalarOperation::Extract(amount)
        } else if word & 0x7fff_e000 == 0x5ac0_0000 {
            match (word >> 10) & 7 {
                0 => ScalarOperation::Reverse(ReverseOperation::Bits),
                1 => ScalarOperation::Reverse(ReverseOperation::HalfwordBytes),
                2 => ScalarOperation::Reverse(ReverseOperation::WordBytes),
                3 if wide => ScalarOperation::Reverse(ReverseOperation::DoublewordBytes),
                4 | 5 => ScalarOperation::Count {
                    signed: word & 0x400 != 0,
                },
                _ => return Err(UnsupportedInstruction(word)),
            }
        } else if word & 0x3fe0_0800 == 0x1a80_0000 {
            ScalarOperation::Select {
                condition: ((word >> 12) & 15) as u8,
                transform: match ((word >> 29) & 2) | ((word >> 10) & 1) {
                    0 => SelectTransform::None,
                    1 => SelectTransform::Increment,
                    2 => SelectTransform::Invert,
                    _ => SelectTransform::Negate,
                },
            }
        } else if word & 0x3fe0_0410 == 0x3a40_0000 {
            ScalarOperation::Compare {
                condition: ((word >> 12) & 15) as u8,
                flags: (word & 15) as u8,
                immediate: word & 0x800 != 0,
                subtract: word & 0x4000_0000 != 0,
            }
        } else if word & 0x1f00_0000 == 0x1000_0000 {
            let immediate = (((word >> 5) & 0x7ffff) << 2) | ((word >> 29) & 3);
            ScalarOperation::Address {
                displacement: i64::from((immediate << 11) as i32 >> 11),
                page: wide,
            }
        } else if word & 0x7fe0_e000 == 0x1ac0_4000 {
            let size = ((word >> 10) & 3) as u8;
            if wide != (size == 3) {
                return Err(UnsupportedInstruction(word));
            }
            ScalarOperation::Crc {
                bytes: 1 << size,
                castagnoli: word & 0x1000 != 0,
            }
        } else {
            return Err(UnsupportedInstruction(word));
        };
        let address = matches!(operation, ScalarOperation::Address { .. });
        Ok(Self {
            width: if address { Width::X64 } else { width },
            source: if address {
                31
            } else {
                ((word >> 5) & 31) as u8
            },
            second: if address {
                0
            } else {
                ((word >> 16) & 31) as u8
            },
            destination: if matches!(operation, ScalarOperation::Compare { .. }) {
                31
            } else {
                (word & 31) as u8
            },
            operation,
        })
    }

    /// PACGA Xd, Xn, Xm|SP, which the opcode table admits only for guests with pointer
    /// authentication.
    pub(crate) const fn generic_code(word: u32) -> Self {
        Self {
            width: Width::X64,
            source: ((word >> 5) & 31) as u8,
            second: ((word >> 16) & 31) as u8,
            destination: (word & 31) as u8,
            operation: ScalarOperation::GenericCode,
        }
    }

    pub fn width(self) -> Width {
        self.width
    }
    pub fn source(self) -> u8 {
        self.source
    }
    pub fn second(self) -> u8 {
        self.second
    }
    pub fn destination(self) -> u8 {
        self.destination
    }
    pub fn operation(self) -> ScalarOperation {
        self.operation
    }

    /// Whether register 31 in `second` reads SP rather than ZR.
    pub fn second_is_sp(self) -> bool {
        matches!(self.operation, ScalarOperation::GenericCode)
    }

    pub(crate) fn needs_pc(self) -> bool {
        matches!(self.operation, ScalarOperation::Address { .. })
    }

    /// Evaluates against this instruction's PC. Reads precede the destination write.
    pub fn execute(self, pc: u64, state: &mut A64State) {
        let bits = if self.width == Width::X64 { 64 } else { 32 };
        let mask = u64::MAX >> (64 - bits);
        let read = |register: u8| if register == 31 { 0 } else { state.x[usize::from(register)] } & mask;
        let n = read(self.source);
        let m = if self.second == 31 && self.second_is_sp() {
            state.sp
        } else {
            read(self.second)
        };
        let signed = |value: u64| ((value << (64 - bits)) as i64) >> (64 - bits);
        let result = match self.operation {
            ScalarOperation::Multiply {
                accumulator,
                subtract,
                signed: extension,
            } => {
                let product = match extension {
                    None => n.wrapping_mul(m),
                    Some(false) => u64::from(n as u32) * u64::from(m as u32),
                    Some(true) => (i64::from(n as i32) * i64::from(m as i32)) as u64,
                };
                let a = read(accumulator);
                if subtract {
                    a.wrapping_sub(product)
                } else {
                    a.wrapping_add(product)
                }
            }
            ScalarOperation::MultiplyHigh { signed: true } => {
                ((i128::from(n as i64) * i128::from(m as i64)) >> 64) as u64
            }
            ScalarOperation::MultiplyHigh { signed: false } => {
                ((u128::from(n) * u128::from(m)) >> 64) as u64
            }
            ScalarOperation::Divide { signed: true } => {
                if m == 0 {
                    0
                } else {
                    signed(n).wrapping_div(signed(m)) as u64
                }
            }
            ScalarOperation::Divide { signed: false } => n.checked_div(m).unwrap_or(0),
            ScalarOperation::Shift(kind) => {
                let amount = (m & (bits - 1)) as u32;
                match kind {
                    Shift::Left => n << amount,
                    Shift::Right => n >> amount,
                    Shift::SignedRight => (signed(n) >> amount) as u64,
                    Shift::RotateRight if bits == 32 => u64::from((n as u32).rotate_right(amount)),
                    Shift::RotateRight => n.rotate_right(amount),
                }
            }
            ScalarOperation::Bitfield { kind, rotate, end } => {
                let width = if end < rotate {
                    end + 1
                } else {
                    end - rotate + 1
                };
                let field_mask = u64::MAX >> (64 - width);
                let field = if end < rotate {
                    n & field_mask
                } else {
                    (n >> rotate) & field_mask
                };
                let shift = if end < rotate { bits as u8 - rotate } else { 0 };
                if kind == BitfieldOperation::Signed {
                    (((field << (64 - width)) as i64 >> (64 - width)) as u64) << shift
                } else if kind == BitfieldOperation::Insert {
                    (read(self.destination) & !(field_mask << shift)) | (field << shift)
                } else {
                    field << shift
                }
            }
            ScalarOperation::Extract(amount) => {
                if amount == 0 {
                    m
                } else {
                    (m >> amount) | (n << (bits - u64::from(amount)))
                }
            }
            ScalarOperation::Reverse(ReverseOperation::Bits) => {
                if bits == 32 {
                    u64::from((n as u32).reverse_bits())
                } else {
                    n.reverse_bits()
                }
            }
            ScalarOperation::Reverse(kind) => {
                let group = match kind {
                    ReverseOperation::HalfwordBytes => 2,
                    ReverseOperation::WordBytes => 4,
                    ReverseOperation::DoublewordBytes => 8,
                    ReverseOperation::Bits => unreachable!(),
                };
                let mut output = 0;
                for byte in 0..bits as u32 / 8 {
                    let source = (byte / group) * group + group - 1 - byte % group;
                    output |= ((n >> (source * 8)) & 255) << (byte * 8);
                }
                output
            }
            ScalarOperation::Count { signed: sign_count } => {
                let value = if sign_count && n & (1 << (bits - 1)) != 0 {
                    !n & mask
                } else {
                    n
                };
                u64::from(value.leading_zeros()) - (64 - bits) - u64::from(sign_count)
            }
            ScalarOperation::Select {
                condition,
                transform,
            } => {
                if condition_holds(condition, state.nzcv()) {
                    n
                } else {
                    match transform {
                        SelectTransform::None => m,
                        SelectTransform::Increment => m.wrapping_add(1),
                        SelectTransform::Invert => !m,
                        SelectTransform::Negate => m.wrapping_neg(),
                    }
                }
            }
            ScalarOperation::Compare {
                condition,
                flags,
                immediate,
                subtract,
            } => {
                state.set_nzcv(if condition_holds(condition, state.nzcv()) {
                    let right = if immediate { u64::from(self.second) } else { m };
                    let addend = if subtract { !right & mask } else { right };
                    let sum = u128::from(n) + u128::from(addend) + u128::from(subtract);
                    let result = sum as u64 & mask;
                    Nzcv {
                        negative: result & (1 << (bits - 1)) != 0,
                        zero: result == 0,
                        carry: sum >> bits != 0,
                        overflow: (!(n ^ addend) & (n ^ result) & (1 << (bits - 1))) != 0,
                    }
                } else {
                    Nzcv {
                        negative: flags & 8 != 0,
                        zero: flags & 4 != 0,
                        carry: flags & 2 != 0,
                        overflow: flags & 1 != 0,
                    }
                });
                return;
            }
            ScalarOperation::Address { displacement, page } => {
                let base = if page { pc & !4095 } else { pc };
                base.wrapping_add_signed(if page {
                    displacement << 12
                } else {
                    displacement
                })
            }
            ScalarOperation::Crc { bytes, castagnoli } => {
                let polynomial = if castagnoli { 0x82f6_3b78 } else { 0xedb8_8320 };
                let mut crc = n as u32;
                let mut data = m;
                for _ in 0..bytes * 8 {
                    let bit = (u64::from(crc) ^ data) & 1;
                    crc = (crc >> 1) ^ if bit != 0 { polynomial } else { 0 };
                    data >>= 1;
                }
                u64::from(crc)
            }
            ScalarOperation::GenericCode => (n ^ m) >> 32 << 32,
        };
        if self.destination != 31 {
            let output_mask = if self.needs_pc() { u64::MAX } else { mask };
            state.x[usize::from(self.destination)] = result & output_mask;
        }
    }
}
