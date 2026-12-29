use super::{Binary, Comparison, Logical, Operation, Unary, VectorInteger};

fn signed(value: u64, bits: u32) -> i128 {
    i128::from(((value << (64 - bits)) as i64) >> (64 - bits))
}
impl VectorInteger {
    pub(super) fn evaluate(self, a: u64, b: u64, d: u64) -> u64 {
        let bits = u32::from(self.element_bytes) * 8;
        let mask = u64::MAX >> (64 - bits);
        let numeric = |value| {
            if self.signed {
                signed(value, bits)
            } else {
                i128::from(value)
            }
        };
        let (x, y) = (numeric(a), numeric(b));
        let result = match self.operation {
            Operation::Widen(_) | Operation::Shift(_) | Operation::HighNarrow { .. } => {
                unreachable!("width-changing and shift operations use their own lane traversal")
            }
            Operation::Narrow(mode) => self.narrow_value(mode, a).0,
            Operation::Saturating(kind) => self.saturate(kind, a, b, d).0,
            Operation::Binary(kind) => match kind {
                Binary::Add => a.wrapping_add(b),
                Binary::Subtract => a.wrapping_sub(b),
                Binary::Multiply => a.wrapping_mul(b),
            },
            Operation::MultiplyAccumulate { subtract } => {
                let product = a.wrapping_mul(b);
                if subtract {
                    d.wrapping_sub(product)
                } else {
                    d.wrapping_add(product)
                }
            }
            Operation::DotProduct => {
                let mut sum = d as u32;
                for byte in 0..4 {
                    let a = (a >> (byte * 8)) as u8;
                    let b = (b >> (byte * 8)) as u8;
                    let product = if self.signed {
                        i32::from(a as i8) * i32::from(b as i8)
                    } else {
                        i32::from(a) * i32::from(b)
                    };
                    sum = sum.wrapping_add(product as u32);
                }
                u64::from(sum)
            }
            Operation::Unary(kind) => match kind {
                Unary::Absolute => x.unsigned_abs() as u64,
                Unary::Negate => a.wrapping_neg(),
                Unary::PopulationCount => u64::from(a.count_ones()),
                Unary::LeadingZero => u64::from(a.leading_zeros() - (64 - bits)),
                Unary::LeadingSign => {
                    let value = if a & (1 << (bits - 1)) != 0 {
                        !a & mask
                    } else {
                        a
                    };
                    u64::from(value.leading_zeros() - (64 - bits) - 1)
                }
                Unary::ReverseBits => a.reverse_bits() >> (64 - bits),
            },
            Operation::Half { subtract, round } => {
                let value = if subtract { x - y } else { x + y } + i128::from(round);
                (value >> 1) as u64
            }
            Operation::AbsoluteDifference { accumulate } => {
                let absolute = (x - y).unsigned_abs() as u64;
                if accumulate {
                    d.wrapping_add(absolute)
                } else {
                    absolute
                }
            }
            Operation::Compare(kind) => {
                let yes = match kind {
                    Comparison::Equal => a == b,
                    Comparison::GreaterEqual => x >= y,
                    Comparison::Greater => x > y,
                    Comparison::LessEqual => x <= y,
                    Comparison::Less => x < y,
                    Comparison::Test => a & b != 0,
                };
                if yes { mask } else { 0 }
            }
            Operation::MinMax { minimum } => {
                if (x < y) == minimum {
                    a
                } else {
                    b
                }
            }
            Operation::Logical(kind) => match kind {
                Logical::And => a & b,
                Logical::AndNot => a & !b,
                Logical::Or => a | b,
                Logical::OrNot => a | !b,
                Logical::Xor => a ^ b,
                Logical::Not => !a,
                Logical::Select => (d & a) | (!d & b),
                Logical::Insert => (b & a) | (!b & d),
                Logical::InsertNot => (!b & a) | (b & d),
            },
        };
        result & mask
    }
}
