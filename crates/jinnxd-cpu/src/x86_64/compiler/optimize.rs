use super::ir::{Binary, Operation};
use crate::a64::{Shift, Width};
use regalloc2::Operand;
mod simplify;
pub(super) use simplify::Simplifier;

pub(super) fn immediate(
    operation: &mut Operation,
    operands: &mut Vec<Operand>,
    constants: &[Option<u64>],
) {
    let (width, binary) = match *operation {
        Operation::Binary {
            operation,
            width,
            flags: false,
        } => (width, Some(operation)),
        Operation::Multiply(width) => (width, None),
        _ => return,
    };
    let Some(value) = constants[operands[1].vreg().vreg()] else {
        return;
    };
    let immediate = value as i32;
    if width == Width::X64 && value != (i64::from(immediate) as u64) {
        return;
    }
    *operation = if let Some(operation) = binary {
        Operation::BinaryImmediate {
            operation,
            width,
            immediate,
        }
    } else {
        Operation::MultiplyImmediate { width, immediate }
    };
    let input = operands[0].vreg();
    let destination = operands[2].vreg();
    // Add uses LEA when the destination differs from the first source; other operations are
    // two-address.
    *operands = vec![
        Operand::reg_use(input),
        if binary.is_some_and(|operation| operation != Binary::Add) {
            Operand::reg_reuse_def(destination, 0)
        } else {
            Operand::reg_def(destination)
        },
    ];
}

pub(super) fn evaluate(node: &super::ir::Node, get: impl Fn(usize) -> Option<u64>) -> Option<u64> {
    match node.operation {
        Operation::Constant(value) => Some(value),
        Operation::Binary {
            operation,
            width,
            flags: false,
        } => get(0).zip(get(1)).map(|(left, right)| {
            let value = match operation {
                Binary::Add => left.wrapping_add(right),
                Binary::Subtract => left.wrapping_sub(right),
                Binary::And => left & right,
                Binary::Or => left | right,
                Binary::Xor => left ^ right,
            };
            if width == Width::W32 {
                value & u64::from(u32::MAX)
            } else {
                value
            }
        }),
        Operation::Extend {
            bits,
            signed,
            width,
        } => get(0).map(|value| {
            let result = if bits == 64 {
                value
            } else if signed {
                (((value << (64 - bits)) as i64) >> (64 - bits)) as u64
            } else {
                value & (u64::MAX >> (64 - bits))
            };
            if width == Width::W32 {
                result & u64::from(u32::MAX)
            } else {
                result
            }
        }),
        Operation::Shift {
            shift,
            amount,
            width,
        } => get(0).map(|value| {
            if width == Width::W32 {
                let value = value as u32;
                u64::from(match shift {
                    Shift::Left => value << amount,
                    Shift::Right => value >> amount,
                    Shift::SignedRight => ((value as i32) >> amount) as u32,
                    Shift::RotateRight => value.rotate_right(u32::from(amount)),
                })
            } else {
                match shift {
                    Shift::Left => value << amount,
                    Shift::Right => value >> amount,
                    Shift::SignedRight => ((value as i64) >> amount) as u64,
                    Shift::RotateRight => value.rotate_right(u32::from(amount)),
                }
            }
        }),
        Operation::ArithmeticFlags { operation, width } => get(0)
            .zip(get(1))
            .map(|(left, right)| packed_flags(operation, width, left, right)),
        Operation::Condition(condition) => {
            get(0).map(|value| u64::from(condition_value(value, condition)))
        }
        Operation::ThumbCondition(condition) => get(0).zip(get(1)).map(|(flags, it)| {
            u64::from(condition_value(
                flags,
                if it == 0 { condition } else { (it >> 4) as u8 },
            ))
        }),
        Operation::AdvanceIt => get(0).map(|value| {
            if value & 7 == 0 {
                0
            } else {
                (value & 0xe0) | ((value << 1) & 0x1f)
            }
        }),
        Operation::ShiftA32(kind) => {
            get(0)
                .zip(get(1))
                .zip(get(2))
                .map(|((value, amount), carry)| {
                    let value = value as u32;
                    let amount = (amount & 255) as u32;
                    let (value, carry) = if amount == 0 {
                        (value, carry & 1 != 0)
                    } else {
                        match kind {
                            0 => (
                                if amount < 32 { value << amount } else { 0 },
                                amount <= 32 && (value >> (32 - amount)) & 1 != 0,
                            ),
                            1 => (
                                if amount < 32 { value >> amount } else { 0 },
                                amount <= 32 && (value >> (amount - 1)) & 1 != 0,
                            ),
                            2 => (
                                ((value as i32) >> amount.min(31)) as u32,
                                (value >> (amount.min(32) - 1)) & 1 != 0,
                            ),
                            _ => {
                                let result = value.rotate_right(amount);
                                (result, result >> 31 != 0)
                            }
                        }
                    };
                    u64::from(value) | (u64::from(carry) << 32)
                })
        }
        Operation::Select => get(0).and_then(|value| get(if value != 0 { 1 } else { 2 })),
        _ => None,
    }
}

fn packed_flags(operation: Binary, width: Width, left: u64, right: u64) -> u64 {
    let bits = if width == Width::W32 { 32 } else { 64 };
    let mask = u64::MAX >> (64 - bits);
    let left = left & mask;
    let right = right & mask;
    let result = match operation {
        Binary::Add => left.wrapping_add(right),
        Binary::Subtract => left.wrapping_sub(right),
        Binary::And => left & right,
        Binary::Or => left | right,
        Binary::Xor => left ^ right,
    } & mask;
    let sign = 1 << (bits - 1);
    let (carry, overflow) = match operation {
        Binary::Add => (
            (u128::from(left) + u128::from(right)) >> bits != 0,
            (!(left ^ right) & (left ^ result) & sign) != 0,
        ),
        Binary::Subtract => (
            left >= right,
            ((left ^ right) & (left ^ result) & sign) != 0,
        ),
        _ => (false, false),
    };
    u64::from(result & sign != 0)
        | (u64::from(result == 0) << 8)
        | (u64::from(carry) << 16)
        | (u64::from(overflow) << 24)
}

fn condition_value(value: u64, condition: u8) -> bool {
    crate::a64::condition_holds(
        condition,
        crate::a64::Nzcv {
            negative: value & 1 != 0,
            zero: value & 0x100 != 0,
            carry: value & 0x10000 != 0,
            overflow: value & 0x1000000 != 0,
        },
    )
}
