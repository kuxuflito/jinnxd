use super::super::ir::{Binary, Operation};
use super::Builder;
use crate::a64::{
    BitfieldOperation, ReverseOperation, ScalarInteger, ScalarOperation, SelectTransform, Shift,
    Width,
};
use regalloc2::VReg;

impl Builder {
    pub(super) fn scalar_instruction(&mut self, value: ScalarInteger, pc: u64) -> bool {
        let width = value.width();
        let bits = if width == Width::X64 { 64 } else { 32 };
        let n = self.read(value.source(), false);
        let m = self.read(value.second(), value.second_is_sp());
        let result = match value.operation() {
            ScalarOperation::Multiply {
                accumulator,
                subtract,
                signed,
            } => {
                let (n, m) = if let Some(signed) = signed {
                    (
                        self.ir.unary(
                            Operation::Extend {
                                width: Width::X64,
                                bits: 32,
                                signed,
                            },
                            Some(n),
                        ),
                        self.ir.unary(
                            Operation::Extend {
                                width: Width::X64,
                                bits: 32,
                                signed,
                            },
                            Some(m),
                        ),
                    )
                } else {
                    (n, m)
                };
                let product = self.ir.scalar_binary(Operation::Multiply(width), n, m);
                let a = self.read(accumulator, false);
                self.ir.binary(
                    if subtract {
                        Binary::Subtract
                    } else {
                        Binary::Add
                    },
                    width,
                    false,
                    a,
                    product,
                )
            }
            ScalarOperation::MultiplyHigh { signed } => {
                self.ir
                    .scalar_binary(Operation::MultiplyHigh { signed }, n, m)
            }
            ScalarOperation::Divide { signed } => {
                self.ir
                    .scalar_binary(Operation::Divide { width, signed }, n, m)
            }
            ScalarOperation::Shift(shift) => {
                self.ir
                    .scalar_binary(Operation::VariableShift { width, shift }, n, m)
            }
            ScalarOperation::Bitfield { kind, rotate, end } => {
                if kind != BitfieldOperation::Insert && end == bits - 1 {
                    self.shift(
                        n,
                        if kind == BitfieldOperation::Signed {
                            Shift::SignedRight
                        } else {
                            Shift::Right
                        },
                        rotate,
                        width,
                    )
                } else if kind != BitfieldOperation::Insert && end < rotate {
                    let field_bits = end + 1;
                    let field = self.shift(n, Shift::Left, bits - field_bits, width);
                    self.shift(
                        field,
                        if kind == BitfieldOperation::Signed {
                            Shift::SignedRight
                        } else {
                            Shift::Right
                        },
                        rotate - field_bits,
                        width,
                    )
                } else if kind == BitfieldOperation::Signed {
                    if rotate == 0 && matches!(end, 7 | 15 | 31) {
                        self.ir.unary(
                            Operation::Extend {
                                width,
                                bits: end + 1,
                                signed: true,
                            },
                            Some(n),
                        )
                    } else {
                        // Align the field's sign bit, then extract it with one arithmetic shift.
                        let left = bits - 1 - end;
                        let field = self.shift(n, Shift::Left, left, width);
                        self.shift(field, Shift::SignedRight, left + rotate, width)
                    }
                } else {
                    let field_bits = if end < rotate {
                        end + 1
                    } else {
                        end - rotate + 1
                    };
                    let shift = if end < rotate { bits - rotate } else { 0 };
                    let field = if end < rotate {
                        n
                    } else {
                        self.shift(n, Shift::Right, rotate, width)
                    };
                    let mask_bits = u64::MAX >> (64 - field_bits);
                    let mask = self.constant(mask_bits);
                    let field = self.ir.binary(Binary::And, width, false, field, mask);
                    let field = self.shift(field, Shift::Left, shift, width);
                    if kind == BitfieldOperation::Insert {
                        let old = self.read(value.destination(), false);
                        let keep = self.constant(!(mask_bits << shift));
                        let old = self.ir.binary(Binary::And, width, false, old, keep);
                        self.ir.binary(Binary::Or, width, false, old, field)
                    } else {
                        field
                    }
                }
            }
            ScalarOperation::Extract(amount) => {
                if amount == 0 {
                    m
                } else if value.source() == value.second() {
                    self.shift(n, Shift::RotateRight, amount, width)
                } else {
                    let low = self.shift(m, Shift::Right, amount, width);
                    let high = self.shift(n, Shift::Left, bits - amount, width);
                    self.ir.binary(Binary::Or, width, false, low, high)
                }
            }
            ScalarOperation::Reverse(kind) => match kind {
                ReverseOperation::Bits => {
                    let n = self.swap_bits(n, 1, 0x5555_5555_5555_5555, width);
                    let n = self.swap_bits(n, 2, 0x3333_3333_3333_3333, width);
                    let n = self.swap_bits(n, 4, 0x0f0f_0f0f_0f0f_0f0f, width);
                    self.ir.unary(Operation::ByteSwap(width), Some(n))
                }
                ReverseOperation::HalfwordBytes => {
                    self.swap_bits(n, 8, 0x00ff_00ff_00ff_00ff, width)
                }
                ReverseOperation::WordBytes => {
                    let n = self.ir.unary(Operation::ByteSwap(width), Some(n));
                    if width == Width::X64 {
                        self.shift(n, Shift::RotateRight, 32, width)
                    } else {
                        n
                    }
                }
                ReverseOperation::DoublewordBytes => {
                    self.ir.unary(Operation::ByteSwap(width), Some(n))
                }
            },
            ScalarOperation::Count { signed } => {
                let n = if signed {
                    let sign = self.shift(n, Shift::SignedRight, bits - 1, width);
                    self.ir.binary(Binary::Xor, width, false, n, sign)
                } else {
                    n
                };
                let count = self.ir.unary(Operation::LeadingZeros(width), Some(n));
                if signed {
                    let one = self.constant(1);
                    self.ir.binary(Binary::Subtract, width, false, count, one)
                } else {
                    count
                }
            }
            ScalarOperation::Select {
                condition,
                transform,
            } => {
                let condition = self.condition(condition);
                let other = match transform {
                    SelectTransform::None => m,
                    SelectTransform::Increment => {
                        let one = self.constant(1);
                        self.ir.binary(Binary::Add, width, false, m, one)
                    }
                    SelectTransform::Invert => {
                        let mask = self.constant(u64::MAX);
                        self.ir.binary(Binary::Xor, width, false, m, mask)
                    }
                    SelectTransform::Negate => {
                        let zero = self.constant(0);
                        self.ir.binary(Binary::Subtract, width, false, zero, m)
                    }
                };
                self.ir.select(condition, n, other)
            }
            ScalarOperation::Address { displacement, page } => self.constant(if page {
                (pc & !4095).wrapping_add_signed(displacement << 12)
            } else {
                pc.wrapping_add_signed(displacement)
            }),
            ScalarOperation::Crc { bytes, castagnoli } => self.ir.crc(
                bytes,
                castagnoli,
                super::super::crc::Strategy::host(castagnoli),
                n,
                m,
                self.abi,
            ),
            ScalarOperation::GenericCode => {
                let code = self.ir.binary(Binary::Xor, width, false, n, m);
                let code = self.shift(code, Shift::Right, 32, width);
                self.shift(code, Shift::Left, 32, width)
            }
            ScalarOperation::Compare {
                condition,
                flags,
                immediate,
                subtract,
            } => {
                let condition = self.condition(condition);
                let right = if immediate {
                    self.constant(u64::from(value.second()))
                } else {
                    m
                };
                let operation = if subtract {
                    Binary::Subtract
                } else {
                    Binary::Add
                };
                let packed = super::super::flags::enabled();
                let (result, computed) = if packed {
                    self.ir.packed_alu(operation, width, n, right, None)
                } else {
                    (n, self.ir.arithmetic_flags(operation, width, n, right))
                };
                let fallback = self.constant(if packed {
                    u64::from(super::super::flags::pack(flags))
                } else {
                    u64::from(flags >> 3 & 1)
                        | (u64::from(flags >> 2 & 1) << 8)
                        | (u64::from(flags >> 1 & 1) << 16)
                        | (u64::from(flags & 1) << 24)
                });
                let selected = self.ir.select(condition, computed, fallback);
                self.write_packed(selected);
                self.lazy_flags = Some(super::flags::Source::Chain {
                    first: condition,
                    inner: Box::new(super::flags::Source::Arithmetic {
                        operation,
                        width,
                        left: n,
                        right,
                        result,
                        immediate: immediate.then_some(u64::from(value.second())),
                    }),
                    fallback: flags,
                });

                return true;
            }
        };
        let result = self.narrow(result, width);
        self.write(value.destination(), false, result);
        true
    }

    pub(super) fn swap_bits(&mut self, value: VReg, amount: u8, mask: u64, width: Width) -> VReg {
        let mask = self.constant(mask);
        let low = self.shift(value, Shift::Right, amount, width);
        let low = self.ir.binary(Binary::And, width, false, low, mask);
        let high = self.ir.binary(Binary::And, width, false, value, mask);
        let high = self.shift(high, Shift::Left, amount, width);
        self.ir.binary(Binary::Or, width, false, low, high)
    }
}
