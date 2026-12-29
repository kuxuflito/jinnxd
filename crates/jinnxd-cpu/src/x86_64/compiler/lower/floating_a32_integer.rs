//! A32 integer conversions share numeric kernels, with their own path selection.
use super::super::packed::SELECT_HIGH_QWORD;
use super::{super::packed::Packed as P, Builder};
use crate::{
    a64::Width,
    guest::{
        DecodedInstruction, ExecutionMode, Semantics,
        floating::{
            integer_convert::{Direction, IntegerConversion, View},
            round::Mode,
        },
        vector_permutation::VectorOperand,
    },
};
use regalloc2::VReg;

impl Builder {
    fn floating_a32_integer_input(&mut self, value: IntegerConversion, aligned: bool) -> VReg {
        match value.view {
            View::A32Scalar => self.floating_a32_scalar(
                value.rn,
                value.double && matches!(value.direction, Direction::FloatToInteger(_)),
            ),
            View::A32Vector { quad: false } if aligned && !value.rd.is_multiple_of(2) => {
                let input = self.read_vector(value.rn / 2);
                if !value.rn.is_multiple_of(2) {
                    input
                } else {
                    self.packed(P::Punpcklqdq, input, input)
                }
            }
            View::A32Vector { quad } => self.vector_view(VectorOperand::a32(value.rn, quad)),
            _ => unreachable!(),
        }
    }

    fn floating_a32_integer_write(&mut self, value: IntegerConversion, result: VReg) {
        let destination = VectorOperand::a32(
            value.rd,
            matches!(value.view, View::A32Vector { quad: true }),
        );
        if destination.bytes == 8 && destination.offset == 8 {
            let old = self.read_vector(destination.register);
            let result = self.packed_immediate(P::Shufpd, old, result, SELECT_HIGH_QWORD);
            self.write_vector(destination.register, result);
        } else {
            self.write_a32_vector_view(destination, result);
        }
    }

    pub(super) fn floating_a32_integer(&mut self, decoded: DecodedInstruction) -> bool {
        if decoded.mode() == ExecutionMode::A64 {
            return false;
        }
        let Semantics::IntegerConvert(value) = decoded.semantics() else {
            return false;
        };
        let scalar = matches!(value.view, View::A32Scalar);
        let aligned = !scalar
            && value.fractional_bits == 0
            && match value.direction {
                Direction::IntegerToFloat => true,
                Direction::FloatToInteger(mode) => {
                    decoded.options().sse41 && !matches!(mode, Mode::Guest)
                }
            };
        let input = self.floating_a32_integer_input(value, aligned);
        match value.direction {
            Direction::FloatToInteger(mode) => {
                if decoded.options().sse41
                    && value.fractional_bits == 0
                    && !matches!(mode, Mode::Guest)
                {
                    let kernel = IntegerConversion {
                        view: if scalar {
                            View::General
                        } else {
                            View::Vector {
                                quad: matches!(value.view, View::A32Vector { quad: true }),
                            }
                        },
                        ..value
                    };
                    let result = self.floating_to_integer_value(input, kernel, mode);
                    if scalar {
                        let result = self.ir.vector_from_integer(result, Width::W32);
                        self.floating_a32_write_scalar(value.rd, false, result);
                    } else {
                        self.floating_a32_integer_write(value, result);
                    }
                } else {
                    // Guest rounding and fixed conversion use math helper calls, without the
                    // software FP helper's context boundary.
                    let count = if scalar {
                        1
                    } else if matches!(value.view, View::A32Vector { quad: true }) {
                        4
                    } else {
                        2
                    };
                    for lane in 0..count {
                        let mut element = if lane == 0 {
                            input
                        } else {
                            self.packed_unary(P::Psrldq, input, lane * 4)
                        };
                        if value.fractional_bits != 0 {
                            let scale = self.floating_constant(
                                (127 + u64::from(value.fractional_bits)) << 23,
                                false,
                                true,
                            );
                            element = self.packed(P::Mulss, element, scale);
                        }
                        let result =
                            self.floating_math_call(element, value.double, 32, value.signed, mode);
                        let result = self.ir.vector_from_integer(result, Width::W32);
                        self.floating_a32_write_scalar(
                            if scalar {
                                value.rd
                            } else {
                                value.rd * 2 + lane
                            },
                            false,
                            result,
                        );
                    }
                }
            }
            Direction::IntegerToFloat => {
                if !scalar && value.fractional_bits == 0 {
                    let result = if value.signed {
                        self.packed_unary(P::Cvtdq2ps, input, 0)
                    } else {
                        let high = self.packed_unary(P::Psrld, input, 16);
                        let high = self.packed_unary(P::Cvtdq2ps, high, 0);
                        let scale = self.splat(0x47800000, 4);
                        let high = self.packed(P::Mulps, high, scale);
                        let low = self.packed_unary(P::Pslld, input, 16);
                        let low = self.packed_unary(P::Psrld, low, 16);
                        let low = self.packed_unary(P::Cvtdq2ps, low, 0);
                        self.packed(P::Addps, high, low)
                    };
                    self.floating_a32_integer_write(value, result);
                } else {
                    // Scalar and vector fixed-point conversions convert I32
                    // operands individually, including unsigned I64 widening.
                    let count = if scalar {
                        1
                    } else if matches!(value.view, View::A32Vector { quad: true }) {
                        4
                    } else {
                        2
                    };
                    for lane in 0..count {
                        let bits = self.vector_get(input, 4, lane);
                        let mut result = self.float_from_integer(
                            bits,
                            if value.signed { Width::W32 } else { Width::X64 },
                            value.double,
                        );
                        if value.fractional_bits != 0 {
                            let scale = self.floating_constant(
                                (127 - u64::from(value.fractional_bits)) << 23,
                                false,
                                true,
                            );
                            result = self.packed(P::Mulss, result, scale);
                        }
                        self.floating_a32_write_scalar(
                            if scalar {
                                value.rd
                            } else {
                                value.rd * 2 + lane
                            },
                            value.double,
                            result,
                        );
                    }
                }
            }
        }
        true
    }
}
