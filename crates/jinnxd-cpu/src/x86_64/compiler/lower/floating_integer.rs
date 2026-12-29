//! Integer conversion sequences: native rounding followed by saturation.
use super::{
    super::{
        ir::{Binary, Node, Operation as IrOp},
        packed::Packed as P,
    },
    Builder,
};
use crate::{
    a64::{Shift, Width},
    guest::{
        DecodedInstruction, ExecutionMode, Semantics,
        floating::{
            integer_convert::{Direction, IntegerConversion, View},
            round::Mode,
        },
    },
};
use regalloc2::{Operand, PRegSet, VReg};
impl Builder {
    pub(super) fn float_from_integer(&mut self, n: VReg, width: Width, double: bool) -> VReg {
        let zero = self.vector_zero();
        let result = self.ir.vector_value();
        let vex = self.simd_features.avx;
        self.ir.nodes.push(Node {
            operation: IrOp::IntegerToFloat { width, double, vex },
            operands: vec![
                Operand::reg_use(zero),
                Operand::reg_use(n),
                if vex {
                    Operand::reg_def(result)
                } else {
                    Operand::reg_reuse_def(result, 0)
                },
            ],
            clobbers: PRegSet::empty(),
        });
        result
    }
    fn integer_from_float(&mut self, n: VReg, width: Width, double: bool) -> VReg {
        let result = self.ir.value();
        self.ir.nodes.push(Node {
            operation: IrOp::FloatToInteger { width, double },
            operands: vec![Operand::reg_use(n), Operand::reg_def(result)],
            clobbers: PRegSet::empty(),
        });
        result
    }
    fn float_from_packed_i64(&mut self, n: VReg, scalar: bool) -> VReg {
        let low = self.vector_get(n, 8, 0);
        let low = self.float_from_integer(low, Width::X64, true);
        if scalar {
            low
        } else {
            let high = self.vector_get(n, 8, 1);
            let high = self.float_from_integer(high, Width::X64, true);
            self.packed(P::Movlhps, low, high)
        }
    }
    fn packed_i64_from_float(&mut self, n: VReg, scalar: bool) -> VReg {
        let low = self.integer_from_float(n, Width::X64, true);
        let low = self.ir.vector_from_integer(low, Width::X64);
        if scalar {
            low
        } else {
            let upper = self.packed(P::Movhlps, low, n);
            let high = self.integer_from_float(upper, Width::X64, true);
            let high = self.ir.vector_from_integer(high, Width::X64);
            self.packed(P::Movlhps, low, high)
        }
    }
    pub(super) fn floating_round(
        &mut self,
        mut n: VReg,
        double: bool,
        scalar: bool,
        mode: Mode,
    ) -> VReg {
        let control = match mode {
            Mode::Nearest => 8,
            Mode::Plus => 10,
            Mode::Minus => 9,
            Mode::Zero | Mode::Away => 11,
            Mode::Guest => 12,
        };
        if matches!(mode, Mode::Away) {
            let sign = self.floating_constant(1 << if double { 63 } else { 31 }, double, scalar);
            let sign = self.packed(P::Pand, sign, n);
            let half = self.floating_constant(
                if double {
                    0x3fdfffffffffffff
                } else {
                    0x3effffff
                },
                double,
                scalar,
            );
            let bias = self.packed(P::Por, half, sign);
            let add = match (scalar, double) {
                (true, false) => P::Addss,
                (true, true) => P::Addsd,
                (false, false) => P::Addps,
                (false, true) => P::Addpd,
            };
            n = self.packed(add, n, bias);
        }
        let round = match (scalar, double) {
            (true, false) => P::Roundss,
            (true, true) => P::Roundsd,
            (false, false) => P::Roundps,
            (false, true) => P::Roundpd,
        };
        if scalar {
            self.packed_immediate(round, n, n, control)
        } else {
            self.packed_unary(round, n, control)
        }
    }
    pub(super) fn floating_integer(&mut self, decoded: DecodedInstruction) -> bool {
        if decoded.mode() != ExecutionMode::A64 {
            return false;
        }
        let Semantics::IntegerConvert(value) = decoded.semantics() else {
            return false;
        };
        match value.direction {
            Direction::IntegerToFloat => self.floating_from_integer(value),
            Direction::FloatToInteger(mode) if decoded.options().sse41 => {
                self.floating_to_integer(value, mode)
            }
            Direction::FloatToInteger(mode) => self.floating_math_integer(value, mode),
        }
        true
    }
    fn floating_from_integer(&mut self, value: IntegerConversion) {
        let scalar = !matches!(value.view, View::Vector { .. });
        let double = value.double;
        let mut result = if matches!(value.view, View::General) {
            let n = self.read(value.rn, false);
            if value.signed {
                self.float_from_integer(
                    n,
                    if value.integer_bits == 32 {
                        Width::W32
                    } else {
                        Width::X64
                    },
                    double,
                )
            } else if value.integer_bits == 32 {
                let n = self.narrow(n, Width::W32);
                self.float_from_integer(n, Width::X64, double)
            } else {
                let one = self.constant(1);
                let lsb = self.ir.binary(Binary::And, Width::X64, false, n, one);
                let half = self.shift(n, Shift::Right, 1, Width::X64);
                let lsb = self.float_from_integer(lsb, Width::X64, double);
                let half = self.float_from_integer(half, Width::X64, double);
                let add = if double { P::Addsd } else { P::Addss };
                let whole = self.packed(add, half, half);
                self.packed(add, whole, lsb)
            }
        } else {
            let n = self.read_vector(value.rn);
            if value.signed {
                if double {
                    self.float_from_packed_i64(n, scalar)
                } else {
                    self.packed_unary(P::Cvtdq2ps, n, 0)
                }
            } else {
                let (shr, shl, bits) = if double {
                    (P::Psrlq, P::Psllq, 32)
                } else {
                    (P::Psrld, P::Pslld, 16)
                };
                let high = self.packed_unary(shr, n, bits);
                let high = if double {
                    self.float_from_packed_i64(high, scalar)
                } else {
                    self.packed_unary(P::Cvtdq2ps, high, 0)
                };
                let scale = self.floating_constant(
                    if double {
                        0x41f0000000000000
                    } else {
                        0x47800000
                    },
                    double,
                    scalar,
                );
                let high = self.packed(if double { P::Mulpd } else { P::Mulps }, high, scale);
                let low = self.packed_unary(shl, n, bits);
                let low = self.packed_unary(shr, low, bits);
                let low = if double {
                    self.float_from_packed_i64(low, scalar)
                } else {
                    self.packed_unary(P::Cvtdq2ps, low, 0)
                };
                self.packed(if double { P::Addpd } else { P::Addps }, high, low)
            }
        };
        if value.fractional_bits != 0 {
            let scale = if double {
                (1023 - u64::from(value.fractional_bits)) << 52
            } else {
                (127 - u64::from(value.fractional_bits)) << 23
            };
            let scale = self.floating_constant(scale, double, scalar);
            let general = matches!(value.view, View::General);
            let mul = match (general, double) {
                (true, false) => P::Mulss,
                (true, true) => P::Mulsd,
                (false, false) => P::Mulps,
                (false, true) => P::Mulpd,
            };
            result = self.packed(mul, result, scale);
        }
        let bytes = if scalar {
            if double { 8 } else { 4 }
        } else if matches!(value.view, View::Vector { quad: true }) {
            16
        } else {
            8
        };
        result = self.vector_clear(result, bytes);
        self.write_vector(value.rd, result);
    }
    fn floating_to_integer(&mut self, value: IntegerConversion, mode: Mode) {
        let n = self.read_vector(value.rn);
        let result = self.floating_to_integer_value(n, value, mode);
        if matches!(value.view, View::General) {
            self.write(value.rd, false, result);
        } else {
            let bytes = match value.view {
                View::Vector { quad: true } => 16,
                View::Vector { quad: false } => 8,
                _ => {
                    if value.double {
                        8
                    } else {
                        4
                    }
                }
            };
            let result = self.vector_clear(result, bytes);
            self.write_vector(value.rd, result);
        }
    }
    pub(super) fn floating_to_integer_value(
        &mut self,
        n: VReg,
        value: IntegerConversion,
        mode: Mode,
    ) -> VReg {
        let double = value.double;
        let general = matches!(value.view, View::General);
        let scalar = !matches!(value.view, View::Vector { .. });
        let width = if value.integer_bits == 32 {
            Width::W32
        } else {
            Width::X64
        };
        let cmp = match (general, double) {
            (true, false) => P::Cmpss,
            (true, true) => P::Cmpsd,
            (false, false) => P::Cmpps,
            (false, true) => P::Cmppd,
        };
        let ordered = self.packed_immediate(cmp, n, n, 7);
        let mut n = self.packed(P::Pand, ordered, n);
        if value.fractional_bits != 0 {
            let scale = if double {
                (1023 + u64::from(value.fractional_bits)) << 52
            } else {
                (127 + u64::from(value.fractional_bits)) << 23
            };
            let scale = self.floating_constant(scale, double, scalar);
            let mul = match (general, double) {
                (true, false) => P::Mulss,
                (true, true) => P::Mulsd,
                (false, false) => P::Mulps,
                (false, true) => P::Mulpd,
            };
            n = self.packed(mul, n, scale);
        }
        // SIMD scalar conversion rounds all lanes.
        n = self.floating_round(n, double, general, mode);
        let zero = self.vector_zero();
        if !value.signed {
            let positive = self.packed_immediate(cmp, n, zero, 6);
            n = self.packed(P::Pand, n, positive);
        }
        let threshold = match (double, value.integer_bits) {
            (false, 32) => 0x4f000000,
            (false, 64) => 0x5f000000,
            (true, 32) => 0x41e0000000000000,
            (true, 64) => 0x43e0000000000000,
            _ => unreachable!(),
        };
        let threshold = self.floating_constant(threshold, double, scalar);
        let first = self.floating_integer_result(n, double, general, scalar, width);
        let second = if !value.signed {
            let sub = match (general, double) {
                (true, false) => P::Subss,
                (true, true) => P::Subsd,
                (false, false) => P::Subps,
                (false, true) => P::Subpd,
            };
            n = self.packed(sub, n, threshold);
            let positive = self.packed_immediate(cmp, n, zero, 6);
            n = self.packed(P::Pand, n, positive);
            self.floating_integer_result(n, double, general, scalar, width)
        } else {
            first
        };
        let overflow = self.packed_immediate(cmp, n, threshold, 5);
        if general {
            let mask = self.vector_get(overflow, if double { 8 } else { 4 }, 0);
            let mask = if !double && width == Width::X64 {
                self.ir.unary(
                    IrOp::Extend {
                        bits: 32,
                        signed: true,
                        width: Width::X64,
                    },
                    Some(mask),
                )
            } else {
                mask
            };
            let corrected = self.ir.binary(Binary::Xor, width, false, second, mask);
            let result = if value.signed {
                corrected
            } else {
                self.ir.binary(Binary::Add, width, false, corrected, first)
            };
            self.narrow(result, width)
        } else {
            let corrected = self.vector_xor(second, overflow);
            if value.signed {
                corrected
            } else {
                self.packed(if double { P::Paddq } else { P::Paddd }, corrected, first)
            }
        }
    }
    fn floating_integer_result(
        &mut self,
        n: VReg,
        double: bool,
        general: bool,
        scalar: bool,
        width: Width,
    ) -> VReg {
        if general {
            self.integer_from_float(n, width, double)
        } else if double {
            self.packed_i64_from_float(n, scalar)
        } else {
            self.packed_unary(P::Cvtps2dq, n, 0)
        }
    }
}
