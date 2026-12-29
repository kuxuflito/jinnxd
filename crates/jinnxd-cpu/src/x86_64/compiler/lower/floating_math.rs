//! Typed math fallback calls use allocated operands and ordinary ABI clobbers.
use super::{
    super::ir::{Node, Operation},
    Builder,
};
use crate::guest::floating::{Floating, View, round::Mode};
use regalloc2::{Operand, PReg, PRegSet, RegClass, VReg};
impl Builder {
    pub(super) fn floating_math_call(
        &mut self,
        n: VReg,
        double: bool,
        bits: u8,
        signed: bool,
        mode: Mode,
    ) -> VReg {
        let mode = match mode {
            Mode::Nearest => 0,
            Mode::Plus => 1,
            Mode::Minus => 2,
            Mode::Zero => 3,
            Mode::Away => 4,
            Mode::Guest => 5,
        };
        self.floating_math_mode_call(n, double, bits, signed, mode)
    }
    pub(super) fn floating_emulated_round_call(
        &mut self,
        n: VReg,
        double: bool,
        mode: Mode,
    ) -> VReg {
        use super::super::fp_math;
        let mode = match mode {
            Mode::Nearest => fp_math::ROUND_NEAREST,
            Mode::Plus => fp_math::ROUND_PLUS,
            Mode::Minus => fp_math::ROUND_MINUS,
            Mode::Zero => fp_math::ROUND_ZERO,
            _ => unreachable!(),
        };
        self.floating_math_mode_call(n, double, 0, true, mode)
    }
    fn floating_math_mode_call(
        &mut self,
        n: VReg,
        double: bool,
        bits: u8,
        signed: bool,
        mode: u8,
    ) -> VReg {
        let abi = self.abi;
        let result = if bits == 0 {
            self.ir.vector_value()
        } else {
            self.ir.value()
        };
        let int = |r| PReg::new(r, RegClass::Int);
        let float = |r| PReg::new(r, RegClass::Float);
        let mut clobbers: PRegSet = (0..16)
            .filter(|r| {
                super::super::crc::integer_clobbers(abi) & (1 << r) != 0 && (*r != 0 || bits == 0)
            })
            .map(int)
            .collect();
        for r in 0..if matches!(abi, crate::x86_64::Abi::SystemV) {
            16
        } else {
            6
        } {
            if r != 0 || bits != 0 {
                clobbers.add(float(r));
            }
        }
        let operands = vec![
            Operand::reg_fixed_use(n, float(0)),
            Operand::reg_fixed_def(result, if bits == 0 { float(0) } else { int(0) }),
        ];
        self.ir.nodes.push(Node {
            operation: Operation::FpMathCall {
                mode,
                double,
                bits,
                signed,
                abi,
            },
            operands,
            clobbers,
        });
        result
    }
    pub(super) fn floating_math_round(&mut self, value: Floating, mode: Mode) {
        let View::A64 { scalar, quad } = value.view else {
            unreachable!()
        };
        let bytes = if value.double() { 8 } else { 4 };
        let count = if scalar {
            1
        } else {
            (if quad { 16 } else { 8 }) / bytes
        };
        let n = self.read_vector(value.rn);
        let mut result = self.vector_zero();
        for lane in 0..count {
            let element = if lane == 0 {
                n
            } else {
                self.broadcast_lane(n, bytes, lane)
            };
            let rounded = self.floating_math_call(element, value.double(), 0, false, mode);
            // The insert consumes the FP return register directly, in XMM rather than through a
            // GPR.
            use super::super::packed::Packed as P;
            result = if lane == 0 {
                self.vector_clear(rounded, bytes)
            } else if value.double() {
                self.packed(P::Movlhps, result, rounded)
            } else if self.simd_features.sse41 {
                self.packed_immediate(P::Insertps, result, rounded, lane << 4)
            } else {
                let shifted =
                    self.packed_unary(P::Pshufd, result, 0xe4_u8.rotate_right(u32::from(lane) * 2));
                let inserted = self.packed(P::Movss, shifted, rounded);
                self.packed_unary(
                    P::Pshufd,
                    inserted,
                    0xe4_u8.rotate_left(u32::from(lane) * 2),
                )
            };
        }
        self.write_vector(value.rd, result);
    }
    pub(super) fn floating_math_integer(
        &mut self,
        value: crate::guest::floating::integer_convert::IntegerConversion,
        mode: Mode,
    ) {
        use super::super::packed::Packed as P;
        use crate::guest::floating::integer_convert::View;
        let bytes = if value.double { 8 } else { 4 };
        let count = match value.view {
            View::Vector { quad } => (if quad { 16 } else { 8 }) / bytes,
            _ => 1,
        };
        let n = self.read_vector(value.rn);
        let mut result = self.vector_zero();
        for lane in 0..count {
            let mut element = if lane == 0 {
                n
            } else {
                self.broadcast_lane(n, bytes, lane)
            };
            if value.fractional_bits != 0 {
                let bits = if value.double {
                    (1023 + u64::from(value.fractional_bits)) << 52
                } else {
                    (127 + u64::from(value.fractional_bits)) << 23
                };
                let scale = self.floating_constant(bits, value.double, true);
                element = self.packed(
                    if value.double { P::Mulsd } else { P::Mulss },
                    element,
                    scale,
                );
            }
            let integer = self.floating_math_call(
                element,
                value.double,
                value.integer_bits,
                value.signed,
                mode,
            );
            if matches!(value.view, View::General) {
                self.write(value.rd, false, integer);
                return;
            }
            result = self.vector_put(result, integer, bytes, lane);
        }
        self.write_vector(value.rd, result);
    }
}
