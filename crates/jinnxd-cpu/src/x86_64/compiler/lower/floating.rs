//! A64 floating-point values use the same allocated vector homes as integer SIMD.
use super::super::packed::Packed;
use super::Builder;
use crate::guest::{
    DecodedInstruction, ExecutionMode, SemanticOptions, Semantics,
    floating::{Floating, Operation, View, format::Format},
};
use crate::x86_64::fp_environment::Arithmetic;
use regalloc2::VReg;

macro_rules! floating_kind {
    ($value:expr; $ss:ident, $sd:ident, $ps:ident, $pd:ident) => {
        match (
            matches!($value.view, View::A64 { scalar: true, .. }),
            $value.double(),
        ) {
            (true, false) => Packed::$ss,
            (true, true) => Packed::$sd,
            (false, false) => Packed::$ps,
            (false, true) => Packed::$pd,
        }
    };
}

fn supports_native_floating(value: Floating, options: SemanticOptions) -> bool {
    match value.operation {
        Operation::Absolute | Operation::Negate | Operation::Move | Operation::NegativeMultiply => {
            true
        }
        Operation::Native(_) | Operation::Difference => options.fast_fp,
        Operation::Estimate(op) => {
            options.fast_fp
                && options.sse41
                && !value.double()
                && !matches!(
                    op,
                    crate::guest::floating::estimate::Estimate::ReciprocalExponent
                )
        }
        Operation::Refine(_) => options.fast_fp && options.sse41,
        Operation::MinMax(_) => options.fast_fp && options.sse41,
        Operation::Compare(predicate) => {
            options.fast_fp && (!predicate.requires_avx() || options.avx)
        }
        Operation::MultiplyAdd { .. } => options.fast_fp,
        Operation::Round(round) => {
            options.sse41 && !matches!(round.mode, crate::guest::floating::round::Mode::Guest)
        }
        _ => false,
    }
}

impl Builder {
    pub(super) fn floating_instruction(&mut self, decoded: DecodedInstruction) -> bool {
        if decoded.mode() != ExecutionMode::A64 {
            return false;
        }
        if let Semantics::FloatConvert(value) = decoded.semantics() {
            return self.floating_width(value, decoded.options());
        }
        let Semantics::Floating(value) = decoded.semantics() else {
            return false;
        };
        if value.format == Format::Half {
            return false;
        }
        let View::A64 { scalar, quad } = value.view else {
            return false;
        };
        if !matches!(value.lanes, crate::guest::floating::LaneOperation::Parallel) {
            return self.floating_pair(value, decoded.options());
        }
        let options = decoded.options();
        if let Operation::Round(round) = value.operation
            && (!options.sse41 || matches!(round.mode, crate::guest::floating::round::Mode::Guest))
        {
            self.floating_math_round(value, round.mode);
            return true;
        }
        if !supports_native_floating(value, options) {
            return false;
        }
        let (n, m) = self.floating_inputs(value);
        let result = match value.operation {
            Operation::Move => n,
            Operation::Absolute => self.floating_sign(n, value.double(), false),
            Operation::Negate => self.floating_sign(n, value.double(), true),
            Operation::Native(operation) => self.floating_arithmetic(n, m, value, operation),
            Operation::Difference | Operation::NegativeMultiply => {
                self.floating_difference(n, m, value, decoded)
            }
            Operation::Refine(op) => self.floating_refine(n, m, value, op, options),
            Operation::Estimate(op) => self.floating_estimate(n, value, op),
            Operation::MinMax(op) => {
                self.floating_minmax(n, m, value.double(), op.number, op.maximum)
            }
            Operation::Compare(predicate) => self.floating_compare(n, m, value, predicate),
            Operation::Round(round) => self.floating_round(n, value.double(), scalar, round.mode),
            Operation::MultiplyAdd {
                subtract, negate, ..
            } => self.floating_multiply_add(n, m, value, subtract, negate, options),
            _ => unreachable!(),
        };
        let bytes = if scalar {
            if value.double() { 8 } else { 4 }
        } else if quad {
            16
        } else {
            8
        };
        let result = self.vector_clear(result, bytes);
        self.write_vector(value.rd, result);
        true
    }

    fn floating_inputs(&mut self, value: Floating) -> (VReg, VReg) {
        let n = self.read_vector(value.rn);
        let m = if value.zero {
            self.vector_zero()
        } else if let Some(element) = value.element {
            let vector = self.read_vector(element.vector);
            self.broadcast_lane(vector, if value.double() { 8 } else { 4 }, element.lane)
        } else if matches!(
            value.operation,
            Operation::Native(crate::x86_64::fp_environment::Arithmetic::Sqrt)
                | Operation::Round(_)
                | Operation::Absolute
                | Operation::Negate
                | Operation::Move
                | Operation::Estimate(_)
        ) {
            n
        } else {
            self.read_vector(value.rm)
        };
        if value.absolute {
            (
                self.floating_sign(n, value.double(), false),
                self.floating_sign(m, value.double(), false),
            )
        } else {
            (n, m)
        }
    }

    fn floating_arithmetic(
        &mut self,
        n: VReg,
        m: VReg,
        value: Floating,
        operation: Arithmetic,
    ) -> VReg {
        let scalar = matches!(value.view, View::A64 { scalar: true, .. });
        let kind = match operation {
            Arithmetic::Add => floating_kind!(value; Addss, Addsd, Addps, Addpd),
            Arithmetic::Subtract => floating_kind!(value; Subss, Subsd, Subps, Subpd),
            Arithmetic::Multiply => floating_kind!(value; Mulss, Mulsd, Mulps, Mulpd),
            Arithmetic::Divide => floating_kind!(value; Divss, Divsd, Divps, Divpd),
            Arithmetic::Sqrt => floating_kind!(value; Sqrtss, Sqrtsd, Sqrtps, Sqrtpd),
        };
        if matches!(operation, Arithmetic::Sqrt) && !scalar {
            self.packed_unary(kind, n, 0)
        } else {
            self.packed(kind, n, m)
        }
    }

    fn floating_difference(
        &mut self,
        n: VReg,
        m: VReg,
        value: Floating,
        decoded: DecodedInstruction,
    ) -> VReg {
        let negate = matches!(value.operation, Operation::NegativeMultiply);
        let kind = if negate {
            floating_kind!(value; Mulss, Mulsd, Mulps, Mulpd)
        } else {
            floating_kind!(value; Subss, Subsd, Subps, Subpd)
        };
        let value = self.packed(kind, n, m);
        self.floating_sign(value, decoded.word() & (1 << 22) != 0, negate)
    }

    fn floating_refine(
        &mut self,
        n: VReg,
        m: VReg,
        value: Floating,
        op: crate::guest::floating::estimate::Refine,
        options: SemanticOptions,
    ) -> VReg {
        let scalar = matches!(value.view, View::A64 { scalar: true, .. });
        use crate::guest::floating::estimate::Refine;
        let sqrt = matches!(op, Refine::ReciprocalSqrt);
        let bits = match (value.double(), sqrt) {
            (false, false) => 0x40000000,
            (false, true) => 0x40400000,
            (true, false) => 0x4000000000000000,
            (true, true) => 0x4008000000000000,
        };
        let constant = self.floating_constant(bits, value.double(), scalar);
        let raw = if options.fma {
            self.floating_fma(n, m, constant, value, true, false)
        } else {
            let product = self.packed(floating_kind!(value; Mulss, Mulsd, Mulps, Mulpd), n, m);
            self.packed(
                floating_kind!(value; Subss, Subsd, Subps, Subpd),
                constant,
                product,
            )
        };
        let (raw, special) = if sqrt {
            let half = self.floating_constant(
                if value.double() {
                    0x3fe0000000000000
                } else {
                    0x3f000000
                },
                value.double(),
                scalar,
            );
            let raw = self.packed(floating_kind!(value; Mulss, Mulsd, Mulps, Mulpd), half, raw);
            let special = self.floating_constant(
                if value.double() {
                    0x3ff8000000000000
                } else {
                    0x3fc00000
                },
                value.double(),
                scalar,
            );
            (raw, special)
        } else {
            (raw, constant)
        };
        let shift = if value.double() {
            Packed::Psllq
        } else {
            Packed::Pslld
        };
        let cmp = if value.double() {
            Packed::Pcmpeqq
        } else {
            Packed::Pcmpeqd
        };
        let n = self.packed_unary(shift, n, 1);
        let m = self.packed_unary(shift, m, 1);
        let zero = self.vector_zero();
        let inf = self.floating_constant(
            if value.double() {
                0xffe0000000000000
            } else {
                0xff000000
            },
            value.double(),
            scalar,
        );
        let nz = self.packed(cmp, n, zero);
        let mz = self.packed(cmp, m, zero);
        let ni = self.packed(cmp, n, inf);
        let mi = self.packed(cmp, m, inf);
        let anyzero = self.packed(Packed::Por, nz, mz);
        let anyinf = self.packed(Packed::Por, ni, mi);
        let specialmask = self.packed(Packed::Pand, anyzero, anyinf);
        self.floating_blend(specialmask, special, raw)
    }

    fn floating_estimate(
        &mut self,
        n: VReg,
        value: Floating,
        op: crate::guest::floating::estimate::Estimate,
    ) -> VReg {
        let scalar = matches!(value.view, View::A64 { scalar: true, .. });
        let n = if matches!(
            op,
            crate::guest::floating::estimate::Estimate::ReciprocalSqrt
        ) {
            if scalar {
                self.packed(Packed::Sqrtss, n, n)
            } else {
                self.packed_unary(Packed::Sqrtps, n, 0)
            }
        } else {
            n
        };
        let raw = if scalar {
            self.packed(Packed::Rcpss, n, n)
        } else {
            self.packed_unary(Packed::Rcpps, n, 0)
        };
        let exponent = self.splat(0x7f800000, 4);
        let masked = self.packed(Packed::Pand, raw, exponent);
        let exceptional = self.packed(Packed::Pcmpeqd, masked, exponent);
        let rounding = self.splat(0x4000, 4);
        let rounded = self.packed(Packed::Paddd, raw, rounding);
        let truncation = self.splat(0xffff8000, 4);
        let rounded = self.packed(Packed::Pand, rounded, truncation);
        self.floating_blend(exceptional, raw, rounded)
    }

    fn floating_compare(
        &mut self,
        n: VReg,
        m: VReg,
        value: Floating,
        predicate: crate::guest::floating::compare::Predicate,
    ) -> VReg {
        use crate::guest::floating::compare::Predicate;
        let immediate = match predicate {
            Predicate::Equal => 0,
            Predicate::Less => 1,
            Predicate::LessEqual => 2,
            Predicate::Greater => 14,
            Predicate::GreaterEqual => 13,
        };
        self.packed_immediate(
            floating_kind!(value; Cmpss, Cmpsd, Cmpps, Cmppd),
            n,
            m,
            immediate,
        )
    }

    fn floating_multiply_add(
        &mut self,
        n: VReg,
        m: VReg,
        value: Floating,
        subtract: bool,
        negate: bool,
        options: SemanticOptions,
    ) -> VReg {
        let a = self.read_vector(value.ra);
        if options.fma {
            self.floating_fma(n, m, a, value, subtract, negate)
        } else {
            let a = if negate {
                self.floating_sign(a, value.double(), true)
            } else {
                a
            };
            let product = self.packed(floating_kind!(value; Mulss, Mulsd, Mulps, Mulpd), n, m);
            let kind = if subtract {
                floating_kind!(value; Subss, Subsd, Subps, Subpd)
            } else {
                floating_kind!(value; Addss, Addsd, Addps, Addpd)
            };
            self.packed(kind, a, product)
        }
    }

    pub(super) fn floating_constant(
        &mut self,
        bits: u64,
        double: bool,
        scalar: bool,
    ) -> regalloc2::VReg {
        if scalar {
            self.vector_constant(bits, 0)
        } else {
            self.splat(bits, if double { 8 } else { 4 })
        }
    }
    pub(super) fn floating_sign(
        &mut self,
        n: regalloc2::VReg,
        double: bool,
        negate: bool,
    ) -> regalloc2::VReg {
        let sign = self.splat(
            1 << if double { 63 } else { 31 },
            if double { 8 } else { 4 },
        );
        if negate {
            self.vector_xor(n, sign)
        } else {
            self.packed(Packed::Pandn, sign, n)
        }
    }
    fn floating_width(
        &mut self,
        value: crate::guest::floating::convert::Conversion,
        options: crate::guest::SemanticOptions,
    ) -> bool {
        use crate::guest::floating::{convert::View, format::Format};
        if (value.source == Format::Half || value.destination == Format::Half) && !options.f16c {
            return false;
        }
        let n = self.read_vector(value.rn);
        let n = if matches!(value.view, View::Widen { upper: true }) {
            self.packed(Packed::Movhlps, n, n)
        } else {
            n
        };
        let result = match value.view {
            View::Scalar => match (value.source, value.destination) {
                (Format::Single, Format::Double) | (Format::Double, Format::Single) => {
                    let zero = self.vector_zero();
                    self.packed(
                        if value.source == Format::Single {
                            Packed::Cvtss2sd
                        } else {
                            Packed::Cvtsd2ss
                        },
                        zero,
                        n,
                    )
                }
                (Format::Single, Format::Half) => {
                    let half = self.packed_unary(Packed::Vcvtps2ph, n, 8);
                    self.vector_clear(half, 2)
                }
                (Format::Double, Format::Half) => {
                    let zero = self.vector_zero();
                    let single = self.packed(Packed::Cvtsd2ss, zero, n);
                    self.packed_unary(Packed::Vcvtps2ph, single, 8)
                }
                (Format::Half, Format::Single) => {
                    let single = self.packed_unary(Packed::Vcvtph2ps, n, 0);
                    self.vector_clear(single, 4)
                }
                (Format::Half, Format::Double) => {
                    let single = self.packed_unary(Packed::Vcvtph2ps, n, 0);
                    let zero = self.vector_zero();
                    self.packed(Packed::Cvtss2sd, zero, single)
                }
                _ => unreachable!(),
            },
            View::Widen { .. } => self.packed_unary(
                if value.source == Format::Half {
                    Packed::Vcvtph2ps
                } else {
                    Packed::Cvtps2pd
                },
                n,
                0,
            ),
            View::Narrow { upper } => {
                let narrowed = self.packed_unary(
                    if value.source == Format::Single {
                        Packed::Vcvtps2ph
                    } else {
                        Packed::Cvtpd2ps
                    },
                    n,
                    8,
                );
                if upper {
                    let old = self.read_vector(value.rd);
                    self.packed(Packed::Movlhps, old, narrowed)
                } else {
                    narrowed
                }
            }
            View::A32 { .. } => unreachable!(),
        };
        self.write_vector(value.rd, result);
        true
    }
    pub(super) fn floating_fma(
        &mut self,
        n: regalloc2::VReg,
        m: regalloc2::VReg,
        a: regalloc2::VReg,
        value: crate::guest::floating::Floating,
        subtract: bool,
        negate: bool,
    ) -> regalloc2::VReg {
        use regalloc2::{Operand, PRegSet};
        let result = self.ir.vector_value();
        self.ir.nodes.push(super::super::ir::Node {
            operation: super::super::ir::Operation::FloatingMultiplyAdd {
                double: value.double(),
                scalar: matches!(value.view, View::A64 { scalar: true, .. } | View::A32Scalar),
                subtract,
                negate,
            },
            operands: vec![
                Operand::reg_use(n),
                Operand::reg_use(m),
                Operand::reg_use(a),
                Operand::reg_reuse_def(result, 2),
            ],
            clobbers: PRegSet::empty(),
        });
        result
    }
}
