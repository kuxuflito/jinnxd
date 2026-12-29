//! A32 FP path selection and overlapping S/D/Q register views.
use super::super::packed::SELECT_HIGH_QWORD;
use super::{super::packed::Packed as P, Builder, GuardedInstruction, Home};
use crate::guest::{
    DecodedInstruction, ExecutionMode, Semantics,
    floating::{Floating, LaneOperation, Operation, View},
    vector_permutation::VectorOperand,
};
use crate::x86_64::fp_environment::Arithmetic;
use regalloc2::VReg;

impl Builder {
    pub fn floating_a32(&mut self, decoded: DecodedInstruction, pc: u64) -> bool {
        self.floating_a32_instruction(decoded)
            || self.floating_a32_compare(decoded)
            || self.floating_a32_round(decoded)
            || self.floating_a32_width(decoded)
            || self.floating_a32_integer(decoded)
            || self.floating_a32_system(decoded, pc)
    }

    pub fn guarded_floating_a32(
        &mut self,
        decoded: DecodedInstruction,
        pc: u64,
    ) -> Option<GuardedInstruction> {
        if decoded.mode() == ExecutionMode::A64 {
            return None;
        }
        let predicate = self.predicate(decoded)?;
        let mut body = self.guarded_body();
        if !body.floating_a32(decoded, pc) {
            return None;
        }
        let homes: Vec<_> = body
            .dirty
            .iter()
            .filter(|(offset, value)| self.dirty.get(offset) != Some(value))
            .map(|(offset, _)| Home::Scalar(*offset))
            .chain(
                body.dirty_vectors
                    .iter()
                    .filter(|(offset, value)| self.dirty_vectors.get(offset) != Some(value))
                    .map(|(offset, _)| Home::Vector(*offset)),
            )
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let written = body.snapshots_homes(&homes);
        self.ir.values = body.ir.values;
        let skipped = self.snapshots_homes(&homes);
        body.ir.values = self.ir.values;
        Some(GuardedInstruction {
            predicate,
            body,
            homes,
            skipped,
            written,
        })
    }

    pub(super) fn floating_a32_scalar(&mut self, register: u8, double: bool) -> VReg {
        if double {
            self.vector_view(VectorOperand::a32(register, false))
        } else {
            let input = self.read_vector(register / 4);
            if register.is_multiple_of(4) {
                input
            } else {
                self.packed_unary(P::Pshufd, input, scalar_swap(register % 4))
            }
        }
    }

    pub(super) fn floating_a32_write_scalar(&mut self, register: u8, double: bool, value: VReg) {
        if double {
            self.write_a32_vector_view(VectorOperand::a32(register, false), value);
            return;
        }
        let old = self.read_vector(register / 4);
        let lane = register % 4;
        let result = if self.simd_features.sse41 {
            self.packed_immediate(P::Insertps, old, value, lane << 4)
        } else if lane == 0 {
            self.packed(P::Movss, old, value)
        } else {
            let old = self.packed_unary(P::Pshufd, old, scalar_swap(lane));
            let result = self.packed(P::Movss, old, value);
            self.packed_unary(P::Pshufd, result, scalar_swap(lane))
        };
        self.write_vector(register / 4, result);
    }

    // Ordinary packed A32 operations align D inputs to the destination half.
    pub(super) fn floating_a32_input(&mut self, value: Floating, register: u8, low: bool) -> VReg {
        match value.view {
            View::A32Scalar => self.floating_a32_scalar(register, value.double()),
            View::A32Vector { quad } => {
                let input = self.read_vector(register / 2);
                if quad || register % 2 == u8::from(!low && !value.rd.is_multiple_of(2)) {
                    input
                } else if low || value.rd.is_multiple_of(2) {
                    self.packed_unary(P::Psrldq, input, 8)
                } else {
                    self.packed(P::Punpcklqdq, input, input)
                }
            }
            View::A64 { .. } => unreachable!(),
        }
    }

    pub(super) fn floating_a32_write(&mut self, value: Floating, result: VReg, low: bool) {
        match value.view {
            View::A32Scalar => self.floating_a32_write_scalar(value.rd, value.double(), result),
            View::A32Vector { quad } => {
                let destination = VectorOperand::a32(value.rd, quad);
                if !quad && !value.rd.is_multiple_of(2) && !low {
                    let old = self.read_vector(destination.register);
                    let result = self.packed_immediate(P::Shufpd, old, result, SELECT_HIGH_QWORD);
                    self.write_vector(destination.register, result);
                } else {
                    self.write_a32_vector_view(destination, result);
                }
            }
            View::A64 { .. } => unreachable!(),
        }
    }

    pub(super) fn floating_a32_instruction(&mut self, decoded: DecodedInstruction) -> bool {
        if decoded.mode() == ExecutionMode::A64 {
            return false;
        }
        let Semantics::Floating(value) = decoded.semantics() else {
            return false;
        };
        let scalar = matches!(value.view, View::A32Scalar);
        let options = decoded.options();
        let native = match value.operation {
            // Absolute value clears only the sign bit, keeping NaN payloads.
            // The mask also removes the ordinary helper call on software profiles.
            Operation::Negate | Operation::NegativeMultiply | Operation::Absolute => true,
            Operation::Native(_) => options.fast_fp || value.native_without_fast_fp,
            Operation::MinMax(op) => options.fast_fp && (!op.number || options.sse41),
            Operation::Compare(op) => options.fast_fp && (!op.requires_avx() || options.avx),
            Operation::Estimate(_) => options.fast_fp && !value.double(),
            Operation::Refine(_) => options.fast_fp,
            Operation::MultiplyAdd { fused, .. } => {
                options.fast_fp && (!fused || scalar || options.fma)
            }
            _ => false,
        };
        if !native {
            return false;
        }
        let pair = matches!(value.lanes, LaneOperation::Pair);
        let n = self.floating_a32_input(value, value.rn, pair);
        let m = if value.zero {
            self.vector_zero()
        } else if let Some(element) = value.element {
            let input = self.read_vector(element.vector);
            self.broadcast_lane(input, if value.double() { 8 } else { 4 }, element.lane)
        } else if matches!(
            value.operation,
            Operation::Absolute
                | Operation::Negate
                | Operation::Estimate(_)
                | Operation::Native(Arithmetic::Sqrt)
        ) {
            n
        } else {
            self.floating_a32_input(value, value.rm, pair)
        };
        let (n, m) = if pair {
            let interleaved = self.packed(P::Punpckldq, n, m);
            let high = self.packed_unary(P::Psrldq, interleaved, 8);
            (interleaved, high)
        } else {
            (n, m)
        };
        macro_rules! kind {
            ($ss:ident,$sd:ident,$ps:ident,$pd:ident) => {
                match (scalar, value.double()) {
                    (true, false) => P::$ss,
                    (true, true) => P::$sd,
                    (false, false) => P::$ps,
                    (false, true) => P::$pd,
                }
            };
        }
        let result = match value.operation {
            Operation::Absolute => self.floating_sign(n, value.double(), false),
            Operation::Negate => self.floating_sign(n, value.double(), true),
            Operation::Native(op) => self.packed(
                match op {
                    Arithmetic::Add => kind!(Addss, Addsd, Addps, Addpd),
                    Arithmetic::Subtract => kind!(Subss, Subsd, Subps, Subpd),
                    Arithmetic::Multiply => kind!(Mulss, Mulsd, Mulps, Mulpd),
                    Arithmetic::Divide => kind!(Divss, Divsd, Divps, Divpd),
                    Arithmetic::Sqrt => kind!(Sqrtss, Sqrtsd, Sqrtps, Sqrtpd),
                },
                n,
                m,
            ),
            Operation::NegativeMultiply => {
                let product = self.packed(kind!(Mulss, Mulsd, Mulps, Mulpd), n, m);
                self.floating_sign(product, value.double(), true)
            }
            Operation::MinMax(op) if op.number => {
                let (n, m) = self.floating_number_operands(n, m, value.double(), op.maximum);
                self.packed(
                    if op.maximum {
                        if value.double() { P::Maxpd } else { P::Maxps }
                    } else if value.double() {
                        P::Minpd
                    } else {
                        P::Minps
                    },
                    n,
                    m,
                )
            }
            Operation::MinMax(op) => self.packed(
                if op.maximum {
                    kind!(Maxss, Maxsd, Maxps, Maxpd)
                } else {
                    kind!(Minss, Minsd, Minps, Minpd)
                },
                n,
                m,
            ),
            Operation::Compare(op) => {
                use crate::guest::floating::compare::Predicate;
                let immediate = match op {
                    Predicate::Equal => 0,
                    Predicate::Less => 1,
                    Predicate::LessEqual => 2,
                    Predicate::Greater => 14,
                    Predicate::GreaterEqual => 13,
                };
                self.packed_immediate(kind!(Cmpss, Cmpsd, Cmpps, Cmppd), n, m, immediate)
            }
            Operation::Estimate(op) => {
                use crate::guest::floating::estimate::Estimate;
                self.packed_unary(
                    if matches!(op, Estimate::ReciprocalSqrt) {
                        P::Rsqrtps
                    } else {
                        P::Rcpps
                    },
                    n,
                    0,
                )
            }
            Operation::Refine(op) => {
                use crate::guest::floating::estimate::Refine;
                let sqrt = matches!(op, Refine::ReciprocalSqrt);
                let constant = self.floating_constant(
                    match (value.double(), sqrt) {
                        (false, false) => 0x40000000,
                        (false, true) => 0x40400000,
                        (true, false) => 0x4000000000000000,
                        (true, true) => 0x4008000000000000,
                    },
                    value.double(),
                    false,
                );
                let product = self.packed(kind!(Mulss, Mulsd, Mulps, Mulpd), n, m);
                let result = self.packed(kind!(Subss, Subsd, Subps, Subpd), constant, product);
                if sqrt {
                    let half = self.floating_constant(
                        if value.double() {
                            0x3fe0000000000000
                        } else {
                            0x3f000000
                        },
                        value.double(),
                        false,
                    );
                    self.packed(kind!(Mulss, Mulsd, Mulps, Mulpd), half, result)
                } else {
                    result
                }
            }
            Operation::MultiplyAdd {
                fused,
                subtract,
                negate,
            } => {
                let a = self.floating_a32_input(value, value.ra, false);
                if fused && options.fma {
                    self.floating_fma(n, m, a, value, subtract, negate)
                } else {
                    let a = if negate {
                        self.floating_sign(a, value.double(), true)
                    } else {
                        a
                    };
                    let product = self.packed(kind!(Mulss, Mulsd, Mulps, Mulpd), n, m);
                    self.packed(
                        if subtract {
                            kind!(Subss, Subsd, Subps, Subpd)
                        } else {
                            kind!(Addss, Addsd, Addps, Addpd)
                        },
                        a,
                        product,
                    )
                }
            }
            _ => unreachable!(),
        };
        self.floating_a32_write(value, result, pair);
        true
    }
}

fn scalar_swap(index: u8) -> u8 {
    (0..4).fold(0, |mask, i| {
        mask | (if i == 0 {
            index
        } else if i == index {
            0
        } else {
            i
        }) << (i * 2)
    })
}
