//! Guest floating-point semantics. They compute with APFloat and integer arithmetic; native SSE
//! operations set the MXCSR they need from FPCR (`x86_64::fp_environment`), because these semantics
//! also run outside translated code, under the host MXCSR. As software floating-point helpers they
//! are called with the guest MXCSR loaded, like every Guest callee.
#![deny(clippy::float_arithmetic)]
use super::{ExecutionMode, GuestState, SemanticFault, SemanticOptions, decode::Entry};
use crate::x86_64::fp_environment::Arithmetic;
pub(crate) mod compare;
pub(crate) mod convert;
pub(crate) mod estimate;
pub(crate) mod format;
mod fused;
pub(crate) mod half;
pub(crate) mod integer_convert;
pub(crate) mod minmax;
mod pair_add;
pub(crate) mod round;
pub(crate) mod software;
use compare::Predicate;
use format::Format;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Operation {
    Native(Arithmetic),
    Absolute,
    Negate,
    Move,
    NegativeMultiply,
    Difference,
    MultiplyExtended,
    MinMax(minmax::MinMax),
    Round(round::Round),
    Estimate(estimate::Estimate),
    Refine(estimate::Refine),
    Compare(Predicate),
    Flags(bool),
    MultiplyAdd {
        fused: bool,
        subtract: bool,
        negate: bool,
    },
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum View {
    A64 { scalar: bool, quad: bool },
    A32Scalar,
    A32Vector { quad: bool },
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum LaneOperation {
    Parallel,
    Pair,
    Across,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Element {
    pub(crate) vector: u8,
    pub(crate) lane: u8,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Floating {
    pub(crate) operation: Operation,
    pub(crate) view: View,
    pub(crate) format: Format,
    pub(crate) rd: u8,
    pub(crate) rn: u8,
    pub(crate) rm: u8,
    pub(crate) ra: u8,
    pub(crate) element: Option<Element>,
    pub(crate) lanes: LaneOperation,
    pub(crate) zero: bool,
    pub(crate) conditional: Option<(u8, u8)>,
    pub(crate) absolute: bool,
    pub(crate) native_without_fast_fp: bool,
}
impl Floating {
    pub(crate) fn double(self) -> bool {
        self.format == Format::Double
    }

    pub(super) fn decode(
        mode: ExecutionMode,
        word: u32,
        entry: &Entry,
        _options: SemanticOptions,
    ) -> Option<Self> {
        let operation = match entry.emitter {
            "Fadd_S" | "Fadd_V" | "Faddp_S" | "Faddp_V" | "Vadd_S" | "Vadd_V" | "Vpadd_V" => {
                Operation::Native(Arithmetic::Add)
            }
            "Fsub_S" | "Fsub_V" | "Vsub_S" | "Vsub_V" => Operation::Native(Arithmetic::Subtract),
            "Fmul_S" | "Fmul_V" | "Fmul_Se" | "Fmul_Ve" | "Vmul_S" | "Vmul_V" | "Vmul_1" => {
                Operation::Native(Arithmetic::Multiply)
            }
            "Fdiv_S" | "Fdiv_V" | "Vdiv_S" => Operation::Native(Arithmetic::Divide),
            "Fsqrt_S" | "Fsqrt_V" | "Vsqrt_S" => Operation::Native(Arithmetic::Sqrt),
            "Fabs_S" | "Fabs_V" | "Vabs_S" | "Vabs_V" => Operation::Absolute,
            "Fneg_S" | "Fneg_V" | "Vneg_S" | "Vneg_V" => Operation::Negate,
            "Fmov_S" | "Vmov_S" => Operation::Move,
            "Fnmul_S" | "Vnmul_S" => Operation::NegativeMultiply,
            "Fabd_S" | "Fabd_V" => Operation::Difference,
            "Fmulx_S" | "Fmulx_V" | "Fmulx_Se" | "Fmulx_Ve" => Operation::MultiplyExtended,
            "Fcmeq_S" | "Fcmeq_V" | "Vceq_V" | "Vceq_Z" => Operation::Compare(Predicate::Equal),
            "Fcmge_S" | "Fcmge_V" | "Facge_S" | "Facge_V" | "Vcge_V" | "Vcge_Z" => {
                Operation::Compare(Predicate::GreaterEqual)
            }
            "Fcmgt_S" | "Fcmgt_V" | "Facgt_S" | "Facgt_V" | "Vcgt_V" | "Vcgt_Z" => {
                Operation::Compare(Predicate::Greater)
            }
            "Fcmle_S" | "Fcmle_V" | "Vcle_Z" => Operation::Compare(Predicate::LessEqual),
            "Fcmlt_S" | "Fcmlt_V" | "Vclt_Z" => Operation::Compare(Predicate::Less),
            "Fcmp_S" | "Fccmp_S" | "Vcmp" => Operation::Flags(false),
            "Fcmpe_S" | "Fccmpe_S" | "Vcmpe" => Operation::Flags(true),
            "Fmadd_S" | "Fmla_V" | "Fmla_Se" | "Fmla_Ve" | "Vfma_S" | "Vfma_V" => {
                Operation::MultiplyAdd {
                    fused: true,
                    subtract: false,
                    negate: false,
                }
            }
            "Fmsub_S" | "Fmls_V" | "Fmls_Se" | "Fmls_Ve" | "Vfms_S" | "Vfms_V" => {
                Operation::MultiplyAdd {
                    fused: true,
                    subtract: true,
                    negate: false,
                }
            }
            "Fnmadd_S" | "Vfnma_S" => Operation::MultiplyAdd {
                fused: true,
                subtract: true,
                negate: true,
            },
            "Fnmsub_S" | "Vfnms_S" => Operation::MultiplyAdd {
                fused: true,
                subtract: false,
                negate: true,
            },
            "Vmla_S" | "Vmla_V" | "Vmla_1" => Operation::MultiplyAdd {
                fused: false,
                subtract: false,
                negate: false,
            },
            "Vmls_S" | "Vmls_V" | "Vmls_1" => Operation::MultiplyAdd {
                fused: false,
                subtract: true,
                negate: false,
            },
            "Vnmla_S" => Operation::MultiplyAdd {
                fused: false,
                subtract: true,
                negate: true,
            },
            "Vnmls_S" => Operation::MultiplyAdd {
                fused: false,
                subtract: false,
                negate: true,
            },
            name if estimate::Estimate::decode(name).is_some() => {
                Operation::Estimate(estimate::Estimate::decode(name).unwrap())
            }
            name if estimate::Refine::decode(name).is_some() => {
                Operation::Refine(estimate::Refine::decode(name).unwrap())
            }
            name if round::Round::decode(name, word).is_some() => {
                Operation::Round(round::Round::decode(name, word).unwrap())
            }
            name if minmax::MinMax::decode(name, mode).is_some() => {
                Operation::MinMax(minmax::MinMax::decode(name, mode).unwrap())
            }
            _ => return None,
        };
        let mut value = Self {
            operation,
            view: View::A32Scalar,
            format: Format::Single,
            rd: 0,
            rn: 0,
            rm: 0,
            ra: 0,
            element: None,
            lanes: LaneOperation::Parallel,
            zero: false,
            conditional: None,
            absolute: entry.emitter.starts_with("Fac"),
            native_without_fast_fp: matches!(
                entry.emitter,
                "Vsub_S" | "Vsub_V" | "Fnmul_S" | "Vnmul_S" | "Fmul_Se" | "Fmla_Se" | "Fmls_Se"
            ),
        };
        if mode == ExecutionMode::A64 {
            value.view = View::A64 {
                scalar: entry.emitter.ends_with("_S") || entry.emitter.ends_with("_Se"),
                quad: word & (1 << 30) != 0,
            };
            value.format = if entry.is_half_precision() {
                Format::Half
            } else if word & (1 << 22) != 0 {
                Format::Double
            } else {
                Format::Single
            };
            value.rd = (word & 31) as u8;
            value.rn = ((word >> 5) & 31) as u8;
            value.rm = ((word >> 16) & 31) as u8;
        } else if matches!(entry.factory, "OpCode32SimdS" | "OpCode32SimdRegS") {
            let registers_double = (word >> 8) & 3 == 3;
            // Factory register aliases use Size==3; the numeric format comes from Size&1, including
            // the admitted Size==1 forms.
            value.format = if word & (1 << 8) != 0 {
                Format::Double
            } else {
                Format::Single
            };
            value.rd = if registers_double {
                (((word >> 18) & 16) | ((word >> 12) & 15)) as u8
            } else {
                (((word >> 22) & 1) | ((word >> 11) & 30)) as u8
            };
            value.rm = if registers_double {
                (((word >> 1) & 16) | (word & 15)) as u8
            } else {
                (((word >> 5) & 1) | ((word << 1) & 30)) as u8
            };
            value.rn = if entry.factory == "OpCode32SimdS" {
                value.rm
            } else if registers_double {
                (((word >> 3) & 16) | ((word >> 16) & 15)) as u8
            } else {
                (((word >> 7) & 1) | ((word >> 15) & 30)) as u8
            };
        } else if entry.factory == "OpCode32SimdRegElem" && word & (1 << 8) != 0 {
            value.view = View::A32Vector {
                quad: word & (1 << if mode == ExecutionMode::Thumb { 28 } else { 24 }) != 0,
            };
            value.rd = (((word >> 18) & 16) | ((word >> 12) & 15)) as u8;
            value.rn = (((word >> 3) & 16) | ((word >> 16) & 15)) as u8;
            value.rm = (((word >> 5) & 1) | ((word << 1) & 30)) as u8;
            value.element = Some(Element {
                vector: value.rm / 4,
                lane: value.rm % 4,
            });
        } else if (entry.factory == "OpCode32SimdReg"
            && (entry.emitter.ends_with("_V") || matches!(value.operation, Operation::Refine(_))))
            || (entry.factory == "OpCode32SimdSqrte"
                && matches!(value.operation, Operation::Estimate(_)))
            || (matches!(entry.factory, "OpCode32Simd" | "OpCode32SimdCmpZ")
                && (entry.emitter.ends_with("_Z")
                    || matches!(
                        value.operation,
                        Operation::Round(_) | Operation::Absolute | Operation::Negate
                    ))
                && word & (1 << 10) != 0)
        {
            value.view = View::A32Vector {
                quad: word & 64 != 0,
            };
            value.format = if word
                & (1 << if entry.factory == "OpCode32SimdCmpZ" {
                    18
                } else {
                    20
                })
                != 0
            {
                Format::Double
            } else {
                Format::Single
            };
            value.rd = (((word >> 18) & 16) | ((word >> 12) & 15)) as u8;
            value.rn = (((word >> 3) & 16) | ((word >> 16) & 15)) as u8;
            value.rm = (((word >> 1) & 16) | (word & 15)) as u8;
        } else {
            return None;
        }
        if entry.factory == "OpCode32SimdSqrte" {
            value.format = if word & (1 << 18) != 0 {
                Format::Double
            } else {
                Format::Single
            };
            value.rn = value.rm;
        }
        if matches!(
            value.operation,
            Operation::Round(_) | Operation::Absolute | Operation::Negate
        ) && entry.factory == "OpCode32SimdCmpZ"
        {
            value.rn = value.rm;
        }
        if entry.factory == "OpCodeSimdFcond" {
            value.conditional = Some((((word >> 12) & 15) as u8, (word & 15) as u8));
        } else if matches!(entry.emitter, "Fcmp_S" | "Fcmpe_S") {
            value.zero = word & 8 != 0;
        } else if matches!(entry.emitter, "Vcmp" | "Vcmpe") {
            value.rn = value.rd;
            value.zero = word & (1 << 16) != 0;
        } else if matches!(value.operation, Operation::Compare(_)) {
            value.zero = matches!(
                entry.factory,
                "OpCodeSimd" | "OpCode32Simd" | "OpCode32SimdCmpZ"
            );
            if matches!(entry.factory, "OpCode32Simd" | "OpCode32SimdCmpZ") {
                value.rn = value.rm;
            }
        }
        if entry.factory == "OpCodeSimdHalfElem" {
            value.rm &= 15;
            value.element = Some(Element {
                vector: value.rm,
                lane: (((word >> 9) & 4) | ((word >> 20) & 3)) as u8,
            });
        } else if entry.factory == "OpCodeSimdRegElemF" {
            value.element = Some(Element {
                vector: value.rm,
                lane: if value.double() {
                    ((word >> 11) & 1) as u8
                } else {
                    (((word >> 10) & 2) | ((word >> 21) & 1)) as u8
                },
            });
        }
        if matches!(value.operation, Operation::MinMax(_)) {
            value.lanes = if matches!(
                entry.emitter,
                "Fmaxv_V" | "Fminv_V" | "Fmaxnmv_V" | "Fminnmv_V"
            ) {
                LaneOperation::Across
            } else if matches!(
                entry.emitter,
                "Fmaxp_S"
                    | "Fminp_S"
                    | "Fmaxnmp_S"
                    | "Fminnmp_S"
                    | "Fmaxp_V"
                    | "Fminp_V"
                    | "Fmaxnmp_V"
                    | "Fminnmp_V"
                    | "Vpmax_V"
                    | "Vpmin_V"
            ) {
                LaneOperation::Pair
            } else {
                LaneOperation::Parallel
            };
        }
        if matches!(entry.emitter, "Faddp_S" | "Faddp_V" | "Vpadd_V") {
            value.lanes = LaneOperation::Pair;
        }
        value.ra = if mode == ExecutionMode::A64
            && matches!(
                entry.emitter,
                "Fmadd_S" | "Fmsub_S" | "Fnmadd_S" | "Fnmsub_S"
            ) {
            ((word >> 10) & 31) as u8
        } else {
            value.rd
        };
        Some(value)
    }
    fn read(self, state: &GuestState, register: u8) -> [u64; 2] {
        match self.view {
            View::A64 { .. } => state.registers.v[usize::from(register)],
            View::A32Scalar => [
                if self.double() {
                    state.read_d(register)
                } else {
                    u64::from(state.read_s(register))
                },
                0,
            ],
            View::A32Vector { quad: false } => [state.read_d(register), 0],
            View::A32Vector { quad: true } => state.registers.v[usize::from(register / 2)],
        }
    }
    pub(super) fn execute(
        self,
        state: &mut GuestState,
        options: SemanticOptions,
    ) -> Result<(), SemanticFault> {
        if let Some((condition, nzcv)) = self.conditional
            && !crate::a64::condition_holds(condition, state.registers.nzcv())
        {
            state
                .registers
                .set_nzcv(crate::a64::Nzcv::from_bits(u32::from(nzcv) << 28));
            return Ok(());
        }
        if let Operation::MinMax(operation) = self.operation {
            return minmax::execute(self, operation, state);
        }
        if matches!(self.lanes, LaneOperation::Pair) {
            return pair_add::execute(self, state);
        }
        let n = self.read(state, self.rn);
        let addend = self.read(state, self.ra);
        let m = if self.zero {
            [0; 2]
        } else if let Some(element) = self.element {
            state.registers.v[usize::from(element.vector)]
        } else {
            self.read(state, self.rm)
        };
        if let Operation::Flags(signaling) = self.operation {
            let rank = compare::software_rank(state, self.double(), n[0], m[0], signaling, false)?;
            let flags = crate::a64::Nzcv::from_bits(u32::from(rank) << 28);
            if matches!(self.view, View::A32Scalar) {
                state.a32.fp_nzcv = flags;
            } else {
                state.registers.set_nzcv(flags);
            }
            return Ok(());
        }
        let bits = self.format.bits();
        let count = match self.view {
            View::A32Scalar | View::A64 { scalar: true, .. } => 1,
            View::A64 { quad, .. } | View::A32Vector { quad } => {
                if quad {
                    128 / bits
                } else {
                    64 / bits
                }
            }
        };
        let mask = u64::MAX >> (64 - bits);
        let sign = 1 << (bits - 1);
        let mut result = [0u64; 2];
        for lane in 0..count {
            let shift = (lane * bits) % 64;
            let a = (n[(lane * bits) / 64] >> shift) & mask;
            let m_lane = self
                .element
                .map_or(lane, |element| usize::from(element.lane));
            let b = (m[(m_lane * bits) / 64] >> ((m_lane * bits) % 64)) & mask;
            let value = match self.operation {
                Operation::Flags(_) | Operation::MinMax(_) => unreachable!(),
                Operation::Estimate(operation) => operation.evaluate(
                    state,
                    self.double(),
                    a,
                    options,
                    matches!(self.view, View::A32Vector { .. }),
                )?,
                Operation::Refine(operation) => operation.evaluate(
                    state,
                    self.double(),
                    a,
                    b,
                    options,
                    matches!(self.view, View::A32Vector { .. }),
                )?,
                Operation::Round(operation) => operation.evaluate(
                    state,
                    self.double(),
                    a,
                    matches!(self.view, View::A32Vector { .. }),
                )?,
                Operation::MultiplyAdd {
                    fused,
                    subtract,
                    negate,
                } => {
                    let addend = (addend[(lane * bits) / 64] >> shift) & mask;
                    let standard = matches!(self.view, View::A32Vector { .. });
                    if self.format == Format::Half {
                        half::multiply_add(
                            state,
                            addend ^ if negate { sign } else { 0 },
                            a ^ if subtract { sign } else { 0 },
                            b,
                        )?
                    } else if fused {
                        software::multiply_add(
                            state,
                            self.double(),
                            addend ^ if negate { sign } else { 0 },
                            a ^ if subtract { sign } else { 0 },
                            b,
                            standard,
                        )?
                    } else {
                        software::multiply_accumulate(
                            state,
                            self.double(),
                            addend ^ if negate { sign } else { 0 },
                            a,
                            b,
                            subtract,
                            standard,
                        )?
                    }
                }
                Operation::Compare(predicate) => {
                    let (a, b) = if self.absolute {
                        (a & !sign, b & !sign)
                    } else {
                        (a, b)
                    };
                    let success = predicate.software(
                        state,
                        self.double(),
                        a,
                        b,
                        matches!(self.view, View::A32Vector { .. }),
                    )?;
                    if success { mask } else { 0 }
                }
                Operation::Native(operation) if self.format == Format::Half => {
                    half::arithmetic(state, operation, a, b)?
                }
                Operation::Native(operation) => software::arithmetic(
                    state,
                    self.double(),
                    operation,
                    a,
                    b,
                    matches!(self.view, View::A32Vector { .. }),
                )?,
                Operation::MultiplyExtended => {
                    software::multiply_extended(state, self.double(), a, b)?
                }
                Operation::Absolute => a & !sign,
                Operation::Negate => a ^ sign,
                Operation::Move => a,
                Operation::NegativeMultiply => {
                    software::arithmetic(
                        state,
                        self.double(),
                        Arithmetic::Multiply,
                        a,
                        b,
                        matches!(self.view, View::A32Vector { .. }),
                    )? ^ sign
                }
                Operation::Difference => {
                    software::arithmetic(
                        state,
                        self.double(),
                        Arithmetic::Subtract,
                        a,
                        b,
                        matches!(self.view, View::A32Vector { .. }),
                    )? & !sign
                }
            };
            result[(lane * bits) / 64] |= (value & mask) << shift;
        }
        self.write_result(state, result);
        Ok(())
    }
    fn write_result(self, state: &mut GuestState, result: [u64; 2]) {
        match self.view {
            View::A64 { .. } => state.registers.v[usize::from(self.rd)] = result,
            View::A32Scalar if self.double() => state.write_d(self.rd, result[0]),
            View::A32Scalar => state.write_s(self.rd, result[0] as u32),
            View::A32Vector { quad: true } => state.registers.v[usize::from(self.rd / 2)] = result,
            View::A32Vector { quad: false } => state.write_d(self.rd, result[0]),
        }
    }
}
