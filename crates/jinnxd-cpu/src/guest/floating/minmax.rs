use super::{
    ExecutionMode, Floating, GuestState, LaneOperation, SemanticFault, View,
    software::{self, Operand, Shape},
};
use crate::x86_64::fp_environment::compare;

#[derive(Clone, Copy, Debug)]
pub(crate) struct MinMax {
    pub(crate) maximum: bool,
    pub(crate) number: bool,
    pub(crate) raw: bool,
}
impl MinMax {
    pub(super) fn decode(name: &str, mode: ExecutionMode) -> Option<Self> {
        let maximum = match name {
            "Fmax_S" | "Fmax_V" | "Fmaxnm_S" | "Fmaxnm_V" | "Fmaxp_S" | "Fmaxp_V" | "Fmaxnmp_S"
            | "Fmaxnmp_V" | "Fmaxv_V" | "Fmaxnmv_V" | "Vmax_V" | "Vmaxnm_S" | "Vmaxnm_V"
            | "Vpmax_V" => true,
            "Fmin_S" | "Fmin_V" | "Fminnm_S" | "Fminnm_V" | "Fminp_S" | "Fminp_V" | "Fminnmp_S"
            | "Fminnmp_V" | "Fminv_V" | "Fminnmv_V" | "Vmin_V" | "Vminnm_S" | "Vminnm_V"
            | "Vpmin_V" => false,
            _ => return None,
        };
        Some(Self {
            maximum,
            number: name.contains("nm"),
            raw: mode != ExecutionMode::A64,
        })
    }
    pub(crate) fn evaluate(
        self,
        state: &mut GuestState,
        double: bool,
        a: u64,
        b: u64,
        standard: bool,
    ) -> Result<u64, SemanticFault> {
        let shape = Shape::new(double);
        let fpcr = software::control(state, standard);
        let (mut a, mut b) = (
            software::unpack(state, fpcr, double, a)?,
            software::unpack(state, fpcr, double, b)?,
        );
        if self.number {
            let infinity = Operand {
                bits: shape.exponent | if self.maximum { shape.sign } else { 0 },
                nan: false,
                signaling: false,
            };
            let a_quiet = a.nan && !a.signaling;
            let b_quiet = b.nan && !b.signaling;
            if a_quiet && !b_quiet {
                a = infinity;
            } else if b_quiet && !a_quiet {
                b = infinity;
            }
        }
        if let Some(result) = software::process_nans(state, fpcr, shape, &[a, b])? {
            return Ok(result);
        }
        let rank = compare(0, double, a.bits, b.bits);
        let value = if rank == if self.maximum { 2 } else { 8 } {
            a
        } else {
            b
        };
        if value.zero(shape) {
            Ok(if self.maximum {
                a.bits & b.bits & shape.sign
            } else {
                (a.bits | b.bits) & shape.sign
            })
        } else {
            Ok(value.bits)
        }
    }
}

pub(super) fn execute(
    instruction: Floating,
    operation: MinMax,
    state: &mut GuestState,
) -> Result<(), SemanticFault> {
    let n = instruction.read(state, instruction.rn);
    let m = instruction.read(state, instruction.rm);
    let bits = if instruction.double() { 64 } else { 32 };
    let mask = if instruction.double() {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };
    let extract =
        |value: [u64; 2], lane: usize| (value[lane * bits / 64] >> (lane * bits % 64)) & mask;
    let standard = matches!(instruction.view, View::A32Vector { .. });
    let scalar = matches!(
        instruction.view,
        View::A32Scalar | View::A64 { scalar: true, .. }
    );
    let count = match instruction.view {
        View::A32Scalar | View::A64 { scalar: true, .. } => 1,
        View::A64 { quad, .. } | View::A32Vector { quad } => {
            if quad {
                128 / bits
            } else {
                64 / bits
            }
        }
    };
    let mut result = [0; 2];
    let mut insert =
        |lane: usize, value: u64| result[lane * bits / 64] |= (value & mask) << (lane * bits % 64);
    match instruction.lanes {
        LaneOperation::Parallel => {
            for lane in 0..count {
                insert(
                    lane,
                    operation.evaluate(
                        state,
                        instruction.double(),
                        extract(n, lane),
                        extract(m, lane),
                        standard,
                    )?,
                );
            }
        }
        LaneOperation::Pair if scalar => insert(
            0,
            operation.evaluate(
                state,
                instruction.double(),
                extract(n, 0),
                extract(n, 1),
                standard,
            )?,
        ),
        LaneOperation::Pair => {
            let pairs = count / 2;
            for (source, first_destination) in [(n, 0), (m, pairs)] {
                for pair in 0..pairs {
                    insert(
                        first_destination + pair,
                        operation.evaluate(
                            state,
                            instruction.double(),
                            extract(source, pair * 2),
                            extract(source, pair * 2 + 1),
                            standard,
                        )?,
                    );
                }
            }
        }
        LaneOperation::Across => {
            // ARM reduces adjacent pairs before combining their results.
            let left = operation.evaluate(state, false, extract(n, 0), extract(n, 1), false)?;
            let right = operation.evaluate(state, false, extract(n, 2), extract(n, 3), false)?;
            insert(0, operation.evaluate(state, false, left, right, false)?);
        }
    }
    instruction.write_result(state, result);
    Ok(())
}
