//! Integer SIMD arithmetic, narrowing and lane traversal.
mod arithmetic;
mod decode;
mod high_narrow;
mod narrowing;
mod saturation;
mod shifts;
mod widening;
use super::{GuestState, vector_permutation::VectorOperand};
pub(crate) use shifts::Shift;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Binary {
    Add,
    Subtract,
    Multiply,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Unary {
    Absolute,
    Negate,
    PopulationCount,
    LeadingZero,
    LeadingSign,
    ReverseBits,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Comparison {
    Equal,
    GreaterEqual,
    Greater,
    LessEqual,
    Less,
    Test,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Logical {
    And,
    AndNot,
    Or,
    OrNot,
    Xor,
    Not,
    Select,
    Insert,
    InsertNot,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Saturating {
    Add,
    Subtract,
    Absolute,
    Negate,
    DoublingMultiplyHigh { round: bool },
    MixedAccumulate,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Narrowing {
    Plain,
    Signed,
    SignedToUnsigned,
    Unsigned,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Widening {
    Binary { kind: Binary, wide_n: bool },
    MultiplyAccumulate { subtract: bool },
    AbsoluteDifference { accumulate: bool },
    PairAdd { accumulate: bool },
    AcrossAdd,
    FixedShift,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Operation {
    Binary(Binary),
    Unary(Unary),
    MultiplyAccumulate { subtract: bool },
    DotProduct,
    Half { subtract: bool, round: bool },
    AbsoluteDifference { accumulate: bool },
    Compare(Comparison),
    MinMax { minimum: bool },
    Logical(Logical),
    Saturating(Saturating),
    Narrow(Narrowing),
    Widen(Widening),
    Shift(Shift),
    HighNarrow { subtract: bool, round: bool },
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Traversal {
    Parallel,
    Pair,
    Across,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct VectorInteger {
    pub(crate) operation: Operation,
    pub(crate) destination: VectorOperand,
    pub(crate) n: VectorOperand,
    pub(crate) m: VectorOperand,
    pub(crate) element_bytes: u8,
    pub(crate) m_element: Option<u8>,
    pub(crate) traversal: Traversal,
    pub(crate) signed: bool,
    pub(crate) zero: bool,
    pub(crate) a64: bool,
}
impl VectorInteger {
    pub(crate) fn execute(self, state: &mut GuestState) {
        if let Operation::HighNarrow { subtract, round } = self.operation {
            self.execute_high_narrow(state, subtract, round);
            return;
        }
        if let Operation::Shift(kind) = self.operation {
            self.execute_shift(state, kind);
            return;
        }
        if let Operation::Widen(kind) = self.operation {
            self.execute_widen(state, kind);
            return;
        }
        if let Operation::Narrow(mode) = self.operation {
            self.execute_narrow(state, mode);
            return;
        }
        let d = self.destination.read(state);
        let n = self.n.read(state);
        let m = self.m.read(state);
        let width = usize::from(self.element_bytes);
        let count = usize::from(self.destination.bytes) / width;
        let mut result = [0; 16];
        for lane in 0..count {
            let (a, b) = match self.traversal {
                Traversal::Parallel => (
                    read_lane(n, lane, width),
                    if self.zero {
                        0
                    } else {
                        read_lane(m, usize::from(self.m_element.unwrap_or(lane as u8)), width)
                    },
                ),
                Traversal::Pair => {
                    let pairs = usize::from(self.n.bytes) / width / 2;
                    let (source, index) = if lane < pairs {
                        (n, lane * 2)
                    } else {
                        (m, (lane - pairs) * 2)
                    };
                    (
                        read_lane(source, index, width),
                        read_lane(source, index + 1, width),
                    )
                }
                Traversal::Across => {
                    let mut value = read_lane(n, 0, width);
                    for index in 1..usize::from(self.n.bytes) / width {
                        value = self.evaluate(value, read_lane(n, index, width), 0);
                    }
                    (value, 0)
                }
            };
            let value = if matches!(self.traversal, Traversal::Across) {
                a
            } else if let Operation::Saturating(kind) = self.operation {
                let (value, saturated) = self.saturate(kind, a, b, read_lane(d, lane, width));
                if saturated {
                    state.registers.fpsr |= 1 << 27;
                }
                value
            } else {
                self.evaluate(a, b, read_lane(d, lane, width))
            };
            result[lane * width..(lane + 1) * width].copy_from_slice(&value.to_le_bytes()[..width]);
        }
        if self.a64 {
            state.registers.v[usize::from(self.destination.register)] = [0; 2];
        }
        self.destination.write(state, result);
    }
}
fn read_lane(bytes: [u8; 16], lane: usize, width: usize) -> u64 {
    let mut value = [0; 8];
    value[..width].copy_from_slice(&bytes[lane * width..(lane + 1) * width]);
    u64::from_le_bytes(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::{DecodedInstruction, ExecutionMode, Semantics};
    use std::collections::HashSet;

    #[test]
    fn recorded_integer_views_elements_and_register_aliases() {
        let mut views = HashSet::new();
        let mut elements = HashSet::new();
        let mut aliases = HashSet::new();
        let mut high = HashSet::new();
        for line in crate::test_fixture("guest-vector-integer-source.tsv.zst").lines() {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!(fields[17], "-");
            if fields[15] != "-" {
                continue;
            }
            let mode = match fields[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            let word = u32::from_str_radix(fields[1], 16).unwrap();
            let decoded = DecodedInstruction::decode(mode, word).unwrap();
            let Semantics::VectorInteger(value) = decoded.semantics() else {
                // Rows for excluded encodings can decode to another family; the execution
                // comparison in tests/guest_reference_execution.rs checks them.
                continue;
            };
            let family = match value.operation {
                Operation::DotProduct
                | Operation::Saturating(_)
                | Operation::Narrow(_)
                | Operation::Widen(_)
                | Operation::Shift(_)
                | Operation::HighNarrow { .. } => continue,
                Operation::Binary(Binary::Add) => "add",
                Operation::Binary(Binary::Subtract) => "sub",
                Operation::Binary(Binary::Multiply) => "mul",
                Operation::MultiplyAccumulate { subtract: false } => "mla",
                Operation::MultiplyAccumulate { subtract: true } => "mls",
                Operation::Unary(Unary::Absolute) => "abs",
                Operation::Unary(Unary::Negate) => "neg",
                Operation::Unary(Unary::PopulationCount) => "cnt",
                Operation::Unary(Unary::LeadingZero) => "clz",
                Operation::Unary(Unary::LeadingSign) => "cls",
                Operation::Unary(Unary::ReverseBits) => "rbit",
                Operation::Half {
                    subtract: false,
                    round: false,
                } => "half_add",
                Operation::Half {
                    subtract: true,
                    round: false,
                } => "half_sub",
                Operation::Half { round: true, .. } => "rounded_half",
                Operation::AbsoluteDifference { accumulate: false } => "difference",
                Operation::AbsoluteDifference { accumulate: true } => "accumulated_difference",
                Operation::Compare(kind) => match kind {
                    Comparison::Equal => "eq",
                    Comparison::GreaterEqual => "ge",
                    Comparison::Greater => "gt",
                    Comparison::LessEqual => "le",
                    Comparison::Less => "lt",
                    Comparison::Test => "test",
                },
                Operation::MinMax { minimum: false } => "max",
                Operation::MinMax { minimum: true } => "min",
                Operation::Logical(kind) => match kind {
                    Logical::And => "and",
                    Logical::AndNot => "bic",
                    Logical::Or => "orr",
                    Logical::OrNot => "orn",
                    Logical::Xor => "eor",
                    Logical::Not => "mvn",
                    Logical::Select => "bsl",
                    Logical::Insert => "bit",
                    Logical::InsertNot => "bif",
                },
            };
            views.insert((
                mode,
                family,
                value.element_bytes,
                value.destination.bytes,
                value.signed,
                match value.traversal {
                    Traversal::Parallel => 0,
                    Traversal::Pair => 1,
                    Traversal::Across => 2,
                },
                value.zero,
            ));
            if let Some(element) = value.m_element {
                elements.insert((mode, family, value.element_bytes, element));
            }
            if value.destination.register == value.n.register
                || value.destination.register == value.m.register
            {
                aliases.insert(mode);
            }
            if value.destination.register >= if value.a64 { 29 } else { 14 } {
                high.insert(mode);
            }
            assert!(!decoded.ends_block());
        }
        for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
            assert!(aliases.contains(&mode));
            assert!(high.contains(&mode));
            for family in [
                "abs",
                "neg",
                "mul",
                "mla",
                "mls",
                "half_add",
                "rounded_half",
                "difference",
                "eq",
                "ge",
                "gt",
                "le",
                "lt",
                "test",
                "max",
                "min",
                "cnt",
                "add",
                "sub",
            ] {
                assert!(
                    views.iter().any(|view| view.0 == mode && view.1 == family),
                    "missing {mode:?} {family}"
                );
            }
            for width in [1, 2, 4] {
                for bytes in [8, 16] {
                    for signed in [false, true] {
                        for family in ["max", "min"] {
                            assert!(
                                views.contains(&(mode, family, width, bytes, signed, 0, false))
                            );
                            if mode == ExecutionMode::A64 || bytes == 8 {
                                assert!(
                                    views.contains(&(mode, family, width, bytes, signed, 1, false)),
                                    "the recording lacks the pair form {mode:?} {family} width {width} bytes {bytes} signed {signed}"
                                );
                            }
                            if mode == ExecutionMode::A64 {
                                assert!(
                                    views.contains(&(mode, family, width, width, signed, 2, false))
                                );
                            }
                        }
                    }
                }
            }
            for family in ["mul", "mla", "mls"] {
                for width in [2, 4] {
                    for lane in 0..16 / width {
                        assert!(
                            elements.contains(&(mode, family, width, lane)),
                            "missing {mode:?} {family} width{width} lane{lane}"
                        );
                    }
                }
            }
            if mode != ExecutionMode::A64 {
                for family in [
                    "and", "bic", "orr", "orn", "eor", "mvn", "bsl", "bit", "bif",
                ] {
                    for bytes in [8, 16] {
                        assert!(
                            views
                                .iter()
                                .any(|v| v.0 == mode && v.1 == family && v.3 == bytes)
                        );
                    }
                }
            } else {
                for family in ["cls", "clz", "rbit", "accumulated_difference", "half_sub"] {
                    assert!(views.iter().any(|v| v.0 == mode && v.1 == family));
                }
                assert!(views.contains(&(mode, "add", 8, 8, false, 1, false)));
            }
        }
    }
}
