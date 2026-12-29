use super::{Saturating, VectorInteger};

impl VectorInteger {
    pub(super) fn saturate(self, kind: Saturating, a: u64, b: u64, d: u64) -> (u64, bool) {
        let bits = u32::from(self.element_bytes) * 8;
        let signed = |value: u64| i128::from(((value << (64 - bits)) as i64) >> (64 - bits));
        let numeric = |value| {
            if self.signed {
                signed(value)
            } else {
                i128::from(value)
            }
        };
        let (a_numeric, b_numeric) = (numeric(a), numeric(b));
        let value = match kind {
            Saturating::Add => a_numeric + b_numeric,
            Saturating::Subtract => a_numeric - b_numeric,
            Saturating::Absolute => a_numeric.abs(),
            Saturating::Negate => -a_numeric,
            Saturating::DoublingMultiplyHigh { round } => {
                (a_numeric * b_numeric + if round { 1 << (bits - 2) } else { 0 }) >> (bits - 1)
            }
            Saturating::MixedAccumulate => {
                numeric(d)
                    + if self.signed {
                        i128::from(a)
                    } else {
                        signed(a)
                    }
            }
        };
        let (minimum, maximum) = if self.signed {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        } else {
            (0, (1i128 << bits) - 1)
        };
        let clamped = value.clamp(minimum, maximum);
        (clamped as u64, clamped != value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::{DecodedInstruction, ExecutionMode, Semantics};
    use std::collections::HashSet;

    #[test]
    fn recorded_saturation_widths_elements_and_aliases() {
        let mut views = HashSet::new();
        let mut elements = HashSet::new();
        let mut aliases = HashSet::new();
        for line in include_str!("../../../tests/data/guest-vector-saturation-decode.tsv").lines() {
            let fields: Vec<_> = line.split('\t').collect();
            let mode = match fields[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            let decoded =
                DecodedInstruction::decode(mode, u32::from_str_radix(fields[1], 16).unwrap())
                    .unwrap();
            let Semantics::VectorInteger(value) = decoded.semantics() else {
                continue;
            };
            let super::super::Operation::Saturating(kind) = value.operation else {
                continue;
            };
            let family = match kind {
                Saturating::Add => "add",
                Saturating::Subtract => "sub",
                Saturating::Absolute => "abs",
                Saturating::Negate => "neg",
                Saturating::DoublingMultiplyHigh { round: false } => "mulh",
                Saturating::DoublingMultiplyHigh { round: true } => "rmulh",
                Saturating::MixedAccumulate => "mixed",
            };
            let scalar = fields[2].ends_with("_S");
            views.insert((
                mode,
                family,
                value.signed,
                value.element_bytes,
                value.destination.bytes,
                scalar,
            ));
            if let Some(index) = value.m_element {
                elements.insert((family, value.element_bytes, index));
            }
            aliases.insert((mode, family, value.destination.register == value.n.register));
        }
        for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
            for family in ["add", "sub"] {
                for signed in [false, true] {
                    for width in [1, 2, 4, 8] {
                        for bytes in [8, 16] {
                            if mode == ExecutionMode::A64 && width == 8 && bytes == 8 {
                                continue;
                            }
                            assert!(
                                views.contains(&(mode, family, signed, width, bytes, false)),
                                "{mode:?} {family} signed={signed} width={width} bytes={bytes}"
                            );
                        }
                        if mode == ExecutionMode::A64 {
                            assert!(views.contains(&(mode, family, signed, width, width, true)));
                        }
                    }
                }
            }
            for family in ["mulh", "rmulh"] {
                for width in [2, 4] {
                    for bytes in [8, 16] {
                        assert!(views.contains(&(mode, family, true, width, bytes, false)));
                    }
                    if mode == ExecutionMode::A64 {
                        assert!(views.contains(&(mode, family, true, width, width, true)));
                        for index in 0..16 / width {
                            assert!(
                                elements.contains(&(family, width, index)),
                                "{family} width={width} index={index}"
                            );
                        }
                    }
                }
            }
            for family in ["add", "sub", "mulh", "rmulh"] {
                for alias in [false, true] {
                    assert!(aliases.contains(&(mode, family, alias)));
                }
            }
        }
        for (family, signed) in [
            ("abs", true),
            ("neg", true),
            ("mixed", false),
            ("mixed", true),
        ] {
            for width in [1, 2, 4, 8] {
                assert!(views.contains(&(ExecutionMode::A64, family, signed, width, width, true)));
                for bytes in [8, 16] {
                    if width == 8 && bytes == 8 {
                        continue;
                    }
                    assert!(views.contains(&(
                        ExecutionMode::A64,
                        family,
                        signed,
                        width,
                        bytes,
                        false
                    )));
                }
            }
        }
    }
}
