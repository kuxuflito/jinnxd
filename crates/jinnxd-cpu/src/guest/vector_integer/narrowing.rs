use super::{GuestState, Narrowing, Operation, Traversal, VectorInteger, VectorOperand, read_lane};
use crate::guest::{ExecutionMode, decode::Entry};

pub(super) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<VectorInteger> {
    let narrowing = match entry.emitter {
        "Xtn_V" | "Vmovn" => Narrowing::Plain,
        "Sqxtn_S" | "Sqxtn_V" => Narrowing::Signed,
        "Sqxtun_S" | "Sqxtun_V" | "Vqmovun" => Narrowing::SignedToUnsigned,
        "Uqxtn_S" | "Uqxtn_V" => Narrowing::Unsigned,
        "Vqmovn" => {
            if word & 64 == 0 {
                Narrowing::Signed
            } else {
                Narrowing::Unsigned
            }
        }
        _ => return None,
    };
    let a64 = mode == ExecutionMode::A64;
    let size = (word >> if a64 { 22 } else { 18 }) & 3;
    let element_bytes = 1 << size;
    let (destination, n) = if a64 {
        let scalar = entry.emitter.ends_with("_S");
        let upper = !scalar && word & (1 << 30) != 0;
        (
            VectorOperand {
                register: (word & 31) as u8,
                offset: if upper { 8 } else { 0 },
                bytes: if scalar { element_bytes } else { 8 },
            },
            VectorOperand {
                register: ((word >> 5) & 31) as u8,
                offset: 0,
                bytes: if scalar { element_bytes * 2 } else { 16 },
            },
        )
    } else {
        let d = (((word >> 18) & 16) | ((word >> 12) & 15)) as u8;
        let m = (((word >> 1) & 16) | (word & 15)) as u8;
        (VectorOperand::a32(d, false), VectorOperand::a32(m, true))
    };
    Some(VectorInteger {
        operation: Operation::Narrow(narrowing),
        destination,
        n,
        m: n,
        element_bytes,
        m_element: None,
        traversal: Traversal::Parallel,
        signed: matches!(narrowing, Narrowing::Signed),
        zero: false,
        a64,
    })
}

impl VectorInteger {
    pub(super) fn execute_narrow(self, state: &mut GuestState, mode: Narrowing) {
        let source = self.n.read(state);
        let width = usize::from(self.element_bytes);
        let mut result = [0; 16];
        for index in 0..usize::from(self.destination.bytes) / width {
            let (value, saturated) = self.narrow_value(mode, read_lane(source, index, width * 2));
            if saturated {
                state.registers.fpsr |= 1 << 27;
            }
            result[index * width..(index + 1) * width]
                .copy_from_slice(&value.to_le_bytes()[..width]);
        }
        if self.a64 && self.destination.offset == 0 {
            state.registers.v[usize::from(self.destination.register)] = [0; 2];
        }
        self.destination.write(state, result);
    }

    pub(super) fn narrow_value(self, mode: Narrowing, value: u64) -> (u64, bool) {
        if matches!(mode, Narrowing::Plain) {
            return (value, false);
        }
        let bits = u32::from(self.element_bytes) * 8;
        let value = if matches!(mode, Narrowing::Signed | Narrowing::SignedToUnsigned) {
            i128::from(((value << (64 - bits * 2)) as i64) >> (64 - bits * 2))
        } else {
            i128::from(value)
        };
        let (minimum, maximum) = if matches!(mode, Narrowing::Signed) {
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
    use crate::guest::{DecodedInstruction, Semantics};
    use std::collections::HashSet;

    #[test]
    fn recorded_narrowing_modes_widths_retained_halves_and_aliases() {
        let mut views = HashSet::new();
        let mut aliases = HashSet::new();
        let mut high_registers = HashSet::new();
        for line in include_str!("../../../tests/data/guest-vector-narrowing-decode.tsv").lines() {
            let f: Vec<_> = line.split('\t').collect();
            let mode = match f[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            let decoded =
                DecodedInstruction::decode(mode, u32::from_str_radix(f[1], 16).unwrap()).unwrap();
            let Semantics::VectorInteger(value) = decoded.semantics() else {
                continue;
            };
            let Operation::Narrow(kind) = value.operation else {
                continue;
            };
            let family = match kind {
                Narrowing::Plain => "plain",
                Narrowing::Signed => "signed",
                Narrowing::Unsigned => "unsigned",
                Narrowing::SignedToUnsigned => "mixed",
            };
            views.insert((
                mode,
                family,
                value.element_bytes,
                value.destination.bytes,
                value.destination.offset,
                f[2].ends_with("_S"),
            ));
            aliases.insert((mode, family, value.destination.register == value.n.register));
            if value.destination.register >= if mode == ExecutionMode::A64 { 31 } else { 14 } {
                high_registers.insert((mode, family));
            }
        }
        for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
            for family in ["plain", "signed", "unsigned", "mixed"] {
                for width in [1, 2, 4] {
                    for offset in [0, 8] {
                        assert!(
                            views.contains(&(mode, family, width, 8, offset, false)),
                            "{mode:?} {family} width={width} offset={offset}"
                        );
                    }
                    if mode == ExecutionMode::A64 && family != "plain" {
                        assert!(views.contains(&(mode, family, width, width, 0, true)));
                    }
                }
                for alias in [false, true] {
                    assert!(aliases.contains(&(mode, family, alias)));
                }
                assert!(high_registers.contains(&(mode, family)));
            }
        }
    }
}
