use super::{
    Binary, GuestState, Operation, Traversal, VectorInteger, VectorOperand, Widening, read_lane,
};
use crate::guest::{ExecutionMode, decode::Entry};

pub(super) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<VectorInteger> {
    let kind = match entry.emitter {
        "Saddl_V" | "Uaddl_V" | "Vaddl_I" => Widening::Binary {
            kind: Binary::Add,
            wide_n: false,
        },
        "Ssubl_V" | "Usubl_V" | "Vsubl_I" => Widening::Binary {
            kind: Binary::Subtract,
            wide_n: false,
        },
        "Saddw_V" | "Uaddw_V" | "Vaddw_I" => Widening::Binary {
            kind: Binary::Add,
            wide_n: true,
        },
        "Ssubw_V" | "Usubw_V" | "Vsubw_I" => Widening::Binary {
            kind: Binary::Subtract,
            wide_n: true,
        },
        "Smull_V" | "Umull_V" | "Smull_Ve" | "Umull_Ve" | "Vmull_I" | "Vmull_1" => {
            Widening::Binary {
                kind: Binary::Multiply,
                wide_n: false,
            }
        }
        "Smlal_V" | "Umlal_V" | "Smlal_Ve" | "Umlal_Ve" | "Vmlal_I" => {
            Widening::MultiplyAccumulate { subtract: false }
        }
        "Smlsl_V" | "Umlsl_V" | "Smlsl_Ve" | "Umlsl_Ve" | "Vmlsl_I" => {
            Widening::MultiplyAccumulate { subtract: true }
        }
        "Sabdl_V" | "Uabdl_V" | "Vabdl_I" => Widening::AbsoluteDifference { accumulate: false },
        "Sabal_V" | "Uabal_V" => Widening::AbsoluteDifference { accumulate: true },
        "Saddlp_V" | "Uaddlp_V" | "Vpaddl" => Widening::PairAdd { accumulate: false },
        "Sadalp_V" | "Uadalp_V" | "Vpadal" => Widening::PairAdd { accumulate: true },
        "Saddlv_V" | "Uaddlv_V" => Widening::AcrossAdd,
        "Vshll2" => Widening::FixedShift,
        _ => return None,
    };
    if entry.emitter == "Vmull_I" && word & 512 != 0 {
        return None; // Polynomial products belong to Crypto.
    }
    let a64 = mode == ExecutionMode::A64;
    let pair = matches!(kind, Widening::PairAdd { .. });
    let fixed_shift = matches!(kind, Widening::FixedShift);
    let across = matches!(kind, Widening::AcrossAdd);
    let wide_n = matches!(kind, Widening::Binary { wide_n: true, .. });
    let selected =
        entry.factory == "OpCodeSimdRegElem" || entry.factory == "OpCode32SimdRegElemLong";
    let size = (word
        >> if a64 {
            22
        } else if pair || fixed_shift {
            18
        } else {
            20
        })
        & 3;
    let element_bytes = 2 << size;
    let signed = if a64 {
        entry.emitter.starts_with('S')
    } else if pair {
        word & 128 == 0
    } else {
        word & (1 << if mode == ExecutionMode::Thumb { 28 } else { 24 }) == 0
    };
    let (destination, n, m, m_element) = if a64 {
        let quad = word & (1 << 30) != 0;
        let upper = quad && !pair && !across;
        let operand = |register, offset, bytes| VectorOperand {
            register,
            offset,
            bytes,
        };
        let element = if selected {
            Some(if size == 1 {
                ((word >> 20) & 1) | ((word >> 20) & 2) | ((word >> 9) & 4)
            } else {
                ((word >> 21) & 1) | ((word >> 10) & 2)
            } as u8)
        } else {
            None
        };
        (
            operand(
                (word & 31) as u8,
                0,
                if across {
                    element_bytes
                } else if pair && !quad {
                    8
                } else {
                    16
                },
            ),
            operand(
                ((word >> 5) & 31) as u8,
                if upper && !wide_n { 8 } else { 0 },
                if wide_n || (pair || across) && quad {
                    16
                } else {
                    8
                },
            ),
            operand(
                ((word >> 16) & if selected && size == 1 { 15 } else { 31 }) as u8,
                if upper && !selected { 8 } else { 0 },
                if selected { 16 } else { 8 },
            ),
            element,
        )
    } else {
        let d = (((word >> 18) & 16) | ((word >> 12) & 15)) as u8;
        let n = (((word >> 3) & 16) | ((word >> 16) & 15)) as u8;
        let m = (((word >> 1) & 16) | (word & 15)) as u8;
        let quad = pair && word & 64 != 0;
        let scalar_index = if size == 1 {
            ((word >> 3) & 1) | ((word >> 4) & 2) | ((word << 2) & 28)
        } else {
            ((word >> 5) & 1) | ((word << 1) & 30)
        };
        (
            VectorOperand::a32(d, if pair { quad } else { true }),
            VectorOperand::a32(if pair || fixed_shift { m } else { n }, wide_n || quad),
            if selected {
                VectorOperand {
                    register: (scalar_index >> (4 - size)) as u8,
                    offset: 0,
                    bytes: 16,
                }
            } else {
                VectorOperand::a32(m, quad)
            },
            if selected {
                Some((scalar_index & ((1 << (4 - size)) - 1)) as u8)
            } else {
                None
            },
        )
    };
    Some(VectorInteger {
        operation: Operation::Widen(kind),
        destination,
        n,
        m,
        element_bytes,
        m_element,
        traversal: Traversal::Parallel,
        signed,
        zero: false,
        a64,
    })
}

impl VectorInteger {
    pub(super) fn execute_widen(self, state: &mut GuestState, kind: Widening) {
        let width = usize::from(self.element_bytes);
        let small = width / 2;
        let d = self.destination.read(state);
        let n = self.n.read(state);
        let m = self.m.read(state);
        let extend = |value: u64, bytes: usize| -> i128 {
            if self.signed {
                let shift = 64 - bytes * 8;
                i128::from(((value << shift) as i64) >> shift)
            } else {
                i128::from(value)
            }
        };
        let mut result = [0; 16];
        for lane in 0..usize::from(self.destination.bytes) / width {
            let old = i128::from(read_lane(d, lane, width));
            let value = match kind {
                Widening::PairAdd { accumulate } => {
                    extend(read_lane(n, lane * 2, small), small)
                        + extend(read_lane(n, lane * 2 + 1, small), small)
                        + if accumulate { old } else { 0 }
                }
                Widening::FixedShift => extend(read_lane(n, lane, small), small) << (small * 8),
                Widening::AcrossAdd => (0..usize::from(self.n.bytes) / small)
                    .map(|index| extend(read_lane(n, index, small), small))
                    .sum(),
                _ => {
                    let n_width = if matches!(kind, Widening::Binary { wide_n: true, .. }) {
                        width
                    } else {
                        small
                    };
                    let a = extend(read_lane(n, lane, n_width), n_width);
                    let b = extend(
                        read_lane(m, usize::from(self.m_element.unwrap_or(lane as u8)), small),
                        small,
                    );
                    match kind {
                        Widening::Binary {
                            kind: Binary::Add, ..
                        } => a + b,
                        Widening::Binary {
                            kind: Binary::Subtract,
                            ..
                        } => a - b,
                        Widening::Binary {
                            kind: Binary::Multiply,
                            ..
                        } => a * b,
                        Widening::MultiplyAccumulate { subtract } => {
                            old + if subtract { -(a * b) } else { a * b }
                        }
                        Widening::AbsoluteDifference { accumulate } => {
                            (a - b).abs() + if accumulate { old } else { 0 }
                        }
                        _ => unreachable!(),
                    }
                }
            } as u64;
            result[lane * width..(lane + 1) * width].copy_from_slice(&value.to_le_bytes()[..width]);
        }
        if self.a64 {
            state.registers.v[usize::from(self.destination.register)] = [0; 2];
        }
        self.destination.write(state, result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::{DecodedInstruction, GuestEvent, Semantics};
    use std::collections::HashSet;

    #[test]
    fn recorded_widening_covers_widths_slices_elements_and_aliases() {
        let mut views = HashSet::new();
        let mut elements = HashSet::new();
        let mut aliases = HashSet::new();
        let widening = crate::test_fixture("guest-vector-widening-decode.tsv");
        let fixed_shift = crate::test_fixture("guest-vector-fixed-shift-decode.tsv");
        for row in widening.lines().chain(fixed_shift.lines()) {
            let f: Vec<_> = row.split('\t').collect();
            let mode = match f[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            let word = u32::from_str_radix(f[1], 16).unwrap();
            let decoded = DecodedInstruction::decode(mode, word).unwrap();
            assert_eq!(decoded.size(), f[3].parse::<u8>().unwrap());
            if f[2] == "Und" {
                assert_eq!(
                    decoded.trap_event(0x1002),
                    Some(GuestEvent::Undefined {
                        address: 0x1002,
                        word: u32::from_str_radix(f[4], 16).unwrap()
                    })
                );
                continue;
            }
            assert!(!matches!(
                decoded.trap_event(0x1002),
                Some(GuestEvent::Undefined { .. })
            ));
            let Semantics::VectorInteger(value) = decoded.semantics() else {
                continue;
            };
            let Operation::Widen(kind) = value.operation else {
                continue;
            };
            let family = match kind {
                Widening::Binary {
                    kind: Binary::Add,
                    wide_n: false,
                } => "addl",
                Widening::Binary {
                    kind: Binary::Subtract,
                    wide_n: false,
                } => "subl",
                Widening::Binary {
                    kind: Binary::Add,
                    wide_n: true,
                } => "addw",
                Widening::Binary {
                    kind: Binary::Subtract,
                    wide_n: true,
                } => "subw",
                Widening::Binary {
                    kind: Binary::Multiply,
                    ..
                } => "mull",
                Widening::MultiplyAccumulate { subtract: false } => "mlal",
                Widening::MultiplyAccumulate { subtract: true } => "mlsl",
                Widening::AbsoluteDifference { accumulate: false } => "abdl",
                Widening::AbsoluteDifference { accumulate: true } => "abal",
                Widening::PairAdd { accumulate: false } => "addlp",
                Widening::PairAdd { accumulate: true } => "adalp",
                Widening::AcrossAdd => "addlv",
                Widening::FixedShift => "fixed_shift",
            };
            views.insert((mode, family, value.element_bytes, value.signed));
            aliases.insert((
                mode,
                family,
                value.destination.register == value.n.register
                    || value.destination.register == value.m.register,
            ));
            if let Some(element) = value.m_element {
                elements.insert((mode, value.element_bytes, element));
            }
        }
        for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
            for family in [
                "addl", "subl", "addw", "subw", "mull", "mlal", "mlsl", "abdl", "addlp", "adalp",
            ] {
                for width in [2, 4, 8] {
                    for signed in [false, true] {
                        assert!(
                            views.contains(&(mode, family, width, signed)),
                            "{mode:?} {family} width={width} signed={signed}"
                        );
                    }
                }
                for alias in [false, true] {
                    assert!(
                        aliases.contains(&(mode, family, alias)),
                        "{mode:?} {family} alias={alias}"
                    );
                }
            }
            for (width, count) in [(4, 8), (8, 4)] {
                for element in 0..count {
                    assert!(
                        elements.contains(&(mode, width, element)),
                        "{mode:?} width={width} element={element}"
                    );
                }
            }
        }
        for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
            for width in [2, 4, 8] {
                assert!(views.contains(&(mode, "fixed_shift", width, false)));
            }
        }
        for family in ["abal", "addlv"] {
            for width in [2, 4, 8] {
                for signed in [false, true] {
                    assert!(views.contains(&(ExecutionMode::A64, family, width, signed)));
                }
            }
        }
    }
}
