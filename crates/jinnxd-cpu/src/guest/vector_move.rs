//! Register transfers and modified SIMD immediates.
use super::{ExecutionMode, GuestState, decode::Entry};
use crate::a64::fp::expand_immediate;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Lane {
    pub(crate) vector: u8,
    pub(crate) offset: u8,
    pub(crate) bits: u8,
}
impl Lane {
    fn single(index: u8) -> Self {
        Self {
            vector: index / 4,
            offset: (index % 4) * 32,
            bits: 32,
        }
    }
    fn double(index: u8) -> Self {
        Self {
            vector: index / 2,
            offset: (index % 2) * 64,
            bits: 64,
        }
    }
    fn read(self, state: &GuestState) -> u64 {
        let value = state.registers.v[usize::from(self.vector)];
        (((u128::from(value[1]) << 64) | u128::from(value[0])) >> self.offset) as u64
            & mask(self.bits)
    }
    fn write(self, state: &mut GuestState, value: u128, clear_upper: bool) {
        let target = &mut state.registers.v[usize::from(self.vector)];
        let old = (u128::from(target[1]) << 64) | u128::from(target[0]);
        let mask = if self.bits == 128 {
            u128::MAX
        } else {
            (1u128 << self.bits) - 1
        };
        let value = (old & !(mask << self.offset)) | ((value & mask) << self.offset);
        *target = [
            value as u64,
            if clear_upper { 0 } else { (value >> 64) as u64 },
        ];
    }
}
fn mask(bits: u8) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Source {
    General(u8),
    Lane(Lane),
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum ImmediateOperation {
    Copy,
    Not,
    Or,
    Clear,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum VectorMove {
    General {
        to_gp: bool,
        signed: bool,
        register: u8,
        lane: Lane,
    },
    PairGeneral {
        to_gp: bool,
        single: bool,
        register: u8,
        second: u8,
        vector: u8,
    },
    Duplicate {
        source: Source,
        destination: u8,
        size: u8,
        quad: bool,
    },
    Immediate {
        destination: Lane,
        pattern: u64,
        operation: ImmediateOperation,
        clear_upper: bool,
    },
    Select {
        destination: u8,
        n: u8,
        m: u8,
        double: bool,
        condition: u8,
    },
    SelectA32 {
        destination: Lane,
        n: Lane,
        m: Lane,
        condition: u8,
    },
}
impl VectorMove {
    pub(super) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<Self> {
        if mode == ExecutionMode::A64 {
            if entry.emitter == "Fcsel_S" {
                return Some(Self::Select {
                    destination: (word & 31) as u8,
                    n: ((word >> 5) & 31) as u8,
                    m: ((word >> 16) & 31) as u8,
                    double: word & (1 << 22) != 0,
                    condition: ((word >> 12) & 15) as u8,
                });
            }
            let operation = match entry.emitter {
                "Fmov_Vi" | "Movi_V" => ImmediateOperation::Copy,
                "Mvni_V" => ImmediateOperation::Not,
                "Orr_Vi" => ImmediateOperation::Or,
                "Bic_Vi" => ImmediateOperation::Clear,
                _ => return None,
            };
            let immediate = ((word >> 5) & 31) | ((word >> 11) & 224);
            let (value, size) = modified_immediate(
                ((word >> 12) & 15) as u8,
                word & (1 << 29) != 0,
                u64::from(immediate),
            );
            let pattern = if entry.emitter == "Fmov_Vi" {
                value
            } else {
                replicate(value, 8 << size)
            };
            return Some(Self::Immediate {
                destination: Lane {
                    vector: (word & 31) as u8,
                    offset: 0,
                    bits: if word & (1 << 30) != 0 { 128 } else { 64 },
                },
                pattern,
                operation,
                clear_upper: word & (1 << 30) == 0,
            });
        }
        let register = ((word >> 12) & 15) as u8;
        let to_gp = word & (1 << 20) != 0;
        let d = (((word >> 18) & 16) | ((word >> 12) & 15)) as u8;
        match entry.emitter {
            "Vsel" => {
                let double = word & (1 << 8) != 0;
                let (destination, n, m) = if double {
                    (
                        Lane::double(d),
                        Lane::double((((word >> 3) & 16) | ((word >> 16) & 15)) as u8),
                        Lane::double((((word >> 1) & 16) | (word & 15)) as u8),
                    )
                } else {
                    (
                        Lane::single((((word >> 22) & 1) | ((word >> 11) & 30)) as u8),
                        Lane::single((((word >> 7) & 1) | ((word >> 15) & 30)) as u8),
                        Lane::single((((word >> 5) & 1) | ((word << 1) & 30)) as u8),
                    )
                };
                Some(Self::SelectA32 {
                    destination,
                    n,
                    m,
                    condition: [0, 6, 10, 12][((word >> 20) & 3) as usize],
                })
            }
            "Vmov_GS" => {
                let index = (((word >> 7) & 1) | ((word >> 15) & 30)) as u8;
                Some(Self::General {
                    to_gp,
                    signed: false,
                    register,
                    lane: Lane::single(index),
                })
            }
            "Vmov_G1" => {
                let opc = (((word >> 23) & 1) << 4) | (((word >> 21) & 3) << 2) | ((word >> 5) & 3);
                let (size, index) = if opc & 8 != 0 {
                    (0, opc & 7)
                } else if opc & 9 == 1 {
                    (1, (opc >> 1) & 3)
                } else {
                    (2, (opc >> 2) & 1)
                };
                let vd = (((word >> 3) & 16) | ((word >> 16) & 15)) as u8;
                Some(Self::General {
                    to_gp,
                    signed: word & (1 << 23) == 0,
                    register,
                    lane: Lane {
                        vector: vd / 2,
                        offset: (vd % 2) * 64 + (index as u8) * (8 << size),
                        bits: 8 << size,
                    },
                })
            }
            "Vmov_G2" | "Vmov_GD" => {
                let single = entry.emitter == "Vmov_G2";
                let vector = if single {
                    ((word >> 5) & 1) | ((word << 1) & 30)
                } else {
                    ((word >> 1) & 16) | (word & 15)
                };
                Some(Self::PairGeneral {
                    to_gp,
                    single,
                    register,
                    second: ((word >> 16) & 15) as u8,
                    vector: vector as u8,
                })
            }
            "Vdup" => {
                let size = 2 - (((word >> 21) & 2) | ((word >> 5) & 1));
                Some(Self::Duplicate {
                    source: Source::General(register),
                    destination: (((word >> 3) & 16) | ((word >> 16) & 15)) as u8,
                    size: size as u8,
                    quad: word & (1 << 21) != 0,
                })
            }
            "Vdup_1" => {
                let opc = (word >> 16) & 15;
                let size = opc.trailing_zeros() as u8;
                let index = (opc >> (size + 1)) as u8;
                let vm = (((word >> 1) & 16) | (word & 15)) as u8;
                Some(Self::Duplicate {
                    source: Source::Lane(Lane {
                        vector: vm / 2,
                        offset: (vm % 2) * 64 + index * (8 << size),
                        bits: 8 << size,
                    }),
                    destination: d,
                    size,
                    quad: word & 64 != 0,
                })
            }
            "Vmov_I" | "Vmvn_II" | "Vorr_II" | "Vbic_II" => {
                let operation = match entry.emitter {
                    "Vmvn_II" => ImmediateOperation::Not,
                    "Vorr_II" => ImmediateOperation::Or,
                    "Vbic_II" => ImmediateOperation::Clear,
                    _ => ImmediateOperation::Copy,
                };
                if entry.factory == "OpCode32SimdImm44" {
                    let double = word & (1 << 8) != 0;
                    let immediate = u64::from((word & 15) | ((word >> 12) & 240));
                    let destination = if double {
                        Lane::double(d)
                    } else {
                        Lane::single((((word >> 22) & 1) | ((word >> 11) & 30)) as u8)
                    };
                    return Some(Self::Immediate {
                        destination,
                        pattern: expand_immediate(immediate, double),
                        operation,
                        clear_upper: false,
                    });
                }
                let immediate = u64::from(
                    (word & 15)
                        | ((word >> 12) & 112)
                        | ((word >> if mode == ExecutionMode::Thumb { 21 } else { 17 }) & 128),
                );
                let (value, size) =
                    modified_immediate(((word >> 8) & 15) as u8, word & 32 != 0, immediate);
                let mut destination = Lane::double(d);
                if word & 64 != 0 {
                    destination.bits = 128;
                }
                Some(Self::Immediate {
                    destination,
                    pattern: replicate(value, 8 << size),
                    operation,
                    clear_upper: false,
                })
            }
            _ => None,
        }
    }
    pub(crate) fn ends_block(self) -> bool {
        matches!(
            self,
            Self::General {
                to_gp: true,
                register: 15,
                ..
            } | Self::PairGeneral {
                to_gp: true,
                register: 15,
                ..
            } | Self::PairGeneral {
                to_gp: true,
                second: 15,
                ..
            }
        )
    }
    pub(crate) fn execute(self, state: &mut GuestState) -> Option<u64> {
        match self {
            Self::General {
                to_gp,
                signed,
                register,
                lane,
            } => {
                if to_gp {
                    let value = lane.read(state);
                    let value = if signed {
                        ((value << (64 - lane.bits)) as i64 >> (64 - lane.bits)) as u32
                    } else {
                        value as u32
                    };
                    state.write_r(register, value);
                    if register == 15 {
                        return Some(state.pc);
                    }
                } else {
                    lane.write(state, u128::from(state.read_r(register)), false);
                }
            }
            Self::PairGeneral {
                to_gp,
                single,
                register,
                second,
                vector,
            } => {
                let low = if single {
                    Lane::single(vector)
                } else {
                    Lane::double(vector)
                };
                if to_gp {
                    let value = low.read(state);
                    state.write_r(register, value as u32);
                    if register == 15 {
                        return Some(state.pc);
                    }
                    let high = if single {
                        Lane::single(vector + 1).read(state)
                    } else {
                        value >> 32
                    };
                    state.write_r(second, high as u32);
                    if second == 15 {
                        return Some(state.pc);
                    }
                } else {
                    let first = u64::from(state.read_r(register));
                    let next = u64::from(state.read_r(second));
                    if single {
                        low.write(state, u128::from(first), false);
                        Lane::single(vector + 1).write(state, u128::from(next), false);
                    } else {
                        low.write(state, u128::from(first | (next << 32)), false);
                    }
                }
            }
            Self::Duplicate {
                source,
                destination,
                size,
                quad,
            } => {
                let value = match source {
                    Source::General(index) => u64::from(state.read_r(index)),
                    Source::Lane(lane) => lane.read(state),
                };
                let value = replicate(value, 8 << size);
                state.write_d(destination, value);
                if quad {
                    state.write_d(destination | 1, value);
                }
            }
            Self::Immediate {
                destination,
                pattern,
                operation,
                clear_upper,
            } => {
                let pattern = u128::from(pattern) | (u128::from(pattern) << 64);
                let old = state.registers.v[usize::from(destination.vector)];
                let old = ((u128::from(old[1]) << 64) | u128::from(old[0])) >> destination.offset;
                let result = match operation {
                    ImmediateOperation::Copy => pattern,
                    ImmediateOperation::Not => !pattern,
                    ImmediateOperation::Or => old | pattern,
                    ImmediateOperation::Clear => old & !pattern,
                };
                destination.write(state, result, clear_upper);
            }
            Self::Select {
                destination,
                n,
                m,
                double,
                condition,
            } => {
                let source = if crate::a64::condition_holds(condition, state.registers.nzcv()) {
                    n
                } else {
                    m
                };
                let value =
                    state.registers.v[usize::from(source)][0] & mask(if double { 64 } else { 32 });
                state.registers.v[usize::from(destination)] = [value, 0];
            }
            Self::SelectA32 {
                destination,
                n,
                m,
                condition,
            } => {
                let source = if crate::a64::condition_holds(condition, state.registers.nzcv()) {
                    n
                } else {
                    m
                };
                destination.write(state, u128::from(source.read(state)), false);
            }
        }
        None
    }
}
fn replicate(value: u64, bits: u8) -> u64 {
    let value = value & mask(bits);
    let mut result = 0;
    for offset in (0..64).step_by(usize::from(bits)) {
        result |= value << offset;
    }
    result
}
fn modified_immediate(mode: u8, op: bool, value: u64) -> (u64, u8) {
    match mode >> 1 {
        0..=3 => (value << ((mode >> 1) * 8), 2),
        4..=5 => (value << (((mode >> 1) & 1) * 8), 1),
        6 => {
            let shift = 8 << (mode & 1);
            ((value << shift) | ((1 << shift) - 1), 2)
        }
        _ => match (mode & 1, op) {
            (0, false) => (value * 0x0101010101010101, 3),
            (0, true) => {
                let mut result = 0;
                for bit in 0..8 {
                    if value & (1 << bit) != 0 {
                        result |= 255u64 << (bit * 8);
                    }
                }
                (result, 3)
            }
            (1, false) => {
                let value = expand_immediate(value, false);
                (value | (value << 32), 3)
            }
            _ => (expand_immediate(value, true), 3),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::{DecodedInstruction, Semantics};
    use std::collections::HashSet;

    #[test]
    fn recorded_movement_covers_admitted_transfer_views() {
        let mut views = HashSet::new();
        for row in crate::test_fixture("guest-movement-source.tsv.zst").lines() {
            let fields: Vec<_> = row.split('\t').collect();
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
            let Semantics::VectorMove(value) = decoded.semantics() else {
                continue;
            };
            let view = match value {
                VectorMove::General { to_gp, lane, .. } => format!(
                    "general_{}_{}",
                    if to_gp { "to" } else { "from" },
                    lane.bits
                ),
                VectorMove::PairGeneral { to_gp, single, .. } => format!(
                    "pair_{}_{}",
                    if to_gp { "to" } else { "from" },
                    if single { "single" } else { "double" }
                ),
                VectorMove::Duplicate { source, .. } => {
                    if matches!(source, Source::General(_)) {
                        "duplicate_general".into()
                    } else {
                        "duplicate_lane".into()
                    }
                }
                VectorMove::Immediate { operation, .. } => match operation {
                    ImmediateOperation::Copy => "immediate_copy",
                    ImmediateOperation::Not => "immediate_not",
                    ImmediateOperation::Or => "immediate_or",
                    ImmediateOperation::Clear => "immediate_clear",
                }
                .into(),
                VectorMove::Select { .. } | VectorMove::SelectA32 { .. } => "select".into(),
            };
            views.insert((mode, view));
            if matches!(
                value,
                VectorMove::General {
                    to_gp: true,
                    register: 15,
                    ..
                } | VectorMove::PairGeneral {
                    to_gp: true,
                    register: 15,
                    ..
                } | VectorMove::PairGeneral {
                    to_gp: true,
                    second: 15,
                    ..
                }
            ) {
                assert!(decoded.ends_block());
            }
        }
        for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
            for view in [
                "immediate_copy",
                "immediate_not",
                "immediate_or",
                "immediate_clear",
            ] {
                assert!(
                    views.contains(&(mode, view.into())),
                    "missing {mode:?} {view}"
                );
            }
        }
        assert!(views.contains(&(ExecutionMode::A64, "select".into())));
        for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
            for direction in ["to", "from"] {
                for bits in [8, 16, 32] {
                    let view = format!("general_{direction}_{bits}");
                    assert!(
                        views.contains(&(mode, view.clone())),
                        "missing {mode:?} {view}"
                    );
                }
                for format in ["single", "double"] {
                    let view = format!("pair_{direction}_{format}");
                    assert!(
                        views.contains(&(mode, view.clone())),
                        "missing {mode:?} {view}"
                    );
                }
            }
            for view in ["duplicate_general", "duplicate_lane"] {
                assert!(
                    views.contains(&(mode, view.into())),
                    "missing {mode:?} {view}"
                );
            }
        }
    }
}
