//! Vector permutations, register exchange and byte-table lookup.
use super::{ExecutionMode, GuestState, SemanticOptions, decode::Entry};

/// A validated physical vector slice. A32 D registers and upper-half A64 inputs
/// select eight bytes within their 128-bit backing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VectorOperand {
    pub(crate) register: u8,
    pub(crate) offset: u8,
    pub(crate) bytes: u8,
}
impl VectorOperand {
    pub(crate) fn a32(index: u8, quad: bool) -> Self {
        Self {
            register: index / 2,
            offset: if quad { 0 } else { (index & 1) * 8 },
            bytes: if quad { 16 } else { 8 },
        }
    }
    pub(crate) fn read(self, state: &GuestState) -> [u8; 16] {
        let backing = state.registers.v[usize::from(self.register)];
        let backing = (u128::from(backing[1]) << 64) | u128::from(backing[0]);
        let mut result = [0; 16];
        for (index, value) in result[..usize::from(self.bytes)].iter_mut().enumerate() {
            *value = (backing >> ((usize::from(self.offset) + index) * 8)) as u8;
        }
        result
    }
    pub(crate) fn write(self, state: &mut GuestState, value: [u8; 16]) {
        let target = &mut state.registers.v[usize::from(self.register)];
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&target[0].to_le_bytes());
        bytes[8..].copy_from_slice(&target[1].to_le_bytes());
        let range = usize::from(self.offset)..usize::from(self.offset + self.bytes);
        bytes[range].copy_from_slice(&value[..usize::from(self.bytes)]);
        *target = [
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..].try_into().unwrap()),
        ];
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Shuffle {
    Transpose,
    Unzip,
    Zip,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Operation {
    Extract {
        offset: u8,
    },
    Reverse {
        element_bytes: u8,
        container_bytes: u8,
    },
    Shuffle {
        kind: Shuffle,
        element_bytes: u8,
        part: u8,
    },
    Table {
        length: u8,
        extension: bool,
    },
    Swap,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct VectorPermutation {
    pub(crate) operation: Operation,
    pub(crate) destination: VectorOperand,
    pub(crate) n: VectorOperand,
    pub(crate) m: VectorOperand,
    /// A32 shuffle instructions update both destination and m.
    pub(crate) a32: bool,
}
impl VectorPermutation {
    pub(super) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<Self> {
        let a32 = mode != ExecutionMode::A64;
        let size = if a32 {
            (word >> 18) & 3
        } else {
            (word >> 22) & 3
        };
        let element_bytes = 1 << size;
        let operation = match entry.emitter {
            "Ext_V" => Operation::Extract {
                offset: ((word >> 11) & 15) as u8,
            },
            "Vext" => Operation::Extract {
                offset: ((word >> 8) & 15) as u8,
            },
            "Rev16_V" => Operation::Reverse {
                element_bytes,
                container_bytes: 2,
            },
            "Rev32_V" => Operation::Reverse {
                element_bytes,
                container_bytes: 4,
            },
            "Rev64_V" => Operation::Reverse {
                element_bytes,
                container_bytes: 8,
            },
            "Vrev" => Operation::Reverse {
                element_bytes,
                container_bytes: 8 >> ((word >> 7) & 3),
            },
            "Trn1_V" | "Trn2_V" | "Vtrn" => Operation::Shuffle {
                kind: Shuffle::Transpose,
                element_bytes,
                part: u8::from(entry.emitter == "Trn2_V"),
            },
            "Uzp1_V" | "Uzp2_V" | "Vuzp" => Operation::Shuffle {
                kind: Shuffle::Unzip,
                element_bytes,
                part: u8::from(entry.emitter == "Uzp2_V"),
            },
            "Zip1_V" | "Zip2_V" | "Vzip" => Operation::Shuffle {
                kind: Shuffle::Zip,
                element_bytes,
                part: u8::from(entry.emitter == "Zip2_V"),
            },
            "Tbl_V" | "Tbx_V" => Operation::Table {
                length: (((word >> 13) & 3) + 1) as u8,
                extension: entry.emitter == "Tbx_V",
            },
            "Vtbl" => Operation::Table {
                length: (((word >> 8) & 3) + 1) as u8,
                extension: word & 64 != 0,
            },
            "Vswp" => Operation::Swap,
            _ => return None,
        };
        let (destination, n, m) = if a32 {
            let d = (((word >> 18) & 16) | ((word >> 12) & 15)) as u8;
            let n = (((word >> 3) & 16) | ((word >> 16) & 15)) as u8;
            let m = (((word >> 1) & 16) | (word & 15)) as u8;
            let quad = word & 64 != 0 && !matches!(operation, Operation::Table { .. });
            let destination = VectorOperand::a32(d, quad);
            let n = if matches!(operation, Operation::Shuffle { .. } | Operation::Swap) {
                destination
            } else if matches!(operation, Operation::Reverse { .. }) {
                VectorOperand::a32(m, quad)
            } else {
                VectorOperand::a32(n, quad)
            };
            (destination, n, VectorOperand::a32(m, quad))
        } else {
            let bytes = if word & (1 << 30) != 0 { 16 } else { 8 };
            let operand = |register| VectorOperand {
                register,
                offset: 0,
                bytes,
            };
            (
                operand((word & 31) as u8),
                operand(((word >> 5) & 31) as u8),
                operand(((word >> 16) & 31) as u8),
            )
        };
        Some(Self {
            operation,
            destination,
            n,
            m,
            a32,
        })
    }

    pub(crate) fn execute(self, state: &mut GuestState, options: SemanticOptions) {
        let n = self.n.read(state);
        let m = self.m.read(state);
        let bytes = usize::from(self.destination.bytes);
        let mut result = [0; 16];
        match self.operation {
            Operation::Extract { offset } => {
                for (index, value) in result[..bytes].iter_mut().enumerate() {
                    let source = usize::from(offset) + index;
                    *value = if source < bytes {
                        n[source]
                    } else {
                        m[source - bytes]
                    };
                }
            }
            Operation::Reverse {
                element_bytes,
                container_bytes,
            } => {
                let element = usize::from(element_bytes);
                let mask = usize::from(container_bytes - element_bytes);
                for (index, value) in result[..bytes].iter_mut().enumerate() {
                    *value = n[(index & !(element - 1)) ^ mask | (index & (element - 1))];
                }
            }
            Operation::Shuffle {
                kind,
                element_bytes,
                part,
            } => {
                result = shuffle(n, m, bytes, usize::from(element_bytes), kind, part);
                if self.a32 {
                    let second = shuffle(n, m, bytes, usize::from(element_bytes), kind, 1);
                    // Same-register shuffles leave UNKNOWN bits; without SSSE3 they use the
                    // overlapping write order, matching the recorded runs.
                    if !options.ssse3
                        && !matches!(kind, Shuffle::Zip)
                        && self.destination.register == self.m.register
                        && self.destination.offset == self.m.offset
                    {
                        self.write_overlapping_shuffle(state, result, second, kind, element_bytes);
                    } else {
                        self.m.write(state, second);
                        self.destination.write(state, result);
                    }
                    return;
                }
            }
            Operation::Table { length, extension } => {
                self.table(state, m, length, extension);
                return;
            }
            Operation::Swap => {
                self.destination.write(state, m);
                self.m.write(state, n);
                return;
            }
        }
        self.destination.write(state, result);
        if !self.a32 && bytes == 8 {
            state.registers.v[usize::from(self.destination.register)][1] = 0;
        }
    }

    fn write_overlapping_shuffle(
        self,
        state: &mut GuestState,
        first: [u8; 16],
        second: [u8; 16],
        kind: Shuffle,
        element: u8,
    ) {
        let element = usize::from(element);
        let count = usize::from(self.destination.bytes) / element;
        for lane in 0..count {
            if matches!(kind, Shuffle::Transpose) && lane & 1 == 0 {
                continue;
            }
            let d = lane * element;
            let m = if matches!(kind, Shuffle::Transpose) {
                d - element
            } else {
                d
            };
            let mut destination = self.destination.read(state);
            destination[d..d + element].copy_from_slice(&first[d..d + element]);
            self.destination.write(state, destination);
            let mut other = self.m.read(state);
            other[m..m + element].copy_from_slice(&second[m..m + element]);
            self.m.write(state, other);
        }
    }

    fn table(self, state: &mut GuestState, indices: [u8; 16], length: u8, extension: bool) {
        let mut result = self.destination.read(state);
        let table_bytes = if self.a32 { 8 } else { 16 };
        let mut table = [[0; 16]; 4];
        for (slot, entry) in table[..usize::from(length)].iter_mut().enumerate() {
            *entry = self.table_operand(slot).read(state);
        }
        for lane in 0..usize::from(self.destination.bytes) {
            let index = usize::from(indices[lane]);
            if index < usize::from(length) * table_bytes {
                let slot = index / table_bytes;
                let offset = index % table_bytes;
                result[lane] = table[slot][offset];
            } else if !extension {
                result[lane] = 0;
            }
        }
        self.destination.write(state, result);
        if !self.a32 && self.destination.bytes == 8 {
            state.registers.v[usize::from(self.destination.register)][1] = 0;
        }
    }

    fn table_operand(self, slot: usize) -> VectorOperand {
        if self.a32 {
            let index = self.n.register * 2 + self.n.offset / 8 + slot as u8;
            VectorOperand::a32(index, false)
        } else {
            VectorOperand {
                register: (self.n.register + slot as u8) & 31,
                offset: 0,
                bytes: 16,
            }
        }
    }
}

fn shuffle(
    n: [u8; 16],
    m: [u8; 16],
    bytes: usize,
    element: usize,
    kind: Shuffle,
    part: u8,
) -> [u8; 16] {
    let mut result = [0; 16];
    let count = bytes / element;
    for lane in 0..count {
        let (source, index) = match kind {
            Shuffle::Transpose => (
                if lane & 1 == 0 { n } else { m },
                (lane & !1) + usize::from(part),
            ),
            Shuffle::Zip => (
                if lane & 1 == 0 { n } else { m },
                lane / 2 + usize::from(part) * (count / 2),
            ),
            Shuffle::Unzip => (
                if lane < count / 2 { n } else { m },
                (lane % (count / 2)) * 2 + usize::from(part),
            ),
        };
        result[lane * element..(lane + 1) * element]
            .copy_from_slice(&source[index * element..(index + 1) * element]);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::{DecodedInstruction, Semantics};
    use std::collections::HashSet;

    #[test]
    fn recorded_permutation_views_and_table_boundaries() {
        let mut views = HashSet::new();
        let mut table_overlap = false;
        let mut table_wrap = false;
        let mut shared_d = false;
        let mut self_shuffle = false;
        for row in crate::test_fixture("guest-permutation-source.tsv.zst").lines() {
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
            let Semantics::VectorPermutation(value) = decoded.semantics() else {
                panic!("recorded permutation not implemented: {mode:?} {word:08x}");
            };
            let view = match value.operation {
                Operation::Extract { offset } => format!("extract_{offset}"),
                Operation::Reverse {
                    element_bytes,
                    container_bytes,
                } => {
                    format!("reverse_{container_bytes}_{element_bytes}")
                }
                Operation::Shuffle {
                    kind,
                    element_bytes,
                    part,
                } => {
                    let kind = match kind {
                        Shuffle::Transpose => "transpose",
                        Shuffle::Zip => "zip",
                        Shuffle::Unzip => "unzip",
                    };
                    shared_d |= value.a32
                        && value.destination.register == value.m.register
                        && value.destination.offset != value.m.offset;
                    self_shuffle |= value.a32
                        && value.destination.register == value.m.register
                        && value.destination.offset == value.m.offset;
                    format!("{kind}_{element_bytes}_{part}")
                }
                Operation::Table { length, extension } => {
                    table_overlap |= value.a32 && value.destination.register == value.n.register;
                    table_wrap |= !value.a32 && value.n.register + length > 32;
                    format!("table_{length}_{extension}")
                }
                Operation::Swap => "swap".into(),
            };
            views.insert((mode, value.destination.bytes, view));
            assert!(!decoded.ends_block());
        }
        for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
            for bytes in [8, 16] {
                for offset in [0, 1, 7] {
                    assert!(views.contains(&(mode, bytes, format!("extract_{offset}"))));
                }
                for container in [2, 4, 8] {
                    let mut element = 1;
                    while element < container {
                        assert!(views.contains(&(
                            mode,
                            bytes,
                            format!("reverse_{container}_{element}")
                        )));
                        element *= 2;
                    }
                }
                for kind in ["transpose", "zip", "unzip"] {
                    for element in [1, 2, 4] {
                        for part in if mode == ExecutionMode::A64 {
                            0..2
                        } else {
                            0..1
                        } {
                            assert!(views.contains(&(
                                mode,
                                bytes,
                                format!("{kind}_{element}_{part}")
                            )));
                        }
                    }
                    if mode == ExecutionMode::A64 && bytes == 16 {
                        for part in 0..2 {
                            assert!(views.contains(&(mode, bytes, format!("{kind}_8_{part}"))));
                        }
                    }
                }
                if mode != ExecutionMode::A64 {
                    assert!(views.contains(&(mode, bytes, "swap".into())));
                }
            }
            for length in 1..=4 {
                for extension in [false, true] {
                    assert!(views.contains(&(mode, 8, format!("table_{length}_{extension}"))));
                    if mode == ExecutionMode::A64 {
                        assert!(views.contains(&(mode, 16, format!("table_{length}_{extension}"))));
                    }
                }
            }
        }
        assert!(table_overlap, "missing A32 destination/table Q overlap");
        assert!(table_wrap, "missing A64 wrapped table register");
        assert!(shared_d, "missing adjacent D shuffle destinations");
        assert!(self_shuffle, "missing identical shuffle destinations");
    }
}
