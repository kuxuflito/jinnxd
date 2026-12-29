//! Registered AES/SHA rounds and carryless polynomial products.
#![deny(clippy::float_arithmetic)]
pub(crate) mod aes;
pub(crate) mod hash;

use super::{ExecutionMode, GuestState, decode::Entry, vector_permutation::VectorOperand};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Sha1Function {
    Choose,
    Majority,
    Parity,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Operation {
    AesRound { decrypt: bool },
    AesMixColumns { inverse: bool },
    Sha1Hash(Sha1Function),
    Sha1Rotate,
    Sha1Schedule0,
    Sha1Schedule1,
    Sha256Hash { part2: bool },
    Sha256Schedule0,
    Sha256Schedule1,
    Polynomial { bits: u8, widen: bool },
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Crypto {
    pub(crate) operation: Operation,
    pub(crate) destination: VectorOperand,
    pub(crate) n: VectorOperand,
    pub(crate) m: VectorOperand,
}
impl Crypto {
    pub(super) fn decode(mode: ExecutionMode, word: u32, entry: &Entry) -> Option<Self> {
        let a64 = mode == ExecutionMode::A64;
        let size = ((word >> if a64 { 22 } else { 20 }) & 3) as u8;
        let operation = match entry.emitter {
            "Aese_V" | "Aesd_V" => Operation::AesRound {
                decrypt: entry.emitter == "Aesd_V",
            },
            "Aesmc_V" | "Aesimc_V" => Operation::AesMixColumns {
                inverse: entry.emitter == "Aesimc_V",
            },
            "Sha1c_V" => Operation::Sha1Hash(Sha1Function::Choose),
            "Sha1m_V" => Operation::Sha1Hash(Sha1Function::Majority),
            "Sha1p_V" => Operation::Sha1Hash(Sha1Function::Parity),
            "Sha1h_V" => Operation::Sha1Rotate,
            "Sha1su0_V" => Operation::Sha1Schedule0,
            "Sha1su1_V" => Operation::Sha1Schedule1,
            "Sha256h_V" | "Sha256h2_V" => Operation::Sha256Hash {
                part2: entry.emitter == "Sha256h2_V",
            },
            "Sha256su0_V" => Operation::Sha256Schedule0,
            "Sha256su1_V" => Operation::Sha256Schedule1,
            "Pmull_V" => Operation::Polynomial {
                bits: 8 << size,
                widen: true,
            },
            "Vmull_I" if word & (1 << 9) != 0 => Operation::Polynomial {
                // The long factory uses Size=2 for its P64 registration.
                bits: if size == 0 { 8 } else { 64 },
                widen: true,
            },
            "Vmul_I" if word & (1 << if mode == ExecutionMode::Thumb { 28 } else { 24 }) != 0 => {
                Operation::Polynomial {
                    bits: 8 << size,
                    widen: false,
                }
            }
            _ => return None,
        };
        let (mut destination, mut n, mut m) = if a64 {
            let operand = |register| VectorOperand {
                register,
                offset: 0,
                bytes: 16,
            };
            (
                operand((word & 31) as u8),
                operand(((word >> 5) & 31) as u8),
                operand(((word >> 16) & 31) as u8),
            )
        } else {
            let d = (((word >> 18) & 16) | ((word >> 12) & 15)) as u8;
            let n = (((word >> 3) & 16) | ((word >> 16) & 15)) as u8;
            let m = (((word >> 1) & 16) | (word & 15)) as u8;
            let polynomial = matches!(operation, Operation::Polynomial { .. });
            let widen = matches!(operation, Operation::Polynomial { widen: true, .. });
            let quad = !polynomial || (!widen && word & 64 != 0);
            let destination = VectorOperand::a32(d, quad || widen);
            // Two-operand ARM emitters read Qm; three-operand forms read Qn.
            let n = if entry.factory == "OpCode32Simd" {
                m
            } else {
                n
            };
            (
                destination,
                VectorOperand::a32(n, quad),
                VectorOperand::a32(m, quad),
            )
        };
        if a64 && matches!(operation, Operation::Polynomial { .. }) {
            n.offset = if word & (1 << 30) != 0 { 8 } else { 0 };
            m.offset = n.offset;
            n.bytes = 8;
            m.bytes = 8;
            destination.bytes = 16;
        }
        Some(Self {
            operation,
            destination,
            n,
            m,
        })
    }

    pub(crate) fn execute(self, state: &mut GuestState) {
        let d = self.destination.read(state);
        let n = self.n.read(state);
        let m = self.m.read(state);
        let result = match self.operation {
            Operation::AesRound { decrypt } => aes::round(d, n, decrypt),
            Operation::AesMixColumns { inverse } => aes::mix_columns(n, inverse),
            Operation::Sha1Hash(function) => hash::sha1(d, n, m, function),
            Operation::Sha1Rotate => {
                let mut result = [0; 16];
                result[..4].copy_from_slice(
                    &u32::from_le_bytes(n[..4].try_into().unwrap())
                        .rotate_left(30)
                        .to_le_bytes(),
                );
                result
            }
            Operation::Sha1Schedule0 => hash::sha1_schedule0(d, n, m),
            Operation::Sha1Schedule1 => hash::sha1_schedule1(d, n),
            Operation::Sha256Hash { part2 } => hash::sha256(d, n, m, part2),
            Operation::Sha256Schedule0 => hash::sha256_schedule0(d, n),
            Operation::Sha256Schedule1 => hash::sha256_schedule1(d, n, m),
            Operation::Polynomial { bits, widen } => {
                let input_bytes = usize::from(bits / 8);
                let output_bytes = input_bytes * if widen { 2 } else { 1 };
                let mut result = [0; 16];
                for lane in 0..usize::from(self.n.bytes) / input_bytes {
                    let start = lane * input_bytes;
                    let mut a = 0_u64;
                    let mut b = 0_u64;
                    for byte in 0..input_bytes {
                        a |= u64::from(n[start + byte]) << (byte * 8);
                        b |= u64::from(m[start + byte]) << (byte * 8);
                    }
                    let mut product = 0_u128;
                    for bit in 0..bits {
                        if a & (1 << bit) != 0 {
                            product ^= u128::from(b) << bit;
                        }
                    }
                    let target = lane * output_bytes;
                    result[target..target + output_bytes]
                        .copy_from_slice(&product.to_le_bytes()[..output_bytes]);
                }
                result
            }
        };
        self.destination.write(state, result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::{DecodedInstruction, Semantics};
    use std::collections::HashSet;

    #[test]
    fn recording_covers_crypto_families_lane_views_and_aliases() {
        let mut views = HashSet::new();
        let mut source_alias = HashSet::new();
        let mut high_registers = HashSet::new();
        for row in crate::test_fixture("guest-crypto-source.tsv.zst").lines() {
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
            let Semantics::Crypto(value) = decoded.semantics() else {
                panic!("recorded crypto instruction not implemented: {mode:?} {word:08x}");
            };
            let operation = match value.operation {
                Operation::AesRound { decrypt } => format!("aes_round_{decrypt}"),
                Operation::AesMixColumns { inverse } => format!("aes_mix_{inverse}"),
                Operation::Sha1Hash(kind) => format!("sha1_hash_{kind:?}"),
                Operation::Sha1Rotate => "sha1_rotate".into(),
                Operation::Sha1Schedule0 => "sha1_schedule0".into(),
                Operation::Sha1Schedule1 => "sha1_schedule1".into(),
                Operation::Sha256Hash { part2 } => format!("sha256_hash_{part2}"),
                Operation::Sha256Schedule0 => "sha256_schedule0".into(),
                Operation::Sha256Schedule1 => "sha256_schedule1".into(),
                Operation::Polynomial { bits, widen } => format!(
                    "poly_{bits}_{widen}_{}_{}_{}",
                    value.destination.bytes, value.n.offset, value.m.offset
                ),
            };
            views.insert((mode, operation));
            if value.destination.register == value.n.register
                || value.destination.register == value.m.register
            {
                source_alias.insert(mode);
            }
            if value.destination.register >= if mode == ExecutionMode::A64 { 29 } else { 14 } {
                high_registers.insert(mode);
            }
            assert!(!decoded.ends_block());
        }
        for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
            assert!(source_alias.contains(&mode));
            assert!(high_registers.contains(&mode));
            for operation in [
                "aes_round_false",
                "aes_round_true",
                "aes_mix_false",
                "aes_mix_true",
                "sha256_hash_false",
                "sha256_hash_true",
                "sha256_schedule0",
                "sha256_schedule1",
            ] {
                assert!(
                    views.contains(&(mode, operation.into())),
                    "missing {mode:?} {operation}"
                );
            }
            if mode == ExecutionMode::A64 {
                for operation in [
                    "sha1_hash_Choose",
                    "sha1_hash_Majority",
                    "sha1_hash_Parity",
                    "sha1_rotate",
                    "sha1_schedule0",
                    "sha1_schedule1",
                ] {
                    assert!(views.contains(&(mode, operation.into())));
                }
                for bits in [8, 64] {
                    for offset in [0, 8] {
                        assert!(
                            views.contains(&(
                                mode,
                                format!("poly_{bits}_true_16_{offset}_{offset}")
                            ))
                        );
                    }
                }
            } else {
                for bits in [8, 64] {
                    assert!(views.contains(&(mode, format!("poly_{bits}_true_16_0_0"))));
                    assert!(views.contains(&(mode, format!("poly_{bits}_true_16_8_8"))));
                }
                for bytes in [8, 16] {
                    assert!(views.contains(&(mode, format!("poly_8_false_{bytes}_0_0"))));
                }
            }
        }
    }
}
