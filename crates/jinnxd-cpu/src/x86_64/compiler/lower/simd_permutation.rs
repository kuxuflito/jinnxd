use super::super::packed::Packed as P;
use super::super::packed::SELECT_HIGH_QWORD;
use super::super::packed::SWAP_ADJACENT_DWORDS;
use super::Builder;
use crate::guest::{
    DecodedInstruction, Semantics,
    vector_permutation::{Operation, Shuffle, VectorOperand, VectorPermutation},
};

impl Builder {
    pub(super) fn simd_permutation(&mut self, decoded: DecodedInstruction) -> bool {
        let Semantics::VectorPermutation(value) = decoded.semantics() else {
            return false;
        };
        if value.a32
            && value.destination.offset == 8
            && matches!(value.operation, Operation::Reverse { .. })
        {
            let n = self.read_vector(value.n.register);
            let n = if value.n.offset == 8 {
                n
            } else {
                self.packed(P::Punpcklqdq, n, n)
            };
            let result = self.permutation_result(value, n, n);
            let old = self.read_vector(value.destination.register);
            let result = self.packed_immediate(P::Shufpd, old, result, SELECT_HIGH_QWORD);
            self.write_vector(value.destination.register, result);
            return true;
        }
        let n = self.vector_view(value.n);
        let m = if matches!(value.operation, Operation::Reverse { .. }) {
            n
        } else {
            self.vector_view(value.m)
        };
        let (mut result, second) = if value.a32 {
            match value.operation {
                Operation::Shuffle {
                    kind,
                    element_bytes,
                    ..
                } => {
                    let (first, second) = self.shuffle_results::<true>(
                        n,
                        m,
                        kind,
                        element_bytes,
                        value.destination.bytes,
                        0,
                    );
                    (first, Some(second))
                }
                Operation::Swap => (m, Some(n)),
                _ => (self.permutation_result(value, n, m), None),
            }
        } else {
            (self.permutation_result(value, n, m), None)
        };
        if value.a32 {
            if let Some(second) = second {
                if let Operation::Shuffle {
                    kind,
                    element_bytes,
                    ..
                } = value.operation
                {
                    // Without SSSE3, same-register shuffles give different UNKNOWN results
                    // from the scalar fallback, matching the recorded runs.
                    if !decoded.options().ssse3
                        && value.destination.register == value.m.register
                        && value.destination.offset == value.m.offset
                    {
                        result = match kind {
                            Shuffle::Unzip => second,
                            Shuffle::Transpose => {
                                let mask: u128 = (0..16)
                                    .filter(|i| (i / element_bytes) % 2 == 0)
                                    .fold(0, |mask, i| mask | (255u128 << (i * 8)));
                                let mask = self.vector_constant(mask as u64, (mask >> 64) as u64);
                                self.vector_select(mask, second, result)
                            }
                            Shuffle::Zip => result,
                        };
                    }
                    self.write_a32_vector_view(value.m, second);
                    self.write_a32_vector_view(value.destination, result);
                } else {
                    self.write_a32_vector_view(value.destination, result);
                    self.write_a32_vector_view(value.m, second);
                }
            } else {
                self.write_a32_vector_view(value.destination, result);
            }
        } else {
            let result = self.vector_clear(result, value.destination.bytes);
            self.write_vector(value.destination.register, result);
        }
        true
    }
    fn shuffle_results<const BOTH: bool>(
        &mut self,
        n: regalloc2::VReg,
        m: regalloc2::VReg,
        kind: Shuffle,
        element: u8,
        bytes: u8,
        part: u8,
    ) -> (regalloc2::VReg, regalloc2::VReg) {
        let (low, high) = match element {
            1 => (P::Punpcklbw, P::Punpckhbw),
            2 => (P::Punpcklwd, P::Punpckhwd),
            4 => (P::Punpckldq, P::Punpckhdq),
            8 => (P::Punpcklqdq, P::Punpckhqdq),
            _ => unreachable!(),
        };
        let (n, m) = match kind {
            Shuffle::Zip | Shuffle::Unzip if bytes == 8 => {
                let combined = self.packed(
                    if matches!(kind, Shuffle::Zip) {
                        low
                    } else {
                        P::Punpcklqdq
                    },
                    n,
                    m,
                );
                (combined, combined)
            }
            Shuffle::Zip => (n, m),
            Shuffle::Transpose | Shuffle::Unzip if element == 8 => (n, m),
            Shuffle::Transpose | Shuffle::Unzip => {
                let mask = std::array::from_fn(|i| {
                    ((i as u8 % 8) / element) * element * 2
                        + i as u8 % element
                        + if i >= 8 { element } else { 0 }
                });
                (self.shuffle_bytes(n, mask), self.shuffle_bytes(m, mask))
            }
        };
        let mut result = |part| match kind {
            Shuffle::Zip if bytes == 8 => {
                if part == 0 {
                    n
                } else {
                    self.packed_unary(P::Psrldq, n, 8)
                }
            }
            Shuffle::Unzip if bytes == 8 => self.shuffle_bytes(
                n,
                std::array::from_fn(|i| {
                    if i >= 8 {
                        0x80
                    } else {
                        (i as u8 / element) * element * 2 + i as u8 % element + part * element
                    }
                }),
            ),
            _ => {
                let (low, high) = if matches!(kind, Shuffle::Unzip) {
                    (P::Punpcklqdq, P::Punpckhqdq)
                } else {
                    (low, high)
                };
                self.packed(if part == 0 { low } else { high }, n, m)
            }
        };
        let first = result(if BOTH { 0 } else { part });
        let second = if BOTH { result(1) } else { first };
        (first, second)
    }
    fn permutation_result(
        &mut self,
        value: VectorPermutation,
        n: regalloc2::VReg,
        m: regalloc2::VReg,
    ) -> regalloc2::VReg {
        let bytes = value.destination.bytes;
        match value.operation {
            Operation::Extract { offset: 8 } if bytes == 16 && n == m => {
                self.packed_unary(P::Pshufd, n, 0x4e)
            }
            Operation::Extract { offset } if value.a32 && bytes == 8 => {
                if offset == 0 {
                    n
                } else {
                    let combined = self.packed(P::Punpcklqdq, n, m);
                    self.packed_unary(P::Psrldq, combined, offset)
                }
            }
            Operation::Extract { offset } if value.a32 && self.simd_features.ssse3 => {
                self.packed_immediate(P::Palignr, m, n, offset)
            }
            Operation::Extract { offset } => {
                let n = self.vector_clear(n, bytes);
                let n = self.packed_unary(P::Psrldq, n, offset);
                let m = self.packed_unary(P::Pslldq, m, bytes - offset);
                let m = self.vector_clear(m, bytes);
                self.packed(P::Por, n, m)
            }
            Operation::Reverse {
                element_bytes: 4,
                container_bytes: 8,
            } => self.packed_unary(P::Pshufd, n, SWAP_ADJACENT_DWORDS),
            Operation::Reverse {
                element_bytes,
                container_bytes,
            } => self.shuffle_bytes(
                n,
                std::array::from_fn(|i| {
                    let i = i as u8;
                    (i / container_bytes) * container_bytes + container_bytes
                        - element_bytes
                        - (i % container_bytes / element_bytes) * element_bytes
                        + i % element_bytes
                }),
            ),
            Operation::Shuffle {
                kind,
                element_bytes,
                part,
            } => {
                self.shuffle_results::<false>(n, m, kind, element_bytes, bytes, part)
                    .0
            }
            Operation::Table { length, extension } if value.a32 && !self.simd_features.ssse3 => {
                self.a32_table_sse2(value, m, length, extension)
            }
            Operation::Table { length, extension } if !self.simd_features.ssse3 => self.table_sse2(
                value.destination.register,
                value.n.register,
                m,
                length,
                bytes,
                extension,
            ),
            Operation::Table { length, extension } => {
                let stride = if value.a32 { 8 } else { 16 };
                let limit = self.splat(u64::from(stride - 1), 1);
                let invalid = self.packed(P::Pcmpgtb, m, limit);
                let indices = self.packed(P::Por, m, invalid);
                let mut result = self.packed(P::Pshufb, n, indices);
                for index in 1..length {
                    let table = if value.a32 {
                        self.vector_view(VectorOperand::a32(
                            (value.n.register * 2 + value.n.offset / 8 + index) & 31,
                            false,
                        ))
                    } else {
                        self.read_vector((value.n.register + index) & 31)
                    };
                    let base = self.splat(u64::from(index * stride), 1);
                    let index = self.packed(P::Psubb, m, base);
                    let invalid = self.packed(P::Pcmpgtb, index, limit);
                    let index = self.packed(P::Por, index, invalid);
                    let part = self.packed(P::Pshufb, table, index);
                    result = self.packed(P::Por, result, part);
                }
                if extension {
                    let limit = self.splat(u64::from(length * stride - 1), 1);
                    let zero = self.vector_zero();
                    let positive = self.packed(P::Pcmpgtb, m, limit);
                    let negative = self.packed(P::Pcmpgtb, zero, m);
                    let invalid = self.packed(P::Por, positive, negative);
                    let d = self.vector_view(value.destination);
                    let keep = self.packed(P::Pand, d, invalid);
                    result = self.packed(P::Por, result, keep);
                }
                result
            }
            Operation::Swap => m,
        }
    }
}
