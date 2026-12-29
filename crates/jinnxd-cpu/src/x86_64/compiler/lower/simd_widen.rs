use super::super::packed::Packed as P;
use super::Builder;
use crate::guest::{
    vector_integer::{Binary, Narrowing, Operation, Shift, VectorInteger, Widening},
    vector_permutation::VectorOperand,
};
use regalloc2::VReg;

impl Builder {
    pub(super) fn vector_view(&mut self, operand: VectorOperand) -> VReg {
        let value = self.read_vector(operand.register);
        if operand.offset == 0 {
            value
        } else {
            self.packed_unary(P::Psrldq, value, operand.offset)
        }
    }
    pub(super) fn write_vector_view(&mut self, operand: VectorOperand, value: VReg) {
        let value = if operand.offset == 8 {
            let old = self.read_vector(operand.register);
            self.packed(P::Punpcklqdq, old, value)
        } else {
            self.vector_clear(value, operand.bytes)
        };
        self.write_vector(operand.register, value);
    }
    pub(super) fn vector_widen(&mut self, n: VReg, bytes: u8, signed: bool) -> VReg {
        if !self.simd_features.sse41 {
            let zero = self.vector_zero();
            let sign = if signed {
                self.packed(
                    match bytes {
                        2 => P::Pcmpgtb,
                        4 => P::Pcmpgtw,
                        8 => P::Pcmpgtd,
                        _ => unreachable!(),
                    },
                    zero,
                    n,
                )
            } else {
                zero
            };
            return self.packed(
                match bytes {
                    2 => P::Punpcklbw,
                    4 => P::Punpcklwd,
                    8 => P::Punpckldq,
                    _ => unreachable!(),
                },
                n,
                sign,
            );
        }
        self.packed_unary(
            match (bytes, signed) {
                (2, false) => P::Pmovzxbw,
                (2, true) => P::Pmovsxbw,
                (4, false) => P::Pmovzxwd,
                (4, true) => P::Pmovsxwd,
                (8, false) => P::Pmovzxdq,
                (8, true) => P::Pmovsxdq,
                _ => unreachable!(),
            },
            n,
            0,
        )
    }
    pub(super) fn vector_left(&mut self, n: VReg, bytes: u8, count: u8) -> VReg {
        if count == 0 {
            return n;
        }
        if bytes == 1 && self.simd_features.gfni {
            let matrix = self.splat(
                if count >= 8 {
                    0
                } else {
                    0x0102040810204080u64 >> (count * 8)
                },
                8,
            );
            return self.packed(P::Gfni, n, matrix);
        }
        let shifted = self.packed_unary(
            match bytes {
                1 | 2 => P::Psllw,
                4 => P::Pslld,
                8 => P::Psllq,
                _ => unreachable!(),
            },
            n,
            count,
        );
        if bytes == 1 {
            let mask = self.splat((0xffu64 << count.min(8)) & 255, 1);
            self.packed(P::Pand, shifted, mask)
        } else {
            shifted
        }
    }
    pub(super) fn vector_narrow(&mut self, n: VReg, bytes: u8) -> VReg {
        self.shuffle_bytes(
            n,
            std::array::from_fn(|i| {
                if i >= 8 {
                    0x80
                } else {
                    (i as u8 / bytes) * bytes * 2 + i as u8 % bytes
                }
            }),
        )
    }
    pub(super) fn simd_widen(&mut self, value: VectorInteger) -> bool {
        let bytes = value.element_bytes;
        let n = self.vector_view(value.n);
        let result = match value.operation {
            Operation::Widen(kind) => {
                let small = bytes / 2;
                let mut n = if matches!(
                    kind,
                    Widening::Binary { wide_n: true, .. } | Widening::PairAdd { .. }
                ) {
                    n
                } else {
                    self.vector_widen(n, bytes, value.signed)
                };
                match kind {
                    Widening::FixedShift => self.vector_left(n, bytes, small * 8),
                    Widening::PairAdd { accumulate } => {
                        let source = n;
                        let even = self.shuffle_bytes(
                            source,
                            std::array::from_fn(|i| {
                                if i >= 8 {
                                    0x80
                                } else {
                                    (i as u8 / small) * small * 2 + i as u8 % small
                                }
                            }),
                        );
                        let odd = self.shuffle_bytes(
                            source,
                            std::array::from_fn(|i| {
                                if i >= 8 {
                                    0x80
                                } else {
                                    (i as u8 / small) * small * 2 + i as u8 % small + small
                                }
                            }),
                        );
                        let even = self.vector_widen(even, bytes, value.signed);
                        let odd = self.vector_widen(odd, bytes, value.signed);
                        let result = self.vector_add(even, odd, bytes, false);
                        if accumulate {
                            let d = self.vector_view(value.destination);
                            self.vector_add(d, result, bytes, false)
                        } else {
                            result
                        }
                    }
                    Widening::AcrossAdd => {
                        if value.n.bytes == 16 {
                            let source = self.vector_view(value.n);
                            let upper = self.packed_unary(P::Psrldq, source, 8);
                            let upper = self.vector_widen(upper, bytes, value.signed);
                            n = self.vector_add(n, upper, bytes, false);
                        }
                        let mut span = 8;
                        while span >= bytes {
                            let upper = self.packed_unary(P::Psrldq, n, span);
                            n = self.vector_add(n, upper, bytes, false);
                            span /= 2;
                        }
                        n
                    }
                    _ => {
                        let mut m = self.vector_view(value.m);
                        if let Some(lane) = value.m_element {
                            m = self.broadcast_lane(m, small, lane);
                        }
                        let m = self.vector_widen(m, bytes, value.signed);
                        match kind {
                            Widening::Binary {
                                kind: Binary::Add, ..
                            } => self.vector_add(n, m, bytes, false),
                            Widening::Binary {
                                kind: Binary::Subtract,
                                ..
                            } => self.vector_add(n, m, bytes, true),
                            Widening::Binary {
                                kind: Binary::Multiply,
                                ..
                            }
                            | Widening::MultiplyAccumulate { .. } => {
                                let product = if bytes == 8 {
                                    self.packed(
                                        if value.signed { P::Pmuldq } else { P::Pmuludq },
                                        n,
                                        m,
                                    )
                                } else {
                                    self.vector_multiply(n, m, bytes)
                                };
                                if let Widening::MultiplyAccumulate { subtract } = kind {
                                    let d = self.vector_view(value.destination);
                                    self.vector_add(d, product, bytes, subtract)
                                } else {
                                    product
                                }
                            }
                            Widening::AbsoluteDifference { accumulate } => {
                                let max = self.vector_minmax(n, m, bytes, value.signed, false);
                                let min = self.vector_minmax(n, m, bytes, value.signed, true);
                                let result = self.vector_add(max, min, bytes, true);
                                if accumulate {
                                    let d = self.vector_view(value.destination);
                                    self.vector_add(d, result, bytes, false)
                                } else {
                                    result
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            Operation::Shift(Shift::Widen { count }) => {
                let n = self.vector_widen(n, bytes, value.signed);
                self.vector_left(n, bytes, count)
            }
            Operation::Narrow(Narrowing::Plain) => self.vector_narrow(n, bytes),
            Operation::HighNarrow { subtract, round } => {
                let m = self.vector_view(value.m);
                let mut result = self.vector_add(n, m, bytes * 2, subtract);
                if round {
                    let bias = self.splat(1 << (bytes * 8 - 1), bytes * 2);
                    result = self.vector_add(result, bias, bytes * 2, false);
                }
                let result = self.vector_right(result, bytes * 2, false, bytes * 8);
                self.vector_narrow(result, bytes)
            }
            _ => return false,
        };
        self.write_integer_view(value, result);
        true
    }
}
