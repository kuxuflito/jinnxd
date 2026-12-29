//! BC6H block decoding.
//!
//! Three behaviours differ from the format specification and are kept, so the
//! output matches the recorded reference decoder on x86-64 until a console
//! comparison shows what the hardware samples:
//! signed endpoint and delta sums are masked to the base width without sign
//! extension, so negative delta endpoints become large positive values;
//! interpolation shifts right logically, where the specification shifts
//! arithmetically, so negative signed mixes wrap to large positive values; and
//! edge blocks consume indices in order for visible texels only, so in blocks
//! narrower than four texels later rows take indices stored for other texel
//! positions.
use super::tables::{ANCHORS, PARTITIONS};

const HALF_ONE: u64 = 0x3c00;

/// Writes visible texels as little-endian RGBA16 half floats; hidden ones are
/// left unchanged.
pub(super) fn decode_block(
    block: &[u8],
    columns: usize,
    rows: usize,
    signed: bool,
    tile: &mut [u8],
) {
    let low = super::read_u64(block);
    let high = super::read_u64(&block[8..]);
    let mode = if low & 2 != 0 { low & 0x1f } else { low & 3 };

    let Some((subsets, endpoints)) = endpoints(low, high, mode, signed) else {
        // Reserved modes decode to opaque black.
        for texel in 0..16 {
            tile[texel * 8..texel * 8 + 8].copy_from_slice(&(HALF_ONE << 48).to_le_bytes());
        }
        return;
    };

    let (partition, index_bits, mut indices) = if subsets == 2 {
        let partition = ((high >> 13) & 0x1f) as usize;
        let anchor = ANCHORS[partition] as u32 * 3;
        let low_mask = (u64::MAX >> (65 - anchor)) << 3;
        let high_mask = u64::MAX << (anchor + 3);
        let indices = ((high >> 16) & high_mask) | ((high >> 17) & low_mask) | ((high >> 18) & 3);
        (partition, 3, indices)
    } else {
        (0, 4, (high & !0xf) | ((high >> 1) & 7))
    };
    let index_mask = (1u64 << index_bits) - 1;

    for row in 0..rows {
        for column in 0..columns {
            let texel = row * 4 + column;
            let index = (indices & index_mask) as i32;
            indices >>= index_bits;
            let subset = if subsets == 2 {
                PARTITIONS[partition][texel] as usize
            } else {
                0
            };
            let weight = (((index << 7) / ((1 << index_bits) - 1)) + 1) >> 1;
            let mut value = HALF_ONE << 48;
            let (start, end) = (endpoints[subset * 2], endpoints[subset * 2 + 1]);
            for (channel, (e0, e1)) in start.into_iter().zip(end).enumerate() {
                let mixed = e0
                    .wrapping_mul(64 - weight)
                    .wrapping_add(e1.wrapping_mul(weight))
                    .wrapping_add(32);
                let mixed = ((mixed as u32) >> 6) as i32;
                value |= (finish_unquantize(mixed, signed) as u64) << (channel * 16);
            }
            tile[texel * 8..texel * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
    }
}

fn sign_extend(value: i32, bits: u32) -> i32 {
    let shift = 32 - bits;
    (value << shift) >> shift
}

/// Field `bits` wide at `shift` of `word`, sign-extended.
fn delta(word: u64, shift: u32, bits: u32) -> i32 {
    sign_extend((word >> shift) as i32, bits)
}

fn unquantize(value: i32, bits: u32, signed: bool) -> i32 {
    if signed {
        if bits >= 16 {
            return value;
        }
        let magnitude = value.abs();
        let magnitude = if magnitude == 0 {
            return 0;
        } else if magnitude >= (1 << (bits - 1)) - 1 {
            0x7fff
        } else {
            ((magnitude << 15) + 0x4000) >> (bits - 1)
        };
        if value < 0 { -magnitude } else { magnitude }
    } else if bits >= 15 || value == 0 {
        value
    } else if value == (1 << bits) - 1 {
        0xffff
    } else {
        ((value << 16) + 0x8000) >> bits
    }
}

fn finish_unquantize(value: i32, signed: bool) -> u16 {
    if signed {
        let value = if value < 0 {
            -((-value).wrapping_mul(31) >> 5)
        } else {
            value.wrapping_mul(31) >> 5
        };
        if value < 0 {
            0x8000 | (-value) as u16
        } else {
            value as u16
        }
    } else {
        (value.wrapping_mul(31) >> 6) as u16
    }
}

fn bit_reverse6(value: i32) -> i32 {
    let value = ((value >> 1) & 0x55) | ((value << 1) & 0xaa);
    let value = ((value >> 2) & 0x33) | ((value << 2) & 0xcc);
    let value = ((value >> 4) & 0x0f) | ((value << 4) & 0xf0);
    value >> 2
}

type Endpoints = [[i32; 3]; 4];

/// Base endpoint, three deltas from it, and the field widths of one mode.
struct DeltaFields {
    base: [i32; 3],
    deltas: [[i32; 3]; 3],
    base_bits: u32,
}

impl DeltaFields {
    /// Sign-extends a signed base, adds the deltas and unquantizes all four
    /// endpoints. Delta sums are masked to `base_bits` without sign extension.
    fn unquantize(mut self, signed: bool) -> Endpoints {
        let bits = self.base_bits;
        if signed {
            self.base = self.base.map(|c| sign_extend(c, bits));
        }
        let mask = (1 << bits) - 1;
        let mut endpoints = [[0; 3]; 4];
        for channel in 0..3 {
            let base = self.base[channel];
            endpoints[0][channel] = unquantize(base, bits, signed);
            for (endpoint, delta) in endpoints[1..].iter_mut().zip(&self.deltas) {
                endpoint[channel] = unquantize((base + delta[channel]) & mask, bits, signed);
            }
        }
        endpoints
    }
}

fn two_subsets(fields: DeltaFields, signed: bool) -> (usize, Endpoints) {
    (2, fields.unquantize(signed))
}

/// Decodes and unquantizes endpoints, with the per-mode masking and sign
/// handling described in the module documentation. Returns `None` for
/// reserved modes.
fn endpoints(low: u64, high: u64, mode: u64, signed: bool) -> Option<(usize, Endpoints)> {
    let field = |word: u64, shift: u32, mask: i32| (word >> shift) as i32 & mask;
    let bits = |pieces: &[(u64, i32, i32)]| {
        // (word, signed shift: positive right / negative left, mask)
        pieces.iter().fold(0, |acc, &(word, shift, mask)| {
            let moved = if shift >= 0 {
                word >> shift
            } else {
                word << -shift
            };
            acc | (moved as i32 & mask)
        })
    };
    let rgb = |shifts: [u32; 3], mask: i32| shifts.map(|s| field(low, s, mask));
    Some(match mode {
        0 => two_subsets(
            DeltaFields {
                base: rgb([5, 15, 25], 0x3ff),
                deltas: [
                    [delta(low, 35, 5), delta(low, 45, 5), delta(low, 55, 5)],
                    [
                        delta(high, 1, 5),
                        sign_extend(bits(&[(low, -2, 0x10), (low, 41, 0xf)]), 5),
                        sign_extend(
                            bits(&[(low, -1, 0x10), (high, -3, 0x08), (low, 61, 0x7)]),
                            5,
                        ),
                    ],
                    [
                        delta(high, 7, 5),
                        sign_extend(bits(&[(low, 36, 0x10), (low, 51, 0xf)]), 5),
                        sign_extend(
                            bits(&[
                                (low, 0, 0x10),
                                (high, 9, 0x08),
                                (high, 4, 0x04),
                                (low, 59, 0x02),
                                (low, 50, 0x01),
                            ]),
                            5,
                        ),
                    ],
                ],
                base_bits: 10,
            },
            signed,
        ),
        1 => two_subsets(
            DeltaFields {
                base: rgb([5, 15, 25], 0x7f),
                deltas: [
                    [delta(low, 35, 6), delta(low, 45, 6), delta(low, 55, 6)],
                    [
                        delta(high, 1, 6),
                        sign_extend(
                            bits(&[(low, -3, 0x20), (low, 20, 0x10), (low, 41, 0x0f)]),
                            6,
                        ),
                        sign_extend(
                            bits(&[
                                (low, 17, 0x20),
                                (low, 10, 0x10),
                                (high, -3, 0x08),
                                (low, 61, 0x7),
                            ]),
                            6,
                        ),
                    ],
                    [
                        delta(high, 7, 6),
                        sign_extend(bits(&[(low, -1, 0x30), (low, 51, 0xf)]), 6),
                        sign_extend(
                            bits(&[
                                (low, 28, 0x20),
                                (low, 30, 0x10),
                                (low, 29, 0x08),
                                (low, 21, 0x04),
                                (low, 12, 0x03),
                            ]),
                            6,
                        ),
                    ],
                ],
                base_bits: 7,
            },
            signed,
        ),
        2 => two_subsets(
            DeltaFields {
                base: [
                    bits(&[(low, 30, 0x400), (low, 5, 0x3ff)]),
                    bits(&[(low, 39, 0x400), (low, 15, 0x3ff)]),
                    bits(&[(low, 49, 0x400), (low, 25, 0x3ff)]),
                ],
                deltas: [
                    [delta(low, 35, 5), delta(low, 45, 4), delta(low, 55, 4)],
                    [
                        delta(high, 1, 5),
                        delta(low, 41, 4),
                        sign_extend(bits(&[(high, -3, 8), (low, 61, 0x7)]), 4),
                    ],
                    [
                        delta(high, 7, 5),
                        delta(low, 51, 4),
                        sign_extend(
                            bits(&[(high, 9, 8), (high, 4, 4), (low, 59, 2), (low, 50, 1)]),
                            4,
                        ),
                    ],
                ],
                base_bits: 11,
            },
            signed,
        ),
        3 => {
            let mut e = [
                rgb([5, 15, 25], 0x3ff),
                [
                    field(low, 35, 0x3ff),
                    field(low, 45, 0x3ff),
                    bits(&[(high, -9, 0x200), (low, 55, 0x1ff)]),
                ],
            ];
            if signed {
                e = e.map(|c| c.map(|v| sign_extend(v, 10)));
            }
            single(e.map(|c| c.map(|v| unquantize(v, 10, signed))))
        }
        6 => two_subsets(
            DeltaFields {
                base: [
                    bits(&[(low, 29, 0x400), (low, 5, 0x3ff)]),
                    bits(&[(low, 40, 0x400), (low, 15, 0x3ff)]),
                    bits(&[(low, 49, 0x400), (low, 25, 0x3ff)]),
                ],
                deltas: [
                    [delta(low, 35, 4), delta(low, 45, 5), delta(low, 55, 4)],
                    [
                        delta(high, 1, 4),
                        sign_extend(bits(&[(high, 7, 0x10), (low, 41, 0x0f)]), 5),
                        sign_extend(bits(&[(high, -3, 0x08), (low, 61, 0x7)]), 4),
                    ],
                    [
                        delta(high, 7, 4),
                        sign_extend(bits(&[(low, 36, 0x10), (low, 51, 0x0f)]), 5),
                        sign_extend(
                            bits(&[(high, 9, 8), (high, 4, 4), (low, 59, 2), (high, 5, 1)]),
                            4,
                        ),
                    ],
                ],
                base_bits: 11,
            },
            signed,
        ),
        7 => single_delta(
            [
                bits(&[(low, 34, 0x400), (low, 5, 0x3ff)]),
                bits(&[(low, 44, 0x400), (low, 15, 0x3ff)]),
                bits(&[(high, -10, 0x400), (low, 25, 0x3ff)]),
            ],
            [delta(low, 35, 9), delta(low, 45, 9), delta(low, 55, 9)],
            11,
            signed,
        ),
        10 => two_subsets(
            DeltaFields {
                base: [
                    bits(&[(low, 29, 0x400), (low, 5, 0x3ff)]),
                    bits(&[(low, 39, 0x400), (low, 15, 0x3ff)]),
                    bits(&[(low, 50, 0x400), (low, 25, 0x3ff)]),
                ],
                deltas: [
                    [delta(low, 35, 4), delta(low, 45, 4), delta(low, 55, 5)],
                    [
                        delta(high, 1, 4),
                        delta(low, 41, 4),
                        sign_extend(bits(&[(low, 36, 0x10), (high, -3, 8), (low, 61, 0x7)]), 5),
                    ],
                    [
                        delta(high, 7, 4),
                        delta(low, 51, 4),
                        sign_extend(
                            bits(&[
                                (high, 7, 0x10),
                                (high, 9, 0x08),
                                (high, 4, 0x06),
                                (low, 50, 0x01),
                            ]),
                            5,
                        ),
                    ],
                ],
                base_bits: 11,
            },
            signed,
        ),
        11 => single_delta(
            [
                bits(&[(low, 32, 0x800), (low, 34, 0x400), (low, 5, 0x3ff)]),
                bits(&[(low, 42, 0x800), (low, 44, 0x400), (low, 15, 0x3ff)]),
                bits(&[(low, 52, 0x800), (high, -10, 0x400), (low, 25, 0x3ff)]),
            ],
            [delta(low, 35, 8), delta(low, 45, 8), delta(low, 55, 8)],
            12,
            signed,
        ),
        14 => two_subsets(
            DeltaFields {
                base: rgb([5, 15, 25], 0x1ff),
                deltas: [
                    [delta(low, 35, 5), delta(low, 45, 5), delta(low, 55, 5)],
                    [
                        delta(high, 1, 5),
                        sign_extend(bits(&[(low, 20, 0x10), (low, 41, 0xf)]), 5),
                        sign_extend(bits(&[(low, 10, 0x10), (high, -3, 8), (low, 61, 0x7)]), 5),
                    ],
                    [
                        delta(high, 7, 5),
                        sign_extend(bits(&[(low, 36, 0x10), (low, 51, 0xf)]), 5),
                        sign_extend(
                            bits(&[
                                (low, 30, 0x10),
                                (high, 9, 0x08),
                                (high, 4, 0x04),
                                (low, 59, 0x02),
                                (low, 50, 0x01),
                            ]),
                            5,
                        ),
                    ],
                ],
                base_bits: 9,
            },
            signed,
        ),
        15 => {
            let mut base = [
                (bit_reverse6(field(low, 39, 0x3f)) << 10) | field(low, 5, 0x3ff),
                (bit_reverse6(field(low, 49, 0x3f)) << 10) | field(low, 15, 0x3ff),
                ((bit_reverse6((low >> 59) as i32) | (high & 1) as i32) << 10)
                    | field(low, 25, 0x3ff),
            ];
            if signed {
                base = base.map(|v| sign_extend(v, 16));
            }
            let deltas = [delta(low, 35, 4), delta(low, 45, 4), delta(low, 55, 4)];
            let mut end = [0; 3];
            for channel in 0..3 {
                end[channel] = (base[channel] + deltas[channel]) & 0xffff;
            }
            // Mode 15 endpoints are used without unquantization.
            single([base, end])
        }
        18 => two_subsets(
            DeltaFields {
                base: rgb([5, 15, 25], 0xff),
                deltas: [
                    [delta(low, 35, 6), delta(low, 45, 5), delta(low, 55, 5)],
                    [
                        delta(high, 1, 6),
                        sign_extend(bits(&[(low, 20, 0x10), (low, 41, 0xf)]), 5),
                        sign_extend(bits(&[(low, 10, 0x10), (high, -3, 8), (low, 61, 0x7)]), 5),
                    ],
                    [
                        delta(high, 7, 6),
                        sign_extend(bits(&[(low, 9, 0x10), (low, 51, 0xf)]), 5),
                        sign_extend(
                            bits(&[
                                (low, 30, 0x18),
                                (low, 21, 0x04),
                                (low, 59, 0x02),
                                (low, 50, 0x01),
                            ]),
                            5,
                        ),
                    ],
                ],
                base_bits: 8,
            },
            signed,
        ),
        22 => two_subsets(
            DeltaFields {
                base: rgb([5, 15, 25], 0xff),
                deltas: [
                    [delta(low, 35, 5), delta(low, 45, 6), delta(low, 55, 5)],
                    [
                        delta(high, 1, 5),
                        sign_extend(bits(&[(low, 18, 0x20), (low, 20, 0x10), (low, 41, 0xf)]), 6),
                        sign_extend(
                            bits(&[(low, 10, 0x10), (high, -3, 0x08), (low, 61, 0x7)]),
                            5,
                        ),
                    ],
                    [
                        delta(high, 7, 5),
                        sign_extend(
                            bits(&[(low, 28, 0x20), (low, 36, 0x10), (low, 51, 0x0f)]),
                            6,
                        ),
                        sign_extend(
                            bits(&[
                                (low, 30, 0x10),
                                (high, 9, 0x08),
                                (high, 4, 0x04),
                                (low, 59, 0x02),
                                (low, 13, 0x01),
                            ]),
                            5,
                        ),
                    ],
                ],
                base_bits: 8,
            },
            signed,
        ),
        26 => two_subsets(
            DeltaFields {
                base: rgb([5, 15, 25], 0xff),
                deltas: [
                    [delta(low, 35, 5), delta(low, 45, 5), delta(low, 55, 6)],
                    [
                        delta(high, 1, 5),
                        sign_extend(bits(&[(low, 20, 0x10), (low, 41, 0xf)]), 5),
                        sign_extend(
                            bits(&[
                                (low, 18, 0x20),
                                (low, 10, 0x10),
                                (high, -3, 0x08),
                                (low, 61, 0x7),
                            ]),
                            6,
                        ),
                    ],
                    [
                        delta(high, 7, 5),
                        sign_extend(bits(&[(low, 36, 0x10), (low, 51, 0xf)]), 5),
                        sign_extend(
                            bits(&[
                                (low, 28, 0x20),
                                (low, 30, 0x10),
                                (high, 9, 0x08),
                                (high, 4, 0x04),
                                (low, 12, 0x02),
                                (low, 50, 0x01),
                            ]),
                            6,
                        ),
                    ],
                ],
                base_bits: 8,
            },
            signed,
        ),
        30 => {
            let mut e = [
                rgb([5, 15, 25], 0x3f),
                rgb([35, 45, 55], 0x3f),
                [
                    field(high, 1, 0x3f),
                    bits(&[(low, 16, 0x20), (low, 20, 0x10), (low, 41, 0xf)]),
                    bits(&[
                        (low, 17, 0x20),
                        (low, 10, 0x10),
                        (high, -3, 0x08),
                        (low, 61, 0x7),
                    ]),
                ],
                [
                    field(high, 7, 0x3f),
                    bits(&[(low, 26, 0x20), (low, 7, 0x10), (low, 51, 0xf)]),
                    bits(&[
                        (low, 28, 0x20),
                        (low, 30, 0x10),
                        (low, 29, 0x08),
                        (low, 21, 0x04),
                        (low, 12, 0x03),
                    ]),
                ],
            ];
            if signed {
                e = e.map(|c| c.map(|v| sign_extend(v, 6)));
            }
            (2, e.map(|c| c.map(|v| unquantize(v, 6, signed))))
        }
        _ => return None,
    })
}

fn single(e: [[i32; 3]; 2]) -> (usize, Endpoints) {
    (1, [e[0], e[1], [0; 3], [0; 3]])
}

/// One-subset modes 7 and 11: one wide base plus a delta, wrapped to `bits`.
fn single_delta(base: [i32; 3], deltas: [i32; 3], bits: u32, signed: bool) -> (usize, Endpoints) {
    let base = if signed {
        base.map(|v| sign_extend(v, bits))
    } else {
        base
    };
    let mask = (1 << bits) - 1;
    let mut end = [0; 3];
    for channel in 0..3 {
        end[channel] = unquantize((base[channel] + deltas[channel]) & mask, bits, signed);
    }
    single([base.map(|v| unquantize(v, bits, signed)), end])
}
