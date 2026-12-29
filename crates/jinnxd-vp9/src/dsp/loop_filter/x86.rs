//! SSE2 edge arithmetic. A vector lane is one line crossing the edge.
use super::{Edge, EdgeFilter, Thresholds};
use std::arch::x86_64::*;

#[target_feature(enable = "sse2")]
fn abs_diff(a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a))
}

#[target_feature(enable = "sse2")]
fn select(mask: __m128i, yes: __m128i, no: __m128i) -> __m128i {
    _mm_or_si128(_mm_and_si128(mask, yes), _mm_andnot_si128(mask, no))
}

#[target_feature(enable = "sse2")]
fn signed_shift<const N: i32>(v: __m128i) -> __m128i {
    let zero = _mm_setzero_si128();
    _mm_packs_epi16(
        _mm_srai_epi16::<N>(_mm_unpacklo_epi8(zero, v)),
        _mm_srai_epi16::<N>(_mm_unpackhi_epi8(zero, v)),
    )
}

#[target_feature(enable = "sse2")]
fn thresholds(a: u8, b: u8) -> __m128i {
    _mm_unpacklo_epi64(_mm_set1_epi8(a as i8), _mm_set1_epi8(b as i8))
}

/// Transposes the low eight bytes of eight rows into eight columns.
#[target_feature(enable = "sse2")]
fn transpose(rows: [__m128i; 8]) -> [__m128i; 8] {
    let a = std::array::from_fn::<_, 4, _>(|i| _mm_unpacklo_epi8(rows[2 * i], rows[2 * i + 1]));
    let b = [
        _mm_unpacklo_epi16(a[0], a[1]),
        _mm_unpackhi_epi16(a[0], a[1]),
        _mm_unpacklo_epi16(a[2], a[3]),
        _mm_unpackhi_epi16(a[2], a[3]),
    ];
    let c = [
        _mm_unpacklo_epi32(b[0], b[2]),
        _mm_unpackhi_epi32(b[0], b[2]),
        _mm_unpacklo_epi32(b[1], b[3]),
        _mm_unpackhi_epi32(b[1], b[3]),
    ];
    std::array::from_fn(|i| {
        if i % 2 == 0 {
            c[i / 2]
        } else {
            _mm_srli_si128::<8>(c[i / 2])
        }
    })
}

/// A sliding sum computes the flat filter without rounding between taps.
#[target_feature(enable = "sse2")]
fn flat_candidates<const WIDE: bool>(input: &[__m128i; 16]) -> [__m128i; 16] {
    let zero = _mm_setzero_si128();
    let mut output = *input;
    let (first, last, radius, shift, rounding): (usize, usize, usize, u32, i16) = if WIDE {
        (1, 14, 7, 4, 8)
    } else {
        (5, 10, 3, 3, 4)
    };
    let (low_bound, high_bound) = if WIDE { (0, 15) } else { (4, 11) };
    for high in [false, true] {
        let words: [__m128i; 16] = input.map(|v| {
            if high {
                _mm_unpackhi_epi8(v, zero)
            } else {
                _mm_unpacklo_epi8(v, zero)
            }
        });
        let mut sum = _mm_set1_epi16(rounding);
        for k in 0..2 * radius + 1 {
            let idx = (first + k)
                .saturating_sub(radius)
                .clamp(low_bound, high_bound);
            sum = _mm_add_epi16(sum, words[idx]);
        }
        for out in first..=last {
            let total = _mm_add_epi16(sum, words[out]);
            let result = if shift == 4 {
                _mm_srli_epi16::<4>(total)
            } else {
                _mm_srli_epi16::<3>(total)
            };
            let bytes = _mm_packus_epi16(result, zero);
            output[out] = if high {
                _mm_unpacklo_epi64(output[out], bytes)
            } else {
                bytes
            };
            if out < last {
                sum = _mm_sub_epi16(
                    sum,
                    words[out.saturating_sub(radius).clamp(low_bound, high_bound)],
                );
                sum = _mm_add_epi16(sum, words[(out + radius + 1).clamp(low_bound, high_bound)]);
            }
        }
    }
    output
}

#[target_feature(enable = "sse2")]
fn filter(
    input: [__m128i; 16],
    width: usize,
    single: bool,
    t0: Thresholds,
    t1: Thresholds,
) -> [__m128i; 16] {
    let zero = _mm_setzero_si128();
    let ones = _mm_set1_epi8(-1);
    let mut rough = _mm_max_epu8(abs_diff(input[6], input[7]), abs_diff(input[9], input[8]));
    let hev = _mm_xor_si128(
        _mm_cmpeq_epi8(_mm_subs_epu8(rough, thresholds(t0.thresh, t1.thresh)), zero),
        ones,
    );
    for (a, b) in [(4, 5), (5, 6), (10, 9), (11, 10)] {
        rough = _mm_max_epu8(rough, abs_diff(input[a], input[b]));
    }
    let cross = abs_diff(input[7], input[8]);
    let half = _mm_srli_epi16::<1>(_mm_and_si128(
        abs_diff(input[6], input[9]),
        _mm_set1_epi8(-2),
    ));
    let cross = _mm_adds_epu8(_mm_adds_epu8(cross, cross), half);
    let cross_bad = _mm_xor_si128(
        _mm_cmpeq_epi8(_mm_subs_epu8(cross, thresholds(t0.blimit, t1.blimit)), zero),
        ones,
    );
    let mut mask = if width == 4 && single {
        _mm_andnot_si128(
            cross_bad,
            _mm_cmpeq_epi8(_mm_subs_epu8(rough, thresholds(t0.limit, t1.limit)), zero),
        )
    } else {
        _mm_cmpeq_epi8(
            _mm_subs_epu8(
                _mm_max_epu8(rough, cross_bad),
                thresholds(t0.limit, t1.limit),
            ),
            zero,
        )
    };
    if single {
        // Unused high lanes must not trigger flat-candidate work for an 8-line edge.
        mask = _mm_unpacklo_epi64(mask, zero);
    }

    let bias = _mm_set1_epi8(-128);
    let p1 = _mm_xor_si128(input[6], bias);
    let p0 = _mm_xor_si128(input[7], bias);
    let q0 = _mm_xor_si128(input[8], bias);
    let q1 = _mm_xor_si128(input[9], bias);
    let mut adjustment = _mm_and_si128(_mm_subs_epi8(p1, q1), hev);
    // The single 4-tap kernel subtracts (p0 - q0) three times and the other
    // entry points add (q0 - p0); the direction decides where saturation clips
    // at the signed-byte boundary, so each keeps its own.
    if width == 4 && single {
        let delta = _mm_subs_epi8(p0, q0);
        for _ in 0..3 {
            adjustment = _mm_subs_epi8(adjustment, delta);
        }
    } else {
        let delta = _mm_subs_epi8(q0, p0);
        for _ in 0..3 {
            adjustment = _mm_adds_epi8(adjustment, delta);
        }
    }
    adjustment = _mm_and_si128(adjustment, mask);
    let a1 = signed_shift::<11>(_mm_adds_epi8(adjustment, _mm_set1_epi8(4)));
    let a2 = signed_shift::<11>(_mm_adds_epi8(adjustment, _mm_set1_epi8(3)));
    let outer = _mm_andnot_si128(hev, signed_shift::<9>(_mm_adds_epi8(a1, _mm_set1_epi8(1))));
    let mut output = input;
    output[6] = _mm_xor_si128(_mm_adds_epi8(p1, outer), bias);
    output[7] = _mm_xor_si128(_mm_adds_epi8(p0, a2), bias);
    output[8] = _mm_xor_si128(_mm_subs_epi8(q0, a1), bias);
    output[9] = _mm_xor_si128(_mm_subs_epi8(q1, outer), bias);
    if width == 4 {
        return output;
    }

    let mut flat = zero;
    for i in 4..7 {
        flat = _mm_max_epu8(flat, abs_diff(input[i], input[7]));
    }
    for i in 9..12 {
        flat = _mm_max_epu8(flat, abs_diff(input[i], input[8]));
    }
    flat = _mm_and_si128(
        mask,
        _mm_cmpeq_epi8(_mm_subs_epu8(flat, _mm_set1_epi8(1)), zero),
    );
    if _mm_movemask_epi8(flat) != 0 {
        let candidates = flat_candidates::<false>(&input);
        for i in 5..11 {
            output[i] = select(flat, candidates[i], output[i]);
        }
    }
    if width == 16 {
        let mut flat2 = zero;
        for i in 0..4 {
            flat2 = _mm_max_epu8(flat2, abs_diff(input[i], input[7]));
        }
        for i in 12..16 {
            flat2 = _mm_max_epu8(flat2, abs_diff(input[i], input[8]));
        }
        flat2 = _mm_and_si128(
            flat,
            _mm_cmpeq_epi8(_mm_subs_epu8(flat2, _mm_set1_epi8(1)), zero),
        );
        if _mm_movemask_epi8(flat2) != 0 {
            let candidates = flat_candidates::<true>(&input);
            for i in 1..15 {
                output[i] = select(flat2, candidates[i], output[i]);
            }
        }
    }
    output
}

/// Caller validates all coordinates, disjoint lanes and SSE2 support.
#[target_feature(enable = "sse2")]
pub(super) unsafe fn edge(s: *mut u8, origin: usize, layout: &Edge, edge_filter: &EdgeFilter) {
    // SAFETY: the caller guarantees SSE2, distinct lines per lane, and that
    // every 8/16-byte load and store `reach` samples across the edge stays
    // inside the allocation at `s` and is not accessed elsewhere meanwhile.
    unsafe {
        let reach = edge_filter.reach();
        let base = origin - reach * layout.across;
        let mut input = [_mm_setzero_si128(); 16];
        if layout.along == 1 {
            for k in 0..2 * reach {
                let ptr = s.add(base + k * layout.across);
                input[8 - reach + k] = if layout.lines == 16 {
                    _mm_loadu_si128(ptr.cast())
                } else {
                    _mm_loadl_epi64(ptr.cast())
                };
            }
        } else {
            for half in 0..layout.lines / 8 {
                for block in 0..2 * reach / 8 {
                    let rows = std::array::from_fn(|i| {
                        _mm_loadl_epi64(
                            s.add(base + (half * 8 + i) * layout.along + block * 8)
                                .cast(),
                        )
                    });
                    let columns = transpose(rows);
                    for (k, &column) in columns.iter().enumerate() {
                        let idx = 8 - reach + block * 8 + k;
                        input[idx] = if half == 0 {
                            column
                        } else {
                            _mm_unpacklo_epi64(input[idx], column)
                        };
                    }
                }
            }
        }
        let [t0, t1] = edge_filter.thresholds;
        let output = filter(input, edge_filter.width, layout.lines == 8, t0, t1);
        let changed = edge_filter.changed();
        if layout.along == 1 {
            for (i, value) in output
                .iter()
                .enumerate()
                .take(8 + changed)
                .skip(8 - changed)
            {
                let offset = if i < 8 {
                    origin - (8 - i) * layout.across
                } else {
                    origin + (i - 8) * layout.across
                };
                let ptr = s.add(offset);
                if layout.lines == 16 {
                    _mm_storeu_si128(ptr.cast(), *value);
                } else {
                    _mm_storel_epi64(ptr.cast(), *value);
                }
            }
        } else {
            let mut rows = [0u8; 256];
            for half in 0..layout.lines / 8 {
                for block in 0..2 * reach / 8 {
                    let columns = std::array::from_fn(|i| {
                        let v = output[8 - reach + block * 8 + i];
                        if half == 0 { v } else { _mm_srli_si128::<8>(v) }
                    });
                    for (i, row) in transpose(columns).iter().enumerate() {
                        _mm_storel_epi64(
                            rows.as_mut_ptr()
                                .add((half * 8 + i) * 16 + block * 8)
                                .cast(),
                            *row,
                        );
                    }
                }
            }
            for i in 0..layout.lines {
                std::ptr::copy_nonoverlapping(
                    rows.as_ptr().add(i * 16 + reach - changed),
                    s.add(origin + i * layout.along - changed),
                    2 * changed,
                );
            }
        }
    }
}
