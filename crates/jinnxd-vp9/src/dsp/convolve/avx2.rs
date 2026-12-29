//! Unscaled 8-tap filtering of predictions whose source and destination do
//! not overlap. Each output is `clip((sum(src * tap) + 64) >> 7)` with the
//! sum exact in 32 bits, like the scalar filter; averaging rounds up, as
//! `_mm_avg_epu8` does.
//!
//! Every function needs AVX2. Callers validate the exact source footprint
//! documented on each function and that the `w` × `h` stores fit the
//! destination.
use std::arch::x86_64::*;

/// For taps `4 * half..4 * half + 4`, the four input bytes of each output:
/// outputs 0-3 in the low lane and 4-7 in the high lane, each lane holding
/// the same 16 source bytes.
const QUADS: [[i8; 32]; 2] = {
    let mut table = [[0; 32]; 2];
    let mut half = 0;
    while half < 2 {
        let mut k = 0;
        while k < 8 {
            let mut tap = 0;
            while tap < 4 {
                table[half][4 * k + tap] = (k + 4 * half + tap) as i8;
                tap += 1;
            }
            k += 1;
        }
        half += 1;
    }
    table
};

/// The kernel's taps as four broadcast 16-bit pairs.
#[target_feature(enable = "avx2")]
fn tap_pairs(taps: &[i16; 8]) -> [__m256i; 4] {
    std::array::from_fn(|pair| {
        let low = taps[2 * pair] as u16 as u32;
        let high = taps[2 * pair + 1] as u16 as u32;
        _mm256_set1_epi32((low | high << 16) as i32)
    })
}

/// `(sum + 64) >> 7` of eight 32-bit sums, clipped to bytes.
#[target_feature(enable = "avx2")]
fn round_to_bytes(sum: __m256i) -> __m128i {
    let rounded = _mm256_srai_epi32::<7>(_mm256_add_epi32(sum, _mm256_set1_epi32(64)));
    let words = _mm256_packs_epi32(rounded, rounded);
    let words = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b1000>(words));
    _mm_packus_epi16(words, words)
}

/// The taps as two broadcast groups of four signed bytes.
#[target_feature(enable = "avx2")]
fn tap_quads(taps: &[i16; 8]) -> [__m256i; 2] {
    std::array::from_fn(|half| {
        let bytes = std::array::from_fn(|tap| taps[4 * half + tap] as i8 as u8);
        _mm256_set1_epi32(i32::from_le_bytes(bytes))
    })
}

/// The 32-bit sums of eight horizontal outputs from the 16 bytes at `from`
/// (the first output's leftmost tap): outputs 0-3 in the low lane, 4-7 in
/// the high lane. Each byte product pair fits 16 bits for every kernel phase
/// but the unfiltered phase 0, so `_mm256_maddubs_epi16` does not saturate.
///
/// # Safety
///
/// AVX2, and 16 readable bytes at `from`.
#[target_feature(enable = "avx2")]
unsafe fn horizontal_sums(from: *const u8, quads: &[__m256i; 2], taps: &[__m256i; 2]) -> __m256i {
    // SAFETY: the caller guarantees 16 readable bytes.
    let bytes = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(from.cast()) });
    let ones = _mm256_set1_epi16(1);
    let [low, high] = [0, 1].map(|half| {
        let pairs = _mm256_maddubs_epi16(_mm256_shuffle_epi8(bytes, quads[half]), taps[half]);
        _mm256_madd_epi16(pairs, ones)
    });
    _mm256_add_epi32(low, high)
}

/// Sixteen outputs from the sums of outputs 0-7 and 8-15.
#[target_feature(enable = "avx2")]
fn round_16_to_bytes(first: __m256i, second: __m256i) -> __m128i {
    let bias = _mm256_set1_epi32(64);
    let first = _mm256_srai_epi32::<7>(_mm256_add_epi32(first, bias));
    let second = _mm256_srai_epi32::<7>(_mm256_add_epi32(second, bias));
    // Low lane: outputs 0-3 and 8-11; high lane: 4-7 and 12-15.
    let bytes = _mm256_packus_epi16(_mm256_packs_epi32(first, second), _mm256_setzero_si256());
    let order = _mm256_setr_epi32(0, 4, 1, 5, 0, 4, 1, 5);
    _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(bytes, order))
}

/// Stores the low `N` bytes of `value` at `to`, averaged with what is there
/// when `average` is set.
///
/// # Safety
///
/// `N` is 4, 8 or 16, and `N` bytes at `to` are writable.
#[target_feature(enable = "avx2")]
unsafe fn store<const N: usize>(to: *mut u8, value: __m128i, average: bool) {
    // SAFETY: the caller guarantees `N` writable (and so readable) bytes.
    unsafe {
        let value = if average {
            let old = match N {
                4 => _mm_cvtsi32_si128(to.cast::<i32>().read_unaligned()),
                8 => _mm_loadl_epi64(to.cast()),
                _ => _mm_loadu_si128(to.cast()),
            };
            _mm_avg_epu8(value, old)
        } else {
            value
        };
        match N {
            4 => to.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(value)),
            8 => _mm_storel_epi64(to.cast(), value),
            _ => _mm_storeu_si128(to.cast(), value),
        }
    }
}

/// Bytes of each source row that [`horizontal`] reads for `w` outputs: its
/// groups of eight (or a last group of four) each load 16 bytes.
pub(super) const fn horizontal_row_reads(w: usize) -> usize {
    w.next_multiple_of(8) + 8
}

/// Filters `w` × `h` outputs horizontally. `src` is the first output's
/// leftmost tap.
///
/// # Safety
///
/// AVX2; `taps` is not the unfiltered phase (its taps fit signed bytes);
/// `w` is a multiple of 4; for every row `y < h`, the
/// [`horizontal_row_reads`] bytes at `src + y * src_stride` are readable and
/// the `w` bytes at `dst + y * dst_stride` writable.
#[expect(
    clippy::too_many_arguments,
    reason = "one filtering pass takes its source, destination, size, kernel and store mode"
)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn horizontal(
    src: *const u8,
    src_stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    w: usize,
    h: usize,
    taps: &[i16; 8],
    average: bool,
) {
    // SAFETY: QUADS rows are 32 bytes.
    let quads = QUADS.map(|quad| unsafe { _mm256_loadu_si256(quad.as_ptr().cast()) });
    let taps = tap_quads(taps);
    for y in 0..h {
        // SAFETY: the caller guarantees the row's reads and writes; a group
        // at `x < w` reads `src[x..x + 16]`, and `x + 16` is at most
        // `horizontal_row_reads(w)`; stores cover outputs below `w` (the
        // width is a multiple of 4).
        unsafe {
            let from = src.add(y * src_stride);
            let to = dst.add(y * dst_stride);
            let mut x = 0;
            while x + 16 <= w {
                let first = horizontal_sums(from.add(x), &quads, &taps);
                let second = horizontal_sums(from.add(x + 8), &quads, &taps);
                store::<16>(to.add(x), round_16_to_bytes(first, second), average);
                x += 16;
            }
            if x + 8 <= w {
                let out = round_to_bytes(horizontal_sums(from.add(x), &quads, &taps));
                store::<8>(to.add(x), out, average);
                x += 8;
            }
            if x < w {
                let out = round_to_bytes(horizontal_sums(from.add(x), &quads, &taps));
                store::<4>(to.add(x), out, average);
            }
        }
    }
}

/// Filters `w` × `h` outputs vertically. `src` is the first output's top tap.
///
/// # Safety
///
/// AVX2; `w` is 4, 8 or a multiple of 16; for every row `y < h + 7`, the
/// `w` bytes at `src + y * src_stride` are readable, and for `y < h` the `w`
/// bytes at `dst + y * dst_stride` writable.
#[expect(
    clippy::too_many_arguments,
    reason = "one filtering pass takes its source, destination, size, kernel and store mode"
)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn vertical(
    src: *const u8,
    src_stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    w: usize,
    h: usize,
    taps: &[i16; 8],
    average: bool,
) {
    let taps = tap_pairs(taps);
    for y in 0..h {
        // SAFETY: output row `y` reads source rows `y..y + 8` at columns
        // below `w` and writes its own `w` bytes; the caller guarantees both.
        unsafe {
            let from = src.add(y * src_stride);
            let to = dst.add(y * dst_stride);
            match w {
                4 => {
                    let row = |k: usize| {
                        _mm_cvtsi32_si128(from.add(k * src_stride).cast::<i32>().read_unaligned())
                    };
                    store::<4>(to, vertical8(row, &taps), average);
                }
                8 => {
                    let row = |k: usize| _mm_loadl_epi64(from.add(k * src_stride).cast());
                    store::<8>(to, vertical8(row, &taps), average);
                }
                _ => {
                    for x in (0..w).step_by(16) {
                        let row = |k: usize| _mm_loadu_si128(from.add(k * src_stride + x).cast());
                        store::<16>(to.add(x), vertical16(row, &taps), average);
                    }
                }
            }
        }
    }
}

/// Eight vertical outputs from the low eight bytes of each tap row.
#[target_feature(enable = "avx2")]
fn vertical8(row: impl Fn(usize) -> __m128i, taps: &[__m256i; 4]) -> __m128i {
    let mut sum = _mm256_setzero_si256();
    for (pair, taps) in taps.iter().enumerate() {
        let upper = _mm_cvtepu8_epi16(row(2 * pair));
        let lower = _mm_cvtepu8_epi16(row(2 * pair + 1));
        let samples = _mm256_set_m128i(
            _mm_unpackhi_epi16(upper, lower),
            _mm_unpacklo_epi16(upper, lower),
        );
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(samples, *taps));
    }
    let rounded = _mm256_srai_epi32::<7>(_mm256_add_epi32(sum, _mm256_set1_epi32(64)));
    let words = _mm_packs_epi32(
        _mm256_castsi256_si128(rounded),
        _mm256_extracti128_si256::<1>(rounded),
    );
    _mm_packus_epi16(words, words)
}

/// Sixteen vertical outputs from the 16 bytes of each tap row.
#[target_feature(enable = "avx2")]
fn vertical16(row: impl Fn(usize) -> __m128i, taps: &[__m256i; 4]) -> __m128i {
    // Columns 0-3 and 8-11 in `low`, 4-7 and 12-15 in `high`.
    let mut low = _mm256_setzero_si256();
    let mut high = _mm256_setzero_si256();
    for (pair, taps) in taps.iter().enumerate() {
        let upper = _mm256_cvtepu8_epi16(row(2 * pair));
        let lower = _mm256_cvtepu8_epi16(row(2 * pair + 1));
        low = _mm256_add_epi32(
            low,
            _mm256_madd_epi16(_mm256_unpacklo_epi16(upper, lower), *taps),
        );
        high = _mm256_add_epi32(
            high,
            _mm256_madd_epi16(_mm256_unpackhi_epi16(upper, lower), *taps),
        );
    }
    let bias = _mm256_set1_epi32(64);
    let low = _mm256_srai_epi32::<7>(_mm256_add_epi32(low, bias));
    let high = _mm256_srai_epi32::<7>(_mm256_add_epi32(high, bias));
    // Words in column order within each lane, then bytes 0-7 and 8-15.
    let words = _mm256_packs_epi32(low, high);
    let bytes = _mm256_packus_epi16(words, words);
    _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b1000>(bytes))
}

/// Averages `w` × `h` source samples into the destination.
///
/// # Safety
///
/// AVX2; `w` is 4, 8 or a multiple of 16; for every row `y < h`, the `w`
/// bytes at `src + y * src_stride` are readable and those at
/// `dst + y * dst_stride` writable.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn average(
    src: *const u8,
    src_stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    w: usize,
    h: usize,
) {
    for y in 0..h {
        // SAFETY: the caller guarantees the row's `w` bytes on both sides.
        unsafe {
            let from = src.add(y * src_stride);
            let to = dst.add(y * dst_stride);
            match w {
                4 => store::<4>(
                    to,
                    _mm_cvtsi32_si128(from.cast::<i32>().read_unaligned()),
                    true,
                ),
                8 => store::<8>(to, _mm_loadl_epi64(from.cast()), true),
                _ => {
                    for x in (0..w).step_by(16) {
                        store::<16>(to.add(x), _mm_loadu_si128(from.add(x).cast()), true);
                    }
                }
            }
        }
    }
}
