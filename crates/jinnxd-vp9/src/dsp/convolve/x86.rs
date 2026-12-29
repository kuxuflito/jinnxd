//! Four-output kernels: each group reads the inputs of four outputs before
//! storing them, which decides what an aliased prediction reads (see
//! `convolve_in_place`).
use std::arch::x86_64::*;

#[target_feature(enable = "sse4.1")]
unsafe fn dot4(src: [__m128i; 4], filter: __m128i) -> __m128i {
    let zero = _mm_setzero_si128();
    let sums = src.map(|v| {
        let v = _mm_madd_epi16(v, filter);
        _mm_hadd_epi32(_mm_hadd_epi32(v, zero), zero)
    });
    let sum = _mm_unpacklo_epi64(
        _mm_unpacklo_epi32(sums[0], sums[1]),
        _mm_unpacklo_epi32(sums[2], sums[3]),
    );
    let rounded = _mm_srai_epi32::<7>(_mm_add_epi32(sum, _mm_set1_epi32(64)));
    _mm_packus_epi16(_mm_packus_epi32(rounded, zero), zero)
}

/// Caller validates all 8-byte reads and 4-byte stores, and CPU support.
/// Raw pointers also support a live allocation whose source aliases its output.
#[target_feature(enable = "sse4.1")]
pub(super) unsafe fn horizontal(
    src: *const u8,
    src_stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    w: usize,
    h: usize,
    taps: &[i16; 8],
) {
    // SAFETY: the caller guarantees SSE4.1 and that the 8-byte reads from
    // `src` and the 4-byte stores to `dst` of every group are in bounds.
    unsafe {
        let filter = _mm_loadu_si128(taps.as_ptr().cast());
        for y in 0..h {
            for x in (0..w).step_by(4) {
                let from = src.add(y * src_stride + x);
                let input =
                    std::array::from_fn(|i| _mm_cvtepu8_epi16(_mm_loadl_epi64(from.add(i).cast())));
                let result = dot4(input, filter);
                // Finish reading all four outputs before writing any of them.
                dst.add(y * dst_stride + x)
                    .cast::<i32>()
                    .write_unaligned(_mm_cvtsi128_si32(result));
            }
        }
    }
}

/// Caller additionally validates that the gather's signed offsets fit i32.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn vertical(
    src: *const u8,
    src_stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    w: usize,
    h: usize,
    taps: &[i16; 8],
) {
    // SAFETY: the caller guarantees AVX2, gather offsets that fit `i32`, and
    // that every gathered byte of `src` and every 4-byte store to `dst` is in
    // bounds.
    unsafe {
        let filter = _mm_loadu_si128(taps.as_ptr().cast());
        let stride = src_stride as i32;
        let indices = _mm256_setr_epi32(
            0,
            stride,
            stride * 2,
            stride * 3,
            stride * 4,
            stride * 5,
            stride * 6,
            stride * 7,
        );
        for y in 0..h {
            for x in (0..w).step_by(4) {
                // Each gather reads exactly four adjacent bytes in each tap row.
                let rows = _mm256_i32gather_epi32::<1>(src.add(y * src_stride + x).cast(), indices);
                let low = _mm256_castsi256_si128(rows);
                let high = _mm256_extracti128_si256::<1>(rows);
                let a = _mm_unpacklo_epi8(low, high);
                let b = _mm_unpackhi_epi8(low, high);
                let c = _mm_unpacklo_epi8(a, b);
                let d = _mm_unpackhi_epi8(a, b);
                let pair01 = _mm_unpacklo_epi8(c, d);
                let pair23 = _mm_unpackhi_epi8(c, d);
                let input = [
                    _mm_cvtepu8_epi16(pair01),
                    _mm_cvtepu8_epi16(_mm_srli_si128::<8>(pair01)),
                    _mm_cvtepu8_epi16(pair23),
                    _mm_cvtepu8_epi16(_mm_srli_si128::<8>(pair23)),
                ];
                let result = dot4(input, filter);
                dst.add(y * dst_stride + x)
                    .cast::<i32>()
                    .write_unaligned(_mm_cvtsi128_si32(result));
            }
        }
    }
}
