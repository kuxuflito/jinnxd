//! 8×8, 16×16 and 32×32 inverse transforms on eight rows or columns at once:
//! the scalar passes run on 32-bit lanes (see [`Lane`]).

use super::{
    BlockMut, Lane, Transform, iadst8_core, iadst16_core, idct8_core, idct16_core, idct32_core,
};
use std::arch::x86_64::*;
use std::ops::{Add, Mul, Neg, Sub};

/// Eight wrapping 32-bit lanes.
///
/// Invariant: values exist only on hosts with AVX2. Every one is made by
/// [`I32x8::ZERO`] or an operation on others, inside [`add_block`], whose
/// callers have detected AVX2.
#[derive(Clone, Copy)]
struct I32x8(__m256i);

impl Add for I32x8 {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        // SAFETY: AVX2 is present wherever an `I32x8` exists (type invariant).
        Self(unsafe { _mm256_add_epi32(self.0, other.0) })
    }
}

impl Sub for I32x8 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        // SAFETY: AVX2 is present wherever an `I32x8` exists (type invariant).
        Self(unsafe { _mm256_sub_epi32(self.0, other.0) })
    }
}

impl Neg for I32x8 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::ZERO - self
    }
}

impl Mul<i64> for I32x8 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, constant: i64) -> Self {
        // SAFETY: AVX2 is present wherever an `I32x8` exists (type invariant).
        // The transform constants fit 16 bits.
        Self(unsafe { _mm256_mullo_epi32(self.0, _mm256_set1_epi32(constant as i32)) })
    }
}

impl Mul<I32x8> for i64 {
    type Output = I32x8;
    #[inline(always)]
    fn mul(self, lanes: I32x8) -> I32x8 {
        lanes * self
    }
}

impl Lane for I32x8 {
    // SAFETY: `__m256i` is 32 bytes of plain integer data.
    const ZERO: Self = Self(unsafe { std::mem::transmute::<[i32; 8], __m256i>([0; 8]) });

    #[inline(always)]
    fn round_shift(self) -> Self {
        // SAFETY: AVX2 is present wherever an `I32x8` exists (type invariant).
        Self(unsafe {
            _mm256_srai_epi32::<{ super::DCT_CONST_BITS as i32 }>(_mm256_add_epi32(
                self.0,
                _mm256_set1_epi32(1 << (super::DCT_CONST_BITS - 1)),
            ))
        })
    }
}

/// Truncates each lane to 16 bits.
#[inline(always)]
fn wrap_low(lanes: I32x8) -> I32x8 {
    // SAFETY: AVX2 is present wherever an `I32x8` exists (type invariant).
    I32x8(unsafe { _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(lanes.0)) })
}

/// Runs the N-point pass on eight sets of inputs. DCT inputs are read as
/// 16-bit values, ADST inputs unchanged, as in the scalar passes.
#[inline(always)]
fn run<const N: usize>(pass: Transform, input: &mut [I32x8; N], output: &mut [I32x8; N]) {
    if pass == Transform::Dct {
        for value in input.iter_mut() {
            *value = wrap_low(*value);
        }
    }
    let input = &input[..];
    let output = &mut output[..];
    match (pass, N) {
        (Transform::Dct, 8) => idct8_core(input.try_into().unwrap(), output, wrap_low),
        (Transform::Dct, 16) => idct16_core(input.try_into().unwrap(), output, wrap_low),
        (Transform::Dct, 32) => idct32_core(input.try_into().unwrap(), output, wrap_low),
        (Transform::Adst, 8) => iadst8_core(input.try_into().unwrap(), output, wrap_low),
        (Transform::Adst, 16) => iadst16_core(input.try_into().unwrap(), output, wrap_low),
        _ => unreachable!("no {N}-point vector pass"),
    }
}

/// Transposes eight vectors of eight lanes.
#[inline(always)]
fn transpose(rows: [I32x8; 8]) -> [I32x8; 8] {
    let r = rows.map(|row| row.0);
    // SAFETY: AVX2 is present wherever an `I32x8` exists (type invariant).
    unsafe {
        let t = [
            _mm256_unpacklo_epi32(r[0], r[1]),
            _mm256_unpackhi_epi32(r[0], r[1]),
            _mm256_unpacklo_epi32(r[2], r[3]),
            _mm256_unpackhi_epi32(r[2], r[3]),
            _mm256_unpacklo_epi32(r[4], r[5]),
            _mm256_unpackhi_epi32(r[4], r[5]),
            _mm256_unpacklo_epi32(r[6], r[7]),
            _mm256_unpackhi_epi32(r[6], r[7]),
        ];
        let u = [
            _mm256_unpacklo_epi64(t[0], t[2]),
            _mm256_unpackhi_epi64(t[0], t[2]),
            _mm256_unpacklo_epi64(t[1], t[3]),
            _mm256_unpackhi_epi64(t[1], t[3]),
            _mm256_unpacklo_epi64(t[4], t[6]),
            _mm256_unpackhi_epi64(t[4], t[6]),
            _mm256_unpacklo_epi64(t[5], t[7]),
            _mm256_unpackhi_epi64(t[5], t[7]),
        ];
        [
            _mm256_permute2x128_si256::<0x20>(u[0], u[4]),
            _mm256_permute2x128_si256::<0x20>(u[1], u[5]),
            _mm256_permute2x128_si256::<0x20>(u[2], u[6]),
            _mm256_permute2x128_si256::<0x20>(u[3], u[7]),
            _mm256_permute2x128_si256::<0x31>(u[0], u[4]),
            _mm256_permute2x128_si256::<0x31>(u[1], u[5]),
            _mm256_permute2x128_si256::<0x31>(u[2], u[6]),
            _mm256_permute2x128_si256::<0x31>(u[3], u[7]),
        ]
        .map(I32x8)
    }
}

/// Transforms the first `count` coefficient rows of the N×N `input` (the
/// rest are zero) with `rows`, then the columns with `columns`, and adds the
/// result, rounded by `shift` bits, to `dest`. `GROUPS` is `N / 8`.
///
/// # Safety
///
/// The host has AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_block<const N: usize, const GROUPS: usize>(
    input: &[i32],
    count: usize,
    rows: Transform,
    columns: Transform,
    shift: u32,
    dest: &mut BlockMut,
) {
    assert!(N == 8 * GROUPS && count <= N && input.len() >= N * N);
    assert!(dest.width() >= N && dest.height() >= N);
    // `transposed[g][j]`: row `j` of the row pass's output, columns
    // `8 * g..8 * g + 8`.
    let mut transposed = [[I32x8::ZERO; N]; GROUPS];
    for group in 0..count.div_ceil(8) {
        let mut lanes = [I32x8::ZERO; N];
        for block in 0..GROUPS {
            let loaded = std::array::from_fn(|l| {
                let row = 8 * group + l;
                if row < count {
                    // SAFETY: row < N and the eight values at column
                    // `8 * block` are inside the N×N input (asserted).
                    I32x8(unsafe {
                        _mm256_loadu_si256(input.as_ptr().add(row * N + 8 * block).cast())
                    })
                } else {
                    I32x8::ZERO
                }
            });
            lanes[8 * block..8 * block + 8].copy_from_slice(&transpose(loaded));
        }
        let mut output = [I32x8::ZERO; N];
        run(rows, &mut lanes, &mut output);
        for (block, columns) in transposed.iter_mut().enumerate() {
            let values = transpose(output[8 * block..8 * block + 8].try_into().unwrap());
            columns[8 * group..8 * group + 8].copy_from_slice(&values);
        }
    }
    let bias = _mm256_set1_epi32(1 << (shift - 1));
    let shift = _mm_cvtsi32_si128(shift as i32);
    for (block, inputs) in transposed.iter_mut().enumerate() {
        let mut output = [I32x8::ZERO; N];
        run(columns, inputs, &mut output);
        for (j, value) in output.iter().enumerate() {
            let residual = wrap_low(I32x8(_mm256_sra_epi32(
                _mm256_add_epi32(value.0, bias),
                shift,
            )));
            let pixels = &mut dest.row(j)[8 * block..8 * block + 8];
            // SAFETY: `pixels` is eight bytes.
            unsafe {
                let old = _mm_loadl_epi64(pixels.as_ptr().cast());
                let sum = _mm256_add_epi32(residual.0, _mm256_cvtepu8_epi32(old));
                let words = _mm_packs_epi32(
                    _mm256_castsi256_si128(sum),
                    _mm256_extracti128_si256::<1>(sum),
                );
                _mm_storel_epi64(pixels.as_mut_ptr().cast(), _mm_packus_epi16(words, words));
            }
        }
    }
}
