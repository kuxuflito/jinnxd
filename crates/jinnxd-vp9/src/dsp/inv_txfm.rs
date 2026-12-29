//! VP9 inverse transforms and their reconstruction kernels: the 1-D DCT/ADST
//! passes, the Walsh-Hadamard transform of lossless blocks, and the 2-D kernels
//! that add a block's residual to the predicted pixels. The VP9 specification
//! defines inverse transforms in section 8.7 and reconstruction in 8.6.2.
//!
//! Integer widths, rounding and wrapping match the recorded outputs bit for
//! bit, including on corrupt streams whose coefficients overflow the ranges
//! the transforms assume: 8-bit kernels truncate DCT inputs and intermediates
//! to 16 bits.
//!
//! The kernels compute in 64 bits. Computing the 8-bit ADST products and sums
//! in 32 bits gives the same results: each result is rounded down by 14 bits
//! and then truncated to 16, which depends only on the low 30 bits, so 32-bit
//! wrapping cannot change it.

use super::Simd;
use super::block::BlockMut;
use std::ops::{Add, Mul, Neg, Sub};

#[cfg(target_arch = "x86_64")]
mod avx2;

/// Number of fractional bits in the transform constants.
const DCT_CONST_BITS: u32 = 14;
/// Shift that removes the lossless (WHT) coefficient scaling.
const UNIT_QUANT_SHIFT: u32 = 2;

// round(16384 * cos(k * pi / 64)); sin(k * pi / 64) = cos((32 - k) * pi / 64).
const COSPI_1_64: i64 = 16364;
const COSPI_2_64: i64 = 16305;
const COSPI_3_64: i64 = 16207;
const COSPI_4_64: i64 = 16069;
const COSPI_5_64: i64 = 15893;
const COSPI_6_64: i64 = 15679;
const COSPI_7_64: i64 = 15426;
const COSPI_8_64: i64 = 15137;
const COSPI_9_64: i64 = 14811;
const COSPI_10_64: i64 = 14449;
const COSPI_11_64: i64 = 14053;
const COSPI_12_64: i64 = 13623;
const COSPI_13_64: i64 = 13160;
const COSPI_14_64: i64 = 12665;
const COSPI_15_64: i64 = 12140;
const COSPI_16_64: i64 = 11585;
const COSPI_17_64: i64 = 11003;
const COSPI_18_64: i64 = 10394;
const COSPI_19_64: i64 = 9760;
const COSPI_20_64: i64 = 9102;
const COSPI_21_64: i64 = 8423;
const COSPI_22_64: i64 = 7723;
const COSPI_23_64: i64 = 7005;
const COSPI_24_64: i64 = 6270;
const COSPI_25_64: i64 = 5520;
const COSPI_26_64: i64 = 4756;
const COSPI_27_64: i64 = 3981;
const COSPI_28_64: i64 = 3196;
const COSPI_29_64: i64 = 2404;
const COSPI_30_64: i64 = 1606;
const COSPI_31_64: i64 = 804;

// 16384 * sqrt(2) * sin(k * pi / 9) * 2 / 3.
const SINPI_1_9: i64 = 5283;
const SINPI_2_9: i64 = 9929;
const SINPI_3_9: i64 = 13377;
const SINPI_4_9: i64 = 15212;

/// The values a transform pass computes with: 64-bit integers, or 32-bit
/// lanes of a vector, which give the same results because every product sum
/// is rounded, shifted by 14 bits and truncated to 16 (see the module
/// documentation).
trait Lane:
    Copy + Add<Output = Self> + Sub<Output = Self> + Neg<Output = Self> + Mul<i64, Output = Self>
{
    const ZERO: Self;
    /// Adds half of the transform scale and drops its fractional bits.
    fn round_shift(self) -> Self;
}

impl Lane for i64 {
    const ZERO: Self = 0;
    fn round_shift(self) -> Self {
        (self + (1 << (DCT_CONST_BITS - 1))) >> DCT_CONST_BITS
    }
}

fn round_shift<T: Lane>(value: T) -> T {
    value.round_shift()
}

/// 32-bit `ROUND_POWER_OF_TWO`, wrapping on overflow.
fn round_power_of_two(value: i32, n: u32) -> i32 {
    value.wrapping_add(1 << (n - 1)) >> n
}

/// Truncates an 8-bit intermediate to 16 bits.
fn wrap_low(value: i64) -> i64 {
    i64::from(value as i16)
}

/// Adds a residual, truncated to 16 bits, and clamps to the pixel range.
fn add_residual(pixel: u8, residual: i64) -> u8 {
    (i32::from(pixel) + wrap_low(residual) as i32).clamp(0, 255) as u8
}

/// 8-bit DCT passes read their inputs as 16-bit values.
fn lowbd_dct_input<const N: usize>(input: &[i32]) -> [i64; N] {
    std::array::from_fn(|k| i64::from(input[k] as i16))
}

/// Widens 32-bit inputs; the ADSTs read them unchanged.
fn widen<const N: usize>(input: &[i32]) -> [i64; N] {
    std::array::from_fn(|k| i64::from(input[k]))
}

pub(crate) fn idct4(input: &[i32], output: &mut [i32]) {
    narrow::<4>(output, |out| {
        idct4_core(&lowbd_dct_input(input), out, wrap_low)
    });
}

pub(crate) fn idct8(input: &[i32], output: &mut [i32]) {
    narrow::<8>(output, |out| {
        idct8_core(&lowbd_dct_input(input), out, wrap_low)
    });
}

pub(crate) fn idct16(input: &[i32], output: &mut [i32]) {
    narrow::<16>(output, |out| {
        idct16_core(&lowbd_dct_input(input), out, wrap_low)
    });
}

pub(crate) fn idct32(input: &[i32], output: &mut [i32]) {
    narrow::<32>(output, |out| {
        idct32_core(&lowbd_dct_input(input), out, wrap_low)
    });
}

pub(crate) fn iadst4(input: &[i32], output: &mut [i32]) {
    adst::<4>(input, output, |input, out| {
        iadst4_core(input, out, wrap_low)
    });
}

pub(crate) fn iadst8(input: &[i32], output: &mut [i32]) {
    adst::<8>(input, output, |input, out| {
        iadst8_core(input, out, wrap_low)
    });
}

pub(crate) fn iadst16(input: &[i32], output: &mut [i32]) {
    adst::<16>(input, output, |input, out| {
        iadst16_core(input, out, wrap_low)
    });
}

/// Runs a 64-bit pass and stores its wrapped outputs as 32-bit values.
fn narrow<const N: usize>(output: &mut [i32], pass: impl FnOnce(&mut [i64])) {
    let mut wide = [0i64; N];
    pass(&mut wide);
    for (out, value) in output[..N].iter_mut().zip(wide) {
        *out = value as i32;
    }
}

/// An ADST pass; an all-zero input skips the arithmetic.
fn adst<const N: usize>(
    input: &[i32],
    output: &mut [i32],
    pass: impl FnOnce(&[i64; N], &mut [i64]),
) {
    if input[..N].iter().all(|&x| x == 0) {
        output[..N].fill(0);
        return;
    }
    narrow::<N>(output, |out| pass(&widen(input), out));
}

#[inline(always)]
fn iadst4_core<T: Lane>(input: &[T; 4], output: &mut [T], wrap: impl Fn(T) -> T)
where
    i64: Mul<T, Output = T>,
{
    let [x0, x1, x2, x3] = *input;
    let s0 = SINPI_1_9 * x0;
    let s1 = SINPI_2_9 * x0;
    let s2 = SINPI_3_9 * x1;
    let s3 = SINPI_4_9 * x2;
    let s4 = SINPI_1_9 * x2;
    let s5 = SINPI_2_9 * x3;
    let s6 = SINPI_4_9 * x3;
    let s7 = wrap(x0 - x2 + x3);

    let s0 = s0 + s3 + s5;
    let s1 = s1 - s4 - s6;
    let s3 = s2;
    let s2 = SINPI_3_9 * s7;

    output[0] = wrap(round_shift(s0 + s3));
    output[1] = wrap(round_shift(s1 + s3));
    output[2] = wrap(round_shift(s2));
    output[3] = wrap(round_shift(s0 + s1 - s3));
}

#[inline(always)]
fn iadst8_core<T: Lane>(input: &[T; 8], output: &mut [T], wrap: impl Fn(T) -> T)
where
    i64: Mul<T, Output = T>,
{
    let x0 = input[7];
    let x1 = input[0];
    let x2 = input[5];
    let x3 = input[2];
    let x4 = input[3];
    let x5 = input[4];
    let x6 = input[1];
    let x7 = input[6];

    // stage 1
    let s0 = (COSPI_2_64 * x0) + (COSPI_30_64 * x1);
    let s1 = (COSPI_30_64 * x0) - (COSPI_2_64 * x1);
    let s2 = (COSPI_10_64 * x2) + (COSPI_22_64 * x3);
    let s3 = (COSPI_22_64 * x2) - (COSPI_10_64 * x3);
    let s4 = (COSPI_18_64 * x4) + (COSPI_14_64 * x5);
    let s5 = (COSPI_14_64 * x4) - (COSPI_18_64 * x5);
    let s6 = (COSPI_26_64 * x6) + (COSPI_6_64 * x7);
    let s7 = (COSPI_6_64 * x6) - (COSPI_26_64 * x7);

    let x0 = wrap(round_shift(s0 + s4));
    let x1 = wrap(round_shift(s1 + s5));
    let x2 = wrap(round_shift(s2 + s6));
    let x3 = wrap(round_shift(s3 + s7));
    let x4 = wrap(round_shift(s0 - s4));
    let x5 = wrap(round_shift(s1 - s5));
    let x6 = wrap(round_shift(s2 - s6));
    let x7 = wrap(round_shift(s3 - s7));

    // stage 2
    let s0 = x0;
    let s1 = x1;
    let s2 = x2;
    let s3 = x3;
    let s4 = (COSPI_8_64 * x4) + (COSPI_24_64 * x5);
    let s5 = (COSPI_24_64 * x4) - (COSPI_8_64 * x5);
    let s6 = (-COSPI_24_64 * x6) + (COSPI_8_64 * x7);
    let s7 = (COSPI_8_64 * x6) + (COSPI_24_64 * x7);

    let x0 = wrap(s0 + s2);
    let x1 = wrap(s1 + s3);
    let x2 = wrap(s0 - s2);
    let x3 = wrap(s1 - s3);
    let x4 = wrap(round_shift(s4 + s6));
    let x5 = wrap(round_shift(s5 + s7));
    let x6 = wrap(round_shift(s4 - s6));
    let x7 = wrap(round_shift(s5 - s7));

    // stage 3
    let s2 = COSPI_16_64 * (x2 + x3);
    let s3 = COSPI_16_64 * (x2 - x3);
    let s6 = COSPI_16_64 * (x6 + x7);
    let s7 = COSPI_16_64 * (x6 - x7);

    let x2 = wrap(round_shift(s2));
    let x3 = wrap(round_shift(s3));
    let x6 = wrap(round_shift(s6));
    let x7 = wrap(round_shift(s7));

    output[0] = wrap(x0);
    output[1] = wrap(-x4);
    output[2] = wrap(x6);
    output[3] = wrap(-x2);
    output[4] = wrap(x3);
    output[5] = wrap(-x7);
    output[6] = wrap(x5);
    output[7] = wrap(-x1);
}

#[inline(always)]
fn idct4_core<T: Lane>(input: &[T; 4], output: &mut [T], wrap: impl Fn(T) -> T)
where
    i64: Mul<T, Output = T>,
{
    let mut step = [T::ZERO; 4];
    // stage 1
    let temp1 = (input[0] + input[2]) * COSPI_16_64;
    let temp2 = (input[0] - input[2]) * COSPI_16_64;
    step[0] = wrap(round_shift(temp1));
    step[1] = wrap(round_shift(temp2));
    let temp1 = (input[1] * COSPI_24_64) - (input[3] * COSPI_8_64);
    let temp2 = (input[1] * COSPI_8_64) + (input[3] * COSPI_24_64);
    step[2] = wrap(round_shift(temp1));
    step[3] = wrap(round_shift(temp2));

    // stage 2
    output[0] = wrap(step[0] + step[3]);
    output[1] = wrap(step[1] + step[2]);
    output[2] = wrap(step[1] - step[2]);
    output[3] = wrap(step[0] - step[3]);
}

#[inline(always)]
fn idct8_core<T: Lane>(input: &[T; 8], output: &mut [T], wrap: impl Fn(T) -> T)
where
    i64: Mul<T, Output = T>,
{
    let mut step1 = [T::ZERO; 8];
    let mut step2 = [T::ZERO; 8];
    // stage 1
    step1[0] = input[0];
    step1[2] = input[4];
    step1[1] = input[2];
    step1[3] = input[6];
    let temp1 = (input[1] * COSPI_28_64) - (input[7] * COSPI_4_64);
    let temp2 = (input[1] * COSPI_4_64) + (input[7] * COSPI_28_64);
    step1[4] = wrap(round_shift(temp1));
    step1[7] = wrap(round_shift(temp2));
    let temp1 = (input[5] * COSPI_12_64) - (input[3] * COSPI_20_64);
    let temp2 = (input[5] * COSPI_20_64) + (input[3] * COSPI_12_64);
    step1[5] = wrap(round_shift(temp1));
    step1[6] = wrap(round_shift(temp2));

    // stage 2
    let temp1 = (step1[0] + step1[2]) * COSPI_16_64;
    let temp2 = (step1[0] - step1[2]) * COSPI_16_64;
    step2[0] = wrap(round_shift(temp1));
    step2[1] = wrap(round_shift(temp2));
    let temp1 = (step1[1] * COSPI_24_64) - (step1[3] * COSPI_8_64);
    let temp2 = (step1[1] * COSPI_8_64) + (step1[3] * COSPI_24_64);
    step2[2] = wrap(round_shift(temp1));
    step2[3] = wrap(round_shift(temp2));
    step2[4] = wrap(step1[4] + step1[5]);
    step2[5] = wrap(step1[4] - step1[5]);
    step2[6] = wrap(-step1[6] + step1[7]);
    step2[7] = wrap(step1[6] + step1[7]);

    // stage 3
    step1[0] = wrap(step2[0] + step2[3]);
    step1[1] = wrap(step2[1] + step2[2]);
    step1[2] = wrap(step2[1] - step2[2]);
    step1[3] = wrap(step2[0] - step2[3]);
    step1[4] = step2[4];
    let temp1 = (step2[6] - step2[5]) * COSPI_16_64;
    let temp2 = (step2[5] + step2[6]) * COSPI_16_64;
    step1[5] = wrap(round_shift(temp1));
    step1[6] = wrap(round_shift(temp2));
    step1[7] = step2[7];

    // stage 4
    output[0] = wrap(step1[0] + step1[7]);
    output[1] = wrap(step1[1] + step1[6]);
    output[2] = wrap(step1[2] + step1[5]);
    output[3] = wrap(step1[3] + step1[4]);
    output[4] = wrap(step1[3] - step1[4]);
    output[5] = wrap(step1[2] - step1[5]);
    output[6] = wrap(step1[1] - step1[6]);
    output[7] = wrap(step1[0] - step1[7]);
}

#[inline(always)]
fn idct16_core<T: Lane>(input: &[T; 16], output: &mut [T], wrap: impl Fn(T) -> T)
where
    i64: Mul<T, Output = T>,
{
    let mut step1 = [T::ZERO; 16];
    let mut step2 = [T::ZERO; 16];
    // stage 1
    step1[0] = input[0];
    step1[1] = input[8];
    step1[2] = input[4];
    step1[3] = input[12];
    step1[4] = input[2];
    step1[5] = input[10];
    step1[6] = input[6];
    step1[7] = input[14];
    step1[8] = input[1];
    step1[9] = input[9];
    step1[10] = input[5];
    step1[11] = input[13];
    step1[12] = input[3];
    step1[13] = input[11];
    step1[14] = input[7];
    step1[15] = input[15];

    // stage 2
    step2[0] = step1[0];
    step2[1] = step1[1];
    step2[2] = step1[2];
    step2[3] = step1[3];
    step2[4] = step1[4];
    step2[5] = step1[5];
    step2[6] = step1[6];
    step2[7] = step1[7];

    let temp1 = (step1[8] * COSPI_30_64) - (step1[15] * COSPI_2_64);
    let temp2 = (step1[8] * COSPI_2_64) + (step1[15] * COSPI_30_64);
    step2[8] = wrap(round_shift(temp1));
    step2[15] = wrap(round_shift(temp2));

    let temp1 = (step1[9] * COSPI_14_64) - (step1[14] * COSPI_18_64);
    let temp2 = (step1[9] * COSPI_18_64) + (step1[14] * COSPI_14_64);
    step2[9] = wrap(round_shift(temp1));
    step2[14] = wrap(round_shift(temp2));

    let temp1 = (step1[10] * COSPI_22_64) - (step1[13] * COSPI_10_64);
    let temp2 = (step1[10] * COSPI_10_64) + (step1[13] * COSPI_22_64);
    step2[10] = wrap(round_shift(temp1));
    step2[13] = wrap(round_shift(temp2));

    let temp1 = (step1[11] * COSPI_6_64) - (step1[12] * COSPI_26_64);
    let temp2 = (step1[11] * COSPI_26_64) + (step1[12] * COSPI_6_64);
    step2[11] = wrap(round_shift(temp1));
    step2[12] = wrap(round_shift(temp2));

    // stage 3
    step1[0] = step2[0];
    step1[1] = step2[1];
    step1[2] = step2[2];
    step1[3] = step2[3];

    let temp1 = (step2[4] * COSPI_28_64) - (step2[7] * COSPI_4_64);
    let temp2 = (step2[4] * COSPI_4_64) + (step2[7] * COSPI_28_64);
    step1[4] = wrap(round_shift(temp1));
    step1[7] = wrap(round_shift(temp2));
    let temp1 = (step2[5] * COSPI_12_64) - (step2[6] * COSPI_20_64);
    let temp2 = (step2[5] * COSPI_20_64) + (step2[6] * COSPI_12_64);
    step1[5] = wrap(round_shift(temp1));
    step1[6] = wrap(round_shift(temp2));

    step1[8] = wrap(step2[8] + step2[9]);
    step1[9] = wrap(step2[8] - step2[9]);
    step1[10] = wrap(-step2[10] + step2[11]);
    step1[11] = wrap(step2[10] + step2[11]);
    step1[12] = wrap(step2[12] + step2[13]);
    step1[13] = wrap(step2[12] - step2[13]);
    step1[14] = wrap(-step2[14] + step2[15]);
    step1[15] = wrap(step2[14] + step2[15]);

    // stage 4
    let temp1 = (step1[0] + step1[1]) * COSPI_16_64;
    let temp2 = (step1[0] - step1[1]) * COSPI_16_64;
    step2[0] = wrap(round_shift(temp1));
    step2[1] = wrap(round_shift(temp2));
    let temp1 = (step1[2] * COSPI_24_64) - (step1[3] * COSPI_8_64);
    let temp2 = (step1[2] * COSPI_8_64) + (step1[3] * COSPI_24_64);
    step2[2] = wrap(round_shift(temp1));
    step2[3] = wrap(round_shift(temp2));
    step2[4] = wrap(step1[4] + step1[5]);
    step2[5] = wrap(step1[4] - step1[5]);
    step2[6] = wrap(-step1[6] + step1[7]);
    step2[7] = wrap(step1[6] + step1[7]);

    step2[8] = step1[8];
    step2[15] = step1[15];
    let temp1 = (-step1[9] * COSPI_8_64) + (step1[14] * COSPI_24_64);
    let temp2 = (step1[9] * COSPI_24_64) + (step1[14] * COSPI_8_64);
    step2[9] = wrap(round_shift(temp1));
    step2[14] = wrap(round_shift(temp2));
    let temp1 = (-step1[10] * COSPI_24_64) - (step1[13] * COSPI_8_64);
    let temp2 = (-step1[10] * COSPI_8_64) + (step1[13] * COSPI_24_64);
    step2[10] = wrap(round_shift(temp1));
    step2[13] = wrap(round_shift(temp2));
    step2[11] = step1[11];
    step2[12] = step1[12];

    // stage 5
    step1[0] = wrap(step2[0] + step2[3]);
    step1[1] = wrap(step2[1] + step2[2]);
    step1[2] = wrap(step2[1] - step2[2]);
    step1[3] = wrap(step2[0] - step2[3]);
    step1[4] = step2[4];
    let temp1 = (step2[6] - step2[5]) * COSPI_16_64;
    let temp2 = (step2[5] + step2[6]) * COSPI_16_64;
    step1[5] = wrap(round_shift(temp1));
    step1[6] = wrap(round_shift(temp2));
    step1[7] = step2[7];

    step1[8] = wrap(step2[8] + step2[11]);
    step1[9] = wrap(step2[9] + step2[10]);
    step1[10] = wrap(step2[9] - step2[10]);
    step1[11] = wrap(step2[8] - step2[11]);
    step1[12] = wrap(-step2[12] + step2[15]);
    step1[13] = wrap(-step2[13] + step2[14]);
    step1[14] = wrap(step2[13] + step2[14]);
    step1[15] = wrap(step2[12] + step2[15]);

    // stage 6
    step2[0] = wrap(step1[0] + step1[7]);
    step2[1] = wrap(step1[1] + step1[6]);
    step2[2] = wrap(step1[2] + step1[5]);
    step2[3] = wrap(step1[3] + step1[4]);
    step2[4] = wrap(step1[3] - step1[4]);
    step2[5] = wrap(step1[2] - step1[5]);
    step2[6] = wrap(step1[1] - step1[6]);
    step2[7] = wrap(step1[0] - step1[7]);
    step2[8] = step1[8];
    step2[9] = step1[9];
    let temp1 = (-step1[10] + step1[13]) * COSPI_16_64;
    let temp2 = (step1[10] + step1[13]) * COSPI_16_64;
    step2[10] = wrap(round_shift(temp1));
    step2[13] = wrap(round_shift(temp2));
    let temp1 = (-step1[11] + step1[12]) * COSPI_16_64;
    let temp2 = (step1[11] + step1[12]) * COSPI_16_64;
    step2[11] = wrap(round_shift(temp1));
    step2[12] = wrap(round_shift(temp2));
    step2[14] = step1[14];
    step2[15] = step1[15];

    // stage 7
    output[0] = wrap(step2[0] + step2[15]);
    output[1] = wrap(step2[1] + step2[14]);
    output[2] = wrap(step2[2] + step2[13]);
    output[3] = wrap(step2[3] + step2[12]);
    output[4] = wrap(step2[4] + step2[11]);
    output[5] = wrap(step2[5] + step2[10]);
    output[6] = wrap(step2[6] + step2[9]);
    output[7] = wrap(step2[7] + step2[8]);
    output[8] = wrap(step2[7] - step2[8]);
    output[9] = wrap(step2[6] - step2[9]);
    output[10] = wrap(step2[5] - step2[10]);
    output[11] = wrap(step2[4] - step2[11]);
    output[12] = wrap(step2[3] - step2[12]);
    output[13] = wrap(step2[2] - step2[13]);
    output[14] = wrap(step2[1] - step2[14]);
    output[15] = wrap(step2[0] - step2[15]);
}

#[inline(always)]
fn idct32_core<T: Lane>(input: &[T; 32], output: &mut [T], wrap: impl Fn(T) -> T)
where
    i64: Mul<T, Output = T>,
{
    let mut step1 = [T::ZERO; 32];
    let mut step2 = [T::ZERO; 32];
    // stage 1
    step1[0] = input[0];
    step1[1] = input[16];
    step1[2] = input[8];
    step1[3] = input[24];
    step1[4] = input[4];
    step1[5] = input[20];
    step1[6] = input[12];
    step1[7] = input[28];
    step1[8] = input[2];
    step1[9] = input[18];
    step1[10] = input[10];
    step1[11] = input[26];
    step1[12] = input[6];
    step1[13] = input[22];
    step1[14] = input[14];
    step1[15] = input[30];

    let temp1 = (input[1] * COSPI_31_64) - (input[31] * COSPI_1_64);
    let temp2 = (input[1] * COSPI_1_64) + (input[31] * COSPI_31_64);
    step1[16] = wrap(round_shift(temp1));
    step1[31] = wrap(round_shift(temp2));

    let temp1 = (input[17] * COSPI_15_64) - (input[15] * COSPI_17_64);
    let temp2 = (input[17] * COSPI_17_64) + (input[15] * COSPI_15_64);
    step1[17] = wrap(round_shift(temp1));
    step1[30] = wrap(round_shift(temp2));

    let temp1 = (input[9] * COSPI_23_64) - (input[23] * COSPI_9_64);
    let temp2 = (input[9] * COSPI_9_64) + (input[23] * COSPI_23_64);
    step1[18] = wrap(round_shift(temp1));
    step1[29] = wrap(round_shift(temp2));

    let temp1 = (input[25] * COSPI_7_64) - (input[7] * COSPI_25_64);
    let temp2 = (input[25] * COSPI_25_64) + (input[7] * COSPI_7_64);
    step1[19] = wrap(round_shift(temp1));
    step1[28] = wrap(round_shift(temp2));

    let temp1 = (input[5] * COSPI_27_64) - (input[27] * COSPI_5_64);
    let temp2 = (input[5] * COSPI_5_64) + (input[27] * COSPI_27_64);
    step1[20] = wrap(round_shift(temp1));
    step1[27] = wrap(round_shift(temp2));

    let temp1 = (input[21] * COSPI_11_64) - (input[11] * COSPI_21_64);
    let temp2 = (input[21] * COSPI_21_64) + (input[11] * COSPI_11_64);
    step1[21] = wrap(round_shift(temp1));
    step1[26] = wrap(round_shift(temp2));

    let temp1 = (input[13] * COSPI_19_64) - (input[19] * COSPI_13_64);
    let temp2 = (input[13] * COSPI_13_64) + (input[19] * COSPI_19_64);
    step1[22] = wrap(round_shift(temp1));
    step1[25] = wrap(round_shift(temp2));

    let temp1 = (input[29] * COSPI_3_64) - (input[3] * COSPI_29_64);
    let temp2 = (input[29] * COSPI_29_64) + (input[3] * COSPI_3_64);
    step1[23] = wrap(round_shift(temp1));
    step1[24] = wrap(round_shift(temp2));

    // stage 2
    step2[0] = step1[0];
    step2[1] = step1[1];
    step2[2] = step1[2];
    step2[3] = step1[3];
    step2[4] = step1[4];
    step2[5] = step1[5];
    step2[6] = step1[6];
    step2[7] = step1[7];

    let temp1 = (step1[8] * COSPI_30_64) - (step1[15] * COSPI_2_64);
    let temp2 = (step1[8] * COSPI_2_64) + (step1[15] * COSPI_30_64);
    step2[8] = wrap(round_shift(temp1));
    step2[15] = wrap(round_shift(temp2));

    let temp1 = (step1[9] * COSPI_14_64) - (step1[14] * COSPI_18_64);
    let temp2 = (step1[9] * COSPI_18_64) + (step1[14] * COSPI_14_64);
    step2[9] = wrap(round_shift(temp1));
    step2[14] = wrap(round_shift(temp2));

    let temp1 = (step1[10] * COSPI_22_64) - (step1[13] * COSPI_10_64);
    let temp2 = (step1[10] * COSPI_10_64) + (step1[13] * COSPI_22_64);
    step2[10] = wrap(round_shift(temp1));
    step2[13] = wrap(round_shift(temp2));

    let temp1 = (step1[11] * COSPI_6_64) - (step1[12] * COSPI_26_64);
    let temp2 = (step1[11] * COSPI_26_64) + (step1[12] * COSPI_6_64);
    step2[11] = wrap(round_shift(temp1));
    step2[12] = wrap(round_shift(temp2));

    step2[16] = wrap(step1[16] + step1[17]);
    step2[17] = wrap(step1[16] - step1[17]);
    step2[18] = wrap(-step1[18] + step1[19]);
    step2[19] = wrap(step1[18] + step1[19]);
    step2[20] = wrap(step1[20] + step1[21]);
    step2[21] = wrap(step1[20] - step1[21]);
    step2[22] = wrap(-step1[22] + step1[23]);
    step2[23] = wrap(step1[22] + step1[23]);
    step2[24] = wrap(step1[24] + step1[25]);
    step2[25] = wrap(step1[24] - step1[25]);
    step2[26] = wrap(-step1[26] + step1[27]);
    step2[27] = wrap(step1[26] + step1[27]);
    step2[28] = wrap(step1[28] + step1[29]);
    step2[29] = wrap(step1[28] - step1[29]);
    step2[30] = wrap(-step1[30] + step1[31]);
    step2[31] = wrap(step1[30] + step1[31]);

    // stage 3
    step1[0] = step2[0];
    step1[1] = step2[1];
    step1[2] = step2[2];
    step1[3] = step2[3];

    let temp1 = (step2[4] * COSPI_28_64) - (step2[7] * COSPI_4_64);
    let temp2 = (step2[4] * COSPI_4_64) + (step2[7] * COSPI_28_64);
    step1[4] = wrap(round_shift(temp1));
    step1[7] = wrap(round_shift(temp2));
    let temp1 = (step2[5] * COSPI_12_64) - (step2[6] * COSPI_20_64);
    let temp2 = (step2[5] * COSPI_20_64) + (step2[6] * COSPI_12_64);
    step1[5] = wrap(round_shift(temp1));
    step1[6] = wrap(round_shift(temp2));

    step1[8] = wrap(step2[8] + step2[9]);
    step1[9] = wrap(step2[8] - step2[9]);
    step1[10] = wrap(-step2[10] + step2[11]);
    step1[11] = wrap(step2[10] + step2[11]);
    step1[12] = wrap(step2[12] + step2[13]);
    step1[13] = wrap(step2[12] - step2[13]);
    step1[14] = wrap(-step2[14] + step2[15]);
    step1[15] = wrap(step2[14] + step2[15]);

    step1[16] = step2[16];
    step1[31] = step2[31];
    let temp1 = (-step2[17] * COSPI_4_64) + (step2[30] * COSPI_28_64);
    let temp2 = (step2[17] * COSPI_28_64) + (step2[30] * COSPI_4_64);
    step1[17] = wrap(round_shift(temp1));
    step1[30] = wrap(round_shift(temp2));
    let temp1 = (-step2[18] * COSPI_28_64) - (step2[29] * COSPI_4_64);
    let temp2 = (-step2[18] * COSPI_4_64) + (step2[29] * COSPI_28_64);
    step1[18] = wrap(round_shift(temp1));
    step1[29] = wrap(round_shift(temp2));
    step1[19] = step2[19];
    step1[20] = step2[20];
    let temp1 = (-step2[21] * COSPI_20_64) + (step2[26] * COSPI_12_64);
    let temp2 = (step2[21] * COSPI_12_64) + (step2[26] * COSPI_20_64);
    step1[21] = wrap(round_shift(temp1));
    step1[26] = wrap(round_shift(temp2));
    let temp1 = (-step2[22] * COSPI_12_64) - (step2[25] * COSPI_20_64);
    let temp2 = (-step2[22] * COSPI_20_64) + (step2[25] * COSPI_12_64);
    step1[22] = wrap(round_shift(temp1));
    step1[25] = wrap(round_shift(temp2));
    step1[23] = step2[23];
    step1[24] = step2[24];
    step1[27] = step2[27];
    step1[28] = step2[28];

    // stage 4
    let temp1 = (step1[0] + step1[1]) * COSPI_16_64;
    let temp2 = (step1[0] - step1[1]) * COSPI_16_64;
    step2[0] = wrap(round_shift(temp1));
    step2[1] = wrap(round_shift(temp2));
    let temp1 = (step1[2] * COSPI_24_64) - (step1[3] * COSPI_8_64);
    let temp2 = (step1[2] * COSPI_8_64) + (step1[3] * COSPI_24_64);
    step2[2] = wrap(round_shift(temp1));
    step2[3] = wrap(round_shift(temp2));
    step2[4] = wrap(step1[4] + step1[5]);
    step2[5] = wrap(step1[4] - step1[5]);
    step2[6] = wrap(-step1[6] + step1[7]);
    step2[7] = wrap(step1[6] + step1[7]);

    step2[8] = step1[8];
    step2[15] = step1[15];
    let temp1 = (-step1[9] * COSPI_8_64) + (step1[14] * COSPI_24_64);
    let temp2 = (step1[9] * COSPI_24_64) + (step1[14] * COSPI_8_64);
    step2[9] = wrap(round_shift(temp1));
    step2[14] = wrap(round_shift(temp2));
    let temp1 = (-step1[10] * COSPI_24_64) - (step1[13] * COSPI_8_64);
    let temp2 = (-step1[10] * COSPI_8_64) + (step1[13] * COSPI_24_64);
    step2[10] = wrap(round_shift(temp1));
    step2[13] = wrap(round_shift(temp2));
    step2[11] = step1[11];
    step2[12] = step1[12];

    step2[16] = wrap(step1[16] + step1[19]);
    step2[17] = wrap(step1[17] + step1[18]);
    step2[18] = wrap(step1[17] - step1[18]);
    step2[19] = wrap(step1[16] - step1[19]);
    step2[20] = wrap(-step1[20] + step1[23]);
    step2[21] = wrap(-step1[21] + step1[22]);
    step2[22] = wrap(step1[21] + step1[22]);
    step2[23] = wrap(step1[20] + step1[23]);

    step2[24] = wrap(step1[24] + step1[27]);
    step2[25] = wrap(step1[25] + step1[26]);
    step2[26] = wrap(step1[25] - step1[26]);
    step2[27] = wrap(step1[24] - step1[27]);
    step2[28] = wrap(-step1[28] + step1[31]);
    step2[29] = wrap(-step1[29] + step1[30]);
    step2[30] = wrap(step1[29] + step1[30]);
    step2[31] = wrap(step1[28] + step1[31]);

    // stage 5
    step1[0] = wrap(step2[0] + step2[3]);
    step1[1] = wrap(step2[1] + step2[2]);
    step1[2] = wrap(step2[1] - step2[2]);
    step1[3] = wrap(step2[0] - step2[3]);
    step1[4] = step2[4];
    let temp1 = (step2[6] - step2[5]) * COSPI_16_64;
    let temp2 = (step2[5] + step2[6]) * COSPI_16_64;
    step1[5] = wrap(round_shift(temp1));
    step1[6] = wrap(round_shift(temp2));
    step1[7] = step2[7];

    step1[8] = wrap(step2[8] + step2[11]);
    step1[9] = wrap(step2[9] + step2[10]);
    step1[10] = wrap(step2[9] - step2[10]);
    step1[11] = wrap(step2[8] - step2[11]);
    step1[12] = wrap(-step2[12] + step2[15]);
    step1[13] = wrap(-step2[13] + step2[14]);
    step1[14] = wrap(step2[13] + step2[14]);
    step1[15] = wrap(step2[12] + step2[15]);

    step1[16] = step2[16];
    step1[17] = step2[17];
    let temp1 = (-step2[18] * COSPI_8_64) + (step2[29] * COSPI_24_64);
    let temp2 = (step2[18] * COSPI_24_64) + (step2[29] * COSPI_8_64);
    step1[18] = wrap(round_shift(temp1));
    step1[29] = wrap(round_shift(temp2));
    let temp1 = (-step2[19] * COSPI_8_64) + (step2[28] * COSPI_24_64);
    let temp2 = (step2[19] * COSPI_24_64) + (step2[28] * COSPI_8_64);
    step1[19] = wrap(round_shift(temp1));
    step1[28] = wrap(round_shift(temp2));
    let temp1 = (-step2[20] * COSPI_24_64) - (step2[27] * COSPI_8_64);
    let temp2 = (-step2[20] * COSPI_8_64) + (step2[27] * COSPI_24_64);
    step1[20] = wrap(round_shift(temp1));
    step1[27] = wrap(round_shift(temp2));
    let temp1 = (-step2[21] * COSPI_24_64) - (step2[26] * COSPI_8_64);
    let temp2 = (-step2[21] * COSPI_8_64) + (step2[26] * COSPI_24_64);
    step1[21] = wrap(round_shift(temp1));
    step1[26] = wrap(round_shift(temp2));
    step1[22] = step2[22];
    step1[23] = step2[23];
    step1[24] = step2[24];
    step1[25] = step2[25];
    step1[30] = step2[30];
    step1[31] = step2[31];

    // stage 6
    step2[0] = wrap(step1[0] + step1[7]);
    step2[1] = wrap(step1[1] + step1[6]);
    step2[2] = wrap(step1[2] + step1[5]);
    step2[3] = wrap(step1[3] + step1[4]);
    step2[4] = wrap(step1[3] - step1[4]);
    step2[5] = wrap(step1[2] - step1[5]);
    step2[6] = wrap(step1[1] - step1[6]);
    step2[7] = wrap(step1[0] - step1[7]);
    step2[8] = step1[8];
    step2[9] = step1[9];
    let temp1 = (-step1[10] + step1[13]) * COSPI_16_64;
    let temp2 = (step1[10] + step1[13]) * COSPI_16_64;
    step2[10] = wrap(round_shift(temp1));
    step2[13] = wrap(round_shift(temp2));
    let temp1 = (-step1[11] + step1[12]) * COSPI_16_64;
    let temp2 = (step1[11] + step1[12]) * COSPI_16_64;
    step2[11] = wrap(round_shift(temp1));
    step2[12] = wrap(round_shift(temp2));
    step2[14] = step1[14];
    step2[15] = step1[15];

    step2[16] = wrap(step1[16] + step1[23]);
    step2[17] = wrap(step1[17] + step1[22]);
    step2[18] = wrap(step1[18] + step1[21]);
    step2[19] = wrap(step1[19] + step1[20]);
    step2[20] = wrap(step1[19] - step1[20]);
    step2[21] = wrap(step1[18] - step1[21]);
    step2[22] = wrap(step1[17] - step1[22]);
    step2[23] = wrap(step1[16] - step1[23]);

    step2[24] = wrap(-step1[24] + step1[31]);
    step2[25] = wrap(-step1[25] + step1[30]);
    step2[26] = wrap(-step1[26] + step1[29]);
    step2[27] = wrap(-step1[27] + step1[28]);
    step2[28] = wrap(step1[27] + step1[28]);
    step2[29] = wrap(step1[26] + step1[29]);
    step2[30] = wrap(step1[25] + step1[30]);
    step2[31] = wrap(step1[24] + step1[31]);

    // stage 7
    step1[0] = wrap(step2[0] + step2[15]);
    step1[1] = wrap(step2[1] + step2[14]);
    step1[2] = wrap(step2[2] + step2[13]);
    step1[3] = wrap(step2[3] + step2[12]);
    step1[4] = wrap(step2[4] + step2[11]);
    step1[5] = wrap(step2[5] + step2[10]);
    step1[6] = wrap(step2[6] + step2[9]);
    step1[7] = wrap(step2[7] + step2[8]);
    step1[8] = wrap(step2[7] - step2[8]);
    step1[9] = wrap(step2[6] - step2[9]);
    step1[10] = wrap(step2[5] - step2[10]);
    step1[11] = wrap(step2[4] - step2[11]);
    step1[12] = wrap(step2[3] - step2[12]);
    step1[13] = wrap(step2[2] - step2[13]);
    step1[14] = wrap(step2[1] - step2[14]);
    step1[15] = wrap(step2[0] - step2[15]);

    step1[16] = step2[16];
    step1[17] = step2[17];
    step1[18] = step2[18];
    step1[19] = step2[19];
    let temp1 = (-step2[20] + step2[27]) * COSPI_16_64;
    let temp2 = (step2[20] + step2[27]) * COSPI_16_64;
    step1[20] = wrap(round_shift(temp1));
    step1[27] = wrap(round_shift(temp2));
    let temp1 = (-step2[21] + step2[26]) * COSPI_16_64;
    let temp2 = (step2[21] + step2[26]) * COSPI_16_64;
    step1[21] = wrap(round_shift(temp1));
    step1[26] = wrap(round_shift(temp2));
    let temp1 = (-step2[22] + step2[25]) * COSPI_16_64;
    let temp2 = (step2[22] + step2[25]) * COSPI_16_64;
    step1[22] = wrap(round_shift(temp1));
    step1[25] = wrap(round_shift(temp2));
    let temp1 = (-step2[23] + step2[24]) * COSPI_16_64;
    let temp2 = (step2[23] + step2[24]) * COSPI_16_64;
    step1[23] = wrap(round_shift(temp1));
    step1[24] = wrap(round_shift(temp2));
    step1[28] = step2[28];
    step1[29] = step2[29];
    step1[30] = step2[30];
    step1[31] = step2[31];

    // final stage
    output[0] = wrap(step1[0] + step1[31]);
    output[1] = wrap(step1[1] + step1[30]);
    output[2] = wrap(step1[2] + step1[29]);
    output[3] = wrap(step1[3] + step1[28]);
    output[4] = wrap(step1[4] + step1[27]);
    output[5] = wrap(step1[5] + step1[26]);
    output[6] = wrap(step1[6] + step1[25]);
    output[7] = wrap(step1[7] + step1[24]);
    output[8] = wrap(step1[8] + step1[23]);
    output[9] = wrap(step1[9] + step1[22]);
    output[10] = wrap(step1[10] + step1[21]);
    output[11] = wrap(step1[11] + step1[20]);
    output[12] = wrap(step1[12] + step1[19]);
    output[13] = wrap(step1[13] + step1[18]);
    output[14] = wrap(step1[14] + step1[17]);
    output[15] = wrap(step1[15] + step1[16]);
    output[16] = wrap(step1[15] - step1[16]);
    output[17] = wrap(step1[14] - step1[17]);
    output[18] = wrap(step1[13] - step1[18]);
    output[19] = wrap(step1[12] - step1[19]);
    output[20] = wrap(step1[11] - step1[20]);
    output[21] = wrap(step1[10] - step1[21]);
    output[22] = wrap(step1[9] - step1[22]);
    output[23] = wrap(step1[8] - step1[23]);
    output[24] = wrap(step1[7] - step1[24]);
    output[25] = wrap(step1[6] - step1[25]);
    output[26] = wrap(step1[5] - step1[26]);
    output[27] = wrap(step1[4] - step1[27]);
    output[28] = wrap(step1[3] - step1[28]);
    output[29] = wrap(step1[2] - step1[29]);
    output[30] = wrap(step1[1] - step1[30]);
    output[31] = wrap(step1[0] - step1[31]);
}

#[inline(always)]
fn iadst16_core<T: Lane>(input: &[T; 16], output: &mut [T], wrap: impl Fn(T) -> T)
where
    i64: Mul<T, Output = T>,
{
    let x0 = input[15];
    let x1 = input[0];
    let x2 = input[13];
    let x3 = input[2];
    let x4 = input[11];
    let x5 = input[4];
    let x6 = input[9];
    let x7 = input[6];
    let x8 = input[7];
    let x9 = input[8];
    let x10 = input[5];
    let x11 = input[10];
    let x12 = input[3];
    let x13 = input[12];
    let x14 = input[1];
    let x15 = input[14];

    // stage 1
    let s0 = (x0 * COSPI_1_64) + (x1 * COSPI_31_64);
    let s1 = (x0 * COSPI_31_64) - (x1 * COSPI_1_64);
    let s2 = (x2 * COSPI_5_64) + (x3 * COSPI_27_64);
    let s3 = (x2 * COSPI_27_64) - (x3 * COSPI_5_64);
    let s4 = (x4 * COSPI_9_64) + (x5 * COSPI_23_64);
    let s5 = (x4 * COSPI_23_64) - (x5 * COSPI_9_64);
    let s6 = (x6 * COSPI_13_64) + (x7 * COSPI_19_64);
    let s7 = (x6 * COSPI_19_64) - (x7 * COSPI_13_64);
    let s8 = (x8 * COSPI_17_64) + (x9 * COSPI_15_64);
    let s9 = (x8 * COSPI_15_64) - (x9 * COSPI_17_64);
    let s10 = (x10 * COSPI_21_64) + (x11 * COSPI_11_64);
    let s11 = (x10 * COSPI_11_64) - (x11 * COSPI_21_64);
    let s12 = (x12 * COSPI_25_64) + (x13 * COSPI_7_64);
    let s13 = (x12 * COSPI_7_64) - (x13 * COSPI_25_64);
    let s14 = (x14 * COSPI_29_64) + (x15 * COSPI_3_64);
    let s15 = (x14 * COSPI_3_64) - (x15 * COSPI_29_64);

    let x0 = wrap(round_shift(s0 + s8));
    let x1 = wrap(round_shift(s1 + s9));
    let x2 = wrap(round_shift(s2 + s10));
    let x3 = wrap(round_shift(s3 + s11));
    let x4 = wrap(round_shift(s4 + s12));
    let x5 = wrap(round_shift(s5 + s13));
    let x6 = wrap(round_shift(s6 + s14));
    let x7 = wrap(round_shift(s7 + s15));
    let x8 = wrap(round_shift(s0 - s8));
    let x9 = wrap(round_shift(s1 - s9));
    let x10 = wrap(round_shift(s2 - s10));
    let x11 = wrap(round_shift(s3 - s11));
    let x12 = wrap(round_shift(s4 - s12));
    let x13 = wrap(round_shift(s5 - s13));
    let x14 = wrap(round_shift(s6 - s14));
    let x15 = wrap(round_shift(s7 - s15));

    // stage 2
    let s0 = x0;
    let s1 = x1;
    let s2 = x2;
    let s3 = x3;
    let s4 = x4;
    let s5 = x5;
    let s6 = x6;
    let s7 = x7;
    let s8 = (x8 * COSPI_4_64) + (x9 * COSPI_28_64);
    let s9 = (x8 * COSPI_28_64) - (x9 * COSPI_4_64);
    let s10 = (x10 * COSPI_20_64) + (x11 * COSPI_12_64);
    let s11 = (x10 * COSPI_12_64) - (x11 * COSPI_20_64);
    let s12 = (-x12 * COSPI_28_64) + (x13 * COSPI_4_64);
    let s13 = (x12 * COSPI_4_64) + (x13 * COSPI_28_64);
    let s14 = (-x14 * COSPI_12_64) + (x15 * COSPI_20_64);
    let s15 = (x14 * COSPI_20_64) + (x15 * COSPI_12_64);

    let x0 = wrap(s0 + s4);
    let x1 = wrap(s1 + s5);
    let x2 = wrap(s2 + s6);
    let x3 = wrap(s3 + s7);
    let x4 = wrap(s0 - s4);
    let x5 = wrap(s1 - s5);
    let x6 = wrap(s2 - s6);
    let x7 = wrap(s3 - s7);
    let x8 = wrap(round_shift(s8 + s12));
    let x9 = wrap(round_shift(s9 + s13));
    let x10 = wrap(round_shift(s10 + s14));
    let x11 = wrap(round_shift(s11 + s15));
    let x12 = wrap(round_shift(s8 - s12));
    let x13 = wrap(round_shift(s9 - s13));
    let x14 = wrap(round_shift(s10 - s14));
    let x15 = wrap(round_shift(s11 - s15));

    // stage 3
    let s0 = x0;
    let s1 = x1;
    let s2 = x2;
    let s3 = x3;
    let s4 = (x4 * COSPI_8_64) + (x5 * COSPI_24_64);
    let s5 = (x4 * COSPI_24_64) - (x5 * COSPI_8_64);
    let s6 = (-x6 * COSPI_24_64) + (x7 * COSPI_8_64);
    let s7 = (x6 * COSPI_8_64) + (x7 * COSPI_24_64);
    let s8 = x8;
    let s9 = x9;
    let s10 = x10;
    let s11 = x11;
    let s12 = (x12 * COSPI_8_64) + (x13 * COSPI_24_64);
    let s13 = (x12 * COSPI_24_64) - (x13 * COSPI_8_64);
    let s14 = (-x14 * COSPI_24_64) + (x15 * COSPI_8_64);
    let s15 = (x14 * COSPI_8_64) + (x15 * COSPI_24_64);

    let x0 = wrap(s0 + s2);
    let x1 = wrap(s1 + s3);
    let x2 = wrap(s0 - s2);
    let x3 = wrap(s1 - s3);
    let x4 = wrap(round_shift(s4 + s6));
    let x5 = wrap(round_shift(s5 + s7));
    let x6 = wrap(round_shift(s4 - s6));
    let x7 = wrap(round_shift(s5 - s7));
    let x8 = wrap(s8 + s10);
    let x9 = wrap(s9 + s11);
    let x10 = wrap(s8 - s10);
    let x11 = wrap(s9 - s11);
    let x12 = wrap(round_shift(s12 + s14));
    let x13 = wrap(round_shift(s13 + s15));
    let x14 = wrap(round_shift(s12 - s14));
    let x15 = wrap(round_shift(s13 - s15));

    // stage 4
    let s2 = -COSPI_16_64 * (x2 + x3);
    let s3 = COSPI_16_64 * (x2 - x3);
    let s6 = COSPI_16_64 * (x6 + x7);
    let s7 = COSPI_16_64 * (-x6 + x7);
    let s10 = COSPI_16_64 * (x10 + x11);
    let s11 = COSPI_16_64 * (-x10 + x11);
    let s14 = -COSPI_16_64 * (x14 + x15);
    let s15 = COSPI_16_64 * (x14 - x15);

    let x2 = wrap(round_shift(s2));
    let x3 = wrap(round_shift(s3));
    let x6 = wrap(round_shift(s6));
    let x7 = wrap(round_shift(s7));
    let x10 = wrap(round_shift(s10));
    let x11 = wrap(round_shift(s11));
    let x14 = wrap(round_shift(s14));
    let x15 = wrap(round_shift(s15));

    output[0] = wrap(x0);
    output[1] = wrap(-x8);
    output[2] = wrap(x12);
    output[3] = wrap(-x4);
    output[4] = wrap(x6);
    output[5] = wrap(x14);
    output[6] = wrap(x10);
    output[7] = wrap(x2);
    output[8] = wrap(x3);
    output[9] = wrap(x11);
    output[10] = wrap(x15);
    output[11] = wrap(x7);
    output[12] = wrap(x5);
    output[13] = wrap(-x13);
    output[14] = wrap(x9);
    output[15] = wrap(-x1);
}

/// The 1-D transform of one direction of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Transform {
    Dct,
    Adst,
}

/// [`transform_rows`] then [`add_columns`] on eight rows or columns at a
/// time, for 8×8, 16×16 and 32×32 blocks (32-point passes are DCTs) when
/// `simd` has AVX2. Returns whether it ran.
pub(crate) fn add_with_vectors<const N: usize>(
    simd: Simd,
    input: &[i32],
    count: usize,
    rows: Transform,
    columns: Transform,
    dest: &mut BlockMut,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if simd == Simd::Avx2 {
        let shift = output_shift(N);
        // SAFETY: the decoder detected AVX2.
        unsafe {
            match N {
                8 => avx2::add_block::<8, 1>(input, count, rows, columns, shift, dest),
                16 => avx2::add_block::<16, 2>(input, count, rows, columns, shift, dest),
                32 => avx2::add_block::<32, 4>(input, count, rows, columns, shift, dest),
                _ => return false,
            }
        }
        return true;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (simd, input, count, rows, columns, dest);
    false
}

/// Output of the row pass of an N×N block, read by the column pass.
pub(crate) type Rows<const N: usize> = [[i32; N]; N];

/// Transforms the first `count` coefficient rows; the remaining rows are zero.
/// The eob-limited kernels pass the number of rows that can hold nonzero
/// coefficients and ignore the rest of the input.
pub(crate) fn transform_rows<const N: usize>(
    input: &[i32],
    count: usize,
    transform: impl Fn(&[i32], &mut [i32]),
) -> Rows<N> {
    let mut rows = [[0; N]; N];
    for (row, coefficients) in rows.iter_mut().zip(input.chunks(N)).take(count) {
        // Every pass maps an all-zero row to zeros.
        if coefficients[..N].iter().any(|&c| c != 0) {
            transform(coefficients, row);
        }
    }
    rows
}

/// Transforms the columns of `rows` and adds the result, rounded by `shift`
/// bits, to the N×N block `dest`.
pub(crate) fn add_columns<const N: usize>(
    rows: &Rows<N>,
    dest: &mut BlockMut,
    shift: u32,
    transform: impl Fn(&[i32], &mut [i32]),
) {
    // residual[j][i]: row j, column i.
    let mut residual = [[0; N]; N];
    let mut output = [0; N];
    for i in 0..N {
        let column: [i32; N] = std::array::from_fn(|j| rows[j][i]);
        transform(&column, &mut output);
        for (row, &value) in residual.iter_mut().zip(&output) {
            row[i] = round_power_of_two(value, shift);
        }
    }
    for (j, residual) in residual.iter().enumerate() {
        for (pixel, &value) in dest.row(j)[..N].iter_mut().zip(residual) {
            *pixel = add_residual(*pixel, i64::from(value));
        }
    }
}

/// Final rounding shift of an N×N inverse transform.
pub(crate) const fn output_shift(n: usize) -> u32 {
    match n {
        4 => 4,
        8 => 5,
        _ => 6,
    }
}

/// DC-only reconstruction (eob 1): adds the scaled `dc` coefficient to every
/// pixel of the N×N block. Callers pass the coefficient truncated to 16 bits.
pub(crate) fn dc_only_add<const N: usize>(dc: i64, dest: &mut BlockMut) {
    let output = wrap_low(round_shift(dc * COSPI_16_64));
    let output = wrap_low(round_shift(output * COSPI_16_64));
    let residual = i64::from(round_power_of_two(output as i32, output_shift(N)));
    for row in 0..N {
        for pixel in &mut dest.row(row)[..N] {
            *pixel = add_residual(*pixel, residual);
        }
    }
}

/// Lossless 4×4 inverse Walsh-Hadamard transform added to `dest`.
pub(crate) fn iwht4x4_16_add(input: &[i32], dest: &mut BlockMut) {
    let mut output = [0i32; 16];
    for (ip, op) in input.chunks(4).zip(output.chunks_mut(4)) {
        let mut a1 = i64::from(ip[0] >> UNIT_QUANT_SHIFT);
        let mut c1 = i64::from(ip[1] >> UNIT_QUANT_SHIFT);
        let mut d1 = i64::from(ip[2] >> UNIT_QUANT_SHIFT);
        let mut b1 = i64::from(ip[3] >> UNIT_QUANT_SHIFT);
        a1 += c1;
        d1 -= b1;
        let e1 = (a1 - d1) >> 1;
        b1 = e1 - b1;
        c1 = e1 - c1;
        a1 -= b1;
        d1 += c1;
        op[0] = wrap_low(a1) as i32;
        op[1] = wrap_low(b1) as i32;
        op[2] = wrap_low(c1) as i32;
        op[3] = wrap_low(d1) as i32;
    }

    for i in 0..4 {
        let mut a1 = i64::from(output[i]);
        let mut c1 = i64::from(output[4 + i]);
        let mut d1 = i64::from(output[8 + i]);
        let mut b1 = i64::from(output[12 + i]);
        a1 += c1;
        d1 -= b1;
        let e1 = (a1 - d1) >> 1;
        b1 = e1 - b1;
        c1 = e1 - c1;
        a1 -= b1;
        d1 += c1;
        for (row, value) in [a1, b1, c1, d1].into_iter().enumerate() {
            let pixel = &mut dest.row(row)[i];
            *pixel = add_residual(*pixel, wrap_low(value));
        }
    }
}

/// Lossless 4×4 inverse Walsh-Hadamard transform of a DC-only block.
pub(crate) fn iwht4x4_1_add(input: &[i32], dest: &mut BlockMut) {
    let a1 = i64::from(input[0] >> UNIT_QUANT_SHIFT);
    let e1 = a1 >> 1;
    let a1 = a1 - e1;
    let first = wrap_low(a1) as i32;
    let rest = wrap_low(e1) as i32;

    for (i, value) in [first, rest, rest, rest].into_iter().enumerate() {
        let e1 = value >> 1;
        let a1 = value - e1;
        for (row, residual) in [a1, e1, e1, e1].into_iter().enumerate() {
            let pixel = &mut dest.row(row)[i];
            *pixel = add_residual(*pixel, i64::from(residual));
        }
    }
}
