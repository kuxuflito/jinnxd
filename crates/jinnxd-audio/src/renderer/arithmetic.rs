//! Native arithmetic with the recorded eight-lane renderer profile.
//!
//! Mix and volume ceil full groups and round tails to even. Auxiliary
//! conversion rounds full groups to even with invalid results set to i32::MIN;
//! its tail uses Rust's truncating, saturating cast. SSE keeps these same
//! eight-lane boundaries, so host dispatch does not change recorded samples.

use crate::rounding::round_half_even;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

fn avx() -> bool {
    #[cfg(test)]
    if FORCE_SCALAR.with(std::cell::Cell::get) {
        return false;
    }
    #[cfg(test)]
    if FORCE_AVX_OFF.with(std::cell::Cell::get) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
fn sse41() -> bool {
    #[cfg(test)]
    if FORCE_SCALAR.with(std::cell::Cell::get) {
        return false;
    }
    std::arch::is_x86_feature_detected!("sse4.1")
}

#[cfg(target_arch = "x86_64")]
fn sse2() -> bool {
    #[cfg(test)]
    if FORCE_SCALAR.with(std::cell::Cell::get) {
        return false;
    }
    std::arch::is_x86_feature_detected!("sse2")
}

#[cfg(test)]
thread_local! {
    static FORCE_SCALAR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FORCE_AVX_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static NATIVE_LANES: std::cell::Cell<[usize; 5]> = const { std::cell::Cell::new([0; 5]) };
}

#[cfg(test)]
pub(super) fn reset_native_activity() {
    NATIVE_LANES.with(|counts| counts.set([0; 5]));
}

#[cfg(test)]
pub(super) fn native_activity() -> [usize; 5] {
    NATIVE_LANES.with(std::cell::Cell::get)
}

#[inline]
fn activity(family: usize, lanes: usize) {
    #[cfg(test)]
    NATIVE_LANES.with(|counts| {
        let mut value = counts.get();
        value[family] += lanes;
        counts.set(value);
    });
    #[cfg(not(test))]
    let _ = (family, lanes);
}

pub(super) fn mix(buffers: &mut [f32], input: usize, output: usize, count: usize, volume: f32) {
    assert!(input + count <= buffers.len() && output + count <= buffers.len());
    assert!(input == output || input + count <= output || output + count <= input);
    let end = count / 8 * 8;
    let mut first = 0;
    #[cfg(target_arch = "x86_64")]
    if avx() {
        // The ranges are valid and either disjoint or identical. Each vector
        // loads both operands before writing, including a self-mix.
        unsafe { mix_avx(buffers.as_mut_ptr(), input, output, end, volume) };
        activity(0, end);
        first = end;
    } else if sse41() {
        unsafe { mix_sse(buffers.as_mut_ptr(), input, output, end, volume) };
        activity(0, end);
        first = end;
    }
    for i in first..count {
        let product = buffers[input + i] * volume;
        let product = if i < end {
            product.ceil()
        } else {
            round_half_even(product)
        };
        buffers[output + i] += product;
    }
}

pub(super) fn volume(samples: &mut [f32], volume: f32) {
    let end = samples.len() / 8 * 8;
    let mut first = 0;
    #[cfg(target_arch = "x86_64")]
    if avx() {
        unsafe { volume_avx(samples.as_mut_ptr(), end, volume) };
        activity(1, end);
        first = end;
    } else if sse41() {
        unsafe { volume_sse(samples.as_mut_ptr(), end, volume) };
        activity(1, end);
        first = end;
    }
    for (i, sample) in samples.iter_mut().enumerate().skip(first) {
        let product = *sample * volume;
        *sample = if i < end {
            product.ceil()
        } else {
            round_half_even(product)
        };
    }
}

/// The samples `mix_ramp` works on at once. The volumes depend on each other,
/// so they are added up first, and the compiler can then vectorize the rest of
/// the block.
const RAMP_BLOCK: usize = 8;

/// Mixes with a volume that grows by `ramp` after every sample. Returns the
/// last added sample. `input` and `output` are the same range or disjoint.
pub(super) fn mix_ramp(
    buffers: &mut [f32],
    input: usize,
    output: usize,
    count: usize,
    mut volume: f32,
    ramp: f32,
) -> f32 {
    let mut last = 0.0;
    let mut first = 0;
    while first < count {
        let mut products = [0.0; RAMP_BLOCK];
        let products = &mut products[..(count - first).min(RAMP_BLOCK)];
        let source = &buffers[input + first..][..products.len()];
        let mut volumes = [0.0; RAMP_BLOCK];
        for volume_at in &mut volumes[..products.len()] {
            *volume_at = volume;
            volume += ramp;
        }
        for ((product, sample), volume) in products.iter_mut().zip(source).zip(volumes) {
            *product = round_half_even(sample * volume);
        }
        let target = &mut buffers[output + first..][..products.len()];
        for (sample, product) in target.iter_mut().zip(products.iter()) {
            *sample += product;
        }
        last = products[products.len() - 1];
        first += products.len();
    }
    last
}

pub(super) fn dot20(bank: &[f32; 20], history: &[f32; 20]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx() {
        activity(2, 16);
        return unsafe { dot20_avx(bank, history) };
    } else if sse2() {
        activity(2, 16);
        return unsafe { dot20_sse(bank, history) };
    }
    dot20_scalar(bank, history)
}

fn dot20_scalar(bank: &[f32; 20], history: &[f32; 20]) -> f32 {
    let mut result = 0.0f32;
    for block in [0, 8] {
        let p: [f32; 8] = std::array::from_fn(|i| bank[block + i] * history[block + i]);
        let low = (p[0] + p[1]) + (p[2] + p[3]);
        let high = (p[4] + p[5]) + (p[6] + p[7]);
        result += low + high;
    }
    for i in 16..20 {
        result += bank[i] * history[i];
    }
    result
}

fn vector_int(sample: f32) -> i32 {
    let rounded = round_half_even(sample);
    if (-2_147_483_648.0..2_147_483_648.0).contains(&rounded) {
        rounded as i32
    } else {
        i32::MIN
    }
}

/// `first` and `vector_end` belong to the whole command, even when a ring
/// wrap splits its samples. Incomplete fragments keep their vector rounding.
pub(super) fn to_int(samples: &[f32], output: &mut [i32], first: usize, vector_end: usize) {
    assert_eq!(samples.len(), output.len());
    let end = vector_end.saturating_sub(first).min(samples.len());
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if avx() {
        let full = end / 8 * 8;
        unsafe { to_int_avx(samples.as_ptr(), output.as_mut_ptr(), full) };
        if full < end {
            let mut source = [0.0; 8];
            let mut target = [0; 8];
            source[..end - full].copy_from_slice(&samples[full..end]);
            unsafe { to_int_avx(source.as_ptr(), target.as_mut_ptr(), 8) };
            output[full..end].copy_from_slice(&target[..end - full]);
        }
        activity(3, end);
        done = end;
    } else if sse41() {
        let full = end / 4 * 4;
        unsafe { to_int_sse(samples.as_ptr(), output.as_mut_ptr(), full) };
        if full < end {
            let mut source = [0.0; 4];
            let mut target = [0; 4];
            source[..end - full].copy_from_slice(&samples[full..end]);
            unsafe { to_int_sse(source.as_ptr(), target.as_mut_ptr(), 4) };
            output[full..end].copy_from_slice(&target[..end - full]);
        }
        activity(3, end);
        done = end;
    }
    for i in done..end {
        output[i] = vector_int(samples[i]);
    }
    for i in end..samples.len() {
        output[i] = samples[i] as i32;
    }
}

pub(super) fn to_float(samples: &[i32], output: &mut [f32]) {
    assert_eq!(samples.len(), output.len());
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if avx() {
        done = samples.len() / 8 * 8;
        unsafe { to_float_avx(samples.as_ptr(), output.as_mut_ptr(), done) };
        activity(4, done);
    } else if sse2() {
        done = samples.len() / 4 * 4;
        unsafe { to_float_sse(samples.as_ptr(), output.as_mut_ptr(), done) };
        activity(4, done);
    }
    for i in done..samples.len() {
        output[i] = samples[i] as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn mix_avx(buffer: *mut f32, input: usize, output: usize, end: usize, volume: f32) {
    unsafe {
        let volume = _mm256_set1_ps(volume);
        for i in (0..end).step_by(8) {
            let source = _mm256_loadu_ps(buffer.add(input + i));
            let target = _mm256_loadu_ps(buffer.add(output + i));
            let product = _mm256_mul_ps(source, volume);
            _mm256_storeu_ps(
                buffer.add(output + i),
                _mm256_add_ps(target, _mm256_ceil_ps(product)),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn volume_avx(samples: *mut f32, end: usize, volume: f32) {
    unsafe {
        let volume = _mm256_set1_ps(volume);
        for i in (0..end).step_by(8) {
            let product = _mm256_mul_ps(_mm256_loadu_ps(samples.add(i)), volume);
            _mm256_storeu_ps(samples.add(i), _mm256_ceil_ps(product));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn dot20_avx(bank: &[f32; 20], history: &[f32; 20]) -> f32 {
    unsafe {
        let mut result = 0.0f32;
        for block in [0, 8] {
            let product = _mm256_mul_ps(
                _mm256_loadu_ps(bank.as_ptr().add(block)),
                _mm256_loadu_ps(history.as_ptr().add(block)),
            );
            let pairs = _mm256_hadd_ps(product, product);
            let halves = _mm256_hadd_ps(pairs, pairs);
            let low = _mm_cvtss_f32(_mm256_castps256_ps128(halves));
            let high = _mm_cvtss_f32(_mm256_extractf128_ps::<1>(halves));
            result += low + high;
        }
        for i in 16..20 {
            result += bank[i] * history[i];
        }
        result
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn to_int_avx(source: *const f32, target: *mut i32, end: usize) {
    unsafe {
        for i in (0..end).step_by(8) {
            let samples = _mm256_loadu_ps(source.add(i));
            // Explicit rounding preserves the recorded profile independently
            // of the host's floating-point conversion rounding mode.
            let rounded =
                _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(samples);
            let integers = _mm256_cvttps_epi32(rounded);
            _mm256_storeu_si256(target.add(i).cast(), integers);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn to_float_avx(source: *const i32, target: *mut f32, end: usize) {
    unsafe {
        for i in (0..end).step_by(8) {
            let samples = _mm256_loadu_si256(source.add(i).cast());
            _mm256_storeu_ps(target.add(i), _mm256_cvtepi32_ps(samples));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn mix_sse(buffer: *mut f32, input: usize, output: usize, end: usize, volume: f32) {
    unsafe {
        let volume = _mm_set1_ps(volume);
        for i in (0..end).step_by(4) {
            let source = _mm_loadu_ps(buffer.add(input + i));
            let target = _mm_loadu_ps(buffer.add(output + i));
            let product = _mm_mul_ps(source, volume);
            _mm_storeu_ps(
                buffer.add(output + i),
                _mm_add_ps(target, _mm_ceil_ps(product)),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn volume_sse(samples: *mut f32, end: usize, volume: f32) {
    unsafe {
        let volume = _mm_set1_ps(volume);
        for i in (0..end).step_by(4) {
            let product = _mm_mul_ps(_mm_loadu_ps(samples.add(i)), volume);
            _mm_storeu_ps(samples.add(i), _mm_ceil_ps(product));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn dot20_sse(bank: &[f32; 20], history: &[f32; 20]) -> f32 {
    unsafe {
        let mut result = 0.0f32;
        for block in [0, 8] {
            let mut halves = [0.0; 2];
            for (half, value) in halves.iter_mut().enumerate() {
                let offset = block + half * 4;
                let product = _mm_mul_ps(
                    _mm_loadu_ps(bank.as_ptr().add(offset)),
                    _mm_loadu_ps(history.as_ptr().add(offset)),
                );
                let pairs = _mm_add_ps(product, _mm_shuffle_ps::<0xb1>(product, product));
                *value = _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehl_ps(pairs, pairs)));
            }
            result += halves[0] + halves[1];
        }
        for i in 16..20 {
            result += bank[i] * history[i];
        }
        result
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn to_int_sse(source: *const f32, target: *mut i32, end: usize) {
    unsafe {
        for i in (0..end).step_by(4) {
            let samples = _mm_loadu_ps(source.add(i));
            let rounded =
                _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(samples);
            _mm_storeu_si128(target.add(i).cast(), _mm_cvttps_epi32(rounded));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn to_float_sse(source: *const i32, target: *mut f32, end: usize) {
    unsafe {
        for i in (0..end).step_by(4) {
            _mm_storeu_ps(
                target.add(i),
                _mm_cvtepi32_ps(_mm_loadu_si128(source.add(i).cast())),
            );
        }
    }
}

#[cfg(test)]
#[path = "arithmetic_tests.rs"]
mod tests;
