//! Sub-sample interpolation for inter prediction with the 8-tap kernels of
//! [`FILTER_KERNELS`].
//!
//! Positions advance in 1/16 sample steps (`*_q4`); a step of 16 is unscaled.
//! Scaled predictions use the same kernels through the portable filters.
//! Unscaled filtering and averaging take AVX2 paths where the host has it;
//! SSE4.1 hosts filter unscaled rows that are not averaged, four outputs at a
//! time; the portable filters serve everything else.

use super::Simd;
use super::block::BlockMut;
use super::pixel::{clip_pixel, round_power_of_two};
use crate::constants;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod x86;

const FILTER_BITS: u32 = constants::FILTER_BITS as u32;
const SUBPEL_BITS: u32 = constants::SUBPEL_BITS as u32;
const SUBPEL_MASK: usize = constants::SUBPEL_MASK as usize;
const SUBPEL_SHIFTS: usize = constants::SUBPEL_SHIFTS as usize;
const SUBPEL_TAPS: usize = constants::SUBPEL_TAPS;

/// One 8-tap filter per 1/16 sample phase; taps sum to 128.
pub(crate) type SubpelKernel = [[i16; SUBPEL_TAPS]; SUBPEL_SHIFTS];

/// Kernels indexed by the frame's interpolation filter: regular 8-tap
/// (Lagrangian), smooth, sharp (DCT based) and bilinear.
pub(crate) use crate::luts::FILTER_KERNELS;

/// Filter, sampling grid and block of one prediction.
///
/// `x0_q4`/`y0_q4` are the starting phases and `x_step_q4`/`y_step_q4` the
/// steps in 1/16 samples. Blocks are at most 64×64. 2D filtering supports
/// steps up to 32, or up to 64 for blocks at most 32 high (frame scaling
/// limits); the intermediate buffer bounds these.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConvolveParams<'a> {
    pub kernel: &'a SubpelKernel,
    pub(crate) x0_q4: usize,
    pub(crate) x_step_q4: usize,
    pub(crate) y0_q4: usize,
    pub(crate) y_step_q4: usize,
    pub w: usize,
    pub h: usize,
}

// In every kernel, `src[src_origin]` is the block's top-left source sample;
// the filters also read 3 samples before and 4 after along each filtered
// axis.

/// Predicts the `params.w` × `params.h` block `dst` from `src`: copies it or
/// filters along the axes `passes` selects (horizontal, vertical), then
/// stores the result or, when `average` is set, averages it into `dst`,
/// rounding up. Source and destination do not overlap.
#[expect(
    clippy::too_many_arguments,
    reason = "one prediction takes its source, destination, filter, passes and store mode"
)]
pub(crate) fn convolve(
    simd: Simd,
    src: &[u8],
    src_origin: usize,
    src_stride: usize,
    dst: &mut BlockMut,
    params: &ConvolveParams,
    passes: (bool, bool),
    average: bool,
) {
    assert!(params.w <= dst.width() && params.h <= dst.height());
    match passes {
        (false, false) if average => average_block(simd, src, src_origin, src_stride, dst, params),
        (false, false) => {
            for y in 0..params.h {
                let from = src_origin + y * src_stride;
                dst.row(y)[..params.w].copy_from_slice(&src[from..][..params.w]);
            }
        }
        (true, false) => horizontal(
            simd,
            src,
            src_origin,
            src_stride,
            dst,
            &Pass::x(params, average),
        ),
        (false, true) => vertical(
            simd,
            src,
            src_origin,
            src_stride,
            dst,
            &Pass::y(params, average),
        ),
        (true, true) => filter_both(simd, src, src_origin, src_stride, dst, params, average),
    }
}

fn average_block(
    simd: Simd,
    src: &[u8],
    src_origin: usize,
    src_stride: usize,
    dst: &mut BlockMut,
    params: &ConvolveParams,
) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = simd;
    #[cfg(target_arch = "x86_64")]
    if simd == Simd::Avx2
        && vector_width(params.w)
        && fits(src.len(), src_origin, src_stride, params.h, params.w)
    {
        // SAFETY: AVX2 was detected; `fits` keeps every row's reads inside
        // `src`, and the `w` × `h` stores are inside `dst` (asserted by
        // `convolve`).
        unsafe {
            avx2::average(
                src.as_ptr().add(src_origin),
                src_stride,
                dst.as_mut_ptr(),
                dst.stride(),
                params.w,
                params.h,
            );
        }
        return;
    }
    for y in 0..params.h {
        let from = &src[src_origin + y * src_stride..][..params.w];
        for (out, &value) in dst.row(y).iter_mut().zip(from) {
            store(out, i32::from(value), true);
        }
    }
}

const TEMP_STRIDE: usize = 64;
// ((64 - 1) * 32 + 15) >> 4, plus the filter's 8 rows: the rows a 64-high
// block at step 32 (or a 32-high block at step 64) reads.
const TEMP_ROWS: usize = 135;

/// Filters horizontally into a 64-wide intermediate buffer, then vertically
/// into `dst`. Each pass rounds and clips to the sample range.
fn filter_both(
    simd: Simd,
    src: &[u8],
    src_origin: usize,
    src_stride: usize,
    dst: &mut BlockMut,
    params: &ConvolveParams,
    average: bool,
) {
    debug_assert!(params.w <= 64 && params.h <= 64);
    debug_assert!(params.x_step_q4 <= 64);
    debug_assert!(params.y_step_q4 <= 32 || (params.y_step_q4 <= 64 && params.h <= 32));
    let mut temp = [0u8; TEMP_STRIDE * TEMP_ROWS];
    let rows = (((params.h - 1) * params.y_step_q4 + params.y0_q4) >> SUBPEL_BITS) + SUBPEL_TAPS;
    let mut filtered = BlockMut::new(&mut temp, 0, TEMP_STRIDE, params.w, rows);
    let half = SUBPEL_TAPS / 2 - 1;
    let pass = Pass {
        h: rows,
        ..Pass::x(params, false)
    };
    horizontal(
        simd,
        src,
        src_origin - src_stride * half,
        src_stride,
        &mut filtered,
        &pass,
    );
    vertical(
        simd,
        &temp,
        TEMP_STRIDE * half,
        TEMP_STRIDE,
        dst,
        &Pass::y(params, average),
    );
}

/// One filtering direction: phase, step and output size.
#[derive(Clone, Copy)]
struct Pass<'a> {
    kernel: &'a SubpelKernel,
    q4: usize,
    step_q4: usize,
    w: usize,
    h: usize,
    average: bool,
}

impl<'a> Pass<'a> {
    fn x(params: &ConvolveParams<'a>, average: bool) -> Self {
        Self {
            kernel: params.kernel,
            q4: params.x0_q4,
            step_q4: params.x_step_q4,
            w: params.w,
            h: params.h,
            average,
        }
    }

    fn y(params: &ConvolveParams<'a>, average: bool) -> Self {
        Self {
            q4: params.y0_q4,
            step_q4: params.y_step_q4,
            ..Self::x(params, average)
        }
    }

    /// Filters the 8 samples at `start`, `start + spacing`, ... with the
    /// kernel phase of `q4`.
    fn filter(&self, src: &[u8], start: usize, spacing: usize, q4: usize) -> i32 {
        let taps = &self.kernel[q4 & SUBPEL_MASK];
        let sum: i32 = (0..SUBPEL_TAPS)
            .map(|k| i32::from(src[start + k * spacing]) * i32::from(taps[k]))
            .sum();
        clip_pixel(round_power_of_two(sum, FILTER_BITS))
    }
}

fn store(dst: &mut u8, value: i32, average: bool) {
    let value = if average {
        round_power_of_two(i32::from(*dst) + value, 1)
    } else {
        value
    };
    *dst = value as u8;
}

fn horizontal(
    simd: Simd,
    src: &[u8],
    src_origin: usize,
    src_stride: usize,
    dst: &mut BlockMut,
    pass: &Pass,
) {
    assert!(pass.w <= dst.width() && pass.h <= dst.height());
    #[cfg(not(target_arch = "x86_64"))]
    let _ = simd;
    #[cfg(target_arch = "x86_64")]
    // The unfiltered phase's tap of 128 does not fit the kernel's signed
    // bytes; unscaled predictions filter only the other phases.
    if simd == Simd::Avx2
        && pass.step_q4 == 16
        && pass.q4 & SUBPEL_MASK != 0
        && pass.w.is_multiple_of(4)
        && let Some(first) = src_origin.checked_sub(3)
        && fits(
            src.len(),
            first,
            src_stride,
            pass.h,
            avx2::horizontal_row_reads(pass.w),
        )
    {
        // SAFETY: AVX2 was detected; `fits` keeps every row's reads inside
        // `src`; the stores cover `pass.w` × `pass.h` samples of `dst`, which
        // the assertion keeps inside the rectangle.
        unsafe {
            avx2::horizontal(
                src.as_ptr().add(first),
                src_stride,
                dst.as_mut_ptr(),
                dst.stride(),
                pass.w,
                pass.h,
                &pass.kernel[pass.q4 & SUBPEL_MASK],
                pass.average,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(first) = simd_start(simd, src.len(), src_origin, src_stride, pass, false) {
        // SAFETY: `simd_start` checked SSE4.1 and that every load of the
        // kernel stays inside `src`; the stores cover `pass.w` × `pass.h`
        // samples of `dst`, which the assertion keeps inside the rectangle.
        unsafe {
            x86::horizontal(
                src.as_ptr().add(first),
                src_stride,
                dst.as_mut_ptr(),
                dst.stride(),
                pass.w,
                pass.h,
                &pass.kernel[pass.q4 & SUBPEL_MASK],
            );
        }
        return;
    }
    let first = src_origin - (SUBPEL_TAPS / 2 - 1);
    for y in 0..pass.h {
        let row = first + y * src_stride;
        let mut q4 = pass.q4;
        for out in &mut dst.row(y)[..pass.w] {
            let value = pass.filter(src, row + (q4 >> SUBPEL_BITS), 1, q4);
            store(out, value, pass.average);
            q4 += pass.step_q4;
        }
    }
}

fn vertical(
    simd: Simd,
    src: &[u8],
    src_origin: usize,
    src_stride: usize,
    dst: &mut BlockMut,
    pass: &Pass,
) {
    assert!(pass.w <= dst.width() && pass.h <= dst.height());
    #[cfg(not(target_arch = "x86_64"))]
    let _ = simd;
    #[cfg(target_arch = "x86_64")]
    if simd == Simd::Avx2
        && pass.step_q4 == 16
        && vector_width(pass.w)
        && let Some(first) = src_stride
            .checked_mul(3)
            .and_then(|above| src_origin.checked_sub(above))
            .and_then(|top| top.checked_add((pass.q4 >> SUBPEL_BITS) * src_stride))
        && fits(src.len(), first, src_stride, pass.h + 7, pass.w)
    {
        // SAFETY: AVX2 was detected; `fits` keeps the `pass.w` bytes of all
        // `pass.h + 7` source rows inside `src`; the stores cover `pass.w` ×
        // `pass.h` samples of `dst`, inside the rectangle.
        unsafe {
            avx2::vertical(
                src.as_ptr().add(first),
                src_stride,
                dst.as_mut_ptr(),
                dst.stride(),
                pass.w,
                pass.h,
                &pass.kernel[pass.q4 & SUBPEL_MASK],
                pass.average,
            );
        }
        return;
    }
    let first = src_origin - src_stride * (SUBPEL_TAPS / 2 - 1);
    let mut q4 = pass.q4;
    for y in 0..pass.h {
        let row = first + (q4 >> SUBPEL_BITS) * src_stride;
        for (x, out) in dst.row(y)[..pass.w].iter_mut().enumerate() {
            let value = pass.filter(src, row + x, src_stride, q4);
            store(out, value, pass.average);
        }
        q4 += pass.step_q4;
    }
}

/// Widths the AVX2 vertical and averaging kernels handle.
#[cfg(target_arch = "x86_64")]
fn vector_width(w: usize) -> bool {
    w == 4 || w == 8 || (w > 0 && w.is_multiple_of(16))
}

/// Whether `rows` rows of `row_bytes` bytes, `stride` apart from `first`,
/// lie inside a buffer of `len` bytes.
#[cfg(target_arch = "x86_64")]
fn fits(len: usize, first: usize, stride: usize, rows: usize, row_bytes: usize) -> bool {
    rows == 0
        || (rows - 1)
            .checked_mul(stride)
            .and_then(|span| span.checked_add(first))
            .and_then(|last| last.checked_add(row_bytes))
            .is_some_and(|end| end <= len)
}

/// Predicts from the live output allocation, for an output that aliases its
/// reference. Unscaled single-pass filtering without averaging reads the
/// inputs of four outputs before storing them when the host has SSE4.1
/// (horizontal) or AVX2 (vertical); otherwise samples are stored one at a
/// time. Overlapping source and destination make those orders observable, so
/// the result depends on the host's features. The orders follow the recorded
/// outputs; what the hardware does is unknown.
#[expect(
    clippy::too_many_arguments,
    reason = "the in-place prediction takes the source and destination origins and strides of one allocation"
)]
pub(crate) fn convolve_in_place(
    simd: Simd,
    data: &mut [u8],
    src_origin: usize,
    src_stride: usize,
    dst_origin: usize,
    dst_stride: usize,
    params: &ConvolveParams,
    passes: (bool, bool),
    average: bool,
) {
    // Prediction widths are divisible by four, including sub-8x8 chroma.
    debug_assert!(params.w.is_multiple_of(4));
    #[cfg(target_arch = "x86_64")]
    if passes == (true, false) || passes == (false, true) {
        let vertical = passes.1;
        let pass = if vertical {
            Pass::y(params, average)
        } else {
            Pass::x(params, average)
        };
        if let Some(first) = simd_start(simd, data.len(), src_origin, src_stride, &pass, vertical)
            && dst_origin + (pass.h - 1) * dst_stride + pass.w <= data.len()
        {
            let ptr = data.as_mut_ptr();
            // SAFETY: `simd_start` checked the CPU feature and that every read
            // and write stays inside `data`. Raw pointers avoid overlapping
            // source and destination references; each kernel completes its
            // four-output reads before its store.
            unsafe {
                let run = if vertical {
                    x86::vertical
                } else {
                    x86::horizontal
                };
                run(
                    ptr.add(first),
                    src_stride,
                    ptr.add(dst_origin),
                    dst_stride,
                    pass.w,
                    pass.h,
                    &pass.kernel[pass.q4 & SUBPEL_MASK],
                );
            }
            return;
        }
    }
    let prediction = InPlacePrediction {
        data,
        src_origin,
        src_stride,
        dst_origin,
        dst_stride,
    };
    match passes {
        (false, false) => copy_in_place(prediction, params, average),
        (true, true) => filter_both_in_place(simd, prediction, params, average),
        (true, false) => horizontal_in_place(simd, prediction, params, average),
        (false, true) => vertical_in_place(simd, prediction, params, average),
    }
}

/// A buffer holding an overlapping prediction's source and destination, with their origins
/// and strides.
struct InPlacePrediction<'a> {
    data: &'a mut [u8],
    src_origin: usize,
    src_stride: usize,
    dst_origin: usize,
    dst_stride: usize,
}

fn copy_in_place(prediction: InPlacePrediction<'_>, params: &ConvolveParams, average: bool) {
    let InPlacePrediction {
        data,
        src_origin,
        src_stride,
        dst_origin,
        dst_stride,
    } = prediction;
    for y in 0..params.h {
        let from = src_origin + y * src_stride;
        let to = dst_origin + y * dst_stride;
        if average {
            for x in 0..params.w {
                let value = i32::from(data[from + x]);
                store(&mut data[to + x], value, true);
            }
        } else {
            data.copy_within(from..from + params.w, to);
        }
    }
}

fn filter_both_in_place(
    simd: Simd,
    prediction: InPlacePrediction<'_>,
    params: &ConvolveParams,
    average: bool,
) {
    let InPlacePrediction {
        data,
        src_origin,
        src_stride,
        dst_origin,
        dst_stride,
    } = prediction;
    // Both filtering passes finish before the output is written.
    let mut temp = [0u8; 64 * 64];
    filter_both(
        simd,
        data,
        src_origin,
        src_stride,
        &mut BlockMut::new(&mut temp, 0, 64, params.w, params.h),
        params,
        false,
    );
    for y in 0..params.h {
        for x in 0..params.w {
            store(
                &mut data[dst_origin + y * dst_stride + x],
                i32::from(temp[y * 64 + x]),
                average,
            );
        }
    }
}

fn horizontal_in_place(
    simd: Simd,
    prediction: InPlacePrediction<'_>,
    params: &ConvolveParams,
    average: bool,
) {
    let InPlacePrediction {
        data,
        src_origin,
        src_stride,
        dst_origin,
        dst_stride,
    } = prediction;
    let pass = Pass::x(params, average);
    let group = if !average && params.x_step_q4 == 16 && simd != Simd::Portable {
        4
    } else {
        1
    };
    for y in 0..params.h {
        for x in (0..params.w).step_by(group) {
            let mut values = [0; 4];
            for (i, value) in values[..group].iter_mut().enumerate() {
                let q4 = params.x0_q4 + (x + i) * params.x_step_q4;
                *value = pass.filter(
                    data,
                    src_origin + y * src_stride - 3 + (q4 >> SUBPEL_BITS),
                    1,
                    q4,
                );
            }
            for (i, value) in values[..group].iter().enumerate() {
                store(
                    &mut data[dst_origin + y * dst_stride + x + i],
                    *value,
                    average,
                );
            }
        }
    }
}

fn vertical_in_place(
    simd: Simd,
    prediction: InPlacePrediction<'_>,
    params: &ConvolveParams,
    average: bool,
) {
    let InPlacePrediction {
        data,
        src_origin,
        src_stride,
        dst_origin,
        dst_stride,
    } = prediction;
    let pass = Pass::y(params, average);
    let first = src_origin - 3 * src_stride;
    if !average && params.y_step_q4 == 16 && simd == Simd::Avx2 {
        for y in 0..params.h {
            let q4 = params.y0_q4 + y * params.y_step_q4;
            for x in (0..params.w).step_by(4) {
                let values: [i32; 4] = std::array::from_fn(|i| {
                    pass.filter(
                        data,
                        first + (q4 >> SUBPEL_BITS) * src_stride + x + i,
                        src_stride,
                        q4,
                    )
                });
                for (i, value) in values.iter().enumerate() {
                    store(
                        &mut data[dst_origin + y * dst_stride + x + i],
                        *value,
                        false,
                    );
                }
            }
        }
    } else {
        for x in 0..params.w {
            for y in 0..params.h {
                let q4 = params.y0_q4 + y * params.y_step_q4;
                let value = pass.filter(
                    data,
                    first + (q4 >> SUBPEL_BITS) * src_stride + x,
                    src_stride,
                    q4,
                );
                store(&mut data[dst_origin + y * dst_stride + x], value, average);
            }
        }
    }
}

/// Validates the exact SIMD source footprint, including the final gather's
/// four bytes, and returns the first sample read.
#[cfg(target_arch = "x86_64")]
fn simd_start(
    simd: Simd,
    src_len: usize,
    src_origin: usize,
    src_stride: usize,
    pass: &Pass,
    vertical: bool,
) -> Option<usize> {
    if pass.average
        || pass.step_q4 != 16
        || pass.w == 0
        || pass.h == 0
        || !pass.w.is_multiple_of(4)
        || (vertical && (simd != Simd::Avx2 || src_stride > i32::MAX as usize / 7))
        || (!vertical && simd == Simd::Portable)
    {
        return None;
    }
    let spacing = if vertical { src_stride } else { 1 };
    let first = src_origin
        .checked_sub(spacing.checked_mul(3)?)?
        .checked_add((pass.q4 >> SUBPEL_BITS).checked_mul(spacing)?)?;
    let end = first
        .checked_add((pass.h - 1).checked_mul(src_stride)?)?
        .checked_add(7usize.checked_mul(spacing)?)?
        .checked_add(pass.w)?;
    (end <= src_len).then_some(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::reference::{SplitMix, cases, int, samples};

    // The recording's buffers: a 160×160 source with the block at (8, 8) and a
    // 64-wide destination holding the samples that averaging reads.
    const SRC_STRIDE: usize = 160;
    const SRC_ORIGIN: usize = 8 * SRC_STRIDE + 8;
    const DST_STRIDE: usize = 64;

    /// The passes and store mode of a recorded convolution.
    fn kernel(name: &str) -> ((bool, bool), bool) {
        match name {
            "copy" => ((false, false), false),
            "avg" => ((false, false), true),
            "horiz" => ((true, false), false),
            "avg_horiz" => ((true, false), true),
            "vert" => ((false, true), false),
            "avg_vert" => ((false, true), true),
            "2d" => ((true, true), false),
            "avg_2d" => ((true, true), true),
            _ => panic!("unknown convolution {name}"),
        }
    }

    /// The host's level and every level below it.
    fn levels() -> &'static [Simd] {
        match Simd::detect() {
            Simd::Portable => &[Simd::Portable],
            Simd::Sse41 => &[Simd::Portable, Simd::Sse41],
            Simd::Avx2 => &[Simd::Portable, Simd::Sse41, Simd::Avx2],
        }
    }

    fn run(simd: Simd, name: &str, src: &[u8], dst: &mut [u8], params: &ConvolveParams) -> Vec<u8> {
        let mut block = BlockMut::new(dst, 0, DST_STRIDE, params.w, params.h);
        let (passes, average) = kernel(name);
        convolve(
            simd, src, SRC_ORIGIN, SRC_STRIDE, &mut block, params, passes, average,
        );
        (0..params.w * params.h)
            .map(|i| dst[i / params.w * DST_STRIDE + i % params.w])
            .collect()
    }

    #[test]
    fn overlapping_horizontal_predictions_store_in_groups_of_four() {
        let params = ConvolveParams {
            kernel: &FILTER_KERNELS[3],
            x0_q4: 8,
            x_step_q4: 16,
            y0_q4: 0,
            y_step_q4: 16,
            w: 8,
            h: 1,
        };
        let mut data = [0u8; 32];
        for (i, value) in data[4..13].iter_mut().enumerate() {
            *value = i as u8 * 20;
        }
        let mut averaged = data;
        let simd = Simd::detect();
        convolve_in_place(simd, &mut data, 4, 32, 5, 32, &params, (true, false), false);
        let expected = if simd != Simd::Portable {
            [10, 30, 50, 70, 85, 110, 130, 150]
        } else {
            [10, 25, 43, 62, 81, 101, 121, 141]
        };
        assert_eq!(data[5..13], expected);
        convolve_in_place(
            simd,
            &mut averaged,
            4,
            32,
            5,
            32,
            &params,
            (true, false),
            true,
        );
        assert_eq!(averaged[5..13], [15, 34, 54, 74, 94, 114, 134, 154]);
    }

    #[test]
    fn overlapping_predictions_read_previously_written_rows() {
        let params = ConvolveParams {
            kernel: &FILTER_KERNELS[3],
            x0_q4: 0,
            x_step_q4: 16,
            y0_q4: 8,
            y_step_q4: 16,
            w: 4,
            h: 8,
        };
        let mut data = [0u8; 16 * 16];
        for y in 0..9 {
            data[(4 + y) * 16 + 4..(4 + y) * 16 + 8].fill(y as u8 * 20);
        }
        let mut averaged = data;
        let simd = Simd::detect();
        convolve_in_place(
            simd,
            &mut data,
            4 * 16 + 4,
            16,
            5 * 16 + 4,
            16,
            &params,
            (false, true),
            false,
        );
        convolve_in_place(
            simd,
            &mut averaged,
            4 * 16 + 4,
            16,
            5 * 16 + 4,
            16,
            &params,
            (false, true),
            true,
        );
        for (y, value) in [10, 25, 43, 62, 81, 101, 121, 141].iter().enumerate() {
            assert_eq!(data[(5 + y) * 16 + 4..(5 + y) * 16 + 8], [*value; 4]);
        }
        for (y, value) in [15, 34, 54, 74, 94, 114, 134, 154].iter().enumerate() {
            assert_eq!(averaged[(5 + y) * 16 + 4..(5 + y) * 16 + 8], [*value; 4]);
        }
    }

    #[test]
    fn two_pass_alias_prediction_finishes_reading_before_writing() {
        let params = ConvolveParams {
            kernel: &FILTER_KERNELS[0],
            x0_q4: 5,
            x_step_q4: 16,
            y0_q4: 7,
            y_step_q4: 16,
            w: 8,
            h: 8,
        };
        let source: Vec<u8> = (0..32 * 32)
            .map(|i| ((i * 17 + i / 32 * 19) % 256) as u8)
            .collect();
        for average in [false, true] {
            let mut output = source.clone();
            let mut expected = source.clone();
            let origin = 8 * 32 + 8;
            let dst = origin + 1;
            let simd = Simd::detect();
            let mut block = BlockMut::new(&mut expected, dst, 32, params.w, params.h);
            convolve(
                simd,
                &source,
                origin,
                32,
                &mut block,
                &params,
                (true, true),
                average,
            );
            convolve_in_place(
                simd,
                &mut output,
                origin,
                32,
                dst,
                32,
                &params,
                (true, true),
                average,
            );
            assert_eq!(output, expected);
        }
    }

    #[test]
    fn packed_predictions_use_exact_minimum_buffers() {
        let params = ConvolveParams {
            kernel: &FILTER_KERNELS[0],
            x0_q4: 0,
            x_step_q4: 16,
            y0_q4: 0,
            y_step_q4: 16,
            w: 4,
            h: 1,
        };
        for &simd in levels() {
            let mut dst = [0; 4];
            let mut block = BlockMut::new(&mut dst, 0, 4, 4, 1);
            convolve(
                simd,
                &[127u8; 11],
                3,
                11,
                &mut block,
                &params,
                (true, false),
                false,
            );
            assert_eq!(dst, [127; 4]);
            let mut dst = [0; 4];
            let mut block = BlockMut::new(&mut dst, 0, 4, 4, 1);
            convolve(
                simd,
                &[127u8; 32],
                12,
                4,
                &mut block,
                &params,
                (false, true),
                false,
            );
            assert_eq!(dst, [127; 4]);
        }
    }

    #[test]
    fn matches_the_recording_for_every_kernel_and_step() {
        for case in cases("convolve") {
            let params = ConvolveParams {
                kernel: &FILTER_KERNELS[int(&case, "kernel")],
                x0_q4: int(&case, "x0"),
                x_step_q4: int(&case, "xs"),
                y0_q4: int(&case, "y0"),
                y_step_q4: int(&case, "ys"),
                w: int(&case, "w"),
                h: int(&case, "h"),
            };
            for &simd in levels() {
                let mut rng = SplitMix::new(case["seed"].as_u64().unwrap());
                let mut src = vec![0u8; SRC_STRIDE * SRC_STRIDE];
                let mut dst = vec![0u8; DST_STRIDE * DST_STRIDE];
                rng.fill_uniform(&mut src);
                rng.fill_uniform(&mut dst);
                let actual = run(simd, case["fn"].as_str().unwrap(), &src, &mut dst, &params);
                assert_eq!(actual, samples(&case, "out"), "{simd:?} {case}");
            }
        }
    }
}
