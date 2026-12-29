use crate::resample_tables::*;
use crate::rounding::round_half_even;

/// Renderer sample-rate conversion quality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResampleQuality {
    Default,
    High,
    Low,
}

impl ResampleQuality {
    /// Samples retained by the renderer between windows, including low quality.
    pub const fn history_len(self) -> usize {
        match self {
            Self::Default | Self::Low => 4,
            Self::High => 8,
        }
    }

    const fn taps(self) -> usize {
        match self {
            Self::Default => 4,
            Self::High => 8,
            Self::Low => 1,
        }
    }
}

/// Invalid requests leave all output samples and phase bits unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResampleError {
    InvalidRatio,
    InvalidPhase,
    SizeOverflow,
    InputTooShort,
}

impl std::fmt::Display for ResampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidRatio => "resampling ratio must be finite and nonnegative",
            Self::InvalidPhase => "resampling phase must be finite and in [0, 1)",
            Self::SizeOverflow => "resampling position exceeds the source index domain",
            Self::InputTooShort => "input does not contain the complete filter window",
        })
    }
}

impl std::error::Error for ResampleError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Evaluation {
    Scalar,
    Sse,
    Avx,
}

fn evaluation(quality: ResampleQuality) -> Evaluation {
    #[cfg(target_arch = "x86_64")]
    match quality {
        ResampleQuality::Default
            if std::is_x86_feature_detected!("sse4.1") && std::is_x86_feature_detected!("sse3") =>
        {
            return Evaluation::Sse;
        }
        ResampleQuality::High if std::is_x86_feature_detected!("avx2") => {
            return Evaluation::Avx;
        }
        _ => {}
    }
    let _ = quality;
    Evaluation::Scalar
}

/// Resample a window that begins with caller-owned history.
///
/// Writes the entire output slice in unnormalized sample amplitude, advances
/// normalized binary32 phase, and returns the reached integral input position.
/// Only complete windows actually read must exist; after the final output the
/// returned position may exceed input length. The caller owns retained history,
/// loop transitions, starvation padding and the next input window. No allocation,
/// I/O or retained borrow occurs. The SSE and AVX paths keep a fixed reduction
/// order and four-output default-quality phase grouping, which match the
/// recorded runs, so other chunk boundaries can produce different samples or
/// phase.
pub fn resample(
    input: &[i16],
    output: &mut [f32],
    ratio: f32,
    phase: &mut f32,
    quality: ResampleQuality,
) -> Result<usize, ResampleError> {
    resample_evaluated(input, output, ratio, phase, quality, evaluation(quality))
}

/// Renderer windows at ratio one and zero phase reach exactly `count - 1`.
/// Other pitches retain the checked path: the renderer's rounded `needed`
/// calculation alone does not prove grouped binary32 sample positions.
pub(crate) fn resample_voice(
    input: &[i16],
    output: &mut [f32],
    ratio: f32,
    phase: &mut f32,
    quality: ResampleQuality,
) -> Result<usize, ResampleError> {
    if ratio == 1.0
        && *phase == 0.0
        && output.len() <= i32::MAX as usize
        && (output.is_empty() || output.len() - 1 + quality.taps() <= input.len())
    {
        let (consumed, final_phase) =
            render(input, output, ratio, *phase, quality, evaluation(quality))?;
        *phase = final_phase;
        Ok(consumed)
    } else {
        resample(input, output, ratio, phase, quality)
    }
}

fn resample_evaluated(
    input: &[i16],
    output: &mut [f32],
    ratio: f32,
    phase: &mut f32,
    quality: ResampleQuality,
    evaluation: Evaluation,
) -> Result<usize, ResampleError> {
    if !ratio.is_finite() || ratio < 0.0 {
        return Err(ResampleError::InvalidRatio);
    }
    if !phase.is_finite() || !(0.0..1.0).contains(phase) {
        return Err(ResampleError::InvalidPhase);
    }
    if output.len() > i32::MAX as usize {
        return Err(ResampleError::SizeOverflow);
    }
    // Walking the same path twice proves every load before any write. A formula
    // based on ratio * count would not reproduce grouped binary32 phase updates.
    let (consumed, final_phase) = positions(
        output.len(),
        ratio,
        *phase,
        evaluation,
        |_, position, _, _| {
            if position
                .checked_add(quality.taps())
                .ok_or(ResampleError::SizeOverflow)?
                > input.len()
            {
                return Err(ResampleError::InputTooShort);
            }
            Ok(())
        },
    )?;
    render(input, output, ratio, *phase, quality, evaluation)
        .expect("preflight proved identical progression");
    *phase = final_phase;
    Ok(consumed)
}

fn render(
    input: &[i16],
    output: &mut [f32],
    ratio: f32,
    phase: f32,
    quality: ResampleQuality,
    evaluation: Evaluation,
) -> Result<(usize, f32), ResampleError> {
    let table = table(quality, ratio);
    let mut indices = [0; 4];
    let mut rows = [0; 4];
    positions(
        output.len(),
        ratio,
        phase,
        evaluation,
        |i, position, row, paired| {
            if evaluation == Evaluation::Sse && paired {
                indices[i & 3] = position;
                rows[i & 3] = row;
                if i & 3 == 3 {
                    default_batch(input, indices, table, rows, &mut output[i - 3..i + 1]);
                }
                return Ok(());
            }
            output[i] = match quality {
                ResampleQuality::Low => f32::from(input[position]),
                _ => {
                    let samples = &input[position..position + quality.taps()];
                    let coefficients = &table[row * quality.taps()..(row + 1) * quality.taps()];
                    filter(
                        samples,
                        coefficients,
                        if paired {
                            evaluation
                        } else {
                            Evaluation::Scalar
                        },
                    )
                }
            };
            Ok(())
        },
    )
}

fn default_batch(
    input: &[i16],
    indices: [usize; 4],
    table: &[f32],
    rows: [usize; 4],
    output: &mut [f32],
) {
    let samples = indices.map(|index| &input[index..index + 4]);
    let coefficients = rows.map(|row| &table[row * 4..row * 4 + 4]);
    #[cfg(target_arch = "x86_64")]
    {
        // The slices prove all loads; dispatch requires SSE3 and SSE4.1.
        unsafe { x86::default_batch(samples, coefficients, output) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    for i in 0..4 {
        output[i] = filter(samples[i], coefficients[i], Evaluation::Scalar);
    }
}

fn table(quality: ResampleQuality, ratio: f32) -> &'static [f32] {
    let tables: [&[f32]; 3] = match quality {
        ResampleQuality::Default => [&NORMAL_0, &NORMAL_1, &NORMAL_2],
        ResampleQuality::High => [&HIGH_0, &HIGH_1, &HIGH_2],
        ResampleQuality::Low => return &[],
    };
    tables[if ratio <= 1.0 {
        1
    } else if ratio > 1.333313 {
        0
    } else {
        2
    }]
}

fn integral(value: f32) -> Result<usize, ResampleError> {
    if !value.is_finite() || !(0.0..2147483648.0).contains(&value) {
        return Err(ResampleError::SizeOverflow);
    }
    Ok(value as usize)
}

fn advance(position: usize, phase: &mut f32) -> Result<usize, ResampleError> {
    let step = integral(*phase)?;
    let position = position
        .checked_add(step)
        .filter(|v| *v <= i32::MAX as usize)
        .ok_or(ResampleError::SizeOverflow)?;
    *phase -= step as f32;
    Ok(position)
}

fn positions(
    count: usize,
    ratio: f32,
    mut phase: f32,
    evaluation: Evaluation,
    mut visit: impl FnMut(usize, usize, usize, bool) -> Result<(), ResampleError>,
) -> Result<(usize, f32), ResampleError> {
    let mut position = 0;
    let mut i = 0;
    if evaluation == Evaluation::Sse {
        while i < (count & !3) {
            if ratio == 1.0 {
                for j in 0..4 {
                    visit(i + j, position + j, 0, true)?;
                }
                position += 4;
            } else {
                for j in 0..4 {
                    let offset = if j == 0 { 0 } else { integral(phase)? };
                    let index = position
                        .checked_add(offset)
                        .filter(|v| *v <= i32::MAX as usize)
                        .ok_or(ResampleError::SizeOverflow)?;
                    let row = integral(phase * 128.0)? & 127;
                    visit(i + j, index, row, true)?;
                    phase += ratio;
                }
                position = advance(position, &mut phase)?;
            }
            i += 4;
        }
    }
    while i < count {
        visit(
            i,
            position,
            integral(phase * 128.0)?,
            evaluation == Evaluation::Avx,
        )?;
        phase += ratio;
        position = advance(position, &mut phase)?;
        i += 1;
    }
    Ok((position, phase))
}

fn filter(samples: &[i16], coefficients: &[f32], evaluation: Evaluation) -> f32 {
    #[cfg(target_arch = "x86_64")]
    match evaluation {
        Evaluation::Avx => {
            // Dispatch requires AVX2 and the slice proves eight readable i16s.
            return unsafe { x86::high_filter(samples, coefficients) };
        }
        Evaluation::Scalar | Evaluation::Sse => {}
    }
    let _ = evaluation;
    let mut sum = f32::from(samples[0]) * coefficients[0];
    for i in 1..samples.len() {
        sum += f32::from(samples[i]) * coefficients[i];
    }
    round_half_even(sum)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use crate::rounding::round_half_even;
    use std::arch::x86_64::*;

    #[target_feature(enable = "sse3,sse4.1")]
    pub(super) unsafe fn default_batch(
        samples: [&[i16]; 4],
        coefficients: [&[f32]; 4],
        output: &mut [f32],
    ) {
        let mut products = [_mm_setzero_ps(); 4];
        for i in 0..4 {
            // loadl reads exactly the four i16s in each checked filter window.
            let input = unsafe { _mm_loadl_epi64(samples[i].as_ptr().cast()) };
            let input = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(input));
            let parameters = unsafe { _mm_loadu_ps(coefficients[i].as_ptr()) };
            products[i] = _mm_mul_ps(input, parameters);
        }
        let pairs01 = _mm_hadd_ps(products[0], products[1]);
        let pairs23 = _mm_hadd_ps(products[2], products[3]);
        let sums = _mm_hadd_ps(pairs01, pairs23);
        unsafe { _mm_storeu_ps(output.as_mut_ptr(), _mm_round_ps::<0>(sums)) };
    }

    #[cfg(test)]
    #[target_feature(enable = "sse3,sse4.1")]
    pub(super) unsafe fn default_filter(samples: &[i16], coefficients: &[f32]) -> f32 {
        // loadl reads exactly four validated i16s, not a full 128-bit window.
        let input = unsafe { _mm_loadl_epi64(samples.as_ptr().cast()) };
        let input = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(input));
        let parameters = unsafe { _mm_loadu_ps(coefficients.as_ptr()) };
        let products = _mm_mul_ps(input, parameters);
        let pairs = _mm_hadd_ps(products, products);
        _mm_cvtss_f32(_mm_round_ps::<0>(_mm_hadd_ps(pairs, pairs)))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn high_filter(samples: &[i16], coefficients: &[f32]) -> f32 {
        // The unaligned load reads exactly the eight validated i16 samples.
        let input = unsafe { _mm_loadu_si128(samples.as_ptr().cast()) };
        let input = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(input));
        let parameters = unsafe { _mm256_loadu_ps(coefficients.as_ptr()) };
        let dot = _mm256_dp_ps::<0xff>(input, parameters);
        round_half_even(
            _mm_cvtss_f32(_mm256_castps256_ps128(dot))
                + _mm_cvtss_f32(_mm256_extractf128_ps::<1>(dot)),
        )
    }
}

#[cfg(test)]
#[path = "resample_tests.rs"]
mod tests;
