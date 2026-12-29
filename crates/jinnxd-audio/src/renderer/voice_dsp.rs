use super::voice::Progress;
use super::{AudioMemory, RenderFault};
use crate::resample::resample_voice;
use crate::{AdpcmContext, ResampleQuality, decode_adpcm, decode_pcm_float, decode_pcm16};
use std::ops::Range;

const TEMP_SAMPLES: usize = 0x3f00;

#[derive(Clone, Copy, Debug)]
pub(super) struct DspWave {
    pub address: u64,
    pub size: u32,
    pub context: u64,
    pub start: u32,
    pub end: u32,
    pub looping: bool,
    pub end_of_stream: bool,
    pub loop_start: u32,
    pub loop_end: u32,
    pub loop_count: i32,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct VoiceCommand {
    pub resource: usize,
    pub output_channel: usize,
    pub channel: usize,
    pub channels: usize,
    pub rate: u32,
    pub pitch: f32,
    pub format: u8,
    pub decoding: u16,
    pub quality: u8,
    pub waves: [DspWave; 4],
    pub coefficients: u64,
    pub coefficient_size: u64,
}
#[derive(Debug)]
pub(super) struct Scratch {
    decoded: Vec<i16>,
    bytes: Vec<u8>,
}
impl Scratch {
    pub fn new() -> Result<Self, RenderFault> {
        Ok(Self {
            decoded: super::storage::allocate(TEMP_SAMPLES, 0)?,
            bytes: super::storage::allocate(TEMP_SAMPLES * 6 * 4, 0)?,
        })
    }
}
impl VoiceCommand {
    pub fn process(
        &self,
        memory: &dyn AudioMemory,
        progress: &mut Progress,
        scratch: &mut Scratch,
        output: &mut [f32],
        target_rate: u32,
    ) -> Result<(), RenderFault> {
        let quality = match self.quality {
            0 => ResampleQuality::Default,
            1 => ResampleQuality::High,
            2 => ResampleQuality::Low,
            _ => return Err(RenderFault::InputRange),
        };
        let history = quality.history_len();
        let ratio = self.rate as f32 / target_rate as f32 * self.pitch;
        // Float-to-int conversions saturate and map NaN to 0.
        let needed = (progress.fraction + ratio * output.len() as f32).trunc() as i32;
        if needed < 0 || needed.wrapping_add(history as i32) > TEMP_SAMPLES as i32 {
            return Ok(());
        }
        if output.is_empty() {
            // An empty quantum processes nothing and leaves the voice unchanged.
            return Ok(());
        }
        // Resampling runs in passes of at most this many output samples. A
        // needed count that saturates passes the check above through the
        // wrapped addition; with a large sample count its pass length can
        // still be positive and smaller than the quantum.
        let per_pass = ((TEMP_SAMPLES as f32 - progress.fraction) / ratio).trunc() as i32;
        if per_pass == 0 {
            // A NaN ratio or one that saturates the needed sample count: the
            // passes would never advance, so the quantum faults instead of
            // hanging the audio thread.
            return Err(RenderFault::NoProgress("voice resampling"));
        }
        if per_pass < 0 {
            // A negative ratio would index the buffers past their ends, which
            // faults.
            return Err(RenderFault::InputRange);
        }
        let samples = output.len();
        let per_pass = (per_pass as usize).min(samples);
        let bypass = self.decoding & 2 != 0;
        let prefix = if bypass { 0 } else { history };
        if !bypass && per_pass < samples {
            // Every pass converts the cleared output in place and then
            // resamples into its start, so only the last pass's samples remain.
            output[per_pass..].fill(0.0);
        }
        let mut fraction = progress.fraction;
        let mut index = progress.index as usize;
        let mut offset = progress.offset;
        let mut consumed = progress.consumed;
        let mut played = progress.played;
        let mut processed = 0;
        while processed < samples {
            let needed = (fraction + ratio * per_pass as f32).trunc().max(0.0) as usize;
            if !bypass {
                scratch.decoded[..history].copy_from_slice(&progress.history[..history]);
            }
            let mut decoded = 0;
            while decoded < needed {
                if index >= 4 {
                    index = 0;
                    played = 0;
                }
                if !progress.valid[index] {
                    break;
                }
                let wave = &self.waves[index];
                if offset == 0 && self.format == 6 && wave.context != 0 {
                    let mut bytes = [0; 6];
                    memory
                        .read(wave.context, &mut bytes)
                        .map_err(RenderFault::Memory)?;
                    progress.context = AdpcmContext::from_le_bytes(bytes);
                }
                let (start, end) = if progress.loops > 0
                    && wave.loop_start != 0
                    && wave.loop_end != 0
                    && wave.loop_start <= wave.loop_end
                {
                    (wave.loop_start as i32, wave.loop_end as i32)
                } else {
                    (wave.start as i32, wave.end as i32)
                };
                let remaining = end.wrapping_sub(start).wrapping_sub(offset);
                let count = (needed - decoded).min(remaining.max(0) as usize);
                if matches!(self.format, 2 | 5)
                    && wave.address != 0
                    && wave.size != 0
                    && end >= start
                {
                    let bytes = if self.format == 2 { 2 } else { 4 };
                    let span_size = remaining
                        .min((needed - decoded) as i32)
                        .wrapping_mul(bytes)
                        .wrapping_mul(self.channels as i32);
                    // A negative PCM span size faults before local progress is committed.
                    if span_size < 0 {
                        return Err(RenderFault::Memory(
                            jinnxd_memory::GuestMemoryError::OutOfRange,
                        ));
                    }
                }
                // Decoding past the temporary buffer faults.
                let destination = scratch
                    .decoded
                    .get_mut(prefix + decoded..prefix + decoded + count)
                    .ok_or(RenderFault::InputRange)?;
                let count = if wave.address == 0 || wave.size == 0 {
                    if self.format == 6 {
                        // The ADPCM caller admits coefficients even for an empty wave.
                        read_complete(
                            memory,
                            self.coefficients,
                            self.coefficient_size,
                            0..0,
                            &mut [],
                        )?;
                    }
                    0
                } else {
                    let position = start.wrapping_add(offset);
                    if position < 0 {
                        return Err(RenderFault::InputRange);
                    }
                    let position = position as usize;
                    match self.format {
                        2 | 5 => {
                            let bytes = if self.format == 2 { 2 } else { 4 };
                            let length = count
                                .checked_mul(self.channels)
                                .and_then(|n| n.checked_mul(bytes))
                                .ok_or(RenderFault::InputRange)?;
                            let byte_offset =
                                position.wrapping_mul(self.channels).wrapping_mul(bytes);
                            let input = scratch
                                .bytes
                                .get_mut(..length)
                                .ok_or(RenderFault::InputRange)?;
                            memory
                                .read(wave.address.wrapping_add(byte_offset as u64), input)
                                .map_err(RenderFault::Memory)?;
                            if self.format == 2 {
                                decode_pcm16(
                                    input,
                                    0..count,
                                    self.channel,
                                    self.channels,
                                    destination,
                                )
                            } else {
                                decode_pcm_float(
                                    input,
                                    0..count,
                                    self.channel,
                                    self.channels,
                                    destination,
                                )
                            }
                            .map_err(|_| RenderFault::InputRange)?
                        }
                        6 => {
                            let first_frame = position / 14;
                            let first = first_frame * 8;
                            let last = if count == 0 {
                                first
                            } else {
                                let last = position + count - 1;
                                last / 14 * 8 + 2 + last % 14 / 2
                            };
                            let input = scratch
                                .bytes
                                .get_mut(..last - first)
                                .ok_or(RenderFault::InputRange)?;
                            read_complete(
                                memory,
                                wave.address,
                                u64::from(wave.size),
                                first..last,
                                input,
                            )?;
                            let mut coefficient_bytes = [0; 64];
                            let retained = (self.coefficient_size as u32 as usize).min(64);
                            read_complete(
                                memory,
                                self.coefficients,
                                self.coefficient_size,
                                0..retained,
                                &mut coefficient_bytes[..retained],
                            )?;
                            let coefficients: [i16; 32] = std::array::from_fn(|i| {
                                i16::from_le_bytes([
                                    coefficient_bytes[i * 2],
                                    coefficient_bytes[i * 2 + 1],
                                ])
                            });
                            let relative = position - first_frame * 14;
                            decode_adpcm(
                                input,
                                relative..relative + count,
                                &coefficients[..retained / 2],
                                &mut progress.context,
                                destination,
                            )
                            .map_err(|_| RenderFault::InputRange)?
                        }
                        // The command's processing estimate rejects other formats at generation.
                        _ => return Err(RenderFault::Unsupported("sample format")),
                    }
                };
                decoded += count;
                offset = offset.wrapping_add(count as i32);
                played = played.wrapping_add(count as u64);
                if offset >= end.wrapping_sub(start) || count == 0 {
                    offset = 0;
                    if wave.looping {
                        progress.loops = progress.loops.wrapping_add(1);
                        if wave.loop_count >= 0 && (count == 0 || progress.loops > wave.loop_count)
                        {
                            mark_end(progress, wave, &mut index, &mut consumed, &mut played);
                        }
                        if count == 0 {
                            break;
                        }
                        if self.decoding & 1 != 0 {
                            played = 0;
                        }
                    } else {
                        mark_end(progress, wave, &mut index, &mut consumed, &mut played);
                    }
                }
            }
            if bypass {
                let destination = output.get_mut(..decoded).ok_or(RenderFault::OutputRange)?;
                for (sample, input) in destination.iter_mut().zip(&scratch.decoded[..decoded]) {
                    *sample = f32::from(*input);
                }
            } else {
                // The undecoded rest of the temporary buffer is cleared.
                if prefix + needed > TEMP_SAMPLES {
                    return Err(RenderFault::InputRange);
                }
                let start = prefix + decoded;
                let end = if per_pass == samples {
                    prefix + needed
                } else {
                    // Short passes read only the samples their outputs reach and
                    // the next history; the rest of the cleared range is unread.
                    let reach = (fraction + ratio * (per_pass - 1) as f32) as usize;
                    (reach + history + 16).min(prefix + needed)
                };
                if start < end {
                    scratch.decoded[start..end].fill(0);
                }
                let tail = start.max(needed)..needed + history;
                if !tail.is_empty() {
                    scratch.decoded[tail].fill(0);
                }
                resample_voice(
                    &scratch.decoded[..prefix + needed],
                    &mut output[..per_pass],
                    ratio,
                    &mut fraction,
                    quality,
                )
                .map_err(|_| RenderFault::InputRange)?;
                progress.history[..history]
                    .copy_from_slice(&scratch.decoded[needed..needed + history]);
            }
            processed += per_pass;
        }
        progress.index = index as u32;
        progress.offset = offset;
        progress.consumed = consumed;
        progress.played = played;
        progress.fraction = fraction;
        Ok(())
    }
}
fn mark_end(
    progress: &mut Progress,
    wave: &DspWave,
    index: &mut usize,
    consumed: &mut u32,
    played: &mut u64,
) {
    progress.valid[*index] = false;
    *index = (*index + 1) % 4;
    progress.loops = 0;
    *consumed = consumed.wrapping_add(1);
    if wave.end_of_stream {
        *played = 0;
    }
}
fn read_complete(
    memory: &dyn AudioMemory,
    address: u64,
    declared: u64,
    range: Range<usize>,
    output: &mut [u8],
) -> Result<(), RenderFault> {
    let length = declared as i32;
    if length < 0 {
        return Err(RenderFault::InputRange);
    }
    // The whole declared range must be accessible, even when a smaller sample
    // window is decoded.
    memory
        .admit_range(address, length as u64)
        .map_err(RenderFault::Memory)?;
    if range.end > length as usize {
        return Err(RenderFault::InputRange);
    }
    memory
        .read(address.wrapping_add(range.start as u64), output)
        .map_err(RenderFault::Memory)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_memory::GuestMemoryError;
    use std::cell::{Cell, RefCell};

    const BASE: u64 = 0x1000;

    /// Mono PCM16 samples at `BASE`.
    struct Samples(Vec<u8>);
    impl AudioMemory for Samples {
        fn admit_range(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
            let end = address
                .checked_add(size)
                .ok_or(GuestMemoryError::OutOfRange)?;
            if address < BASE || end > BASE + self.0.len() as u64 {
                return Err(GuestMemoryError::OutOfRange);
            }
            Ok(())
        }
        fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
            self.admit_range(address, output.len() as u64)?;
            let start = (address - BASE) as usize;
            output.copy_from_slice(&self.0[start..start + output.len()]);
            Ok(())
        }
        fn write(&self, _: u64, _: &[u8]) -> Result<(), GuestMemoryError> {
            Err(GuestMemoryError::UnsupportedAccess)
        }
    }

    fn memory() -> Samples {
        Samples(
            (0..1000i16)
                .flat_map(|i| (i * 31 - 9000).to_le_bytes())
                .collect(),
        )
    }

    fn voice(pitch: f32) -> VoiceCommand {
        let wave = DspWave {
            address: BASE,
            size: 2000,
            context: 0,
            start: 0,
            end: 1000,
            looping: false,
            end_of_stream: false,
            loop_start: 0,
            loop_end: 0,
            loop_count: 0,
        };
        VoiceCommand {
            resource: 0,
            output_channel: 0,
            channel: 0,
            channels: 1,
            rate: 48000,
            pitch,
            format: 2,
            decoding: 0,
            quality: 0,
            waves: [wave; 4],
            coefficients: 0,
            coefficient_size: 0,
        }
    }

    /// Progress after one quantum at pitch 1.27: a nonzero fraction and history.
    fn playing(memory: &Samples, scratch: &mut Scratch) -> Progress {
        let mut progress = Progress {
            valid: [true, false, false, false],
            ..Progress::default()
        };
        voice(1.27)
            .process(memory, &mut progress, scratch, &mut [0.0; 240], 48000)
            .unwrap();
        assert_ne!(progress.fraction, 0.0);
        assert_ne!(progress.history[..4], [0; 4]);
        progress
    }

    fn run(pitch: f32, output: &mut [f32]) -> (Progress, Result<(), RenderFault>, Progress) {
        let memory = memory();
        let mut scratch = Scratch::new().unwrap();
        let before = playing(&memory, &mut scratch);
        let mut progress = before;
        let result = voice(pitch).process(&memory, &mut progress, &mut scratch, output, 48000);
        (before, result, progress)
    }

    fn assert_unchanged(before: &Progress, after: &Progress) {
        assert_eq!(format!("{before:?}"), format!("{after:?}"));
    }

    #[test]
    fn zero_pitch_resamples_the_history_without_consuming_samples() {
        let mut output = [f32::NAN; 240];
        let (before, result, after) = run(0.0, &mut output);
        result.unwrap();
        assert!(output.iter().all(|sample| *sample == output[0]));
        assert_ne!(output[0], 0.0);
        assert_unchanged(&before, &after);
    }

    #[test]
    fn ratios_that_make_no_progress_fault_without_changes() {
        // NaN gives zero samples per pass; the others saturate the needed count.
        for pitch in [f32::NAN, f32::INFINITY, 8947849.0, f32::MAX] {
            let mut output = [7.0; 240];
            let (before, result, after) = run(pitch, &mut output);
            assert!(
                matches!(result, Err(RenderFault::NoProgress("voice resampling"))),
                "pitch {pitch}: {result:?}"
            );
            assert_unchanged(&before, &after);
            assert!(output.iter().all(|sample| *sample == 7.0));
        }
    }

    #[test]
    fn the_largest_unsaturated_ratio_skips_the_voice() {
        let mut output = [7.0; 240];
        let (before, result, after) = run(8947848.0, &mut output);
        result.unwrap();
        assert_unchanged(&before, &after);
        assert!(output.iter().all(|sample| *sample == 7.0));
    }

    #[test]
    fn negative_ratios_that_need_no_samples_fault() {
        for pitch in [-0.0, -1e-6, -0.001] {
            let mut output = [7.0; 240];
            let (before, result, after) = run(pitch, &mut output);
            assert!(
                matches!(result, Err(RenderFault::InputRange)),
                "pitch {pitch}: {result:?}"
            );
            assert_unchanged(&before, &after);
        }
        // Larger negative ratios need a negative count and skip the voice.
        let (before, result, after) = run(-1.0, &mut [7.0; 240]);
        result.unwrap();
        assert_unchanged(&before, &after);
    }

    #[test]
    fn saturated_needs_with_large_quanta_resample_in_short_passes() {
        // 16000 x 140,000 saturates the needed count, so the voice passes the check
        // and runs 140,000 passes of one sample, each decoding 16000 samples.
        let memory = memory();
        let mut scratch = Scratch::new().unwrap();
        let mut progress = playing(&memory, &mut scratch);
        let mut output = vec![7.0; 140_000];
        voice(16000.0)
            .process(&memory, &mut progress, &mut scratch, &mut output, 48000)
            .unwrap();
        // The first pass consumes the wave; later passes resample silence into
        // the first sample, and the in-place conversion clears the rest.
        assert!(output.iter().all(|sample| *sample == 0.0));
        assert_eq!(progress.valid, [false; 4]);
        assert_eq!(progress.consumed, 1);
        assert_eq!(progress.history, [0; 8]);
        assert!((0.0..1.0).contains(&progress.fraction));
        // A pass that needs more than the temporary buffer holds faults.
        let mut progress = playing(&memory, &mut scratch);
        let result =
            voice(16126.0).process(&memory, &mut progress, &mut scratch, &mut output, 48000);
        assert!(matches!(result, Err(RenderFault::InputRange)), "{result:?}");
    }

    #[test]
    fn an_empty_quantum_leaves_every_ratio_alone() {
        for pitch in [f32::NAN, f32::INFINITY, -0.001, 0.0, 1.0] {
            let (before, result, after) = run(pitch, &mut []);
            result.unwrap();
            assert_unchanged(&before, &after);
        }
    }

    #[test]
    fn pcm_copies_consumed_bytes_and_rereads_after_writes_or_remaps() {
        struct LivePcm {
            bytes: RefCell<Vec<u8>>,
            mapped: Cell<bool>,
            copied: Cell<usize>,
        }
        impl AudioMemory for LivePcm {
            fn admit_range(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
                if !self.mapped.get()
                    || address < BASE
                    || address
                        .checked_add(size)
                        .is_none_or(|end| end > BASE + self.bytes.borrow().len() as u64)
                {
                    return Err(GuestMemoryError::OutOfRange);
                }
                Ok(())
            }
            fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
                self.admit_range(address, output.len() as u64)?;
                let start = (address - BASE) as usize;
                output.copy_from_slice(&self.bytes.borrow()[start..start + output.len()]);
                self.copied.set(self.copied.get() + output.len());
                Ok(())
            }
            fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
                self.admit_range(address, input.len() as u64)?;
                let start = (address - BASE) as usize;
                self.bytes.borrow_mut()[start..start + input.len()].copy_from_slice(input);
                Ok(())
            }
        }
        for (format, bytes_per_sample) in [(2, 2), (5, 4)] {
            let frame = |left: i16, right: i16| -> Vec<u8> {
                if format == 2 {
                    [left, right]
                        .into_iter()
                        .flat_map(i16::to_le_bytes)
                        .collect()
                } else {
                    [left, right]
                        .into_iter()
                        .flat_map(|sample| ((f32::from(sample) + 0.5) / 32767.0).to_le_bytes())
                        .collect()
                }
            };
            let memory = LivePcm {
                bytes: RefCell::new(frame(100, 200).repeat(1000)),
                mapped: Cell::new(true),
                copied: Cell::new(0),
            };
            let mut command = voice(1.0);
            command.channels = 2;
            command.format = format;
            command.decoding = 2;
            command.waves[0].size = (1000 * 2 * bytes_per_sample) as u32;
            let progress = Progress {
                valid: [true, false, false, false],
                ..Progress::default()
            };
            let mut scratch = Scratch::new().unwrap();
            let mut output = [0.0; 240];
            command
                .process(&memory, &mut { progress }, &mut scratch, &mut output, 48000)
                .unwrap();
            assert!(output.iter().all(|sample| *sample == 100.0));
            assert_eq!(memory.copied.get(), 240 * 2 * bytes_per_sample);

            memory.write(BASE, &frame(800, 900).repeat(240)).unwrap();
            command.channel = 1;
            command
                .process(&memory, &mut { progress }, &mut scratch, &mut output, 48000)
                .unwrap();
            assert!(output.iter().all(|sample| *sample == 900.0));
            assert_eq!(memory.copied.get(), 2 * 240 * 2 * bytes_per_sample);

            memory.mapped.set(false);
            output.fill(7.0);
            let mut after = progress;
            assert!(matches!(
                command.process(&memory, &mut after, &mut scratch, &mut output, 48000),
                Err(RenderFault::Memory(_))
            ));
            assert_unchanged(&progress, &after);
            assert!(output.iter().all(|sample| *sample == 7.0));
            assert_eq!(memory.copied.get(), 2 * 240 * 2 * bytes_per_sample);
        }
    }
}
