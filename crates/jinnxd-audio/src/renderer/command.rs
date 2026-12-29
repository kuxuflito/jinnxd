//! Generated mix commands and their sample arithmetic.
use super::RenderFault;
use super::arithmetic;
use super::biquad::{self, BiquadFilter, BiquadState};
use super::effect::{EffectCommand, EffectStates};
use super::memory::AudioMemory;
use super::performance::EntryAddress;
use super::sink::SinkCommand;
use super::voice::Progress;
use crate::rounding::round_half_even;

/// Channel count of one voice. Mix buffers are followed by this many voice channel buffers.
pub(super) const VOICE_CHANNELS: u32 = 6;
/// Per-voice and per-mix volume arrays hold this many destination buffers.
pub(super) const MIX_BUFFER_MAX: usize = 24;
/// The channels of one effect, sink or voice.
pub(crate) const CHANNEL_MAX: usize = 6;

/// One generated DSP operation. Buffer indices are truncated to 16 bits.
#[derive(Clone, Copy, Debug)]
pub(super) enum Command {
    /// Clears every mix buffer at the start of a quantum.
    ClearMixBuffer,
    /// Index into the quantum's voice data source commands.
    DataSource(usize),
    /// Moves a stopped voice's last mixed samples into the depop buffer.
    DepopPrepare {
        resource: usize,
        offset: u32,
        count: u32,
    },
    VolumeRamp {
        buffer: u16,
        from: f32,
        to: f32,
    },
    MixRamp {
        resource: usize,
        input: u16,
        output: u16,
        last: usize,
        from: f32,
        to: f32,
    },
    /// Ramps one voice channel into `count` consecutive buffers; volumes index
    /// the quantum's grouped volume storage.
    MixRampGrouped {
        resource: usize,
        input: u16,
        output: u32,
        count: usize,
        volumes: usize,
    },
    DepopForMixBuffers {
        offset: u32,
        count: u32,
        decay: f32,
    },
    Mix {
        input: u16,
        output: u16,
        volume: f32,
    },
    Volume {
        buffer: u16,
        volume: f32,
    },
    /// One filter from `input` into `output`. Indices are signed; a negative
    /// index is skipped.
    BiquadFilter {
        input: i32,
        output: i32,
        filter: BiquadFilter,
        state: BiquadTarget,
        /// Clears the state before filtering.
        reset: bool,
    },
    /// Both filters of a voice channel in place, from REV10 when both are enabled.
    MultiTapBiquadFilter {
        buffer: i32,
        filters: [BiquadFilter; 2],
        resource: usize,
        reset: [bool; 2],
    },
    CopyMixBuffer {
        input: u16,
        output: u16,
    },
    /// A splitter destination's enabled filter (REV12+) applied to one buffer
    /// pair and mixed.
    BiquadFilterAndMix {
        mix: FilterMix,
        filter: BiquadFilter,
        /// Clears the state before filtering.
        reset: bool,
    },
    /// Both filters of a splitter destination in sequence, mixed.
    MultiTapBiquadFilterAndMix {
        mix: FilterMix,
        filters: [BiquadFilter; 2],
        reset: [bool; 2],
    },
    /// Index into the quantum's effect command records: delay, reverb, 3D
    /// reverb, limiter, compressor, auxiliary buffer and capture buffer
    /// commands, which carry their parameter copies.
    Effect(usize),
    /// Records the start time of a performance entry.
    PerformanceStart(EntryAddress),
    /// Records the processing time of a performance entry and counts it.
    /// `None` is a missing entry, which faults when processed.
    PerformanceEnd(Option<EntryAddress>),
    /// A sink command, which runs after the final mix.
    Sink(SinkCommand),
}

impl Command {
    /// The command's type name in command lists; data sources share one name.
    #[cfg(feature = "test-support")]
    pub(super) fn kind(&self, effects: &[EffectCommand]) -> &'static str {
        match self {
            Command::ClearMixBuffer => "ClearMixBuffer",
            Command::DataSource(_) => "DataSource",
            Command::DepopPrepare { .. } => "DepopPrepare",
            Command::VolumeRamp { .. } => "VolumeRamp",
            Command::MixRamp { .. } => "MixRamp",
            Command::MixRampGrouped { .. } => "MixRampGrouped",
            Command::DepopForMixBuffers { .. } => "DepopForMixBuffers",
            Command::Mix { .. } => "Mix",
            Command::Volume { .. } => "Volume",
            Command::BiquadFilter { .. } => "BiquadFilter",
            Command::MultiTapBiquadFilter { .. } => "MultiTapBiquadFilter",
            Command::CopyMixBuffer { .. } => "CopyMixBuffer",
            Command::BiquadFilterAndMix { .. } => "BiquadFilterAndMix",
            Command::MultiTapBiquadFilterAndMix { .. } => "MultiTapBiquadFilterAndMix",
            Command::Effect(index) => effects[*index].kind(),
            Command::PerformanceStart(_) | Command::PerformanceEnd(_) => "Performance",
            Command::Sink(SinkCommand::DownMix { .. }) => "DownMixSurroundToStereo",
            Command::Sink(SinkCommand::Upsample { .. }) => "Upsample",
            Command::Sink(SinkCommand::Device { .. }) => "DeviceSink",
            Command::Sink(SinkCommand::CircularBuffer { .. }) => "CircularBufferSink",
        }
    }
}

/// The filter state a biquad command reads and updates.
#[derive(Clone, Copy, Debug)]
pub(super) enum BiquadTarget {
    Voice { resource: usize, filter: usize },
    Effect { effect: usize, channel: usize },
}

/// The buffers, volumes and state of a splitter filter-and-mix command.
///
/// Every buffer a destination mixes into runs the filters over the same input
/// from the same state: the first command saves the destination's states, later
/// ones restore them before filtering. A reset command clears the states
/// instead and saves nothing, so later commands of that quantum restore what
/// was last saved.
#[derive(Clone, Copy, Debug)]
pub(super) struct FilterMix {
    pub input: u16,
    pub output: u16,
    /// The destination whose four filter states the command uses. One filter
    /// runs on state 0 and saves it in state 1; two filters run on states 0
    /// and 1 and save them in states 2 and 3.
    pub destination: u32,
    pub from: f32,
    pub to: f32,
    /// Voice commands ramp from `from` to `to` and record their last mixed
    /// sample; sub mix commands mix at `to`.
    pub last_sample: Option<LastSample>,
    /// The first command of its destination in this generation pass.
    pub first: bool,
}

/// The voice channel and last sample slot a ramped command writes.
#[derive(Clone, Copy, Debug)]
pub(super) struct LastSample {
    pub resource: usize,
    pub index: usize,
}

/// Four filter states per splitter destination.
pub(super) type DestinationStates = [BiquadState; 4];

/// Clears, saves or restores one filter state for a filter-and-mix command.
fn prepare_filter_state(
    states: &mut DestinationStates,
    state: usize,
    saved: usize,
    reset: bool,
    first: bool,
) {
    if reset {
        states[state] = BiquadState::default();
    } else if first {
        states[saved] = states[state];
    } else {
        states[state] = states[saved];
    }
}

/// Previous and current volumes of one grouped mix ramp.
pub(super) type GroupedVolumes = [[f32; MIX_BUFFER_MAX]; 2];

/// Mutable state touched by mix commands during one quantum.
pub(super) struct Target<'a> {
    pub buffers: &'a mut [f32],
    pub sample_count: usize,
    pub buffer_count: u64,
    pub depop: &'a mut [f32],
    pub progress: &'a mut [Progress],
    pub grouped: &'a [GroupedVolumes],
    pub effect_commands: &'a [EffectCommand],
    pub effects: &'a EffectStates,
    /// Filter states of splitter destinations.
    pub destination_filters: &'a mut [DestinationStates],
    /// Guest memory of the auxiliary buffer and capture buffer effects.
    pub memory: &'a dyn AudioMemory,
}

pub(super) fn depop_decay(sample_rate: u32) -> f32 {
    if sample_rate == 48000 {
        0.962189
    } else {
        0.943695
    }
}

/// Mix and voice channel buffers that sink and effect commands process.
pub(super) struct Buffers<'a> {
    pub samples: &'a mut [f32],
    pub sample_count: usize,
    pub buffer_count: u64,
}

impl Buffers<'_> {
    /// Start of a buffer; see [`buffer_start`].
    pub fn start(&self, index: u32) -> Option<usize> {
        buffer_start(index, self.buffer_count, self.sample_count)
    }
}

/// Start of buffer `index` of `buffer_count` buffers of `sample_count`
/// samples, or `None` past the mix and voice channel buffers.
///
/// Stale offsets of unused mixes can push a used mix past the buffers. Such a
/// command is skipped for that quantum, a deliberate departure: bounding the
/// index by the sample count of all buffers would let it read and write the
/// work memory after them. No memory is touched and the session keeps
/// rendering.
fn buffer_start(index: u32, buffer_count: u64, sample_count: usize) -> Option<usize> {
    (u64::from(index) < buffer_count).then(|| index as usize * sample_count)
}

impl Target<'_> {
    /// Start of a buffer; see [`buffer_start`].
    fn buffer(&self, index: u32) -> Option<usize> {
        buffer_start(index, self.buffer_count, self.sample_count)
    }

    /// As `buffer` for signed filter indices; negative indices are skipped too.
    fn signed_buffer(&self, index: i32) -> Option<usize> {
        u32::try_from(index)
            .ok()
            .and_then(|index| self.buffer(index))
    }

    fn filter_mix_buffers(&self, mix: &FilterMix) -> Option<(usize, usize)> {
        Some((
            self.buffer(mix.input.into())?,
            self.buffer(mix.output.into())?,
        ))
    }

    /// Runs `filters` over the destination's first states and mixes the result.
    fn filter_and_mix(
        &mut self,
        mix: &FilterMix,
        filters: &[BiquadFilter],
        input: usize,
        output: usize,
    ) {
        let states = &mut self.destination_filters[mix.destination as usize][..filters.len()];
        let count = self.sample_count;
        let buffers = &mut Buffers {
            samples: self.buffers,
            sample_count: count,
            buffer_count: self.buffer_count,
        };
        match mix.last_sample {
            Some(last) => {
                let ramp = (mix.to - mix.from) / count as f32;
                let sample = biquad::process_and_mix(
                    filters,
                    states,
                    buffers,
                    input,
                    output,
                    mix.from,
                    Some(ramp),
                );
                self.progress[last.resource].last_samples[last.index] = sample;
            }
            None => {
                biquad::process_and_mix(filters, states, buffers, input, output, mix.to, None);
            }
        }
    }

    fn mix_ramp(&mut self, input: usize, output: usize, from: f32, to: f32) -> f32 {
        let ramp = (to - from) / self.sample_count as f32;
        arithmetic::mix_ramp(self.buffers, input, output, self.sample_count, from, ramp)
    }
}

fn depop_mix(buffer: &mut [f32], value: f32, decay: f32) -> f32 {
    if value < 0.0 {
        let mut value = -value;
        for sample in buffer {
            value = round_half_even(decay * value);
            *sample -= value;
        }
        return -value;
    }
    let mut value = value;
    for sample in buffer {
        value = round_half_even(decay * value);
        *sample += value;
    }
    value
}

impl Command {
    /// Executes the mix commands. Data sources, performance and sink commands
    /// need state outside the mix buffers and run in the renderer state.
    pub(super) fn process(&self, target: &mut Target<'_>) -> Result<(), RenderFault> {
        let count = target.sample_count;
        match *self {
            Command::DataSource(_)
            | Command::PerformanceStart(_)
            | Command::PerformanceEnd(_)
            | Command::Sink(_) => unreachable!("run by the renderer state"),
            Command::ClearMixBuffer => target.buffers.fill(0.0),
            Command::DepopPrepare {
                resource,
                offset,
                count,
            } => {
                let last = &mut target.progress[resource].last_samples;
                for i in 0..count as usize {
                    let sample = *last.get(i).ok_or(RenderFault::IndexRange("last sample"))?;
                    if sample != 0.0 {
                        let index = offset.wrapping_add(i as u32) as u16;
                        let depop = target
                            .depop
                            .get_mut(usize::from(index))
                            .ok_or(RenderFault::IndexRange("depop"))?;
                        *depop += sample;
                        last[i] = 0.0;
                    }
                }
            }
            Command::VolumeRamp { buffer, from, to } => {
                let Some(buffer) = target.buffer(buffer.into()) else {
                    return Ok(());
                };
                let ramp = (to - from) / count as f32;
                let mut volume = from;
                for sample in &mut target.buffers[buffer..buffer + count] {
                    *sample = round_half_even(*sample * volume);
                    volume += ramp;
                }
            }
            Command::MixRamp {
                resource,
                input,
                output,
                last,
                from,
                to,
            } => {
                let (Some(input), Some(output)) =
                    (target.buffer(input.into()), target.buffer(output.into()))
                else {
                    return Ok(());
                };
                let sample = target.mix_ramp(input, output, from, to);
                target.progress[resource].last_samples[last] = sample;
            }
            Command::MixRampGrouped {
                resource,
                input,
                output,
                count,
                volumes,
            } => {
                let [from, to] = target.grouped[volumes];
                let Some(input) = target.buffer(input.into()) else {
                    return Ok(());
                };
                let mut outputs = [0; MIX_BUFFER_MAX];
                for (i, start) in outputs.iter_mut().enumerate().take(count) {
                    let index = output.wrapping_add(i as u32) as u16;
                    let Some(buffer) = target.buffer(index.into()) else {
                        return Ok(());
                    };
                    *start = buffer;
                }
                for i in 0..count {
                    let sample = if from[i] != 0.0 || to[i] != 0.0 {
                        target.mix_ramp(input, outputs[i], from[i], to[i])
                    } else {
                        0.0
                    };
                    target.progress[resource].last_samples[i] = sample;
                }
            }
            Command::DepopForMixBuffers {
                offset,
                count,
                decay,
            } => {
                let end = i64::from(offset.wrapping_add(count)).min(target.buffer_count as i64);
                let mut index = i64::from(offset as i32);
                while index < end {
                    let value = *usize::try_from(index)
                        .ok()
                        .and_then(|index| target.depop.get(index))
                        .ok_or(RenderFault::IndexRange("depop"))?;
                    // The end is clamped to the buffer count, so the buffer exists.
                    if let (true, Some(buffer)) = (value != 0.0, target.buffer(index as u32)) {
                        target.depop[index as usize] = depop_mix(
                            &mut target.buffers[buffer..buffer + target.sample_count],
                            value,
                            decay,
                        );
                    }
                    index += 1;
                }
            }
            Command::Mix {
                input,
                output,
                volume,
            } => {
                let (Some(input), Some(output)) =
                    (target.buffer(input.into()), target.buffer(output.into()))
                else {
                    return Ok(());
                };
                arithmetic::mix(target.buffers, input, output, count, volume);
            }
            Command::Volume { buffer, volume } => {
                let Some(buffer) = target.buffer(buffer.into()) else {
                    return Ok(());
                };
                arithmetic::volume(&mut target.buffers[buffer..buffer + count], volume);
            }
            Command::BiquadFilter {
                input,
                output,
                filter,
                state,
                reset,
            } => {
                let (Some(input), Some(output)) =
                    (target.signed_buffer(input), target.signed_buffer(output))
                else {
                    return Ok(());
                };
                let mut run = |state: &mut BiquadState| {
                    if reset {
                        *state = BiquadState::default();
                    }
                    filter.process(state, target.buffers, input, output, count);
                };
                match state {
                    BiquadTarget::Voice { resource, filter } => {
                        run(&mut target.progress[resource].biquad[filter]);
                    }
                    BiquadTarget::Effect { effect, channel } => {
                        target.effects.with_biquad_state(effect, channel, run);
                    }
                }
            }
            Command::MultiTapBiquadFilter {
                buffer,
                filters,
                resource,
                reset,
            } => {
                let Some(buffer) = target.signed_buffer(buffer) else {
                    return Ok(());
                };
                let states = &mut target.progress[resource].biquad;
                for (state, reset) in states.iter_mut().zip(reset) {
                    if reset {
                        *state = BiquadState::default();
                    }
                }
                biquad::process_cascade(&filters, states, target.buffers, buffer, buffer, count);
            }
            Command::BiquadFilterAndMix { mix, filter, reset } => {
                let Some((input, output)) = target.filter_mix_buffers(&mix) else {
                    return Ok(());
                };
                let states = target
                    .destination_filters
                    .get_mut(mix.destination as usize)
                    .ok_or(RenderFault::IndexRange("splitter filter state"))?;
                prepare_filter_state(states, 0, 1, reset, mix.first);
                target.filter_and_mix(&mix, &[filter], input, output);
            }
            Command::MultiTapBiquadFilterAndMix {
                mix,
                filters,
                reset,
            } => {
                let Some((input, output)) = target.filter_mix_buffers(&mix) else {
                    return Ok(());
                };
                let states = target
                    .destination_filters
                    .get_mut(mix.destination as usize)
                    .ok_or(RenderFault::IndexRange("splitter filter state"))?;
                prepare_filter_state(states, 0, 2, reset[0], mix.first);
                prepare_filter_state(states, 1, 3, reset[1], mix.first);
                target.filter_and_mix(&mix, &filters, input, output);
            }
            Command::CopyMixBuffer { input, output } => {
                let (Some(input), Some(output)) =
                    (target.buffer(input.into()), target.buffer(output.into()))
                else {
                    return Ok(());
                };
                target.buffers.copy_within(input..input + count, output);
            }
            Command::Effect(index) => {
                return target.effects.process(
                    &target.effect_commands[index],
                    &mut Buffers {
                        samples: target.buffers,
                        sample_count: count,
                        buffer_count: target.buffer_count,
                    },
                    target.memory,
                );
            }
        }
        Ok(())
    }
}
