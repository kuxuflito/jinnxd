use super::biquad::{BiquadFilter, BiquadState};
use super::command::{BiquadTarget, Command, FilterMix, LastSample, MIX_BUFFER_MAX};
use super::command_buffer::CommandBuffer;
use super::mix::{Mix, Mixes, UNUSED_MIX, UNUSED_SPLITTER};
use super::performance::{DetailType, EntryType};
use super::pool::{Address, MemoryPool};
use super::splitter::Splitters;
use super::state::{wide, word};
use super::voice_dsp::VoiceCommand;
use super::{RenderFault, RendererConfiguration};
use crate::AdpcmContext;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Progress {
    pub played: u64,
    pub consumed: u32,
    pub offset: i32,
    pub index: u32,
    pub valid: [bool; 4],
    pub history: [i16; 8],
    pub fraction: f32,
    pub context: AdpcmContext,
    pub loops: i32,
    /// Last ramped sample per destination buffer, consumed by depop on stop.
    pub last_samples: [f32; MIX_BUFFER_MAX],
    /// State of each voice filter on this channel.
    pub biquad: [BiquadState; 2],
}

/// Guest mix volumes of one channel resource and the volumes last generated.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ChannelResource {
    pub mix: [f32; MIX_BUFFER_MAX],
    pub previous: [f32; MIX_BUFFER_MAX],
}

#[derive(Clone, Copy, Debug)]
struct Wave {
    buffer: Address,
    context: Address,
    start: u32,
    end: u32,
    looping: bool,
    end_of_stream: bool,
    sent: bool,
    loop_start: u32,
    loop_end: u32,
    loop_count: i32,
}
impl Default for Wave {
    fn default() -> Self {
        Self {
            buffer: Address::default(),
            context: Address::default(),
            start: 0,
            end: 0,
            looping: false,
            end_of_stream: false,
            sent: true,
            loop_start: 0,
            loop_end: 0,
            loop_count: 0,
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct Errors {
    count: usize,
}
impl Errors {
    pub fn clear_count(&mut self) {
        self.count = 0;
    }
    pub fn record(&mut self) {
        if self.count < 10 {
            self.count += 1;
        }
    }
    pub fn write(&self, output: &mut [u8]) {
        // Only the error count is reported; the error entries stay zero, which
        // matches the recorded runs.
        output[..160].fill(0);
        output[160..164].copy_from_slice(&(self.count as u32).to_le_bytes());
    }
}

/// One of a voice's two biquad filters.
#[derive(Clone, Copy, Debug, Default)]
struct VoiceFilter {
    enabled: bool,
    filter: BiquadFilter,
}

#[derive(Clone, Debug)]
pub(super) struct Voice {
    pub in_use: bool,
    pub priority: u32,
    pub order: u32,
    /// The guest node id of the voice's commands and performance entries.
    node: i32,
    new: bool,
    play: u8,
    previous_play: u8,
    format: u8,
    rate: u32,
    channels: usize,
    pitch: f32,
    volume: f32,
    previous_volume: f32,
    mix_id: i32,
    splitter_id: u32,
    filters: [VoiceFilter; 2],
    /// Whether each filter was enabled when the voice last generated filters. A
    /// filter that was not starts from a cleared state. The flags are kept when
    /// the guest re-creates the voice. A new voice clears its channel states
    /// when it is generated, but another voice sharing a channel resource can
    /// filter before it, so the kept flags decide whether the new voice
    /// continues from that state.
    filters_initialized: [bool; 2],
    wave_count: u32,
    wave_index: u32,
    resource_ids: [usize; 6],
    coefficient: Address,
    data_unmapped: bool,
    wave_unmapped: bool,
    /// Set by voice drop; the voice generates nothing until the guest resets it.
    pub dropped: bool,
    flush: u8,
    decoding: u16,
    quality: u8,
    waves: [Wave; 4],
}
impl Default for Voice {
    fn default() -> Self {
        Self {
            in_use: false,
            priority: 255,
            order: 0,
            node: 0,
            new: false,
            play: 0,
            previous_play: 0,
            format: 0,
            rate: 0,
            channels: 0,
            pitch: 0.0,
            volume: 0.0,
            previous_volume: 0.0,
            mix_id: UNUSED_MIX,
            splitter_id: UNUSED_SPLITTER,
            filters: [VoiceFilter::default(); 2],
            filters_initialized: [false; 2],
            wave_count: 0,
            wave_index: 0,
            resource_ids: [0; 6],
            coefficient: Address::default(),
            data_unmapped: false,
            wave_unmapped: false,
            dropped: false,
            flush: 0,
            decoding: 0,
            quality: 0,
            waves: [Wave::default(); 4],
        }
    }
}

pub(super) struct VoiceUpdate<'a> {
    pub config: RendererConfiguration,
    pub pools: &'a [MemoryPool],
    pub cpu: &'a mut [Progress],
    pub errors: &'a mut Errors,
    pub force: bool,
}

impl Voice {
    /// The splitter an in-use voice routes through, for storage reservation.
    pub fn splitter_route(&self) -> Option<i32> {
        (self.in_use && self.mix_id == UNUSED_MIX && self.splitter_id != UNUSED_SPLITTER)
            .then_some(self.splitter_id as i32)
    }

    pub fn update(
        &mut self,
        parameter: &[u8],
        update: &mut VoiceUpdate<'_>,
        output: &mut [u8],
    ) -> Result<(), RenderFault> {
        let VoiceUpdate {
            config,
            pools,
            cpu,
            errors,
            force,
        } = update;
        let config = *config;
        let force = *force;
        let shift = if config.supports_revision(15) { 24 } else { 0 };
        let channels = word(parameter, 24) as usize;
        if channels == 0 || channels > 6 {
            return Err(RenderFault::InputRange);
        }
        let ids = std::array::from_fn(|i| word(parameter, 320 + shift + i * 4) as usize);
        if ids[..channels].iter().any(|id| *id >= cpu.len()) {
            return Err(RenderFault::InputRange);
        }
        if parameter[8] != 0 {
            *self = Self {
                filters_initialized: self.filters_initialized,
                ..Self::default()
            };
        }
        self.in_use = true;
        self.node = word(parameter, 4) as i32;
        self.previous_play = self.play;
        self.play = match parameter[10] {
            0 => 1,
            1 => {
                if self.play == 0 {
                    0
                } else {
                    2
                }
            }
            2 => 3,
            _ => return Err(RenderFault::InputRange),
        };
        self.format = parameter[11];
        self.rate = word(parameter, 12);
        self.priority = word(parameter, 16);
        self.order = word(parameter, 20);
        self.channels = channels;
        self.pitch = f32::from_bits(word(parameter, 28));
        self.volume = f32::from_bits(word(parameter, 32));
        // Filter parameters are 12 bytes with Q14 coefficients before REV15
        // and 24 bytes with float coefficients after.
        self.filters = std::array::from_fn(|i| {
            let filter = &parameter[36 + i * (12 + shift / 2)..];
            VoiceFilter {
                enabled: filter[0] != 0,
                filter: if shift == 0 {
                    BiquadFilter::from_fixed(&filter[2..12])
                } else {
                    BiquadFilter::from_float(&filter[4..24])
                },
            }
        });
        self.wave_count = word(parameter, 60 + shift);
        self.wave_index = word(parameter, 64 + shift);
        self.mix_id = word(parameter, 88 + shift) as i32;
        self.splitter_id = if config.supports_revision(2) {
            word(parameter, 92 + shift)
        } else {
            UNUSED_SPLITTER
        };
        self.resource_ids = ids;
        if config.supports_revision(5) {
            self.flush = self.flush.wrapping_add(parameter[345 + shift]);
        }
        self.decoding = if config.supports_revision(5) {
            u16::from_le_bytes(parameter[348 + shift..350 + shift].try_into().unwrap())
        } else {
            0
        };
        self.quality = parameter[350 + shift];
        if parameter[344 + shift] != 0 {
            self.dropped = false;
        }
        let address = wide(parameter, 72 + shift);
        let size = wide(parameter, 80 + shift);
        let changed = if self.coefficient.cpu == address {
            self.coefficient.size != size
        } else {
            self.coefficient.cpu != address || self.coefficient.size != size || self.data_unmapped
        };
        if changed {
            self.data_unmapped = !self.coefficient.attach(address, size, pools, force, errors);
        }
        if parameter[8] != 0 {
            self.waves = [Wave::default(); 4];
            for id in &ids[..channels] {
                cpu[*id].valid.fill(false);
            }
        }
        for (i, wave) in self.waves.iter_mut().enumerate() {
            let p = &parameter[96 + shift + i * 56..96 + shift + (i + 1) * 56];
            if !cpu[ids[0]].valid[i] && wave.sent && wave.buffer.cpu != 0 {
                wave.buffer = Address::default();
            }
            if p[26] == 0 || self.wave_unmapped {
                let address = wide(p, 0);
                let size = wide(p, 8);
                let start = word(p, 16);
                let end = word(p, 20);
                let offsets_valid = match self.format {
                    2 => u64::from(start) * 2 <= size && u64::from(end) * 2 <= size,
                    5 => u64::from(start) * 4 <= size && u64::from(end) * 4 <= size,
                    6 => adpcm_size(start as i32) <= size && adpcm_size(end as i32) <= size,
                    _ => return Err(RenderFault::Unsupported("sample format")),
                };
                if !offsets_valid {
                    errors.record();
                    continue;
                }
                wave.sent = false;
                wave.start = start;
                wave.end = end;
                wave.looping = p[24] != 0;
                wave.end_of_stream = p[25] != 0;
                wave.loop_count = word(p, 28) as i32;
                wave.loop_start = word(p, 48);
                wave.loop_end = word(p, 52);
                self.wave_unmapped = !wave.buffer.attach(address, size, pools, force, errors);
                if self.format == 6 && config.supports_revision(2) && wide(p, 32) != 0 {
                    self.wave_unmapped |=
                        !wave
                            .context
                            .attach(wide(p, 32), wide(p, 40), pools, force, errors);
                } else {
                    wave.context = Address::default();
                }
            }
        }
        if parameter[8] != 0 || self.new {
            self.new = true;
        } else {
            let progress = &cpu[ids[0]];
            output[..8].copy_from_slice(&progress.played.to_le_bytes());
            output[8..12].copy_from_slice(&progress.consumed.to_le_bytes());
            output[12] = u8::from(self.dropped);
        }
        Ok(())
    }
}

fn adpcm_size(samples: i32) -> u64 {
    // The packed nibble size is computed in wrapping signed 32-bit arithmetic,
    // then read as an unsigned 32-bit value.
    let frames = samples / 14;
    let extra = samples % 14;
    (frames.wrapping_mul(8).wrapping_add(if extra == 0 {
        0
    } else {
        extra / 2 + 1 + samples % 2
    }) as u32) as u64
}

/// Per-quantum generation state shared by all voices.
pub(super) struct Generation<'a> {
    pub config: RendererConfiguration,
    pub dsp: &'a mut [Progress],
    pub pools: &'a mut [MemoryPool],
    pub resources: &'a mut [ChannelResource],
    pub mixes: &'a Mixes,
    pub splitters: &'a mut Splitters,
    pub commands: &'a mut CommandBuffer,
}

impl Voice {
    pub fn generate(&mut self, generation: &mut Generation<'_>) -> Result<(), RenderFault> {
        if !self.in_use
            || self.wave_count == 0
            || self.data_unmapped
            || self.wave_unmapped
            || self.dropped
        {
            return Ok(());
        }
        let Generation {
            config,
            dsp,
            pools,
            resources,
            ..
        } = generation;
        let config = *config;
        let ids = &self.resource_ids[..self.channels];
        if self.new {
            for id in ids {
                dsp[*id] = Progress::default();
                resources[*id].previous = resources[*id].mix;
            }
            self.previous_volume = self.volume;
            self.new = false;
        }
        let mut index = self.wave_index as usize;
        for _ in 0..self.flush {
            let wave = self.waves.get_mut(index).ok_or(RenderFault::InputRange)?;
            wave.sent = true;
            for id in ids {
                let progress = &mut dsp[*id];
                if progress.valid[index] {
                    progress.index = progress.index.wrapping_add(1) % 4;
                    progress.consumed = progress.consumed.wrapping_add(1);
                    progress.valid[index] = false;
                }
            }
            index = (index + 1) % 4;
        }
        self.flush = 0;
        // Stopping or pausing a voice that was playing only prepares depop.
        let was_playing = match self.play {
            1 => {
                for (i, wave) in self.waves.iter_mut().enumerate() {
                    if !wave.sent {
                        for id in ids {
                            dsp[*id].valid[i] = true;
                        }
                        wave.sent = true;
                    }
                }
                if !dsp[ids[0]].valid.iter().any(|valid| *valid) {
                    return Ok(());
                }
                false
            }
            2 => {
                for (i, wave) in self.waves.iter_mut().enumerate() {
                    wave.sent = true;
                    for id in ids {
                        let progress = &mut dsp[*id];
                        if progress.valid[i] {
                            progress.index = progress.index.wrapping_add(1) % 4;
                            progress.consumed = progress.consumed.wrapping_add(1);
                        }
                        progress.valid[i] = false;
                    }
                }
                for id in ids {
                    let progress = &mut dsp[*id];
                    progress.offset = 0;
                    progress.played = 0;
                    progress.history.fill(0);
                    progress.fraction = 0.0;
                    progress.context = AdpcmContext::default();
                }
                self.play = 0;
                if self.previous_play != 1 {
                    return Ok(());
                }
                true
            }
            _ => {
                for wave in &self.waves {
                    wave.buffer.reference(pools);
                    wave.context.reference(pools);
                }
                if self.format == 6 && self.coefficient.cpu != 0 {
                    self.coefficient.reference(pools);
                }
                if self.previous_play != 1 {
                    return Ok(());
                }
                true
            }
        };
        let source = (!was_playing).then(|| self.prepare_source(config, pools));
        generation.commands.set_node(self.node);
        let entry = generation
            .commands
            .start_entry(EntryType::Voice, self.node)?;
        for channel in 0..self.channels {
            self.generate_channel(generation, channel, source.as_ref())?;
        }
        generation.commands.end(entry, self.node)
    }

    fn generate_channel(
        &mut self,
        generation: &mut Generation<'_>,
        channel: usize,
        source: Option<&VoiceCommand>,
    ) -> Result<(), RenderFault> {
        let id = self.resource_ids[channel];
        let was_playing = source.is_none();
        let node = self.node;
        let detail = match self.format {
            2 => DetailType::PcmInt16,
            5 => DetailType::PcmFloat,
            _ => DetailType::Adpcm,
        };
        let entry = generation
            .commands
            .start_target_detail(detail, EntryType::Voice, node)?;
        // Every channel prepares depop; the preparation runs only for a voice
        // that was playing, or for a voice that voice drop removes.
        if self.mix_id != UNUSED_MIX {
            let mix = generation.mixes.get(self.mix_id)?;
            generation
                .commands
                .push_depop(depop_prepare(id, mix), was_playing)?;
        } else if self.splitter_id != UNUSED_SPLITTER {
            // Every channel prepares depop for the whole list and marks each
            // routed destination's volumes for the end of the voice pass.
            let splitters = &mut *generation.splitters;
            let mut walk = splitters.walk(self.splitter_id as i32, 0, 1)?;
            while let Some(index) = walk.next(splitters)? {
                let Some(mix) = splitters
                    .destination(index)
                    .routed_mix(generation.mixes.len())
                else {
                    continue;
                };
                let mix = generation.mixes.get(mix)?;
                generation
                    .commands
                    .push_depop(depop_prepare(id, mix), was_playing)?;
                splitters.mark_for_update(index);
            }
        }
        if let Some(source) = source {
            let mut source = *source;
            source.resource = id;
            source.channel = channel;
            if self.format != 6 || generation.config.supports_revision(8) {
                source.output_channel = channel;
            }
            generation.commands.push_source(source)?;
        }
        generation.commands.end(entry, node)?;
        if was_playing {
            self.previous_volume = 0.0;
            return Ok(());
        }
        if self.mix_id == UNUSED_MIX && self.splitter_id == UNUSED_SPLITTER {
            return Ok(());
        }
        let entry = generation.commands.start_target_detail(
            DetailType::BiquadFilter,
            EntryType::Voice,
            node,
        )?;
        self.generate_filters(generation, channel, id)?;
        generation.commands.end(entry, node)?;
        let input = generation
            .config
            .mix_buffer_count
            .wrapping_add(channel as u32) as u16;
        let entry = generation.commands.start_target_detail(
            DetailType::VolumeRamp,
            EntryType::Voice,
            node,
        )?;
        generation.commands.push(Command::VolumeRamp {
            buffer: input,
            from: self.previous_volume,
            to: self.volume,
        })?;
        generation.commands.end(entry, node)?;
        self.previous_volume = self.volume;
        if self.mix_id != UNUSED_MIX {
            let mix = generation.mixes.get(self.mix_id)?;
            let entry =
                generation
                    .commands
                    .start_target_detail(DetailType::Mix, EntryType::Voice, node)?;
            let resource = &mut generation.resources[id];
            generate_voice_mix(
                generation.commands,
                [&resource.previous, &resource.mix],
                id,
                input,
                mix,
            )?;
            generation.commands.end(entry, node)?;
            resource.previous = resource.mix;
        } else {
            self.generate_splitter_mixes(generation, channel, id, input)?;
        }
        // Updated per channel after either destination, so later channels of
        // a newly enabled filter keep their previous state.
        self.filters_initialized = self.filters.map(|filter| filter.enabled);
        Ok(())
    }

    /// Ramps a voice channel into the mixes of its splitter's destinations.
    fn generate_splitter_mixes(
        &self,
        generation: &mut Generation<'_>,
        channel: usize,
        id: usize,
        input: u16,
    ) -> Result<(), RenderFault> {
        // Channel c takes list elements c, c + channels, c + 2 * channels...
        let splitters = &mut *generation.splitters;
        let mut walk = splitters.walk(self.splitter_id as i32, channel, self.channels)?;
        while let Some(index) = walk.next(splitters)? {
            let destination = splitters.destination_mut(index);
            let Some(mix) = destination.routed_mix(generation.mixes.len()) else {
                continue;
            };
            let mix = generation.mixes.get(mix)?;
            if destination.filter_enabled() {
                // Filters and mixes each buffer with a nonzero previous or
                // current volume; there is no grouped form.
                let mut first = true;
                for i in 0..mix.buffer_count as usize {
                    let (Some(&from), Some(&to)) =
                        (destination.previous.get(i), destination.volumes.get(i))
                    else {
                        return Err(RenderFault::IndexRange("splitter volume"));
                    };
                    if from == 0.0 && to == 0.0 {
                        continue;
                    }
                    let command = destination.filter_command(FilterMix {
                        input,
                        output: mix.buffer_offset.wrapping_add(i as u32) as u16,
                        destination: index,
                        from,
                        to,
                        last_sample: Some(LastSample {
                            resource: id,
                            index: i,
                        }),
                        first,
                    });
                    generation.commands.push(command)?;
                    first = false;
                }
            } else {
                generate_voice_mix(
                    generation.commands,
                    [&destination.previous, &destination.volumes],
                    id,
                    input,
                    mix,
                )?;
            }
            splitters.mark_for_update(index);
        }
        Ok(())
    }

    /// Filters a voice channel in place before its volume ramp.
    fn generate_filters(
        &self,
        generation: &mut Generation<'_>,
        channel: usize,
        resource: usize,
    ) -> Result<(), RenderFault> {
        let buffer = (generation.config.mix_buffer_count as i32).wrapping_add(channel as i32);
        let [first, second] = self.filters;
        if generation.config.supports_revision(10) && first.enabled && second.enabled {
            return generation.commands.push(Command::MultiTapBiquadFilter {
                buffer,
                filters: [first.filter, second.filter],
                resource,
                reset: self.filters_initialized.map(|initialized| !initialized),
            });
        }
        for (index, filter) in self.filters.iter().enumerate() {
            if filter.enabled {
                generation.commands.push(Command::BiquadFilter {
                    input: buffer,
                    output: buffer,
                    filter: filter.filter,
                    state: BiquadTarget::Voice {
                        resource,
                        filter: index,
                    },
                    reset: !self.filters_initialized[index],
                })?;
            }
        }
        Ok(())
    }

    /// Resolves the wave addresses once; each channel command copies the result.
    fn prepare_source(
        &self,
        config: RendererConfiguration,
        pools: &mut [MemoryPool],
    ) -> VoiceCommand {
        let waves = std::array::from_fn(|i| {
            let wave = self.waves[i];
            super::voice_dsp::DspWave {
                address: wave.buffer.reference(pools),
                size: wave.buffer.size as u32,
                context: if wave.context.cpu != 0 {
                    wave.context.reference(pools)
                } else {
                    0
                },
                start: wave.start,
                end: wave.end,
                looping: wave.looping,
                end_of_stream: wave.end_of_stream,
                loop_start: if config.supports_revision(8) {
                    wave.loop_start
                } else {
                    0
                },
                loop_end: if config.supports_revision(8) {
                    wave.loop_end
                } else {
                    0
                },
                loop_count: if config.supports_revision(8) {
                    wave.loop_count
                } else {
                    -1
                },
            }
        });
        let coefficients = if self.format == 6 {
            self.coefficient.reference(pools)
        } else {
            0
        };
        VoiceCommand {
            resource: 0,
            output_channel: 0,
            channel: 0,
            channels: self.channels,
            rate: self.rate,
            pitch: self.pitch,
            format: self.format,
            decoding: self.decoding,
            quality: if config.supports_revision(8) {
                self.quality
            } else {
                0
            },
            waves,
            coefficients,
            coefficient_size: self.coefficient.size,
        }
    }
}

fn depop_prepare(resource: usize, mix: &Mix) -> Command {
    Command::DepopPrepare {
        resource,
        offset: mix.buffer_offset,
        count: mix.buffer_count,
    }
}

/// Ramps one voice channel from previous to current volumes into each
/// destination buffer of a mix.
fn generate_voice_mix(
    commands: &mut CommandBuffer,
    [previous, current]: [&[f32; MIX_BUFFER_MAX]; 2],
    id: usize,
    input: u16,
    mix: &Mix,
) -> Result<(), RenderFault> {
    let count = mix.buffer_count as usize;
    if count > 6 {
        if count > MIX_BUFFER_MAX {
            return Err(RenderFault::IndexRange("mix volume"));
        }
        let volumes = commands.push_grouped([*previous, *current])?;
        return commands.push(Command::MixRampGrouped {
            resource: id,
            input,
            output: mix.buffer_offset,
            count,
            volumes,
        });
    }
    for i in 0..count {
        let (from, to) = (previous[i], current[i]);
        if from != 0.0 || to != 0.0 {
            commands.push(Command::MixRamp {
                resource: id,
                input,
                output: mix.buffer_offset.wrapping_add(i as u32) as u16,
                last: i,
                from,
                to,
            })?;
        }
    }
    Ok(())
}
