use super::biquad::BiquadState;
use super::command::{CHANNEL_MAX, MIX_BUFFER_MAX};
use super::command_buffer::{CommandBuffer, CommandStorage};
use super::effect::{self, EffectUpdate, Effects};
use super::estimate::ProcessingTimeEstimator;
use super::mix::{Mixes, PARAMETER_SIZE};
use super::performance::PerformanceManager;
use super::pool::MemoryPool;
use super::processor::RendererDsp;
use super::sink::{self, DeviceBuffer, DeviceChannels, SinkOutput, Sinks};
use super::splitter::Splitters;
use super::storage::allocate;
use super::upsample::UpsamplerState;
use super::voice::{ChannelResource, Errors, Generation, Progress, Voice};
use super::{
    INVALID_MIX_SORTING, INVALID_UPDATE_INFO, OPERATION_FAILED, RendererConfiguration,
    RendererPlatform, WORK_BUFFER_TOO_SMALL,
};

#[derive(Debug)]
pub enum RenderFault {
    Result(u32),
    InputRange,
    OutputRange,
    Allocation(std::collections::TryReserveError),
    Memory(jinnxd_memory::GuestMemoryError),
    BufferAccess(Box<dyn std::error::Error + Send + Sync>),
    /// A guest id or derived buffer index outside the renderer's storage.
    IndexRange(&'static str),
    /// A guest value the renderer rejects, such as an unknown effect type.
    Unsupported(&'static str),
    /// A division by a zero guest buffer count.
    DivideByZero(&'static str),
    /// A splitter destination list links back into itself, so generating the
    /// quantum would never finish.
    DestinationCycle,
    /// A loop makes no progress and would never return; the quantum faults
    /// instead of hanging the audio thread.
    NoProgress(&'static str),
    /// A performance end command without an entry ran.
    MissingPerformanceEntry,
    /// An effect command ran for an effect whose state was never built.
    MissingEffectState(&'static str),
    /// An effect state the host does not allocate, a deliberate departure from
    /// allocating whatever the parameter asks: a guest parameter cannot make
    /// the host allocate without bound.
    EffectMemory(EffectMemoryLimit),
}
/// Which host bound an effect state exceeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectMemoryLimit {
    /// A line sample rate, delay line or limiter delay above its cap.
    Cap,
    /// All effect states of one session above the session budget.
    Budget,
}
impl RenderFault {
    pub fn result_code(&self) -> Option<u32> {
        match self {
            Self::Result(code) => Some(*code),
            _ => None,
        }
    }
}
impl std::fmt::Display for RenderFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Result(code) => write!(f, "renderer returned {code}"),
            Self::InputRange => f.write_str("renderer input range is invalid"),
            Self::OutputRange => f.write_str("renderer output span is truncated"),
            Self::Allocation(error) => error.fmt(f),
            Self::Memory(error) => error.fmt(f),
            Self::BufferAccess(error) => error.fmt(f),
            Self::IndexRange(kind) => write!(f, "renderer {kind} index is out of range"),
            Self::Unsupported(kind) => write!(f, "renderer {kind} is not supported"),
            Self::DivideByZero(kind) => write!(f, "renderer {kind} count is zero"),
            Self::DestinationCycle => f.write_str("renderer splitter destinations form a cycle"),
            Self::NoProgress(kind) => write!(f, "renderer {kind} makes no progress"),
            Self::MissingPerformanceEntry => {
                f.write_str("renderer performance end command has no entry")
            }
            Self::MissingEffectState(state) => write!(f, "renderer {state} was never built"),
            Self::EffectMemory(EffectMemoryLimit::Cap) => {
                f.write_str("renderer effect state exceeds the host memory cap")
            }
            Self::EffectMemory(EffectMemoryLimit::Budget) => {
                f.write_str("renderer effect states exceed the session memory budget")
            }
        }
    }
}
impl std::error::Error for RenderFault {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::BufferAccess(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

/// A renderer whose quanta run to completion on the caller's thread: the
/// server state and the DSP state of one session together.
#[derive(Debug)]
pub struct RendererState {
    server: RendererServer,
    dsp: RendererDsp,
}

/// Guest graph state that Update, Start, Stop and command generation own: the
/// state kept behind the session lock. Scratch allocation happens once at
/// configuration, outside DSP work.
#[derive(Debug)]
pub struct RendererServer {
    configuration: RendererConfiguration,
    pools: Vec<MemoryPool>,
    resources: Vec<ChannelResource>,
    voices: Vec<Voice>,
    mixes: Mixes,
    effects: Effects,
    splitters: Splitters,
    /// Command capacity of a graph without splitter routing.
    base_commands: usize,
    /// Command, grouped volume and effect record capacity the updates
    /// reserved.
    reserved: [usize; 3],
    /// Storage an update grew to `reserved` for the next quantum's command
    /// list; generation takes it when the current storage is smaller.
    spare_commands: CommandStorage,
    sinks: Sinks,
    device_channels: DeviceChannels,
    cpu_progress: Vec<Progress>,
    voice_order: Vec<usize>,
    performance: Option<PerformanceManager>,
    errors: Errors,
    behaviour_flags: u64,
    active: bool,
    elapsed_frames: u64,
    rendering_time_limit: u32,
    voice_drop_parameter: f32,
    /// Voices dropped by the last quantum, reported with its performance frame.
    voice_drop_count: u32,
    /// The host tick at which the last quantum was generated.
    rendering_ticks: u64,
    /// Set when a generation found the processor still holding the last
    /// command list; the next performance frame reports it.
    dsp_running_behind: bool,
}

impl RendererState {
    /// Opens a renderer for a server on `platform`, which decides the
    /// revisions it opens.
    pub fn new(
        configuration: RendererConfiguration,
        platform: RendererPlatform,
        work_size: u64,
    ) -> Result<Self, RenderFault> {
        // The manager allocates its signed-cast backing before Initialize checks the revision.
        let backing_size = work_size as i32;
        if backing_size < 0 {
            return Err(RenderFault::InputRange);
        }
        if !configuration.valid_revision_for(platform) {
            return Err(RenderFault::Result(OPERATION_FAILED));
        }
        if configuration.work_buffer_size() > work_size {
            return Err(RenderFault::Result(WORK_BUFFER_TOO_SMALL));
        }
        let pool_count = configuration
            .effect_count
            .wrapping_add(configuration.voice_count.wrapping_mul(4));
        let mix_count = configuration
            .sample_count
            .wrapping_mul(configuration.mix_buffer_count.wrapping_add(6));
        validate_backing(configuration, backing_size as u32)?;
        let voice_count = configuration.voice_count as usize;
        let mixes = configuration.sub_mix_count.wrapping_add(1) as usize;
        // Worst case per quantum: the clear; per voice two performance
        // commands and per voice channel a depop preparation, a data source, two
        // filters, a volume ramp and six mix ramps; per mix a depop, up to 576
        // mix commands and two performance commands, with one more mix for a
        // final mix that a guest before REV7 gives a sub mix id, which is
        // generated as a sub mix too; the final mix's depop and one volume
        // command per buffer; per sink three commands and two performance
        // commands; the frame's 100 details, each with two performance
        // commands. Storage grows during generation only for a final buffer
        // count above the mix buffer count, which needs wrapped validation
        // sums. Splitter routing and effects depend on the current lists and
        // effect orders and are reserved by each update.
        let command_count = voice_count
            .saturating_mul(2 + 6 * 11)
            .saturating_add(mixes.saturating_add(1).saturating_mul(1 + 576 + 2))
            .saturating_add(1)
            .saturating_add(configuration.mix_buffer_count as usize)
            .saturating_add((configuration.sink_count as usize).saturating_mul(3 + 2))
            .saturating_add(1 + 100 * 2);
        let splitters = Splitters::new(configuration)?;
        let depop_count = (u64::from(configuration.mix_buffer_count) + 63) & !63;
        let pools = allocate(pool_count as usize, MemoryPool::default())?;
        let resources = allocate(voice_count, ChannelResource::default())?;
        let mix_buffers = allocate(mix_count as usize, 0.0)?;
        let depop = allocate(depop_count as usize, 0.0)?;
        let voices = allocate(voice_count, Voice::default())?;
        let mixes = Mixes::new(configuration, splitters.used())?;
        let effects = Effects::new(configuration)?;
        let effect_states = effects.slots().share()?;
        let sinks = Sinks::new(configuration)?;
        let sink_output = SinkOutput::new(configuration)?;
        let cpu_progress = allocate(voice_count, Progress::default())?;
        let progress = allocate(voice_count, Progress::default())?;
        let voice_order = allocate(voice_count, 0)?;
        let (performance, frame) = PerformanceManager::new(configuration)?.unzip();
        let grouped = voice_count.saturating_mul(6);
        let commands = CommandBuffer::new(
            ProcessingTimeEstimator::for_configuration(&configuration),
            frame,
            command_count,
            voice_count.saturating_mul(6),
            grouped,
        )?;
        let scratch = super::voice_dsp::Scratch::new()?;
        let destination_filters = allocate(
            splitters.filter_destinations(),
            super::command::DestinationStates::default(),
        )?;
        Ok(Self {
            server: RendererServer {
                configuration,
                pools,
                resources,
                voices,
                mixes,
                effects,
                splitters,
                base_commands: command_count,
                reserved: [command_count, grouped, 0],
                spare_commands: CommandStorage::default(),
                sinks,
                device_channels: DeviceChannels::default(),
                cpu_progress,
                voice_order,
                performance,
                errors: Errors::default(),
                behaviour_flags: 0,
                active: false,
                elapsed_frames: 0,
                rendering_time_limit: 100,
                voice_drop_parameter: 1.0,
                voice_drop_count: 0,
                rendering_ticks: 0,
                dsp_running_behind: false,
            },
            dsp: RendererDsp {
                configuration,
                device_channels: DeviceChannels::default(),
                commands,
                mix_buffers,
                depop,
                progress,
                scratch,
                effects: effect_states,
                destination_filters,
                sinks: sink_output,
            },
        })
    }

    /// The server state, for an owner that executes quanta outside its
    /// update lock, and the DSP state.
    pub fn into_parts(self) -> (RendererServer, RendererDsp) {
        (self.server, self.dsp)
    }

    /// The effect context, for tests that inspect effect states.
    #[cfg(test)]
    pub(super) fn effects(&self) -> &Effects {
        &self.server.effects
    }

    /// The effect processing states, for tests that inspect them.
    #[cfg(test)]
    pub(super) fn effect_states(&self) -> &effect::EffectStates {
        &self.dsp.effects
    }

    /// The last quantum's effect command records.
    #[cfg(test)]
    pub(super) fn effect_commands(&self) -> &[effect::EffectCommand] {
        self.dsp.commands.effect_commands()
    }

    /// The mix and voice channel buffers after the last quantum.
    #[cfg(test)]
    pub(super) fn mix_buffers(&self) -> &[f32] {
        &self.dsp.mix_buffers
    }

    pub fn configuration(&self) -> RendererConfiguration {
        self.server.configuration()
    }
    pub fn active(&self) -> bool {
        self.server.active()
    }
    pub fn start(&mut self) {
        self.server.start();
    }
    pub fn stop(&mut self) {
        self.server.stop();
    }
    pub fn rendering_time_limit(&self) -> u32 {
        self.server.rendering_time_limit()
    }
    pub fn set_rendering_time_limit(&mut self, percent: u32) {
        self.server.set_rendering_time_limit(percent);
    }
    pub fn voice_drop_parameter(&self) -> f32 {
        self.server.voice_drop_parameter()
    }
    pub fn set_voice_drop_parameter(&mut self, parameter: f32) {
        self.server.set_voice_drop_parameter(parameter);
    }
    pub fn device_channels(&self) -> DeviceChannels {
        self.server.device_channels()
    }
    pub fn set_device_channels(&mut self, channels: DeviceChannels) {
        self.server.set_device_channels(channels);
    }

    /// See [`RendererDsp::device_buffers`].
    pub fn device_buffers(&self) -> impl ExactSizeIterator<Item = DeviceBuffer<'_>> {
        self.dsp.device_buffers()
    }

    /// See [`RendererDsp::append_device_output`].
    pub fn append_device_output(&mut self, output: &dyn crate::device::RendererOutput) {
        self.dsp.append_device_output(output);
    }

    /// Filter states of a voice channel resource, one per voice filter.
    pub fn voice_biquad_states(&self, resource: usize) -> Option<&[BiquadState; 2]> {
        self.dsp
            .progress
            .get(resource)
            .map(|progress| &progress.biquad)
    }

    /// Filter states of a biquad filter effect, one per channel.
    pub fn effect_biquad_states(&self, effect: usize) -> Option<[BiquadState; CHANNEL_MAX]> {
        self.dsp.effects.biquad_states(effect)
    }

    /// Upsampler states of a device sink below 48 kHz, one per input channel.
    pub fn upsampler_states(&self, sink: usize) -> Option<&[UpsamplerState]> {
        self.server.sinks.upsampler_states(sink, &self.dsp.sinks)
    }

    /// Generates and executes one quantum. The caller supplies mapped,
    /// untracked audio access rather than CPU permission checks and schedules
    /// session activity.
    pub fn render_quantum(
        &mut self,
        memory: &dyn super::AudioMemory,
    ) -> Result<&[f32], RenderFault> {
        self.render_quantum_with_submission(memory, 0, || {})
    }

    /// As `render_quantum`, notifying the session after successful command
    /// generation and before DSP sample access. Generation faults do not
    /// submit or notify. `ticks` is the system tick of the generation, which
    /// the next quantum's performance frame reports as its rendering start.
    pub fn render_quantum_with_submission(
        &mut self,
        memory: &dyn super::AudioMemory,
        ticks: u64,
        submitted: impl FnOnce(),
    ) -> Result<&[f32], RenderFault> {
        self.server.generate(&mut self.dsp, ticks)?;
        submitted();
        self.dsp.execute(memory)
    }

    /// Replays recordings that use command estimates in place of the host
    /// performance timer. Production rendering uses host time.
    #[cfg(feature = "test-support")]
    pub fn render_quantum_with_estimated_replay_timing(
        &mut self,
        memory: &dyn super::AudioMemory,
        ticks: u64,
        submitted: impl FnOnce(),
    ) -> Result<&[f32], RenderFault> {
        self.server.generate(&mut self.dsp, ticks)?;
        submitted();
        self.dsp.execute_with_estimated_replay_timing(memory)
    }

    /// The last quantum's generated commands, in order.
    #[cfg(feature = "test-support")]
    pub fn command_trace(&self) -> impl ExactSizeIterator<Item = super::CommandTrace> + '_ {
        self.dsp.commands.trace()
    }

    /// Whether voice drop removed a voice and its reset is pending.
    #[cfg(feature = "test-support")]
    pub fn voice_dropped(&self, voice: usize) -> bool {
        self.server.voices[voice].dropped
    }

    /// Voices dropped by the last quantum.
    #[cfg(feature = "test-support")]
    pub fn voice_drop_count(&self) -> u32 {
        self.server.voice_drop_count
    }

    /// Command capacity the updates reserved beyond the configuration's.
    #[cfg(feature = "test-support")]
    pub fn update_reserved_commands(&self) -> usize {
        self.server.reserved[0] - self.server.base_commands
    }

    /// Effect command capacity the updates reserved; configuration reserves none.
    #[cfg(feature = "test-support")]
    pub fn update_reserved_effect_commands(&self) -> usize {
        self.server.reserved[2]
    }

    /// Sections update in input order and retain partial output/state when a
    /// later section fails.
    pub fn update(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        performance: &mut [u8],
    ) -> Result<u32, RenderFault> {
        self.update_buffers(
            &super::update_io::SliceInput(input),
            &mut super::update_io::SliceOutput(output),
            &mut super::update_io::SliceOutput(performance),
        )
    }

    /// See [`RendererServer::update_buffers`].
    pub fn update_buffers(
        &mut self,
        input: &dyn super::UpdateInput,
        output: &mut dyn super::UpdateOutput,
        performance: &mut dyn super::UpdateOutput,
    ) -> Result<u32, RenderFault> {
        self.server.update_buffers(input, output, performance)
    }
}

impl RendererServer {
    pub fn configuration(&self) -> RendererConfiguration {
        self.configuration
    }
    pub fn active(&self) -> bool {
        self.active
    }
    pub fn start(&mut self) {
        self.elapsed_frames = 0;
        self.active = true;
    }
    pub fn stop(&mut self) {
        self.active = false;
    }
    pub fn rendering_time_limit(&self) -> u32 {
        self.rendering_time_limit
    }
    pub fn set_rendering_time_limit(&mut self, percent: u32) {
        self.rendering_time_limit = percent;
    }
    pub fn voice_drop_parameter(&self) -> f32 {
        self.voice_drop_parameter
    }
    pub fn set_voice_drop_parameter(&mut self, parameter: f32) {
        self.voice_drop_parameter = parameter.clamp(0.0, 4.0);
    }

    /// The output device layout, which selects the stereo down-mix and the
    /// device sink's interleaving. Stereo until the service sets the host layout.
    pub fn device_channels(&self) -> DeviceChannels {
        self.device_channels
    }
    pub fn set_device_channels(&mut self, channels: DeviceChannels) {
        self.device_channels = channels;
    }

    /// Records that the processor had not finished the last command list
    /// when the next generation was due.
    pub fn mark_dsp_running_behind(&mut self) {
        self.dsp_running_behind = true;
    }

    /// Generates one quantum's commands into `dsp`; the CPU progress snapshot,
    /// the result state copy and the elapsed frame count follow, before any
    /// command executes. `ticks` is the system tick of the generation, which
    /// the next quantum's performance frame reports as its rendering start.
    pub fn generate(&mut self, dsp: &mut RendererDsp, ticks: u64) -> Result<(), RenderFault> {
        for pool in &mut self.pools {
            pool.used = false;
        }
        if let (Some(manager), Some(frame)) =
            (&mut self.performance, dsp.commands.performance_mut())
        {
            manager.tap_frame(
                frame,
                self.dsp_running_behind,
                self.voice_drop_count,
                self.rendering_ticks,
            );
            self.dsp_running_behind = false;
        }
        if !dsp.commands.holds(self.reserved) {
            dsp.commands.exchange_storage(&mut self.spare_commands);
        }
        dsp.commands.begin()?;
        self.effects.capture(&mut dsp.effects);
        self.voice_drop_count = 0;
        self.rendering_ticks = 0;
        dsp.device_channels = self.device_channels;
        dsp.sinks.clear_output();
        let voices = &self.voices;
        super::index_sort::sort_indices(&mut self.voice_order, |a, b| {
            voices[a]
                .priority
                .cmp(&voices[b].priority)
                .then_with(|| voices[a].order.cmp(&voices[b].order))
        });
        let mut generation = Generation {
            config: self.configuration,
            dsp: &mut dsp.progress,
            pools: &mut self.pools,
            resources: &mut self.resources,
            mixes: &self.mixes,
            splitters: &mut self.splitters,
            commands: &mut dsp.commands,
        };
        for index in &self.voice_order {
            self.voices[*index].generate(&mut generation)?;
        }
        self.splitters.update_internal_state()?;
        let voice_estimate = self.scaled_estimate(&dsp.commands);
        self.mixes.generate(
            &mut self.splitters,
            &mut dsp.commands,
            &mut self.effects,
            &mut self.pools,
        )?;
        self.sinks.generate(
            self.mixes.final_offset(),
            self.configuration.sample_rate,
            self.device_channels,
            &mut self.pools,
            &mut dsp.commands,
            &mut dsp.sinks,
        )?;
        if self.configuration.voice_drop_enabled && self.configuration.execution_mode == 0 {
            let rest = i64::from(
                self.scaled_estimate(&dsp.commands)
                    .wrapping_sub(voice_estimate),
            );
            let budget = (i64::from(self.dsp_time_limit()) - rest).max(0);
            self.voice_drop_count = dsp.commands.drop_voices(
                &mut self.voices,
                voice_estimate,
                budget,
                self.voice_drop_parameter,
            )?;
        }
        self.effects.copy_result_states();
        // The CPU progress snapshot is taken before this quantum's commands run.
        self.cpu_progress.copy_from_slice(&dsp.progress);
        self.rendering_ticks = ticks;
        self.elapsed_frames = self.elapsed_frames.wrapping_add(1);
        Ok(())
    }

    /// The estimate so far scaled by the voice drop parameter.
    fn scaled_estimate(&self, commands: &CommandBuffer) -> u32 {
        (self.voice_drop_parameter * commands.estimate() as f32) as u32
    }

    /// The DSP time per quantum for this session: a revision-dependent
    /// share of 2.88 ms, scaled by the rendering time limit percentage.
    fn dsp_time_limit(&self) -> i32 {
        let share = if self.configuration.supports_revision(5) {
            0.80f32
        } else if self.configuration.supports_revision(4) {
            0.75
        } else {
            0.70
        };
        (2_880_000.0 * share * (self.rendering_time_limit as f32 / 100.0)) as i32
    }

    /// Uses retained input storage and immediately writable output and
    /// performance views. The caller owns acquisition, mapping lifetime and
    /// reverse-order disposal.
    pub fn update_buffers(
        &mut self,
        input: &dyn super::UpdateInput,
        output: &mut dyn super::UpdateOutput,
        performance: &mut dyn super::UpdateOutput,
    ) -> Result<u32, RenderFault> {
        let result = self.update_sections(input, output, performance);
        // A faulted update can leave earlier sections applied and rendering
        // continues with them, so the reservation follows every update; the
        // update's own fault is reported first.
        let reserved = self.reserve_generation();
        let result = result?;
        reserved?;
        Ok(result)
    }

    /// Reserves command storage for the splitter routing and effects of the
    /// current graph so that generation never grows it: the spare storage the
    /// next generation takes grows, never the storage of a list in flight.
    /// A reservation that already holds the totals is left alone.
    ///
    /// Per used mix routing into a mix wider than 24 buffers: the mix commands
    /// beyond the 576 configuration reserved; see `Mixes::wide_routing`.
    /// Per voice routed through a list of length n: at most 6n depop
    /// preparations (every channel prepares depop over the whole list, a
    /// playing voice too, disabled), six ramps per element (each element
    /// belongs to one channel), 24 filter-and-mix commands per element with
    /// an enabled filter instead, and n grouped ramps. Per
    /// sub mix routed through a list: at most 24n mix commands, as a 25th
    /// destination buffer faults. Per entry of every mix's effect order: the
    /// named effect's commands, at most 24 mix commands of a buffer mix, six
    /// filters of a biquad filter effect, one effect command per channel (at
    /// most 24) of an auxiliary or capture buffer, or one effect command of
    /// the other types. An effect left in a stale order runs once per order
    /// that names it.
    fn reserve_generation(&mut self) -> Result<(), RenderFault> {
        let (mut commands, effect_commands) = self.mixes.effect_entries().fold(
            (0usize, 0usize),
            |(commands, effect_commands), index| {
                let (more, effects) = self.effects.generated_commands(index);
                (
                    commands.saturating_add(more),
                    effect_commands.saturating_add(effects),
                )
            },
        );
        commands = commands.saturating_add(self.mixes.wide_routing());
        let mut grouped = 0usize;
        if self.splitters.used() {
            for voice in &self.voices {
                if let Some(splitter) = voice.splitter_route() {
                    commands = commands.saturating_add(self.splitters.voice_commands(splitter));
                    grouped = grouped.saturating_add(self.splitters.list_length(splitter));
                }
            }
            for splitter in self.mixes.splitter_routes() {
                let length = self.splitters.list_length(splitter);
                commands = commands.saturating_add(length.saturating_mul(MIX_BUFFER_MAX));
            }
        }
        let totals = [
            self.base_commands.saturating_add(commands),
            self.voices.len().saturating_mul(6).saturating_add(grouped),
            effect_commands,
        ];
        if totals
            .iter()
            .zip(&self.reserved)
            .all(|(total, held)| total <= held)
        {
            return Ok(());
        }
        let mut reserved = self.reserved;
        for (held, total) in reserved.iter_mut().zip(totals) {
            *held = (*held).max(total);
        }
        self.spare_commands.reserve(reserved)?;
        self.reserved = reserved;
        Ok(())
    }

    fn update_sections(
        &mut self,
        input: &dyn super::UpdateInput,
        output: &mut dyn super::UpdateOutput,
        performance: &mut dyn super::UpdateOutput,
    ) -> Result<u32, RenderFault> {
        output.clear()?;
        let mut input = Input {
            bytes: input,
            position: 0,
        };
        let header_bytes = input.take::<64>()?;
        // A contiguous header stays live across output writes. A split header is
        // read from an owned copy, a deliberate departure from failing the
        // Update: the console's audio server reads the request through its own
        // mapping, so physical page placement cannot change the result.
        let header = Header {
            input: input.bytes,
            snapshot: if input.bytes.is_contiguous(0, 64) {
                None
            } else {
                Some(header_bytes)
            },
        };
        let mut output = Output {
            bytes: output,
            position: 0,
        };
        output.take(64)?;
        output.word(0, self.configuration.revision as u32)?;
        output.word(60, 64)?;
        let behaviour = input.take::<16>()?;
        if word(&behaviour, 0) as i32 != self.configuration.revision {
            return Ok(INVALID_UPDATE_INFO);
        }
        self.errors.clear_count();
        self.behaviour_flags = wide(&behaviour, 8);
        if header.word(4)? != 16 {
            return Ok(INVALID_UPDATE_INFO);
        }

        if header.word(8)? != (self.pools.len() as u32).wrapping_mul(32) {
            return Ok(INVALID_UPDATE_INFO);
        }
        for pool in &mut self.pools {
            let parameter = input.take::<32>()?;
            let target = output.take(16)?;
            let state = word(&parameter, 16);
            if !matches!(state, 2 | 4) {
                continue;
            }
            let address = wide(&parameter, 0);
            let size = wide(&parameter, 8);
            if address == 0 || address & 4095 != 0 || size == 0 || size & 4095 != 0 {
                return Ok(INVALID_UPDATE_INFO);
            }
            let result = if state == 4 {
                *pool = MemoryPool {
                    address,
                    size,
                    used: pool.used,
                };
                5u32
            } else {
                if pool.address != address || pool.size != size {
                    return Ok(INVALID_UPDATE_INFO);
                }
                // A pool still referenced by the current commands cannot be unmapped.
                if pool.used {
                    continue;
                }
                *pool = MemoryPool::default();
                3
            };
            output.word(target, result)?;
        }
        output.section(8, (self.pools.len() as u32).wrapping_mul(16))?;

        if header.word(16)? != (self.resources.len() as u32).wrapping_mul(112) {
            return Ok(INVALID_UPDATE_INFO);
        }
        for resource in &mut self.resources {
            let parameter = input.take::<112>()?;
            // Consumers use the array index; the supplied ID and debug-only used flag are ignored.
            resource.mix = std::array::from_fn(|i| f32::from_bits(word(&parameter, 4 + i * 4)));
        }
        let voice_size = if self.configuration.supports_revision(15) {
            392
        } else {
            368
        };
        if header.word(12)? != self.configuration.voice_count.wrapping_mul(voice_size) {
            return Ok(INVALID_UPDATE_INFO);
        }
        for voice in &mut self.voices {
            voice.in_use = false;
        }
        let initial_voice_position = input.position;
        for voice in &mut self.voices {
            let mut parameter = [0; 392];
            input.read(&mut parameter[..voice_size as usize])?;
            let status = output.take(16)?;
            if parameter[9] != 0 {
                let mut reply = [0; 16];
                voice.update(
                    &parameter[..voice_size as usize],
                    &mut super::voice::VoiceUpdate {
                        config: self.configuration,
                        pools: &self.pools,
                        cpu: &mut self.cpu_progress,
                        errors: &mut self.errors,
                        force: self.behaviour_flags & 1 != 0,
                    },
                    &mut reply,
                )?;
                output.bytes.write(status, &reply)?;
            }
        }
        output.section(12, self.configuration.voice_count.wrapping_mul(16))?;
        input.set_position(
            initial_voice_position
                .checked_add(header.word(12)? as usize)
                .ok_or(RenderFault::InputRange)?,
        )?;

        if u64::from(header.word(20)?) != self.effects.len() as u64 * effect::PARAMETER_SIZE as u64
        {
            return Ok(INVALID_UPDATE_INFO);
        }
        let status_size = self.effects.status_size();
        let mut context = EffectUpdate {
            pools: &self.pools,
            force_mapping: self.behaviour_flags & 1 != 0,
            errors: &mut self.errors,
            active: self.active,
        };
        for index in 0..self.effects.len() {
            let parameter = input.take::<{ effect::PARAMETER_SIZE }>()?;
            let target = output.take(status_size)?;
            let mut status = [0; 16 + 0x80];
            self.effects
                .update(index, &parameter, &mut context, &mut status[..status_size])?;
            output.bytes.write(target, &status[..status_size])?;
        }
        output.section(20, (self.effects.len() * status_size) as u32)?;
        if self.configuration.supports_revision(2) {
            let start = input.position;
            if !self.splitters.update(&mut input)? {
                return Ok(INVALID_UPDATE_INFO);
            }
            input.set_position(
                start
                    .checked_add(header.word(36)? as usize)
                    .ok_or(RenderFault::InputRange)?,
            )?;
        }

        if let Some(result) = self.update_mixes(&mut input, &header)? {
            return Ok(result);
        }

        if header.word(28)? != self.configuration.sink_count.wrapping_mul(320) {
            return Ok(INVALID_UPDATE_INFO);
        }
        let initial_sink_position = input.position;
        let force = self.behaviour_flags & 1 != 0;
        for index in 0..self.sinks.len() {
            let parameter = input.take::<{ sink::PARAMETER_SIZE }>()?;
            let target = output.take(32)?;
            let mut status = [0; 32];
            self.sinks.update(
                index,
                &parameter,
                &mut status,
                &self.pools,
                force,
                &mut self.errors,
            )?;
            output.bytes.write(target, &status)?;
        }
        output.section(28, self.configuration.sink_count.wrapping_mul(32))?;
        input.set_position(
            initial_sink_position
                .checked_add(header.word(28)? as usize)
                .ok_or(RenderFault::InputRange)?,
        )?;
        if header.word(32)? != 16 {
            return Ok(INVALID_UPDATE_INFO);
        }
        let parameter = input.take::<16>()?;
        let status = output.take(16)?;
        if let Some(manager) = &mut self.performance {
            let size = manager.copy_histories(performance)?;
            output.word(status, size)?;
            manager.set_target(word(&parameter, 0) as i32);
        }
        output.section(32, 16)?;
        let target = output.take(176)?;
        let mut reply = [0; 176];
        self.errors.write(&mut reply);
        output.bytes.write(target, &reply)?;
        output.section(4, 176)?;
        if self.configuration.supports_revision(5) {
            let target = output.take(16)?;
            output
                .bytes
                .write(target, &self.elapsed_frames.to_le_bytes())?;
            output.section(40, 16)?;
        }
        if input.position != header.word(60)? as usize
            || output.position != output.read_word(60)? as usize
        {
            return Ok(INVALID_UPDATE_INFO);
        }
        Ok(0)
    }

    /// Returns a guest result when the section is rejected before mix state changes.
    fn update_mixes(
        &mut self,
        input: &mut Input<'_>,
        header: &Header<'_>,
    ) -> Result<Option<u32>, RenderFault> {
        let dirty_only = self.configuration.supports_revision(7);
        let mix_count = if dirty_only {
            word(&input.take::<32>()?, 4)
        } else {
            self.mixes.len() as u32
        };
        let parameter_size = mix_count.wrapping_mul(PARAMETER_SIZE as u32);
        if parameter_size.wrapping_add(if dirty_only { 32 } else { 0 }) != header.word(24)? {
            return Ok(Some(INVALID_UPDATE_INFO));
        }
        let start = input.position;
        // Every declared parameter is validated before any is applied.
        let mut buffers = 0u32;
        for _ in 0..mix_count {
            let parameter = input.take::<PARAMETER_SIZE>()?;
            if !Mixes::parameter_valid(&parameter, self.mixes.len()) {
                return Ok(Some(INVALID_UPDATE_INFO));
            }
            if parameter[12] != 0 {
                buffers = buffers.wrapping_add(word(&parameter, 8));
            }
        }
        if buffers > self.configuration.mix_buffer_count {
            return Ok(Some(INVALID_UPDATE_INFO));
        }
        input.set_position(start)?;
        let mut dirty = false;
        for index in 0..(parameter_size as i32 / PARAMETER_SIZE as i32).max(0) {
            let parameter = input.take::<PARAMETER_SIZE>()?;
            let id = if dirty_only {
                word(&parameter, 16) as i32
            } else {
                index
            };
            dirty |= self
                .mixes
                .apply(id, &parameter, &self.effects, &self.splitters)?;
        }
        if dirty {
            // With splitters configured, the graph is ordered by its
            // connections and cycles are rejected, instead of using distances.
            if self.splitters.used() {
                if !self.mixes.sort_connections()? {
                    return Ok(Some(INVALID_MIX_SORTING));
                }
            } else {
                self.mixes.sort()?;
            }
        }
        input.set_position(
            start
                .checked_add(parameter_size as usize)
                .ok_or(RenderFault::InputRange)?,
        )?;
        Ok(None)
    }
}

// These are Initialize's allocations, not the page-rounded query layout. The query
// also reserves splitter destination indices that Initialize does not allocate.
fn validate_backing(config: RendererConfiguration, backing_size: u32) -> Result<(), RenderFault> {
    let mut offset = 0u64;
    let mut reserve = |count: u64, element: u64, alignment: u64| {
        let length = count.wrapping_mul(element);
        let end = (offset.wrapping_add(alignment - 1) & !(alignment - 1)).wrapping_add(length);
        if length == 0 || end > u64::from(backing_size) {
            return Err(RenderFault::Result(WORK_BUFFER_TOO_SMALL));
        }
        offset = end;
        Ok(())
    };
    let channels = config.mix_buffer_count.wrapping_add(6);
    let mixes = config.sub_mix_count.wrapping_add(1);
    reserve(u64::from(config.sample_count.wrapping_mul(channels)), 4, 16)?;
    reserve(
        u64::from(
            240u32
                .wrapping_mul(channels)
                .wrapping_mul(config.sink_count.wrapping_add(config.sub_mix_count)),
        ),
        4,
        16,
    )?;
    reserve((u64::from(config.mix_buffer_count) + 63) & !63, 4, 64)?;
    if config.supports_revision(12)
        && config.splitter_count > 0
        && config.splitter_destination_count > 0
    {
        reserve(
            u64::from(config.splitter_destination_count.wrapping_mul(4)),
            32,
            16,
        )?;
    }
    reserve(u64::from(config.voice_count), 536, 16)?;
    reserve(u64::from(config.voice_count), 4, 16)?;
    reserve(u64::from(config.voice_count), 208, 16)?;
    reserve(u64::from(config.voice_count), 216, 16)?;
    reserve(u64::from(mixes), 2368, 16)?;
    if config.effect_count > 0 {
        // An empty effect-order allocation fails when Initialize slices it for each mix.
        reserve(u64::from(config.effect_count.wrapping_mul(mixes)), 4, 16)
            .map_err(|_| RenderFault::InputRange)?;
    }
    reserve(u64::from(mixes), 4, 16)?;
    if config.supports_revision(2) {
        let nodes = mixes as i32;
        let edges = nodes.wrapping_mul(nodes).wrapping_add(63) & !63;
        let states = nodes
            .wrapping_mul(nodes)
            .wrapping_mul(4)
            .wrapping_add(nodes.wrapping_mul(12))
            .wrapping_add(edges.wrapping_mul(2));
        reserve(u64::from(states as u32), 1, 1)?;
        reserve(u64::from(edges as u32), 1, 1)?;
    }
    reserve(
        u64::from(
            config
                .effect_count
                .wrapping_add(config.voice_count.wrapping_mul(4)),
        ),
        32,
        16,
    )?;
    if config.supports_revision(2)
        && config.splitter_count > 0
        && config.splitter_destination_count > 0
    {
        reserve(u64::from(config.splitter_count), 32, 16)?;
        reserve(
            u64::from(config.splitter_destination_count),
            if config.supports_revision(12) {
                296
            } else {
                224
            },
            16,
        )?;
    }
    reserve(u64::from(config.voice_count), 216, 16)?;
    if config.performance_frame_count > 0 {
        let entries = config
            .voice_count
            .wrapping_add(config.effect_count)
            .wrapping_add(config.sub_mix_count)
            .wrapping_add(config.sink_count)
            .wrapping_add(1) as i32;
        let (entry_size, header_size) = if config.supports_revision(5) {
            (24i32, 48i32)
        } else {
            (16, 24)
        };
        let frame = entries
            .wrapping_mul(entry_size)
            .wrapping_add(100 * entry_size)
            .wrapping_add(header_size) as u64;
        let length = frame
            .wrapping_mul(u64::from(config.performance_frame_count.wrapping_add(1)))
            .wrapping_add(12);
        reserve(length, 1, 64)?;
    }
    Ok(())
}

pub(super) fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
pub(super) fn wide(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
struct Header<'a> {
    input: &'a dyn super::UpdateInput,
    snapshot: Option<[u8; 64]>,
}
impl Header<'_> {
    fn word(&self, offset: usize) -> Result<u32, RenderFault> {
        if let Some(snapshot) = &self.snapshot {
            return Ok(word(snapshot, offset));
        }
        let mut bytes = [0; 4];
        self.input.read(offset, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }
}
pub(super) struct Input<'a> {
    bytes: &'a dyn super::UpdateInput,
    pub position: usize,
}
impl Input<'_> {
    pub fn take<const N: usize>(&mut self) -> Result<[u8; N], RenderFault> {
        let mut bytes = [0; N];
        self.read(&mut bytes)?;
        Ok(bytes)
    }
    pub fn read(&mut self, output: &mut [u8]) -> Result<(), RenderFault> {
        let end = self
            .position
            .checked_add(output.len())
            .ok_or(RenderFault::InputRange)?;
        self.bytes.read(self.position, output)?;
        self.position = end;
        Ok(())
    }
    pub fn advance(&mut self, size: usize) -> Result<(), RenderFault> {
        self.set_position(
            self.position
                .checked_add(size)
                .ok_or(RenderFault::InputRange)?,
        )
    }
    pub fn set_position(&mut self, position: usize) -> Result<(), RenderFault> {
        if position > self.bytes.size() {
            return Err(RenderFault::InputRange);
        }
        self.position = position;
        Ok(())
    }
}
struct Output<'a> {
    bytes: &'a mut dyn super::UpdateOutput,
    position: usize,
}
impl Output<'_> {
    fn take(&mut self, size: usize) -> Result<usize, RenderFault> {
        let end = self
            .position
            .checked_add(size)
            .ok_or(RenderFault::OutputRange)?;
        if end > self.bytes.size() {
            return Err(RenderFault::OutputRange);
        }
        let offset = self.position;
        self.position = end;
        Ok(offset)
    }
    fn word(&mut self, offset: usize, value: u32) -> Result<(), RenderFault> {
        self.bytes.write(offset, &value.to_le_bytes())
    }
    fn read_word(&self, offset: usize) -> Result<u32, RenderFault> {
        let mut bytes = [0; 4];
        self.bytes.read(offset, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }
    fn section(&mut self, offset: usize, size: u32) -> Result<(), RenderFault> {
        self.word(offset, size)?;
        let total = self.read_word(60)?.wrapping_add(size);
        self.word(60, total)
    }
}
