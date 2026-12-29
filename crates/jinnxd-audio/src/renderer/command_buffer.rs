//! The quantum's generated commands with their node id,
//! processing time estimate and enabled flag, the performance entries they
//! record, and voice drop over them.
use super::RenderFault;
use super::command::{Command, GroupedVolumes};
use super::effect::EffectCommand;
use super::estimate::{EstimateError, EstimatedCommand, ProcessingTimeEstimator};
use super::performance::{DetailType, EntryAddress, EntryType, PerformanceFrame};
use super::sink::SinkCommand;
use super::storage::{push, reserve, reserve_total};
use super::voice::Voice;
use super::voice_dsp::VoiceCommand;

/// Node id of commands that belong to no voice, mix or sink.
pub(super) const INVALID_NODE: i32 = -0x1000_0000;
/// Node id type of voices; voice drop disables only voice commands.
const VOICE_NODE: i32 = 1;

/// One generated command.
#[derive(Clone, Copy, Debug)]
pub(super) struct Generated {
    pub command: Command,
    /// The guest node id of the voice, mix or sink that generated the command.
    pub node: i32,
    pub estimate: u32,
    /// Disabled commands do not run. Only a stopping voice's depop preparation
    /// is generated disabled; voice drop disables the rest of a dropped voice
    /// and enables its depop preparation.
    pub enabled: bool,
}

impl From<EstimateError> for RenderFault {
    fn from(error: EstimateError) -> Self {
        match error {
            // An unsupported estimate faults generation.
            EstimateError::SampleFormat { .. } => Self::Unsupported("sample format"),
            EstimateError::ChannelCount(_) => Self::Unsupported("effect channel count"),
            // More grouped buffers than a volume array holds.
            EstimateError::GroupedBufferCount(_) => Self::IndexRange("mix volume"),
        }
    }
}

/// Command, grouped volume and effect record storage for a later command
/// list, grown by updates while the current list may be executing.
#[derive(Debug, Default)]
pub(super) struct CommandStorage {
    commands: Vec<Generated>,
    grouped: Vec<GroupedVolumes>,
    effects: Vec<EffectCommand>,
}

impl CommandStorage {
    /// Grows the capacity to `totals`.
    pub(super) fn reserve(
        &mut self,
        [commands, grouped, effects]: [usize; 3],
    ) -> Result<(), RenderFault> {
        reserve_total(&mut self.commands, commands)?;
        reserve_total(&mut self.grouped, grouped)?;
        reserve_total(&mut self.effects, effects)
    }
}

#[derive(Debug)]
pub(super) struct CommandBuffer {
    commands: Vec<Generated>,
    sources: Vec<VoiceCommand>,
    grouped: Vec<GroupedVolumes>,
    /// Effect command records: every effect type but the biquad filter and
    /// buffer mix, whose commands are mix commands.
    effects: Vec<EffectCommand>,
    estimator: ProcessingTimeEstimator,
    /// The wrapping 32-bit sum of every generated command's estimate.
    estimate: u32,
    /// The node id of commands pushed next.
    node: i32,
    performance: Option<PerformanceFrame>,
}

impl CommandBuffer {
    pub fn new(
        estimator: ProcessingTimeEstimator,
        performance: Option<PerformanceFrame>,
        commands: usize,
        sources: usize,
        grouped: usize,
    ) -> Result<Self, RenderFault> {
        Ok(Self {
            commands: reserve(commands)?,
            sources: reserve(sources)?,
            grouped: reserve(grouped)?,
            effects: Vec::new(),
            estimator,
            estimate: 0,
            node: INVALID_NODE,
            performance,
        })
    }

    /// Whether command, grouped volume and effect record capacity reach
    /// `totals`.
    pub(super) fn holds(&self, [commands, grouped, effects]: [usize; 3]) -> bool {
        self.commands.capacity() >= commands
            && self.grouped.capacity() >= grouped
            && self.effects.capacity() >= effects
    }

    /// Exchanges the command, grouped volume and effect record storage with
    /// `spare`; the next `begin` empties it.
    pub(super) fn exchange_storage(&mut self, spare: &mut CommandStorage) {
        std::mem::swap(&mut self.commands, &mut spare.commands);
        std::mem::swap(&mut self.grouped, &mut spare.grouped);
        std::mem::swap(&mut self.effects, &mut spare.effects);
    }

    /// Starts a quantum with the clear of every mix buffer. The performance
    /// frame was tapped before.
    pub fn begin(&mut self) -> Result<(), RenderFault> {
        self.commands.clear();
        self.sources.clear();
        self.grouped.clear();
        self.effects.clear();
        self.estimate = 0;
        self.node = INVALID_NODE;
        self.push(Command::ClearMixBuffer)
    }

    /// Appends an enabled command of the current node.
    pub fn push(&mut self, command: Command) -> Result<(), RenderFault> {
        self.push_with(command, self.node, true)
    }

    pub fn set_node(&mut self, node: i32) {
        self.node = node;
    }

    /// Pushes a depop preparation, which runs only for a voice that was playing.
    pub fn push_depop(&mut self, command: Command, was_playing: bool) -> Result<(), RenderFault> {
        self.push_with(command, self.node, was_playing)
    }

    pub fn push_source(&mut self, source: VoiceCommand) -> Result<(), RenderFault> {
        push(&mut self.sources, source)?;
        self.push(Command::DataSource(self.sources.len() - 1))
    }

    pub fn push_effect(&mut self, record: EffectCommand) -> Result<(), RenderFault> {
        push(&mut self.effects, record)?;
        self.push(Command::Effect(self.effects.len() - 1))
    }

    /// Stores a grouped ramp's previous and current volumes and returns their index.
    pub fn push_grouped(&mut self, volumes: GroupedVolumes) -> Result<usize, RenderFault> {
        push(&mut self.grouped, volumes)?;
        Ok(self.grouped.len() - 1)
    }

    fn push_with(&mut self, command: Command, node: i32, enabled: bool) -> Result<(), RenderFault> {
        let estimate = self.estimator.estimate(estimated(
            &command,
            &self.sources,
            &self.grouped,
            &self.effects,
        ))?;
        push(
            &mut self.commands,
            Generated {
                command,
                node,
                estimate,
                enabled,
            },
        )?;
        self.estimate = self.estimate.wrapping_add(estimate);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.commands.len()
    }

    pub fn get(&self, index: usize) -> Generated {
        self.commands[index]
    }

    pub fn source(&self, index: usize) -> &VoiceCommand {
        &self.sources[index]
    }

    pub fn grouped(&self) -> &[GroupedVolumes] {
        &self.grouped
    }

    pub fn effect_commands(&self) -> &[EffectCommand] {
        &self.effects
    }

    /// The wrapping sum of the estimates generated so far.
    pub fn estimate(&self) -> u32 {
        self.estimate
    }

    pub fn records_performance(&self) -> bool {
        self.performance.is_some()
    }

    pub fn performance_mut(&mut self) -> Option<&mut PerformanceFrame> {
        self.performance.as_mut()
    }

    /// Opens a node's performance entry with a start command.
    pub fn start_entry(
        &mut self,
        entry_type: EntryType,
        node: i32,
    ) -> Result<Option<EntryAddress>, RenderFault> {
        let Some(performance) = &mut self.performance else {
            return Ok(None);
        };
        let entry = performance.entry(entry_type, node)?;
        self.push_with(Command::PerformanceStart(entry), node, true)?;
        Ok(Some(entry))
    }

    /// Opens a detail entry with a start command, if one of the frame's 100
    /// details is free. Effects record their detail for every node.
    pub fn start_detail(
        &mut self,
        detail: DetailType,
        entry_type: EntryType,
        node: i32,
    ) -> Result<Option<EntryAddress>, RenderFault> {
        let Some(performance) = &mut self.performance else {
            return Ok(None);
        };
        let Some(entry) = performance.detail(detail, entry_type, node) else {
            return Ok(None);
        };
        self.push_with(Command::PerformanceStart(entry), node, true)?;
        Ok(Some(entry))
    }

    /// As `start_detail`, for voice and mix details, which are recorded only
    /// for the node selected by the last Update.
    pub fn start_target_detail(
        &mut self,
        detail: DetailType,
        entry_type: EntryType,
        node: i32,
    ) -> Result<Option<EntryAddress>, RenderFault> {
        match &self.performance {
            Some(performance) if performance.is_target(node) => {
                self.start_detail(detail, entry_type, node)
            }
            _ => Ok(None),
        }
    }

    /// Closes an entry opened by one of the start functions.
    pub fn end(&mut self, entry: Option<EntryAddress>, node: i32) -> Result<(), RenderFault> {
        match entry {
            Some(entry) => self.push_end(Some(entry), node),
            None => Ok(()),
        }
    }

    /// Pushes an end command for `entry`; `None` is a missing entry, which
    /// faults when the command runs.
    pub fn push_end(&mut self, entry: Option<EntryAddress>, node: i32) -> Result<(), RenderFault> {
        self.push_with(Command::PerformanceEnd(entry), node, true)
    }

    /// Voice drop: drops voices from the first data source or performance
    /// command onward, while the scaled voice estimate exceeds `budget` and the
    /// commands belong to voices without the highest priority. A dropped
    /// voice's following commands run only their depop preparation and
    /// performance commands. The voice is found by the base of the command's
    /// guest node id.
    ///
    /// The scan also advances past the command that ended a dropped voice's
    /// run, so that command never starts a drop and stays enabled; this
    /// matches the recorded runs.
    pub fn drop_voices(
        &mut self,
        voices: &mut [Voice],
        mut estimate: u32,
        budget: i64,
        parameter: f32,
    ) -> Result<u32, RenderFault> {
        let commands = &mut self.commands;
        let mut index = commands
            .iter()
            .position(|generated| {
                matches!(
                    generated.command,
                    Command::DataSource(_)
                        | Command::PerformanceStart(_)
                        | Command::PerformanceEnd(_)
                )
            })
            .unwrap_or(commands.len());
        let mut dropped = 0u32;
        while index < commands.len() {
            let node = commands[index].node;
            if i64::from(estimate) <= budget || node >> 28 != VOICE_NODE {
                break;
            }
            let voice = voices
                .get_mut(((node >> 16) & 0xfff) as usize)
                .ok_or(RenderFault::IndexRange("voice node"))?;
            if voice.priority == 0 {
                break;
            }
            dropped = dropped.wrapping_add(1);
            voice.dropped = true;
            while let Some(generated) = commands.get_mut(index) {
                if generated.node != node {
                    break;
                }
                match generated.command {
                    Command::DepopPrepare { .. } => generated.enabled = true,
                    Command::PerformanceStart(_) | Command::PerformanceEnd(_) => {}
                    _ if generated.enabled => {
                        generated.enabled = false;
                        estimate =
                            estimate.wrapping_sub((parameter * generated.estimate as f32) as u32);
                    }
                    _ => {}
                }
                index += 1;
            }
            index += 1;
        }
        Ok(dropped)
    }

    /// The last quantum's commands for comparison with a recorded command list.
    #[cfg(feature = "test-support")]
    pub fn trace(&self) -> impl ExactSizeIterator<Item = super::CommandTrace> + '_ {
        self.commands.iter().map(|generated| super::CommandTrace {
            kind: generated.command.kind(&self.effects),
            node: generated.node,
            estimate: generated.estimate,
            enabled: generated.enabled,
        })
    }
}

/// The values a command contributes to its estimate. Every command kind maps
/// to one estimated kind; a new command variant adds its arm here.
fn estimated<'a>(
    command: &Command,
    sources: &[VoiceCommand],
    grouped: &'a [GroupedVolumes],
    effects: &[EffectCommand],
) -> EstimatedCommand<'a> {
    use EstimatedCommand as E;
    match *command {
        Command::ClearMixBuffer => E::ClearMixBuffer,
        Command::DataSource(index) => {
            let source = &sources[index];
            E::DataSource {
                format: source.format,
                quality: source.quality,
                sample_rate: source.rate,
                pitch: source.pitch,
            }
        }
        Command::DepopPrepare { .. } => E::DepopPrepare,
        Command::VolumeRamp { .. } => E::VolumeRamp,
        Command::MixRamp { .. } => E::MixRamp,
        Command::MixRampGrouped { count, volumes, .. } => E::MixRampGrouped {
            buffer_count: count as u32,
            volumes: &grouped[volumes],
        },
        Command::DepopForMixBuffers { count, .. } => E::DepopForMixBuffers {
            buffer_count: count,
        },
        Command::Mix { .. } => E::Mix,
        Command::Volume { .. } => E::Volume,
        Command::BiquadFilter { .. } => E::BiquadFilter,
        Command::MultiTapBiquadFilter { .. } => E::MultiTapBiquadFilter,
        Command::CopyMixBuffer { .. } => E::CopyMixBuffer,
        Command::BiquadFilterAndMix { mix, .. } => E::BiquadFilterAndMix {
            volume_ramp: mix.last_sample.is_some(),
        },
        Command::MultiTapBiquadFilterAndMix { mix, .. } => E::MultiTapBiquadFilterAndMix {
            volume_ramp: mix.last_sample.is_some(),
        },
        Command::Effect(index) => effects[index].estimated(),
        Command::PerformanceStart(_) | Command::PerformanceEnd(_) => E::Performance,
        Command::Sink(sink) => match sink {
            SinkCommand::DownMix { .. } => E::DownMixSurroundToStereo,
            SinkCommand::Upsample { .. } => E::Upsample,
            SinkCommand::Device { input_count, .. } => E::DeviceSink { input_count },
            SinkCommand::CircularBuffer { input_count, .. } => {
                E::CircularBufferSink { input_count }
            }
        },
    }
}
