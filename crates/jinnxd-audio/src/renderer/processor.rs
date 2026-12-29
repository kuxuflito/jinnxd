//! The DSP side of a renderer: the generated commands of a quantum and the
//! state they read and write while they execute.
use super::command::{Buffers, Command, DestinationStates, Target, VOICE_CHANNELS};
use super::command_buffer::CommandBuffer;
use super::effect::EffectStates;
use super::sink::{DeviceBuffer, DeviceChannels, SinkOutput};
use super::voice::Progress;
use super::voice_dsp::Scratch;
use super::{AudioMemory, RenderFault, RendererConfiguration};
use jinnxd_common::host_time::HostInstant;

/// What a generated quantum executes on: the command list with the state the
/// processor owns, namely the mix and depop buffers, the voices' DSP
/// progress, the effect, splitter destination filter and upsampler states,
/// the performance frame and the device PCM.
///
/// Generation fills it while it also holds the server state; execution needs
/// nothing else. Updates never reach it: effect states are slots shared with
/// the server state, and an update grows spare command storage that
/// generation exchanges into the quantum. Keeping execution apart from the
/// server state lets an Update for the next quantum proceed while this one
/// executes.
#[derive(Debug)]
pub struct RendererDsp {
    pub(super) configuration: RendererConfiguration,
    /// The device layout of the last generated quantum.
    pub(super) device_channels: DeviceChannels,
    pub(super) commands: CommandBuffer,
    pub(super) mix_buffers: Vec<f32>,
    pub(super) depop: Vec<f32>,
    pub(super) progress: Vec<Progress>,
    pub(super) scratch: Scratch,
    pub(super) effects: EffectStates,
    /// Filter states of REV12+ splitter destinations, written by their
    /// filter-and-mix commands.
    pub(super) destination_filters: Vec<DestinationStates>,
    pub(super) sinks: SinkOutput,
}

/// Specializes execution without a runtime clock choice. Only recorded replay
/// adapters advance synthetic time; ordinary execution samples host elapsed time.
trait ExecutionTiming {
    fn elapsed_ns(&mut self) -> u64;
    fn advance(&mut self, _estimate: u32) {}
}

struct HostTiming(Option<HostInstant>);
impl ExecutionTiming for HostTiming {
    fn elapsed_ns(&mut self) -> u64 {
        self.0
            .as_ref()
            .map_or(0, |start| start.elapsed().as_nanos() as u64)
    }
}

#[cfg(feature = "test-support")]
#[derive(Default)]
struct EstimatedReplayTiming(u64);
#[cfg(feature = "test-support")]
impl ExecutionTiming for EstimatedReplayTiming {
    fn elapsed_ns(&mut self) -> u64 {
        self.0
    }
    fn advance(&mut self, estimate: u32) {
        self.0 += u64::from(estimate);
    }
}

impl RendererDsp {
    /// Runs the enabled commands of the last generated quantum in order and
    /// returns the mix and voice channel buffers. The caller supplies mapped,
    /// untracked audio access rather than CPU permission checks.
    ///
    /// Performance entries measure host time from the start of execution,
    /// excluding generation. Quanta without metrics do not sample this clock.
    pub fn execute(&mut self, memory: &dyn AudioMemory) -> Result<&[f32], RenderFault> {
        let timing = HostTiming(self.commands.records_performance().then(HostInstant::now));
        self.execute_timed(memory, timing)
    }

    /// Replays recordings that use command estimates in place of host timing.
    /// Ordinary execution never selects this clock.
    #[cfg(feature = "test-support")]
    pub fn execute_with_estimated_replay_timing(
        &mut self,
        memory: &dyn AudioMemory,
    ) -> Result<&[f32], RenderFault> {
        self.execute_timed(memory, EstimatedReplayTiming::default())
    }

    fn execute_timed(
        &mut self,
        memory: &dyn AudioMemory,
        mut timing: impl ExecutionTiming,
    ) -> Result<&[f32], RenderFault> {
        let sample_count = self.configuration.sample_count as usize;
        let buffer_count =
            u64::from(self.configuration.mix_buffer_count) + u64::from(VOICE_CHANNELS);
        for index in 0..self.commands.len() {
            let generated = self.commands.get(index);
            if !generated.enabled {
                continue;
            }
            match generated.command {
                Command::DataSource(index) => {
                    let source = self.commands.source(index);
                    let first = (self.configuration.mix_buffer_count as usize
                        + source.output_channel)
                        * sample_count;
                    source.process(
                        memory,
                        &mut self.progress[source.resource],
                        &mut self.scratch,
                        &mut self.mix_buffers[first..first + sample_count],
                        self.configuration.sample_rate,
                    )?;
                }
                Command::PerformanceStart(entry) => {
                    if let Some(performance) = self.commands.performance_mut() {
                        performance.start(entry, timing.elapsed_ns());
                    }
                }
                Command::PerformanceEnd(entry) => {
                    let entry = entry.ok_or(RenderFault::MissingPerformanceEntry)?;
                    if let Some(performance) = self.commands.performance_mut() {
                        performance.end(entry, timing.elapsed_ns());
                    }
                }
                Command::Sink(command) => self.sinks.process(
                    command,
                    &mut Buffers {
                        samples: &mut self.mix_buffers,
                        sample_count,
                        buffer_count,
                    },
                    self.device_channels,
                    memory,
                )?,
                command => command.process(&mut Target {
                    buffers: &mut self.mix_buffers,
                    sample_count,
                    buffer_count,
                    depop: &mut self.depop,
                    progress: &mut self.progress,
                    grouped: self.commands.grouped(),
                    effect_commands: self.commands.effect_commands(),
                    effects: &self.effects,
                    destination_filters: &mut self.destination_filters,
                    memory,
                })?,
            }
            timing.advance(generated.estimate);
        }
        self.sinks.finish();
        Ok(&self.mix_buffers)
    }

    /// PCM the device sinks handed to the output device during the last
    /// quantum, one buffer per device sink command in command order. After a
    /// failed quantum it holds the buffers appended before the fault.
    pub fn device_buffers(&self) -> impl ExactSizeIterator<Item = DeviceBuffer<'_>> {
        self.sinks.device_buffers()
    }

    /// Hands the last quantum's device buffers to `output`, in command order,
    /// if every command of that quantum ran and they were not handed over yet.
    /// A device sink without inputs on a stereo device becomes a quantum of
    /// silence. Appending does not allocate and waits only for other
    /// producers of the same queue, never for the native callback.
    pub fn append_device_output(&mut self, output: &dyn crate::device::RendererOutput) {
        self.sinks
            .append_device_output(output, self.device_channels);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::effect_dsp::test_alloc::counted;
    use crate::renderer::performance::{EntryType, PerformanceManager};
    use crate::renderer::state::RendererState;
    use crate::renderer::update_io::SliceOutput;
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};

    #[test]
    fn performance_samples_enabled_boundaries_without_allocating() {
        let configuration = RendererConfiguration {
            sample_rate: 48000,
            sample_count: 240,
            mix_buffer_count: 1,
            sub_mix_count: 0,
            voice_count: 2,
            sink_count: 1,
            effect_count: 0,
            performance_frame_count: 2,
            voice_drop_enabled: false,
            rendering_device: 0,
            execution_mode: 0,
            splitter_count: 0,
            splitter_destination_count: 0,
            external_context_size: 0,
            revision: RendererConfiguration::BASE_REVISION + (11 << 24),
        };
        let (_, mut dsp) = RendererState::new(
            configuration,
            crate::renderer::RendererPlatform::Switch,
            configuration.work_buffer_size(),
        )
        .unwrap()
        .into_parts();
        let (mut manager, frame) = PerformanceManager::new(configuration).unwrap().unwrap();
        dsp.commands = CommandBuffer::new(
            super::super::estimate::ProcessingTimeEstimator::for_configuration(&configuration),
            Some(frame),
            8,
            0,
            0,
        )
        .unwrap();
        dsp.commands.begin().unwrap();
        let parent = dsp
            .commands
            .start_entry(EntryType::Voice, 0x1001_0000)
            .unwrap();
        let child = dsp
            .commands
            .start_entry(EntryType::Voice, 0x1002_0000)
            .unwrap();
        dsp.commands
            .push_depop(Command::PerformanceStart(parent.unwrap()), false)
            .unwrap();
        dsp.commands
            .push_depop(Command::PerformanceEnd(None), false)
            .unwrap();
        dsp.commands.push_end(child, 0x1002_0000).unwrap();
        dsp.commands.push_end(parent, 0x1001_0000).unwrap();
        let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
        // Independent boundary truncation matters: (42000 - 12999) / 1000
        // would report 29us, whereas the recording has 42us - 12us = 30us.
        struct Samples<'a>(&'a mut std::array::IntoIter<u64, 4>);
        impl ExecutionTiming for Samples<'_> {
            fn elapsed_ns(&mut self) -> u64 {
                self.0.next().expect("unexpected performance clock sample")
            }
        }
        let mut samples = [12999, 19999, 30999, 42000].into_iter();
        dsp.execute_timed(&memory, Samples(&mut samples)).unwrap();
        assert_eq!(samples.next(), None, "an enabled boundary was not sampled");
        manager.tap_frame(dsp.commands.performance_mut().unwrap(), false, 0, 0);
        let mut output = [0; 256];
        manager
            .copy_histories(&mut SliceOutput(&mut output))
            .unwrap();
        let word = |at| i32::from_le_bytes(output[at..at + 4].try_into().unwrap());
        assert_eq!(word(4), 2);
        assert_eq!((word(48), word(52), word(56)), (0x1001_0000, 12, 30));
        assert_eq!((word(72), word(76), word(80)), (0x1002_0000, 19, 11));
        let (result, allocations) = counted(|| dsp.execute(&memory).map(|_| ()));
        result.unwrap();
        assert_eq!(allocations, 0, "normal host timing allocated");

        dsp.commands = CommandBuffer::new(
            super::super::estimate::ProcessingTimeEstimator::for_configuration(&configuration),
            None,
            1,
            0,
            0,
        )
        .unwrap();
        dsp.commands.begin().unwrap();
        // Without metrics, execution must not read the exhausted clock samples.
        dsp.execute_timed(&memory, Samples(&mut samples)).unwrap();
        let (result, allocations) = counted(|| dsp.execute(&memory).map(|_| ()));
        result.unwrap();
        assert_eq!(allocations, 0, "metrics-disabled execution allocated");
    }
}
