use jinnxd_audio::{
    device::{
        DeviceError, DirectOutput, DirectPlaybackProgress, PlaybackControl, PlaybackTicket,
        PreparedDirectBuffer, ProgressWake, RendererOutput,
    },
    native::{NativePlayback, OpenFailure, OpenedOutput, OutputHost, OutputSink},
};
use std::sync::{
    Arc, Mutex, Weak,
    atomic::{AtomicBool, AtomicU32, Ordering},
};

struct State {
    volume: f32,
    paused: bool,
    outputs: Vec<Weak<Output>>,
}
pub(crate) struct AudioControl {
    state: Mutex<State>,
    pub(crate) renderer: Arc<jinnxd_services::audio::renderer::RendererControl>,
}
impl AudioControl {
    pub(crate) fn new(volume: f32) -> Arc<Self> {
        Arc::new(Self {
            renderer: Arc::default(),
            state: Mutex::new(State {
                volume,
                paused: false,
                outputs: Vec::new(),
            }),
        })
    }
    pub(crate) fn volume(&self) -> f32 {
        self.state.lock().unwrap().volume
    }
    pub(crate) fn set_volume(&self, volume: f32) {
        let mut state = self.state.lock().unwrap();
        state.volume = volume.clamp(0.0, 1.0);
        state.outputs.retain(|output| output.strong_count() != 0);
        for output in state.outputs.iter().filter_map(Weak::upgrade) {
            output.native.set_volume(output.volume() * state.volume);
        }
    }
    pub(crate) fn set_paused(&self, paused: bool) {
        self.renderer.set_paused(paused);
        self.set_outputs_paused(paused);
    }
    /// Stops or restarts the started outputs without touching the audio
    /// renderer's pause event.
    pub(crate) fn set_outputs_paused(&self, paused: bool) {
        let mut state = self.state.lock().unwrap();
        state.paused = paused;
        // Queue start/stop does not call the progress callback. Serialize it
        // with guest starts so a late start cannot overtake a session pause.
        for output in state.outputs.iter().filter_map(Weak::upgrade) {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "a failed start or stop leaves the output as it was, and a session pause has no failure to report"
            )]
            let _ = if paused {
                output.native.stop()
            } else if output.started.load(Ordering::Acquire) {
                output.native.start()
            } else {
                Ok(())
            };
        }
    }
    pub(crate) fn bind_renderer(
        &self,
        settings: &mut jinnxd_services::sdk::AudioSettings,
        clock: Arc<crate::clock::GuestClock>,
    ) {
        settings.renderer_control = self.renderer.clone();
        settings.renderer_ticks =
            Arc::new(move || jinnxd_cpu::guest::SystemRegisterSource::counter(&*clock));
    }

    fn open(
        self: &Arc<Self>,
        backend: crate::AudioBackend,
        channels: u32,
    ) -> Result<Arc<Output>, DeviceError> {
        let native = if backend == crate::AudioBackend::Dummy {
            NativePlayback::open_with(Arc::new(Dummy), channels, 4800)
        } else {
            NativePlayback::open(channels, 4800)
        }?;
        let output = Arc::new(Output {
            native,
            master: self.clone(),
            volume: AtomicU32::new(1.0f32.to_bits()),
            started: AtomicBool::new(false),
        });
        self.state
            .lock()
            .unwrap()
            .outputs
            .push(Arc::downgrade(&output));
        output.refresh_volume();
        Ok(output)
    }
    pub(crate) fn settings(
        self: &Arc<Self>,
        options: crate::AudioOptions,
        firmware_major: u32,
        target: jinnxd_content::GuestTarget,
    ) -> jinnxd_services::sdk::AudioSettings {
        let renderer = self.clone();
        let direct = self.clone();
        jinnxd_services::sdk::AudioSettings {
            firmware_major,
            target,
            renderer_control: self.renderer.clone(),
            renderer_ticks: jinnxd_services::audio::renderer::monotonic_renderer_ticks(target),
            layout: if options.backend == crate::AudioBackend::Dummy {
                jinnxd_audio::renderer::DeviceChannels::Stereo
            } else {
                jinnxd_audio::native::host_layout()
            },
            renderer_output: Arc::new(move |channels| {
                renderer
                    .open(options.backend, channels)
                    .map(|output| output as Arc<dyn RendererOutput>)
            }),
            direct_output: Arc::new(move |channels| {
                direct
                    .open(options.backend, channels)
                    .map(|output| output as Arc<dyn DirectOutput>)
            }),
        }
    }
}
struct Output {
    native: Arc<NativePlayback>,
    master: Arc<AudioControl>,
    volume: AtomicU32,
    started: AtomicBool,
}
impl Output {
    fn refresh_volume(&self) {
        let state = self.master.state.lock().unwrap();
        self.native.set_volume(self.volume() * state.volume);
    }
}
impl PlaybackControl for Output {
    fn channel_count(&self) -> u32 {
        self.native.channel_count()
    }
    fn start(&self) -> Result<(), DeviceError> {
        let state = self.master.state.lock().unwrap();
        self.started.store(true, Ordering::Release);
        if state.paused {
            Ok(())
        } else {
            self.native.start()
        }
    }
    fn close(&self) {
        self.started.store(false, Ordering::Release);
        self.native.close();
    }
}
impl RendererOutput for Output {
    fn append_quantum(&self, samples: &[i16], channels: u32) {
        self.native.append_quantum(samples, channels);
    }
}
impl DirectOutput for Output {
    fn append_pcm16(&self, samples: &[i16], channels: u32) -> Result<PlaybackTicket, DeviceError> {
        self.native.append_pcm16(samples, channels)
    }
    fn prepare_direct_buffer(
        &self,
        address: u64,
        frames: u64,
    ) -> Result<PreparedDirectBuffer, DeviceError> {
        self.native.prepare_direct_buffer(address, frames)
    }
    fn publish_direct_buffer(&self, buffer: PreparedDirectBuffer) -> Result<(), DeviceError> {
        self.native.publish_direct_buffer(buffer)
    }
    fn direct_progress(&self) -> DirectPlaybackProgress {
        self.native.direct_progress()
    }
    fn refill_frames(&self, reserve: u64) -> u64 {
        self.native.refill_frames(reserve)
    }
    fn wake_on_progress(&self, wake: ProgressWake) {
        self.native.wake_on_progress(wake);
    }
    fn stop(&self) -> Result<(), DeviceError> {
        let _state = self.master.state.lock().unwrap();
        self.started.store(false, Ordering::Release);
        self.native.stop()
    }
    fn volume(&self) -> f32 {
        f32::from_bits(self.volume.load(Ordering::Acquire))
    }
    fn set_volume(&self, volume: f32) {
        let state = self.master.state.lock().unwrap();
        self.volume.store(volume.to_bits(), Ordering::Release);
        self.native.set_volume(volume * state.volume);
    }
    fn status(&self) -> Result<(), DeviceError> {
        self.native.status()
    }
}
struct Dummy;
impl OutputHost for Dummy {
    fn open_default(&self, _: u32, _: OutputSink) -> Result<OpenedOutput, OpenFailure> {
        Err(OpenFailure::Disabled)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Barrier, Condvar};
    #[derive(Default)]
    struct CallbackHost {
        sink: Mutex<Option<OutputSink>>,
        ready: Condvar,
    }
    impl OutputHost for CallbackHost {
        fn open_default(&self, _: u32, sink: OutputSink) -> Result<OpenedOutput, OpenFailure> {
            *self.sink.lock().unwrap() = Some(sink);
            self.ready.notify_all();
            Ok(OpenedOutput {
                channels: 1,
                stream: Box::new(()),
            })
        }
    }
    #[test]
    fn provider_settings_bind_to_session_pause_and_guest_clock() {
        use jinnxd_cpu::guest::SystemRegisterSource;
        let audio = AudioControl::new(1.0);
        let clock = Arc::new(crate::clock::GuestClock::new(19_200_000));
        clock.set_scalar(0);
        let frozen = clock.counter();
        let mut settings = jinnxd_services::sdk::AudioSettings::native(20);
        let provider_control = settings.renderer_control.clone();
        audio.bind_renderer(&mut settings, clock.clone());
        assert!(Arc::ptr_eq(&settings.renderer_control, &audio.renderer));
        assert!(!Arc::ptr_eq(&settings.renderer_control, &provider_control));
        assert_eq!((settings.renderer_ticks)(), frozen);
        audio.set_paused(true);
        clock.set_paused(true);
        clock.set_scalar(200);
        assert_eq!((settings.renderer_ticks)(), frozen);
        clock.set_paused(false);
        audio.set_paused(false);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while (settings.renderer_ticks)() == frozen {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        clock.set_paused(true);
        assert_eq!((settings.renderer_ticks)(), clock.counter());
    }
    #[test]
    fn concurrent_pause_and_start_preserve_pcm_and_guest_volume() {
        let host = Arc::new(CallbackHost::default());
        let native = NativePlayback::open_with(host.clone(), 1, 32).unwrap();
        let mut sink = host.sink.lock().unwrap();
        while sink.is_none() {
            sink = host.ready.wait(sink).unwrap();
        }
        let sink = sink.as_ref().unwrap().clone();
        let master = AudioControl::new(0.5);
        let output = Arc::new(Output {
            native,
            master: master.clone(),
            volume: AtomicU32::new(1.0f32.to_bits()),
            started: AtomicBool::new(false),
        });
        master
            .state
            .lock()
            .unwrap()
            .outputs
            .push(Arc::downgrade(&output));
        output.set_volume(0.5);
        output.append_pcm16(&[10_000; 4], 1).unwrap();
        let barrier = Arc::new(Barrier::new(3));
        std::thread::scope(|scope| {
            let start = barrier.clone();
            let pause = barrier.clone();
            let start_output = output.clone();
            let pause_master = master.clone();
            scope.spawn(move || {
                start.wait();
                start_output.start().unwrap();
            });
            scope.spawn(move || {
                pause.wait();
                pause_master.set_paused(true);
            });
            barrier.wait();
        });
        let mut pcm = [1i16; 2];
        sink.render(&mut pcm, 1);
        assert_eq!(pcm, [0; 2]);
        assert_eq!(output.native.consumed_frames(), 0);
        assert_eq!(output.volume(), 0.5);
        master.set_paused(false);
        sink.render(&mut pcm, 1);
        assert_eq!(pcm, [2500; 2]);
        assert_eq!(output.native.consumed_frames(), 2);
        output.stop().unwrap();
        master.set_paused(true);
        master.set_paused(false);
        sink.render(&mut pcm, 1);
        assert_eq!(pcm, [0; 2]);
        assert_eq!(output.native.consumed_frames(), 2);
        output.close();
    }
}
