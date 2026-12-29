//! Native host playback through CPAL's ALSA and WASAPI backends.
//!
//! Each output follows the host's default device. A supervisor thread drops a
//! failed stream, consumes the queue at the output rate while no device is
//! open, and reopens the current default, so the guest sees playback advance
//! in real time without errors. The guest-visible queue, its played counts and
//! published buffers are retained.
use crate::device::{
    DeviceError, DirectOutput, DirectPlaybackProgress, OutputSample, PcmPlaybackQueue,
    PlaybackConsumer, PlaybackControl, PlaybackTicket, PreparedDirectBuffer, ProgressWake,
    RendererOutput,
};
use crate::renderer::DeviceChannels;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::any::Any;
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    mpsc::sync_channel,
};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

const SAMPLE_RATE: u64 = 48_000;
/// Detached consumption granularity, one 240-frame renderer quantum.
const DETACHED_TICK: Duration = Duration::from_millis(5);
/// Most frames consumed per detached wake-up. Debt beyond it is dropped, so
/// after a late wake-up detached consumption catches up by at most this and
/// otherwise falls behind the clock; it never runs ahead of it.
const DETACHED_MAX_FRAMES: usize = 480;
/// Minimum spacing of reopen attempts. Each failed attempt doubles the wait up
/// to `MAX_REOPEN_INTERVAL`, limiting backend error output while no device
/// exists; an opened stream resets it.
const REOPEN_INTERVAL: Duration = Duration::from_millis(500);
const MAX_REOPEN_INTERVAL: Duration = Duration::from_secs(4);
const NO_ROUTE: u32 = 0;

#[cfg(target_os = "linux")]
mod pulse;

/// Stream notifications from a native backend's error callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamEvent {
    /// The stream keeps running, such as after an underrun.
    Recovered,
    /// The stream stopped or its device disappeared; it must be rebuilt.
    Lost,
}

struct Link {
    consumer: Mutex<Option<PlaybackConsumer>>,
    generation: AtomicU64,
    lost: AtomicBool,
    closing: AtomicBool,
    route_channels: AtomicU32,
    reopens: AtomicU64,
    recovered_errors: AtomicU64,
    latency_ns: AtomicU64,
    supervisor: OnceLock<Thread>,
}
impl Link {
    fn wake(&self) {
        if let Some(thread) = self.supervisor.get() {
            thread.unpark();
        }
    }
}

/// Callback-side handle for one opened stream. Rendering and reporting never
/// block or allocate. A sink from a replaced stream renders silence and its
/// reports are ignored.
#[derive(Clone)]
pub struct OutputSink {
    link: Arc<Link>,
    generation: u64,
}
impl OutputSink {
    fn current(&self) -> bool {
        self.link.generation.load(Ordering::Acquire) == self.generation
    }
    pub fn render<T: OutputSample>(&self, output: &mut [T], channels: usize) {
        if self.current()
            && let Ok(mut consumer) = self.link.consumer.try_lock()
            && let Some(consumer) = consumer.as_mut()
        {
            consumer.render(output, channels);
            return;
        }
        output.fill(T::SILENCE);
    }
    pub fn report(&self, event: StreamEvent) {
        match event {
            StreamEvent::Recovered => {
                self.link.recovered_errors.fetch_add(1, Ordering::Relaxed);
            }
            StreamEvent::Lost if self.current() => {
                self.link.lost.store(true, Ordering::Release);
                self.link.wake();
            }
            StreamEvent::Lost => {}
        }
    }
    pub fn record_latency(&self, latency: Duration) {
        self.link.latency_ns.store(
            latency.as_nanos().min(u128::from(u64::MAX)) as u64,
            Ordering::Relaxed,
        );
    }
}

/// A started native stream. Dropping `stream` must stop its callbacks before
/// returning.
pub struct OpenedOutput {
    pub channels: u32,
    pub stream: Box<dyn Any>,
}

/// Opens the host's current default output. Called only on the output's
/// supervisor thread, which also drops the returned stream.
pub trait OutputHost: Send + Sync + 'static {
    fn open_default(
        &self,
        preferred_channels: u32,
        sink: OutputSink,
    ) -> Result<OpenedOutput, OpenFailure>;
}

pub struct NativePlayback {
    queue: Arc<PcmPlaybackQueue>,
    link: Arc<Link>,
    supervisor: Mutex<Option<JoinHandle<()>>>,
}

impl NativePlayback {
    pub fn open(requested_channels: u32, capacity_frames: usize) -> Result<Arc<Self>, DeviceError> {
        Self::open_with(Arc::new(CpalHost), requested_channels, capacity_frames)
    }
    /// The queue takes the requested channel count, the guest's layout. The
    /// callback remixes onto whatever device is open. Missing devices are not
    /// errors.
    pub fn open_with(
        host: Arc<dyn OutputHost>,
        requested_channels: u32,
        capacity_frames: usize,
    ) -> Result<Arc<Self>, DeviceError> {
        if !matches!(requested_channels, 1 | 2 | 6) {
            return Err(DeviceError::InvalidChannels);
        }
        let link = Arc::new(Link {
            consumer: Mutex::new(None),
            generation: AtomicU64::new(0),
            lost: AtomicBool::new(false),
            closing: AtomicBool::new(false),
            route_channels: AtomicU32::new(NO_ROUTE),
            reopens: AtomicU64::new(0),
            recovered_errors: AtomicU64::new(0),
            latency_ns: AtomicU64::new(0),
            supervisor: OnceLock::new(),
        });
        let (ready, opened) = sync_channel(1);
        let supervised = link.clone();
        let supervisor = std::thread::Builder::new()
            .name("audio-output-supervisor".into())
            .spawn(move || {
                let _ = supervised.supervisor.set(std::thread::current());
                let mut failing = false;
                let mut stream = open_stream(&*host, &supervised, requested_channels, &mut failing);
                let channels = requested_channels;
                let (queue, consumer) = match PcmPlaybackQueue::new(channels, capacity_frames) {
                    Ok(queue) => queue,
                    Err(error) => {
                        drop(stream.take());
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                *supervised.consumer.lock().unwrap() = Some(consumer);
                if ready.send(Ok(queue)).is_ok() {
                    supervise(&*host, &supervised, channels, stream, failing);
                }
            })
            .map_err(|_| DeviceError::SupervisorFailed)?;
        match opened.recv() {
            Ok(Ok(queue)) => Ok(Arc::new(Self {
                queue,
                link,
                supervisor: Mutex::new(Some(supervisor)),
            })),
            Ok(Err(error)) => {
                let _ = supervisor.join();
                Err(error)
            }
            Err(_) => {
                let _ = supervisor.join();
                Err(DeviceError::SupervisorFailed)
            }
        }
    }
    /// Channel count of the open native stream, or `None` while detached.
    pub fn route(&self) -> Option<u32> {
        match self.link.route_channels.load(Ordering::Acquire) {
            NO_ROUTE => None,
            channels => Some(channels),
        }
    }
    /// Successful stream rebuilds after loss or a missing device at open.
    pub fn reopens(&self) -> u64 {
        self.link.reopens.load(Ordering::Relaxed)
    }
    pub fn latency(&self) -> Duration {
        Duration::from_nanos(self.link.latency_ns.load(Ordering::Relaxed))
    }
    pub fn recovered_errors(&self) -> u64 {
        self.link.recovered_errors.load(Ordering::Relaxed)
    }
    pub fn underrun_frames(&self) -> u64 {
        self.queue.underrun_frames()
    }
    pub fn dropped_frames(&self) -> u64 {
        self.queue.dropped_frames()
    }
    pub fn consumed_frames(&self) -> u64 {
        self.queue.consumed_frames()
    }
}

fn open_stream(
    host: &dyn OutputHost,
    link: &Arc<Link>,
    channels: u32,
    failing: &mut bool,
) -> Option<OpenedOutput> {
    // A new generation retires callbacks and reports of the previous stream.
    let generation = link.generation.fetch_add(1, Ordering::AcqRel) + 1;
    link.lost.store(false, Ordering::Release);
    let opened = match host.open_default(
        channels,
        OutputSink {
            link: link.clone(),
            generation,
        },
    ) {
        Ok(opened) => {
            *failing = false;
            opened
        }
        Err(OpenFailure::Disabled) => return None,
        Err(failure) => {
            // Repeated failures follow the supervisor's bounded backoff;
            // only the first failure of each spell is a warning.
            if *failing {
                log::debug!(target: "Audio", "Audio output unavailable: {failure}");
            } else {
                log::warn!(target: "Audio", "Audio output unavailable: {failure}");
            }
            *failing = true;
            return None;
        }
    };
    link.route_channels
        .store(opened.channels, Ordering::Release);
    Some(opened)
}

fn supervise(
    host: &dyn OutputHost,
    link: &Arc<Link>,
    channels: u32,
    mut stream: Option<OpenedOutput>,
    mut failing: bool,
) {
    let mut scratch = vec![0i16; DETACHED_MAX_FRAMES * channels as usize];
    let mut detached_since = Instant::now();
    let mut detached_frames = 0u64;
    let mut retry = REOPEN_INTERVAL;
    let mut next_open = Instant::now() + retry;
    while !link.closing.load(Ordering::Acquire) {
        if stream.is_some() {
            if link.lost.load(Ordering::Acquire) {
                link.route_channels.store(NO_ROUTE, Ordering::Release);
                drop(stream.take());
                detached_since = Instant::now();
                detached_frames = 0;
                next_open = next_open.max(Instant::now());
            } else {
                std::thread::park();
            }
            continue;
        }
        let now = Instant::now();
        if now >= next_open {
            stream = open_stream(host, link, channels, &mut failing);
            if stream.is_some() {
                link.reopens.fetch_add(1, Ordering::Relaxed);
                retry = REOPEN_INTERVAL;
                next_open = now + retry;
                continue;
            }
            retry = (retry * 2).min(MAX_REOPEN_INTERVAL);
            next_open = now + retry;
        }
        // Consume at the output rate, discarding samples, so guest buffers
        // keep completing while no device is open.
        let due = (now - detached_since).as_nanos() as u64 * SAMPLE_RATE / 1_000_000_000;
        let frames = due
            .saturating_sub(detached_frames)
            .min(DETACHED_MAX_FRAMES as u64);
        if frames != 0
            && let Some(consumer) = link.consumer.lock().unwrap().as_mut()
        {
            consumer.render(
                &mut scratch[..frames as usize * channels as usize],
                channels as usize,
            );
        }
        // A device does not replay periods it missed while the supervisor
        // was not running.
        detached_frames = due;
        std::thread::park_timeout(DETACHED_TICK);
    }
    link.route_channels.store(NO_ROUTE, Ordering::Release);
    drop(stream);
}

impl PlaybackControl for NativePlayback {
    fn channel_count(&self) -> u32 {
        self.queue.channel_count()
    }
    fn start(&self) -> Result<(), DeviceError> {
        self.queue.start()
    }
    fn close(&self) {
        self.queue.close();
        self.link.closing.store(true, Ordering::Release);
        self.link.wake();
        if let Some(supervisor) = self.supervisor.lock().unwrap().take() {
            let _ = supervisor.join();
        }
    }
}
impl RendererOutput for NativePlayback {
    fn append_quantum(&self, samples: &[i16], channels: u32) {
        self.queue.append_quantum(samples, channels);
    }
}
impl DirectOutput for NativePlayback {
    fn append_pcm16(&self, samples: &[i16], channels: u32) -> Result<PlaybackTicket, DeviceError> {
        self.queue.append_pcm16(samples, channels)
    }
    fn prepare_direct_buffer(
        &self,
        address: u64,
        frames: u64,
    ) -> Result<PreparedDirectBuffer, DeviceError> {
        self.queue.prepare_direct_buffer(address, frames)
    }
    fn publish_direct_buffer(&self, prepared: PreparedDirectBuffer) -> Result<(), DeviceError> {
        self.queue.publish_direct_buffer(prepared)
    }
    fn direct_progress(&self) -> DirectPlaybackProgress {
        self.queue.direct_progress()
    }
    fn refill_frames(&self, reserve: u64) -> u64 {
        self.queue.refill_frames(reserve)
    }
    fn wake_on_progress(&self, wake: ProgressWake) {
        self.queue.wake_on_progress(wake);
    }
    fn stop(&self) -> Result<(), DeviceError> {
        self.queue.stop()
    }
    fn volume(&self) -> f32 {
        self.queue.volume()
    }
    fn set_volume(&self, volume: f32) {
        self.queue.set_volume(volume);
    }
    fn status(&self) -> Result<(), DeviceError> {
        self.queue.status()
    }
}
impl Drop for NativePlayback {
    fn drop(&mut self) {
        self.close();
    }
}

/// The host layout: renderer outputs open with its channel count, renderer
/// sessions mix for it, and the audio device service reports it as the active
/// channel count. It is surround when the default output has at least six
/// channels or cannot be queried, and stereo otherwise.
///
/// On Linux the sound server's default sink decides, because CPAL's ALSA
/// backend prefers a stereo configuration whenever the device offers one and
/// so hides a 5.1 sink. Without a server answer, and on Windows, the default
/// output's preferred CPAL configuration decides; WASAPI reports the device
/// mix format.
///
/// `AudioSettings::native` in the services crate calls this once when the
/// audio user process starts, for the renderer runtime and the virtual
/// devices. Later default-device changes keep the layout; output callbacks
/// remix for the replacement device.
pub fn host_layout() -> DeviceChannels {
    layout_for(server_default_sink(), default_output_channels)
}

/// A sound server's answer for its default sink. Only Linux queries a server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    all(not(target_os = "linux"), not(test)),
    expect(
        dead_code,
        reason = "only the Linux PulseAudio query constructs server sink answers outside tests"
    )
)]
enum ServerSink {
    Channels(u32),
    /// The server has no default sink.
    Missing,
}

/// Applies the layout rule to the server's default sink or, without a server
/// answer, to the default output device. A missing sink or device is a failed
/// query and means surround.
fn layout_for(
    server: Option<ServerSink>,
    device_channels: impl FnOnce() -> Option<u32>,
) -> DeviceChannels {
    let channels = match server {
        Some(ServerSink::Channels(channels)) => Some(channels),
        Some(ServerSink::Missing) => None,
        None => device_channels(),
    };
    match channels {
        Some(channels) if channels < 6 => DeviceChannels::Stereo,
        _ => DeviceChannels::Surround,
    }
}

fn server_default_sink() -> Option<ServerSink> {
    #[cfg(target_os = "linux")]
    return pulse::default_sink();
    #[cfg(not(target_os = "linux"))]
    None
}

fn default_output_channels() -> Option<u32> {
    cpal::default_host()
        .default_output_device()
        .and_then(|device| device.default_output_config().ok())
        .map(|config| u32::from(config.channels()))
}

/// CPAL's default host: ALSA on Linux, WASAPI on Windows.
struct CpalHost;

fn stream_event(kind: cpal::ErrorKind) -> StreamEvent {
    match kind {
        cpal::ErrorKind::Xrun
        | cpal::ErrorKind::DeviceChanged
        | cpal::ErrorKind::RealtimeDenied => StreamEvent::Recovered,
        // ALSA ends its worker on DeviceNotAvailable; WASAPI ends it on any
        // error, including StreamInvalidated after a default-device change.
        _ => StreamEvent::Lost,
    }
}

fn choose_config(
    requested_channels: u32,
    configs: impl Iterator<Item = cpal::SupportedStreamConfigRange>,
) -> Option<cpal::SupportedStreamConfig> {
    configs
        .filter(|range| {
            range.channels() != 0
                && range.min_sample_rate() <= 48_000
                && range.max_sample_rate() >= 48_000
                && matches!(
                    range.sample_format(),
                    cpal::SampleFormat::I16 | cpal::SampleFormat::F32 | cpal::SampleFormat::U16
                )
        })
        .min_by_key(|range| {
            // Any layout plays: the callback fills stereo or 5.1 into the
            // leading channels, or down-mixes for fewer.
            let channels = u32::from(range.channels());
            let channel_rank = if channels == requested_channels {
                0
            } else if channels == 2 {
                1
            } else if channels == 6 {
                2
            } else {
                3
            };
            let format_rank = match range.sample_format() {
                cpal::SampleFormat::I16 => 0,
                cpal::SampleFormat::F32 => 1,
                _ => 2,
            };
            (channel_rank, format_rank)
        })
        .map(|range| range.with_sample_rate(48_000))
}

fn build_stream<T: cpal::SizedSample + OutputSample>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    sink: OutputSink,
) -> Result<cpal::Stream, cpal::Error> {
    let channels = usize::from(config.channels);
    let errors = sink.clone();
    device.build_output_stream(
        config,
        move |data: &mut [T], info: &cpal::OutputCallbackInfo| {
            let timestamp = info.timestamp();
            sink.record_latency(timestamp.playback.duration_since(timestamp.callback));
            sink.render(data, channels);
        },
        move |error: cpal::Error| errors.report(stream_event(error.kind())),
        Some(Duration::from_secs(2)),
    )
}

/// Why the host could not open its default output.
#[derive(Debug)]
pub enum OpenFailure {
    /// Host output is deliberately disabled; playback advances while detached.
    Disabled,
    NoDevice,
    /// The device offers no 48 kHz configuration in a format the callback
    /// writes.
    NoConfiguration,
    /// A CPAL call failed; the step names it.
    Backend(&'static str, cpal::Error),
}

impl std::fmt::Display for OpenFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disabled => write!(f, "host output is disabled"),
            Self::NoDevice => write!(f, "no default output device"),
            Self::NoConfiguration => {
                write!(f, "the default output device has no 48 kHz configuration")
            }
            Self::Backend(step, error) => write!(f, "{step}: {error}"),
        }
    }
}

impl std::error::Error for OpenFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Backend(_, error) => Some(error),
            Self::Disabled | Self::NoDevice | Self::NoConfiguration => None,
        }
    }
}

impl CpalHost {
    fn open(preferred_channels: u32, sink: OutputSink) -> Result<OpenedOutput, OpenFailure> {
        let host = cpal::default_host();
        let device = host.default_output_device().ok_or(OpenFailure::NoDevice)?;
        let selected = choose_config(
            preferred_channels,
            device
                .supported_output_configs()
                .map_err(|error| OpenFailure::Backend("listing configurations", error))?,
        )
        .ok_or(OpenFailure::NoConfiguration)?;
        // The device selects the period; CPAL's ALSA backend uses two periods
        // for its buffer. A fixed 240-frame period gives a 10 ms buffer,
        // shorter than one 1024-frame PipeWire graph cycle, causing underruns
        // and clicks each cycle, and under CPU load at any graph size.
        let config = selected.config();
        let channels = u32::from(config.channels);
        let stream = match selected.sample_format() {
            cpal::SampleFormat::I16 => build_stream::<i16>(&device, config, sink),
            cpal::SampleFormat::F32 => build_stream::<f32>(&device, config, sink),
            cpal::SampleFormat::U16 => build_stream::<u16>(&device, config, sink),
            _ => unreachable!("configuration filter accepts only implemented formats"),
        }
        .map_err(|error| OpenFailure::Backend("creating the stream", error))?;
        // Keep the native callback alive while stopped, writing silence. Some
        // ALSA devices cannot pause; the software gate preserves queued samples.
        stream
            .play()
            .map_err(|error| OpenFailure::Backend("starting the stream", error))?;
        let name = device.description().map_or_else(
            |_| "unnamed device".into(),
            |description| description.name().to_owned(),
        );
        let period = stream
            .buffer_size()
            .map_or_else(|_| "unknown".into(), |frames| frames.to_string());
        log::info!(
            target: "Audio",
            "Audio output opened: {} device \"{name}\", {} Hz, {channels} channels, {:?}, period {period} frames",
            host.id(),
            selected.sample_rate(),
            selected.sample_format(),
        );
        Ok(OpenedOutput {
            channels,
            stream: Box::new(stream),
        })
    }
}

impl OutputHost for CpalHost {
    fn open_default(
        &self,
        preferred_channels: u32,
        sink: OutputSink,
    ) -> Result<OpenedOutput, OpenFailure> {
        Self::open(preferred_channels, sink)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cpal::{SampleFormat, SupportedBufferSize, SupportedStreamConfigRange};
    #[test]
    fn native_config_preserves_rate_and_prefers_requested_channels() {
        let configs = [
            SupportedStreamConfigRange::new(
                6,
                44_100,
                44_100,
                SupportedBufferSize::Unknown,
                SampleFormat::I16,
            ),
            SupportedStreamConfigRange::new(
                2,
                48_000,
                48_000,
                SupportedBufferSize::Unknown,
                SampleFormat::F32,
            ),
            SupportedStreamConfigRange::new(
                6,
                48_000,
                96_000,
                SupportedBufferSize::Range {
                    min: 128,
                    max: 1024,
                },
                SampleFormat::I16,
            ),
        ];
        let surround = choose_config(6, configs.into_iter()).unwrap();
        assert_eq!(surround.channels(), 6);
        assert_eq!(surround.sample_rate(), 48_000);
        assert_eq!(surround.sample_format(), SampleFormat::I16);
        let stereo = choose_config(2, configs.into_iter()).unwrap();
        assert_eq!(stereo.channels(), 2);
        assert_eq!(stereo.sample_format(), SampleFormat::F32);
        assert!(choose_config(2, configs[..1].iter().copied()).is_none());
        // Devices offering only other layouts still open.
        for channels in [4, 8] {
            let only = SupportedStreamConfigRange::new(
                channels,
                48_000,
                48_000,
                SupportedBufferSize::Unknown,
                SampleFormat::F32,
            );
            let selected = choose_config(2, std::iter::once(only)).unwrap();
            assert_eq!(selected.channels(), channels);
        }
    }

    #[test]
    fn host_layout_takes_the_server_sink_then_the_device() {
        use DeviceChannels::{Stereo, Surround};
        use ServerSink::{Channels, Missing};
        let unused = || panic!("the server answered");
        assert_eq!(layout_for(Some(Channels(2)), unused), Stereo);
        assert_eq!(layout_for(Some(Channels(5)), unused), Stereo);
        assert_eq!(layout_for(Some(Channels(6)), unused), Surround);
        assert_eq!(layout_for(Some(Channels(8)), unused), Surround);
        // A 5.1 sink is surround even where the ALSA device prefers stereo.
        assert_eq!(layout_for(Some(Channels(6)), || Some(2)), Surround);
        // A server without a default sink fails the query.
        assert_eq!(layout_for(Some(Missing), unused), Surround);
        // Without a server answer the device decides.
        assert_eq!(layout_for(None, || Some(2)), Stereo);
        assert_eq!(layout_for(None, || Some(6)), Surround);
        // A failed device query means surround.
        assert_eq!(layout_for(None, || None), Surround);
    }

    #[test]
    #[ignore = "queries the host's sound server and default output device"]
    fn print_host_layout() {
        println!("server default sink: {:?}", server_default_sink());
        println!(
            "default output device channels: {:?}",
            default_output_channels()
        );
        println!("host layout: {:?}", host_layout());
    }
}
