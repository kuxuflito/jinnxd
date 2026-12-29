//! Switch 2 audio streams: rings of PCM frames in guest memory that the
//! sound mixer (`audsmx:u`) creates and the device manager (`auddmg:u`)
//! attaches to an output.
//!
//! The guest writes frames and its write index; the server takes frames from
//! its read index and publishes that index as it takes them. While a stream
//! plays, a worker thread wakes every audio frame period and moves frames from
//! each attached ring to a host output, which it keeps filled past the host
//! device's period. A ring that runs dry moves nothing, and the output plays
//! silence once its queue is empty.
use super::{event::AudioEvent, manager::DirectOpener, wire};
use jinnxd_audio::device::{DeviceError, DirectOutput};
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::{RetainedProcessMemory, service_host::HostedServer};
use jinnxd_memory::{GuestMemory, GuestMemoryError};
use std::{
    sync::{Arc, Mutex},
    thread::{JoinHandle, Thread},
    time::Duration,
};

/// The server's read index: a u32 frame index modulo the ring's slot count.
const READ_INDEX_OFFSET: u64 = 0x44;
/// The guest's write index, in the same units.
const WRITE_INDEX_OFFSET: u64 = 0x1004;
/// The first frame of a ring opened without the timestamp table.
const DATA_OFFSET: u64 = 0x1040;
/// Ring buffers start and end on 4 KiB pages.
const PAGE_SIZE: u64 = 0x1000;
/// The worker's wake-up interval while a stream plays: the audio frame period.
const TICK: Duration = Duration::from_millis(5);
/// Frames converted at once: one audio frame period at 48 kHz.
const CHUNK_FRAMES: u32 = 240;
/// Frames the output queue holds beyond the host device's period. They cover
/// a late worker tick and the guest's time to refill its ring.
const RESERVE_FRAMES: u32 = 3 * CHUNK_FRAMES;
/// The one sample rate the outputs play.
pub(super) const SAMPLE_RATE: u32 = 48_000;
/// Data event mode 2: signal when the ring's free frames reach the threshold.
const DATA_EVENT_FREE_FRAMES: u32 = 2;
/// The largest gain `SetStreamGain` accepts.
const MAX_GAIN: f32 = 128.0;

/// The output latency the device profile reports, in nanoseconds: the reserve.
/// The host device's period comes on top and is not reported.
pub(super) const OUTPUT_LATENCY_NS: u64 =
    RESERVE_FRAMES as u64 * 1_000_000_000 / SAMPLE_RATE as u64;

/// Whether a stream buffer starts and ends on pages and holds at least one.
pub(super) fn is_page_range(buffer: u64, size: u64) -> bool {
    buffer != 0
        && size != 0
        && buffer.is_multiple_of(PAGE_SIZE)
        && size.is_multiple_of(PAGE_SIZE)
        && buffer.checked_add(size).is_some()
}

/// A ring's sample format (`nn::audio::SampleFormat`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SampleFormat {
    /// 2: signed 16-bit PCM.
    Int16,
    /// 5: 32-bit float PCM.
    Float,
}

impl SampleFormat {
    fn from_wire(value: u32) -> Option<Self> {
        match value {
            2 => Some(Self::Int16),
            5 => Some(Self::Float),
            _ => None,
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::Int16 => 2,
            Self::Float => 4,
        }
    }
}

/// `nn::audio::StreamFormat`: `{u32 sample format, u32 channels, u32 rate}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StreamFormat {
    pub sample: SampleFormat,
    pub channels: u32,
}

impl StreamFormat {
    pub(super) const WIRE_SIZE: usize = 12;

    /// The format if an output plays it: 16-bit or float PCM with one, two
    /// or six channels at 48 kHz.
    pub(super) fn supported(bytes: &[u8]) -> Option<Self> {
        let word = |index: usize| {
            bytes
                .get(index * 4..index * 4 + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        };
        let sample = SampleFormat::from_wire(word(0)?)?;
        let channels = word(1)?;
        (matches!(channels, 1 | 2 | 6) && word(2)? == SAMPLE_RATE)
            .then_some(Self { sample, channels })
    }

    fn frame_bytes(self) -> usize {
        self.sample.bytes() * self.channels as usize
    }
}

/// A stream request the server refuses.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum StreamError {
    /// The stream is not in the state the request needs.
    InvalidState,
    /// A format, open option or data event mode the server does not play.
    Unsupported,
    /// A ring too small for its frames, or not on whole pages.
    InvalidBuffer,
    /// A gain outside 0 to `MAX_GAIN`.
    InvalidGain,
    /// No stream has the id.
    NotFound,
}

/// The ring's shape, fixed by `OpenStream`.
#[derive(Clone, Copy)]
struct Ring {
    format: StreamFormat,
    /// Frames plus one: a full ring keeps one slot empty.
    slots: u32,
}

impl Ring {
    fn data_address(self, buffer: u64, slot: u32) -> u64 {
        buffer + DATA_OFFSET + u64::from(slot) * self.format.frame_bytes() as u64
    }
}

/// An attached stream's output and its conversion buffers, one chunk each.
struct Playback {
    device: Arc<dyn DirectOutput>,
    raw: Vec<u8>,
    samples: Vec<i16>,
}

struct StreamState {
    ring: Option<Ring>,
    /// The read index the server last published.
    read: u32,
    playback: Option<Playback>,
    /// The free frames that signal the data event, while it is acquired.
    data_threshold: Option<u32>,
    /// The gain `SetStreamGain` set, applied to the output while attached.
    gain: f32,
    /// The ring went bad while playing; the stream plays no more.
    faulted: bool,
    closed: bool,
}

impl Default for StreamState {
    fn default() -> Self {
        Self {
            ring: None,
            read: 0,
            playback: None,
            data_threshold: None,
            gain: 1.0,
            faulted: false,
            closed: false,
        }
    }
}

/// The state `GetStreamState` reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum StreamStatus {
    /// Created and not open, closed, or stopped by a bad ring.
    Idle = 0,
    /// Open and not attached to an output.
    Open = 1,
    /// Attached to an output and playing.
    Playing = 2,
}

/// One sound mixer stream.
pub(super) struct Stream {
    id: u32,
    buffer: u64,
    size: u64,
    memory: RetainedProcessMemory,
    data_event: Arc<AudioEvent>,
    /// Signalled whenever `GetStreamState`'s answer may have changed.
    state_event: Arc<AudioEvent>,
    state: Mutex<StreamState>,
}

impl Stream {
    pub(super) fn id(&self) -> u32 {
        self.id
    }

    /// Fixes the ring's format and capacity and resets its read index.
    pub(super) fn open(
        &self,
        format: StreamFormat,
        frames: i32,
        prefill: i32,
        options: u32,
    ) -> Result<(), StreamError> {
        let mut state = self.state.lock().unwrap();
        if state.closed || state.ring.is_some() {
            return Err(StreamError::InvalidState);
        }
        // Prefill and the timestamp table (option bit 0) change the ring
        // layout; Mario Kart World uses neither.
        if prefill != 0 || options != 0 {
            return Err(StreamError::Unsupported);
        }
        let frames = u32::try_from(frames)
            .ok()
            .filter(|&frames| frames > 0)
            .ok_or(StreamError::InvalidBuffer)?;
        let slots = frames.checked_add(1).ok_or(StreamError::InvalidBuffer)?;
        let data = (u64::from(slots) * format.frame_bytes() as u64).next_multiple_of(64);
        let required = (DATA_OFFSET + data).next_multiple_of(PAGE_SIZE);
        if required > self.size {
            return Err(StreamError::InvalidBuffer);
        }
        self.memory
            .write(self.buffer + READ_INDEX_OFFSET, &0u32.to_le_bytes())
            .map_err(|_| StreamError::InvalidBuffer)?;
        state.ring = Some(Ring { format, slots });
        state.read = 0;
        self.state_event.writable.signal();
        Ok(())
    }

    /// Stops playback and forgets the ring; the stream cannot reopen.
    pub(super) fn close(&self) {
        let mut state = self.state.lock().unwrap();
        state.closed = true;
        state.ring = None;
        state.data_threshold = None;
        if let Some(playback) = state.playback.take() {
            playback.device.close();
        }
        self.state_event.writable.signal();
    }

    /// The state change event's readable handle.
    pub(super) fn state_event(&self) -> Option<u32> {
        self.state_event.handle()
    }

    /// The data event's readable handle; while the stream plays, every worker
    /// tick that finds `free_frames` or more of the ring free signals it.
    pub(super) fn acquire_data_event(
        &self,
        mode: u32,
        free_frames: i32,
    ) -> Result<u32, StreamError> {
        let mut state = self.state.lock().unwrap();
        let threshold = u32::try_from(free_frames).map_err(|_| StreamError::Unsupported)?;
        if mode != DATA_EVENT_FREE_FRAMES {
            return Err(StreamError::Unsupported);
        }
        if state.closed {
            return Err(StreamError::InvalidState);
        }
        let handle = self.data_event.handle().ok_or(StreamError::InvalidState)?;
        state.data_threshold = Some(threshold);
        if let Some(ring) = state.ring {
            self.notify_free(&state, ring);
        }
        Ok(handle)
    }

    pub(super) fn status(&self) -> StreamStatus {
        let state = self.state.lock().unwrap();
        if state.ring.is_none() || state.faulted {
            StreamStatus::Idle
        } else if state.playback.is_none() {
            StreamStatus::Open
        } else {
            StreamStatus::Playing
        }
    }

    pub(super) fn gain(&self) -> f32 {
        self.state.lock().unwrap().gain
    }

    /// Sets the gain at once; a ramp over time is not played.
    pub(super) fn set_gain(&self, gain: f32, ramp_ns: i64) -> Result<(), StreamError> {
        if ramp_ns != 0 {
            return Err(StreamError::Unsupported);
        }
        if !(0.0..=MAX_GAIN).contains(&gain) {
            return Err(StreamError::InvalidGain);
        }
        let mut state = self.state.lock().unwrap();
        state.gain = gain;
        if let Some(playback) = &state.playback {
            playback.device.set_volume(gain);
        }
        Ok(())
    }

    pub(super) fn release_data_event(&self) {
        self.state.lock().unwrap().data_threshold = None;
    }

    /// Plays the stream on `device`; a stream that already plays keeps its
    /// output and `device` closes.
    fn attach(&self, device: Arc<dyn DirectOutput>) -> Result<(), StreamError> {
        let mut state = self.state.lock().unwrap();
        let Some(ring) = state.ring.filter(|_| !state.closed && !state.faulted) else {
            device.close();
            return Err(StreamError::InvalidState);
        };
        if state.playback.is_some() {
            device.close();
            return Ok(());
        }
        device.set_volume(state.gain);
        if device.start().is_err() {
            device.close();
            return Err(StreamError::InvalidState);
        }
        state.playback = Some(Playback {
            device,
            raw: vec![0; CHUNK_FRAMES as usize * ring.format.frame_bytes()],
            samples: vec![0; CHUNK_FRAMES as usize * ring.format.channels as usize],
        });
        self.state_event.writable.signal();
        Ok(())
    }

    /// Stops playing; an open stream that does not play stays as it is.
    fn detach(&self) -> Result<(), StreamError> {
        let mut state = self.state.lock().unwrap();
        if state.ring.is_none() || state.faulted {
            return Err(StreamError::InvalidState);
        }
        if let Some(playback) = state.playback.take() {
            playback.device.close();
            self.state_event.writable.signal();
        }
        Ok(())
    }

    /// Moves frames from the ring to the output and returns whether the stream
    /// plays. A ring the guest corrupted or unmapped stops playing.
    fn update(&self) -> bool {
        let mut state = self.state.lock().unwrap();
        let Some(ring) = state.ring else { return false };
        if state.playback.is_none() {
            return false;
        }
        if let Err(error) = self.pump(&mut state, ring) {
            log::error!(target: "ServiceAudio", "stream {} stopped: {error}", self.id);
            state.faulted = true;
            if let Some(playback) = state.playback.take() {
                playback.device.close();
            }
            self.state_event.writable.signal();
        }
        state.playback.is_some()
    }

    /// Takes the frames the output has room for, as far as the ring holds
    /// them, and publishes the read index past them. The data event signals
    /// even if none moved: a guest that cleared it after a write waits for a
    /// signal, and a dry ring has no later take to send one.
    fn pump(&self, state: &mut StreamState, ring: Ring) -> Result<(), PumpError> {
        let playback = state
            .playback
            .as_mut()
            .expect("pump runs on attached streams");
        let write = self.write_index(ring)?;
        let filled = (write + ring.slots - state.read) % ring.slots;
        let wanted = playback.device.refill_frames(u64::from(RESERVE_FRAMES));
        let mut remaining = u64::from(filled).min(wanted) as u32;
        if remaining != 0 {
            while remaining != 0 {
                let frames = remaining.min(CHUNK_FRAMES);
                self.play(playback, ring, state.read, frames)?;
                state.read = (state.read + frames) % ring.slots;
                remaining -= frames;
            }
            self.memory
                .write(self.buffer + READ_INDEX_OFFSET, &state.read.to_le_bytes())?;
        }
        self.notify_free(state, ring);
        Ok(())
    }

    /// Appends `frames` ring frames from slot `start` to the output, at most
    /// one chunk.
    fn play(
        &self,
        playback: &mut Playback,
        ring: Ring,
        start: u32,
        frames: u32,
    ) -> Result<(), PumpError> {
        let frame_bytes = ring.format.frame_bytes();
        let raw = &mut playback.raw[..frames as usize * frame_bytes];
        let first = frames.min(ring.slots - start) as usize * frame_bytes;
        self.memory
            .read(ring.data_address(self.buffer, start), &mut raw[..first])?;
        self.memory
            .read(ring.data_address(self.buffer, 0), &mut raw[first..])?;
        let samples = &mut playback.samples[..(frames * ring.format.channels) as usize];
        convert(ring.format.sample, raw, samples);
        playback
            .device
            .append_pcm16(samples, ring.format.channels)?;
        Ok(())
    }

    fn write_index(&self, ring: Ring) -> Result<u32, PumpError> {
        let mut bytes = [0; 4];
        self.memory
            .read(self.buffer + WRITE_INDEX_OFFSET, &mut bytes)?;
        let write = u32::from_le_bytes(bytes);
        if write >= ring.slots {
            return Err(PumpError::WriteIndex(write));
        }
        Ok(write)
    }

    fn notify_free(&self, state: &StreamState, ring: Ring) {
        let Some(threshold) = state.data_threshold else {
            return;
        };
        let Ok(write) = self.write_index(ring) else {
            return;
        };
        let filled = (write + ring.slots - state.read) % ring.slots;
        if ring.slots - 1 - filled >= threshold {
            self.data_event.writable.signal();
        }
    }
}

/// Converts interleaved guest samples to 16-bit PCM.
fn convert(format: SampleFormat, raw: &[u8], samples: &mut [i16]) {
    match format {
        SampleFormat::Int16 => {
            for (sample, bytes) in samples.iter_mut().zip(raw.chunks_exact(2)) {
                *sample = i16::from_le_bytes([bytes[0], bytes[1]]);
            }
        }
        SampleFormat::Float => {
            for (sample, bytes) in samples.iter_mut().zip(raw.chunks_exact(4)) {
                let value = f32::from_le_bytes(bytes.try_into().unwrap());
                *sample = (value.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
            }
        }
    }
}

/// Why an attached stream stopped playing.
#[derive(Debug)]
enum PumpError {
    Memory(GuestMemoryError),
    Device(DeviceError),
    /// The guest's write index lies outside the ring.
    WriteIndex(u32),
}

impl std::fmt::Display for PumpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Memory(error) => write!(f, "ring access failed: {error:?}"),
            Self::Device(error) => write!(f, "{error}"),
            Self::WriteIndex(index) => write!(f, "write index {index} is outside the ring"),
        }
    }
}

impl From<GuestMemoryError> for PumpError {
    fn from(error: GuestMemoryError) -> Self {
        Self::Memory(error)
    }
}

impl From<DeviceError> for PumpError {
    fn from(error: DeviceError) -> Self {
        Self::Device(error)
    }
}

#[derive(Default)]
struct Streams {
    stopped: bool,
    /// Stream ids count from 1 and are never reused, so a stale id names no
    /// stream.
    next_id: u32,
    streams: Vec<Arc<Stream>>,
}

struct Shared {
    streams: Mutex<Streams>,
}

/// The streams of the sound mixer sessions and the worker that plays them.
///
/// IPC threads create, attach and close streams while the worker pumps
/// them, so the table and each stream sit behind their own lock; the worker
/// and lookups take the table lock before a stream's, and no path takes them
/// the other way round.
pub(crate) struct StreamRuntime {
    shared: Arc<Shared>,
    opener: DirectOpener,
    worker: Mutex<Option<JoinHandle<()>>>,
    waker: Thread,
}

impl StreamRuntime {
    pub(crate) fn new(opener: DirectOpener) -> Result<Arc<Self>, ServiceFault> {
        let shared = Arc::new(Shared {
            streams: Mutex::new(Streams {
                next_id: 1,
                ..Streams::default()
            }),
        });
        let owned = shared.clone();
        let worker = std::thread::Builder::new()
            .name("audio-stream-update".into())
            .spawn(move || {
                loop {
                    let mut playing = false;
                    {
                        let streams = owned.streams.lock().unwrap();
                        if streams.stopped {
                            break;
                        }
                        for stream in &streams.streams {
                            playing |= stream.update();
                        }
                    }
                    // The guest does not announce its writes, so a playing
                    // ring is polled.
                    if playing {
                        std::thread::park_timeout(TICK);
                    } else {
                        std::thread::park();
                    }
                }
            })
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        Ok(Arc::new(Self {
            shared,
            opener,
            waker: worker.thread().clone(),
            worker: Mutex::new(Some(worker)),
        }))
    }

    /// Creates a stream over `size` bytes of guest memory at `buffer`.
    pub(super) fn create(
        &self,
        host: &HostedServer,
        memory: RetainedProcessMemory,
        buffer: u64,
        size: u64,
    ) -> Result<Arc<Stream>, ServiceFault> {
        if !is_page_range(buffer, size) {
            return Err(wire::native("audio stream buffer is not a page range"));
        }
        let data_event = AudioEvent::new(&host.scheduler_wake());
        data_event.attach(host)?;
        let state_event = AudioEvent::new(&host.scheduler_wake());
        state_event.attach(host)?;
        let mut streams = self.shared.streams.lock().unwrap();
        if streams.stopped {
            return Err(wire::native("audio streams already stopped"));
        }
        let id = streams.next_id;
        streams.next_id = id
            .checked_add(1)
            .ok_or_else(|| wire::native("audio stream ids exhausted"))?;
        let stream = Arc::new(Stream {
            id,
            buffer,
            size,
            memory,
            data_event,
            state_event,
            state: Mutex::default(),
        });
        streams.streams.push(stream.clone());
        Ok(stream)
    }

    /// Closes the stream and drops it from the table.
    pub(super) fn destroy(&self, stream: &Stream) {
        stream.close();
        stream.data_event.close();
        stream.state_event.close();
        let mut streams = self.shared.streams.lock().unwrap();
        streams.streams.retain(|other| other.id != stream.id);
    }

    /// Starts playing an open stream on a new host output; a stream that
    /// plays already succeeds.
    pub(super) fn attach(&self, id: u32) -> Result<(), StreamError> {
        let stream = self.find(id)?;
        if stream.status() == StreamStatus::Playing {
            return Ok(());
        }
        let channels = stream
            .state
            .lock()
            .unwrap()
            .ring
            .ok_or(StreamError::InvalidState)?
            .format
            .channels;
        let device = (self.opener)(channels).map_err(|_| StreamError::InvalidState)?;
        stream.attach(device)?;
        self.waker.unpark();
        Ok(())
    }

    pub(super) fn detach(&self, id: u32) -> Result<(), StreamError> {
        self.find(id)?.detach()
    }

    fn find(&self, id: u32) -> Result<Arc<Stream>, StreamError> {
        let streams = self.shared.streams.lock().unwrap();
        streams
            .streams
            .iter()
            .find(|stream| stream.id == id)
            .cloned()
            .ok_or(StreamError::NotFound)
    }

    /// Stops the worker and every stream's output.
    pub(crate) fn shutdown(&self) {
        let streams = {
            let mut streams = self.shared.streams.lock().unwrap();
            streams.stopped = true;
            std::mem::take(&mut streams.streams)
        };
        self.waker.unpark();
        if let Some(worker) = self.worker.lock().unwrap().take()
            && worker.join().is_err()
        {
            log::error!(target: "ServiceAudio", "audio stream worker panicked");
        }
        for stream in streams {
            stream.close();
            stream.data_event.close();
            stream.state_event.close();
        }
    }
}

impl Drop for StreamRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}
