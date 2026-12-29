//! PCM16 playback shared by direct audio sessions and the audio processor.
use crate::direct_progress::{DirectBufferConsumer, DirectBufferQueue};
pub use crate::direct_progress::{DirectPlaybackProgress, PreparedDirectBuffer};
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, AtomicI16, AtomicU8, AtomicU32, AtomicU64, Ordering},
};

/// Called from a native callback: must not block or allocate.
pub type ProgressWake = Arc<dyn Fn() + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaybackTicket {
    pub end_frame: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceError {
    InvalidChannels,
    InvalidBuffer,
    /// The queue has no room for the appended frames.
    QueueFull,
    /// Host memory for queue storage or buffer records could not be reserved.
    Allocation,
    /// A native output's supervisor thread could not start or exited before
    /// creating the queue.
    SupervisorFailed,
    Closed,
}

impl std::fmt::Display for DeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "audio device: {self:?}")
    }
}
impl std::error::Error for DeviceError {}

/// Lifecycle shared by the two producers of a playback queue. A queue serves
/// either the audio processor or one direct session, never both: the renderer
/// trims and drops frames to bound latency, while a direct session tracks
/// guest buffers by frame position.
pub trait PlaybackControl: Send + Sync {
    fn channel_count(&self) -> u32;
    fn start(&self) -> Result<(), DeviceError>;
    fn close(&self);
}

/// An audio processor output. Appends run on the processor thread, never on
/// a native callback. Samples are interleaved; absent host channels are
/// zero-filled. The renderer converts channels in its DSP before appending.
pub trait RendererOutput: PlaybackControl {
    /// Appends one quantum and never fails. A full queue drops its oldest
    /// frames so that `RENDERER_TARGET_FRAMES` remain ahead of the quantum,
    /// bounding latency when the device clock runs slower than the renderer's
    /// host-clock grid. Closed queues and invalid quanta drop the samples.
    /// Drops are counted by the queue's `dropped_frames`.
    fn append_quantum(&self, samples: &[i16], channels: u32);
}

/// A direct audio session's output. Appends run on service threads, never on
/// a native callback. Samples are interleaved; absent host
/// channels are zero-filled. The session converts a wider guest layout down to
/// the queue's before appending; a narrower one is appended unchanged.
pub trait DirectOutput: PlaybackControl {
    fn append_pcm16(&self, samples: &[i16], channels: u32) -> Result<PlaybackTicket, DeviceError>;
    /// Reserves a buffer descriptor before its PCM is appended; publishing it
    /// after the initial upload makes the buffer's progress observable.
    fn prepare_direct_buffer(
        &self,
        address: u64,
        frames: u64,
    ) -> Result<PreparedDirectBuffer, DeviceError>;
    fn publish_direct_buffer(&self, prepared: PreparedDirectBuffer) -> Result<(), DeviceError>;
    fn direct_progress(&self) -> DirectPlaybackProgress;
    /// Frames to append so that the queue covers the largest request the
    /// device has made and holds `reserve` frames more. The queue's free
    /// space bounds it. A device takes a whole period at once, so a queue
    /// below its period plays a gap every period.
    fn refill_frames(&self, reserve: u64) -> u64;
    /// Calls `wake` from the consumer whenever a published buffer completes
    /// or the consumer runs after an append found the queue full. Only the
    /// first `wake` is kept.
    fn wake_on_progress(&self, wake: ProgressWake);
    fn stop(&self) -> Result<(), DeviceError>;
    fn volume(&self) -> f32;
    fn set_volume(&self, volume: f32);
    fn status(&self) -> Result<(), DeviceError>;
}

pub struct PcmPlaybackQueue {
    channels: usize,
    samples: Box<[AtomicI16]>,
    producer: Mutex<()>,
    written: AtomicU64,
    consumed: AtomicU64,
    state: AtomicU8,
    callback_active: AtomicBool,
    gain: AtomicU32,
    /// The most frames one consumer call has asked for.
    largest_request: AtomicU64,
    underrun_frames: AtomicU64,
    dropped_frames: AtomicU64,
    direct: Arc<DirectBufferQueue>,
    /// Called by the consumer when a published buffer completes, and when it
    /// runs after a direct append found the queue full. The flag and the
    /// consumed count are not ordered against each other, so the queue-full
    /// wake can arrive one callback late.
    progress_wake: OnceLock<ProgressWake>,
    space_wanted: AtomicBool,
}

/// The native output owns the only consumer. Mutable access prevents concurrent
/// callbacks from consuming the same frames; producers are serialized separately.
pub struct PlaybackConsumer {
    // Drop the cursor while producer-owned records still exist in queue.
    direct: DirectBufferConsumer,
    queue: Arc<PcmPlaybackQueue>,
}

/// Frames a full renderer queue keeps ahead of a new quantum: three 240-frame
/// quanta.
pub const RENDERER_TARGET_FRAMES: u64 = 720;

const STOPPED: u8 = 0;
const STARTED: u8 = 1;
const CLOSED: u8 = 2;

/// Host sample formats accepted by native output callbacks.
pub trait OutputSample: Copy {
    const SILENCE: Self;
    fn from_pcm16(sample: i16, gain: f32) -> Self;
}
impl OutputSample for i16 {
    const SILENCE: Self = 0;
    fn from_pcm16(sample: i16, gain: f32) -> Self {
        (f32::from(sample) * gain) as i16
    }
}
impl OutputSample for f32 {
    const SILENCE: Self = 0.0;
    fn from_pcm16(sample: i16, gain: f32) -> Self {
        (f32::from(sample) / 32767.0 * gain).clamp(-1.0, 1.0)
    }
}
impl OutputSample for u16 {
    const SILENCE: Self = 32768;
    fn from_pcm16(sample: i16, gain: f32) -> Self {
        ((f32::from(sample) * gain) as i16 as i32 + 32768) as u16
    }
}

/// Q16 down-mix coefficients: front + 0.707 centre + 0.251 LFE + 0.707 back,
/// and 0.501 of each side for mono. A replacement default device can have
/// fewer channels than the queue; the direct audio session converts guest
/// channels with the same coefficients, so the two down-mixes agree.
fn surround_to_stereo(back: i16, lfe: i16, center: i16, front: i16) -> i16 {
    const ONE: i64 = 1 << 16;
    const MINUS_3DB: i64 = (0.707f32 * ONE as f32) as i64;
    const MINUS_12DB: i64 = (0.251f32 * ONE as f32) as i64;
    ((MINUS_3DB * i64::from(back)
        + MINUS_12DB * i64::from(lfe)
        + MINUS_3DB * i64::from(center)
        + ONE * i64::from(front)
        + ONE / 2)
        >> 16)
        .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
}
fn stereo_to_mono(left: i16, right: i16) -> i16 {
    const MINUS_6DB: i64 = (0.501f32 * (1 << 16) as f32) as i64;
    ((i64::from(left) * MINUS_6DB + i64::from(right) * MINUS_6DB) >> 16)
        .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
}
/// Maps one queued frame onto the first channels of a device frame. The queue
/// is mono, stereo or 5.1; the destination holds at most six channels. Wider
/// queues are downmixed to stereo, or mono for one channel; a mono queue is
/// duplicated to left and right; a stereo queue fills front left and right.
/// Other destination channels are silent.
fn map_frame(source: &[i16], destination: &mut [i16]) {
    destination.fill(0);
    match (source.len(), destination.len()) {
        (from, to) if from == to => destination.copy_from_slice(source),
        (6, to) => {
            let left = surround_to_stereo(source[4], source[3], source[2], source[0]);
            let right = surround_to_stereo(source[5], source[3], source[2], source[1]);
            if to == 1 {
                destination[0] = stereo_to_mono(left, right);
            } else {
                destination[0] = left;
                destination[1] = right;
            }
        }
        (2, 1) => destination[0] = stereo_to_mono(source[0], source[1]),
        (1, _) => destination[..2].fill(source[0]),
        (from, _) => destination[..from].copy_from_slice(source),
    }
}

impl PcmPlaybackQueue {
    pub fn new(
        channels: u32,
        capacity_frames: usize,
    ) -> Result<(Arc<Self>, PlaybackConsumer), DeviceError> {
        if !matches!(channels, 1 | 2 | 6) {
            return Err(DeviceError::InvalidChannels);
        }
        let len = capacity_frames
            .checked_mul(channels as usize)
            .filter(|len| *len != 0)
            .ok_or(DeviceError::InvalidBuffer)?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(len)
            .map_err(|_| DeviceError::Allocation)?;
        samples.resize_with(len, || AtomicI16::new(0));
        let (direct, cursor) = DirectBufferQueue::new();
        let queue = Arc::new(Self {
            channels: channels as usize,
            samples: samples.into_boxed_slice(),
            producer: Mutex::new(()),
            written: AtomicU64::new(0),
            consumed: AtomicU64::new(0),
            state: AtomicU8::new(STOPPED),
            callback_active: AtomicBool::new(false),
            gain: AtomicU32::new(1.0f32.to_bits()),
            largest_request: AtomicU64::new(0),
            underrun_frames: AtomicU64::new(0),
            dropped_frames: AtomicU64::new(0),
            direct,
            progress_wake: OnceLock::new(),
            space_wanted: AtomicBool::new(false),
        });
        Ok((
            queue.clone(),
            PlaybackConsumer {
                direct: cursor,
                queue,
            },
        ))
    }
    pub fn queued_frames(&self) -> u64 {
        let consumed = self.consumed.load(Ordering::Acquire);
        self.written
            .load(Ordering::Acquire)
            .saturating_sub(consumed)
    }
    pub fn underrun_frames(&self) -> u64 {
        self.underrun_frames.load(Ordering::Relaxed)
    }
    /// Renderer frames dropped by `append_quantum`.
    pub fn dropped_frames(&self) -> u64 {
        self.dropped_frames.load(Ordering::Relaxed)
    }
    /// Frames the consumer has taken from the queue, including trimmed ones.
    pub fn consumed_frames(&self) -> u64 {
        self.consumed.load(Ordering::Acquire)
    }
    fn append_locked(&self, samples: &[i16], channels: u32) -> Result<PlaybackTicket, DeviceError> {
        self.check_open()?;
        if !matches!(channels, 1 | 2 | 6) || channels as usize > self.channels {
            return Err(DeviceError::InvalidChannels);
        }
        if !samples.len().is_multiple_of(channels as usize) {
            return Err(DeviceError::InvalidBuffer);
        }
        let frames = samples.len() / channels as usize;
        let written = self.written.load(Ordering::Relaxed);
        let consumed = self.consumed.load(Ordering::Acquire);
        let capacity_frames = self.samples.len() / self.channels;
        if frames as u64 > capacity_frames as u64 - (written - consumed) {
            self.space_wanted.store(true, Ordering::Release);
            return Err(DeviceError::QueueFull);
        }
        let end_frame = written
            .checked_add(frames as u64)
            .ok_or(DeviceError::InvalidBuffer)?;
        for (frame, source) in samples.chunks_exact(channels as usize).enumerate() {
            let start =
                ((written + frame as u64) % capacity_frames as u64) as usize * self.channels;
            for channel in 0..self.channels {
                self.samples[start + channel]
                    .store(source.get(channel).copied().unwrap_or(0), Ordering::Relaxed);
            }
        }
        self.written.store(end_frame, Ordering::Release);
        Ok(PlaybackTicket { end_frame })
    }
    fn check_open(&self) -> Result<(), DeviceError> {
        if self.state.load(Ordering::SeqCst) == CLOSED {
            Err(DeviceError::Closed)
        } else {
            Ok(())
        }
    }
    fn wait_callback(&self) {
        while self.callback_active.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
    }
    fn transition(&self, next: u8) -> Result<(), DeviceError> {
        self.state
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |state| {
                (state != CLOSED).then_some(next)
            })
            .map(|_| ())
            .map_err(|_| DeviceError::Closed)
    }
}
impl PlaybackConsumer {
    pub fn channel_count(&self) -> usize {
        self.queue.channels
    }
    pub fn render_f32(&mut self, output: &mut [f32]) {
        self.render(output, self.queue.channels);
    }
    pub fn render_u16(&mut self, output: &mut [u16]) {
        self.render(output, self.queue.channels);
    }
    pub fn render_i16(&mut self, output: &mut [i16]) {
        self.render(output, self.queue.channels);
    }
    /// Fills interleaved `output` frames of `channels` samples. Queued frames
    /// are remixed when the device layout differs from the queue's: stereo
    /// fills front left and right, 5.1 the first six channels, and devices
    /// with fewer channels receive a down-mix. Other channels stay silent.
    pub fn render<T: OutputSample>(&mut self, output: &mut [T], channels: usize) {
        let queue = &self.queue;
        queue.callback_active.store(true, Ordering::SeqCst);
        output.fill(T::SILENCE);
        let requested = output.len().checked_div(channels).unwrap_or(0);
        queue
            .largest_request
            .fetch_max(requested as u64, Ordering::Relaxed);
        if queue.state.load(Ordering::SeqCst) == STARTED && channels != 0 {
            let consumed = queue.consumed.load(Ordering::Acquire);
            let written = queue.written.load(Ordering::Acquire);
            let frames = (written - consumed).min(requested as u64) as usize;
            let gain = f32::from_bits(queue.gain.load(Ordering::Relaxed));
            let capacity_frames = queue.samples.len() / queue.channels;
            let mut source = [0i16; 6];
            let mut mapped = [0i16; 6];
            for (frame, destination) in output[..frames * channels]
                .chunks_exact_mut(channels)
                .enumerate()
            {
                let start =
                    ((consumed + frame as u64) % capacity_frames as u64) as usize * queue.channels;
                for (channel, sample) in source[..queue.channels].iter_mut().enumerate() {
                    *sample = queue.samples[start + channel].load(Ordering::Relaxed);
                }
                // Channels past the sixth are silent; fewer than six take the
                // stereo or mono layout.
                let width = channels.min(6);
                map_frame(&source[..queue.channels], &mut mapped[..width]);
                for (sample, value) in destination.iter_mut().zip(&mapped[..width]) {
                    *sample = T::from_pcm16(*value, gain);
                }
            }
            // A renderer append may have trimmed past these frames meanwhile.
            queue
                .consumed
                .fetch_max(consumed + frames as u64, Ordering::AcqRel);
            let completed = self.direct.consume(&queue.direct, frames as u64);
            queue
                .underrun_frames
                .fetch_add((requested - frames) as u64, Ordering::Relaxed);
            let space = queue.space_wanted.load(Ordering::Acquire)
                && queue.space_wanted.swap(false, Ordering::AcqRel);
            if (completed || space)
                && let Some(wake) = queue.progress_wake.get()
            {
                wake();
            }
        }
        queue.callback_active.store(false, Ordering::SeqCst);
    }
}
impl PlaybackControl for PcmPlaybackQueue {
    fn channel_count(&self) -> u32 {
        self.channels as u32
    }
    fn start(&self) -> Result<(), DeviceError> {
        let _producer = self.producer.lock().unwrap();
        self.transition(STARTED)
    }
    fn close(&self) {
        let _producer = self.producer.lock().unwrap();
        self.state.store(CLOSED, Ordering::SeqCst);
        self.wait_callback();
    }
}
impl RendererOutput for PcmPlaybackQueue {
    fn append_quantum(&self, samples: &[i16], channels: u32) {
        let _producer = self.producer.lock().unwrap();
        let frames = samples.len() as u64 / u64::from(channels.max(1));
        let valid = matches!(channels, 1 | 2 | 6)
            && channels as usize <= self.channels
            && samples.len().is_multiple_of(channels as usize);
        if !valid || self.check_open().is_err() {
            self.dropped_frames.fetch_add(frames, Ordering::Relaxed);
            return;
        }
        let capacity_frames = (self.samples.len() / self.channels) as u64;
        let written = self.written.load(Ordering::Relaxed);
        let consumed = self.consumed.load(Ordering::Acquire);
        if frames <= capacity_frames && frames > capacity_frames - (written - consumed) {
            let keep = RENDERER_TARGET_FRAMES.min(capacity_frames - frames);
            let trimmed = written - keep;
            // The callback may advance `consumed` past `trimmed` concurrently;
            // `fetch_max` keeps that progress instead of replaying frames.
            let previous = self.consumed.fetch_max(trimmed, Ordering::AcqRel);
            self.dropped_frames
                .fetch_add(trimmed.saturating_sub(previous), Ordering::Relaxed);
        }
        if self.append_locked(samples, channels).is_err() {
            self.dropped_frames.fetch_add(frames, Ordering::Relaxed);
        }
    }
}
impl DirectOutput for PcmPlaybackQueue {
    fn append_pcm16(&self, samples: &[i16], channels: u32) -> Result<PlaybackTicket, DeviceError> {
        let _producer = self.producer.lock().unwrap();
        self.append_locked(samples, channels)
    }
    fn prepare_direct_buffer(
        &self,
        address: u64,
        frames: u64,
    ) -> Result<PreparedDirectBuffer, DeviceError> {
        let _producer = self.producer.lock().unwrap();
        self.check_open()?;
        self.direct.prepare(address, frames)
    }
    fn publish_direct_buffer(&self, prepared: PreparedDirectBuffer) -> Result<(), DeviceError> {
        let _producer = self.producer.lock().unwrap();
        self.check_open()?;
        self.direct.publish(prepared)
    }
    fn direct_progress(&self) -> DirectPlaybackProgress {
        self.direct.progress()
    }
    fn refill_frames(&self, reserve: u64) -> u64 {
        let capacity = (self.samples.len() / self.channels) as u64;
        let target = self.largest_request.load(Ordering::Relaxed) + reserve;
        target.min(capacity).saturating_sub(self.queued_frames())
    }
    fn wake_on_progress(&self, wake: ProgressWake) {
        let _ = self.progress_wake.set(wake);
    }
    fn stop(&self) -> Result<(), DeviceError> {
        let _producer = self.producer.lock().unwrap();
        self.transition(STOPPED)?;
        self.wait_callback();
        Ok(())
    }
    fn volume(&self) -> f32 {
        f32::from_bits(self.gain.load(Ordering::Relaxed))
    }
    fn set_volume(&self, volume: f32) {
        self.gain.store(volume.to_bits(), Ordering::Relaxed);
    }
    fn status(&self) -> Result<(), DeviceError> {
        self.check_open()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn completed_buffers_and_freed_space_call_the_progress_wake() {
        let (queue, mut consumer) = PcmPlaybackQueue::new(1, 4).unwrap();
        let wakes = Arc::new(AtomicU64::new(0));
        let counted = wakes.clone();
        queue.wake_on_progress(Arc::new(move || {
            counted.fetch_add(1, Ordering::SeqCst);
        }));
        let prepared = queue.prepare_direct_buffer(0x100, 3).unwrap();
        queue.append_pcm16(&[1, 2, 3], 1).unwrap();
        queue.publish_direct_buffer(prepared).unwrap();
        queue.start().unwrap();
        let mut output = [0; 2];
        consumer.render_i16(&mut output);
        // Two of three frames played: nothing completed.
        assert_eq!(wakes.load(Ordering::SeqCst), 0);
        let prepared = queue.prepare_direct_buffer(0x200, 1).unwrap();
        queue.append_pcm16(&[9], 1).unwrap();
        queue.publish_direct_buffer(prepared).unwrap();
        consumer.render_i16(&mut output[..1]);
        // The first buffer completed.
        assert_eq!(wakes.load(Ordering::SeqCst), 1);
        wakes.store(0, Ordering::SeqCst);
        // One frame is queued; four more do not fit.
        assert_eq!(
            queue.append_pcm16(&[4, 5, 6, 7], 1),
            Err(DeviceError::QueueFull)
        );
        consumer.render_i16(&mut output[..1]);
        // The buffer completed and space was wanted: one wake for both.
        assert_eq!(wakes.load(Ordering::SeqCst), 1);
        consumer.render_i16(&mut output);
        assert_eq!(wakes.load(Ordering::SeqCst), 1);
        assert_eq!(
            queue.append_pcm16(&[4, 5, 6, 7, 8], 1),
            Err(DeviceError::QueueFull)
        );
        // An empty queue still reports the wanted space once.
        consumer.render_i16(&mut output);
        assert_eq!(wakes.load(Ordering::SeqCst), 2);
        consumer.render_i16(&mut output);
        assert_eq!(wakes.load(Ordering::SeqCst), 2);
    }
    #[test]
    fn float_and_unsigned_callbacks_convert_gain_and_silence() {
        let (queue, mut callback) = PcmPlaybackQueue::new(1, 4).unwrap();
        queue.append_pcm16(&[100, -100, 32767, -32768], 1).unwrap();
        queue.set_volume(0.5);
        queue.start().unwrap();
        let mut floats = [9.0; 6];
        callback.render_f32(&mut floats);
        assert_eq!(
            floats,
            [
                50.0 / 32767.0,
                -50.0 / 32767.0,
                0.5,
                -16384.0 / 32767.0,
                0.0,
                0.0
            ]
        );
        queue.append_pcm16(&[100, -100], 1).unwrap();
        let mut unsigned = [9; 4];
        callback.render_u16(&mut unsigned);
        assert_eq!(unsigned, [32818, 32718, 32768, 32768]);
    }
    #[test]
    fn partial_callback_does_not_complete_ticket_or_count_silence() {
        let (queue, mut consumer) = PcmPlaybackQueue::new(2, 4).unwrap();
        let ticket = queue
            .append_pcm16(&[100, -100, 200, -200, 300, -300], 2)
            .unwrap();
        assert_eq!(ticket.end_frame, 3);
        let mut output = [9; 4];
        consumer.render_i16(&mut output);
        assert_eq!(output, [0; 4]);
        queue.start().unwrap();
        consumer.render_i16(&mut output);
        assert_eq!(output, [100, -100, 200, -200]);
        assert_eq!(queue.consumed_frames(), 2);
        consumer.render_i16(&mut output);
        assert_eq!(output, [300, -300, 0, 0]);
        assert_eq!(queue.consumed_frames(), ticket.end_frame);
    }
    #[test]
    fn failed_append_keeps_queue_and_upmix_zero_fills() {
        let (queue, mut consumer) = PcmPlaybackQueue::new(6, 2).unwrap();
        queue.append_pcm16(&[10, 20, 30, 40], 2).unwrap();
        assert_eq!(queue.append_pcm16(&[99], 1), Err(DeviceError::QueueFull));
        queue.start().unwrap();
        let mut output = [9; 12];
        consumer.render_i16(&mut output);
        assert_eq!(output, [10, 20, 0, 0, 0, 0, 30, 40, 0, 0, 0, 0]);
        assert_eq!(queue.append_pcm16(&[50, 60], 2).unwrap().end_frame, 3);
        consumer.render_i16(&mut output);
        assert_eq!(output, [50, 60, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    }
    #[test]
    fn stop_preserves_queued_samples_and_gain_saturates() {
        let (queue, mut consumer) = PcmPlaybackQueue::new(1, 4).unwrap();
        queue.append_pcm16(&[20_000, -20_000], 1).unwrap();
        queue.start().unwrap();
        queue.stop().unwrap();
        consumer.render_i16(&mut [9; 1]);
        assert_eq!(queue.consumed_frames(), 0);
        queue.set_volume(2.0);
        queue.start().unwrap();
        let mut output = [0; 2];
        consumer.render_i16(&mut output);
        assert_eq!(output, [32767, -32768]);
    }
    #[test]
    fn invalid_frames_and_closed_queue_do_not_consume() {
        let (queue, mut consumer) = PcmPlaybackQueue::new(2, 2).unwrap();
        assert_eq!(queue.append_pcm16(&[7], 2), Err(DeviceError::InvalidBuffer));
        assert_eq!(
            queue.append_pcm16(&[7; 6], 6),
            Err(DeviceError::InvalidChannels)
        );
        let prepared = queue.prepare_direct_buffer(0x1000, 1).unwrap();
        queue.append_pcm16(&[1, 2], 2).unwrap();
        queue.start().unwrap();
        queue.close();
        assert_eq!(
            queue.publish_direct_buffer(prepared),
            Err(DeviceError::Closed)
        );
        assert!(matches!(
            queue.prepare_direct_buffer(0x2000, 1),
            Err(DeviceError::Closed)
        ));
        assert_eq!(queue.start(), Err(DeviceError::Closed));
        assert_eq!(queue.stop(), Err(DeviceError::Closed));
        assert_eq!(queue.status(), Err(DeviceError::Closed));
        assert_eq!(queue.append_pcm16(&[3, 4], 2), Err(DeviceError::Closed));
        let mut output = [9; 2];
        consumer.render_i16(&mut output);
        assert_eq!(output, [0, 0]);
        assert_eq!(queue.consumed_frames(), 0);
        assert_eq!(queue.direct_progress().played_frames, 0);
        assert_eq!(queue.direct_progress().playing_address, None);
    }
    #[test]
    fn replacement_device_layouts_remix_queued_frames() {
        let (surround, mut consumer) = PcmPlaybackQueue::new(6, 4).unwrap();
        surround
            .append_pcm16(&[1000, 2000, 3000, 4000, 5000, 6000], 6)
            .unwrap();
        surround
            .append_pcm16(&[1000, 2000, 3000, 4000, 5000, 6000], 6)
            .unwrap();
        surround.start().unwrap();
        let mut stereo = [9i16; 2];
        consumer.render(&mut stereo, 2);
        // Front + 0.707 centre + 0.251 LFE + 0.707 back.
        assert_eq!(stereo, [7660, 9367]);
        let mut mono = [9i16; 1];
        consumer.render(&mut mono, 1);
        assert_eq!(mono, [8530]);
        assert_eq!(surround.consumed_frames(), 2);

        let (stereo_queue, mut consumer) = PcmPlaybackQueue::new(2, 4).unwrap();
        stereo_queue.append_pcm16(&[100, -300], 2).unwrap();
        stereo_queue.append_pcm16(&[100, -300], 2).unwrap();
        stereo_queue.start().unwrap();
        let mut wide = [9i16; 6];
        consumer.render(&mut wide, 6);
        assert_eq!(wide, [100, -300, 0, 0, 0, 0]);
        let mut mono = [9.0f32; 1];
        consumer.render(&mut mono, 1);
        assert_eq!(mono, [-101.0 / 32767.0]);

        let (mono_queue, mut consumer) = PcmPlaybackQueue::new(1, 4).unwrap();
        mono_queue.append_pcm16(&[400], 1).unwrap();
        mono_queue.start().unwrap();
        let mut wide = [9u16; 6];
        consumer.render(&mut wide, 6);
        assert_eq!(wide, [33168, 33168, 32768, 32768, 32768, 32768]);
    }
}
