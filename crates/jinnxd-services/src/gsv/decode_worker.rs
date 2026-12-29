//! The decode worker of a video decoder session and the state it shares with
//! the session.
//!
//! The session queues compressed frames and output slots. The worker's
//! decoding thread ([`super::decode_ahead`]) decodes frames as they arrive
//! into a few pictures ahead of the slots; its output thread writes the
//! oldest picture to the image of the first slot, once the slot's release
//! fence has signalled, then increments the session's syncpoint. Decoding
//! ahead absorbs frames that take several display frames to decode, such as
//! hidden reference frames, while the application holds only a couple of
//! images. Slots are filled in the order the application bound or released
//! them, which is the order nn::codec hands out output buffers, and each
//! slot's threshold is one increment past the slot before it.
//!
//! A slot's threshold passes when its image is written, or without a write
//! in three cases, each after every earlier slot:
//! - a slot unbound before it was written is retired: the application no
//!   longer owns that image, so no frame is claimed;
//! - after `Stop`, each queued slot reports an end-of-stream frame without
//!   pixels, so every threshold that passes has a frame for `GetFrame`;
//! - an end-of-stream frame that shows no picture reports such a frame in
//!   the first slot.
//!
//! After an end-of-stream frame, the slots queued behind it wait for the
//! next stream or `Stop`: the decoder completes no further image of an ended
//! stream. Movie players take one frame for each released image whose
//! threshold passes, so completing an image of an ended stream would report
//! a frame the console never gave.
use super::{
    decode_ahead,
    pool::{PixelFormat, PoolImage},
    protocol::NativeSyncHandle,
};
use jinnxd_codec::{CodecError, FrameDecoder, Surface};
use jinnxd_gpu::SyncpointManager;
use jinnxd_kernel::WritableEvent;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Compressed frames queued before the input event stops asking for more.
const INPUTS_ASKED_FOR: usize = 4;
/// Compressed frames queued before `Submit` refuses one. More than the event
/// asks for, because a refused frame is lost where a player ignores the
/// result: a player that counts signals can hold some from before a restart,
/// and one that waits for no signal can submit in bursts.
pub(super) const INPUT_CAPACITY: usize = 24;
/// How often a wait for a release fence checks for cancellation.
const CANCELLATION_CHECK_PERIOD: Duration = Duration::from_millis(4);

/// Pictures decoded ahead of the slots. A 1080p picture is about 3 MiB.
const PICTURE_CAPACITY: usize = 4;

/// A compressed frame and the properties its picture reports.
pub(super) struct Input {
    pub(super) bitstream: Vec<u8>,
    /// The frame's place in submission order.
    pub(super) number: i64,
    pub(super) presentation_us: u64,
    /// The last frame of the stream.
    pub(super) end_of_stream: bool,
}

/// A decoded picture waiting for a slot, in slot order.
pub(super) struct Picture {
    /// `None` for an end-of-stream frame that shows no picture.
    pub(super) surface: Option<Surface>,
    /// The number of the frame that showed it.
    pub(super) number: i64,
    pub(super) presentation_us: u64,
    pub(super) end_of_stream: bool,
}

/// An output image waiting for a picture.
struct Slot {
    /// Distinguishes slots of the same image across releases.
    sequence: u64,
    /// `None` once unbound: the slot is retired without a write.
    image: Option<Arc<PoolImage>>,
    /// The application's fence for its last use of the image.
    release: NativeSyncHandle,
}

/// A picture reported by `GetFrame`. An end-of-stream frame may carry no
/// pixels; it reports the size and time of the frame before it.
#[derive(Clone, Copy, Default)]
pub(super) struct Frame {
    pub(super) image: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) presentation_us: u64,
    pub(super) end_of_stream: bool,
}

#[derive(Default)]
pub(super) struct State {
    /// Whether `Start` is in effect.
    pub(super) running: bool,
    /// Set when the session closes; the worker exits.
    pub(super) closed: bool,
    /// Counts cancellations by `Stop`, `Flush` and `Finalize`. The worker
    /// resets its decoder and drops the pictures decoded before a change.
    pub(super) epoch: u64,
    /// How the stream ended, until the next `Start`, `Flush` or submission.
    end: Option<StreamEnd>,
    pub(super) inputs: VecDeque<Input>,
    /// The number of the next submitted frame.
    pub(super) next_number: i64,
    /// Consumed bitstream buffers, reused by later submissions.
    pub(super) spare: Vec<Vec<u8>>,
    /// Decoded pictures, in the order they fill slots.
    pub(super) pictures: VecDeque<Picture>,
    /// Surfaces free for decoding; with those in `pictures` and the one each
    /// thread may hold, [`PICTURE_CAPACITY`] in all.
    pub(super) surfaces: Vec<Surface>,
    slots: VecDeque<Slot>,
    next_sequence: u64,
    /// Frames whose thresholds have passed, not yet reported.
    pub(super) frames: VecDeque<Frame>,
    /// The last frame reported or queued, which end-of-stream frames repeat.
    last: Frame,
    /// The write side of the input event once `GetInputEvent` created it.
    input_event: Option<WritableEvent>,
    /// Whether the input event has asked for a frame that has not been
    /// submitted.
    input_asked_for: bool,
    /// The presentation time of a frame the full queue refused, until the
    /// next submission.
    refused_us: Option<u64>,
    /// Refused frames not submitted again, since a frame was last accepted.
    lost_inputs: u32,
}

impl State {
    /// Asks for the first frame through `event`, the input event.
    pub(super) fn open_input_event(&mut self, event: WritableEvent) {
        self.input_event = Some(event);
        self.ask_for_input();
    }

    /// Signals the input event if the queue has room, once for each frame
    /// submitted: a player counts the signals it sees and submits that many
    /// frames without looking at `Submit`'s result.
    pub(super) fn ask_for_input(&mut self) {
        if let Some(event) = &self.input_event
            && !self.input_asked_for
            && self.inputs.len() < INPUTS_ASKED_FOR
        {
            event.signal();
            self.input_asked_for = true;
        }
    }

    /// Queues a submitted frame, which starts a new stream after an ended
    /// one, and asks for the next. A signal no wait has taken was for this
    /// frame.
    pub(super) fn push_input(&mut self, input: Input) {
        self.inputs.push_back(input);
        self.begin_stream();
        if let Some(event) = &self.input_event {
            event.clear();
        }
        self.input_asked_for = false;
        self.ask_for_input();
    }

    /// Keeps the presentation time of a frame the full queue refuses, which
    /// a player may submit again.
    pub(super) fn refuse_input(&mut self, presentation_us: u64) {
        self.count_lost(presentation_us);
        self.refused_us = Some(presentation_us);
    }

    /// The refused frames the player did not submit again before the
    /// accepted frame at `presentation_us`, since the frame accepted before.
    pub(super) fn take_lost(&mut self, presentation_us: u64) -> u32 {
        self.count_lost(presentation_us);
        std::mem::take(&mut self.lost_inputs)
    }

    /// Counts the refused frame as lost when the frame submitted after it,
    /// at `presentation_us`, is another one.
    fn count_lost(&mut self, presentation_us: u64) {
        let refused = self.refused_us.take();
        if refused.is_some_and(|refused| refused != presentation_us) {
            self.lost_inputs += 1;
        }
    }

    /// `Start`: decodes the queued and coming frames as a new stream. A
    /// player drops the signals it sees while stopped, so a stopped session
    /// asks for a frame again.
    pub(super) fn start(&mut self) {
        if !self.running {
            self.running = true;
            self.input_asked_for = false;
            self.ask_for_input();
        }
        self.begin_stream();
    }

    /// Drops queued frames and decoded pictures, and makes the worker drop
    /// the frames it is decoding. Frames whose thresholds have passed stay
    /// reportable. Asks for a frame also where a player took the last signal
    /// and has not submitted: it can have dropped the frame it was for.
    pub(super) fn cancel(&mut self) {
        let inputs = std::mem::take(&mut self.inputs);
        self.spare
            .extend(inputs.into_iter().map(|input| input.bitstream));
        let pictures = self.pictures.drain(..);
        self.surfaces
            .extend(pictures.filter_map(|picture| picture.surface));
        self.epoch += 1;
        self.end = None;
        self.refused_us = None;
        self.input_asked_for = false;
        self.ask_for_input();
    }

    /// Starts decoding a new stream: queued slots wait for pictures again.
    fn begin_stream(&mut self) {
        self.end = None;
    }

    /// Whether `image` waits in a slot.
    pub(super) fn is_queued(&self, image: u32) -> bool {
        self.slots
            .iter()
            .any(|slot| slot.image.as_ref().is_some_and(|i| i.handle == image))
    }

    fn push_frame(&mut self, frame: Frame) {
        self.last = frame;
        self.frames.push_back(frame);
    }
}

/// How a stream ended.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamEnd {
    /// By an end-of-stream frame: queued slots wait for the next stream.
    Frame,
    /// By `Stop`: queued slots report end-of-stream frames.
    Stop,
}

/// What a decoder session and its worker share.
pub(super) struct Shared {
    pub(super) state: Mutex<State>,
    pub(super) changed: Condvar,
    pub(super) syncpoints: SyncpointManager,
    /// The syncpoint the session's output thresholds count on.
    pub(super) syncpoint: u32,
}

impl Shared {
    /// Queues `image` for a picture once `release` signals, and returns the
    /// handle that signals when it is written. After `Stop` the slot reports
    /// an end-of-stream frame at once.
    pub(super) fn queue_slot(
        &self,
        state: &mut State,
        image: Arc<PoolImage>,
        release: NativeSyncHandle,
    ) -> NativeSyncHandle {
        let threshold = self
            .syncpoints
            .reserve(self.syncpoint, 1)
            .expect("the session owns its syncpoint");
        state.slots.push_back(Slot {
            sequence: state.next_sequence,
            image: Some(image),
            release,
        });
        state.next_sequence += 1;
        self.pass_slots(state);
        self.changed.notify_all();
        NativeSyncHandle::syncpoint(self.syncpoint, threshold)
    }

    /// `Stop`: ends the stream, so every queued slot reports an
    /// end-of-stream frame once no write to it is in progress.
    pub(super) fn stop(&self) {
        let queued: Vec<_> = {
            let mut state = self.state.lock().unwrap();
            state.running = false;
            state.cancel();
            state.end = Some(StreamEnd::Stop);
            state
                .slots
                .iter()
                .filter_map(|slot| slot.image.clone())
                .collect()
        };
        // The cancellation keeps the worker from starting a write; taking
        // each lock waits out one in progress.
        for image in queued {
            drop(image.lock_live());
        }
        let mut state = self.state.lock().unwrap();
        self.pass_slots(&mut state);
    }

    /// Retires the slots of `image`, or of every image for `None`, and
    /// returns once no write to them is in progress.
    pub(super) fn retire(&self, image: Option<u32>) {
        let retired: Vec<_> = {
            let mut state = self.state.lock().unwrap();
            state
                .slots
                .iter_mut()
                .filter(|slot| {
                    image.is_none_or(|handle| {
                        slot.image.as_ref().is_some_and(|i| i.handle == handle)
                    })
                })
                .filter_map(|slot| slot.image.take())
                .collect()
        };
        // A write holds the image's lock; taking it waits the write out.
        for image in retired {
            drop(image.lock_live());
        }
        let mut state = self.state.lock().unwrap();
        self.pass_slots(&mut state);
    }

    /// Passes the thresholds at the front of the queue that need no
    /// picture: retired slots, and every slot after `Stop`.
    fn pass_slots(&self, state: &mut State) {
        while let Some(slot) = state.slots.front() {
            match &slot.image {
                None => {}
                Some(image) if state.end == Some(StreamEnd::Stop) => {
                    let frame = Frame {
                        image: image.handle,
                        end_of_stream: true,
                        ..state.last
                    };
                    state.push_frame(frame);
                }
                Some(_) => return,
            }
            state.slots.pop_front();
            self.increment();
        }
    }

    fn increment(&self) {
        self.syncpoints
            .increment(self.syncpoint)
            .expect("the session owns its syncpoint");
    }

    /// Stops the worker.
    pub(super) fn close(&self) {
        self.state.lock().unwrap().closed = true;
        self.changed.notify_all();
    }
}

/// The first slot when a picture is decoded for it, as the output thread
/// sees it.
struct Job {
    sequence: u64,
    image: Arc<PoolImage>,
    release: NativeSyncHandle,
}

/// The worker's threads; returns when the session closes. The decoding
/// thread is separate because decoding one frame can take several display
/// frames, and an image the application releases must not wait for it.
pub(super) fn run(shared: &Shared, decoder: FrameDecoder, width: u32, height: u32) {
    shared.state.lock().unwrap().surfaces =
        std::iter::repeat_with(|| Surface::new(width as i32, height as i32))
            .take(PICTURE_CAPACITY)
            .collect();
    std::thread::scope(|scope| {
        let decoding = std::thread::Builder::new()
            .name("gsv-video-decode".into())
            .spawn_scoped(scope, || decode_ahead::run(shared, decoder));
        if let Err(error) = decoding {
            log::error!(target: "ServiceGsv", "video decoding thread not started: {error}");
            return;
        }
        write_pictures(shared);
    });
}

/// The output thread's loop: writes each decoded picture to the first slot.
fn write_pictures(shared: &Shared) {
    let mut staging = Vec::new();
    while let Some(job) = next_job(shared) {
        if !wait_release(shared, &job) {
            continue;
        }
        let Some((picture, epoch)) = take_picture(shared, &job) else {
            continue;
        };
        let output = Output {
            job: &job,
            picture: &picture,
            epoch,
        };
        match &picture.surface {
            Some(surface) => output.write(shared, surface, &mut staging),
            None => output.end_without_picture(shared),
        }
        if let Some(surface) = picture.surface {
            shared.state.lock().unwrap().surfaces.push(surface);
            shared.changed.notify_all();
        }
    }
}

#[cold]
pub(super) fn log_decode_error(error: &CodecError) {
    log::error!(target: "ServiceGsv", "video frame not decoded: {error}");
}

/// Waits until the session closes or is running with a picture decoded and
/// a slot to write; `None` when it closes.
fn next_job(shared: &Shared) -> Option<Job> {
    let mut state = shared.state.lock().unwrap();
    loop {
        if state.closed {
            return None;
        }
        if let Some(slot) = state.slots.front()
            && state.running
            && !state.pictures.is_empty()
        {
            let image = slot.image.clone().expect("retired slots were passed");
            return Some(Job {
                sequence: slot.sequence,
                image,
                release: slot.release,
            });
        }
        state = shared.changed.wait(state).unwrap();
    }
}

/// Whether `job`'s slot is still first and holds an image.
fn is_current(state: &State, job: &Job) -> bool {
    !state.closed
        && state
            .slots
            .front()
            .is_some_and(|slot| slot.sequence == job.sequence && slot.image.is_some())
}

/// Waits for the slot's release fence; false when the slot stops being
/// current first.
fn wait_release(shared: &Shared, job: &Job) -> bool {
    if job.release == NativeSyncHandle::default() {
        return true;
    }
    // ReleaseFrame admits only syncpoint fences; NvRm fences carry the low
    // 32 bits of the value.
    let syncpoint = !job.release.counter;
    let threshold = job.release.value as u32;
    loop {
        match shared
            .syncpoints
            .wait(syncpoint, threshold, CANCELLATION_CHECK_PERIOD)
        {
            Ok(true) => return true,
            Ok(false) => {
                if !is_current(&shared.state.lock().unwrap(), job) {
                    return false;
                }
            }
            Err(_) => return false,
        }
    }
}

/// The oldest decoded picture and the cancellation epoch, if `job` is
/// current.
fn take_picture(shared: &Shared, job: &Job) -> Option<(Picture, u64)> {
    let mut state = shared.state.lock().unwrap();
    if !is_current(&state, job) {
        return None;
    }
    let picture = state.pictures.pop_front()?;
    if state.pictures.is_empty() {
        // The decoding thread may take a picture it holds back.
        shared.changed.notify_all();
    }
    Some((picture, state.epoch))
}

/// A decoded frame's way into the job's slot.
struct Output<'a> {
    job: &'a Job,
    picture: &'a Picture,
    epoch: u64,
}

impl Output<'_> {
    /// Whether the slot is still first and nothing cancelled the frame.
    fn current(&self, state: &State) -> bool {
        state.epoch == self.epoch && is_current(state, self.job)
    }

    /// Passes the slot's threshold with `frame` and those of the retired
    /// slots behind it, and ends the stream after an end-of-stream frame
    /// unless a later stream has frames submitted.
    fn finish(&self, shared: &Shared, state: &mut State, frame: Frame) {
        state.slots.pop_front();
        shared.increment();
        state.push_frame(frame);
        if frame.end_of_stream && self.picture.number + 1 == state.next_number {
            state.end = Some(StreamEnd::Frame);
        }
        shared.pass_slots(state);
    }

    /// Writes the picture to the job's image, cropped to it, and passes the
    /// slot's threshold, unless the slot was cancelled or retired meanwhile.
    fn write(&self, shared: &Shared, surface: &Surface, staging: &mut Vec<u8>) {
        let image = &self.job.image;
        let Some(write) = image.lock_live() else {
            // The pool was finalized under the slot: no picture can reach it.
            let mut state = shared.state.lock().unwrap();
            if is_current(&state, self.job) {
                state.slots.front_mut().expect("current slot").image = None;
                shared.pass_slots(&mut state);
            }
            return;
        };
        if !self.current(&shared.state.lock().unwrap()) {
            return;
        }
        let width = (surface.width() as u32).min(image.layout.width);
        let height = (surface.height() as u32).min(image.layout.height);
        let result =
            match image.layout.format {
                PixelFormat::Nv12 => write_nv12(image, surface, width, height, staging)
                    .map_err(WriteFrameError::Memory),
                PixelFormat::Rgba8 => write_rgba(image, surface, width, height, staging)
                    .map_err(WriteFrameError::Memory),
                PixelFormat::Rgba8Block => write_rgba_block(image, surface, width, height, staging),
            };
        if let Err(error) = result {
            log::error!(target: "ServiceGsv", "picture not written to image {}: {error}", image.handle);
            return;
        }
        drop(write);
        let mut state = shared.state.lock().unwrap();
        if self.current(&state) {
            let frame = Frame {
                image: image.handle,
                width,
                height,
                presentation_us: self.picture.presentation_us,
                end_of_stream: self.picture.end_of_stream,
            };
            self.finish(shared, &mut state, frame);
        }
    }

    /// Reports an end-of-stream frame without pixels in the job's slot, for
    /// a last frame that shows no picture.
    fn end_without_picture(&self, shared: &Shared) {
        let mut state = shared.state.lock().unwrap();
        if self.current(&state) {
            let frame = Frame {
                image: self.job.image.handle,
                presentation_us: self.picture.presentation_us,
                end_of_stream: true,
                ..state.last
            };
            self.finish(shared, &mut state, frame);
        }
    }
}

/// Writes the top-left `width` by `height` pixels of the surface as
/// pitch-linear NV12 to `image`: luma rows, then interleaved U and V rows at
/// half height.
fn write_nv12(
    image: &PoolImage,
    surface: &Surface,
    width: u32,
    height: u32,
    staging: &mut Vec<u8>,
) -> Result<(), jinnxd_memory::GuestMemoryError> {
    let pitch = image.layout.pitch as usize;
    let (width, height) = (width as usize, height as usize);
    let (stride, uv_stride) = (surface.stride() as usize, surface.uv_stride() as usize);
    let (uv_width, uv_height) = (width.div_ceil(2), height.div_ceil(2));
    staging.clear();
    staging.resize(pitch * (height + uv_height), 0);
    let (luma, chroma) = staging.split_at_mut(pitch * height);
    for (row, out) in luma.chunks_exact_mut(pitch).enumerate() {
        out[..width].copy_from_slice(&surface.y_plane()[row * stride..][..width]);
    }
    let (u, v) = (surface.u_plane(), surface.v_plane());
    for (row, out) in chroma.chunks_exact_mut(pitch).enumerate() {
        let (u, v) = (
            &u[row * uv_stride..][..uv_width],
            &v[row * uv_stride..][..uv_width],
        );
        for (pair, (&u, &v)) in out.chunks_exact_mut(2).zip(u.iter().zip(v)) {
            pair.copy_from_slice(&[u, v]);
        }
    }
    let view = image.memory.device_view();
    view.write(image.address, luma)?;
    view.write(image.address + image.layout.luma_size, chroma)
}

/// Fixed-point Q8 coefficients for limited-range BT.709 YUV to RGBA8888.
const BT709_Y_SCALE: i32 = 298;
const BT709_RV_SCALE: i32 = 459;
const BT709_GU_SCALE: i32 = 55;
const BT709_GV_SCALE: i32 = 136;
const BT709_BU_SCALE: i32 = 541;
const YUV_LUMA_OFFSET: i32 = 16;
const YUV_CHROMA_OFFSET: i32 = 128;
const FIXED_ROUND: i32 = 128;
const FIXED_SHIFT: u32 = 8;

/// Converts one limited-range BT.709 YUV sample to opaque RGBA8888.
#[inline]
fn yuv_to_rgba(y: u8, u: u8, v: u8) -> [u8; 4] {
    let c = (i32::from(y) - YUV_LUMA_OFFSET).max(0);
    let d = i32::from(u) - YUV_CHROMA_OFFSET;
    let e = i32::from(v) - YUV_CHROMA_OFFSET;
    let y_term = BT709_Y_SCALE * c + FIXED_ROUND;
    let r = ((y_term + BT709_RV_SCALE * e) >> FIXED_SHIFT).clamp(0, 255) as u8;
    let g = ((y_term - BT709_GU_SCALE * d - BT709_GV_SCALE * e) >> FIXED_SHIFT).clamp(0, 255) as u8;
    let b = ((y_term + BT709_BU_SCALE * d) >> FIXED_SHIFT).clamp(0, 255) as u8;
    [r, g, b, u8::MAX]
}

/// Writes the top-left `width` by `height` pixels of the 4:2:0 YUV surface as
/// pitch-linear RGBA8888 to `image`.
fn write_rgba(
    image: &PoolImage,
    surface: &Surface,
    width: u32,
    height: u32,
    staging: &mut Vec<u8>,
) -> Result<(), jinnxd_memory::GuestMemoryError> {
    let pitch = image.layout.pitch as usize;
    staging.clear();
    staging.resize(pitch * height as usize, 0);
    for (row, out) in staging.chunks_exact_mut(pitch).enumerate() {
        rgba_row(surface, row, width as usize, out);
    }
    image.memory.device_view().write(image.address, staging)
}

/// Converts the first `width` pixels of `row` of the 4:2:0 YUV surface to
/// RGBA8888 at the start of `out`.
fn rgba_row(surface: &Surface, row: usize, width: usize, out: &mut [u8]) {
    let y_row = &surface.y_plane()[row * surface.stride() as usize..][..width];
    let uv_offset = (row >> 1) * surface.uv_stride() as usize;
    let u_row = &surface.u_plane()[uv_offset..];
    let v_row = &surface.v_plane()[uv_offset..];
    for (col, (&y, pixel)) in y_row.iter().zip(out.chunks_exact_mut(4)).enumerate() {
        let uv_col = col >> 1;
        pixel.copy_from_slice(&yuv_to_rgba(y, u_row[uv_col], v_row[uv_col]));
    }
}

#[derive(Debug)]
enum WriteFrameError {
    Memory(jinnxd_memory::GuestMemoryError),
    BlockLayout(super::GsvError),
    Swizzle(jinnxd_texture::LayoutError),
}

impl std::fmt::Display for WriteFrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Memory(error) => write!(f, "{error}"),
            Self::BlockLayout(error) => write!(f, "invalid block layout: {error}"),
            Self::Swizzle(error) => write!(f, "block-linear swizzle failed: {error}"),
        }
    }
}

/// Writes the top-left `width` by `height` pixels of the 4:2:0 YUV surface as
/// Turing block-linear RGBA8888 to `image`, matching Switch 2 NVN's native
/// image texture layout (`flags = DISPLAY | IMAGE`).
fn write_rgba_block(
    image: &PoolImage,
    surface: &Surface,
    width: u32,
    height: u32,
    staging: &mut Vec<u8>,
) -> Result<(), WriteFrameError> {
    let layout = image
        .layout
        .block_layout()
        .map_err(WriteFrameError::BlockLayout)?;
    let linear_pitch = (image.layout.width as usize) * 4;
    let linear_size = linear_pitch * (image.layout.height as usize);
    let guest_size = layout.guest_size();
    staging.clear();
    staging.resize(linear_size + guest_size, 0);
    let (linear, guest) = staging.split_at_mut(linear_size);
    for (row, out) in linear
        .chunks_exact_mut(linear_pitch)
        .take(height as usize)
        .enumerate()
    {
        rgba_row(surface, row, width as usize, out);
    }
    layout
        .swizzle(linear, guest)
        .map_err(WriteFrameError::Swizzle)?;
    image
        .memory
        .device_view()
        .write(image.address, guest)
        .map_err(WriteFrameError::Memory)
}
