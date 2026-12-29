//! Video decoding: the creator session of supervisor commands 902, 905 and
//! 906, the decoder sessions it creates and the encoder creator session of
//! command 1002.
//!
//! A decoder session decodes H.264, VP8, VP9 or AV1 with the host's FFmpeg
//! into the NV12 or RGBA8888 images of a decoder image pool. Encoders are
//! unsupported: their configurations are refused.
use super::{
    Failure, GsvError,
    decode_worker::{self, INPUT_CAPACITY, Input, Shared, State},
    native::NativeObjects,
    protocol::{
        self, BindFrame, Configure, InitializeDecoder, NativeSyncHandle, ReleaseFrame, Request,
        Submit, UnbindFrame,
    },
    tipc,
};
use crate::{application::wire, nv::NvDriver};
use jinnxd_codec::{FrameCodec, FrameDecoder};
use jinnxd_gpu::MAX_SYNCPOINTS;
use jinnxd_ipc::{
    BufferArgument, BufferTransport, CommandSpec, Protocol, RequestContext, Service, ServiceFault,
    ServiceReply,
};
use jinnxd_kernel::event_pair;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// The `VideoDecoderInputFormat` value `InitializeH264Decoder*` passes in
/// commands 200..=202 and 210. A session initialized with it takes command
/// 101's send buffer as H.264 parameter-set bytes (`configData`) when the
/// buffer names no media type.
const INPUT_FORMAT_PARAMETER_SETS: u32 = 1;
/// The Annex-B start code prefix that leads H.264 configuration data.
const ANNEX_B_START_CODE: [u8; 3] = [0, 0, 1];
/// The media types `Configure` names, by codec decoded.
const MEDIA_TYPES: [(&[u8], FrameCodec); 3] = [
    (b"video/av1", FrameCodec::Av1),
    (b"video/vp8", FrameCodec::Vp8),
    (b"video/vp9", FrameCodec::Vp9),
];
/// The prefix of every media type `Configure` names, decoded or not.
const MEDIA_TYPE_PREFIX: &[u8] = b"video/";
/// `GetFrame`'s result while no picture is written. nn::codec returns the
/// same result when no output buffer is ready.
const NO_FRAME: u32 = 0x1c286f;
/// `Submit`'s result while the input queue is full, 2111-3603. The SDK's
/// movie library returns it to the player as a status and keeps no frame.
const INPUT_FULL: u32 = 0x1c266f;

/// The session of supervisor commands 902, 905 and 906; command 1 creates a
/// decoder session.
pub(super) struct DecoderCreator {
    pub(super) nv: Arc<NvDriver>,
    pub(super) native: Arc<NativeObjects>,
}

impl Service for DecoderCreator {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        match id {
            1 => tipc(protocol, 0, 0),
            _ => None,
        }
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        match DecoderSession::new(&self.nv, self.native.clone()) {
            Ok(session) => wire::object(Arc::new(session)),
            Err(error) => crate::fault_reply(error.into()),
        }
    }
}

/// The session of supervisor command 1002. nn::codec opens it during video
/// initialization; it creates no encoder.
pub(super) struct EncoderCreator;

impl Service for EncoderCreator {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!("the encoder creator admits no command")
    }
}

/// A video decoder session.
struct DecoderSession {
    native: Arc<NativeObjects>,
    shared: Arc<Shared>,
    /// Images bound with `BindFrame` and not unbound.
    bound: Mutex<Vec<u32>>,
    /// The input event's handle, created by the first `GetInputEvent`.
    input_event: Mutex<Option<u32>>,
    /// `VideoDecoderInputFormat` recorded by `InitializeWith*Memory` (200..=202, 210).
    input_format: Mutex<Option<u32>>,
    /// The decode worker, started by `Configure`. It owns the FFmpeg
    /// context, so decoding never blocks the session's requests.
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl DecoderSession {
    fn new(nv: &NvDriver, native: Arc<NativeObjects>) -> Result<Self, GsvError> {
        let syncpoints = nv.runtime().syncpoints().clone();
        let syncpoint = syncpoints.allocate(false).map_err(GsvError::Syncpoint)?;
        Ok(Self {
            native,
            shared: Arc::new(Shared {
                state: Mutex::new(State::default()),
                changed: Condvar::new(),
                syncpoints,
                syncpoint,
            }),
            bound: Mutex::default(),
            input_event: Mutex::default(),
            input_format: Mutex::default(),
            worker: Mutex::default(),
        })
    }

    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, Failure> {
        match c.command_id {
            // `InitializeWithTransferMemory`, its 201 and 202 variants and
            // `InitializeWithRemoteMemory`: FFmpeg needs no work memory, so
            // the handle is closed at once.
            200..=202 | 210 => {
                let request: InitializeDecoder = protocol::decode(c)?;
                let handle = super::copied_handle(c)?;
                crate::receiving_host(c.host)?.close_handle(handle)?;
                *self.input_format.lock().unwrap() = Some(request.input_format);
                stub!(
                    "InitializeVideoDecoder",
                    "command" = c.command_id,
                    "workSize" = format!("{:#x}", request.work_size),
                    "inputFormat" = request.input_format,
                    "outputFormat" = request.output_format,
                );
            }
            101 => self.configure(c)?,
            3 => return self.input_event(c),
            6 => {
                self.shared.state.lock().unwrap().start();
                self.shared.changed.notify_all();
            }
            // `Stop` ends the stream: queued images report end-of-stream
            // frames. `Flush` drops queued frames and keeps images queued for
            // the next pictures.
            207 => self.shared.stop(),
            8 => self.shared.state.lock().unwrap().cancel(),
            115 => self.finalize(),
            109 | 400 => return self.submit(c),
            311 => {
                let BindFrame { image } = protocol::decode(c)?;
                return self.queue(image, NativeSyncHandle::default(), Queue::Bind);
            }
            314 => {
                let ReleaseFrame { image, release } = protocol::decode(c)?;
                let valid = release == NativeSyncHandle::default()
                    || (release.mode == 0 && (!release.counter as usize) < MAX_SYNCPOINTS);
                if !valid {
                    return Err(GsvError::UnsupportedSyncHandle(release.counter).into());
                }
                return self.queue(image, release, Queue::Release);
            }
            212 => {
                let UnbindFrame { image } = protocol::decode(c)?;
                let mut bound = self.bound.lock().unwrap();
                let index = bound
                    .iter()
                    .position(|&handle| handle == image)
                    .ok_or(GsvError::ImageNotBound(image))?;
                bound.swap_remove(index);
                drop(bound);
                self.shared.retire(Some(image));
            }
            213 => return Ok(self.frame()),
            _ => unreachable!(),
        }
        Ok(ServiceReply::default())
    }

    /// `Configure`: H.264, VP8, VP9 and AV1 are decoded. A media type names
    /// the codec; otherwise a session initialized with
    /// [`INPUT_FORMAT_PARAMETER_SETS`] takes the buffer as H.264 parameter
    /// sets. Opening FFmpeg here reports a missing library or decoder before
    /// any frame is submitted.
    fn configure(&self, c: &mut RequestContext<'_>) -> Result<(), Failure> {
        let Configure { width, height } = protocol::decode(c)?;
        let buffer = wire::read(c, wire::send_alias(c, 0)?)?;
        let end = buffer
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(buffer.len());
        let name = &buffer[..end];
        let named_codec = MEDIA_TYPES
            .iter()
            .find_map(|&(media_type, codec)| (media_type == name).then_some(codec));
        let input_format = *self.input_format.lock().unwrap();
        let (codec, config_data) = match named_codec {
            Some(codec) => (codec, Vec::new()),
            None if input_format == Some(INPUT_FORMAT_PARAMETER_SETS)
                && !name.starts_with(MEDIA_TYPE_PREFIX) =>
            {
                if !buffer.is_empty() && !starts_with_start_code(&buffer) {
                    return Err(GsvError::H264ConfigurationNotAnnexB.into());
                }
                (FrameCodec::H264, buffer)
            }
            None => {
                let name = String::from_utf8_lossy(name).into();
                return Err(GsvError::UnsupportedCodec(name).into());
            }
        };
        let mut worker = self.worker.lock().unwrap();
        if worker.is_some() {
            return Err(GsvError::AlreadyConfigured.into());
        }
        let decoder =
            FrameDecoder::open_with_config(codec, config_data).map_err(GsvError::Codec)?;
        let shared = self.shared.clone();
        let thread = std::thread::Builder::new()
            .name("gsv-video".into())
            .spawn(move || decode_worker::run(&shared, decoder, width, height))
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        *worker = Some(thread);
        Ok(())
    }

    /// `GetInputEvent`: a copy of the event that asks for each frame.
    fn input_event(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, Failure> {
        let mut handle = self.input_event.lock().unwrap();
        if let Some(handle) = *handle {
            return Ok(wire::copy_handle(handle));
        }
        let host = crate::receiving_host(c.host)?;
        let (read, write) = event_pair(&host.scheduler_wake());
        let exported = host
            .export_readable_event(&read)
            .map_err(|error| ServiceFault::Host(error.result_code()))?;
        self.shared.state.lock().unwrap().open_input_event(write);
        Ok(wire::copy_handle(*handle.insert(exported)))
    }

    /// `Submit`: queues one compressed frame and starts a new stream after an
    /// ended one. The reply's u64 is the bytes accepted, the whole frame; a
    /// full queue accepts nothing but an end-of-stream frame, without which
    /// the movie would not end, and answers [`INPUT_FULL`].
    fn submit(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, Failure> {
        let request: Submit = protocol::decode(c)?;
        let range = wire::send_alias(c, 0)?;
        let size = usize::try_from(range.size).map_err(|_| GsvError::InputTooLarge)?;
        let mut state = self.shared.state.lock().unwrap();
        if state.inputs.len() >= INPUT_CAPACITY && !request.end_of_stream {
            state.refuse_input(request.presentation_us);
            return Ok(ServiceReply::error(INPUT_FULL));
        }
        let mut bitstream = state.spare.pop().unwrap_or_default();
        bitstream.resize(size, 0);
        c.host
            .read(range.address, &mut bitstream)
            .map_err(ServiceFault::Host)?;
        let number = state.next_number;
        state.next_number += 1;
        state.push_input(Input {
            bitstream,
            number,
            presentation_us: request.presentation_us,
            end_of_stream: request.end_of_stream,
        });
        let lost = state.take_lost(request.presentation_us);
        drop(state);
        self.shared.changed.notify_all();
        if lost != 0 {
            log::warn!(
                target: "ServiceGsv",
                "video frames lost: {lost}, refused by a full queue and not submitted again"
            );
        }
        Ok(wire::data(range.size.to_le_bytes()))
    }

    /// `BindFrame` and `ReleaseFrame`: queues a pool image for a picture.
    /// The reply is the handle that signals when the picture is written.
    fn queue(
        &self,
        image: u32,
        release: NativeSyncHandle,
        queue: Queue,
    ) -> Result<ServiceReply, Failure> {
        let pool_image = self.native.pool_image(image)?;
        let mut bound = self.bound.lock().unwrap();
        let is_bound = bound.contains(&image);
        let mut state = self.shared.state.lock().unwrap();
        match queue {
            Queue::Bind if is_bound => return Err(GsvError::ImageAlreadyBound(image).into()),
            Queue::Bind => bound.push(image),
            Queue::Release if !is_bound => return Err(GsvError::ImageNotBound(image).into()),
            Queue::Release if state.is_queued(image) => {
                return Err(GsvError::ImageAlreadyQueued(image).into());
            }
            Queue::Release => {}
        }
        let handle = self.shared.queue_slot(&mut state, pool_image, release);
        Ok(wire::data(handle.encode()))
    }

    /// `GetFrame`: the oldest frame not yet reported, `{u32 image, u32
    /// width, u32 height, u32 width, u32 height, u32 color space, u64
    /// presentation time in nanoseconds, u8 end of stream}`. The second size
    /// pair and the color space are undocumented; they repeat the picture
    /// size and report 0. TIPC data is whole words, so the reply pads the
    /// end-of-stream byte to a word.
    fn frame(&self) -> ServiceReply {
        let Some(frame) = self.shared.state.lock().unwrap().frames.pop_front() else {
            return ServiceReply::error(NO_FRAME);
        };
        let mut reply = [0; 0x24];
        for (index, word) in [
            frame.image,
            frame.width,
            frame.height,
            frame.width,
            frame.height,
            0,
        ]
        .into_iter()
        .enumerate()
        {
            reply[index * 4..][..4].copy_from_slice(&word.to_le_bytes());
        }
        let presentation_ns = frame.presentation_us.wrapping_mul(1000);
        reply[0x18..0x20].copy_from_slice(&presentation_ns.to_le_bytes());
        reply[0x20] = u8::from(frame.end_of_stream);
        wire::data(reply)
    }

    /// `Finalize`: cancels decoding and unbinds every image, waiting for
    /// writes in progress.
    fn finalize(&self) {
        {
            let mut state = self.shared.state.lock().unwrap();
            state.running = false;
            state.cancel();
        }
        self.bound.lock().unwrap().clear();
        self.shared.retire(None);
    }
}

/// Which command queues an image.
#[derive(Clone, Copy)]
enum Queue {
    /// `BindFrame`: the image is new to the session.
    Bind,
    /// `ReleaseFrame`: the application returns a bound image it was given.
    Release,
}

impl Drop for DecoderSession {
    fn drop(&mut self) {
        self.shared.close();
        let worker = self.worker.get_mut().unwrap().take();
        if worker.is_some_and(|worker| worker.join().is_err()) {
            log::error!(target: "ServiceGsv", "video decode worker panicked");
        }
        self.shared
            .syncpoints
            .release(self.shared.syncpoint)
            .expect("the session allocated its syncpoint");
    }
}

/// `count` send buffers.
fn send_buffers(count: usize) -> Vec<BufferArgument> {
    let buffer = BufferArgument {
        input: true,
        transport: BufferTransport::MapAlias { mode: 0 },
    };
    vec![buffer; count]
}

impl Service for DecoderSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        let with_buffers = |size, count| {
            tipc(protocol, size, 0).map(|spec| CommandSpec {
                buffers: send_buffers(count),
                ..spec
            })
        };
        match id {
            200 | 210 => tipc(protocol, InitializeDecoder::SIZE, 1),
            201 => tipc(protocol, InitializeDecoder::WITH_FLAG_SIZE, 1),
            202 => tipc(protocol, InitializeDecoder::WITH_FLAG_AND_VALUE_SIZE, 1),
            101 => with_buffers(Configure::SIZE, 1),
            109 => with_buffers(Submit::SIZE, 1),
            400 => with_buffers(Submit::SIZE, 2),
            3 | 6 | 207 | 8 | 115 | 213 => tipc(protocol, 0, 0),
            311 => tipc(protocol, BindFrame::SIZE, 0),
            314 => tipc(protocol, ReleaseFrame::SIZE, 0),
            212 => tipc(protocol, UnbindFrame::SIZE, 0),
            _ => None,
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        super::reply(self.handle(c))
    }
}

/// Whether `bytes` start with an Annex-B start code, of three bytes or of
/// four with a leading zero.
fn starts_with_start_code(bytes: &[u8]) -> bool {
    bytes.starts_with(&ANNEX_B_START_CODE)
        || bytes
            .strip_prefix(&[0])
            .is_some_and(|rest| rest.starts_with(&ANNEX_B_START_CODE))
}
