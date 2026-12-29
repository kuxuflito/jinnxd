//! Decoder image pools and video decoder sessions, driven with encoded TIPC
//! requests through session dispatch.
use super::super::{GraphicsSupervisor, GraphicsSystem};
use super::descriptor;
use crate::audio_receiver_fixture::{Receiver, session};
use crate::display::{DisplayManager, DisplayProcesses};
use crate::nv::NvDriver;
use jinnxd_ipc::{CmifAlignment, DispatchOutcome, Message, ServiceReply, ServiceSession};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::GuestMemory;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct NoProcesses;
impl DisplayProcesses for NoProcesses {
    fn memory(&self, _: u64) -> Option<RetainedProcessMemory> {
        None
    }
}

/// A pitch-linear NV12 preference of 64x48 pixels: 256-byte rows, a 0x3000
/// luma plane and 0x1800 of chroma, so 0x5000 bytes per image.
const IMAGE_SIZE: u64 = 0x5000;
const POOL_IMAGES: u32 = 2;

fn preference() -> [u8; 0x40] {
    let mut preference = [0; 0x40];
    preference[4..8].copy_from_slice(&0xau32.to_le_bytes());
    preference[8..12].copy_from_slice(&(63u32 | 47 << 16).to_le_bytes());
    preference
}

pub(super) struct Fixture {
    pub(super) receiver: Receiver,
    nv: Arc<NvDriver>,
    system: Arc<GraphicsSystem>,
    supervisor: ServiceSession,
}

impl Fixture {
    /// A supervisor with the receiver registered as its process and native
    /// memory 1 bound for two pool images.
    pub(super) fn new() -> Self {
        let receiver = Receiver::new();
        let nv = NvDriver::new(jinnxd_gpu::GpuRuntime::new().0, &receiver.server);
        let display = DisplayManager::new(
            nv.clone(),
            Arc::new(NoProcesses),
            Arc::new(crate::applet::state::AppletState::new(
                &receiver.server.scheduler_wake(),
            )),
            Arc::default(),
            Arc::default(),
            true,
            Arc::new(|| (0, 1_000_000_000)),
        )
        .unwrap();
        let system = GraphicsSystem::new(nv.clone(), display);
        let mut f = Self {
            receiver,
            nv,
            supervisor: session(Arc::new(GraphicsSupervisor::new(system.clone()))),
            system,
        };
        let process = f.receiver.server.export_process(f.receiver.process.clone());
        f.supervisor(11, &[], &[process.unwrap()]);
        let size = IMAGE_SIZE * u64::from(POOL_IMAGES);
        let create = [&[0u8; 4][..], &size.to_le_bytes()].concat();
        let memory = f.supervisor(111, &create, &[]).data;
        let address = f.receiver.heap + 0x10000;
        let bind = [
            &memory[..],
            &address.to_le_bytes(),
            &size.to_le_bytes(),
            &[0; 16],
        ]
        .concat();
        f.supervisor(114, &bind, &[]);
        f
    }

    pub(super) fn supervisor(&mut self, id: u32, data: &[u8], copies: &[u32]) -> ServiceReply {
        call(
            &mut self.receiver,
            &mut self.supervisor,
            id,
            data,
            copies,
            &[],
        )
    }

    /// A supervisor request that must fault.
    fn supervisor_fails(&mut self, id: u32, data: &[u8]) -> bool {
        self.supervisor_fails_with(id, data, &[])
    }

    /// A supervisor request with copied handles that must fault.
    pub(super) fn supervisor_fails_with(&mut self, id: u32, data: &[u8], copies: &[u32]) -> bool {
        dispatch(
            &mut self.receiver,
            &mut self.supervisor,
            id,
            data,
            copies,
            &[],
        )
        .is_none()
    }

    /// A decoder session from the creator of command 902.
    fn decoder(&mut self) -> ServiceSession {
        self.supervisor(902, &[], &[]);
        let mut creator = self.receiver.children.pop().unwrap();
        call(&mut self.receiver, &mut creator, 1, &[], &[], &[]);
        self.receiver.children.pop().unwrap()
    }

    /// The pool's first image handle.
    fn create_pool(&mut self) -> u32 {
        let request = [
            &preference()[..],
            &POOL_IMAGES.to_le_bytes(),
            &1u32.to_le_bytes(),
        ]
        .concat();
        u32_at(&self.supervisor(911, &request, &[]).data, 0)
    }
}

/// Sends a TIPC request with `copies` copied handles and `send` send buffers,
/// and returns the reply, or `None` for a fault.
fn dispatch(
    receiver: &mut Receiver,
    target: &mut ServiceSession,
    id: u32,
    data: &[u8],
    copies: &[u32],
    send: &[(u64, u64)],
) -> Option<ServiceReply> {
    let mut words = vec![
        (id + 16) | (send.len() as u32) << 20,
        data.len().div_ceil(4) as u32 | u32::from(!copies.is_empty()) << 31,
    ];
    if !copies.is_empty() {
        words.push((copies.len() as u32) << 1);
        words.extend(copies);
    }
    for &(address, size) in send {
        words.extend(descriptor(address, size));
    }
    let mut bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    bytes.extend(data);
    bytes.resize(0x100, 0);
    let _callback = receiver.thread.enter_callback();
    let message = Message::decode(&bytes).unwrap();
    match target.dispatch(&message, CmifAlignment::MessageStart, receiver) {
        DispatchOutcome::Reply(response) if response.reply.fault.is_none() => Some(response.reply),
        DispatchOutcome::Reply(_) | DispatchOutcome::Fault(_) => None,
        _ => panic!("gsv sessions reply to every TIPC request"),
    }
}

/// As [`dispatch`], for a request that must succeed.
fn call(
    receiver: &mut Receiver,
    target: &mut ServiceSession,
    id: u32,
    data: &[u8],
    copies: &[u32],
    send: &[(u64, u64)],
) -> ServiceReply {
    let reply = dispatch(receiver, target, id, data, copies, send);
    let reply = reply.unwrap_or_else(|| panic!("gsv command {id} faulted"));
    assert_eq!(reply.result, 0, "gsv command {id}");
    reply
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

/// The result of a refused request.
const REFUSED: u32 = 0x7d46f;
/// `Submit`'s result while the input queue is full.
const INPUT_FULL: u32 = 0x1c266f;
/// `GetFrame`'s result while no frame is ready.
const NO_FRAME: u32 = 0x1c286f;

/// The pool commands agree on one layout, the pool holds its native memory
/// until it is finalized, and its images are gone afterwards.
#[test]
fn decoder_pool_layout_and_lifetime() {
    let mut f = Fixture::new();
    let request = [&preference()[..], &POOL_IMAGES.to_le_bytes()].concat();
    let size = f.supervisor(991, &request, &[]).data;
    assert_eq!(u64_at(&size, 0), IMAGE_SIZE * u64::from(POOL_IMAGES));
    assert_eq!(u64_at(&size, 8), 0x1000);

    let base = f.create_pool();
    let second = f.supervisor(961, &(base + 1).to_le_bytes(), &[]).data;
    assert_eq!(second.len(), 0x80);
    assert_eq!(second[0], 0xa);
    assert_eq!(u32_at(&second, 8), IMAGE_SIZE as u32);
    assert_eq!(u64_at(&second, 0x10), 0x100);
    assert_eq!(u32_at(&second, 0x18), IMAGE_SIZE as u32 + 0x3000);
    assert_eq!(u64_at(&second, 0x20), 0x100);

    assert!(f.supervisor_fails(112, &1u32.to_le_bytes()));
    f.supervisor(912, &base.to_le_bytes(), &[]);
    assert!(f.supervisor_fails(961, &(base + 1).to_le_bytes()));
    f.supervisor(112, &1u32.to_le_bytes(), &[]);

    // Output format 3 (kind 1) gets the same layout; block-linear NV12
    // (kind 0xd) is refused with a result.
    let mut format_3 = request.clone();
    format_3[4] = 1;
    assert_eq!(f.supervisor(991, &format_3, &[]).data, size);
    let mut block_linear = request;
    block_linear[4] = 0xd;
    let refused = dispatch(
        &mut f.receiver,
        &mut f.supervisor,
        991,
        &block_linear,
        &[],
        &[],
    );
    assert_eq!(refused.map(|reply| reply.result), Some(REFUSED));
}

/// Queued images' handles count on one syncpoint in queue order. `Stop`
/// passes every queued threshold, reporting an end-of-stream frame for each
/// bound image and none for an image unbound before it was written.
#[test]
fn stop_ends_the_stream_in_every_queued_image() {
    let mut f = Fixture::new();
    let base = f.create_pool();
    let mut decoder = f.decoder();
    let r = &mut f.receiver;
    let bind = |image: u32| [&image.to_le_bytes()[..], &[0; 12]].concat();
    let first = call(r, &mut decoder, 311, &bind(base), &[], &[]).data;
    let second = call(r, &mut decoder, 311, &bind(base + 1), &[], &[]).data;
    let syncpoint = !u32_at(&first, 0);
    assert_eq!(!u32_at(&second, 0), syncpoint);
    assert_eq!(u64_at(&second, 8), u64_at(&first, 8) + 1);
    let rebind = dispatch(r, &mut decoder, 311, &bind(base), &[], &[]);
    assert_eq!(rebind.map(|reply| reply.result), Some(REFUSED));

    let syncpoints = f.nv.runtime().syncpoints().clone();
    let before = syncpoints.value(syncpoint).unwrap();
    let unbind = [&(base + 1).to_le_bytes()[..], &[0; 28]].concat();
    call(r, &mut decoder, 212, &unbind, &[], &[]);
    // The unbound slot waits behind the first, which is still unwritten.
    assert_eq!(syncpoints.value(syncpoint).unwrap(), before);
    call(r, &mut decoder, 207, &[], &[], &[]);
    let after = u64::from(syncpoints.value(syncpoint).unwrap());
    assert_eq!(after, u64_at(&second, 8));
    let frame = call(r, &mut decoder, 213, &[], &[], &[]).data;
    assert_eq!((u32_at(&frame, 0), frame[0x20]), (base, 1));
    let none = dispatch(r, &mut decoder, 213, &[], &[], &[]).unwrap();
    assert_eq!(none.result, NO_FRAME);
}

/// VP8 and VP9 are decoded; another codec is refused with a result, and so
/// is a decoded codec without FFmpeg.
#[test]
fn configure_refuses_codecs_it_cannot_decode() {
    let mut f = Fixture::new();
    let mut decoder = f.decoder();
    for (codec, expected) in [
        (&b"video/avc\0"[..], REFUSED),
        (b"video/vp9\0", decodable_result()),
    ] {
        let result = configure(&mut f.receiver, &mut decoder, codec);
        assert_eq!(result, expected, "{codec:?}");
    }
}

/// A VP9 clip of 64x48 pixels from the ffmpeg CLI, as whole frames.
fn vp9_frames(count: usize) -> Vec<Vec<u8>> {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/gsv-vp9");
    std::fs::create_dir_all(&dir).unwrap();
    let ivf = dir.join("clip.ivf");
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=10",
        ])
        .args([
            "-frames:v",
            &count.to_string(),
            "-c:v",
            "libvpx-vp9",
            "-auto-alt-ref",
            "0",
        ])
        .arg(&ivf)
        .status()
        .expect("ffmpeg CLI");
    assert!(status.success());
    let data = std::fs::read(&ivf).unwrap();
    let mut frames = Vec::new();
    let mut offset = usize::from(u16::from_le_bytes([data[6], data[7]]));
    while offset + 12 <= data.len() {
        let length = u32_at(&data, offset) as usize;
        frames.push(data[offset + 12..offset + 12 + length].to_vec());
        offset += 12 + length;
    }
    frames
}

/// A written picture is signalled and reported, and one behind an
/// unsignalled release fence waits for it. A last frame that shows no
/// picture reports an end-of-stream frame in the next image without writing
/// it. An image released after the end is not completed until `Stop`,
/// which reports an end-of-stream frame in it.
#[test]
#[ignore = "needs the host's FFmpeg libraries and the ffmpeg CLI with libvpx"]
fn vp9_image_released_after_the_end_waits_for_stop() {
    let frames = vp9_frames(2);
    let mut f = Fixture::new();
    let base = f.create_pool();
    let mut decoder = f.decoder();
    let syncpoints = f.nv.runtime().syncpoints().clone();
    let r = &mut f.receiver;
    let name = r.heap + 0x1000;
    r.memory.write(name, b"video/vp9\0").unwrap();
    let configure = [&64u32.to_le_bytes()[..], &48u32.to_le_bytes(), &[0; 24]].concat();
    call(r, &mut decoder, 101, &configure, &[], &[(name, 10)]);
    let bind = |image: u32| [&image.to_le_bytes()[..], &[0; 12]].concat();
    let written = call(r, &mut decoder, 311, &bind(base), &[], &[]).data;
    let input = r.heap + 0x2000;
    let submit = |r: &mut Receiver, decoder: &mut ServiceSession, frame: &[u8], end: u8| {
        r.memory.write(input, frame).unwrap();
        let request = [&100u64.to_le_bytes()[..], &[end]].concat();
        let buffer = [(input, frame.len() as u64)];
        call(r, decoder, 109, &request, &[], &buffer);
    };
    let wait =
        |handle: &[u8], timeout| syncpoints.wait(!u32_at(handle, 0), u32_at(handle, 8), timeout);
    let (soon, late) = (Duration::from_millis(100), Duration::from_secs(5));
    // The luma plane: 48 rows of 256 bytes.
    let luma = |r: &Receiver, image: u64| {
        let mut luma = vec![0; 0x3000];
        r.memory
            .read(r.heap + 0x10000 + image * IMAGE_SIZE, &mut luma)
            .unwrap();
        luma
    };
    submit(r, &mut decoder, &frames[0], 0);
    call(r, &mut decoder, 6, &[], &[], &[]);
    assert_eq!(wait(&written, late), Ok(true));
    let frame = call(r, &mut decoder, 213, &[], &[], &[]).data;
    assert_eq!(&frame[..12], [base, 64, 48].map(u32::to_le_bytes).concat());
    assert_eq!((u64_at(&frame, 0x18), frame[0x20]), (100_000, 0));
    let first = luma(r, 0);
    assert!(first.iter().any(|&sample| sample != 0));

    // Released behind a fence nothing has reached, the image is neither
    // written nor signalled until the fence is.
    let fence = syncpoints.allocate(false).unwrap();
    let threshold = syncpoints.reserve(fence, 1).unwrap();
    let release = |image: u32| {
        let fence = [
            &(!fence).to_le_bytes()[..],
            &[0; 4],
            &u64::from(threshold).to_le_bytes(),
        ];
        [&image.to_le_bytes()[..], &[0; 4], &fence.concat(), &[0; 8]].concat()
    };
    let fenced = call(r, &mut decoder, 314, &release(base), &[], &[]).data;
    submit(r, &mut decoder, &frames[1], 0);
    assert_eq!(wait(&fenced, soon), Ok(false));
    assert_eq!(luma(r, 0), first);
    syncpoints.increment(fence).unwrap();
    assert_eq!(wait(&fenced, late), Ok(true));
    assert_ne!(luma(r, 0), first);
    call(r, &mut decoder, 213, &[], &[], &[]);

    // Bytes that are no VP9 frame, marked as the stream's last.
    let ended = call(r, &mut decoder, 311, &bind(base + 1), &[], &[]).data;
    submit(r, &mut decoder, &[0; 16], 1);
    assert_eq!(wait(&ended, late), Ok(true));
    let frame = call(r, &mut decoder, 213, &[], &[], &[]).data;
    assert_eq!(
        (u32_at(&frame, 0), u32_at(&frame, 4), frame[0x20]),
        (base + 1, 64, 1)
    );
    assert!(luma(r, 1).iter().all(|&sample| sample == 0));

    // After the end, a released image waits until `Stop`.
    let released = call(r, &mut decoder, 314, &release(base), &[], &[]).data;
    assert_eq!(wait(&released, soon), Ok(false));
    call(r, &mut decoder, 207, &[], &[], &[]);
    assert_eq!(wait(&released, late), Ok(true));
    let frame = call(r, &mut decoder, 213, &[], &[], &[]).data;
    assert_eq!((u32_at(&frame, 0), frame[0x20]), (base, 1));
    drop(decoder);
    syncpoints.release(fence).unwrap();
}

/// A frame submitted while every surface holds a picture waits for the
/// receive its predecessor owes: FFmpeg gives a frame's picture only to the
/// receive after it, so a guest that takes each picture before the next gets
/// every one.
#[test]
#[ignore = "needs the host's FFmpeg libraries and the ffmpeg CLI with libvpx"]
fn vp9_frames_sent_with_no_free_surface_each_reach_a_slot() {
    // Four pictures fill the surfaces; the fifth frame's receive waits for
    // one, and the sixth frame must not be sent before it.
    const FRAMES: usize = 6;
    let frames = vp9_frames(FRAMES);
    let mut f = Fixture::new();
    let base = f.create_pool();
    let mut decoder = f.decoder();
    let syncpoints = f.nv.runtime().syncpoints().clone();
    let r = &mut f.receiver;
    let name = r.heap + 0x1000;
    r.memory.write(name, b"video/vp9\0").unwrap();
    let configure = [&64u32.to_le_bytes()[..], &48u32.to_le_bytes(), &[0; 24]].concat();
    call(r, &mut decoder, 101, &configure, &[], &[(name, 10)]);
    call(r, &mut decoder, 6, &[], &[], &[]);
    let input = r.heap + 0x2000;
    for (index, frame) in frames.iter().enumerate() {
        r.memory.write(input, frame).unwrap();
        let request = [&(index as u64).to_le_bytes()[..], &[0]].concat();
        let buffer = [(input, frame.len() as u64)];
        // A full input queue refuses the frame until the decoder takes one.
        while dispatch(r, &mut decoder, 109, &request, &[], &buffer)
            .expect("submit")
            .result
            == INPUT_FULL
        {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    // Long enough for a held receive, which the guest's wait would allow.
    std::thread::sleep(Duration::from_millis(100));
    // The guest takes each picture before it hands back an image, binding
    // each pool image once and then releasing it without a fence.
    for index in 0..FRAMES {
        let image = base + index as u32 % POOL_IMAGES;
        let ready = if index < POOL_IMAGES as usize {
            let bind = [&image.to_le_bytes()[..], &[0; 12]].concat();
            call(r, &mut decoder, 311, &bind, &[], &[]).data
        } else {
            let release = [&image.to_le_bytes()[..], &[0; 28]].concat();
            call(r, &mut decoder, 314, &release, &[], &[]).data
        };
        let wait = syncpoints.wait(
            !u32_at(&ready, 0),
            u32_at(&ready, 8),
            Duration::from_secs(5),
        );
        assert_eq!(wait, Ok(true), "picture {index}");
        let frame = call(r, &mut decoder, 213, &[], &[], &[]).data;
        assert_eq!(u32_at(&frame, 0), image, "picture {index}");
    }
}

/// The input event signals once for each submitted frame, also while the decoder waits for
/// frames, and the end of the stream is accepted however many frames are queued: a player that
/// submits one frame for each signal and ignores the results loses none. It signals again after
/// `Flush` and once a full queue has room, on which players wait that submit only on a signal.
#[test]
#[ignore = "needs the host's FFmpeg libraries"]
fn vp9_input_event_asks_for_each_frame_once() {
    let mut f = Fixture::new();
    let mut decoder = f.decoder();
    let r = &mut f.receiver;
    let name = r.heap + 0x1000;
    r.memory.write(name, b"video/vp9\0").unwrap();
    let configure = [&64u32.to_le_bytes()[..], &48u32.to_le_bytes(), &[0; 24]].concat();
    call(r, &mut decoder, 101, &configure, &[], &[(name, 10)]);
    let handle = call(r, &mut decoder, 3, &[], &[], &[]).copy_handles[0];
    let asked = r.server.readable_event_from_handle(handle).unwrap();
    let take = || {
        let signaled = asked.is_signaled();
        asked.clear();
        signaled
    };
    let input = r.heap + 0x2000;
    let submit = |r: &mut Receiver, decoder: &mut ServiceSession, end: u8| {
        let request = [&0u64.to_le_bytes()[..], &[end]].concat();
        dispatch(r, decoder, 109, &request, &[], &[(input, 16)])
            .expect("submit")
            .result
    };
    call(r, &mut decoder, 6, &[], &[], &[]);
    assert!(take());
    std::thread::sleep(Duration::from_millis(50));
    assert!(!take(), "asked for a second frame before the first");
    call(r, &mut decoder, 8, &[], &[], &[]);
    assert!(take(), "asked for no frame after a flush");

    // A stopped session takes no frame from the queue.
    call(r, &mut decoder, 207, &[], &[], &[]);
    let (mut accepted, mut signals) = (0, 0);
    while submit(r, &mut decoder, 0) == 0 {
        accepted += 1;
        signals += usize::from(take());
    }
    assert!(accepted > signals);
    assert_eq!(signals, 3, "asks while fewer than four frames are queued");
    assert_eq!(submit(r, &mut decoder, 1), 0);
    call(r, &mut decoder, 6, &[], &[], &[]);
    let limit = Instant::now() + Duration::from_secs(5);
    while !take() {
        assert!(Instant::now() < limit, "asked for no frame after a refusal");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The camera context and GameChat's session exist for the SDKs that open
/// them, and neither reports anything: the camera commands change nothing
/// and the chat event never signals.
#[test]
fn camera_and_chat_sessions_report_nothing_available() {
    let mut f = Fixture::new();
    f.supervisor(601, &[], &[]);
    f.supervisor(602, &1u64.to_le_bytes(), &[]);
    let mut camera = f.receiver.children.pop().unwrap();
    call(
        &mut f.receiver,
        &mut camera,
        29,
        &0x180u32.to_le_bytes(),
        &[],
        &[],
    );
    f.supervisor(603, &[], &[]);

    f.supervisor(1201, &[], &[]);
    f.supervisor(1202, &[], &[]);
    let mut chat = f.receiver.children.pop().unwrap();
    let id = u32_at(&call(&mut f.receiver, &mut chat, 1, &[], &[], &[]).data, 0);
    assert!(id <= 0x3ff);
    let event = call(&mut f.receiver, &mut chat, 11, &id.to_le_bytes(), &[], &[]);
    let readable = f
        .receiver
        .server
        .readable_event_from_handle(event.copy_handles[0])
        .unwrap();
    assert!(!readable.is_signaled());
}

/// Output format 2 lays out CPU pitch-linear RGBA8888 for kind 2 (descriptor
/// kind 8 via command 961) and GPU Turing block-linear RGBA8888 for kind 5
/// (`GpuOunceUserImageDescriptor` kind 1 via command 428, plus backing query on
/// `GraphicsSystem`).
#[test]
fn decoder_pool_rgba_layout_and_descriptor() {
    let mut f = Fixture::new();
    // Kind 2 (CPU pitch-linear 64x48 RGBA8888): pitch=256, image=0x3000.
    let mut pitch_pref = [0u8; 0x40];
    pitch_pref[4..8].copy_from_slice(&2u32.to_le_bytes());
    pitch_pref[8..12].copy_from_slice(&(63u32 | (47 << 16)).to_le_bytes());
    let expected_pitch_size = 0x3000u64;
    let calc_pitch_req = [&pitch_pref[..], &POOL_IMAGES.to_le_bytes()].concat();
    let calc_pitch = f.supervisor(991, &calc_pitch_req, &[]).data;
    assert_eq!(
        u64_at(&calc_pitch, 0),
        expected_pitch_size * u64::from(POOL_IMAGES)
    );
    assert_eq!(u64_at(&calc_pitch, 8), 0x1000);

    let init_pitch_req = [
        &pitch_pref[..],
        &POOL_IMAGES.to_le_bytes(),
        &1u32.to_le_bytes(),
    ]
    .concat();
    let pitch_base = u32_at(&f.supervisor(911, &init_pitch_req, &[]).data, 0);
    let second = f.supervisor(961, &(pitch_base + 1).to_le_bytes(), &[]).data;
    assert_eq!(second.len(), 0x80);
    assert_eq!(second[0], 8);
    assert_eq!(u32_at(&second, 8), expected_pitch_size as u32);
    assert_eq!(u64_at(&second, 0x10), 0x100);
    assert_eq!(u32_at(&second, 0x18), 0);
    assert_eq!(u64_at(&second, 0x20), 0);
    f.supervisor(912, &pitch_base.to_le_bytes(), &[]);

    // Kind 5 (GPU block-linear 64x48 RGBA8888): 4 GOBs wide x 48 rows (gob_blocks_y=8 -> 64 rows),
    // guest_size = 256 * 64 = 0x4000 (4 KiB aligned).
    let mut block_pref = [0u8; 0x40];
    block_pref[4..8].copy_from_slice(&5u32.to_le_bytes());
    block_pref[8..12].copy_from_slice(&(63u32 | (47 << 16)).to_le_bytes());
    let expected_block_size = 0x4000u64;
    let calc_block_req = [&block_pref[..], &POOL_IMAGES.to_le_bytes()].concat();
    let calc_block = f.supervisor(991, &calc_block_req, &[]).data;
    assert_eq!(
        u64_at(&calc_block, 0),
        expected_block_size * u64::from(POOL_IMAGES)
    );
    let init_block_req = [
        &block_pref[..],
        &POOL_IMAGES.to_le_bytes(),
        &1u32.to_le_bytes(),
    ]
    .concat();
    let block_base = u32_at(&f.supervisor(911, &init_block_req, &[]).data, 0);
    // QueryNativeImage (428) returns GpuOunceUserImageDescriptor kind 1.
    let query = f.supervisor(428, &(block_base + 1).to_le_bytes(), &[]).data;
    assert_eq!(query.len(), 0x94);
    assert_eq!(u64_at(&query, 0), 0);
    assert_eq!(u64_at(&query, 8), 0);
    assert_eq!(u32_at(&query, 0x10), 1);
    assert_eq!(u32_at(&query, 0x18), 63u32 | (47 << 16));
    assert_eq!(u32_at(&query, 0x30), 1);
    assert_eq!(u32_at(&query, 0x34), 1);
    assert_eq!(u32_at(&query, 0x3c), expected_block_size as u32);
    // GraphicsSystem exposes the image's guest backing to jinnxd-nvn.
    let expected_addr = f.receiver.heap + 0x10000 + expected_block_size;
    assert_eq!(
        f.system
            .native_image_backing(f.receiver.process.id, block_base + 1),
        Some((expected_addr, expected_block_size))
    );
}

/// Initializes `decoder` with command 201 for input format 1, the value
/// `InitializeH264Decoder*` sets: work size 0x1000, mode 1, output format 3
/// (NV12) and flag 0.
fn initialize_for_parameter_sets(f: &mut Fixture, decoder: &mut ServiceSession) {
    let handle = f
        .receiver
        .server
        .export_process(f.receiver.process.clone())
        .unwrap();
    let init = [
        &0x1000u64.to_le_bytes()[..],
        &1u32.to_le_bytes(),
        &1u32.to_le_bytes(),
        &3u32.to_le_bytes(),
        &0u32.to_le_bytes(),
    ]
    .concat();
    call(&mut f.receiver, decoder, 201, &init, &[handle], &[]);
}

/// Sends `Configure` for 64x48 pictures with `buffer` written at the heap's
/// second page, and returns its result.
fn configure(r: &mut Receiver, decoder: &mut ServiceSession, buffer: &[u8]) -> u32 {
    let address = r.heap + 0x1000;
    r.memory.write(address, buffer).unwrap();
    let configure = [&64u32.to_le_bytes()[..], &48u32.to_le_bytes(), &[0; 24]].concat();
    let send = [(address, buffer.len() as u64)];
    dispatch(r, decoder, 101, &configure, &[], &send)
        .unwrap()
        .result
}

/// The result of a configuration the host decodes, which depends on FFmpeg.
fn decodable_result() -> u32 {
    if jinnxd_codec::library_versions().is_ok() {
        0
    } else {
        REFUSED
    }
}

/// An H.264 decoder initialized with `inputFormat = 1` reads `Configure`'s
/// send buffer as Annex-B parameter sets (`configData`) rather than a
/// `"video/..."` media type string.
#[test]
fn configure_accepts_h264_initialized_session() {
    let mut f = Fixture::new();
    let mut decoder = f.decoder();
    initialize_for_parameter_sets(&mut f, &mut decoder);
    let config = [0, 0, 0, 1, 0x67, 0x42, 0, 0x1e, 0, 0, 0, 1, 0x68, 0xce];
    assert_eq!(
        configure(&mut f.receiver, &mut decoder, &config),
        decodable_result()
    );
}

/// Donkey Kong Bananza initializes its video decoder with input format 1
/// and configures it with `video/vp9`; the media type names the codec. The
/// session refused the name as H.264 parameter sets and the game stopped.
/// Without FFmpeg both outcomes are a refusal, so the test needs FFmpeg,
/// which the CI image has.
#[test]
fn configure_takes_a_media_type_after_h264_input_format() {
    let mut f = Fixture::new();
    let mut decoder = f.decoder();
    initialize_for_parameter_sets(&mut f, &mut decoder);
    let result = configure(&mut f.receiver, &mut decoder, b"video/vp9\0");
    assert_eq!(result, decodable_result());
}
