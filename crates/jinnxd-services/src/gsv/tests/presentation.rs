//! Native images through the supervisor and display sessions: creation,
//! queries, presentation and the release of the display frame, and the
//! display session's native event bindings and status queries.
use crate::audio_receiver_fixture::{Receiver, session};
use crate::display::DisplayManager;
use crate::gsv::{
    GraphicsSupervisor, GraphicsSystem, Process,
    image::ImagePreference,
    protocol::{PresentClientBuffer, Request},
};
use crate::nv::NvDriver;
use jinnxd_gpu::{DisplayFrame, DisplayFrameSource, GobArrangement, GpuRuntime};
use jinnxd_ipc::{CmifAlignment, DispatchOutcome, Message, ServiceHost, ServiceSession};
use jinnxd_kernel::RetainedProcessMemory;
use std::sync::Arc;

struct Processes(RetainedProcessMemory);
impl crate::display::DisplayProcesses for Processes {
    fn memory(&self, _: u64) -> Option<RetainedProcessMemory> {
        Some(self.0.clone())
    }
}

/// The outcome of the request in `bytes`.
fn send(r: &mut Receiver, s: &mut ServiceSession, bytes: &[u8]) -> DispatchOutcome {
    let _callback = r.thread.enter_callback();
    let message = Message::decode(bytes).unwrap();
    s.dispatch(&message, CmifAlignment::MessageStart, r)
}

/// The outcome of a TIPC request of command `id` with `data` and no
/// handles.
fn dispatch(r: &mut Receiver, s: &mut ServiceSession, id: u32, data: &[u8]) -> DispatchOutcome {
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(&(16 + id).to_le_bytes());
    bytes[4..8].copy_from_slice(&(data.len().div_ceil(4) as u32).to_le_bytes());
    bytes[8..8 + data.len()].copy_from_slice(data);
    send(r, s, &bytes)
}

/// The reply data of a successful TIPC request.
fn tipc(r: &mut Receiver, s: &mut ServiceSession, id: u32, data: &[u8]) -> Vec<u8> {
    let DispatchOutcome::Reply(reply) = dispatch(r, s, id, data) else {
        panic!("gsv command {id} must reply");
    };
    assert!(reply.reply.fault.is_none(), "{:?}", reply.reply.fault);
    assert_eq!(reply.reply.result, 0);
    reply.reply.data
}

/// A supervisor with one 64 by 32 RGBA8 image (one-GOB blocks, a 4-GOB
/// pitch) at the start of the heap, and its display session.
struct Fixture {
    r: Receiver,
    nv: Arc<NvDriver>,
    display: Arc<DisplayManager>,
    supervisor: ServiceSession,
    vi: ServiceSession,
    image: u32,
    /// The 429 request that created the image.
    create: Vec<u8>,
}

impl Fixture {
    fn new() -> Self {
        let mut r = Receiver::new();
        let nv = NvDriver::new(GpuRuntime::new().0, &r.server);
        let display = DisplayManager::new(
            nv.clone(),
            Arc::new(Processes(r.memory.clone())),
            Arc::new(crate::applet::state::AppletState::new(
                &r.server.scheduler_wake(),
            )),
            Arc::default(),
            Arc::default(),
            true,
            Arc::new(|| (0, 1_000_000_000)),
        )
        .unwrap();
        let supervisor = GraphicsSupervisor::new(GraphicsSystem::new(nv.clone(), display.clone()));
        *supervisor.process.lock().unwrap() = Some(Process {
            id: r.process.id,
            memory: r.memory.clone(),
        });
        let mut supervisor = session(Arc::new(supervisor));
        let mut preference = [0; ImagePreference::SIZE];
        for (offset, value) in [
            (4, 1u32),
            (8, 63 | (31 << 16)),
            (0x10, 3),
            (0x14, 4),
            (0x18, 1),
        ] {
            preference[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        let size = tipc(
            &mut r,
            &mut supervisor,
            435,
            &[&preference[..], &1u32.to_le_bytes()].concat(),
        );
        assert_eq!(u64::from_le_bytes(size.try_into().unwrap()), IMAGE_SIZE);
        let create_memory = [&[0; 4][..], &0x2000u64.to_le_bytes()].concat();
        let memory = tipc(&mut r, &mut supervisor, 111, &create_memory);
        let memory = u32::from_le_bytes(memory.try_into().unwrap());
        let mut bind = [0; 36];
        bind[..4].copy_from_slice(&memory.to_le_bytes());
        bind[4..12].copy_from_slice(&r.heap.to_le_bytes());
        bind[12..20].copy_from_slice(&0x2000u64.to_le_bytes());
        tipc(&mut r, &mut supervisor, 114, &bind);
        let create = [&preference[..], &1u32.to_le_bytes(), &memory.to_le_bytes()].concat();
        let image = tipc(&mut r, &mut supervisor, 429, &create);
        let image = u32::from_le_bytes(image.try_into().unwrap());
        tipc(&mut r, &mut supervisor, 305, &0u64.to_le_bytes());
        let vi = r.children.pop().unwrap();
        Self {
            r,
            nv,
            display,
            supervisor,
            vi,
            image,
            create,
        }
    }

    /// A 229 of the image in `slot`, with the crop `[left, top, right,
    /// bottom]` (right and bottom inclusive) as nn::vi2 sets it; `fence` is
    /// the request's word at 0x50, the NOT of the fence syncpoint.
    fn present(&mut self, slot: u32, crop: Option<[u32; 4]>, fence: u32) -> DispatchOutcome {
        let [left, top, right, bottom] = crop.unwrap_or_default();
        let mut present = [0; PresentClientBuffer::SIZE];
        for (offset, value) in [
            (8, slot),
            (0xc, self.image),
            (0x10, left | (top << 16)),
            (0x14, right | (bottom << 16)),
            (0x18, u32::from(crop.is_some()) << 1),
            (0x28, 1 << 16),
            (0x50, fence),
            (0x58, 1),
        ] {
            present[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        dispatch(&mut self.r, &mut self.vi, 229, &present)
    }

    /// The slots 212 reports available to `LAYER`.
    fn available(&mut self) -> u64 {
        let reply = tipc(&mut self.r, &mut self.vi, 212, &LAYER.to_le_bytes());
        u64::from_le_bytes(reply.try_into().unwrap())
    }

    /// The event ids command 21 reports fired, as a mask of ids 0 to 31. The
    /// request has no data and one receive buffer, here in the heap past the
    /// image.
    fn fired(&mut self) -> u32 {
        const SIZE: usize = 0x80;
        let address = self.r.heap + 0x10000;
        let descriptor = ((address >> 32) & 0xf) << 28 | ((address >> 36) & 7) << 2;
        let mut bytes = vec![0; 0x100];
        for (index, word) in [(16 + 21) | 1 << 24, 0, SIZE as u64, address, descriptor]
            .into_iter()
            .enumerate()
        {
            bytes[index * 4..][..4].copy_from_slice(&(word as u32).to_le_bytes());
        }
        let DispatchOutcome::Reply(reply) = send(&mut self.r, &mut self.vi, &bytes) else {
            panic!("21 must reply");
        };
        assert!(reply.reply.fault.is_none(), "{:?}", reply.reply.fault);
        let mut fired = [0; SIZE];
        self.r.read(address, &mut fired).unwrap();
        assert_eq!(fired[4..], [0; SIZE - 4], "no id above 31 is registered");
        u32::from_le_bytes(fired[..4].try_into().unwrap())
    }
}

/// The layer id of Mario Kart World's requests.
const LAYER: u64 = 0xd01_d728;
/// The second event id of `LAYER`'s 201 here, as Mario Kart World's library
/// chooses it: the id the library waits for when it has no slot to fill.
const AVAILABLE_ID: u32 = 3;

/// Bytes of the fixture's image: a 256-byte pitch by 32 rows.
const IMAGE_SIZE: u64 = 256 * 32;
/// A request word at 0x50 that names no fence syncpoint.
const NO_FENCE: u32 = 0;

/// The next frame `source` composes, within two seconds.
fn next_frame(source: &mut impl DisplayFrameSource) -> DisplayFrame {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        if let Some(frame) = source.acquire().unwrap() {
            return frame;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the frame was not composed"
        );
        std::thread::yield_now();
    }
}

/// A presented buffer slot is unavailable from 229 until the frame the
/// display composes from it, once its fence is reached, is released.
#[test]
fn presented_slots_return_when_the_frame_is_released() {
    let mut f = Fixture::new();
    let fence = f.nv.runtime().syncpoints().allocate(false).unwrap();
    let DispatchOutcome::Reply(reply) = f.present(2, Some([4, 2, 47, 23]), !fence) else {
        panic!("229 must reply");
    };
    let held: u64 = 0x7fff & !(1 << 2);
    assert_eq!(reply.reply.data[..8], held.to_le_bytes());
    assert_eq!(f.available(), held);
    assert!(matches!(
        f.present(2, None, NO_FENCE),
        DispatchOutcome::Fault(_)
    ));

    let mut source = f.display.frame_source();
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(
        source.acquire().unwrap().is_none(),
        "the fence is not reached"
    );
    f.nv.runtime().syncpoints().increment(fence).unwrap();
    let frame = next_frame(&mut source);
    assert_eq!(
        (frame.info.cpu_address, frame.info.width, frame.info.height),
        (f.r.heap, 64, 32)
    );
    let crop = &frame.info.crop;
    assert_eq!(
        (crop.left, crop.top, crop.right, crop.bottom),
        (4, 2, 48, 24)
    );
    assert_eq!(
        (frame.info.gob, frame.info.gob_blocks_y),
        (GobArrangement::Turing, 1)
    );
    assert_eq!(f.available(), held, "the frame holds its slot");
    frame.release();
    assert_eq!(f.available(), 0x7fff);
    f.display.shutdown();
}

/// The slot mask bounds the presentations a client has waiting: with two
/// not composed, 229 and 212 report no slot, and a composition makes the
/// unheld slots available again. Without the bound a client that draws
/// faster than the display fills every slot.
#[test]
fn no_slot_is_available_while_two_presentations_wait() {
    let mut f = Fixture::new();
    let fence = f.nv.runtime().syncpoints().allocate(false).unwrap();
    let masks: Vec<u64> = (0..2)
        .map(|slot| {
            let DispatchOutcome::Reply(reply) = f.present(slot, None, !fence) else {
                panic!("229 must reply");
            };
            u64::from_le_bytes(reply.reply.data[..8].try_into().unwrap())
        })
        .collect();
    assert_eq!(masks, [0x7ffe, 0]);
    assert_eq!(f.available(), 0);

    f.nv.runtime().syncpoints().increment(fence).unwrap();
    let mut source = f.display.frame_source();
    let _frame = next_frame(&mut source);
    assert_eq!(f.available(), 0x7ffc, "fewer than two wait");
    f.display.shutdown();
}

/// What ends the library's wait for a slot: a composition and a slot's
/// release each fire the layer's second event id and signal the session's
/// event, and so does a query that finds a slot, since the library waits
/// after every query. A read of the fired ids empties them.
#[test]
fn compositions_releases_and_queries_fire_the_layer_event_id() {
    let mut f = Fixture::new();
    let DispatchOutcome::Reply(reply) = dispatch(&mut f.r, &mut f.vi, 11, &1u32.to_le_bytes())
    else {
        panic!("11 must reply");
    };
    let event =
        f.r.server
            .readable_event_from_handle(reply.reply.copy_handles[0])
            .unwrap();
    let ids = [2, AVAILABLE_ID].map(u32::to_le_bytes).concat();
    tipc(
        &mut f.r,
        &mut f.vi,
        201,
        &[&LAYER.to_le_bytes()[..], &ids].concat(),
    );
    assert!(matches!(
        f.present(0, None, NO_FENCE),
        DispatchOutcome::Reply(_)
    ));
    let mut source = f.display.frame_source();
    let frame = next_frame(&mut source);
    assert!(event.is_signaled(), "the composition signals the event");
    assert_eq!(f.fired(), 1 << AVAILABLE_ID);
    assert_eq!(f.fired(), 0, "the read emptied the fired ids");

    event.clear();
    frame.release();
    assert!(event.is_signaled(), "the release signals the event");
    assert_eq!(f.fired(), 1 << AVAILABLE_ID);

    event.clear();
    assert_eq!(f.available(), 0x7fff);
    assert!(event.is_signaled(), "a query that finds a slot signals");
    assert_eq!(f.fired(), 1 << AVAILABLE_ID);

    tipc(&mut f.r, &mut f.vi, 202, &LAYER.to_le_bytes());
    f.available();
    assert_eq!(f.fired(), 0, "202 ended the registration");
    f.display.shutdown();
}

/// A presentation without a crop shows the whole image, not one pixel.
#[test]
fn presenting_without_a_crop_shows_the_whole_image() {
    let mut f = Fixture::new();
    assert!(matches!(
        f.present(0, None, NO_FENCE),
        DispatchOutcome::Reply(_)
    ));
    let frame = next_frame(&mut f.display.frame_source());
    let crop = &frame.info.crop;
    assert_eq!(
        (crop.left, crop.top, crop.right, crop.bottom),
        (0, 0, 64, 32)
    );
    frame.release();
    f.display.shutdown();
}

/// Each presentation is a game frame in the display's statistics, which
/// the status bar's frame rate is read from.
#[test]
fn presentations_count_as_game_frames() {
    let mut f = Fixture::new();
    let statistics = f.display.statistics();
    let mut window = statistics.window();
    for slot in 0..2 {
        assert!(matches!(
            f.present(slot, None, NO_FENCE),
            DispatchOutcome::Reply(_)
        ));
    }
    let performance = window.advance(&statistics);
    assert!(performance.game_fps > 0.0);
    assert!(performance.one_percent_low > 0.0);
    f.display.shutdown();
}

/// 428 describes an image at the start of its memory, and 430 destroys it
/// for good: its id is not given to a later image.
#[test]
fn native_images_are_described_until_destroyed() {
    let mut f = Fixture::new();
    let image = f.image.to_le_bytes();
    let reply = tipc(&mut f.r, &mut f.supervisor, 428, &image);
    let word = |offset: usize| u32::from_le_bytes(reply[offset..offset + 4].try_into().unwrap());
    // No GPU address, offset 0, then the descriptor and the flags.
    assert_eq!(reply.len(), 16 + 0x80 + 4);
    assert_eq!(reply[..16], [0; 16]);
    let descriptor = |offset: usize| word(16 + offset);
    assert_eq!(
        [0, 4, 8, 0x10, 0x14, 0x20, 0x24, 0x28, 0x2c].map(descriptor),
        [1, 1, 63 | (31 << 16), 3, 4, 1, 1, 0, IMAGE_SIZE as u32]
    );
    tipc(&mut f.r, &mut f.supervisor, 430, &image);
    let next = tipc(&mut f.r, &mut f.supervisor, 429, &f.create.clone());
    assert_ne!(next, image, "a destroyed image's id names no later image");
    assert!(matches!(
        dispatch(&mut f.r, &mut f.supervisor, 428, &image),
        DispatchOutcome::Fault(_)
    ));
    f.display.shutdown();
}

/// The native event bindings, 261 to 272. A status binding (265 here, as
/// 263 to 271 bind the other statuses) signals the slot's event once, so the
/// client reads the status with 104, and takes it off vsync, since the
/// status never changes; 261 puts it back, and an unbinding from vsync (262)
/// or a status (266) takes it off again. The status queries reply in the
/// sizes the SDK reads, and a binding of a slot 31 did not create faults.
#[test]
fn native_event_bindings_move_the_slot_off_and_onto_vsync() {
    let mut f = Fixture::new();
    let DispatchOutcome::Reply(reply) = dispatch(&mut f.r, &mut f.vi, 31, &0u32.to_le_bytes())
    else {
        panic!("31 must reply");
    };
    let slot =
        f.r.server
            .readable_event_from_handle(reply.reply.copy_handles[0])
            .unwrap();
    slot.clear();
    let bind = [&b"default\0"[..], &0u32.to_le_bytes()].concat();
    tipc(&mut f.r, &mut f.vi, 265, &bind);
    assert!(slot.is_signaled(), "binding signals the current status");
    // GSV command 104 uses 1-based wire output formats: 1 = SDR, 2 = HDR10 (0 fails with 0x1472).
    let status = tipc(&mut f.r, &mut f.vi, 104, b"default\0");
    assert_eq!(status[..8], 1u64.to_le_bytes(), "SDR output");
    // The reply sizes the SDK's builders read, in whole words.
    for (query, size) in [(103, 8), (104, 12), (105, 4), (106, 8)] {
        let reply = tipc(&mut f.r, &mut f.vi, query, b"default\0");
        assert_eq!(reply.len(), size, "query {query}");
    }
    slot.clear();
    f.display.signal_vsync();
    assert!(!slot.is_signaled(), "vsync no longer signals the slot");
    tipc(&mut f.r, &mut f.vi, 261, &bind);
    f.display.signal_vsync();
    assert!(slot.is_signaled(), "261 returns the slot to vsync");
    for unbind in [262, 266] {
        tipc(&mut f.r, &mut f.vi, 261, &bind);
        tipc(&mut f.r, &mut f.vi, unbind, &bind);
        slot.clear();
        f.display.signal_vsync();
        assert!(!slot.is_signaled(), "{unbind} takes the slot off vsync");
    }
    let uncreated = [&b"default\0"[..], &1u32.to_le_bytes()].concat();
    let faulted = match dispatch(&mut f.r, &mut f.vi, 265, &uncreated) {
        DispatchOutcome::Reply(reply) => reply.reply.fault.is_some(),
        _ => true,
    };
    assert!(faulted, "a binding of an uncreated slot faults");
}

/// 351, which the SDK's present path sends with a layer id and a u64 while a
/// layer flag is set, succeeds: the SDK clears the flag only on success and
/// otherwise fails or reroutes the present.
#[test]
fn layer_command_351_succeeds() {
    let mut f = Fixture::new();
    let request = [0xd01d728u64.to_le_bytes(), 5u64.to_le_bytes()].concat();
    assert!(tipc(&mut f.r, &mut f.vi, 351, &request).is_empty());
}

#[test]
fn host_native_frames_hold_the_layer_slot_until_release() {
    use crate::display::{Dequeued, HostSurface};
    use jinnxd_gpu::{DisplayCrop, DisplayFormat};

    let mut f = Fixture::new();
    let ids = [2, AVAILABLE_ID].map(u32::to_le_bytes).concat();
    tipc(
        &mut f.r,
        &mut f.vi,
        201,
        &[&LAYER.to_le_bytes()[..], &ids].concat(),
    );
    assert!(matches!(
        f.present(0, None, NO_FENCE),
        DispatchOutcome::Reply(_)
    ));
    let mut source = f.display.frame_source();
    let first = next_frame(&mut source);
    let mut window = f
        .display
        .host_native_window(f.r.process.id, LAYER, &f.r.memory, 2)
        .unwrap();
    let Dequeued::Slot(slot) = window.dequeue(2) else {
        panic!("the layer has free slots")
    };
    assert_eq!(slot, 0);
    let surface = HostSurface {
        address: f.r.heap,
        size: IMAGE_SIZE as u32,
        width: 64,
        height: 32,
        block_height_log2: 0,
    };
    let crop = DisplayCrop {
        left: 4,
        top: 2,
        right: 48,
        bottom: 24,
        ..Default::default()
    };
    window
        .present(slot, (surface, DisplayFormat::Rgba8), crop, 1, 7)
        .unwrap();
    let frame = next_frame(&mut source);
    assert_eq!(frame.info.host_driver_fence, Some(7));
    assert_eq!(frame.info.cpu_address, f.r.heap);
    assert_eq!(f.available() & 3, 0);
    assert!(matches!(window.dequeue(1), Dequeued::WouldBlock));
    frame.release();
    assert_eq!(f.available() & 3, 2);
    assert!(matches!(window.dequeue(1), Dequeued::Slot(0)));
    first.release();
    f.display.shutdown();
}

#[test]
fn chat_session_accepts_virtual_display_open_and_close() {
    let mut f = Fixture::new();
    tipc(&mut f.r, &mut f.supervisor, 1202, &[]);
    let mut chat = f.r.children.pop().unwrap();
    let open = [&b"chat2\0\0\0"[..], &1u32.to_le_bytes()].concat();
    assert!(tipc(&mut f.r, &mut chat, 103, &open).is_empty());
    assert!(tipc(&mut f.r, &mut chat, 102, b"chat2\0\0\0").is_empty());
    assert!(matches!(
        dispatch(&mut f.r, &mut chat, 103, b"chat2\0\0\0"),
        DispatchOutcome::Rejected(_)
    ));
    assert!(matches!(
        dispatch(&mut f.r, &mut chat, 102, b"chat"),
        DispatchOutcome::Rejected(_)
    ));
    f.display.shutdown();
}
