#[path = "support/audio_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;
use jinnxd_gpu::{DisplayFrameSource, GpuRuntime};
use jinnxd_ipc::ServiceSession;
use jinnxd_memory::GuestMemory;
use jinnxd_services::{
    applet::{
        layers::{IndirectLayerSource, LayerSurface},
        seams::{Backlight as _, Capture, DisplayLayers as _},
    },
    display::{
        DisplayManager, DisplayProcesses,
        adjunct::{Backlight, ClockRequests},
        capture::AlbumManager,
    },
    nv::{NvDriver, NvService},
};
use receiver_fixture::{Receiver, session};
use std::sync::{Arc, Mutex};
struct Processes {
    process: Arc<jinnxd_kernel::ProcessIdentity>,
    observed: Mutex<Vec<u64>>,
}
impl DisplayProcesses for Processes {
    fn memory(&self, pid: u64) -> Option<jinnxd_kernel::RetainedProcessMemory> {
        self.observed.lock().unwrap().push(pid);
        (pid == self.process.id).then(|| self.process.resources.memory.clone())
    }
}
struct Fixture {
    receiver: Receiver,
    display: Arc<DisplayManager>,
    nv: Arc<NvDriver>,
}
impl Fixture {
    fn new() -> Self {
        let receiver = Receiver::new();
        let nv = NvDriver::new(GpuRuntime::new().0, &receiver.server);
        let processes = Arc::new(Processes {
            process: receiver.process.clone(),
            observed: Mutex::default(),
        });
        let display = DisplayManager::new(
            nv.clone(),
            processes,
            Arc::new(jinnxd_services::applet::state::AppletState::new(
                &receiver.server.scheduler_wake(),
            )),
            Arc::default(),
            Arc::default(),
            true,
            Arc::new(|| (43_210_123, 1_000_000_000)),
        )
        .unwrap();
        Self {
            receiver,
            display,
            nv,
        }
    }
    fn application(&mut self) -> ServiceSession {
        let mut root = session(self.display.root(0));
        let reply = self
            .receiver
            .call(&mut root, 0, &0u32.to_le_bytes(), &[], &[], &[]);
        assert_eq!(reply.result, 0);
        self.receiver.children.pop().unwrap()
    }
    fn binder(&mut self, app: &mut ServiceSession) -> ServiceSession {
        self.receiver.call(app, 100, &[], &[], &[], &[]);
        self.receiver.children.pop().unwrap()
    }
    fn parcel(
        &mut self,
        binder: &mut ServiceSession,
        id: i32,
        command: u32,
        args: &[u8],
    ) -> Vec<u8> {
        let mut payload = 0u32.to_le_bytes().to_vec();
        let token: Vec<u16> = "android.gui.IGraphicBufferProducer"
            .encode_utf16()
            .collect();
        payload.extend((token.len() as u32).to_le_bytes());
        for v in token {
            payload.extend(v.to_le_bytes());
        }
        payload.extend([0; 2]);
        payload.resize(payload.len().next_multiple_of(4), 0);
        payload.extend(args);
        let mut bytes = Vec::new();
        bytes.extend((payload.len() as u32).to_le_bytes());
        bytes.extend(16u32.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend((payload.len() as u32 + 16).to_le_bytes());
        bytes.extend(payload);
        let input = self.receiver.heap + 0x1000;
        let output = input + 0x1000;
        self.receiver.memory.write(input, &bytes).unwrap();
        let data = [id.to_le_bytes(), command.to_le_bytes(), 0u32.to_le_bytes()].concat();
        let reply = self.receiver.call(
            binder,
            0,
            &data,
            &[],
            &[(input, bytes.len() as u64)],
            &[(output, 0x400)],
        );
        assert_eq!(reply.result, 0);
        let mut result = [0; 0x400];
        self.receiver.memory.read(output, &mut result).unwrap();
        let size = u32::from_le_bytes(result[..4].try_into().unwrap()) as usize;
        result[16..16 + size].to_vec()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        self.display.shutdown();
    }
}
fn value(bytes: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
#[test]
fn vi_guest_protocols_drive_events_layers_and_indirect_images() {
    let mut f = Fixture::new();
    let mut app = f.application();
    let open = f.receiver.call(&mut app, 1011, &[], &[], &[], &[]);
    assert_eq!(open.data, 0u64.to_le_bytes());
    assert_eq!(
        f.receiver.call(&mut app, 1011, &[], &[], &[], &[]).result,
        (9 << 9) | 114
    );
    let vsync = f
        .receiver
        .call(&mut app, 5202, &0u64.to_le_bytes(), &[], &[], &[]);
    assert_eq!(vsync.copy_handles.len(), 1);
    f.display.signal_vsync();
    assert!(
        f.receiver
            .server
            .readable_event_from_handle(vsync.copy_handles[0])
            .unwrap()
            .is_signaled()
    );
    assert_eq!(
        f.receiver
            .call(&mut app, 5202, &0u64.to_le_bytes(), &[], &[], &[])
            .result,
        (5 << 9) | 114
    );
    f.receiver
        .call(&mut app, 1020, &0u64.to_le_bytes(), &[], &[], &[]);
    assert_eq!(
        f.receiver.call(&mut app, 1011, &[], &[], &[], &[]).result,
        0
    );
    for (mode, result, output) in [
        (2u32, 0, Some(1u64)),
        (4, 0, Some(4)),
        (1, (6 << 9) | 114, None),
        (8, (1 << 9) | 114, None),
    ] {
        let reply = f
            .receiver
            .call(&mut app, 2102, &mode.to_le_bytes(), &[], &[], &[]);
        assert_eq!(reply.result, result);
        if let Some(output) = output {
            assert_eq!(reply.data, output.to_le_bytes());
        }
    }
    struct Drawing;
    impl IndirectLayerSource for Drawing {
        fn draw(&self, surface: &LayerSurface, pixels: &mut [u8]) -> bool {
            assert_eq!((surface.width, surface.height, surface.pitch), (17, 3, 128));
            pixels[..4].copy_from_slice(&[1, 2, 3, 4]);
            pixels[128..132].copy_from_slice(&[5, 6, 7, 8]);
            true
        }
    }
    // Use the same applet-owned registry supplied to VI.
    let receiver = &mut f.receiver;
    let layers = Arc::new(jinnxd_services::applet::layers::IndirectLayers::default());
    let handle = layers.add(Arc::new(Drawing));
    let processes = Arc::new(Processes {
        process: receiver.process.clone(),
        observed: Mutex::default(),
    });
    let display = DisplayManager::new(
        f.nv.clone(),
        processes,
        Arc::new(jinnxd_services::applet::state::AppletState::new(
            &receiver.server.scheduler_wake(),
        )),
        layers,
        Arc::default(),
        false,
        Arc::new(|| (43_210_123, 1_000_000_000)),
    )
    .unwrap();
    let mut root = session(display.root(0));
    receiver.call(&mut root, 0, &0u32.to_le_bytes(), &[], &[], &[]);
    let mut indirect = receiver.children.pop().unwrap();
    let size = receiver.call(
        &mut indirect,
        2460,
        &[17u64.to_le_bytes(), 3u64.to_le_bytes()].concat(),
        &[],
        &[],
        &[],
    );
    assert_eq!(&size.data[..8], &0x20000u64.to_le_bytes());
    assert_eq!(&size.data[8..], &0x1000i32.to_le_bytes());
    let address = receiver.heap + 0x4000;
    receiver
        .memory
        .write(address, &vec![0xaa; 0x20000])
        .unwrap();
    let reply = receiver.call(
        &mut indirect,
        2450,
        &[
            17u64.to_le_bytes(),
            3u64.to_le_bytes(),
            (handle as u64).to_le_bytes(),
        ]
        .concat(),
        &[],
        &[],
        &[(address, 0x20000)],
    );
    assert_eq!(
        reply.data,
        [17u64.to_le_bytes(), 3u64.to_le_bytes()].concat()
    );
    let mut pixels = [0; 132];
    receiver.memory.read(address, &mut pixels).unwrap();
    assert_eq!(&pixels[..4], &[1, 2, 3, 4]);
    assert_eq!(&pixels[4..128], &[0xaa; 124]);
    assert_eq!(&pixels[128..], &[5, 6, 7, 8]);
    display.shutdown();

    // SM exports keep each VI root and its children on the receiving process.
    let runtime = support::GuestRuntime::new();
    let owners = f
        .display
        .start_servers(&runtime.processes, &runtime.services, false)
        .unwrap();
    let servers = owners.map(|owner| owner.server().unwrap());
    let guest_servers = servers.clone();
    let pids = servers.each_ref().map(|server| server.process_id());
    assert!(pids[0] != pids[1] && pids[0] != pids[2] && pids[1] != pids[2]);
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
        use jinnxd_kernel::SvcCall;
        for ((name, command, kind), server) in
            [(b"vi:u", 0, 0u32), (b"vi:m", 2, 1), (b"vi:s", 1, 2)]
                .into_iter()
                .zip(guest_servers)
        {
            let root = sm.get_service(thread, ServiceName::decode(name).unwrap())?;
            assert_eq!(server.session_handles().len(), 1);
            let denied = support::request(
                thread,
                root,
                command,
                &((kind + 1) % 3).to_le_bytes(),
                false,
            )?;
            let denied = Message::decode(&denied).unwrap();
            assert_eq!(
                value(denied.cmif_data(CmifAlignment::MessageStart).unwrap(), 8),
                (5 << 9) | 114
            );
            let child = support::request(thread, root, command, &kind.to_le_bytes(), false)?;
            let child = Message::decode(&child)
                .unwrap()
                .move_handles()
                .next()
                .unwrap();
            assert_eq!(server.session_handles().len(), 2);
            let open = support::request(thread, child, 1011, &[], false)?;
            let open = Message::decode(&open).unwrap();
            let raw = open.cmif_data(CmifAlignment::MessageStart).unwrap();
            assert_eq!(value(raw, 8), 0);
            assert_eq!(&raw[16..24], &0u64.to_le_bytes());
            let binder = support::request(thread, child, 100, &[], false)?;
            let binder = Message::decode(&binder)
                .unwrap()
                .move_handles()
                .next()
                .unwrap();
            assert_eq!(server.session_handles().len(), 3);
            for handle in [binder, child, root] {
                let context = thread.ipc_context();
                let mut close = [0; 256];
                close[..4].copy_from_slice(&2u32.to_le_bytes());
                close[4..8].copy_from_slice(&8u32.to_le_bytes());
                context
                    .process
                    .memory
                    .write(context.tls_address, &close)
                    .unwrap();
                let closed = thread.call(SvcCall::SendSyncRequest {
                    handle: handle as i32,
                })?;
                assert_eq!(
                    closed.result as u32,
                    jinnxd_kernel::KernelError::PortRemoteClosed.result_code()
                );
                assert_eq!(
                    thread
                        .call(SvcCall::CloseHandle {
                            handle: handle as i32
                        })?
                        .result,
                    0
                );
            }
        }
        Ok(())
    });
    for server in servers {
        runtime.await_session_retirement(&server);
        assert!(server.session_handles().is_empty());
    }
    let common = runtime.common_server();
    runtime.await_session_retirement(&common);
    assert!(common.session_handles().is_empty());
}
fn map(f: &mut Fixture) -> (ServiceSession, i32, u32) {
    let mut nv = session(NvService::new(f.nv.clone()));
    let process = f
        .receiver
        .server
        .export_process(f.receiver.process.clone())
        .unwrap();
    let (event, _) = jinnxd_kernel::event_pair(&f.receiver.server.scheduler_wake());
    let transfer = f.receiver.server.export_readable_event(&event).unwrap();
    f.receiver.call(
        &mut nv,
        3,
        &0u64.to_le_bytes(),
        &[process, transfer],
        &[],
        &[],
    );
    let address = f.receiver.heap + 0x5000;
    f.receiver.memory.write(address, b"/dev/nvmap").unwrap();
    let open = f.receiver.call(&mut nv, 0, &[], &[], &[(address, 10)], &[]);
    let fd = value(&open.data, 0);
    let mut create = [0; 8];
    create[..4].copy_from_slice(&0x10000u32.to_le_bytes());
    ioctl(f, &mut nv, fd, 1, &mut create);
    let id = value(&create, 4) as u32;
    let mut alloc = [0; 32];
    alloc[..4].copy_from_slice(&id.to_le_bytes());
    alloc[24..32].copy_from_slice(&(f.receiver.heap + 0x10000).to_le_bytes());
    ioctl(f, &mut nv, fd, 4, &mut alloc);
    (nv, fd, id)
}
fn ioctl(f: &mut Fixture, nv: &mut ServiceSession, fd: i32, command: u32, args: &mut [u8]) {
    let address = f.receiver.heap + 0x6000;
    f.receiver.memory.write(address, args).unwrap();
    let cmd = 0xc0000100 | ((args.len() as u32) << 16) | command;
    let reply = f.receiver.call(
        nv,
        1,
        &[fd.to_le_bytes(), cmd.to_le_bytes()].concat(),
        &[],
        &[(address, args.len() as u64)],
        &[(address, args.len() as u64)],
    );
    assert_eq!(reply.data, 0u32.to_le_bytes());
    f.receiver.memory.read(address, args).unwrap();
}
#[test]
fn binder_fences_retain_nvmap_until_native_frame_release() {
    let mut f = Fixture::new();
    let (mut nv, fd, map) = map(&mut f);
    let layer = f.display.create_layer(f.receiver.process.id).unwrap();
    let mut app = f.application();
    assert_eq!(
        f.receiver.call(&mut app, 1011, &[], &[], &[], &[]).result,
        0
    );
    let vsync = f
        .receiver
        .call(&mut app, 5202, &0u64.to_le_bytes(), &[], &[], &[]);
    assert_eq!(vsync.result, 0);
    let vsync = f
        .receiver
        .server
        .readable_event_from_handle(vsync.copy_handles[0])
        .unwrap();
    let mut args = [0; 80];
    args[64..72].copy_from_slice(&layer.to_le_bytes());
    let output = f.receiver.heap + 0x8000;
    let opened = f
        .receiver
        .call(&mut app, 2020, &args, &[], &[], &[(output, 0x100)]);
    assert_eq!(opened.result, 0);
    assert_eq!(opened.data, 0x3c_u64.to_le_bytes());
    let mut parcel = [0; 0x40];
    f.receiver.memory.read(output, &mut parcel).unwrap();
    // Header: payload size and offset, object size and offset.
    let header: Vec<i32> = (0..4).map(|i| value(&parcel, i * 4)).collect();
    assert_eq!(header, [0x28, 0x10, 0x4, 0x38]);
    // Flat binder object at 0x10: type 2, flags, binder id, cookie, then the
    // service name needed by the guest window to connect.
    let object = &parcel[0x10..0x38];
    assert_eq!(value(object, 0x0), 2);
    assert_eq!(value(object, 0x4), 0);
    let binder_id = value(object, 0x8);
    assert_eq!(&object[0xc..0x10], [0; 0x4], "binder id high word");
    assert_eq!(&object[0x10..0x18], [0; 0x8], "cookie");
    assert_eq!(&object[0x18..0x20], b"dispdrv\0");
    assert_eq!(&object[0x20..], [0; 0x8]);
    assert_eq!(&parcel[0x38..0x3c], [0; 0x4]);
    let mut binder = f.binder(&mut app);
    let connected = f.parcel(
        &mut binder,
        binder_id,
        10,
        &[0u32.to_le_bytes(), 1u32.to_le_bytes(), 0u32.to_le_bytes()].concat(),
    );
    assert_eq!(value(&connected, 8), 0x10);
    assert_eq!(value(&connected, 16), 0);
    let mut graphic = [0; 0x16c];
    graphic[4..8].copy_from_slice(&64u32.to_le_bytes());
    graphic[8..12].copy_from_slice(&32u32.to_le_bytes());
    graphic[16..20].copy_from_slice(&1u32.to_le_bytes());
    graphic[36..40].copy_from_slice(&81u32.to_le_bytes());
    graphic[0x28 + 0x34 + 8..0x28 + 0x34 + 16].copy_from_slice(&0x1_0053_2120u64.to_le_bytes());
    graphic[0x28 + 0x34 + 0x18..0x28 + 0x34 + 0x1c].copy_from_slice(&map.to_le_bytes());
    let mut preallocated = [0i32.to_le_bytes(), 1u32.to_le_bytes()].concat();
    preallocated.extend((graphic.len() as u64).to_le_bytes());
    preallocated.extend(graphic);
    assert_eq!(
        value(&f.parcel(&mut binder, binder_id, 14, &preallocated), 0),
        0
    );
    let dequeue = f.parcel(
        &mut binder,
        binder_id,
        3,
        &[0u32, 64, 32, 1, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    );
    assert_eq!(value(&dequeue, 0), 0);
    assert_eq!(value(&dequeue, 52), 0);
    let request = f.parcel(&mut binder, binder_id, 1, &0u32.to_le_bytes());
    assert_eq!(value(&request, 0), 1);
    assert_eq!(&request[12..12 + graphic.len()], &graphic);
    let point = f.nv.runtime().syncpoints().allocate(false).unwrap();
    let last_point = f.nv.runtime().syncpoints().allocate(false).unwrap();
    let mut input = [0; 84];
    input[20..24].copy_from_slice(&64i32.to_le_bytes());
    input[24..28].copy_from_slice(&32i32.to_le_bytes());
    input[44..48].copy_from_slice(&1i32.to_le_bytes());
    input[48..52].copy_from_slice(&2u32.to_le_bytes());
    input[52..56].copy_from_slice(&point.to_le_bytes());
    input[56..60].copy_from_slice(&1u32.to_le_bytes());
    input[60..64].copy_from_slice(&last_point.to_le_bytes());
    input[64..68].copy_from_slice(&1u32.to_le_bytes());
    f.display.set_aspect(false, 4.0, 3.0);
    let mut queued = 0u32.to_le_bytes().to_vec();
    queued.extend(84u64.to_le_bytes());
    queued.extend(input);
    assert_eq!(value(&f.parcel(&mut binder, binder_id, 7, &queued), 16), 0);
    let mut freed = [0; 24];
    freed[..4].copy_from_slice(&map.to_le_bytes());
    ioctl(&mut f, &mut nv, fd, 5, &mut freed);
    assert_eq!(value(&freed, 20), 1);
    assert!(f.nv.map_handle(map).is_some());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        let history = f.parcel(&mut binder, binder_id, 17, &1u32.to_le_bytes());
        assert_eq!(value(&history, 0), 0);
        assert_eq!(
            u64::from_le_bytes(history[16..24].try_into().unwrap()),
            43_210_100
        );
        assert_eq!(u64::from_le_bytes(history[24..32].try_into().unwrap()), 0);
        if value(&history, 32) == 3 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "guest compositor did not acquire the buffer"
        );
        std::thread::yield_now();
    }
    // Acquired history precedes PostFrameBuffer. VSync follows Compose and
    // therefore observes the immutable enqueue and last-fence registration.
    vsync.clear();
    while !vsync.is_signaled() {
        assert!(
            std::time::Instant::now() < deadline,
            "guest compositor did not complete its frame tick"
        );
        std::thread::yield_now();
    }
    f.display.set_aspect(true, 16.0, 9.0);
    let mut source = f.display.frame_source();
    assert!(
        source.acquire().unwrap().is_none(),
        "the last-fence callback has not signaled availability"
    );
    f.nv.runtime().syncpoints().increment(last_point).unwrap();
    let mut frame = source.acquire().unwrap().unwrap();
    assert_eq!(frame.info.crop.aspect_ratio_x, 4.0);
    f.display.set_aspect(true, 16.0, 9.0);
    assert_eq!(frame.info.crop.aspect_ratio_x, 4.0);
    // The acquire callback holds presentation until the fence.
    std::thread::scope(|scope| {
        let waiter = scope.spawn(|| frame.wait());
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!waiter.is_finished());
        f.nv.runtime().syncpoints().increment(point).unwrap();
        waiter.join().unwrap().unwrap();
    });
    frame.release();
    assert!(f.nv.map_handle(map).is_none());
    let dequeue = f.parcel(
        &mut binder,
        binder_id,
        3,
        &[0u32, 64, 32, 1, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    );
    assert_eq!(value(&dequeue, 0), 0);
    assert_eq!(value(&dequeue, 52), 0);
    let mut fence = [0; 36];
    fence[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let mut cancel = 0u32.to_le_bytes().to_vec();
    cancel.extend(36u64.to_le_bytes());
    cancel.extend(fence);
    assert_eq!(value(&f.parcel(&mut binder, binder_id, 8, &cancel), 0), 0);
}
#[test]
fn clock_requests_aggregate_and_vr_backlight_is_shared() {
    let mut f = Fixture::new();
    let mut clocks = session(Arc::new(ClockRequests::default()));
    let first = f.receiver.call(
        &mut clocks,
        4,
        &[2u32, 0, 1]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        &[],
        &[],
        &[],
    );
    let first = value(&first.data, 0) as u32;
    let second = f.receiver.call(
        &mut clocks,
        4,
        &[2u32, 0, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        &[],
        &[],
        &[],
    );
    let second = value(&second.data, 0) as u32;
    for (id, rate) in [(first, 100u32), (second, 200u32)] {
        f.receiver.call(
            &mut clocks,
            6,
            &[id, rate, u32::MAX]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
            &[],
            &[],
            &[],
        );
    }
    assert_eq!(
        f.receiver
            .call(&mut clocks, 7, &first.to_le_bytes(), &[], &[], &[])
            .data,
        200u32.to_le_bytes()
    );
    f.receiver.call(
        &mut clocks,
        6,
        &[second, u32::MAX, 1]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        &[],
        &[],
        &[],
    );
    assert_eq!(
        f.receiver
            .call(&mut clocks, 3, &2u32.to_le_bytes(), &[], &[], &[])
            .data,
        100u32.to_le_bytes()
    );
    let backlight = Arc::new(Backlight::default());
    let mut service = session(backlight.clone());
    backlight.set_vr_mode(true).unwrap();
    assert_eq!(
        f.receiver.call(&mut service, 28, &[], &[], &[], &[]).data,
        [1]
    );
    f.receiver
        .call(&mut service, 24, &f32::NAN.to_le_bytes(), &[], &[], &[]);
    assert_eq!(
        f.receiver.call(&mut service, 25, &[], &[], &[], &[]).data,
        0f32.to_le_bytes()
    );
}
struct CaptureCounter(Mutex<usize>);
impl Capture for CaptureCounter {
    fn take_screenshot(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        *self.0.lock().unwrap() += 1;
        Ok(())
    }
}
#[test]
fn caps_save_uses_pid_fallback_and_persists_decodable_album() {
    use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
    use jinnxd_kernel::SvcCall;
    let runtime = support::GuestRuntime::new();
    let (client, thread) = runtime.client();
    let identity = client.identity();
    let programs = Arc::new(jinnxd_services::filesystem::LoadedPrograms::new(
        runtime.processes.lock().unwrap().kernel.clone(),
    ));
    let title = 0x0100000000000123u64;
    programs.register(identity.id, launch(title), true);
    let path = std::env::temp_dir().join(format!("display-album-{}", identity.id));
    let _ = std::fs::remove_dir_all(&path);
    let counter = Arc::new(CaptureCounter(Mutex::default()));
    let album = AlbumManager::new(path.clone(), programs.clone(), counter.clone());
    album.take_screenshot().unwrap();
    assert_eq!(*counter.0.lock().unwrap(), 1);
    for (name, factory) in album.registrations() {
        runtime.services.register_factory(name, factory).unwrap();
    }
    runtime.execute(&client, thread, move |thread, sm| {
        let handle = sm.get_service(thread, ServiceName::decode(b"caps:su").unwrap())?;
        let version = [1u64.to_le_bytes(), 0u64.to_le_bytes()].concat();
        let shim = support::request(thread, handle, 32, &version, false)?;
        let shim = Message::decode(&shim).unwrap();
        assert_eq!(
            value(shim.cmif_data(CmifAlignment::MessageStart).unwrap(), 8),
            0
        );
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x800000 })?
            .outputs[0];
        let context = thread.ipc_context().clone();
        let screenshot = heap + 0x1000;
        let users = heap;
        context.process.memory.write(users, &[0; 0x88]).unwrap();
        let pixels = [240u8, 20, 40, 255].repeat(1280 * 720);
        context.process.memory.write(screenshot, &pixels).unwrap();
        let mut wire = [0; 0x100];
        wire[..4].copy_from_slice(&(4u32 | (2 << 20)).to_le_bytes());
        wire[4..8].copy_from_slice(&29u32.to_le_bytes());
        let mut pos = 8;
        for (address, size) in [(users, 0x88u64), (screenshot, 0x384000)] {
            for word in [
                size as u32,
                address as u32,
                (((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2),
            ] {
                wire[pos..pos + 4].copy_from_slice(&word.to_le_bytes());
                pos += 4;
            }
        }
        let start = pos.next_multiple_of(16);
        wire[start..start + 4].copy_from_slice(b"SFCI");
        wire[start + 8..start + 12].copy_from_slice(&210u32.to_le_bytes());
        context
            .process
            .memory
            .write(context.tls_address, &wire)
            .unwrap();
        assert_eq!(
            thread
                .call(SvcCall::SendSyncRequest {
                    handle: handle as i32
                })?
                .result,
            0
        );
        context
            .process
            .memory
            .read(context.tls_address, &mut wire)
            .unwrap();
        let message = Message::decode(&wire).unwrap();
        let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
        assert_eq!(value(raw, 8), 0);
        assert_eq!(u64::from_le_bytes(raw[16..24].try_into().unwrap()), 32);
        assert_eq!(u64::from_le_bytes(raw[24..32].try_into().unwrap()), title);
        // The pidless getter selects the receiver; an unknown loader PID falls back to the active title.
        // Also issue the PID-descriptor variant on the same caller and image.
        let mut with_pid = [0; 256];
        with_pid[..4].copy_from_slice(&(4u32 | (2 << 20)).to_le_bytes());
        with_pid[4..8].copy_from_slice(&(29u32 | (1 << 31)).to_le_bytes());
        with_pid[8..12].copy_from_slice(&1u32.to_le_bytes());
        with_pid[20..44].copy_from_slice(&wire_send_descriptors(users, screenshot));
        with_pid[48..52].copy_from_slice(b"SFCI");
        with_pid[56..60].copy_from_slice(&210u32.to_le_bytes());
        context
            .process
            .memory
            .write(context.tls_address, &with_pid)
            .unwrap();
        assert_eq!(
            thread
                .call(SvcCall::SendSyncRequest {
                    handle: handle as i32
                })?
                .result,
            0
        );
        context
            .process
            .memory
            .read(context.tls_address, &mut with_pid)
            .unwrap();
        let response = Message::decode(&with_pid).unwrap();
        let response = response.cmif_data(CmifAlignment::MessageStart).unwrap();
        assert_eq!(value(response, 8), 0);
        assert_eq!(
            u64::from_le_bytes(response[24..32].try_into().unwrap()),
            title
        );
        // Close through the service protocol before dropping the raw guest handle.
        let mut close = [0; 256];
        close[..4].copy_from_slice(&2u32.to_le_bytes());
        close[4..8].copy_from_slice(&8u32.to_le_bytes());
        context
            .process
            .memory
            .write(context.tls_address, &close)
            .unwrap();
        thread.call(SvcCall::SendSyncRequest {
            handle: handle as i32,
        })?;
        thread.call(SvcCall::CloseHandle {
            handle: handle as i32,
        })?;
        Ok(())
    });

    fn files(path: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut result = Vec::new();
        for entry in std::fs::read_dir(path).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                result.extend(files(&path));
            } else {
                result.push(path);
            }
        }
        result
    }
    let images = files(&path);
    assert_eq!(images.len(), 2);
    assert_eq!(images[0].extension().unwrap(), "jpg");
    let mut decoder = jpeg_decoder::Decoder::new(std::fs::File::open(&images[0]).unwrap());
    let pixels = decoder.decode().unwrap();
    let info = decoder.info().unwrap();
    assert_eq!((info.width, info.height), (1280, 720));
    for pixel in pixels.chunks_exact(3).step_by(997) {
        assert!((pixel[0] as i16 - 240).abs() <= 3);
        assert!((pixel[1] as i16 - 20).abs() <= 3);
        assert!((pixel[2] as i16 - 40).abs() <= 3);
    }
    // The screenshot span is tracked, while the auxiliary user-ID list span is not.
    let mut receiver = Receiver::new();
    {
        let _callback = receiver.thread.enter_callback();
        receiver
            .thread
            .call(SvcCall::SetHeapSize { size: 0x800000 })
    }
    .unwrap();
    programs.register(receiver.process.id, launch(title), false);
    let screenshot = receiver.heap + 0x1000;
    let users = receiver.heap;
    receiver
        .memory
        .write(screenshot, &[240, 20, 40, 255].repeat(1280 * 720))
        .unwrap();
    receiver.memory.write(users, &[0; 0x88]).unwrap();
    let picture_reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let aux_reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let picture = receiver
        .memory
        .device_view()
        .begin_tracking(screenshot, 0x384000, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let auxiliary = receiver
        .memory
        .device_view()
        .begin_tracking(users, 0x88, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let count = picture_reads.clone();
    picture
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        })))
        .unwrap();
    let count = aux_reads.clone();
    auxiliary
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        })))
        .unwrap();
    let mut caps = session(
        album.service(jinnxd_services::display::capture::AlbumServiceKind::ScreenshotApplication),
    );
    let reply = receiver.call(
        &mut caps,
        210,
        &[0; 76],
        &[],
        &[(users, 0x88), (screenshot, 0x384000)],
        &[],
    );
    assert_eq!(reply.result, 0);
    assert!(picture_reads.load(std::sync::atomic::Ordering::SeqCst) > 0);
    assert_eq!(aux_reads.load(std::sync::atomic::Ordering::SeqCst), 0);
    drop(picture);
    drop(auxiliary);
    std::fs::remove_dir_all(path).unwrap();
}

fn launch(program_id: u64) -> Arc<jinnxd_catalog::LaunchContent> {
    Arc::new(jinnxd_catalog::LaunchContent {
        source: "display.nro".into(),
        application_id: program_id,
        program_id,
        program_index: 0,
        metadata: Default::default(),
        control: jinnxd_content::nacp::Nacp::empty(),
        modules: Vec::new(),
        exefs: None,
        romfs: None,
        content_metadata: None,
        homebrew: true,
        program_name: "display fixture".into(),
        display_version: String::new(),
        add_on_content: Default::default(),
    })
}
fn wire_send_descriptors(users: u64, screenshot: u64) -> [u8; 24] {
    let mut result = [0; 24];
    for (i, (address, size)) in [(users, 0x88u64), (screenshot, 0x384000)]
        .into_iter()
        .enumerate()
    {
        for (j, word) in [
            size as u32,
            address as u32,
            (((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2),
        ]
        .into_iter()
        .enumerate()
        {
            let start = i * 12 + j * 4;
            result[start..start + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    result
}

#[test]
fn album_list_truncates_content_type_before_validation() {
    use jinnxd_services::display::capture::AlbumServiceKind;
    let mut f = Fixture::new();
    let programs = Arc::new(jinnxd_services::filesystem::LoadedPrograms::new(
        support::GuestRuntime::new()
            .processes
            .lock()
            .unwrap()
            .kernel
            .clone(),
    ));
    let album = AlbumManager::new(
        std::env::temp_dir(),
        programs,
        Arc::new(CaptureCounter(Mutex::default())),
    );
    let mut service = session(album.service(AlbumServiceKind::Application));
    let output = f.receiver.heap + 0x8000;
    for command in [102, 142] {
        for content in [0x100u16, 0x101, 0x102, 0x103, 0x104, 0xff00] {
            let mut input = [0; 28];
            input[..2].copy_from_slice(&content.to_le_bytes());
            f.receiver.memory.write(output, &[0xa5; 48]).unwrap();
            let reply = f
                .receiver
                .call(&mut service, command, &input, &[], &[], &[(output, 48)]);
            let expected = if matches!(content as u8, 0 | 1 | 3) {
                0
            } else {
                (14 << 9) | 206
            };
            assert_eq!(
                reply.result, expected,
                "command={command} content={content:#x}"
            );
            assert_eq!(reply.data, 0u64.to_le_bytes());
            let mut bytes = [0xa5; 48];
            f.receiver.memory.read(output, &mut bytes).unwrap();
            assert_eq!(bytes, [0; 48]);
        }
    }
}
