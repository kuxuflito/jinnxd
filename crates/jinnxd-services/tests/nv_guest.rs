#[path = "../../jinnxd-gpu/tests/common/gal.rs"]
mod gal;
#[path = "support/audio_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
#[expect(
    dead_code,
    reason = "the NV tests use only part of the shared GPU helper"
)]
#[path = "../../jinnxd-gpu/tests/common/router.rs"]
mod router;
use jinnxd_gpu::{
    ChannelError, ChannelId, DisplayFrame, GpuBack, GpuFront, GpuRuntime, NativeEngineExecutor,
    QueueOwner,
};
use jinnxd_ipc::ServiceSession;
use jinnxd_memory::GuestMemory;
use jinnxd_services::nv::{NvDriver, NvService};
use receiver_fixture::{Receiver, session};
use std::sync::Arc;
thread_local! {
    static PAYLOAD_ALLOCATIONS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}
struct PayloadAllocator;
#[global_allocator]
static PAYLOAD_ALLOCATOR: PayloadAllocator = PayloadAllocator;
fn count_payload(size: usize) {
    if matches!(size, 8192..=8194) {
        let _ = PAYLOAD_ALLOCATIONS.try_with(|count| {
            if let Some(value) = count.get() {
                count.set(Some(value + 1));
            }
        });
    }
}
unsafe impl std::alloc::GlobalAlloc for PayloadAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        count_payload(layout.size());
        // SAFETY: forwards the allocator's unchanged contract.
        unsafe { std::alloc::System.alloc(layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        count_payload(size);
        // SAFETY: forwards the allocator's unchanged contract.
        unsafe { std::alloc::System.realloc(pointer, layout, size) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: std::alloc::Layout) {
        // SAFETY: forwards the allocator's unchanged contract.
        unsafe { std::alloc::System.dealloc(pointer, layout) }
    }
}
fn payload_allocations(action: impl FnOnce()) -> usize {
    PAYLOAD_ALLOCATIONS.with(|count| count.set(Some(0)));
    action();
    PAYLOAD_ALLOCATIONS.with(|count| count.replace(None).unwrap())
}
fn setup() -> (Receiver, Arc<NvDriver>, ServiceSession) {
    let (receiver, driver, service, _) = setup_with_queue();
    (receiver, driver, service)
}
/// `setup` with the GPU queue's consumer, for a test that runs a GPU thread.
fn setup_with_queue() -> (Receiver, Arc<NvDriver>, ServiceSession, QueueOwner) {
    let receiver = Receiver::new();
    let (runtime, queue) = GpuRuntime::new();
    let driver = NvDriver::new(runtime, &receiver.server);
    let (receiver, service) = initialized(receiver, &driver);
    (receiver, driver, service, queue)
}
/// An NV session of `driver` on `receiver`'s server, initialized for the
/// receiving process.
fn initialized(mut receiver: Receiver, driver: &Arc<NvDriver>) -> (Receiver, ServiceSession) {
    let mut service = session(NvService::new(driver.clone()));
    let process = receiver
        .server
        .export_process(receiver.process.clone())
        .unwrap();
    let (event, _) = jinnxd_kernel::event_pair(&receiver.server.scheduler_wake());
    let transfer = receiver.server.export_readable_event(&event).unwrap();
    assert_eq!(
        receiver
            .call(
                &mut service,
                3,
                &0u64.to_le_bytes(),
                &[process, transfer],
                &[],
                &[]
            )
            .data,
        0u32.to_le_bytes()
    );
    assert!(receiver.server.process_from_handle(process).is_none());
    assert!(
        receiver
            .server
            .readable_event_from_handle(transfer)
            .is_none()
    );
    (receiver, service)
}
fn open(r: &mut Receiver, s: &mut ServiceSession, path: &str) -> (i32, u32) {
    let address = r.heap + 0x1000;
    r.memory.write(address, path.as_bytes()).unwrap();
    let reply = r.call(s, 0, &[], &[], &[(address, path.len() as u64)], &[]);
    (
        i32::from_le_bytes(reply.data[..4].try_into().unwrap()),
        u32::from_le_bytes(reply.data[4..8].try_into().unwrap()),
    )
}
fn ioctl(
    r: &mut Receiver,
    s: &mut ServiceSession,
    fd: i32,
    ty: u8,
    nr: u8,
    args: &mut [u8],
) -> u32 {
    let address = r.heap + 0x2000;
    r.memory.write(address, args).unwrap();
    let raw = 0xc0000000 | ((args.len() as u32) << 16) | ((ty as u32) << 8) | nr as u32;
    let data = [fd.to_le_bytes(), raw.to_le_bytes()].concat();
    let reply = r.call(
        s,
        1,
        &data,
        &[],
        &[(address, args.len() as u64)],
        &[(address, args.len() as u64)],
    );
    r.memory.read(address, args).unwrap();
    u32::from_le_bytes(reply.data.try_into().unwrap())
}
fn submit_inline(r: &mut Receiver, s: &mut ServiceSession, fd: i32, args: &mut [u8; 24]) -> u32 {
    let address = r.heap + 0x2000;
    r.memory.write(address, args).unwrap();
    let data = [fd.to_le_bytes(), 0xc018481bu32.to_le_bytes()].concat();
    let result = r.call(
        s,
        11,
        &data,
        &[],
        &[(address, 24), (address + 0x100, 0)],
        &[(address, 24)],
    );
    r.memory.read(address, args).unwrap();
    u32::from_le_bytes(result.data.try_into().unwrap())
}

#[test]
fn initialization_and_descriptor_ownership_are_guest_visible() {
    let mut r = Receiver::new();
    let driver = NvDriver::new(GpuRuntime::new().0, &r.server);
    let mut s = session(NvService::new(driver));
    assert_eq!(open(&mut r, &mut s, "/dev/nvmap"), (-1, 3));
    let (mut r, driver, mut s) = setup();
    assert_eq!(open(&mut r, &mut s, "/dev/nvhost-dbg-gpu"), (-1, 2));
    assert_eq!(open(&mut r, &mut s, "/dev/missing"), (-1, 0x30003));
    let (fd, result) = open(&mut r, &mut s, "/dev/nvmap");
    assert_eq!(result, 0);
    assert_eq!(
        r.call(&mut s, 2, &fd.to_le_bytes(), &[], &[], &[]).data,
        0u32.to_le_bytes()
    );
    assert_eq!(
        r.call(&mut s, 2, &fd.to_le_bytes(), &[], &[], &[]).data,
        1u32.to_le_bytes()
    );
    assert_eq!(driver.open_device_count(), 0);
}
#[test]
fn nvmap_alias_free_counts_and_zero_address_failure() {
    let (mut r, _driver, mut s) = setup();
    let (fd, result) = open(&mut r, &mut s, "/dev/nvmap");
    assert_eq!(result, 0);
    let mut create = [0; 8];
    create[..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, fd, 1, 1, &mut create), 0);
    let handle = u32::from_le_bytes(create[4..].try_into().unwrap());
    assert_eq!(handle, 4);
    let mut alloc = [0; 32];
    alloc[..4].copy_from_slice(&handle.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, fd, 1, 4, &mut alloc), 6);
    alloc[24..].copy_from_slice(&(r.heap + 0x10000).to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, fd, 1, 4, &mut alloc), 0);
    let mut alias = [handle.to_le_bytes(), 0u32.to_le_bytes()].concat();
    assert_eq!(ioctl(&mut r, &mut s, fd, 1, 3, &mut alias), 0);
    let mut free = [0; 24];
    free[..4].copy_from_slice(&handle.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, fd, 1, 5, &mut free), 0);
    assert_eq!(u32::from_le_bytes(free[20..24].try_into().unwrap()), 1);
    assert_eq!(ioctl(&mut r, &mut s, fd, 1, 5, &mut free), 0);
    assert_eq!(u32::from_le_bytes(free[16..20].try_into().unwrap()), 0x1000);
    assert_eq!(u64::from_le_bytes(free[8..16].try_into().unwrap()), 0);
    assert_eq!(ioctl(&mut r, &mut s, fd, 1, 5, &mut free), 11);
}
#[test]
fn gpu_control_writes_characteristics_and_owns_events() {
    let (mut r, driver, mut s) = setup();
    let (fd, result) = open(&mut r, &mut s, "/dev/nvhost-ctrl-gpu");
    assert_eq!(result, 0);
    let mut args = [0; 176];
    assert_eq!(ioctl(&mut r, &mut s, fd, 0x47, 5, &mut args), 0);
    assert_eq!(u64::from_le_bytes(args[..8].try_into().unwrap()), 160);
    assert_eq!(u32::from_le_bytes(args[16..20].try_into().unwrap()), 0x120);
    assert_eq!(
        u32::from_le_bytes(args[108..112].try_into().unwrap()),
        0xb197
    );
    let data = [fd.to_le_bytes(), 1u32.to_le_bytes()].concat();
    let first = r.call(&mut s, 4, &data, &[], &[], &[]).copy_handles[0];
    let second = r.call(&mut s, 4, &data, &[], &[], &[]).copy_handles[0];
    assert_ne!(first, second);
    assert!(
        !r.server
            .readable_event_from_handle(first)
            .unwrap()
            .is_signaled()
    );
    r.call(&mut s, 2, &fd.to_le_bytes(), &[], &[], &[]);
    assert!(r.server.readable_event_from_handle(first).is_some());
    driver.shutdown().unwrap();
}
#[test]
fn address_space_release_without_floor_keeps_page_unavailable() {
    let (mut receiver, _driver, mut session) = setup();
    let (fd, result) = open(&mut receiver, &mut session, "/dev/nvhost-as-gpu");
    assert_eq!(result, 0);
    let reserve_first_page = || {
        let mut arguments = [0; 24];
        arguments[..4].copy_from_slice(&1u32.to_le_bytes());
        arguments[4..8].copy_from_slice(&0x1000u32.to_le_bytes());
        arguments[8..12].copy_from_slice(&1u32.to_le_bytes());
        arguments[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        arguments
    };
    let mut reserve = reserve_first_page();
    assert_eq!(
        ioctl(&mut receiver, &mut session, fd, 0x41, 2, &mut reserve),
        0
    );
    assert_eq!(
        u64::from_le_bytes(reserve[16..24].try_into().unwrap()),
        0x1000
    );
    let mut free = [0; 16];
    free[..8].copy_from_slice(&0x1000u64.to_le_bytes());
    free[8..12].copy_from_slice(&1u32.to_le_bytes());
    free[12..16].copy_from_slice(&0x1000u32.to_le_bytes());
    assert_eq!(
        ioctl(&mut receiver, &mut session, fd, 0x41, 3, &mut free),
        0
    );
    let mut again = reserve_first_page();
    assert_eq!(
        ioctl(&mut receiver, &mut session, fd, 0x41, 2, &mut again),
        6
    );
    assert_eq!(u64::from_le_bytes(again[16..24].try_into().unwrap()), 0);
}
/// Fixed areas follow nvgpu's `nvgpu_vm_area_alloc` and `nvgpu_vm_area_free`:
/// a fixed AllocSpace takes the requested offset, FreeSpace frees only a whole
/// area, and freeing an area drops the fixed mappings inside it.
#[test]
fn fixed_areas_take_their_offset_and_free_whole() {
    const AREA: u64 = 0x10000;
    let (mut r, _driver, mut s) = setup();
    let (map, result) = open(&mut r, &mut s, "/dev/nvmap");
    assert_eq!(result, 0);
    let (as_fd, result) = open(&mut r, &mut s, "/dev/nvhost-as-gpu");
    assert_eq!(result, 0);
    let mut create = [0; 8];
    create[..4].copy_from_slice(&0x2000u32.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, map, 1, 1, &mut create), 0);
    let mut alloc = [0; 32];
    alloc[..4].copy_from_slice(&create[4..8]);
    alloc[24..].copy_from_slice(&(r.heap + 0x10000).to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, map, 1, 4, &mut alloc), 0);
    // Two pages, fixed and sparse.
    let reserve = |r: &mut Receiver, s: &mut ServiceSession| {
        let mut arguments = [0; 24];
        arguments[..4].copy_from_slice(&2u32.to_le_bytes());
        arguments[4..8].copy_from_slice(&0x1000u32.to_le_bytes());
        arguments[8..12].copy_from_slice(&3u32.to_le_bytes());
        arguments[16..24].copy_from_slice(&AREA.to_le_bytes());
        assert_eq!(ioctl(r, s, as_fd, 0x41, 2, &mut arguments), 0);
        u64::from_le_bytes(arguments[16..24].try_into().unwrap())
    };
    assert_eq!(reserve(&mut r, &mut s), AREA);
    let map_fixed = |r: &mut Receiver, s: &mut ServiceSession, offset: u64| {
        let mut mapping = [0; 40];
        mapping[..4].copy_from_slice(&1u32.to_le_bytes());
        mapping[8..12].copy_from_slice(&create[4..8]);
        mapping[12..16].copy_from_slice(&0x1000u32.to_le_bytes());
        mapping[24..32].copy_from_slice(&0x1000u64.to_le_bytes());
        mapping[32..40].copy_from_slice(&offset.to_le_bytes());
        ioctl(r, s, as_fd, 0x41, 6, &mut mapping)
    };
    assert_eq!(map_fixed(&mut r, &mut s, AREA), 0);
    assert_eq!(map_fixed(&mut r, &mut s, AREA + 0x1000), 0);
    let mut unmap = AREA.to_le_bytes();
    assert_eq!(ioctl(&mut r, &mut s, as_fd, 0x41, 5, &mut unmap), 0);
    let free = |pages: u32| {
        let mut arguments = [0; 16];
        arguments[..8].copy_from_slice(&AREA.to_le_bytes());
        arguments[8..12].copy_from_slice(&pages.to_le_bytes());
        arguments[12..16].copy_from_slice(&0x1000u32.to_le_bytes());
        arguments
    };
    assert_eq!(ioctl(&mut r, &mut s, as_fd, 0x41, 3, &mut free(1)), 11);
    assert_eq!(ioctl(&mut r, &mut s, as_fd, 0x41, 3, &mut free(2)), 0);
    assert_eq!(ioctl(&mut r, &mut s, as_fd, 0x41, 3, &mut free(2)), 11);
    // The second page's mapping went with the area, so a new area takes it.
    assert_eq!(reserve(&mut r, &mut s), AREA);
    assert_eq!(map_fixed(&mut r, &mut s, AREA + 0x1000), 0);
}

#[test]
fn channel_fence_and_control_event_share_the_real_gpu_syncpoint() {
    let (mut r, driver, mut s) = setup();
    let (channel, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let (ctrl, result) = open(&mut r, &mut s, "/dev/nvhost-ctrl");
    assert_eq!(result, 0);
    let mut alloc = [0; 32];
    assert_eq!(ioctl(&mut r, &mut s, channel, 0x48, 0x1a, &mut alloc), 0);
    let point = u32::from_le_bytes(alloc[12..16].try_into().unwrap());
    let mut submit = [0; 24];
    submit[12..16].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(submit_inline(&mut r, &mut s, channel, &mut submit), 0);
    assert_eq!(
        u32::from_le_bytes(submit[16..20].try_into().unwrap()),
        point
    );
    assert_eq!(u32::from_le_bytes(submit[20..24].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(submit[12..16].try_into().unwrap()), 0);
    let mut wait = [0; 16];
    wait[..4].copy_from_slice(&point.to_le_bytes());
    wait[4..8].copy_from_slice(&2u32.to_le_bytes());
    wait[8..12].copy_from_slice(&100u32.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, ctrl, 0, 0x1d, &mut wait), 5);
    let event_id = u32::from_le_bytes(wait[12..16].try_into().unwrap());
    let query = [ctrl.to_le_bytes(), event_id.to_le_bytes()].concat();
    let event = r.call(&mut s, 4, &query, &[], &[], &[]).copy_handles[0];
    assert!(
        !r.server
            .readable_event_from_handle(event)
            .unwrap()
            .is_signaled()
    );
    // The GPU runs the submission's two increments.
    for _ in 0..2 {
        driver.runtime().syncpoints().increment(point).unwrap();
    }
    assert!(
        r.server
            .readable_event_from_handle(event)
            .unwrap()
            .is_signaled()
    );
    r.call(&mut s, 2, &ctrl.to_le_bytes(), &[], &[], &[]);
    assert!(r.server.readable_event_from_handle(event).is_none());
    let gpu_event = r
        .call(
            &mut s,
            4,
            &[channel.to_le_bytes(), 1u32.to_le_bytes()].concat(),
            &[],
            &[],
            &[],
        )
        .copy_handles[0];
    r.call(&mut s, 2, &channel.to_le_bytes(), &[], &[], &[]);
    assert!(r.server.readable_event_from_handle(gpu_event).is_none());
    assert_eq!(driver.open_device_count(), 0);
}
#[test]
fn canceled_syncpoint_callback_cannot_signal_rearmed_event() {
    use std::sync::mpsc;
    use std::time::Duration;

    let (mut r, driver, mut s) = setup();
    let (ctrl, opened) = open(&mut r, &mut s, "/dev/nvhost-ctrl");
    assert_eq!(opened, 0);
    let sync = driver.runtime().syncpoints().clone();
    let point = sync.allocate(false).unwrap();
    assert_eq!(sync.value(point).unwrap(), 0);
    assert_eq!(sync.reserve(point, 2).unwrap(), 2);
    let (entered_tx, entered_rx) = mpsc::sync_channel(1);
    let (release_tx, release_rx) = mpsc::sync_channel(1);
    let (finished_tx, finished_rx) = mpsc::sync_channel(1);
    let blocker = sync
        .register(point, 1, move || {
            let entered = entered_tx.send(()).is_ok();
            let released = release_rx.recv_timeout(Duration::from_secs(30)).is_ok();
            let _ = finished_tx.send((entered, released));
        })
        .unwrap()
        .unwrap();
    let mut wait = [0; 16];
    wait[..4].copy_from_slice(&point.to_le_bytes());
    wait[4..8].copy_from_slice(&1u32.to_le_bytes());
    wait[8..12].copy_from_slice(&100u32.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, ctrl, 0, 29, &mut wait), 5);
    let event_id = u32::from_le_bytes(wait[12..16].try_into().unwrap());
    let query = [ctrl.to_le_bytes(), event_id.to_le_bytes()].concat();
    let handle = r.call(&mut s, 4, &query, &[], &[], &[]).copy_handles[0];
    let event = r.server.readable_event_from_handle(handle).unwrap();
    assert!(!event.is_signaled());

    let worker_sync = sync.clone();
    let worker = std::thread::spawn(move || worker_sync.increment(point));
    // Both threshold-one callbacks are detached before this first callback runs.
    let rearm = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let canceled = ioctl(&mut r, &mut s, ctrl, 0, 28, &mut event_id.to_le_bytes());
        wait[4..8].copy_from_slice(&2u32.to_le_bytes());
        let pending = ioctl(&mut r, &mut s, ctrl, 0, 29, &mut wait);
        (
            canceled,
            pending,
            u32::from_le_bytes(wait[12..16].try_into().unwrap()),
        )
    }));
    let released = release_tx.send(());
    let joined = worker.join();
    let callback = finished_rx.recv_timeout(Duration::from_secs(10));
    let first = (sync.value(point), event.is_signaled());
    let second_increment = sync.increment(point);
    let second = (sync.value(point), event.is_signaled());
    drop(blocker);
    let closed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        r.call(&mut s, 2, &ctrl.to_le_bytes(), &[], &[], &[]).data
    }));
    let shutdown = driver.shutdown();
    let point_released = sync.release(point);
    let handle_closed = r.server.readable_event_from_handle(handle).is_none();

    let (canceled, pending, rearmed_id) = rearm.unwrap();
    assert!(released.is_ok());
    assert_eq!(joined.unwrap().unwrap(), 1);
    assert_eq!(callback.unwrap(), (true, true));
    assert_eq!((canceled, pending, rearmed_id), (0, 5, event_id));
    assert_eq!(second_increment.unwrap(), 2);
    assert_eq!(closed.unwrap(), 0u32.to_le_bytes());
    shutdown.unwrap();
    point_released.unwrap();
    assert!(handle_closed);
    assert_eq!(driver.open_device_count(), 0);
    assert_eq!(first.0.unwrap(), 1);
    assert_eq!(second.0.unwrap(), 2);
    assert_eq!(
        (first.1, second.1),
        (false, true),
        "a canceled callback signaled the rearmed event before its threshold"
    );
}

#[test]
fn inline_ioctls_and_direction_sizes_use_guest_descriptors() {
    let (mut r, _driver, mut s) = setup();
    let (ctrl, result) = open(&mut r, &mut s, "/dev/nvhost-ctrl-gpu");
    assert_eq!(result, 0);
    let arguments = r.heap + 0x2000;
    let inline = r.heap + 0x4000;
    r.memory.write(arguments, &[0; 176]).unwrap();
    r.memory.write(inline, &[0; 160]).unwrap();
    let raw = 0xc0b04705u32;
    let data = [ctrl.to_le_bytes(), raw.to_le_bytes()].concat();
    assert_eq!(
        r.call(
            &mut s,
            12,
            &data,
            &[],
            &[(arguments, 176)],
            &[(arguments, 176), (inline, 160)]
        )
        .data,
        0u32.to_le_bytes()
    );
    let mut embedded = [0; 160];
    let mut returned = [0; 160];
    r.memory.read(arguments + 16, &mut embedded).unwrap();
    r.memory.read(inline, &mut returned).unwrap();
    assert_eq!(embedded, returned);
    assert_eq!(u32::from_le_bytes(returned[..4].try_into().unwrap()), 0x120);
    assert_eq!(
        r.call(
            &mut s,
            1,
            &data,
            &[],
            &[(arguments, 175)],
            &[(arguments, 176)]
        )
        .data,
        10u32.to_le_bytes()
    );
    let (channel, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let mut header = [0; 24];
    header[12..16].copy_from_slice(&2u32.to_le_bytes());
    r.memory.write(arguments, &header).unwrap();
    let data = [channel.to_le_bytes(), 0xc018481bu32.to_le_bytes()].concat();
    assert_eq!(
        r.call(
            &mut s,
            11,
            &data,
            &[],
            &[(arguments, 24), (inline, 0)],
            &[(arguments, 24)]
        )
        .data,
        0u32.to_le_bytes()
    );
    r.memory.read(arguments, &mut header).unwrap();
    assert_eq!(u32::from_le_bytes(header[20..24].try_into().unwrap()), 2);
}
#[test]
fn file_descriptors_are_reused_and_reject_another_owner() {
    let (mut r, driver, mut s) = setup();
    let (fd, result) = open(&mut r, &mut s, "/dev/nvmap");
    assert_eq!((fd, result), (1, 0));
    let other = r.another_process_identity();
    let mut second = session(NvService::new(driver));
    let process = r.server.export_process(other).unwrap();
    let (event, _) = jinnxd_kernel::event_pair(&r.server.scheduler_wake());
    let transfer = r.server.export_readable_event(&event).unwrap();
    assert_eq!(
        r.call(
            &mut second,
            3,
            &0u64.to_le_bytes(),
            &[process, transfer],
            &[],
            &[]
        )
        .data,
        0u32.to_le_bytes()
    );
    assert_eq!(
        r.call(&mut second, 2, &fd.to_le_bytes(), &[], &[], &[])
            .data,
        0x30010u32.to_le_bytes()
    );
    r.call(&mut s, 2, &fd.to_le_bytes(), &[], &[], &[]);
    assert_eq!(open(&mut r, &mut s, "/dev/nvmap"), (fd, 0));
}
#[test]
fn last_driver_owner_retires_channels_and_event_handles() {
    let (mut r, driver, mut s) = setup();
    let runtime = driver.runtime().clone();
    let (fd, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let handle = r
        .call(
            &mut s,
            4,
            &[fd.to_le_bytes(), 1u32.to_le_bytes()].concat(),
            &[],
            &[],
            &[],
        )
        .copy_handles[0];
    drop(s);
    assert!(r.server.readable_event_from_handle(handle).is_some());
    drop(driver);
    assert!(r.server.readable_event_from_handle(handle).is_none());
    assert_eq!(runtime.syncpoints().allocate(false).unwrap(), 1);
}
/// The Switch 2 graphics supervisor hosts NV sessions on its own server, so
/// a channel's events must live in the server whose replies copy them, not
/// the one the driver was built with.
#[test]
fn channel_events_live_in_the_server_hosting_the_session() {
    let driver_server = Receiver::new();
    let driver = NvDriver::new(GpuRuntime::new().0, &driver_server.server);
    let (mut r, mut s) = initialized(Receiver::new(), &driver);
    let (fd, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let query = [fd.to_le_bytes(), 1u32.to_le_bytes()].concat();
    let handle = r.call(&mut s, 4, &query, &[], &[], &[]).copy_handles[0];
    assert!(r.server.readable_event_from_handle(handle).is_some());
    r.call(&mut s, 2, &fd.to_le_bytes(), &[], &[], &[]);
    assert!(r.server.readable_event_from_handle(handle).is_none());
    driver.shutdown().unwrap();
}
#[test]
fn partial_channel_allocation_releases_handles_and_syncpoints() {
    let (mut r, driver, mut s) = setup();
    let (event, _) = jinnxd_kernel::event_pair(&r.server.scheduler_wake());
    let mut handles = Vec::new();
    while let Ok(handle) = r.server.export_readable_event(&event) {
        handles.push(handle);
    }
    assert!(handles.len() >= 2);
    for _ in 0..2 {
        r.server.close_handle(handles.pop().unwrap()).unwrap();
    }
    let address = r.heap + 0x1000;
    r.memory.write(address, b"/dev/nvhost-gpu").unwrap();
    assert!(matches!(
        r.dispatch(&mut s, 0, &[], &[], &[(address, 15)], &[]),
        jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Native(_))
    ));
    assert_eq!(driver.open_device_count(), 0);
    assert_eq!(driver.runtime().syncpoints().allocate(false).unwrap(), 1);
    for _ in 0..2 {
        handles.push(r.server.export_readable_event(&event).unwrap());
    }
    assert!(r.server.export_readable_event(&event).is_err());
    for handle in handles {
        r.server.close_handle(handle).unwrap();
    }
}
#[test]
fn address_space_preserves_non_power_alignment() {
    let (mut r, _driver, mut s) = setup();
    let (fd, result) = open(&mut r, &mut s, "/dev/nvhost-as-gpu");
    assert_eq!(result, 0);
    for expected in [1u64 << 32, (1u64 << 32) + 0x2000] {
        let mut arguments = [0; 24];
        arguments[..4].copy_from_slice(&1u32.to_le_bytes());
        arguments[4..8].copy_from_slice(&0x1000u32.to_le_bytes());
        arguments[16..24].copy_from_slice(&0x3000u64.to_le_bytes());
        assert_eq!(ioctl(&mut r, &mut s, fd, 0x41, 2, &mut arguments), 0);
        assert_eq!(
            u64::from_le_bytes(arguments[16..24].try_into().unwrap()),
            expected
        );
    }
}
#[test]
fn control_wait_returns_cached_min_before_refresh() {
    let (mut r, driver, mut s) = setup();
    let (channel, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let (ctrl, result) = open(&mut r, &mut s, "/dev/nvhost-ctrl");
    assert_eq!(result, 0);
    let mut submit = [0; 24];
    submit[12..16].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(submit_inline(&mut r, &mut s, channel, &mut submit), 0);
    let point = u32::from_le_bytes(submit[16..20].try_into().unwrap());
    // The GPU runs the submission's two increments.
    for _ in 0..2 {
        driver.runtime().syncpoints().increment(point).unwrap();
    }
    let mut wait = [0; 16];
    wait[..4].copy_from_slice(&point.to_le_bytes());
    wait[8..12].copy_from_slice(&100u32.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, ctrl, 0, 0x19, &mut wait), 0);
    assert_eq!(u32::from_le_bytes(wait[12..16].try_into().unwrap()), 0);
    wait[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, ctrl, 0, 0x19, &mut wait), 0);
    assert_eq!(u32::from_le_bytes(wait[12..16].try_into().unwrap()), 2);
}
#[test]
fn increment_with_value_retains_signed_count_boundary() {
    let (mut r, driver, mut s) = setup();
    let (fd, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let mut header = [0; 24];
    header[12..16].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(submit_inline(&mut r, &mut s, fd, &mut header), 0);
    let point = u32::from_le_bytes(header[16..20].try_into().unwrap());
    header[12..16].copy_from_slice(&0x100u32.to_le_bytes());
    header[20..24].copy_from_slice(&0x80000000u32.to_le_bytes());
    assert_eq!(submit_inline(&mut r, &mut s, fd, &mut header), 0);
    assert_eq!(u32::from_le_bytes(header[20..24].try_into().unwrap()), 0);
    assert_eq!(driver.runtime().syncpoints().max_value(point).unwrap(), 2);
}
#[test]
#[ignore = "requires headless Vulkan"]
fn legacy_gpfifo_submission_retains_its_local_header_copy() {
    let (mut r, driver, mut s, queue) = setup_with_queue();
    let mut gpu = Gpu::new(queue);
    let (fd, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let mut allocation = [0; 32];
    assert_eq!(ioctl(&mut r, &mut s, fd, 0x48, 0x1a, &mut allocation), 0);
    let point = u32::from_le_bytes(allocation[12..16].try_into().unwrap());
    let mut header = [0; 24];
    header[12..16].copy_from_slice(&2u32.to_le_bytes());
    header[16..20].copy_from_slice(&77u32.to_le_bytes());
    header[20..24].copy_from_slice(&999u32.to_le_bytes());
    let original = header;
    assert_eq!(ioctl(&mut r, &mut s, fd, 0x48, 8, &mut header), 0);
    assert_eq!(header, original);
    assert_eq!(driver.runtime().syncpoints().max_value(point).unwrap(), 2);
    gpu.run(point, 2);
    assert_eq!(driver.runtime().syncpoints().value(point).unwrap(), 2);
    gpu.finish();
}
/// The GPFIFO queue is unbounded. Submissions while the queue owner
/// is behind are queued rather than faulted, and run in order later.
#[test]
#[ignore = "requires headless Vulkan"]
fn queued_gpu_submissions_execute_in_order() {
    const SUBMISSIONS: u32 = 4097;
    let (mut r, driver, mut s, queue) = setup_with_queue();
    let mut gpu = Gpu::new(queue);
    let (fd, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let mut allocation = [0; 32];
    assert_eq!(ioctl(&mut r, &mut s, fd, 0x48, 0x1a, &mut allocation), 0);
    let point = u32::from_le_bytes(allocation[12..16].try_into().unwrap());
    // Each submission queues one host buffer that increments the syncpoint
    // twice. Nothing drains the queue until all are submitted.
    for submission in 1..=SUBMISSIONS {
        let mut header = [0; 24];
        header[12..16].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(submit_inline(&mut r, &mut s, fd, &mut header), 0);
        assert_eq!(
            u32::from_le_bytes(header[20..24].try_into().unwrap()),
            2 * submission
        );
    }
    gpu.run(point, 2 * SUBMISSIONS);
    assert_eq!(
        driver.runtime().syncpoints().value(point).unwrap(),
        2 * SUBMISSIONS
    );
    gpu.finish();
}
/// The GPU page table has no entry limit. More than 4096 separate
/// buffer mappings map and unmap through the address space device.
#[test]
fn more_than_4096_buffer_mappings_map_and_unmap() {
    const MAPPINGS: usize = 4097;
    let (mut r, _driver, mut s) = setup();
    let (map, result) = open(&mut r, &mut s, "/dev/nvmap");
    assert_eq!(result, 0);
    let (as_fd, result) = open(&mut r, &mut s, "/dev/nvhost-as-gpu");
    assert_eq!(result, 0);
    let mut create = [0; 8];
    create[..4].copy_from_slice(&0x1000u32.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, map, 1, 1, &mut create), 0);
    let mut alloc = [0; 32];
    alloc[..4].copy_from_slice(&create[4..8]);
    alloc[24..].copy_from_slice(&(r.heap + 0x10000).to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, map, 1, 4, &mut alloc), 0);
    // Every mapping selects the same CPU page, so no two entries merge.
    let mut addresses = Vec::with_capacity(MAPPINGS);
    for _ in 0..MAPPINGS {
        let mut mapping = [0; 40];
        mapping[8..12].copy_from_slice(&create[4..8]);
        mapping[12..16].copy_from_slice(&0x1000u32.to_le_bytes());
        assert_eq!(ioctl(&mut r, &mut s, as_fd, 0x41, 6, &mut mapping), 0);
        addresses.push(u64::from_le_bytes(mapping[32..40].try_into().unwrap()));
    }
    addresses.sort_unstable();
    addresses.dedup();
    assert_eq!(addresses.len(), MAPPINGS);
    for address in addresses {
        let mut unmap = address.to_le_bytes();
        assert_eq!(ioctl(&mut r, &mut s, as_fd, 0x41, 5, &mut unmap), 0);
    }
}
fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
/// The submission's GPFIFO entry points at unmapped GPU memory, so
/// fetching it at submission faults. The submission reserves nothing, and the
/// next fence is the syncpoint maximum, which the GPU reaches.
#[test]
#[ignore = "requires headless Vulkan"]
fn faulted_submission_leaves_later_fences_reachable() {
    let (mut r, _, mut s, queue) = setup_with_queue();
    let mut gpu = Gpu::new(queue);
    let (channel, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let (ctrl, result) = open(&mut r, &mut s, "/dev/nvhost-ctrl");
    assert_eq!(result, 0);
    let mut allocation = [0; 32];
    assert_eq!(
        ioctl(&mut r, &mut s, channel, 0x48, 0x1a, &mut allocation),
        0
    );
    let point = word(&allocation, 12);
    // SubmitGpfifo with FenceIncrement and one Proceed entry of one word at
    // GPU address 0x10000, which the channel has not mapped.
    let mut faulting = [0; 32];
    faulting[8..12].copy_from_slice(&1u32.to_le_bytes());
    faulting[12..16].copy_from_slice(&2u32.to_le_bytes());
    faulting[24..32].copy_from_slice(&(0x10000u64 | (1 << 42)).to_le_bytes());
    let address = r.heap + 0x2000;
    r.memory.write(address, &faulting).unwrap();
    let data = [channel.to_le_bytes(), 0xc0204808u32.to_le_bytes()].concat();
    assert!(matches!(
        r.dispatch(&mut s, 1, &data, &[], &[(address, 32)], &[(address, 32)]),
        jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Native(_))
    ));
    let mut submit = [0; 24];
    submit[12..16].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(submit_inline(&mut r, &mut s, channel, &mut submit), 0);
    let fence = word(&submit, 20);
    gpu.run(point, fence);
    // SyncptWait with a zero timeout: 0 once reached, 5 (Timeout) otherwise.
    let mut wait = [0; 12];
    wait[..4].copy_from_slice(&point.to_le_bytes());
    wait[4..8].copy_from_slice(&fence.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, ctrl, 0, 0x16, &mut wait), 0);
    let mut read_max = [0; 8];
    read_max[..4].copy_from_slice(&point.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, ctrl, 0, 0x1a, &mut read_max), 0);
    assert_eq!((fence, word(&read_max, 4)), (2, 2));
    gpu.finish();
}
/// Exhausting syncpoints returns zero. A channel then opens on syncpoint zero;
/// querying it returns TryAgain with value zero, and closing releases nothing.
#[test]
fn syncpoint_exhaustion_returns_zero_without_assigning_channel() {
    let (mut r, driver, mut s) = setup();
    let sync = driver.runtime().syncpoints().clone();
    let mut assigned = Vec::new();
    while let Ok(id) = sync.allocate(false) {
        assigned.push(id);
    }
    let (channel, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let mut allocation = [0; 32];
    assert_eq!(
        ioctl(&mut r, &mut s, channel, 0x48, 0x1a, &mut allocation),
        0
    );
    assert_eq!(word(&allocation, 12), 0);
    let mut submit = [0; 24];
    submit[12..16].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(submit_inline(&mut r, &mut s, channel, &mut submit), 0);
    assert_eq!((word(&submit, 16), word(&submit, 20)), (0, 2));
    let mut parameter = [0; 8];
    parameter[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(ioctl(&mut r, &mut s, channel, 0, 2, &mut parameter), 5);
    assert_eq!(word(&parameter, 4), 0);
    // The failed allocation is not cached: a freed syncpoint is assigned.
    let freed = assigned.pop().unwrap();
    sync.release(freed).unwrap();
    assert_eq!(ioctl(&mut r, &mut s, channel, 0, 2, &mut parameter), 0);
    assert_eq!(word(&parameter, 4), freed);
    assert_eq!(
        r.call(&mut s, 2, &channel.to_le_bytes(), &[], &[], &[])
            .data,
        0u32.to_le_bytes()
    );
    assert!(sync.allocate(false).is_err());
    let (ctrl, result) = open(&mut r, &mut s, "/dev/nvhost-ctrl");
    assert_eq!(result, 0);
    let mut read_max = [0; 8];
    assert_eq!(ioctl(&mut r, &mut s, ctrl, 0, 0x1a, &mut read_max), 0);
    assert_eq!(word(&read_max, 4), 2);
}
/// Opens a GPU channel bound to an address space and returns its descriptor,
/// its syncpoint and one GPFIFO entry whose command buffer increments that
/// syncpoint once.
fn channel_with_increment_entry(r: &mut Receiver, s: &mut ServiceSession) -> (i32, u32, u64) {
    let (map, result) = open(r, s, "/dev/nvmap");
    assert_eq!(result, 0);
    let (space, result) = open(r, s, "/dev/nvhost-as-gpu");
    assert_eq!(result, 0);
    let (channel, result) = open(r, s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let mut bind = channel.to_le_bytes();
    assert_eq!(ioctl(r, s, space, 0x41, 1, &mut bind), 0);
    let mut allocation = [0; 32];
    assert_eq!(ioctl(r, s, channel, 0x48, 0x1a, &mut allocation), 0);
    let point = word(&allocation, 12);
    let commands = r.heap + 0x10000;
    let words = [0x2001001c, 0, 0x2001001d, (point << 8) | 1];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    r.memory.write(commands, &bytes).unwrap();
    let mut create = [0; 8];
    create[..4].copy_from_slice(&0x1000u32.to_le_bytes());
    assert_eq!(ioctl(r, s, map, 1, 1, &mut create), 0);
    let mut alloc = [0; 32];
    alloc[..4].copy_from_slice(&create[4..8]);
    alloc[24..].copy_from_slice(&commands.to_le_bytes());
    assert_eq!(ioctl(r, s, map, 1, 4, &mut alloc), 0);
    let mut mapping = [0; 40];
    mapping[8..12].copy_from_slice(&create[4..8]);
    mapping[12..16].copy_from_slice(&0x1000u32.to_le_bytes());
    assert_eq!(ioctl(r, s, space, 0x41, 6, &mut mapping), 0);
    let gpu = u64::from_le_bytes(mapping[32..40].try_into().unwrap());
    let entry = (gpu & 0xffff_fffc) | ((gpu >> 32) & 0xff | (words.len() as u64) << 10) << 32;
    (channel, point, entry)
}
/// The GPU's front and back on a headless device, running the driver's
/// queued work.
struct Gpu {
    executor: router::Gpu,
    _native: gal::Native,
}
impl Gpu {
    fn new(commands: QueueOwner) -> Self {
        let instance = jinnxd_vulkan::Instance::new(&[], true).unwrap();
        let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
        let mut native = gal::Native::new(device, queue);
        let executor = router::Gpu::new(
            NativeEngineExecutor::new_with_settings(
                commands,
                native.take_producer(),
                native.compiler.clone(),
                Default::default(),
            )
            .unwrap(),
        );
        Self {
            executor,
            _native: native,
        }
    }
    /// Dispatches until syncpoint `point` reaches `value`, as a guest waits
    /// for its fence.
    fn run(&mut self, point: u32, value: u32) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        self.executor.dispatch_until(point, value, deadline);
    }
    fn finish(self) {
        self.executor.retire().unwrap();
    }
}
/// Inline submission takes every entry in the buffer and ignores
/// the header's entry count.
#[test]
#[ignore = "requires headless Vulkan"]
fn inline_submission_consumes_entries_despite_count() {
    let (mut r, driver, mut s, queue) = setup_with_queue();
    let mut gpu = Gpu::new(queue);
    let (channel, point, entry) = channel_with_increment_entry(&mut r, &mut s);
    let arguments = r.heap + 0x2000;
    let inline = r.heap + 0x3000;
    r.memory.write(inline, &entry.to_le_bytes()).unwrap();
    let data = [channel.to_le_bytes(), 0xc018481bu32.to_le_bytes()].concat();
    // Entry counts below, above and (as a signed value) below zero, each
    // against the one inline entry.
    for (submission, count) in (1..).zip([0u32, 2, u32::MAX]) {
        let mut header = [0; 24];
        header[8..12].copy_from_slice(&count.to_le_bytes());
        r.memory.write(arguments, &header).unwrap();
        let reply = r.call(
            &mut s,
            11,
            &data,
            &[],
            &[(arguments, 24), (inline, 8)],
            &[(arguments, 24)],
        );
        assert_eq!(reply.data, 0u32.to_le_bytes());
        gpu.run(point, submission);
        assert_eq!(
            driver.runtime().syncpoints().value(point).unwrap(),
            submission
        );
    }
    gpu.finish();
}
/// Submission writes the returned fence into the argument buffer before
/// reading the inline entries. An inline entry that
/// aliases argument bytes 16..24 therefore reads the fence, not the bytes the
/// guest wrote there.
#[test]
#[ignore = "requires headless Vulkan"]
fn inline_entry_aliasing_the_fence_reads_the_returned_fence() {
    let (mut r, driver, mut s, queue) = setup_with_queue();
    let mut gpu = Gpu::new(queue);
    let (channel, point, entry) = channel_with_increment_entry(&mut r, &mut s);
    let arguments = r.heap + 0x2000;
    // FenceIncrement. Bytes 16..24 hold an entry that would increment the
    // syncpoint once more if it were read before the fence replaced it.
    let mut header = [0; 24];
    header[12..16].copy_from_slice(&2u32.to_le_bytes());
    header[16..24].copy_from_slice(&entry.to_le_bytes());
    r.memory.write(arguments, &header).unwrap();
    let data = [channel.to_le_bytes(), 0xc018481bu32.to_le_bytes()].concat();
    let reply = r.call(
        &mut s,
        11,
        &data,
        &[],
        &[(arguments, 24), (arguments + 16, 8)],
        &[(arguments, 24)],
    );
    assert_eq!(reply.data, 0u32.to_le_bytes());
    r.memory.read(arguments, &mut header).unwrap();
    assert_eq!(
        (word(&header, 12), word(&header, 16), word(&header, 20)),
        (0, point, 2)
    );
    gpu.run(point, 2);
    // The fence words decode to an empty entry, so only the two FenceIncrement
    // host increments run.
    assert_eq!(driver.runtime().syncpoints().value(point).unwrap(), 2);
    assert_eq!(driver.runtime().syncpoints().max_value(point).unwrap(), 2);
    gpu.finish();
}
/// With fence-first argument writes, a refused inline submission leaves the
/// guest's argument bytes as written and reserves nothing.
#[test]
fn refused_inline_submission_leaves_the_fence_bytes_unchanged() {
    let (mut r, driver, mut s) = setup();
    let (channel, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let mut allocation = [0; 32];
    assert_eq!(
        ioctl(&mut r, &mut s, channel, 0x48, 0x1a, &mut allocation),
        0
    );
    let point = word(&allocation, 12);
    let arguments = r.heap + 0x2000;
    let inline = r.heap + 0x3000;
    // One Proceed entry of one word at GPU address 0x10000, which the channel
    // has not mapped, so its fetch at submission faults.
    r.memory
        .write(inline, &(0x10000u64 | (1 << 42)).to_le_bytes())
        .unwrap();
    let mut header = [0; 24];
    header[12..16].copy_from_slice(&2u32.to_le_bytes());
    header[16..24].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    r.memory.write(arguments, &header).unwrap();
    let data = [channel.to_le_bytes(), 0xc018481bu32.to_le_bytes()].concat();
    assert!(matches!(
        r.dispatch(
            &mut s,
            11,
            &data,
            &[],
            &[(arguments, 24), (inline, 8)],
            &[(arguments, 24)]
        ),
        jinnxd_ipc::DispatchOutcome::Fault(jinnxd_ipc::ServiceFault::Native(_))
    ));
    let mut after = [0; 24];
    r.memory.read(arguments, &mut after).unwrap();
    assert_eq!(after, header);
    assert_eq!(driver.runtime().syncpoints().max_value(point).unwrap(), 0);
}

fn remap_nv_page(memory: &jinnxd_kernel::RetainedProcessMemory, target: u64, source: u64) {
    let old = memory.resolve_pages(target, 4096).unwrap();
    let replacement = memory.resolve_pages(source, 4096).unwrap();
    memory
        .unmap_pages(target, &old, jinnxd_kernel::PageState::Heap)
        .unwrap();
    memory
        .map_pages(
            target,
            &replacement,
            jinnxd_kernel::PageState::Heap,
            jinnxd_kernel::Permission::ReadWrite,
        )
        .unwrap();
}

#[test]
fn ioctl_mutation_uses_direct_or_fragmented_receiver_memory() {
    let (mut r, _driver, mut s) = setup();
    let (fd, _) = open(&mut r, &mut s, "/dev/nvhost-ctrl-gpu");
    let direct = r.heap + 0x2000;
    let fragmented = r.heap + 0x4ff0;
    remap_nv_page(&r.memory, r.heap + 0x5000, r.heap + 0x10000);
    let mut seed = [0x5a; 176];
    seed[8..16].copy_from_slice(&0x12345678u64.to_le_bytes());
    for (address, flags) in [(direct, 0), (fragmented, 0x40000000)] {
        r.memory.write(address, &seed).unwrap();
        let data = [fd.to_le_bytes(), (flags | 0x00b04705u32).to_le_bytes()].concat();
        assert_eq!(
            r.call(&mut s, 1, &data, &[], &[(address, 176)], &[]).data,
            0u32.to_le_bytes()
        );
        let mut actual = [0; 176];
        r.memory.read(address, &mut actual).unwrap();
        if address == direct {
            assert_eq!(u64::from_le_bytes(actual[..8].try_into().unwrap()), 160);
            assert_eq!(word(&actual, 16), 0x120);
        } else {
            assert_eq!(actual, seed);
        }
    }
    // Output-only stubs expose the retained fragmented argument bytes, including
    // handler changes that were never written back to the input descriptor.
    let output = r.heap + 0x7000;
    let data = [fd.to_le_bytes(), 0x802c4703u32.to_le_bytes()].concat();
    assert_eq!(
        r.call(&mut s, 1, &data, &[], &[], &[(output, 176)]).data,
        0u32.to_le_bytes()
    );
    let mut retained = [0; 176];
    r.memory.read(output, &mut retained).unwrap();
    assert_eq!(u64::from_le_bytes(retained[..8].try_into().unwrap()), 160);
    assert_eq!(&retained[8..16], &seed[8..16]);
    assert_eq!(word(&retained, 16), 0x120);
}

#[test]
fn ioctl3_overlap_observes_inline_then_argument_writes() {
    let (mut r, _driver, mut s) = setup();
    let (fd, _) = open(&mut r, &mut s, "/dev/nvhost-ctrl-gpu");
    let arguments = r.heap + 0x2000;
    r.memory.write(arguments, &[0; 176]).unwrap();
    let data = [fd.to_le_bytes(), 0xc0b04705u32.to_le_bytes()].concat();
    // Inline aliases the argument header. The argument's embedded copy shifts
    // that same live physical span right by 16 bytes before output writeback.
    assert_eq!(
        r.call(
            &mut s,
            12,
            &data,
            &[],
            &[(arguments, 176)],
            &[(arguments, 176), (arguments, 160)]
        )
        .data,
        0u32.to_le_bytes()
    );
    let mut result = [0; 176];
    r.memory.read(arguments, &mut result).unwrap();
    assert_eq!(word(&result, 0), 0x120);
    assert_eq!(word(&result, 4), 0xb);
    assert_eq!(word(&result, 16), 0x120);
    assert_eq!(word(&result, 20), 0xb);
    assert_eq!(word(&result, 32), 0x40000);
}

#[test]
fn ioctl3_writeback_updates_overlapping_inline_view() {
    let (mut r, _driver, mut s) = setup();
    let (fd, _) = open(&mut r, &mut s, "/dev/nvhost-ctrl-gpu");
    let arguments = r.heap + 0x2f60;
    remap_nv_page(&r.memory, r.heap + 0x3000, r.heap + 0x10000);
    r.memory.write(arguments, &[0; 176]).unwrap();
    // The 176-byte arguments straddle fragmented pages, while the overlapping
    // 160-byte inline view fits the first physical page.
    let data = [fd.to_le_bytes(), 0xc0b04705u32.to_le_bytes()].concat();
    assert_eq!(
        r.call(
            &mut s,
            12,
            &data,
            &[],
            &[(arguments, 176)],
            &[(arguments, 176), (arguments, 160)]
        )
        .data,
        0u32.to_le_bytes()
    );
    let mut result = [0; 176];
    r.memory.read(arguments, &mut result).unwrap();
    assert_eq!(u64::from_le_bytes(result[..8].try_into().unwrap()), 160);
    assert_eq!(word(&result, 16), 0x120);
    assert_eq!(word(&result, 32), 0x40000);
}

#[test]
fn host1x_fault_retains_direct_and_staged_prefixes() {
    let (mut r, driver, mut s) = setup();
    let (fd, _) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    let point = driver.runtime().syncpoints().allocate(false).unwrap();
    let direct = r.heap + 0x2000;
    let fragmented = r.heap + 0x4ff0;
    remap_nv_page(&r.memory, r.heap + 0x5000, r.heap + 0x10000);
    let mut submit = [0; 52];
    submit[..4].copy_from_slice(&1u32.to_le_bytes());
    submit[8..12].copy_from_slice(&1u32.to_le_bytes());
    submit[12..16].copy_from_slice(&1u32.to_le_bytes());
    submit[28..32].copy_from_slice(&point.to_le_bytes());
    submit[32..36].copy_from_slice(&1u32.to_le_bytes());
    for (index, address) in [direct, fragmented].into_iter().enumerate() {
        r.memory.write(address, &submit).unwrap();
        let data = [fd.to_le_bytes(), 0xc0340001u32.to_le_bytes()].concat();
        assert!(matches!(
            r.dispatch(&mut s, 1, &data, &[], &[(address, 52)], &[(address, 52)]),
            jinnxd_ipc::DispatchOutcome::Fault(_)
        ));
        let mut actual = [0; 52];
        r.memory.read(address, &mut actual).unwrap();
        assert_eq!(word(&actual, 48), if index == 0 { 1 } else { 0 });
        assert_eq!(
            driver.runtime().syncpoints().max_value(point).unwrap(),
            index as u32 + 1
        );
    }
    let output = r.heap + 0x7000;
    r.memory.write(output, &[0x55; 52]).unwrap();
    let data = [fd.to_le_bytes(), 0x80340001u32.to_le_bytes()].concat();
    assert!(matches!(
        r.dispatch(&mut s, 1, &data, &[], &[], &[(output, 52)]),
        jinnxd_ipc::DispatchOutcome::Fault(_)
    ));
    let mut unchanged = [0; 52];
    r.memory.read(output, &mut unchanged).unwrap();
    assert_eq!(unchanged, [0x55; 52]);
    let (ctrl, _) = open(&mut r, &mut s, "/dev/nvhost-ctrl-gpu");
    let data = [ctrl.to_le_bytes(), 0x802c4703u32.to_le_bytes()].concat();
    r.call(&mut s, 1, &data, &[], &[], &[(output, 52)]);
    let mut retained = [0; 52];
    r.memory.read(output, &mut retained).unwrap();
    assert_eq!(word(&retained, 48), 3);
}

#[test]
fn inline_acquisition_precedes_size_and_descriptor_checks() {
    let (mut r, _driver, mut s) = setup();
    let (fd, _) = open(&mut r, &mut s, "/dev/nvhost-ctrl-gpu");
    let arguments = r.heap + 0x2000;
    r.memory.write(arguments, &[0x55; 176]).unwrap();
    for variant in [11, 12] {
        let data = [(-1i32).to_le_bytes(), 0xc0b04705u32.to_le_bytes()].concat();
        let inputs = if variant == 11 {
            vec![(arguments, 175), (0, 160)]
        } else {
            vec![(arguments, 175)]
        };
        let outputs = if variant == 12 {
            vec![(arguments, 176), (0, 160)]
        } else {
            vec![(arguments, 176)]
        };
        assert!(matches!(
            r.dispatch(&mut s, variant, &data, &[], &inputs, &outputs),
            jinnxd_ipc::DispatchOutcome::Fault(_)
        ));
    }
    let data = [fd.to_le_bytes(), 0xc0b04705u32.to_le_bytes()].concat();
    assert!(matches!(
        r.dispatch(
            &mut s,
            12,
            &data,
            &[],
            &[(arguments, 176)],
            &[(arguments, 176), (arguments + 256, 159)]
        ),
        jinnxd_ipc::DispatchOutcome::Fault(_)
    ));
    let mut actual = [0; 176];
    r.memory.read(arguments, &mut actual).unwrap();
    assert_eq!(actual, [0x55; 176]);
}

#[test]
fn ioctl_payload_allocation_only_stages_fragmented_memory() {
    let (mut r, _driver, mut s) = setup();
    let (fd, _) = open(&mut r, &mut s, "/dev/nvhost-ctrl-gpu");
    let arguments = r.heap + 0x2000;
    let inline = r.heap + 0x6000;
    r.memory.write(arguments, &[0x5a; 8193]).unwrap();
    r.memory.write(inline, &[0xa5; 8194]).unwrap();
    let data = [fd.to_le_bytes(), 0xc0b04705u32.to_le_bytes()].concat();
    for fragmented in [false, true] {
        if fragmented {
            remap_nv_page(&r.memory, arguments + 4096, r.heap + 0x12000);
            remap_nv_page(&r.memory, inline + 4096, r.heap + 0x14000);
        }
        for request in 0..4 {
            let allocations = payload_allocations(|| {
                assert_eq!(
                    r.call(
                        &mut s,
                        12,
                        &data,
                        &[],
                        &[(arguments, 8193)],
                        &[(arguments, 8193), (inline, 8194)]
                    )
                    .data,
                    0u32.to_le_bytes()
                );
            });
            assert_eq!(allocations, if fragmented && request == 0 { 2 } else { 0 });
            let mut value = [0; 4];
            r.memory.read(inline, &mut value).unwrap();
            assert_eq!(u32::from_le_bytes(value), 0x120);
        }
    }
    let output_only = [fd.to_le_bytes(), 0x802c4703u32.to_le_bytes()].concat();
    assert_eq!(
        payload_allocations(|| {
            r.call(&mut s, 1, &output_only, &[], &[], &[(arguments, 8193)]);
        }),
        0
    );
    let mut preserved = [0; 1];
    r.memory.read(arguments + 8192, &mut preserved).unwrap();
    assert_eq!(preserved, [0x5a]);
    r.memory.read(inline + 8193, &mut preserved).unwrap();
    assert_eq!(preserved, [0xa5]);
}

#[test]
fn ioctl2_streams_inline_words_without_payload_allocation() {
    let (mut r, _driver, mut s) = setup();
    let (fd, _) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    let arguments = r.heap + 0x2000;
    let inline = r.heap + 0x6000;
    let mut words = [0; 8194];
    for entry in words.chunks_exact_mut(8) {
        entry.copy_from_slice(&(1u64 << 63).to_le_bytes());
    }
    r.memory.write(arguments, &[0; 24]).unwrap();
    r.memory.write(inline, &words).unwrap();
    let data = [fd.to_le_bytes(), 0xc018481bu32.to_le_bytes()].concat();
    for fragmented in [false, true] {
        if fragmented {
            remap_nv_page(&r.memory, inline + 4096, r.heap + 0x14000);
            r.memory.write(inline, &words).unwrap();
        }
        for request in 0..2 {
            let allocations = payload_allocations(|| {
                assert_eq!(
                    r.call(
                        &mut s,
                        11,
                        &data,
                        &[],
                        &[(arguments, 24), (inline, 8194)],
                        &[(arguments, 24)]
                    )
                    .data,
                    0u32.to_le_bytes()
                );
            });
            assert_eq!(allocations, usize::from(fragmented && request == 0));
        }
    }
}

#[test]
fn syncpoint_allocation_keeps_host1x_reservations() {
    let (mut r, _driver, mut s) = setup();
    let (channel, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let (control, result) = open(&mut r, &mut s, "/dev/nvhost-ctrl");
    assert_eq!(result, 0);
    // The first channel owns point 1. Host1x accepts reservations for point 2
    // before a channel has allocated it.
    let point = 2u32;
    for increments in [5u32, 7] {
        let mut submit = [0; 40];
        submit[8..12].copy_from_slice(&1u32.to_le_bytes());
        submit[12..16].copy_from_slice(&1u32.to_le_bytes());
        submit[16..20].copy_from_slice(&point.to_le_bytes());
        submit[20..24].copy_from_slice(&increments.to_le_bytes());
        assert_eq!(ioctl(&mut r, &mut s, channel, 0, 1, &mut submit), 0);
        assert_eq!(word(&submit, 36), increments);

        let (allocated, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
        assert_eq!(result, 0);
        let mut allocation = [0; 32];
        assert_eq!(
            ioctl(&mut r, &mut s, allocated, 0x48, 0x1a, &mut allocation),
            0
        );
        assert_eq!(word(&allocation, 12), point);
        assert_eq!(word(&allocation, 16), 0);
        let mut maximum = [0; 8];
        maximum[..4].copy_from_slice(&point.to_le_bytes());
        assert_eq!(ioctl(&mut r, &mut s, control, 0, 26, &mut maximum), 0);
        assert_eq!(word(&maximum, 4), increments);

        assert_eq!(
            r.call(&mut s, 2, &allocated.to_le_bytes(), &[], &[], &[])
                .data,
            0u32.to_le_bytes()
        );
        assert_eq!(ioctl(&mut r, &mut s, control, 0, 26, &mut maximum), 0);
        assert_eq!(word(&maximum, 4), 0);
    }
}

#[test]
fn short_fence_array_retains_completed_reservations() {
    let (mut r, driver, mut s) = setup();
    let (channel, result) = open(&mut r, &mut s, "/dev/nvhost-gpu");
    assert_eq!(result, 0);
    let mut allocation = [0; 32];
    assert_eq!(
        ioctl(&mut r, &mut s, channel, 0x48, 0x1a, &mut allocation),
        0
    );
    let point = word(&allocation, 12);
    let mut submit = [0; 60];
    submit[8..12].copy_from_slice(&2u32.to_le_bytes());
    submit[12..16].copy_from_slice(&1u32.to_le_bytes());
    for (offset, increments) in [(16, 5u32), (36, 7)] {
        submit[offset..offset + 4].copy_from_slice(&point.to_le_bytes());
        submit[offset + 4..offset + 8].copy_from_slice(&increments.to_le_bytes());
    }
    let address = r.heap + 0x2000;
    r.memory.write(address, &submit).unwrap();
    let request = [channel.to_le_bytes(), 0xc03c0001u32.to_le_bytes()].concat();
    assert!(matches!(
        r.dispatch(&mut s, 1, &request, &[], &[(address, 60)], &[(address, 60)]),
        jinnxd_ipc::DispatchOutcome::Fault(_)
    ));
    let mut actual = [0; 60];
    r.memory.read(address, &mut actual).unwrap();
    assert_eq!(word(&actual, 56), 5);
    assert_eq!(driver.runtime().syncpoints().max_value(point).unwrap(), 5);
}
