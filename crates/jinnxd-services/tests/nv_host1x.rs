#[path = "support/audio_receiver.rs"]
mod receiver_fixture;
#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
use jinnxd_gpu::GpuRuntime;
use jinnxd_ipc::ServiceSession;
use jinnxd_kernel::SvcCall;
use jinnxd_memory::GuestMemory;
use jinnxd_services::nv::Host1xEndpoint;
use jinnxd_services::nv::{NvDriver, NvService, host1x::Host1x};
use receiver_fixture::{Receiver, session};
use serde_json::Value;
use std::sync::Arc;

struct Guest {
    receiver: Receiver,
    driver: Arc<NvDriver>,
    media: Arc<Host1x>,
    service: ServiceSession,
    map_fd: i32,
    scratch: u64,
}
impl Guest {
    fn new() -> Self {
        let mut receiver = Receiver::new();
        assert_eq!(
            {
                let _callback = receiver.thread.enter_callback();
                receiver
                    .thread
                    .call(SvcCall::SetHeapSize { size: 0x400000 })
            }
            .unwrap()
            .result,
            0
        );
        let (runtime, _) = GpuRuntime::new();
        let media = Arc::new(Host1x::new(runtime.clone()));
        let driver = NvDriver::with_host1x(runtime, &receiver.server, Some(media.clone()));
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
        let scratch = receiver.heap + 0x300000;
        let mut guest = Self {
            receiver,
            driver,
            media,
            service,
            map_fd: 0,
            scratch,
        };
        guest.map_fd = guest.open("/dev/nvmap");
        guest
    }
    fn open(&mut self, path: &str) -> i32 {
        self.receiver
            .memory
            .write(self.scratch, path.as_bytes())
            .unwrap();
        let reply = self.receiver.call(
            &mut self.service,
            0,
            &[],
            &[],
            &[(self.scratch, path.len() as u64)],
            &[],
        );
        assert_eq!(u32::from_le_bytes(reply.data[4..8].try_into().unwrap()), 0);
        i32::from_le_bytes(reply.data[..4].try_into().unwrap())
    }
    fn ioctl(&mut self, fd: i32, ty: u8, nr: u8, args: &mut [u8]) -> u32 {
        self.receiver.memory.write(self.scratch, args).unwrap();
        let raw = 0xc0000000 | ((args.len() as u32) << 16) | ((ty as u32) << 8) | nr as u32;
        let reply = self.receiver.call(
            &mut self.service,
            1,
            &[fd.to_le_bytes(), raw.to_le_bytes()].concat(),
            &[],
            &[(self.scratch, args.len() as u64)],
            &[(self.scratch, args.len() as u64)],
        );
        self.receiver.memory.read(self.scratch, args).unwrap();
        u32::from_le_bytes(reply.data.try_into().unwrap())
    }
    fn allocate(&mut self, address: u64, size: u32) -> u32 {
        let mut create = [size.to_le_bytes(), [0; 4]].concat();
        assert_eq!(self.ioctl(self.map_fd, 1, 1, &mut create), 0);
        let id = u32::from_le_bytes(create[4..8].try_into().unwrap());
        let mut alloc = vec![0; 32];
        alloc[..4].copy_from_slice(&id.to_le_bytes());
        alloc[24..32].copy_from_slice(&address.to_le_bytes());
        assert_eq!(self.ioctl(self.map_fd, 1, 4, &mut alloc), 0);
        id
    }
    fn map(&mut self, fd: i32, id: u32) -> u32 {
        let mut args = vec![0; 20];
        args[..4].copy_from_slice(&1u32.to_le_bytes());
        args[12..16].copy_from_slice(&id.to_le_bytes());
        assert_eq!(self.ioctl(fd, 0, 9, &mut args), 0);
        u32::from_le_bytes(args[16..20].try_into().unwrap())
    }
    fn point(&mut self, fd: i32, index: u32) -> u32 {
        let mut args = [index.to_le_bytes(), [0; 4]].concat();
        assert_eq!(self.ioctl(fd, 0, 2, &mut args), 0);
        u32::from_le_bytes(args[4..8].try_into().unwrap())
    }
    fn submit(&mut self, fd: i32, words: &[u32], point: u32, increments: u32, split: usize) {
        let address = self.receiver.heap + 0x280000;
        self.receiver
            .memory
            .write(
                address,
                &words
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let id = self.allocate(address, 0x1000);
        let mut args = vec![0; 16 + 24 + 20 + 4];
        for (offset, value) in [
            (0, 2),
            (8, 1),
            (12, 1),
            (16, id),
            (24, split as u32),
            (28, id),
            (32, split as u32 * 4),
            (36, (words.len() - split) as u32),
            (40, point),
            (44, increments),
        ] {
            args[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(self.ioctl(fd, 0, 1, &mut args), 0);
        assert_eq!(
            u32::from_le_bytes(args[60..64].try_into().unwrap()),
            increments
        );
    }
    /// Waits until the GPU runtime has published every increment submitted
    /// on `point`, as a guest fence wait does.
    fn settle(&self, point: u32) {
        let sync = self.driver.runtime().syncpoints();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while sync.value(point).unwrap() != sync.max_value(point).unwrap() {
            assert!(
                std::time::Instant::now() < deadline,
                "syncpoint {point} did not complete"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    fn close(&mut self, fd: i32) {
        assert_eq!(
            self.receiver
                .call(&mut self.service, 2, &fd.to_le_bytes(), &[], &[], &[])
                .data,
            0u32.to_le_bytes()
        );
    }
}
/// Reads a decoded surface back from guest memory through the NVDEC surface
/// cache, as a decode reads its references. `dma` is the device address of
/// the guest allocation at `cpu`.
fn read_back(
    memory: &jinnxd_kernel::RetainedProcessMemory,
    cpu: u64,
    dma: u64,
    (luma_offset, chroma_offset): (u32, u32),
    (width, height): (i32, i32),
) -> jinnxd_vp9::surface::Surface {
    struct Readback<'a> {
        memory: &'a jinnxd_kernel::RetainedProcessMemory,
        cpu: u64,
        dma: u64,
    }
    impl jinnxd_nvdec::DeviceMemory for Readback<'_> {
        fn read(&self, address: u64, data: &mut [u8]) {
            self.memory
                .read(self.cpu + address - self.dma, data)
                .unwrap();
        }
        fn write(&mut self, _: u64, _: &[u8]) {
            unreachable!()
        }
    }
    let mut cache = jinnxd_nvdec::SurfaceCache::new();
    let request = jinnxd_nvdec::SurfaceRequest {
        owner: jinnxd_nvdec::DecoderId(0),
        luma_offset,
        chroma_offset,
        width,
        height,
    };
    let readback = Readback { memory, cpu, dma };
    let id = cache
        .get(&readback, request, || {
            Ok(jinnxd_vp9::surface::Surface::new(width, height))
        })
        .unwrap();
    cache.surface(id).unwrap().clone()
}

fn method(words: &mut Vec<u32>, register: u32, value: u32) {
    words.extend([0x10100002, register / 4, value]);
}
fn hash(bytes: &[u8]) -> String {
    format!(
        "{:016x}",
        bytes
            .iter()
            .fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64)
                .wrapping_mul(0x100000001b3))
    )
}

#[test]
fn vic_guest_ioctl_executes_before_done_fence() {
    let case: Value = serde_json::from_str(
        include_str!("../../../tests/fixtures/vic.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    let execute = &case["executes"][0];
    let mut state = case["seed"].as_u64().unwrap();
    let mut seeded = Vec::new();
    for _ in 0..case["mem_size"].as_u64().unwrap() / 8 {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        seeded.extend((z ^ (z >> 31)).to_le_bytes());
    }
    let number = |v: &Value| v.as_u64().unwrap() as u32;
    let config = number(&execute["config_offset"]) as usize * 256;
    seeded[config..config + 1552].fill(0);
    for word in execute["config"].as_array().unwrap() {
        let offset = config + number(&word[0]) as usize * 8;
        seeded[offset..offset + 8].copy_from_slice(&word[1].as_u64().unwrap().to_le_bytes());
    }
    let mut guest = Guest::new();
    let fd = guest.open("/dev/nvhost-vic");
    let point = guest.point(fd, 0);
    guest
        .receiver
        .memory
        .write(guest.receiver.heap, &seeded)
        .unwrap();
    let map = guest.allocate(guest.receiver.heap, seeded.len() as u32);
    let dma = guest.map(fd, map);
    assert_eq!(dma, 4096);
    let base = dma / 256;
    let mut words = vec![0x5d << 6];
    method(&mut words, 0x708, number(&execute["config_offset"]) + base);
    for surface in execute["surfaces"].as_array().unwrap() {
        let offset = 0x400 + (number(&surface[0]) * 8 + number(&surface[1])) * 12;
        for plane in 0..3 {
            method(
                &mut words,
                offset + plane * 4,
                number(&surface[plane as usize + 2]) + base,
            );
        }
    }
    for plane in 0..3 {
        method(
            &mut words,
            0x720 + plane * 4,
            number(&execute["output"][plane as usize]) + base,
        );
    }
    method(&mut words, 0x300, 0);
    words.extend([0x40000100 | point, 0x40000000 | point]);
    // Split a THI method packet across command-buffer submissions.
    guest.submit(fd, &words, point, 2, 3);
    guest.settle(point);
    assert_eq!(guest.driver.runtime().syncpoints().value(point).unwrap(), 2);
    for expected in execute["writes"].as_array().unwrap() {
        let address = expected[0].as_u64().unwrap();
        let size = expected[1].as_u64().unwrap() as usize;
        let mut bytes = vec![0; size];
        guest
            .receiver
            .memory
            .read(guest.receiver.heap + address, &mut bytes)
            .unwrap();
        assert_eq!(hash(&bytes), expected[2].as_str().unwrap());
    }
    let nvdec = guest.open("/dev/nvhost-nvdec");
    assert_eq!(guest.map(nvdec, map), dma);
    let mut unmap = vec![0; 20];
    unmap[..4].copy_from_slice(&1u32.to_le_bytes());
    unmap[12..16].copy_from_slice(&map.to_le_bytes());
    assert_eq!(guest.ioctl(fd, 0, 10, &mut unmap), 0);
    assert_eq!(guest.map(nvdec, map), dma);
    guest.close(fd);
    guest.close(nvdec);
    assert_eq!(guest.media.context_count(), 0);
    guest.driver.shutdown().unwrap();
}

/// A failed decode leaves its picture unwritten but still completes the
/// guest's fence, so a game waiting on it does not hang.
#[test]
fn nvdec_execute_failure_still_signals_its_done_increment() {
    let mut guest = Guest::new();
    let fd = guest.open("/dev/nvhost-nvdec");
    let point = guest.point(fd, 1);
    // Unmapped setup reads zeros; the explicit bitstream size reproduces the
    // signed span-size exception before native decoder initialization.
    let mut setup = [0u8; 768];
    setup[72..76].copy_from_slice(&0x80000000u32.to_le_bytes());
    let address = guest.receiver.heap + 0x10000;
    guest.receiver.memory.write(address, &setup).unwrap();
    // The output surface's luma and chroma, filled with a marker.
    let output = address + 0x400;
    let marker = [0xa5; 0xc00];
    guest.receiver.memory.write(output, &marker).unwrap();
    let map = guest.allocate(address, 4096);
    let dma = guest.map(fd, map);
    let mut words = vec![0xf0 << 6];
    method(&mut words, 0x200, 3);
    method(&mut words, 0x404, dma / 256);
    method(&mut words, 0x430, (dma + 0x400) / 256);
    method(&mut words, 0x474, (dma + 0x800) / 256);
    method(&mut words, 0x300, 0);
    words.push(0x40000100 | point);
    guest.submit(fd, &words, point, 1, 4);
    guest.settle(point);
    assert_eq!(guest.driver.runtime().syncpoints().value(point).unwrap(), 1);
    let mut surface = [0; 0xc00];
    guest.receiver.memory.read(output, &mut surface).unwrap();
    assert_eq!(surface, marker);
    guest.close(fd);
    assert_eq!(guest.media.context_count(), 0);
}

/// The frame probe's input generator, with its probabilities
/// packed into the NVDEC guest layout instead of passed directly to the core.
fn vp9_frame_input(frame: &Value) -> (Vec<u8>, Vec<u8>) {
    let mut state = frame["seed"].as_u64().unwrap();
    let mut next = || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    };
    let mut fields = std::collections::BTreeMap::new();
    for (name, size) in [
        ("key_y", 900),
        ("seg_tree", 7),
        ("seg_pred", 3),
        ("key_uv", 90),
        ("y", 36),
        ("uv", 90),
        ("key_part", 48),
        ("part", 48),
        ("coef", 1728),
        ("interp", 8),
        ("inter", 21),
        ("intra", 4),
        ("comp_inter", 5),
        ("single", 10),
        ("comp_ref", 5),
        ("tx32", 6),
        ("tx16", 4),
        ("tx8", 2),
        ("skip", 3),
        ("joints", 3),
        ("sign", 2),
        ("classes", 20),
        ("class0", 2),
        ("bits", 20),
        ("class0_fp", 12),
        ("fp", 6),
        ("class0_hp", 2),
        ("hp", 2),
    ] {
        fields.insert(
            name,
            (0..size)
                .map(|_| (1 + next() % 255) as u8)
                .collect::<Vec<_>>(),
        );
    }
    if let Some(value) = frame["inter_mode_prob"].as_u64() {
        fields.get_mut("inter").unwrap().fill(value as u8);
    }
    let mut entropy = Vec::new();
    let mut rows = |name: &str, count: usize, start: usize, size: usize, padding: usize| {
        for row in fields[name].chunks_exact(count) {
            entropy.extend_from_slice(&row[start..start + size]);
            entropy.resize(entropy.len() + padding, 0);
        }
    };
    rows("key_y", 9, 0, 8, 0);
    rows("key_y", 9, 8, 1, 0);
    entropy.extend([0; 3]);
    entropy.extend(&fields["seg_tree"]);
    entropy.extend(&fields["seg_pred"]);
    entropy.extend([0; 15]);
    // Reborrow the output between the padded guest-array groups.
    let append_rows =
        |out: &mut Vec<u8>, name: &str, count: usize, start: usize, size: usize, padding: usize| {
            for row in fields[name].chunks_exact(count) {
                out.extend_from_slice(&row[start..start + size]);
                out.resize(out.len() + padding, 0);
            }
        };
    append_rows(&mut entropy, "key_uv", 9, 0, 8, 0);
    append_rows(&mut entropy, "key_uv", 9, 8, 1, 0);
    entropy.extend([0; 6]);
    append_rows(&mut entropy, "inter", 3, 0, 3, 1);
    entropy.extend(&fields["intra"]);
    append_rows(&mut entropy, "uv", 9, 0, 8, 0);
    for name in ["tx8", "tx16", "tx32"] {
        entropy.extend(&fields[name]);
    }
    append_rows(&mut entropy, "y", 9, 8, 1, 0);
    append_rows(&mut entropy, "y", 9, 0, 8, 0);
    for name in ["key_part", "part"] {
        append_rows(&mut entropy, name, 3, 0, 3, 1);
    }
    append_rows(&mut entropy, "uv", 9, 8, 1, 0);
    for name in ["interp", "comp_inter", "skip"] {
        entropy.extend(&fields[name]);
    }
    entropy.push(0);
    for name in [
        "joints",
        "sign",
        "class0",
        "fp",
        "class0_hp",
        "hp",
        "classes",
        "class0_fp",
        "bits",
        "single",
        "comp_ref",
    ] {
        entropy.extend(&fields[name]);
    }
    entropy.extend([0; 17]);
    append_rows(&mut entropy, "coef", 3, 0, 3, 1);
    assert_eq!(entropy.len(), 0xea0);
    let size = frame["tiles"][0][1].as_u64().unwrap() as usize;
    let mut bitstream = Vec::new();
    while bitstream.len() < size {
        bitstream.extend(next().to_le_bytes());
    }
    bitstream.truncate(size);
    bitstream[0] &= 127;
    (entropy, bitstream)
}

#[test]
fn vp9_guest_writes_frame_motion_vectors_and_backward_counts() {
    let case: Value = include_str!("../../../tests/fixtures/vp9-frame.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .find(|r| r["id"] == "intra-0-64x64")
        .unwrap();
    let frame = &case["frames"][0];
    let (entropy, bitstream) = vp9_frame_input(frame);
    let mut picture = [0u8; 256];
    picture[0x30..0x34].copy_from_slice(&(bitstream.len() as u32).to_le_bytes());
    for index in 0..4 {
        let offset = 0x48 + index * 8;
        picture[offset..offset + 2].copy_from_slice(&64u16.to_le_bytes());
        picture[offset + 2..offset + 4].copy_from_slice(&64u16.to_le_bytes());
    }
    picture[0x68..0x6c].copy_from_slice(&1u32.to_le_bytes());
    for (offset, name) in [
        (0x70, "lf_level"),
        (0x71, "sharpness"),
        (0x72, "q"),
        (0x73, "y_dc"),
        (0x74, "uv_ac"),
        (0x75, "uv_dc"),
        (0x76, "lossless"),
        (0x77, "tx_mode"),
        (0x78, "hp"),
        (0x79, "interp"),
        (0x7a, "ref_mode"),
        (0x7b, "comp_fixed"),
    ] {
        picture[offset] = frame[name]
            .as_i64()
            .map(|v| v as u8)
            .unwrap_or_else(|| u8::from(frame[name].as_bool().unwrap()));
    }
    picture[0x7c..0x7e].copy_from_slice(&[1, 2]);
    let mut guest = Guest::new();
    let fd = guest.open("/dev/nvhost-nvdec");
    let point = guest.point(fd, 2);
    let address = guest.receiver.heap + 0x40000;
    let map = guest.allocate(address, 0x20000);
    let dma = guest.map(fd, map);
    guest.receiver.memory.write(address, &picture).unwrap();
    guest
        .receiver
        .memory
        .write(address + 0x1000, &entropy)
        .unwrap();
    guest
        .receiver
        .memory
        .write(address + 0x2000, &vec![0; bitstream.len()])
        .unwrap();
    // A pending output flush supplies the already-acquired live bitstream.
    // The decoder consumes that same retained backing after acquisition.
    let bitstream_backing = guest
        .receiver
        .memory
        .device_view()
        .resolve_physical(address + 0x2000, bitstream.len() as u64)
        .unwrap();
    let flushed_bitstream = bitstream.clone();
    let output = guest
        .receiver
        .memory
        .begin_tracking(address + 0x8000, 1024, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    output
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            let mut offset = 0;
            for segment in &bitstream_backing {
                let count = segment.size() as usize;
                segment
                    .backing()
                    .write(segment.offset(), &flushed_bitstream[offset..offset + count])
                    .unwrap();
                offset += count;
            }
        })))
        .unwrap();
    let extra = guest
        .media
        .open(
            "/dev/nvhost-nvdec",
            guest.receiver.memory.clone(),
            guest.receiver.process.id,
        )
        .unwrap();
    let typed = guest
        .receiver
        .memory
        .begin_tracking(address, 256, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let span = guest
        .receiver
        .memory
        .begin_tracking(
            address + 0x2000,
            bitstream.len() as u64,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    let typed_seen = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let span_seen = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let observed = span_seen.clone();
    span.register_action(Some(std::sync::Arc::new(move |_, _| {
        observed.store(true, std::sync::atomic::Ordering::Release);
    })))
    .unwrap();
    let media = guest.media.clone();
    let memory = guest.receiver.memory.clone();
    let owner = guest.receiver.process.id;
    let observed = typed_seen.clone();
    typed
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            media.close(extra).unwrap();
            let context = media
                .open("/dev/nvhost-nvdec", memory.clone(), owner)
                .unwrap();
            media.close(context).unwrap();
            observed.store(true, std::sync::atomic::Ordering::Release);
        })))
        .unwrap();
    let base = dma / 256;
    let mut words = vec![0xf0 << 6];
    for (register, offset) in [
        (0x200, 9),
        (0x404, base),
        (0x408, base + 0x20),
        (0x5c0, base + 0x10),
        (0x5c4, base + 0x100),
        (0x5d4, base + 0x80),
    ] {
        method(&mut words, register, offset);
    }
    // All reference slots alias the output, a normal key-frame caller pattern.
    for index in 0..4 {
        method(&mut words, 0x430 + index * 4, base + 0x40);
        method(&mut words, 0x474 + index * 4, base + 0x60);
    }
    method(&mut words, 0x300, 0);
    words.push(0x40000100 | point);
    guest.submit(fd, &words, point, 1, 4);
    guest.settle(point);
    assert!(typed_seen.load(std::sync::atomic::Ordering::Acquire));
    assert!(
        !span_seen.load(std::sync::atomic::Ordering::Acquire),
        "NVDEC raw bitstream spans do not notify read tracking"
    );
    guest
        .receiver
        .memory
        .device_view()
        .read_tracked(address + 0x2000, &mut [0; 1])
        .unwrap();
    assert!(span_seen.load(std::sync::atomic::Ordering::Acquire));
    let mut vectors = vec![0; 64 * 16];
    guest
        .receiver
        .memory
        .read(address + 0x8000, &mut vectors)
        .unwrap();
    assert_eq!(hash(&vectors), case["results"][0]["mvs"].as_str().unwrap());
    let mut counts = vec![0; 13264];
    guest
        .receiver
        .memory
        .read(address + 0x10000, &mut counts)
        .unwrap();
    // Guest count order differs from the core fixture's field order. Compare
    // its directly stored groups with the existing decoded reference values.
    let mut offset = 42 * 4;
    for (reference, words) in [
        (0, 40),
        (1, 100),
        (2, 64),
        (5, 12),
        (7, 8),
        (8, 10),
        (9, 20),
        (10, 10),
        (11, 8),
        (12, 6),
        (13, 4),
        (14, 6),
        (15, 4),
        (16, 4),
        (17, 22),
        (18, 4),
        (19, 40),
        (20, 16),
        (21, 8),
        (22, 4),
        (23, 4),
        (3, 2304),
        (4, 576),
    ] {
        let size = words * 4;
        assert_eq!(
            hash(&counts[offset..offset + size]),
            case["results"][0]["counts"][reference].as_str().unwrap()
        );
        offset += size;
    }
    assert_eq!(offset, counts.len());
    let mut pixels = vec![0; 4096];
    guest
        .receiver
        .memory
        .read(address + 0x4000, &mut pixels)
        .unwrap();
    assert!(pixels.iter().any(|&b| b != 0));
    assert_eq!(guest.driver.runtime().syncpoints().value(point).unwrap(), 1);
    guest.close(fd);
    assert_eq!(guest.media.context_count(), 0);
}

#[test]
#[ignore = "needs existing jinnxd-codec host test samples and native FFmpeg libraries"]
fn h264_and_vp8_guest_decode_sample_frames() {
    let samples =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/codec-samples");
    let h264 = std::fs::read(samples.join("intra.h264"))
        .expect("run existing codec host_tests::h264_frames_match_the_cli first");
    let h264_pixels = std::fs::read(samples.join("intra.yuv")).unwrap();
    let vp8 = std::fs::read(samples.join("vp8.ivf"))
        .expect("run existing codec host_tests::vp8_frames_match_the_cli first");
    let vp8_pixels = std::fs::read(samples.join("vp8.yuv")).unwrap();
    let starts: Vec<_> = (0..h264.len().saturating_sub(3))
        .filter(|&i| h264[i..i + 3] == [0, 0, 1])
        .map(|i| if i > 0 && h264[i - 1] == 0 { i - 1 } else { i })
        .collect();
    let mut slice = Vec::new();
    let mut has_slice = false;
    for (index, &start) in starts.iter().enumerate() {
        let nal = &h264[start..starts.get(index + 1).copied().unwrap_or(h264.len())];
        let header = nal.iter().position(|&b| b == 1).unwrap() + 1;
        let kind = nal[header] & 31;
        if matches!(kind, 1 | 5) && nal[header + 1] & 128 != 0 {
            if has_slice {
                break;
            }
            has_slice = true;
        }
        if !matches!(kind, 7 | 8) {
            slice.extend_from_slice(nal);
        }
    }
    let mut h264_setup = [0; 768];
    for (offset, value) in [
        (72, slice.len() as u32),
        (96, 1),
        (100, 6),
        (104, 4),
        (128, 1),
        (156, 1),
        (168, 2),
    ] {
        h264_setup[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    h264_setup[176..184].copy_from_slice(&((11u64 << 8) | (1 << 12) | (2 << 14)).to_le_bytes());
    h264_setup[448..672].fill(16);
    let header = u16::from_le_bytes(vp8[6..8].try_into().unwrap()) as usize;
    let length = u32::from_le_bytes(vp8[header..header + 4].try_into().unwrap()) as usize;
    let frame = &vp8[header + 12..header + 12 + length];
    assert_eq!(frame[0] & 1, 0);
    let tag = u32::from_le_bytes([frame[0], frame[1], frame[2], 0]);
    let vp8_slice = &frame[10..];
    let mut vp8_setup = [0; 188];
    vp8_setup[56..58].copy_from_slice(&90u16.to_le_bytes());
    vp8_setup[58..60].copy_from_slice(&62u16.to_le_bytes());
    vp8_setup[60] = 1;
    vp8_setup[61] = (frame[0] >> 1) & 7;
    vp8_setup[64..68].copy_from_slice(&(tag >> 5).to_le_bytes());
    vp8_setup[72..76].copy_from_slice(&(vp8_slice.len() as u32).to_le_bytes());
    let mut guest = Guest::new();
    let address = guest.receiver.heap + 0x40000;
    let map = guest.allocate(address, 0x20000);
    for (codec, width, height, picture, data, expected, luma_delta, chroma_delta) in [
        (
            3,
            96,
            64,
            &h264_setup[..],
            &slice[..],
            &h264_pixels[..],
            1,
            2,
        ),
        (5, 90, 62, &vp8_setup[..], vp8_slice, &vp8_pixels[..], 0, 0),
    ] {
        let fd = guest.open("/dev/nvhost-nvdec");
        let point = guest.point(fd, codec);
        let dma = guest.map(fd, map);
        let base = dma / 256;
        guest.receiver.memory.write(address, picture).unwrap();
        guest.receiver.memory.write(address + 0x1000, data).unwrap();
        // Conversion acquires a tracked live luma region first. A flush
        // can update skipped block-linear padding; final output must retain it.
        let luma_address = address + 0x4000 + u64::from(luma_delta) * 256;
        let padding = luma_address + 0x1fff;
        let retained = guest
            .receiver
            .memory
            .device_view()
            .resolve_physical(padding, 1)
            .unwrap();
        let output_tracking = guest
            .receiver
            .memory
            .begin_tracking(luma_address, 0x2000, 0, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        output_tracking
            .register_action(Some(std::sync::Arc::new(move |_, _| {
                retained[0]
                    .backing()
                    .write(retained[0].offset(), &[0xa7])
                    .unwrap();
            })))
            .unwrap();
        let mut words = vec![0xf0 << 6];
        for (register, value) in [
            (0x200, codec),
            (0x404, base),
            (0x408, base + 0x10),
            (0x430, base + 0x40),
            (0x474, base + 0x60),
            (0x43c, base + 0x40),
            (0x480, base + 0x60),
        ] {
            method(&mut words, register, value);
        }
        method(&mut words, 0x300, 0);
        words.push(0x40000100 | point);
        guest.submit(fd, &words, point, 1, 4);
        guest.settle(point);
        let mut preserved = [0];
        guest.receiver.memory.read(padding, &mut preserved).unwrap();
        assert_eq!(preserved, [0xa7], "codec{codec} acquired output padding");
        let surface = read_back(
            &guest.receiver.memory,
            address,
            dma as u64,
            (base + 0x40 + luma_delta, base + 0x60 + chroma_delta),
            (width, height),
        );
        let mut pixels = Vec::new();
        for (plane, w, h, stride) in [
            (surface.y_plane(), width, height, surface.stride),
            (surface.u_plane(), width / 2, height / 2, surface.uv_stride),
            (surface.v_plane(), width / 2, height / 2, surface.uv_stride),
        ] {
            for row in 0..h as usize {
                pixels.extend_from_slice(&plane[row * stride as usize..][..w as usize]);
            }
        }
        assert_eq!(
            pixels,
            &expected[..pixels.len()],
            "codec{codec} guest frame writeback"
        );
        assert_eq!(guest.driver.runtime().syncpoints().value(point).unwrap(), 1);
        guest.close(fd);
    }
    assert_eq!(guest.media.context_count(), 0);
}

#[test]
fn vp9_guest_inter_prediction_reads_the_live_output() {
    let case: Value = include_str!("../../../tests/fixtures/vp9-output-alias.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .find(|record| record["id"] == "output-alias-inter-20-96x64-cleared")
        .unwrap();
    let frame = &case["frames"][0];
    let expected = &case["results"][0];
    let (entropy, bitstream) = vp9_frame_input(frame);
    let mut picture = [0u8; 256];
    picture[0x30..0x34].copy_from_slice(&(bitstream.len() as u32).to_le_bytes());
    for index in 0..4 {
        let offset = 0x48 + index * 8;
        picture[offset..offset + 2].copy_from_slice(&96u16.to_le_bytes());
        picture[offset + 2..offset + 4].copy_from_slice(&64u16.to_le_bytes());
    }
    picture[0x68..0x6c].copy_from_slice(&16u32.to_le_bytes()); // LastShowFrame
    for (index, value) in frame["sign_bias"].as_array().unwrap().iter().enumerate() {
        picture[0x6c + index] = value.as_i64().unwrap() as u8;
    }
    for (offset, name) in [
        (0x70, "lf_level"),
        (0x71, "sharpness"),
        (0x72, "q"),
        (0x73, "y_dc"),
        (0x74, "uv_ac"),
        (0x75, "uv_dc"),
        (0x77, "tx_mode"),
        (0x79, "interp"),
        (0x7a, "ref_mode"),
        (0x7b, "comp_fixed"),
    ] {
        picture[offset] = frame[name].as_i64().unwrap() as u8;
    }
    for (index, value) in frame["comp_var"].as_array().unwrap().iter().enumerate() {
        picture[0x7c + index] = value.as_i64().unwrap() as u8;
    }
    picture[0x80] = 1; // SegmentEnabled
    for index in 0..8 {
        picture[0x84 + index * 4..0x88 + index * 4].copy_from_slice(&4u32.to_le_bytes());
        picture[0xa8 + index * 8..0xaa + index * 8].copy_from_slice(&1i16.to_le_bytes());
    }
    picture[0xe4] = 1; // ModeRefDeltaEnabled
    for (index, value) in frame["ref_deltas"].as_array().unwrap().iter().enumerate() {
        picture[0xe5 + index] = value.as_i64().unwrap() as u8;
    }
    for (index, value) in frame["mode_deltas"].as_array().unwrap().iter().enumerate() {
        picture[0xe9 + index] = value.as_i64().unwrap() as u8;
    }
    let mut guest = Guest::new();
    let fd = guest.open("/dev/nvhost-nvdec");
    let point = guest.point(fd, 2);
    let address = guest.receiver.heap + 0x40000;
    let map = guest.allocate(address, 0x40000);
    let dma = guest.map(fd, map);
    guest.receiver.memory.write(address, &picture).unwrap();
    guest
        .receiver
        .memory
        .write(address + 0x1000, &entropy)
        .unwrap();
    guest
        .receiver
        .memory
        .write(address + 0x18000, &bitstream)
        .unwrap();
    let mut vectors = vec![0; 96 * 16];
    for vector in vectors.chunks_exact_mut(16) {
        vector[2..4].copy_from_slice(&(-64i16).to_le_bytes());
        vector[6..8].copy_from_slice(&(-64i16).to_le_bytes());
        vector[8..12].copy_from_slice(&1i32.to_le_bytes());
        vector[12..16].copy_from_slice(&1i32.to_le_bytes());
    }
    guest
        .receiver
        .memory
        .write(address + 0x9000, &vectors)
        .unwrap();
    let base = dma / 256;
    let mut words = vec![0xf0 << 6];
    for (register, value) in [
        (0x200, 9),
        (0x404, base),
        (0x408, base + 0x180),
        (0x5c0, base + 0x10),
        (0x5c4, base + 0x100),
        (0x5d4, base + 0x80),
        (0x5d8, base + 0x90),
    ] {
        method(&mut words, register, value);
    }
    for index in 0..4 {
        method(&mut words, 0x430 + index * 4, base + 0x40);
        method(&mut words, 0x474 + index * 4, base + 0x60);
    }
    method(&mut words, 0x300, 0);
    words.push(0x40000100 | point);
    guest.submit(fd, &words, point, 1, 4);
    guest.settle(point);
    guest
        .receiver
        .memory
        .read(address + 0x8000, &mut vectors)
        .unwrap();
    assert_eq!(hash(&vectors), expected["mvs"].as_str().unwrap());
    let surface = read_back(
        &guest.receiver.memory,
        address,
        dma as u64,
        (base + 0x40, base + 0x60),
        (96, 64),
    );
    for (plane, width, height, stride, name) in [
        (surface.y_plane(), 96, 64, surface.stride, "visible_y"),
        (surface.u_plane(), 48, 32, surface.uv_stride, "visible_u"),
        (surface.v_plane(), 48, 32, surface.uv_stride, "visible_v"),
    ] {
        let pixels: Vec<u8> = (0..height)
            .flat_map(|y| plane[y * stride as usize..][..width].iter().copied())
            .collect();
        assert_eq!(
            hash(&pixels),
            expected[name].as_str().unwrap(),
            "guest plane {name}"
        );
    }
    assert_eq!(guest.driver.runtime().syncpoints().value(point).unwrap(), 1);
    guest.close(fd);
    assert_eq!(guest.media.context_count(), 0);
}
