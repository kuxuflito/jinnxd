#[path = "../../../jinnxd-shader/tests/common/ampere_code.rs"]
mod code;
#[path = "../common/mod.rs"]
mod common;
#[path = "../common/gal.rs"]
mod gal;
#[expect(
    dead_code,
    reason = "the router tests encode only part of the Turing macro operations"
)]
#[path = "../common/turing.rs"]
mod turing;
use crate::{
    ChannelError, GpuArchitecture, GpuRuntime, MappingKind, NativeEngineExecutor,
    NativeEngineSettings, router,
};
use jinnxd_memory::GuestMemory;
use jinnxd_vulkan::{Device, Instance};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_qmd_writes_memory_and_rejects_shader_failure() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let gate = jinnxd_vulkan::fault::SubmissionGate::new(device.clone(), Arc::default()).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(5);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    let gpu = (1u64 << 36) + 0x1000;
    runtime
        .map_address_space(
            &context.address_space,
            gpu,
            cpu,
            5 * 4096,
            MappingKind::PITCH,
        )
        .unwrap();
    let qmd = store_qmd(gpu);
    memory.write(cpu, bytemuck::cast_slice(&qmd)).unwrap();
    memory
        .write(cpu + 0x1000, bytemuck::cast_slice(&code::STORE))
        .unwrap();
    let mut constants = [0u8; 16];
    constants[..8].copy_from_slice(&(gpu + 0x3000).to_le_bytes());
    constants[8..12].copy_from_slice(&16u32.to_le_bytes());
    memory.write(cpu + 0x2000, &constants).unwrap();
    memory.write(cpu + 0x3000, &[0x5a; 32]).unwrap();
    memory.write(cpu + 0x4000, &[0x5a; 32]).unwrap();
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            NativeEngineSettings {
                architecture: GpuArchitecture::Ampere,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let release_ready = runtime.syncpoints().allocate(false).unwrap();
    let write = |method: u32| (1 << 29) | (1 << 16) | (7 << 13) | (method / 4);
    let copy = |method: u32| (1 << 29) | (1 << 16) | (6 << 13) | (method / 4);
    runtime
        .enqueue_host_commands(
            id,
            &[
                write(0),
                0xc7c0,
                write(0x2b4),
                (gpu >> 8) as u32,
                write(0x2bc),
                2,
                copy(0),
                0xc7b5,
                copy(0x400),
                ((gpu + 0x3000) >> 32) as u32,
                copy(0x404),
                (gpu + 0x3000) as u32,
                copy(0x408),
                ((gpu + 0x3010) >> 32) as u32,
                copy(0x40c),
                (gpu + 0x3010) as u32,
                copy(0x418),
                4,
                copy(0x300),
                1 | (1 << 7) | (1 << 8),
            ],
        )
        .unwrap();
    executor.settle(id, Instant::now() + Duration::from_secs(30));
    memory.write(cpu + 0x3000, &[0x5a; 4]).unwrap();
    gate.arm();
    runtime
        .enqueue_host_commands(
            id,
            &[
                write(0),
                0xc7c0,
                write(0x2b4),
                (gpu >> 8) as u32,
                write(0x2c0),
                3,
                write(0x74),
                (release_ready << 8) | 1,
                write(0x5c),
                (gpu + 0x4000) as u32,
                write(0x60),
                ((gpu + 0x4000) >> 32) as u32,
                write(0x64),
                0xaabbccdd,
                write(0x68),
                0x11223344,
                write(0x6c),
                1 | (1 << 20),
                write(0x5c),
                (gpu + 0x4010) as u32,
                write(0x6c),
                1 | (1 << 24),
            ],
        )
        .unwrap();
    let (reached, read, pending_release) = std::thread::scope(|scope| {
        let observer = scope.spawn(|| {
            let deadline = Instant::now() + Duration::from_secs(30);
            while runtime.syncpoints().value(release_ready).unwrap() == 0
                && Instant::now() < deadline
            {
                std::thread::yield_now();
            }
            let reached = runtime.syncpoints().value(release_ready).unwrap() == 1;
            if reached {
                std::thread::sleep(Duration::from_secs(2));
            }
            let mut bytes = [0; 32];
            let read = owner.device_view().read_untracked(cpu + 0x4000, &mut bytes);
            gate.release();
            (reached, read, bytes)
        });
        executor.settle(id, Instant::now() + Duration::from_secs(30));
        observer.join().unwrap()
    });
    assert!(reached, "the dispatch did not reach the release");
    read.unwrap();
    assert_eq!(
        pending_release, [0x5a; 32],
        "WFI published before native completion"
    );
    let result = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut bytes = [0; 32];
            owner.cpu_view().read(cpu + 0x3000, &mut bytes).unwrap();
            bytes
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        while !reader.is_finished() {
            executor.dispatch_calls().unwrap();
            assert!(Instant::now() < deadline, "Ampere readback stayed pending");
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    assert_eq!(&result[..4], &0x12345678u32.to_le_bytes());
    assert_eq!(&result[4..16], &[0x5a; 12]);
    assert_eq!(&result[16..20], &0x12345678u32.to_le_bytes());
    assert_eq!(&result[20..], &[0x5a; 12]);
    let mut releases = [0; 32];
    owner.cpu_view().read(cpu + 0x4000, &mut releases).unwrap();
    assert_eq!(&releases[..4], &0xaabbccddu32.to_le_bytes());
    assert_eq!(&releases[4..16], &[0x5a; 12]);
    assert_eq!(&releases[16..24], &0x11223344aabbccddu64.to_le_bytes());
    assert_eq!(&releases[24..], &[0x5a; 8]);

    // A changed unsupported instruction must stop before a later FIFO release.
    memory.write(cpu + 0x1000, &[0; 16]).unwrap();
    let point = runtime.syncpoints().allocate(false).unwrap();
    runtime
        .enqueue_host_commands(id, &[write(0x2c0), 3, write(0x74), (point << 8) | 1])
        .unwrap();
    let error = executor.dispatch_to_failure(Instant::now() + Duration::from_secs(30));
    let ChannelError::Backend(error) = error else {
        panic!("{error:?}");
    };
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error.as_ref());
    let mut shader_failure = false;
    while let Some(error) = source {
        if let Some(error) = error.downcast_ref::<Arc<jinnxd_vulkan::Error>>() {
            shader_failure = matches!(error.as_ref(), jinnxd_vulkan::Error::GuestShader(_));
        }
        source = error.source();
    }
    assert!(
        shader_failure,
        "the channel must retain the typed shader error"
    );
    assert_eq!(runtime.syncpoints().value(point).unwrap(), 0);
    executor.retire().unwrap();
    native.finish().unwrap();
    drop((context, runtime, owner, memory, gate, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A Switch 2 channel's compute dispatch that writes a command list, as a
/// program builds a list on the GPU for a later entry. Guest memory holds an
/// older list there, which writes `STALE` instead of `WRITTEN` to `TARGET`.
/// The channel reads its entries at dispatch. A second QMD writes the list
/// to `SOURCE` instead, for a copy to the list.
struct GpuWrittenList {
    instance: Arc<Instance>,
    validation: jinnxd_vulkan::ValidationLog,
    channel: ComputeChannel,
}
impl GpuWrittenList {
    /// Byte offsets from the mapping: the QMD that releases `SEMAPHORE` when
    /// its dispatch completes, and the same dispatch without the release.
    const RELEASING_QMD: u64 = 0;
    const QMD: u64 = 0x100;
    const SOURCE_QMD: u64 = 0x200;
    const LIST: u64 = 0x3000;
    const TARGET: u64 = 0x4000;
    /// Host semaphore entries: an acquire of the QMD's release; a release of
    /// the handshake semaphore, then that acquire; an acquire of the
    /// handshake.
    const ACQUIRE: u64 = 0x5000;
    const RELEASE_AND_ACQUIRE: u64 = 0x5100;
    const ACQUIRE_HANDSHAKE: u64 = 0x5200;
    const SEMAPHORE: u64 = 0x6000;
    const HANDSHAKE: u64 = 0x6010;
    const SOURCE: u64 = 0x7000;
    /// A region past the buffer size that makes a buffer device local: a
    /// dispatch writes the list at its start, and a releasing one writes it
    /// at `WIDE_LIST`, both binding the rest of the region.
    const WIDE: u64 = 0x10000;
    const WIDE_LIST: u64 = Self::WIDE + 0x100;
    const WIDE_SIZE: u64 = 0x50000;
    const WIDE_QMD: u64 = 0x300;
    const WIDE_RELEASING_QMD: u64 = 0x400;
    const PAGES: u64 = (Self::WIDE + Self::WIDE_SIZE) / 0x1000;
    const WRITTEN: u32 = 0xdead_beef;
    const STALE: u32 = 0x1111_1111;
    /// The subchannel of the copy class.
    const COPY: u32 = 4;
    fn new() -> Self {
        let instance = Instance::new(&[], true).unwrap();
        let validation = instance.validation_log();
        let channel = ComputeChannel::fetching(
            &instance,
            (1u64 << 36) + 0x1000,
            Self::PAGES,
            crate::EntryFetch::Dispatch,
        );
        let fixture = Self {
            instance,
            validation,
            channel,
        };
        let gpu = fixture.channel.gpu;
        // MOV R0,c[0][0]; MOV R1,c[0][4]; then MOV R2,word; STG.E
        // [R0.64+4*i],R2 for each word of the list; EXIT.
        let mut code = vec![
            0x0000_0000_0000_7a02,
            0x000f_c800_0000_0f00,
            0x0000_0100_0001_7a02,
            0x000f_c800_0000_0f00,
        ];
        for (index, &word) in fixture.list(Self::WRITTEN).iter().enumerate() {
            code.extend([
                (u64::from(word) << 32) | 0x0002_7802,
                0x000f_c800_0000_0f00,
                ((index as u64 * 4) << 40) | 0x0000_0002_0000_7986,
                0x000f_c800_0c10_093f,
            ]);
        }
        code.extend([0x0000_0000_0000_794d, 0x000f_c800_0380_0000]);
        let qmd = store_qmd(gpu);
        let mut releasing = qmd;
        releasing[24] = (gpu + Self::SEMAPHORE) as u32;
        releasing[25] = RELEASE_ONE_WORD | ((gpu + Self::SEMAPHORE) >> 32) as u32;
        releasing[26] = 1;
        let bound_to = |constants: u64| {
            let mut bound = qmd;
            bound[32] = (gpu + constants) as u32;
            bound[33] = ((gpu + constants) >> 32) as u32 | (1 << 19);
            bound
        };
        let sourcing = bound_to(0x2100);
        let wide = bound_to(0x2200);
        let mut wide_releasing = bound_to(0x2300);
        wide_releasing[24..27].copy_from_slice(&releasing[24..27]);
        let constants = |list: u64, size: u64| {
            let mut constants = [0u8; 16];
            constants[..8].copy_from_slice(&(gpu + list).to_le_bytes());
            constants[8..12].copy_from_slice(&(size as u32).to_le_bytes());
            constants
        };
        let acquire = fixture.semaphore_method(Self::SEMAPHORE, SEM_ACQUIRE);
        let (memory, cpu) = (&fixture.channel.memory, fixture.channel.cpu);
        let write = |offset: u64, bytes: &[u8]| memory.write(cpu + offset, bytes).unwrap();
        write(Self::RELEASING_QMD, bytemuck::cast_slice(&releasing));
        write(Self::QMD, bytemuck::cast_slice(&qmd));
        write(0x1000, bytemuck::cast_slice(&code));
        write(Self::SOURCE_QMD, bytemuck::cast_slice(&sourcing));
        write(Self::WIDE_QMD, bytemuck::cast_slice(&wide));
        write(
            Self::WIDE_RELEASING_QMD,
            bytemuck::cast_slice(&wide_releasing),
        );
        write(0x2000, &constants(Self::LIST, 64));
        write(0x2100, &constants(Self::SOURCE, 64));
        write(0x2200, &constants(Self::WIDE, Self::WIDE_SIZE));
        let rest = Self::WIDE_SIZE - (Self::WIDE_LIST - Self::WIDE);
        write(0x2300, &constants(Self::WIDE_LIST, rest));
        write(Self::LIST, bytemuck::cast_slice(&fixture.list(Self::STALE)));
        write(
            Self::WIDE_LIST,
            bytemuck::cast_slice(&fixture.list(Self::STALE)),
        );
        write(Self::TARGET, &[0x5a; 4]);
        write(Self::ACQUIRE, bytemuck::cast_slice(&acquire));
        let release = fixture.semaphore_method(Self::HANDSHAKE, SEM_RELEASE);
        write(
            Self::RELEASE_AND_ACQUIRE,
            bytemuck::cast_slice(&[release, acquire]),
        );
        let handshake = fixture.semaphore_method(Self::HANDSHAKE, SEM_ACQUIRE);
        write(Self::ACQUIRE_HANDSHAKE, bytemuck::cast_slice(&handshake));
        write(Self::SEMAPHORE, &[0; 32]);
        write(
            Self::SOURCE,
            bytemuck::cast_slice(&fixture.list(Self::STALE)),
        );
        fixture
    }
    /// The fixture's first channel.
    fn id(&self) -> crate::ChannelId {
        self.channel.id
    }
    /// Opens another channel with the fixture's pages mapped.
    fn open_channel(&self) -> crate::ChannelId {
        self.channel.open_channel(crate::EntryFetch::Dispatch)
    }
    /// An inline-to-memory write of `value` to the target on the compute
    /// subchannel.
    fn list(&self, value: u32) -> [u32; 9] {
        let target = self.channel.gpu + Self::TARGET;
        [
            (1 << 29) | (4 << 16) | (0x180 / 4),
            4,
            1,
            (target >> 32) as u32,
            target as u32,
            (1 << 29) | (1 << 16) | (0x1b0 / 4),
            1,
            (3 << 29) | (1 << 16) | (0x1b4 / 4),
            value,
        ]
    }
    /// The Host semaphore `operation` (`SEM_EXECUTE`) on the semaphore at
    /// `offset`, with payload 1.
    fn semaphore_method(&self, offset: u64, operation: u32) -> [u32; 8] {
        let semaphore = self.channel.gpu + offset;
        [
            compute_write(0x5c),
            semaphore as u32,
            compute_write(0x60),
            (semaphore >> 32) as u32,
            compute_write(0x64),
            1,
            compute_write(0x6c),
            operation,
        ]
    }
    /// The launch of the QMD at `offset` on the compute class.
    fn launch(&self, offset: u64) -> [u32; 4] {
        [
            compute_write(0x2b4),
            ((self.channel.gpu + offset) >> 8) as u32,
            compute_write(0x2bc),
            2,
        ]
    }
    /// A compute class release of 1 to the semaphore, one word.
    fn compute_release(&self) -> Vec<u32> {
        let semaphore = self.channel.gpu + Self::SEMAPHORE;
        let mut words = Vec::new();
        for (offset, value) in [
            (0x1b00, (semaphore >> 32) as u32),
            (0x1b04, semaphore as u32),
            (0x1b08, 1),
            (0x1b0c, 1 << 28),
        ] {
            words.extend([compute_write(offset), value]);
        }
        words
    }
    /// A dispatch that writes the list to `SOURCE`, then a copy class copy
    /// from there to the list that releases 1 to the semaphore, one word,
    /// once it completes.
    fn copy_and_release(&self) -> Vec<u32> {
        const ONE_WORD_RELEASE: u32 = 1 << 3;
        let (source, list, semaphore) = (
            self.channel.gpu + Self::SOURCE,
            self.channel.gpu + Self::LIST,
            self.channel.gpu + Self::SEMAPHORE,
        );
        let mut words = self.launch(Self::SOURCE_QMD).to_vec();
        for (offset, value) in [
            (0, 0xc7b5),
            (0x400, (source >> 32) as u32),
            (0x404, source as u32),
            (0x408, (list >> 32) as u32),
            (0x40c, list as u32),
            (0x418, 36),
            (0x240, (semaphore >> 32) as u32),
            (0x244, semaphore as u32),
            (0x248, 1),
            (
                0x300,
                PIPELINED | FLUSH | SOURCE_PITCH | DESTINATION_PITCH | ONE_WORD_RELEASE,
            ),
        ] {
            subchannel_write(&mut words, Self::COPY, offset, value);
        }
        words
    }
    /// The GPFIFO entry of `words` words at `offset`, without the sync flag.
    fn entry(&self, offset: u64, words: u64) -> u64 {
        (self.channel.gpu + offset) | (words << 42)
    }
    /// Runs `commands` on channel `id`, then the front until the back has
    /// written the semaphore's release.
    fn release_on(&mut self, id: crate::ChannelId, commands: &[u32]) {
        self.released_on(id, commands, Self::SEMAPHORE);
    }
    /// Runs `commands` on channel `id`, then the front until the back has
    /// written a release to the semaphore at `semaphore`, which is read
    /// without waiting for any GPU work.
    fn released_on(&mut self, id: crate::ChannelId, commands: &[u32], semaphore: u64) {
        self.channel
            .runtime
            .enqueue_host_commands(id, commands)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut value = [0; 4];
        loop {
            self.channel
                .memory
                .retained_owner()
                .device_view()
                .read_untracked(self.channel.cpu + semaphore, &mut value)
                .unwrap();
            if value != [0; 4] {
                return;
            }
            self.channel.executor.dispatch_calls().unwrap();
            assert!(Instant::now() < deadline, "the semaphore was not released");
            std::thread::yield_now();
        }
    }
    /// Submits the acquire of the semaphore and then the list on channel
    /// `id`, and returns the value the list wrote to the target once the
    /// channel settled.
    fn acquire_and_fetch(&mut self, id: crate::ChannelId) -> u32 {
        let entries = [self.entry(Self::ACQUIRE, 8), self.entry(Self::LIST, 9)];
        self.channel.runtime.submit_gpfifo(id, &entries).unwrap();
        self.settled_target(id)
    }
    /// The value the list wrote to the target once channel `id` settled.
    fn settled_target(&mut self, id: crate::ChannelId) -> u32 {
        self.channel
            .executor
            .settle(id, Instant::now() + Duration::from_secs(30));
        let mut bytes = [0; 4];
        self.channel.read(Self::TARGET, &mut bytes);
        u32::from_le_bytes(bytes)
    }
    fn finish(self) {
        let Self {
            instance,
            validation,
            channel,
        } = self;
        channel.finish();
        drop(instance);
        assert!(
            validation.messages().is_empty(),
            "{:?}",
            validation.messages()
        );
    }
}

/// A command list a compute dispatch writes, behind a wait for idle, runs
/// as the dispatch wrote it: a Switch 2 channel fetches it at dispatch and
/// the fetch sees the host GPU's writes.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_command_lists_the_gpu_writes_run_as_written() {
    let mut fixture = GpuWrittenList::new();
    let id = fixture.id();
    let mut launch = fixture.launch(GpuWrittenList::QMD).to_vec();
    launch.extend([compute_write(0x110), 0]);
    let list = fixture.entry(GpuWrittenList::LIST, 9);
    fixture
        .channel
        .runtime
        .submit_gpfifo_with_host(id, &launch, &[list], &[], 0)
        .unwrap();
    assert_eq!(fixture.settled_target(id), GpuWrittenList::WRITTEN);
    fixture.finish();
}

/// A buffer parked on a fetch sync keeps its place in submission order: a
/// release another channel submitted after it does not overtake it. The
/// first channel's acquire of the handshake, fetched after a dispatch and a
/// wait for idle, meets the value 1 and its list then runs; a later release
/// of 2 by the second channel, run first, would leave the acquire unmet.
/// The test relies on the front reaching the acquire's fetch before the back
/// has applied the dispatch and the wait for idle: the front takes the next
/// buffer at once, while the back records and submits the dispatch first.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn later_release_waits_behind_a_fetch_sync() {
    let mut fixture = GpuWrittenList::new();
    let id = fixture.id();
    let other = fixture.open_channel();
    fixture
        .channel
        .memory
        .write(
            fixture.channel.cpu + GpuWrittenList::HANDSHAKE,
            &1u32.to_le_bytes(),
        )
        .unwrap();
    let mut launch = fixture.launch(GpuWrittenList::QMD).to_vec();
    launch.extend([compute_write(0x110), 0]);
    let entries = [
        fixture.entry(GpuWrittenList::ACQUIRE_HANDSHAKE, 8),
        fixture.entry(GpuWrittenList::LIST, 9),
    ];
    let mut release = fixture.semaphore_method(GpuWrittenList::HANDSHAKE, SEM_RELEASE);
    release[5] = 2;
    let runtime = &fixture.channel.runtime;
    runtime
        .submit_gpfifo_with_host(id, &launch, &entries, &[], 0)
        .unwrap();
    runtime.enqueue_host_commands(other, &release).unwrap();
    assert_eq!(fixture.settled_target(id), GpuWrittenList::WRITTEN);
    fixture.finish();
}

/// An acquire met at its first read, because the back already wrote the
/// QMD's release, orders the next fetch after the dispatch: the list runs as
/// the shader wrote it, although nothing waited for the host GPU before.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn met_acquire_fetches_the_list_the_gpu_wrote() {
    let mut fixture = GpuWrittenList::new();
    let id = fixture.id();
    let launch = fixture.launch(GpuWrittenList::RELEASING_QMD);
    fixture.release_on(id, &launch);
    assert_eq!(fixture.acquire_and_fetch(id), GpuWrittenList::WRITTEN);
    fixture.finish();
}

/// An acquire is met by a semaphore word a dispatch stored through a device
/// address, into a page a cache buffer holds: the acquire's sync applies the
/// store, so its repeated read flushes the buffer's page. An earlier
/// dispatch writes a list beside the semaphore, which puts the page in a
/// buffer. Without the store the acquire waits until the settle times out
/// and the list, which writes `STALE`, never runs.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn acquire_meets_a_semaphore_stored_through_an_address() {
    /// Each invocation loads a 64-bit pointer from constant bank 0 at an
    /// index it computes, which no storage buffer binds, and stores 1 there.
    const ADDRESS_STORE: [u64; 12] = [
        // S2R R0, SR_TID.X
        0x0000_0000_0000_7919,
        0x000e_2e00_0000_2100,
        // SHF.L.U32 R5, R0, 0x3, RZ
        0x0000_0003_0005_7819,
        0x000f_e200_0000_06ff,
        // LDC.64 R2, c[0x0][R5]
        0x0000_0000_0502_7b82,
        0x000e_2200_0000_0a00,
        // MOV R4, 0x1
        0x0000_0001_0004_7802,
        0x000f_c800_0000_0f00,
        // STG.E [R2.64], R4
        0x0000_0004_0200_7986,
        0x000f_c800_0c10_093f,
        // EXIT
        0x0000_0000_0000_794d,
        0x000f_c800_0380_0000,
    ];
    const BESIDE_QMD: u64 = 0x500;
    const ADDRESS_QMD: u64 = 0x600;
    const ADDRESS_CODE: u64 = 0x1800;
    const BESIDE_CONSTANTS: u64 = 0x2400;
    const ADDRESS_CONSTANTS: u64 = 0x2500;
    let mut fixture = GpuWrittenList::new();
    if matches!(
        fixture
            .channel
            .native
            .renderer
            .device()
            .probe_guest_memory_bindings(),
        Err(jinnxd_vulkan::Error::Udmabuf(_))
    ) {
        fixture.finish();
        return;
    }
    let id = fixture.id();
    let ComputeChannel {
        gpu,
        cpu,
        pages,
        ref runtime,
        ref memory,
        ..
    } = fixture.channel;
    // A Switch 2 address space, as the NV driver binds one, writes the
    // page-table marks the device tables follow.
    let space = runtime.create_address_space(&memory.retained_owner(), GpuArchitecture::Ampere);
    runtime
        .map_address_space(&space, gpu, cpu, pages * 4096, MappingKind::PITCH)
        .unwrap();
    runtime.bind_address_space(id, space).unwrap();
    let with_constants = |constants: u64| {
        let mut qmd = store_qmd(gpu);
        qmd[32] = (gpu + constants) as u32;
        qmd[33] = ((gpu + constants) >> 32) as u32 | (1 << 19);
        qmd
    };
    let beside = with_constants(BESIDE_CONSTANTS);
    let mut address = with_constants(ADDRESS_CONSTANTS);
    address[48] = (gpu + ADDRESS_CODE) as u32;
    address[49] = ((gpu + ADDRESS_CODE) >> 32) as u32;
    let mut beside_constants = [0u8; 16];
    beside_constants[..8].copy_from_slice(&(gpu + GpuWrittenList::SEMAPHORE + 0x100).to_le_bytes());
    beside_constants[8..12].copy_from_slice(&64u32.to_le_bytes());
    let (memory, cpu) = (&fixture.channel.memory, fixture.channel.cpu);
    let write = |offset: u64, bytes: &[u8]| memory.write(cpu + offset, bytes).unwrap();
    write(BESIDE_QMD, bytemuck::cast_slice(&beside));
    write(ADDRESS_QMD, bytemuck::cast_slice(&address));
    write(ADDRESS_CODE, bytemuck::cast_slice(&ADDRESS_STORE));
    write(BESIDE_CONSTANTS, &beside_constants);
    write(
        ADDRESS_CONSTANTS,
        &(gpu + GpuWrittenList::SEMAPHORE).to_le_bytes(),
    );
    let mut commands = fixture.launch(BESIDE_QMD).to_vec();
    commands.extend(fixture.launch(ADDRESS_QMD));
    fixture
        .channel
        .runtime
        .enqueue_host_commands(id, &commands)
        .unwrap();
    assert_eq!(fixture.acquire_and_fetch(id), GpuWrittenList::STALE);
    fixture.finish();
}

/// A QMD's release does not publish its dispatch's writes to the guest CPU:
/// a CPU that sees the release reads the memory as it was, as the console's
/// CPU reads none of the texels drawn before a release until the queue
/// idles. Only GPU consumers, among them the fetch after an acquire, follow
/// the release. The list lies in a device-local buffer, whose writes reach
/// guest memory only through a flush; a dispatch and a wait for idle first
/// move the buffer there.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn a_release_leaves_the_gpu_writes_unpublished_to_the_cpu() {
    let mut fixture = GpuWrittenList::new();
    let id = fixture.id();
    let mut commands = fixture.launch(GpuWrittenList::WIDE_QMD).to_vec();
    commands.extend([compute_write(0x110), 0]);
    commands.extend(fixture.launch(GpuWrittenList::WIDE_RELEASING_QMD));
    fixture.release_on(id, &commands);
    let mut list = [0u32; 9];
    fixture.channel.read(
        GpuWrittenList::WIDE_LIST,
        bytemuck::cast_slice_mut(&mut list),
    );
    assert_eq!(list, fixture.list(GpuWrittenList::STALE));
    fixture.finish();
}

/// Closing a channel publishes the work it applied, as a sync at the end of
/// its stream would: until another channel enters, a met acquire's sync
/// request finds no channel to create the sync through. The guest CPU then
/// reads what the channel's dispatch wrote to a device-local list, which a
/// release alone leaves unpublished.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn closing_a_channel_publishes_its_work() {
    let mut fixture = GpuWrittenList::new();
    let staying = fixture.id();
    let closing = fixture.open_channel();
    let mut commands = fixture.launch(GpuWrittenList::WIDE_QMD).to_vec();
    commands.extend([compute_write(0x110), 0]);
    commands.extend(fixture.launch(GpuWrittenList::WIDE_RELEASING_QMD));
    fixture.release_on(closing, &commands);
    fixture.channel.runtime.close_channel(closing).unwrap();
    // A pass closes the channel at its end; the back applies the close
    // before the staying channel's release of the handshake in the next
    // pass, which creates no host sync.
    fixture.channel.executor.dispatch_calls().unwrap();
    let release = fixture.semaphore_method(GpuWrittenList::HANDSHAKE, SEM_RELEASE);
    fixture.released_on(staying, &release, GpuWrittenList::HANDSHAKE);
    let mut list = [0u32; 9];
    fixture.channel.read(
        GpuWrittenList::WIDE_LIST,
        bytemuck::cast_slice_mut(&mut list),
    );
    assert_eq!(list, fixture.list(GpuWrittenList::WRITTEN));
    fixture.finish();
}

/// A compute class release after a dispatch orders the fetch after a met
/// acquire of it behind the dispatch, as a QMD's own release does.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn met_acquire_of_a_class_release_fetches_the_written_list() {
    let mut fixture = GpuWrittenList::new();
    let id = fixture.id();
    let mut commands = fixture.launch(GpuWrittenList::QMD).to_vec();
    commands.extend(fixture.compute_release());
    fixture.release_on(id, &commands);
    assert_eq!(fixture.acquire_and_fetch(id), GpuWrittenList::WRITTEN);
    fixture.finish();
}

/// A copy's release orders the fetch after a met acquire of it behind the
/// copy: the list runs as the host GPU copied it from where a dispatch
/// wrote it.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn met_acquire_of_a_copy_release_fetches_the_copied_list() {
    let mut fixture = GpuWrittenList::new();
    let id = fixture.id();
    let copy = fixture.copy_and_release();
    fixture.release_on(id, &copy);
    assert_eq!(fixture.acquire_and_fetch(id), GpuWrittenList::WRITTEN);
    fixture.finish();
}

/// A copy and its release on one channel order another channel's fetch
/// after a met acquire of the release: channels do not share a recording,
/// and on RADV the second runs on the compute queue.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn another_channels_copy_release_orders_the_fetch() {
    let mut fixture = GpuWrittenList::new();
    let waiting = fixture.id();
    let copying = fixture.open_channel();
    let copy = fixture.copy_and_release();
    fixture.release_on(copying, &copy);
    assert_eq!(fixture.acquire_and_fetch(waiting), GpuWrittenList::WRITTEN);
    fixture.finish();
}

/// An acquire that parks until another channel's QMD release orders the
/// next fetch after that channel's dispatch: the list runs as the shader
/// wrote it. The releasing channel launches only after the waiting channel
/// released the handshake just before its acquire, which therefore parks
/// whichever channel runs first.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn resumed_acquire_fetches_the_list_the_gpu_wrote() {
    let mut fixture = GpuWrittenList::new();
    let waiting = fixture.id();
    let releasing = fixture.open_channel();
    let entries = [
        fixture.entry(GpuWrittenList::RELEASE_AND_ACQUIRE, 16),
        fixture.entry(GpuWrittenList::LIST, 9),
    ];
    fixture
        .channel
        .runtime
        .submit_gpfifo(waiting, &entries)
        .unwrap();
    let handshake = fixture.entry(GpuWrittenList::ACQUIRE_HANDSHAKE, 8);
    let launch = fixture.launch(GpuWrittenList::RELEASING_QMD);
    fixture
        .channel
        .runtime
        .submit_gpfifo_with_host(releasing, &[], &[handshake], &launch, 0)
        .unwrap();
    assert_eq!(fixture.settled_target(waiting), GpuWrittenList::WRITTEN);
    fixture.finish();
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_packets_cannot_bypass_compute_method_admission() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    for (offset, value, packet) in [
        (
            0x1b0,
            0x20,
            vec![(3 << 29) | (1 << 16) | (7 << 13) | 0x6c, 0x20],
        ),
        (0x10c, 0, vec![(4 << 29) | (7 << 13) | 0x43]),
        (
            0x2c0,
            0x103,
            vec![(4 << 29) | (0x103 << 16) | (7 << 13) | 0xb0],
        ),
    ] {
        let (device, queue) = Device::headless(&instance).unwrap();
        let mut native = gal::Native::new(device, queue);
        let (memory, _) = common::process(1);
        let (runtime, queue) = GpuRuntime::new();
        let id = runtime
            .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
            .unwrap();
        let point = runtime.syncpoints().allocate(false).unwrap();
        let mut executor = router::Gpu::new(
            NativeEngineExecutor::new_with_settings(
                queue,
                native.take_producer(),
                native.compiler.clone(),
                NativeEngineSettings {
                    architecture: GpuArchitecture::Ampere,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let mut words = vec![(1 << 29) | (1 << 16) | (7 << 13), 0xc7c0];
        words.extend(packet);
        words.extend([(1 << 29) | (1 << 16) | (0x74 / 4), (point << 8) | 1]);
        runtime.enqueue_host_commands(id, &words).unwrap();
        let error = executor.dispatch_to_failure(Instant::now() + Duration::from_secs(30));
        let ChannelError::Backend(error) = error else {
            panic!("{error:?}");
        };
        let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error.as_ref());
        let mut rejected = None;
        while let Some(error) = source {
            if let Some(crate::compute::ComputeError::UnsupportedMethod { offset, value }) =
                error.downcast_ref::<crate::compute::ComputeError>()
            {
                rejected = Some((*offset, *value));
            }
            source = error.source();
        }
        assert_eq!(rejected, Some((offset, value)));
        assert_eq!(runtime.syncpoints().value(point).unwrap(), 0);
        executor.retire().unwrap();
        native.finish().unwrap();
    }
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_semaphore_rejection_preserves_memory() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(1);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    let gpu = 0x1000;
    runtime
        .map_address_space(&context.address_space, gpu, cpu, 4096, MappingKind::PITCH)
        .unwrap();
    memory.write(cpu, &[0x5a; 16]).unwrap();
    let point = runtime.syncpoints().allocate(false).unwrap();
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            NativeEngineSettings {
                architecture: GpuArchitecture::Ampere,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let write = |method: u32| (1 << 29) | (1 << 16) | (method / 4);
    // A signed 64-bit addition, which the memory system does not perform.
    let signed_wide_add = 6 | (1 << 24) | (5 << 27);
    runtime
        .enqueue_host_commands(
            id,
            &[
                write(0x5c),
                gpu as u32,
                write(0x64),
                0x12345678,
                write(0x6c),
                signed_wide_add,
                write(0x74),
                (point << 8) | 1,
            ],
        )
        .unwrap();
    let error = executor.dispatch_to_failure(Instant::now() + Duration::from_secs(30));
    assert!(
        matches!(error, ChannelError::UnsupportedSemaphore { address, operation, reason }
        if address == gpu && operation == signed_wide_add
            && reason == crate::UnsupportedSemaphore::Reduction),
        "{error:?}"
    );
    let mut bytes = [0; 16];
    owner.cpu_view().read(cpu, &mut bytes).unwrap();
    assert_eq!(bytes, [0x5a; 16]);
    assert_eq!(runtime.syncpoints().value(point).unwrap(), 0);
    executor.retire().unwrap();
    native.finish().unwrap();
    drop((context, runtime, owner, memory, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_copy_high_address_cannot_alias_mapped_memory() {
    let error = rejected_ampere_copy(1 << 16, MappingKind::PITCH);
    let ChannelError::Backend(error) = error else {
        panic!("{error:?}");
    };
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(error.as_ref());
    let mut out_of_range = false;
    while let Some(error) = cause {
        out_of_range |= matches!(
            error.downcast_ref::<crate::MapError>(),
            Some(crate::MapError::OutOfRange)
        );
        cause = error.source();
    }
    assert!(out_of_range, "{error:?}");
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_copy_rejects_kind_changes_before_destination_writes() {
    let error = rejected_ampere_copy(0, MappingKind::PITCH_NO_SWIZZLE);
    let ChannelError::Backend(error) = error else {
        panic!("{error:?}");
    };
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(error.as_ref());
    let mut unsupported = false;
    while let Some(error) = cause {
        unsupported |= matches!(
            error
                .downcast_ref::<crate::BufferCacheError>()
                .map(crate::BufferCacheError::kind),
            Some(
                crate::buffers::BufferCacheErrorKind::UnsupportedMappingKind(
                    MappingKind::PITCH_NO_SWIZZLE
                )
            )
        );
        cause = error.source();
    }
    assert!(unsupported, "{error:?}");
}

fn rejected_ampere_copy(source_upper: u32, tail_kind: MappingKind) -> ChannelError {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(3);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            4096,
            cpu,
            3 * 4096,
            MappingKind::PITCH,
        )
        .unwrap();
    runtime
        .map_address_space(&context.address_space, 8192, cpu + 4096, 4096, tail_kind)
        .unwrap();
    memory.write(cpu + 4092, &[0x17; 8]).unwrap();
    memory.write(cpu + 8192, &[0x5a; 16]).unwrap();
    let point = runtime.syncpoints().allocate(false).unwrap();
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            NativeEngineSettings {
                architecture: GpuArchitecture::Ampere,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let mut words = Vec::new();
    for (method, value) in [
        (0, 0xc7b5),
        (0x400, source_upper),
        (0x404, 8188),
        (0x408, 0),
        (0x40c, 12288),
        (0x418, 8),
        (0x300, 1 | (1 << 7) | (1 << 8)),
        (0x74, (point << 8) | 1),
    ] {
        words.extend([(1 << 29) | (1 << 16) | (7 << 13) | (method / 4), value]);
    }
    runtime.enqueue_host_commands(id, &words).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match executor.dispatch_calls() {
            Err(ChannelError::Closed) => break,
            Err(error) => panic!("{error:?}"),
            Ok(()) => {
                assert_eq!(runtime.syncpoints().value(point).unwrap(), 0);
                assert!(Instant::now() < deadline, "the copy did not fail");
                std::thread::yield_now();
            }
        }
    }
    let error = executor.dispatch_to_failure(deadline);
    assert_eq!(runtime.syncpoints().value(point).unwrap(), 0);
    let mut source = [0; 8];
    owner
        .device_view()
        .read_untracked(cpu + 4092, &mut source)
        .unwrap();
    assert_eq!(source, [0x17; 8]);
    let mut destination = [0; 16];
    owner
        .device_view()
        .read_untracked(cpu + 8192, &mut destination)
        .unwrap();
    assert_eq!(destination, [0x5a; 16]);
    executor.retire().unwrap();
    native.finish().unwrap();
    drop((context, runtime, owner, memory, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
    error
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_copy_preserves_noncontiguous_physical_pages() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(4);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    for (gpu, offset) in [(4096, 0), (8192, 8192), (12288, 12288)] {
        runtime
            .map_address_space(
                &context.address_space,
                gpu,
                cpu + offset,
                4096,
                MappingKind::PITCH,
            )
            .unwrap();
    }
    memory.write(cpu + 4092, &[0x11; 4]).unwrap();
    memory.write(cpu + 4096, &[0xaa; 4]).unwrap();
    memory.write(cpu + 8192, &[0x22; 4]).unwrap();
    memory.write(cpu + 12288, &[0x5a; 16]).unwrap();
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            NativeEngineSettings {
                architecture: GpuArchitecture::Ampere,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let mut words = Vec::new();
    for (method, value) in [
        (0, 0xc7b5),
        (0x400, 0),
        (0x404, 8188),
        (0x408, 0),
        (0x40c, 12292),
        (0x418, 8),
        (0x300, 1 | (1 << 7) | (1 << 8)),
    ] {
        words.extend([(1 << 29) | (1 << 16) | (7 << 13) | (method / 4), value]);
    }
    runtime.enqueue_host_commands(id, &words).unwrap();
    executor.settle(id, Instant::now() + Duration::from_secs(30));
    let mut output = [0; 16];
    owner.cpu_view().read(cpu + 12288, &mut output).unwrap();
    assert_eq!(&output[..4], &[0x5a; 4]);
    assert_eq!(&output[4..8], &[0x11; 4]);
    assert_eq!(&output[8..12], &[0x22; 4]);
    assert_eq!(&output[12..], &[0x5a; 4]);
    executor.retire().unwrap();
    native.finish().unwrap();
    drop((context, runtime, owner, memory, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// GPU address of the pages [`ampere_copy`] maps.
const COPY_GPU: u64 = 0x10000;
/// `LAUNCH_DMA` fields of the copy class.
const PIPELINED: u32 = 1;
const FLUSH: u32 = 1 << 2;
const SOURCE_PITCH: u32 = 1 << 7;
const DESTINATION_PITCH: u32 = 1 << 8;
const MULTI_LINE: u32 = 1 << 9;
const REMAP: u32 = 1 << 10;

/// Runs copy class methods on a Switch 2 channel whose GPU addresses from
/// [`COPY_GPU`] map `initial`'s pages with the pitch kind, and returns those
/// pages as the guest then reads them.
fn ampere_copy(initial: &[u8], methods: &[(u32, u32)]) -> Vec<u8> {
    ampere_copy_mapped(initial, MappingKind::PITCH, methods)
}

/// `ampere_copy` with the pages mapped with `kind`.
fn ampere_copy_mapped(initial: &[u8], kind: MappingKind, methods: &[(u32, u32)]) -> Vec<u8> {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(initial.len() as u64 / 4096);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            COPY_GPU,
            cpu,
            initial.len() as u64,
            kind,
        )
        .unwrap();
    memory.write(cpu, initial).unwrap();
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            NativeEngineSettings {
                architecture: GpuArchitecture::Ampere,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let mut words = Vec::new();
    for &(method, value) in [(0, 0xc7b5)].iter().chain(methods) {
        words.extend([(1 << 29) | (1 << 16) | (7 << 13) | (method / 4), value]);
    }
    runtime.enqueue_host_commands(id, &words).unwrap();
    executor.settle(id, Instant::now() + Duration::from_secs(30));
    let mut output = vec![0; initial.len()];
    owner.cpu_view().read(cpu, &mut output).unwrap();
    executor.retire().unwrap();
    native.finish().unwrap();
    drop((context, runtime, owner, memory, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
    output
}

/// Each line moves by its own pitch; the bytes between destination lines
/// keep their value.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_multi_line_pitch_copy_uses_both_pitches() {
    let mut initial = vec![0xee; 8192];
    for (index, byte) in initial[..48].iter_mut().enumerate() {
        *byte = index as u8;
    }
    let output = ampere_copy(
        &initial,
        &[
            (0x404, COPY_GPU as u32),
            (0x40c, COPY_GPU as u32 + 4096),
            (0x410, 16),
            (0x414, 32),
            (0x418, 8),
            (0x41c, 3),
            (
                0x300,
                PIPELINED | FLUSH | SOURCE_PITCH | DESTINATION_PITCH | MULTI_LINE,
            ),
        ],
    );
    for line in 0..3 {
        let destination = &output[4096 + 32 * line..][..32];
        let source: Vec<u8> = (16 * line as u8..16 * line as u8 + 8).collect();
        assert_eq!(&destination[..8], &source[..], "line {line}");
        assert_eq!(&destination[8..], &[0xee; 24], "line {line}");
    }
}

/// A remap writes constant A beside each source component, and reads no
/// source bytes past the components it selects.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_remap_writes_constants_beside_source_components() {
    const CONSTANT: u32 = 0xcafe_f00d;
    let mut initial = vec![0xee; 8192];
    for (index, word) in initial[..16].chunks_exact_mut(4).enumerate() {
        word.copy_from_slice(&(index as u32 + 1).to_le_bytes());
    }
    // X from source X, Y from constant A; four-byte components, one source
    // and two destination components.
    let components = (4 << 4) | (3 << 16) | (1 << 24);
    let output = ampere_copy(
        &initial,
        &[
            (0x404, COPY_GPU as u32),
            (0x40c, COPY_GPU as u32 + 4096),
            (0x410, 8),
            (0x414, 32),
            (0x418, 2),
            (0x41c, 2),
            (0x700, CONSTANT),
            (0x708, components),
            (
                0x300,
                PIPELINED | FLUSH | SOURCE_PITCH | DESTINATION_PITCH | MULTI_LINE | REMAP,
            ),
        ],
    );
    let word = |offset: usize| u32::from_le_bytes(output[offset..offset + 4].try_into().unwrap());
    for line in 0..2 {
        let row = 4096 + 32 * line;
        for pixel in 0..2 {
            let at = row + 8 * pixel;
            assert_eq!(word(at), (2 * line + pixel) as u32 + 1);
            assert_eq!(word(at + 4), CONSTANT);
        }
        assert_eq!(&output[row + 16..row + 32], &[0xee; 16]);
    }
}

/// A block-linear source rectangle at an origin lands in pitch lines, its
/// bytes found through the 64x8 GOB layout. Both ends lie in pages of the
/// generic memory kind, which block-linear images use: a staged copy takes
/// each end's layout from the launch, not from the mapping kind.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_block_linear_source_copies_to_pitch_lines() {
    /// `NV_MMU_PTE_KIND_GENERIC_MEMORY` of NVIDIA's Ampere MMU manual.
    const GENERIC_MEMORY: MappingKind = MappingKind(0x06);
    let mut initial = vec![0xee; 8192];
    for (offset, byte) in initial[..512].iter_mut().enumerate() {
        *byte = offset as u8 ^ (offset >> 8) as u8;
    }
    // One-GOB blocks of Fermi GOBs eight rows high.
    let block_size = 1 << 12;
    let (origin_x, origin_y) = (16, 2);
    let output = ampere_copy_mapped(
        &initial,
        GENERIC_MEMORY,
        &[
            (0x404, COPY_GPU as u32),
            (0x40c, COPY_GPU as u32 + 4096),
            (0x414, 16),
            (0x418, 16),
            (0x41c, 4),
            (0x728, block_size),
            (0x72c, 64),
            (0x730, 8),
            (0x734, 1),
            (0x744, origin_x),
            (0x748, origin_y),
            (0x300, PIPELINED | FLUSH | DESTINATION_PITCH | MULTI_LINE),
        ],
    );
    // Byte offset of (x, y) in a Turing GOB: offset bits 4 to 8 come from
    // y0, y1, x4, y2 and x5.
    let gob = |x: usize, y: usize| {
        (x % 64) / 32 * 256
            + (y % 8) / 4 * 128
            + (x % 32) / 16 * 64
            + (y % 4) / 2 * 32
            + (y % 2) * 16
            + x % 16
    };
    for line in 0..4 {
        for byte in 0..16 {
            let offset = gob(origin_x as usize + byte, origin_y as usize + line);
            assert_eq!(
                output[4096 + 16 * line + byte],
                initial[offset],
                "({byte}, {line})"
            );
        }
    }
}

/// A launch without data releases a four-word semaphore with a timestamp,
/// and a reduction adds its payload to the value in memory.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_copy_releases_semaphores_and_reductions() {
    const FOUR_WORD_RELEASE: u32 = 2 << 3;
    const ONE_WORD_RELEASE: u32 = 1 << 3;
    const UNSIGNED_ADD_REDUCTION: u32 = (1 << 19) | (1 << 18) | (5 << 14);
    let mut initial = vec![0xff; 4096];
    initial[0x200..0x204].copy_from_slice(&10u32.to_le_bytes());
    let output = ampere_copy(
        &initial,
        &[
            (0x244, COPY_GPU as u32 + 0x100),
            (0x248, 0x1234_5678),
            (0x300, FOUR_WORD_RELEASE),
            (0x244, COPY_GPU as u32 + 0x200),
            (0x248, 5),
            (0x300, ONE_WORD_RELEASE | UNSIGNED_ADD_REDUCTION),
        ],
    );
    assert_eq!(&output[0x100..0x104], &0x1234_5678u32.to_le_bytes());
    assert_eq!(&output[0x104..0x108], &[0; 4]);
    assert_ne!(&output[0x108..0x110], &[0xff; 8]);
    assert_eq!(&output[0x110..0x114], &[0xff; 4]);
    assert_eq!(&output[0x200..0x204], &15u32.to_le_bytes());
    assert_eq!(&output[0x204..0x208], &[0xff; 4]);
}

/// An Ampere channel bound to the compute class, with mapped pages at
/// `gpu`, `QMD_PAGE` unless the fixture says otherwise.
struct ComputeChannel {
    native: gal::Native,
    memory: common::ProcessMemory,
    cpu: u64,
    gpu: u64,
    pages: u64,
    runtime: GpuRuntime,
    id: crate::ChannelId,
    executor: router::Gpu,
}
const QMD_PAGE: u64 = 0x1000;
const VERSION_3_0: u32 = 0x30;
const RELEASE_ONE_WORD: u32 = 1 << 23 | 1 << 30;
/// `SEM_EXECUTE` operations: an acquire of an equal value, and a release.
const SEM_ACQUIRE: u32 = 0;
const SEM_RELEASE: u32 = 1;
impl ComputeChannel {
    fn new(instance: &Arc<Instance>) -> Self {
        Self::with_pages(instance, 1)
    }
    fn with_pages(instance: &Arc<Instance>, pages: u64) -> Self {
        Self::fetching(instance, QMD_PAGE, pages, crate::EntryFetch::Submission)
    }
    /// A channel with `pages` pages mapped at `gpu` that reads its command
    /// buffers as `fetch` says.
    fn fetching(instance: &Arc<Instance>, gpu: u64, pages: u64, fetch: crate::EntryFetch) -> Self {
        let (device, queue) = Device::headless(instance).unwrap();
        let mut native = gal::Native::new(device, queue);
        let (memory, cpu) = common::process(pages);
        let (runtime, queue) = GpuRuntime::new();
        let executor = router::Gpu::new(
            NativeEngineExecutor::new_with_settings(
                queue,
                native.take_producer(),
                native.compiler.clone(),
                NativeEngineSettings {
                    architecture: GpuArchitecture::Ampere,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let id = open_compute_channel(&runtime, &memory, (cpu, gpu, pages), fetch);
        Self {
            native,
            memory,
            cpu,
            gpu,
            pages,
            runtime,
            id,
            executor,
        }
    }
    /// Opens a channel of the same process, bound to the compute class, with
    /// the pages mapped at the same GPU address.
    fn open_channel(&self, fetch: crate::EntryFetch) -> crate::ChannelId {
        open_compute_channel(
            &self.runtime,
            &self.memory,
            (self.cpu, self.gpu, self.pages),
            fetch,
        )
    }
    fn read(&self, offset: u64, bytes: &mut [u8]) {
        self.memory
            .retained_owner()
            .cpu_view()
            .read(self.cpu + offset, bytes)
            .unwrap();
    }
    fn finish(self) {
        self.executor.retire().unwrap();
        self.native.finish().unwrap();
    }
}
/// Opens a channel of `memory`'s process that reads its command buffers as
/// `fetch` says, maps `pages` pages from `cpu` at `gpu` and binds the
/// compute class.
fn open_compute_channel(
    runtime: &GpuRuntime,
    memory: &common::ProcessMemory,
    (cpu, gpu, pages): (u64, u64, u64),
    fetch: crate::EntryFetch,
) -> crate::ChannelId {
    let id = runtime
        .open_channel(memory.retained_owner(), fetch)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            gpu,
            cpu,
            pages * 4096,
            MappingKind::PITCH,
        )
        .unwrap();
    runtime
        .enqueue_host_commands(id, &[compute_write(0), 0xc7c0])
        .unwrap();
    id
}
/// A one-method incrementing packet on the compute subchannel.
fn compute_write(method: u32) -> u32 {
    (1 << 29) | (1 << 16) | (method / 4)
}
/// An empty-grid QMD 3.0 with no dependences that releases `payload` to
/// `release`.
fn empty_qmd(release: u64, payload: u32) -> [u32; 64] {
    let mut words = [0u32; 64];
    words[18] = VERSION_3_0;
    words[24] = release as u32;
    words[25] = RELEASE_ONE_WORD;
    words[26] = payload;
    words
}

/// A QMD that waits on three dependences releases only after a decrement
/// of one and a PCAS2 decrement whose offset field counts two, then
/// decrements its dependent, which runs and releases.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn qmd_runs_after_its_dependences_and_decrements_its_dependent() {
    const DEPENDENT_DECREMENT: u32 = 1 | 4 << 1;
    const DECREMENT_TWO: u32 = 7 | 1 << 14;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel = ComputeChannel::new(&instance);
    let (first, dependent, releases) = (QMD_PAGE, QMD_PAGE + 0x100, QMD_PAGE + 0x800);
    let mut waiting = empty_qmd(releases, 0xa);
    waiting[4] = 3 << 14;
    waiting[15] = (dependent >> 8) as u32;
    waiting[16] = DEPENDENT_DECREMENT;
    let mut last = empty_qmd(releases + 4, 0xb);
    last[4] = 1 << 14;
    let memory = &channel.memory;
    memory
        .write(channel.cpu, bytemuck::cast_slice(&waiting))
        .unwrap();
    memory
        .write(channel.cpu + 0x100, bytemuck::cast_slice(&last))
        .unwrap();
    memory.write(channel.cpu + 0x800, &[0x5a; 8]).unwrap();
    let read_releases = |channel: &ComputeChannel| {
        let mut bytes = [0; 8];
        channel.read(0x800, &mut bytes);
        bytes
    };
    let write = compute_write;
    channel
        .runtime
        .enqueue_host_commands(
            channel.id,
            &[
                write(0x2b4),
                (dependent >> 8) as u32,
                write(0x2c0),
                3,
                write(0x2b4),
                (first >> 8) as u32,
                write(0x2c0),
                3,
                write(0x2c0),
                7,
            ],
        )
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    assert_eq!(read_releases(&channel), [0x5a; 8]);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &[write(0x2c0), DECREMENT_TWO])
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    assert_eq!(read_releases(&channel), [0xa, 0, 0, 0, 0xb, 0, 0, 0]);
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// An inline QMD is written to its address and, as it waits for no
/// scheduling PCAS, runs at its last word: its release lands.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn inline_qmd_lands_at_its_address_and_runs() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel = ComputeChannel::new(&instance);
    let (qmd, release) = (QMD_PAGE + 0x200, QMD_PAGE + 0x800);
    let words = empty_qmd(release, 0xc0de);
    let mut methods = vec![
        compute_write(0x318),
        (qmd >> 40) as u32,
        compute_write(0x31c),
        (qmd >> 8) as u32,
        (1 << 29) | (64 << 16) | (0x320 / 4),
    ];
    methods.extend(words);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &methods)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut stored = [0; 256];
    channel.read(0x200, &mut stored);
    assert_eq!(stored, bytemuck::cast::<_, [u8; 256]>(words));
    let mut released = [0; 4];
    channel.read(0x800, &mut released);
    assert_eq!(released, 0xc0deu32.to_le_bytes());
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn partial_inline_qmd_runs_before_upload_completion() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel = ComputeChannel::new(&instance);
    let qmd = empty_qmd(QMD_PAGE + 0x800, 0xc0de);
    let mut words = Vec::new();
    for (offset, value) in [
        (0x180, 4096),
        (0x184, 1),
        (0x188, 0),
        (0x18c, QMD_PAGE as u32),
        (0x1b0, 1),
    ] {
        subchannel_write(&mut words, 0, offset, value);
    }
    words.push((3 << 29) | (16 << 16) | (0x1b4 / 4));
    words.extend(&qmd[..16]);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut prefix = [0; 64];
    channel.read(0, &mut prefix);
    assert_eq!(
        prefix.as_slice(),
        bytemuck::cast_slice::<u32, u8>(&qmd[..16])
    );

    let mut words = vec![(3 << 29) | (48 << 16) | (0x1b4 / 4)];
    words.extend(&qmd[16..]);
    subchannel_write(&mut words, 0, 0x2b4, (QMD_PAGE >> 8) as u32);
    subchannel_write(&mut words, 0, 0x2c0, 3);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut released = [0; 4];
    channel.read(0x800, &mut released);
    assert_eq!(released, 0xc0deu32.to_le_bytes());

    let mut tail = vec![(3 << 29) | (960 << 16) | (0x1b4 / 4)];
    tail.resize(961, 0x5555_5555);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &tail)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    channel.read(4092, &mut released);
    assert_eq!(released, [0x55; 4]);
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A compute macro streams a QMD into the start of an inline upload and
/// schedules it before the upload completes, as Mario Kart World does: the
/// macro's inline words reach memory before its next method runs the QMD,
/// and the word it loads after that method lands too.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn macro_inline_words_land_before_the_macro_runs_their_qmd() {
    use turing::*;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel = ComputeChannel::new(&instance);
    let qmd = empty_qmd(QMD_PAGE + 0x800, 0xc0de);
    let mut words = Vec::new();
    for (offset, value) in [
        (0x180, 0x400),
        (0x184, 1),
        (0x188, 0),
        (0x18c, QMD_PAGE as u32),
        (0x1b0, 1),
    ] {
        subchannel_write(&mut words, 0, offset, value);
    }
    let mut groups = vec![emit(0x1b4, LOAD0); qmd.len()];
    groups.extend([
        send(0x2b4, (QMD_PAGE >> 8) as u16),
        send(0x2c0, 3),
        emit(0x1b4, LOAD0),
    ]);
    let code = program(&groups);
    subchannel_write(&mut words, 0, 0x114, 0);
    words.push((3 << 29) | ((code.len() as u32) << 16) | (0x118 / 4));
    words.extend(&code);
    subchannel_write(&mut words, 0, 0x11c, 0);
    subchannel_write(&mut words, 0, 0x120, 0);
    // The call's words are the macro's parameters, the first one starting it.
    words.push((5 << 29) | ((qmd.len() as u32 + 1) << 16) | 0xe00);
    words.extend(qmd);
    words.push(0x7777_7777);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut released = [0; 4];
    channel.read(0x800, &mut released);
    assert_eq!(released, 0xc0deu32.to_le_bytes());
    let mut tail = [0; 4];
    channel.read(0x100, &mut tail);
    assert_eq!(tail, 0x7777_7777u32.to_le_bytes());
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A macro run of more inline words than one data record holds lands whole,
/// even a run longer than the front's whole ring.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn macro_inline_run_longer_than_a_record_lands_whole() {
    use turing::*;
    const WORDS: u32 = 0x40400;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel = ComputeChannel::with_pages(&instance, u64::from(WORDS) * 4 / 4096);
    let mut words = Vec::new();
    for (offset, value) in [
        (0x180, WORDS * 4),
        (0x184, 1),
        (0x188, 0),
        (0x18c, QMD_PAGE as u32),
        (0x1b0, 1),
    ] {
        subchannel_write(&mut words, 0, offset, value);
    }
    // R1 counts up from zero; the loop body sends each new count.
    let groups = [
        Group {
            alu: [alu(ADD, 1, ZERO, ZERO), NOP],
            ..GROUP
        },
        Group {
            alu: [alu(LOOP, ZERO, LOAD0, ZERO), NOP],
            imm: [2, 0],
            ..GROUP
        },
        Group {
            alu: [alu(ADD, 1, 1, IMMED), NOP],
            imm: [1, (0x1b4 / 4) as u16],
            out: [(OUT_IMMED1, OUT_ALU0), (0, 0)],
            ..GROUP
        },
        GROUP,
    ];
    let code = program(&groups);
    subchannel_write(&mut words, 0, 0x114, 0);
    words.push((3 << 29) | ((code.len() as u32) << 16) | (0x118 / 4));
    words.extend(&code);
    subchannel_write(&mut words, 0, 0x11c, 0);
    subchannel_write(&mut words, 0, 0x120, 0);
    words.extend([(1 << 29) | (1 << 16) | 0xe00, WORDS]);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut landed = vec![0; WORDS as usize * 4];
    channel.read(0, &mut landed);
    let expected: Vec<u8> = (1..=WORDS).flat_map(u32::to_le_bytes).collect();
    assert!(landed == expected, "the inline run landed partly");
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn excess_inline_words_preserve_the_upload_prefix() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel = ComputeChannel::new(&instance);
    let point = channel.runtime.syncpoints().allocate(false).unwrap();
    channel.memory.write(channel.cpu, &[0x5a; 16]).unwrap();
    let mut words = Vec::new();
    for (offset, value) in [
        (0x180, 8),
        (0x184, 1),
        (0x188, 0),
        (0x18c, QMD_PAGE as u32),
        (0x1b0, 1),
    ] {
        subchannel_write(&mut words, 0, offset, value);
    }
    words.extend([(3 << 29) | (4 << 16) | (0x1b4 / 4), 1, 2, 3, 4]);
    subchannel_write(&mut words, 0, 0x74, (point << 8) | 1);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    let error = channel
        .executor
        .dispatch_to_failure(Instant::now() + Duration::from_secs(30));
    let super::ChannelError::Backend(ref failure) = error else {
        panic!("{error:?}");
    };
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(failure.as_ref());
    let mut excess = false;
    while let Some(error) = cause {
        excess |= matches!(
            error.downcast_ref::<crate::TransferError>(),
            Some(crate::TransferError::Unsupported(_))
        );
        cause = error.source();
    }
    assert!(excess, "{error:?}");
    let mut bytes = [0; 16];
    channel.read(0, &mut bytes);
    assert_eq!(&bytes[..8], bytemuck::cast_slice::<u32, u8>(&[1u32, 2]));
    assert_eq!(&bytes[8..], &[0x5a; 8]);
    assert_eq!(channel.runtime.syncpoints().value(point).unwrap(), 0);
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn inline_mapping_fault_preserves_the_mapped_prefix() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel = ComputeChannel::new(&instance);
    let mut words = Vec::new();
    for (offset, value) in [
        (0x180, 16),
        (0x184, 1),
        (0x188, 0),
        (0x18c, (QMD_PAGE + 4088) as u32),
        (0x1b0, 1),
    ] {
        subchannel_write(&mut words, 0, offset, value);
    }
    words.extend([(3 << 29) | (4 << 16) | (0x1b4 / 4), 1, 2, 3, 4]);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    let error = channel
        .executor
        .dispatch_to_failure(Instant::now() + Duration::from_secs(30));
    let super::ChannelError::Backend(ref failure) = error else {
        panic!("{error:?}");
    };
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(failure.as_ref());
    let mut unmapped = None;
    while let Some(error) = cause {
        if let Some(crate::MapError::Unmapped { address }) = error.downcast_ref::<crate::MapError>()
        {
            unmapped = Some(*address);
        }
        cause = error.source();
    }
    assert_eq!(unmapped, Some(QMD_PAGE + 4096), "{error:?}");
    let mut bytes = [0; 8];
    channel.read(4088, &mut bytes);
    assert_eq!(
        bytes.as_slice(),
        bytemuck::cast_slice::<u32, u8>(&[1u32, 2])
    );
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A release with bit 19 of its second word keeps the larger of the word
/// and its payload, so a smaller payload cannot move a completion word back.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn qmd_maximum_releases_never_lower_the_word() {
    const MAXIMUM: u32 = 1 << 19;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel = ComputeChannel::new(&instance);
    let release = QMD_PAGE + 0x800;
    channel
        .memory
        .write(channel.cpu + 0x800, &9u32.to_le_bytes())
        .unwrap();
    let mut released = Vec::new();
    for (slot, payload) in [(0x200, 5), (0x300, 12)] {
        let qmd = QMD_PAGE + slot;
        let mut words = empty_qmd(release, payload);
        words[25] |= MAXIMUM;
        let mut methods = vec![
            compute_write(0x318),
            (qmd >> 40) as u32,
            compute_write(0x31c),
            (qmd >> 8) as u32,
            (1 << 29) | (64 << 16) | (0x320 / 4),
        ];
        methods.extend(words);
        channel
            .runtime
            .enqueue_host_commands(channel.id, &methods)
            .unwrap();
        channel
            .executor
            .settle(channel.id, Instant::now() + Duration::from_secs(30));
        let mut word = [0; 4];
        channel.read(0x800, &mut word);
        released.push(u32::from_le_bytes(word));
    }
    assert_eq!(released, [9, 12]);
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A QMD with a field whose effect jinnxd does not perform fails naming
/// the field, before its release.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn qmd_with_an_unperformed_field_fails_naming_it() {
    use crate::compute_qmd::{QmdError, QmdField};
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    for (word, bit, field) in [
        (16, 5, QmdField::DependentQmd1Enable),
        (4, 8, QmdField::IsQueue),
        (11, 18, QmdField::SequentiallyRunCtas),
    ] {
        let mut channel = ComputeChannel::new(&instance);
        let mut words = empty_qmd(QMD_PAGE + 0x800, 1);
        words[word] |= 1 << bit;
        channel
            .memory
            .write(channel.cpu, bytemuck::cast_slice(&words))
            .unwrap();
        channel
            .runtime
            .enqueue_host_commands(
                channel.id,
                &[
                    compute_write(0x2b4),
                    (QMD_PAGE >> 8) as u32,
                    compute_write(0x2c0),
                    3,
                ],
            )
            .unwrap();
        let error = channel
            .executor
            .dispatch_to_failure(Instant::now() + Duration::from_secs(30));
        let ChannelError::Backend(error) = error else {
            panic!("{error:?}");
        };
        let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error.as_ref());
        let mut rejected = None;
        while let Some(error) = source {
            if let Some(QmdError::Unsupported { field, value }) = error.downcast_ref::<QmdError>() {
                rejected = Some((*field, *value));
            }
            source = error.source();
        }
        assert_eq!(rejected, Some((field, 1)));
        let mut released = [0; 4];
        channel.read(0x800, &mut released);
        assert_eq!(released, [0; 4]);
        channel.finish();
    }
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A method write on `subchannel`.
fn subchannel_write(words: &mut Vec<u32>, subchannel: u32, offset: u32, value: u32) {
    words.extend([
        (1 << 29) | (1 << 16) | (subchannel << 13) | (offset / 4),
        value,
    ]);
}
/// The 3D methods that point the macro DMA at `address` and data RAM word
/// `word`, then run `method` (`MME_DMA_READ` or `MME_DMA_WRITE`) on `count`
/// words.
fn macro_dma(words: &mut Vec<u32>, method: u32, address: u32, word: u32, count: u32) {
    for (offset, value) in [(0x550, 0), (0x554, address), (0x558, word), (method, count)] {
        subchannel_write(words, 0, offset, value);
    }
}
const MME_DMA_READ: u32 = 0x55c;
const MME_DMA_WRITE: u32 = 0x564;

/// A second GPU mapping of the shader store's destination page.
const DMA_ALIAS: u64 = 0x10000;

/// A one-invocation QMD with code and a storage descriptor on the next pages.
fn store_qmd(gpu: u64) -> [u32; 64] {
    let mut qmd = [0u32; 64];
    qmd[12] = 1;
    qmd[13] = 1;
    qmd[14] = 1;
    qmd[18] = VERSION_3_0 | (1 << 16);
    qmd[19] = 1 | (1 << 16);
    qmd[20] = 1 | (4 << 8);
    qmd[32] = (gpu + 0x2000) as u32;
    qmd[33] = ((gpu + 0x2000) >> 32) as u32 | (1 << 19);
    qmd[48] = (gpu + 0x1000) as u32;
    qmd[49] = ((gpu + 0x1000) >> 32) as u32;
    qmd
}

/// Queues a native shader store before the macro DMA under test. Construct
/// on a temporary thread so the back can bind the producer as a session does.
fn macro_gpu_store(instance: &Arc<Instance>) -> ComputeChannel {
    let channel = ComputeChannel::with_pages(instance, 5);
    let gpu = QMD_PAGE;
    let context = channel.runtime.channel_context(channel.id).unwrap();
    channel
        .runtime
        .map_address_space(
            &context.address_space,
            DMA_ALIAS,
            channel.cpu + 0x3000,
            4096,
            MappingKind::PITCH,
        )
        .unwrap();
    let qmd = store_qmd(gpu);
    channel
        .memory
        .write(channel.cpu, bytemuck::cast_slice(&qmd))
        .unwrap();
    channel
        .memory
        .write(channel.cpu + 0x1000, bytemuck::cast_slice(&code::STORE))
        .unwrap();
    let constants = [gpu + 0x3000, 16];
    channel
        .memory
        .write(channel.cpu + 0x2000, bytemuck::cast_slice(&constants))
        .unwrap();
    channel
        .memory
        .write(channel.cpu + 0x3000, &[0x5a; 32])
        .unwrap();
    let mut words = Vec::new();
    for (subchannel, offset, value) in [
        (0, 0, 0xc797),
        (7, 0, 0xc7c0),
        (7, 0x2b4, (gpu >> 8) as u32),
        (7, 0x2bc, 2),
    ] {
        subchannel_write(&mut words, subchannel, offset, value);
    }
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn macro_dma_partial_writes_preserve_shader_writes() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel =
        std::thread::scope(|scope| scope.spawn(|| macro_gpu_store(&instance)).join().unwrap());
    channel
        .executor
        .start_with(|back| back.renderer().bind_gpu_thread());
    let mut words = Vec::new();
    // Data RAM begins at zero; the tracked write preserves the shader's
    // first word while replacing the next word of the same page.
    macro_dma(&mut words, MME_DMA_WRITE, DMA_ALIAS as u32 + 4, 0, 1);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut bytes = [0; 32];
    channel.read(0x3000, &mut bytes);
    assert_eq!(bytes[..4], 0x1234_5678u32.to_le_bytes());
    assert_eq!(bytes[4..8], [0; 4]);
    assert_eq!(bytes[8..], [0x5a; 24]);
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn macro_dma_reads_cleared_texture_pixels() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel = std::thread::scope(|scope| {
        scope
            .spawn(|| ComputeChannel::with_pages(&instance, 5))
            .join()
            .unwrap()
    });
    channel
        .executor
        .start_with(|back| back.renderer().bind_gpu_thread());
    let gpu = QMD_PAGE as u32;
    channel
        .memory
        .write(channel.cpu + 0x3000, &[0x5a; 32])
        .unwrap();
    let mut words = Vec::new();
    // The class binds first; the clips are 3D methods.
    let bind = [(0, 0xc797)];
    for (offset, value) in bind
        .into_iter()
        .chain(crate::test_support::target_clips(4, 2))
        .chain([
            (0x800, 0),
            (0x804, gpu + 0x3000),
            (0x808, 16),
            (0x80c, 2),
            (0x810, 0xd5),
            (0x814, 0x1000),
            (0x818, 1),
            (0x121c, 1),
            (0x1538, 0),
            (0xd80, 1f32.to_bits()),
            (0xd84, 0),
            (0xd88, 0),
            (0xd8c, 1f32.to_bits()),
            (0x19d0, 15 << 2),
        ])
    {
        subchannel_write(&mut words, 0, offset, value);
    }
    macro_dma(&mut words, MME_DMA_READ, gpu + 0x3000, 0, 8);
    macro_dma(&mut words, MME_DMA_WRITE, gpu + 0x4000, 0, 8);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut bytes = [0; 32];
    channel.read(0x4000, &mut bytes);
    assert_eq!(bytes, [255, 0, 0, 255].repeat(8).as_slice());
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A copy-class copy into a block-linear render target the texture cache
/// holds writes the texture; a later guest read of the destination sees the
/// copied bytes and none of the earlier clear.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn ampere_copy_into_a_cached_texture_reaches_guest_reads() {
    const WIDTH_BYTES: u32 = 64;
    const HEIGHT: u32 = 8;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel = std::thread::scope(|scope| {
        scope
            .spawn(|| ComputeChannel::with_pages(&instance, 5))
            .join()
            .unwrap()
    });
    channel
        .executor
        .start_with(|back| back.renderer().bind_gpu_thread());
    let gpu = QMD_PAGE as u32;
    let (source, destination) = (gpu + 0x2000, gpu + 0x3000);
    let pattern: Vec<u8> = (0..WIDTH_BYTES * HEIGHT)
        .map(|i| (i * 7 + 1) as u8)
        .collect();
    channel
        .memory
        .write(channel.cpu + 0x2000, &pattern)
        .unwrap();
    let mut words = Vec::new();
    // A cleared 16x8 RGBA8 render target, one GOB high, creates the texture.
    for (offset, value) in [(0, 0xc797)]
        .into_iter()
        .chain(crate::test_support::target_clips(16, HEIGHT))
        .chain([
            (0x800, 0),
            (0x804, destination),
            (0x808, 16),
            (0x80c, HEIGHT),
            (0x810, 0xd5),
            (0x814, 0),
            (0x818, 1),
            (0x121c, 1),
            (0x1538, 0),
            (0xd80, 1f32.to_bits()),
            (0xd84, 0),
            (0xd88, 0),
            (0xd8c, 1f32.to_bits()),
            (0x19d0, 15 << 2),
        ])
    {
        subchannel_write(&mut words, 0, offset, value);
    }
    // The copy class moves the pitch source into the whole target.
    for (offset, value) in [
        (0, 0xc7b5),
        (0x400, 0),
        (0x404, source),
        (0x408, 0),
        (0x40c, destination),
        (0x410, WIDTH_BYTES),
        (0x418, WIDTH_BYTES),
        (0x41c, HEIGHT),
        (0x70c, 1 << 12),
        (0x710, WIDTH_BYTES),
        (0x714, HEIGHT),
        (0x718, 1),
        (0x300, PIPELINED | FLUSH | SOURCE_PITCH | MULTI_LINE),
    ] {
        subchannel_write(&mut words, 4, offset, value);
    }
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let owner = channel.memory.retained_owner();
    let target = channel.cpu + 0x3000;
    let copied = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut bytes = vec![0; pattern.len()];
            owner.cpu_view().read(target, &mut bytes).unwrap();
            bytes
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        while !reader.is_finished() {
            channel.executor.dispatch_calls().unwrap();
            assert!(
                Instant::now() < deadline,
                "the texture readback stayed pending"
            );
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    let layout = jinnxd_texture::SurfaceLayout::block_linear(
        WIDTH_BYTES,
        HEIGHT,
        1,
        1,
        1,
        GpuArchitecture::Ampere.gob_arrangement(),
    )
    .unwrap();
    let mut expected = vec![0; pattern.len()];
    for y in 0..HEIGHT {
        for x in 0..WIDTH_BYTES {
            let offset = layout.offset(x, y).unwrap() as usize;
            expected[offset] = pattern[(y * WIDTH_BYTES + x) as usize];
        }
    }
    assert_eq!(copied, expected);
    drop(owner);
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn macro_dma_reads_see_the_gpu_writes_before_them() {
    use turing::*;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel =
        std::thread::scope(|scope| scope.spawn(|| macro_gpu_store(&instance)).join().unwrap());
    channel
        .executor
        .start_with(|back| back.renderer().bind_gpu_thread());
    let gpu = DMA_ALIAS as u32;
    let mut words = Vec::new();
    // Both reads use a GPU alias of the shader store's destination.
    // MME_DMA_READ takes it into data RAM word 5 and MME_DMA_WRITE copies
    // that to the word at 0x40.
    macro_dma(&mut words, MME_DMA_READ, gpu, 5, 1);
    macro_dma(&mut words, MME_DMA_WRITE, gpu + 0x40, 5, 1);
    // A macro reads it through the load FIFO into data RAM word 6, which
    // MME_DMA_WRITE copies to the word at 0x44.
    let code = program(&[
        send(0x560, 1),
        Group {
            alu: [alu(EXTENDED, ZERO, IMMED, IMMEDPAIR), NOP],
            imm: [0x1000, 1],
            ..GROUP
        },
        Group {
            alu: [alu(DWRITE, ZERO, IMMED, LOAD0), NOP],
            imm: [6, 0],
            ..GROUP
        },
    ]);
    // A 4 KiB load FIFO for MME_DMA_READ_FIFOED, from the word at 0.
    subchannel_write(&mut words, 0, 0x574, 1);
    subchannel_write(&mut words, 0, 0x554, gpu);
    subchannel_write(&mut words, 0, 0x114, 0);
    words.push((3 << 29) | ((code.len() as u32) << 16) | (0x118 / 4));
    words.extend(&code);
    subchannel_write(&mut words, 0, 0x11c, 0);
    subchannel_write(&mut words, 0, 0x120, 0);
    words.extend([(1 << 29) | (1 << 16) | 0xe00, 0]);
    macro_dma(&mut words, MME_DMA_WRITE, gpu + 0x44, 6, 1);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut bytes = [0; 8];
    channel.read(0x3040, &mut bytes);
    assert_eq!(bytes, bytemuck::cast::<[u32; 2], [u8; 8]>([0x1234_5678; 2]));
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// `REPORT_ONLY` of the 64-bit samples passed counter, four words.
const SAMPLES_PASSED_REPORT: u32 = 2 | 0x15 << 23;

/// The 3D methods of a samples passed report to `address`; no draw passes
/// samples, so the report writes zero.
fn samples_passed_report(words: &mut Vec<u32>, address: u32) {
    for (offset, value) in [
        (0x1b00, 0),
        (0x1b04, address),
        (0x1b08, 0),
        (0x1b0c, SAMPLES_PASSED_REPORT),
    ] {
        subchannel_write(words, 0, offset, value);
    }
}

/// `MME_DMA_READ` of a counter report's address reads the value the report
/// writes, although the report's consumer writes guest memory after the
/// back registers the report.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn macro_dma_reads_wait_for_counter_reports() {
    let instance = Instance::new(&[], true).unwrap();
    let mut channel = ComputeChannel::new(&instance);
    let gpu = QMD_PAGE as u32;
    channel.memory.write(channel.cpu, &[0xff; 0x100]).unwrap();
    let mut words = Vec::new();
    subchannel_write(&mut words, 0, 0, 0xc797);
    samples_passed_report(&mut words, gpu + 0x80);
    macro_dma(&mut words, MME_DMA_READ, gpu + 0x80, 0, 2);
    macro_dma(&mut words, MME_DMA_WRITE, gpu + 0x40, 0, 2);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut bytes = [0xff; 8];
    channel.read(0x40, &mut bytes);
    assert_eq!(bytes, [0; 8]);
    channel.finish();
}

/// A DMA read after an earlier one reads the value of a counter report sent
/// between them: the front does not reuse the earlier read's sync once a
/// record after it may write guest memory.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn macro_dma_reads_see_reports_after_an_earlier_read() {
    let instance = Instance::new(&[], true).unwrap();
    let mut channel = ComputeChannel::new(&instance);
    let gpu = QMD_PAGE as u32;
    channel.memory.write(channel.cpu, &[0xff; 0x100]).unwrap();
    let mut words = Vec::new();
    subchannel_write(&mut words, 0, 0, 0xc797);
    macro_dma(&mut words, MME_DMA_READ, gpu + 0x80, 4, 2);
    samples_passed_report(&mut words, gpu + 0x80);
    macro_dma(&mut words, MME_DMA_READ, gpu + 0x80, 0, 2);
    macro_dma(&mut words, MME_DMA_WRITE, gpu + 0x40, 0, 2);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut bytes = [0xff; 8];
    channel.read(0x40, &mut bytes);
    assert_eq!(bytes, [0; 8]);
    channel.finish();
}

/// A compute macro's `STATE` read sees the compute method before its call,
/// which the front's mirror does not follow: the macro sends the value it
/// reads to the compute class's inline-to-memory data.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn compute_macro_reads_see_the_compute_methods_before_them() {
    use turing::*;
    /// `SET_SHADER_SHARED_MEMORY_WINDOW_A`, a state method.
    const STATE_METHOD: u32 = 0x2a0;
    let instance = Instance::new(&[], true).unwrap();
    let mut channel = ComputeChannel::new(&instance);
    let gpu = QMD_PAGE as u32;
    let mut words = Vec::new();
    // A one-word pitch inline transfer to 0x40, then the state the macro
    // reads.
    for (offset, value) in [
        (0x180, 4),
        (0x184, 1),
        (0x188, 0),
        (0x18c, gpu + 0x40),
        (0x1b0, 1),
        (STATE_METHOD, 0x1234_5678),
    ] {
        subchannel_write(&mut words, 0, offset, value);
    }
    let code = program(&[
        Group {
            alu: [alu(STATE, 0, IMMED, ZERO), NOP],
            imm: [(STATE_METHOD / 4) as u16, 0],
            ..GROUP
        },
        emit(0x1b4, 0),
    ]);
    subchannel_write(&mut words, 0, 0x114, 0);
    words.push((3 << 29) | ((code.len() as u32) << 16) | (0x118 / 4));
    words.extend(&code);
    subchannel_write(&mut words, 0, 0x11c, 0);
    subchannel_write(&mut words, 0, 0x120, 0);
    words.extend([(1 << 29) | (1 << 16) | 0xe00, 0]);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &words)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut bytes = [0; 4];
    channel.read(0x40, &mut bytes);
    assert_eq!(u32::from_le_bytes(bytes), 0x1234_5678);
    channel.finish();
}

/// An indirect dispatch as NVN2 sends it: a shader writes the group counts
/// into the command words of a macro call of their own, one macro keeps them
/// in data RAM and another loads them into an inline QMD. The QMD runs with
/// the counts the shader wrote, which only the GPU holds.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn gpu_written_group_counts_dispatch_their_qmd() {
    use turing::*;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let mut channel = std::thread::scope(|scope| {
        scope
            .spawn(|| ComputeChannel::fetching(&instance, QMD_PAGE, 7, crate::EntryFetch::Dispatch))
            .join()
            .unwrap()
    });
    channel
        .executor
        .start_with(|back| back.renderer().bind_gpu_thread());
    let gpu = QMD_PAGE;
    let (counts, output) = (gpu + 0x5000, gpu + 0x6000);
    // The first shader writes one, the width, over the zero at `counts`.
    let mut one = code::STORE;
    one[4] = 1 << 32 | (one[4] & 0xffff_ffff);
    let (first, bindings) = (store_qmd(gpu), [counts, 16, output, 16]);
    let writes: [(u64, &[u8]); 6] = [
        (0, bytemuck::cast_slice(&first)),
        (0x1000, bytemuck::cast_slice(&one)),
        (0x2000, bytemuck::cast_slice(&bindings[..2])),
        (0x2100, bytemuck::cast_slice(&bindings[2..])),
        (0x3000, bytemuck::cast_slice(&code::STORE)),
        (0x5000, bytemuck::cast_slice(&[0u32, 1, 1])),
    ];
    for (offset, bytes) in writes {
        channel.memory.write(channel.cpu + offset, bytes).unwrap();
    }
    channel
        .memory
        .write(channel.cpu + 0x6000, &[0x5a; 32])
        .unwrap();
    // The second shader stores 0x12345678 at `output`; its QMD's group
    // counts are zero but for the ones the macros load.
    let mut qmd = store_qmd(gpu);
    qmd[12..15].fill(0);
    qmd[32] = (gpu + 0x2100) as u32;
    qmd[48] = (gpu + 0x3000) as u32;
    let keep = [
        Group {
            alu: [
                alu(DWRITE, ZERO, IMMED, LOAD0),
                alu(DWRITE, ZERO, IMMED, LOAD1),
            ],
            imm: [0x20, 0x21],
            ..GROUP
        },
        Group {
            alu: [alu(DWRITE, ZERO, IMMED, LOAD0), NOP],
            imm: [0x22, 0],
            ..GROUP
        },
    ];
    let load = [
        Group {
            alu: [alu(DREAD, 1, IMMED, ZERO), alu(DREAD, 2, IMMED, ZERO)],
            imm: [0x20, 0x21],
            ..GROUP
        },
        Group {
            alu: [alu(DREAD, 3, IMMED, ZERO), NOP],
            imm: [0x22, 0],
            ..GROUP
        },
        emit(0x350, 1),
        emit(0x354, 2),
        emit(0x358, 3),
    ];
    let (keep, load) = (program(&keep), program(&load));
    let compute = |words: &mut Vec<u32>, offset, value| subchannel_write(words, 7, offset, value);
    // The first shader completes before the entry is fetched, as a
    // semaphore acquire before the entry would order it in a game.
    let mut first_dispatch = Vec::new();
    subchannel_write(&mut first_dispatch, 0, 0, 0xc797);
    compute(&mut first_dispatch, 0, 0xc7c0);
    compute(&mut first_dispatch, 0x2b4, (gpu >> 8) as u32);
    compute(&mut first_dispatch, 0x2bc, 2);
    channel
        .runtime
        .enqueue_host_commands(channel.id, &first_dispatch)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut before = Vec::new();
    compute(&mut before, 0x114, 0);
    before.push((3 << 29) | (((keep.len() + load.len()) as u32) << 16) | (7 << 13) | (0x118 / 4));
    before.extend(keep.iter().chain(&load));
    compute(&mut before, 0x11c, 0);
    compute(&mut before, 0x120, 0);
    compute(&mut before, 0x120, keep.len() as u32 / 3);
    compute(&mut before, 0x318, 0);
    compute(&mut before, 0x31c, ((gpu + 0x400) >> 8) as u32);
    before.push((1 << 29) | (12 << 16) | (7 << 13) | (0x320 / 4));
    before.extend(&qmd[..12]);
    // The keeping macro's call: its three words are the next entry.
    before.push((5 << 29) | (3 << 16) | (7 << 13) | 0xe00);
    let mut after = vec![(1 << 29) | (1 << 16) | (7 << 13) | 0xe02, 0];
    after.push((1 << 29) | (49 << 16) | (7 << 13) | (0x35c / 4));
    after.extend(&qmd[15..]);
    // A tracked macro DMA read takes the second shader's store to data RAM,
    // and a DMA write puts it beside.
    macro_dma(&mut after, MME_DMA_READ, output as u32, 0, 1);
    macro_dma(&mut after, MME_DMA_WRITE, output as u32 + 0x10, 0, 1);
    channel
        .runtime
        .submit_gpfifo_with_host(channel.id, &before, &[counts | 3 << 42], &after, 0)
        .unwrap();
    channel
        .executor
        .settle(channel.id, Instant::now() + Duration::from_secs(30));
    let mut stored = [0; 4];
    channel.read(0x6010, &mut stored);
    assert_eq!(u32::from_le_bytes(stored), 0x1234_5678);
    // On a host that dispatches counts from GPU memory, guest memory holds
    // zero for the width: no read of the entry took the shader's write from
    // the GPU. Elsewhere the front reads the entry, which takes it.
    let gpu_counts = crate::compute::dispatches_any_group_counts(
        channel.native.compiler.native_device().unwrap(),
    );
    let mut width = [0xff; 4];
    channel
        .memory
        .retained_owner()
        .device_view()
        .read_untracked(channel.cpu + 0x5000, &mut width)
        .unwrap();
    assert_eq!(u32::from_le_bytes(width), u32::from(!gpu_counts));
    channel.finish();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// Runs 3D methods on a Switch 2 channel that bound the Ampere 3D class and
/// returns the method its admission rejected, with the reason. The
/// syncpoint increment after the methods must not run.
fn rejected_threed_method(
    methods: &[(u32, u32)],
) -> Option<(u32, u32, crate::threed_ampere::Rejection)> {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, _) = common::process(1);
    let (runtime, queue) = GpuRuntime::new();
    let id = runtime
        .open_channel(memory.retained_owner(), crate::EntryFetch::Submission)
        .unwrap();
    let point = runtime.syncpoints().allocate(false).unwrap();
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            NativeEngineSettings {
                architecture: GpuArchitecture::Ampere,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let mut words = Vec::new();
    for &(method, value) in [(0, 0xc797)].iter().chain(methods) {
        words.extend([(1 << 29) | (1 << 16) | (method / 4), value]);
    }
    words.extend([(1 << 29) | (1 << 16) | (0x74 / 4), (point << 8) | 1]);
    runtime.enqueue_host_commands(id, &words).unwrap();
    let error = executor.dispatch_to_failure(Instant::now() + Duration::from_secs(30));
    let ChannelError::Backend(error) = error else {
        panic!("{error:?}");
    };
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error.as_ref());
    let mut rejected = None;
    while let Some(error) = source {
        if let Some(error) = error.downcast_ref::<crate::threed_ampere::AmpereMethodError>() {
            rejected = Some((error.offset, error.value, error.rejection));
        }
        source = error.source();
    }
    assert_eq!(runtime.syncpoints().value(point).unwrap(), 0);
    executor.retire().unwrap();
    native.finish().unwrap();
    drop(instance);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
    rejected
}

/// A Maxwell 3D method that C797 removed fails instead of being stored:
/// `SET_PROGRAM_REGION_B`, whose program region C797 replaces with
/// per-stage addresses.
#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn ampere_threed_rejects_a_removed_method() {
    assert_eq!(
        rejected_threed_method(&[(0x160c, 0x10000)]),
        Some((0x160c, 0x10000, crate::threed_ampere::Rejection::Removed))
    );
}

/// A 3D action jinnxd does not perform fails: `DRAW_AUTO`, the transform
/// feedback draw.
#[test]
#[ignore = "requires Vulkan and Khronos validation"]
fn ampere_threed_rejects_an_unsupported_action() {
    assert_eq!(
        rejected_threed_method(&[(0x123c, 0)]),
        Some((0x123c, 0, crate::threed_ampere::Rejection::Unsupported))
    );
}
