#[path = "../common/mod.rs"]
mod common;
use crate::failure_log;
#[path = "../common/gal.rs"]
mod gal;
use crate::router;
use crate::{ChannelContext, ChannelId, GpuRuntime, MappingKind, NativeEngineExecutor};
use jinnxd_memory::GuestMemory;
use jinnxd_shader::{
    CompilationInput, CompileOptions, ComputeState, ResourceCapture, StageCapture,
    TransformFeedback,
};
use jinnxd_vulkan::{
    Device, Instance,
    compute::{CompileLimits, CompileRejectReason, Priority, ProgramSource},
    fault::ComputeBuildGate,
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
fn method(words: &mut Vec<u32>, subchannel: u32, offset: u32, value: u32) {
    words.extend([
        (1 << 29) | (1 << 16) | (subchannel << 13) | (offset / 4),
        value,
    ]);
}
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn gpfifo_compute_keeps_pending_capture_and_writes_guest_memory() {
    // Run the recorded atomic program through the guest GPFIFO and retain its
    // capture while program admission is pending.
    let record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-instruction-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "atomic-0-unsigned")
            .unwrap();
    let code: Vec<u8> = record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|word| {
            u64::from_str_radix(word.as_str().unwrap(), 16)
                .unwrap()
                .to_le_bytes()
        })
        .collect();
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let (memory, cpu) = common::process(9);
    let owner = memory.retained_owner();
    let (runtime, queue) = GpuRuntime::new_with_counter_ordering(
        crate::synchronization::tests::ordering(Duration::from_secs(3600)),
    );
    let id = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    let context = runtime.channel_context(id).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            0x1000,
            cpu,
            9 * 4096,
            MappingKind::PITCH,
        )
        .unwrap();
    let mut qmd = [0u32; 64];
    qmd[12] = 1;
    qmd[13] = 1 | (1 << 16);
    qmd[18] = 1 << 16;
    qmd[19] = 1 | (1 << 16);
    qmd[20] = 1;
    qmd[29] = 0x3000;
    qmd[30] = 16 << 15;
    memory
        .write(
            cpu,
            &qmd.into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    memory.write(cpu + 0x1000, &code).unwrap();
    let mut cb = [0u8; 16];
    cb[..8].copy_from_slice(&0x4000u64.to_le_bytes());
    cb[8..12].copy_from_slice(&16u32.to_le_bytes());
    memory.write(cpu + 0x2000, &cb).unwrap();
    memory
        .write(
            cpu + 0x3000 - 4,
            &[0xface_cafeu32, 37, 0xdead_beef, 0xbad0_0000, 0xfeed_beef]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    // A distinct existing atomic fixture reads disjoint same-process bindings.
    // Both requests must reach native shader creation while the first is gated.
    let second_record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-instruction-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "atomic-1-unsigned")
            .unwrap();
    let second_code: Vec<u8> = second_record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|word| {
            u64::from_str_radix(word.as_str().unwrap(), 16)
                .unwrap()
                .to_le_bytes()
        })
        .collect();
    let mut second_qmd = qmd;
    second_qmd[29] = 0x8000;
    memory
        .write(
            cpu + 0x5000,
            &second_qmd
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    memory.write(cpu + 0x6000, &second_code).unwrap();
    let mut second_cb = cb;
    second_cb[..8].copy_from_slice(&0x9000u64.to_le_bytes());
    memory.write(cpu + 0x7000, &second_cb).unwrap();
    memory
        .write(
            cpu + 0x8000,
            &[21u32, 0xdead_beef]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let point = runtime.channel_syncpoint(id).unwrap();
    let mut words = Vec::new();
    method(&mut words, 1, 0x2b4, 0x10);
    method(&mut words, 1, 0x160c, 0x2000);
    method(&mut words, 1, 0x2bc, 0);
    method(&mut words, 1, 0x2b4, 0x60);
    method(&mut words, 1, 0x160c, 0x7000);
    method(&mut words, 1, 0x2bc, 0);
    method(&mut words, 0, 0x50, 0);
    method(&mut words, 0, 0x74, (point << 8) | 1);
    let mut executor = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            queue,
            native.take_producer(),
            native.compiler.clone(),
            Default::default(),
        )
        .unwrap(),
    );
    let session = crate::shader_session::ProcessShaderSession::new(
        executor.shared_compiler(),
        Default::default(),
    )
    .unwrap();
    assert_eq!(
        session.status().poll().state,
        crate::shader_session::ShaderSessionState::Ready
    );
    executor
        .executor()
        .register_shader_session(owner.clone(), session)
        .unwrap();
    runtime.enqueue_host_commands(id, &words).unwrap();
    let gate = ComputeBuildGate::arm();
    // Both dispatches are handed to the backend before their programs are
    // created; the backend waits for the first.
    let preparation_deadline = Instant::now() + Duration::from_secs(30);
    std::thread::scope(|scope| {
        let second = scope.spawn(|| gate.wait_entered(2));
        while !second.is_finished() {
            executor.dispatch_calls().unwrap();
            assert!(Instant::now() < preparation_deadline);
            std::thread::yield_now();
        }
        second.join().unwrap();
    });
    let mut untouched = [0; 8];
    memory.read(cpu + 0x8000, &mut untouched).unwrap();
    assert_eq!(
        untouched,
        [21u32, 0xdead_beef]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
            .as_slice()
    );
    let mut replacement = [0u8; 16];
    replacement[..8].copy_from_slice(&0x5000u64.to_le_bytes());
    replacement[8..12].copy_from_slice(&16u32.to_le_bytes());
    memory.write(cpu + 0x4000, &replacement).unwrap();
    runtime
        .map_address_space(
            &context.address_space,
            0x3000,
            cpu + 0x4000,
            4096,
            MappingKind::PITCH,
        )
        .unwrap();
    memory
        .write(
            cpu + 0x1000,
            &[0u64, 0xe300_0000_0007_000f]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    // The later worker can finish first, but the backend still waits for the
    // first program, so the second write remains untouched. The syncpoint
    // increments at its FIFO position.
    gate.release(1);
    executor.dispatch_calls().unwrap();
    memory.read(cpu + 0x8000, &mut untouched).unwrap();
    assert_eq!(u32::from_le_bytes(untouched[..4].try_into().unwrap()), 21);
    gate.release(0);
    drop(gate);
    let deadline = Instant::now() + Duration::from_secs(30);
    executor.dispatch_until(point, 1, deadline);
    router::dispatch_to_idle(&mut executor, deadline);
    assert_eq!(runtime.syncpoints().value(point).unwrap(), 1);
    // Closing the last channel destroys only engine state. The still-registered
    // process keeps its GPU-modified cache content when a new channel binds it.
    runtime.close_channel(id).unwrap();
    router::dispatch_to_idle(&mut executor, Instant::now() + Duration::from_secs(30));
    let reopened = runtime
        .open_channel(owner.clone(), crate::EntryFetch::Submission)
        .unwrap();
    runtime
        .bind_address_space(reopened, context.address_space.clone())
        .unwrap();
    let mut barrier_words = Vec::new();
    method(&mut barrier_words, 0, 0x50, 0);
    runtime
        .enqueue_host_commands(reopened, &barrier_words)
        .unwrap();
    loop {
        executor.dispatch_calls().unwrap();
        if !executor
            .runtime()
            .wait_for_commands(std::time::Duration::ZERO)
        {
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    let bytes = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut bytes = [0; 20];
            owner.cpu_view().read(cpu + 0x3000 - 4, &mut bytes).unwrap();
            let mut second = [0; 8];
            owner.cpu_view().read(cpu + 0x8000, &mut second).unwrap();
            (bytes, second)
        });
        while !reader.is_finished() {
            executor.dispatch_calls().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        reader.join().unwrap()
    });
    assert_eq!(
        bytes
            .1
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>(),
        [1, 21]
    );
    let actual: Vec<u32> = bytes
        .0
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(actual, [0xface_cafe, 38, 37, 0xbad0_0000, 0xfeed_beef]);
    let mut untouched = [0; 16];
    memory.read(cpu + 0x4000, &mut untouched).unwrap();
    assert_eq!(untouched, replacement);
    // A report the host cannot count writes its fixed value in order with a
    // null cache marker, and the syncpoint increment after it is not held.
    let reopened_context = runtime.channel_context(reopened).unwrap();
    let held_point = runtime.channel_syncpoint(reopened).unwrap();
    let before_value = runtime.syncpoints().value(held_point).unwrap();
    let mut unsupported = Vec::new();
    for (offset, value) in [
        (0x1b00, 0),
        (0x1b04, 0x1000),
        (0x1b08, 0xabcdef),
        (0x1b0c, (1 << 23) | 2),
    ] {
        method(&mut unsupported, 0, offset, value);
    }
    method(&mut unsupported, 0, 0x74, (held_point << 8) | 1);
    runtime
        .enqueue_host_commands(reopened, &unsupported)
        .unwrap();
    // A held increment would wait for a report that never completes.
    executor.dispatch_until(
        held_point,
        before_value + 1,
        Instant::now() + Duration::from_secs(30),
    );
    assert_eq!(
        runtime.syncpoints().value(held_point).unwrap(),
        before_value + 1
    );
    let mut after_report = [0; 8];
    memory.read(cpu, &mut after_report).unwrap();
    assert_eq!(
        u64::from_le_bytes(after_report),
        crate::report_semaphore::UNCOUNTED_VALUE
    );
    let [event] = reopened_context
        .reports
        .events_at(&reopened_context.current_address_space(), [0x1000]);
    assert!(!event.is_some_and(|event| event.pending()));
    drop(reopened_context);
    runtime.close_channel(reopened).unwrap();
    executor.dispatch_calls().unwrap();
    // Shared callers may outlive the router. The renderer's owner closes the
    // shared compiler after retirement; that must join workers and close
    // their admission without requiring unique ownership of the Arc.
    let retained_compiler = executor.shared_compiler();
    executor.retire().unwrap();
    retained_compiler.shutdown_shared();
    let words: Vec<u64> = code
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let resources = ResourceCapture::capture(
        0,
        false,
        &[None; 18],
        0,
        0,
        &[],
        TransformFeedback::Disabled,
    )
    .unwrap();
    let state = ComputeState {
        local_size: [1; 3],
        local_memory_bytes: 0,
        shared_memory_bytes: 0,
    };
    let input = CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &words,
            &[],
            state,
            resources,
        )
        .unwrap(),
        retained_compiler
            .native_device()
            .unwrap()
            .capabilities()
            .shader_host(),
        retained_compiler.native_device().unwrap().binding_policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap();
    let rejected = retained_compiler
        .try_prepare_program(ProgramSource::guest(input).unwrap(), Priority::Demand)
        .unwrap_err();
    assert_eq!(rejected.reason, CompileRejectReason::Closed);
    drop(retained_compiler);
    drop((context, runtime, native, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
/// A channel with the atomic fixture: its QMD at GPU 0x1000 launches the code
/// at GPU 0x2000, which increments the word at GPU 0x4000 and stores the old
/// value at 0x4004 (the storage descriptor is in the constant buffer at GPU
/// 0x3000). Tests place other QMDs at GPU 0x6000 and other code from GPU
/// 0x7000. GPU addresses map to CPU + address - 0x1000.
struct ComputeFixture {
    instance: Arc<Instance>,
    log: jinnxd_vulkan::ValidationLog,
    native: gal::Native,
    memory: common::ProcessMemory,
    cpu: u64,
    owner: jinnxd_kernel::RetainedProcessMemory,
    runtime: GpuRuntime,
    id: ChannelId,
    context: ChannelContext,
    executor: router::Gpu,
    point: u32,
    deadline: Instant,
    /// The working QMD.
    qmd: [u32; 64],
    /// The atomic program.
    code: Vec<u8>,
    /// The device's largest compute local size in X.
    max_local_x: u32,
}
const COMPUTE_PAGES: u64 = 32;
impl ComputeFixture {
    fn new(limits: CompileLimits) -> Self {
        let record: serde_json::Value =
            include_str!("../../../../tests/fixtures/shader-instruction-spirv.jsonl")
                .lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .find(|record| record["input"]["id"] == "atomic-0-unsigned")
                .unwrap();
        let code: Vec<u8> = record["input"]["words"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|word| {
                u64::from_str_radix(word.as_str().unwrap(), 16)
                    .unwrap()
                    .to_le_bytes()
            })
            .collect();
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let max_local_x = device.limits().max_compute_work_group_size[0];
        let mut native = gal::Native::with_limits(device, queue, limits);
        let (memory, cpu) = common::process(COMPUTE_PAGES);
        let owner = memory.retained_owner();
        let (runtime, queue) = GpuRuntime::new();
        let id = runtime
            .open_channel(owner.clone(), crate::EntryFetch::Submission)
            .unwrap();
        let context = runtime.channel_context(id).unwrap();
        runtime
            .map_address_space(
                &context.address_space,
                0x1000,
                cpu,
                COMPUTE_PAGES * 4096,
                MappingKind::PITCH,
            )
            .unwrap();
        let mut qmd = [0u32; 64];
        qmd[12] = 1;
        qmd[13] = 1 | (1 << 16);
        qmd[18] = 1 << 16;
        qmd[19] = 1 | (1 << 16);
        qmd[20] = 1;
        qmd[29] = 0x3000;
        qmd[30] = 16 << 15;
        let point = runtime.channel_syncpoint(id).unwrap();
        let executor = router::Gpu::new(
            NativeEngineExecutor::new_with_settings(
                queue,
                native.take_producer(),
                native.compiler.clone(),
                Default::default(),
            )
            .unwrap(),
        );
        let fixture = Self {
            instance,
            log,
            native,
            memory,
            cpu,
            owner,
            runtime,
            id,
            context,
            executor,
            point,
            deadline: Instant::now() + Duration::from_secs(30),
            qmd,
            code,
            max_local_x,
        };
        fixture.write_qmd(0x1000, &qmd);
        fixture.write(0x2000, &fixture.code);
        let mut cb = [0u8; 16];
        cb[..8].copy_from_slice(&0x4000u64.to_le_bytes());
        cb[8..12].copy_from_slice(&16u32.to_le_bytes());
        fixture.write(0x3000, &cb);
        fixture.write(0x4000, &37u32.to_le_bytes());
        fixture
    }
    fn write(&self, gpu: u64, bytes: &[u8]) {
        self.memory.write(self.cpu + gpu - 0x1000, bytes).unwrap();
    }
    fn write_qmd(&self, gpu: u64, qmd: &[u32; 64]) {
        let bytes: Vec<u8> = qmd.iter().copied().flat_map(u32::to_le_bytes).collect();
        self.write(gpu, &bytes);
    }
    /// Queue the FIFO idle barrier to order consecutive compute dispatches.
    fn wait_for_idle(&self) {
        let mut words = Vec::new();
        method(&mut words, 0, 0x110, 0);
        self.runtime.enqueue_host_commands(self.id, &words).unwrap();
    }
    fn launch(&self, qmd: u64, code: u64) {
        let mut words = Vec::new();
        method(&mut words, 1, 0x2b4, (qmd >> 8) as u32);
        method(&mut words, 1, 0x160c, code as u32);
        method(&mut words, 1, 0x2bc, 0);
        self.runtime.enqueue_host_commands(self.id, &words).unwrap();
    }
    /// Run the FIFO to idle. A failed program must not end GPU processing.
    fn drain(&mut self) {
        self.executor.settle(self.id, self.deadline);
    }
    fn signal(&mut self) -> u32 {
        let mut words = Vec::new();
        method(&mut words, 0, 0x50, 0);
        method(&mut words, 0, 0x74, (self.point << 8) | 1);
        let target = self.runtime.syncpoints().value(self.point).unwrap() + 1;
        self.runtime.enqueue_host_commands(self.id, &words).unwrap();
        self.executor
            .dispatch_until(self.point, target, self.deadline);
        self.runtime.syncpoints().value(self.point).unwrap()
    }
    /// A guest CPU read of GPU-mapped bytes. Its tracking flushes pending GPU
    /// writes, so the executor runs while the reader waits.
    fn guest_bytes<const N: usize>(&mut self, gpu: u64) -> [u8; N] {
        let (owner, cpu, deadline) = (self.owner.clone(), self.cpu, self.deadline);
        let executor = &mut self.executor;
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let mut bytes = [0; N];
                owner
                    .cpu_view()
                    .read(cpu + gpu - 0x1000, &mut bytes)
                    .unwrap();
                bytes
            });
            while !reader.is_finished() {
                executor.dispatch_calls().unwrap();
                assert!(Instant::now() < deadline, "tracked read stayed pending");
                std::thread::yield_now();
            }
            reader.join().unwrap()
        })
    }
    /// The atomic program's counter and returned old value.
    fn storage(&mut self) -> [u32; 2] {
        let (owner, cpu, deadline) = (self.owner.clone(), self.cpu, self.deadline);
        let executor = &mut self.executor;
        let bytes = std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let mut bytes = [0; 8];
                owner.cpu_view().read(cpu + 0x3000, &mut bytes).unwrap();
                bytes
            });
            while !reader.is_finished() {
                executor.dispatch_calls().unwrap();
                assert!(Instant::now() < deadline, "tracked read stayed pending");
                std::thread::yield_now();
            }
            reader.join().unwrap()
        });
        std::array::from_fn(|index| {
            u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
        })
    }
    fn finish(mut self) {
        self.runtime.close_channel(self.id).unwrap();
        self.executor.dispatch_calls().unwrap();
        self.executor.retire().unwrap();
        drop((self.context, self.runtime, self.native, self.memory));
        drop(self.instance);
        assert!(self.log.messages().is_empty(), "{:?}", self.log.messages());
    }
}
/// Pending native programs stay out of the disk cache; GPU processing
/// publishes the created program.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn compute_cache_waits_for_native_program_creation() {
    use crate::shader_session::{ProcessShaderSession, ShaderCacheNamespace, ShaderSessionOptions};
    let mut f = ComputeFixture::new(CompileLimits::default());
    let directory = std::env::temp_dir().join(format!("jdx-program-save-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let session = ProcessShaderSession::new(
        f.executor.shared_compiler(),
        ShaderSessionOptions {
            namespace: Some(ShaderCacheNamespace::program(1)),
            cache_directory: Some(directory.clone()),
            prewarm_disk: false,
            ..Default::default()
        },
    )
    .unwrap();
    let cache = session.cache_handle().unwrap();
    f.executor
        .executor()
        .register_shader_session(f.owner.clone(), session)
        .unwrap();
    let saved = |cache: &jinnxd_vulkan::compute::ShaderCacheHandle| {
        cache.flush().unwrap();
        cache.cached_programs_while(Some, || true).count()
    };
    let gate = ComputeBuildGate::arm();
    f.launch(0x1000, 0x2000);
    let deadline = f.deadline;
    std::thread::scope(|scope| {
        let entered = scope.spawn(|| gate.wait_entered(1));
        while !entered.is_finished() {
            f.executor.dispatch_calls().unwrap();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        entered.join().unwrap();
    });
    f.executor.dispatch_calls().unwrap();
    assert_eq!(saved(&cache), 0, "the program is still being created");
    gate.release(0);
    drop(gate);
    assert_eq!(f.signal(), 1);
    while saved(&cache) == 0 {
        f.executor.dispatch_calls().unwrap();
        assert!(
            Instant::now() < deadline,
            "the created program was not saved"
        );
        std::thread::yield_now();
    }
    assert_eq!(saved(&cache), 1);
    f.finish();
    std::fs::remove_dir_all(directory).unwrap();
}
/// A failed compute program skips its dispatch without ending GPU processing.
/// Later dispatches and the FIFO syncpoint run in order; relaunching the failed
/// program does not translate it again.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn failed_compute_skips_dispatch_and_later_work_runs() {
    failed_compute_then_valid(0x7000, 0x2000);
}

/// Only the scheduling word fits in the initial capture; the failed and valid
/// programs differ in the additional words requested by discovery.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn a_failed_compute_prefix_does_not_skip_a_valid_suffix() {
    failed_compute_then_valid(0x7ff8, 0x8ff8);
}

fn failed_compute_then_valid(failed_address: u64, working_address: u64) {
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    // KIL in a compute program: discard outside the fragment stage, which the
    // host cannot build.
    let failing: Vec<u8> = [0, 0xe330_0000_0007_000f, 0xe300_0000_0007_000fu64, 0]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    fixture.write(failed_address, &failing);
    fixture.write(working_address, &fixture.code);
    fixture.write_qmd(0x6000, &fixture.qmd);
    fixture.launch(0x6000, failed_address);
    fixture.launch(0x1000, working_address);
    assert_eq!(fixture.signal(), 1);
    // Live failure lookup must also hit at the original short address.
    fixture.launch(0x6000, failed_address);
    assert_eq!(fixture.signal(), 2);
    // Only the working dispatch ran: one increment, returning the old value.
    assert_eq!(fixture.storage(), [38, 37]);
    if failed_address & 0xfff == 0xff8 {
        fixture.write(0x7000, &failing);
        fixture.launch(0x6000, 0x7000);
        assert_eq!(fixture.signal(), 3);
        assert_eq!(fixture.storage(), [38, 37]);
    }
    fixture.finish();
}
/// When the host cannot build a program whose local size exceeds device limits,
/// the dispatch is skipped and logged once. A relaunch uses the failure record,
/// and the working dispatch of the same code runs.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn a_local_size_outside_the_device_limits_skips_its_dispatch() {
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    let oversized = fixture.max_local_x + 1;
    assert!(oversized < 1 << 16, "the QMD holds 16-bit local sizes");
    let mut qmd = fixture.qmd;
    qmd[18] = oversized << 16;
    fixture.write_qmd(0x6000, &qmd);
    let logged = failure_log::events();
    fixture.launch(0x6000, 0x2000);
    fixture.launch(0x1000, 0x2000);
    assert_eq!(fixture.signal(), 1);
    let failures = failure_log::since(&logged);
    assert_eq!(failures.len(), 1, "{failures:?}");
    fixture.launch(0x6000, 0x2000);
    assert_eq!(fixture.signal(), 2);
    assert_eq!(fixture.storage(), [38, 37]);
    assert_eq!(failure_log::since(&logged).len(), 1);
    fixture.finish();
}
/// Canonical shader input excludes the unqueried constant buffer 1 prefix.
/// Both bound lengths therefore use one canonical translated program.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn an_unused_cb1_prefix_keeps_the_canonical_program() {
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    let (mut large, mut small) = (fixture.qmd, fixture.qmd);
    for (qmd, size) in [(&mut large, 0x10000), (&mut small, 16)] {
        qmd[20] |= 1 << 1;
        qmd[31] = 0x10000;
        qmd[32] = size << 15;
    }
    fixture.write_qmd(0x6000, &large);
    fixture.write_qmd(0x5000, &small);
    let logged = failure_log::events();
    fixture.launch(0x6000, 0x2000);
    fixture.wait_for_idle();
    fixture.launch(0x5000, 0x2000);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(fixture.storage(), [39, 38]);
    fixture.launch(0x6000, 0x2000);
    assert_eq!(fixture.signal(), 2);
    assert_eq!(fixture.storage(), [40, 39]);
    assert_eq!(failure_log::since(&logged), Vec::<String>::new());
    fixture.finish();
}

/// A texture handle read from an unbound constant buffer is zero.
/// The program builds, samples texture 0, and lets later work run.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn a_texture_handle_from_an_unbound_constant_buffer_reads_zero() {
    let record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-texture-advanced-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "advanced-sample-offset-constant")
            .unwrap();
    let code: Vec<u8> = record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|word| {
            u64::from_str_radix(word.as_str().unwrap(), 16)
                .unwrap()
                .to_le_bytes()
        })
        .collect();
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    fixture.write(0x7000, &code);
    fixture.write_qmd(0x6000, &fixture.qmd);
    // A one-entry texture pool at GPU 0x8000 describing a 1x1 RGBA8 texture
    // at GPU 0x9000, and a one-entry sampler pool at GPU 0x8800.
    let tic: Vec<u8> = [
        0x24908 | (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28),
        0x9000u32,
        2 << 21,
        1,
        1 << 23,
        1 << 31,
        0,
        0,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    fixture.write(0x8000, &tic);
    fixture.write(0x9000, &[1, 2, 3, 4]);
    let mut words = Vec::new();
    for (offset, value) in [
        (0x1574, 0),
        (0x1578, 0x8000),
        (0x157c, 0),
        (0x155c, 0),
        (0x1560, 0x8800),
        (0x1564, 0),
        // Texture handles are read from constant buffer 5, which no launch
        // binds.
        (0x2608, 5),
    ] {
        method(&mut words, 1, offset, value);
    }
    fixture
        .runtime
        .enqueue_host_commands(fixture.id, &words)
        .unwrap();
    let logged = failure_log::events();
    fixture.launch(0x6000, 0x7000);
    fixture.launch(0x1000, 0x2000);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(failure_log::since(&logged), Vec::<String>::new());
    fixture.finish();
}

/// A filtered sample fails with a buffer descriptor. Changing only the
/// descriptor type must allow the same program to write its sampled value.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn compute_rechecks_descriptor_after_specialization_failure() {
    let record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-texture-advanced-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "advanced-sample-offset-constant")
            .unwrap();
    let code: Vec<u8> = record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|word| {
            u64::from_str_radix(word.as_str().unwrap(), 16)
                .unwrap()
                .to_le_bytes()
        })
        .collect();
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    fixture.write(0x7000, &code);
    fixture.write_qmd(0x6000, &fixture.qmd);
    // A one-entry texture pool at GPU 0x8000 describing a 1x1 RGBA8 texture
    // at GPU 0x9000, and a one-entry sampler pool at GPU 0x8800.
    let tic: Vec<u8> = [
        0x24908 | (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28),
        0x9000u32,
        2 << 21,
        1,
        6 << 23,
        1 << 31,
        0,
        0,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    fixture.write(0x8000, &tic);
    fixture.write(0x9000, &[255, 0, 0, 255]);
    let mut words = Vec::new();
    for (offset, value) in [
        (0x1574, 0),
        (0x1578, 0x8000),
        (0x157c, 0),
        (0x155c, 0),
        (0x1560, 0x8800),
        (0x1564, 0),
        // Texture handles are read from constant buffer 5, which no launch
        // binds.
        (0x2608, 5),
    ] {
        method(&mut words, 1, offset, value);
    }
    fixture
        .runtime
        .enqueue_host_commands(fixture.id, &words)
        .unwrap();
    let logged = failure_log::events();
    fixture.launch(0x6000, 0x7000);
    fixture.drain();
    assert_eq!(fixture.storage(), [37, 0]);
    let messages = failure_log::since(&logged);
    assert_eq!(messages.len(), 1, "{messages:?}");
    fixture.launch(0x6000, 0x7000);
    fixture.drain();
    assert_eq!(failure_log::since(&logged).len(), 1);
    // The same handle now resolves to a sampled 2D texture.
    fixture.write(0x8010, &(1u32 << 23).to_le_bytes());
    fixture.launch(0x6000, 0x7000);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(fixture.storage(), [1f32.to_bits(), 0]);
    assert_eq!(failure_log::since(&logged).len(), 1);
    fixture.finish();
}

/// A launch of the program the previous launch ran keeps that launch's
/// texture bindings. A texture pool write that points the handle at other
/// texture memory must still reach the second launch.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn a_repeated_launch_reads_a_rewritten_texture_pool() {
    let record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-texture-advanced-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "advanced-sample-offset-constant")
            .unwrap();
    let code: Vec<u8> = record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|word| {
            u64::from_str_radix(word.as_str().unwrap(), 16)
                .unwrap()
                .to_le_bytes()
        })
        .collect();
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    fixture.write(0x7000, &code);
    fixture.write_qmd(0x6000, &fixture.qmd);
    // A one-entry texture pool at GPU 0x8000 describing a 1x1 RGBA8 2D
    // texture at GPU 0x9000, and a one-entry sampler pool at GPU 0x8800.
    let tic = |address: u32| -> Vec<u8> {
        [
            0x24908 | (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28),
            address,
            2 << 21,
            1,
            1 << 23,
            1 << 31,
            0,
            0,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
    };
    fixture.write(0x8000, &tic(0x9000));
    fixture.write(0x9000, &[255, 0, 0, 255]);
    fixture.write(0xa000, &[0, 0, 0, 255]);
    let mut words = Vec::new();
    for (offset, value) in [
        (0x1574, 0),
        (0x1578, 0x8000),
        (0x157c, 0),
        (0x155c, 0),
        (0x1560, 0x8800),
        (0x1564, 0),
        (0x2608, 5),
    ] {
        method(&mut words, 1, offset, value);
    }
    fixture
        .runtime
        .enqueue_host_commands(fixture.id, &words)
        .unwrap();
    fixture.launch(0x6000, 0x7000);
    fixture.drain();
    assert_eq!(fixture.storage(), [1f32.to_bits(), 0]);
    fixture.write(0x8000, &tic(0xa000));
    fixture.launch(0x6000, 0x7000);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(fixture.storage(), [0, 0]);
    fixture.finish();
}

/// An unbound indexed handle buffer has length zero; translation
/// admits its minimum two entries and the launch writes its default result.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn an_unbound_indexed_handle_buffer_compiles_and_runs() {
    let record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-texture-indexed-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "indexed-cb-fetch")
            .unwrap();
    let code: Vec<u8> = record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|word| {
            u64::from_str_radix(word.as_str().unwrap(), 16)
                .unwrap()
                .to_le_bytes()
        })
        .collect();
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    fixture.write(0x7000, &code);
    let logged = failure_log::events();
    fixture.launch(0x1000, 0x7000);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(fixture.storage()[0], 0);
    fixture.launch(0x1000, 0x7000);
    assert_eq!(fixture.signal(), 2);
    assert_eq!(fixture.storage()[0], 0);
    assert!(failure_log::since(&logged).is_empty());
    fixture.finish();
}

/// Bound indexed handles produce the default result for zero and nonzero values.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn indexed_handle_arrays_accept_zero_and_nonzero_handles() {
    let record: serde_json::Value =
        include_str!("../../../../tests/fixtures/shader-texture-indexed-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "indexed-cb-fetch")
            .unwrap();
    let code: Vec<u8> = record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|word| {
            u64::from_str_radix(word.as_str().unwrap(), 16)
                .unwrap()
                .to_le_bytes()
        })
        .collect();
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    fixture.write(0x7000, &code);
    let mut methods = Vec::new();
    method(&mut methods, 1, 0x2608, 2);
    fixture
        .runtime
        .enqueue_host_commands(fixture.id, &methods)
        .unwrap();
    let mut qmd = fixture.qmd;
    qmd[20] |= 1 << 2;
    qmd[33] = 0xa000;
    qmd[34] = 64 << 15;
    fixture.write_qmd(0x6000, &qmd);
    for handle in [16u32, 0] {
        fixture.write(0xa000, &handle.to_le_bytes());
        fixture.launch(0x6000, 0x7000);
        fixture.signal();
        assert_eq!(fixture.storage()[0], 0);
    }
    fixture.finish();
}

/// Admission reads local size before discovery, including page-crossing code.
/// CB1 payload changes must not make another failed record or log.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn page_crossing_admission_ignores_unqueried_cb1_words() {
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    fixture.write(0x8ff8, &fixture.code);
    for (iteration, local_x) in [0, fixture.max_local_x + 1].into_iter().enumerate() {
        let mut qmd = fixture.qmd;
        qmd[18] = local_x << 16;
        qmd[20] |= 1 << 1;
        qmd[31] = 0xa000;
        qmd[32] = 64 << 15;
        fixture.write_qmd(0x6000, &qmd);
        let logged = failure_log::events();
        fixture.launch(0x6000, 0x8ff8);
        assert_eq!(fixture.signal(), iteration as u32 * 2 + 1);
        for value in [7u32, 9] {
            fixture.write(0xa000, &value.to_le_bytes());
            fixture.launch(0x6000, 0x8ff8);
            fixture.drain();
        }
        let messages = failure_log::since(&logged);
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert_eq!(fixture.signal(), iteration as u32 * 2 + 2);
    }
    assert_eq!(fixture.storage(), [37, 0]);
    fixture.finish();
}

/// Discovery errors must compare the failed code, even without a discovered
/// code size. A valid program with the same launch state still runs.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn a_discovery_failure_does_not_skip_distinct_compute_code() {
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    fixture.write(
        0x7000,
        &[0u64, 0xe240_0000_0017_000f]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>(),
    );
    let logged = failure_log::events();
    fixture.launch(0x1000, 0x7000);
    fixture.drain();
    fixture.launch(0x1000, 0x7000);
    fixture.drain();
    fixture.launch(0x1000, 0x2000);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(fixture.storage(), [38, 37]);
    fixture.finish();
    // Ticket completion precedes worker logging. Teardown joins the compiler
    // workers, so all failure messages are available at this boundary.
    let messages = failure_log::since(&logged);
    assert_eq!(messages.len(), 1, "{messages:?}");
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn split_compute_code_reuses_discovery_and_tracks_changes() {
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    fixture.write(0x8ff8, &fixture.code);
    fixture.launch(0x1000, 0x8ff8);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(fixture.storage(), [38, 37]);
    fixture.launch(0x1000, 0x8ff8);
    assert_eq!(fixture.signal(), 2);
    assert_eq!(fixture.storage(), [39, 38]);

    let mut changed = fixture.code.clone();
    let original = u64::from_le_bytes(changed[16..24].try_into().unwrap());
    let immediate = |value: u64| (original & !(u64::from(u32::MAX) << 20)) | (value << 20);
    changed[16..24].copy_from_slice(&immediate(7).to_le_bytes());
    fixture.write(0x8ff8, &changed);
    fixture.launch(0x1000, 0x8ff8);
    assert_eq!(fixture.signal(), 3);
    assert_eq!(fixture.storage(), [46, 39]);
    changed[16..24].copy_from_slice(&immediate(3).to_le_bytes());
    fixture
        .memory
        .write(fixture.cpu + 0x14000, &changed[8..])
        .unwrap();
    fixture
        .runtime
        .map_address_space(
            &fixture.context.address_space,
            0x9000,
            fixture.cpu + 0x14000,
            4096,
            MappingKind::PITCH,
        )
        .unwrap();
    fixture.launch(0x1000, 0x8ff8);
    assert_eq!(fixture.signal(), 4);
    assert_eq!(fixture.storage(), [49, 46]);
    fixture.finish();
}

/// A guest read flushes GPU-written code before the next program lookup.
fn gpu_code_write(code: u64) {
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    fixture.write(code, &fixture.code);
    fixture.launch(0x1000, code);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(fixture.storage(), [38, 37]);

    // The atomic program at 0x2000 increments the low half of the third code
    // word and stores the old value over its high half.
    let mut writer_qmd = fixture.qmd;
    writer_qmd[29] = 0x5000;
    fixture.write_qmd(0x6000, &writer_qmd);
    let mut writer_cb = [0; 16];
    writer_cb[..8].copy_from_slice(&(code + 16).to_le_bytes());
    writer_cb[8..12].copy_from_slice(&16u32.to_le_bytes());
    fixture.write(0x5000, &writer_cb);
    fixture.launch(0x6000, 0x2000);
    assert_eq!(fixture.signal(), 2);
    // The guest read flushes the GPU write before program lookup.
    let written: [u8; 8] = fixture.guest_bytes(code + 16);
    assert_ne!(written, fixture.code[16..24]);
    fixture.launch(0x1000, code);
    assert_eq!(fixture.signal(), 3);
    assert_eq!(fixture.storage(), [38, 37], "the old native program ran");
    fixture.write(code, &fixture.code);
    fixture.launch(0x1000, code);
    assert_eq!(fixture.signal(), 4);
    assert_eq!(fixture.storage(), [39, 38]);
    fixture.finish();
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn flushed_gpu_writes_to_initial_code_retire_its_snapshot() {
    gpu_code_write(0xa000);
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn flushed_gpu_code_writes_retire_retained_snapshots() {
    gpu_code_write(0x8ff8);
}

/// With a 64 KiB constant buffer 1 starting on the last mapped page, capture
/// snapshots only the mapped prefix. The program reads only mapped words
/// and the launch runs.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn compute_launch_reads_mapped_cb1_prefix() {
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    let last_page = 0x1000 + COMPUTE_PAGES * 4096 - 4096;
    let mut qmd = fixture.qmd;
    qmd[20] |= 1 << 1;
    qmd[31] = last_page as u32;
    qmd[32] = (0x10000 << 15) | (last_page >> 32) as u32;
    fixture.write_qmd(0x6000, &qmd);
    fixture.launch(0x6000, 0x2000);
    assert_eq!(fixture.signal(), 1);
    // The program at 0x2000 ran (it stores 38, as in the discovery tests).
    assert_eq!(fixture.storage()[0], 38);
    fixture.finish();
}

#[path = "../../../jinnxd-shader/tests/common/compute_inputs.rs"]
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
mod compute_inputs;

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn live_unbound_cb1_fails_channel() {
    let mut fixture = ComputeFixture::new(CompileLimits::default());
    let code: Vec<_> = compute_inputs::WORDS
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    fixture.write(0x7000, &code);
    // Default QMD binds only CB0. CB1 discovery must preserve the fatal access.
    fixture.launch(0x1000, 0x7000);
    let error = fixture.executor.dispatch_to_failure(fixture.deadline);
    let crate::ChannelError::Backend(error) = error else {
        panic!("expected a fatal engine error: {error:?}");
    };
    let mut chain = std::iter::successors(
        Some(error.as_ref() as &(dyn std::error::Error + 'static)),
        |error| error.source(),
    );
    let Some(crate::ThreedError::Backend(error)) =
        chain.find_map(|error| error.downcast_ref::<crate::ThreedError>())
    else {
        panic!("expected the engine's typed access error");
    };
    assert!(matches!(
        error.downcast_ref::<crate::shader_capture::ShaderCaptureError>(),
        Some(crate::shader_capture::ShaderCaptureError::Invalid(_))
    ));
    // Nothing was submitted; this guard must not poll the failed channel.
    let mut bytes = [0; 8];
    fixture
        .owner
        .device_view()
        .read_untracked(fixture.cpu + 0x3000, &mut bytes)
        .unwrap();
    assert_eq!(
        bytes,
        [37u32, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
            .as_slice()
    );
    fixture.runtime.close_channel(fixture.id).unwrap();
    let _ = fixture.executor.dispatch_calls();
    fixture.executor.retire().unwrap();
    assert!(
        fixture.log.messages().is_empty(),
        "{:?}",
        fixture.log.messages()
    );
}

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn busy_workers_keep_captured_code_despite_later_writes() {
    use jinnxd_vulkan::compute::{ProgramSource, ProgramStatus};
    let mut fixture = ComputeFixture::new(CompileLimits {
        workers: 1,
        ..Default::default()
    });
    let compiler = fixture.executor.shared_compiler();
    let host = compiler
        .native_device()
        .unwrap()
        .capabilities()
        .shader_host();
    let gate = ComputeBuildGate::arm();
    // Native creation occupies the only compiler worker. The dispatch captures
    // its program and hands it to the renderer while that worker is held.
    let blocker = compiler
        .try_prepare_program(
            ProgramSource::guest(compute_inputs::cb1_program(
                &compute_inputs::cb1_bytes(),
                host,
                compiler.native_device().unwrap().binding_policy(),
            ))
            .unwrap(),
            Priority::Demand,
        )
        .unwrap();
    gate.wait_entered(1);
    fixture.launch(0x1000, 0x2000);
    // The FIFO does not wait for the program: the dispatch is handed to the
    // backend before the program is created.
    fixture.drain();
    let mut changed = fixture.code.clone();
    let original = u64::from_le_bytes(changed[16..24].try_into().unwrap());
    changed[16..24]
        .copy_from_slice(&((original & !(u64::from(u32::MAX) << 20)) | (7 << 20)).to_le_bytes());
    fixture.write(0x2000, &changed);
    drop(gate);
    assert_eq!(fixture.signal(), 1);
    assert_eq!(
        fixture.storage(),
        [38, 37],
        "the held issue owns its captured add-one program"
    );
    assert!(matches!(blocker.poll(), ProgramStatus::Ready(_)));
    fixture.launch(0x1000, 0x2000);
    assert_eq!(fixture.signal(), 2);
    assert_eq!(
        fixture.storage(),
        [45, 38],
        "the later issue sees the preceding add-seven code write"
    );
    drop((blocker, compiler));
    fixture.finish();
}

/// Host-driver programs save into the process's shader disk cache rather than
/// the compiler's default renderer cache, and a restarted session hits the
/// preloaded entry without retranslating.
#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn host_driver_program_persists_to_process_shader_cache() {
    use crate::{
        HostDriverContext, HostDriverError, HostDriverExecutor, TextureInfo,
        shader_session::{ProcessShaderSession, ShaderCacheNamespace, ShaderSessionOptions},
    };
    use jinnxd_shader::{
        QueryResult, StageInputQueries, TextureComparison, TextureKey, TextureState,
    };
    use jinnxd_vulkan::compute::{ShaderCacheConfig, ShaderCacheHandle};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct CountingQueries {
        code: Vec<u64>,
        cb1: Vec<u32>,
        calls: Arc<AtomicUsize>,
    }
    impl StageInputQueries for CountingQueries {
        type AccessError = std::convert::Infallible;
        fn code_word(&self, byte_offset: u64) -> QueryResult<u64, Self::AccessError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.code[(byte_offset / 8) as usize])
        }
        fn cb1_word(&self, byte_offset: u32) -> QueryResult<u32, Self::AccessError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.cb1[(byte_offset / 4) as usize])
        }
        fn complete_code(&self, byte_extent: u64) -> QueryResult<Arc<[u64]>, Self::AccessError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(Arc::from(&self.code[..(byte_extent / 8) as usize]))
        }
        fn constant_buffer_word(
            &self,
            _: u16,
            _: u32,
        ) -> QueryResult<Option<u32>, Self::AccessError> {
            Ok(None)
        }
        fn texture(&self, _: TextureKey) -> QueryResult<TextureState, Self::AccessError> {
            unreachable!("compute test has no textures")
        }
        fn texture_comparison(
            &self,
            _: TextureKey,
        ) -> QueryResult<Option<TextureComparison>, Self::AccessError> {
            unreachable!("compute test has no textures")
        }
        fn constant_buffer_array_length(&self, _: u32) -> QueryResult<u32, Self::AccessError> {
            Ok(0)
        }
        fn texture_pool_length(&self) -> u32 {
            0
        }
        fn sampler_pool_length(&self) -> u32 {
            0
        }
        fn constant_buffer_use(&self) -> u32 {
            0
        }
        fn unaligned_storage_buffers(&self) -> bool {
            false
        }
        fn transform_feedback(&self) -> &TransformFeedback {
            &TransformFeedback::Disabled
        }
    }

    struct ProgramDriver {
        done: Arc<AtomicBool>,
        calls: Arc<AtomicUsize>,
    }
    impl HostDriverExecutor for ProgramDriver {
        fn run(
            &mut self,
            context: &mut HostDriverContext<'_>,
        ) -> Result<Option<jinnxd_common::host_time::HostInstant>, HostDriverError> {
            if self.done.load(Ordering::Acquire) {
                return Ok(None);
            }
            let device = context.gal().device();
            let input = compute_inputs::cb1_program(
                &compute_inputs::cb1_bytes(),
                device.capabilities().shader_host(),
                device.binding_policy(),
            );
            let cb1_bytes = compute_inputs::cb1_bytes();
            let cb1 = cb1_bytes
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            let queries = CountingQueries {
                code: compute_inputs::WORDS.to_vec(),
                cb1,
                calls: self.calls.clone(),
            };
            let stages = jinnxd_vulkan::compute::StageReplacements::new([], Arc::default());
            let _ = context.program(input, stages, &[&queries], || None)?;
            self.done.store(true, Ordering::Release);
            Ok(None)
        }
        fn frame_ready(&self, _: u64) -> bool {
            true
        }
        fn frame(
            &mut self,
            _: u64,
            _: &TextureInfo,
            _: &mut HostDriverContext<'_>,
        ) -> Result<Option<jinnxd_vulkan::gal::TextureView>, HostDriverError> {
            Ok(None)
        }
    }

    let directory =
        std::env::temp_dir().join(format!("jdx-host-driver-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let saved = |cache: &ShaderCacheHandle| {
        cache.flush().unwrap();
        cache.cached_programs_while(Some, || true).count()
    };

    // One session over the directory, in which the driver asks for the program once. Returns
    // the guest shader queries made and the programs saved in the process cache and in the
    // default renderer cache.
    let run_session = |prewarm_disk: bool| {
        let mut fixture = ComputeFixture::new(CompileLimits::default());
        let compiler = fixture.executor.shared_compiler();
        let renderer_config = ShaderCacheConfig::new(&directory, "renderer");
        compiler.configure_cache(renderer_config.clone()).unwrap();
        let renderer_cache = compiler.open_cache(renderer_config).unwrap();
        let mut session = ProcessShaderSession::new(
            compiler,
            ShaderSessionOptions {
                namespace: Some(ShaderCacheNamespace::program(1)),
                cache_directory: Some(directory.clone()),
                prewarm_disk,
                ..Default::default()
            },
        )
        .unwrap();
        let process_cache = session.cache_handle().unwrap();
        if prewarm_disk {
            session.initialize(|| false);
        }
        fixture
            .executor
            .executor()
            .register_shader_session(fixture.owner.clone(), session)
            .unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        fixture.runtime.install_host_driver(
            Box::new(ProgramDriver {
                done: done.clone(),
                calls: calls.clone(),
            }),
            fixture.owner.clone(),
        );
        // The first dispatch starts the fixture's GPU threads.
        fixture.executor.dispatch_calls().unwrap();
        while !done.load(Ordering::Acquire) || saved(&process_cache) == 0 {
            fixture.runtime.host_driver_work();
            assert!(
                Instant::now() < fixture.deadline,
                "the host driver program was not saved to the process cache"
            );
            std::thread::yield_now();
        }
        let counts = (
            calls.load(Ordering::Relaxed),
            saved(&process_cache),
            saved(&renderer_cache),
        );
        fixture.finish();
        counts
    };
    // Cold: the driver translates from guest shader bytes and saves to the process cache only.
    let (queries, process, renderer) = run_session(false);
    assert!(queries > 0);
    assert_eq!((process, renderer), (1, 0));
    // Warm: startup loads the saved program, and the driver hits it without reading guest
    // shader bytes.
    assert_eq!(run_session(true), (0, 1, 0));

    std::fs::remove_dir_all(directory).unwrap();
}
