use super::{
    assert_signaled,
    fixture::{
        Address, CPU_CACHED, CPU_UNCACHED, GPU_CACHED, Objects, Script, Value, run,
        run_without_sparse_buffers,
    },
};

pub(super) fn event(script: &mut Script, pool: u64, offset: u64) -> (u64, u64) {
    let builder = script.object();
    let event = script.object();
    script
        .call("nvnEventBuilderSetDefaults", &[Address(builder)])
        .call(
            "nvnEventBuilderSetStorage",
            &[Address(builder), Address(pool), Value(offset)],
        )
        .call("nvnEventInitialize", &[Address(event), Address(builder)]);
    (event, builder)
}

pub(super) fn submit(script: &mut Script, objects: &Objects) {
    script
        .call_with(
            "nvnCommandBufferEndRecording",
            &[Address(objects.command_buffer)],
            &[],
            Some(objects.handles),
        )
        .call(
            "nvnQueueSubmitCommands",
            &[Address(objects.queue), Value(1), Address(objects.handles)],
        );
}

pub(super) fn fence(script: &mut Script, objects: &Objects, sync: u64) {
    script.call(
        "nvnCommandBufferFenceSync",
        &[
            Address(objects.command_buffer),
            Address(sync),
            Value(0),
            Value(0),
        ],
    );
}

pub(super) fn wait(script: &mut Script, sync: u64, timeout: u64) -> u64 {
    let result = script.object();
    script.call_with(
        "nvnSyncWait",
        &[Address(sync), Value(timeout)],
        &[],
        Some(result),
    );
    result
}

fn acquire(script: &mut Script, objects: &Objects, event: u64, mode: u64, value: u64) {
    script.call(
        "nvnCommandBufferWaitEvent",
        &[
            Address(objects.command_buffer),
            Address(event),
            Value(mode),
            Value(value),
        ],
    );
}

pub(super) fn signal(
    script: &mut Script,
    objects: &Objects,
    event: u64,
    mode: u64,
    location: u64,
    value: u64,
) {
    script.call(
        "nvnCommandBufferSignalEvent",
        &[
            Address(objects.command_buffer),
            Address(event),
            Value(mode),
            Value(location),
            Value(0),
            Value(value),
        ],
    );
}

fn reuse_pool(script: &mut Script, device: u64, pool: u64, storage: u64) {
    let builder = script.object();
    script
        .call("nvnMemoryPoolBuilderSetDefaults", &[Address(builder)])
        .call(
            "nvnMemoryPoolBuilderSetDevice",
            &[Address(builder), Address(device)],
        )
        .call(
            "nvnMemoryPoolBuilderSetFlags",
            &[Address(builder), Value(CPU_UNCACHED | GPU_CACHED)],
        )
        .call(
            "nvnMemoryPoolBuilderSetStorage",
            &[Address(builder), Address(storage), Value(0x1000)],
        )
        .call(
            "nvnMemoryPoolInitialize",
            &[Address(pool), Address(builder)],
        );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn a_recorded_fence_does_not_wait_for_later_commands() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (event, _) = event(&mut script, pool, 0);
    let fresh = wait(&mut script, objects.sync, 0);
    let later = script.object();
    script.call(
        "nvnSyncInitialize",
        &[Address(later), Address(objects.device)],
    );
    fence(&mut script, &objects, objects.sync);
    acquire(&mut script, &objects, event, 0, 1);
    fence(&mut script, &objects, later);
    submit(&mut script, &objects);
    let before_acquire = wait(&mut script, objects.sync, u64::MAX);
    let timeout = wait(&mut script, later, 1_000_000);
    script.call("nvnEventSignal", &[Address(event), Value(1), Value(1)]);
    let after_signal = wait(&mut script, later, u64::MAX);
    let already = wait(&mut script, later, 0);

    let finished = run(&script);
    assert_eq!(finished.u64(fresh), 3);
    assert_signaled(finished.u64(before_acquire));
    assert_eq!(finished.u64(timeout), 2);
    assert_signaled(finished.u64(after_signal));
    assert_eq!(finished.u64(already), 0);
}

fn captured_sync_wait(recorded: bool) {
    let mut script = Script::default();
    let producer = script.device();
    let consumer = script.device();
    let independent = script.device();
    let (pool, _) = script.pool(producer.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (event, _) = event(&mut script, pool, 0);
    if recorded {
        script.call(
            "nvnCommandBufferWaitSync",
            &[Address(consumer.command_buffer), Address(producer.sync)],
        );
    }
    acquire(&mut script, &producer, event, 0, 1);
    fence(&mut script, &producer, producer.sync);
    submit(&mut script, &producer);
    if !recorded {
        script.call(
            "nvnQueueWaitSync",
            &[Address(consumer.queue), Address(producer.sync)],
        );
    }
    fence(&mut script, &consumer, consumer.sync);
    submit(&mut script, &consumer);
    script.call(
        "nvnQueueFenceSync",
        &[
            Address(independent.queue),
            Address(producer.sync),
            Value(0),
            Value(0),
        ],
    );
    let replacement = wait(&mut script, producer.sync, u64::MAX);
    let blocked = wait(&mut script, consumer.sync, 0);
    script.call("nvnEventSignal", &[Address(event), Value(0), Value(1)]);
    let resumed = wait(&mut script, consumer.sync, u64::MAX);

    let finished = run(&script);
    assert_signaled(finished.u64(replacement));
    assert_eq!(finished.u64(blocked), 2);
    assert_signaled(finished.u64(resumed));
}

#[test]
#[ignore = "requires headless Vulkan"]
fn recorded_sync_wait_captures_the_submission_time_fence() {
    captured_sync_wait(true);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn queue_sync_wait_keeps_its_fence_when_the_sync_is_reused() {
    captured_sync_wait(false);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn another_queues_later_event_signal_resumes_an_acquire() {
    let mut script = Script::default();
    let consumer = script.device();
    let producer = script.device();
    let (pool, _) = script.pool(consumer.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (event, _) = event(&mut script, pool, 0);
    acquire(&mut script, &consumer, event, 0, 7);
    fence(&mut script, &consumer, consumer.sync);
    submit(&mut script, &consumer);
    signal(&mut script, &producer, event, 0, 0, 7);
    submit(&mut script, &producer);
    let resumed = wait(&mut script, consumer.sync, u64::MAX);

    assert_signaled(run(&script).u64(resumed));
}

#[test]
#[ignore = "requires headless Vulkan"]
fn event_records_keep_the_address_and_compare_across_wrap() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (event, builder) = event(&mut script, pool, 0);
    signal(&mut script, &objects, event, 0, 0, 0xffff_fff0);
    signal(&mut script, &objects, event, 1, 0, 0x20);
    acquire(&mut script, &objects, event, 1, 0xffff_fff8);
    script.call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[
            Address(objects.command_buffer),
            Address(storage),
            Address(storage + 0x100),
            Value(4),
            Value(0),
        ],
    );
    script
        .call("nvnEventFinalize", &[Address(event)])
        .call(
            "nvnEventBuilderSetStorage",
            &[Address(builder), Address(pool), Value(4)],
        )
        .call("nvnEventInitialize", &[Address(event), Address(builder)])
        .call("nvnEventSignal", &[Address(event), Value(0), Value(9)]);
    let completed = script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(storage, observed)
        .observe(storage + 0x100, observed + 8);

    let finished = run(&script);
    assert_signaled(finished.u64(completed));
    assert_eq!(finished.u64(observed), 0x0000_0009_0000_0010);
    assert_eq!(finished.u64(observed + 8), 0x10);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn nested_ordinary_commands_outlive_their_original_buffer() {
    let mut script = Script::default();
    let inner = script.device();
    let outer = script.device();
    let (_, storage) = script.pool(inner.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(storage, &0x1234_5678_u64.to_le_bytes());
    script
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                Address(inner.command_buffer),
                Address(storage),
                Address(storage + 0x100),
                Value(8),
                Value(0),
            ],
        )
        .call_with(
            "nvnCommandBufferEndRecording",
            &[Address(inner.command_buffer)],
            &[],
            Some(inner.handles),
        )
        .call(
            "nvnCommandBufferCallCommands",
            &[
                Address(outer.command_buffer),
                Value(1),
                Address(inner.handles),
            ],
        );
    let retained = script.object();
    script
        .call_with(
            "nvnCommandBufferEndRecording",
            &[Address(outer.command_buffer)],
            &[],
            Some(retained),
        )
        .call(
            "nvnCommandBufferBeginRecording",
            &[Address(outer.command_buffer)],
        )
        .call(
            "nvnCommandBufferCopyCommands",
            &[Address(outer.command_buffer), Value(1), Address(retained)],
        )
        .call("nvnCommandBufferFinalize", &[Address(inner.command_buffer)]);
    let completed = script.submit_and_wait(&outer);
    let observed = script.object();
    script.observe(storage + 0x100, observed);

    let finished = run(&script);
    assert_signaled(finished.u64(completed));
    assert_eq!(finished.u64(observed), 0x1234_5678);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn calls_past_the_starting_batch_capacity_run() {
    // Each level calls the one before twice, and a call copies its callee's spans into control
    // memory as on the console: the submitted level names 2^14 spans of the first recording,
    // more than a new batch has room for.
    const LEVELS: usize = 14;
    const CONTROL_MEMORY: u64 = 0x10_0000;
    let mut script = Script::default();
    let objects = script.device();
    let buffer = Address(objects.command_buffer);
    let control = script.storage(CONTROL_MEMORY);
    script.call(
        "nvnCommandBufferAddControlMemory",
        &[buffer, Address(control), Value(CONTROL_MEMORY)],
    );
    let (_, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(storage, &0x1234_5678_u64.to_le_bytes());
    let mut previous = script.object();
    script
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                buffer,
                Address(storage),
                Address(storage + 0x100),
                Value(8),
                Value(0),
            ],
        )
        .call_with(
            "nvnCommandBufferEndRecording",
            &[buffer],
            &[],
            Some(previous),
        );
    for level in 1..=LEVELS {
        script.call("nvnCommandBufferBeginRecording", &[buffer]);
        for _ in 0..2 {
            script.call(
                "nvnCommandBufferCallCommands",
                &[buffer, Value(1), Address(previous)],
            );
        }
        if level < LEVELS {
            let ended = script.object();
            script.call_with("nvnCommandBufferEndRecording", &[buffer], &[], Some(ended));
            previous = ended;
        }
    }
    let completed = script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(storage + 0x100, observed);

    let finished = run(&script);
    assert_signaled(finished.u64(completed));
    assert_eq!(finished.u64(observed), 0x1234_5678);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_event_calls_use_the_cpu_pointer_and_mode_one_adds() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, gpu_storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (cpu_pool, cpu_storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (event, _) = event(&mut script, pool, 0);
    script
        .call_with(
            "nvnMemoryPoolMap",
            &[Address(cpu_pool)],
            &[],
            Some(event + 8),
        )
        .call("nvnEventSignal", &[Address(event), Value(2), Value(9)])
        .call("nvnEventSignal", &[Address(event), Value(1), Value(4)]);
    let cpu_value = script.object();
    script.call_with("nvnEventGetValue", &[Address(event)], &[], Some(cpu_value));
    signal(&mut script, &objects, event, 0, 0, 7);
    let completed = script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(gpu_storage, observed)
        .observe(cpu_storage, observed + 8);
    let finished = run(&script);
    assert_signaled(finished.u64(completed));
    assert_eq!(finished.u64(cpu_value), 13);
    assert_eq!(finished.u64(observed), 7);
    assert_eq!(finished.u64(observed + 8), 13);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn a_cpu_signal_after_an_idle_queue_release_keeps_its_value() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (event, _) = event(&mut script, pool, 0);
    script.call("nvnQueueFinish", &[Address(objects.queue)]);
    signal(&mut script, &objects, event, 0, 0, 1);
    submit(&mut script, &objects);
    // The release is seen before its fence completes, and the CPU's later value outlives it.
    let released = script.object();
    script
        .poll("nvnEventGetValue", &[Address(event)], 1, released)
        .call("nvnEventSignal", &[Address(event), Value(0), Value(0)])
        .call("nvnQueueFinish", &[Address(objects.queue)]);
    let value = script.object();
    script.call_with("nvnEventGetValue", &[Address(event)], &[], Some(value));
    let observed = script.object();
    script.observe(storage, observed);
    let finished = run(&script);
    assert_eq!(finished.u64(released), 1);
    assert_eq!(finished.u64(value), 0);
    assert_eq!(finished.u64(observed), 0);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn pool_finalization_keeps_parked_work_alive() {
    let mut script = Script::default();
    let parked = script.device();
    let other = script.device();
    let (gate_pool, _) = script.pool(parked.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (gate, _) = event(&mut script, gate_pool, 0);
    let (old_pool, old_storage) = script.pool(parked.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    acquire(&mut script, &parked, gate, 0, 1);
    script.call(
        "nvnCommandBufferClearBuffer",
        &[
            Address(parked.command_buffer),
            Address(old_storage),
            Value(4),
            Value(0x1234),
        ],
    );
    fence(&mut script, &parked, parked.sync);
    submit(&mut script, &parked);
    script.call("nvnMemoryPoolFinalize", &[Address(old_pool)]);
    let (_, new_storage) = script.pool(other.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.call(
        "nvnCommandBufferClearBuffer",
        &[
            Address(other.command_buffer),
            Address(new_storage),
            Value(4),
            Value(0x5678),
        ],
    );
    let independent = script.submit_and_wait(&other);
    script.call("nvnEventSignal", &[Address(gate), Value(0), Value(1)]);
    let resumed = wait(&mut script, parked.sync, u64::MAX);
    script.call("nvnQueueFinish", &[Address(parked.queue)]);
    let observed = script.object();
    script
        .observe(old_storage, observed)
        .observe(new_storage, observed + 8);
    let finished = run(&script);
    assert_signaled(finished.u64(independent));
    assert_signaled(finished.u64(resumed));
    assert_eq!(finished.u64(observed), 0x1234);
    assert_eq!(finished.u64(observed + 8), 0x5678);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn reused_pool_storage_keeps_parked_queues_runnable() {
    let mut script = Script::default();
    let parked = script.device();
    let producer = script.device();
    let (gate_pool, _) = script.pool(parked.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (gate, _) = event(&mut script, gate_pool, 0);
    let (pool, storage) = script.pool(parked.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (_, old_result) = script.pool(parked.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (_, new_result) = script.pool(parked.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    acquire(&mut script, &parked, gate, 0, 1);
    script
        .call(
            "nvnCommandBufferClearBuffer",
            &[
                Address(parked.command_buffer),
                Address(storage),
                Value(4),
                Value(0x1234),
            ],
        )
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                Address(parked.command_buffer),
                Address(storage),
                Address(old_result),
                Value(4),
                Value(0),
            ],
        );
    fence(&mut script, &parked, parked.sync);
    submit(&mut script, &parked);
    script.call("nvnMemoryPoolFinalize", &[Address(pool)]);
    reuse_pool(&mut script, producer.device, pool, storage);
    script
        .call(
            "nvnCommandBufferClearBuffer",
            &[
                Address(producer.command_buffer),
                Address(storage),
                Value(4),
                Value(0x5678),
            ],
        )
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                Address(producer.command_buffer),
                Address(storage),
                Address(new_result),
                Value(4),
                Value(0),
            ],
        );
    signal(&mut script, &producer, gate, 0, 2, 1);
    let independent = script.submit_and_wait(&producer);
    let resumed = wait(&mut script, parked.sync, u64::MAX);
    let observed = script.object();
    script
        .observe(old_result, observed)
        .observe(new_result, observed + 8);
    let finished = run(&script);
    assert_signaled(finished.u64(independent));
    assert_signaled(finished.u64(resumed));
    assert_eq!(finished.u64(observed), 0x1234);
    assert_eq!(finished.u64(observed + 8), 0x5678);
}

/// Export completes the GPU report; imported decoder fences delay CPU and queue work.
#[test]
#[ignore = "requires headless Vulkan"]
fn nvrm_export_completes_work_and_import_waits_for_syncpoints() {
    let mut script = Script::default();
    let objects = script.device();
    let (_, reports) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.call(
        "nvnCommandBufferReportCounter",
        &[Address(objects.command_buffer), Value(0), Address(reports)],
    );
    fence(&mut script, &objects, objects.sync);
    submit(&mut script, &objects);
    let rm = script.object();
    script.data(rm + 8, &1u32.to_le_bytes());
    script.data(rm + 0x10, &1u32.to_le_bytes());
    let exported = script.object();
    let initialized = script.object();
    let imported = script.object();
    script
        .call_with(
            "nvnSyncGetNvRmSyncNVX",
            &[Address(objects.sync), Address(rm)],
            &[],
            Some(exported),
        )
        .call_with(
            "nvnSyncInitializeFromNvRmSyncNVX",
            &[Address(imported), Address(objects.device), Address(rm)],
            &[],
            Some(initialized),
        );
    let waited = wait(&mut script, imported, 0);
    let decoder_rm = script.object();
    let decoder_sync = script.object();
    script.data(decoder_rm + 8, &[3u32, 1, 1].map(u32::to_le_bytes).concat());
    script.data(decoder_rm + 0x28, &1u32.to_le_bytes());
    script.call(
        "nvnSyncInitializeFromNvRmSyncNVX",
        &[
            Address(decoder_sync),
            Address(objects.device),
            Address(decoder_rm),
        ],
    );
    let pending = wait(&mut script, decoder_sync, 0);
    let queued = script.object();
    script.call_with(
        "nvnQueueWaitSync",
        &[Address(objects.queue), Address(decoder_sync)],
        &[],
        Some(queued),
    );
    script.call(
        "nvnCommandBufferBeginRecording",
        &[Address(objects.command_buffer)],
    );
    script.call(
        "nvnCommandBufferReportCounter",
        &[
            Address(objects.command_buffer),
            Value(0),
            Address(reports + 16),
        ],
    );
    fence(&mut script, &objects, objects.sync);
    submit(&mut script, &objects);
    let queue_pending = wait(&mut script, objects.sync, 0);
    script.syncpoint(decoder_rm + 0x24, queue_pending);
    let decoder_completed = wait(&mut script, decoder_sync, u64::MAX);
    let queue_completed = wait(&mut script, objects.sync, u64::MAX);
    let observed = script.object();
    script
        .observe(reports + 8, observed)
        .observe(reports + 24, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.u64(exported), 1);
    assert_eq!(
        finished.u64(rm + 8),
        1,
        "empty type 1 with no remaining syncpoints"
    );
    assert_ne!(
        finished.u64(observed),
        0,
        "the fenced report completed before export returned"
    );
    assert_eq!(finished.u64(initialized), 1);
    assert_eq!(finished.u64(waited), 0);
    assert_eq!(finished.u64(pending), 2);
    assert_eq!(finished.u64(queued), 1);
    assert_eq!(finished.u64(queue_pending), 2);
    assert_signaled(finished.u64(decoder_completed));
    assert_signaled(finished.u64(queue_completed));
    assert_ne!(
        finished.u64(observed + 8),
        0,
        "the queue's report completes after the decoder fence"
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn parked_draw_uses_the_texture_registered_before_submission() {
    use super::{
        fixture::texture,
        state::{
            SAMPLE_ORIGIN, bind_sampled_texture, bind_texture_handle, pixels, point, program, scene,
        },
    };
    let (mut script, parked, target) = scene(1.0);
    let producer = script.device();
    let (pool, storage) = script.pool(parked.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let (gate, _) = event(&mut script, pool, 0xc000);
    let old = texture(&mut script, &parked, pool, 0, 1, 1);
    let new = texture(&mut script, &parked, pool, 0x1000, 1, 1);
    let green = [0, 255, 0, 255];
    let red = [255, 0, 0, 255];
    script.data(storage, &green).data(storage + 0x1000, &red);
    let descriptors = bind_sampled_texture(&mut script, &parked, pool, old);
    bind_texture_handle(&mut script, &parked, 256 | (256 << 20));
    program(&mut script, &parked, &SAMPLE_ORIGIN);
    acquire(&mut script, &parked, gate, 0, 1);
    point(&mut script, &parked, 0);
    submit(&mut script, &parked);
    script.call(
        "nvnTexturePoolRegisterTexture",
        &[Address(descriptors), Value(256), Address(new), Value(0)],
    );
    signal(&mut script, &producer, gate, 0, 0, 1);
    submit(&mut script, &producer);
    script.call(
        "nvnCommandBufferBeginRecording",
        &[Address(parked.command_buffer)],
    );
    point(&mut script, &parked, 1);
    assert_eq!(
        &pixels(&mut script, &parked, target)[..8],
        [green, red].concat()
    );
}

/// The bytes of the pool the finalize tests release, and what the pages that replace its
/// storage hold.
const RELEASED_POOL_BYTES: u64 = 0x10000;
const REUSED_BYTES: [u8; 8] = [0x5a; 8];

/// Renders a texture in a CPU-mappable pool, parks the queue on a decoder syncpoint, finalizes
/// the pool and lets the queue go once the host unmapped the pool's storage, mapping the pages
/// at `from` there when given: the parked work and the pool's release run after the finalize
/// returned and the storage was given back. Returns the script, the pool's storage and where
/// the queue's last wait stores its result.
fn finalize_rendered_pool_before_parked_work(
    mut script: Script,
    from: Option<u64>,
) -> (Script, u64, u64) {
    use super::texels::{TARGET_2D, texture_at_offset};
    const RGBA8: u64 = 0x25;
    let objects = script.device();
    let (pool, storage) = script.pool(
        objects.device,
        CPU_UNCACHED | GPU_CACHED,
        RELEASED_POOL_BYTES,
    );
    let texture = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0),
        (TARGET_2D, RGBA8, [4, 4, 1]),
        (0, 0),
    );
    let targets = script.object();
    let color = script.object();
    let cmd = Address(objects.command_buffer);
    script
        .pointer(targets, texture)
        .data(color, &super::COLOR.map(f32::to_le_bytes).concat())
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                cmd,
                Value(1),
                Address(targets),
                Value(0),
                Value(0),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferSetScissor",
            &[cmd, Value(0), Value(0), Value(4), Value(4)],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[cmd, Value(0), Address(color), Value(0xf)],
        );
    script.submit_and_wait(&objects);
    let decoder_rm = script.object();
    let decoder_sync = script.object();
    script.data(decoder_rm + 8, &[3u32, 1, 1].map(u32::to_le_bytes).concat());
    script.data(decoder_rm + 0x28, &1u32.to_le_bytes());
    script
        .call(
            "nvnSyncInitializeFromNvRmSyncNVX",
            &[
                Address(decoder_sync),
                Address(objects.device),
                Address(decoder_rm),
            ],
        )
        .call(
            "nvnQueueWaitSync",
            &[Address(objects.queue), Address(decoder_sync)],
        );
    fence(&mut script, &objects, objects.sync);
    submit(&mut script, &objects);
    script.call("nvnMemoryPoolFinalize", &[Address(pool)]);
    let finalized = wait(&mut script, objects.sync, 0);
    script
        .syncpoint(decoder_rm + 0x24, finalized)
        .remap_at_syncpoint(storage, RELEASED_POOL_BYTES, from);
    let completed = wait(&mut script, objects.sync, u64::MAX);
    (script, storage, completed)
}

/// The executor releases a finalized pool after the game unmapped its storage: the GPU writes
/// of the pool's texture are not saved into storage that is gone.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_pool_released_after_its_storage_is_unmapped_saves_nothing() {
    let (script, _, completed) = finalize_rendered_pool_before_parked_work(Script::default(), None);
    let finished = run(&script);
    assert_signaled(finished.u64(completed));
}

/// The game reuses a finalized pool's storage before the executor releases the pool: what the
/// game put there stays, without the texture's GPU writes.
#[test]
#[ignore = "requires headless Vulkan"]
fn finalized_pool_storage_keeps_later_game_bytes() {
    let mut script = Script::default();
    let reused = script.storage(RELEASED_POOL_BYTES);
    script.data(reused, &REUSED_BYTES);
    let (mut script, storage, completed) =
        finalize_rendered_pool_before_parked_work(script, Some(reused));
    let observed = script.object();
    script.observe(storage, observed);
    let finished = run(&script);
    assert_signaled(finished.u64(completed));
    assert_eq!(finished.bytes(observed, 8), REUSED_BYTES);
}

/// Work a flush sends reaches the GPU while the CPU only polls memory.
#[test]
#[ignore = "requires headless Vulkan"]
fn flushed_work_runs_while_the_cpu_polls_memory() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (event, _) = event(&mut script, pool, 0);
    script
        .submit(&objects)
        .call("nvnQueueFlush", &[Address(objects.queue)])
        .call(
            "nvnCommandBufferClearBuffer",
            &[
                Address(objects.command_buffer),
                Address(storage),
                Value(4),
                Value(1),
            ],
        )
        .submit(&objects)
        .call("nvnQueueFlush", &[Address(objects.queue)]);
    let value = script.object();
    script.poll("nvnEventGetValue", &[Address(event)], 1, value);
    assert_eq!(run(&script).u64(value), 1);
}

/// A GPU write to a resident event page recorded after a release, and unsaved when the release
/// retires, does not hide the released value from a later acquire. Without sparse buffers the
/// CPU-cached pool stays in a resident chunk.
#[test]
#[ignore = "requires headless Vulkan"]
fn an_acquire_sees_a_release_behind_a_later_page_write() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x1000);
    let (event, _) = event(&mut script, pool, 0);
    signal(&mut script, &objects, event, 0, 1, 1);
    fence(&mut script, &objects, objects.sync);
    script.call(
        "nvnCommandBufferClearBuffer",
        &[
            Address(objects.command_buffer),
            Address(storage + 0x100),
            Value(4),
            Value(2),
        ],
    );
    submit(&mut script, &objects);
    let released = wait(&mut script, objects.sync, u64::MAX);
    let later = script.object();
    script
        .call(
            "nvnSyncInitialize",
            &[Address(later), Address(objects.device)],
        )
        .call(
            "nvnCommandBufferBeginRecording",
            &[Address(objects.command_buffer)],
        );
    acquire(&mut script, &objects, event, 0, 1);
    fence(&mut script, &objects, later);
    submit(&mut script, &objects);
    let acquired = wait(&mut script, later, 1_000_000_000);
    let finished = run_without_sparse_buffers(&script);
    assert_signaled(finished.u64(released));
    assert_signaled(finished.u64(acquired));
}

/// A queue parked on an exact event value resumes when another queue releases that value, even
/// when that queue releases a later value before the parked queue runs again.
#[test]
#[ignore = "requires headless Vulkan"]
fn an_exact_acquire_sees_a_release_overwritten_in_one_pass() {
    let mut script = Script::default();
    let consumer = script.device();
    let producer = script.device();
    let (pool, _) = script.pool(consumer.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (event, _) = event(&mut script, pool, 0);
    acquire(&mut script, &consumer, event, 0, 1);
    fence(&mut script, &consumer, consumer.sync);
    submit(&mut script, &consumer);
    // A decoder syncpoint holds the producer back until both of its releases are queued.
    let decoder_rm = script.object();
    let decoder_sync = script.object();
    script.data(decoder_rm + 8, &[3u32, 1, 1].map(u32::to_le_bytes).concat());
    script.data(decoder_rm + 0x28, &1u32.to_le_bytes());
    script
        .call(
            "nvnSyncInitializeFromNvRmSyncNVX",
            &[
                Address(decoder_sync),
                Address(producer.device),
                Address(decoder_rm),
            ],
        )
        .call(
            "nvnQueueWaitSync",
            &[Address(producer.queue), Address(decoder_sync)],
        );
    for value in [1, 2] {
        signal(&mut script, &producer, event, 0, 1, value);
        submit(&mut script, &producer);
        script.call(
            "nvnCommandBufferBeginRecording",
            &[Address(producer.command_buffer)],
        );
    }
    let parked = wait(&mut script, consumer.sync, 0);
    script.syncpoint(decoder_rm + 0x24, parked);
    let resumed = wait(&mut script, consumer.sync, 1_000_000_000);
    let finished = run(&script);
    assert_eq!(finished.u64(parked), 2);
    assert_signaled(finished.u64(resumed));
}

/// A wait on an idle queue resumes on the value the CPU signals right after the submission,
/// though the CPU signals a later value, usually before the executor reaches the wait.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_submitted_exact_acquire_sees_an_overwritten_cpu_signal() {
    let mut script = Script::default();
    let consumer = script.device();
    let (pool, _) = script.pool(consumer.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (event, _) = event(&mut script, pool, 0);
    // The executor's first run starts the renderer before it reaches the wait.
    acquire(&mut script, &consumer, event, 0, 1);
    fence(&mut script, &consumer, consumer.sync);
    submit(&mut script, &consumer);
    script
        .call("nvnEventSignal", &[Address(event), Value(0), Value(1)])
        .call("nvnEventSignal", &[Address(event), Value(0), Value(2)]);
    let resumed = wait(&mut script, consumer.sync, 1_000_000_000);
    assert_signaled(run(&script).u64(resumed));
}

/// A CPU value stored while a queue is still behind an earlier wait and a release that resets
/// the word does not release the queue's later wait for that value.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_cpu_signal_before_a_reset_keeps_a_later_wait() {
    let mut script = Script::default();
    let consumer = script.device();
    let (pool, _) = script.pool(consumer.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (event, _) = event(&mut script, pool, 0);
    // A started executor writes the reset long before the second signal.
    script.call("nvnQueueFinish", &[Address(consumer.queue)]);
    acquire(&mut script, &consumer, event, 0, 1);
    signal(&mut script, &consumer, event, 0, 1, 0);
    acquire(&mut script, &consumer, event, 0, 1);
    fence(&mut script, &consumer, consumer.sync);
    submit(&mut script, &consumer);
    script.call("nvnEventSignal", &[Address(event), Value(0), Value(1)]);
    let held = wait(&mut script, consumer.sync, 100_000_000);
    script.call("nvnEventSignal", &[Address(event), Value(0), Value(1)]);
    let resumed = wait(&mut script, consumer.sync, 1_000_000_000);
    let finished = run(&script);
    assert_eq!(finished.u64(held), 2);
    assert_signaled(finished.u64(resumed));
}
