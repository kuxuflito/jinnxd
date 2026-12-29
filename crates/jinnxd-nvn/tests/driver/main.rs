//! The host driver through its real entries, called by a guest program (`fixture`).
mod addresses;
mod draws;
mod fixture;
mod origin;
mod pools;
mod programs;
mod queries;
mod releases;
mod state;
mod storage;
mod sync;
mod targets;
mod tessellation;
mod texels;
mod transfers;
mod transform_feedback;
mod virtual_pools;

use fixture::{
    ALREADY_SIGNALED, Address, CONDITION_SATISFIED, CPU_CACHED, CPU_UNCACHED, GPU_CACHED, Objects,
    PHYSICAL, Script, VIRTUAL, Value, halts, run, texture,
};

/// `NVN_COUNTER_TYPE_TIMESTAMP`.
const COUNTER_TIMESTAMP: u64 = 0;
/// The size of the tests' textures.
const WIDTH: u64 = 16;
const HEIGHT: u64 = 8;
/// The color `clear` writes, and its first four texels as RGBA8.
const COLOR: [f32; 4] = [1.0, 0.0, 1.0, 0.0];
const COLOR_TEXELS: [u8; 16] = [
    0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0,
];

fn assert_signaled(result: u64) {
    assert!(
        [ALREADY_SIGNALED, CONDITION_SATISFIED].contains(&result),
        "wait result {result}"
    );
}

/// Records a clear of all of `texture` to `COLOR`.
fn clear(script: &mut Script, objects: &Objects, texture: u64) {
    clear_texels(script, objects, texture, [WIDTH as u32, HEIGHT as u32]);
}
/// Records a clear of the first `width` by `height` texels of `texture` to `COLOR`.
fn clear_texels(script: &mut Script, objects: &Objects, texture: u64, size: [u32; 2]) {
    clear_texels_to(script, objects, texture, size, COLOR);
}
/// `clear_texels` to `colour`.
fn clear_texels_to(
    script: &mut Script,
    objects: &Objects,
    texture: u64,
    [width, height]: [u32; 2],
    colour: [f32; 4],
) {
    let region = [0, 0, 0, width, height, 1];
    clear_region_to(script, objects, texture, region, colour);
}
/// Records a clear of the first level's texels in `region_words`, three offsets and three
/// extents, to `colour`.
fn clear_region_to(
    script: &mut Script,
    objects: &Objects,
    texture: u64,
    region_words: [u32; 6],
    colour: [f32; 4],
) {
    let region = script.object();
    let color = script.object();
    script.data(region, &region_words.map(u32::to_le_bytes).concat());
    script.data(color, &colour.map(f32::to_le_bytes).concat());
    script.call(
        "nvnCommandBufferClearTexture",
        &[
            Address(objects.command_buffer),
            Address(texture),
            Value(0),
            Address(region),
            Address(color),
            Value(0xf),
        ],
    );
}
/// Records a copy of `size` bytes between two buffer addresses.
fn copy(script: &mut Script, objects: &Objects, source: u64, destination: u64, size: u64) {
    script.call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[
            Address(objects.command_buffer),
            Address(source),
            Address(destination),
            Value(size),
            Value(0),
        ],
    );
}

/// The lookup answers the game's own procedure for an entry, which bind redirected to the entry:
/// the address lies in the driver's code, and a call through it reaches the host driver, whose
/// wait reports the fence signaled where the game's procedure only returns.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_looked_up_entry_is_the_drivers_code_and_reaches_the_host() {
    let mut script = Script::default();
    let objects = script.device();
    let name = script.object();
    let answer = script.object();
    script.data(name, b"nvnSyncWait\0").call_with(
        "nvnDeviceGetProcAddress",
        &[Address(objects.device), Address(name)],
        &[],
        Some(answer),
    );
    let wait = script.submit_and_wait(&objects);

    let finished = run(&script);
    assert!(finished.is_driver_code(finished.u64(answer)));
    assert_signaled(finished.u64(wait));
}

/// A wait on a fence after a submitted recording returns only once the recording ran: the
/// timestamp it reports is in the pool when the wait returns.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_fence_wait_returns_after_the_submitted_recording_ran() {
    let mut script = Script::default();
    let objects = script.device();
    let (_, reports) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.call(
        "nvnCommandBufferReportCounter",
        &[
            Address(objects.command_buffer),
            Value(COUNTER_TIMESTAMP),
            Address(reports),
        ],
    );
    let wait = script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(reports + 8, observed);

    let finished = run(&script);
    assert_signaled(finished.u64(wait));
    assert_ne!(finished.u64(observed), 0);
}

/// A recording runs when it is submitted after its command buffer was finalized, as Super Mario
/// Odyssey and Super Mario Maker 2 submit theirs.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_recording_runs_after_its_command_buffer_is_finalized() {
    let mut script = Script::default();
    let objects = script.device();
    let (_, reports) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferReportCounter",
            &[buffer, Value(COUNTER_TIMESTAMP), Address(reports)],
        )
        .call_with(
            "nvnCommandBufferEndRecording",
            &[buffer],
            &[],
            Some(objects.handles),
        )
        .call("nvnCommandBufferFinalize", &[buffer])
        .call(
            "nvnQueueSubmitCommands",
            &[Address(objects.queue), Value(1), Address(objects.handles)],
        );
    let wait = script.fence_and_wait(&objects);
    let observed = script.object();
    script.observe(reports + 8, observed);

    let finished = run(&script);
    assert_signaled(finished.u64(wait));
    assert_ne!(finished.u64(observed), 0);
}

/// The GPU's writes to a texture in a CPU-visible pool are in the texture's storage when the
/// wait on the next fence returns.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_fence_wait_returns_after_texture_writes_reach_storage() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let texture = texture(&mut script, &objects, pool, 0, WIDTH, HEIGHT);
    clear(&mut script, &objects, texture);
    let wait = script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(storage, observed);
    script.observe(storage + 8, observed + 8);

    let finished = run(&script);
    assert_signaled(finished.u64(wait));
    assert_eq!(finished.bytes(observed, 16), COLOR_TEXELS);
}

/// A host texel write after a fence reloads an existing image before the next texture copy.
#[test]
#[ignore = "requires headless Vulkan"]
fn host_texel_writes_reload_an_existing_image() {
    const PATTERN: [u8; 16] = *b"texels from host";
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let source = texture(&mut script, &objects, pool, 0, WIDTH, HEIGHT);
    let destination = texture(&mut script, &objects, pool, 0x800, WIDTH, HEIGHT);
    clear(&mut script, &objects, source);
    let first = script.submit_and_wait(&objects);

    let region = script.object();
    let texels = script.object();
    script.data(region, &[0, 0, 0, 4, 1, 1].map(u32::to_le_bytes).concat());
    script.data(texels, &PATTERN);
    script.call(
        "nvnTextureWriteTexels",
        &[Address(source), Value(0), Address(region), Address(texels)],
    );
    script.call(
        "nvnCommandBufferCopyTextureToTexture",
        &[
            Address(objects.command_buffer),
            Address(source),
            Value(0),
            Address(region),
            Address(destination),
            Value(0),
            Address(region),
            Value(0),
        ],
    );
    let second = script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(storage + 0x800, observed);
    script.observe(storage + 0x808, observed + 8);

    let finished = run(&script);
    assert_signaled(finished.u64(first));
    assert_signaled(finished.u64(second));
    assert_eq!(finished.bytes(observed, 16), PATTERN);
}

/// Fresh syncs cannot be waited on; fences in retained CallCommands and CopyCommands
/// recordings become valid when submitted and complete before the queue fence.
#[test]
#[ignore = "requires headless Vulkan"]
fn fresh_sync_fails_until_a_nested_fence_is_submitted() {
    const WAIT_FAILED: u64 = 3;
    let mut script = Script::default();
    let objects = script.device();
    let sync = Address(script.object());
    let fresh_wait = script.object();
    let fresh_queue = script.object();
    script
        .call("nvnSyncInitialize", &[sync, Address(objects.device)])
        .call_with("nvnSyncWait", &[sync, Value(0)], &[], Some(fresh_wait))
        .call_with(
            "nvnQueueWaitSync",
            &[Address(objects.queue), sync],
            &[],
            Some(fresh_queue),
        );
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferFenceSync",
        &[buffer, sync, Value(0), Value(0)],
    );
    for entry in [
        "nvnCommandBufferCallCommands",
        "nvnCommandBufferCopyCommands",
    ] {
        let handle = script.object();
        script
            .call_with("nvnCommandBufferEndRecording", &[buffer], &[], Some(handle))
            .call("nvnCommandBufferBeginRecording", &[buffer])
            .call(entry, &[buffer, Value(1), Address(handle)]);
    }
    let completed = script.submit_and_wait(&objects);
    let submitted_wait = script.object();
    let submitted_queue = script.object();
    script
        .call_with("nvnSyncWait", &[sync, Value(0)], &[], Some(submitted_wait))
        .call_with(
            "nvnQueueWaitSync",
            &[Address(objects.queue), sync],
            &[],
            Some(submitted_queue),
        );
    let finished = run(&script);
    assert_eq!(finished.u64(fresh_wait), WAIT_FAILED);
    assert_eq!(finished.u64(fresh_queue), 0);
    assert_signaled(finished.u64(completed));
    assert_eq!(finished.u64(submitted_wait), ALREADY_SIGNALED);
    assert_eq!(finished.u64(submitted_queue), 1);
}

/// Calling and copying a recording retain its commands after its command buffer is finalized.
#[test]
#[ignore = "requires headless Vulkan"]
fn called_recordings_survive_their_command_buffer() {
    const PATTERN: u32 = 0x1234_5678;
    let mut script = Script::default();
    let parent = script.device();
    let (memory, storage) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
    let leaf = script.object();
    let control = script.storage(0x1000);
    let handle = script.object();
    script
        .call(
            "nvnCommandBufferInitialize",
            &[Address(leaf), Address(parent.device)],
        )
        .call(
            "nvnCommandBufferAddCommandMemory",
            &[Address(leaf), Address(memory), Value(0), Value(0x1000)],
        )
        .call(
            "nvnCommandBufferAddControlMemory",
            &[Address(leaf), Address(control), Value(0x1000)],
        )
        .call("nvnCommandBufferBeginRecording", &[Address(leaf)])
        .call(
            "nvnCommandBufferClearBuffer",
            &[
                Address(leaf),
                Address(storage + 0x1000),
                Value(4),
                Value(u64::from(PATTERN)),
            ],
        )
        .call_with(
            "nvnCommandBufferEndRecording",
            &[Address(leaf)],
            &[],
            Some(handle),
        );
    let buffer = Address(parent.command_buffer);
    for (entry, offset) in [
        ("nvnCommandBufferCallCommands", 4),
        ("nvnCommandBufferCopyCommands", 8),
    ] {
        script
            .call(entry, &[buffer, Value(1), Address(handle)])
            .call(
                "nvnCommandBufferCopyBufferToBuffer",
                &[
                    buffer,
                    Address(storage + 0x1000),
                    Address(storage + 0x1000 + offset),
                    Value(4),
                    Value(0),
                ],
            )
            .call(
                "nvnCommandBufferClearBuffer",
                &[buffer, Address(storage + 0x1000), Value(4), Value(0)],
            );
    }
    script.call("nvnCommandBufferFinalize", &[Address(leaf)]);
    script.submit_and_wait(&parent);
    let observed = script.object();
    script.observe(storage + 0x1000, observed);
    script.observe(storage + 0x1008, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.u64(observed), u64::from(PATTERN) << 32);
    assert_eq!(finished.u64(observed + 8), u64::from(PATTERN));
}

/// Memory added again ends only the recordings a new recording is charged over: a later list in
/// the same command and control memory can still be called.
#[test]
#[ignore = "requires headless Vulkan"]
fn recordings_past_a_new_recording_survive_reused_memory() {
    const PATTERN: u64 = 0x1234_5678;
    let mut script = Script::default();
    let parent = script.device();
    let (memory, storage) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
    let leaf = Address(script.object());
    let control = Address(script.storage(0x1000));
    let handles = script.object();
    script.call(
        "nvnCommandBufferInitialize",
        &[leaf, Address(parent.device)],
    );
    for (index, value) in [0, PATTERN, 0].into_iter().enumerate() {
        if index != 1 {
            script
                .call(
                    "nvnCommandBufferAddCommandMemory",
                    &[leaf, Address(memory), Value(0), Value(0x1000)],
                )
                .call(
                    "nvnCommandBufferAddControlMemory",
                    &[leaf, control, Value(0x1000)],
                );
        }
        script
            .call("nvnCommandBufferBeginRecording", &[leaf])
            .call(
                "nvnCommandBufferClearBuffer",
                &[leaf, Address(storage + 0x1000), Value(4), Value(value)],
            )
            .call_with(
                "nvnCommandBufferEndRecording",
                &[leaf],
                &[],
                Some(handles + index as u64 * 8),
            );
    }
    script.call(
        "nvnCommandBufferCallCommands",
        &[
            Address(parent.command_buffer),
            Value(1),
            Address(handles + 8),
        ],
    );
    script.submit_and_wait(&parent);
    let observed = script.object();
    script.observe(storage + 0x1000, observed);
    assert_eq!(run(&script).u64(observed) as u32, PATTERN as u32);
}

const HANDLE_ENTRIES: [&str; 2] = ["nvnQueueSubmitCommands", "nvnCommandBufferCallCommands"];

/// Submits or calls the recording of the handle stored at `handle`.
fn use_handle(script: &mut Script, parent: &Objects, entry: &'static str, handle: u64) {
    let target = match entry {
        "nvnQueueSubmitCommands" => parent.queue,
        _ => parent.command_buffer,
    };
    script.call(entry, &[Address(target), Value(1), Address(handle)]);
}

/// Records one list in a new command buffer given `size` bytes of `memory` at `offset` and
/// control memory at `control`, clearing `storage` to each of `values`, and stores its handle at
/// `handle`.
fn record_clears(
    script: &mut Script,
    device: u64,
    (memory, offset, size): (u64, u64, u64),
    control: u64,
    storage: u64,
    values: &[u64],
    handle: u64,
) -> fixture::Argument {
    let leaf = Address(script.object());
    script
        .call("nvnCommandBufferInitialize", &[leaf, Address(device)])
        .call(
            "nvnCommandBufferAddCommandMemory",
            &[leaf, Address(memory), Value(offset), Value(size)],
        )
        .call(
            "nvnCommandBufferAddControlMemory",
            &[leaf, Address(control), Value(0x100)],
        )
        .call("nvnCommandBufferBeginRecording", &[leaf]);
    for &value in values {
        script.call(
            "nvnCommandBufferClearBuffer",
            &[leaf, Address(storage), Value(4), Value(value)],
        );
    }
    script.call_with("nvnCommandBufferEndRecording", &[leaf], &[], Some(handle));
    leaf
}

/// Reusing a command place changes the first handle's content with either command buffer lifetime.
#[test]
#[ignore = "requires headless Vulkan"]
fn calls_reuse_command_contents_across_buffer_lifetimes() {
    const PATTERN: u64 = 0x1234_5678;
    for finalize_first in [false, true] {
        let mut script = Script::default();
        let parent = script.device();
        let (memory, storage) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
        let handles = script.object();
        let place = (memory, 0, 0x1000);
        let controls = [script.storage(0x100), script.storage(0x100)];
        let first = record_clears(
            &mut script,
            parent.device,
            place,
            controls[0],
            storage + 0x1000,
            &[PATTERN],
            handles,
        );
        if finalize_first {
            script.call("nvnCommandBufferFinalize", &[first]);
        }
        record_clears(
            &mut script,
            parent.device,
            place,
            controls[1],
            storage + 0x1000,
            &[PATTERN + 1],
            handles + 8,
        );
        use_handle(
            &mut script,
            &parent,
            "nvnCommandBufferCallCommands",
            handles,
        );
        script.submit_and_wait(&parent);
        let observed = script.object();
        script.observe(storage + 0x1000, observed);
        assert_eq!(
            run(&script).u64(observed) as u32,
            (PATTERN + 1) as u32,
            "first buffer finalized: {finalize_first}"
        );
    }
}

/// A handle names a control place, which points at the command place it was written to: once
/// another command buffer records from the same command start, the same control start, or a
/// control start holding another recording and the same command start, after the first buffer
/// was finalized, the first handle runs the latest recording there.
#[test]
#[ignore = "requires headless Vulkan"]
fn handles_of_a_rerecorded_place_run_its_latest_recording() {
    const PATTERN: u64 = 0x1234_5678;
    // A recording as a command memory offset and the index of its control place.
    type Written = (u64, usize);
    // An earlier recording of the second control place, and the second recording.
    let cases: [(Option<Written>, Written); 3] = [
        (None, (0, 1)),
        (None, (0x800, 0)),
        (Some((0x800, 1)), (0, 1)),
    ];
    for (case, (earlier, (offset, control))) in cases.into_iter().enumerate() {
        let mut script = Script::default();
        let parent = script.device();
        let (memory, storage) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
        let handles = script.object();
        let controls = [script.storage(0x100), script.storage(0x100)];
        let target = storage + 0x1000;
        let first = record_clears(
            &mut script,
            parent.device,
            (memory, 0, 0x800),
            controls[0],
            target,
            &[PATTERN],
            handles,
        );
        script.call("nvnCommandBufferFinalize", &[first]);
        if let Some((offset, control)) = earlier {
            record_clears(
                &mut script,
                parent.device,
                (memory, offset, 0x800),
                controls[control],
                target,
                &[0],
                handles + 16,
            );
        }
        record_clears(
            &mut script,
            parent.device,
            (memory, offset, 0x800),
            controls[control],
            target,
            &[PATTERN + 1],
            handles + 8,
        );
        script.call(
            "nvnCommandBufferCallCommands",
            &[Address(parent.command_buffer), Value(1), Address(handles)],
        );
        script.submit_and_wait(&parent);
        let observed = script.object();
        script.observe(target, observed);
        assert_eq!(
            run(&script).u64(observed) as u32,
            (PATTERN + 1) as u32,
            "case {case}"
        );
    }
}

/// A call keeps its callee's command place: a callee recorded again from the same command start
/// after the call and before the caller is submitted runs its new commands.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_call_runs_the_callee_recorded_at_its_place_when_submitted() {
    const PATTERN: u64 = 0x1234_5678;
    let mut script = Script::default();
    let parent = script.device();
    let (memory, storage) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
    let handles = script.object();
    let controls = [script.storage(0x100), script.storage(0x100)];
    let target = storage + 0x1000;
    let first = record_clears(
        &mut script,
        parent.device,
        (memory, 0, 0x800),
        controls[0],
        target,
        &[PATTERN],
        handles,
    );
    script
        .call(
            "nvnCommandBufferCallCommands",
            &[Address(parent.command_buffer), Value(1), Address(handles)],
        )
        .call("nvnCommandBufferFinalize", &[first]);
    record_clears(
        &mut script,
        parent.device,
        (memory, 0, 0x800),
        controls[1],
        target,
        &[PATTERN + 1],
        handles + 8,
    );
    script.submit_and_wait(&parent);
    let observed = script.object();
    script.observe(target, observed);
    assert_eq!(run(&script).u64(observed) as u32, (PATTERN + 1) as u32);
}

/// A submission after a called place's content is written again runs the new content through
/// the place's caller: a command place that the submitted recording calls, or a control-only
/// dispatcher submitted itself. The caller is reached twice before the write, which queues its
/// reach for preparation; the waits after those submissions make it likely, but do not ensure,
/// that the reach is prepared before the write.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_prepared_reach_runs_a_called_place_written_again() {
    const PATTERN: u64 = 0x1234_5678;
    for dispatcher in [false, true] {
        let mut script = Script::default();
        let parent = script.device();
        let (memory, storage) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
        let handles = script.object();
        let controls = [0x100, 0x100, 0x100].map(|size| script.storage(size));
        let target = storage + 0x1000;
        record_clears(
            &mut script,
            parent.device,
            (memory, 0, 0x400),
            controls[0],
            target,
            &[PATTERN],
            handles,
        );
        // The caller calls the leaf's place. A command place's caller writes words of its own,
        // so its content is kept at a command place; a dispatcher writes none.
        let caller = Address(script.object());
        script
            .call(
                "nvnCommandBufferInitialize",
                &[caller, Address(parent.device)],
            )
            .call(
                "nvnCommandBufferAddCommandMemory",
                &[caller, Address(memory), Value(0x400), Value(0x400)],
            )
            .call(
                "nvnCommandBufferAddControlMemory",
                &[caller, Address(controls[1]), Value(0x100)],
            )
            .call("nvnCommandBufferBeginRecording", &[caller]);
        if !dispatcher {
            script.call(
                "nvnCommandBufferClearBuffer",
                &[caller, Address(storage), Value(4), Value(0)],
            );
        }
        script
            .call(
                "nvnCommandBufferCallCommands",
                &[caller, Value(1), Address(handles)],
            )
            .call_with(
                "nvnCommandBufferEndRecording",
                &[caller],
                &[],
                Some(handles + 8),
            );
        let reach_caller = |script: &mut Script| {
            if dispatcher {
                use_handle(script, &parent, "nvnQueueSubmitCommands", handles + 8);
                script.fence_and_wait(&parent);
            } else {
                use_handle(script, &parent, "nvnCommandBufferCallCommands", handles + 8);
                script.submit_and_wait(&parent);
            }
        };
        reach_caller(&mut script);
        reach_caller(&mut script);
        record_clears(
            &mut script,
            parent.device,
            (memory, 0, 0x400),
            controls[2],
            target,
            &[PATTERN + 1],
            handles + 16,
        );
        reach_caller(&mut script);
        let observed = script.object();
        script.observe(target, observed);
        assert_eq!(
            run(&script).u64(observed) as u32,
            (PATTERN + 1) as u32,
            "dispatcher: {dispatcher}"
        );
    }
}

/// A command place whose content calls the place itself, and that nothing else keeps, is written
/// again from the same start: the new content runs.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_place_whose_content_calls_itself_can_be_written_again() {
    const PATTERN: u64 = 0x1234_5678;
    let mut script = Script::default();
    let parent = script.device();
    let (memory, storage) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
    let handles = script.object();
    let controls = [0x100, 0x100, 0x100].map(|size| script.storage(size));
    let target = storage + 0x1000;
    record_clears(
        &mut script,
        parent.device,
        (memory, 0, 0x800),
        controls[0],
        target,
        &[PATTERN],
        handles,
    );
    // The second recording replaces the first at its command place and calls the first's handle,
    // which names that place.
    let caller = Address(script.object());
    script
        .call(
            "nvnCommandBufferInitialize",
            &[caller, Address(parent.device)],
        )
        .call(
            "nvnCommandBufferAddCommandMemory",
            &[caller, Address(memory), Value(0), Value(0x800)],
        )
        .call(
            "nvnCommandBufferAddControlMemory",
            &[caller, Address(controls[1]), Value(0x100)],
        )
        .call("nvnCommandBufferBeginRecording", &[caller])
        .call(
            "nvnCommandBufferClearBuffer",
            &[caller, Address(target), Value(4), Value(PATTERN + 1)],
        )
        .call(
            "nvnCommandBufferCallCommands",
            &[caller, Value(1), Address(handles)],
        )
        .call_with(
            "nvnCommandBufferEndRecording",
            &[caller],
            &[],
            Some(handles + 8),
        );
    // Recordings over both control places from other starts leave the place kept by its own
    // content only.
    for (control, offset) in [(controls[0], 0x800), (controls[1], 0xc00)] {
        record_clears(
            &mut script,
            parent.device,
            (memory, offset, 0x400),
            control + 0x10,
            target,
            &[],
            handles + 16,
        );
    }
    record_clears(
        &mut script,
        parent.device,
        (memory, 0, 0x800),
        controls[2],
        target,
        &[PATTERN + 2],
        handles + 24,
    );
    script.call(
        "nvnCommandBufferCallCommands",
        &[
            Address(parent.command_buffer),
            Value(1),
            Address(handles + 24),
        ],
    );
    script.submit_and_wait(&parent);
    let observed = script.object();
    script.observe(target, observed);
    assert_eq!(run(&script).u64(observed) as u32, (PATTERN + 2) as u32);
}

/// A recording overlapped by a later one from another start leaves its handle naming nothing:
/// submitting or calling it faults, while the later recording's handle is accepted.
#[test]
#[ignore = "requires headless Vulkan"]
fn calls_and_submits_reject_overwritten_command_places() {
    for entry in HANDLE_ENTRIES {
        for (handle, faults) in [(0, true), (1, false)] {
            let mut script = Script::default();
            let parent = script.device();
            let (memory, storage) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
            let handles = script.object();
            let controls = [script.storage(0x100), script.storage(0x100)];
            let target = storage + 0x1000;
            record_clears(
                &mut script,
                parent.device,
                (memory, 0, 0x1000),
                controls[0],
                target,
                &[0, 1],
                handles,
            );
            record_clears(
                &mut script,
                parent.device,
                (memory, 0x10, 0x1000),
                controls[1],
                target,
                &[2],
                handles + 8,
            );
            use_handle(&mut script, &parent, entry, handles + handle * 8);
            assert_eq!(halts(&script), faults, "{entry} with handle {handle}");
        }
    }
}

/// A recording whose command or control memory a later one overlaps from another start leaves
/// its handle naming nothing: submitting it faults.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_handle_overwritten_from_another_start_fails() {
    for control_overlaps in [false, true] {
        let mut script = Script::default();
        let parent = script.device();
        let (memory, storage) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
        let handles = script.object();
        let controls = [script.storage(0x200), script.storage(0x200)];
        let target = storage + 0x1000;
        record_clears(
            &mut script,
            parent.device,
            (memory, 0, 0x800),
            controls[0],
            target,
            &[0, 1],
            handles,
        );
        let (offset, control) = match control_overlaps {
            true => (0x800, controls[0] + 0x10),
            false => (0x10, controls[1]),
        };
        record_clears(
            &mut script,
            parent.device,
            (memory, offset, 0x800),
            control,
            target,
            &[2],
            handles + 8,
        );
        script.call(
            "nvnQueueSubmitCommands",
            &[Address(parent.queue), Value(1), Address(handles)],
        );
        assert!(halts(&script), "control overlaps {control_overlaps}");
    }
}

/// A recording whose pool was finalized leaves its handle naming nothing, also once an unrelated
/// recording has its id: submitting or calling it faults.
#[test]
#[ignore = "requires headless Vulkan"]
fn calls_and_submits_reject_finalized_command_pools() {
    for entry in HANDLE_ENTRIES {
        let mut script = Script::default();
        let parent = script.device();
        let (memory, storage) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
        let (released, _) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
        let handles = script.object();
        let controls = [script.storage(0x100), script.storage(0x100)];
        let target = storage + 0x1000;
        record_clears(
            &mut script,
            parent.device,
            (released, 0, 0x1000),
            controls[0],
            target,
            &[0],
            handles,
        );
        script.call("nvnMemoryPoolFinalize", &[Address(released)]);
        record_clears(
            &mut script,
            parent.device,
            (memory, 0, 0x1000),
            controls[1],
            target,
            &[1],
            handles + 8,
        );
        use_handle(&mut script, &parent, entry, handles);
        assert!(halts(&script), "{entry}");
    }
}

/// A recording whose pool was finalized leaves its handle naming nothing, also once an unrelated
/// recording has its id: calling it faults, while calling the later recording's handle does not.
#[test]
#[ignore = "requires headless Vulkan"]
fn handles_of_a_finalized_pool_name_no_recording() {
    for (handle, faults) in [(0, true), (1, false)] {
        let mut script = Script::default();
        let parent = script.device();
        let (memory, storage) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
        let (released, _) = script.pool(parent.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
        let handles = script.object();
        let controls = [script.storage(0x100), script.storage(0x100)];
        let target = storage + 0x1000;
        record_clears(
            &mut script,
            parent.device,
            (released, 0, 0x1000),
            controls[0],
            target,
            &[0],
            handles,
        );
        script.call("nvnMemoryPoolFinalize", &[Address(released)]);
        record_clears(
            &mut script,
            parent.device,
            (memory, 0, 0x1000),
            controls[1],
            target,
            &[1],
            handles + 8,
        );
        script.call(
            "nvnCommandBufferCallCommands",
            &[
                Address(parent.command_buffer),
                Value(1),
                Address(handles + handle * 8),
            ],
        );
        assert_eq!(halts(&script), faults, "handle {handle}");
    }
}

/// A recording without commands has a handle that calling accepts.
#[test]
#[ignore = "requires headless Vulkan"]
fn an_empty_recording_can_be_called() {
    let mut script = Script::default();
    let parent = script.device();
    let leaf = Address(script.object());
    let control = Address(script.storage(0x1000));
    let handle = script.object();
    script
        .call(
            "nvnCommandBufferInitialize",
            &[leaf, Address(parent.device)],
        )
        .call(
            "nvnCommandBufferAddControlMemory",
            &[leaf, control, Value(0x1000)],
        )
        .call("nvnCommandBufferBeginRecording", &[leaf])
        .call_with("nvnCommandBufferEndRecording", &[leaf], &[], Some(handle))
        .call(
            "nvnCommandBufferCallCommands",
            &[Address(parent.command_buffer), Value(1), Address(handle)],
        );
    script.submit_and_wait(&parent);
    assert!(!halts(&script));
}

#[test]
#[ignore = "requires headless Vulkan"]
fn texture_compare_accepts_a_never_initialized_object() {
    for mut script in [Script::release_7_3_2(), Script::default()] {
        let objects = script.device();
        let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
        let initialized = texture(&mut script, &objects, pool, 0, 4, 4);
        let uninitialized = script.object();
        let result = script.object();
        script.call_with(
            "nvnTextureCompare",
            &[Address(initialized), Address(uninitialized)],
            &[],
            Some(result),
        );
        let finished = run(&script);
        assert_eq!(finished.u64(result), 0);
    }
}

/// A byte copy keeps its texture after the source is finalized and another texture is made.
#[test]
#[ignore = "requires headless Vulkan"]
fn texture_copy_outlives_the_finalized_source() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let source = texture(&mut script, &objects, pool, 0, 4, 4);
    let copied = script.object();
    script
        .copy_object(source, copied)
        .call("nvnTextureFinalize", &[Address(source)])
        .call("nvnTextureFinalize", &[Address(source)]);
    texture(&mut script, &objects, pool, 0x200, 8, 8);
    let width = script.object();
    script.call_with("nvnTextureGetWidth", &[Address(copied)], &[], Some(width));
    assert_eq!(run(&script).u64(width), 4);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn texture_compare_keeps_copied_contents_after_reinitialization() {
    for mut script in [Script::release_7_3_2(), Script::default()] {
        let objects = script.device();
        let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
        let source = texture(&mut script, &objects, pool, 0, 4, 4);
        let copied = script.object();
        let builder = Address(script.object());
        let result = script.object();
        script
            .copy_object(source, copied)
            .call("nvnTextureBuilderSetDefaults", &[builder])
            .call(
                "nvnTextureBuilderSetDevice",
                &[builder, Address(objects.device)],
            )
            .call("nvnTextureBuilderSetFlags", &[builder, Value(0x10)])
            .call("nvnTextureBuilderSetSize2D", &[builder, Value(4), Value(4)])
            .call("nvnTextureBuilderSetFormat", &[builder, Value(0x25)])
            .call("nvnTextureBuilderSetStride", &[builder, Value(16)])
            .call(
                "nvnTextureBuilderSetStorage",
                &[builder, Address(pool), Value(0x100)],
            )
            .call("nvnTextureInitialize", &[Address(source), builder])
            .call_with(
                "nvnTextureCompare",
                &[Address(source), Address(copied)],
                &[],
                Some(result),
            );
        script.call("nvnTextureFinalize", &[Address(source)]);
        let replacement = texture(&mut script, &objects, pool, 0x200, 4, 4);
        let after_finalize = script.object();
        script.call_with(
            "nvnTextureCompare",
            &[Address(replacement), Address(copied)],
            &[],
            Some(after_finalize),
        );
        let finished = run(&script);
        assert_eq!(finished.u64(result), 0);
        assert_eq!(finished.u64(after_finalize), 0);
    }
}

/// Defaults reset the dimensions without changing the builder's device pointer or the bytes
/// past the builder.
#[test]
#[ignore = "requires headless Vulkan"]
fn texture_defaults_preserve_unwritten_builder_bytes() {
    let mut script = Script::default();
    script.device();
    let builder = script.object();
    let dimensions = script.object();
    let observed = script.object();
    script
        .data(builder, &[0xa5; 0x70])
        .call("nvnTextureBuilderSetDefaults", &[Address(builder)]);
    for (index, entry) in [
        "nvnTextureBuilderGetWidth",
        "nvnTextureBuilderGetHeight",
        "nvnTextureBuilderGetDepth",
    ]
    .into_iter()
    .enumerate()
    {
        script.call_with(
            entry,
            &[Address(builder)],
            &[],
            Some(dimensions + index as u64 * 8),
        );
    }
    script
        .observe(builder, observed)
        .observe(builder + 0x50, observed + 8);
    let finished = run(&script);
    for index in 0..3 {
        assert_eq!(finished.u64(dimensions + index * 8), 0);
    }
    assert_eq!(finished.u64(observed), 0xa5a5_a5a5_a5a5_a5a5);
    assert_eq!(finished.u64(observed + 8), 0xa5a5_a5a5_0000_0000);
}

/// Packaged-layout accessors preserve neighboring bytes and follow overlapping input/output writes.
#[test]
#[ignore = "requires headless Vulkan"]
fn packaged_layout_respects_output_extent_and_presence_nibble() {
    let mut script = Script::default();
    script.device();
    let observed = script.object();
    let results = script.object();
    for (index, packed) in [0xabc2u16, 0xabc0].into_iter().enumerate() {
        let builder = script.object();
        let output = script.object();
        script
            .data(builder + 0x48, &packed.to_le_bytes())
            .data(output, &[0xa5; 8])
            .call_with(
                "nvnTextureBuilderGetPackagedTextureLayout",
                &[Address(builder), Address(output)],
                &[],
                Some(results + index as u64 * 8),
            )
            .observe(output, observed + index as u64 * 8);
    }
    let builder = script.object();
    script
        .data(builder + 0x48, &0xabc2u16.to_le_bytes())
        .call_with(
            "nvnTextureBuilderGetPackagedTextureLayout",
            &[Address(builder), Address(builder + 0x48)],
            &[],
            Some(results + 16),
        )
        .observe(builder + 0x48, observed + 16);
    let builder = script.object();
    script
        .data(
            builder + 0x48,
            &[0xc2, 0xab, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5],
        )
        .call(
            "nvnTextureBuilderSetPackagedTextureLayout",
            &[Address(builder), Address(builder + 0x48)],
        )
        .observe(builder + 0x48, observed + 24);
    let finished = run(&script);
    assert_eq!(finished.u64(results), 2);
    assert_eq!(finished.u64(results + 8), 0);
    assert_eq!(finished.u64(results + 16), 0);
    assert_eq!(finished.u64(observed), 0xa5a5_a5a5_0000_0abc);
    assert_eq!(finished.u64(observed + 8), 0xa5a5_a5a5_0000_0000);
    assert_eq!(finished.u64(observed + 16), 0);
    assert_eq!(finished.u64(observed + 24), 0xa5a5_a5a5_a5a5_1111);
}

/// Setting storage clears the adjacent storage field without changing flags or later bytes.
#[test]
#[ignore = "requires headless Vulkan"]
fn pool_storage_resets_its_auxiliary_field() {
    const STORAGE: u64 = 0x1234_5678_9abc_d000;
    const SIZE: u64 = 0x1_0000_0000;
    let mut script = Script::default();
    script.device();
    let builder = script.object();
    let observed = script.object();
    script
        .data(builder + 0x18, &[0xa5; 16])
        .call(
            "nvnMemoryPoolBuilderSetStorage",
            &[Address(builder), Value(STORAGE), Value(SIZE)],
        )
        .call_with(
            "nvnMemoryPoolBuilderGetMemory",
            &[Address(builder)],
            &[],
            Some(observed),
        )
        .call_with(
            "nvnMemoryPoolBuilderGetSize",
            &[Address(builder)],
            &[],
            Some(observed + 8),
        )
        .observe(builder + 0x18, observed + 16)
        .observe(builder + 0x20, observed + 24);
    let finished = run(&script);
    assert_eq!(finished.u64(observed), STORAGE);
    assert_eq!(finished.u64(observed + 8), SIZE);
    assert_eq!(finished.u64(observed + 16), 0x0000_0000_a5a5_a5a5);
    assert_eq!(finished.u64(observed + 24), 0xa5a5_a5a5_a5a5_a5a5);
}

/// Physical pools report GPU no access even when the builder requests cached GPU access;
/// virtual pools report CPU no access, and stored flags carry the driver's reported-bit mask.
#[test]
#[ignore = "requires headless Vulkan"]
fn pool_access_modes_use_the_recorded_bit_8_polarity() {
    const ALL_ACCESS_BITS: u64 = 0x3f;
    const UNREPORTED: u64 = 1 << 30;
    const PAGE: u64 = 0x1000;
    let mut script = Script::default();
    let objects = script.device();
    let results = script.object();
    let cases = [
        (0, 0x22, true),
        (ALL_ACCESS_BITS | UNREPORTED, 0x22, true),
        (PHYSICAL | CPU_CACHED | GPU_CACHED, 0x10c, true),
        (VIRTUAL | CPU_UNCACHED | GPU_CACHED, 0x221, false),
    ];
    for (index, (flags, _, _)) in cases.into_iter().enumerate() {
        let builder = Address(script.object());
        let pool = Address(script.object());
        let storage = if flags & VIRTUAL != 0 {
            Value(0)
        } else {
            Address(script.storage(PAGE))
        };
        let result = results + index as u64 * 24;
        script
            .call("nvnMemoryPoolBuilderSetDefaults", &[builder])
            .call(
                "nvnMemoryPoolBuilderSetDevice",
                &[builder, Address(objects.device)],
            )
            .call("nvnMemoryPoolBuilderSetFlags", &[builder, Value(flags)])
            .call(
                "nvnMemoryPoolBuilderSetStorage",
                &[builder, storage, Value(PAGE)],
            )
            .call_with(
                "nvnMemoryPoolInitialize",
                &[pool, builder],
                &[],
                Some(result),
            )
            .call_with("nvnMemoryPoolGetFlags", &[pool], &[], Some(result + 8))
            .call_with("nvnMemoryPoolMap", &[pool], &[], Some(result + 16));
    }
    let finished = run(&script);
    for (index, (_, flags, cpu_visible)) in cases.into_iter().enumerate() {
        let result = results + index as u64 * 24;
        assert_eq!(finished.u64(result), 1);
        assert_eq!(finished.u64(result + 8), flags);
        assert_eq!(finished.u64(result + 16) != 0, cpu_visible);
    }
}
