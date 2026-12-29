//! VRAM-resident pool uploads, fault-driven readbacks, shader stores before a wait, and one-shot
//! staging through the real entries.
use super::{
    assert_signaled,
    fixture::{
        Address, CPU_CACHED, CPU_NO_ACCESS, CPU_UNCACHED, GPU_CACHED, Script, Value, run,
        run_without_sparse_buffers, texture,
    },
    state::{ampere, bind_ampere_program},
};
use jinnxd_shader::device_address::SEGMENT_UNIT_BYTES;

const COMPUTE: u8 = 5;

/// CPU writes to a CPU-cached pool between submitted copies reach each later copy.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_cached_rewrites_reach_later_gpu_copies() {
    const FIRST: u64 = 0x1122_3344_5566_7788;
    const SECOND: u64 = 0x99aa_bbcc_ddee_ff00;
    const THIRD: u64 = 0x0102_0304_0506_0708;

    let mut script = Script::default();
    let objects = script.device();
    let (_, src) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x2000);
    let (_, dst) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x2000);
    let [p2, p3, observed] = [script.object(), script.object(), script.object()];
    script
        .data(src, &FIRST.to_le_bytes())
        .data(p2, &SECOND.to_le_bytes())
        .data(p3, &THIRD.to_le_bytes());

    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[buffer, Address(src), Address(dst), Value(8), Value(0)],
    );
    script.submit_and_wait(&objects);

    script.copy_words(p2, src, 1).call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[buffer, Address(src), Address(dst + 8), Value(8), Value(0)],
    );
    script.submit_and_wait(&objects);

    script.copy_words(p3, src, 1).call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[buffer, Address(src), Address(dst + 16), Value(8), Value(0)],
    );
    script.submit_and_wait(&objects);

    script
        .observe(dst, observed)
        .observe(dst + 8, observed + 8)
        .observe(dst + 16, observed + 16);
    let finished = run(&script);
    assert_eq!(finished.u64(observed), FIRST);
    assert_eq!(finished.u64(observed + 8), SECOND);
    assert_eq!(finished.u64(observed + 16), THIRD);
}

/// The CPU reads the word a GPU copy wrote into a CPU-cached pool, and a CPU write over it
/// afterwards reaches a later GPU copy.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_reads_gpu_writes_then_cpu_writes_reach_gpu() {
    const GPU_WORD: u32 = 0xaabb_ccdd;
    const CPU_NEW: u64 = 0x1357_2468_9abc_def0;

    let mut script = Script::default();
    let objects = script.device();
    let (_, pool) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x4000);
    let (_, out) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let target = pool + 0x100;
    let [cpu_payload, cpu_seen, observed] = [script.object(), script.object(), script.object()];
    script
        .data(target, &0u64.to_le_bytes())
        .data(cpu_payload, &CPU_NEW.to_le_bytes());

    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferClearBuffer",
        &[
            buffer,
            Address(target),
            Value(4),
            Value(u64::from(GPU_WORD)),
        ],
    );
    script.submit_and_wait(&objects);

    script
        .copy_words(target, cpu_seen, 1)
        .copy_words(cpu_payload, target, 1)
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[buffer, Address(target), Address(out), Value(8), Value(0)],
        );
    script.submit_and_wait(&objects);

    script
        .observe(cpu_seen, observed)
        .observe(out, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.u64(observed), u64::from(GPU_WORD));
    assert_eq!(finished.u64(observed + 8), CPU_NEW);
}

/// A word a compute shader stores through a pointer read from a storage buffer is in the pool
/// when the CPU reads it after the queue's sync wait.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn shader_stores_reach_cpu_reads_after_a_sync_wait() {
    const STORED: u32 = 0xdead_beef;
    const fn storage_address(offset: u64) -> [[u64; 2]; 2] {
        [
            [offset << 38 | 0x0000_7a02, ampere::SCHEDULE | 0xf00],
            [(offset + 4) << 38 | 0x0001_7a02, ampere::SCHEDULE | 0xf00],
        ]
    }
    const COMPUTE_ADDRESS: [[u64; 2]; 2] = storage_address(0x10);
    const LOAD_POINTER: [u64; 2] = [0x0000_003f_0002_7981, 0x000f_c800_0c1e_0b00];

    let mut script = Script::api_231();
    let objects = script.device();
    let (_, backing) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x1000);
    let (_, storage) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x1000);
    let target = backing + 0x80;
    let [cpu_read, observed] = [script.object(), script.object()];
    script
        .data(target, &0u64.to_le_bytes())
        .pointer(storage, target);

    let mut control = [0; 0xd8];
    for at in [0x58, 0x5c, 0x60, 0xa8, 0xb2] {
        control[at] = 1;
    }
    control[0xba] = 32;
    let code = [
        COMPUTE_ADDRESS[0],
        COMPUTE_ADDRESS[1],
        LOAD_POINTER,
        ampere::mov(4, STORED),
        [0x0000_0004_0200_7986, 0x000f_c800_0c10_093f], // STG.E [R2.64+URZ], R4
        ampere::EXIT,
    ];
    bind_ampere_program(
        &mut script,
        &objects,
        &[(COMPUTE, code.iter().flatten().copied().collect(), control)],
    );
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferBindStorageBuffer",
            &[
                buffer,
                Value(u64::from(COMPUTE)),
                Value(0),
                Address(storage),
                Value(256),
            ],
        )
        .call(
            "nvnCommandBufferDispatchCompute",
            &[buffer, Value(1), Value(1), Value(1)],
        );
    let waited = script.submit_and_wait(&objects);
    script
        .copy_words(target, cpu_read, 1)
        .observe(cpu_read, observed);

    let finished = run(&script);
    assert_signaled(finished.u64(waited));
    assert_eq!(finished.u64(observed), u64::from(STORED));
}

/// A texture uploaded from a staging pool keeps its texels after the staging pool is
/// finalized.
#[test]
#[ignore = "requires headless Vulkan"]
fn uploaded_texels_outlive_their_finalized_staging_pool() {
    let texels: Vec<u8> = (0..64u8)
        .map(|i| i.wrapping_mul(3).wrapping_add(1))
        .collect();
    let mut script = Script::default();
    let objects = script.device();
    let (staging_pool, staging_addr) =
        script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (tex_pool, _) = script.pool(objects.device, CPU_NO_ACCESS | GPU_CACHED, 0x1000);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let tex = texture(&mut script, &objects, tex_pool, 0, 4, 4);
    let region = script.object();
    let observed = script.object();
    script.data(staging_addr, &texels).data(
        region,
        &[0u32, 0, 0, 4, 4, 1].map(u32::to_le_bytes).concat(),
    );

    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferCopyBufferToTexture",
        &[
            buffer,
            Address(staging_addr),
            Address(tex),
            Value(0),
            Address(region),
            Value(0),
        ],
    );
    script.submit_and_wait(&objects);
    script
        .call("nvnMemoryPoolFinalize", &[Address(staging_pool)])
        .call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                buffer,
                Address(tex),
                Value(0),
                Address(region),
                Address(output),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    for offset in (0..64).step_by(8) {
        script.observe(output + offset, observed + offset);
    }

    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 64), texels);
}

/// Coalescing nearby completed GPU-written pages during a readback leaves CPU-written pages
/// between them intact while delivering every coalesced GPU write.
#[test]
#[ignore = "requires headless Vulkan"]
fn coalesced_readback_keeps_cpu_pages_between_gpu_writes() {
    const PAGE0_GPU: u32 = 0x1111_2222;
    const PAGE1_CPU: u64 = 0x5555_6666_7777_8888;
    const PAGE2_GPU: u32 = 0x3333_4444;

    let mut script = Script::default();
    let objects = script.device();
    let (_, pool) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x3000);
    let [cpu_payload, seen0, seen1, seen2, observed] = [
        script.object(),
        script.object(),
        script.object(),
        script.object(),
        script.object(),
    ];
    script.data(cpu_payload, &PAGE1_CPU.to_le_bytes());

    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferClearBuffer",
            &[buffer, Address(pool), Value(4), Value(u64::from(PAGE0_GPU))],
        )
        .call(
            "nvnCommandBufferClearBuffer",
            &[
                buffer,
                Address(pool + 0x2000),
                Value(4),
                Value(u64::from(PAGE2_GPU)),
            ],
        );
    script.submit_and_wait(&objects);

    script
        .copy_words(cpu_payload, pool + 0x1000, 1)
        .copy_words(pool, seen0, 1)
        .copy_words(pool + 0x1000, seen1, 1)
        .copy_words(pool + 0x2000, seen2, 1)
        .observe(seen0, observed)
        .observe(seen1, observed + 8)
        .observe(seen2, observed + 16);
    let finished = run(&script);
    assert_eq!(finished.u64(observed), u64::from(PAGE0_GPU));
    assert_eq!(finished.u64(observed + 8), PAGE1_CPU);
    assert_eq!(finished.u64(observed + 16), u64::from(PAGE2_GPU));
}

/// Repeated GPU writes and CPU reads on the same page deliver each new value through the
/// hot-page readback ring without disturbing neighboring CPU-owned pages.
#[test]
#[ignore = "requires headless Vulkan"]
fn hot_page_readback_repeats_deliver_updated_gpu_writes() {
    const FIRST_GPU: u32 = 0x1020_3040;
    const SECOND_GPU: u32 = 0x5060_7080;
    const THIRD_GPU: u32 = 0x90a0_b0c0;
    const NEIGHBOR_CPU: u64 = 0xface_b00c_1234_5678;

    let mut script = Script::default();
    let objects = script.device();
    let (_, pool) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x2000);
    let [cpu_payload, seen1, seen2, seen3, neighbor_seen, observed] = [
        script.object(),
        script.object(),
        script.object(),
        script.object(),
        script.object(),
        script.object(),
    ];
    script.data(cpu_payload, &NEIGHBOR_CPU.to_le_bytes());

    let buffer = Address(objects.command_buffer);
    script.copy_words(cpu_payload, pool + 0x1000, 1);

    for &(value, dst) in &[(FIRST_GPU, seen1), (SECOND_GPU, seen2), (THIRD_GPU, seen3)] {
        script.call(
            "nvnCommandBufferClearBuffer",
            &[buffer, Address(pool), Value(4), Value(u64::from(value))],
        );
        script.submit_and_wait(&objects);
        script.copy_words(pool, dst, 1);
    }

    script
        .copy_words(pool + 0x1000, neighbor_seen, 1)
        .observe(seen1, observed)
        .observe(seen2, observed + 8)
        .observe(seen3, observed + 16)
        .observe(neighbor_seen, observed + 24);
    let finished = run(&script);
    assert_eq!(finished.u64(observed), u64::from(FIRST_GPU));
    assert_eq!(finished.u64(observed + 8), u64::from(SECOND_GPU));
    assert_eq!(finished.u64(observed + 16), u64::from(THIRD_GPU));
    assert_eq!(finished.u64(observed + 24), NEIGHBOR_CPU);
}

/// A CPU write to a second page of a resident chunk between two submissions in the same open
/// epoch reaches the second copy without disturbing the earlier copy on segment devices.
#[test]
#[ignore = "requires headless Vulkan"]
fn same_epoch_cpu_rewrite_never_hoists_before_earlier_copy() {
    const FIRST: u64 = 0x1111_2222_3333_4444;
    const SECOND: u64 = 0xaaaa_bbbb_cccc_dddd;

    let mut script = Script::default();
    let objects = script.device();
    let (_, src) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x2000);
    let (_, dst) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x2000);
    let [p2, observed] = [script.object(), script.object()];
    script
        .data(src, &FIRST.to_le_bytes())
        .data(p2, &SECOND.to_le_bytes());

    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[buffer, Address(src), Address(dst), Value(8), Value(0)],
    );
    script.submit(&objects);

    script.copy_words(p2, src + 0x1000, 1).call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[
            buffer,
            Address(src + 0x1000),
            Address(dst + 8),
            Value(8),
            Value(0),
        ],
    );
    script.submit_and_wait(&objects);

    script.observe(dst, observed).observe(dst + 8, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.u64(observed), FIRST);
    assert_eq!(finished.u64(observed + 8), SECOND);
}

/// A CPU write after a GPU write reaches the GPU even when it restores the bytes the page held
/// before the GPU write.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_rewrite_after_gpu_write_reaches_the_gpu() {
    const VAL_A: u64 = 0x1234_5678_9abc_def0;
    const VAL_B: u32 = 0xdead_beef;

    let mut script = Script::default();
    let objects = script.device();
    let (_, pool) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x2000);
    let (_, out) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let [pay_a, observed] = [script.object(), script.object()];
    script.data(pay_a, &VAL_A.to_le_bytes());

    let buffer = Address(objects.command_buffer);
    script.copy_words(pay_a, pool, 1).call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[buffer, Address(pool), Address(out), Value(8), Value(0)],
    );
    script.submit_and_wait(&objects);
    // The GPU overwrites the page with VAL_B.
    script.call(
        "nvnCommandBufferClearBuffer",
        &[buffer, Address(pool), Value(8), Value(u64::from(VAL_B))],
    );
    script.submit_and_wait(&objects);

    // The CPU writes VAL_A again; the GPU must see VAL_A, not VAL_B.
    script.copy_words(pay_a, pool, 1).call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[buffer, Address(pool), Address(out), Value(8), Value(0)],
    );
    script.submit_and_wait(&objects);

    script.observe(out, observed);
    let finished = run(&script);
    assert_eq!(finished.u64(observed), VAL_A);
}

/// Two pools whose storage overlaps each read a CPU write to the shared page, whichever reads it
/// first, when the write is the driver's own store of an answer into the page.
#[test]
#[ignore = "requires headless Vulkan"]
fn overlapping_pools_each_read_a_cpu_write() {
    /// `nvnDeviceGetInteger`'s API major version, which is not zero.
    const API_MAJOR_VERSION: u64 = 0;
    let mut script = Script::default();
    let objects = script.device();
    // `first` holds pages 0 and 1 of the storage, `second` pages 1 and 2.
    let storage = script.storage(0x3000);
    let flags = CPU_CACHED | GPU_CACHED;
    script.pool_over(objects.device, flags, storage, 0x2000);
    script.pool_over(objects.device, flags, storage + 0x1000, 0x2000);
    let (_, out) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x2000);
    let [expected, from_first, from_second] = [script.object(), script.object(), script.object()];
    let buffer = Address(objects.command_buffer);
    let copy = |script: &mut Script, from: u64, to: u64, size: u64| {
        script.call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[buffer, Address(from), Address(to), Value(size), Value(0)],
        );
    };
    // Each pool's chunk starts with a read of a page only it holds.
    copy(&mut script, storage, out, 8);
    copy(&mut script, storage + 0x2000, out + 8, 8);
    script.submit_and_wait(&objects);
    // The shared page's last word, written by the driver and read through `first`, then
    // through `second`.
    let shared = storage + 0x1ff8;
    let get_integer = |script: &mut Script, to: u64| {
        script.call(
            "nvnDeviceGetInteger",
            &[
                Address(objects.device),
                Value(API_MAJOR_VERSION),
                Address(to),
            ],
        );
    };
    get_integer(&mut script, expected);
    get_integer(&mut script, shared);
    copy(&mut script, storage + 0xff8, out, 0x1008);
    copy(&mut script, shared, out + 0x1800, 16);
    script.submit_and_wait(&objects);

    script
        .observe(out + 0x1000, from_first)
        .observe(out + 0x1800, from_second);
    let finished = run_without_sparse_buffers(&script);
    let expected = finished.u64(expected);
    assert_ne!(expected, 0);
    assert_eq!(finished.u64(from_first), expected);
    assert_eq!(finished.u64(from_second), expected);
}

/// Pools that share a 64 KiB unit of the address segments see the CPU's and the GPU's bytes in
/// it: after the first pool's chunk arrived over the unit before the second pool shared it,
/// through copies that cross from the first pool's chunk into the shared unit, and after the
/// second pool is finalized.
#[test]
#[ignore = "requires headless Vulkan"]
fn pools_sharing_a_unit_see_its_cpu_and_gpu_bytes() {
    const INTERIOR: u64 = 0x1122_3344_5566_7788;
    const EDGE: [u64; 3] = [
        0x99aa_bbcc_ddee_ff00,
        0x0f1e_2d3c_4b5a_6978,
        0x7766_5544_3322_1100,
    ];
    const NEIGHBOUR: u64 = 0x0102_0304_0506_0708;
    const CLEARED: u32 = 0x5a5a_5a5a;
    let mut script = Script::default();
    let objects = script.device();
    let flags = CPU_CACHED | GPU_CACHED;
    // `first` holds one whole unit and the first page of the next, `second` the rest of that
    // unit and one more.
    script.align_storage(SEGMENT_UNIT_BYTES);
    let first = script.storage(3 * SEGMENT_UNIT_BYTES);
    let edge = first + SEGMENT_UNIT_BYTES;
    let second = edge + 0x1000;
    let (_, out) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let [payload, observed] = [script.object(), script.object()];
    script
        .data(edge - 8, &INTERIOR.to_le_bytes())
        .data(edge, &EDGE[0].to_le_bytes())
        .data(second, &NEIGHBOUR.to_le_bytes())
        .data(payload, &EDGE[1].to_le_bytes())
        .data(payload + 8, &EDGE[2].to_le_bytes());
    let buffer = Address(objects.command_buffer);
    let copy = |script: &mut Script, from: u64, to: u64, size: u64| {
        script.call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[buffer, Address(from), Address(to), Value(size), Value(0)],
        );
    };
    script.pool_over(objects.device, flags, first, SEGMENT_UNIT_BYTES + 0x1000);
    copy(&mut script, first, out, 8);
    script.submit_and_wait(&objects);

    let neighbour = script.pool_over(
        objects.device,
        flags,
        second,
        2 * SEGMENT_UNIT_BYTES - 0x1000,
    );
    copy(&mut script, edge - 8, out + 0x100, 16);
    copy(&mut script, second, out + 0x110, 8);
    script.call(
        "nvnCommandBufferClearBuffer",
        &[
            buffer,
            Address(second + 8),
            Value(8),
            Value(u64::from(CLEARED)),
        ],
    );
    script.submit_and_wait(&objects);

    script.copy_words(payload, edge, 1);
    copy(&mut script, edge - 8, out + 0x120, 16);
    script.submit_and_wait(&objects);

    script.call("nvnMemoryPoolFinalize", &[Address(neighbour)]);
    script.copy_words(payload + 8, edge, 1);
    copy(&mut script, edge - 8, out + 0x130, 16);
    script.submit_and_wait(&objects);

    let cleared = u64::from(CLEARED) << 32 | u64::from(CLEARED);
    let expected = [
        (out + 0x100, INTERIOR),
        (out + 0x108, EDGE[0]),
        (out + 0x110, NEIGHBOUR),
        (second + 8, cleared),
        (out + 0x120, INTERIOR),
        (out + 0x128, EDGE[1]),
        (out + 0x130, INTERIOR),
        (out + 0x138, EDGE[2]),
    ];
    for (index, &(from, _)) in expected.iter().enumerate() {
        script.observe(from, observed + 8 * index as u64);
    }
    let finished = run(&script);
    for (index, (from, value)) in expected.into_iter().enumerate() {
        assert_eq!(
            finished.u64(observed + 8 * index as u64),
            value,
            "{from:#x}"
        );
    }
}

/// The CPU stores into pages the GPU has yet to clear: the clears wait behind long copies, their
/// commands were the first to use the pool's memory, and later copies read both. Neither the
/// clears nor the stores are lost.
#[test]
#[ignore = "requires headless Vulkan"]
fn stores_beside_unfinished_clears_keep_both() {
    const POOLS: usize = 8;
    const STORED_AT: u64 = 0x800;
    const CLEARED: u32 = 0x5a5a_5a5a;
    const STORED: u64 = 0x0102_0304_0506_0708;
    const LONG_BYTES: u64 = 0x400_0000;
    const LONG_COPIES: u64 = 200;
    const DELAY_WORDS: u64 = 0x5_0000;
    /// `NVN_SYNC_WAIT_RESULT_TIMEOUT_EXPIRED`.
    const TIMEOUT_EXPIRED: u64 = 2;
    let mut script = Script::default();
    let objects = script.device();
    let flags = CPU_CACHED | GPU_CACHED;
    let pools = [(); POOLS].map(|()| {
        script.align_storage(SEGMENT_UNIT_BYTES);
        script.pool(objects.device, flags, SEGMENT_UNIT_BYTES)
    });
    let (_, long) = script.pool(objects.device, CPU_NO_ACCESS | GPU_CACHED, 2 * LONG_BYTES);
    let (_, out) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let [payload, observed] = [(); 2].map(|()| script.storage(0x1000));
    let [delay_from, delay_to] = [(); 2].map(|()| script.storage(DELAY_WORDS * 8));
    let handles = script.storage(LONG_COPIES * 8);
    let (event_pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (event, _) = super::sync::event(&mut script, event_pool, 0);
    let [begun, clears_wait] = [(); 2].map(|()| script.object());
    script.data(payload, &STORED.to_le_bytes());
    let buffer = Address(objects.command_buffer);
    let copy = |script: &mut Script, from: u64, to: u64, size: u64| {
        script.call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[buffer, Address(from), Address(to), Value(size), Value(0)],
        );
    };
    copy(&mut script, long, long + LONG_BYTES, LONG_BYTES);
    script.submit_and_wait(&objects);

    super::sync::signal(&mut script, &objects, event, 0, 2, 1);
    script.submit(&objects);
    copy(&mut script, long, long + LONG_BYTES, LONG_BYTES);
    script
        .call("nvnCommandBufferBarrier", &[buffer, Value(0x11)])
        .call_with(
            "nvnCommandBufferEndRecording",
            &[buffer],
            &[],
            Some(handles),
        )
        // Each word reads the one before it, so every handle becomes the first.
        .copy_words(handles, handles + 8, LONG_COPIES - 1)
        .call(
            "nvnQueueSubmitCommands",
            &[Address(objects.queue), Value(LONG_COPIES), Address(handles)],
        )
        .call("nvnCommandBufferBeginRecording", &[buffer]);
    for (_, storage) in pools {
        script.call(
            "nvnCommandBufferClearBuffer",
            &[
                buffer,
                Address(storage),
                Value(8),
                Value(u64::from(CLEARED)),
            ],
        );
    }
    script.submit(&objects);
    script
        .fence(&objects)
        .poll("nvnEventGetValue", &[Address(event)], 1, begun);
    for (pool, storage) in pools {
        script
            .copy_words(delay_from, delay_to, DELAY_WORDS)
            .copy_words(payload, storage + STORED_AT, 1)
            .call(
                "nvnMemoryPoolFlushMappedRange",
                &[Address(pool), Value(STORED_AT), Value(8)],
            );
    }
    script.call_with(
        "nvnSyncWait",
        &[Address(objects.sync), Value(0)],
        &[],
        Some(clears_wait),
    );
    for (index, (_, storage)) in pools.into_iter().enumerate() {
        let read = out + index as u64 * 16;
        copy(&mut script, storage, read, 8);
        copy(&mut script, storage + STORED_AT, read + 8, 8);
    }
    script.submit_and_wait(&objects);
    for word in 0..2 * POOLS as u64 {
        script.observe(out + word * 8, observed + word * 8);
    }
    let finished = run(&script);
    if finished.u64(clears_wait) != TIMEOUT_EXPIRED {
        eprintln!("inconclusive: the clears finished before the stores");
    }
    let cleared = u64::from(CLEARED) << 32 | u64::from(CLEARED);
    for index in 0..POOLS as u64 {
        let [clear, store] = [0, 8].map(|at| finished.u64(observed + index * 16 + at));
        assert_eq!((clear, store), (cleared, STORED), "pool {index}");
    }
}

/// A game that moves an initialized buffer by storing a new offset in it gets the addresses of
/// the new place, not those of the place the buffer was initialized at.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_stored_buffer_offset_moves_both_buffer_addresses() {
    const OFFSET_FIELD: u64 = 0x18;
    const FIRST: u64 = 0x100;
    const MOVED: u64 = 0x300;

    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, 0x1000);
    let [builder, buffer, moved] = [script.object(), script.object(), script.object()];
    let [first_map, map, address] = [script.object(), script.object(), script.object()];
    script
        .data(moved, &MOVED.to_le_bytes())
        .call("nvnBufferBuilderSetDefaults", &[Address(builder)])
        .call(
            "nvnBufferBuilderSetDevice",
            &[Address(builder), Address(objects.device)],
        )
        .call(
            "nvnBufferBuilderSetStorage",
            &[Address(builder), Address(pool), Value(FIRST), Value(0x100)],
        )
        .call("nvnBufferInitialize", &[Address(buffer), Address(builder)])
        .call_with("nvnBufferMap", &[Address(buffer)], &[], Some(first_map))
        .copy_words(moved, buffer + OFFSET_FIELD, 1)
        .call_with("nvnBufferMap", &[Address(buffer)], &[], Some(map))
        .call_with(
            "nvnBufferGetAddress",
            &[Address(buffer)],
            &[],
            Some(address),
        );

    let finished = run(&script);
    assert_eq!(finished.u64(map), finished.u64(first_map) + MOVED - FIRST);
    assert_eq!(finished.u64(address), finished.u64(map));
}
