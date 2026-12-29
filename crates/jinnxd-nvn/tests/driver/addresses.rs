//! Ampere global memory accessed through a pointer loaded from a storage buffer.
use super::{
    COLOR_TEXELS, assert_signaled, clear_texels,
    fixture::{
        Address, CPU_CACHED, CPU_NO_ACCESS, CPU_UNCACHED, GPU_CACHED, GPU_NO_ACCESS, Objects,
        PHYSICAL, Script, Value, run, texture,
    },
    state::{
        RED, WIDTH, ampere, bind_ampere_program, bind_mesh_triangle, bind_mesh_triangle_after,
        bind_sampled_texture, pixels, point, scene_targets,
    },
    texels::{FORMAT_RGBA8, TARGET_2D, TARGET_3D, read_back, texture_at_offset},
    virtual_pools::{AMPERE_GENERIC_STORAGE_CLASS, PAGE, Request, map_pool, reserve_virtual_pool},
};
use jinnxd_shader::device_address::SEGMENT_UNIT_BYTES;

const COMPUTE: u8 = 5;
const FRAGMENT: u8 = 1;
const POOL_FLAGS: u64 = CPU_UNCACHED | GPU_CACHED;
const BUFFER_BYTES: u64 = 256;
/// Byte offset the compute fixture writes in its bound storage buffer.
pub(super) const RESULT_OFFSET: u64 = 8;
const UNWRITTEN: [u8; 4] = [0xff; 4];

/// Loads the low and high words of storage binding zero's address into R0 and R1.
const fn storage_address(offset: u64) -> [[u64; 2]; 2] {
    [
        [offset << 38 | 0x0000_7a02, ampere::SCHEDULE | 0xf00],
        [(offset + 4) << 38 | 0x0001_7a02, ampere::SCHEDULE | 0xf00],
    ]
}

const COMPUTE_ADDRESS: [[u64; 2]; 2] = storage_address(0x10);
const FRAGMENT_ADDRESS: [[u64; 2]; 2] = storage_address(0x510);
// LDG.E.64 R2, [R0.64+URZ]
const LOAD_POINTER: [u64; 2] = [0x0000_003f_0002_7981, 0x000f_c800_0c1e_0b00];
// STG.E [R0.64+8], R4
const STORE_RESULT: [u64; 2] = [
    (RESULT_OFFSET << 40) | 0x0000_0004_0000_7986,
    0x000f_c800_0c10_093f,
];

/// The control of a compute program with `threads` invocations per workgroup, one storage
/// buffer and `textures` texture handles.
fn compute_control(threads: u8, textures: u8) -> [u8; 0xd8] {
    let mut control = [0; 0xd8];
    for at in [0x5c, 0x60, 0xa8, 0xb2] {
        control[at] = 1;
    }
    control[0x58] = threads;
    // The packed bank holds the 16-byte group header, one storage descriptor and the handles.
    control[0xb3] = textures;
    control[0xba] = 32 + 8 * textures;
    control
}

fn bind_compute(script: &mut Script, objects: &Objects, code: &[[u64; 2]], textures: u8) -> u64 {
    bind_ampere_program(
        script,
        objects,
        &[(
            COMPUTE,
            code.iter().flatten().copied().collect(),
            compute_control(1, textures),
        )],
    )
}

/// The bound buffer holds the pointer at byte zero and receives the word at `RESULT_OFFSET`.
pub(super) fn bind_compute_read(script: &mut Script, objects: &Objects) {
    bind_compute(
        script,
        objects,
        &[
            COMPUTE_ADDRESS[0],
            COMPUTE_ADDRESS[1],
            LOAD_POINTER,
            [0x0000_003f_0204_7981, 0x000f_c800_0c1e_0900], // LDG.E R4, [R2.64+URZ]
            STORE_RESULT,
            ampere::EXIT,
        ],
        0,
    );
}

fn bind_storage(script: &mut Script, objects: &Objects, stage: u8, storage: u64) {
    script.call(
        "nvnCommandBufferBindStorageBuffer",
        &[
            Address(objects.command_buffer),
            Value(u64::from(stage)),
            Value(0),
            Address(storage),
            Value(BUFFER_BYTES),
        ],
    );
}

/// Dispatches one invocation with `storage` at compute storage binding zero.
pub(super) fn dispatch_address_test(script: &mut Script, objects: &Objects, storage: u64) {
    bind_storage(script, objects, COMPUTE, storage);
    script.call(
        "nvnCommandBufferDispatchCompute",
        &[
            Address(objects.command_buffer),
            Value(1),
            Value(1),
            Value(1),
        ],
    );
}

/// A computed address reaches a live pool and reads zero outside the units of live pools.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn compute_address_reads_follow_pool_lifetimes() {
    const OUTSIDE_POOLS: u64 = 1 << 39;
    const WORD: [u8; 4] = [0x89, 0xab, 0xcd, 0xef];
    let mut script = Script::api_231();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (pool, backing) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    let word = backing + 0x34;
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (_, storage) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    let [mapped, outside, finalized] = [0, 1, 2].map(|index| storage + index * BUFFER_BYTES);
    script
        .data(word, &WORD)
        .pointer(mapped, word)
        .data(outside, &OUTSIDE_POOLS.to_le_bytes())
        .pointer(finalized, word);
    bind_compute_read(&mut script, &objects);
    for buffer in [mapped, outside, finalized] {
        script.data(buffer + RESULT_OFFSET, &UNWRITTEN);
    }
    dispatch_address_test(&mut script, &objects, mapped);
    dispatch_address_test(&mut script, &objects, outside);
    script.submit_and_wait(&objects);
    script.call("nvnMemoryPoolFinalize", &[Address(pool)]);
    dispatch_address_test(&mut script, &objects, finalized);
    script.submit_and_wait(&objects);

    let finished = run(&script);
    assert_eq!(finished.bytes(mapped + RESULT_OFFSET, 4), WORD);
    assert_eq!(finished.bytes(outside + RESULT_OFFSET, 4), [0; 4]);
    assert_eq!(finished.bytes(finalized + RESULT_OFFSET, 4), [0; 4]);
}

/// Two pools share a 64 KiB unit; after the first is finalized, a computed address still reads
/// the second pool's word.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn address_reads_outlive_the_finalized_neighbour_in_a_unit() {
    const WORD: [u8; 4] = [0x21, 0x43, 0x65, 0x87];
    let mut script = Script::api_231();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (first, first_backing) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    let (_, second_backing) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    let word = second_backing + 0x34;
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (_, storage) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    script
        .data(word, &WORD)
        .pointer(storage, word)
        .data(storage + RESULT_OFFSET, &UNWRITTEN);
    bind_compute_read(&mut script, &objects);
    script.call("nvnMemoryPoolFinalize", &[Address(first)]);
    dispatch_address_test(&mut script, &objects, storage);
    script.submit_and_wait(&objects);

    assert_eq!(
        first_backing / SEGMENT_UNIT_BYTES,
        second_backing / SEGMENT_UNIT_BYTES
    );
    let finished = run(&script);
    assert_eq!(finished.bytes(storage + RESULT_OFFSET, 4), WORD);
}

/// `REDUX.SUM` in a workgroup of two warps, the second with its last 24 lanes exited, sums each
/// warp's active lanes on its own, also where one host subgroup holds both warps.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn warp_reductions_sum_each_warps_active_lanes() {
    const THREADS: u8 = 64;
    const ACTIVE: u32 = 40;
    let code = [
        [0x7919, ampere::SCHEDULE | 0x2100], // S2R R0, SR_TID.X
        [
            (u64::from(ACTIVE) << 32) | 0x780c,
            ampere::SCHEDULE | 0x03f0_6070,
        ], // ISETP.GE.U32.AND P0, PT, R0, ACTIVE, PT
        [0x094d, ampere::EXIT[1]],           // @P0 EXIT
        [0x0004_73c4, ampere::SCHEDULE | 0xc000], // REDUX.SUM UR4, R0
        [0x0000_0004_0005_7c02, ampere::SCHEDULE | 0x0800_0f00], // MOV R5, UR4
        ampere::mov(3, 4),
        [0x0000_0400_0002_7625, ampere::SCHEDULE | 0x078e_0003], // IMAD.WIDE.U32 R2, R0, R3, c[0][0x10]
        [0x0000_0005_0200_7986, ampere::SCHEDULE | 0x0c10_093f], // STG.E [R2.64], R5
        ampere::EXIT,
    ];
    let mut script = Script::api_231();
    let objects = script.device();
    let (_, storage) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    script.data(storage, &[0xff; BUFFER_BYTES as usize]);
    bind_ampere_program(
        &mut script,
        &objects,
        &[(
            COMPUTE,
            code.iter().flatten().copied().collect(),
            compute_control(THREADS, 0),
        )],
    );
    dispatch_address_test(&mut script, &objects, storage);
    script.submit_and_wait(&objects);

    let finished = run(&script);
    let word = |lane: u32| {
        let bytes = finished.bytes(storage + 4 * u64::from(lane), 4);
        u32::from_le_bytes(bytes.try_into().unwrap())
    };
    let first_warp: u32 = (0..32).sum();
    let second_warp: u32 = (32..ACTIVE).sum();
    for lane in 0..u32::from(THREADS) {
        let expected = match lane {
            0..32 => first_warp,
            32..ACTIVE => second_warp,
            _ => u32::MAX,
        };
        assert_eq!(word(lane), expected, "lane {lane}");
    }
}

/// A storage buffer over an uncached pool's bytes that crosses a 64 MiB import cell boundary
/// takes a compute dispatch's write past the boundary, which a later dispatch and the CPU read,
/// with a uniform update into the pool between them.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn storage_written_across_an_import_cell_reaches_readers() {
    const CELL: u64 = 64 << 20;
    /// Where the fixture's module starts in its cell, which the test checks below.
    const MODULE_IN_CELL: u64 = 5 << 20;
    const WORD: [u8; 4] = [0x89, 0xab, 0xcd, 0xef];
    const UPDATED: [u8; 4] = [0x10, 0x32, 0x54, 0x76];
    let mut script = Script::api_231();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let before = script.storage(0);
    script.storage(CELL - MODULE_IN_CELL - SEGMENT_UNIT_BYTES - before);
    let (pool, backing) = script.pool(objects.device, POOL_FLAGS, 2 * SEGMENT_UNIT_BYTES);
    let boundary = backing + SEGMENT_UNIT_BYTES;
    let word = backing + 0x100;
    let update = script.object();
    let gpu_address = script.object();
    // `first` writes its result past the boundary; `second` reads that result.
    let first = boundary - RESULT_OFFSET;
    let second = boundary - 0x40;
    script
        .data(word, &WORD)
        .data(update, &UPDATED)
        .pointer(first, word)
        .pointer(second, first + RESULT_OFFSET)
        .data(first + RESULT_OFFSET, &UNWRITTEN)
        .data(second + RESULT_OFFSET, &UNWRITTEN)
        .call_with(
            "nvnMemoryPoolGetBufferAddress",
            &[Address(pool)],
            &[],
            Some(gpu_address),
        );
    bind_compute_read(&mut script, &objects);
    dispatch_address_test(&mut script, &objects, first);
    script.call(
        "nvnCommandBufferUpdateUniformBuffer",
        &[
            Address(objects.command_buffer),
            Address(word),
            Value(0x100),
            Value(0),
            Value(4),
            Address(update),
        ],
    );
    dispatch_address_test(&mut script, &objects, second);
    script.submit_and_wait(&objects);

    let finished = run(&script);
    let pool_address = finished.u64(gpu_address);
    assert_eq!((pool_address + SEGMENT_UNIT_BYTES) % CELL, 0);
    assert_eq!(finished.bytes(first + RESULT_OFFSET, 4), WORD);
    assert_eq!(finished.bytes(second + RESULT_OFFSET, 4), WORD);
    assert_eq!(finished.bytes(word, 4), UPDATED);
}

/// A copy into a cached pool that a program accessing addresses bound before its chunk existed
/// reaches a later copy out of it and the CPU.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn cached_pool_copies_after_address_programs_reach_readers() {
    const WORD: u64 = 0x1357_9bdf_2468_ace0;
    const BYTES: u64 = size_of::<u64>() as u64;
    let mut script = Script::api_231();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (_, cached) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, SEGMENT_UNIT_BYTES);
    let (_, storage) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    script.pointer(storage, storage + BUFFER_BYTES);
    script.data(storage + RESULT_OFFSET, &UNWRITTEN);
    bind_compute_read(&mut script, &objects);
    dispatch_address_test(&mut script, &objects, storage);
    script.submit_and_wait(&objects);
    let source = storage + 2 * BUFFER_BYTES;
    let read_back = source + BYTES;
    script.data(source, &WORD.to_le_bytes());
    let copy = |script: &mut Script, from: u64, to: u64| {
        script.call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                Address(objects.command_buffer),
                Address(from),
                Address(to),
                Value(BYTES),
                Value(0),
            ],
        );
    };
    copy(&mut script, source, cached);
    script.submit_and_wait(&objects);
    copy(&mut script, cached, read_back);
    script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(cached, observed);

    let finished = run(&script);
    assert_eq!(finished.u64(read_back), WORD);
    assert_eq!(finished.u64(observed), WORD);
}

/// The fragment stage reaches an unbound address and writes the word as red to the target.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn fragment_address_reads_supply_the_target_color() {
    let (mut script, objects, target) = scene_targets(Script::api_231(), None);
    let (_, backing) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    let (_, storage) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    script
        .data(backing, &1.0f32.to_le_bytes())
        .pointer(storage, backing);

    let mut vertex = vec![0; 16];
    vertex[0] = 0x481;
    vertex.extend(
        [
            ampere::mov(0, 0),
            ampere::mov(1, 0),
            ampere::mov(2, 0),
            ampere::mov(3, 1.0f32.to_bits()),
            [0x0000_7000_ff00_7322, ampere::SCHEDULE | 0xcff], // AST.128 a[0x70], R0
            ampere::EXIT,
        ]
        .into_iter()
        .flatten(),
    );
    let mut fragment = vec![0; 16];
    fragment[0] = 0x1482;
    fragment[9] = 0xf;
    fragment.extend(
        [
            FRAGMENT_ADDRESS[0],
            FRAGMENT_ADDRESS[1],
            LOAD_POINTER,
            [0x0000_003f_0200_7981, 0x000f_c800_0c1e_0900], // LDG.E R0, [R2.64+URZ]
            ampere::mov(1, 0),
            ampere::mov(2, 0),
            ampere::mov(3, 1.0f32.to_bits()),
            ampere::EXIT,
        ]
        .into_iter()
        .flatten(),
    );
    bind_ampere_program(
        &mut script,
        &objects,
        &[(0, vertex, [0; 0xd8]), (FRAGMENT, fragment, [0; 0xd8])],
    );
    bind_storage(&mut script, &objects, FRAGMENT, storage);
    point(&mut script, &objects, 0);
    assert_eq!(pixels(&mut script, &objects, target)[..4], [255, 0, 0, 255]);
}

/// A fenced address store reaches CPU memory and a texture that sampled those bytes earlier.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn an_address_store_reloads_a_sampled_linear_texture() {
    const TEXEL_OFFSET: u64 = 0x100;
    const BEFORE: [u8; 4] = [0, 255, 0, 255];
    const AFTER: [u8; 4] = [255, 0, 0, 255];
    const DESCRIPTOR: u64 = 256;
    let mut script = Script::api_231();
    let objects = script.device();
    let (pool, backing) = script.pool(objects.device, POOL_FLAGS, 0x10000);
    let texel = backing + TEXEL_OFFSET;
    let texture = texture(&mut script, &objects, pool, TEXEL_OFFSET, 1, 1);
    let (_, storage) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    let [before, pointer, after] = [0, 1, 2].map(|index| storage + index * BUFFER_BYTES);
    script
        .data(texel, &BEFORE)
        .data(before + RESULT_OFFSET, &UNWRITTEN)
        .pointer(pointer, texel)
        .data(after + RESULT_OFFSET, &UNWRITTEN);
    bind_sampled_texture(&mut script, &objects, pool, texture);
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferBindTexture",
        &[
            buffer,
            Value(u64::from(COMPUTE)),
            Value(0),
            Value(DESCRIPTOR | (DESCRIPTOR << 20)),
        ],
    );
    let sample = bind_compute(
        &mut script,
        &objects,
        &[
            COMPUTE_ADDRESS[0],
            COMPUTE_ADDRESS[1],
            [0x2000_08ff_ff04_7b66, ampere::SCHEDULE | 0x008e_01ff], // TLD.LZ R4, (0,0), c[0][0x20]
            STORE_RESULT,
            ampere::EXIT,
        ],
        1,
    );
    dispatch_address_test(&mut script, &objects, before);
    script.submit_and_wait(&objects);

    bind_compute(
        &mut script,
        &objects,
        &[
            COMPUTE_ADDRESS[0],
            COMPUTE_ADDRESS[1],
            LOAD_POINTER,
            ampere::mov(4, u32::from_le_bytes(AFTER)),
            [0x0000_0004_0200_7986, 0x000f_c800_0c10_093f], // STG.E [R2.64+URZ], R4
            ampere::EXIT,
        ],
        0,
    );
    dispatch_address_test(&mut script, &objects, pointer);
    let stored = script.submit_and_wait(&objects);
    let cpu_read = script.object();
    script.copy_words(texel, cpu_read, 1).call(
        "nvnCommandBufferBindProgram",
        &[buffer, Address(sample), Value(1 << COMPUTE)],
    );
    dispatch_address_test(&mut script, &objects, after);
    script.submit_and_wait(&objects);

    let finished = run(&script);
    assert_signaled(finished.u64(stored));
    assert_eq!(finished.bytes(cpu_read, 4), AFTER);
    assert_eq!(
        finished.bytes(before + RESULT_OFFSET, 4),
        0.0f32.to_le_bytes()
    );
    assert_eq!(
        finished.bytes(after + RESULT_OFFSET, 4),
        1.0f32.to_le_bytes()
    );
}

/// A compute stage reads an image-flagged buffer texture through its bound handle, and a 2D
/// texture and the same buffer texture through computed handles into the texture pool. Every
/// read reaches the result.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn buffer_textures_read_through_bound_and_computed_handles() {
    const TARGET_BUFFER: u64 = 10;
    const TARGET_2D: u64 = 1;
    const R32_UINT: u64 = 0x0b;
    const R32_SINT: u64 = 0x0c;
    const IMAGE_FLAG: u64 = 4;
    const BUFFER_SLOT: u64 = 255;
    const TEXTURE_SLOT: u64 = 256;
    const BUFFER_WORD: [u8; 4] = [0x11, 0x22, 0x33, 0x44];
    const TEXTURE_WORD: [u8; 4] = [0x55, 0x66, 0x77, 0x88];
    let mut script = Script::api_231();
    let objects = script.device();
    let (pool, backing) = script.pool(objects.device, POOL_FLAGS, 0x10000);
    let buffer_texture = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0x100),
        (TARGET_BUFFER, R32_SINT, [4, 1, 1]),
        (IMAGE_FLAG, 0),
    );
    let texture = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0x1000),
        (TARGET_2D, R32_UINT, [1, 1, 1]),
        (0, 0),
    );
    script
        .data(backing + 0x100, &BUFFER_WORD)
        .data(backing + 0x1000, &TEXTURE_WORD);
    let texture_pool = bind_sampled_texture(&mut script, &objects, pool, texture);
    script.call(
        "nvnTexturePoolRegisterTexture",
        &[
            Address(texture_pool),
            Value(BUFFER_SLOT),
            Address(buffer_texture),
            Value(0),
        ],
    );
    let (_, storage) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    script.data(storage + RESULT_OFFSET, &UNWRITTEN.repeat(3));
    script.call(
        "nvnCommandBufferBindTexture",
        &[
            Address(objects.command_buffer),
            Value(u64::from(COMPUTE)),
            Value(0),
            Value(BUFFER_SLOT | (TEXTURE_SLOT << 20)),
        ],
    );
    bind_compute(
        &mut script,
        &objects,
        &[
            COMPUTE_ADDRESS[0],
            COMPUTE_ADDRESS[1],
            [0x0000_08ff_ff04_7b66, ampere::SCHEDULE | 0x008e_01ff], // TLD.LZ R4, (0), c[0][0x20]
            ampere::mov(6, TEXTURE_SLOT as u32),
            [0x0000_0000_0007_7919, 0x000e_2200_0000_2600], // S2R R7, SR_CTAID.Y (0)
            [0x0000_0001_0606_7824, ampere::SCHEDULE | 0x078e_0007], // IMAD.U32 R6, R6, 1, R7
            [0x2800_0006_ff05_7367, ampere::SCHEDULE | 0x008e_01ff], // TLD.LZ R5, (0,0), R6
            ampere::mov(6, BUFFER_SLOT as u32),
            [0x0000_0001_0606_7824, ampere::SCHEDULE | 0x078e_0007], // IMAD.U32 R6, R6, 1, R7
            [0x0800_0006_ff06_7367, ampere::SCHEDULE | 0x008e_01ff], // TLD.LZ R6, (0), R6
            STORE_RESULT,
            [
                ((RESULT_OFFSET + 4) << 40) | 0x0000_0005_0000_7986,
                0x000f_c800_0c10_093f,
            ], // STG.E [R0.64+12], R5
            [
                ((RESULT_OFFSET + 8) << 40) | 0x0000_0006_0000_7986,
                0x000f_c800_0c10_093f,
            ], // STG.E [R0.64+16], R6
            ampere::EXIT,
        ],
        1,
    );
    dispatch_address_test(&mut script, &objects, storage);
    script.submit_and_wait(&objects);
    let finished = run(&script);
    assert_eq!(
        finished.bytes(storage + RESULT_OFFSET, 12),
        [BUFFER_WORD, TEXTURE_WORD, BUFFER_WORD].concat()
    );
}

/// A compute stage translated for a dispatch with an empty texture slot reads the buffer texture
/// that a later dispatch binds there.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn a_buffer_texture_bound_after_an_empty_slot_is_read() {
    const TARGET_BUFFER: u64 = 10;
    const R32_UINT: u64 = 0x0b;
    const TEXTURE_SLOT: u64 = 256;
    const WORD: [u8; 4] = [0x11, 0x22, 0x33, 0x44];
    let mut script = Script::api_231();
    let objects = script.device();
    let (pool, backing) = script.pool(objects.device, POOL_FLAGS, 0x10000);
    let texture = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0x100),
        (TARGET_BUFFER, R32_UINT, [4, 1, 1]),
        (0, 0),
    );
    script.data(backing + 0x100, &WORD);
    bind_sampled_texture(&mut script, &objects, pool, texture);
    let (_, storage) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    let [empty, bound] = [storage, storage + BUFFER_BYTES];
    for buffer in [empty, bound] {
        script.data(buffer + RESULT_OFFSET, &UNWRITTEN);
    }
    bind_compute(
        &mut script,
        &objects,
        &[
            COMPUTE_ADDRESS[0],
            COMPUTE_ADDRESS[1],
            [0x0000_08ff_ff04_7b66, ampere::SCHEDULE | 0x008e_01ff], // TLD.LZ R4, (0), c[0][0x20]
            STORE_RESULT,
            ampere::EXIT,
        ],
        1,
    );
    dispatch_address_test(&mut script, &objects, empty);
    script.call(
        "nvnCommandBufferBindTexture",
        &[
            Address(objects.command_buffer),
            Value(u64::from(COMPUTE)),
            Value(0),
            Value(TEXTURE_SLOT | (TEXTURE_SLOT << 20)),
        ],
    );
    dispatch_address_test(&mut script, &objects, bound);
    script.submit_and_wait(&objects);
    let finished = run(&script);
    assert_eq!(finished.bytes(empty + RESULT_OFFSET, 4), [0; 4]);
    assert_eq!(finished.bytes(bound + RESULT_OFFSET, 4), WORD);
}

/// A buffer write into the storage of a texture that an earlier dispatch sampled reaches the next
/// dispatch without a rebind, and what that dispatch writes into the storage of another loaded
/// image reaches the image's next read. Both images are 3D, which load on the CPU: the second
/// dispatch waits for the GPU after it registered its write. The written buffer spans two
/// physical pages that do not adjoin.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn a_dispatch_that_waits_keeps_its_buffer_write_ordered() {
    const SIZE: [u64; 3] = [4, 2, 2];
    const VIRTUAL_POOL_ADDRESS: u64 = 1 << 39;
    /// The written image fills the end of the first page, and the buffer reaches the second.
    const WRITTEN_OFFSET: u64 = PAGE - 0x400;
    const WRITTEN_BYTES: u64 = 0x800;
    /// A texel whose components all sample as 1.0.
    const FILL: u32 = u32::MAX;
    const DESCRIPTOR: u64 = 256;
    let mut script = Script::api_231();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let physical_flags = PHYSICAL | CPU_UNCACHED | GPU_NO_ACCESS;
    let (physical, _) = script.pool(objects.device, physical_flags, 2 * PAGE);
    let virtual_pool = reserve_virtual_pool(&mut script, &objects, 2 * PAGE);
    let pages = [(0, PAGE), (PAGE, 0)].map(|(virtual_offset, physical_offset)| Request {
        physical,
        physical_offset,
        virtual_offset,
    });
    let mapped = map_pool(
        &mut script,
        virtual_pool,
        &pages,
        AMPERE_GENERIC_STORAGE_CLASS,
    );
    let (pool, backing) = script.pool(objects.device, POOL_FLAGS, 0x10000);
    let layout = (TARGET_3D, FORMAT_RGBA8, SIZE);
    let sampled = texture_at_offset(&mut script, &objects, (pool, 0), layout, (0, 0));
    let written_at = (virtual_pool, WRITTEN_OFFSET);
    let written = texture_at_offset(&mut script, &objects, written_at, layout, (0, 0));
    let (_, output) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    let observed = script.storage(32);
    let row = [0, 0, 0, SIZE[0] as u32, 1, 1];
    read_back(&mut script, &objects, (written, row), output, observed);

    bind_sampled_texture(&mut script, &objects, pool, sampled);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferBindTexture",
            &[
                buffer,
                Value(u64::from(COMPUTE)),
                Value(0),
                Value(DESCRIPTOR | (DESCRIPTOR << 20)),
            ],
        )
        .call(
            "nvnCommandBufferBindStorageBuffer",
            &[
                buffer,
                Value(u64::from(COMPUTE)),
                Value(0),
                Value(VIRTUAL_POOL_ADDRESS + WRITTEN_OFFSET),
                Value(WRITTEN_BYTES),
            ],
        );
    bind_compute(
        &mut script,
        &objects,
        &[
            COMPUTE_ADDRESS[0],
            COMPUTE_ADDRESS[1],
            [0x4000_08ff_ff04_7b66, ampere::SCHEDULE | 0x008e_01ff], // TLD.LZ R4, (0,0,0), c[0][0x20]
            STORE_RESULT,
            ampere::EXIT,
        ],
        1,
    );
    let dispatch = [buffer, Value(1), Value(1), Value(1)];
    script
        .call("nvnCommandBufferDispatchCompute", &dispatch)
        .call(
            "nvnCommandBufferClearBuffer",
            &[
                buffer,
                Address(backing),
                Value(WRITTEN_BYTES),
                Value(u64::from(FILL)),
            ],
        )
        .call("nvnCommandBufferDispatchCompute", &dispatch);
    read_back(&mut script, &objects, (written, row), output, observed);

    let finished = run(&script);
    assert_eq!(finished.u64(mapped), 1);
    let texel = observed + RESULT_OFFSET;
    assert_eq!(finished.bytes(texel, 4), 1.0f32.to_le_bytes());
}

/// A shader store through an address into a 64 KiB mapped page keeps a clear that the storage
/// lacks, on pages the CPU can and cannot map. The texels in the stored 4 KiB load from the
/// storage and are not checked.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn an_address_store_keeps_a_clear_of_the_rest_of_its_page() {
    const SIDE: [u32; 2] = [128, 64];
    const VIRTUAL_POOL_ADDRESS: u64 = 1 << 39;
    const STORED_OFFSET: u64 = 0x2000;
    const STORED: u32 = 0x1234_5678;
    const TEXELS: usize = 16;
    for cpu in [CPU_UNCACHED, CPU_NO_ACCESS] {
        let mut script = Script::api_231();
        let objects = script.device();
        script.align_storage(SEGMENT_UNIT_BYTES);
        let (physical, storage) = script.pool(objects.device, PHYSICAL | cpu | GPU_NO_ACCESS, PAGE);
        let virtual_pool = reserve_virtual_pool(&mut script, &objects, PAGE);
        let page = Request {
            physical,
            physical_offset: 0,
            virtual_offset: 0,
        };
        let class = AMPERE_GENERIC_STORAGE_CLASS;
        let mapped = map_pool(&mut script, virtual_pool, &[page], class);
        let size = [u64::from(SIDE[0]), u64::from(SIDE[1]), 1];
        let layout = (TARGET_2D, FORMAT_RGBA8, size);
        let image = texture_at_offset(&mut script, &objects, (virtual_pool, 0), layout, (0, 0));
        clear_texels(&mut script, &objects, image, SIDE);
        script.submit_and_wait(&objects);

        let (_, pointer) = script.pool(objects.device, POOL_FLAGS, 0x1000);
        let address = VIRTUAL_POOL_ADDRESS + STORED_OFFSET;
        let pool_address = script.object();
        script
            .call_with(
                "nvnMemoryPoolGetBufferAddress",
                &[Address(virtual_pool)],
                &[],
                Some(pool_address),
            )
            .data(pointer, &address.to_le_bytes());
        bind_compute(
            &mut script,
            &objects,
            &[
                COMPUTE_ADDRESS[0],
                COMPUTE_ADDRESS[1],
                LOAD_POINTER,
                ampere::mov(4, STORED),
                STORE_THROUGH_POINTER,
                ampere::EXIT,
            ],
            0,
        );
        dispatch_address_test(&mut script, &objects, pointer);
        script.submit_and_wait(&objects);

        let (_, output) = script.pool(objects.device, POOL_FLAGS, 0x1000);
        let gpu_read = script.storage(32);
        let row = [0, 0, 0, 4, 1, 1];
        read_back(&mut script, &objects, (image, row), output, gpu_read);
        let [texels, stored] = [0, 1].map(|_| script.object());
        if cpu == CPU_UNCACHED {
            script
                .copy_words(storage, texels, 2)
                .copy_words(storage + STORED_OFFSET, stored, 1);
        }

        let finished = run(&script);
        assert_eq!(finished.u64(mapped), 1);
        assert_eq!(finished.u64(pool_address), VIRTUAL_POOL_ADDRESS);
        assert_eq!(finished.bytes(gpu_read, TEXELS), COLOR_TEXELS);
        if cpu == CPU_UNCACHED {
            assert_eq!(finished.bytes(texels, TEXELS), COLOR_TEXELS);
            assert_eq!(finished.bytes(stored, 4), STORED.to_le_bytes());
        }
    }
}

/// The game's barrier bit that orders earlier writes before later indirect reads.
const ORDER_INDIRECT_DATA: u64 = 0x8;

// STG.E [R2.64+URZ], R4
const STORE_THROUGH_POINTER: [u64; 2] = [0x0000_0004_0200_7986, 0x000f_c800_0c10_093f];

/// Draws mesh tasks over the two pixels from `left`, as many as the word at `count` holds.
fn draw_counted_mesh_tasks(script: &mut Script, objects: &Objects, left: u64, count: u64) {
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetScissor",
            &[buffer, Value(left), Value(0), Value(2), Value(1)],
        )
        .call(
            "nvnCommandBufferDrawMeshTasksIndirect",
            &[buffer, Address(count)],
        );
}

/// A workgroup count a compute shader stores through an address before the game's
/// indirect-data barrier is the count the next indirect mesh draw launches.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn indirect_mesh_draws_launch_a_count_stored_through_an_address() {
    let (mut script, objects, target) = scene_targets(Script::api_231(), None);
    let (_, record) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    let (_, storage) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    script.data(record, &[0; 4]).pointer(storage, record);
    bind_compute(
        &mut script,
        &objects,
        &[
            COMPUTE_ADDRESS[0],
            COMPUTE_ADDRESS[1],
            LOAD_POINTER,
            ampere::mov(4, 1),
            STORE_THROUGH_POINTER,
            ampere::EXIT,
        ],
        0,
    );
    dispatch_address_test(&mut script, &objects, storage);
    bind_mesh_triangle(&mut script, &objects);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferBarrier",
            &[buffer, Value(ORDER_INDIRECT_DATA)],
        )
        .call(
            "nvnCommandBufferSetGeometryProcessingMode",
            &[buffer, Value(2)],
        )
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(WIDTH), Value(1)],
        )
        .call(
            "nvnCommandBufferDrawMeshTasksIndirect",
            &[buffer, Address(record)],
        );
    assert_eq!(
        pixels(&mut script, &objects, target),
        RED.repeat(WIDTH as usize)
    );
}

/// An indirect mesh draw reads a GPU-written count, and again after a barrier without
/// indirect-data ordering. A direct draw then stores through an address into the count word in
/// its fragment stage, and after the game's indirect-data barrier the indirect draw launches the
/// stored count.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn indirect_mesh_draws_read_a_count_stored_after_they_read_it() {
    const ORDER_PRIMITIVES: u64 = 0x1;
    let (mut script, objects, target) = scene_targets(Script::api_231(), None);
    let (_, count) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    let (_, storage) = script.pool(objects.device, POOL_FLAGS, 0x1000);
    script.pointer(storage, count);
    bind_mesh_triangle_after(
        &mut script,
        &objects,
        &[
            FRAGMENT_ADDRESS[0],
            FRAGMENT_ADDRESS[1],
            LOAD_POINTER,
            ampere::mov(4, 1),
            STORE_THROUGH_POINTER,
        ],
    );
    bind_storage(&mut script, &objects, FRAGMENT, storage);
    let buffer = Address(objects.command_buffer);
    let store_on_the_right = |script: &mut Script| {
        script
            .call(
                "nvnCommandBufferSetScissor",
                &[buffer, Value(2), Value(0), Value(2), Value(1)],
            )
            .call(
                "nvnCommandBufferDrawMeshTasks",
                &[buffer, Value(0), Value(1)],
            );
    };
    script
        .call(
            "nvnCommandBufferSetGeometryProcessingMode",
            &[buffer, Value(2)],
        )
        .call(
            "nvnCommandBufferSetViewport",
            &[buffer, Value(0), Value(0), Value(WIDTH), Value(1)],
        );
    store_on_the_right(&mut script);
    script.call(
        "nvnCommandBufferClearBuffer",
        &[buffer, Address(count), Value(4), Value(0)],
    );
    draw_counted_mesh_tasks(&mut script, &objects, 0, count);
    script.call(
        "nvnCommandBufferBarrier",
        &[buffer, Value(ORDER_PRIMITIVES)],
    );
    draw_counted_mesh_tasks(&mut script, &objects, 0, count);
    store_on_the_right(&mut script);
    script.call(
        "nvnCommandBufferBarrier",
        &[buffer, Value(ORDER_INDIRECT_DATA)],
    );
    draw_counted_mesh_tasks(&mut script, &objects, 0, count);
    assert_eq!(
        pixels(&mut script, &objects, target),
        RED.repeat(WIDTH as usize)
    );
}
