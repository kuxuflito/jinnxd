//! Virtual memory pools and their mappings onto a physical pool, through the real entries.
use super::fixture::{
    Address, CPU_CACHED, CPU_NO_ACCESS, CPU_UNCACHED, Finished, GPU_CACHED, GPU_NO_ACCESS, Objects,
    PHYSICAL, Script, VIRTUAL, Value, run, run_without_sparse_buffers, texture,
};
use jinnxd_shader::device_address::SEGMENT_UNIT_BYTES;

/// The pools' sizes and the unit the tests map in.
const POOL_SIZE: u64 = 0x20000;
pub(super) const PAGE: u64 = 0x10000;
/// The GPU address of a script's first virtual pool.
const VIRTUAL_POOL_ADDRESS: u64 = 1 << 39;
/// `NVNmappingRequest`'s size, and the generic storage classes the games map with.
const REQUEST_SIZE: u64 = 0x28;
pub(super) const GENERIC_STORAGE_CLASS: u32 = 0x1fe;
pub(super) const AMPERE_GENERIC_STORAGE_CLASS: u32 = 0x100;
/// The tests' four-by-four RGBA8 texture and its bytes.
const SIDE: u64 = 4;
const TEXTURE_BYTES: usize = 64;
/// What the physical pool holds at offset 0 and at `PAGE`.
const FIRST: [u8; TEXTURE_BYTES] = [0x11; TEXTURE_BYTES];
const SECOND: [u8; TEXTURE_BYTES] = [0x22; TEXTURE_BYTES];

/// A physical pool holding `FIRST` and `SECOND`, an empty virtual pool and a texture at its
/// offset 0, and a CPU-visible pool for readbacks.
struct Pools {
    physical: u64,
    physical_storage: u64,
    virtual_pool: u64,
    texture: u64,
    output: u64,
    /// A copy region of the whole texture.
    region: u64,
}
fn pools(script: &mut Script, objects: &Objects) -> Pools {
    reserved(script, objects, POOL_SIZE, CPU_NO_ACCESS)
}
fn reserved(script: &mut Script, objects: &Objects, reservation: u64, cpu: u64) -> Pools {
    // On the unit grid a physical pool that takes chunks receives them through virtual ranges.
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (physical, storage) =
        script.pool(objects.device, PHYSICAL | cpu | GPU_NO_ACCESS, POOL_SIZE);
    script.data(storage, &FIRST).data(storage + PAGE, &SECOND);
    let virtual_pool = reserve_virtual_pool(script, objects, reservation);
    let texture = texture(script, objects, virtual_pool, 0, SIDE, SIDE);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let region = script.object();
    script.data(
        region,
        &[0, 0, 0, SIDE as u32, SIDE as u32, 1]
            .map(u32::to_le_bytes)
            .concat(),
    );
    Pools {
        physical,
        physical_storage: storage,
        virtual_pool,
        texture,
        output,
        region,
    }
}

pub(super) fn reserve_virtual_pool(
    script: &mut Script,
    objects: &Objects,
    reservation: u64,
) -> u64 {
    let builder = Address(script.object());
    let virtual_pool = script.object();
    script
        .call("nvnMemoryPoolBuilderSetDefaults", &[builder])
        .call(
            "nvnMemoryPoolBuilderSetDevice",
            &[builder, Address(objects.device)],
        )
        .call(
            "nvnMemoryPoolBuilderSetFlags",
            &[builder, Value(VIRTUAL | CPU_NO_ACCESS | GPU_CACHED)],
        )
        .call(
            "nvnMemoryPoolBuilderSetStorage",
            &[builder, Value(0), Value(reservation)],
        )
        .call("nvnMemoryPoolInitialize", &[Address(virtual_pool), builder]);
    virtual_pool
}

/// One guest page mapping, with offsets in both pools.
pub(super) struct Request {
    pub(super) physical: u64,
    pub(super) physical_offset: u64,
    pub(super) virtual_offset: u64,
}
/// Calls `nvnMemoryPoolMapVirtual` with `requests` and returns where its result goes.
fn map(script: &mut Script, pools: &Pools, requests: &[Request]) -> u64 {
    map_as(script, pools, requests, GENERIC_STORAGE_CLASS)
}
fn map_as(script: &mut Script, pools: &Pools, requests: &[Request], storage_class: u32) -> u64 {
    map_pool(script, pools.virtual_pool, requests, storage_class)
}
pub(super) fn map_pool(
    script: &mut Script,
    virtual_pool: u64,
    requests: &[Request],
    storage_class: u32,
) -> u64 {
    let array = script.object();
    for (index, request) in requests.iter().enumerate() {
        let at = array + index as u64 * REQUEST_SIZE;
        if request.physical == 0 {
            script.data(at, &0u64.to_le_bytes());
        } else {
            script.pointer(at, request.physical);
        }
        script.data(
            at + 8,
            &[
                request.physical_offset.to_le_bytes(),
                request.virtual_offset.to_le_bytes(),
                PAGE.to_le_bytes(),
                u64::from(storage_class).to_le_bytes(),
            ]
            .concat(),
        );
    }
    let result = script.object();
    script.call_with(
        "nvnMemoryPoolMapVirtual",
        &[
            Address(virtual_pool),
            Value(requests.len() as u64),
            Address(array),
        ],
        &[],
        Some(result),
    );
    result
}
/// Records a copy of the whole texture to `destination`.
fn read_back(script: &mut Script, objects: &Objects, pools: &Pools, destination: u64) {
    script.call(
        "nvnCommandBufferCopyTextureToBuffer",
        &[
            Address(objects.command_buffer),
            Address(pools.texture),
            Value(0),
            Address(pools.region),
            Address(destination),
            Value(0),
        ],
    );
}
/// Has the program copy `TEXTURE_BYTES` at `from` to `to` after its last call.
fn observe(script: &mut Script, from: u64, to: u64) {
    for offset in (0..TEXTURE_BYTES as u64).step_by(8) {
        script.observe(from + offset, to + offset);
    }
}

/// A texture in a virtual pool reads the physical storage its range maps to, and a remap after
/// the texture exists changes what the GPU reads.
#[test]
#[ignore = "requires headless Vulkan"]
fn textures_read_the_storage_their_virtual_range_maps_to() {
    let mut script = Script::default();
    let objects = script.device();
    let pools = pools(&mut script, &objects);
    let onto = |physical_offset| Request {
        physical: pools.physical,
        virtual_offset: 0,
        physical_offset,
    };
    map(&mut script, &pools, &[onto(PAGE)]);
    read_back(&mut script, &objects, &pools, pools.output);
    script.submit_and_wait(&objects);
    map(&mut script, &pools, &[onto(0)]);
    read_back(&mut script, &objects, &pools, pools.output + 0x100);
    script.submit_and_wait(&objects);
    let observed = script.object();
    for index in 0..2 {
        observe(
            &mut script,
            pools.output + index * 0x100,
            observed + index * TEXTURE_BYTES as u64,
        );
    }

    let finished = run(&script);
    assert_eq!(finished.bytes(observed, TEXTURE_BYTES), SECOND);
    assert_eq!(finished.bytes(observed + 64, TEXTURE_BYTES), FIRST);
}

/// A finished GPU buffer write into a physical page, made through another mapping of it, reaches
/// an image first used after it, and a used image whose range is mapped to the page after it.
#[test]
#[ignore = "requires headless Vulkan"]
fn finished_buffer_writes_reach_mapped_images() {
    const FILLS: [u32; 2] = [0x3333_3333, 0x4444_4444];
    let mut script = Script::default();
    let objects = script.device();
    let pools = reserved(&mut script, &objects, 2 * PAGE, CPU_CACHED);
    let onto = |virtual_offset, physical_offset| Request {
        physical: pools.physical,
        virtual_offset,
        physical_offset,
    };
    let fill = |script: &mut Script, value: u32| {
        script.call(
            "nvnCommandBufferClearBuffer",
            &[
                Address(objects.command_buffer),
                Value(VIRTUAL_POOL_ADDRESS + PAGE),
                Value(0x1000),
                Value(value.into()),
            ],
        );
        script.submit_and_wait(&objects);
    };
    map(&mut script, &pools, &[onto(0, 0), onto(PAGE, 0)]);
    fill(&mut script, FILLS[0]);
    read_back(&mut script, &objects, &pools, pools.output);
    script.submit_and_wait(&objects);
    map(&mut script, &pools, &[onto(0, PAGE)]);
    read_back(&mut script, &objects, &pools, pools.output + 0x100);
    fill(&mut script, FILLS[1]);
    map(&mut script, &pools, &[onto(0, 0)]);
    read_back(&mut script, &objects, &pools, pools.output + 0x200);
    script.submit_and_wait(&objects);
    let observed = script.storage(3 * TEXTURE_BYTES as u64);
    for index in 0..3 {
        observe(
            &mut script,
            pools.output + index * 0x100,
            observed + index * TEXTURE_BYTES as u64,
        );
    }
    let finished = run(&script);
    let filled = FILLS.map(|fill| fill.to_le_bytes().repeat(TEXTURE_BYTES / 4));
    assert_eq!(
        finished.bytes(observed, 3 * TEXTURE_BYTES),
        [&filled[0][..], &SECOND, &filled[1]].concat()
    );
}

/// An upload into a row or a depth slice, as the first use of an image after a GPU buffer write
/// into its physical page, finished or not, keeps the written bytes in the other texels.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_first_partial_upload_keeps_a_buffer_write() {
    use super::texels::{FORMAT_RGBA8, TARGET_2D, TARGET_3D, texture_at};

    const UPLOADED: [u8; 16] = [0x5a; 16];
    let row = (TARGET_2D, [4, 2, 1], [0, 1, 0, 4, 1, 1]);
    let slice = (TARGET_3D, [4, 1, 2], [0, 0, 1, 4, 1, 1]);
    // Each case fills with its own bytes: new image memory can hold those of an earlier one.
    for ((target, size, uploaded), finished, fill) in [
        (row, true, 0x1111_1111_u32),
        (row, false, 0x2222_2222),
        (slice, true, 0x3333_3333),
        (slice, false, 0x4444_4444),
    ] {
        let mut script = Script::default();
        let objects = script.device();
        let mut pools = reserved(&mut script, &objects, PAGE, CPU_CACHED);
        pools.texture = texture_at(
            &mut script,
            &objects,
            pools.virtual_pool,
            (target, FORMAT_RGBA8, size),
            (0, 0),
        );
        map(
            &mut script,
            &pools,
            &[Request {
                physical: pools.physical,
                virtual_offset: 0,
                physical_offset: 0,
            }],
        );
        script.call(
            "nvnCommandBufferClearBuffer",
            &[
                Address(objects.command_buffer),
                Value(VIRTUAL_POOL_ADDRESS),
                Value(0x1000),
                Value(fill.into()),
            ],
        );
        if finished {
            script.submit_and_wait(&objects);
        }
        let source = pools.output + 0x100;
        script.data(source, &UPLOADED);
        let part = script.object();
        script.data(part, &uploaded.map(u32::to_le_bytes).concat());
        script.call(
            "nvnCommandBufferCopyBufferToTexture",
            &[
                Address(objects.command_buffer),
                Address(source),
                Address(pools.texture),
                Value(0),
                Address(part),
                Value(0),
            ],
        );
        let whole = [0, 0, 0, size[0] as u32, size[1] as u32, size[2] as u32];
        let observed = script.storage(32);
        super::texels::read_back(
            &mut script,
            &objects,
            (pools.texture, whole),
            pools.output,
            observed,
        );
        assert_eq!(
            run(&script).bytes(observed, 32),
            [fill.to_le_bytes().repeat(4), UPLOADED.to_vec()].concat(),
            "target {target}, finished {finished}"
        );
    }
}

/// A shader's store into one texel of an image in a texture pool, as the image's first use, keeps
/// the bytes its page holds in the other texel.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn a_first_shader_store_keeps_the_other_texels() {
    use super::{
        state::bind_pool_image_store,
        texels::{TARGET_2D, texture_at},
    };

    const IMAGE_FLAG: u64 = 4;
    const R32_UINT: u64 = 0x0b;
    const IMAGE_ID: u64 = 256;
    const STORED: u32 = 0x1357_2468;
    // New image memory can hold the bytes of an earlier run, which one of the two differs from.
    for held in [0x5c_u8, 0x6d] {
        let mut script = Script::api_231();
        let objects = script.device();
        bind_pool_image_store(&mut script, &objects);
        let pools = reserved(&mut script, &objects, PAGE, CPU_NO_ACCESS);
        script.data(pools.physical_storage, &[held; 8]);
        map_as(
            &mut script,
            &pools,
            &[Request {
                physical: pools.physical,
                virtual_offset: 0,
                physical_offset: 0,
            }],
            AMPERE_GENERIC_STORAGE_CLASS,
        );
        let image = texture_at(
            &mut script,
            &objects,
            pools.virtual_pool,
            (TARGET_2D, R32_UINT, [2, 1, 1]),
            (IMAGE_FLAG, 0),
        );
        let (descriptor_pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x8000);
        let descriptors = Address(script.object());
        let buffer = Address(objects.command_buffer);
        let push = script.object();
        script.data(
            push,
            &[IMAGE_ID as u32, STORED, 0].map(u32::to_le_bytes).concat(),
        );
        script
            .call(
                "nvnTexturePoolInitialize",
                &[
                    descriptors,
                    Address(descriptor_pool),
                    Value(0),
                    Value(IMAGE_ID + 1),
                ],
            )
            .call(
                "nvnTexturePoolRegisterImage",
                &[descriptors, Value(IMAGE_ID), Address(image), Value(0)],
            )
            .call("nvnCommandBufferSetTexturePool", &[buffer, descriptors])
            .call(
                "nvnCommandBufferPushComputeConstants",
                &[buffer, Value(0), Value(0), Value(12), Address(push)],
            )
            .call(
                "nvnCommandBufferDispatchCompute",
                &[buffer, Value(1), Value(1), Value(1)],
            );
        let observed = script.storage(32);
        super::texels::read_back(
            &mut script,
            &objects,
            (image, [0, 0, 0, 2, 1, 1]),
            pools.output,
            observed,
        );
        assert_eq!(
            run(&script).bytes(observed, 8),
            [STORED.to_le_bytes(), [held; 4]].concat()
        );
    }
}

/// A shader follows virtual address changes even when the pool holds no images and the game gets
/// the pool's address after an earlier program accessed addresses.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn shader_reads_follow_virtual_pool_remaps() {
    use super::addresses::{RESULT_OFFSET, bind_compute_read, dispatch_address_test};

    const SOURCE: [u8; 4] = [0x10, 0x32, 0x54, 0x76];
    let mut script = Script::api_231();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (physical, backing) = script.pool(
        objects.device,
        PHYSICAL | CPU_UNCACHED | GPU_NO_ACCESS,
        POOL_SIZE,
    );
    script.data(backing + PAGE, &SOURCE);
    let virtual_pool = reserve_virtual_pool(&mut script, &objects, POOL_SIZE);
    let (_, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let unmapped = storage + 0x100;
    let physical_read = storage + 0x200;
    bind_compute_read(&mut script, &objects);
    script
        .pointer(physical_read, storage + 0x300)
        .data(storage + 0x300, &SOURCE);
    dispatch_address_test(&mut script, &objects, physical_read);
    script.submit_and_wait(&objects);
    let accepted = [(physical, PAGE, storage), (0, 0, unmapped)].map(
        |(physical, physical_offset, storage)| {
            let accepted = map_pool(
                &mut script,
                virtual_pool,
                &[Request {
                    physical,
                    physical_offset,
                    virtual_offset: 0,
                }],
                AMPERE_GENERIC_STORAGE_CLASS,
            );
            script
                .call_with(
                    "nvnMemoryPoolGetBufferAddress",
                    &[Address(virtual_pool)],
                    &[],
                    Some(storage),
                )
                .data(storage + RESULT_OFFSET, &[0xff; 4]);
            dispatch_address_test(&mut script, &objects, storage);
            script.submit_and_wait(&objects);
            accepted
        },
    );

    let finished = run(&script);
    assert_eq!(accepted.map(|result| finished.u64(result)), [1; 2]);
    assert_eq!(finished.bytes(physical_read + RESULT_OFFSET, 4), SOURCE);
    assert_eq!(finished.bytes(storage + RESULT_OFFSET, 4), SOURCE);
    assert_eq!(finished.bytes(unmapped + RESULT_OFFSET, 4), [0; 4]);
}

/// A shader reads a page mapped 2 GiB into a virtual pool, which is past the first address
/// segments of the pool's range.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders, which binding an API 231 driver requires"]
fn shader_reads_reach_a_second_address_segment() {
    use super::addresses::{RESULT_OFFSET, bind_compute_read, dispatch_address_test};

    const SEGMENT_STRIDE: u64 = 1 << 31;
    const SOURCE: [u8; 4] = [0x98, 0xba, 0xdc, 0xfe];
    let mut script = Script::api_231();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (physical, backing) = script.pool(
        objects.device,
        PHYSICAL | CPU_UNCACHED | GPU_NO_ACCESS,
        POOL_SIZE,
    );
    script.data(backing + PAGE, &SOURCE);
    let virtual_pool = reserve_virtual_pool(&mut script, &objects, SEGMENT_STRIDE + POOL_SIZE);
    let (_, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let pool_address = script.object();
    let accepted = map_pool(
        &mut script,
        virtual_pool,
        &[Request {
            physical,
            physical_offset: PAGE,
            virtual_offset: SEGMENT_STRIDE,
        }],
        AMPERE_GENERIC_STORAGE_CLASS,
    );
    script
        .call_with(
            "nvnMemoryPoolGetBufferAddress",
            &[Address(virtual_pool)],
            &[],
            Some(pool_address),
        )
        .data(
            storage,
            &(VIRTUAL_POOL_ADDRESS + SEGMENT_STRIDE).to_le_bytes(),
        )
        .data(storage + RESULT_OFFSET, &[0xff; 4]);
    bind_compute_read(&mut script, &objects);
    dispatch_address_test(&mut script, &objects, storage);
    script.submit_and_wait(&objects);

    let finished = run(&script);
    assert_eq!(finished.u64(accepted), 1);
    assert_eq!(finished.u64(pool_address), VIRTUAL_POOL_ADDRESS);
    assert_eq!(finished.bytes(storage + RESULT_OFFSET, 4), SOURCE);
}

/// Copies write and read back a range of a virtual pool that crosses a stride of the GPU address
/// space, over two physical pages, and read the bytes past the stride again after a remap.
#[test]
#[ignore = "requires headless Vulkan"]
fn copies_cross_a_stride_of_a_virtual_pool() {
    const SEGMENT_STRIDE: u64 = 1 << 31;
    const BYTES: u64 = 16;
    const SOURCE: [u8; BYTES as usize] = *b"crossing stride!";
    const REMAPPED: [u8; 8] = *b"remapped";
    let mut script = Script::default();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (physical, backing) = script.pool(
        objects.device,
        PHYSICAL | CPU_UNCACHED | GPU_NO_ACCESS,
        POOL_SIZE + PAGE,
    );
    script.data(backing + 2 * PAGE, &REMAPPED);
    let virtual_pool = reserve_virtual_pool(&mut script, &objects, SEGMENT_STRIDE + POOL_SIZE);
    let (_, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (source, read) = (storage, storage + 0x100);
    script.data(source, &SOURCE);
    let pool_address = script.object();
    script.call_with(
        "nvnMemoryPoolGetBufferAddress",
        &[Address(virtual_pool)],
        &[],
        Some(pool_address),
    );
    let accepted = map_pool(
        &mut script,
        virtual_pool,
        &[0, PAGE].map(|offset| Request {
            physical,
            physical_offset: offset,
            virtual_offset: SEGMENT_STRIDE - PAGE + offset,
        }),
        GENERIC_STORAGE_CLASS,
    );
    let crossing = VIRTUAL_POOL_ADDRESS + SEGMENT_STRIDE - BYTES / 2;
    let buffer = Address(objects.command_buffer);
    for (from, to) in [
        (Address(source), Value(crossing)),
        (Value(crossing), Address(read)),
    ] {
        script.call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[buffer, from, to, Value(BYTES), Value(0)],
        );
    }
    script.submit_and_wait(&objects);
    let copied = script.object();
    script.observe(read, copied);
    script.observe(read + 8, copied + 8);
    let remapped = map_pool(
        &mut script,
        virtual_pool,
        &[Request {
            physical,
            physical_offset: 2 * PAGE,
            virtual_offset: SEGMENT_STRIDE,
        }],
        GENERIC_STORAGE_CLASS,
    );
    let read_again = storage + 0x200;
    script
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                buffer,
                Value(crossing),
                Address(read_again),
                Value(BYTES),
                Value(0),
            ],
        )
        .submit_and_wait(&objects);

    let finished = run(&script);
    assert_eq!(
        [accepted, remapped].map(|result| finished.u64(result)),
        [1; 2]
    );
    assert_eq!(finished.u64(pool_address), VIRTUAL_POOL_ADDRESS);
    assert_eq!(finished.bytes(copied, BYTES as usize), SOURCE);
    assert_eq!(
        finished.bytes(read_again, BYTES as usize),
        [&SOURCE[..8], &REMAPPED[..]].concat()
    );
}

/// A storage binding spans two mapped pages. The shader copies a word from the first
/// page to the second, and the next submission binds the same address after a remap.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn bound_storage_reads_and_writes_follow_virtual_remaps() {
    use super::state::{ampere, bind_ampere_program};

    const COMPUTE: u8 = 5;
    const RESULT_OFFSET: u64 = 0x100;
    const BUFFER_SIZE: u64 = 2 * RESULT_OFFSET;
    const BUFFER_OFFSET: u64 = PAGE - RESULT_OFFSET;
    let mut script = Script::api_231();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (physical, backing) = script.pool(
        objects.device,
        PHYSICAL | CPU_UNCACHED | GPU_NO_ACCESS,
        2 * POOL_SIZE,
    );
    let virtual_pool = reserve_virtual_pool(&mut script, &objects, POOL_SIZE);
    let builder = Address(script.object());
    let buffer = Address(script.object());
    let range = script.object();
    script
        .call("nvnBufferBuilderSetDefaults", &[builder])
        .call(
            "nvnBufferBuilderSetDevice",
            &[builder, Address(objects.device)],
        )
        .call(
            "nvnBufferBuilderSetStorage",
            &[
                builder,
                Address(virtual_pool),
                Value(BUFFER_OFFSET),
                Value(BUFFER_SIZE),
            ],
        )
        .call("nvnBufferInitialize", &[buffer, builder])
        .call_with("nvnBufferGetAddress", &[buffer], &[], Some(range))
        .data(range + 8, &BUFFER_SIZE.to_le_bytes());

    let words = [
        [0x0000_0400_0000_7a02, ampere::SCHEDULE | 0xf00], // MOV R0, c[0][0x10]
        [0x0000_0500_0001_7a02, ampere::SCHEDULE | 0xf00], // MOV R1, c[0][0x14]
        [0x0000_003f_0004_7981, 0x000f_c800_0c1e_0900],    // LDG.E R4, [R0.64+URZ]
        [
            (RESULT_OFFSET << 40) | 0x0000_0004_0000_7986,
            0x000f_c800_0c10_093f, // STG.E [R0.64+0x100], R4
        ],
        ampere::EXIT,
    ];
    let mut control = [0; 0xd8];
    for at in [0x58, 0x5c, 0x60, 0xa8, 0xb2] {
        control[at] = 1;
    }
    control[0xba] = 32;
    bind_ampere_program(
        &mut script,
        &objects,
        &[(COMPUTE, words.into_iter().flatten().collect(), control)],
    );

    let command_buffer = Address(objects.command_buffer);
    let results = [(0, [0x11; 4]), (POOL_SIZE, [0x22; 4])].map(|(offset, source)| {
        script.data(backing + offset + BUFFER_OFFSET, &source);
        let accepted = map_pool(
            &mut script,
            virtual_pool,
            &[0, PAGE].map(|virtual_offset| Request {
                physical,
                physical_offset: offset + virtual_offset,
                virtual_offset,
            }),
            AMPERE_GENERIC_STORAGE_CLASS,
        );
        script
            .call(
                "nvnCommandBufferBindStorageBuffers",
                &[
                    command_buffer,
                    Value(u64::from(COMPUTE)),
                    Value(0),
                    Value(1),
                    Address(range),
                ],
            )
            .call(
                "nvnCommandBufferDispatchCompute",
                &[command_buffer, Value(1), Value(1), Value(1)],
            );
        let fence = script.submit_and_wait(&objects);
        let observed = script.object();
        script.copy_words(backing + offset + PAGE, observed, 1);
        (accepted, fence, observed, source)
    });

    let finished = run(&script);
    for (accepted, fence, observed, source) in results {
        assert_eq!(finished.u64(accepted), 1);
        super::assert_signaled(finished.u64(fence));
        assert_eq!(finished.bytes(observed, source.len()), source);
    }
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn split_storage_remaps_via_sparse_aliases_or_transfers() {
    check_split_storage_remaps(run);
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn split_storage_remaps_via_transfers_without_sparse_buffers() {
    check_split_storage_remaps(run_without_sparse_buffers);
}

fn check_split_storage_remaps(run: impl FnOnce(&Script) -> Finished) {
    use super::state::{ampere, bind_ampere_program};

    const COMPUTE: u8 = 5;
    const WRITE_OFFSET: u64 = 8;
    const FIRST_WORD: [u8; 4] = [0x11; 4];
    const SECOND_WORD: [u8; 4] = [0x22; 4];
    const REPLACEMENT_WORD: [u8; 4] = [0x33; 4];

    let mut script = Script::api_231();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let [
        (first, first_storage),
        (second, second_storage),
        (replacement, replacement_storage),
    ] = [FIRST_WORD, SECOND_WORD, REPLACEMENT_WORD].map(|word| {
        let (pool, storage) = script.pool(
            objects.device,
            PHYSICAL | CPU_UNCACHED | GPU_NO_ACCESS,
            POOL_SIZE,
        );
        script.data(storage, &word);
        (pool, storage)
    });
    let virtual_pool = reserve_virtual_pool(&mut script, &objects, POOL_SIZE);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let ranges = script.object();
    script
        .data(output + 4, &REPLACEMENT_WORD)
        .call_with(
            "nvnMemoryPoolGetBufferAddress",
            &[Address(virtual_pool)],
            &[],
            Some(ranges),
        )
        .data(ranges + 8, &POOL_SIZE.to_le_bytes())
        .pointer(ranges + 16, output)
        .data(ranges + 24, &8u64.to_le_bytes());
    let dispatch = |script: &mut Script, count| {
        let command_buffer = Address(objects.command_buffer);
        script
            .call(
                "nvnCommandBufferBindStorageBuffers",
                &[
                    command_buffer,
                    Value(u64::from(COMPUTE)),
                    Value(0),
                    Value(count),
                    Address(ranges),
                ],
            )
            .call(
                "nvnCommandBufferDispatchCompute",
                &[command_buffer, Value(1), Value(1), Value(1)],
            );
        script.submit_and_wait(&objects)
    };

    let reads = [
        [0x0000_0400_0000_7a02, ampere::SCHEDULE | 0xf00], // MOV R0, c[0][0x10]
        [0x0000_0500_0001_7a02, ampere::SCHEDULE | 0xf00], // MOV R1, c[0][0x14]
        [0x0000_003f_0004_7981, 0x000f_c800_0c1e_0900],    // LDG.E R4, [R0.64+URZ]
        [
            (PAGE << 40) | 0x0000_003f_0005_7981,
            0x000f_c800_0c1e_0900, // LDG.E R5, [R0.64+PAGE]
        ],
    ];
    let mut control = [0; 0xd8];
    for at in [0x58, 0x5c, 0x60, 0xa8, 0xb2] {
        control[at] = 1;
    }
    control[0xba] = 32;
    let swap_words = [
        [
            (WRITE_OFFSET << 40) | 0x0000_0005_0000_7986,
            0x000f_c800_0c10_093f, // STG.E [R0.64+8], R5
        ],
        [
            ((PAGE + WRITE_OFFSET) << 40) | 0x0000_0004_0000_7986,
            0x000f_c800_0c10_093f, // STG.E [R0.64+PAGE+8], R4
        ],
        ampere::EXIT,
    ];
    let words = reads.into_iter().chain(swap_words).flatten().collect();
    bind_ampere_program(&mut script, &objects, &[(COMPUTE, words, control)]);

    let onto = |physical, virtual_offset| Request {
        physical,
        physical_offset: 0,
        virtual_offset,
    };
    let initial = [onto(first, 0), onto(second, PAGE)];
    let remapped = [onto(replacement, PAGE)];
    let writes = [
        (initial.as_slice(), second_storage, SECOND_WORD),
        (remapped.as_slice(), replacement_storage, REPLACEMENT_WORD),
    ]
    .map(|(requests, second_storage, second_word)| {
        let accepted = map_pool(
            &mut script,
            virtual_pool,
            requests,
            AMPERE_GENERIC_STORAGE_CLASS,
        );
        let fence = dispatch(&mut script, 1);
        let observed = script.object();
        script
            .copy_words(first_storage + WRITE_OFFSET, observed, 1)
            .copy_words(second_storage + WRITE_OFFSET, observed + 8, 1);
        (accepted, fence, observed, second_word)
    });

    // Read the hole through a read-only binding of the virtual range.
    control[0xb2] = 2;
    control[0xba] = 48;
    let copy_words = [
        [0x0000_0800_0002_7a02, ampere::SCHEDULE | 0xf00], // MOV R2, c[0][0x20]
        [0x0000_0900_0003_7a02, ampere::SCHEDULE | 0xf00], // MOV R3, c[0][0x24]
        [0x0000_0004_0200_7986, 0x000f_c800_0c10_093f],    // STG.E [R2.64+URZ], R4
        [0x0000_0405_0200_7986, 0x000f_c800_0c10_093f],    // STG.E [R2.64+4], R5
        ampere::EXIT,
    ];
    let words = reads.into_iter().chain(copy_words).flatten().collect();
    bind_ampere_program(&mut script, &objects, &[(COMPUTE, words, control)]);
    let unmapped = map_pool(
        &mut script,
        virtual_pool,
        &[onto(0, PAGE)],
        AMPERE_GENERIC_STORAGE_CLASS,
    );
    let fence = dispatch(&mut script, 2);

    let finished = run(&script);
    for (accepted, fence, observed, second_word) in writes {
        assert_eq!(finished.u64(accepted), 1);
        super::assert_signaled(finished.u64(fence));
        assert_eq!(finished.bytes(observed, 4), second_word);
        assert_eq!(finished.bytes(observed + 8, 4), FIRST_WORD);
    }
    assert_eq!(finished.u64(unmapped), 1);
    super::assert_signaled(finished.u64(fence));
    assert_eq!(finished.bytes(output, 4), FIRST_WORD);
    assert_eq!(finished.bytes(output + 4, 4), [0; 4]);
}

/// Two rendered attachments exchange their physical pages in one map. Both outgoing surfaces
/// must be stored before either bound attachment loads the other one's page.
#[test]
#[ignore = "requires headless Vulkan"]
fn remapping_rendered_pages_preserves_their_texels() {
    use super::texels::{TARGET_2D, texture_at_offset};
    let mut script = Script::default();
    let objects = script.device();
    let mut pools = pools(&mut script, &objects);
    const RGBA8: u64 = 0x25;
    let [first_surface, other] = [0, PAGE].map(|offset| {
        texture_at_offset(
            &mut script,
            &objects,
            (pools.virtual_pool, offset),
            (TARGET_2D, RGBA8, [SIDE, SIDE, 1]),
            (0, 0),
        )
    });
    pools.texture = first_surface;
    let onto = |virtual_offset, physical_offset| Request {
        physical: pools.physical,
        virtual_offset,
        physical_offset,
    };
    map(&mut script, &pools, &[onto(0, PAGE), onto(PAGE, 0)]);
    let targets = script.object();
    let first = script.object();
    let second = script.object();
    let cmd = Address(objects.command_buffer);
    script
        .pointer(targets, pools.texture)
        .pointer(targets + 8, other)
        .data(first, &super::COLOR.map(f32::to_le_bytes).concat())
        .data(
            second,
            &[0.0f32, 1.0, 0.0, 1.0].map(f32::to_le_bytes).concat(),
        )
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                cmd,
                Value(2),
                Address(targets),
                Value(0),
                Value(0),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferSetScissor",
            &[cmd, Value(0), Value(0), Value(SIDE), Value(SIDE)],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[cmd, Value(0), Address(first), Value(0xf)],
        );
    script.call(
        "nvnCommandBufferClearColor",
        &[cmd, Value(1), Address(second), Value(0xf)],
    );
    script.submit_and_wait(&objects);
    map(&mut script, &pools, &[onto(0, 0), onto(PAGE, PAGE)]);
    read_back(&mut script, &objects, &pools, pools.output);
    pools.texture = other;
    read_back(&mut script, &objects, &pools, pools.output + 0x100);
    script.submit_and_wait(&objects);
    let observed = script.object();
    observe(&mut script, pools.output, observed);
    observe(
        &mut script,
        pools.output + 0x100,
        observed + TEXTURE_BYTES as u64,
    );
    let finished = run(&script);
    assert_eq!(
        finished.bytes(observed, TEXTURE_BYTES),
        [0, 255, 0, 255].repeat(16)
    );
    assert_eq!(
        finished.bytes(observed + TEXTURE_BYTES as u64, TEXTURE_BYTES),
        super::COLOR_TEXELS.repeat(4)
    );
}

/// Two samples keep their distinct RGB values when rendering writes the fourth channel
/// and a remap stores the surface into the old physical page.
#[test]
#[ignore = "requires headless Vulkan with sample rate shading"]
fn remapping_a_multisample_surface_preserves_each_sample() {
    const TARGET_2D_MULTISAMPLE: u64 = 5;
    const RGBA8: u64 = 0x25;
    let mut script = Script::default();
    let objects = script.device();
    let pools = pools(&mut script, &objects);
    let builder = Address(script.object());
    let surface = script.object();
    let targets = script.object();
    let color = script.object();
    let cmd = Address(objects.command_buffer);
    script
        .data(pools.physical_storage, &[21, 31, 41, 0, 112, 122, 132, 0])
        .call("nvnTextureBuilderSetDefaults", &[builder])
        .call(
            "nvnTextureBuilderSetDevice",
            &[builder, Address(objects.device)],
        )
        .call(
            "nvnTextureBuilderSetTarget",
            &[builder, Value(TARGET_2D_MULTISAMPLE)],
        )
        .call("nvnTextureBuilderSetSamples", &[builder, Value(4)])
        .call(
            "nvnTextureBuilderSetSize2D",
            &[builder, Value(SIDE), Value(SIDE)],
        )
        .call("nvnTextureBuilderSetFormat", &[builder, Value(RGBA8)])
        .call(
            "nvnTextureBuilderSetStorage",
            &[builder, Address(pools.virtual_pool), Value(0)],
        )
        .call("nvnTextureInitialize", &[Address(surface), builder]);
    let onto = |physical_offset| Request {
        physical: pools.physical,
        virtual_offset: 0,
        physical_offset,
    };
    map(&mut script, &pools, &[onto(0)]);
    script
        .pointer(targets, surface)
        .data(
            color,
            &[0.0f32, 0.0, 0.0, 1.0].map(f32::to_le_bytes).concat(),
        )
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
            &[cmd, Value(0), Value(0), Value(SIDE), Value(SIDE)],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[cmd, Value(0), Address(color), Value(8)],
        );
    script.submit_and_wait(&objects);
    map(&mut script, &pools, &[onto(PAGE)]);
    script.fence_and_wait(&objects);
    let seen = script.object();
    script.observe(pools.physical_storage, seen);
    assert_eq!(
        run(&script).bytes(seen, 8),
        [21, 31, 41, 255, 112, 122, 132, 255]
    );
}

/// A batch whose first request fails answers false and leaves the mapping as it was, the later
/// valid request included.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_failed_batch_changes_no_mapping() {
    let mut script = Script::default();
    let objects = script.device();
    let pools = pools(&mut script, &objects);
    let accepted = map(
        &mut script,
        &pools,
        &[Request {
            physical: pools.physical,
            virtual_offset: 0,
            physical_offset: PAGE,
        }],
    );
    let failed = map(
        &mut script,
        &pools,
        &[
            Request {
                physical: pools.physical,
                virtual_offset: 0,
                physical_offset: POOL_SIZE,
            },
            Request {
                physical: pools.physical,
                virtual_offset: 0,
                physical_offset: 0,
            },
        ],
    );
    read_back(&mut script, &objects, &pools, pools.output);
    script.submit_and_wait(&objects);
    let observed = script.object();
    observe(&mut script, pools.output, observed);

    let finished = run(&script);
    assert_eq!((finished.u64(accepted), finished.u64(failed)), (1, 0));
    assert_eq!(finished.bytes(observed, TEXTURE_BYTES), SECOND);
}

/// A draw against an unbound handle builds the pool heap while its registered texture has
/// no backing. The next draw can sample that slot as soon as the virtual range is mapped.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_registered_heap_texture_becomes_sampleable_on_map() {
    use super::state::{bind_sampled_texture, bind_texture_handle, pixels, point, program, scene};

    let (mut script, objects, target) = scene(1.0);
    let pools = pools(&mut script, &objects);
    let (descriptors, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
    bind_sampled_texture(&mut script, &objects, descriptors, pools.texture);
    // TLD reads texel (0, 0) through the fragment stage's first bound handle.
    program(
        &mut script,
        &objects,
        &[
            0x0100_0000_0007_f001,
            0x0100_0000_0007_f002,
            (0x3700u64 << 50) | (2 << 28) | (15 << 31) | (8 << 36) | (1 << 8) | (7 << 16),
            0xe300_0000_0007_000f,
        ],
    );
    point(&mut script, &objects, 0);
    script.submit_and_wait(&objects);
    map(
        &mut script,
        &pools,
        &[Request {
            physical: pools.physical,
            virtual_offset: 0,
            physical_offset: PAGE,
        }],
    );
    const SLOT: u64 = 256;
    bind_texture_handle(&mut script, &objects, SLOT | (SLOT << 20));
    point(&mut script, &objects, 1);
    assert_eq!(pixels(&mut script, &objects, target)[4..8], SECOND[..4]);
}

/// Two layers of a 128 MiB virtual array use disjoint physical pages. Unmapping the
/// first must zero its texels without changing the second layer's residency.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn releasing_a_virtual_page_preserves_other_resident_layers() {
    let mut script = Script::api_231();
    let objects = script.device();
    const LAYER: u64 = 2048 * 2048 * 4;
    let pools = reserved(&mut script, &objects, 8 * LAYER, CPU_UNCACHED);
    let atlas = super::texels::texture_at(
        &mut script,
        &objects,
        pools.virtual_pool,
        (4, 0x25, [2048, 2048, 8]),
        (1 << 5, 0),
    );
    let tile = script.object();
    script.call(
        "nvnTextureGetSparseTileLayout",
        &[Address(atlas), Address(tile)],
    );
    let assign = |script: &mut Script, layer: u64, source: Option<u64>| {
        let request = script.object();
        if let Some(offset) = source {
            script
                .pointer(request, pools.physical)
                .data(request + 8, &offset.to_le_bytes());
        }
        script
            .data(request + 16, &(layer * LAYER).to_le_bytes())
            .data(request + 24, &PAGE.to_le_bytes())
            .data(request + 32, &0x108u32.to_le_bytes())
            .call(
                "nvnMemoryPoolMapVirtual",
                &[Address(pools.virtual_pool), Value(1), Address(request)],
            );
    };
    assign(&mut script, 0, Some(0));
    assign(&mut script, 1, Some(PAGE));
    let observed = script.object();
    let read = |script: &mut Script, layer: u32, slot: u64| {
        let region = script.object();
        script
            .data(
                region,
                &[0, 0, layer, 2, 1, 1].map(u32::to_le_bytes).concat(),
            )
            .call(
                "nvnCommandBufferCopyTextureToBuffer",
                &[
                    Address(objects.command_buffer),
                    Address(atlas),
                    Value(0),
                    Address(region),
                    Address(pools.output + slot * 8),
                    Value(0),
                ],
            );
        script.submit_and_wait(&objects);
        script.observe(pools.output + slot * 8, observed + slot * 8);
    };
    read(&mut script, 0, 0);
    let changed = [0xac; 8];
    let region = script.object();
    let source = pools.output + 0x100;
    script
        .data(source, &changed)
        .data(
            region,
            &[0u32, 0, 0, 2, 1, 1].map(u32::to_le_bytes).concat(),
        )
        .call(
            "nvnCommandBufferCopyBufferToTexture",
            &[
                Address(objects.command_buffer),
                Address(source),
                Address(atlas),
                Value(0),
                Address(region),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    assign(&mut script, 0, None);
    read(&mut script, 0, 1);
    read(&mut script, 1, 2);
    assign(&mut script, 0, Some(0));
    read(&mut script, 0, 3);
    let upload = script.object();
    let cpu = [0x3d; 8];
    script
        .data(upload, &cpu)
        .copy_object(upload, pools.physical_storage + PAGE);
    read(&mut script, 1, 4);
    let finished = run(&script);
    let dimensions: Vec<_> = finished
        .bytes(tile, 16)
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(dimensions, [1, 128, 128, 1]);
    assert_eq!(
        finished.bytes(observed, 40),
        [&FIRST[..8], &[0; 8], &SECOND[..8], &changed, &cpu].concat()
    );
}

/// A Switch 1 sparse volume lies in storage by its 64 KiB tiles, as its tile layout reports: a
/// BC1 tile is 4x2x16 GOBs, and the page mapped at the second tile holds that tile's texels.
/// The volume is two tiles high and deep, so blocks sized to hold level 0 put other texels
/// in that page.
#[test]
#[ignore = "requires headless Vulkan"]
fn switch_1_sparse_volume_pages_hold_whole_tiles() {
    use super::texels::{FORMAT_BC1, TARGET_3D};
    const SPARSE: u64 = 1 << 5;
    const BLOCK: [u8; 8] = [0x5a, 0xa5, 0x3c, 0xc3, 0x0f, 0xf0, 0x69, 0x96];
    let mut script = Script::release_7_3_2();
    let objects = script.device();
    let (physical, storage) = script.pool(
        objects.device,
        PHYSICAL | CPU_UNCACHED | GPU_NO_ACCESS,
        POOL_SIZE,
    );
    script.data(storage + PAGE, &BLOCK);
    let virtual_pool = reserve_virtual_pool(&mut script, &objects, 8 * PAGE);
    // Two by two by two tiles of 128x64x16 texels.
    let volume = super::texels::texture_at(
        &mut script,
        &objects,
        virtual_pool,
        (TARGET_3D, FORMAT_BC1, [256, 128, 32]),
        (SPARSE, 0),
    );
    let tile = script.object();
    script.call(
        "nvnTextureGetSparseTileLayout",
        &[Address(volume), Address(tile)],
    );
    let accepted = map_pool(
        &mut script,
        virtual_pool,
        &[Request {
            physical,
            physical_offset: PAGE,
            virtual_offset: PAGE,
        }],
        GENERIC_STORAGE_CLASS,
    );
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let observed = script.object();
    super::texels::read_back(
        &mut script,
        &objects,
        (volume, [128, 0, 0, 4, 4, 1]),
        output,
        observed,
    );

    let finished = run(&script);
    assert_eq!(finished.u64(accepted), 1);
    let layout: Vec<_> = finished
        .bytes(tile, 16)
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(layout, [1, 128, 64, 16]);
    assert_eq!(finished.bytes(observed, 8), BLOCK);
}

/// An attachment that renders BC3 or ASTC blocks stays bound across a remap and a CPU write.
/// Clearing its second block must leave the new first block from each backing intact.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn bound_block_target_keeps_incoming_page_texels() {
    for (format, width, height) in [(0x44, 8, 4), (0x8e, 16, 8)] {
        check_bound_block_target(format, width, height);
    }
}

fn check_bound_block_target(format: u64, width: u32, height: u32) {
    let mut script = Script::api_231();
    let objects = script.device();
    let pools = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    let atlas = super::texels::texture_at(
        &mut script,
        &objects,
        pools.virtual_pool,
        (
            super::texels::TARGET_2D,
            format,
            [u64::from(width), u64::from(height), 1],
        ),
        (0, 0),
    );
    let view = script.object();
    let targets = script.object();
    let views = script.object();
    let clear = script.object();
    let observed = script.object();
    let cmd = Address(objects.command_buffer);
    script
        .pointer(targets, atlas)
        .pointer(views, view)
        .data(clear, &[0x78; 16])
        .call("nvnTextureViewSetDefaults", &[Address(view)])
        .call("nvnTextureViewSetFormat", &[Address(view), Value(0x2f)]);
    for i in 0..3 {
        if i < 2 {
            let request = script.object();
            script
                .pointer(request, pools.physical)
                .data(request + 8, &(i * PAGE).to_le_bytes())
                .data(request + 24, &PAGE.to_le_bytes())
                .data(request + 32, &0x100u32.to_le_bytes())
                .call(
                    "nvnMemoryPoolMapVirtual",
                    &[Address(pools.virtual_pool), Value(1), Address(request)],
                );
        } else {
            let cpu = script.object();
            script
                .data(cpu, &[0x33; 16])
                .copy_object(cpu, pools.physical_storage + PAGE);
        }
        if i == 0 {
            script
                .call(
                    "nvnCommandBufferSetRenderTargets",
                    &[
                        cmd,
                        Value(1),
                        Address(targets),
                        Address(views),
                        Value(0),
                        Value(0),
                    ],
                )
                .call(
                    "nvnCommandBufferSetScissor",
                    &[cmd, Value(1), Value(0), Value(1), Value(1)],
                );
        }
        script.call(
            "nvnCommandBufferClearColorui",
            &[cmd, Value(0), Address(clear), Value(0xf)],
        );
        script.submit_and_wait(&objects);
        super::texels::read_back(
            &mut script,
            &objects,
            (atlas, [0, 0, 0, width, height, 1]),
            pools.output + i * 32,
            observed + i * 32,
        );
    }
    let finished = run(&script);
    for (i, value) in [0x11, 0x22, 0x33].into_iter().enumerate() {
        assert_eq!(
            finished.bytes(observed + i as u64 * 32, 32),
            [[value; 16], [0x78; 16]].concat()
        );
    }
}

/// The title binds a D16 array over discontiguous physical pages. Its sampled layers
/// must keep their depth bytes, including a zero depth in an unmapped layer.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn discontiguous_depth_tiles_reach_the_virtual_array() {
    let mut script = Script::api_231();
    let objects = script.device();
    let pools = reserved(&mut script, &objects, 64 << 20, CPU_UNCACHED);
    let atlas = super::texels::texture_at(
        &mut script,
        &objects,
        pools.virtual_pool,
        (4, 0x32, [512, 512, 101]),
        (0x28, 0),
    );
    let request = script.object();
    const LAYER: u64 = 512 * 512 * 2;
    for (i, (offset, physical)) in [(0, PAGE), (2 * LAYER, 0)].into_iter().enumerate() {
        let at = request + i as u64 * REQUEST_SIZE;
        script
            .pointer(at, pools.physical)
            .data(at + 8, &physical.to_le_bytes())
            .data(at + 16, &offset.to_le_bytes())
            .data(at + 24, &PAGE.to_le_bytes())
            .data(at + 32, &0x108u32.to_le_bytes());
    }
    script.call(
        "nvnMemoryPoolMapVirtual",
        &[Address(pools.virtual_pool), Value(2), Address(request)],
    );
    let observed = script.object();
    for i in 0..3u32 {
        let region = script.object();
        script
            .data(region, &[0, 0, i, 4, 1, 1].map(u32::to_le_bytes).concat())
            .call(
                "nvnCommandBufferCopyTextureToBuffer",
                &[
                    Address(objects.command_buffer),
                    Address(atlas),
                    Value(0),
                    Address(region),
                    Address(pools.output + u64::from(i) * 8),
                    Value(0),
                ],
            );
    }
    script.submit_and_wait(&objects);
    for i in 0..3 {
        script.observe(pools.output + i * 8, observed + i * 8);
    }
    assert_eq!(
        run(&script).bytes(observed, 24),
        [&SECOND[..8], &[0; 8], &FIRST[..8]].concat()
    );
}

/// Copying an ordinary ASTC block into two array layers changes only the mapped layer.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn astc_copies_discard_blocks_in_unmapped_layers() {
    const ASTC_8X8_SRGB: u64 = 0x8e;
    let mut script = Script::api_231();
    let objects = script.device();
    let pools = reserved(&mut script, &objects, 4 * PAGE, CPU_NO_ACCESS);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let source = super::texels::texture_at(
        &mut script,
        &objects,
        pool,
        (1, ASTC_8X8_SRGB, [8, 8, 1]),
        (0, 0),
    );
    let raw_alias =
        super::texels::texture_at(&mut script, &objects, pool, (1, 0x2f, [16, 8, 1]), (0, 0));
    let destination = super::texels::texture_at_offset(
        &mut script,
        &objects,
        (pools.virtual_pool, 2 * PAGE),
        (4, ASTC_8X8_SRGB, [512, 512, 2]),
        (1 << 5, 0),
    );
    map_as(
        &mut script,
        &pools,
        &[Request {
            physical: pools.physical,
            physical_offset: 0,
            virtual_offset: 2 * PAGE,
        }],
        0x100,
    );
    let block = [
        0xfc, 0xfd, 255, 255, 255, 255, 255, 255, 32, 32, 64, 64, 128, 128, 255, 255,
    ];
    let input = pools.output + 0x100;
    let pixel = script.object();
    script
        .data(input, &block)
        .data(pixel, &[0u32, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat())
        .call(
            "nvnCommandBufferCopyBufferToTexture",
            &[
                Address(objects.command_buffer),
                Address(input),
                Address(raw_alias),
                Value(0),
                Address(pixel),
                Value(0),
            ],
        );
    let update = script.object();
    let uniform_word = 0x8877_cc99u32;
    script.data(update, &uniform_word.to_le_bytes()).call(
        "nvnCommandBufferUpdateUniformBuffer",
        &[
            Address(objects.command_buffer),
            Address(storage),
            Value(16),
            Value(12),
            Value(4),
            Address(update),
        ],
    );
    let changed = 0xabcd_5678u32;
    script.call(
        "nvnCommandBufferClearBuffer",
        &[
            Address(objects.command_buffer),
            Address(storage + 8),
            Value(4),
            Value(u64::from(changed)),
        ],
    );
    let from = script.object();
    script.data(from, &[0u32, 0, 0, 8, 8, 1].map(u32::to_le_bytes).concat());
    for layer in 0..2 {
        let to = script.object();
        script
            .data(
                to,
                &[0u32, 0, layer, 8, 8, 1].map(u32::to_le_bytes).concat(),
            )
            .call(
                "nvnCommandBufferCopyTextureToTexture",
                &[
                    Address(objects.command_buffer),
                    Address(source),
                    Value(0),
                    Address(from),
                    Address(destination),
                    Value(0),
                    Address(to),
                    Value(0),
                ],
            );
    }
    let observed = script.object();
    super::texels::read_back(
        &mut script,
        &objects,
        (destination, [0, 0, 0, 8, 8, 2]),
        pools.output,
        observed,
    );
    let mut block = block;
    block[12..16].copy_from_slice(&uniform_word.to_le_bytes());
    block[8..12].copy_from_slice(&changed.to_le_bytes());
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 32), [block, [0; 16]].concat());
}

/// The bytes one of the copies `submit_long_copies` submits moves.
pub(super) const LONG_BYTES: u64 = 0x400_0000;
/// The width and height of `saved_texture`'s texture.
pub(super) const SAVED_SIDE: u32 = 64;
/// The layers of `saved_texture`'s texture: half of them in each of two pages.
const SAVED_LAYERS: u32 = 8;

/// The pool of `saved_texture`'s texture.
#[derive(Clone, Copy, Debug)]
pub(super) enum SavedPool {
    /// Its buffers reach guest memory itself.
    Uncached,
    /// Without sparse buffers its writes stay in chunks of video memory until they are saved.
    Cached,
    /// A virtual pool that maps physical storage.
    Virtual,
}
impl SavedPool {
    /// Runs `script` on the device that keeps the pool as described.
    pub(super) fn run(self, script: &Script) -> Finished {
        match self {
            Self::Uncached | Self::Virtual => run(script),
            Self::Cached => run_without_sparse_buffers(script),
        }
    }
    /// A pool of two pages for textures and the address of its storage.
    pub(super) fn reserve(self, script: &mut Script, objects: &Objects) -> (u64, u64) {
        const SIZE: u64 = 2 * PAGE;
        script.align_storage(SEGMENT_UNIT_BYTES);
        match self {
            Self::Uncached => script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, SIZE),
            Self::Cached => script.pool(objects.device, CPU_CACHED | GPU_CACHED, SIZE),
            Self::Virtual => {
                let flags = PHYSICAL | CPU_UNCACHED | GPU_NO_ACCESS;
                let (physical, storage) = script.pool(objects.device, flags, SIZE);
                let virtual_pool = reserve_virtual_pool(script, objects, SIZE);
                let pages = [0, PAGE].map(|offset| Request {
                    physical,
                    physical_offset: offset,
                    virtual_offset: offset,
                });
                map_pool(script, virtual_pool, &pages, GENERIC_STORAGE_CLASS);
                (virtual_pool, storage)
            }
        }
    }
}

/// Whether the CPU read the storage of `saved_texture`'s texture after its clear.
#[derive(Clone, Copy, Debug)]
pub(super) enum FirstClear {
    Saved,
    Unsaved,
}

/// A cleared texture whose storage the CPU reads through faults, that storage, and memory for
/// `submit_long_copies`.
pub(super) fn saved_texture(
    script: &mut Script,
    objects: &Objects,
    saved_pool: SavedPool,
    first_clear: FirstClear,
) -> (u64, u64, u64) {
    use super::texels::{FORMAT_RGBA8, TARGET_2D_ARRAY, texture_at_offset};
    let (pool, storage) = saved_pool.reserve(script, objects);
    // Texels of one layer would reach the CPU by write-backs, without a fault.
    let side = u64::from(SAVED_SIDE);
    let layout = (
        TARGET_2D_ARRAY,
        FORMAT_RGBA8,
        [side, side, u64::from(SAVED_LAYERS)],
    );
    let texture = texture_at_offset(script, objects, (pool, 0), layout, (0, 0));
    let long_flags = CPU_NO_ACCESS | GPU_CACHED;
    let (_, long) = script.pool(objects.device, long_flags, 2 * LONG_BYTES);
    super::copy(script, objects, long, long + LONG_BYTES, LONG_BYTES);
    let whole = [0, 0, 0, SAVED_SIDE, SAVED_SIDE, SAVED_LAYERS];
    super::clear_region_to(script, objects, texture, whole, [0.0, 1.0, 0.0, 1.0]);
    script.submit_and_wait(objects);
    if matches!(first_clear, FirstClear::Saved) {
        let read = script.object();
        script.copy_words(storage, read, 2);
    }
    (texture, storage, long)
}

/// Submits copies within `long` that keep the GPU busy while the CPU goes on.
pub(super) fn submit_long_copies(script: &mut Script, objects: &Objects, long: u64) {
    const COPIES: u64 = 100;
    let buffer = [Address(objects.command_buffer)];
    let handles = script.storage(COPIES * 8);
    super::copy(script, objects, long, long + LONG_BYTES, LONG_BYTES);
    script
        .call("nvnCommandBufferBarrier", &[buffer[0], Value(0x11)])
        .call_with("nvnCommandBufferEndRecording", &buffer, &[], Some(handles))
        // Each word reads the one before it, so every handle becomes the first.
        .copy_words(handles, handles + 8, COPIES - 1)
        .call(
            "nvnQueueSubmitCommands",
            &[Address(objects.queue), Value(COPIES), Address(handles)],
        )
        .call("nvnCommandBufferBeginRecording", &buffer);
}

/// Submits the recorded commands, many fills `elsewhere` and what `last` records together, and
/// goes on once the driver had time to record the first ones. It submits nothing of a submission
/// before it recorded every command buffer in it.
pub(super) fn submit_with_fills(
    script: &mut Script,
    objects: &Objects,
    elsewhere: u64,
    last: impl FnOnce(&mut Script),
) {
    /// How often the second command buffer runs, and the fills it makes.
    const RUNS: u64 = 1000;
    const FILLS: usize = 50;
    let buffer = Address(objects.command_buffer);
    let handles = script.storage((2 + RUNS) * 8);
    let end = |script: &mut Script, index| {
        let handle = Some(handles + index * 8);
        script
            .call_with("nvnCommandBufferEndRecording", &[buffer], &[], handle)
            .call("nvnCommandBufferBeginRecording", &[buffer]);
    };
    end(script, 0);
    for _ in 0..FILLS {
        let arguments = [buffer, Address(elsewhere), Value(16), Value(0x2222_2222)];
        script.call("nvnCommandBufferClearBuffer", &arguments);
    }
    end(script, 1);
    // Each word reads the one before it, so the later handles all become the second.
    script.copy_words(handles + 8, handles + 16, RUNS - 1);
    last(script);
    end(script, 1 + RUNS);
    script
        .call(
            "nvnQueueSubmitCommands",
            &[Address(objects.queue), Value(2 + RUNS), Address(handles)],
        )
        .call("nvnQueueFlush", &[Address(objects.queue)]);
    let delay = [(); 2].map(|()| script.storage(DELAY_WORDS * 8));
    script.copy_words(delay[0], delay[1], DELAY_WORDS);
}

/// The CPU reads a texture's storage while a clear of the texture is recorded but not submitted,
/// behind long copies, and again after the clear's fence. The first read saves an earlier clear,
/// which takes until the later one is submitted, or finds nothing to save and ends before.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_read_before_a_clear_is_submitted_leaves_it_to_the_next() {
    /// Long enough to meet the clear between its recording and its submission.
    const EARLY_READS: usize = 40;
    let pools = [SavedPool::Uncached, SavedPool::Cached, SavedPool::Virtual];
    let cases = pools.map(|pool| [(pool, FirstClear::Unsaved), (pool, FirstClear::Saved)]);
    for (pool, first_clear) in cases.into_iter().flatten() {
        let mut script = Script::default();
        let objects = script.device();
        let (texture, storage, long) = saved_texture(&mut script, &objects, pool, first_clear);
        let early = script.storage(PAGE / 4);

        submit_long_copies(&mut script, &objects, long);
        super::clear_texels(&mut script, &objects, texture, [SAVED_SIDE; 2]);
        script.submit(&objects);
        script.call("nvnQueueFlush", &[Address(objects.queue)]);
        for _ in 0..EARLY_READS {
            script.copy_words(storage, early, PAGE / 32);
        }
        script.fence_and_wait(&objects);
        let read = script.object();
        script.copy_words(storage, read, 2);

        let texels = pool.run(&script).bytes(read, 16).to_vec();
        assert_eq!(texels, super::COLOR_TEXELS, "{pool:?}, {first_clear:?}");
    }
}

/// A buffer copy into a texture's storage and a clear to the texels the storage held before are
/// recorded but not submitted, behind long copies, when the CPU reads the storage. After their
/// fence it reads the clear.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_clear_after_an_unsubmitted_copy_reaches_the_storage() {
    /// Long enough to meet the commands between their recording and their submission.
    const EARLY_READS: usize = 40;
    for pool in [SavedPool::Uncached, SavedPool::Cached] {
        let mut script = Script::default();
        let objects = script.device();
        let (texture, storage, long) =
            saved_texture(&mut script, &objects, pool, FirstClear::Saved);
        let (_, source) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
        script.data(source, &[0x11; TEXTURE_BYTES]);
        let early = script.storage(PAGE / 4);

        submit_long_copies(&mut script, &objects, long);
        super::copy(&mut script, &objects, source, storage, TEXTURE_BYTES as u64);
        script.call(
            "nvnCommandBufferBarrier",
            &[Address(objects.command_buffer), Value(0x11)],
        );
        let size = [SAVED_SIDE; 2];
        super::clear_texels_to(&mut script, &objects, texture, size, [0.0, 1.0, 0.0, 1.0]);
        script.submit(&objects);
        script.call("nvnQueueFlush", &[Address(objects.queue)]);
        for _ in 0..EARLY_READS {
            script.copy_words(storage, early, PAGE / 32);
        }
        script.fence_and_wait(&objects);
        let read = script.object();
        script.copy_words(storage, read, 2);

        let finished = pool.run(&script);
        assert_eq!(
            finished.bytes(read, 16),
            [0, 255, 0, 255].repeat(4),
            "{pool:?}"
        );
    }
}

/// A compute shader stores a word over the first texel of a clear recorded before it. The CPU and
/// a copy of the texture read that word, and the clear beside it.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn a_shader_store_after_a_clear_replaces_its_texels() {
    use super::state::{ampere, bind_ampere_program};
    const COMPUTE: u8 = 5;
    const STORED: u32 = 0x1122_3344;
    for pool in [SavedPool::Cached, SavedPool::Uncached] {
        let mut script = Script::api_231();
        let objects = script.device();
        let (texture, storage, _) = saved_texture(&mut script, &objects, pool, FirstClear::Saved);
        let mut control = [0; 0xd8];
        for at in [0x58, 0x5c, 0x60, 0xa8, 0xb2] {
            control[at] = 1;
        }
        control[0xba] = 32;
        let words = [
            [0x0000_0400_0000_7a02, ampere::SCHEDULE | 0xf00], // MOV R0, c[0][0x10]
            [0x0000_0500_0001_7a02, ampere::SCHEDULE | 0xf00], // MOV R1, c[0][0x14]
            ampere::mov(4, STORED),
            [0x0000_0004_0000_7986, 0x000f_c800_0c10_093f], // STG.E [R0.64], R4
            ampere::EXIT,
        ];
        let code = words.into_iter().flatten().collect();
        bind_ampere_program(&mut script, &objects, &[(COMPUTE, code, control)]);

        let size = [SAVED_SIDE; 2];
        super::clear_texels_to(&mut script, &objects, texture, size, [1.0, 1.0, 0.0, 1.0]);
        let buffer = Address(objects.command_buffer);
        script
            .call("nvnCommandBufferBarrier", &[buffer, Value(0x11)])
            .call(
                "nvnCommandBufferBindStorageBuffer",
                &[
                    buffer,
                    Value(u64::from(COMPUTE)),
                    Value(0),
                    Address(storage),
                    Value(16),
                ],
            )
            .call(
                "nvnCommandBufferDispatchCompute",
                &[buffer, Value(1), Value(1), Value(1)],
            );
        script.submit_and_wait(&objects);
        let read = script.object();
        script.copy_words(storage, read, 2);
        let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
        let gpu_read = script.storage(0x20);
        let layer = [0, 0, 0, SAVED_SIDE, SAVED_SIDE, 1];
        super::texels::read_back(&mut script, &objects, (texture, layer), output, gpu_read);

        let finished = pool.run(&script);
        let mut expected = [255, 255, 0, 255].repeat(4);
        expected[..4].copy_from_slice(&STORED.to_le_bytes());
        for (reader, at) in [("CPU", read), ("copy", gpu_read)] {
            assert_eq!(finished.bytes(at, 16), expected, "{pool:?}, {reader}");
        }
    }
}

/// A draw captures a vertex over the first texels of a clear recorded before it, through a virtual
/// pool. The CPU reads the vertex, and the clear beside it.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_capture_in_a_virtual_pool_keeps_a_clear_beside_it() {
    use super::transform_feedback::{CaptureProgram, VERTEX_BYTES, capture_scene};
    const VERTEX: [f32; 4] = [0.25, 0.5, 0.0, 1.0];
    let (mut script, objects) = capture_scene(CaptureProgram::Switch1, &[VERTEX]);
    let pool = SavedPool::Virtual;
    let (texture, storage, _) = saved_texture(&mut script, &objects, pool, FirstClear::Saved);
    let ends = script
        .pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE)
        .1;

    let size = [SAVED_SIDE; 2];
    super::clear_texels_to(&mut script, &objects, texture, size, [1.0, 1.0, 0.0, 1.0]);
    let buffer = Address(objects.command_buffer);
    let captured = Value(VIRTUAL_POOL_ADDRESS);
    script
        .call("nvnCommandBufferBarrier", &[buffer, Value(0x11)])
        .call(
            "nvnCommandBufferBindTransformFeedbackBuffer",
            &[buffer, Value(0), captured, Value(VERTEX_BYTES)],
        )
        .call(
            "nvnCommandBufferBeginTransformFeedback",
            &[buffer, Address(ends)],
        )
        .call(
            "nvnCommandBufferDrawArrays",
            &[buffer, Value(0), Value(0), Value(1)],
        )
        .call(
            "nvnCommandBufferEndTransformFeedback",
            &[buffer, Address(ends)],
        );
    script.submit_and_wait(&objects);
    let read = script.object();
    script.copy_words(storage, read, 4);

    let mut expected = super::state::position_bytes(&[VERTEX]);
    expected.extend([255, 255, 0, 255].repeat(4));
    for run in [run, run_without_sparse_buffers] {
        assert_eq!(run(&script).bytes(read, 32), expected);
    }
}

/// The CPU stores the complement of a finished clear's texels while a later buffer write to the
/// same page is recorded but not submitted. The page also took a buffer copy before the clear, so
/// the page's save has to tell the stored bytes from the copied ones.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_store_of_complemented_texels_stays() {
    use super::texels::{FORMAT_RGBA8, TARGET_2D_ARRAY, texture_at_offset};
    const LAYER_SIDE: u32 = 16;
    const STORED: [u8; 8] = [255, 0, 255, 0, 255, 0, 255, 0];
    let mut script = Script::default();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (pool, storage) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, PAGE);
    let side = u64::from(LAYER_SIDE);
    let layout = (TARGET_2D_ARRAY, FORMAT_RGBA8, [side, side, 2]);
    let texture = texture_at_offset(&mut script, &objects, (pool, 0), layout, (0, 0));
    let texture_bytes = side * side * 4 * 2;
    let (_, elsewhere) = script.pool(objects.device, CPU_NO_ACCESS | GPU_CACHED, PAGE);
    let buffer = Address(objects.command_buffer);
    let fill = |script: &mut Script, address, size, word| {
        let arguments = [buffer, Address(address), Value(size), Value(word)];
        script.call("nvnCommandBufferClearBuffer", &arguments);
    };
    fill(&mut script, storage, texture_bytes, 0x1111_1111);
    script.call("nvnCommandBufferBarrier", &[buffer, Value(0x11)]);
    let size = [LAYER_SIDE; 2];
    super::clear_texels_to(&mut script, &objects, texture, size, [0.0, 1.0, 0.0, 1.0]);
    script.submit_and_wait(&objects);

    fill(&mut script, storage + texture_bytes, 16, 0x2222_2222);
    submit_with_fills(&mut script, &objects, elsewhere, |_| {});
    let [payload, early, read] = [(); 3].map(|()| script.object());
    script
        .data(payload, &STORED)
        .copy_words(storage, early, 1)
        .copy_words(payload, storage, 1);
    script.fence_and_wait(&objects);
    script.copy_words(storage, read, 2);

    let finished = run_without_sparse_buffers(&script);
    assert_eq!(finished.bytes(early, 8), [0, 255, 0, 255].repeat(2));
    let expected = [STORED, [0, 255, 0, 255, 0, 255, 0, 255]].concat();
    assert_eq!(finished.bytes(read, 16), expected);
}

/// A clear of a texture follows a finished buffer copy into its storage and stays when a later
/// submission copies the texture. The CPU did not read the storage in between, so guest memory
/// still lacks the copy when the clear is recorded.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_clear_stays_after_a_finished_copy_into_the_storage() {
    let mut script = Script::default();
    let objects = script.device();
    let pool = SavedPool::Cached;
    let (texture, storage, _) = saved_texture(&mut script, &objects, pool, FirstClear::Saved);
    let [(_, source), (_, output)] =
        [(); 2].map(|()| script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE));
    script.data(source, &[0x11; TEXTURE_BYTES]);
    super::copy(&mut script, &objects, source, storage, TEXTURE_BYTES as u64);
    script.submit_and_wait(&objects);

    super::clear_texels(&mut script, &objects, texture, [SAVED_SIDE; 2]);
    script.submit_and_wait(&objects);
    let read = script.storage(0x20);
    let layer = [0, 0, 0, SAVED_SIDE, SAVED_SIDE, 1];
    super::texels::read_back(&mut script, &objects, (texture, layer), output, read);

    let finished = pool.run(&script);
    assert_eq!(finished.bytes(read, 16), super::COLOR_TEXELS);
}

/// A finished buffer fill lies in another texture's storage and shares a page with a texture. One
/// submission clears the texture, then rows of the other one, whose load brings the fill's bytes
/// into guest memory. The first clear stays. The other texture loads for the first time, or again.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_clear_stays_when_a_fill_beside_it_loads() {
    use super::texels::{FORMAT_RGBA8, TARGET_2D_ARRAY, TARGET_3D, texture_at_offset};
    const SIDE: u32 = 16;
    /// The bytes of either texture, half a page of the host.
    const TEXTURE_BYTES: u64 = 2 * (SIDE * SIDE * 4) as u64;
    const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
    let whole = [0, 0, 0, SIDE, SIDE, 2];
    let mut lost = Vec::new();
    for loaded_before in [false, true] {
        let mut script = Script::default();
        let objects = script.device();
        script.align_storage(SEGMENT_UNIT_BYTES);
        let (pool, storage) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, PAGE);
        let size = [u64::from(SIDE), u64::from(SIDE), 2];
        let [texture, other] =
            [(0, TARGET_2D_ARRAY), (TEXTURE_BYTES, TARGET_3D)].map(|(offset, target)| {
                let layout = (target, FORMAT_RGBA8, size);
                texture_at_offset(&mut script, &objects, (pool, offset), layout, (0, 0))
            });
        super::clear_region_to(&mut script, &objects, texture, whole, GREEN);
        if loaded_before {
            super::clear_region_to(&mut script, &objects, other, whole, GREEN);
        }
        script.submit_and_wait(&objects);
        let read = script.object();
        script.copy_words(storage, read, 1);
        script.call(
            "nvnCommandBufferClearBuffer",
            &[
                Address(objects.command_buffer),
                Address(storage + TEXTURE_BYTES),
                Value(TEXTURE_BYTES),
                Value(0x1111_1111),
            ],
        );
        script.submit_and_wait(&objects);

        super::clear_region_to(&mut script, &objects, texture, whole, super::COLOR);
        let rows = [0, 0, 0, SIDE, SIDE / 2, 1];
        super::clear_region_to(&mut script, &objects, other, rows, super::COLOR);
        script.submit_and_wait(&objects);
        let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
        let copied = script.object();
        super::texels::read_back(&mut script, &objects, (texture, whole), output, copied);

        let finished = run_without_sparse_buffers(&script);
        if finished.bytes(copied, 16) != super::COLOR_TEXELS {
            lost.push(loaded_before);
        }
    }
    assert!(lost.is_empty(), "loaded before: {lost:?}");
}

/// A texture takes a buffer fill on the GPU, and guest memory lacks the fill. The CPU then stores
/// into the same level, far from the filled texels. A copy of the texture shows the fill.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_fill_stays_when_the_cpu_stores_into_its_texture() {
    use super::texels::{FORMAT_RGBA8, TARGET_2D, texture_at_offset};
    const SIDE: u64 = 256;
    /// Where the block of the texel at (128, 128) starts in the storage, and its size.
    const FILLED_AT: u64 = 0x30000;
    const FILLED_BYTES: u64 = 0x2000;
    let mut script = Script::default();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let size = SIDE * SIDE * 4;
    let (pool, storage) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, size);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
    let layout = (TARGET_2D, FORMAT_RGBA8, [SIDE, SIDE, 1]);
    let texture = texture_at_offset(&mut script, &objects, (pool, 0), layout, (0, 0));
    let [loaded, read] = [(); 2].map(|()| script.storage(0x40));
    let filled = [128, 128, 0, 4, 4, 1];
    let buffer = Address(objects.command_buffer);
    let fill = [
        buffer,
        Address(storage + FILLED_AT),
        Value(FILLED_BYTES),
        Value(0x1111_1111),
    ];
    script
        .call("nvnCommandBufferClearBuffer", &fill)
        .call("nvnCommandBufferBarrier", &[buffer, Value(0x11)]);
    let elsewhere = output + 0x1000;
    super::texels::read_back(&mut script, &objects, (texture, filled), elsewhere, loaded);

    let payload = script.object();
    script
        .data(payload, &[7; 8])
        .copy_words(payload, storage, 1);
    super::texels::read_back(&mut script, &objects, (texture, filled), output, read);

    let finished = run_without_sparse_buffers(&script);
    assert_eq!(finished.bytes(read, 16), [0x11; 16]);
}

/// A linear texture takes a buffer fill on the GPU, and the fill waits behind long copies. The CPU
/// stores into another page of the texture meanwhile. A copy of the texture shows the fill.
#[test]
#[ignore = "requires headless Vulkan"]
fn an_unfinished_fill_stays_when_the_cpu_stores_beside_it() {
    use super::texels::{FORMAT_RGBA8, TARGET_2D, texture_at_offset};
    /// `NVN_TEXTURE_FLAGS_LINEAR`.
    const TEXTURE_LINEAR: u64 = 0x10;
    const SIDE: u64 = 256;
    const STRIDE: u64 = SIDE * 4;
    const FILLED_ROW: u32 = 192;
    let mut script = Script::default();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let size = SIDE * STRIDE;
    let (pool, storage) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, size);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
    let long_flags = CPU_NO_ACCESS | GPU_CACHED;
    let (_, long) = script.pool(objects.device, long_flags, 2 * LONG_BYTES);
    let layout = (TARGET_2D, FORMAT_RGBA8, [SIDE, SIDE, 1]);
    let linear = (TEXTURE_LINEAR, STRIDE);
    let texture = texture_at_offset(&mut script, &objects, (pool, 0), layout, linear);
    let [loaded, read] = [(); 2].map(|()| script.storage(0x40));
    let filled = [0, FILLED_ROW, 0, 4, 1, 1];
    let elsewhere = output + 0x1000;
    super::texels::read_back(&mut script, &objects, (texture, filled), elsewhere, loaded);

    submit_long_copies(&mut script, &objects, long);
    let fill = [
        Address(objects.command_buffer),
        Address(storage + u64::from(FILLED_ROW) * STRIDE),
        Value(STRIDE),
        Value(0x1111_1111),
    ];
    script.call("nvnCommandBufferClearBuffer", &fill);
    script.submit(&objects);
    script.call("nvnQueueFlush", &[Address(objects.queue)]);
    // The driver records the fill before the store.
    let delay = [(); 2].map(|()| script.storage(DELAY_WORDS * 8));
    let payload = script.object();
    script
        .copy_words(delay[0], delay[1], DELAY_WORDS)
        .data(payload, &[7; 8])
        .copy_words(payload, storage, 1);
    super::texels::read_back(&mut script, &objects, (texture, filled), output, read);

    let finished = run_without_sparse_buffers(&script);
    assert_eq!(finished.bytes(read, 16), [0x11; 16]);
}

/// How often the CPU stores while the driver records a submission, with a copy of `DELAY_WORDS`
/// after each store.
const STORES: u64 = 20;
const DELAY_WORDS: u64 = 0x8000;

/// The CPU stores into a texture's storage beside two clears of a few rows each, while the driver
/// records the second one again and again behind the first, and after its last submission. Before
/// that submission the CPU also stores into the second clear's rows. The clear replaces those
/// stores, though it gives the texels the value they had before them, and the others stay. The CPU
/// and the GPU read the same texels.
#[test]
#[ignore = "requires headless Vulkan"]
fn stores_beside_two_submitted_clears_stay() {
    const LAYER_BYTES: u64 = (SAVED_SIDE * SAVED_SIDE * 4) as u64;
    const ROWS: u32 = 8;
    /// Long enough that the stores last while the driver records the clears.
    const PAUSE_WORDS: u64 = 4 * DELAY_WORDS;
    const STORED: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    /// The texels of `saved_texture`, and of the second clear.
    const BEFORE: [u8; 8] = [0, 255, 0, 255, 0, 255, 0, 255];
    /// The bytes of the first row of GOBs' first GOB, which the second one follows in storage.
    const SECOND_ROWS_AT: u64 = 0x200;
    let pools = [SavedPool::Uncached, SavedPool::Cached, SavedPool::Virtual];
    let cases = pools.map(|pool| [(pool, FirstClear::Unsaved), (pool, FirstClear::Saved)]);
    for (pool, first_clear) in cases.into_iter().flatten() {
        let mut script = Script::default();
        let objects = script.device();
        let (texture, storage, long) = saved_texture(&mut script, &objects, pool, first_clear);
        let payload = script.object();
        script.data(payload, &[STORED; 2].concat());
        let delay = [(); 2].map(|()| script.storage(PAUSE_WORDS * 8));

        let clear = |script: &mut Script, row, colour| {
            let rows = [0, row, 0, SAVED_SIDE, ROWS, 1];
            super::clear_region_to(script, &objects, texture, rows, colour);
        };
        submit_long_copies(&mut script, &objects, long);
        clear(&mut script, 0, super::COLOR);
        script.submit(&objects);
        for index in 0..2 {
            clear(&mut script, ROWS, [0.0, 1.0, 0.0, 1.0]);
            if index == 0 {
                submit_long_copies(&mut script, &objects, long);
            } else {
                script.submit(&objects);
            }
            let beside = storage + LAYER_BYTES - (index + 1) * STORES * 8;
            for pair in 0..STORES / 2 {
                script.copy_words(payload, beside + pair * 16, 2);
                if index == 0 {
                    script.copy_words(payload, storage + SECOND_ROWS_AT + pair * 16, 2);
                }
                script.copy_words(delay[0], delay[1], PAUSE_WORDS);
            }
        }
        script.fence_and_wait(&objects);
        let seen = [(); 2].map(|()| script.storage(LAYER_BYTES));
        script.copy_words(storage, seen[0], LAYER_BYTES / 8);
        let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
        let layer = [0, 0, 0, SAVED_SIDE, SAVED_SIDE, 1];
        super::texels::read_back(&mut script, &objects, (texture, layer), output, seen[1]);
        script.copy_words(output, seen[1], LAYER_BYTES / 8);

        let finished = pool.run(&script);
        let cleared = u64::from(SAVED_SIDE * ROWS) * 4 / 8;
        let stored = 2 * STORES;
        let expected = [stored, cleared, LAYER_BYTES / 8 - stored - cleared];
        // The GPU reads the texels row by row, so its words lie elsewhere than in storage.
        for (reader, seen) in ["CPU", "GPU"].into_iter().zip(seen) {
            let words = finished.bytes(seen, LAYER_BYTES as usize).chunks_exact(8);
            let found = [&STORED, &super::COLOR_TEXELS[..8], &BEFORE]
                .map(|texels| words.clone().filter(|word| *word == texels).count() as u64);
            assert_eq!(found, expected, "{reader}, {pool:?}, {first_clear:?}");
        }
    }
}

/// The CPU stores into the second page of a texture's storage while a clear of texels in the first
/// page is recorded but not submitted, and before a clear beside the stored texels is recorded. The
/// CPU and the GPU read the stores and the second clear.
#[test]
#[ignore = "requires headless Vulkan"]
fn stores_in_a_page_before_its_first_clear_stay() {
    const LAYER_BYTES: u64 = (SAVED_SIDE * SAVED_SIDE * 4) as u64;
    const SECOND_PAGE_LAYER: u32 = SAVED_LAYERS / 2;
    const STORED: [u8; 16] = [0x11; 16];
    let mut script = Script::default();
    let objects = script.device();
    let pool = SavedPool::Virtual;
    let (texture, storage, long) = saved_texture(&mut script, &objects, pool, FirstClear::Saved);
    let clear = |script: &mut Script, layer| {
        let rows = [0, 0, layer, SAVED_SIDE, 8, 1];
        super::clear_region_to(script, &objects, texture, rows, super::COLOR);
    };
    clear(&mut script, 0);
    submit_with_fills(&mut script, &objects, long, |script| {
        clear(script, SECOND_PAGE_LAYER)
    });
    let layer_start = storage + u64::from(SECOND_PAGE_LAYER) * LAYER_BYTES;
    // The last texels of the layer's last two rows.
    let stored = layer_start + LAYER_BYTES - 16;
    let payload = script.object();
    script.data(payload, &STORED).copy_words(payload, stored, 2);
    script.fence_and_wait(&objects);

    let [cleared, kept, texels] = [(); 3].map(|()| script.object());
    script
        .copy_words(layer_start, cleared, 2)
        .copy_words(stored, kept, 2);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
    let last_texels = [SAVED_SIDE - 4, SAVED_SIDE - 1, SECOND_PAGE_LAYER, 4, 1, 1];
    super::texels::read_back(
        &mut script,
        &objects,
        (texture, last_texels),
        output,
        texels,
    );
    let finished = pool.run(&script);
    assert_eq!(finished.bytes(cleared, 16), super::COLOR_TEXELS);
    assert_eq!(finished.bytes(kept, 16), STORED);
    assert_eq!(finished.bytes(texels, 16), STORED);
}

/// The CPU stores one word into a texture's storage again and again, from right after it submitted
/// a clear of the texture's first rows. After the clear's fence it writes back the bytes the storage
/// held with that word, and the GPU reads them.
#[test]
#[ignore = "requires headless Vulkan"]
fn bytes_from_before_a_clear_replace_it() {
    const LAYER_BYTES: u64 = (SAVED_SIDE * SAVED_SIDE * 4) as u64;
    for pool in [SavedPool::Uncached, SavedPool::Cached, SavedPool::Virtual] {
        let mut script = Script::default();
        let objects = script.device();
        let (texture, storage, long) =
            saved_texture(&mut script, &objects, pool, FirstClear::Saved);
        let before = script.storage(LAYER_BYTES);
        script.copy_words(storage, before, LAYER_BYTES / 8);
        let payload = script.object();
        script.data(payload, &[0x11; 8]);
        let last_word = LAYER_BYTES - 8;
        script.copy_words(payload, before + last_word, 1);

        submit_long_copies(&mut script, &objects, long);
        super::clear_texels(&mut script, &objects, texture, [SAVED_SIDE, 8]);
        script.submit(&objects);
        let delay = [(); 2].map(|()| script.storage(DELAY_WORDS * 8));
        for _ in 0..STORES {
            script
                .copy_words(payload, storage + last_word, 1)
                .copy_words(delay[0], delay[1], DELAY_WORDS);
        }
        script.fence_and_wait(&objects);
        script.copy_words(before, storage, LAYER_BYTES / 8);
        let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
        let read = script.storage(0x20);
        let layer = [0, 0, 0, SAVED_SIDE, SAVED_SIDE, 1];
        super::texels::read_back(&mut script, &objects, (texture, layer), output, read);

        let texels = pool.run(&script).bytes(read, 16).to_vec();
        assert_eq!(texels, [0, 255, 0, 255].repeat(4), "{pool:?}");
    }
}

/// A CPU read of physical storage observes the completed transfer before a remap. A
/// following CPU store replaces two texels and leaves the rest of the GPU-written row intact.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn cpu_access_preserves_gpu_written_physical_page() {
    let mut script = Script::api_231();
    let objects = script.device();
    let pools = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    map_as(
        &mut script,
        &pools,
        &[Request {
            physical: pools.physical,
            physical_offset: 0,
            virtual_offset: 0,
        }],
        0x100,
    );
    let image = super::texels::texture_at(
        &mut script,
        &objects,
        pools.virtual_pool,
        (1, 0x25, [SIDE, SIDE, 1]),
        (0, 0),
    );
    let source = pools.output + 0x100;
    let before = script.object();
    let after = script.object();
    script.data(source, &[0xac; TEXTURE_BYTES]).call(
        "nvnCommandBufferCopyBufferToTexture",
        &[
            Address(objects.command_buffer),
            Address(source),
            Address(image),
            Value(0),
            Address(pools.region),
            Value(0),
        ],
    );
    script.submit_and_wait(&objects);
    // Saving the entry's return value makes an eight-byte guest CPU store.
    script
        .copy_object(pools.physical_storage, before)
        .call_with(
            "nvnTextureGetWidth",
            &[Address(image)],
            &[],
            Some(pools.physical_storage),
        );
    super::texels::read_back(
        &mut script,
        &objects,
        (image, [0, 0, 0, 4, 1, 1]),
        pools.output,
        after,
    );
    let result = run(&script);
    assert_eq!(result.bytes(before, 16), [0xac; 16]);
    assert_eq!(
        result.bytes(after, 16),
        [SIDE.to_le_bytes(), [0xac; 8]].concat()
    );
}

/// A GPU read through another virtual name and a CPU read of the physical page
/// both see its latest writer.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn aliases_read_the_newest_writer_of_a_physical_page() {
    let mut script = Script::api_231();
    let objects = script.device();
    let a = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    let b = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    let mut texture = |pool: &Pools, offset| {
        map_as(
            &mut script,
            pool,
            &[Request {
                physical: a.physical,
                physical_offset: 0,
                virtual_offset: offset,
            }],
            0x100,
        );
        super::texels::texture_at_offset(
            &mut script,
            &objects,
            (pool.virtual_pool, offset),
            (1, 0x25, [SIDE, SIDE, 1]),
            (0, 0),
        )
    };
    let first = texture(&a, 0);
    let second = texture(&b, 0);
    let third = texture(&b, PAGE);
    // Materialize all three native images before the first partial write.
    for image in [first, second, third] {
        script.call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                Address(objects.command_buffer),
                Address(image),
                Value(0),
                Address(a.region),
                Address(a.output),
                Value(0),
            ],
        );
    }
    script.submit_and_wait(&objects);
    let source = a.output + 0x100;
    script.data(source, &[[0x44; 4], [0x77; 4], [0x55; 4]].concat());
    for (index, (texture, x)) in [(first, 0), (second, 1), (first, 2)]
        .into_iter()
        .enumerate()
    {
        let region = script.object();
        script
            .data(region, &[x, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat())
            .call(
                "nvnCommandBufferCopyBufferToTexture",
                &[
                    Address(objects.command_buffer),
                    Address(source + index as u64 * 4),
                    Address(texture),
                    Value(0),
                    Address(region),
                    Value(0),
                ],
            );
    }
    script.submit_and_wait(&objects);
    let cpu = script.object();
    script.copy_object(a.physical_storage, cpu);
    let after = script.object();
    super::texels::read_back(
        &mut script,
        &objects,
        (second, [0, 0, 0, 4, 1, 1]),
        b.output + 0x40,
        after,
    );
    let deferred = script.object();
    super::texels::read_back(
        &mut script,
        &objects,
        (third, [0, 0, 0, 4, 1, 1]),
        b.output + 0x80,
        deferred,
    );
    let cpu_after_release = script.object();
    script.call_with(
        "nvnTextureGetWidth",
        &[Address(first)],
        &[],
        Some(a.physical_storage),
    );
    script.call("nvnMemoryPoolFinalize", &[Address(a.virtual_pool)]);
    script.copy_object(a.physical_storage, cpu_after_release);
    let result = run(&script);
    let expected = [[0x44; 4], [0x11; 4], [0x55; 4], [0x11; 4]].concat();
    assert_eq!(result.bytes(cpu, 16), expected);
    assert_eq!(result.bytes(after, 16), expected);
    assert_eq!(result.bytes(deferred, 16), expected);
    assert_eq!(result.bytes(cpu_after_release, 8), SIDE.to_le_bytes());
}

/// Depth and color cannot use the same Vulkan image-copy aspect.
#[test]
#[ignore = "requires headless Vulkan"]
fn depth_bits_reach_a_color_alias_of_equal_layout() {
    let mut script = Script::api_231();
    let objects = script.device();
    let depth = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    let color = reserve_virtual_pool(&mut script, &objects, POOL_SIZE);
    let [writer, reader] = [(depth.virtual_pool, 0x32), (color, 0x08)].map(|(pool, format)| {
        map_pool(
            &mut script,
            pool,
            &[Request {
                physical: depth.physical,
                physical_offset: 0,
                virtual_offset: 0,
            }],
            0x100,
        );
        super::texels::texture_at(
            &mut script,
            &objects,
            pool,
            (1, format, [SIDE, SIDE, 1]),
            (0, 0),
        )
    });
    let before = script.object();
    let after = script.object();
    let roi = [0, 0, 0, 4, 1, 1];
    super::texels::read_back(&mut script, &objects, (reader, roi), depth.output, before);
    let bytes = [0x3c, 0xa5, 0xd0, 0x4e, 0x78, 0x95, 0x2d, 0x66];
    let buffer = depth.output + 0x100;
    let region = script.object();
    script
        .data(buffer, &bytes)
        .data(region, &roi.map(u32::to_le_bytes).concat())
        .call(
            "nvnCommandBufferCopyBufferToTexture",
            &[
                Address(objects.command_buffer),
                Address(buffer),
                Address(writer),
                Value(0),
                Address(region),
                Value(0),
            ],
        );
    super::texels::read_back(
        &mut script,
        &objects,
        (reader, roi),
        depth.output + 0x40,
        after,
    );
    let result = run(&script);
    assert_eq!(result.bytes(before, 8), [0x11; 8]);
    assert_eq!(result.bytes(after, 8), bytes);
}

/// A partial clear keeps its attachment's neighboring texels across writes through another name.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn partial_alias_clear_keeps_its_own_neighbors() {
    let mut script = Script::api_231();
    let objects = script.device();
    let a = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    let b = reserve_virtual_pool(&mut script, &objects, POOL_SIZE);
    let c = reserve_virtual_pool(&mut script, &objects, POOL_SIZE);
    let images = [
        (a.virtual_pool, [128, 128, 1]),
        (b, [64, 256, 1]),
        (c, [256, 64, 1]),
    ]
    .map(|(pool, size)| {
        map_pool(
            &mut script,
            pool,
            &[Request {
                physical: a.physical,
                physical_offset: 0,
                virtual_offset: 0,
            }],
            0x100,
        );
        super::texels::texture_at(&mut script, &objects, pool, (1, 0x25, size), (0, 0))
    });
    let warm = script.object();
    super::texels::read_back(
        &mut script,
        &objects,
        (images[1], [0, 0, 0, 4, 1, 1]),
        a.output,
        warm,
    );

    let command = Address(objects.command_buffer);
    let full = script.object();
    let partial = script.object();
    for (image, [width, height], color, observe) in [
        (images[2], [256, 64], [0.0f32, 0.0, 1.0, 1.0], None),
        (images[0], [128, 128], [1.0f32, 0.0, 0.0, 1.0], None),
        (images[1], [64, 256], [0.0f32, 1.0, 0.0, 1.0], Some(full)),
        (images[0], [1, 1], [0.0f32, 0.0, 1.0, 1.0], Some(partial)),
    ] {
        let target = script.object();
        let value = script.object();
        script
            .pointer(target, image)
            .data(value, &color.map(f32::to_le_bytes).concat())
            .call(
                "nvnCommandBufferSetRenderTargets",
                &[
                    command,
                    Value(1),
                    Address(target),
                    Value(0),
                    Value(0),
                    Value(0),
                ],
            )
            .call(
                "nvnCommandBufferSetScissor",
                &[command, Value(0), Value(0), Value(width), Value(height)],
            )
            .call(
                "nvnCommandBufferClearColor",
                &[command, Value(0), Address(value), Value(0xf)],
            );
        script.submit_and_wait(&objects);
        if let Some(observed) = observe {
            script.copy_object(a.physical_storage, observed);
        }
    }
    let result = run(&script);
    let [red, green, blue] = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
    assert_eq!(result.bytes(full, 8), [green, green].concat());
    assert_eq!(result.bytes(partial, 8), [blue, red].concat());
}

/// Remapping one name of a whole sparse tile must preserve the other name's texels.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn remapping_a_shared_sparse_tile_preserves_its_other_binding() {
    const RESERVATION: u64 = 4 << 20;
    let mut script = Script::api_231();
    let objects = script.device();
    let a = reserved(&mut script, &objects, RESERVATION, CPU_UNCACHED);
    let b = reserved(&mut script, &objects, RESERVATION, CPU_UNCACHED);
    let mut atlas = |p: &Pools, width, offsets: &[u64]| {
        map_as(
            &mut script,
            p,
            &offsets
                .iter()
                .map(|&virtual_offset| Request {
                    physical: a.physical,
                    physical_offset: 0,
                    virtual_offset,
                })
                .collect::<Vec<_>>(),
            0x100,
        );
        super::texels::texture_at(
            &mut script,
            &objects,
            p.virtual_pool,
            (4, 0x25, [width, 1024, 2]),
            (0x28, 0),
        )
    };
    let first = atlas(&a, 256, &[0, PAGE]);
    let second = atlas(&b, 128, &[PAGE]);
    let read = |script: &mut Script, image, [x, y]: [u32; 2], output| {
        let region = script.object();
        script
            .data(region, &[x, y, 0, 4, 1, 1].map(u32::to_le_bytes).concat())
            .call(
                "nvnCommandBufferCopyTextureToBuffer",
                &[
                    Address(objects.command_buffer),
                    Address(image),
                    Value(0),
                    Address(region),
                    Address(output),
                    Value(0),
                ],
            );
    };
    read(&mut script, first, [0, 0], a.output);
    script.submit_and_wait(&objects);
    let source = a.output + 0x100;
    let region = script.object();
    script
        .data(source, &[[0x55; 4], [0x77; 4]].concat())
        .data(region, &[127, 0, 0, 2, 1, 1].map(u32::to_le_bytes).concat())
        .call(
            "nvnCommandBufferCopyBufferToTexture",
            &[
                Address(objects.command_buffer),
                Address(source),
                Address(first),
                Value(0),
                Address(region),
                Value(0),
            ],
        );
    read(&mut script, first, [127, 0], b.output);
    read(&mut script, second, [0, 128], b.output + 0x40);
    script.submit_and_wait(&objects);
    map_as(
        &mut script,
        &b,
        &[Request {
            physical: a.physical,
            physical_offset: PAGE,
            virtual_offset: PAGE,
        }],
        0x100,
    );
    read(&mut script, first, [128, 0], a.output + 0x80);
    read(&mut script, second, [0, 128], b.output + 0x80);
    script.submit_and_wait(&objects);
    let observed = script.object();
    for (i, at) in [b.output, b.output + 0x40, a.output + 0x80, b.output + 0x80]
        .into_iter()
        .enumerate()
    {
        script.observe(at, observed + 8 * i as u64);
    }
    let result = run(&script);
    let changed = [[0x77; 4], [0x11; 4]].concat();
    assert_eq!(
        result.bytes(observed, 32),
        [
            &[[0x55; 4], [0x77; 4]].concat()[..],
            &changed,
            &changed,
            &SECOND[..8]
        ]
        .concat()
    );
}

/// One batch that swaps the physical pages under two of an image's pages: the first change
/// briefly maps both onto one physical page, and the second moves the other one off it again.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn swapping_two_pages_of_one_image_in_one_batch() {
    const RESERVATION: u64 = 4 << 20;
    let mut script = Script::api_231();
    let objects = script.device();
    let pools = reserved(&mut script, &objects, RESERVATION, CPU_UNCACHED);
    let map_pages = |script: &mut Script, [low, high]: [u64; 2]| {
        let request = |physical_offset, virtual_offset| Request {
            physical: pools.physical,
            physical_offset,
            virtual_offset,
        };
        map_as(
            script,
            &pools,
            &[request(low, 0), request(high, PAGE)],
            0x100,
        );
    };
    map_pages(&mut script, [PAGE, 0]);
    // Texels from x 0 lie in the image's first page, from x 128 in its second.
    let image = super::texels::texture_at(
        &mut script,
        &objects,
        pools.virtual_pool,
        (4, 0x25, [256, 1024, 2]),
        (0x28, 0),
    );
    let read = |script: &mut Script, x: u32, output| {
        let region = script.object();
        script
            .data(region, &[x, 0, 0, 4, 1, 1].map(u32::to_le_bytes).concat())
            .call(
                "nvnCommandBufferCopyTextureToBuffer",
                &[
                    Address(objects.command_buffer),
                    Address(image),
                    Value(0),
                    Address(region),
                    Address(output),
                    Value(0),
                ],
            );
    };
    read(&mut script, 0, pools.output);
    read(&mut script, 128, pools.output + 0x10);
    script.submit_and_wait(&objects);
    map_pages(&mut script, [0, PAGE]);
    read(&mut script, 0, pools.output + 0x20);
    read(&mut script, 128, pools.output + 0x30);
    script.submit_and_wait(&objects);
    let observed = script.object();
    for i in 0..8 {
        script.observe(pools.output + 8 * i, observed + 8 * i);
    }
    let result = run(&script);
    let [first, second] = [&FIRST[..16], &SECOND[..16]];
    assert_eq!(
        result.bytes(observed, 64),
        [second, first, first, second].concat()
    );
}

/// A lower page of an image mapped onto the physical page an upper page of it already maps and
/// the GPU wrote reads those writes through the tile the two pages then share.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn a_page_mapped_onto_its_image_s_written_page_reads_the_write() {
    const RESERVATION: u64 = 4 << 20;
    const WRITTEN: [u8; 16] = [0x55; 16];
    let mut script = Script::api_231();
    let objects = script.device();
    let pools = reserved(&mut script, &objects, RESERVATION, CPU_UNCACHED);
    let map_onto_first = |script: &mut Script, virtual_offset| {
        let request = Request {
            physical: pools.physical,
            physical_offset: 0,
            virtual_offset,
        };
        map_as(script, &pools, &[request], 0x100);
    };
    map_onto_first(&mut script, PAGE);
    // Texels from x 0 lie in the image's first page, from x 128 in its second.
    let image = super::texels::texture_at(
        &mut script,
        &objects,
        pools.virtual_pool,
        (4, 0x25, [256, 1024, 2]),
        (0x28, 0),
    );
    let region = |script: &mut Script, x: u32| {
        let region = script.object();
        script.data(region, &[x, 0, 0, 4, 1, 1].map(u32::to_le_bytes).concat());
        region
    };
    let source = pools.output + 0x100;
    let written = region(&mut script, 128);
    script.data(source, &WRITTEN).call(
        "nvnCommandBufferCopyBufferToTexture",
        &[
            Address(objects.command_buffer),
            Address(source),
            Address(image),
            Value(0),
            Address(written),
            Value(0),
        ],
    );
    script.submit_and_wait(&objects);
    map_onto_first(&mut script, 0);
    for (x, output) in [(0, pools.output), (128, pools.output + 0x10)] {
        let read = region(&mut script, x);
        script.call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                Address(objects.command_buffer),
                Address(image),
                Value(0),
                Address(read),
                Address(output),
                Value(0),
            ],
        );
    }
    script.submit_and_wait(&objects);
    let observed = script.object();
    for i in 0..4 {
        script.observe(pools.output + 8 * i, observed + 8 * i);
    }
    let result = run(&script);
    assert_eq!(result.bytes(observed, 32), [WRITTEN, WRITTEN].concat());
}

#[test]
#[ignore = "requires headless Vulkan"]
fn registered_alias_keeps_a_gpu_write_when_the_writer_pool_ends() {
    let mut script = Script::api_231();
    let objects = script.device();
    let mut writer = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    let mut reader = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    let physical = writer.physical;
    for pool in [&mut writer, &mut reader] {
        pool.texture = super::texels::texture_at_offset(
            &mut script,
            &objects,
            (pool.virtual_pool, PAGE),
            (1, 0x25, [SIDE, SIDE, 1]),
            (0, 0),
        );
        map_as(
            &mut script,
            pool,
            &[Request {
                physical,
                physical_offset: 0,
                virtual_offset: PAGE,
            }],
            0x100,
        );
        read_back(&mut script, &objects, pool, pool.output);
    }
    script.submit_and_wait(&objects);
    let (descriptors, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
    let registry = script.object();
    script
        .call(
            "nvnTexturePoolInitialize",
            &[
                Address(registry),
                Address(descriptors),
                Value(0),
                Value(257),
            ],
        )
        .call(
            "nvnTexturePoolRegisterTexture",
            &[
                Address(registry),
                Value(256),
                Address(reader.texture),
                Value(0),
            ],
        );
    let region = script.object();
    let source = writer.output + 0x100;
    script
        .data(source, &[0x77; 4])
        .data(region, &[0, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat())
        .call(
            "nvnCommandBufferCopyBufferToTexture",
            &[
                Address(objects.command_buffer),
                Address(source),
                Address(writer.texture),
                Value(0),
                Address(region),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    read_back(&mut script, &objects, &reader, reader.output + 0x40);
    script.submit_and_wait(&objects);
    script.call("nvnMemoryPoolFinalize", &[Address(writer.virtual_pool)]);
    let observed = script.object();
    script.copy_object(writer.physical_storage, observed);
    script.observe(reader.output + 0x40, observed + 16);
    let result = run(&script);
    let expected = [[0x77; 4], [0x11; 4]].concat();
    assert_eq!(result.bytes(observed, 8), expected);
    assert_eq!(result.bytes(observed + 16, 8), expected);
}

#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn a_bound_texture_samples_a_later_alias_write() {
    use super::state::{ampere, bind_ampere_program, bind_sampled_texture};
    let mut script = Script::api_231();
    let objects = script.device();
    let mut writer = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    let mut reader = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    let physical = writer.physical;
    // The reader's first texel aliases row 128 of the writer, in its second page.
    for (pool, offset) in [(&mut writer, PAGE), (&mut reader, 0)] {
        pool.texture = super::texels::texture_at_offset(
            &mut script,
            &objects,
            (pool.virtual_pool, 0),
            (1, 0x25, [128, 256, 1]),
            (0, 0),
        );
        map_as(
            &mut script,
            pool,
            &[Request {
                physical,
                physical_offset: 0,
                virtual_offset: offset,
            }],
            0x100,
        );
    }
    let (descriptors, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, PAGE);
    bind_sampled_texture(&mut script, &objects, descriptors, reader.texture);
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferBindTexture",
        &[buffer, Value(5), Value(0), Value((256 << 20) | 256)],
    );
    let words = [
        [0x0000_0400_0000_7a02, ampere::SCHEDULE | 0xf00], // MOV R0, c[0][0x10]
        [0x0000_0500_0001_7a02, ampere::SCHEDULE | 0xf00], // MOV R1, c[0][0x14]
        [0x2000_08ff_ff02_7b66, ampere::SCHEDULE | 0x008e_01ff], // TLD.LZ R2, (0,0), c[0][0x20]
        [0x0000_0002_0000_7986, 0x000f_c800_0c10_093f],    // STG.E [R0.64], R2
        ampere::EXIT,
    ];
    let mut control = [0; 0xd8];
    for at in [0x58, 0x5c, 0x60, 0xa8, 0xb2, 0xb3] {
        control[at] = 1;
    }
    control[0xba] = 40;
    bind_ampere_program(
        &mut script,
        &objects,
        &[(5, words.into_iter().flatten().collect(), control)],
    );
    let dispatch = |script: &mut Script, output| {
        script
            .call(
                "nvnCommandBufferBindStorageBuffer",
                &[buffer, Value(5), Value(0), Address(output), Value(256)],
            )
            .call(
                "nvnCommandBufferDispatchCompute",
                &[buffer, Value(1), Value(1), Value(1)],
            );
    };
    dispatch(&mut script, reader.output);
    script
        .data(
            writer.region,
            &[0, 128, 0, 1, 1, 1].map(u32::to_le_bytes).concat(),
        )
        .data(writer.output, &[0x77; 4])
        .call(
            "nvnCommandBufferCopyBufferToTexture",
            &[
                buffer,
                Address(writer.output),
                Address(writer.texture),
                Value(0),
                Address(writer.region),
                Value(0),
            ],
        )
        .call("nvnCommandBufferBarrier", &[buffer, Value(0x10)]);
    dispatch(&mut script, reader.output + 256);
    script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(reader.output, observed);
    script.observe(reader.output + 256, observed + 8);
    let result = run(&script);
    for (offset, expected) in [(0, 0x11), (8, 0x77)] {
        let red = f32::from_le_bytes(result.bytes(observed + offset, 4).try_into().unwrap());
        assert_eq!((red * 255.0).round() as u32, expected);
    }
}

/// CPU texel stores reach the GPU and a GPU clear reaches the CPU through a compressible
/// virtual mapping onto CPU-visible physical storage.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_visible_compressible_mapping_shares_texels() {
    const COMPRESSIBLE_RGBA8_CLASS: u32 = 0x1db;
    const RGBA8: u64 = 0x25;
    const COMPRESSIBLE: u64 = 1 << 3;
    const REGION: [u32; 6] = [0, 0, 0, 1, 1, 1];
    const WRITTEN: [u8; 4] = [31, 131, 231, 255];
    let mut script = Script::release_7_3_2();
    let objects = script.device();
    let (physical, storage) = script.pool(
        objects.device,
        PHYSICAL | CPU_UNCACHED | GPU_NO_ACCESS,
        POOL_SIZE,
    );
    let virtual_pool = reserve_virtual_pool(&mut script, &objects, POOL_SIZE);
    let accepted = map_pool(
        &mut script,
        virtual_pool,
        &[Request {
            physical,
            virtual_offset: 0,
            physical_offset: PAGE,
        }],
        COMPRESSIBLE_RGBA8_CLASS,
    );
    let texture = super::texels::texture_at(
        &mut script,
        &objects,
        virtual_pool,
        (super::texels::TARGET_2D, RGBA8, [1, 1, 1]),
        (COMPRESSIBLE, 0),
    );
    let region = script.object();
    let texels = script.object();
    let observed = script.object();
    let cleared = script.object();
    let physical_bytes = script.object();
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script
        .data(region, &REGION.map(u32::to_le_bytes).concat())
        .data(texels, &WRITTEN)
        .call(
            "nvnTextureWriteTexels",
            &[Address(texture), Value(0), Address(region), Address(texels)],
        );
    super::texels::read_back(&mut script, &objects, (texture, REGION), output, observed);
    super::clear_texels(&mut script, &objects, texture, [1, 1]);
    script.submit_and_wait(&objects);
    script.observe(storage + PAGE, physical_bytes).call(
        "nvnTextureReadTexels",
        &[
            Address(texture),
            Value(0),
            Address(region),
            Address(cleared),
        ],
    );

    let finished = run(&script);
    assert_eq!(finished.u64(accepted), 1);
    assert_eq!(finished.bytes(observed, 4), WRITTEN);
    assert_eq!(finished.bytes(cleared, 4), &super::COLOR_TEXELS[..4]);
    assert_eq!(finished.bytes(physical_bytes, 4), &super::COLOR_TEXELS[..4]);
}

/// A map called while the queue is parked runs after a later finalize of its physical pool: the
/// page is a hole for the image and for the alias index, so the parked read of the image copies
/// nothing into it from the page's other image.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_parked_map_over_a_finalized_pool_takes_no_alias_copy() {
    use super::sync::{fence, submit, wait};
    let mut script = Script::api_231();
    let objects = script.device();
    let mut written = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    let mut parked = reserved(&mut script, &objects, POOL_SIZE, CPU_UNCACHED);
    let physical = written.physical;
    for (pools, physical_offset) in [(&mut written, 0), (&mut parked, PAGE)] {
        pools.texture = super::texels::texture_at_offset(
            &mut script,
            &objects,
            (pools.virtual_pool, 0),
            (1, 0x25, [SIDE, SIDE, 1]),
            (0, 0),
        );
        let request = Request {
            physical,
            physical_offset,
            virtual_offset: 0,
        };
        map_as(&mut script, pools, &[request], 0x100);
    }
    let source = written.output + 0x100;
    let region = script.object();
    script
        .data(source, &[0x77; 4])
        .data(region, &[0, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat())
        .call(
            "nvnCommandBufferCopyBufferToTexture",
            &[
                Address(objects.command_buffer),
                Address(source),
                Address(written.texture),
                Value(0),
                Address(region),
                Value(0),
            ],
        );
    read_back(&mut script, &objects, &parked, parked.output);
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
    let request = Request {
        physical,
        physical_offset: 0,
        virtual_offset: 0,
    };
    map_as(&mut script, &parked, &[request], 0x100);
    read_back(&mut script, &objects, &parked, parked.output + 0x40);
    fence(&mut script, &objects, objects.sync);
    submit(&mut script, &objects);
    script.call("nvnMemoryPoolFinalize", &[Address(physical)]);
    let finalized = wait(&mut script, objects.sync, 0);
    script.syncpoint(decoder_rm + 0x24, finalized);
    let completed = wait(&mut script, objects.sync, u64::MAX);
    super::assert_signaled(run(&script).u64(completed));
}
