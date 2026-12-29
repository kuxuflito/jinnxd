//! CPU access to texture storage through the real entries: `nvnTextureWriteTexels` and
//! `nvnTextureReadTexels` regions and plain stores into a loaded texture's pool.
use super::fixture::{
    Address, CPU_CACHED, CPU_NO_ACCESS, CPU_UNCACHED, GPU_CACHED, Objects, Script, Value, run,
    texture,
};

/// `NVNtextureTarget` values and the `NVNformat` values the cases write.
pub(super) const TARGET_2D: u64 = 1;
pub(super) const TARGET_3D: u64 = 2;
pub(super) const TARGET_2D_ARRAY: u64 = 4;
const TARGET_CUBEMAP: u64 = 8;
pub(super) const FORMAT_RGBA8: u64 = 0x25;
pub(super) const FORMAT_DEPTH32F: u64 = 0x34;
pub(super) const FORMAT_BC1: u64 = 0x42;
/// Bytes of each texture's pool and of the readback pool.
const POOL_BYTES: u64 = 0x10000;
/// The largest readback of a case: two RGBA8 slices of two by two texels.
const READBACK_BYTES: u64 = 32;

/// A texture and the region `nvnTextureWriteTexels` writes into it.
struct Case {
    target: u64,
    format: u64,
    /// Width, height and depth or layers.
    size: [u64; 3],
    /// The region's x, y and z offsets and its width, height and depth.
    region: [u32; 6],
    texels: Vec<u8>,
}

fn pattern(bytes: usize) -> Vec<u8> {
    (0..bytes)
        .map(|index| (index as u8).wrapping_mul(7).wrapping_add(0x11))
        .collect()
}

/// Initializes a block-linear texture of `case` over its own CPU-visible pool.
fn initialize(script: &mut Script, objects: &Objects, case: &Case) -> u64 {
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
    texture_at(
        script,
        objects,
        pool,
        (case.target, case.format, case.size),
        (0, 0),
    )
}

/// Initializes a block-linear texture of `target`, `format` and `size` (width, height and depth
/// or layers) with texture flags `flags` at the start of `pool`.
pub(super) fn texture_at(
    script: &mut Script,
    objects: &Objects,
    pool: u64,
    layout: (u64, u64, [u64; 3]),
    storage: (u64, u64),
) -> u64 {
    texture_at_offset(script, objects, (pool, 0), layout, storage)
}
pub(super) fn texture_at_offset(
    script: &mut Script,
    objects: &Objects,
    (pool, offset): (u64, u64),
    (target, format, size): (u64, u64, [u64; 3]),
    (flags, stride): (u64, u64),
) -> u64 {
    let builder = Address(script.object());
    let texture = script.object();
    let [width, height, depth] = size;
    script
        .call("nvnTextureBuilderSetDefaults", &[builder])
        .call(
            "nvnTextureBuilderSetDevice",
            &[builder, Address(objects.device)],
        )
        .call("nvnTextureBuilderSetFlags", &[builder, Value(flags)])
        .call("nvnTextureBuilderSetStride", &[builder, Value(stride)])
        .call("nvnTextureBuilderSetTarget", &[builder, Value(target)])
        .call(
            "nvnTextureBuilderSetSize3D",
            &[builder, Value(width), Value(height), Value(depth)],
        )
        .call("nvnTextureBuilderSetFormat", &[builder, Value(format)])
        .call(
            "nvnTextureBuilderSetStorage",
            &[builder, Address(pool), Value(offset)],
        )
        .call("nvnTextureInitialize", &[Address(texture), builder]);
    texture
}

/// Copies `region` of level 0 of `texture`, every layer of it, into `output` and has the
/// program observe it at `observed`.
pub(super) fn read_back(
    script: &mut Script,
    objects: &Objects,
    (texture, region): (u64, [u32; 6]),
    output: u64,
    observed: u64,
) {
    let selected = script.object();
    script.data(selected, &region.map(u32::to_le_bytes).concat());
    let region = selected;
    script.call(
        "nvnCommandBufferCopyTextureToBuffer",
        &[
            Address(objects.command_buffer),
            Address(texture),
            Value(0),
            Address(region),
            Address(output),
            Value(0),
        ],
    );
    script.submit_and_wait(objects);
    for offset in (0..READBACK_BYTES).step_by(8) {
        script.observe(output + offset, observed + offset);
    }
}

/// Writes `case`'s region into a texture whose image loaded before the write, and into one
/// whose image loads after it from the storage the write stored, and returns the first
/// texture's level before the write, the two textures' levels after it and the region
/// `nvnTextureReadTexels` reads back from the second.
fn write_case(case: &Case) -> [Vec<u8>; 4] {
    let mut script = Script::default();
    let objects = script.device();
    let loaded = initialize(&mut script, &objects, case);
    let fresh = initialize(&mut script, &objects, case);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let observed = script.storage(3 * READBACK_BYTES);
    read_back(
        &mut script,
        &objects,
        (loaded, case.region),
        output,
        observed,
    );
    let region = script.object();
    let texels = script.storage(case.texels.len() as u64);
    script
        .data(region, &case.region.map(u32::to_le_bytes).concat())
        .data(texels, &case.texels);
    for texture in [loaded, fresh] {
        script.call(
            "nvnTextureWriteTexels",
            &[Address(texture), Value(0), Address(region), Address(texels)],
        );
    }
    let read = script.storage(READBACK_BYTES);
    script.call(
        "nvnTextureReadTexels",
        &[Address(fresh), Value(0), Address(region), Address(read)],
    );
    let read_observed = script.storage(READBACK_BYTES);
    for offset in (0..READBACK_BYTES).step_by(8) {
        script.observe(read + offset, read_observed + offset);
    }
    for (index, texture) in [loaded, fresh].into_iter().enumerate() {
        let at = READBACK_BYTES * (index as u64 + 1);
        read_back(
            &mut script,
            &objects,
            (texture, case.region),
            output + at,
            observed + at,
        );
    }
    let finished = run(&script);
    let [before, written, loaded] = [0, 1, 2].map(|index| {
        let at = observed + READBACK_BYTES * index;
        finished.bytes(at, READBACK_BYTES as usize).to_vec()
    });
    let read = finished.bytes(read_observed, case.texels.len()).to_vec();
    [before, written, loaded, read]
}

/// A texel write into a loaded image matches a load of the storage it wrote, for an array
/// layer, a cube face after the first, 3D slices, BC and depth regions, and changes the image;
/// a texel read of the region returns the texels written. Converted formats have no copies to
/// read them back; `state` samples an ASTC write.
#[test]
#[ignore = "requires headless Vulkan"]
fn texel_writes_into_loaded_images_match_their_storage() {
    let cases = [
        Case {
            target: TARGET_2D_ARRAY,
            format: FORMAT_RGBA8,
            size: [2, 2, 2],
            region: [0, 0, 1, 2, 2, 1],
            texels: pattern(16),
        },
        Case {
            target: TARGET_CUBEMAP,
            format: FORMAT_RGBA8,
            size: [1, 1, 1],
            region: [0, 0, 3, 1, 1, 1],
            texels: pattern(4),
        },
        Case {
            target: TARGET_3D,
            format: FORMAT_RGBA8,
            size: [2, 2, 4],
            region: [0, 0, 1, 2, 2, 2],
            texels: pattern(32),
        },
        Case {
            target: TARGET_2D,
            format: FORMAT_BC1,
            size: [8, 4, 1],
            region: [4, 0, 0, 4, 4, 1],
            texels: pattern(8),
        },
        Case {
            target: TARGET_2D,
            format: FORMAT_DEPTH32F,
            size: [2, 2, 1],
            region: [1, 0, 0, 1, 2, 1],
            texels: [0.25f32, 0.75]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        },
    ];
    for case in &cases {
        let [before, written, loaded, read] = write_case(case);
        assert_eq!(
            read, case.texels,
            "target {} format {:#x}",
            case.target, case.format
        );
        assert_eq!(
            written, loaded,
            "target {} format {:#x}",
            case.target, case.format
        );
        assert_ne!(
            written, before,
            "target {} format {:#x}",
            case.target, case.format
        );
    }
}

/// A GPU buffer write into the storage of a loaded image reaches the image's next read, and
/// texels the GPU writes into the image after it stay: for an image that loads on the GPU, and
/// a 3D one, which loads on the CPU.
#[test]
#[ignore = "requires headless Vulkan"]
fn buffer_writes_into_loaded_storage_precede_later_image_writes() {
    const FILL: u32 = 0x4433_2211;
    const TEXEL: [u8; 4] = *b"last";
    for (target, size) in [(TARGET_2D, [4, 2, 1]), (TARGET_3D, [2, 2, 2])] {
        let mut script = Script::default();
        let objects = script.device();
        let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
        let layout = (target, FORMAT_RGBA8, size);
        let image = texture_at(&mut script, &objects, pool, layout, (0, 0));
        let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
        let observed = script.storage(READBACK_BYTES);
        let [width, height, depth] = size.map(|size| size as u32);
        let whole = [0, 0, 0, width, height, depth];
        read_back(&mut script, &objects, (image, whole), output, observed);
        let [first, source] = [script.object(), output + 0x800];
        script
            .data(first, &[0u32, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat())
            .data(source, &TEXEL)
            .call(
                "nvnCommandBufferClearBuffer",
                &[
                    Address(objects.command_buffer),
                    Address(storage),
                    Value(0x1000),
                    Value(u64::from(FILL)),
                ],
            )
            .call(
                "nvnCommandBufferCopyBufferToTexture",
                &[
                    Address(objects.command_buffer),
                    Address(source),
                    Address(image),
                    Value(0),
                    Address(first),
                    Value(0),
                ],
            );
        read_back(&mut script, &objects, (image, whole), output, observed);
        let finished = run(&script);
        let mut expected = FILL.to_le_bytes().repeat(READBACK_BYTES as usize / 4);
        expected[..4].copy_from_slice(&TEXEL);
        assert_eq!(finished.bytes(observed, READBACK_BYTES as usize), expected);
    }
}

/// Reads an image of size `before`, writes its storage as a buffer on the GPU, and returns the
/// texels then read from an image of size `after` over the same storage, the same image when the
/// sizes are equal. With `finished` the write completes before the commands of the second read
/// are recorded. The game can cache the storage, which a GPU write then reaches lazily.
fn read_after_buffer_write(target: u64, [before, after]: [[u64; 3]; 2], finished: bool) -> Vec<u8> {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, POOL_BYTES);
    let mut image = |size: [u64; 3]| {
        let layout = (target, FORMAT_RGBA8, size);
        let image = texture_at(&mut script, &objects, pool, layout, (0, 0));
        let [width, height, depth] = size.map(|size| size as u32);
        (image, [0, 0, 0, width, height, depth])
    };
    let first = image(before);
    let second = if after == before { first } else { image(after) };
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let observed = script.storage(READBACK_BYTES);
    read_back(&mut script, &objects, first, output, observed);
    script.call(
        "nvnCommandBufferClearBuffer",
        &[
            Address(objects.command_buffer),
            Address(storage),
            Value(0x1000),
            Value(u64::from(BUFFER_FILL)),
        ],
    );
    if finished {
        script.submit_and_wait(&objects);
    }
    read_back(&mut script, &objects, second, output, observed);
    run(&script)
        .bytes(observed, READBACK_BYTES as usize)
        .to_vec()
}
const BUFFER_FILL: u32 = 0x4433_2211;

/// A finished GPU buffer write into the storage of a loaded image reaches the image's next read:
/// for an image that loads on the GPU, and a 3D one, which loads on the CPU.
#[test]
#[ignore = "requires headless Vulkan"]
fn finished_buffer_writes_reach_loaded_images() {
    for (target, size) in [(TARGET_2D, [4, 2, 1]), (TARGET_3D, [2, 2, 2])] {
        assert_eq!(
            read_after_buffer_write(target, [size, size], true),
            BUFFER_FILL
                .to_le_bytes()
                .repeat(READBACK_BYTES as usize / 4),
            "target {target}"
        );
    }
}

/// A GPU buffer write, finished or not, reaches an image first used after it, over storage that
/// an image used before it shares.
#[test]
#[ignore = "requires headless Vulkan"]
fn an_image_first_used_after_a_buffer_write_holds_it() {
    for (target, sizes) in [
        (TARGET_2D, [[2, 2, 1], [4, 2, 1]]),
        (TARGET_3D, [[2, 1, 2], [2, 2, 2]]),
    ] {
        for finished in [false, true] {
            assert_eq!(
                read_after_buffer_write(target, sizes, finished),
                BUFFER_FILL
                    .to_le_bytes()
                    .repeat(READBACK_BYTES as usize / 4),
                "target {target}, finished {finished}"
            );
        }
    }
}

/// A CPU store into the storage of a loaded image reaches the image's next use.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_stores_after_a_load_reach_the_next_use() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let image = texture(&mut script, &objects, pool, 0, 2, 2);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let observed = script.storage(2 * READBACK_BYTES);
    const WHOLE: [u32; 6] = [0, 0, 0, 2, 2, 1];
    read_back(&mut script, &objects, (image, WHOLE), output, observed);
    let stored = script.object();
    script
        .data(stored, &pattern(16))
        .copy_object(stored, storage);
    read_back(
        &mut script,
        &objects,
        (image, WHOLE),
        output + READBACK_BYTES,
        observed + READBACK_BYTES,
    );
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 16), [0; 16]);
    assert_eq!(finished.bytes(observed + READBACK_BYTES, 16), pattern(16));
}

/// A CPU store of the bytes a texture last reloaded, after the GPU wrote the texture and its
/// write-back reached storage, reaches the next use.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_stores_after_a_gpu_write_reach_the_next_use() {
    /// `NVN_TEXTURE_FLAGS_LINEAR`, and the row stride of four RGBA8 texels.
    const TEXTURE_LINEAR: u64 = 0x10;
    const STRIDE: u64 = 16;
    const FIRST_ROW: [u32; 6] = [0, 0, 0, 4, 1, 1];
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
    let image = texture_at(
        &mut script,
        &objects,
        pool,
        (TARGET_2D, FORMAT_RGBA8, [4, 4, 1]),
        (TEXTURE_LINEAR, STRIDE),
    );
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let observed = script.storage(2 * READBACK_BYTES);
    let stored = script.object();
    script.data(stored, &pattern(16));
    read_back(&mut script, &objects, (image, FIRST_ROW), output, observed);
    script.copy_object(stored, storage);
    read_back(&mut script, &objects, (image, FIRST_ROW), output, observed);
    super::clear_texels(&mut script, &objects, image, [4, 1]);
    script.submit_and_wait(&objects);
    script.copy_object(stored, storage);
    read_back(
        &mut script,
        &objects,
        (image, FIRST_ROW),
        output + READBACK_BYTES,
        observed + READBACK_BYTES,
    );
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 16), pattern(16));
    assert_eq!(finished.bytes(observed + READBACK_BYTES, 16), pattern(16));
}

/// Texels written into a texture of another layout over storage the GPU wrote in a first
/// layout reach the new texture's image.
#[test]
#[ignore = "requires headless Vulkan"]
fn texel_writes_after_a_gpu_write_in_another_layout_load() {
    const FORMAT_RGBA32UI: u64 = 0x2f;
    const CLEAR: [u32; 4] = [1, 2, 3, 4];
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
    let first = texture_at(
        &mut script,
        &objects,
        pool,
        (TARGET_2D, FORMAT_RGBA32UI, [2, 2, 1]),
        (0, 0),
    );
    let cleared = script.object();
    let colour = script.object();
    script
        .data(
            cleared,
            &[0u32, 0, 0, 2, 2, 1].map(u32::to_le_bytes).concat(),
        )
        .data(colour, &CLEAR.map(u32::to_le_bytes).concat())
        .call(
            "nvnCommandBufferClearTextureui",
            &[
                Address(objects.command_buffer),
                Address(first),
                Value(0),
                Address(cleared),
                Address(colour),
                Value(0xf),
            ],
        );
    script.submit_and_wait(&objects);
    let second = texture_at(
        &mut script,
        &objects,
        pool,
        (TARGET_2D, FORMAT_RGBA32UI, [4, 1, 1]),
        (0, 0),
    );
    let region = script.object();
    let texels = script.object();
    script
        .data(
            region,
            &[0u32, 0, 0, 4, 1, 1].map(u32::to_le_bytes).concat(),
        )
        .data(texels, &pattern(64))
        .call(
            "nvnTextureWriteTexels",
            &[Address(second), Value(0), Address(region), Address(texels)],
        );
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let observed = script.storage(READBACK_BYTES);
    let first_texels = [0, 0, 0, 2, 1, 1];
    read_back(
        &mut script,
        &objects,
        (second, first_texels),
        output,
        observed,
    );
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 32), &pattern(64)[..32]);
}

/// A texture without a packaged layout reads its storage in the layout the drivers choose in
/// `nvnTextureInitialize`: pitch rows for a linear render target, and otherwise block-linear
/// with a block height by the rows of level 0 (one height per band in which a rounded-up GOB
/// count gives a larger one), two GOBs for video decoder storage, and none where the
/// minimal-layout flag finds the chosen height adds storage.
#[test]
#[ignore = "requires headless Vulkan"]
fn texture_storage_follows_the_drivers_layout() {
    const VIDEO_DECODE: u64 = 1 << 1;
    const LINEAR_RENDER_TARGET: u64 = 1 << 6;
    const MINIMAL_LAYOUT: u64 = 1 << 9;
    /// RGBA8 texels across, two GOBs of 64 bytes.
    const WIDTH: u64 = 32;
    const GOBS_ACROSS: u64 = 2;
    const MARKER: [u8; 4] = [0x5a, 0xa5, 0x3c, 0xc3];
    const STRIDE: u64 = WIDTH * 4;
    // Rows, flags, the row read, and the drivers' block height as a logarithm of GOBs, none for
    // pitch storage.
    let cases: [(u64, u64, u64, Option<u32>); 7] = [
        (10, 0, 8, Some(0)),
        (20, 0, 16, Some(1)),
        (40, 0, 32, Some(2)),
        (80, 0, 64, Some(3)),
        (720, VIDEO_DECODE, 16, Some(1)),
        (80, MINIMAL_LAYOUT, 8, Some(0)),
        (20, LINEAR_RENDER_TARGET, 13, None),
    ];
    // The byte offset of texel (0, `row`). Block-linear: blocks run across, then down; GOBs run
    // down a block, and a GOB holds rows in pairs of 64 bytes, each row's first 16 bytes 16
    // apart.
    let offset = |row: u64, height_log2: Option<u32>| {
        let Some(height_log2) = height_log2 else {
            return row * STRIDE;
        };
        let block_rows = 8 << height_log2;
        let (block, row) = (row / block_rows, row % block_rows);
        block * GOBS_ACROSS * (512 << height_log2) + row / 8 * 512 + row % 8 / 2 * 64 + row % 2 * 16
    };
    let mut script = Script::default();
    let objects = script.device();
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let observed = script.storage(READBACK_BYTES * cases.len() as u64);
    for (index, &(rows, flags, row, height_log2)) in cases.iter().enumerate() {
        let bytes = (rows.next_multiple_of(8 << height_log2.unwrap_or(0)) * STRIDE)
            .next_multiple_of(0x1000);
        let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, bytes);
        script.data(storage + offset(row, height_log2), &MARKER);
        let texture = texture_at(
            &mut script,
            &objects,
            pool,
            (TARGET_2D, FORMAT_RGBA8, [WIDTH, rows, 1]),
            (flags, STRIDE),
        );
        let at = READBACK_BYTES * index as u64;
        let region = [0, row as u32, 0, 1, 1, 1];
        read_back(
            &mut script,
            &objects,
            (texture, region),
            output + at,
            observed + at,
        );
    }
    let finished = run(&script);
    for (index, &(rows, flags, ..)) in cases.iter().enumerate() {
        let at = observed + READBACK_BYTES * index as u64;
        assert_eq!(
            finished.bytes(at, 4),
            MARKER,
            "{rows} rows, flags {flags:#x}"
        );
    }
}

/// A 3D texture without a packaged layout reads its storage in blocks one GOB high and as deep
/// as the drivers' rule in `nvnTextureInitialize` gives for its depth, whatever its rows.
#[test]
#[ignore = "requires headless Vulkan"]
fn volume_storage_follows_the_drivers_block_depth() {
    /// RGBA8 texels across, two GOBs of 64 bytes, and rows, four GOBs down.
    const WIDTH: u64 = 32;
    const ROWS: u64 = 32;
    const GOBS_ACROSS: u64 = 2;
    const GOB_BYTES: u64 = 512;
    const MARKER: [u8; 4] = [0x5a, 0xa5, 0x3c, 0xc3];
    // Depth, the texel read as (row, slice), and the drivers' block depth as a logarithm of GOBs.
    let cases: [(u64, (u64, u64), u32); 3] = [(16, (9, 1), 4), (5, (0, 4), 2), (32, (0, 16), 4)];
    // The byte offset of texel (0, `row`, `slice`): blocks run across, down, then deep; a block's
    // GOBs run deep, and a GOB holds rows in pairs of 64 bytes, each row's first 16 bytes 16
    // apart.
    let offset = |(row, slice): (u64, u64), depth_log2: u32| {
        let block_bytes = GOB_BYTES << depth_log2;
        let slab = ROWS / 8 * GOBS_ACROSS * block_bytes;
        let slices = 1 << depth_log2;
        slice / slices * slab
            + row / 8 * GOBS_ACROSS * block_bytes
            + slice % slices * GOB_BYTES
            + row % 8 / 2 * 64
            + row % 2 * 16
    };
    let mut script = Script::default();
    let objects = script.device();
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let observed = script.storage(READBACK_BYTES * cases.len() as u64);
    for (index, &(depth, texel, depth_log2)) in cases.iter().enumerate() {
        let bytes =
            (ROWS * WIDTH * 4 * depth.next_multiple_of(1 << depth_log2)).next_multiple_of(0x1000);
        let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, bytes);
        script.data(storage + offset(texel, depth_log2), &MARKER);
        let texture = texture_at(
            &mut script,
            &objects,
            pool,
            (TARGET_3D, FORMAT_RGBA8, [WIDTH, ROWS, depth]),
            (0, 0),
        );
        let at = READBACK_BYTES * index as u64;
        let region = [0, texel.0 as u32, texel.1 as u32, 1, 1, 1];
        read_back(
            &mut script,
            &objects,
            (texture, region),
            output + at,
            observed + at,
        );
    }
    let finished = run(&script);
    for (index, &(depth, ..)) in cases.iter().enumerate() {
        let at = observed + READBACK_BYTES * index as u64;
        assert_eq!(finished.bytes(at, 4), MARKER, "a volume {depth} deep");
    }
}

/// `nvnTextureReadTexels` after a fence returns what the GPU wrote to a pitch-linear texture in
/// CPU-visible storage.
#[test]
#[ignore = "requires headless Vulkan"]
fn texel_reads_after_a_fence_return_the_gpu_writes() {
    /// `NVN_TEXTURE_FLAGS_LINEAR`, and the row stride of four RGBA8 texels.
    const TEXTURE_LINEAR: u64 = 0x10;
    const STRIDE: u64 = 16;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
    let texture = texture_at(
        &mut script,
        &objects,
        pool,
        (TARGET_2D, FORMAT_RGBA8, [4, 4, 1]),
        (TEXTURE_LINEAR, STRIDE),
    );
    super::clear_texels(&mut script, &objects, texture, [4, 1]);
    script.submit_and_wait(&objects);
    let region = script.object();
    let read = script.object();
    script.data(region, &[0, 0, 0, 4, 1, 1].map(u32::to_le_bytes).concat());
    script.call(
        "nvnTextureReadTexels",
        &[Address(texture), Value(0), Address(region), Address(read)],
    );
    let observed = script.object();
    script
        .observe(read, observed)
        .observe(read + 8, observed + 8);
    assert_eq!(run(&script).bytes(observed, 16), super::COLOR_TEXELS);
}

/// A block-linear render target in CPU-mappable storage is saved at a CPU load of its storage:
/// a load after the first clear's release sees it, and after a second clear without a rebind
/// and a fence, a load and a texel read see the second clear.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_loads_of_a_block_linear_target_see_its_clears() {
    /// `NVN_EVENT_SIGNAL_LOCATION_BOTTOM`: the release follows the clear's completion.
    const BOTTOM: u64 = 2;
    const SECOND: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
    const SECOND_TEXELS: [u8; 16] = [
        0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff,
    ];
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
    let (event_pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let texture = texture_at(
        &mut script,
        &objects,
        pool,
        (TARGET_2D, FORMAT_RGBA8, [4, 4, 1]),
        (0, 0),
    );
    let (event_builder, event) = (script.object(), script.object());
    let targets = script.object();
    let [first, second] = [script.object(), script.object()];
    script
        .pointer(targets, texture)
        .data(first, &super::COLOR.map(f32::to_le_bytes).concat())
        .data(second, &SECOND.map(f32::to_le_bytes).concat())
        .call("nvnEventBuilderSetDefaults", &[Address(event_builder)])
        .call(
            "nvnEventBuilderSetStorage",
            &[Address(event_builder), Address(event_pool), Value(0)],
        )
        .call(
            "nvnEventInitialize",
            &[Address(event), Address(event_builder)],
        );
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                buffer,
                Value(1),
                Address(targets),
                Value(0),
                Value(0),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferSetScissor",
            &[buffer, Value(0), Value(0), Value(4), Value(4)],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(first), Value(0xf)],
        )
        .call(
            "nvnCommandBufferSignalEvent",
            &[
                buffer,
                Address(event),
                Value(0),
                Value(BOTTOM),
                Value(0),
                Value(1),
            ],
        )
        .call_with(
            "nvnCommandBufferEndRecording",
            &[buffer],
            &[],
            Some(objects.handles),
        )
        .call(
            "nvnQueueSubmitCommands",
            &[Address(objects.queue), Value(1), Address(objects.handles)],
        )
        .call("nvnCommandBufferBeginRecording", &[buffer]);
    let released = script.object();
    let [first_load, second_load] = [script.object(), script.object()];
    script
        .poll("nvnEventGetValue", &[Address(event)], 1, released)
        .copy_object(storage, first_load)
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(second), Value(0xf)],
        );
    script.submit_and_wait(&objects);
    script.copy_object(storage, second_load);
    let region = script.object();
    let read = script.object();
    script.data(region, &[0, 0, 0, 4, 1, 1].map(u32::to_le_bytes).concat());
    script.call(
        "nvnTextureReadTexels",
        &[Address(texture), Value(0), Address(region), Address(read)],
    );
    let observed = script.object();
    for (index, from) in [first_load, second_load, read].into_iter().enumerate() {
        let to = observed + index as u64 * 16;
        script.observe(from, to).observe(from + 8, to + 8);
    }
    let finished = run(&script);
    assert_eq!(finished.u64(released), 1);
    // The first row of four texels is the first 16 bytes of the storage's first GOB.
    assert_eq!(finished.bytes(observed, 16), super::COLOR_TEXELS);
    assert_eq!(finished.bytes(observed + 16, 16), SECOND_TEXELS);
    assert_eq!(finished.bytes(observed + 32, 16), SECOND_TEXELS);
}

/// A clear to the texels the CPU last read reaches storage that the CPU or a buffer copy
/// rewrote in between.
#[test]
#[ignore = "requires headless Vulkan"]
fn clears_to_the_texels_last_read_replace_rewritten_storage() {
    for rewritten_by_gpu in [false, true] {
        let mut script = Script::default();
        let objects = script.device();
        let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
        let (source_pool, source) =
            script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
        let image = texture(&mut script, &objects, pool, 0, 4, 4);
        super::state::bind_sampled_texture(&mut script, &objects, source_pool, image);
        let [first, second, observed] = [script.object(), script.object(), script.object()];
        super::clear_texels(&mut script, &objects, image, [4, 1]);
        script.submit_and_wait(&objects);
        script.copy_object(storage, first);
        if rewritten_by_gpu {
            script.data(source, &pattern(16));
            super::copy(&mut script, &objects, source, storage, 16);
            script.submit_and_wait(&objects);
        } else {
            let stored = script.object();
            script
                .data(stored, &pattern(16))
                .copy_object(stored, storage);
        }
        super::clear_texels(&mut script, &objects, image, [4, 1]);
        script.submit_and_wait(&objects);
        script.copy_object(storage, second);
        for (index, from) in [first, second].into_iter().enumerate() {
            let to = observed + index as u64 * 16;
            script.observe(from, to).observe(from + 8, to + 8);
        }
        let finished = run(&script);
        assert_eq!(finished.bytes(observed, 16), super::COLOR_TEXELS);
        assert_eq!(
            finished.bytes(observed + 16, 16),
            super::COLOR_TEXELS,
            "rewritten by the GPU: {rewritten_by_gpu}"
        );
    }
}

/// Reads of each of `rows`, two words at an address, into 16 bytes each from `read` on, repeated
/// with guest copies between them, which spread the reads over the driver's recording and
/// submission. No call orders the two, so a run can miss the moment a test is about.
fn read_rows_repeatedly(script: &mut Script, rows: &[u64], read: u64) {
    const READS: usize = 5;
    const DELAY_WORDS: u64 = 0x2000;
    let [delay_from, delay_to] = [DELAY_WORDS * 8; 2].map(|bytes| script.storage(bytes));
    for _ in 0..READS {
        for (index, &row) in rows.iter().enumerate() {
            script
                .copy_words(delay_from, delay_to, DELAY_WORDS)
                .copy_words(row, read + index as u64 * 16, 2);
        }
    }
}

/// The CPU reads the storage of cleared textures over and over while the driver creates their
/// host images again for views in a new format. The clears completed before, so every read sees
/// their texels, also before the copies into the new images are submitted.
#[test]
#[ignore = "requires headless Vulkan"]
fn storage_read_while_its_image_is_replaced_holds_its_clear() {
    const TEXTURES: usize = 4;
    const FORMAT_BGRA8: u64 = 0x9a;
    let mut script = Script::default();
    let objects = script.device();
    let [read, observed] = [script.object(), script.object()];
    let (target_pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
    let layout = |format| (TARGET_2D, format, [4, 4, 1]);
    let target = texture_at(
        &mut script,
        &objects,
        target_pool,
        layout(FORMAT_BGRA8),
        (0, 0),
    );
    let images: [_; TEXTURES] = std::array::from_fn(|_| {
        let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
        let image = texture_at(&mut script, &objects, pool, layout(FORMAT_RGBA8), (0, 0));
        (image, storage)
    });
    for (image, _) in images {
        super::clear_texels(&mut script, &objects, image, [4, 1]);
    }
    script.submit_and_wait(&objects);
    let region = script.object();
    script.data(
        region,
        &[0i32, 0, 0, 4, 1, 1].map(i32::to_le_bytes).concat(),
    );
    let view = Address(script.object());
    script
        .call("nvnTextureViewSetDefaults", &[view])
        .call("nvnTextureViewSetFormat", &[view, Value(FORMAT_BGRA8)]);
    for (image, _) in images {
        script.call(
            "nvnCommandBufferCopyTextureToTexture",
            &[
                Address(objects.command_buffer),
                Address(image),
                view,
                Address(region),
                Address(target),
                Value(0),
                Address(region),
                Value(0),
            ],
        );
    }
    script.submit(&objects);
    script.fence(&objects);
    read_rows_repeatedly(&mut script, &images.map(|(_, storage)| storage), read);
    for word in 0..2 * TEXTURES as u64 {
        script.observe(read + word * 8, observed + word * 8);
    }
    script.fence_and_wait(&objects);
    let finished = run(&script);
    for index in 0..TEXTURES {
        assert_eq!(
            finished.bytes(observed + index as u64 * 16, 16),
            super::COLOR_TEXELS,
            "texture {index}"
        );
    }
}

/// The CPU reads the storage of new textures over and over while the driver records and submits
/// their first loads and clears. A read before a texture's load is submitted leaves the storage
/// as the CPU stored it, so the texels no clear reaches always hold those bytes.
#[test]
#[ignore = "requires headless Vulkan"]
fn storage_read_before_its_texture_loads_keeps_its_bytes() {
    const TEXTURES: usize = 4;
    let mut script = Script::default();
    let objects = script.device();
    let stored = pattern(16);
    let [read, observed] = [script.object(), script.object()];
    let images: [_; TEXTURES] = std::array::from_fn(|_| {
        let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
        let layout = (TARGET_2D, FORMAT_RGBA8, [4, 4, 1]);
        let image = texture_at(&mut script, &objects, pool, layout, (0, 0));
        // The second row of texels, which the clears leave.
        script.data(storage + 16, &stored);
        (image, storage + 16)
    });
    // A save reads an image only once the GPU was given work.
    let (first, others) = images.split_first().expect("textures");
    super::clear_texels(&mut script, &objects, first.0, [4, 1]);
    script.submit_and_wait(&objects);
    for (image, _) in others {
        super::clear_texels(&mut script, &objects, *image, [4, 1]);
    }
    script.submit(&objects);
    script.fence(&objects);
    read_rows_repeatedly(&mut script, &images.map(|(_, row)| row), read);
    for word in 0..2 * TEXTURES as u64 {
        script.observe(read + word * 8, observed + word * 8);
    }
    script.fence_and_wait(&objects);
    let finished = run(&script);
    for index in 0..TEXTURES {
        assert_eq!(
            finished.bytes(observed + index as u64 * 16, 16),
            stored,
            "texture {index}"
        );
    }
}

/// The CPU stores new bytes into the layers of a cleared texture, over and over, while the driver
/// records and submits the copies that follow the clear in the same submission. The clear
/// completed before its event's release, so the storage is the game's again: each store stays
/// until the next one, also when a store into another layer saves the image once more. The copies
/// keep the clear's epoch open meanwhile, and the barriers between them load the stored bytes
/// into the image; no call orders the stores and the driver's submissions.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_stores_into_a_cleared_texture_outlast_its_later_saves() {
    const LAYERS: u64 = 2;
    const LAYER_BYTES: u64 = 0x4000;
    const STORES: u64 = 24;
    /// Past the texels the clear writes.
    const ROW: u64 = 0x100;
    const COPIED_BYTES: u64 = 0x1000;
    const COPIES: u64 = 3000;
    const BARRIERS: u64 = 8;
    const DELAY_WORDS: u64 = 0x1000;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(
        objects.device,
        CPU_UNCACHED | GPU_CACHED,
        LAYERS * LAYER_BYTES,
    );
    let (event_pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let [(_, source), (_, target)] =
        [(); 2].map(|()| script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, COPIED_BYTES));
    let image = texture_at(
        &mut script,
        &objects,
        pool,
        (TARGET_2D_ARRAY, FORMAT_RGBA8, [64, 64, LAYERS]),
        (0, 0),
    );
    let (event, _) = super::sync::event(&mut script, event_pool, 0);
    let buffer = Address(objects.command_buffer);
    let handles = script.storage((1 + COPIES) * 8);
    let copies = script.object();
    super::clear_texels(&mut script, &objects, image, [4, 1]);
    super::sync::signal(&mut script, &objects, event, 0, 2, 1);
    script
        .call_with(
            "nvnCommandBufferEndRecording",
            &[buffer],
            &[],
            Some(handles),
        )
        .call("nvnCommandBufferBeginRecording", &[buffer]);
    for _ in 0..BARRIERS {
        super::copy(&mut script, &objects, source, target, COPIED_BYTES);
        script.call("nvnCommandBufferBarrier", &[buffer, Value(0x11)]);
    }
    script.call_with("nvnCommandBufferEndRecording", &[buffer], &[], Some(copies));
    // The second copy reads each handle it wrote before, which repeats the first one.
    script
        .copy_words(copies, handles + 8, 1)
        .copy_words(handles + 8, handles + 16, COPIES - 1)
        .call(
            "nvnQueueSubmitCommands",
            &[Address(objects.queue), Value(1 + COPIES), Address(handles)],
        );
    script.call("nvnQueueFlush", &[Address(objects.queue)]);
    let released = script.object();
    let [stored, read, observed] = [(); 3].map(|()| script.storage(0x1000));
    let [delay_from, delay_to] = [(); 2].map(|()| script.storage(DELAY_WORDS * 8));
    script.poll("nvnEventGetValue", &[Address(event)], 1, released);
    for index in 0..STORES {
        let row = storage + index % LAYERS * LAYER_BYTES + ROW;
        script
            .data(stored + index * 8, &(index + 1).to_le_bytes())
            .copy_words(delay_from, delay_to, DELAY_WORDS)
            .copy_words(row, read + index * 8, 1)
            .copy_words(stored + index * 8, row, 1)
            .observe(read + index * 8, observed + index * 8);
    }
    script.fence_and_wait(&objects);
    let finished = run(&script);
    assert_eq!(finished.u64(released), 1);
    for index in 0..STORES {
        assert_eq!(
            finished.u64(observed + index * 8),
            (index + 1).saturating_sub(LAYERS),
            "store {index} found the one before"
        );
    }
}

/// The CPU reads the newest of the GPU writes to two textures of different layouts in the same
/// storage, whichever texture it was made through, whether or not the CPU read the storage
/// between them, and also when the write repeats the texture's texels.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_reads_see_the_newest_write_to_textures_sharing_storage() {
    const SIZES: [[u32; 2]; 2] = [[64, 64], [128, 32]];
    /// The textures the GPU clears before each CPU read, in order, each always to its own colour.
    const ROUNDS: [&[usize]; 9] = [
        &[0, 1],
        &[1, 0],
        &[0],
        &[1],
        &[0],
        &[0, 1],
        &[1, 0],
        &[0, 1, 0],
        &[1, 0, 1],
    ];
    const COLOURS: [[f32; 4]; 2] = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]];
    const TEXELS: [[u8; 4]; 2] = [[255, 0, 0, 255], [0, 255, 0, 255]];
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, POOL_BYTES);
    let images = SIZES.map(|[width, height]| {
        let size = [u64::from(width), u64::from(height), 1];
        texture_at(
            &mut script,
            &objects,
            pool,
            (TARGET_2D, FORMAT_RGBA8, size),
            (0, 0),
        )
    });
    let read = script.storage(ROUNDS.len() as u64 * 8);
    let observed = script.storage(ROUNDS.len() as u64 * 8);
    for (round, cleared) in ROUNDS.iter().enumerate() {
        for &image in *cleared {
            super::clear_texels_to(
                &mut script,
                &objects,
                images[image],
                SIZES[image],
                COLOURS[image],
            );
        }
        script.submit_and_wait(&objects);
        let at = round as u64 * 8;
        script
            .copy_words(storage, read + at, 1)
            .observe(read + at, observed + at);
    }
    let finished = run(&script);
    let seen: Vec<_> = (0..ROUNDS.len() as u64)
        .map(|round| finished.bytes(observed + round * 8, 4).to_vec())
        .collect();
    let expected: Vec<_> = ROUNDS
        .iter()
        .map(|cleared| TEXELS[*cleared.last().unwrap()].to_vec())
        .collect();
    assert_eq!(seen, expected);
}

/// A buffer copy reads the newest of the GPU writes to two textures of different layouts in the
/// same storage without CPU access, whichever was placed or written first.
#[test]
#[ignore = "requires headless Vulkan"]
fn copies_read_the_newest_write_to_textures_sharing_storage() {
    const SIZES: [[u32; 2]; 2] = [[64, 64], [128, 32]];
    /// The textures the GPU clears before each copy, in order, each always to its own colour.
    const ROUNDS: [[usize; 2]; 4] = [[0, 1], [1, 0], [0, 1], [1, 0]];
    const COLOURS: [[f32; 4]; 2] = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]];
    const TEXELS: [[u8; 4]; 2] = [[255, 0, 0, 255], [0, 255, 0, 255]];
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_NO_ACCESS | GPU_CACHED, POOL_BYTES);
    let (_, copied) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let images = SIZES.map(|[width, height]| {
        let size = [u64::from(width), u64::from(height), 1];
        texture_at(
            &mut script,
            &objects,
            pool,
            (TARGET_2D, FORMAT_RGBA8, size),
            (0, 0),
        )
    });
    let observed = script.storage(ROUNDS.len() as u64 * 8);
    for (round, cleared) in ROUNDS.iter().enumerate() {
        let at = round as u64 * 8;
        for &image in cleared {
            super::clear_texels_to(
                &mut script,
                &objects,
                images[image],
                SIZES[image],
                COLOURS[image],
            );
        }
        super::copy(&mut script, &objects, storage, copied + at, 4);
        script.submit_and_wait(&objects);
        script.observe(copied + at, observed + at);
    }
    let finished = run(&script);
    for (round, [_, newest]) in ROUNDS.into_iter().enumerate() {
        assert_eq!(
            finished.bytes(observed + round as u64 * 8, 4),
            TEXELS[newest],
            "round {round}"
        );
    }
}

/// The CPU reads the texels of the texture that wrote them last where a later write to another
/// texture over the same storage left them: in another layer, and beside the rectangle of a clear.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_reads_see_texels_a_later_write_of_another_texture_left() {
    const LAYER_BYTES: u64 = 0x4000;
    const WIDE: [u32; 2] = [128, 32];
    const SQUARE: [u32; 2] = [64, 64];
    const RECTANGLE: [u32; 2] = [16, 8];
    /// Bytes of the storage outside the rectangle.
    const BESIDE: u64 = 0x2000;
    const RED: ([f32; 4], [u8; 4]) = ([1.0, 0.0, 0.0, 1.0], [255, 0, 0, 255]);
    const GREEN: ([f32; 4], [u8; 4]) = ([0.0, 1.0, 0.0, 1.0], [0, 255, 0, 255]);
    const BLUE: ([f32; 4], [u8; 4]) = ([0.0, 0.0, 1.0, 1.0], [0, 0, 255, 255]);
    let mut script = Script::default();
    let objects = script.device();
    let flags = CPU_UNCACHED | GPU_CACHED;
    let [(layers_pool, layers), (square_pool, square_storage)] =
        [(); 2].map(|()| script.pool(objects.device, flags, 2 * LAYER_BYTES));
    let layout = |target, [width, height]: [u32; 2], depth| {
        let size = [u64::from(width), u64::from(height), depth];
        (target, FORMAT_RGBA8, size)
    };
    let texture =
        |script: &mut Script, at, layout| texture_at_offset(script, &objects, at, layout, (0, 0));
    let array = layout(TARGET_2D_ARRAY, SQUARE, 2);
    let array = texture(&mut script, (layers_pool, 0), array);
    let over_layer = layout(TARGET_2D, WIDE, 1);
    let over_layer = texture(&mut script, (layers_pool, LAYER_BYTES), over_layer);
    let square = texture(&mut script, (square_pool, 0), layout(TARGET_2D, SQUARE, 1));
    let wide = texture(&mut script, (square_pool, 0), layout(TARGET_2D, WIDE, 1));
    let [read, observed] = [(); 2].map(|()| script.storage(0x1000));
    let mut reads = 0;
    let mut expect = |script: &mut Script, from, texel: [u8; 4]| {
        let at = reads * 8;
        script
            .copy_words(from, read + at, 1)
            .observe(read + at, observed + at);
        reads += 1;
        (observed + at, texel)
    };
    let clear = super::clear_texels_to;
    let mut expected = Vec::new();

    for (over, beside) in [(RED, GREEN), (GREEN, RED)] {
        clear(&mut script, &objects, over_layer, WIDE, over.0);
        clear(&mut script, &objects, array, SQUARE, beside.0);
        script.submit_and_wait(&objects);
        expected.push(expect(&mut script, layers, beside.1));
        expected.push(expect(&mut script, layers + LAYER_BYTES, over.1));
    }

    clear(&mut script, &objects, square, SQUARE, RED.0);
    script.submit_and_wait(&objects);
    expected.push(expect(&mut script, square_storage, RED.1));
    clear(&mut script, &objects, wide, WIDE, GREEN.0);
    script.submit_and_wait(&objects);
    expected.push(expect(&mut script, square_storage, GREEN.1));
    clear(&mut script, &objects, square, RECTANGLE, BLUE.0);
    script.submit_and_wait(&objects);
    expected.push(expect(&mut script, square_storage, BLUE.1));
    expected.push(expect(&mut script, square_storage + BESIDE, GREEN.1));

    // The CPU never read the other texture, so its save runs after that of the rectangle.
    let (pool, storage) = script.pool(objects.device, flags, LAYER_BYTES);
    let square = texture(&mut script, (pool, 0), layout(TARGET_2D, SQUARE, 1));
    let wide = texture(&mut script, (pool, 0), layout(TARGET_2D, WIDE, 1));
    clear(&mut script, &objects, square, SQUARE, RED.0);
    script.submit_and_wait(&objects);
    expected.push(expect(&mut script, storage, RED.1));
    clear(&mut script, &objects, wide, WIDE, GREEN.0);
    clear(&mut script, &objects, square, RECTANGLE, BLUE.0);
    script.submit_and_wait(&objects);
    expected.push(expect(&mut script, storage, BLUE.1));
    expected.push(expect(&mut script, storage + BESIDE, GREEN.1));

    let finished = run(&script);
    for (index, (at, texel)) in expected.into_iter().enumerate() {
        assert_eq!(finished.bytes(at, 4), texel, "read {index}");
    }
}

/// A CPU store into one layer of a texture outlasts the save of a clear of another layer, however
/// far the clear got when the store landed.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_stores_beside_a_clear_of_another_layer_stay() {
    const LAYER_BYTES: u64 = 0x4000;
    const ROUNDS: u64 = 10;
    const COPIES: u64 = 24;
    /// The words the CPU copies in the longest wait between a submission and its store.
    const DELAY_WORDS: u64 = 0x1000;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 2 * LAYER_BYTES);
    let [(_, source), (_, target)] =
        [(); 2].map(|()| script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000));
    let image = texture_at(
        &mut script,
        &objects,
        pool,
        (TARGET_2D_ARRAY, FORMAT_RGBA8, [64, 64, 2]),
        (0, 0),
    );
    let [stored, read, observed] = [(); 3].map(|()| script.storage(0x1000));
    let [delay_from, delay_to] = [(); 2].map(|()| script.storage(DELAY_WORDS * 8));
    for _ in 0..COPIES {
        super::copy(&mut script, &objects, source, target, 0x10);
    }
    super::clear_texels(&mut script, &objects, image, [64, 64]);
    script.call_with(
        "nvnCommandBufferEndRecording",
        &[Address(objects.command_buffer)],
        &[],
        Some(objects.handles),
    );
    for round in 0..ROUNDS {
        script
            .call(
                "nvnQueueSubmitCommands",
                &[Address(objects.queue), Value(1), Address(objects.handles)],
            )
            .call("nvnQueueFlush", &[Address(objects.queue)]);
        let at = round * 8;
        script
            .data(stored + at, &(round + 1).to_le_bytes())
            .copy_words(delay_from, delay_to, 1 + DELAY_WORDS / ROUNDS * round)
            .copy_words(stored + at, storage + LAYER_BYTES, 1);
        script.fence_and_wait(&objects);
        script
            .copy_words(storage, read + 0x800, 1)
            .copy_words(storage + LAYER_BYTES, read + at, 1)
            .observe(read + at, observed + at);
    }
    let finished = run(&script);
    let seen: Vec<_> = (0..ROUNDS)
        .map(|round| finished.u64(observed + round * 8))
        .collect();
    assert_eq!(seen, (1..=ROUNDS).collect::<Vec<_>>());
}
