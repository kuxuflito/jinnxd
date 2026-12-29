//! Clears and copies through their real entries.
use super::fixture::{
    Address, CPU_CACHED, CPU_NO_ACCESS, CPU_UNCACHED, GPU_CACHED, Script, Value, run,
};
use super::texels::{FORMAT_RGBA8, TARGET_2D, texture_at};
use jinnxd_shader::device_address::SEGMENT_UNIT_BYTES;

/// `NVN_TEXTURE_FLAGS_LINEAR`, `NVN_FORMAT_RGBA32I` and `NVN_FORMAT_RGBA32UI`.
const TEXTURE_LINEAR: u64 = 0x10;
const FORMAT_SIGNED: u64 = 0x30;
const FORMAT_UNSIGNED: u64 = 0x2f;

/// A builder for a two-by-two texture with four 32-bit integer components per texel.
fn integer_texture_builder(script: &mut Script, device: u64) -> u64 {
    let builder = script.object();
    let address = Address(builder);
    script
        .call("nvnTextureBuilderSetDefaults", &[address])
        .call("nvnTextureBuilderSetDevice", &[address, Address(device)])
        .call(
            "nvnTextureBuilderSetFlags",
            &[address, Value(TEXTURE_LINEAR)],
        )
        .call("nvnTextureBuilderSetSize2D", &[address, Value(2), Value(2)])
        .call("nvnTextureBuilderSetStride", &[address, Value(32)]);
    builder
}

/// Buffer fills stay in GPU order with copies, reach CPU-mappable storage at the fence, and
/// leave the bytes outside their ranges intact.
#[test]
#[ignore = "requires headless Vulkan"]
fn buffer_clears_reach_copies_and_fence_readbacks() {
    const PATTERN: u32 = 0x8123_4567;
    let mut script = Script::default();
    let objects = script.device();
    let (_, gpu) = script.pool(objects.device, CPU_NO_ACCESS | GPU_CACHED, 0x1000);
    let (_, visible) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(gpu, &[0x6d; 24]);
    script.data(visible + 0x200, &[0x6d; 16]);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferClearBuffer",
            &[
                buffer,
                Address(gpu + 4),
                Value(16),
                Value(u64::from(PATTERN)),
            ],
        )
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[buffer, Address(gpu), Address(visible), Value(24), Value(0)],
        )
        .call(
            "nvnCommandBufferClearBuffer",
            &[
                buffer,
                Address(visible + 0x204),
                Value(8),
                Value(u64::from(PATTERN)),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    for offset in (0..24).step_by(8) {
        script.observe(visible + offset, observed + offset);
    }
    script.observe(visible + 0x200, observed + 24);
    script.observe(visible + 0x208, observed + 32);

    let finished = run(&script);
    let mut expected = [0x6d; 40];
    for word in expected[4..20].chunks_exact_mut(4) {
        word.copy_from_slice(&PATTERN.to_le_bytes());
    }
    for word in expected[28..36].chunks_exact_mut(4) {
        word.copy_from_slice(&PATTERN.to_le_bytes());
    }
    assert_eq!(finished.bytes(observed, expected.len()), expected);
}

/// Guest writes to pool storage reach a later GPU copy after the pool's first buffer use.
#[test]
#[ignore = "requires headless Vulkan"]
fn no_access_pool_reads_guest_writes_after_first_use() {
    const INITIAL: u64 = 0x6d6d_6d6d_6d6d_6d6d;
    const UPDATED: u64 = 0x0123_4567_89ab_cdef;
    const BYTES: u64 = size_of::<u64>() as u64;
    let mut script = Script::default();
    let objects = script.device();
    let (_, storage) = script.pool(objects.device, CPU_NO_ACCESS | GPU_CACHED, 0x1000);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let source = storage + 0x100;
    let payload = script.object();
    let observed = script.object();
    script.data(source, &INITIAL.to_le_bytes());
    script.data(payload, &UPDATED.to_le_bytes());

    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[
            buffer,
            Address(source),
            Address(output),
            Value(BYTES),
            Value(0),
        ],
    );
    script.submit_and_wait(&objects);
    script.copy_object(payload, source).call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[
            buffer,
            Address(source),
            Address(output + BYTES),
            Value(BYTES),
            Value(0),
        ],
    );
    script.submit_and_wait(&objects);
    script.observe(output, observed);
    script.observe(output + BYTES, observed + BYTES);

    let finished = run(&script);
    assert_eq!(finished.u64(observed), INITIAL);
    assert_eq!(finished.u64(observed + BYTES), UPDATED);
}

/// A copy out of a resident pool's chunk follows an update committed into the chunk just before
/// it.
#[test]
#[ignore = "requires headless Vulkan"]
fn chunk_copies_follow_the_update_committed_before_them() {
    const BYTES: u64 = 0x1000;
    let mut script = Script::default();
    let objects = script.device();
    script.align_storage(SEGMENT_UNIT_BYTES);
    let (_, cached) = script.pool(objects.device, CPU_CACHED | GPU_CACHED, SEGMENT_UNIT_BYTES);
    let (_, plain) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 3 * BYTES);
    let [update, first, second] = [0, 1, 2].map(|index| plain + index * BYTES);
    let pattern: Vec<u8> = (0..BYTES).map(|byte| (byte % 251) as u8 + 1).collect();
    script.data(update, &pattern);
    let buffer = Address(objects.command_buffer);
    let copy_out = |script: &mut Script, to: u64| {
        script.call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[buffer, Address(cached), Address(to), Value(BYTES), Value(0)],
        );
    };
    copy_out(&mut script, first);
    script.submit_and_wait(&objects);
    script.call(
        "nvnCommandBufferUpdateUniformBuffer",
        &[
            buffer,
            Address(cached),
            Value(SEGMENT_UNIT_BYTES),
            Value(0),
            Value(BYTES),
            Address(update),
        ],
    );
    copy_out(&mut script, second);
    script.submit_and_wait(&objects);

    let finished = run(&script);
    assert_eq!(
        finished.bytes(first, BYTES as usize),
        vec![0; BYTES as usize]
    );
    assert_eq!(finished.bytes(second, BYTES as usize), pattern);
}

/// A pool initialized after a copy imported the memory around its storage reads and receives its
/// bytes through that import.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_pool_initialized_after_an_import_over_its_storage_copies() {
    const FIRST: u64 = 0x1111_2222_3333_4444;
    const SECOND: u64 = 0x5555_6666_7777_8888;
    const BYTES: u64 = size_of::<u64>() as u64;
    let mut script = Script::default();
    let objects = script.device();
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let observed = script.object();
    script.data(output + 0x100, &FIRST.to_le_bytes());
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[
            buffer,
            Address(output + 0x100),
            Address(output),
            Value(BYTES),
            Value(0),
        ],
    );
    script.submit_and_wait(&objects);
    let (_, later) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    script.data(later, &SECOND.to_le_bytes());
    script.call(
        "nvnCommandBufferCopyBufferToBuffer",
        &[
            buffer,
            Address(later),
            Address(output + BYTES),
            Value(BYTES),
            Value(0),
        ],
    );
    script.submit_and_wait(&objects);
    script.observe(output, observed);
    script.observe(output + BYTES, observed + BYTES);

    let finished = run(&script);
    assert_eq!(finished.u64(observed), FIRST);
    assert_eq!(finished.u64(observed + BYTES), SECOND);
}

/// An update between copies affects only the later copy, keeps its source bytes after the
/// game reuses them and leaves the CPU destination unchanged while recording.
#[test]
#[ignore = "requires headless Vulkan"]
fn uniform_updates_reach_only_later_copies() {
    let mut script = Script::release_7_3_2();
    let objects = script.device();
    let (_, uniform) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let data = script.object();
    let cpu_view = script.object();
    let charges = script.object();
    let payload = std::array::from_fn::<_, 64, _>(|index| index as u8);
    script.data(uniform, &[0x6d; 96]);
    script.data(data, &payload);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                buffer,
                Address(uniform),
                Address(output),
                Value(96),
                Value(0),
            ],
        )
        .call_with(
            "nvnCommandBufferGetCommandMemoryUsed",
            &[buffer],
            &[],
            Some(charges),
        )
        .call_with(
            "nvnCommandBufferGetControlMemoryUsed",
            &[buffer],
            &[],
            Some(charges + 16),
        )
        .call(
            "nvnCommandBufferUpdateUniformBuffer",
            &[
                buffer,
                Address(uniform),
                Value(SEGMENT_UNIT_BYTES),
                Value(16),
                Value(64),
                Address(data),
            ],
        )
        .call_with(
            "nvnCommandBufferGetCommandMemoryUsed",
            &[buffer],
            &[],
            Some(charges + 8),
        )
        .call_with(
            "nvnCommandBufferGetControlMemoryUsed",
            &[buffer],
            &[],
            Some(charges + 24),
        )
        .copy_object(uniform, cpu_view)
        .call_with(
            "nvnCommandBufferGetCommandMemoryUsed",
            &[buffer],
            &[],
            Some(data),
        )
        .call(
            "nvnCommandBufferCopyBufferToBuffer",
            &[
                buffer,
                Address(uniform),
                Address(output + 0x100),
                Value(96),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);

    let finished = run(&script);
    assert_eq!(finished.bytes(cpu_view, 96), [0x6d; 96]);
    assert_eq!(finished.bytes(output, 96), [0x6d; 96]);
    let mut expected = [0x6d; 96];
    expected[16..80].copy_from_slice(&payload);
    assert_eq!(finished.bytes(output + 0x100, 96), expected);
    assert_eq!(finished.u64(charges + 8) - finished.u64(charges), 92);
    assert_eq!(finished.u64(charges + 24), finished.u64(charges + 16));
}

/// Integer texture clears preserve all component bits, copy their pointed arguments during
/// recording, and apply the region and component mask to the selected texture.
#[test]
#[ignore = "requires headless Vulkan"]
fn integer_texture_clears_preserve_values_regions_and_masks() {
    const COLOR: [u32; 4] = [0x8000_0000, 0x0100_0001, 0xffff_ffff, 0x1234_5678];
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let builder = Address(integer_texture_builder(&mut script, objects.device));
    let region = script.object();
    let color = script.object();
    script.data(
        region,
        &[1u32, 1, 0, 1, 1, 1].map(u32::to_le_bytes).concat(),
    );
    script.data(color, &COLOR.map(u32::to_le_bytes).concat());
    for (format, entry, offset, mask) in [
        (FORMAT_SIGNED, "nvnCommandBufferClearTexturei", 0, 0xf),
        (
            FORMAT_UNSIGNED,
            "nvnCommandBufferClearTextureui",
            0x100,
            0x5,
        ),
    ] {
        let texture = Address(script.object());
        script
            .call("nvnTextureBuilderSetFormat", &[builder, Value(format)])
            .call(
                "nvnTextureBuilderSetStorage",
                &[builder, Address(pool), Value(offset)],
            )
            .call("nvnTextureInitialize", &[texture, builder])
            .call(
                entry,
                &[
                    Address(objects.command_buffer),
                    texture,
                    Value(0),
                    Address(region),
                    Address(color),
                    Value(mask),
                ],
            );
    }
    // Reuse the pointed color before submission; the clears must retain the recorded words.
    script.call_with(
        "nvnCommandBufferGetCommandMemoryUsed",
        &[Address(objects.command_buffer)],
        &[],
        Some(color),
    );
    script.submit_and_wait(&objects);
    let observed = script.object();
    for (source, destination) in [(storage, observed), (storage + 0x100, observed + 64)] {
        for offset in (0..64).step_by(8) {
            script.observe(source + offset, destination + offset);
        }
    }

    let finished = run(&script);
    let mut expected = [0u8; 128];
    expected[48..64].copy_from_slice(&COLOR.map(u32::to_le_bytes).concat());
    expected[112..116].copy_from_slice(&COLOR[0].to_le_bytes());
    expected[120..124].copy_from_slice(&COLOR[2].to_le_bytes());
    assert_eq!(finished.bytes(observed, expected.len()), expected);
}

/// A clear after a fence reaches the bound targets' storage without another target bind,
/// preserving integer words and the components and texels excluded by its mask and scissor.
#[test]
#[ignore = "requires headless Vulkan"]
fn integer_target_clears_after_a_fence_reach_storage() {
    const FIRST: [u32; 4] = [0x8000_0000, 0x0100_0001, 0xffff_ffff, 0x1234_5678];
    const SECOND: [u32; 4] = [0x9234_5678, 0x0200_0001, 0x8123_4567, 0xfedc_ba98];
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let builder = Address(integer_texture_builder(&mut script, objects.device));
    let colors = script.object();
    for (slot, format, offset) in [(0, FORMAT_SIGNED, 0), (1, FORMAT_UNSIGNED, 0x100)] {
        let texture = script.object();
        script.pointer(colors + slot * 8, texture);
        script
            .call(
                "nvnTextureBuilderSetSwizzle",
                &[builder, Value(5), Value(4), Value(3), Value(2)],
            )
            .call("nvnTextureBuilderSetFormat", &[builder, Value(format)])
            .call(
                "nvnTextureBuilderSetStorage",
                &[builder, Address(pool), Value(offset)],
            )
            .call("nvnTextureInitialize", &[Address(texture), builder]);
    }
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferSetRenderTargets",
        &[
            buffer,
            Value(2),
            Address(colors),
            Value(0),
            Value(0),
            Value(0),
        ],
    );
    let first = script.object();
    let second = script.object();
    script.data(first, &FIRST.map(u32::to_le_bytes).concat());
    script.data(second, &SECOND.map(u32::to_le_bytes).concat());
    let entries = [
        "nvnCommandBufferClearColori",
        "nvnCommandBufferClearColorui",
    ];
    for (slot, entry) in entries.into_iter().enumerate() {
        script.call(
            entry,
            &[buffer, Value(slot as u64), Address(first), Value(0xf)],
        );
    }
    script.submit_and_wait(&objects);
    script.call(
        "nvnCommandBufferSetScissor",
        &[buffer, Value(1), Value(0), Value(1), Value(1)],
    );
    for (slot, (entry, mask)) in entries.into_iter().zip([0x5, 0xa]).enumerate() {
        script.call(
            entry,
            &[buffer, Value(slot as u64), Address(second), Value(mask)],
        );
    }
    script.call_with(
        "nvnCommandBufferGetCommandMemoryUsed",
        &[buffer],
        &[],
        Some(second),
    );
    script.submit_and_wait(&objects);
    let observed = script.object();
    for (source, destination) in [(storage, observed), (storage + 0x100, observed + 64)] {
        for offset in (0..64).step_by(8) {
            script.observe(source + offset, destination + offset);
        }
    }

    let finished = run(&script);
    let mut expected = FIRST.map(u32::to_le_bytes).concat().repeat(8);
    for (slot, mask) in [0x5, 0xa].into_iter().enumerate() {
        for (component, word) in SECOND.into_iter().enumerate() {
            if mask & (1 << component) != 0 {
                let offset = slot * 64 + 16 + component * 4;
                expected[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
    }
    assert_eq!(finished.bytes(observed, expected.len()), expected);
}

/// A buffer copy uses the row and image strides at its place in the recording, leaves
/// padding intact, and switches to packed rows and images after both strides are reset.
#[test]
#[ignore = "requires headless Vulkan"]
fn texture_readbacks_follow_recorded_row_and_image_strides() {
    const TARGET_2D_ARRAY: u64 = 4;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let builder = Address(integer_texture_builder(&mut script, objects.device));
    let texture = Address(script.object());
    script
        .call("nvnTextureBuilderSetFlags", &[builder, Value(0)])
        .call(
            "nvnTextureBuilderSetTarget",
            &[builder, Value(TARGET_2D_ARRAY)],
        )
        .call(
            "nvnTextureBuilderSetSize3D",
            &[builder, Value(1), Value(2), Value(2)],
        )
        .call(
            "nvnTextureBuilderSetFormat",
            &[builder, Value(FORMAT_UNSIGNED)],
        )
        .call(
            "nvnTextureBuilderSetStorage",
            &[builder, Address(pool), Value(0)],
        )
        .call("nvnTextureInitialize", &[texture, builder]);
    let region = script.object();
    let texels = script.object();
    let words: Vec<u32> = (0..16).map(|index| 0x0100_0001 + index).collect();
    let bytes = words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    script.data(texels, &bytes);
    script.data(
        region,
        &[0u32, 0, 0, 1, 2, 2].map(u32::to_le_bytes).concat(),
    );
    script.data(output, &[0x5a; 160]);
    script.data(output + 0x200, &[0x5a; 64]);
    script.call(
        "nvnTextureWriteTexels",
        &[texture, Value(0), Address(region), Address(texels)],
    );
    let buffer = Address(objects.command_buffer);
    let queried = script.object();
    script
        .call("nvnCommandBufferSetCopyRowStride", &[buffer, Value(32)])
        .call("nvnCommandBufferSetCopyImageStride", &[buffer, Value(96)])
        .call_with(
            "nvnCommandBufferGetCopyRowStride",
            &[buffer],
            &[],
            Some(queried),
        )
        .call_with(
            "nvnCommandBufferGetCopyImageStride",
            &[buffer],
            &[],
            Some(queried + 8),
        )
        .call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                buffer,
                texture,
                Value(0),
                Address(region),
                Address(output),
                Value(0),
            ],
        )
        .call("nvnCommandBufferSetCopyRowStride", &[buffer, Value(0)])
        .call("nvnCommandBufferSetCopyImageStride", &[buffer, Value(0)])
        .call_with(
            "nvnCommandBufferGetCopyRowStride",
            &[buffer],
            &[],
            Some(queried + 16),
        )
        .call_with(
            "nvnCommandBufferGetCopyImageStride",
            &[buffer],
            &[],
            Some(queried + 24),
        )
        .call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                buffer,
                texture,
                Value(0),
                Address(region),
                Address(output + 0x200),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    for offset in (0..160).step_by(8) {
        script.observe(output + offset, observed + offset);
    }
    for offset in (0..64).step_by(8) {
        script.observe(output + 0x200 + offset, observed + 160 + offset);
    }

    let finished = run(&script);
    assert_eq!((finished.u64(queried), finished.u64(queried + 8)), (32, 96));
    assert_eq!(
        (finished.u64(queried + 16), finished.u64(queried + 24)),
        (0, 0)
    );
    let mut expected = [0x5a; 160];
    for (source, destination) in bytes.chunks_exact(16).zip([0, 32, 96, 128]) {
        expected[destination..destination + 16].copy_from_slice(source);
    }
    assert_eq!(finished.bytes(observed, 160), expected);
    assert_eq!(finished.bytes(observed + 160, 64), bytes);
}

/// A pitched upload reads queued GPU buffer fills, selects an offset region of two mip
/// layers, and reaches a packed image readback without changing the surrounding texels.
#[test]
#[ignore = "requires headless Vulkan"]
fn pitched_uploads_read_prior_gpu_writes_into_selected_regions() {
    const TARGET_2D_ARRAY: u64 = 4;
    const ROW_PITCH: u64 = 48;
    const IMAGE_PITCH: u64 = ROW_PITCH * 3;
    const WORDS: [u32; 4] = [0x8100_0001, 0x9234_5678, 0xffff_ffff, 0x0100_0001];
    let mut script = Script::default();
    let objects = script.device();
    let (_, source) = script.pool(objects.device, CPU_NO_ACCESS | GPU_CACHED, 0x1000);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let builder = Address(integer_texture_builder(&mut script, objects.device));
    let texture = Address(script.object());
    let view = Address(script.object());
    let region = script.object();
    let whole = script.object();
    script.data(
        region,
        &[1u32, 0, 0, 2, 2, 2].map(u32::to_le_bytes).concat(),
    );
    script.data(whole, &[0u32, 0, 0, 4, 2, 2].map(u32::to_le_bytes).concat());
    script
        .call("nvnTextureBuilderSetFlags", &[builder, Value(0)])
        .call(
            "nvnTextureBuilderSetTarget",
            &[builder, Value(TARGET_2D_ARRAY)],
        )
        .call(
            "nvnTextureBuilderSetSize3D",
            &[builder, Value(8), Value(4), Value(3)],
        )
        .call("nvnTextureBuilderSetLevels", &[builder, Value(2)])
        .call(
            "nvnTextureBuilderSetFormat",
            &[builder, Value(FORMAT_UNSIGNED)],
        )
        .call(
            "nvnTextureBuilderSetStorage",
            &[builder, Address(pool), Value(0)],
        )
        .call("nvnTextureInitialize", &[texture, builder])
        .call("nvnTextureViewSetDefaults", &[view])
        .call("nvnTextureViewSetLevels", &[view, Value(1), Value(1)])
        .call("nvnTextureViewSetLayers", &[view, Value(1), Value(2)]);
    let buffer = Address(objects.command_buffer);
    script.call(
        "nvnCommandBufferClearBuffer",
        &[buffer, Address(source), Value(0x100), Value(0x7d7d_7d7d)],
    );
    for (offset, word) in [0, ROW_PITCH, IMAGE_PITCH, IMAGE_PITCH + ROW_PITCH]
        .into_iter()
        .zip(WORDS)
    {
        script.call(
            "nvnCommandBufferClearBuffer",
            &[
                buffer,
                Address(source + offset),
                Value(32),
                Value(u64::from(word)),
            ],
        );
    }
    script
        .call(
            "nvnCommandBufferSetCopyRowStride",
            &[buffer, Value(ROW_PITCH)],
        )
        .call(
            "nvnCommandBufferSetCopyImageStride",
            &[buffer, Value(IMAGE_PITCH)],
        )
        .call(
            "nvnCommandBufferCopyBufferToTexture",
            &[
                buffer,
                Address(source),
                texture,
                view,
                Address(region),
                Value(0),
            ],
        )
        .call("nvnCommandBufferSetCopyRowStride", &[buffer, Value(0)])
        .call("nvnCommandBufferSetCopyImageStride", &[buffer, Value(0)])
        .call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                buffer,
                texture,
                view,
                Address(whole),
                Address(storage + 0xf000),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    for offset in (0..256).step_by(8) {
        script.observe(storage + 0xf000 + offset, observed + offset);
    }

    let finished = run(&script);
    let mut expected = [0u8; 256];
    for (row, word) in WORDS.into_iter().enumerate() {
        let start = row * 64 + 16;
        for component in expected[start..start + 32].chunks_exact_mut(4) {
            component.copy_from_slice(&word.to_le_bytes());
        }
    }
    assert_eq!(finished.bytes(observed, expected.len()), expected);
}

/// Downsample averages a whole level; a view copy selects its base mip and layer rather than
/// the texture's level zero and first layer.
#[test]
#[ignore = "requires headless Vulkan"]
fn downsample_filters_the_selected_mip_and_layer() {
    downsample_pixels([
        "nvnCommandBufferDownsample",
        "nvnCommandBufferDownsampleTextureView",
    ]);
}

/// Tiled and ordinary downsamples produce identical pixels at both view ranges.
#[test]
#[ignore = "requires headless Vulkan"]
fn tiled_downsample_filters_the_selected_mip_and_layer() {
    downsample_pixels([
        "nvnCommandBufferTiledDownsample",
        "nvnCommandBufferTiledDownsampleTextureView",
    ]);
}

fn downsample_pixels([whole, viewed]: [&'static str; 2]) {
    const FORMAT_RGBA8: u64 = 0x25;
    const TARGET_2D_ARRAY: u64 = 4;
    const PIXELS: [u8; 16] = [0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255];
    let mut script = Script::default();
    let objects = script.device();
    let (pool, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let region = script.object();
    let read_region = script.object();
    let texels = script.object();
    script.data(
        region,
        &[0u32, 0, 0, 2, 2, 1].map(u32::to_le_bytes).concat(),
    );
    script.data(
        read_region,
        &[0u32, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat(),
    );
    script.data(texels, &PIXELS);
    let builder = Address(script.object());
    let buffer = Address(objects.command_buffer);
    for (index, base) in [0, 0x4000].into_iter().enumerate() {
        let view = if index == 0 {
            Value(0)
        } else {
            let view = Address(script.object());
            script
                .call("nvnTextureViewSetDefaults", &[view])
                .call("nvnTextureViewSetLevels", &[view, Value(1), Value(1)])
                .call("nvnTextureViewSetLayers", &[view, Value(1), Value(1)]);
            view
        };
        let mut textures = [Value(0); 2];
        for (side, size) in [2, 1].into_iter().enumerate() {
            let texture = Address(script.object());
            textures[side] = texture;
            script
                .call("nvnTextureBuilderSetDefaults", &[builder])
                .call(
                    "nvnTextureBuilderSetDevice",
                    &[builder, Address(objects.device)],
                )
                .call(
                    "nvnTextureBuilderSetFormat",
                    &[builder, Value(FORMAT_RGBA8)],
                );
            if index == 0 {
                script
                    .call(
                        "nvnTextureBuilderSetFlags",
                        &[builder, Value(TEXTURE_LINEAR)],
                    )
                    .call("nvnTextureBuilderSetStride", &[builder, Value(32)])
                    .call(
                        "nvnTextureBuilderSetSize2D",
                        &[builder, Value(size), Value(size)],
                    );
            } else {
                script
                    .call(
                        "nvnTextureBuilderSetTarget",
                        &[builder, Value(TARGET_2D_ARRAY)],
                    )
                    .call("nvnTextureBuilderSetLevels", &[builder, Value(2)])
                    .call(
                        "nvnTextureBuilderSetSize3D",
                        &[builder, Value(size * 2), Value(size * 2), Value(2)],
                    );
            }
            script
                .call(
                    "nvnTextureBuilderSetStorage",
                    &[builder, Address(pool), Value(base + side as u64 * 0x2000)],
                )
                .call("nvnTextureInitialize", &[texture, builder]);
        }
        script.call(
            "nvnTextureWriteTexels",
            &[textures[0], view, Address(region), Address(texels)],
        );
        if index == 0 {
            script.call(whole, &[buffer, textures[0], textures[1]]);
        } else {
            script.call(viewed, &[buffer, textures[0], view, textures[1], view]);
        }
        let destination = output + 0xf000 + index as u64 * 16;
        script.call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                buffer,
                textures[1],
                view,
                Address(read_region),
                Address(destination),
                Value(0),
            ],
        );
    }
    script.submit_and_wait(&objects);
    let observed = script.object();
    script.observe(output + 0xf000, observed);
    script.observe(output + 0xf010, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 4), [64, 64, 64, 255]);
    assert_eq!(finished.bytes(observed + 8, 4), [64, 64, 64, 255]);
}

/// A clipped copy from two depth slices writes only the selected texel of each array layer.
/// The destination view and its region have independent layer offsets.
#[test]
#[ignore = "requires headless Vulkan"]
fn texture_copy_preserves_neighbours_of_selected_slices() {
    use super::texels::{read_back, texture_at_offset};
    const RGBA8: u64 = 0x25;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let volume = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0),
        (2, RGBA8, [2, 1, 4]),
        (0, 0),
    );
    let array = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0x4000),
        (4, RGBA8, [2, 1, 4]),
        (0, 0),
    );
    let region = |script: &mut Script, words: [i32; 6]| {
        let address = script.object();
        script.data(address, &words.map(i32::to_le_bytes).concat());
        Address(address)
    };
    let whole = region(&mut script, [0, 0, 0, 2, 1, 4]);
    let src = region(&mut script, [0, 0, 1, 2, 1, 2]);
    let dst = region(&mut script, [-1, 0, 1, 2, 1, 2]);
    let pattern = std::array::from_fn::<_, 32, _>(|n| n as u8);
    for (texture, pixels) in [(volume, &pattern), (array, &[0xa5; 32])] {
        let bytes = script.object();
        script.data(bytes, pixels);
        script.call(
            "nvnTextureWriteTexels",
            &[Address(texture), Value(0), whole, Address(bytes)],
        );
    }
    let view = Address(script.object());
    script
        .call("nvnTextureViewSetDefaults", &[view])
        .call("nvnTextureViewSetLayers", &[view, Value(1), Value(3)])
        .call(
            "nvnCommandBufferCopyTextureToTexture",
            &[
                Address(objects.command_buffer),
                Address(volume),
                Value(0),
                src,
                Address(array),
                view,
                dst,
                Value(0),
            ],
        );
    let observed = script.object();
    read_back(
        &mut script,
        &objects,
        (array, [0, 0, 0, 2, 1, 4]),
        storage + 0xf000,
        observed,
    );
    let mut expected = [0xa5; 32];
    expected[16..20].copy_from_slice(&pattern[12..16]);
    expected[24..28].copy_from_slice(&pattern[20..24]);
    assert_eq!(run(&script).bytes(observed, 32), expected);
}

/// A copy through a view in a format the source's host image was not made for reads the
/// texels a clear wrote into the source before it, and the source keeps them.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_view_in_a_new_format_reads_earlier_gpu_writes() {
    use super::texels::{read_back, texture_at_offset};
    const TARGET_2D: u64 = 1;
    const RGBA8: u64 = 0x25;
    const BGRA8: u64 = 0x9a;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let [source, destination] = [(0, RGBA8), (0x1000, BGRA8)].map(|(offset, format)| {
        texture_at_offset(
            &mut script,
            &objects,
            (pool, offset),
            (TARGET_2D, format, [2, 1, 1]),
            (0, 0),
        )
    });
    let region = script.object();
    script.data(
        region,
        &[0i32, 0, 0, 2, 1, 1].map(i32::to_le_bytes).concat(),
    );
    let color = script.object();
    script.data(
        color,
        &[1.0f32, 0.0, 1.0, 0.0].map(f32::to_le_bytes).concat(),
    );
    let bgra = Address(script.object());
    script
        .call(
            "nvnCommandBufferClearTexture",
            &[
                Address(objects.command_buffer),
                Address(source),
                Value(0),
                Address(region),
                Address(color),
                Value(0xf),
            ],
        )
        .call("nvnTextureViewSetDefaults", &[bgra])
        .call("nvnTextureViewSetFormat", &[bgra, Value(BGRA8)])
        .call(
            "nvnCommandBufferCopyTextureToTexture",
            &[
                Address(objects.command_buffer),
                Address(source),
                bgra,
                Address(region),
                Address(destination),
                Value(0),
                Address(region),
                Value(0),
            ],
        );
    let observed = script.storage(64);
    for (index, texture) in [destination, source].into_iter().enumerate() {
        let offset = 0x8000 + 0x1000 * index as u64;
        read_back(
            &mut script,
            &objects,
            (texture, [0, 0, 0, 2, 1, 1]),
            storage + offset,
            observed + 32 * index as u64,
        );
    }
    let cleared = [0xff, 0, 0xff, 0].repeat(2);
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 8), cleared);
    assert_eq!(finished.bytes(observed + 32, 8), cleared);
}

/// A texture not declared for image use takes a storage image bind after a clear wrote it: the
/// shader's store lands in it and the cleared texel it does not store to keeps its value.
#[test]
#[ignore = "requires headless Vulkan with task and mesh shaders"]
fn a_storage_bind_keeps_texels_of_a_texture_without_image_use() {
    use super::state::bind_pool_image_store;
    use super::texels::{read_back, texture_at_offset};
    const TARGET_2D: u64 = 1;
    const R32_UINT: u64 = 0x0b;
    const IMAGE_ID: u64 = 256;
    const CLEARED: u32 = 0x2468_ace0;
    const STORED: u32 = 0x1357_2468;
    let mut script = Script::api_231();
    let objects = script.device();
    bind_pool_image_store(&mut script, &objects);
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let texture = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0),
        (TARGET_2D, R32_UINT, [2, 1, 1]),
        (0, 0),
    );
    let region = script.object();
    let color = script.object();
    let push = script.object();
    let descriptors = Address(script.object());
    let buffer = Address(objects.command_buffer);
    script
        .data(
            region,
            &[0i32, 0, 0, 2, 1, 1].map(i32::to_le_bytes).concat(),
        )
        .data(color, &[CLEARED, 0, 0, 0].map(u32::to_le_bytes).concat())
        .data(
            push,
            &[IMAGE_ID as u32, STORED, 0].map(u32::to_le_bytes).concat(),
        )
        .call(
            "nvnCommandBufferClearTextureui",
            &[
                buffer,
                Address(texture),
                Value(0),
                Address(region),
                Address(color),
                Value(0xf),
            ],
        )
        .call(
            "nvnTexturePoolInitialize",
            &[
                descriptors,
                Address(pool),
                Value(0x4000),
                Value(IMAGE_ID + 1),
            ],
        )
        .call(
            "nvnTexturePoolRegisterImage",
            &[descriptors, Value(IMAGE_ID), Address(texture), Value(0)],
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
    script.submit_and_wait(&objects);
    let observed = script.storage(64);
    read_back(
        &mut script,
        &objects,
        (texture, [0, 0, 0, 2, 1, 1]),
        storage + 0x8000,
        observed,
    );
    let finished = run(&script);
    assert_eq!(
        finished.bytes(observed, 8),
        [STORED, CLEARED].map(u32::to_le_bytes).concat()
    );
}

/// The CPU reads the blocks a copy between two layers of an ASTC texture wrote, when the copy is
/// the texture's first use.
#[test]
#[ignore = "requires headless Vulkan"]
fn cpu_reads_see_a_first_copy_between_astc_layers() {
    use super::texels::{TARGET_2D_ARRAY, texture_at_offset};
    const ASTC_8X8_SRGB: u64 = 0x8e;
    const STORAGE_BYTES: usize = 0x2000;
    /// A void-extent block, which carries an explicit colour.
    const BLOCK: [u8; 16] = [
        0xfc, 0xfd, 255, 255, 255, 255, 255, 255, 1, 1, 0, 0, 0, 0, 255, 255,
    ];
    const LAYER_BLOCKS: usize = 4;
    /// The blocks of a GOB, which holds the first layer.
    const FILLED_BLOCKS: usize = 0x200 / BLOCK.len();
    let mut script = Script::default();
    let objects = script.device();
    let flags = CPU_UNCACHED | GPU_CACHED;
    let (pool, storage) = script.pool(objects.device, flags, STORAGE_BYTES as u64);
    let texture = texture_at_offset(
        &mut script,
        &objects,
        (pool, 0),
        (TARGET_2D_ARRAY, ASTC_8X8_SRGB, [16, 16, 2]),
        (0, 0),
    );
    script.data(storage, &BLOCK.repeat(FILLED_BLOCKS));
    let [first, second] = [0u32, 1].map(|layer| {
        let region = script.object();
        let words = [0, 0, layer, 16, 16, 1];
        script.data(region, &words.map(u32::to_le_bytes).concat());
        Address(region)
    });
    script.call(
        "nvnCommandBufferCopyTextureToTexture",
        &[
            Address(objects.command_buffer),
            Address(texture),
            Value(0),
            first,
            Address(texture),
            Value(0),
            second,
            Value(0),
        ],
    );
    script.submit_and_wait(&objects);
    let read = script.storage(STORAGE_BYTES as u64);
    script.copy_words(storage, read, STORAGE_BYTES as u64 / 8);
    let finished = run(&script);
    let blocks = finished.bytes(read, STORAGE_BYTES);
    let written = blocks.chunks(BLOCK.len()).filter(|block| **block == BLOCK);
    assert_eq!(written.count(), FILLED_BLOCKS + LAYER_BLOCKS);
}

/// Pitched writes of GPU-produced ASTC blocks survive an image copy and a packed readback.
/// A partial copy preserves the other blocks in its destination tiles.
#[test]
#[ignore = "requires headless Vulkan"]
fn astc_buffer_copies_keep_original_blocks_across_image_writes() {
    use super::texels::texture_at_offset;
    const ASTC_8X8_SRGB: u64 = 0x8e;
    const ROW: usize = 48;
    const SLICE: usize = 3 * ROW;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let shape = (4, ASTC_8X8_SRGB, [16, 16, 3]);
    let source = Address(texture_at_offset(
        &mut script,
        &objects,
        (pool, 0),
        shape,
        (0, 0),
    ));
    let destination = Address(texture_at_offset(
        &mut script,
        &objects,
        (pool, 0x4000),
        shape,
        (0, 0),
    ));
    let mut input = [0x55; SLICE * 2];
    let mut expected = [0u8; 3 * 64];
    for layer in 0..2 {
        for y in 0..2 {
            for x in 0..2 {
                let start = layer * SLICE + y * ROW + x * 16;
                let color = (layer * 4 + y * 2 + x + 1) as u8;
                // A void-extent ASTC block carries an explicit RGBA16 color.
                input[start..start + 16].copy_from_slice(&[
                    0xfc, 0xfd, 255, 255, 255, 255, 255, 255, color, color, 0, 0, 0, 0, 255, 255,
                ]);
                if x == 0 {
                    let dst = layer * 64 + y * 32 + 16;
                    expected[dst..dst + 16].copy_from_slice(&input[start..start + 16]);
                }
            }
        }
    }
    let buffer = Address(objects.command_buffer);
    let input_address = storage + 0x8000;
    let output = storage + 0xa000;
    script.data(input_address, &input);
    let region = |script: &mut Script, words: [u32; 6]| {
        let location = script.object();
        script.data(location, &words.map(u32::to_le_bytes).concat());
        Address(location)
    };
    let upload = region(&mut script, [0, 0, 1, 16, 16, 2]);
    let left = region(&mut script, [0, 0, 1, 8, 16, 2]);
    let right = region(&mut script, [8, 0, 0, 8, 16, 2]);
    let whole = region(&mut script, [0, 0, 0, 16, 16, 3]);
    script
        .call(
            "nvnCommandBufferClearBuffer",
            &[
                buffer,
                Address(input_address + SLICE as u64 + 8),
                Value(4),
                Value(0x8765_4321),
            ],
        )
        .call(
            "nvnCommandBufferSetCopyRowStride",
            &[buffer, Value(ROW as u64)],
        )
        .call(
            "nvnCommandBufferSetCopyImageStride",
            &[buffer, Value(SLICE as u64)],
        )
        .call(
            "nvnCommandBufferCopyBufferToTexture",
            &[
                buffer,
                Address(input_address),
                source,
                Value(0),
                upload,
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferCopyTextureToTexture",
            &[
                buffer,
                source,
                Value(0),
                left,
                destination,
                Value(0),
                right,
                Value(0),
            ],
        )
        .call("nvnCommandBufferSetCopyRowStride", &[buffer, Value(0)])
        .call("nvnCommandBufferSetCopyImageStride", &[buffer, Value(0)])
        .call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                buffer,
                destination,
                Value(0),
                whole,
                Address(output),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    let observed = script.object();
    for offset in (0..expected.len() as u64).step_by(8) {
        script.observe(output + offset, observed + offset);
    }
    expected[88..92].copy_from_slice(&0x8765_4321u32.to_le_bytes());
    assert_eq!(run(&script).bytes(observed, expected.len()), expected);
}

/// The first uploads of a submission keep their bytes when later ones stage more than the staging
/// holds: no upload overwrites staged bytes that a copy before it has yet to read. Only a device
/// whose pools are resident buffers stages these uploads; one that imports guest memory copies
/// from the import.
#[test]
#[ignore = "requires headless Vulkan"]
fn uploads_past_the_staging_limit_keep_their_bytes() {
    /// The side of the texture, whose RGBA8 texels take 4 MiB.
    const SIDE: u32 = 1024;
    /// 288 MiB of uploads.
    const UPLOADS: u64 = 72;
    /// The uploads whose first texel is read back, 64 MiB of them.
    const READ_BACK: u64 = 16;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_NO_ACCESS | GPU_CACHED, 0x80_0000);
    let (_, source) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x80_0000);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let texture = Address(texture_at(
        &mut script,
        &objects,
        pool,
        (
            TARGET_2D,
            FORMAT_RGBA8,
            [u64::from(SIDE), u64::from(SIDE), 1],
        ),
        (0, 0),
    ));
    let [whole, texel] = [[SIDE, SIDE], [1, 1]].map(|[width, height]| {
        let region = script.object();
        let words = [0, 0, 0, width, height, 1].map(u32::to_le_bytes);
        script.data(region, &words.concat());
        Address(region)
    });
    let buffer = Address(objects.command_buffer);
    let first_texel = |upload: u64| 0x0101_0101 + upload as u32;
    for upload in 0..UPLOADS {
        let bytes = source + upload * 0x100;
        script.data(bytes, &first_texel(upload).to_le_bytes()).call(
            "nvnCommandBufferCopyBufferToTexture",
            &[buffer, Address(bytes), texture, Value(0), whole, Value(0)],
        );
        if upload < READ_BACK {
            let read = Address(output + upload * 4);
            script.call(
                "nvnCommandBufferCopyTextureToBuffer",
                &[buffer, texture, Value(0), texel, read, Value(0)],
            );
        }
    }
    script.submit_and_wait(&objects);
    let observed = script.object();
    for offset in (0..READ_BACK * 4).step_by(8) {
        script.observe(output + offset, observed + offset);
    }
    let finished = run(&script);
    let expected: Vec<_> = (0..READ_BACK)
        .flat_map(|upload| first_texel(upload).to_le_bytes())
        .collect();
    assert_eq!(finished.bytes(observed, expected.len()), expected);
}
