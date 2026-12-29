//! Storage class replies, retained texture classes and class-dependent storage alignment.
use super::fixture::{
    Address, CPU_UNCACHED, GPU_CACHED, Objects, Release, Script, Value, halts, run,
};

fn builder(script: &mut Script, objects: &Objects, pool: u64) -> u64 {
    let builder = script.object();
    script
        .call("nvnTextureBuilderSetDefaults", &[Address(builder)])
        .call(
            "nvnTextureBuilderSetDevice",
            &[Address(builder), Address(objects.device)],
        )
        .call(
            "nvnTextureBuilderSetSize2D",
            &[Address(builder), Value(4), Value(4)],
        )
        .call("nvnTextureBuilderSetFormat", &[Address(builder), Value(37)])
        .call(
            "nvnTextureBuilderSetStorage",
            &[Address(builder), Address(pool), Value(0)],
        );
    builder
}

#[test]
#[ignore = "requires headless Vulkan"]
fn overdeclared_levels_allow_access_to_the_last_native_mip() {
    const RGBA8_SRGB: u64 = 56;
    const IMAGE: u64 = 1 << 2;
    const COMPRESSIBLE: u64 = 1 << 3;
    const DECLARED_LEVELS: u64 = 15;
    const LAST_MIP: u64 = 6;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x20000);
    let builder = Address(builder(&mut script, &objects, pool));
    let texture = Address(script.object());
    let view = Address(script.object());
    let region = script.object();
    let color = script.object();
    let levels = script.object();
    let observed = script.object();
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let buffer = Address(objects.command_buffer);
    script
        .data(
            region,
            &[0u32, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat(),
        )
        .data(
            color,
            &[0.0f32, 1.0, 0.0, 1.0].map(f32::to_le_bytes).concat(),
        )
        .call(
            "nvnTextureBuilderSetSize2D",
            &[builder, Value(48), Value(96)],
        )
        .call("nvnTextureBuilderSetFormat", &[builder, Value(RGBA8_SRGB)])
        .call(
            "nvnTextureBuilderSetFlags",
            &[builder, Value(IMAGE | COMPRESSIBLE)],
        )
        .call(
            "nvnTextureBuilderSetLevels",
            &[builder, Value(DECLARED_LEVELS)],
        )
        .call("nvnTextureInitialize", &[texture, builder])
        .call_with("nvnTextureGetLevels", &[texture], &[], Some(levels))
        .call("nvnTextureViewSetDefaults", &[view])
        .call(
            "nvnTextureViewSetLevels",
            &[view, Value(LAST_MIP), Value(1)],
        )
        .call(
            "nvnCommandBufferClearTexture",
            &[
                buffer,
                texture,
                view,
                Address(region),
                Address(color),
                Value(0xf),
            ],
        )
        .call(
            "nvnCommandBufferCopyTextureToBuffer",
            &[
                buffer,
                texture,
                view,
                Address(region),
                Address(output),
                Value(0),
            ],
        );
    script.submit_and_wait(&objects);
    script.observe(output, observed);
    let finished = run(&script);
    assert_eq!(finished.u64(levels), DECLARED_LEVELS);
    assert_eq!(finished.bytes(observed, 4), &[0, 255, 0, 255]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn compressible_texture_retains_its_initialized_class() {
    let mut script = Script::release_7_3_2();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let builder = Address(builder(&mut script, &objects, pool));
    let results = script.object();
    for (index, flags) in [8, 0, 0x10].into_iter().enumerate() {
        let texture = Address(script.object());
        let result = results + index as u64 * 24;
        script
            .call("nvnTextureBuilderSetFlags", &[builder, Value(flags)])
            .call("nvnTextureBuilderSetStride", &[builder, Value(16)])
            .call_with(
                "nvnTextureBuilderGetStorageClass",
                &[builder],
                &[],
                Some(result),
            )
            .call_with(
                "nvnTextureInitialize",
                &[texture, builder],
                &[],
                Some(result + 8),
            )
            .call("nvnTextureBuilderSetFlags", &[builder, Value(flags ^ 8)])
            .call_with(
                "nvnTextureGetStorageClass",
                &[texture],
                &[],
                Some(result + 16),
            );
    }
    let finished = run(&script);
    for (index, class) in [0x1db, 0x1fe, 0x100].into_iter().enumerate() {
        let result = results + index as u64 * 24;
        assert_eq!(finished.u64(result), class);
        assert_eq!(finished.u64(result + 8), 1);
        assert_eq!(finished.u64(result + 16), class);
    }
}

#[test]
#[ignore = "requires headless Vulkan"]
fn format_79_has_a_generic_storage_class() {
    let mut script = Script::release_7_3_2();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let builder = Address(builder(&mut script, &objects, pool));
    let results = script.object();
    script.call("nvnTextureBuilderSetFormat", &[builder, Value(79)]);
    for (index, flags) in [0, 8].into_iter().enumerate() {
        script
            .call("nvnTextureBuilderSetFlags", &[builder, Value(flags)])
            .call_with(
                "nvnTextureBuilderGetStorageClass",
                &[builder],
                &[],
                Some(results + index as u64 * 8),
            );
    }
    let finished = run(&script);
    assert_eq!(finished.u64(results), 0x1fe);
    assert_eq!(finished.u64(results + 8), 0x1fe);
}

/// A compressible request for a four-byte format the driver does not compress (BGRX8)
/// answers the generic class.
#[test]
#[ignore = "requires headless Vulkan"]
fn compressible_requests_follow_the_format_not_its_size() {
    const BGRX8: u64 = 152;
    let mut script = Script::release_7_3_2();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let builder = Address(builder(&mut script, &objects, pool));
    let result = script.object();
    script
        .call("nvnTextureBuilderSetFormat", &[builder, Value(BGRX8)])
        .call("nvnTextureBuilderSetFlags", &[builder, Value(8)])
        .call_with(
            "nvnTextureBuilderGetStorageClass",
            &[builder],
            &[],
            Some(result),
        );
    let finished = run(&script);
    assert_eq!(finished.u64(result), 0x1fe);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn compression_rounds_texture_storage_to_device_alignment() {
    for release in [
        Release::V4_4_1,
        Release::V4_5_0,
        Release::V5_4_150,
        Release::V5_4_151,
        Release::V7_3_2,
        Release::V8_2_0,
        Release::V10_4_1,
        Release::V11_4_0,
        Release::V11_4_3,
        Release::V12_3_1,
        Release::V13_3_5,
        Release::V13_3_9,
    ] {
        check_compressed_storage(release);
    }
}

fn check_compressed_storage(release: Release) {
    const GUARD: [u8; 16] = [u8::MAX; 16];
    const RESULT_BYTES: u64 = 40;
    let mut script = Script::with_release(release);
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let builder = Address(builder(&mut script, &objects, pool));
    let results = script.object();
    let textures = [script.object(), script.object()];
    let guards = textures.map(|texture| texture + u64::from(release.texture_extent()));
    for (index, (texture, flags)) in textures.into_iter().zip([0, 8]).enumerate() {
        let result = results + index as u64 * RESULT_BYTES;
        script
            .data(guards[index], &GUARD)
            .call("nvnTextureBuilderSetFlags", &[builder, Value(flags)])
            .call_with(
                "nvnTextureBuilderGetStorageAlignment",
                &[builder],
                &[],
                Some(result),
            )
            .call_with(
                "nvnTextureBuilderGetStorageSize",
                &[builder],
                &[],
                Some(result + 8),
            )
            .call_with(
                "nvnTextureInitialize",
                &[Address(texture), builder],
                &[],
                Some(result + 16),
            )
            .call_with(
                "nvnTextureGetStorageSize",
                &[Address(texture)],
                &[],
                Some(result + 24),
            )
            .call_with(
                "nvnTextureGetStorageClass",
                &[Address(texture)],
                &[],
                Some(result + 32),
            );
    }
    let finished = run(&script);
    let plain_size = finished.u64(results + 8);
    assert_eq!(finished.u64(results), 0x200);
    assert_eq!(finished.u64(results + 16), 1);
    assert_eq!(finished.u64(results + 24), plain_size);
    assert_eq!(finished.u64(results + 32), 0x1fe);
    assert!(plain_size > 0 && plain_size < 0x10000);
    let compressed_size = plain_size.next_multiple_of(0x10000);
    let compressed = results + RESULT_BYTES;
    assert_eq!(finished.u64(compressed), 0x10000);
    assert_eq!(finished.u64(compressed + 8), compressed_size);
    assert_eq!(finished.u64(compressed + 16), 1);
    assert_eq!(finished.u64(compressed + 24), compressed_size);
    assert_eq!(finished.u64(compressed + 32), 0x1db);
    for guard in guards {
        assert_eq!(finished.bytes(guard, GUARD.len()), GUARD.as_slice());
    }
}

#[test]
#[ignore = "requires headless Vulkan"]
fn builder_raw_storage_class_matches_texture_rules() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let texture_builder = Address(builder(&mut script, &objects, pool));
    let results = script.object();
    let cases = [
        (37, 0, 2),
        (37, 0x10, 1),
        (0x31, 0, 3),
        (0x33, 0, 4),
        (0x36, 0, 5),
    ];
    for (index, &(format, flags, _)) in cases.iter().enumerate() {
        let texture = Address(script.object());
        let result = results + index as u64 * 16;
        script
            .call(
                "nvnTextureBuilderSetFormat",
                &[texture_builder, Value(format)],
            )
            .call(
                "nvnTextureBuilderSetFlags",
                &[texture_builder, Value(flags)],
            )
            .call_with(
                "nvnTextureBuilderGetRawStorageClass",
                &[texture_builder],
                &[],
                Some(result),
            )
            .call("nvnTextureInitialize", &[texture, texture_builder])
            .call_with(
                "nvnTextureGetRawStorageClass",
                &[texture],
                &[],
                Some(result + 8),
            );
    }
    let finished = run(&script);
    for (index, &(format, flags, expected)) in cases.iter().enumerate() {
        let result = results + index as u64 * 16;
        assert_eq!(
            finished.u64(result),
            expected,
            "format {format} flags {flags:#x}"
        );
        assert_eq!(
            finished.u64(result + 8),
            expected,
            "format {format} flags {flags:#x}"
        );
    }

    let mut switch2 = Script::api_231();
    let objects2 = switch2.device();
    let (pool2, _) = switch2.pool(objects2.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let builder2 = Address(builder(&mut switch2, &objects2, pool2));
    switch2.call("nvnTextureBuilderGetRawStorageClass", &[builder2]);
    assert!(halts(&switch2));
}

#[test]
#[ignore = "requires headless Vulkan"]
fn zcull_storage_size_follows_gm20b_depth_and_stencil_rules() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x80_0000);
    let texture_builder = Address(builder(&mut script, &objects, pool));
    let results = script.object();
    let cases = [
        // D32F 1280x720 -> (40 * 23 = 920 aliquots) * 0x20 + 0xe0 = 29664
        (0x34, 1280, 720, 1, 0, 29_664),
        // STENCIL8 64x64 without ZCULL_SUPPORT_STENCIL -> 0; with flag -> 4 * 0x20 + 0xe0 = 352
        (0x31, 64, 64, 1, 0, 0),
        (0x31, 64, 64, 1, 0x400, 352),
        // RGBA8 color format -> 0
        (37, 64, 64, 1, 0, 0),
    ];
    for (index, &(format, width, height, depth, flags, _)) in cases.iter().enumerate() {
        let texture = Address(script.object());
        let result = results + index as u64 * 16;
        script
            .call(
                "nvnTextureBuilderSetSize3D",
                &[texture_builder, Value(width), Value(height), Value(depth)],
            )
            .call(
                "nvnTextureBuilderSetFormat",
                &[texture_builder, Value(format)],
            )
            .call(
                "nvnTextureBuilderSetFlags",
                &[texture_builder, Value(flags)],
            )
            .call_with(
                "nvnTextureBuilderGetZCullStorageSize",
                &[texture_builder],
                &[],
                Some(result),
            )
            .call("nvnTextureInitialize", &[texture, texture_builder])
            .call_with(
                "nvnTextureGetZCullStorageSize",
                &[texture],
                &[],
                Some(result + 8),
            );
    }
    let finished = run(&script);
    for (index, &(format, _, _, _, flags, expected)) in cases.iter().enumerate() {
        let result = results + index as u64 * 16;
        assert_eq!(
            finished.u64(result),
            expected,
            "builder format {format:#x} flags {flags:#x}"
        );
        assert_eq!(
            finished.u64(result + 8),
            expected,
            "texture format {format:#x} flags {flags:#x}"
        );
    }
}
