//! Attachment subresources and planes through clears and fence-visible storage.
use super::{
    fixture::{Address, CPU_NO_ACCESS, CPU_UNCACHED, GPU_CACHED, Objects, Script, Value, run},
    state::{EXIT, MOV_ONE, MOV_ZERO, clear_depth, program_with_geometry},
    texels::{
        FORMAT_DEPTH32F, FORMAT_RGBA8, TARGET_2D, TARGET_2D_ARRAY, TARGET_3D, read_back, texture_at,
    },
};

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const RED_TEXEL: [u8; 4] = [255, 0, 0, 255];
const GREEN_TEXEL: [u8; 4] = [0, 255, 0, 255];

fn color_builder(script: &mut Script, device: u64, pool: u64) -> u64 {
    let builder = script.object();
    let address = Address(builder);
    script
        .call("nvnTextureBuilderSetDefaults", &[address])
        .call("nvnTextureBuilderSetDevice", &[address, Address(device)])
        .call("nvnTextureBuilderSetSize2D", &[address, Value(4), Value(4)])
        .call(
            "nvnTextureBuilderSetFormat",
            &[address, Value(FORMAT_RGBA8)],
        )
        .call(
            "nvnTextureBuilderSetStorage",
            &[address, Address(pool), Value(0)],
        );
    builder
}

/// Reads one texel of a selected mip/layer, at depth slice `slice`, into a linear buffer.
fn read_texel(
    script: &mut Script,
    buffer: u64,
    (texture, view): (u64, u64),
    slice: u32,
    output: u64,
) {
    let region = script.object();
    script.data(
        region,
        &[0u32, 0, slice, 1, 1, 1].map(u32::to_le_bytes).concat(),
    );
    script.call(
        "nvnCommandBufferCopyTextureToBuffer",
        &[
            Address(buffer),
            Address(texture),
            Address(view),
            Address(region),
            Address(output),
            Value(0),
        ],
    );
}

#[test]
#[ignore = "requires headless Vulkan"]
fn target_clears_select_one_mip_from_default_and_ranged_views() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let builder = Address(color_builder(&mut script, objects.device, pool));
    let texture = script.object();
    let view = script.object();
    let colors = script.object();
    let views = script.object();
    let color = script.object();
    script.pointer(colors, texture).pointer(views, view);
    script.data(color, &RED.map(f32::to_le_bytes).concat());
    let green = script.object();
    script.data(green, &GREEN.map(f32::to_le_bytes).concat());
    script
        .call("nvnTextureBuilderSetLevels", &[builder, Value(3)])
        .call("nvnTextureInitialize", &[Address(texture), builder])
        .call("nvnTextureViewSetDefaults", &[Address(view)]);
    let buffer = Address(objects.command_buffer);
    for (selected, value) in [(Value(0), color), (Address(views), green)] {
        script
            .call(
                "nvnTextureViewSetLevels",
                &[Address(view), Value(1), Value(2)],
            )
            .call(
                "nvnCommandBufferSetRenderTargets",
                &[
                    buffer,
                    Value(1),
                    Address(colors),
                    selected,
                    Value(0),
                    Value(0),
                ],
            )
            .call(
                "nvnCommandBufferSetScissor",
                &[buffer, Value(0), Value(0), Value(1), Value(1)],
            )
            .call(
                "nvnCommandBufferClearColor",
                &[buffer, Value(0), Address(value), Value(0xf)],
            );
    }
    for level in 0..3 {
        script.call(
            "nvnTextureViewSetLevels",
            &[Address(view), Value(level), Value(1)],
        );
        read_texel(
            &mut script,
            objects.command_buffer,
            (texture, view),
            0,
            output + level * 8,
        );
    }
    script.submit_and_wait(&objects);
    let observed = script.object();
    for offset in [0, 8, 16] {
        script.observe(output + offset, observed + offset);
    }
    let finished = run(&script);
    for (offset, expected) in [(0, RED_TEXEL), (8, GREEN_TEXEL), (16, [0; 4])] {
        assert_eq!(finished.bytes(observed + offset, 4), expected);
    }
}

/// A texture over one level of an earlier-placed texture's mip chain shows that level: a clear
/// through it reaches the chain's level, and the chain's other levels keep their bytes.
#[test]
#[ignore = "requires headless Vulkan"]
fn a_texture_over_a_mip_level_shares_the_level() {
    /// The guest offset of level 1 of a 4x4 RGBA8 block-linear chain: level 0 fills one GOB.
    const LEVEL_1: u64 = 512;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let builder = Address(color_builder(&mut script, objects.device, pool));
    let (level, chain, view) = (script.object(), script.object(), script.object());
    let colors = script.object();
    script.pointer(colors, level);
    let green = script.object();
    script.data(green, &GREEN.map(f32::to_le_bytes).concat());
    script
        .call("nvnTextureBuilderSetSize2D", &[builder, Value(2), Value(2)])
        .call(
            "nvnTextureBuilderSetStorage",
            &[builder, Address(pool), Value(LEVEL_1)],
        )
        .call("nvnTextureInitialize", &[Address(level), builder])
        .call("nvnTextureBuilderSetSize2D", &[builder, Value(4), Value(4)])
        .call("nvnTextureBuilderSetLevels", &[builder, Value(3)])
        .call(
            "nvnTextureBuilderSetStorage",
            &[builder, Address(pool), Value(0)],
        )
        .call("nvnTextureInitialize", &[Address(chain), builder])
        .call("nvnTextureViewSetDefaults", &[Address(view)]);
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                buffer,
                Value(1),
                Address(colors),
                Value(0),
                Value(0),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(green), Value(0xf)],
        );
    for level in 0..2 {
        script.call(
            "nvnTextureViewSetLevels",
            &[Address(view), Value(level), Value(1)],
        );
        read_texel(
            &mut script,
            objects.command_buffer,
            (chain, view),
            0,
            output + level * 8,
        );
    }
    script.submit_and_wait(&objects);
    let observed = script.object();
    for offset in [0, 8] {
        script.observe(output + offset, observed + offset);
    }
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 4), [0; 4]);
    assert_eq!(finished.bytes(observed + 8, 4), [0, 255, 0, 255]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn cube_target_clears_reach_only_the_selected_face() {
    // Cubemaps and cubemap arrays expose their faces as framebuffer layers.
    for (target, face) in [(8, 5), (9, 7)] {
        let mut script = Script::default();
        let objects = script.device();
        let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
        let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
        let builder = Address(color_builder(&mut script, objects.device, pool));
        let texture = script.object();
        let view = script.object();
        let colors = script.object();
        let views = script.object();
        let color = script.object();
        script.pointer(colors, texture).pointer(views, view);
        script.data(color, &GREEN.map(f32::to_le_bytes).concat());
        let buffer = Address(objects.command_buffer);
        script
            .call("nvnTextureBuilderSetTarget", &[builder, Value(target)])
            .call(
                "nvnTextureBuilderSetSize3D",
                &[builder, Value(1), Value(1), Value(12)],
            )
            .call("nvnTextureInitialize", &[Address(texture), builder])
            .call("nvnTextureViewSetDefaults", &[Address(view)])
            .call(
                "nvnTextureViewSetLayers",
                &[Address(view), Value(face), Value(1)],
            )
            .call(
                "nvnCommandBufferSetRenderTargets",
                &[
                    buffer,
                    Value(1),
                    Address(colors),
                    Address(views),
                    Value(0),
                    Value(0),
                ],
            )
            .call(
                "nvnCommandBufferSetScissor",
                &[buffer, Value(0), Value(0), Value(1), Value(1)],
            )
            .call(
                "nvnCommandBufferClearColor",
                &[buffer, Value(0), Address(color), Value(0xf)],
            );
        read_texel(
            &mut script,
            objects.command_buffer,
            (texture, view),
            0,
            output,
        );
        script.call(
            "nvnTextureViewSetLayers",
            &[Address(view), Value(0), Value(1)],
        );
        read_texel(
            &mut script,
            objects.command_buffer,
            (texture, view),
            0,
            output + 8,
        );
        script.submit_and_wait(&objects);
        let observed = script.object();
        script
            .observe(output, observed)
            .observe(output + 8, observed + 8);
        let finished = run(&script);
        assert_eq!(finished.bytes(observed, 4), [0, 255, 0, 255]);
        assert_eq!(finished.bytes(observed + 8, 4), [0; 4]);
    }
}

#[test]
#[ignore = "requires headless Vulkan"]
fn volume_target_clears_reach_only_the_selected_slice() {
    let mut script = Script::default();
    let objects = script.device();
    let (pool, storage) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let builder = Address(color_builder(&mut script, objects.device, pool));
    let texture = script.object();
    let view = script.object();
    let colors = script.object();
    let views = script.object();
    let color = script.object();
    script.pointer(colors, texture).pointer(views, view);
    script.data(color, &GREEN.map(f32::to_le_bytes).concat());
    let buffer = Address(objects.command_buffer);
    script
        .call("nvnTextureBuilderSetTarget", &[builder, Value(2)])
        .call(
            "nvnTextureBuilderSetSize3D",
            &[builder, Value(4), Value(4), Value(4)],
        )
        .call("nvnTextureInitialize", &[Address(texture), builder])
        .call("nvnTextureViewSetDefaults", &[Address(view)])
        .call(
            "nvnTextureViewSetLayers",
            &[Address(view), Value(2), Value(1)],
        )
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                buffer,
                Value(1),
                Address(colors),
                Address(views),
                Value(0),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferSetScissor",
            &[buffer, Value(0), Value(0), Value(1), Value(1)],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(color), Value(0xf)],
        )
        .call("nvnTextureViewSetDefaults", &[Address(view)]);
    for slice in [2, 1] {
        read_texel(
            &mut script,
            objects.command_buffer,
            (texture, view),
            slice,
            output + u64::from(slice) * 8,
        );
    }
    script.submit_and_wait(&objects);
    let observed = script.object();
    // A four-by-four RGBA8 volume stores one 512-byte GOB per depth slice.
    script
        .observe(output + 16, observed)
        .observe(output + 8, observed + 8)
        .observe(storage + 2 * 512, observed + 16)
        .observe(storage + 512, observed + 24);
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 4), GREEN_TEXEL);
    assert_eq!(finished.bytes(observed + 8, 4), [0; 4]);
    assert_eq!(finished.bytes(observed + 16, 4), GREEN_TEXEL);
    assert_eq!(finished.bytes(observed + 24, 4), [0; 4]);
}

#[test]
#[ignore = "requires headless Vulkan"]
fn bgr565_renders_and_clears_as_target() {
    const FORMAT_BGR565: u64 = 0x95;
    let mut script = Script::default();
    let objects = script.device();
    let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let builder = Address(color_builder(&mut script, objects.device, pool));
    let texture = script.object();
    let colors = script.object();
    let red = script.object();
    let green = script.object();
    let region = script.object();
    script.pointer(colors, texture);
    script.data(red, &RED.map(f32::to_le_bytes).concat());
    script.data(green, &GREEN.map(f32::to_le_bytes).concat());
    script.data(
        region,
        &[0u32, 0, 0, 1, 1, 1].map(u32::to_le_bytes).concat(),
    );
    let buffer = Address(objects.command_buffer);
    script
        .call(
            "nvnTextureBuilderSetFormat",
            &[builder, Value(FORMAT_BGR565)],
        )
        .call("nvnTextureInitialize", &[Address(texture), builder])
        .call(
            "nvnCommandBufferSetRenderTargets",
            &[
                buffer,
                Value(1),
                Address(colors),
                Value(0),
                Value(0),
                Value(0),
            ],
        )
        .call(
            "nvnCommandBufferClearColor",
            &[buffer, Value(0), Address(red), Value(0xf)],
        );
    read_texel(&mut script, objects.command_buffer, (texture, 0), 0, output);
    script.call(
        "nvnCommandBufferClearTexture",
        &[
            buffer,
            Address(texture),
            Value(0),
            Address(region),
            Address(green),
            Value(0xf),
        ],
    );
    read_texel(
        &mut script,
        objects.command_buffer,
        (texture, 0),
        0,
        output + 8,
    );
    script.submit_and_wait(&objects);
    let observed = script.object();
    script
        .observe(output, observed)
        .observe(output + 8, observed + 8);
    let finished = run(&script);
    assert_eq!(finished.bytes(observed, 2), &[0x00, 0xf8]);
    assert_eq!(finished.bytes(observed + 8, 2), &[0xe0, 0x07]);
}

/// Binds color target `color`, whose pointer the script holds there, and depth target `depth`,
/// each with its default view.
fn set_targets(script: &mut Script, objects: &Objects, color: u64, depth: Option<u64>) {
    script.call(
        "nvnCommandBufferSetRenderTargets",
        &[
            Address(objects.command_buffer),
            Value(1),
            Address(color),
            Value(0),
            depth.map_or(Value(0), Address),
            Value(0),
        ],
    );
}

/// A target that stays bound while the GPU writes another texture over the same storage gives its
/// next write to a buffer copy: here in storage without CPU access, with the bound texture placed
/// before the other one and after it.
#[test]
#[ignore = "requires headless Vulkan"]
fn copies_read_a_bound_targets_write_after_another_texture() {
    const SIZES: [[u64; 2]; 2] = [[64, 64], [128, 32]];
    for bound in [0, 1] {
        let mut script = Script::default();
        let objects = script.device();
        let (pool, storage) = script.pool(objects.device, CPU_NO_ACCESS | GPU_CACHED, 0x10000);
        let (_, copied) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
        let textures = SIZES.map(|[width, height]| {
            let layout = (TARGET_2D, FORMAT_RGBA8, [width, height, 1]);
            texture_at(&mut script, &objects, pool, layout, (0, 0))
        });
        let (colors, red) = (script.object(), script.object());
        script.pointer(colors, textures[bound]);
        script.data(red, &RED.map(f32::to_le_bytes).concat());
        set_targets(&mut script, &objects, colors, None);
        let buffer = Address(objects.command_buffer);
        let zero = Value(0);
        let [width, height] = SIZES[bound];
        script.call(
            "nvnCommandBufferSetScissor",
            &[buffer, zero, zero, Value(width), Value(height)],
        );
        let clear_bound = |script: &mut Script| {
            script.call(
                "nvnCommandBufferClearColor",
                &[buffer, zero, Address(red), Value(0xf)],
            );
        };
        clear_bound(&mut script);
        let other = 1 - bound;
        super::clear_texels_to(
            &mut script,
            &objects,
            textures[other],
            SIZES[other].map(|side| side as u32),
            GREEN,
        );
        clear_bound(&mut script);
        super::copy(&mut script, &objects, storage, copied, 4);
        script.submit_and_wait(&objects);
        let observed = script.storage(8);
        script.observe(copied, observed);
        assert_eq!(run(&script).bytes(observed, 4), RED_TEXEL, "bound {bound}");
    }
}

/// Clears of a layered target reach each of its layers, also beside a target with fewer, and a
/// geometry shader reaches the layer it selects, not the first one.
#[test]
#[ignore = "requires headless Vulkan"]
fn layered_targets_take_clears_and_draws_in_every_layer() {
    const LAYERS: u64 = 4;
    const BLUE_COMPONENT: u64 = 1 << 2;
    const MAGENTA_TEXEL: [u8; 4] = [255, 0, 255, 255];
    /// Emits a point at the viewport's center in the layer numbered as its primitive.
    const POINT_IN_ITS_LAYER: [u64; 9] = [
        0xefd8_0000_0607_ff04, // ald r4, a[primitive id]
        0xeff0_0000_0647_ff04, // ast a[layer], r4
        MOV_ZERO,
        MOV_ZERO | 1,
        MOV_ZERO | 2,
        MOV_ONE | 3,
        0xeff1_8000_0707_ff00, // ast.128 a[position], r0
        0xf6e0_0080_0007_ffff, // out.emit rz, rz, 0
        EXIT,
    ];
    for (target, beside_one_layer) in [
        (TARGET_3D, false),
        (TARGET_2D_ARRAY, false),
        (TARGET_3D, true),
    ] {
        let mut script = Script::default();
        let objects = script.device();
        let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
        let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
        let texture = texture_at(
            &mut script,
            &objects,
            pool,
            (target, FORMAT_RGBA8, [4, 4, LAYERS]),
            (0, 0),
        );
        let (colors, red, blue) = (script.object(), script.object(), script.object());
        script.pointer(colors, texture);
        script.data(red, &RED.map(f32::to_le_bytes).concat());
        script.data(
            blue,
            &[0.0f32, 0.0, 1.0, 0.0].map(f32::to_le_bytes).concat(),
        );
        let buffer = Address(objects.command_buffer);
        let zero = Value(0);
        let depth = beside_one_layer.then(|| {
            let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
            let layout = (TARGET_2D, FORMAT_DEPTH32F, [4, 4, 1]);
            texture_at(&mut script, &objects, pool, layout, (0, 0))
        });
        set_targets(&mut script, &objects, colors, depth);
        script
            .call(
                "nvnCommandBufferSetScissor",
                &[buffer, zero, zero, Value(4), Value(4)],
            )
            .call(
                "nvnCommandBufferClearColor",
                &[buffer, zero, Address(red), Value(0xf)],
            )
            .call(
                "nvnCommandBufferClearColor",
                &[buffer, zero, Address(blue), Value(BLUE_COMPONENT)],
            )
            .call(
                "nvnCommandBufferSetViewport",
                &[buffer, zero, zero, Value(1), Value(1)],
            );
        set_targets(&mut script, &objects, colors, None);
        program_with_geometry(
            &mut script,
            &objects,
            &POINT_IN_ITS_LAYER,
            &[MOV_ZERO, MOV_ONE | 1, MOV_ZERO | 2, MOV_ONE | 3, EXIT],
        );
        script.call(
            "nvnCommandBufferDrawArrays",
            &[buffer, zero, zero, Value(LAYERS)],
        );
        let observed = script.storage(32);
        read_back(
            &mut script,
            &objects,
            (texture, [0, 0, 0, 2, 1, LAYERS as u32]),
            output,
            observed,
        );
        let finished = run(&script);
        assert_eq!(
            finished.bytes(observed, 32),
            [GREEN_TEXEL, MAGENTA_TEXEL]
                .concat()
                .repeat(LAYERS as usize),
            "target {target}, beside a target of one layer: {beside_one_layer}"
        );
    }

    let mut script = Script::default();
    let objects = script.device();
    let [color, depth] = [
        (TARGET_2D, FORMAT_RGBA8, [4, 4, 1]),
        (TARGET_2D_ARRAY, FORMAT_DEPTH32F, [4, 4, LAYERS]),
    ]
    .map(|layout| {
        let (pool, _) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x10000);
        texture_at(&mut script, &objects, pool, layout, (0, 0))
    });
    let (_, output) = script.pool(objects.device, CPU_UNCACHED | GPU_CACHED, 0x1000);
    let colors = script.object();
    script.pointer(colors, color);
    set_targets(&mut script, &objects, colors, Some(depth));
    clear_depth(&mut script, &objects, 0.25);
    let observed = script.storage(32);
    let texels = (depth, [0, 0, 0, 2, 1, LAYERS as u32]);
    read_back(&mut script, &objects, texels, output, observed);
    let finished = run(&script);
    assert_eq!(
        finished.bytes(observed, 32),
        0.25f32.to_le_bytes().repeat(2 * LAYERS as usize),
        "depth beside a color target of one layer"
    );
}
