#[path = "../common/mod.rs"]
mod common;
#[path = "../common/counter.rs"]
mod counter;
use crate::test_support;
#[path = "../common/gal.rs"]
mod gal;
use crate::*;
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use jinnxd_vulkan::{Device, Instance, graphics::*};
struct Effects;
impl ThreedEffects for Effects {
    type CounterView = counter::View;
    fn method(
        &mut self,
        _: u32,
        _: u32,
        _: &RegisterState,
        _: &mut GuestResources,
    ) -> Result<(), ThreedError> {
        Ok(())
    }
    fn conditional(
        &mut self,
        _: u64,
        condition: u32,
        _: &mut GuestResources,
    ) -> Result<bool, ThreedError> {
        assert_eq!(condition, 1, "fixture always renders");
        Ok(true)
    }
    fn counter_report(
        &mut self,
        _: CounterKind,
        _: u64,
        _: crate::report_semaphore::Structure,
        _: u64,
        _: f32,
    ) -> Result<jinnxd_vulkan::gal::CounterEvent<counter::View>, ThreedError> {
        unreachable!("fixture does not issue counter reports")
    }
    fn timestamp(&self) -> u64 {
        0
    }
    fn architecture(&self) -> crate::GpuArchitecture {
        crate::GpuArchitecture::Maxwell
    }
}
const ALIGN: u64 = 65536;
/// A 4 by 4 linear RGBA8 target at GPU address `3 * ALIGN`.
fn target_info() -> TextureInfo {
    TextureInfo {
        gpu_address: 3 * ALIGN,
        width: 4,
        height: 4,
        depth_or_layers: 1,
        levels: 1,
        samples_in_x: 1,
        samples_in_y: 1,
        stride: 16,
        is_linear: true,
        gob_blocks_y: 1,
        gob_blocks_z: 1,
        gob_blocks_tile_x: 1,
        gob: jinnxd_texture::GobArrangement::Tegra,
        target: TextureTarget::Texture2D,
        format: color_format(0xd5),
        depth_stencil_mode: DepthStencilMode::Depth,
        swizzle: [
            SwizzleComponent::Red,
            SwizzleComponent::Green,
            SwizzleComponent::Blue,
            SwizzleComponent::Alpha,
        ],
        layer_stride: 0,
        invalid_format: None,
    }
}
/// A headless renderer and a 3D engine over guest memory mapped at GPU
/// addresses `ALIGN` to `4 * ALIGN`: the graphics fixture's vertex and
/// fragment programs at `ALIGN` and `ALIGN + 4096`, and a triangle covering
/// the viewport at `2 * ALIGN`.
struct Scene {
    instance: std::sync::Arc<Instance>,
    device: std::sync::Arc<Device>,
    native: gal::Native,
    resources: test_support::Resources,
    compiler: std::sync::Arc<jinnxd_vulkan::compute::ComputeCompiler>,
    engine: ThreedEngine,
    executor: ThreedExecutor,
}
impl Scene {
    fn new() -> Self {
        let instance = Instance::new(&[], true).unwrap();
        let (device, queue) = Device::headless(&instance).unwrap();
        let mut native = gal::Native::new(device.clone(), queue);
        let (memory, cpu) = common::process(5 * ALIGN / PAGE_SIZE);
        let owner = memory.retained_owner();
        let resources =
            test_support::Resources::new(native.take_producer(), owner.clone()).unwrap();
        for page in 1..=4 {
            resources
                .address_space()
                .lock()
                .unwrap()
                .map(
                    page * ALIGN,
                    cpu + (page - 1) * ALIGN,
                    ALIGN,
                    MappingKind::PITCH,
                )
                .unwrap();
        }
        let fixture: serde_json::Value = serde_json::from_str(
            include_str!("../../../../tests/fixtures/shader-graphics-spirv.jsonl")
                .lines()
                .next()
                .unwrap(),
        )
        .unwrap();
        for (key, offset) in [("vertex_words", 0u64), ("fragment_words", 4096)] {
            let bytes: Vec<_> = fixture["input"][key]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|word| {
                    u64::from_str_radix(word.as_str().unwrap(), 16)
                        .unwrap()
                        .to_le_bytes()
                })
                .collect();
            owner.cpu_view().write(cpu + offset, &bytes).unwrap();
        }
        let vertices: Vec<_> = [-1f32, -1., -0.5, 1., 3., -1., -0.5, 1., -1., 3., -0.5, 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        owner.cpu_view().write(cpu + ALIGN, &vertices).unwrap();
        let compiler = native.compiler.clone();
        Self {
            instance,
            device,
            native,
            resources,
            compiler,
            engine: ThreedEngine::new_initialized(crate::GpuArchitecture::Maxwell),
            executor: ThreedExecutor::default(),
        }
    }
    fn write(&mut self, methods: &[(u32, u32)]) {
        for &(offset, value) in methods {
            let mut effects = Effects;
            let mut backend =
                self.executor
                    .backend(self.resources.view(), &self.compiler, &mut effects);
            self.engine.write(offset, value, &mut backend).unwrap();
        }
    }
    /// Replaces the fixture's fragment program with Maxwell `code` behind a
    /// header that writes color target 0 from R0-R3; a zero scheduling word
    /// starts every group of three instructions.
    fn fragment_program(&mut self, code: &[u64]) {
        let mut words = vec![0; 10];
        words[0] = 5 << 10;
        words[9] = 15;
        for &word in code {
            if words.len() % 4 == 2 {
                words.push(0);
            }
            words.push(word);
        }
        let bytes: Vec<_> = words.into_iter().flat_map(u64::to_le_bytes).collect();
        let address = self
            .resources
            .address_space()
            .lock()
            .unwrap()
            .translate(ALIGN + 4096);
        let cpu = address.unwrap();
        self.resources.memory.cpu_view().write(cpu, &bytes).unwrap();
    }
    /// Replaces the triangle's vertices, four floats each.
    fn vertices(&mut self, vertices: &[f32; 12]) {
        let bytes: Vec<_> = vertices
            .iter()
            .copied()
            .flat_map(f32::to_le_bytes)
            .collect();
        let address = self
            .resources
            .address_space()
            .lock()
            .unwrap()
            .translate(2 * ALIGN);
        let cpu = address.unwrap();
        self.resources.memory.cpu_view().write(cpu, &bytes).unwrap();
    }
    /// The target's bytes as the guest reads them after the command buffer.
    fn read_target(&mut self) -> Vec<u8> {
        // Unbinding targets at the end of a command buffer marks them modified.
        self.executor
            .refresh_modified_textures(&mut self.resources.view())
            .unwrap();
        test_support::read_target(&self.resources, &target_info())
    }
    /// Releases the renderer in dependency order and checks that validation
    /// reported nothing.
    fn finish(self) {
        let log = self.instance.validation_log();
        let Self {
            instance,
            device,
            native,
            resources,
            compiler,
            engine,
            executor,
        } = self;
        drop((
            executor, engine, compiler, resources, native, device, instance,
        ));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
/// Program, vertex and draw state shared by the draws of these tests.
const DRAW_SETUP: [(u32, u32); 17] = [
    (0x124, 2),
    (0x1608, 0),
    (0x160c, ALIGN as u32),
    (0x2040, 1),
    (0x2044, 0),
    (0x2140, 1),
    (0x2144, 4096),
    (0x1c00, 16 | 1 << 12),
    (0x1c04, 0),
    (0x1c08, (2 * ALIGN) as u32),
    (0x1f00, 0),
    (0x1f04, (2 * ALIGN + 47) as u32),
    (0x1160, 1 << 21 | 7 << 27),
    (0xd74, 0),
    (0xd78, 3),
    (0x192c, 1),
    (0xd7c, 1),
];
/// Color target 0 at `target_info`, and viewport 0 covering it with depth
/// mapped to 0.25..0.75.
const TARGET: [(u32, u32); 18] = [
    (0x800, 0),
    (0x804, (3 * ALIGN) as u32),
    (0x808, 16),
    (0x80c, 4),
    (0x810, 0xd5),
    (0x814, 0x1000),
    (0x818, 1),
    (0x121c, 1),
    (0xa00, 2f32.to_bits()),
    (0xa04, 2f32.to_bits()),
    (0xa08, 0.5f32.to_bits()),
    (0xa0c, 2f32.to_bits()),
    (0xa10, 2f32.to_bits()),
    (0xa14, 0.5f32.to_bits()),
    (0xc00, 4 << 16),
    (0xc04, 4 << 16),
    (0xc08, 0),
    (0xc0c, 1f32.to_bits()),
];
/// Ends the current draw and begins a triangle list.
const DRAW: [(u32, u32); 2] = [(0x1618, 4), (0x1614, 0)];

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn guest_state_applies_stencil_depth_blend_and_flipped_scissor() {
    let mut scene = Scene::new();
    scene.write(&DRAW_SETUP);
    scene.write(&TARGET);
    scene.write(&[
        (0x1538, 1),
        (0x12cc, 2),
        (0x12e8, 2),
        (0x12e4, 2),
        (0x135c, 2),
        (0x1360, 0),
        (0x1344, 0x4000),
        (0x1348, 0x4000),
        (0x37c, 1),
        (0x1918, 3),
        // The negative-height viewport maps vertices to (0,4), (8,4), (0,-4):
        // Vulkan's signed area is +32, so native CCW is front. Disabling raster flip
        // changes guest CCW to GAL CW; Vulkan converts GAL CW back to native CCW.
        (0x191c, 0x901),
        (0x1920, 0x405),
        (0x193c, 0x801),
        (0xe00, 3),
        (0xe04, 1 | (3 << 16)),
        (0xe08, 2 << 16),
        (0xff4, 4 << 16),
        (0xff8, 4 << 16),
        // Lower-left window origin, window rows counted up from row 4.
        (0x13ac, 1),
        (0xdfc, 4),
        (0xfe0, 0),
        (0xfe4, (4 * ALIGN) as u32),
        (0xfe8, 0x14),
        (0xfec, 0),
        (0x1228, 4),
        (0x122c, 4),
        (0x1230, 1),
        (0x1380, 3),
        (0x1384, 0x1e00),
        (0x1388, 1),
        (0x138c, 0x1e00),
        (0x1390, 0x200),
        (0x1394, 42),
        (0x1398, 0xff),
        (0x139c, 0),
        (0x1594, 2),
        (0x1598, 0x1e00),
        (0x159c, 1),
        (0x15a0, 0x1e00),
        (0x15a4, 0x200),
        (0xfbc, 0xffff_0001),
    ]);
    scene.write(&DRAW);
    let pixels = scene.read_target();
    assert!(
        pixels.iter().all(|byte| *byte == 0),
        "front stencil NEVER suppresses both faces with two-sided state set to 2"
    );

    // The same guest program passes stencil with the changed state. Z translation
    // 0.5 between near/far sets the depth convention despite the zero-to-one register.
    // Negative guest Z remains visible, and Y negation flips the scissor.
    // Back-face culling accounts for both front-face conversions.
    // Common blending reads the first blend enable and accepts both enum encodings.
    scene.write(&[
        (0x1390, 8),
        (0x135c, 2),
        (0x1360, 3),
        (0x1344, 0xc001),
        (0x1348, 1),
        (0x1350, 0x4001),
        (0x1358, 0x4000),
        (0x131c, 0.5f32.to_bits()),
        (0x1320, 1f32.to_bits()),
        (0x1324, 1f32.to_bits()),
        (0x1328, 1f32.to_bits()),
        (0x1a00, 0x1001),
    ]);
    scene.write(&DRAW);
    let pixels = scene.read_target();
    for y in 0..4 {
        for x in 0..4 {
            let expected = if (1..3).contains(&x) && y >= 2 {
                [128, 0, 0, 255]
            } else {
                [0; 4]
            };
            assert_eq!(
                &pixels[(y * 4 + x) * 4..][..4],
                expected,
                "guest pixel ({x},{y})"
            );
        }
    }
    scene.finish();
}

/// Draw a full-target triangle pair with `clip` and read which guest
/// pixels of the 4x4 target it wrote.
fn draw_clipped(clip: &[(u32, u32)]) -> [[bool; 4]; 4] {
    written(&draw_pixels(clip, |_| {}))
}
/// Which guest pixels of the 4x4 target the red draw wrote.
fn written(pixels: &[u8]) -> [[bool; 4]; 4] {
    let mut written = [[false; 4]; 4];
    for (y, row) in written.iter_mut().enumerate() {
        for (x, pixel) in row.iter_mut().enumerate() {
            let texel = &pixels[(y * 4 + x) * 4..][..4];
            assert!(
                texel == [255, 0, 0, 255] || texel == [0; 4],
                "guest pixel ({x},{y}) {texel:?}"
            );
            *pixel = texel[0] == 255;
        }
    }
    written
}
/// Draw the triangle with `clip`, after `setup` changes the scene's
/// programs or vertices, and read the 4x4 target's texels.
fn draw_pixels(clip: &[(u32, u32)], setup: impl FnOnce(&mut Scene)) -> Vec<u8> {
    let mut scene = Scene::new();
    setup(&mut scene);
    scene.write(&DRAW_SETUP);
    scene.write(&TARGET);
    scene.write(&[
        (0x1538, 0),
        (0x12cc, 0),
        (0x1380, 0),
        (0x1360, 0),
        (0x1918, 0),
        (0x37c, 1),
        (0x193c, 1),
        (0x13ac, 0),
        (0x1a00, 0x1111),
    ]);
    scene.write(clip);
    scene.write(&DRAW);
    let pixels = scene.read_target();
    scene.finish();
    pixels
}
/// Which pixels of a 4x4 target lie in columns `x0..x1`.
fn columns(x0: usize, x1: usize) -> [[bool; 4]; 4] {
    [std::array::from_fn(|x| (x0..x1).contains(&x)); 4]
}
/// Which pixels of a 4x4 target lie in rows `y0..y1`.
fn rows(y0: usize, y1: usize) -> [[bool; 4]; 4] {
    std::array::from_fn(|y| [(y0..y1).contains(&y); 4])
}

/// The surface clip bounds draws as it bounds clears, with the scissor off:
/// the console leaves texels right of a surface clip narrower than the
/// target unwritten.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn draws_stay_inside_the_surface_clip() {
    let written = draw_clipped(&[(0xe00, 0), (0xff4, 2 << 16), (0xff8, 4 << 16)]);
    assert_eq!(written, columns(0, 2));
}

/// With the scissor on, a draw writes where the scissor and the surface clip
/// overlap, not the whole scissor.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn scissored_draws_stay_inside_the_surface_clip() {
    let written = draw_clipped(&[
        (0xe00, 1),
        (0xe04, 1 | 4 << 16),
        (0xe08, 4 << 16),
        (0xff4, 3 << 16),
        (0xff8, 4 << 16),
    ]);
    assert_eq!(written, columns(1, 3));
}

/// A scissor that lies outside the surface clip leaves the draw nothing to
/// write.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn draws_scissored_outside_the_surface_clip_write_nothing() {
    let written = draw_clipped(&[
        (0xe00, 1),
        (0xe04, 3 | 4 << 16),
        (0xe08, 4 << 16),
        (0xff4, 2 << 16),
        (0xff8, 4 << 16),
    ]);
    assert_eq!(written, columns(0, 0));
}

/// Viewport clip 0 bounds draws, with the scissor off, as on the console.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn draws_stay_inside_viewport_clip_0() {
    let written = draw_clipped(&[
        (0xe00, 0),
        (0xff4, 4 << 16),
        (0xff8, 4 << 16),
        (0xc00, 2 << 16),
        (0xc04, 4 << 16),
    ]);
    assert_eq!(written, columns(0, 2));
}

/// In a lower-left window origin the scissor's window rows count up from
/// `SET_WINDOW_OFFSET_Y`: window row 0 is target row 2 at offset 3, as the
/// console places it, not the row the surface clip's height gives.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn lower_left_scissors_flip_about_the_window_offset() {
    let written = draw_clipped(&[
        (0x13ac, 1),
        (0xdfc, 3),
        (0xe00, 1),
        (0xe04, 4 << 16),
        (0xe08, 1 << 16),
        (0xff4, 4 << 16),
        (0xff8, 4 << 16),
    ]);
    assert_eq!(written, rows(2, 3));
}

/// The window offsets place the scissor in an upper-left origin too: window
/// columns 0-1 and rows 0-1 at offset (2, 1) are target columns 2-3 and
/// rows 1-2, as on the console.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn scissors_follow_the_window_offsets() {
    let written = draw_clipped(&[
        (0xdf8, 2),
        (0xdfc, 1),
        (0xe00, 1),
        (0xe04, 2 << 16),
        (0xe08, 2 << 16),
        (0xff4, 4 << 16),
        (0xff8, 4 << 16),
    ]);
    let expected: [[bool; 4]; 4] =
        std::array::from_fn(|y| std::array::from_fn(|x| columns(2, 4)[y][x] && rows(1, 3)[y][x]));
    assert_eq!(written, expected);
}

/// The surface clip stays in target rows in a lower-left window origin; the
/// viewport, flipped about the window offset, covers rows 0-2.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn lower_left_keeps_the_surface_clip_in_target_rows() {
    let written = draw_clipped(&[
        (0x13ac, 1),
        (0xdfc, 3),
        (0xe00, 0),
        (0xff4, 4 << 16),
        (0xff8, 1 | 2 << 16),
    ]);
    assert_eq!(written, rows(1, 3));
}

/// In a lower-left window origin the viewport's window rows count up from
/// `SET_WINDOW_OFFSET_Y` too: at offset 6 the viewport's window rows 0-3
/// are target rows 2-5, of which the target holds 2 and 3 (on the console,
/// offset 0 leaves the target untouched). Viewport clip 0 spans window rows
/// 0-7, so only the viewport limits the draw.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn lower_left_viewports_flip_about_the_window_offset() {
    let written = draw_clipped(&[
        (0x13ac, 1),
        (0xdfc, 6),
        (0xe00, 0),
        (0xc04, 8 << 16),
        (0xff4, 4 << 16),
        (0xff8, 4 << 16),
    ]);
    assert_eq!(written, rows(2, 4));
}

/// The fragment coordinate counts window pixels: from the window offsets,
/// with y counting up from its offset in a lower-left window origin, as the
/// viewport's rows do, whatever the viewport's height. The program writes
/// the color (y / 4, x / 4, 0, 1): IPA.PASS R0, a[0x74]; FMUL32I R0, R0,
/// 0.25; IPA.PASS R1, a[0x70]; FMUL32I R1, R1, 0.25; MOV32I R2-R3.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn fragment_coordinates_count_from_the_window_offsets() {
    const FRAGMENT_XY: [u64; 7] = [
        0xe003_ff87_4ff7_ff00,
        0x1e03_e800_0007_0000,
        0xe003_ff87_0ff7_ff01,
        0x1e03_e800_0007_0101,
        0x0100_0000_0007_f002,
        0x0100_0000_0007_f003 | (0x3f80_0000 << 20),
        0xe300_0000_0007_000f,
    ];
    // Red (y) down column 1 and green (x) along row 2; `None` where the
    // draw wrote nothing.
    let coordinates = |clip: &[(u32, u32)]| {
        let pixels = draw_pixels(clip, |scene| scene.fragment_program(&FRAGMENT_XY));
        let texel = |index: usize, channel: usize| {
            (pixels[index * 4 + 3] != 0).then_some(pixels[index * 4 + channel])
        };
        (
            std::array::from_fn::<_, 4, _>(|y| texel(y * 4 + 1, 0)),
            std::array::from_fn::<_, 4, _>(|x| texel(2 * 4 + x, 1)),
        )
    };
    let full = [(0xe00, 0), (0xff4, 4 << 16), (0xff8, 4 << 16)];
    let centers = [32, 96, 159, 223].map(Some);
    // Pixel centers 0.5-3.5.
    assert_eq!(coordinates(&full), (centers, centers));
    // At offset 6 the 4-row viewport covers target rows 2-5; row 2 has
    // window y 6 - 2.5.
    let lower_left = [(0x13ac, 1), (0xdfc, 6), (0xc04, 8 << 16)];
    assert_eq!(
        coordinates(&[&full[..], &lower_left].concat()),
        ([None, None, Some(223), Some(159)], centers)
    );
    // Window position (0, 0) at target pixel (1, -1), and a viewport on
    // window columns 0-1 inside a viewport clip wider than the target, so
    // the viewport alone bounds the draw.
    let offsets = [
        (0xdf8, 1),
        (0xdfc, 0x3_ffff),
        (0xa00, 1f32.to_bits()),
        (0xa0c, 1f32.to_bits()),
        (0xc00, 8 << 16),
        (0xc04, 8 << 16),
    ];
    assert_eq!(
        coordinates(&[&full[..], &offsets].concat()),
        (
            [Some(96), Some(159), Some(223), None],
            [None, Some(32), Some(96), None]
        )
    );
}

/// With the viewport transform off, vertex positions are window pixels,
/// placed in the target by the window offsets and origin like every other
/// window region: the triangle (0, 0), (4, 0), (0, 4) covers the pixels
/// whose window centers have x + y < 4. Viewport clip 0 is wider than the
/// target, so only the positions bound the draw.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn untransformed_draws_follow_the_window() {
    let draw = |window: &[(u32, u32)]| {
        let clip = [
            &[
                (0x192c, 0),
                (0xe00, 0),
                (0xc00, 8 << 16),
                (0xc04, 8 << 16),
                (0xff4, 4 << 16),
                (0xff8, 4 << 16),
            ][..],
            window,
        ]
        .concat();
        written(&draw_pixels(&clip, |scene| {
            scene.vertices(&[0., 0., 0.5, 1., 4., 0., 0.5, 1., 0., 4., 0.5, 1.])
        }))
    };
    let expected = |window: fn(usize, usize) -> Option<(usize, usize)>| -> [[bool; 4]; 4] {
        std::array::from_fn(|y| {
            std::array::from_fn(|x| window(x, y).is_some_and(|(x, y)| x + y < 3))
        })
    };
    assert_eq!(draw(&[]), expected(|x, y| Some((x, y))));
    // Window position (0, 0) at target pixel (1, 1).
    assert_eq!(
        draw(&[(0xdf8, 1), (0xdfc, 1)]),
        expected(|x, y| Some((x.checked_sub(1)?, y.checked_sub(1)?)))
    );
    // Lower-left below offset 3: target row y holds window row 2 - y.
    assert_eq!(
        draw(&[(0x13ac, 1), (0xdf8, 1), (0xdfc, 3)]),
        expected(|x, y| Some((x.checked_sub(1)?, 2usize.checked_sub(y)?)))
    );
}
