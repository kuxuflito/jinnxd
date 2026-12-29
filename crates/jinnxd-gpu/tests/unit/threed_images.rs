#[path = "../common/mod.rs"]
mod common;
#[path = "../common/counter.rs"]
mod counter;
use crate::test_support;
#[path = "../common/gal.rs"]
mod gal;
use crate::*;
use jinnxd_memory::{GuestMemory, PAGE_SIZE};
use jinnxd_vulkan::{Device, Instance, compute::ComputeCompiler, graphics::*};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
const ALIGN: u64 = 65536;

#[derive(Default)]
struct Effects {
    conditional_calls: usize,
    sample_report: Option<jinnxd_vulkan::gal::CounterConsumer<counter::View>>,
}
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
        self.conditional_calls += 1;
        Ok(condition != 0)
    }
    fn counter_report(
        &mut self,
        kind: CounterKind,
        _: u64,
        _: crate::report_semaphore::Structure,
        _: u64,
        _: f32,
    ) -> Result<jinnxd_vulkan::gal::CounterEvent<counter::View>, ThreedError> {
        assert_eq!(kind, CounterKind::SamplesPassed);
        let (event, consumer) = jinnxd_vulkan::gal::CounterEvent::new(counter::View::default());
        self.sample_report = Some(consumer);
        Ok(event)
    }
    fn timestamp(&self) -> u64 {
        0
    }
    fn architecture(&self) -> crate::GpuArchitecture {
        crate::GpuArchitecture::Maxwell
    }
}
struct Fixture {
    resources: test_support::Resources,
    _native: gal::Native,
    compiler: Arc<ComputeCompiler>,
    engine: ThreedEngine,
    executor: ThreedExecutor,
    effects: Effects,
    cpu: u64,
}
impl Fixture {
    fn write(&mut self, offset: u32, value: u32) {
        self.engine
            .write(
                offset,
                value,
                &mut self.executor.backend(
                    self.resources.view(),
                    &self.compiler,
                    &mut self.effects,
                ),
            )
            .unwrap();
    }
    fn clear(&mut self, argument: u32, layers: u32) {
        self.engine
            .clear(
                argument,
                layers,
                &mut self.executor.backend(
                    self.resources.view(),
                    &self.compiler,
                    &mut self.effects,
                ),
            )
            .unwrap();
    }
    fn report_samples(&mut self) -> u64 {
        self.write(0x1b0c, 2 | (0x15 << 23));
        let mut event = self.effects.sample_report.take().unwrap();
        self.resources
            .renderer_resources
            .gal
            .flush_pending_query()
            .unwrap();
        let counters = self.resources.renderer_resources.gal.counter_context();
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(result) = event
                .with_reader(&counters, |mut reader| {
                    loop {
                        if let jinnxd_vulkan::graphics::CounterStatus::Ready(result) =
                            reader.poll().unwrap()
                        {
                            assert_eq!(result.kind, CounterKind::SamplesPassed);
                            break result.value;
                        }
                        assert!(Instant::now() < deadline, "sample report pending");
                        std::thread::yield_now();
                    }
                })
                .unwrap()
            {
                return result;
            }
            assert!(Instant::now() < deadline, "sample report unpublished");
            std::thread::yield_now();
        }
    }
    /// The texture's texels, row by row, read as the CPU reads guest memory
    /// after the command buffer: the tracked read writes GPU modifications
    /// back first.
    fn read(&mut self, info: TextureInfo) -> Vec<u8> {
        // Unbinding targets at the end of a command buffer marks them modified.
        self.executor
            .refresh_modified_textures(&mut self.resources.view())
            .unwrap();
        let layout = jinnxd_texture::TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
        let cpu = self
            .resources
            .address_space()
            .lock()
            .unwrap()
            .translate(info.gpu_address)
            .unwrap();
        let mut guest = vec![0; layout.guest_size()];
        self.resources
            .memory
            .cpu_view()
            .read(cpu, &mut guest)
            .unwrap();
        let mut host = vec![0; layout.host_size()];
        layout.linearize(&guest, &mut host).unwrap();
        let format = info.format;
        let row = (info.width as u32).div_ceil(u32::from(format.block_width)) as usize
            * usize::from(format.bytes_per_block);
        host.chunks_exact(row.next_multiple_of(4))
            .flat_map(|source| &source[..row])
            .copied()
            .collect()
    }
    fn target(&mut self, address: u64, format: u32, layers: u32, linear: bool) -> TextureInfo {
        let width = if linear {
            4 * u32::from(color_format(format).bytes_per_block)
        } else {
            4
        };
        for (offset, value) in [
            (0x800, 0),
            (0x804, address as u32),
            (0x808, width),
            (0x80c, 2),
            (0x810, format),
            (0x814, if linear { 0x1000 } else { 0 }),
            (0x818, layers),
            (0x81c, 0),
            (0x121c, 1),
            (0x1538, 0),
        ] {
            self.write(offset, value);
        }
        info(address, color_format(format), layers, linear)
    }
}
fn info(address: u64, format: TextureFormatInfo, layers: u32, linear: bool) -> TextureInfo {
    TextureInfo {
        gpu_address: address,
        width: 4,
        height: 2,
        depth_or_layers: layers as i32,
        levels: 1,
        samples_in_x: 1,
        samples_in_y: 1,
        stride: if linear {
            4 * u32::from(format.bytes_per_block)
        } else {
            0
        },
        is_linear: linear,
        gob_blocks_y: 1,
        gob_blocks_z: 1,
        gob_blocks_tile_x: 1,
        gob: jinnxd_texture::GobArrangement::Tegra,
        target: if layers > 1 {
            TextureTarget::Texture2DArray
        } else {
            TextureTarget::Texture2D
        },
        format,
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
fn fixture(run: impl FnOnce(&mut Fixture)) {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device.clone(), queue);
    let compiler = native.compiler.clone();
    let (memory, cpu) = common::process(8 * ALIGN / PAGE_SIZE);
    let resources =
        test_support::Resources::new(native.take_producer(), memory.retained_owner()).unwrap();
    for page in 1..=7 {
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
    let mut f = Fixture {
        resources,
        _native: native,
        compiler,
        engine: ThreedEngine::new_initialized(crate::GpuArchitecture::Maxwell),
        executor: ThreedExecutor::default(),
        effects: Effects::default(),
        cpu,
    };
    for (offset, value) in [
        (0x124, 2),
        (0xff4, 4 << 16),
        (0xff8, 2 << 16),
        (0xe00, 0),
        (0x10f8, 0),
        (0x37c, 1),
        (0x193c, 1),
        (0x135c, 3),
        (0x1360, 2),
        (0x1344, 0x4000),
        (0x1348, 0x4000),
        (0x1918, 0),
        (0x192c, 1),
        (0x13ac, 0),
        (0x1a00, 0x1111),
    ] {
        f.write(offset, value);
    }
    run(&mut f);
    drop(f);
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

/// `SET_CLEAR_SURFACE_CONTROL` limits a clear to the clear rectangle (bit 4)
/// and to viewport clip 0 (bit 12), as on the console; without them the
/// clear covers the surface clip.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn clears_keep_to_the_clear_rectangle_and_viewport_clip() {
    const USE_CLEAR_RECT: u32 = 1 << 4;
    const USE_VIEWPORT_CLIP_0: u32 = 1 << 12;
    fixture(|f| {
        let target = f.target(ALIGN, 0xd5, 1, false);
        let clear = |f: &mut Fixture, control: u32, color: [f32; 4]| {
            f.write(0x10f8, control);
            for (index, value) in color.into_iter().enumerate() {
                f.write(0xd80 + 4 * index as u32, value.to_bits());
            }
            f.clear(15 << 2, 1);
        };
        // The clear rectangle spans x = 1..3, viewport clip 0 x = 0..1.
        for (offset, value) in [
            (0xd6c, 1 | 3 << 16),
            (0xd70, 2 << 16),
            (0xc00, 1 << 16),
            (0xc04, 2 << 16),
        ] {
            f.write(offset, value);
        }
        clear(f, 0, [1.0, 0.0, 0.0, 1.0]);
        clear(f, USE_CLEAR_RECT, [0.0, 1.0, 0.0, 1.0]);
        clear(f, USE_VIEWPORT_CLIP_0, [0.0, 0.0, 1.0, 1.0]);
        let pixels = f.read(target);
        let row = [
            [0, 0, 255, 255],
            [0, 255, 0, 255],
            [0, 255, 0, 255],
            [255, 0, 0, 255],
        ];
        for (index, pixel) in pixels.chunks_exact(4).enumerate() {
            assert_eq!(pixel, row[index % 4], "pixel {index}");
        }
    });
}

/// In a lower-left window origin a clear's regions are window rows counted
/// up from `SET_WINDOW_OFFSET_Y`, as on the console: viewport clip 0 on
/// window row 0 clears target row 1 of a 2-row target at offset 2.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn lower_left_clears_flip_their_regions_about_the_window_offset() {
    fixture(|f| {
        let target = f.target(ALIGN, 0xd5, 1, false);
        let clear = |f: &mut Fixture, control: u32, color: [f32; 4]| {
            f.write(0x10f8, control);
            for (index, value) in color.into_iter().enumerate() {
                f.write(0xd80 + 4 * index as u32, value.to_bits());
            }
            f.clear(15 << 2, 1);
        };
        clear(f, 0, [0.0, 0.0, 1.0, 1.0]);
        for (offset, value) in [(0x13ac, 1), (0xdfc, 2), (0xc00, 4 << 16), (0xc04, 1 << 16)] {
            f.write(offset, value);
        }
        clear(f, 1 << 12, [1.0, 0.0, 0.0, 1.0]);
        let pixels = f.read(target);
        for (index, pixel) in pixels.chunks_exact(4).enumerate() {
            let expected = if index < 4 {
                [0, 0, 255, 255]
            } else {
                [255, 0, 0, 255]
            };
            assert_eq!(pixel, expected, "pixel {index}");
        }
    });
}

/// The window offsets place a clear's window region in an upper-left
/// origin too: viewport clip 0 on window columns 0-1 of row 0 at offset
/// (2, 1) clears target columns 2-3 of row 1, as on the console.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn clears_follow_the_window_offsets() {
    fixture(|f| {
        let target = f.target(ALIGN, 0xd5, 1, false);
        f.write(0x10f8, 0);
        f.clear(15 << 2, 1);
        for (offset, value) in [
            (0xdf8, 2),
            (0xdfc, 1),
            (0xc00, 2 << 16),
            (0xc04, 1 << 16),
            (0x10f8, 1 << 12),
            (0xd80, 1f32.to_bits()),
            (0xd8c, 1f32.to_bits()),
        ] {
            f.write(offset, value);
        }
        f.clear(15 << 2, 1);
        let pixels = f.read(target);
        for (index, pixel) in pixels.chunks_exact(4).enumerate() {
            let expected = if index >= 6 { [255, 0, 0, 255] } else { [0; 4] };
            assert_eq!(pixel, expected, "pixel {index}");
        }
    });
}

/// Draw a 2x2 texture, red over green, to window pixels (0, 0)-(2, 2) of
/// the 4x2 target with the `window` registers, and read the target.
fn draw_texture_rows(window: &[(u32, u32)]) -> Vec<u8> {
    let mut pixels = Vec::new();
    fixture(|f| {
        let target = f.target(ALIGN, 0xd5, 1, true);
        f.clear(15 << 2, 1);
        let descriptor: [u32; 8] = [
            0x24908 | 2 << 19 | 3 << 22 | 4 << 25 | 5 << 28,
            (4 * ALIGN) as u32,
            0,
            0,
            1 | 1 << 23,
            1 | 1 << 31,
            0,
            0,
        ];
        let info = TextureDescriptor::from_words(descriptor)
            .info(crate::GpuArchitecture::Maxwell)
            .unwrap();
        assert_eq!((info.width, info.height), (2, 2));
        let layout = jinnxd_texture::TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
        let mut guest = vec![0; layout.guest_size()];
        let texels = [[255, 0, 0, 255]; 2]
            .into_iter()
            .chain([[0, 255, 0, 255]; 2])
            .flatten()
            .collect::<Vec<u8>>();
        layout.swizzle(&texels, &mut guest).unwrap();
        let view = f.resources.memory.cpu_view();
        view.write(f.cpu + 3 * ALIGN, &guest).unwrap();
        let words: Vec<_> = descriptor.into_iter().flat_map(u32::to_le_bytes).collect();
        view.write(f.cpu + ALIGN, &words).unwrap();
        f.resources
            .address_space()
            .lock()
            .unwrap()
            .map(0, f.cpu + ALIGN, ALIGN, MappingKind::PITCH)
            .unwrap();
        for &(offset, value) in [
            (0x1574, 0),
            (0x1578, 0),
            (0x157c, 0),
            (0x155c, 0),
            (0x1560, (8 * ALIGN) as u32),
            (0x1564, 0),
            (0x10a4, 0),
            (0x10a0, 0),
            (0x1080, 0),
            (0x1084, 0),
            (0x1088, 2 * 4096),
            (0x108c, 2 * 4096),
            (0x1090, 0),
            (0x1094, 1),
            (0x1098, 0),
            (0x109c, 1),
            (0x10a8, 0),
            (0xc00, 4 << 16),
            (0xc04, 2 << 16),
        ]
        .iter()
        .chain(window)
        {
            f.write(offset, value);
        }
        // Writing the source y draws.
        f.write(0x10ac, 0);
        pixels = f.read(target);
    });
    pixels
}

/// A texture draw's destination is in window pixels, as the scissors that
/// clip it are: window offset 2 moves it to target columns 2-3. In a
/// lower-left origin it covers window rows `y - height..y`, so at y 0 it
/// draws nothing; at y 2 below offset 2 it covers target rows 0-1 with its
/// first source row on row 0, as on the console.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn texture_draws_follow_the_window() {
    const RED: [u8; 4] = [255, 0, 0, 255];
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const NONE: [u8; 4] = [0; 4];
    let rows = |pixels: Vec<u8>| -> Vec<[u8; 4]> {
        pixels
            .chunks_exact(4)
            .map(|pixel| pixel.try_into().unwrap())
            .collect()
    };
    assert_eq!(
        rows(draw_texture_rows(&[(0xdf8, 2)])),
        [NONE, NONE, RED, RED, NONE, NONE, GREEN, GREEN]
    );
    assert_eq!(
        rows(draw_texture_rows(&[(0x13ac, 1), (0xdfc, 2)])),
        [NONE; 8]
    );
    assert_eq!(
        rows(draw_texture_rows(&[
            (0x13ac, 1),
            (0xdfc, 2),
            (0x1084, 2 * 4096)
        ])),
        [RED, RED, NONE, NONE, GREEN, GREEN, NONE, NONE]
    );
}

/// Fill the guest memory of a target at `ALIGN` with `byte`, as the CPU
/// writes it before the GPU first uses the texture.
fn fill_guest(f: &mut Fixture, info: &TextureInfo, byte: u8) {
    let layout = jinnxd_texture::TextureLayout::new(info.layout_descriptor().unwrap()).unwrap();
    f.resources
        .memory
        .cpu_view()
        .write(f.cpu, &vec![byte; layout.guest_size()])
        .unwrap();
}

/// A first clear that only part of the surface clip selects must load the
/// texture's guest contents: texels outside its region keep what the CPU
/// wrote, as on the console. Discarding them would lose that data.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn partial_first_clears_keep_the_texels_outside_their_region() {
    fixture(|f| {
        let target = f.target(ALIGN, 0xd5, 1, false);
        fill_guest(f, &target, 0x40);
        // Viewport clip 0 spans x = 0..1.
        for (offset, value) in [
            (0xc00, 1 << 16),
            (0xc04, 2 << 16),
            (0x10f8, 1 << 12),
            (0xd80, 1f32.to_bits()),
            (0xd84, 0),
            (0xd88, 0),
            (0xd8c, 1f32.to_bits()),
        ] {
            f.write(offset, value);
        }
        f.clear(15 << 2, 1);
        let pixels = f.read(target);
        for (index, pixel) in pixels.chunks_exact(4).enumerate() {
            let expected = if index % 4 == 0 {
                [255, 0, 0, 255]
            } else {
                [0x40; 4]
            };
            assert_eq!(pixel, expected, "pixel {index}");
        }
    });
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn masked_layer_clears_preserve_untouched_channels_and_stencil() {
    fixture(|f| {
        for (format, address, first) in [(0xd8, ALIGN, (-3i32) as u32), (0xd9, 2 * ALIGN, 209)] {
            let target = f.target(address, format, 3, false);
            for (offset, value) in [(0xd80, first), (0xd84, 7), (0xd88, 9), (0xd8c, 11)] {
                f.write(offset, value);
            }
            f.clear(15 << 2 | 1 << 10, 2);
            let pixels = f.read(target.clone());
            assert_eq!(&pixels[..32], &[0; 32]);
            assert!(
                pixels[32..]
                    .chunks_exact(4)
                    .all(|p| p == [first as u8, 7, 9, 11])
            );
            f.write(0xff4, 1 | 2 << 16);
            f.write(0xd80, 19);
            f.clear(1 << 2 | 2 << 10, 2);
            assert_eq!(f.report_samples(), 0, "masked clear is not a guest draw");
            let pixels = f.read(target);
            for layer in 0..3 {
                for y in 0..2 {
                    for x in 0..4 {
                        let at = (layer * 8 + y * 4 + x) * 4;
                        let expected = if layer == 0 {
                            if x == 1 || x == 2 {
                                [19, 0, 0, 0]
                            } else {
                                [0; 4]
                            }
                        } else {
                            [first as u8, 7, 9, 11]
                        };
                        assert_eq!(
                            &pixels[at..at + 4],
                            expected,
                            "format={format:x} layer={layer} x={x} y={y}"
                        );
                    }
                }
            }
            f.write(0xff4, 4 << 16);
        }
        for (offset, value) in [
            (0x810, 0),
            (0xfe0, 0),
            (0xfe4, (3 * ALIGN) as u32),
            (0xfe8, 0x14),
            (0xfec, 0),
            (0xff0, 0),
            (0x1228, 4),
            (0x122c, 2),
            (0x1230, 3),
            (0x1538, 1),
            (0xd90, 0.5f32.to_bits()),
            (0xda0, 0xa5),
        ] {
            f.write(offset, value);
        }
        f.clear(3 | 1 << 10, 2);
        f.write(0x10f8, 1);
        f.write(0x139c, 15);
        f.write(0xda0, 0x3c);
        f.write(0xff4, 1 | 2 << 16);
        f.clear(2 | 2 << 10, 2);
        assert_eq!(
            f.report_samples(),
            0,
            "partial stencil clear is not a guest draw"
        );
        let target = info(3 * ALIGN, depth_format(0x14), 3, false);
        let pixels = f.read(target);
        for (index, pixel) in pixels.chunks_exact(4).enumerate() {
            let word = u32::from_le_bytes(pixel.try_into().unwrap());
            let stencil = word as u8;
            let depth = word >> 8;
            if index < 8 {
                assert_eq!(stencil, [0, 12, 12, 0, 0, 12, 12, 0][index]);
                assert_eq!(depth, 0);
            } else {
                assert_eq!(stencil, 0xa5);
                assert!((i64::from(depth) - 0x800000).abs() <= 1);
            }
        }
    });
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn texture_draw_retains_source_and_uses_white_fallback() {
    fixture(|f| {
        let target = f.target(ALIGN, 0xd5, 1, true);
        // Establish the destination before capturing the source mapping.
        f.clear(15 << 2, 1);
        let mut parent_info = info(4 * ALIGN, color_format(0xd5), 3, false);
        parent_info.width = 2;
        parent_info.height = 1;
        let parent_layout =
            jinnxd_texture::TextureLayout::new(parent_info.layout_descriptor().unwrap()).unwrap();
        let layer_stride = parent_layout.layer_stride() as u64;
        let descriptor: [u32; 8] = [
            0x24908 | 2 << 19 | 3 << 22 | 4 << 25 | 5 << 28,
            (4 * ALIGN + layer_stride) as u32,
            0,
            0,
            1 | 1 << 23,
            1 << 31,
            0,
            0,
        ];
        let decoded = TextureDescriptor::from_words(descriptor)
            .info(crate::GpuArchitecture::Maxwell)
            .unwrap();
        assert_eq!(
            (decoded.width, decoded.height, decoded.depth_or_layers),
            (2, 1, 1)
        );
        assert!(
            !decoded.is_linear,
            "child TIC must share its parent's block-linear layout"
        );
        let layout =
            jinnxd_texture::TextureLayout::new(decoded.layout_descriptor().unwrap()).unwrap();
        let mut guest = vec![0; layout.guest_size()];
        layout
            .swizzle(&[255, 0, 0, 255, 0, 255, 0, 255], &mut guest)
            .unwrap();
        f.resources
            .memory
            .cpu_view()
            .write(f.cpu + 3 * ALIGN + layer_stride, &guest)
            .unwrap();
        f.resources
            .memory
            .cpu_view()
            .write(
                f.cpu + ALIGN,
                &descriptor
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        f.resources
            .address_space()
            .lock()
            .unwrap()
            .map(0, f.cpu + ALIGN, ALIGN, MappingKind::PITCH)
            .unwrap();
        for (offset, value) in [
            (0x1574, 0),
            (0x1578, 0),
            (0x157c, 0),
            (0x155c, 0),
            (0x1560, (8 * ALIGN) as u32),
            (0x1564, 0),
            (0x10a4, 0),
            (0x10a0, 0),
            (0x1080, 0),
            (0x1084, 0),
            (0x1088, 4 * 4096),
            (0x108c, 2 * 4096),
            (0x1090, 0),
            (0x1094, 0),
            (0x1098, 0),
            (0x109c, 0),
            (0x10a8, 0),
            // Lower-left window rows 0-1 are target rows 1-0 below offset 2,
            // inside viewport clip 0.
            (0x13ac, 1),
            (0xdfc, 2),
            (0xc00, 4 << 16),
            (0xc04, 4 << 16),
        ] {
            f.write(offset, value);
        }
        // Signed half-texel step expands the two source pixels across four destination pixels.
        f.write(0x1090, 0x80000000);
        f.write(0x1084, 2 * 4096);
        f.write(0x10ac, 0);
        f.resources
            .address_space()
            .lock()
            .unwrap()
            .unmap(4 * ALIGN, ALIGN)
            .unwrap();
        f.resources
            .address_space()
            .lock()
            .unwrap()
            .map(4 * ALIGN, f.cpu + 4 * ALIGN, ALIGN, MappingKind::PITCH)
            .unwrap();
        f.resources
            .memory
            .cpu_view()
            .write(f.cpu + 4 * ALIGN, &vec![0; guest.len()])
            .unwrap();
        let pixels = f.read(target.clone());
        for row in pixels.chunks_exact(16) {
            assert_eq!(
                row,
                [
                    255, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255
                ]
            );
        }
        let calls = f.effects.conditional_calls;
        f.write(0x1558, 0);
        f.write(0x10a4, 1);
        f.write(0x10ac, 0);
        let white = f.read(target);
        assert!(white.iter().all(|byte| *byte == 255));
        assert_eq!(f.effects.conditional_calls, calls);
        // Compile the float clear helper before reporting, then confirm the two
        // clears contribute no samples and preserve the 16 samples from the
        // two preceding draws across native submissions.
        f.write(0x1558, 1);
        f.write(0xff4, 1 | 2 << 16);
        f.clear(15 << 2, 1);
        f.clear(1 << 2, 1);
        assert_eq!(f.report_samples(), 16);

        // Drawing the texture contributes eight samples. Both a scissored
        // full-mask clear and a masked clear contribute none and preserve that
        // pending interval across native submissions.
        for mask in [15, 1] {
            f.write(0xff4, 4 << 16);
            f.write(0x10ac, 0);
            f.write(0xff4, 1 | 2 << 16);
            f.clear(mask << 2, 1);
            assert_eq!(f.report_samples(), 8, "clear mask {mask:x}");
        }
        // An absent direct texture pool is an error, distinct from an invalid
        // texture ID in the mapped pool that selected the white fallback above.
        f.write(0x1578, (8 * ALIGN) as u32);
        let error = f
            .engine
            .write(
                0x10ac,
                0,
                &mut f
                    .executor
                    .backend(f.resources.view(), &f.compiler, &mut f.effects),
            )
            .unwrap_err();
        let ThreedError::Backend(error) = error else {
            panic!("expected GPU mapping error: {error:?}");
        };
        let access = error.downcast_ref::<GpuAccessError>().unwrap();
        assert!(matches!(access.error, MapError::Unmapped { .. }));
    });
}
