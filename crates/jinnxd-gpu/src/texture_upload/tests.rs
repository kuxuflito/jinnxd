use super::*;
use jinnxd_texture::{MemoryLayout, TextureDescriptor};
use jinnxd_vulkan::{
    Instance,
    graphics::{ImageInfo, ImageResidency},
};

#[path = "../../tests/common/gal.rs"]
mod fixture;

/// Every footprint the CPU decoder supports.
const FOOTPRINTS: [[u32; 2]; 14] = [
    [4, 4],
    [5, 4],
    [5, 5],
    [6, 5],
    [6, 6],
    [8, 5],
    [8, 6],
    [8, 8],
    [10, 5],
    [10, 6],
    [10, 8],
    [10, 10],
    [12, 10],
    [12, 12],
];

/// The host formats ASTC converts to, and the conversion of each.
fn targets(format: AstcFormat) -> [(Format, Conversion); 4] {
    [
        (Format::R8G8B8A8Unorm, Conversion::Astc(format)),
        (Format::R8G8B8A8Srgb, Conversion::Astc(format)),
        (Format::Bc7Unorm, Conversion::AstcBc7(format)),
        (Format::Bc7Srgb, Conversion::AstcBc7(format)),
    ]
}

/// A block-linear ASTC texture of `extent` texels; depth above one makes it
/// a 3D texture.
pub(super) fn layout(
    footprint: [u32; 2],
    extent: [u32; 3],
    levels: u32,
    layers: u32,
) -> TextureLayout {
    TextureLayout::new(TextureDescriptor {
        width: extent[0],
        height: extent[1],
        depth: extent[2],
        levels,
        layers,
        block_width: footprint[0],
        block_height: footprint[1],
        bytes_per_block: 16,
        memory_layout: MemoryLayout::BlockLinear {
            gob_blocks_y: 1,
            gob_blocks_z: 1,
            gob_blocks_x: 1,
            layer_stride: 0,
            gob: jinnxd_texture::GobArrangement::Tegra,
        },
    })
    .unwrap()
}

/// Random blocks: every 128-bit pattern is an ASTC block, so they reach
/// every block mode and rejected blocks. One block in four takes the LDR
/// void-extent header, which random bits rarely form. Block-linear
/// swizzling keeps 16-byte blocks whole.
pub(super) fn random_blocks(size: usize, seed: &mut u64) -> Vec<u8> {
    let mut bytes = (0..size)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*seed >> 56) as u8
        })
        .collect::<Vec<_>>();
    for block in bytes.chunks_exact_mut(16) {
        if block[15] & 3 == 0 {
            block[0] = 0xfc;
            block[1] = (block[1] & !0xf) | 0xd;
        }
    }
    bytes
}

/// A texture of the layout's geometry in `format`, viewed whole.
pub(super) fn texture(
    renderer: &ThreadedRenderer,
    layout: &TextureLayout,
    format: Format,
) -> TextureView {
    let d = layout.descriptor();
    let volume = d.depth > 1;
    let image = ImageInfo {
        kind: if volume {
            vk::ImageType::TYPE_3D
        } else {
            vk::ImageType::TYPE_2D
        },
        cube: false,
        format: format.vulkan(),
        extent: [d.width, d.height, d.depth],
        mip_levels: d.levels,
        layers: d.layers,
        samples: vk::SampleCountFlags::TYPE_1,
        usage: vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST,
        residency: ImageResidency::Full,
    };
    let texture = renderer
        .create_texture_with_view_formats(
            jinnxd_vulkan::gal::TextureInfo {
                image,
                format,
                samples: 1,
            },
            &[],
            false,
        )
        .unwrap();
    let kind = if volume {
        vk::ImageViewType::TYPE_3D
    } else {
        vk::ImageViewType::TYPE_2D_ARRAY
    };
    renderer
        .create_texture_view_with_format(
            texture,
            ViewInfo {
                kind,
                mips: 0..d.levels,
                layers: 0..d.layers,
                aspect: vk::ImageAspectFlags::COLOR,
                components: vk::ComponentMapping::default(),
            },
            format,
        )
        .unwrap()
}

/// Waits until the conversion programs compiled, so uploads convert on the
/// GPU.
fn await_conversion_programs(renderer: &ThreadedRenderer) {
    let ready = std::time::Instant::now();
    while !renderer.astc_conversion_ready() {
        assert!(ready.elapsed().as_secs() < 120, "conversion programs");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Publishes `upload` into `view`'s texture; it converts on the GPU exactly
/// when `converter` says so.
fn publish(
    renderer: &ThreadedRenderer,
    view: &TextureView,
    upload: TextureUpload,
    converter: AstcConverter,
) {
    for plane in &upload.planes {
        let gpu = matches!(plane.data, PlaneData::Astc { .. });
        assert_eq!(gpu, converter == AstcConverter::Gpu, "plane conversion");
    }
    upload.publish(renderer, view.texture()).unwrap();
}

/// The whole-texture upload of `guest` into `view`, with `conversions`.
fn upload_into(
    renderer: &ThreadedRenderer,
    view: &TextureView,
    whole: (&TextureLayout, Conversion, AstcConverter),
    guest: &[u8],
    conversions: &mut ConversionCache,
) -> Result<TextureUpload, TextureCacheError> {
    upload(
        renderer.device(),
        UploadTarget::of(view),
        whole,
        guest,
        false,
        Some((renderer, conversions)),
    )
}

/// Runs `send` while the render thread waits, so that it takes every
/// command `send` sends in one run: the planes of consecutive conversions
/// then record as one batch.
fn while_held<T>(renderer: &ThreadedRenderer, send: impl FnOnce() -> T) -> T {
    let (release, held) = std::sync::mpsc::channel::<()>();
    let (entered, holding) = std::sync::mpsc::channel();
    let hold = {
        let renderer = renderer.clone();
        std::thread::spawn(move || {
            renderer.texture_io_action(move |_| {
                entered.send(()).unwrap();
                held.recv().unwrap();
            })
        })
    };
    holding.recv().unwrap();
    let sent = send();
    release.send(()).unwrap();
    hold.join().unwrap().unwrap();
    sent
}

fn assert_same_texels(gpu: &[u8], cpu: &[u8], case: &str) {
    assert_eq!(gpu.len(), cpu.len(), "{case}: size");
    if let Some(at) = gpu.iter().zip(cpu).position(|(a, b)| a != b) {
        let start = at / 16 * 16;
        panic!(
            "{case}: byte {at}: GPU {:02x?}, CPU {:02x?}",
            &gpu[start..(start + 16).min(gpu.len())],
            &cpu[start..(start + 16).min(cpu.len())]
        );
    }
}

/// GPU-converted uploads write the texels the CPU conversion writes, for
/// random blocks of every footprint, RGBA8 and BC7 targets, sRGB and UNORM,
/// mip chains whose levels convert in one batch, layers, a 3D texture whose
/// height is not a footprint multiple, extents that are not footprint
/// multiples, and slice uploads of
/// random blocks, of zero blocks (written without the conversion passes)
/// and of zero blocks but for the slice's last block (which take the
/// passes).
#[test]
#[ignore = "requires headless Vulkan"]
fn gpu_astc_uploads_write_the_cpu_texels() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let native = fixture::Native::new(device, queue);
    let renderer = &native.renderer;
    await_conversion_programs(renderer);
    let mut seed = 0x2545_f491_4f6c_dd1d;
    // Arrays of every footprint, then a 3D texture, then an array whose
    // zero slice converts to more BC7 blocks than one staged copy of the
    // zero blocks holds.
    let shapes = FOOTPRINTS
        .iter()
        .map(|&footprint| (footprint, [75, 61, 1], 3, 2))
        .chain([([6, 6], [20, 13, 5], 2, 1), ([4, 4], [600, 520, 1], 2, 2)]);
    for (footprint, extent, levels, layers) in shapes {
        let format = AstcFormat::new(footprint[0], footprint[1]).unwrap();
        let layout = layout(footprint, extent, levels, layers);
        let guest = random_blocks(layout.guest_size(), &mut seed);
        // A layer of the second level, or the third depth slice.
        let (slice_layer, slice_level) = if extent[2] > 1 { (2, 0) } else { (1, 1) };
        let random = random_blocks(layout.guest_size(), &mut seed);
        let zero = vec![0; layout.guest_size()];
        // The slice's own blocks, linear, swizzled to where the slice
        // upload reads them. The last is an opaque void-extent block, whose
        // texels differ from those of a zero block (random blocks are
        // mostly rejected, which decode as zero blocks do).
        let mut linear = vec![0; layout.mips()[slice_level as usize].host_slice_stride];
        let last = linear.len() - 16;
        linear[last..].copy_from_slice(&[
            0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0xff, 0x00, 0x80, 0x00, 0x40,
            0x00, 0xff,
        ]);
        let (layer, z) = if extent[2] > 1 {
            (0, slice_layer)
        } else {
            (slice_layer, 0)
        };
        let mut zero_head = zero.clone();
        layout
            .swizzle_slice(slice_level, layer, z, 0, &linear, &mut zero_head)
            .unwrap();
        let slices = [&random, &zero, &zero_head];
        for (host, conversion) in targets(format) {
            let case = format!("{footprint:?} {extent:?} {host:?}");
            let texels = |converter| {
                let view = texture(renderer, &layout, host);
                let whole = (&layout, conversion, converter);
                let mut conversions = ConversionCache::new(0);
                let upload = upload_into(renderer, &view, whole, &guest, &mut conversions);
                while_held(renderer, || {
                    publish(renderer, &view, upload.unwrap(), converter)
                });
                let mut texels = vec![renderer.with_texture_data(&view, None, <[u8]>::to_vec)];
                for slice in slices {
                    publish(
                        renderer,
                        &view,
                        upload_slice(
                            renderer.device(),
                            UploadTarget::of(&view),
                            whole,
                            (slice_layer, slice_level),
                            (0, slice),
                            false,
                        )
                        .unwrap(),
                        converter,
                    );
                    texels.push(renderer.with_texture_data(&view, None, <[u8]>::to_vec));
                }
                texels.into_iter().map(Result::unwrap).collect::<Vec<_>>()
            };
            let gpu = texels(AstcConverter::Gpu);
            let cpu = texels(AstcConverter::Cpu);
            let stages = ["", " random slice", " zero slice", " zero-head slice"];
            for ((gpu, cpu), stage) in gpu.iter().zip(&cpu).zip(stages) {
                assert_same_texels(gpu, cpu, &format!("{case}{stage}"));
            }
        }
    }
    drop(native);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A rectangle whose texels and BC7 blocks exceed one plane's scratch
/// converts on the GPU, in strips that together write the CPU conversion's
/// blocks.
/// Every block row holds its own random blocks, repeated along the row, so
/// the CPU converts one repetition and a strip that reads or writes rows of
/// another shows. The footprint's block rows end at a BC7 block only every
/// fourth row, which half the rectangle's rows is not.
#[test]
#[ignore = "requires headless Vulkan"]
fn region_beyond_one_plane_converts_on_the_gpu() {
    const FOOTPRINT: [u32; 2] = [6, 5];
    /// Block columns after which a row's blocks repeat: 12 texels, which
    /// are 3 BC7 blocks.
    const REPEATED: usize = 2;
    const BC7_REPEATED: usize = 3 * 16;
    /// 106 MiB of RGBA8 texels and 27 MiB of BC7 blocks, from a GOB row to
    /// the level's edge; one plane's scratch holds 128 MiB.
    const REGION: jinnxd_texture::TexelRegion = jinnxd_texture::TexelRegion {
        layer: 0,
        level: 0,
        offset: [0, 40, 0],
        extent: [8184, 3410, 1],
    };
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let native = fixture::Native::new(device, queue);
    let renderer = &native.renderer;
    await_conversion_programs(renderer);
    let format = AstcFormat::new(FOOTPRINT[0], FOOTPRINT[1]).unwrap();
    let [width, height, _] = REGION.extent;
    let columns = (width / FOOTPRINT[0]) as usize;
    let rows = (height / FOOTPRINT[1]) as usize;
    let repeated = random_blocks(rows * REPEATED * 16, &mut 0x3c6e_f372_fe94_f82b);
    let blocks: Vec<u8> = repeated
        .chunks_exact(REPEATED * 16)
        .flat_map(|row| row.iter().copied().cycle().take(columns * 16))
        .collect();
    let extent = TextureExtent {
        width: REPEATED as u32 * FOOTPRINT[0],
        height,
        depth: 1,
        levels: 1,
        layers: 1,
    };
    let cpu =
        jinnxd_texture::encode_bc7(extent, &format.decode(extent, &repeated).unwrap().0).unwrap();
    let level = layout(FOOTPRINT, [width, REGION.offset[1] + height, 1], 1, 1);
    let view = texture(renderer, &level, Format::Bc7Srgb);
    let conversion = (Conversion::AstcBc7(format), AstcConverter::Gpu);
    let upload = upload_region(
        renderer.device(),
        &view.texture_info().image,
        conversion,
        REGION,
        blocks.into(),
    );
    let upload = upload.unwrap();
    assert!(upload.planes.len() > 1, "one plane holds the rectangle");
    publish(renderer, &view, upload, AstcConverter::Gpu);
    let texels = renderer.with_texture_data(&view, None, <[u8]>::to_vec);
    let bc7_row = width as usize / 4 * 16;
    let gpu = &texels.unwrap()[REGION.offset[1] as usize / 4 * bc7_row..];
    assert_eq!(gpu.len() / bc7_row, cpu.len() / BC7_REPEATED);
    let bc7_rows = gpu
        .chunks_exact(bc7_row)
        .zip(cpu.chunks_exact(BC7_REPEATED));
    for (row, (gpu, cpu)) in bc7_rows.enumerate() {
        let same = gpu.chunks_exact(BC7_REPEATED).all(|blocks| blocks == cpu);
        assert!(same, "BC7 row {row}");
    }
    drop(native);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// A whole-texture level whose texels exceed one plane's scratch converts
/// on the GPU layer by layer, each layer reading its own blocks, and writes
/// the CPU conversion's texels. Every block row of each layer holds its own
/// random blocks, repeated along the row, so the CPU converts one
/// repetition per row.
#[test]
#[ignore = "requires headless Vulkan"]
fn level_beyond_one_plane_converts_on_the_gpu() {
    const FOOTPRINT: [u32; 2] = [6, 5];
    /// Block columns after which a row's blocks repeat.
    const REPEATED: usize = 2;
    /// Two layers of 69 MiB of RGBA8 texels; one plane's scratch holds
    /// 128 MiB.
    const EXTENT: [u32; 3] = [6000, 3000, 1];
    const LAYERS: u32 = 2;
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let native = fixture::Native::new(device, queue);
    let renderer = &native.renderer;
    await_conversion_programs(renderer);
    let format = AstcFormat::new(FOOTPRINT[0], FOOTPRINT[1]).unwrap();
    let columns = (EXTENT[0] / FOOTPRINT[0]) as usize;
    let rows = (EXTENT[1] / FOOTPRINT[1]) as usize * LAYERS as usize;
    let repeated = random_blocks(rows * REPEATED * 16, &mut 0x9b05_688c_2b3e_6c1f);
    let linear: Vec<u8> = repeated
        .chunks_exact(REPEATED * 16)
        .flat_map(|row| row.iter().copied().cycle().take(columns * 16))
        .collect();
    let level = layout(FOOTPRINT, EXTENT, 1, LAYERS);
    let mut guest = vec![0; level.guest_size()];
    for (layer, linear) in (0..LAYERS).zip(linear.chunks_exact(linear.len() / LAYERS as usize)) {
        level
            .swizzle_slice(0, layer, 0, 0, linear, &mut guest)
            .unwrap();
    }
    let repetition = TextureExtent {
        width: REPEATED as u32 * FOOTPRINT[0],
        height: EXTENT[1] * LAYERS,
        depth: 1,
        levels: 1,
        layers: 1,
    };
    let cpu = format.decode(repetition, &repeated).unwrap().0;
    let view = texture(renderer, &level, Format::R8G8B8A8Unorm);
    let whole = (&level, Conversion::Astc(format), AstcConverter::Gpu);
    let upload = upload(
        renderer.device(),
        UploadTarget::of(&view),
        whole,
        &guest,
        false,
        None,
    );
    let upload = upload.unwrap();
    assert!(upload.planes.len() > 1, "one plane holds the level");
    publish(renderer, &view, upload, AstcConverter::Gpu);
    let texels = renderer
        .with_texture_data(&view, None, <[u8]>::to_vec)
        .unwrap();
    let row_bytes = EXTENT[0] as usize * 4;
    let repeated_row = repetition.width as usize * 4;
    assert_eq!(texels.len() / row_bytes, cpu.len() / repeated_row);
    let texel_rows = texels
        .chunks_exact(row_bytes)
        .zip(cpu.chunks_exact(repeated_row));
    for (row, (gpu, cpu)) in texel_rows.enumerate() {
        let same = gpu.chunks_exact(repeated_row).all(|texels| texels == cpu);
        assert!(same, "texel row {row}");
    }
    drop(native);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// Blocks a GPU command wrote into a texture convert in one batch into
/// regions of two levels, RGBA8 and BC7: each region copies its blocks
/// into its own range of the block scratch, and every level reads as the
/// CPU conversion of its blocks. Synchronization validation reports a
/// region whose decode does not wait for its blocks.
#[test]
#[ignore = "requires headless Vulkan"]
fn blocks_from_a_texture_convert_in_one_batch() {
    const FOOTPRINT: [u32; 2] = [8, 8];
    /// Level 0 is 16 by 12 blocks, level 1 8 by 6.
    const EXTENT: [u32; 2] = [128, 96];
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let native = fixture::Native::new(device, queue);
    let renderer = &native.renderer;
    await_conversion_programs(renderer);
    let format = AstcFormat::new(FOOTPRINT[0], FOOTPRINT[1]).unwrap();
    let blocks = |level: u32| [EXTENT[0], EXTENT[1]].map(|n| (n >> level) / FOOTPRINT[0]);
    // The source holds level 0's blocks, then level 1's below them, one
    // block per texel.
    let [columns, rows] = blocks(0);
    let source_rows = rows + blocks(1)[1];
    let guest = random_blocks(
        (columns * source_rows * 16) as usize,
        &mut 0x510e_527f_ade6_82d1,
    );
    let source_layout = layout([1, 1], [columns, source_rows, 1], 1, 1);
    let source = texture(renderer, &source_layout, Format::R32G32B32A32Uint);
    renderer
        .set_texture_data(source.id(), guest.clone().into())
        .unwrap();
    // The blocks of `level`, as the CPU converters read them.
    let level_blocks = |level: u32| {
        let [width, height] = blocks(level);
        let row = (columns * 16) as usize;
        let top = if level == 0 { 0 } else { rows as usize };
        (top..top + height as usize)
            .flat_map(|y| guest[y * row..y * row + width as usize * 16].to_vec())
            .collect::<Vec<_>>()
    };
    let level = layout(FOOTPRINT, [EXTENT[0], EXTENT[1], 1], 2, 1);
    for (host, conversion) in [
        (Format::R8G8B8A8Unorm, Conversion::Astc(format)),
        (Format::Bc7Unorm, Conversion::AstcBc7(format)),
    ] {
        let view = texture(renderer, &level, host);
        let half = columns * FOOTPRINT[0] / 2;
        // Level 0 in two halves from their blocks, and level 1 whole.
        let writes = [
            (0, [0, 0], [half, EXTENT[1]], [0, 0]),
            (0, [half, 0], [half, EXTENT[1]], [columns / 2, 0]),
            (1, [0, 0], [EXTENT[0] / 2, EXTENT[1] / 2], [0, rows]),
        ];
        while_held(renderer, || {
            for (level, offset, extent, source_offset) in writes {
                let region = jinnxd_texture::TexelRegion {
                    layer: 0,
                    level,
                    offset: [offset[0], offset[1], 0],
                    extent: [extent[0], extent[1], 1],
                };
                let blocks = extent.map(|n| n / FOOTPRINT[0]);
                let image = (view.texture(), conversion);
                let source = (source.id(), source_offset);
                let written = write_blocks(renderer, image, (region, blocks), source);
                assert!(written.unwrap(), "{host:?} level {level} on the GPU");
            }
        });
        let gpu = renderer
            .with_texture_data(&view, None, <[u8]>::to_vec)
            .unwrap();
        let cpu = (0..2)
            .flat_map(|level| {
                let [width, height] = [EXTENT[0], EXTENT[1]].map(|n| n >> level);
                let extent = TextureExtent {
                    width,
                    height,
                    depth: 1,
                    levels: 1,
                    layers: 1,
                };
                let texels = format.decode(extent, &level_blocks(level)).unwrap().0;
                match conversion {
                    Conversion::AstcBc7(_) => jinnxd_texture::encode_bc7(extent, &texels).unwrap(),
                    _ => texels,
                }
            })
            .collect::<Vec<_>>();
        assert_same_texels(&gpu, &cpu, &format!("{host:?}"));
    }
    drop(native);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// The host bytes of every plane of `upload`.
fn host_bytes(upload: &TextureUpload) -> Vec<UploadBytes> {
    upload
        .planes
        .iter()
        .filter_map(|plane| match &plane.data {
            PlaneData::Host { bytes, .. } => Some(bytes.clone()),
            _ => None,
        })
        .collect()
}

/// A texture uploaded again from the same guest bytes takes the stored
/// result without converting: the same host bytes on the CPU path, a copy
/// from device memory on the GPU path, recorded with the commands that
/// converted it or after them. Its texels equal a fresh CPU conversion's.
/// One changed guest byte converts again.
#[test]
#[ignore = "requires headless Vulkan"]
fn stored_conversions_upload_the_texels_of_a_fresh_conversion() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let native = fixture::Native::new(device, queue);
    let renderer = &native.renderer;
    await_conversion_programs(renderer);
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    let format = AstcFormat::new(8, 5).unwrap();
    let layout = layout([8, 5], [75, 61, 1], 3, 2);
    let guest = random_blocks(layout.guest_size(), &mut seed);
    let mut changed = guest.clone();
    changed[0] ^= 1;
    for (host, conversion) in targets(format) {
        let fresh = {
            let view = texture(renderer, &layout, host);
            let whole = (&layout, conversion, AstcConverter::Cpu);
            let mut conversions = ConversionCache::new(0);
            upload_into(renderer, &view, whole, &guest, &mut conversions)
                .unwrap()
                .publish(renderer, view.texture())
                .unwrap();
            renderer
                .with_texture_data(&view, None, <[u8]>::to_vec)
                .unwrap()
        };
        for converter in [AstcConverter::Cpu, AstcConverter::Gpu] {
            let case = format!("{host:?} {converter:?}");
            let whole = (&layout, conversion, converter);
            let mut conversions = ConversionCache::new(0);
            let mut upload_new = |guest: &[u8]| {
                let view = texture(renderer, &layout, host);
                let upload = upload_into(renderer, &view, whole, guest, &mut conversions);
                (view, upload.unwrap())
            };
            let (first_view, first) = upload_new(&guest);
            let first_bytes = host_bytes(&first);
            first.publish(renderer, first_view.texture()).unwrap();
            // The first stored upload records with the conversion's commands,
            // the second after they were submitted.
            for submitted in [false, true] {
                let case = format!("{case} submitted {submitted}");
                let (view, again) = upload_new(&guest);
                for (level, plane) in again.planes.iter().enumerate() {
                    match (&plane.data, converter) {
                        (PlaneData::Host { bytes, .. }, AstcConverter::Cpu) => {
                            assert!(
                                std::ptr::eq(bytes.as_ptr(), first_bytes[level].as_ptr()),
                                "{case}: stored"
                            );
                        }
                        (PlaneData::Device { .. }, AstcConverter::Gpu) => {}
                        _ => panic!("{case}: level {level} converted again"),
                    }
                }
                again.publish(renderer, view.texture()).unwrap();
                let texels = renderer.with_texture_data(&view, None, <[u8]>::to_vec);
                assert_same_texels(&texels.unwrap(), &fresh, &case);
            }
            let (other_view, other) = upload_new(&changed);
            let converted = match converter {
                AstcConverter::Cpu => host_bytes(&other)
                    .iter()
                    .zip(&first_bytes)
                    .all(|(bytes, first)| !std::ptr::eq(bytes.as_ptr(), first.as_ptr())),
                AstcConverter::Gpu => other
                    .planes
                    .iter()
                    .all(|plane| matches!(plane.data, PlaneData::Astc { .. })),
            };
            assert!(converted, "{case}: changed guest byte");
            other.publish(renderer, other_view.texture()).unwrap();
        }
    }
    drop(native);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

/// GPU conversions survive allocation failures with the CPU texels and an
/// open renderer: a stored result whose buffer is not created converts
/// through the scratch and leaves the cache, and an upload that took it
/// while the creation was queued converts its blocks; a scratch that cannot
/// grow converts that plane, and every later queued one, on the CPU, fills
/// the stored result, and stops GPU conversions for later uploads; a CPU
/// conversion that cannot allocate leaves its result out of the cache.
#[test]
#[ignore = "requires headless Vulkan"]
fn gpu_astc_allocation_failures_write_the_cpu_texels() {
    use jinnxd_vulkan::fault::{FaultPoint, fail_once, remaining};
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let native = fixture::Native::new(device, queue);
    let renderer = &native.renderer;
    await_conversion_programs(renderer);
    let mut seed = 0x6a09_e667_f3bc_c909;
    let format = AstcFormat::new(8, 5).unwrap();
    let (host, conversion) = (Format::Bc7Srgb, Conversion::AstcBc7(format));
    let mut conversions = ConversionCache::new(0);
    // Prepares the upload of `guest` into a new texture, checking whether it
    // converts, takes a stored result, or neither.
    let prepare = |cache: &mut ConversionCache,
                   layout: &TextureLayout,
                   guest: &[u8],
                   converter,
                   expected: &str| {
        let view = texture(renderer, layout, host);
        let whole = (layout, conversion, converter);
        let upload = upload_into(renderer, &view, whole, guest, cache).unwrap();
        for plane in &upload.planes {
            let kind = match plane.data {
                PlaneData::Astc { .. } => "converted",
                PlaneData::Device { .. } => "stored",
                _ => "host",
            };
            assert_eq!(kind, expected);
        }
        (view, upload)
    };
    let published = |(view, upload): (TextureView, TextureUpload)| {
        upload.publish(renderer, view.texture()).unwrap();
        renderer
            .with_texture_data(&view, None, <[u8]>::to_vec)
            .unwrap()
    };
    let cpu = |layout: &TextureLayout, guest: &[u8]| {
        let mut cache = ConversionCache::new(0);
        published(prepare(
            &mut cache,
            layout,
            guest,
            AstcConverter::Cpu,
            "host",
        ))
    };
    let gpu = |cache: &mut ConversionCache, layout: &TextureLayout, guest: &[u8], expected| {
        published(prepare(cache, layout, guest, AstcConverter::Gpu, expected))
    };
    let small = layout([8, 5], [75, 61, 1], 3, 2);
    let guest = random_blocks(small.guest_size(), &mut seed);
    let warm = random_blocks(small.guest_size(), &mut seed);
    let pending = random_blocks(small.guest_size(), &mut seed);
    let fresh = cpu(&small, &guest);
    let fresh_pending = cpu(&small, &pending);
    // Grows the scratch and the staging so the next buffer created is the
    // stored result's.
    gpu(&mut conversions, &small, &warm, "converted");
    fail_once(FaultPoint::BufferBind);
    let texels = gpu(&mut conversions, &small, &guest, "converted");
    assert_eq!(remaining(FaultPoint::BufferBind), 0);
    assert_same_texels(&texels, &fresh, "result buffer not created");
    let texels = gpu(&mut conversions, &small, &guest, "converted");
    assert_same_texels(&texels, &fresh, "converted again");
    // With the render thread held, the second upload takes the stored result
    // while its buffer's creation is still queued; the creation then fails.
    let (first, second) = while_held(renderer, || {
        fail_once(FaultPoint::BufferBind);
        let first = prepare(
            &mut conversions,
            &small,
            &pending,
            AstcConverter::Gpu,
            "converted",
        );
        let second = prepare(
            &mut conversions,
            &small,
            &pending,
            AstcConverter::Gpu,
            "stored",
        );
        (first, second)
    });
    assert_same_texels(&published(first), &fresh_pending, "first while pending");
    assert_same_texels(&published(second), &fresh_pending, "stored while pending");
    assert_eq!(remaining(FaultPoint::BufferBind), 0);

    let large = layout([8, 5], [512, 512, 1], 1, 2);
    let guest = random_blocks(large.guest_size(), &mut seed);
    let queued = random_blocks(large.guest_size(), &mut seed);
    let fresh = cpu(&large, &guest);
    let fresh_queued = cpu(&large, &queued);
    // The scratch cannot grow and the CPU conversion that replaces it cannot
    // allocate: the texture misses its texels, and its result leaves.
    fail_once(FaultPoint::AstcScratch);
    fail_once(FaultPoint::AstcCpuConversion);
    gpu(&mut conversions, &large, &guest, "converted");
    assert_eq!(remaining(FaultPoint::AstcScratch), 0);
    assert_eq!(remaining(FaultPoint::AstcCpuConversion), 0);
    assert!(!renderer.astc_conversion_ready(), "conversions stopped");
    let texels = gpu(&mut conversions, &large, &guest, "converted");
    assert_same_texels(&texels, &fresh, "converted on the CPU");
    let texels = gpu(&mut conversions, &large, &guest, "stored");
    assert_same_texels(&texels, &fresh, "stored after the scratch failure");
    let texels = gpu(&mut conversions, &large, &queued, "converted");
    assert_same_texels(&texels, &fresh_queued, "queued after the scratch failure");
    drop(native);
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}
