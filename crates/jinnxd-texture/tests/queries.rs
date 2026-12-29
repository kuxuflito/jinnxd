use jinnxd_texture::{
    LayoutError, MemoryLayout, SurfaceLayout, TextureDescriptor, TextureLayout, mip_gob_blocks,
};

fn array() -> TextureDescriptor {
    TextureDescriptor {
        width: 64,
        height: 16,
        depth: 1,
        levels: 3,
        layers: 2,
        block_width: 1,
        block_height: 1,
        bytes_per_block: 4,
        memory_layout: MemoryLayout::BlockLinear {
            gob_blocks_y: 2,
            gob_blocks_z: 1,
            gob_blocks_x: 1,
            layer_stride: 0,
            gob: jinnxd_texture::GobArrangement::Tegra,
        },
    }
}

#[test]
fn array_subresources_are_layer_major_at_their_start() {
    let layout = TextureLayout::new(array()).unwrap();
    assert!(!layout.is_3d());
    let offsets: Vec<_> = (0..layout.subresource_count())
        .map(|index| layout.subresource_offset(index).unwrap())
        .collect();
    // Mips of 4096, 1024 and 512 bytes; the layer aligns to two GOBs.
    assert_eq!(offsets, [0, 4096, 5120, 6144, 10240, 11264]);
    assert_eq!(layout.find_subresource(10240), Some((1, 1)));
    assert_eq!(layout.find_subresource(10241), None);
    let regions: Vec<_> = layout.regions().collect();
    assert_eq!(regions[4], 10240..11264);
    assert_eq!(regions.len(), 6);
}

#[test]
fn volume_regions_cover_whole_mips_capped_at_the_trimmed_size() {
    let mut desc = array();
    desc.depth = 3;
    desc.layers = 1;
    desc.levels = 2;
    desc.memory_layout = MemoryLayout::BlockLinear {
        gob_blocks_y: 2,
        gob_blocks_z: 4,
        gob_blocks_x: 1,
        layer_stride: 0,
        gob: jinnxd_texture::GobArrangement::Tegra,
    };
    let layout = TextureLayout::new(desc).unwrap();
    let mips = layout.mips();
    // The last mip is trimmed to its depth; its slice size follows the trim.
    assert_eq!(mips[1].slice_size, mips[1].guest_size);
    let regions: Vec<_> = layout.regions().collect();
    assert_eq!(regions.len(), 2);
    assert_eq!(regions[1].end, layout.guest_size());
    // Depth slices interleave inside each GOB block.
    assert_eq!(layout.subresource_offset(1), Some(1024));
    let third = layout.subresource_offset(3).unwrap();
    assert_eq!(layout.find_subresource(third), Some((0, 1)));
}

#[test]
fn layered_volumes_list_only_the_first_layer_depth_slices() {
    let mut desc = array();
    desc.width = 3;
    desc.height = 2;
    desc.depth = 3;
    desc.levels = 1;
    desc.bytes_per_block = 1;
    desc.memory_layout = MemoryLayout::BlockLinear {
        gob_blocks_y: 1,
        gob_blocks_z: 4,
        gob_blocks_x: 1,
        layer_stride: 0,
        gob: jinnxd_texture::GobArrangement::Tegra,
    };
    let layout = TextureLayout::new(desc).unwrap();
    assert_eq!(layout.layer_stride(), 2048);
    assert_eq!(layout.subresource_count(), 3);
    assert_eq!(layout.find_subresource(1024), Some((2, 0)));
    assert_eq!(layout.find_subresource(2048), None);
    let regions: Vec<_> = layout.regions().collect();
    assert_eq!((regions.len(), regions[0].clone()), (1, 0..1536));
}

#[test]
fn aligned_sizes_keep_twelve_byte_gob_mask() {
    let mut desc = array();
    desc.levels = 1;
    desc.layers = 1;
    desc.bytes_per_block = 12;
    // 64 / 12 is 5; masking (w + 4) with !4 maps widths 1-3 to themselves.
    for (width, aligned) in [(1, 1), (3, 3), (4, 8), (5, 9), (9, 9), (12, 16)] {
        desc.width = width;
        assert_eq!(desc.aligned_size(0)[0], aligned, "width {width}");
    }
    desc.bytes_per_block = 4;
    desc.width = 17;
    assert_eq!(desc.aligned_size(0), [32, 16, 1]);
    desc.memory_layout = MemoryLayout::Pitch { stride: 128 };
    assert_eq!(desc.aligned_size(1), [8, 8, 1]);
}

#[test]
fn mip_gob_blocks_halve_z_at_most_once_per_level() {
    assert_eq!(mip_gob_blocks(17, 1, 1, 16, 32, 0), (4, 32));
    assert_eq!(mip_gob_blocks(17, 1, 1, 16, 32, 3), (4, 4));
    assert_eq!(mip_gob_blocks(64, 8, 4, 32, 8, u32::MAX), (2, 8));
}

#[test]
fn pitch_surfaces_address_rows_by_signed_stride() {
    let surface = SurfaceLayout::pitch(10, 4, -64, 4).unwrap();
    assert_eq!(surface.offset(2, 3), Ok(-192 + 8));
    // The range starts at the first row and spans down to the last row.
    assert_eq!(surface.rectangle_range(2, 1, 3, 2), Ok((-64 + 8, 64 + 12)));
    assert_eq!(
        surface.rectangle_range(0, 0, 0, 1),
        Err(LayoutError::InvalidGeometry)
    );
    assert_eq!(surface, SurfaceLayout::pitch(10, 4, -64, 4).unwrap());
    assert_ne!(surface, SurfaceLayout::pitch(11, 4, -64, 4).unwrap());
}

#[test]
fn block_linear_surfaces_use_byte_addresses_for_any_pixel_size() {
    let rgba = SurfaceLayout::block_linear(32, 16, 2, 1, 4, jinnxd_texture::GobArrangement::Tegra)
        .unwrap();
    assert_eq!(rgba.offset(16, 9), Ok(512 * 2 + 512 + 16));
    assert_eq!(rgba.rectangle_range(16, 0, 16, 16), Ok((512 * 2, 512 * 2)));
    // Matching depends on GOB rows, not on the exact width.
    assert_eq!(
        rgba,
        SurfaceLayout::block_linear(31, 16, 2, 1, 4, jinnxd_texture::GobArrangement::Tegra)
            .unwrap()
    );
    // A three-byte pixel at x = 5 starts at byte 15; bytes 16-17 are at 32-33.
    let rgb =
        SurfaceLayout::block_linear(8, 1, 1, 1, 3, jinnxd_texture::GobArrangement::Tegra).unwrap();
    assert_eq!(rgb.offset(5, 0), Ok(15));
    assert_eq!(rgb.rectangle_range(5, 0, 1, 1), Ok((15, 34 - 15)));
}

#[test]
fn pitch_rectangle_span_handles_negative_stride_overflow() {
    let surface = SurfaceLayout::pitch(1, 1, i32::MIN, 16).unwrap();
    assert_eq!(
        surface.rectangle_range(u32::MAX, u32::MAX, u32::MAX, u32::MAX),
        Ok((-9_223_371_965_987_815_440, 9_223_372_101_279_285_232))
    );
    assert_eq!(surface.rectangle_range(0, 0, 1, 2), Ok((0, 2_147_483_664)));
}

#[test]
fn block_linear_rectangle_can_include_the_last_signed_offset() {
    let surface = SurfaceLayout::block_linear(
        u32::MAX,
        1,
        32768,
        1,
        16,
        jinnxd_texture::GobArrangement::Tegra,
    )
    .unwrap();
    assert_eq!(surface.offset(u32::MAX, 134_217_727), Ok(i64::MAX - 15));
    assert_eq!(
        surface.rectangle_range(1, 0, u32::MAX, 134_217_728),
        Ok((32, 9_223_372_036_854_775_776))
    );
    assert_eq!(
        surface.rectangle_range(1, 0, u32::MAX, 134_217_727),
        Ok((32, 9_223_372_036_854_775_760))
    );
    assert_eq!(
        surface.rectangle_range(1, 0, u32::MAX, 134_217_729),
        Err(LayoutError::SizeOverflow)
    );
}

#[test]
fn surface_construction_and_addressing_reject_overflow() {
    assert_eq!(
        SurfaceLayout::block_linear(1, 1, 3, 1, 4, jinnxd_texture::GobArrangement::Tegra),
        Err(LayoutError::InvalidGeometry)
    );
    assert_eq!(
        SurfaceLayout::block_linear(1, 1, 1 << 16, 1, 4, jinnxd_texture::GobArrangement::Tegra),
        Err(LayoutError::InvalidGeometry)
    );
    assert!(
        SurfaceLayout::block_linear(
            64,
            64,
            1 << 15,
            1 << 15,
            16,
            jinnxd_texture::GobArrangement::Tegra
        )
        .is_ok()
    );
    assert_eq!(
        SurfaceLayout::block_linear(
            u32::MAX,
            u32::MAX,
            1 << 15,
            1 << 15,
            16,
            jinnxd_texture::GobArrangement::Tegra
        ),
        Err(LayoutError::SizeOverflow)
    );
    assert_eq!(
        SurfaceLayout::pitch(1, 1, 1, 17),
        Err(LayoutError::UnsupportedGeometry)
    );
    let wide = SurfaceLayout::block_linear(
        u32::MAX,
        8,
        32,
        32,
        16,
        jinnxd_texture::GobArrangement::Tegra,
    )
    .unwrap();
    assert_eq!(
        wide.offset(u32::MAX, u32::MAX),
        Err(LayoutError::SizeOverflow)
    );
}
