use jinnxd_texture::{LayoutError, MemoryLayout, TextureDescriptor, TextureLayout};

fn descriptor() -> TextureDescriptor {
    TextureDescriptor {
        width: 64,
        height: 16,
        depth: 1,
        levels: 1,
        layers: 1,
        block_width: 1,
        block_height: 1,
        bytes_per_block: 1,
        memory_layout: MemoryLayout::BlockLinear {
            gob_blocks_y: 1,
            gob_blocks_z: 1,
            gob_blocks_x: 1,
            layer_stride: 0,
            gob: jinnxd_texture::GobArrangement::Tegra,
        },
    }
}

#[test]
fn pitch_has_distinct_guest_and_host_rows() {
    let mut desc = descriptor();
    desc.width = 7;
    desc.height = 3;
    desc.memory_layout = MemoryLayout::Pitch { stride: 12 };
    let layout = TextureLayout::new(desc).unwrap();
    assert_eq!(layout.guest_size(), 36);
    assert_eq!(layout.host_size(), 24);
    assert_eq!(layout.layer_stride(), 36);
}

#[test]
fn compressed_mips_reduce_texels_before_counting_blocks() {
    let mut desc = descriptor();
    desc.width = 19;
    desc.height = 13;
    desc.levels = 5;
    desc.block_width = 5;
    desc.block_height = 4;
    desc.bytes_per_block = 16;
    let layout = TextureLayout::new(desc).unwrap();
    let blocks: Vec<_> = layout
        .mips()
        .iter()
        .map(|m| (m.width_blocks, m.height_blocks))
        .collect();
    assert_eq!(blocks, [(4, 4), (2, 2), (1, 1), (1, 1), (1, 1)]);
    assert_eq!(layout.host_size(), 368);
}

#[test]
fn larger_layer_stride_does_not_extend_the_last_layer() {
    let mut desc = descriptor();
    desc.layers = 3;
    desc.memory_layout = MemoryLayout::BlockLinear {
        gob_blocks_y: 1,
        gob_blocks_z: 1,
        gob_blocks_x: 1,
        layer_stride: 4096,
        gob: jinnxd_texture::GobArrangement::Tegra,
    };
    let layout = TextureLayout::new(desc).unwrap();
    assert_eq!(layout.layer_stride(), 4096);
    assert_eq!(layout.guest_size(), 9216);
}

#[test]
fn partial_last_depth_block_preserves_source_storage_extent() {
    let mut desc = descriptor();
    desc.width = 3;
    desc.height = 2;
    desc.depth = 3;
    desc.memory_layout = MemoryLayout::BlockLinear {
        gob_blocks_y: 1,
        gob_blocks_z: 4,
        gob_blocks_x: 1,
        layer_stride: 0,
        gob: jinnxd_texture::GobArrangement::Tegra,
    };
    let layout = TextureLayout::new(desc).unwrap();
    assert_eq!(layout.guest_size(), 1536);
    assert_eq!(layout.layer_stride(), 2048);
}

#[test]
fn malformed_and_deferred_geometry_returns_errors() {
    let mut desc = descriptor();
    desc.width = 0;
    assert_eq!(
        TextureLayout::new(desc).unwrap_err(),
        LayoutError::InvalidGeometry
    );
    desc = descriptor();
    desc.bytes_per_block = 3;
    assert_eq!(
        TextureLayout::new(desc).unwrap_err(),
        LayoutError::UnsupportedGeometry
    );
    desc = descriptor();
    desc.width = u32::MAX;
    desc.height = u32::MAX;
    desc.depth = u32::MAX;
    desc.bytes_per_block = 16;
    assert_eq!(
        TextureLayout::new(desc).unwrap_err(),
        LayoutError::SizeOverflow
    );
    desc = descriptor();
    desc.bytes_per_block = 12;
    desc.levels = 2;
    assert_eq!(
        TextureLayout::new(desc).unwrap_err(),
        LayoutError::UnsupportedGeometry
    );
}

#[test]
fn pitch_textures_ignore_mip_layer_and_depth_counts() {
    // Linear pool textures keep their level count and layered linear render
    // targets their layers; the layout sizes and converts one 2D image.
    let mut desc = descriptor();
    desc.width = 7;
    desc.height = 3;
    desc.levels = 4;
    desc.layers = 6;
    desc.depth = 3;
    desc.memory_layout = MemoryLayout::Pitch { stride: 12 };
    let layout = TextureLayout::new(desc).unwrap();
    assert_eq!(layout.guest_size(), 36);
    assert_eq!(layout.host_size(), 24);
    assert_eq!(layout.mips().len(), 1);
    assert_eq!(
        [
            layout.descriptor().levels,
            layout.descriptor().layers,
            layout.descriptor().depth
        ],
        [1, 1, 1]
    );
    assert_eq!(layout.subresource_count(), 1);
}

#[test]
fn layered_volumes_repeat_at_aligned_stride() {
    let mut desc = descriptor();
    desc.width = 3;
    desc.height = 2;
    desc.depth = 3;
    desc.layers = 2;
    desc.memory_layout = MemoryLayout::BlockLinear {
        gob_blocks_y: 1,
        gob_blocks_z: 4,
        gob_blocks_x: 1,
        layer_stride: 0,
        gob: jinnxd_texture::GobArrangement::Tegra,
    };
    let layout = TextureLayout::new(desc).unwrap();
    // One untrimmed block of four GOBs per layer; the volume itself uses three.
    assert_eq!(layout.mips()[0].guest_size, 1536);
    assert_eq!(layout.layer_stride(), 2048);
    assert_eq!(layout.guest_size(), 4096);
    assert!(layout.is_3d());
}

#[test]
fn compressed_pitch_rows_are_counted_in_blocks() {
    let mut desc = descriptor();
    desc.width = 30;
    desc.height = 9;
    desc.block_width = 4;
    desc.block_height = 4;
    desc.bytes_per_block = 8;
    desc.memory_layout = MemoryLayout::Pitch { stride: 63 };
    assert_eq!(
        TextureLayout::new(desc).unwrap_err(),
        LayoutError::InvalidGeometry
    );
    desc.memory_layout = MemoryLayout::Pitch { stride: 64 };
    let layout = TextureLayout::new(desc).unwrap();
    assert_eq!(layout.guest_size(), 64 * 3);
    assert_eq!(layout.host_size(), 64 * 3);
    let host: Vec<_> = (0..=191).collect();
    let mut guest = vec![0; 192];
    layout.swizzle(&host, &mut guest).unwrap();
    assert_eq!(guest, host);
    // A padded stride would take a texel-width row copy, which overruns.
    desc.memory_layout = MemoryLayout::Pitch { stride: 68 };
    let layout = TextureLayout::new(desc).unwrap();
    let mut guest = vec![165; layout.guest_size()];
    assert_eq!(
        layout.swizzle(&host, &mut guest),
        Err(LayoutError::UnsupportedGeometry)
    );
    let mut decoded = vec![0; 192];
    let source: Vec<_> = (0..204).map(|i| i as u8).collect();
    layout.linearize(&source, &mut decoded).unwrap();
    assert_eq!(&decoded[64..128], &source[68..132]);
}

#[test]
fn rejects_invalid_gob_counts_and_unimplemented_pitch_shapes() {
    for count in [0, 3, 64] {
        let mut desc = descriptor();
        desc.memory_layout = MemoryLayout::BlockLinear {
            gob_blocks_y: count,
            gob_blocks_z: 1,
            gob_blocks_x: 1,
            layer_stride: 0,
            gob: jinnxd_texture::GobArrangement::Tegra,
        };
        assert_eq!(
            TextureLayout::new(desc).unwrap_err(),
            LayoutError::InvalidGeometry
        );
    }
    let mut desc = descriptor();
    desc.memory_layout = MemoryLayout::Pitch { stride: 63 };
    assert_eq!(
        TextureLayout::new(desc).unwrap_err(),
        LayoutError::InvalidGeometry
    );
    desc.memory_layout = MemoryLayout::Pitch { stride: 64 };
    desc.bytes_per_block = 3;
    assert_eq!(
        TextureLayout::new(desc).unwrap_err(),
        LayoutError::UnsupportedGeometry
    );
    desc = descriptor();
    desc.levels = 33;
    assert_eq!(
        TextureLayout::new(desc).unwrap_err(),
        LayoutError::InvalidGeometry
    );
    desc = descriptor();
    desc.block_height = 0;
    assert_eq!(
        TextureLayout::new(desc).unwrap_err(),
        LayoutError::InvalidGeometry
    );
}
