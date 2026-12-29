use jinnxd_texture::{LayoutError, MemoryLayout, TextureDescriptor, TextureLayout};

fn layout(memory_layout: MemoryLayout) -> TextureLayout {
    TextureLayout::new(TextureDescriptor {
        width: 7,
        height: 3,
        depth: 1,
        levels: 1,
        layers: 1,
        block_width: 1,
        block_height: 1,
        bytes_per_block: 1,
        memory_layout,
    })
    .unwrap()
}
fn block() -> TextureLayout {
    layout(MemoryLayout::BlockLinear {
        gob_blocks_y: 1,
        gob_blocks_z: 1,
        gob_blocks_x: 1,
        layer_stride: 0,
        gob: jinnxd_texture::GobArrangement::Tegra,
    })
}

#[test]
fn linearization_reorders_rows_and_keeps_padding() {
    let layout = block();
    let guest: Vec<_> = (0..layout.guest_size()).map(|i| i as u8).collect();
    let mut host = vec![0xa5; layout.host_size() + 3];
    layout.linearize(&guest, &mut host).unwrap();
    assert_eq!(
        &host[..24],
        &[
            0, 1, 2, 3, 4, 5, 6, 0xa5, 16, 17, 18, 19, 20, 21, 22, 0xa5, 64, 65, 66, 67, 68, 69,
            70, 0xa5
        ]
    );
    assert_eq!(&host[24..], &[0xa5; 3]);
}

#[test]
fn swizzle_writes_only_selected_blocks() {
    let layout = block();
    let host: Vec<_> = (0..layout.host_size()).map(|i| (i + 40) as u8).collect();
    let mut guest = vec![0xa5; layout.guest_size() + 2];
    layout.swizzle(&host, &mut guest).unwrap();
    assert_eq!(&guest[16..23], &[48, 49, 50, 51, 52, 53, 54]);
    assert_eq!(&guest[64..71], &[56, 57, 58, 59, 60, 61, 62]);
    for (i, &value) in guest.iter().enumerate() {
        if !(0..7).contains(&i) && !(16..23).contains(&i) && !(64..71).contains(&i) {
            assert_eq!(value, 0xa5);
        }
    }
}

#[test]
fn pitch_transfer_preserves_padding_and_stride_gaps() {
    let layout = layout(MemoryLayout::Pitch { stride: 12 });
    let guest: Vec<_> = (0..36).collect();
    let mut host = vec![0xa5; 24];
    layout.linearize(&guest, &mut host).unwrap();
    assert_eq!(&host[8..16], &[12, 13, 14, 15, 16, 17, 18, 19]);
    let mut destination = vec![0xa5; 36];
    layout.swizzle(&host, &mut destination).unwrap();
    assert_eq!(&destination[12..19], &[12, 13, 14, 15, 16, 17, 18]);
    assert_eq!(&destination[19..24], &[0xa5; 5]);
}

#[test]
fn bad_ranges_never_mutate_destinations() {
    let layout = block();
    let mut host = vec![0xa5; 24];
    assert!(matches!(
        layout.linearize(&[0; 511], &mut host),
        Err(LayoutError::BufferTooSmall { .. })
    ));
    assert_eq!(host, vec![0xa5; 24]);
    let mut guest = vec![0xa5; 512];
    assert!(matches!(
        layout.swizzle(&[0; 23], &mut guest),
        Err(LayoutError::BufferTooSmall { .. })
    ));
    assert_eq!(guest, vec![0xa5; 512]);
    assert_eq!(
        layout.linearize_slice(0, 0, 1, 0, &guest, &mut host),
        Err(LayoutError::CoordinateOutOfRange)
    );
    assert_eq!(host, vec![0xa5; 24]);
    assert_eq!(
        layout.swizzle_slice(1, 0, 0, 0, &host, &mut guest),
        Err(LayoutError::CoordinateOutOfRange)
    );
    assert_eq!(guest, vec![0xa5; 512]);
}

#[test]
fn slices_preserve_parent_gob_geometry_and_other_depths() {
    let layout = TextureLayout::new(TextureDescriptor {
        width: 3,
        height: 9,
        depth: 3,
        levels: 2,
        layers: 1,
        block_width: 1,
        block_height: 1,
        bytes_per_block: 4,
        memory_layout: MemoryLayout::BlockLinear {
            gob_blocks_y: 2,
            gob_blocks_z: 4,
            gob_blocks_x: 1,
            layer_stride: 0,
            gob: jinnxd_texture::GobArrangement::Tegra,
        },
    })
    .unwrap();
    let mut guest = vec![0; layout.guest_size()];
    let source: Vec<_> = (0..layout.mips()[0].host_slice_stride)
        .map(|i| i as u8 ^ 0x5a)
        .collect();
    layout
        .swizzle_slice(0, 0, 2, 0, &source, &mut guest)
        .unwrap();
    let mut whole = vec![0; layout.host_size()];
    layout.linearize(&guest, &mut whole).unwrap();
    assert_eq!(&whole[2 * source.len()..3 * source.len()], source);
    assert!(whole[..2 * source.len()].iter().all(|&b| b == 0));
    let mut slice = vec![0; source.len()];
    layout
        .linearize_slice(0, 0, 2, 0, &guest, &mut slice)
        .unwrap();
    assert_eq!(slice, source);
}

#[test]
fn short_destinations_and_slices_fail_before_writes() {
    let layout = block();
    let guest = vec![0; layout.guest_size()];
    let host = vec![0; layout.host_size()];
    let mut short_host = vec![165; layout.host_size() - 1];
    assert!(matches!(
        layout.linearize(&guest, &mut short_host),
        Err(LayoutError::BufferTooSmall { .. })
    ));
    assert!(short_host.iter().all(|&b| b == 165));
    let mut short_guest = vec![165; layout.guest_size() - 1];
    assert!(matches!(
        layout.swizzle(&host, &mut short_guest),
        Err(LayoutError::BufferTooSmall { .. })
    ));
    assert!(short_guest.iter().all(|&b| b == 165));
    let mut destination = vec![165; layout.guest_size()];
    assert!(matches!(
        layout.swizzle_slice(0, 0, 0, 0, &host[..host.len() - 1], &mut destination),
        Err(LayoutError::BufferTooSmall { .. })
    ));
    assert!(destination.iter().all(|&b| b == 165));
    let mut destination = vec![165; layout.host_size()];
    // Seven bytes in row two end at byte 71 of the first GOB.
    let end = 64 + 7;
    assert_eq!(
        layout.linearize_slice(0, 0, 0, 0, &guest[..end - 1], &mut destination),
        Err(LayoutError::BufferTooSmall {
            required: end,
            actual: end - 1
        })
    );
    assert!(destination.iter().all(|&b| b == 165));
}

#[test]
fn slice_transfers_bound_guest_memory_to_selected_slice() {
    // DMA copies read a rectangle covering one depth slice of a volume.
    let layout = TextureLayout::new(TextureDescriptor {
        width: 16,
        height: 9,
        depth: 4,
        levels: 1,
        layers: 1,
        block_width: 1,
        block_height: 1,
        bytes_per_block: 4,
        memory_layout: MemoryLayout::BlockLinear {
            gob_blocks_y: 1,
            gob_blocks_z: 2,
            gob_blocks_x: 1,
            layer_stride: 0,
            gob: jinnxd_texture::GobArrangement::Tegra,
        },
    })
    .unwrap();
    // Row eight starts after two GOBs; its last segment ends at byte 1328.
    let end = 1024 + 256 + 32 + 16;
    assert!(end < layout.guest_size());
    let guest: Vec<_> = (0..end).map(|i| (i * 7) as u8).collect();
    let mut host = vec![0; layout.mips()[0].host_slice_stride];
    layout
        .linearize_slice(0, 0, 0, 0, &guest, &mut host)
        .unwrap();
    assert_eq!(&host[64 * 8..64 * 8 + 4], &guest[1024..1028]);
    let mut written = guest.clone();
    layout
        .swizzle_slice(0, 0, 0, 0, &host, &mut written)
        .unwrap();
    assert_eq!(written, guest);
    assert!(matches!(
        layout.linearize_slice(0, 0, 1, 0, &guest, &mut host),
        Err(LayoutError::BufferTooSmall { .. })
    ));
}

/// A divided load writes each piece's rows from the piece's own place in
/// the texture: a level of a volume loads its depth slices, and a region its
/// rows, as the slices load alone on the calling thread. The pieces of the
/// volume's level span two depth slices.
#[test]
fn divided_loads_match_the_slices_loaded_alone() {
    let layout = |width, height, depth| {
        TextureLayout::new(TextureDescriptor {
            width,
            height,
            depth,
            levels: 1,
            layers: 1,
            block_width: 1,
            block_height: 1,
            bytes_per_block: 4,
            memory_layout: MemoryLayout::BlockLinear {
                gob_blocks_y: 16,
                gob_blocks_z: if depth > 1 { 4 } else { 1 },
                gob_blocks_x: 1,
                layer_stride: 0,
                gob: jinnxd_texture::GobArrangement::Turing,
            },
        })
        .unwrap()
    };
    let guest = |layout: &TextureLayout| -> Vec<u8> {
        (0..layout.guest_size() as u32)
            .map(|i| i.wrapping_mul(0x9e37_79b1).to_le_bytes()[3])
            .collect()
    };

    let volume = layout(1024, 260, 9);
    let bytes = guest(&volume);
    let stride = volume.mips()[0].host_slice_stride;
    let mut level = vec![0; volume.host_size()];
    assert!(level.len() >= jinnxd_texture::DIVIDE_BYTES);
    volume.linearize_level(0, &bytes, &mut level).unwrap();
    let mut slice = vec![0; stride];
    for (z, loaded) in (0..9).zip(level.chunks_exact(stride)) {
        volume
            .linearize_slice(0, 0, z, 0, &bytes, &mut slice)
            .unwrap();
        assert!(loaded == slice, "depth slice {z}");
    }

    let flat = layout(2048, 1100, 1);
    let bytes = guest(&flat);
    let whole = jinnxd_texture::TexelRegion {
        layer: 0,
        level: 0,
        offset: [0, 0, 0],
        extent: [2048, 1100, 1],
    };
    let mut region = vec![0; flat.region_size(whole)];
    assert!(region.len() >= jinnxd_texture::DIVIDE_BYTES);
    flat.linearize_region(whole, 0, &bytes, &mut region)
        .unwrap();
    let mut slice = vec![0; flat.host_size()];
    flat.linearize_slice(0, 0, 0, 0, &bytes, &mut slice)
        .unwrap();
    assert!(region == slice);
}
