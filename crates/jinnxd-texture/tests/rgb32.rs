use jinnxd_texture::{LayoutError, MemoryLayout, TextureDescriptor, TextureLayout};

fn descriptor(width: u32, height: u32) -> TextureDescriptor {
    TextureDescriptor {
        width,
        height,
        depth: 1,
        levels: 1,
        layers: 1,
        block_width: 1,
        block_height: 1,
        bytes_per_block: 12,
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
fn rgb_rows_use_byte_extents_for_arbitrary_widths() {
    for (width, size) in [(5, 1024), (6, 2048), (16, 3072), (17, 4096), (65, 13312)] {
        let layout = TextureLayout::new(descriptor(width, 9)).unwrap();
        assert_eq!(layout.guest_size(), size, "width {width}");
        assert_eq!(layout.host_size(), width as usize * 12 * 9);
    }
}

#[test]
fn rgb_segments_split_texels_and_preserve_padding() {
    let layout = TextureLayout::new(descriptor(2, 2)).unwrap();
    let host: Vec<_> = (0..48).collect();
    let mut guest = vec![165; layout.guest_size() + 3];
    layout.swizzle(&host, &mut guest).unwrap();
    assert_eq!(&guest[0..16], &host[0..16]);
    assert_eq!(&guest[32..40], &host[16..24]);
    assert_eq!(&guest[16..32], &host[24..40]);
    assert_eq!(&guest[48..56], &host[40..48]);
    assert!(guest[40..48].iter().chain(&guest[56..]).all(|&v| v == 165));
    let mut decoded = vec![165; layout.host_size() + 3];
    layout.linearize(&guest, &mut decoded).unwrap();
    assert_eq!(&decoded[..48], host);
    assert_eq!(&decoded[48..], &[165; 3]);
    let mut slice_guest = vec![165; guest.len()];
    layout
        .swizzle_slice(0, 0, 0, 0, &host, &mut slice_guest)
        .unwrap();
    assert_eq!(slice_guest, guest);
}

#[test]
fn rgb_gob_boundary_splits_preserve_padding() {
    let layout = TextureLayout::new(descriptor(6, 1)).unwrap();
    let host: Vec<_> = (0..72).collect();
    let mut guest = vec![165; layout.guest_size()];
    layout.swizzle(&host, &mut guest).unwrap();
    for (guest_start, host_start, length) in [
        (0, 0, 16),
        (32, 16, 16),
        (256, 32, 16),
        (288, 48, 16),
        (512, 64, 8),
    ] {
        assert_eq!(
            &guest[guest_start..guest_start + length],
            &host[host_start..host_start + length]
        );
    }
    assert!(guest[520..].iter().all(|&v| v == 165));
    let mut decoded = [0; 72];
    layout.linearize(&guest, &mut decoded).unwrap();
    assert_eq!(decoded.as_slice(), host);
}

#[test]
fn invalid_rgb_buffers_and_selections_keep_destination() {
    let layout = TextureLayout::new(descriptor(7, 9)).unwrap();
    let guest = vec![0; layout.guest_size()];
    let host = vec![0; layout.host_size()];
    let mut destination = vec![165; host.len()];
    // This is the SDK's image_size for width seven, which does not cover
    // the byte-addressed RGB storage. The full initialized capture is larger.
    assert_eq!(
        layout.linearize(&guest[..1024], &mut destination),
        Err(LayoutError::BufferTooSmall {
            required: 2048,
            actual: 1024
        })
    );
    assert!(destination.iter().all(|&v| v == 165));
    let last = destination.len() - 1;
    assert!(matches!(
        layout.linearize(&guest, &mut destination[..last]),
        Err(LayoutError::BufferTooSmall { .. })
    ));
    assert!(destination.iter().all(|&v| v == 165));
    assert_eq!(
        layout.linearize_slice(0, 0, 1, 0, &guest, &mut destination),
        Err(LayoutError::CoordinateOutOfRange)
    );
    assert!(destination.iter().all(|&v| v == 165));
    let mut destination = vec![165; guest.len()];
    assert!(matches!(
        layout.swizzle(&host[..host.len() - 1], &mut destination),
        Err(LayoutError::BufferTooSmall { .. })
    ));
    assert!(destination.iter().all(|&v| v == 165));
    let last = destination.len() - 1;
    assert!(matches!(
        layout.swizzle(&host, &mut destination[..last]),
        Err(LayoutError::BufferTooSmall { .. })
    ));
    assert!(destination.iter().all(|&v| v == 165));
    assert_eq!(
        layout.swizzle_slice(0, 1, 0, 0, &host, &mut destination),
        Err(LayoutError::CoordinateOutOfRange)
    );
    assert!(destination.iter().all(|&v| v == 165));
}

#[test]
fn broader_rgb_geometry_stays_explicitly_unsupported() {
    for shape in 0..8 {
        let mut desc = descriptor(7, 9);
        match shape {
            0 => desc.depth = 2,
            1 => desc.layers = 2,
            2 => desc.levels = 2,
            3 => desc.block_width = 4,
            4 => desc.block_height = 4,
            axis => {
                desc.memory_layout = MemoryLayout::BlockLinear {
                    gob_blocks_x: if axis == 5 { 2 } else { 1 },
                    gob_blocks_y: if axis == 6 { 2 } else { 1 },
                    gob_blocks_z: if axis == 7 { 2 } else { 1 },
                    layer_stride: 0,
                    gob: jinnxd_texture::GobArrangement::Tegra,
                }
            }
        }
        assert_eq!(
            TextureLayout::new(desc).unwrap_err(),
            LayoutError::UnsupportedGeometry,
            "shape {shape}"
        );
    }
    assert_eq!(
        TextureLayout::new(descriptor(u32::MAX, u32::MAX)).unwrap_err(),
        LayoutError::SizeOverflow
    );
}
