use super::*;
use crate::{GobArrangement, TextureDescriptor};

/// A block-linear 2D array of `size` texels in blocks of `block` texels of
/// `bytes` bytes, with GOB blocks of `gob_blocks_y`.
fn layout(size: [u32; 2], block: [u32; 2], bytes: u32, gob_blocks_y: u32) -> TextureLayout {
    TextureLayout::new(TextureDescriptor {
        width: size[0],
        height: size[1],
        depth: 1,
        levels: 4,
        layers: 3,
        block_width: block[0],
        block_height: block[1],
        bytes_per_block: bytes,
        memory_layout: MemoryLayout::BlockLinear {
            gob_blocks_y,
            gob_blocks_z: 1,
            gob_blocks_x: 1,
            layer_stride: 0,
            gob: GobArrangement::Turing,
        },
    })
    .unwrap()
}

/// A block-linear 3D texture of `size` texels in blocks of `block` texels of
/// `bytes` bytes, with GOB blocks of `gob_blocks` in Y and Z.
fn volume(size: [u32; 3], block: [u32; 2], bytes: u32, gob_blocks: [u32; 2]) -> TextureLayout {
    TextureLayout::new(TextureDescriptor {
        width: size[0],
        height: size[1],
        depth: size[2],
        levels: 3,
        layers: 1,
        block_width: block[0],
        block_height: block[1],
        bytes_per_block: bytes,
        memory_layout: MemoryLayout::BlockLinear {
            gob_blocks_y: gob_blocks[0],
            gob_blocks_z: gob_blocks[1],
            gob_blocks_x: 1,
            layer_stride: 0,
            gob: GobArrangement::Tegra,
        },
    })
    .unwrap()
}

/// The texture bytes of the GOB that holds block `(x, y, z)` of `mip`.
fn gob_bytes(
    layout: &TextureLayout,
    mip: &MipLayout,
    layer: u32,
    (x, y, z): (usize, u32, u32),
) -> Range<usize> {
    let bpp = layout.desc.bytes_per_block as usize;
    let start = layout.byte_offset_unchecked(mip, layer, x * bpp / 64 * 64, y / 8 * 8, z);
    start..start + GOB_BYTES
}

/// Regions are the geometry of page loads and of residency pairing: a block
/// lies in exactly one region when its GOB's bytes all lie in the range, and
/// in none otherwise, and a region's linear blocks are the bytes the layout
/// puts at each block, in 2D levels and in the slices of 3D ones.
#[test]
fn regions_hold_exactly_the_whole_gobs_of_a_range() {
    let layouts = [
        // ASTC 8x8: four blocks per GOB row, GOB blocks of 16.
        layout([1000, 600], [8, 8], 16, 16),
        // R8: 64 blocks per GOB row, GOB blocks of 2.
        layout([300, 70], [1, 1], 1, 2),
        // RGBA8 with one GOB per block.
        layout([130, 40], [1, 1], 4, 1),
        // BC6H volume: four blocks per GOB row, GOB blocks of 2 by 4 slices,
        // with partial blocks in every axis and a cut-short last slab.
        volume([200, 72, 21], [4, 4], 16, [2, 4]),
        // R8 volume: 64 blocks per GOB row, GOB blocks of 1 by 8 slices.
        volume([130, 20, 13], [1, 1], 1, [1, 8]),
    ];
    for layout in &layouts {
        let size = layout.guest_size();
        let guest: Vec<u8> = (0..size).map(|n| (n * 7 + n / 251) as u8).collect();
        let ranges = [
            0..size,
            4096..3 * 4096,
            1000..size - 777,
            layout.layer_stride() - 4096..(layout.layer_stride() + 8192).min(size),
            size / 2..size / 2 + 512,
        ];
        for range in ranges {
            let regions: Vec<_> = layout.texel_regions(range.clone()).unwrap().collect();
            let d = layout.desc;
            for layer in 0..d.layers {
                for (level, mip) in (0u32..).zip(&layout.mips) {
                    let (width, height) = (mip.width_blocks as usize, mip.height_blocks as usize);
                    let index =
                        |x: usize, y: u32, z: u32| (z as usize * height + y as usize) * width + x;
                    let mut covered = vec![0u32; width * height * mip.depth as usize];
                    for region in regions
                        .iter()
                        .filter(|r| (r.layer, r.level) == (layer, level))
                    {
                        let (columns, rows) = layout.region_blocks(*region);
                        let slices = region.offset[2]..region.offset[2] + region.extent[2];
                        let mut host = vec![0; layout.region_size(*region)];
                        layout
                            .linearize_region(
                                *region,
                                range.start,
                                &guest[range.clone()],
                                &mut host,
                            )
                            .unwrap();
                        let bpp = d.bytes_per_block as usize;
                        let mut linear = host.chunks_exact(bpp);
                        for z in slices {
                            for y in rows.clone() {
                                for x in columns.clone() {
                                    covered[index(x, y, z)] += 1;
                                    let at =
                                        layout.byte_offset_unchecked(mip, layer, x * bpp, y, z);
                                    assert_eq!(linear.next().unwrap(), &guest[at..at + bpp]);
                                }
                            }
                        }
                        let mut back = vec![0; guest.len()];
                        let bytes = layout.region_bytes(*region).unwrap();
                        let enclosing = layout.enclosing_gobs(*region).unwrap();
                        assert!(bytes.start <= enclosing.start && enclosing.end <= bytes.end);
                        layout.swizzle_region(*region, 0, &host, &mut back).unwrap();
                        for (at, (&written, &original)) in back.iter().zip(&guest).enumerate() {
                            if written != 0 {
                                assert_eq!(written, original, "byte {at} of {region:?}");
                                assert!(enclosing.contains(&at));
                            }
                        }
                    }
                    for z in 0..mip.depth {
                        for y in 0..mip.height_blocks {
                            for x in 0..width {
                                let gob = gob_bytes(layout, mip, layer, (x, y, z));
                                let whole = range.start <= gob.start && gob.end <= range.end;
                                assert_eq!(
                                    covered[index(x, y, z)],
                                    u32::from(whole),
                                    "layer {layer} level {level} block ({x}, {y}, {z}) of {range:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// An 8192x8192 array of 68 layers and 14 levels in blocks of `block`
/// texels of 16 bytes, with GOB blocks of `gob_blocks_y` and layers aligned
/// to 64 KiB by the GOB blocks in X.
fn huge_array(block: u32, gob_blocks_y: u32) -> TextureLayout {
    TextureLayout::new(TextureDescriptor {
        width: 8192,
        height: 8192,
        depth: 1,
        levels: 14,
        layers: 68,
        block_width: block,
        block_height: block,
        bytes_per_block: 16,
        memory_layout: MemoryLayout::BlockLinear {
            gob_blocks_y,
            gob_blocks_z: 1,
            gob_blocks_x: (1 << 16) / (512 * gob_blocks_y),
            layer_stride: 0,
            gob: GobArrangement::Tegra,
        },
    })
    .unwrap()
}

/// The surfaces Mario Kart World's 2D-engine blits write, at their offsets
/// in its BC6H and ASTC 8x8 arrays, address levels of those arrays: a copy
/// that finds no region loses its blocks.
#[test]
fn copy_surfaces_of_huge_arrays_address_their_levels() {
    let surface = |offset, size: u32, gob_blocks_y| BlockSurface {
        offset,
        width_bytes: size as usize * 16,
        height: size,
        gob_blocks_y,
        gob: GobArrangement::Tegra,
    };
    let region = |layout: &TextureLayout, surface, blocks| {
        let region = layout.surface_region(surface, 16, blocks).unwrap();
        (region.layer, region.level, region.offset, region.extent)
    };
    let bc6h = huge_array(4, 16);
    assert_eq!(
        region(&bc6h, surface(0x540_0000, 256, 16), [0, 0, 45, 128]),
        (0, 3, [0, 0, 0], [180, 512, 1])
    );
    assert_eq!(
        region(&bc6h, surface(0xa96_0000, 256, 16), [0, 0, 128, 114]),
        (1, 3, [0, 0, 0], [512, 456, 1])
    );
    let astc = huge_array(8, 8);
    assert_eq!(
        region(&astc, surface(0x150_0000, 128, 8), [0, 0, 128, 45]),
        (0, 3, [0, 0, 0], [1024, 360, 1])
    );
    for (level, offset, size, gob_blocks_y) in [
        (4, 0x154_0000, 64, 8),
        (5, 0x155_0000, 32, 4),
        (6, 0x155_4000, 16, 2),
    ] {
        assert_eq!(
            region(
                &astc,
                surface(offset, size, gob_blocks_y),
                [0, 0, size, size]
            ),
            (0, level, [0, 0, 0], [size * 8, size * 8, 1])
        );
    }
}

/// A shift by whole rows of GOB blocks keeps texel positions only while both
/// ranges stay in rows the level's texel height holds in full.
#[test]
fn shifts_into_a_cut_short_block_row_move_texels() {
    // ASTC 8x8 at 512x190: 24 block rows, so the third row of GOB blocks
    // holds 62 of its 64 texel rows.
    let layout = layout([512, 190], [8, 8], 16, 1);
    let row = layout.mips[0].row_of_gobs;
    let extents = |start: usize| -> Vec<_> {
        let regions = layout.texel_regions(start..start + row).unwrap();
        regions.map(|region| region.extent).collect()
    };
    assert!(layout.texel_positions_window(0, row, row).0);
    assert_eq!(extents(0), extents(row));
    assert!(!layout.texel_positions_window(row, 2 * row, GOB_BYTES).0);
    assert_ne!(extents(row), extents(2 * row));
}
