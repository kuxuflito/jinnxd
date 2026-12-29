//! GOB segment order of both arrangements against the sector maps in Mesa's
//! NIL tiling (`TegraColor` and `TuringColor2D`): each 16-byte segment of a
//! 64-byte by 8-row GOB holds one row's 16 bytes.
use jinnxd_texture::{
    GobArrangement, MemoryLayout, SurfaceLayout, TextureDescriptor, TextureLayout,
};

/// The segment that holds byte `x` of row `y` in one GOB.
fn documented_segment(gob: GobArrangement, x: u32, y: u32) -> u32 {
    let half = (x / 32) * 16;
    match gob {
        GobArrangement::Tegra => half + (y / 2) * 4 + ((x % 32) / 16) * 2 + y % 2,
        GobArrangement::Turing => half + (y / 4) * 8 + ((x % 32) / 16) * 4 + y % 4,
    }
}

fn one_gob(gob: GobArrangement) -> TextureLayout {
    TextureLayout::new(TextureDescriptor {
        width: 64,
        height: 8,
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
            gob,
        },
    })
    .unwrap()
}

#[test]
fn gob_segments_follow_the_documented_sector_maps() {
    for gob in [GobArrangement::Tegra, GobArrangement::Turing] {
        let layout = one_gob(gob);
        let guest: Vec<u8> = (0..512).map(|offset| (offset / 16) as u8).collect();
        let mut host = vec![0; layout.host_size()];
        layout.linearize(&guest, &mut host).unwrap();
        let surface = SurfaceLayout::block_linear(64, 8, 1, 1, 1, gob).unwrap();
        for y in 0..8 {
            for x in 0..64 {
                let segment = documented_segment(gob, x, y);
                assert_eq!(
                    u32::from(host[(y * 64 + x) as usize]),
                    segment,
                    "{gob:?} {x} {y}"
                );
                assert_eq!(
                    surface.offset(x, y).unwrap(),
                    i64::from(segment * 16 + x % 16)
                );
            }
        }
        let mut swizzled = vec![0; layout.guest_size()];
        layout.swizzle(&host, &mut swizzled).unwrap();
        assert_eq!(swizzled, guest);
    }
}
