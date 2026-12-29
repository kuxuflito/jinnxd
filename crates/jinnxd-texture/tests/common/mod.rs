use jinnxd_texture::{MemoryLayout, TextureDescriptor, TextureExtent, TextureLayout};

/// Size fixture storage through the public layout boundary before measurement.
pub fn linear_bytes(extent: TextureExtent, block: [u32; 2], bytes: u32) -> usize {
    TextureLayout::new(TextureDescriptor {
        width: extent.width,
        height: extent.height,
        depth: extent.depth,
        levels: extent.levels,
        layers: extent.layers,
        block_width: block[0],
        block_height: block[1],
        bytes_per_block: bytes,
        memory_layout: MemoryLayout::BlockLinear {
            gob_blocks_y: 1,
            gob_blocks_z: 1,
            gob_blocks_x: 1,
            layer_stride: 0,
            gob: jinnxd_texture::GobArrangement::Tegra,
        },
    })
    .unwrap()
    .host_size()
}
