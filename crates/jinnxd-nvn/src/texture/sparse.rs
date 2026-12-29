//! Guest sparse tiles. One tile spans 64 KiB of GOBs. The format, sample
//! count and target determine its dimensions in texels.
use super::{
    Description, Driver, LINEAR, SPARSE, TARGET_1D, TARGET_1D_ARRAY, TARGET_3D, TARGET_BUFFER,
    VIDEO_DECODE, formats, guest, read_description, sample_extent, storage, with_texture,
};
use jinnxd_cpu::guest::HostCall;
use jinnxd_texture::{GOB_ROW_BYTES, GOB_ROWS, GobArrangement};

pub(super) struct Tile {
    pub(super) gob_logarithms: [u32; 3],
    extent: [u32; 3],
    levels: u32,
}

/// The leading mip levels at least one tile wide, high and deep. Layers keep
/// their count as dimensions halve. API 231 flag 11 rounds odd extents up.
pub(super) fn tile(description: &Description, block: formats::Block) -> Option<Tile> {
    if description.flags & SPARSE == 0
        || description.flags & (VIDEO_DECODE | LINEAR) != 0
        || matches!(
            description.target,
            TARGET_1D | TARGET_1D_ARRAY | TARGET_BUFFER
        )
        || block.bytes == 12
    {
        return None;
    }
    let volume = description.target == TARGET_3D;
    let gob_logarithms = if volume {
        match block.bytes {
            8 | 16 => [2, 1, 4],
            4 => [1, 2, 4],
            _ => [0, 2, 5],
        }
    } else {
        match block.bytes {
            2 | 4 => [3, 4, 0],
            8 | 16 => [4, 3, 0],
            _ => [2, 5, 0],
        }
    };
    let [x, y, z] = gob_logarithms;
    let (across, down) = sample_extent(description.samples);
    let extent = [
        ((GOB_ROW_BYTES as u32 / block.bytes) << x) / across * block.width,
        ((GOB_ROWS as u32) << y) / down * block.height,
        1 << z,
    ];
    let rounded = description.gob == GobArrangement::Turing && description.flags & (1 << 11) != 0;
    let halve = |value: u32| (value >> 1) + (u32::from(rounded) & value);
    let (mut width, mut height, mut depth) =
        (description.width, description.height, description.depth);
    let mut levels = 0;
    while levels < description.levels
        && width >= extent[0]
        && height >= extent[1]
        && depth >= extent[2]
    {
        levels += 1;
        width = halve(width);
        height = halve(height);
        if volume {
            depth = halve(depth);
        }
    }
    (levels != 0).then_some(Tile {
        gob_logarithms,
        extent,
        levels,
    })
}

/// Whether this texture has any explicitly tiled mip levels before its packed tail.
pub(crate) fn has_sparse_tiles(description: &Description) -> bool {
    description.flags & SPARSE != 0
        && formats::block(description.format)
            .and_then(|block| tile(description, block))
            .is_some()
}

fn write_layout(call: &mut HostCall<'_>, description: Description) -> guest::Result {
    let block = formats::block(description.format)
        .ok_or_else(|| storage::missing(call, "sparse tile layout for this texture format"))?;
    let words = tile(&description, block).map_or([0; 4], |tile| {
        let [width, height, depth] = tile.extent;
        [tile.levels, width, height, depth]
    });
    let destination = guest::argument(call, 1);
    guest::write(
        call,
        destination,
        words.map(u32::to_le_bytes).as_flattened(),
    )
}

pub(super) fn builder_layout(call: &mut HostCall<'_>) -> guest::Result {
    let driver = Driver::enter(call);
    let builder = guest::argument(call, 0);
    let description = read_description(call, builder, driver.release().family.gob)?;
    write_layout(call, description)
}

pub(super) fn texture_layout(call: &mut HostCall<'_>) -> guest::Result {
    let description = with_texture(call, |texture| texture.description)?;
    write_layout(call, description)
}
