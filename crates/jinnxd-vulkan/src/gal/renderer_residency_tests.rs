//! Sparse-resident textures through the renderer's residency commands.
use super::*;
use crate::graphics::{ImageInfo, ImageRegion, ImageResidency};

const RED: [u8; 4] = [255, 0, 0, 255];

/// A sparse-resident RGBA8 2D array texture, or none on a device without
/// sparse-resident images.
fn sparse_texture(
    renderer: &ThreadedRenderer,
    size: u32,
    mip_levels: u32,
    layers: u32,
) -> Option<crate::gal::Texture> {
    if !renderer.device().capabilities().sparse_resident_images {
        return None;
    }
    let image = ImageInfo {
        kind: vk::ImageType::TYPE_2D,
        cube: false,
        format: vk::Format::R8G8B8A8_UNORM,
        extent: [size, size, 1],
        mip_levels,
        layers,
        samples: vk::SampleCountFlags::TYPE_1,
        usage: vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST,
        residency: ImageResidency::Sparse,
    };
    let info = crate::gal::TextureInfo {
        image,
        format: crate::Format::R8G8B8A8Unorm,
        samples: 1,
    };
    Some(
        renderer
            .create_texture_with_view_formats(info, &[], false)
            .unwrap(),
    )
}
fn view(
    renderer: &ThreadedRenderer,
    texture: &crate::gal::Texture,
    level: u32,
    layer: u32,
) -> crate::gal::TextureView {
    renderer
        .create_texture_view(
            texture.clone(),
            graphics::ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips: level..level + 1,
                layers: layer..layer + 1,
                components: vk::ComponentMapping::default(),
            },
        )
        .unwrap()
}
fn texels(renderer: &ThreadedRenderer, view: &crate::gal::TextureView) -> Vec<[u8; 4]> {
    renderer
        .with_texture_data(view, None, |bytes| {
            bytes
                .chunks_exact(4)
                .map(|texel| texel.try_into().unwrap())
                .collect()
        })
        .unwrap()
}
fn whole_level(size: u32) -> ImageRegion {
    ImageRegion {
        level: 0,
        first_layer: 0,
        layer_count: 1,
        offset: [0, 0, 0],
        extent: [size, size, 1],
    }
}

/// The size of a texture whose level 0 is 256 RGBA8 tiles of 128x128
/// texels: one pool chunk.
const CHUNK_TEXTURE: u32 = 2048;

/// A new texture with a whole chunk of resident tiles, filled with red.
fn red_chunk(renderer: &ThreadedRenderer) -> Option<crate::gal::Texture> {
    let texture = sparse_texture(renderer, CHUNK_TEXTURE, 1, 1)?;
    let level_view = view(renderer, &texture, 0, 0);
    renderer
        .make_texture_resident(&texture, &[whole_level(CHUNK_TEXTURE)])
        .unwrap();
    renderer
        .set_texture_data(
            level_view.id(),
            RED.repeat((CHUNK_TEXTURE * CHUNK_TEXTURE) as usize).into(),
        )
        .unwrap();
    assert!(
        texels(renderer, &level_view)
            .iter()
            .all(|texel| *texel == RED)
    );
    Some(texture)
}
/// Makes all of a new texture resident on the pool's existing tiles,
/// uploads 64x64 texels at its origin, and checks that only those hold
/// data.
fn reuse_tiles_in_a_new_texture(renderer: &ThreadedRenderer) {
    let texture = sparse_texture(renderer, CHUNK_TEXTURE, 1, 1).unwrap();
    let level_view = view(renderer, &texture, 0, 0);
    let before = renderer.device().memory_stats().physical_bytes;
    renderer
        .make_texture_resident(&texture, &[whole_level(CHUNK_TEXTURE)])
        .unwrap();
    renderer
        .set_texture_data_region(
            level_view.id(),
            RED.repeat(64 * 64).into(),
            [0, 0, 0],
            [64, 64, 1],
            0,
        )
        .unwrap();
    for (index, texel) in texels(renderer, &level_view).iter().enumerate() {
        let (x, y) = (index as u32 % CHUNK_TEXTURE, index as u32 / CHUNK_TEXTURE);
        let uploaded = x < 64 && y < 64;
        assert_eq!(*texel, if uploaded { RED } else { [0; 4] }, "({x}, {y})");
    }
    assert_eq!(renderer.device().memory_stats().physical_bytes, before);
}

/// Released tiles read zero and return to the pool zeroed: a new texture
/// bound on them, with no new memory, reads zero outside its upload rather
/// than the released texture's data.
#[test]
#[ignore = "requires native sparse residency and Khronos validation"]
fn released_tiles_return_to_the_pool_reading_zero() {
    with_gpu_thread(|renderer| {
        let Some(texture) = red_chunk(renderer) else {
            return;
        };
        let level_view = view(renderer, &texture, 0, 0);
        renderer
            .release_texture_regions(&texture, &[whole_level(CHUNK_TEXTURE)])
            .unwrap();
        assert!(
            texels(renderer, &level_view)
                .iter()
                .all(|texel| *texel == [0; 4])
        );
        // That read completed the work before the release; the unbind
        // queues when the next submission retires it.
        texels(renderer, &level_view);
        reuse_tiles_in_a_new_texture(renderer);
    });
}

/// Tiles a deleted texture left bound return to the pool and are zeroed
/// before reuse: a new texture bound on them, with no new memory, reads
/// zero outside its upload rather than the deleted texture's data.
#[test]
#[ignore = "requires native sparse residency and Khronos validation"]
fn tiles_of_a_deleted_texture_are_zeroed_for_reuse() {
    with_gpu_thread(|renderer| {
        let Some(texture) = red_chunk(renderer) else {
            return;
        };
        drop(texture);
        reuse_tiles_in_a_new_texture(renderer);
    });
}

/// The texels of a rectangle of `extent` at `offset` in a level, each tile
/// of [`TILE`] texels one colour that names its layer, level and place.
fn tile_colours(layer: u32, level: u32, offset: [u32; 2], extent: [u32; 2]) -> Vec<[u8; 4]> {
    (offset[1]..offset[1] + extent[1])
        .flat_map(|y| (offset[0]..offset[0] + extent[0]).map(move |x| (x, y)))
        .map(|(x, y)| {
            let (column, row) = (x / TILE, y / TILE);
            [
                (column * 16) as u8,
                (row * 16) as u8,
                (layer * 64 + level * 32 + 1) as u8,
                255,
            ]
        })
        .collect()
}
/// The RGBA8 tile size, in texels, of the standard sparse block shape.
const TILE: u32 = 128;

fn region(level: u32, layer: u32, offset: [u32; 2], extent: [u32; 2]) -> ImageRegion {
    ImageRegion {
        level,
        first_layer: layer,
        layer_count: 1,
        offset: [offset[0], offset[1], 0],
        extent: [extent[0], extent[1], 1],
    }
}

/// Binds that name several tiles keep each tile's data while other tiles of
/// the same bind unbind and their memory goes to other tiles: a bind whose
/// memory returned to the pool while some of its tiles were bound, or one
/// that names the wrong tiles or memory, shows other tiles' colours or zero
/// where a tile kept its data. Level 0 of layer 1 binds in whole rows over
/// the rest of a part-used chunk and a second chunk, and layer 0 binds into
/// the memory that the released rectangles leave free.
#[test]
#[ignore = "requires native sparse residency and Khronos validation"]
fn partly_released_binds_keep_their_tiles_data() {
    with_gpu_thread(|renderer| {
        let Some(texture) = sparse_texture(renderer, CHUNK_TEXTURE, 2, 2) else {
            return;
        };
        let (size, half) = (CHUNK_TEXTURE, CHUNK_TEXTURE / 2);
        let views = [[0, 0], [1, 0], [1, 1]]
            .map(|[layer, level]| (layer, level, view(renderer, &texture, level, layer)));
        let level_size = |level: u32| size >> level;
        // 60 tiles of level 1 first, so that level 0 takes whole rows of
        // the rest of the chunk, then of a second one.
        let level_1 = [
            region(1, 1, [0, 0], [half, 7 * TILE]),
            region(1, 1, [0, 7 * TILE], [4 * TILE, TILE]),
        ];
        renderer.make_texture_resident(&texture, &level_1).unwrap();
        renderer
            .make_texture_resident(&texture, &[region(0, 1, [0, 0], [size, size])])
            .unwrap();
        let upload = |layer: u32, level: u32, offset: [u32; 2], extent: [u32; 2]| {
            let view = &views
                .iter()
                .find(|(l, m, _)| (*l, *m) == (layer, level))
                .unwrap()
                .2;
            let bytes = tile_colours(layer, level, offset, extent).concat();
            renderer
                .set_texture_data_region(
                    view.id(),
                    bytes.into(),
                    [offset[0], offset[1], 0],
                    [extent[0], extent[1], 1],
                    0,
                )
                .unwrap();
        };
        upload(1, 0, [0, 0], [size, size]);
        upload(1, 1, [0, 0], [half, 7 * TILE]);
        upload(1, 1, [0, 7 * TILE], [4 * TILE, TILE]);
        renderer
            .release_texture_regions(&texture, &level_1)
            .unwrap();
        renderer
            .release_texture_regions(&texture, &[region(0, 1, [0, 0], [half, size])])
            .unwrap();
        // Reads complete the work before the releases, so the next
        // residency change queues their unbinds and frees their memory.
        for (_, _, view) in &views {
            texels(renderer, view);
        }
        renderer
            .make_texture_resident(&texture, &[region(0, 0, [0, 0], [size, size])])
            .unwrap();
        renderer
            .make_texture_resident(&texture, &[region(0, 1, [0, 0], [TILE, TILE])])
            .unwrap();
        upload(0, 0, [0, 0], [size, size]);
        upload(1, 0, [0, 0], [TILE, TILE]);
        for (layer, level, view) in &views {
            let extent = level_size(*level);
            let expected = tile_colours(*layer, *level, [0, 0], [extent, extent]);
            for (index, (texel, colour)) in texels(renderer, view).iter().zip(expected).enumerate()
            {
                let (x, y) = (index as u32 % extent, index as u32 / extent);
                let resident = match (layer, level) {
                    (0, 0) => true,
                    (1, 0) => x >= half || (x < TILE && y < TILE),
                    _ => false,
                };
                let expected = if resident { colour } else { [0; 4] };
                assert_eq!(*texel, expected, "layer {layer} level {level} ({x}, {y})");
            }
        }
    });
}

/// When the device has no memory for a new chunk, a rectangle binds in part
/// rows over free runs shorter than its rows rather than stay unbound and
/// read zero: here rows of 16 tiles over the 8-tile runs that released half
/// rows leave free, with the next two chunk allocations failing.
#[test]
#[ignore = "requires native sparse residency and Khronos validation"]
fn out_of_memory_binds_part_rows_on_free_tiles() {
    with_gpu_thread(|renderer| {
        let Some(texture) = sparse_texture(renderer, CHUNK_TEXTURE, 1, 2) else {
            return;
        };
        let (size, half) = (CHUNK_TEXTURE, CHUNK_TEXTURE / 2);
        let views = [0, 1].map(|layer| view(renderer, &texture, 0, layer));
        let upload = |layer: u32, extent: [u32; 2]| {
            let bytes = tile_colours(layer, 0, [0, 0], extent).concat();
            renderer
                .set_texture_data_region(
                    views[layer as usize].id(),
                    bytes.into(),
                    [0, 0, 0],
                    [extent[0], extent[1], 1],
                    0,
                )
                .unwrap();
        };
        // One bind of 8 tiles per half row, in tile order.
        let halves =
            |x: u32| (0..size / TILE).map(move |row| region(0, 0, [x, row * TILE], [half, TILE]));
        for region in halves(0)
            .zip(halves(half))
            .flat_map(|(left, right)| [left, right])
        {
            renderer.make_texture_resident(&texture, &[region]).unwrap();
        }
        upload(0, [size, size]);
        let left: Vec<_> = halves(0).collect();
        renderer.release_texture_regions(&texture, &left).unwrap();
        // Reads complete the work before the release, so the next residency
        // change frees the left halves' runs.
        texels(renderer, &views[0]);
        texels(renderer, &views[0]);
        crate::fault::fail_times(crate::fault::FaultPoint::MemoryAllocate, 2);
        renderer
            .make_texture_resident(&texture, &[region(0, 1, [0, 0], [size, 2 * TILE])])
            .unwrap();
        upload(1, [size, 2 * TILE]);
        for (layer, view) in [0, 1].into_iter().zip(&views) {
            let expected = tile_colours(layer, 0, [0, 0], [size, size]);
            for (index, (texel, colour)) in texels(renderer, view).iter().zip(expected).enumerate()
            {
                let (x, y) = (index as u32 % size, index as u32 / size);
                let resident = if layer == 0 { x >= half } else { y < 2 * TILE };
                let expected = if resident { colour } else { [0; 4] };
                assert_eq!(*texel, expected, "layer {layer} ({x}, {y})");
            }
        }
    });
}
