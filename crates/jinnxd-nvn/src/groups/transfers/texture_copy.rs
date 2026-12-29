//! Texture copies select one mip and address array layers or volume slices relative to each view.
use super::{
    images::select_one_level,
    region::{REGION_SIZE, Region},
};
use crate::{
    draw::DrawState,
    executor::Executor,
    formats,
    images::Access,
    record::Command,
    texture::{self, RECORD_SIZE, VIEW_SIZE, View},
    unsupported::unsupported,
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};

const ENTRY: &str = "nvnCommandBufferCopyTextureToTexture";
const LINEAR_FILTER: u64 = 1;
const MIRROR_X: u64 = 4;
const MIRROR_Y: u64 = 8;
const MIRROR_Z: u64 = 16;
const SIDE_BYTES: usize = RECORD_SIZE + VIEW_SIZE + REGION_SIZE;

struct Side {
    texture: texture::Texture,
    view: View,
    region: Region,
    format: u32,
    block: formats::Block,
    bounds: [u32; 2],
}

impl Side {
    fn read(data: &[u8]) -> Result<Self, HostDriverError> {
        let texture = texture::read_record(data[..RECORD_SIZE].try_into().unwrap())
            .ok_or_else(|| unsupported(ENTRY, "a null texture"))?;
        let mut view = View::from_bytes(
            data[RECORD_SIZE..RECORD_SIZE + VIEW_SIZE]
                .try_into()
                .unwrap(),
        );
        let mut region = Region::from_bytes(&data[RECORD_SIZE + VIEW_SIZE..]);
        let description = &texture.description;
        select_one_level(&mut view, description);
        if u32::from(view.base_level) >= description.levels.max(1) {
            return Err(unsupported(ENTRY, "a mip outside its texture"));
        }
        let mut bounds = [description.width, description.height].map(|extent| {
            extent
                .checked_shr(view.base_level.into())
                .unwrap_or(0)
                .max(1)
        });
        match view.target {
            texture::TARGET_1D_ARRAY => {
                region.z = region.y;
                region.depth = region.height;
                region.y = 0;
                region.height = 1;
                bounds[1] = 1;
            }
            texture::TARGET_CUBEMAP | texture::TARGET_CUBEMAP_ARRAY => {
                view.target = texture::TARGET_2D_ARRAY
            }
            // A 2D array view of the volume gives the transfer its physical Z range.
            texture::TARGET_3D => view.set |= texture::VIEW_ATTACHMENT,
            _ => {}
        }
        let format = view.format_of(&texture);
        let block =
            formats::block(format).ok_or_else(|| unsupported(ENTRY, "an unknown copy format"))?;
        Ok(Self {
            texture,
            block,
            view,
            region,
            format,
            bounds,
        })
    }

    /// Both ends fit the native view fields before the copy starts walking its layers.
    fn check_layers(&self, first: i64, last: i64) -> Result<(), HostDriverError> {
        let layers = if self.view.target == texture::TARGET_3D {
            self.texture
                .description
                .depth
                .checked_shr(self.view.base_level.into())
                .unwrap_or(0)
                .max(1)
        } else {
            texture::layers(&self.texture.description)
        };
        if first.min(last) < 0 || first.max(last) >= i64::from(layers.min(u32::from(u16::MAX) + 1))
        {
            return Err(unsupported(ENTRY, "a copy outside the texture's layers"));
        }
        Ok(())
    }

    /// The copy engine rounds the offset and extent independently into whole storage blocks.
    fn block_coordinates(&mut self) -> Result<(), HostDriverError> {
        let align = |n: i32, block: u32| -> Result<i32, HostDriverError> {
            let n = i64::from(n);
            let b = i64::from(block);
            let rounded = if block.is_power_of_two() {
                (n + b - 1) & -b
            } else {
                (n + b - 1).div_euclid(b) * b
            };
            rounded
                .try_into()
                .map_err(|_| unsupported(ENTRY, "a block range past the coordinate limit"))
        };
        self.region.x = align(self.region.x, self.block.width)?;
        self.region.y = align(self.region.y, self.block.height)?;
        self.region.width = align(self.region.width, self.block.width)?;
        self.region.height = align(self.region.height, self.block.height)?;
        Ok(())
    }
}

pub(super) fn copy_texture(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let (source, destination) = data.split_at(SIDE_BYTES);
    let mut source = Side::read(source)?;
    let mut destination = Side::read(destination)?;
    let count = destination.region.depth;
    if count == 0 || destination.region.width == 0 || destination.region.height == 0 {
        return Ok(());
    }
    if source.region.depth < 0 {
        return Err(unsupported(ENTRY, "a negative copy depth"));
    }
    let mut flags = command.argument(6);
    if source.block.width > 1 {
        source.block_coordinates()?;
        destination.block_coordinates()?;
        flags &= !(MIRROR_X | MIRROR_Y | MIRROR_Z);
    }
    let Some(area) = CopyArea::new(&source, &destination, flags)? else {
        return Ok(());
    };
    let count = u16::try_from(count)
        .map_err(|_| unsupported(ENTRY, "a copy depth beyond the view range"))?;
    let source_base = i64::from(source.view.first_layer) + i64::from(source.region.z);
    let destination_base =
        i64::from(destination.view.first_layer) + i64::from(destination.region.z);
    let depth = i64::from(source.region.depth);
    let (first, depth) = if flags & MIRROR_Z != 0 {
        (source_base + depth - 1, -depth)
    } else {
        (source_base, depth)
    };
    let step = if depth == i64::from(count) {
        1
    } else if count == 1 {
        0
    } else {
        depth / i64::from(count)
    };
    let last = i64::from(count) - 1;
    source.check_layers(first, first + last * step)?;
    destination.check_layers(destination_base, destination_base + last)?;
    let span = if step == 1 { count } else { 1 };
    source.view.layer_count = span;
    destination.view.layer_count = span;
    for slice in (0..count).step_by(usize::from(span)) {
        source.view.first_layer = (first + i64::from(slice) * step) as u16;
        destination.view.first_layer = (destination_base + i64::from(slice)) as u16;
        copy_layers(
            &mut executor.draws,
            &source,
            &destination,
            &area,
            flags & LINEAR_FILTER != 0,
        )?;
    }
    executor.refresh_widened()
}

/// The destination pixels written by every layer, and the source offset for a one-to-one copy.
struct CopyArea {
    source: [[i32; 2]; 2],
    destination: [[i32; 2]; 2],
    rect: [u32; 4],
    direct: Option<[u32; 2]>,
}
impl CopyArea {
    fn new(source: &Side, destination: &Side, flags: u64) -> Result<Option<Self>, HostDriverError> {
        let [mut start, mut end] = source.region.corners()?;
        for (axis, mirror) in [MIRROR_X, MIRROR_Y].into_iter().enumerate() {
            if flags & mirror != 0 {
                std::mem::swap(&mut start[axis], &mut end[axis]);
            }
        }
        let destination_corners = destination.region.corners()?;
        let clipped = |i: usize, n: i32| n.clamp(0, destination.bounds[i] as i32) as u32;
        let [x, y] =
            [0, 1].map(|i| clipped(i, destination_corners[0][i].min(destination_corners[1][i])));
        let [right, bottom] =
            [0, 1].map(|i| clipped(i, destination_corners[0][i].max(destination_corners[1][i])));
        let extent = [right - x, bottom - y];
        if extent.contains(&0) {
            return Ok(None);
        }
        // Destination clipping translates the source equally at unit scale.
        let from = [0, 1].map(|i| {
            i64::from(start[i]) + i64::from([x, y][i]) - i64::from(destination_corners[0][i])
        });
        let block = [source.block.width, source.block.height];
        let direct = (0..2).all(|i| {
            end[i] > start[i]
                && i64::from(end[i]) - i64::from(start[i])
                    == i64::from(destination_corners[1][i]) - i64::from(destination_corners[0][i])
                && from[i] >= 0
                && (from[i] + i64::from(extent[i]) <= i64::from(source.bounds[i])
                    || (source.block.width > 1
                        && from[i] + i64::from(extent[i])
                            <= i64::from(source.bounds[i].next_multiple_of(block[i]))))
        });
        let mut source_corners = [start, end];
        let mut destination_corners = destination_corners;
        // A clipped scale still fits a native blit when both source endpoints land on texel
        // boundaries. Fractional endpoints retain the original rectangles for the shader.
        if !direct {
            for axis in 0..2 {
                let edge = [destination_corners[0][axis], destination_corners[1][axis]];
                let clipped = edge.map(|n| clipped(axis, n) as i32);
                if edge == clipped {
                    continue;
                }
                let run = i64::from(edge[1]) - i64::from(edge[0]);
                let rise = i64::from(end[axis]) - i64::from(start[axis]);
                let scaled = clipped.map(|n| (i64::from(n) - i64::from(edge[0])) * rise);
                if scaled.iter().all(|n| n % run == 0) {
                    for i in 0..2 {
                        destination_corners[i][axis] = clipped[i];
                        source_corners[i][axis] = (i64::from(start[axis]) + scaled[i] / run) as i32;
                    }
                }
            }
        }
        Ok(Some(Self {
            source: source_corners,
            destination: destination_corners,
            rect: [x, y, extent[0], extent[1]],
            direct: direct.then(|| from.map(|n| n as u32)),
        }))
    }
}

fn copy_layers(
    draws: &mut DrawState,
    source: &Side,
    destination: &Side,
    area: &CopyArea,
    linear: bool,
) -> Result<(), HostDriverError> {
    let [x, y, width, height] = area.rect;
    let volume =
        source.view.target == texture::TARGET_3D || destination.view.target == texture::TARGET_3D;
    if let Some(from) = area.direct
        && !volume
        && formats::ASTC.contains(&source.format)
        && source.format == destination.format
        && draws.copy_compressed_layers(
            (&source.texture, &source.view, from),
            (&destination.texture, &destination.view, [x, y]),
            [width, height],
            ENTRY,
        )?
    {
        return Ok(());
    }
    let input = draws.image_view(&source.texture, &source.view, Access::Read, ENTRY)?;
    draws.admit_resolve(&input, destination.texture.image)?;
    let output = draws.image_region_view(
        &destination.texture,
        &destination.view,
        Access::Written,
        (Some(area.rect), None),
        ENTRY,
    )?;
    if let Some(from) = area.direct
        && input.format() == output.format()
        && input.format() == input.image().info().format
        && output.format() == output.image().info().format
        && input.image().info().samples == output.image().info().samples
    {
        let slices = if volume {
            u32::from(source.view.layer_count)
        } else {
            1
        };
        draws.recorder().copy_image_region(
            &input,
            &output,
            (
                [from[0], from[1], 0],
                [x, y, 0],
                [
                    width.min(source.bounds[0] - from[0]),
                    height.min(source.bounds[1] - from[1]),
                    slices,
                ],
            ),
        );
    } else {
        draws.recorder().copy_image_scaled(
            &input,
            &output,
            (area.source, area.destination),
            linear,
        )?;
    }
    draws.discard_unmapped_copy(destination.texture.image, &output, (area.rect, None))
}
