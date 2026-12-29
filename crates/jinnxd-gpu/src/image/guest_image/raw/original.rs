//! Raw blocks of an ordinary source that still lives exclusively in guest memory.
use super::{GuestImage, GuestImages, PoolAddress, RawBlockCopy, RawBlockSource, TILE};
use crate::{HostDriverError, image, texture_upload};
use jinnxd_memory::{INVALID_ADDRESS, MultiRange};
use jinnxd_texture::{TexelRegion, TextureLayout};
use jinnxd_vulkan::driver::DriverRecorder;
use smallvec::SmallVec;

impl GuestImages {
    /// Binds the destination pages first, then stages only the source blocks those pages
    /// accept. Each staged range is consumed in the same recorder epoch.
    pub fn copy_original_astc_blocks(
        &self,
        (layout, source_address, source): (&TextureLayout, PoolAddress, TexelRegion),
        (image, address, destination): (&mut GuestImage, Option<PoolAddress>, TexelRegion),
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let parts = self.astc_write_regions(image, destination, recorder)?;
        let mut destination_band = None;
        for &part in parts
            .as_deref()
            .unwrap_or(std::slice::from_ref(&destination))
        {
            let read = TexelRegion {
                offset: std::array::from_fn(|axis| {
                    source.offset[axis] + (part.offset[axis] - destination.offset[axis])
                }),
                extent: part.extent,
                ..source
            };
            let blocks = self.original_astc_blocks(layout, source_address, read, recorder)?;
            self.write_astc_pieces(
                image,
                blocks,
                part,
                address,
                &mut destination_band,
                recorder,
            )?;
        }
        Ok(())
    }

    /// Uploads the selected original ASTC blocks straight to the driver's transfer ring.
    /// One tile-sized buffer serves every tile in a GOB row band. Finalized storage reads as
    /// zeros.
    fn original_astc_blocks(
        &self,
        layout: &TextureLayout,
        address: PoolAddress,
        region: TexelRegion,
        recorder: &mut DriverRecorder,
    ) -> Result<RawBlockCopy, HostDriverError> {
        let d = layout.descriptor();
        let footprint = [d.block_width, d.block_height];
        let dims = [d.width, d.height].map(|n| (n >> region.level).max(1));
        let extent: [u32; 2] =
            std::array::from_fn(|i| region.extent[i].min(dims[i] - region.offset[i]));
        let blocks: [u32; 2] = std::array::from_fn(|i| extent[i].div_ceil(footprint[i]));
        let mut pieces = SmallVec::new();
        let mut linear = texture_upload::zeroed_bytes(
            (blocks[0].min(TILE) * blocks[1].min(TILE) * d.bytes_per_block) as usize,
        )?;
        for y in (0..blocks[1]).step_by(TILE as usize) {
            let height = (blocks[1] - y).min(TILE);
            let top = y * footprint[1];
            let band = TexelRegion {
                offset: [region.offset[0], region.offset[1] + top, region.offset[2]],
                extent: [
                    extent[0],
                    (extent[1] - top).min(height * footprint[1]),
                    region.extent[2],
                ],
                ..region
            };
            let span = layout.enclosing_gobs(band)?;
            let held = self.finalized.hold_to_read(&self.context)?;
            let start = if held.finalized(address.pool) {
                INVALID_ADDRESS
            } else {
                address.address + span.start as u64
            };
            let bytes = image::read_range_waited(
                &self.context,
                &MultiRange::new(start, span.len() as u64),
            )?;
            drop(held);
            for x in (0..blocks[0]).step_by(TILE as usize) {
                let width = (blocks[0] - x).min(TILE);
                let left = x * footprint[0];
                let tile = TexelRegion {
                    offset: [region.offset[0] + left, band.offset[1], band.offset[2]],
                    extent: [
                        (extent[0] - left).min(width * footprint[0]),
                        band.extent[1],
                        band.extent[2],
                    ],
                    ..band
                };
                let data = &mut linear[..layout.region_size(tile)];
                layout.linearize_region(tile, span.start, &bytes, data)?;
                let source = recorder.stage(data)?;
                pieces.push((
                    RawBlockSource::Buffer(source.into(), width),
                    [x, y],
                    [width, height],
                ));
            }
        }
        Ok(RawBlockCopy { pieces })
    }
}
