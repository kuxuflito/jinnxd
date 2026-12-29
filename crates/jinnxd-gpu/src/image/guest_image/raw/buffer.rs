//! Pitched NVN transfers use the original 16-byte ASTC blocks of each selected layer.
use super::{GuestImage, GuestImages, PoolAddress, RawBlockCopy};
use crate::HostDriverError;
use jinnxd_texture::TexelRegion;
use jinnxd_vulkan::{
    driver::{BufferImageDirection, DriverRange, DriverRecorder, LoadOrder, TransferBytes},
    gal::{BufferAccess, OwnedBuffer, ThreadedRenderer, UploadBytes},
    graphics::{AstcPlane, ImageView},
};
use std::sync::Arc;

const BLOCK_BYTES: u32 = 16;

pub(super) enum RawBlockSource {
    Tile(RawStorage, [u32; 2]),
    Buffer(TransferBytes, u32),
}

#[derive(Clone)]
pub(super) enum RawStorage {
    Image(Arc<ImageView>),
    Buffer(Arc<RawBuffer>),
}

impl RawStorage {
    pub(super) fn load(
        &self,
        bytes: UploadBytes,
        offset: [u32; 2],
        size: [u32; 2],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let [x, y] = offset;
        let [width, height] = size;
        match self {
            Self::Image(view) => recorder.load_image(
                view.clone(),
                bytes,
                Some(([x, y, 0], [width, height, 1], width)),
                LoadOrder::InCommandOrder,
            ),
            Self::Buffer(buffer) => {
                let source = RawBlockSource::Buffer(recorder.stage(&bytes)?.into(), width);
                buffer.with_range(recorder, offset, |recorder, range| {
                    source.copy_into_buffer((range, buffer.columns), size, recorder)
                })?;
            }
        }
        Ok(())
    }

    pub(super) fn convert(
        &self,
        offset: [u32; 2],
        destination: &Arc<ImageView>,
        plane: AstcPlane,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        match self {
            Self::Image(view) => {
                recorder.convert_image_blocks(view, [offset[0], offset[1], 0], destination, plane);
                Ok(())
            }
            Self::Buffer(buffer) => buffer.with_range(recorder, offset, |recorder, range| {
                recorder.convert_buffer_blocks(range, buffer.row_bytes(), destination, plane);
                Ok(())
            }),
        }
    }
}

pub(super) struct RawBuffer {
    pub(super) buffer: OwnedBuffer,
    columns: u32,
}

impl RawBuffer {
    pub(super) fn new(
        renderer: &ThreadedRenderer,
        [columns, rows]: [u32; 2],
    ) -> Result<Self, HostDriverError> {
        let size = u64::from(columns) * u64::from(rows) * u64::from(BLOCK_BYTES);
        let buffer =
            renderer.create_owned_buffer(i32::try_from(size)?, BufferAccess::DEVICE_MEMORY)?;
        Ok(Self { buffer, columns })
    }

    pub(super) fn with_range(
        &self,
        recorder: &mut DriverRecorder,
        offset: [u32; 2],
        record: impl FnOnce(&mut DriverRecorder, DriverRange) -> Result<(), HostDriverError>,
    ) -> Result<(), HostDriverError> {
        let index = recorder.add_buffer(*self.buffer)?;
        let skipped = skipped_bytes(self.columns, offset);
        let range = DriverRange {
            buffer: index,
            offset: skipped,
            size: self.buffer.size() as u64 - skipped,
        };
        let result = record(recorder, range);
        recorder.release_buffer(index);
        result
    }

    pub(super) fn row_bytes(&self) -> u64 {
        u64::from(self.columns) * u64::from(BLOCK_BYTES)
    }
}

/// The bytes before block `[x, y]` of a buffer with `row` blocks a row.
fn skipped_bytes(row: u32, [x, y]: [u32; 2]) -> u64 {
    (u64::from(y) * u64::from(row) + u64::from(x)) * u64::from(BLOCK_BYTES)
}

impl RawBlockSource {
    pub(super) fn at(&self, [x, y]: [u32; 2]) -> Self {
        match self {
            Self::Tile(storage, [sx, sy]) => Self::Tile(storage.clone(), [sx + x, sy + y]),
            Self::Buffer(source, row) => {
                Self::Buffer(source.skip(skipped_bytes(*row, [x, y])), *row)
            }
        }
    }

    pub(super) fn copy_into(
        &self,
        destination: &RawStorage,
        offset: [u32; 2],
        from: [u32; 2],
        size: [u32; 2],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let source = self.at(from);
        match destination {
            RawStorage::Image(view) => source.copy_into_image(view, offset, size, recorder),
            RawStorage::Buffer(buffer) => {
                if let Self::Tile(RawStorage::Buffer(input), start) = &source
                    && Arc::ptr_eq(input, buffer)
                    && *start == offset
                {
                    return Ok(());
                }
                buffer.with_range(recorder, offset, |recorder, destination| {
                    source.copy_into_buffer((destination, buffer.columns), size, recorder)
                })
            }
        }
    }

    pub(super) fn copy_into_image(
        &self,
        destination: &Arc<ImageView>,
        [dx, dy]: [u32; 2],
        [width, height]: [u32; 2],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let extent = [width, height, 1];
        let region = ([dx, dy, 0], extent);
        match self {
            Self::Tile(RawStorage::Image(source), [sx, sy]) => {
                recorder.copy_image_region(source, destination, ([*sx, *sy, 0], region.0, extent))
            }
            Self::Buffer(source, row) => recorder.copy_buffer_image(
                source.clone(),
                destination,
                region,
                (*row, 0),
                BufferImageDirection::IntoImage,
            ),
            Self::Tile(RawStorage::Buffer(source), offset) => {
                source.with_range(recorder, *offset, |recorder, range| {
                    recorder.copy_buffer_image(
                        range,
                        destination,
                        region,
                        (source.columns, 0),
                        BufferImageDirection::IntoImage,
                    );
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    fn copy_into_buffer(
        &self,
        (destination, row): (DriverRange, u32),
        [width, height]: [u32; 2],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let copy_rows = |recorder: &mut DriverRecorder, source: TransferBytes, pitch| {
            recorder.copy_buffer_rows(
                (source, u64::from(pitch) * u64::from(BLOCK_BYTES)),
                (destination, u64::from(row) * u64::from(BLOCK_BYTES)),
                [width * BLOCK_BYTES, height],
            );
            Ok(())
        };
        match self {
            Self::Tile(RawStorage::Image(view), [x, y]) => {
                recorder.copy_buffer_image(
                    destination,
                    view,
                    ([*x, *y, 0], [width, height, 1]),
                    (row, 0),
                    BufferImageDirection::OutOfImage,
                );
                Ok(())
            }
            Self::Buffer(source, pitch) => copy_rows(recorder, source.clone(), *pitch),
            Self::Tile(RawStorage::Buffer(source), offset) => {
                source.with_range(recorder, *offset, |recorder, range| {
                    copy_rows(recorder, range.into(), source.columns)
                })
            }
        }
    }
}

impl GuestImages {
    /// Copies a single layer's guest ASTC blocks to or from a buffer with a pitch in blocks.
    pub fn copy_astc_buffer(
        &self,
        image: &mut GuestImage,
        region: TexelRegion,
        address: Option<PoolAddress>,
        (buffer, row): (TransferBytes, u32),
        direction: BufferImageDirection,
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        match direction {
            BufferImageDirection::IntoImage => {
                let size = image.block_extent(region);
                let blocks = RawBlockCopy {
                    pieces: smallvec::smallvec![(
                        RawBlockSource::Buffer(buffer, row),
                        [0, 0],
                        size
                    )],
                };
                self.write_astc_blocks(image, blocks, region, address, recorder)
            }
            BufferImageDirection::OutOfImage => {
                let blocks = self.read_astc_blocks(image, region, address, recorder)?;
                for (source, offset, size) in blocks.pieces {
                    source.copy_into_buffer(
                        (buffer.skip(skipped_bytes(row, offset)).written()?, row),
                        size,
                        recorder,
                    )?;
                }
                Ok(())
            }
        }
    }
}
