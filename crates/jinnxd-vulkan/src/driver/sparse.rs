//! Sparse binds owned by the host driver. Its tile pool is private, so released runs can
//! return to the pool in the order of that driver's binds.
use super::{BufferImageDirection, BufferIndex, DriverRange, DriverRecorder};
use crate::{
    Error, Queue, Result,
    graphics::{
        ImageAllocation, ImageBinds, ImageInfo, ImageRegion, ImageView, NativeImage, ViewFormats,
        sparse::SparseSubmission,
        sparse_image::{ReleasedContents, TilePool},
    },
};
use ash::vk;
use std::{collections::VecDeque, sync::Arc};

pub(super) struct DriverTiles {
    pending: ImageBinds,
    buffers: VecDeque<SparseSubmission>,
    queue: Queue,
    pool: Option<Arc<TilePool>>,
}
impl DriverTiles {
    pub(super) fn retire_buffers(&mut self) -> Result<()> {
        while let Some(buffer) = self.buffers.front_mut() {
            if !buffer.try_complete()? {
                break;
            }
            self.buffers.pop_front();
        }
        self.pending.retire()?;
        if self.pending.is_empty()
            && let Some(pool) = &self.pool
        {
            pool.trim_all()?;
        }
        Ok(())
    }

    fn latch_pool(&mut self, image: &NativeImage) {
        if self.pool.is_none()
            && let Some(sparse) = image.sparse()
        {
            self.pool = Some(sparse.pool().clone());
        }
    }

    fn bind(
        &mut self,
        image: &Arc<NativeImage>,
        binds: &[vk::SparseImageMemoryBind],
        after: Option<crate::device::TimelineWait>,
    ) -> Result<()> {
        let infos = [vk::SparseImageMemoryBindInfo::default()
            .image(image.handle)
            .binds(binds)];
        self.pending.submit(&self.queue, image, |fence| {
            self.queue.bind_sparse_after(&[], &[], &infos, fence, after)
        })
    }
}
mod buffer;
mod segments;
mod shared;
pub(super) use buffer::AliasSources;
pub use buffer::SparseBufferBinding;
pub use segments::{AddressSegment, BindOrder, SegmentShows, UnitBind, UnitMemory};
pub use shared::{SharedTile, TileBinding};
pub(super) use shared::{may_share_memory, may_share_tiles};

pub(super) enum SparseChange {
    Buffer(SparseSubmission),
    /// Binds of address segments' units, whose memory the recorder's table holds past them.
    Units {
        segments: Vec<segments::SegmentBinds>,
        order: BindOrder,
    },
    MipTail(ImageAllocation),
    Shared(Arc<NativeImage>, Vec<TileBinding>),
    Pages {
        image: Arc<NativeImage>,
        added: Vec<ImageRegion>,
        removed: Vec<ImageRegion>,
    },
}

pub(super) fn submit_change(
    target: &crate::device::QueueTarget,
    tiles: &mut Option<DriverTiles>,
    change: SparseChange,
    after: Option<crate::device::TimelineWait>,
) -> Result<()> {
    let tiles = match tiles {
        Some(tiles) => tiles,
        slot @ None => slot.insert(DriverTiles {
            queue: target.background()?,
            pending: ImageBinds::default(),
            buffers: VecDeque::new(),
            pool: None,
        }),
    };
    tiles.retire_buffers()?;
    match change {
        SparseChange::Buffer(mut buffer) => {
            buffer.enqueue_after(&tiles.queue, after)?;
            tiles.buffers.push_back(buffer);
            Ok(())
        }
        // The binds follow the segment binds before them and, when they change what bound units
        // show, the work submitted before them; the submissions after them wait for them.
        SparseChange::Units { segments, order } => {
            let after = after.filter(|_| order == BindOrder::AfterSubmittedWork);
            segments::submit_units(&tiles.queue, &segments, after)
        }
        SparseChange::MipTail(mut allocation) => {
            tiles.latch_pool(allocation.image());
            allocation.bind_mip_tail(&tiles.queue, &mut tiles.pending)
        }
        SparseChange::Shared(image, changes) => {
            tiles.latch_pool(&image);
            tiles.bind_shared(&image, changes, after)
        }
        SparseChange::Pages {
            image,
            added,
            removed,
        } => {
            tiles.latch_pool(&image);
            let sparse = image.sparse().expect("a sparse driver image");
            let mut binds = Vec::new();
            if !removed.is_empty() {
                let mut released = Vec::new();
                sparse.release(&removed, (&mut released, &mut Vec::new()))?;
                sparse.unbind(&released, &mut binds, ReleasedContents::Written);
                if !binds.is_empty() {
                    tiles.bind(&image, &binds, after)?;
                    binds.clear();
                }
            }
            sparse.make_resident(&added, &tiles.queue, &mut binds)?;
            if !binds.is_empty() {
                tiles.bind(&image, &binds, after)?;
            }
            Ok(())
        }
    }
}
impl DriverRecorder {
    /// Submits the opaque mip-tail binding before the caller initializes the layout.
    pub(super) fn allocate_sparse_image(
        &mut self,
        info: ImageInfo,
        formats: &[vk::Format],
        views: ViewFormats,
    ) -> Result<Arc<NativeImage>> {
        let pool = match &self.sparse {
            Some(pool) => pool,
            None => {
                let policy = self.renderer.image_domain().memory_policy()?;
                self.sparse
                    .insert(Arc::new(TilePool::new(self.device.clone(), policy)))
            }
        };
        let allocation = self.renderer.image_domain().allocate_driver_sparse(
            pool.clone(),
            info,
            formats,
            views,
        )?;
        let image = allocation.image().clone();
        if allocation.has_unbound_tail() {
            self.send(move |recorder| {
                recorder
                    .submitter
                    .sparse(Box::new(SparseChange::MipTail(allocation)));
                Ok(())
            });
        }
        Ok(image)
    }
    /// Zeros a fully resident virtual image before its mapped pages are loaded.
    pub fn clear_virtual_image(&mut self, view: Arc<ImageView>) {
        self.send(move |recorder| {
            let range = view.subresources();
            if range.aspect_mask == vk::ImageAspectFlags::COLOR {
                return recorder.record_transfer(crate::graphics::RenderCommand::ClearColor {
                    view,
                    color: vk::ClearColorValue { uint32: [0; 4] },
                });
            }
            let command = recorder.transfer_command()?;
            recorder.rates.image_written(view.image());
            // SAFETY: The native depth/stencil image has transfer destination usage, is in
            // general layout outside rendering, and the part retains the cleared view.
            unsafe {
                recorder.device.raw.cmd_clear_depth_stencil_image(
                    command,
                    view.image().handle,
                    vk::ImageLayout::GENERAL,
                    &vk::ClearDepthStencilValue {
                        depth: 0.0,
                        stencil: 0,
                    },
                    &[range],
                );
            }
            recorder.kept().views.push(view);
            Ok(())
        });
    }

    /// Submits page bindings after the preceding part, before any following texture uploads.
    pub fn map_image_regions(
        &mut self,
        image: &Arc<NativeImage>,
        added: Vec<ImageRegion>,
        removed: Vec<ImageRegion>,
    ) -> Result<()> {
        if added.is_empty() && removed.is_empty() {
            return Ok(());
        }
        if image.sparse().is_none() {
            return Err(Error::Unsupported("page mapping of a fully resident image"));
        }
        self.hand_over()?;
        let change = Box::new(SparseChange::Pages {
            image: image.clone(),
            added,
            removed,
        });
        let bound = image.clone();
        self.send(move |recorder| {
            recorder.rates.image_written(&bound);
            recorder.submitter.sparse(change);
            Ok(())
        });
        Ok(())
    }
}

/// A tightly packed driver readback of a box of texels, by X, Y and Z, into a
/// range of the returned bytes.
pub struct ImageRegionRead {
    pub view: Arc<ImageView>,
    pub offset: [u32; 3],
    pub extent: [u32; 3],
    pub destination: std::ops::Range<usize>,
}

/// An in-flight asynchronous image region readback whose copy has been handed over to the GPU.
pub struct PendingImageRead {
    staging: Option<Arc<crate::graphics::NativeBuffer>>,
    epoch: u64,
}

impl PendingImageRead {
    /// Timeline epoch that completes this readback's GPU copy.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Whether the GPU has completed the copy for this readback.
    pub fn is_ready(&self, parts: &super::Parts) -> bool {
        self.staging.is_none() || parts.completed() >= self.epoch
    }

    /// Waits for the GPU copy if not yet complete and returns the copied bytes.
    ///
    /// # Errors
    /// Returns `Stopped` when the game's stop left the copy out, and Vulkan errors.
    pub fn finish(&self, parts: &super::Parts) -> Result<Vec<u8>> {
        let Some(staging) = &self.staging else {
            return Ok(Vec::new());
        };
        if parts.completed() < self.epoch {
            parts.wait(self.epoch)?;
        }
        staging.staging_buffer().read()
    }
}

impl DriverRecorder {
    /// Records the named rectangle copies into a staging buffer and hands over a signalled part
    /// without waiting for GPU completion.
    pub fn start_read_image_regions(
        &mut self,
        regions: &[ImageRegionRead],
    ) -> Result<PendingImageRead> {
        let mut pending = self.stage_image_regions(regions)?;
        if pending.staging.is_some() {
            pending.epoch = self.hand_over_signalled()?;
        }
        Ok(pending)
    }
    /// Records the named rectangle copies into a staging buffer in the open epoch, which the
    /// caller hands over: the readback completes with that epoch.
    pub fn stage_image_regions(&mut self, regions: &[ImageRegionRead]) -> Result<PendingImageRead> {
        let Some(size) = regions.iter().map(|region| region.destination.end).max() else {
            return Ok(PendingImageRead {
                staging: None,
                epoch: 0,
            });
        };
        let staging = self
            .renderer
            .driver_shared()
            .buffers
            .allocate_staging(size as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
        let index = BufferIndex::new(self.buffers.allocate());
        let native = staging.clone();
        self.send(move |recorder| {
            recorder.add_buffer(index, native);
            Ok(())
        });
        for region in regions {
            let destination = DriverRange {
                buffer: index,
                offset: region.destination.start as u64,
                size: region.destination.len() as u64,
            };
            self.copy_buffer_image(
                destination,
                &region.view,
                (region.offset, region.extent),
                (0, 0),
                BufferImageDirection::OutOfImage,
            );
        }
        self.release_buffer(index);
        Ok(PendingImageRead {
            staging: Some(staging),
            epoch: self.epoch(),
        })
    }

    /// Reads the named rectangles in command order. A batch uses one buffer and one timeline wait.
    pub fn read_image_regions(&mut self, regions: &[ImageRegionRead]) -> Result<Vec<u8>> {
        let pending = self.start_read_image_regions(regions)?;
        let parts = self.parts.clone();
        pending.finish(&parts)
    }
}
