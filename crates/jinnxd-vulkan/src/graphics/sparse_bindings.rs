//! The render queue's sparse binds: sparse buffer aliases until their bind
//! completes, and residency changes of sparse-resident images.
use super::{
    MemoryAllocationDomain, NativeBuffer, NativeImage, RenderRecorder,
    sparse::SparseSubmission,
    sparse_image::{ImageRegion, ReleasedContents, ReleasedSlot},
};
use crate::{
    Error, Queue, Result,
    resources::{Fence, FencePurpose, complete_before_drop},
};
use ash::vk;
use std::{collections::VecDeque, sync::Arc};

/// Released tiles of one image, unbound once the work that may use them
/// completes.
struct Release {
    image: Arc<NativeImage>,
    slots: Vec<ReleasedSlot>,
}
/// Images an unbind batch names, kept until the batch completes.
struct Unbinding {
    fence: Arc<Fence>,
    images: Vec<Arc<NativeImage>>,
}

/// Each fence covers its image's sparse bind and all earlier binds on the same queue.
#[derive(Default)]
pub(crate) struct ImageBinds(VecDeque<BoundImage>);
struct BoundImage {
    fence: Fence,
    _image: Arc<NativeImage>,
    _released: Vec<Arc<crate::driver::SharedTile>>,
}
impl ImageBinds {
    pub(crate) fn submit(
        &mut self,
        queue: &Queue,
        image: &Arc<NativeImage>,
        bind: impl FnOnce(vk::Fence) -> Result<()>,
    ) -> Result<()> {
        self.submit_replacing(queue, image, |fence| bind(fence).map(|()| Vec::new()))
    }

    pub(crate) fn submit_replacing(
        &mut self,
        queue: &Queue,
        image: &Arc<NativeImage>,
        bind: impl FnOnce(vk::Fence) -> Result<Vec<Arc<crate::driver::SharedTile>>>,
    ) -> Result<()> {
        self.retire()?;
        let fence = Fence::new(queue.device().clone(), false, FencePurpose::Render)?;
        let released = bind(fence.handle)?;
        self.0.push_back(BoundImage {
            fence,
            _image: image.clone(),
            _released: released,
        });
        Ok(())
    }

    pub(crate) fn retire(&mut self) -> Result<()> {
        while let Some(bind) = self.0.front() {
            if !bind.fence.ready()? {
                break;
            }
            self.0.pop_front();
        }
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn finish(&mut self) -> Result<()> {
        if let Some(bind) = self.0.back() {
            bind.fence.wait()?;
            self.0.clear();
        }
        Ok(())
    }
}
impl Drop for ImageBinds {
    fn drop(&mut self) {
        complete_before_drop(|| self.finish());
    }
}

/// The sparse binds of the render queue and the state between them. The
/// render thread owns it beside its queue.
#[derive(Default)]
pub(crate) struct SparseBindings {
    buffers: VecDeque<SparseSubmission>,
    pub(crate) image_binds: ImageBinds,
    /// Releases that wait for the next main submission, which follows
    /// every use recorded before them.
    unsubmitted: Vec<Release>,
    /// Releases that wait for a submitted fence.
    submitted: VecDeque<(Arc<Fence>, Release)>,
    /// Releases whose submissions completed, unbound at the next residency
    /// change, before any bind it queues.
    completed: Vec<Release>,
    unbinding: VecDeque<Unbinding>,
    /// The binds of one residency change.
    binds: Vec<vk::SparseImageMemoryBind>,
    /// The zero fills of the tiles one release leaves without users.
    clears: Vec<vk::BufferImageCopy>,
    /// One tile of zeros, the source of every release's zero fill.
    zeros: Option<Arc<NativeBuffer>>,
}
impl SparseBindings {
    /// Keeps `submission`, whose bind is queued, until its bind completes.
    pub(crate) fn push_buffer(&mut self, submission: SparseSubmission) {
        self.buffers.push_back(submission);
    }
    /// The fences of the sparse buffer binds not known to be complete.
    pub(crate) fn buffer_fences(&self) -> impl Iterator<Item = Arc<Fence>> + '_ {
        self.buffers.iter().filter_map(SparseSubmission::fence)
    }
    /// Binds the tiles of `image` that `regions` cover and that were not
    /// resident, before the commands `recorder` records next, which see
    /// them read zero where nothing uploads. Each region adds one user to
    /// its tiles until a [`release`](Self::release) of it. When a region is
    /// rejected, no region changes.
    pub(crate) fn make_resident(
        &mut self,
        queue: &Queue,
        recorder: &mut RenderRecorder,
        image: &Arc<NativeImage>,
        regions: &[ImageRegion],
    ) -> Result<()> {
        let sparse = image.sparse().ok_or(Error::Unsupported(
            "residency of an image that is not sparse-resident",
        ))?;
        self.unbind_completed(queue)?;
        self.binds.clear();
        sparse.make_resident(regions, queue, &mut self.binds)?;
        if !self.binds.is_empty() {
            let binds = [vk::SparseImageMemoryBindInfo::default()
                .image(image.handle)
                .binds(&self.binds)];
            queue.bind_sparse(&[], &[], &binds, vk::Fence::null())?;
            // The recording's submission waits for the bind.
            recorder.retain_sparse_image(image)?;
        }
        Ok(())
    }
    /// Removes the users `regions` added to the tiles of `image`. Tiles left
    /// without users read zero from the commands `recorder` records next on,
    /// through a zero fill it records, and unbind after its submission, and
    /// all work before it, completes; their memory then returns to the pool.
    /// When a region is rejected, no region changes.
    pub(crate) fn release(
        &mut self,
        recorder: &mut RenderRecorder,
        staging: &MemoryAllocationDomain,
        image: &Arc<NativeImage>,
        regions: &[ImageRegion],
    ) -> Result<()> {
        let sparse = image.sparse().ok_or(Error::Unsupported(
            "residency of an image that is not sparse-resident",
        ))?;
        let mut slots = Vec::new();
        self.clears.clear();
        sparse.release(regions, (&mut slots, &mut self.clears))?;
        if let Some(range) = clear_range(&self.clears) {
            let zeros = self.zeros(staging, sparse.tile_bytes())?;
            recorder.clear_sparse_tiles(image, range, &zeros, &self.clears)?;
        }
        if !slots.is_empty() {
            self.unsubmitted.push(Release {
                image: image.clone(),
                slots,
            });
        }
        Ok(())
    }
    /// The main submission that ends with `fence` follows the releases
    /// queued so far.
    pub(crate) fn submitted(&mut self, fence: &Arc<Fence>) {
        for release in self.unsubmitted.drain(..) {
            self.submitted.push_back((fence.clone(), release));
        }
    }
    /// Retires completed binds and unbinds, and keeps the releases whose
    /// submissions completed for the next residency change. Once no unbind
    /// is in flight, the pools of the unbound images free the chunks no tile
    /// uses. The fence of a submission also covers every command submitted
    /// to the queue before it.
    pub(crate) fn retire(&mut self) -> Result<()> {
        self.image_binds.retire()?;
        while let Some(submission) = self.buffers.front_mut() {
            if !submission.try_complete()? {
                break;
            }
            self.buffers.pop_front();
        }
        let mut unbound = Vec::new();
        while let Some(unbinding) = self.unbinding.front() {
            if !unbinding.fence.ready()? {
                break;
            }
            // Just checked.
            unbound.extend(self.unbinding.pop_front().unwrap().images);
        }
        if self.unbinding.is_empty() {
            for image in unbound {
                // Each unbinding names sparse-resident images.
                image.sparse().unwrap().trim_pool()?;
            }
        }
        while let Some((fence, _)) = self.submitted.front() {
            if !fence.ready()? {
                break;
            }
            // Just checked.
            let (_, release) = self.submitted.pop_front().unwrap();
            self.completed.push(release);
        }
        Ok(())
    }
    /// Queues the unbinds of the completed releases in one batch, retained
    /// until its fence.
    fn unbind_completed(&mut self, queue: &Queue) -> Result<()> {
        if self.completed.is_empty() {
            return Ok(());
        }
        self.unbind(queue)
    }
    #[cold]
    fn unbind(&mut self, queue: &Queue) -> Result<()> {
        let mut binds = Vec::new();
        let mut ends = Vec::with_capacity(self.completed.len());
        let mut images = Vec::with_capacity(self.completed.len());
        for release in self.completed.drain(..) {
            let start = binds.len();
            // Each release names a sparse-resident image.
            release.image.sparse().unwrap().unbind(
                &release.slots,
                &mut binds,
                ReleasedContents::Zero,
            );
            if binds.len() != start {
                ends.push(binds.len());
                images.push(release.image);
            }
        }
        if binds.is_empty() {
            return Ok(());
        }
        let mut start = 0;
        let infos: Vec<_> = images
            .iter()
            .zip(&ends)
            .map(|(image, &end)| {
                let info = vk::SparseImageMemoryBindInfo::default()
                    .image(image.handle)
                    .binds(&binds[start..end]);
                start = end;
                info
            })
            .collect();
        let fence = Arc::new(Fence::new(
            queue.device().clone(),
            false,
            FencePurpose::Render,
        )?);
        queue.bind_sparse(&[], &[], &infos, fence.handle)?;
        self.unbinding.push_back(Unbinding { fence, images });
        Ok(())
    }
    /// Waits for every queued bind and unbind. Releases still waiting keep
    /// their tiles, which return to the pool with their images.
    pub(crate) fn finish(&mut self) -> Result<()> {
        let mut result = self.image_binds.finish();
        while let Some(submission) = self.buffers.pop_front() {
            result = result.and(submission.wait());
        }
        while let Some(unbinding) = self.unbinding.pop_front() {
            result = result.and(unbinding.fence.wait());
        }
        self.unsubmitted.clear();
        self.submitted.clear();
        self.completed.clear();
        result
    }
    /// A buffer of at least `bytes` zeros.
    fn zeros(&mut self, staging: &MemoryAllocationDomain, bytes: u64) -> Result<Arc<NativeBuffer>> {
        if let Some(zeros) = &self.zeros
            && zeros.size() >= bytes
        {
            return Ok(zeros.clone());
        }
        let zeros = staging.allocate_staging(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let length = usize::try_from(bytes).map_err(|_| Error::Unsupported("sparse tile size"))?;
        zeros.staging_buffer().write(&vec![0; length])?;
        self.zeros = Some(zeros.clone());
        Ok(zeros)
    }
}
impl Drop for SparseBindings {
    fn drop(&mut self) {
        while let Some(unbinding) = self.unbinding.pop_front() {
            complete_before_drop(|| unbinding.fence.wait());
        }
    }
}

/// The subresources of every copy in `clears`.
fn clear_range(clears: &[vk::BufferImageCopy]) -> Option<vk::ImageSubresourceRange> {
    let first = clears.first()?.image_subresource;
    let (mut levels, mut layers) = (
        first.mip_level..first.mip_level + 1,
        first.base_array_layer..first.base_array_layer + 1,
    );
    for clear in clears {
        let subresource = clear.image_subresource;
        levels.start = levels.start.min(subresource.mip_level);
        levels.end = levels.end.max(subresource.mip_level + 1);
        layers.start = layers.start.min(subresource.base_array_layer);
        layers.end = layers.end.max(subresource.base_array_layer + 1);
    }
    Some(
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(levels.start)
            .level_count(levels.len() as u32)
            .base_array_layer(layers.start)
            .layer_count(layers.len() as u32),
    )
}
