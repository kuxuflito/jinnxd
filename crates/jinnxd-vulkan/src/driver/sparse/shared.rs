//! Bindings that let compatible sparse images use one physical tile.
use super::{DriverRecorder, DriverTiles, Error, ImageRegion, NativeImage, Result, SparseChange};
use ash::vk;
use std::sync::Arc;
/// A physical allocation shared by compatible sparse image tiles.
pub struct SharedTile {
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) format: vk::Format,
    pub(crate) requirements: vk::MemoryRequirements,
    pub(crate) slice: crate::memory_pool::MemorySlice,
}

/// One whole sparse tile and its new backing. An absent backing unmaps it.
pub struct TileBinding {
    pub region: ImageRegion,
    pub backing: Option<Arc<SharedTile>>,
}

/// Whether a write to one image can change the other's texels: an image and its format aliases
/// bind the same memory, and so can two sparse images through a shared tile.
pub(in crate::driver) fn may_share_memory(a: &NativeImage, b: &NativeImage) -> bool {
    a.shares_memory(b) || may_share_tiles(a, b)
}
/// Whether the two images can bind one shared tile: both are sparse and of one format. A shared
/// tile can back any subresource of either, including two of one image.
pub(in crate::driver) fn may_share_tiles(a: &NativeImage, b: &NativeImage) -> bool {
    a.sparse().is_some() && b.sparse().is_some() && a.info.format == b.info.format
}

impl DriverTiles {
    pub(super) fn bind_shared(
        &mut self,
        image: &Arc<NativeImage>,
        changes: Vec<TileBinding>,
        after: Option<crate::device::TimelineWait>,
    ) -> Result<()> {
        let sparse = image
            .sparse()
            .ok_or(Error::Unsupported("shared tiles require a sparse image"))?;
        let requirements = sparse.tile_requirements();
        let mut binds = Vec::with_capacity(changes.len());
        let mut owners = Vec::with_capacity(changes.len());
        for change in changes {
            let slot = sparse.whole_tile(change.region).ok_or(Error::Unsupported(
                "shared binding outside a whole sparse tile",
            ))?;
            let mut bind = sparse.slot_bind(slot);
            if let Some(tile) = &change.backing {
                if !Arc::ptr_eq(&tile.slice.pool().device, image.device())
                    || tile.format != image.info().format
                    || tile.requirements.memory_type_bits != requirements.memory_type_bits
                    || tile.requirements.size != requirements.size
                {
                    return Err(Error::Unsupported("incompatible shared sparse tile"));
                }
                bind = bind.memory(tile.memory).memory_offset(tile.slice.offset());
            }
            binds.push(bind);
            owners.push((slot, change.backing));
        }
        let infos = [vk::SparseImageMemoryBindInfo::default()
            .image(image.handle)
            .binds(&binds)];
        self.pending.submit_replacing(&self.queue, image, |fence| {
            self.queue
                .bind_sparse_after(&[], &[], &infos, fence, after)?;
            let mut current = sparse.shared.lock().unwrap();
            let mut released = Vec::new();
            for (slot, tile) in owners {
                released.extend(match tile {
                    Some(tile) => current.insert(slot, tile),
                    None => current.remove(&slot),
                });
            }
            Ok(released)
        })
    }
}
impl DriverRecorder {
    /// Whether the two regions each occupy a whole aliasable tile of the same native format.
    pub fn can_share_tile(
        &self,
        a: (&NativeImage, ImageRegion),
        b: (&NativeImage, ImageRegion),
    ) -> bool {
        let (Some(first), Some(second)) = (a.0.sparse(), b.0.sparse()) else {
            return false;
        };
        a.0.info().format == b.0.info().format
            && a.1.extent == b.1.extent
            && first.whole_tile(a.1).is_some()
            && second.whole_tile(b.1).is_some()
            && first.tile_bytes() == second.tile_bytes()
            && first.tile_requirements().memory_type_bits
                == second.tile_requirements().memory_type_bits
    }

    /// Allocation pressure leaves the private tiles mapped and uses ordinary page copies.
    pub fn allocate_shared_tile(&self, image: &NativeImage) -> Result<Option<Arc<SharedTile>>> {
        let sparse = image
            .sparse()
            .ok_or(Error::Unsupported("shared tile of a fully resident image"))?;
        match self
            .renderer
            .image_domain()
            .tile_memory(sparse.tile_requirements(), image.info().format)
        {
            Ok(tile) => Ok(Some(tile)),
            Err(error) if crate::graphics::sparse_image::out_of_memory(&error) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// The bind follows earlier commands and precedes subsequent image access.
    pub fn bind_shared_tiles(
        &mut self,
        image: &Arc<NativeImage>,
        changes: Vec<TileBinding>,
    ) -> Result<()> {
        if changes.is_empty() {
            return Ok(());
        }
        self.hand_over()?;
        let change = Box::new(SparseChange::Shared(image.clone(), changes));
        let bound = image.clone();
        self.send(move |recorder| {
            recorder.rates.image_written(&bound);
            recorder.submitter.sparse(change);
            Ok(())
        });
        Ok(())
    }
}
