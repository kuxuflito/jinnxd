//! Native memory and images: graphics server memory objects that the
//! application creates with a size and backs with its own memory, the
//! block-linear images laid out in them and the decoder image pools.
use super::{
    GsvError,
    image::ImagePreference,
    pool::{DecodePreference, Pool, PoolImage},
};
use crate::id_slots::IdSlots;
use jinnxd_kernel::RetainedProcessMemory;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

/// Native memory is backed by whole 4 KiB pages.
const PAGE: u64 = 0x1000;

/// The native memories of one supervisor session.
#[derive(Default)]
pub(super) struct NativeObjects {
    memories: Mutex<IdSlots<NativeMemory>>,
    images: Mutex<Images>,
    /// Decoder image pools, each holding its native memory. Locked before
    /// `memories` where both are held.
    pools: Mutex<Vec<Pool>>,
}

/// Native images by id. Ids run from 1 and are never reused, so an id kept
/// past 430 names no image instead of a later one. Pool images take ids from
/// the same count but are held by their pools.
#[derive(Default)]
struct Images {
    by_id: BTreeMap<u32, NativeImage>,
    last_id: u32,
}

impl Images {
    /// `count` consecutive new image ids, the first returned.
    fn reserve(&mut self, count: u32) -> Result<u32, GsvError> {
        let base = self.last_id.checked_add(1).ok_or(GsvError::IdsExhausted)?;
        self.last_id = self
            .last_id
            .checked_add(count)
            .ok_or(GsvError::IdsExhausted)?;
        Ok(base)
    }
}

/// An image laid out from the first byte of a bound native memory.
#[derive(Clone, Copy)]
struct NativeImage {
    memory: u32,
    preference: ImagePreference,
}

/// Where an image's pixels are and how they are laid out.
pub(super) struct ImageSurface {
    /// The application address of the image's first byte.
    pub(super) address: u64,
    pub(super) preference: ImagePreference,
}

struct NativeMemory {
    size: u64,
    /// The application address of the memory's first byte, once bound.
    backing: Option<u64>,
}

impl NativeObjects {
    /// A new unbacked memory of `size` bytes and its id.
    pub(super) fn create_memory(&self, size: u64) -> Result<u32, GsvError> {
        self.memories
            .lock()
            .unwrap()
            .insert(NativeMemory {
                size,
                backing: None,
            })
            .ok_or(GsvError::IdsExhausted)
    }

    /// Backs memory `id` from its `offset` with `size` bytes of application
    /// memory at `address`; the range is whole pages inside the memory, and
    /// the memory's first byte has an address.
    pub(super) fn bind_memory(
        &self,
        id: u32,
        address: u64,
        size: u64,
        offset: u64,
    ) -> Result<(), GsvError> {
        let mut memories = self.memories.lock().unwrap();
        let memory = memories
            .get_mut(id)
            .ok_or(GsvError::InvalidNativeMemory(id))?;
        let fits = offset
            .checked_add(size)
            .is_some_and(|end| end <= memory.size)
            && (address | size | offset).is_multiple_of(PAGE);
        let backing = address.checked_sub(offset).filter(|_| fits);
        match (backing, memory.backing) {
            (Some(backing), None) => {
                memory.backing = Some(backing);
                Ok(())
            }
            _ => Err(GsvError::InvalidNativeMemoryBinding { id, size, offset }),
        }
    }

    /// A new image of `preference` in native memory `memory` and its id; 0
    /// is never an id. The memory must be bound and hold the image.
    pub(super) fn create_image(
        &self,
        preference: &ImagePreference,
        memory: u32,
    ) -> Result<u32, GsvError> {
        {
            let memories = self.memories.lock().unwrap();
            let bound = memories
                .get(memory)
                .ok_or(GsvError::InvalidNativeMemory(memory))?;
            if bound.backing.is_none() || bound.size < preference.size()? {
                return Err(GsvError::ImageOutsideMemory(memory));
            }
        }
        let mut images = self.images.lock().unwrap();
        let id = images.reserve(1)?;
        images.by_id.insert(
            id,
            NativeImage {
                memory,
                preference: *preference,
            },
        );
        Ok(id)
    }

    /// Destroys native memory `id`, which no decoder image pool may hold.
    pub(super) fn destroy_memory(&self, id: u32) -> Result<(), GsvError> {
        let pools = self.pools.lock().unwrap();
        if pools.iter().any(|pool| pool.memory == id) {
            return Err(GsvError::NativeMemoryInUse(id));
        }
        self.memories
            .lock()
            .unwrap()
            .remove(id)
            .map(drop)
            .ok_or(GsvError::InvalidNativeMemory(id))
    }

    /// A pool of `count` images of `preference` from the first byte of
    /// native memory `memory`, which must be bound and hold them all, and its
    /// first image handle. `process` is the memory the images are written to.
    pub(super) fn create_pool(
        &self,
        preference: &DecodePreference,
        count: u32,
        memory: u32,
        process: &RetainedProcessMemory,
    ) -> Result<u32, GsvError> {
        let layout = preference.layout()?;
        let size = layout.pool_size(count).ok_or(GsvError::ImageTooLarge)?;
        let mut pools = self.pools.lock().unwrap();
        let address = {
            let memories = self.memories.lock().unwrap();
            let bound = memories
                .get(memory)
                .ok_or(GsvError::InvalidNativeMemory(memory))?;
            bound
                .backing
                .filter(|backing| {
                    count > 0 && size <= bound.size && backing.checked_add(size).is_some()
                })
                .ok_or(GsvError::ImageOutsideMemory(memory))?
        };
        let base = self.images.lock().unwrap().reserve(count)?;
        pools.push(Pool::new(base, memory, address, layout, count, process));
        Ok(base)
    }

    /// Finalizes the pool whose first image is `base`. When this returns, no
    /// decoder writes any of its images again.
    pub(super) fn finalize_pool(&self, base: u32) -> Result<(), GsvError> {
        let mut pools = self.pools.lock().unwrap();
        let index = pools
            .iter()
            .position(|pool| pool.base == base)
            .ok_or(GsvError::InvalidImagePool(base))?;
        pools.swap_remove(index).retire();
        Ok(())
    }

    /// The pool image with `handle`.
    pub(super) fn pool_image(&self, handle: u32) -> Result<Arc<PoolImage>, GsvError> {
        self.pools
            .lock()
            .unwrap()
            .iter()
            .find_map(|pool| pool.image(handle))
            .cloned()
            .ok_or(GsvError::InvalidPoolImage(handle))
    }

    /// Destroys image `id`. A presentation of it keeps its own surface.
    pub(super) fn destroy_image(&self, id: u32) -> Result<(), GsvError> {
        self.images
            .lock()
            .unwrap()
            .by_id
            .remove(&id)
            .map(drop)
            .ok_or(GsvError::InvalidNativeImage(id))
    }

    /// The surface of image `id`.
    pub(super) fn image_surface(&self, id: u32) -> Result<ImageSurface, GsvError> {
        let image = *self
            .images
            .lock()
            .unwrap()
            .by_id
            .get(&id)
            .ok_or(GsvError::InvalidNativeImage(id))?;
        let memories = self.memories.lock().unwrap();
        let address = memories
            .get(image.memory)
            .and_then(|memory| memory.backing)
            .ok_or(GsvError::ImageOutsideMemory(image.memory))?;
        Ok(ImageSurface {
            address,
            preference: image.preference,
        })
    }

    /// The guest backing `(address, page_aligned_size)` of native image `id`,
    /// whether created via `CreateNativeImage` (429) or
    /// `InitializeDecoderImagePool` (911).
    pub(super) fn image_backing(&self, id: u32) -> Option<(u64, u64)> {
        if let Ok(surface) = self.image_surface(id) {
            let size = surface.preference.size().ok()?.next_multiple_of(PAGE);
            return Some((surface.address, size));
        }
        let image = self.pool_image(id).ok()?;
        Some((image.address, image.layout.image_size))
    }
}
