use crate::{
    Device, Error, Result,
    graphics::{
        AllocationSettings, BufferMemoryClass, ImageDescriptor, ImageResidency, NativeBuffer,
        NativeImage, NativeMemoryPool, sparse_image::TilePool,
    },
};
use ash::vk;
use std::sync::{Arc, Mutex, OnceLock};

/// Standard block size for pooled sparse-unit backing buffers (`PoolBufferPlacement::Units`) on
/// a device with a large device-local heap: large so resident pool chunks share a handful of
/// `VkDeviceMemory` allocations rather than adding one allocation per chunk to every submission.
/// Smaller heaps use the standard block size.
const SPARSE_POOL_BLOCK_BYTES: u64 = 256 * 1024 * 1024;
/// Standard block size cap for evictable paged/streaming images, keeping them in smaller blocks
/// separate from persistent static textures and sparse metadata so evicting idle streamed textures
/// returns device memory promptly.
const EVICTABLE_IMAGE_BLOCK_BYTES: u64 = 16 * 1024 * 1024;
/// The alignment a descriptor buffer's allocation has at least, whatever the device's
/// descriptor offset alignment.
const DESCRIPTOR_BUFFER_ALIGNMENT: u64 = 256;

/// The pool of one resource class, created on first use. Returned resources retain
/// their physical owner independently of this value.
pub struct MemoryAllocationDomain {
    class: crate::graphics::MemoryPoolClass,
    device: Arc<Device>,
    settings: AllocationSettings,
    pool: Mutex<Option<Arc<NativeMemoryPool>>>,
    /// Separate large-block pool for `PoolBufferPlacement::Units` / `SparseAliasable` chunks,
    /// keeping segment-unit memory out of small general blocks and reducing the total count of
    /// `VkDeviceMemory` allocations.
    sparse_pool: Mutex<Option<Arc<NativeMemoryPool>>>,
    /// Separate smaller-block pool for evictable paged/streaming optimal images.
    evictable_image_pool: Mutex<Option<Arc<NativeMemoryPool>>>,
    profile: Mutex<Option<Arc<crate::AllocationProfile>>>,
    /// The tiles of this image domain's sparse-resident images.
    tiles: OnceLock<Arc<TilePool>>,
}
impl MemoryAllocationDomain {
    pub fn new(
        device: Arc<Device>,
        class: crate::graphics::MemoryPoolClass,
        settings: AllocationSettings,
    ) -> Self {
        Self {
            class,
            device,
            settings,
            pool: Mutex::new(None),
            sparse_pool: Mutex::new(None),
            evictable_image_pool: Mutex::new(None),
            profile: Mutex::new(None),
            tiles: OnceLock::new(),
        }
    }
    /// Retains one explicitly shared lazy device/title session across domains.
    pub fn new_profiled(
        device: Arc<Device>,
        class: crate::graphics::MemoryPoolClass,
        settings: AllocationSettings,
        profile: Arc<crate::AllocationProfile>,
    ) -> Self {
        let mut domain = Self::new(device, class, settings);
        *domain.profile.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(profile);
        domain
    }
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }
    pub fn class(&self) -> crate::graphics::MemoryPoolClass {
        self.class
    }
    /// A persistently host-mapped descriptor buffer with `usage` and a device address, aligned
    /// for `VK_EXT_descriptor_buffer`.
    pub(crate) fn descriptor_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<crate::resources::Buffer> {
        self.require_buffer_class()?;
        let alignment = self
            .device
            .descriptor_buffer_properties()
            .map_or(DESCRIPTOR_BUFFER_ALIGNMENT, |props| {
                props.offset_alignment.max(DESCRIPTOR_BUFFER_ALIGNMENT)
            });
        let size = size.next_multiple_of(alignment);
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        self.with_pool_or_dedicated(
            |pool| {
                crate::resources::Buffer::pooled_class(
                    pool,
                    size,
                    usage,
                    alignment,
                    BufferMemoryClass::HostMappedNoCache,
                )
            },
            || {
                crate::resources::Buffer::with_memory_class(
                    self.device.clone(),
                    size,
                    usage,
                    alignment,
                    BufferMemoryClass::HostMappedNoCache,
                    self.memory_policy()?,
                )
            },
        )
    }
    /// Device-local storage of `size` bytes in its own allocation of one of `memory_types`,
    /// padded to `alignment`, as a sparse buffer's range can bind it. Commands must initialize
    /// its bytes before any dependent read.
    pub(crate) fn allocate_sparse_backing(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        alignment: u64,
        memory_types: u32,
    ) -> Result<crate::resources::Buffer> {
        let policy = self.memory_policy()?;
        crate::resources::Buffer::with_memory_types(
            self.device.clone(),
            size,
            usage,
            alignment,
            crate::graphics::BufferMemoryClass::DeviceLocal,
            policy,
            memory_types,
        )
    }
    /// Uninitialized destination with allocation-class recovery. Commands
    /// must initialize its bytes before any dependent read.
    pub fn allocate(
        &self,
        size: u64,
        class: crate::graphics::BufferMemoryClass,
    ) -> Result<Arc<NativeBuffer>> {
        self.require_buffer_class()?;
        if size == 0 || size > (usize::MAX / 4) as u64 {
            return Err(Error::Unsupported("allocation domain destination extent"));
        }
        self.with_pool_or_dedicated(
            |pool| NativeBuffer::allocate_class_pooled(pool, size, class),
            || NativeBuffer::allocate_configured(self.device.clone(), size, class, &self.settings),
        )
    }
    pub(crate) fn allocate_gal_buffer(
        &self,
        size: u64,
        access: crate::gal::BufferAccess,
    ) -> Result<Arc<NativeBuffer>> {
        self.require_buffer_class()?;
        if size == 0 || size > (usize::MAX / 4) as u64 {
            return Err(Error::Unsupported("renderer buffer extent"));
        }
        let class = access
            .memory_class()
            .unwrap_or(crate::graphics::BufferMemoryClass::HostMapped);
        let alignment = if access.contains(crate::gal::BufferAccess::SPARSE_COMPATIBLE) {
            64 * 1024
        } else if access.contains(crate::gal::BufferAccess::DEVICE_ADDRESS) {
            // A bank word may name the buffer's first byte.
            u64::from(jinnxd_shader::blocks::BANK_ALIGNMENT)
        } else {
            1
        };
        self.with_pool_or_dedicated(
            |pool| NativeBuffer::allocate_gal_pooled(pool, size, class, alignment, access),
            || {
                NativeBuffer::allocate_gal_dedicated(
                    self.device.clone(),
                    size,
                    class,
                    alignment,
                    access,
                    &self.settings,
                )
            },
        )
    }
    /// The pool in `slot`, created on first use with standard blocks of `block_bytes` and no
    /// preallocation.
    fn lazy_pool(
        &self,
        slot: &Mutex<Option<Arc<NativeMemoryPool>>>,
        class: crate::graphics::MemoryPoolClass,
        block_bytes: u64,
    ) -> Result<Arc<NativeMemoryPool>> {
        let mut current = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = current.as_ref() {
            return Ok(pool.clone());
        }
        let mut settings = self.settings.clone();
        settings.min_block_bytes = block_bytes;
        settings.preallocation = Some(false);
        let pool = NativeMemoryPool::allocation_policy(self.device.clone(), &settings, class)?;
        *current = Some(pool.clone());
        Ok(pool)
    }
    /// Allocates a device-local buffer aligned and placed so a native sparse buffer alias
    /// can bind ranges of it without a dedicated allocation, sub-allocated from large blocks
    /// to keep the device's live `VkDeviceMemory` count small.
    pub(crate) fn allocate_sparse_pool_buffer(
        &self,
        size: u64,
        access: crate::gal::BufferAccess,
        alignment: u64,
        memory_types: u32,
    ) -> Result<Arc<NativeBuffer>> {
        self.require_buffer_class()?;
        let standard = self.settings.standard_block_bytes();
        let block_bytes = match crate::memory_pool::large_device_local_heap(&self.device) {
            true => standard.max(SPARSE_POOL_BLOCK_BYTES),
            false => standard,
        };
        let pool = self.lazy_pool(
            &self.sparse_pool,
            crate::graphics::MemoryPoolClass::Buffer,
            block_bytes,
        )?;
        NativeBuffer::allocate_gal_sparse_pooled(pool, size, alignment, access, memory_types)
    }
    /// Ordinary immutable upload backing, retaining the supplied physical domain.
    pub fn upload(&self, bytes: &[u8]) -> Result<Arc<NativeBuffer>> {
        self.require_buffer_class()?;
        if bytes.is_empty() {
            return Err(Error::Unsupported("empty allocation domain upload"));
        }
        self.with_pool(|pool| NativeBuffer::upload_pooled(pool, bytes))
    }
    /// Four native feedback positions retained across continuing draws.
    /// Captures write them through `cmd_end_transform_feedback`, write
    /// pointer loads through a fill.
    pub fn allocate_feedback_counter(&self) -> Result<Arc<NativeBuffer>> {
        // Byte count reports copy the counters out.
        self.allocate_staging(
            16,
            vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        )
    }
    pub(crate) fn allocate_staging(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Arc<NativeBuffer>> {
        self.require_buffer_class()?;
        // Transform-feedback usage covers counters and the gap placeholder.
        let feedback = vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT
            | vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT;
        let allowed =
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | feedback;
        if size == 0
            || size > (usize::MAX / 4) as u64
            || usage.is_empty()
            || !allowed.contains(usage)
            || (usage.intersects(feedback) && self.device.feedback.is_none())
        {
            return Err(Error::Unsupported("native staging extent or usage"));
        }
        self.with_pool_or_dedicated(
            |pool| {
                let inner = crate::resources::Buffer::pooled_class(
                    pool,
                    size,
                    usage,
                    1,
                    BufferMemoryClass::HostMapped,
                )?;
                Ok(NativeBuffer::destination_owner(inner, usage))
            },
            || {
                let policy = self.memory_policy()?;
                let inner = crate::resources::Buffer::with_memory_class(
                    self.device.clone(),
                    size,
                    usage,
                    1,
                    BufferMemoryClass::HostMapped,
                    policy,
                )?;
                Ok(NativeBuffer::destination_owner(inner, usage))
            },
        )
    }
    /// Creates storage on an explicit standalone native queue. Initialization
    /// is admitted and retained by that queue's command pool before publication.
    pub fn allocate_image(
        &self,
        queue: &crate::Queue,
        info: crate::graphics::ImageInfo,
        formats: &[vk::Format],
    ) -> Result<Arc<NativeImage>> {
        self.create_image(queue, info, formats, false)
    }
    pub fn allocate_mutable_image(
        &self,
        queue: &crate::Queue,
        info: crate::graphics::ImageInfo,
        formats: &[vk::Format],
    ) -> Result<Arc<NativeImage>> {
        self.create_image(queue, info, formats, true)
    }
    fn create_image(
        &self,
        queue: &crate::Queue,
        info: crate::graphics::ImageInfo,
        formats: &[vk::Format],
        mutable: bool,
    ) -> Result<Arc<NativeImage>> {
        if !Arc::ptr_eq(queue.device(), &self.device) {
            return Err(Error::Unsupported("image creation queue device"));
        }
        // Sparse binds and the work that uses them belong to the render queue.
        if info.residency == ImageResidency::Sparse {
            return Err(Error::Unsupported(
                "sparse-resident image on a standalone queue",
            ));
        }
        let allocation = self.allocate_image_policy(info, formats, mutable)?;
        crate::graphics::initialize_background_image(queue, allocation)
    }
    pub(crate) fn allocate_image_uninitialized(
        &self,
        info: crate::graphics::ImageInfo,
        formats: &[vk::Format],
    ) -> Result<crate::graphics::ImageAllocation> {
        self.allocate_image_policy(info, formats, false)
    }
    pub(crate) fn allocate_mutable_image_uninitialized(
        &self,
        info: crate::graphics::ImageInfo,
        usage_formats: &[vk::Format],
    ) -> Result<crate::graphics::ImageAllocation> {
        self.allocate_image_policy(info, usage_formats, true)
    }
    /// Allocates an uninitialized optimal image from the evictable image pool, using smaller
    /// blocks isolated from persistent static textures and sparse metadata.
    pub(crate) fn allocate_evictable_image_uninitialized(
        &self,
        info: crate::graphics::ImageInfo,
        formats: &[vk::Format],
        compatible_views: bool,
    ) -> Result<crate::graphics::ImageAllocation> {
        use crate::graphics::MemoryPoolClass;
        if self.class != MemoryPoolClass::OptimalImage {
            return Err(Error::Unsupported("image allocation in buffer domain"));
        }
        let descriptor = ImageDescriptor::new(&self.device, info, formats, compatible_views)?;
        // Held blocks stay with the pool, so smaller ones would return nothing to the device.
        let held = self
            .pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .filter(|pool| pool.is_held())
            .cloned();
        if let Some(pool) = held {
            return descriptor.pooled(pool);
        }
        let pool = self.lazy_pool(
            &self.evictable_image_pool,
            MemoryPoolClass::OptimalImage,
            self.settings
                .standard_block_bytes()
                .min(EVICTABLE_IMAGE_BLOCK_BYTES),
        )?;
        descriptor.pooled(pool)
    }
    /// Holds the GPU memory of the title whose cache is in `directory`, in this domain and those
    /// that share its profile, until the returned owner drops. None where the settings leave
    /// memory with the device, or another title or a fixed profile holds it.
    ///
    /// # Errors
    /// Returns the error of the profile's worker when it cannot start.
    pub fn begin_title(&self, directory: &std::path::Path) -> Result<Option<crate::TitleMemory>> {
        self.profile().begin_title(directory)
    }
    /// The free device-local bytes in the blocks a running title holds; none while no title
    /// holds the domain's memory.
    pub(crate) fn held_free_bytes(&self) -> Option<u64> {
        self.pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|pool| pool.held_free_bytes())
    }
    /// Has the profile's worker return the domain's blocks that stayed empty since the last
    /// request to the device (`NativeMemoryPool::request_unused_release`).
    pub(crate) fn release_unused_blocks(&self) {
        let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(pool) = pool {
            pool.request_unused_release();
        }
    }
    /// Returns the memory that no resource uses to the device: the unused chunks of the sparse
    /// tiles and every pool's empty blocks, except those the settings keep ready and those a
    /// profile holds. The render thread calls it with no sparse bind in flight.
    pub(crate) fn release_empty_memory(&self) -> Result<()> {
        if let Some(tiles) = self.tiles.get() {
            tiles.release_unused_chunks()?;
        }
        for slot in [&self.pool, &self.sparse_pool, &self.evictable_image_pool] {
            let pool = slot.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some(pool) = pool {
                pool.release_empty_blocks();
            }
        }
        Ok(())
    }
    fn profile(&self) -> Arc<crate::AllocationProfile> {
        self.profile
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(|| crate::AllocationProfile::lazy(&self.device, &self.settings))
            .clone()
    }
    /// Blocking startup upload; ordinary gameplay retains ordered submissions.
    pub fn upload_rgba_for_startup(
        &self,
        staging: &Self,
        queue: &mut crate::Queue,
        size: [u32; 2],
        rgba: &[u8],
    ) -> Result<Arc<crate::graphics::NativeImage>> {
        use crate::graphics::{BufferRange, NativeImage, RenderBatch, RenderCommand};
        if self.class != crate::graphics::MemoryPoolClass::OptimalImage {
            return Err(Error::Unsupported("image upload in buffer domain"));
        }
        staging.require_buffer_class()?;
        if !Arc::ptr_eq(&self.device, queue.device()) || !Arc::ptr_eq(&self.device, &staging.device)
        {
            return Err(Error::Unsupported("startup allocation domain device"));
        }
        let info = NativeImage::rgba_upload_info(size, rgba)?;
        let (image, submission) = crate::graphics::RenderRecorder::record_and_submit(
            queue,
            crate::resources::FencePurpose::Upload,
            |recorder| {
                let image =
                    recorder.initialize_image(self.allocate_image_uninitialized(info, &[])?)?;
                let upload = staging.upload(rgba)?;
                let mut batch = RenderBatch::new(self.device.clone());
                batch.commands.push(RenderCommand::CopyBufferToImage {
                    source: BufferRange::new(upload, 0, rgba.len() as u64)?,
                    destination: image.full_view()?,
                    destination_offset: [0; 3],
                    extent: [size[0], size[1], 1],
                    row_length: 0,
                    image_height: 0,
                });
                batch.record_into(recorder)?;
                Ok(image)
            },
        )?;
        submission.wait()?;
        Ok(image)
    }

    /// A sparse image in the host driver's tile pool, using the device's image allocation settings.
    pub(crate) fn allocate_driver_sparse(
        &self,
        pool: Arc<TilePool>,
        info: crate::graphics::ImageInfo,
        formats: &[vk::Format],
        views: crate::graphics::ViewFormats,
    ) -> Result<crate::graphics::ImageAllocation> {
        let mut descriptor = ImageDescriptor::new(
            &self.device,
            info,
            formats,
            views == crate::graphics::ViewFormats::Mutable,
        )?;
        descriptor.allow_sparse_aliases(&self.device)?;
        self.with_pool(|mip_pool| descriptor.sparse(pool, Some(mip_pool), &self.settings))
    }

    pub(crate) fn tile_memory(
        &self,
        requirements: vk::MemoryRequirements,
        format: vk::Format,
    ) -> Result<Arc<crate::driver::SharedTile>> {
        self.with_pool(|pool| {
            let (memory, _, slice) = pool.allocate_image_in_bucket(
                requirements,
                crate::memory_pool::BlockBucket::SparseMetadata,
            )?;
            slice.commit_binding();
            Ok(Arc::new(crate::driver::SharedTile {
                memory,
                slice,
                requirements,
                format,
            }))
        })
    }

    fn allocate_image_policy(
        &self,
        info: crate::graphics::ImageInfo,
        formats: &[vk::Format],
        compatible_views: bool,
    ) -> Result<crate::graphics::ImageAllocation> {
        use crate::graphics::MemoryPoolClass;
        if self.class != MemoryPoolClass::OptimalImage {
            return Err(Error::Unsupported("image allocation in buffer domain"));
        }
        let descriptor = ImageDescriptor::new(&self.device, info, formats, compatible_views)?;
        if info.residency == ImageResidency::Sparse {
            let policy = self.memory_policy()?;
            let tiles = self
                .tiles
                .get_or_init(|| Arc::new(TilePool::new(self.device.clone(), policy)))
                .clone();
            return self
                .with_pool(|mip_pool| descriptor.sparse(tiles, Some(mip_pool), &self.settings));
        }
        self.with_pool(|pool| descriptor.pooled(pool))
    }
    fn require_buffer_class(&self) -> Result<()> {
        if self.class != crate::graphics::MemoryPoolClass::Buffer {
            return Err(Error::Unsupported("buffer allocation in image domain"));
        }
        Ok(())
    }
    /// The memory type choice of this domain's settings.
    pub(crate) fn memory_policy(&self) -> Result<crate::allocation_policy::MemoryPolicy> {
        crate::allocation_policy::MemoryPolicy::new(&self.device, &self.settings)
    }
    /// Allocates from this domain's pool, created on first use.
    fn with_pool<T>(&self, allocate: impl FnOnce(Arc<NativeMemoryPool>) -> Result<T>) -> Result<T> {
        self.pooled_or(allocate, Err)
    }
    /// As `with_pool`; a resource whose driver requires its own allocation
    /// takes `dedicated`.
    fn with_pool_or_dedicated<T>(
        &self,
        allocate: impl FnOnce(Arc<NativeMemoryPool>) -> Result<T>,
        dedicated: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        self.pooled_or(allocate, |error| match error {
            Error::DedicatedAllocationRequired => dedicated(),
            error => Err(error),
        })
    }
    fn pooled_or<T>(
        &self,
        allocate: impl FnOnce(Arc<NativeMemoryPool>) -> Result<T>,
        refused: impl FnOnce(Error) -> Result<T>,
    ) -> Result<T> {
        let mut current = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let profile = self.profile();
        let pool = match current.as_ref() {
            Some(pool) => pool.clone(),
            None => NativeMemoryPool::for_domain(
                self.device.clone(),
                self.class,
                &self.settings,
                profile,
            )?,
        };
        match allocate(pool.clone()) {
            Ok(resource) => {
                *current = Some(pool);
                Ok(resource)
            }
            Err(error) => {
                drop(pool);
                refused(error)
            }
        }
    }
}
