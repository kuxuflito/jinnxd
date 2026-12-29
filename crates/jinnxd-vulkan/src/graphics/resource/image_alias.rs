//! Storage-format aliases with immutable publication and shared allocation lifetime.
use super::*;
use std::sync::{
    Mutex,
    atomic::{AtomicPtr, Ordering},
};

#[derive(Default)]
pub(super) struct ImageMemory {
    pub(super) allocation: Option<crate::device_memory::MemoryBlock>,
    pub(super) pooled: Option<crate::memory_pool::MemorySlice>,
    pub(super) size: u64,
    pub(super) dedicated: bool,
}

struct Entry {
    format: crate::Format,
    image: Arc<NativeImage>,
    next: *mut Entry,
}
#[derive(Default)]
pub(super) struct AliasCache {
    head: AtomicPtr<Entry>,
    creation: Mutex<()>,
}
impl AliasCache {
    fn find(&self, format: crate::Format) -> Option<&Arc<NativeImage>> {
        let mut current = self.head.load(Ordering::Acquire);
        while !current.is_null() {
            // SAFETY: Release publication initializes immutable entries. The
            // borrowed cache owns every entry until its exclusive destruction;
            // writers only prepend and never change an existing entry or link.
            let entry = unsafe { &*current };
            if entry.format == format {
                return Some(&entry.image);
            }
            current = entry.next;
        }
        None
    }
}
impl Drop for AliasCache {
    fn drop(&mut self) {
        let mut current = *self.head.get_mut();
        while !current.is_null() {
            // SAFETY: Exclusive cache destruction excludes lookups/publication.
            // Each node is uniquely allocated and owned by this chain. Native
            // submissions retain used images independently of their cache nodes.
            let entry = unsafe { Box::from_raw(current) };
            current = entry.next;
        }
    }
}

impl NativeImage {
    /// The parent borrow pins the immutable cache entry. Initialization follows
    /// the caller's main-preload or admitted-background creation boundary.
    pub(crate) fn alias(
        &self,
        format: crate::Format,
        initialize: impl FnOnce(ImageAllocation) -> Result<Arc<NativeImage>>,
    ) -> Result<&Arc<NativeImage>> {
        if let Some(image) = self.aliases.find(format) {
            return Ok(image);
        }
        let _creation = self.aliases.creation.lock().unwrap();
        if let Some(image) = self.aliases.find(format) {
            return Ok(image);
        }
        let image = initialize(self.allocate_alias(format)?)?;
        let entry = Box::into_raw(Box::new(Entry {
            format,
            image,
            next: self.aliases.head.load(Ordering::Relaxed),
        }));
        self.aliases.head.store(entry, Ordering::Release);
        // SAFETY: This initialized entry is owned by the borrowed parent cache
        // and remains immutable until that cache's exclusive destruction.
        Ok(unsafe { &(*entry).image })
    }

    fn allocate_alias(&self, format: crate::Format) -> Result<ImageAllocation> {
        let ImageBacking::Bound(parent) = &self.backing else {
            return Err(Error::Unsupported("alias of a sparse-resident image"));
        };
        if parent.owner.dedicated {
            return Err(Error::Unsupported("alias of dedicated image allocation"));
        }
        let storage = self.info.samples == vk::SampleCountFlags::TYPE_1
            || self.device.features().shader_storage_image_multisample != 0;
        let native_format = self
            .device
            .formats()
            .texture(format, storage)
            .ok_or(Error::Unsupported("native alias format"))?;
        let mut usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        if format.is_depth_or_stencil() {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else if format.is_color_target() {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        if storage && format.is_image() {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        let info = ImageInfo {
            format: native_format,
            usage,
            ..self.info
        };
        let (flags, info, format_features) = Self::validate_create(&self.device, info, &[], true)?;
        let mut owner = Self {
            history: Default::default(),
            device: self.device.clone(),
            handle: vk::Image::null(),
            backing: ImageBacking::Bound(BoundMemory {
                memory: parent.memory,
                owner: parent.owner.clone(),
                offset: parent.offset,
                memory_type: parent.memory_type,
            }),
            aliases: AliasCache::default(),
            info,
            format_features,
            view_formats: Vec::new(),
            compatible_views: true,
            retention: Default::default(),
            queue_uses: self.queue_uses.clone(),
        };
        owner.create_handle(flags)?;
        let (requirements, dedicated) = owner.memory_requirements();
        // SAFETY: The shared owner retains the exact allocation. These native
        // requirements establish that this image can bind the same memory range.
        unsafe {
            if dedicated
                || requirements.memory_type_bits & (1 << parent.memory_type) == 0
                || !parent.offset.is_multiple_of(requirements.alignment)
                || requirements.size > parent.owner.size
            {
                return Err(Error::Unsupported("native alias allocation requirements"));
            }
            owner
                .device
                .raw
                .bind_image_memory(owner.handle, parent.memory, parent.offset)?;
        }
        Ok(ImageAllocation::new(Arc::new(owner)))
    }
}
