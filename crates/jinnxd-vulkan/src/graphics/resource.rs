use crate::{Device, Error, Result, mapped_memory::Growth, resources::Buffer};
use ash::vk;
use std::sync::{Arc, OnceLock};

mod image_alias;
use image_alias::{AliasCache, ImageMemory};

/// Ordinary buffer backing includes transform feedback usage when enabled.
/// Immutable staging retains its separate transfer/upload usage contract.
pub(super) fn destination_usage(device: &Device) -> vk::BufferUsageFlags {
    let mut usage = vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER;
    if device.feedback.is_some() {
        usage |= vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT;
    }
    if device.supports_descriptor_buffer() {
        usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    }
    usage
}

/// GAL buffer usage: destination usage with texel views, and a device
/// address when `access` asks for one and the device supports them, for
/// shaders that reach a buffer through its address.
fn gal_usage(device: &Device, access: crate::gal::BufferAccess) -> vk::BufferUsageFlags {
    let usage = destination_usage(device)
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
    if access.contains(crate::gal::BufferAccess::DEVICE_ADDRESS)
        && device.has_host_driver_device_addresses()
    {
        usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
    } else {
        usage
    }
}

/// Native storage retained by GPU commands. Uploads initialize bytes before
/// publication; submission readback waits for completion.
pub struct NativeBuffer {
    pub(super) uses: super::buffer_uses::BufferUses,
    pub(crate) inner: Buffer,
    pub(crate) sparse: Option<super::sparse::SparseBacking>,
    /// Converted buffer cache owned by the render thread.
    pub(super) converted: super::conversion::ConvertedBuffers,
    pub(super) texel_usage: vk::BufferUsageFlags,
    pub(super) feedback_usage: bool,
    pub(super) pending: super::buffer_mirrors::PendingData,
    pub(super) retention: super::submission::RetentionMark,
    /// Whether the memory is of a sparse pool allocation, which address segment units can show
    /// too.
    pub(crate) segment_unit_memory: bool,
}
impl NativeBuffer {
    // Conversion destinations use the input buffer's pool or dedicated allocation.
    pub(super) fn conversion_destination(
        &self,
        size: u64,
        class: super::BufferMemoryClass,
    ) -> Result<Arc<Self>> {
        if let Some(pool) = self.inner.allocation_pool() {
            return match Self::allocate_class_pooled(pool.clone(), size, class) {
                Err(Error::DedicatedAllocationRequired) => Self::allocate_with_policy(
                    self.device().clone(),
                    size,
                    class,
                    pool.memory_policy(),
                ),
                result => result,
            };
        }
        Self::allocate(self.device().clone(), size, class)
    }
    /// Uninitialized native destination. The caller must enqueue initialization
    /// before reads; device-local storage is never synchronously CPU mapped.
    pub fn allocate(
        device: Arc<Device>,
        size: u64,
        class: super::BufferMemoryClass,
    ) -> Result<Arc<Self>> {
        Self::allocate_configured(device, size, class, &super::AllocationSettings::default())
    }
    pub(crate) fn driver_predicate(device: Arc<Device>, size: u64) -> Result<Arc<Self>> {
        let policy = crate::allocation_policy::MemoryPolicy::new(
            &device,
            &super::AllocationSettings::default(),
        )?;
        let usage = destination_usage(&device) | vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT;
        Self::allocate_with_policy_and_usage(
            device,
            size,
            super::BufferMemoryClass::DeviceLocal,
            policy,
            usage,
            4,
        )
    }
    /// Allocates a dedicated GAL buffer.
    pub(crate) fn allocate_gal_dedicated(
        device: Arc<Device>,
        size: u64,
        class: super::BufferMemoryClass,
        alignment: u64,
        access: crate::gal::BufferAccess,
        settings: &super::AllocationSettings,
    ) -> Result<Arc<Self>> {
        let usage = gal_usage(&device, access);
        let policy = crate::allocation_policy::MemoryPolicy::new(&device, settings)?;
        Self::allocate_with_policy_and_usage(device, size, class, policy, usage, alignment)
    }
    /// Allocates a non-dedicated device-local buffer aligned and placed for sparse aliasing.
    pub(crate) fn allocate_gal_sparse(
        device: Arc<Device>,
        size: u64,
        alignment: u64,
        access: crate::gal::BufferAccess,
        settings: &super::AllocationSettings,
        memory_types: u32,
    ) -> Result<Arc<Self>> {
        let usage = gal_usage(&device, access);
        let policy = crate::allocation_policy::MemoryPolicy::new(&device, settings)?;
        let inner = Buffer::with_memory_types(
            device,
            size,
            usage,
            alignment,
            super::BufferMemoryClass::DeviceLocal,
            policy,
            memory_types,
        )?;
        if inner.is_dedicated() {
            return Err(Error::DedicatedAllocationRequired);
        }
        Ok(Arc::new(Self {
            segment_unit_memory: true,
            ..Self::owned(inner, usage)
        }))
    }
    pub(crate) fn allocate_gal_sparse_pooled(
        pool: Arc<super::NativeMemoryPool>,
        size: u64,
        alignment: u64,
        access: crate::gal::BufferAccess,
        memory_types: u32,
    ) -> Result<Arc<Self>> {
        let usage = gal_usage(&pool.device, access);
        let inner = Buffer::pooled_with_memory_types(
            pool,
            size,
            usage,
            alignment,
            super::BufferMemoryClass::DeviceLocal,
            Some(memory_types),
        )?;
        Ok(Arc::new(Self {
            segment_unit_memory: true,
            ..Self::owned(inner, usage)
        }))
    }
    pub(crate) fn allocate_gal_pooled(
        pool: Arc<super::NativeMemoryPool>,
        size: u64,
        class: super::BufferMemoryClass,
        alignment: u64,
        access: crate::gal::BufferAccess,
    ) -> Result<Arc<Self>> {
        let usage = gal_usage(&pool.device, access);
        let inner = Buffer::pooled_class(pool, size, usage, alignment, class)?;
        Ok(Self::owner(inner, usage))
    }
    pub(crate) fn allocate_configured(
        device: Arc<Device>,
        size: u64,
        class: super::BufferMemoryClass,
        settings: &super::AllocationSettings,
    ) -> Result<Arc<Self>> {
        let policy = crate::allocation_policy::MemoryPolicy::new(&device, settings)?;
        Self::allocate_with_policy(device, size, class, policy)
    }
    fn allocate_with_policy(
        device: Arc<Device>,
        size: u64,
        class: super::BufferMemoryClass,
        policy: crate::allocation_policy::MemoryPolicy,
    ) -> Result<Arc<Self>> {
        let usage = destination_usage(&device);
        Self::allocate_with_policy_and_usage(device, size, class, policy, usage, 1)
    }
    fn allocate_with_policy_and_usage(
        device: Arc<Device>,
        size: u64,
        class: super::BufferMemoryClass,
        policy: crate::allocation_policy::MemoryPolicy,
        usage: vk::BufferUsageFlags,
        alignment: u64,
    ) -> Result<Arc<Self>> {
        let inner = Buffer::with_memory_class(device, size, usage, alignment, class, policy)?;
        Ok(Self::owner(inner, usage))
    }
    pub(crate) fn allocate_class_pooled(
        pool: Arc<super::NativeMemoryPool>,
        size: u64,
        class: super::BufferMemoryClass,
    ) -> Result<Arc<Self>> {
        let usage = destination_usage(&pool.device);
        let inner = Buffer::pooled_class(pool, size, usage, 1, class)?;
        Ok(Self::destination_owner(inner, usage))
    }
    pub(crate) fn destination_owner(inner: Buffer, usage: vk::BufferUsageFlags) -> Arc<Self> {
        Self::owner(inner, usage)
    }
    /// Copies bytes out of a persistently mapped host-visible buffer at `offset`.
    pub fn read_mapped(&self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        self.inner.read_at(offset, bytes)
    }
    fn owner(inner: Buffer, usage: vk::BufferUsageFlags) -> Arc<Self> {
        Arc::new(Self::owned(inner, usage))
    }
    fn owned(inner: Buffer, usage: vk::BufferUsageFlags) -> Self {
        Self {
            uses: super::buffer_uses::BufferUses::new(inner.size),
            inner,
            sparse: None,
            converted: Default::default(),
            texel_usage: usage
                & (vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
                    | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER),
            feedback_usage: usage.contains(vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT),
            retention: Default::default(),
            pending: Default::default(),
            segment_unit_memory: false,
        }
    }
    pub(crate) fn rented_range(
        &self,
        command: &Arc<crate::resources::CommandBufferUse>,
        offset: u64,
        size: u64,
    ) -> bool {
        self.uses.rented(command, offset, size)
    }
    /// Writes the mapped range once no command buffer uses it. The caller
    /// invalidates converted copies after the write.
    pub(crate) fn set_host_data(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.range(offset, bytes.len() as u64)?;
        self.uses.wait(offset, bytes.len() as u64)?;
        self.inner.write_at(offset, bytes)
    }
    pub fn memory_class(&self) -> Option<super::BufferMemoryClass> {
        self.inner.memory_class
    }
    /// Whether this buffer's backing is mapped, independently of readback staging.
    pub fn is_host_mapped(&self) -> bool {
        self.sparse.is_none() && self.inner.is_host_mapped()
    }
    /// Whether this buffer's backing is mapped and cached for CPU reads.
    pub(crate) fn is_host_cached(&self) -> bool {
        self.sparse.is_none() && self.inner.is_host_cached()
    }
    /// Completes the GPU writes to the range that unreleased command buffers
    /// hold, so a mapped read sees them: `flush` submits the open recording,
    /// then every submission writing the range is waited for.
    pub(crate) fn finish_gpu_writes(
        &self,
        offset: u64,
        size: u64,
        flush: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if !self.uses.write_in_use(offset, size) {
            return Ok(());
        }
        flush()?;
        self.uses.wait_writes(offset, size)
    }
    /// Whether CPU writes to the range are held as pending data rather than
    /// in the buffer (see `submission::buffer_upload`).
    pub(crate) fn has_pending_data(
        &self,
        access: &mut super::RenderAccess,
        offset: u64,
        size: u64,
    ) -> bool {
        self.pending
            .get(access)
            .is_some_and(|pending| pending.overlaps(&(offset..offset.saturating_add(size))))
    }
    /// Copies the mapped allocation at `offset` into `output`.
    /// The caller synchronizes GPU writes.
    pub(crate) fn read_host_mapped(&self, offset: u64, output: &mut [u8]) -> Result<()> {
        if !self.is_host_mapped() {
            return Err(Error::Unsupported("unmapped source buffer CPU read"));
        }
        self.inner.read_range_into(offset, output)
    }
    /// The mapped bytes at `offset`, without copying them.
    pub(crate) fn host_mapped_bytes(
        &self,
        offset: u64,
        size: u64,
    ) -> Result<jinnxd_memory::copy::SharedBytes<'_>> {
        if !self.is_host_mapped() {
            return Err(Error::Unsupported("unmapped source buffer CPU read"));
        }
        self.inner.mapped_bytes(offset, size)
    }
    /// Sparse buffers can span several native memory types.
    pub fn memory_type_index(&self) -> Option<u32> {
        self.sparse.is_none().then_some(self.inner.memory_type)
    }
    /// A host-initialized buffer allocated from a host-mapped pool.
    /// Commands retain the selected slice through their completion fence.
    pub(crate) fn upload_pooled(
        pool: Arc<super::NativeMemoryPool>,
        bytes: &[u8],
    ) -> Result<Arc<Self>> {
        if bytes.is_empty() {
            return Err(Error::Unsupported("empty pooled native buffer"));
        }
        let usage = destination_usage(&pool.device);
        let inner = Buffer::pooled_class(
            pool,
            bytes.len() as u64,
            usage,
            1,
            super::BufferMemoryClass::HostMapped,
        )?;
        inner.write(bytes)?;
        Ok(Arc::new(Self {
            uses: super::buffer_uses::BufferUses::new(inner.size),
            inner,
            sparse: None,
            converted: Default::default(),
            texel_usage: vk::BufferUsageFlags::empty(),
            feedback_usage: usage.contains(vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT),
            retention: Default::default(),
            pending: Default::default(),
            segment_unit_memory: false,
        }))
    }
    /// A buffer over imported guest memory pages, with a device address.
    pub(crate) fn import_guest(
        device: Arc<Device>,
        pages: crate::GuestMemoryPages,
        uses: crate::GuestMemoryUse,
    ) -> Result<Arc<Self>> {
        let inner = Buffer::import_guest(device, pages, uses)?;
        let usage = inner.usage;
        Ok(Self::owner(inner, usage))
    }
    /// The device address of the buffer's first byte.
    pub(crate) fn device_address(&self) -> Result<u64> {
        self.inner.device_address()
    }
    pub(crate) fn require_usage(&self, usage: vk::BufferUsageFlags) -> Result<()> {
        if self.inner.usage.contains(usage) {
            Ok(())
        } else {
            Err(Error::Unsupported("native buffer usage"))
        }
    }
    pub fn size(&self) -> u64 {
        self.inner.size
    }
    pub(crate) fn require_ready(&self) -> Result<()> {
        if self.sparse.as_ref().is_some_and(|backing| !backing.ready()) {
            Err(Error::Unsupported(
                "native sparse initial binding is not complete",
            ))
        } else {
            Ok(())
        }
    }
    pub fn device(&self) -> &Arc<Device> {
        &self.inner.device
    }
    pub(crate) fn staging_buffer(&self) -> &Buffer {
        &self.inner
    }
    pub(crate) fn range(&self, offset: u64, size: u64) -> Result<()> {
        if size == 0 || offset.checked_add(size).is_none_or(|v| v > self.size()) {
            Err(Error::Message(
                "native buffer range exceeds allocation".into(),
            ))
        } else {
            Ok(())
        }
    }
}

/// An exact byte range interpreted as texels, retaining its native allocation.
pub struct NativeBufferView {
    buffer: Arc<NativeBuffer>,
    pub(crate) handle: vk::BufferView,
    format: vk::Format,
    offset: u64,
    size: u64,
    pub(super) retention: super::submission::RetentionMark,
}
impl NativeBufferView {
    /// Validates that `device` supports a texel buffer view of `format` over `offset..offset + size`
    /// whose texel usage is `texel_usage`.
    pub(crate) fn validate_for_device(
        device: &Device,
        texel_usage: vk::BufferUsageFlags,
        format: vk::Format,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        let [width, height, bytes] = super::image_format::block(format)?;
        let limits = device.limits();
        if texel_usage.is_empty()
            || size == 0
            || width != 1
            || height != 1
            || !size.is_multiple_of(u64::from(bytes))
            || size / u64::from(bytes) > u64::from(limits.max_texel_buffer_elements)
        {
            return Err(Error::Unsupported("native texel view usage/format/range"));
        }
        let alignment = device.texel_buffer_alignment();
        let features = crate::Format::from_vulkan(format);
        for (usage, required, alignment) in [
            (
                vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER,
                vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER,
                alignment.uniform,
            ),
            (
                vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER,
                vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER,
                alignment.storage,
            ),
        ] {
            if texel_usage.contains(usage)
                && (!features.is_some_and(|format| device.formats().buffer(required, &[format]))
                    || !offset.is_multiple_of(texel_alignment(bytes, alignment)))
            {
                return Err(Error::Unsupported("native texel view format feature"));
            }
        }
        Ok(())
    }

    /// A view of `format` over `offset..offset + size` of `buffer`, with every texel usage of
    /// the buffer.
    pub fn new(
        buffer: Arc<NativeBuffer>,
        format: vk::Format,
        offset: u64,
        size: u64,
    ) -> Result<Arc<Self>> {
        buffer.range(offset, size)?;
        Self::validate_for_device(buffer.device(), buffer.texel_usage, format, offset, size)?;
        Self::create(buffer, format, offset, size, None)
    }

    /// A view of `format` over `offset..offset + size` of `buffer` that `validate_for_device`
    /// accepted for texel usage `usage`, which the view takes where the device lets a view
    /// narrow its buffer's usage. Fails for a buffer made without `usage`.
    pub(crate) fn validated(
        buffer: Arc<NativeBuffer>,
        format: vk::Format,
        offset: u64,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Arc<Self>> {
        buffer.range(offset, size)?;
        if !buffer.texel_usage.contains(usage) {
            return Err(Error::Unsupported(
                "a texel view of a buffer without its texel usage",
            ));
        }
        let usage = buffer
            .device()
            .supports_buffer_view_usage()
            .then_some(usage);
        Self::create(buffer, format, offset, size, usage)
    }

    fn create(
        buffer: Arc<NativeBuffer>,
        format: vk::Format,
        offset: u64,
        size: u64,
        usage: Option<vk::BufferUsageFlags>,
    ) -> Result<Arc<Self>> {
        let mut view_usage = usage.map(|usage| {
            vk::BufferUsageFlags2CreateInfoKHR::default().usage(vk::BufferUsageFlags2KHR::from_raw(
                u64::from(usage.as_raw()),
            ))
        });
        let mut info = vk::BufferViewCreateInfo::default()
            .buffer(buffer.inner.handle)
            .format(format)
            .offset(offset)
            .range(size);
        if let Some(view_usage) = view_usage.as_mut() {
            info = info.push_next(view_usage);
        }
        // SAFETY: `buffer` is a live buffer of its device, the range lies inside it, and the
        // caller validated the format and offset for the view's usage.
        let handle = unsafe { buffer.device().raw.create_buffer_view(&info, None)? };
        Ok(Arc::new(Self {
            buffer,
            handle,
            format,
            offset,
            size,
            retention: Default::default(),
        }))
    }
    pub fn buffer(&self) -> &Arc<NativeBuffer> {
        &self.buffer
    }
    pub fn format(&self) -> vk::Format {
        self.format
    }
    pub fn offset(&self) -> u64 {
        self.offset
    }
    pub fn size(&self) -> u64 {
        self.size
    }
}

fn texel_alignment(bytes: u32, alignment: crate::capabilities::TexelOffsetAlignment) -> u64 {
    // Core 1.3 enables texelBufferAlignment. Three-component formats use the
    // size of one component for their single-texel alignment bound.
    let texel = u64::from(if bytes.is_multiple_of(3) {
        bytes / 3
    } else {
        bytes
    });
    if alignment.single_texel {
        alignment.bytes.min(texel).max(1)
    } else {
        alignment.bytes.max(1)
    }
}

#[cfg(test)]
mod texel_tests {
    use super::*;
    use crate::graphics::{AllocationSettings, MemoryAllocationDomain, MemoryPoolClass};
    #[test]
    fn core_texel_alignment_uses_the_single_component_bound() {
        for (bytes, required, single, expected) in [
            (4, 16, true, 4),
            (12, 16, true, 4),
            (6, 16, true, 2),
            (3, 16, true, 1),
            (16, 8, true, 8),
            (4, 16, false, 16),
        ] {
            let alignment = crate::capabilities::TexelOffsetAlignment {
                bytes: required,
                single_texel: single,
            };
            assert_eq!(texel_alignment(bytes, alignment), expected);
        }
    }
    #[test]
    #[ignore = "requires native shader objects and Khronos validation"]
    fn core_texel_alignment_creates_a_view_at_the_relaxed_offset() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let mut alignment = vk::PhysicalDeviceTexelBufferAlignmentProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut alignment);
        unsafe {
            instance
                .raw
                .get_physical_device_properties2(device.physical, &mut properties);
        }
        if alignment.uniform_texel_buffer_offset_single_texel_alignment != 0
            && alignment.storage_texel_buffer_offset_single_texel_alignment != 0
        {
            let domain = MemoryAllocationDomain::new(
                device.clone(),
                MemoryPoolClass::Buffer,
                Default::default(),
            );
            let buffer = domain
                .allocate_gal_buffer(32, crate::gal::BufferAccess::HOST_MEMORY)
                .unwrap();
            buffer.set_host_data(0, &[0; 32]).unwrap();
            let view = NativeBufferView::new(buffer, vk::Format::R32_SFLOAT, 4, 4).unwrap();
            drop(view);
        }
        drop(queue);
        drop(device);
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
    #[test]
    #[ignore = "requires native shader objects and Khronos validation"]
    fn texel_views_validate_exact_ranges_and_retain_the_allocation() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let alignment = device.limits().min_texel_buffer_offset_alignment.max(4);
        let bytes = vec![0; (alignment + 16) as usize];
        let domain = crate::graphics::MemoryAllocationDomain::new(
            device.clone(),
            crate::graphics::MemoryPoolClass::Buffer,
            Default::default(),
        );
        let ordinary = domain.upload(&bytes).unwrap();
        assert!(NativeBufferView::new(ordinary, vk::Format::R32_SFLOAT, 0, 4).is_err());
        let buffer = domain
            .allocate_gal_buffer(bytes.len() as u64, crate::gal::BufferAccess::HOST_MEMORY)
            .unwrap();
        buffer.set_host_data(0, &bytes).unwrap();
        for (offset, size) in [(0, 0), (0, 3), (1, 4), (alignment, 20), (u64::MAX, 4)] {
            assert!(
                NativeBufferView::new(buffer.clone(), vk::Format::R32_SFLOAT, offset, size)
                    .is_err()
            );
        }
        assert!(NativeBufferView::new(buffer.clone(), vk::Format::D32_SFLOAT, 0, 4).is_err());
        assert!(
            NativeBufferView::new(buffer.clone(), vk::Format::BC1_RGBA_UNORM_BLOCK, 0, 8).is_err()
        );
        let weak = std::sync::Arc::downgrade(&buffer);
        let view =
            NativeBufferView::new(buffer.clone(), vk::Format::R32_SFLOAT, alignment, 16).unwrap();
        drop(buffer);
        assert!(weak.upgrade().is_some());
        assert_eq!(view.offset(), alignment);
        assert_eq!(view.size(), 16);
        assert_eq!(view.format(), vk::Format::R32_SFLOAT);
        drop(view);
        assert!(weak.upgrade().is_none());
        drop((domain, queue));
        drop(device);
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[ignore = "requires Vulkan texel buffers and Khronos validation"]
    fn texel_views_retain_their_pooled_owner() {
        use crate::DeviceMemoryStats;
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let domain = MemoryAllocationDomain::new(
            device.clone(),
            MemoryPoolClass::Buffer,
            AllocationSettings {
                min_block_bytes: 1 << 20,
                keep_empty_blocks: 1,
                preallocation: Some(false),
                ..Default::default()
            },
        );
        let buffer = domain
            .allocate_gal_buffer(16, crate::gal::BufferAccess::HOST_MEMORY)
            .unwrap();
        buffer.set_host_data(0, &[0x77; 16]).unwrap();
        assert_eq!(device.memory_stats().blocks, 1);
        let view = NativeBufferView::new(buffer.clone(), vk::Format::R32_UINT, 0, 16).unwrap();
        let weak = Arc::downgrade(&buffer);
        drop((buffer, domain));
        assert!(weak.upgrade().is_some());
        assert_eq!(device.memory_stats().blocks, 1);
        drop(view);
        assert!(weak.upgrade().is_none());
        assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
        drop((queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[cfg(feature = "fault-injection")]
    #[test]
    #[ignore = "requires Vulkan texel buffers and Khronos validation"]
    fn gal_buffer_memory_classes_fall_back_through_previous_classes() {
        use super::super::BufferMemoryClass::*;
        use crate::{
            DeviceMemoryStats,
            fault::{FaultPoint, fail_times},
            gal::BufferAccess,
        };
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let automatic = ((16u64 << 30) / u64::from(device.limits().max_memory_allocation_count))
            .min(i32::MAX as u64);
        assert!(
            automatic <= 1 << 20,
            "fixture requires automatic alignment at most 1 MiB"
        );
        // (requested, injected fault and count, resulting class)
        let cases = [
            (DeviceLocal, None, DeviceLocal),
            (
                DeviceLocal,
                Some((FaultPoint::MemoryAllocate, 1)),
                HostMapped,
            ),
            (DeviceLocal, Some((FaultPoint::HeapTooSmall, 1)), HostMapped),
            (
                DeviceLocalMapped,
                Some((FaultPoint::MemoryAllocate, 1)),
                DeviceLocal,
            ),
            (
                DeviceLocalMapped,
                Some((FaultPoint::HeapTooSmall, 1)),
                DeviceLocal,
            ),
            (
                DeviceLocalMapped,
                Some((FaultPoint::MemoryAllocate, 2)),
                HostMapped,
            ),
        ];
        for (requested, fault, expected) in cases {
            let domain = MemoryAllocationDomain::new(
                device.clone(),
                MemoryPoolClass::Buffer,
                AllocationSettings {
                    min_block_bytes: 1 << 20,
                    keep_empty_blocks: 1,
                    preallocation: Some(false),
                    ..Default::default()
                },
            );
            if let Some((point, times)) = fault {
                fail_times(point, times);
            }
            let access = match requested {
                DeviceLocal => BufferAccess::DEVICE_MEMORY,
                DeviceLocalMapped => BufferAccess::DEVICE_MEMORY_MAPPED,
                _ => unreachable!("the cases request only device memory classes"),
            };
            let buffer = domain.allocate_gal_buffer(4096, access).unwrap();
            let context = (requested, expected);
            assert_eq!(device.memory_stats().blocks, 1, "{context:?}");
            assert_eq!(buffer.memory_class(), Some(expected), "{context:?}");
            assert_eq!(
                buffer.is_host_mapped(),
                matches!(expected, HostMapped | DeviceLocalMapped),
                "{context:?}"
            );
            drop((buffer, domain));
            assert_eq!(device.memory_stats(), DeviceMemoryStats::default());
            if let Some((point, _)) = fault {
                fail_times(point, 0);
            }
        }
        drop((queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
impl Drop for NativeBufferView {
    fn drop(&mut self) {
        unsafe {
            self.buffer
                .device()
                .raw
                .destroy_buffer_view(self.handle, None);
        }
    }
}

fn format_is_integer(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8_UINT
            | vk::Format::R8_SINT
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8_SINT
            | vk::Format::R8G8B8_UINT
            | vk::Format::R8G8B8_SINT
            | vk::Format::B8G8R8_UINT
            | vk::Format::B8G8R8_SINT
            | vk::Format::R8G8B8A8_UINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::B8G8R8A8_UINT
            | vk::Format::B8G8R8A8_SINT
            | vk::Format::A8B8G8R8_UINT_PACK32
            | vk::Format::A8B8G8R8_SINT_PACK32
            | vk::Format::A2R10G10B10_UINT_PACK32
            | vk::Format::A2R10G10B10_SINT_PACK32
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::A2B10G10R10_SINT_PACK32
            | vk::Format::R16_UINT
            | vk::Format::R16_SINT
            | vk::Format::R16G16_UINT
            | vk::Format::R16G16_SINT
            | vk::Format::R16G16B16_UINT
            | vk::Format::R16G16B16_SINT
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R32_UINT
            | vk::Format::R32_SINT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32B32_UINT
            | vk::Format::R32G32B32_SINT
            | vk::Format::R32G32B32A32_UINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::R64_UINT
            | vk::Format::R64_SINT
            | vk::Format::R64G64_UINT
            | vk::Format::R64G64_SINT
            | vk::Format::R64G64B64_UINT
            | vk::Format::R64G64B64_SINT
            | vk::Format::R64G64B64A64_UINT
            | vk::Format::R64G64B64A64_SINT
    )
}

#[derive(Clone, Debug)]
pub enum SamplerBorderColor {
    Predefined(vk::BorderColor),
    /// Floating RGBA border without an image format.
    /// Packed formats requiring an explicit border format are rejected
    /// when this sampler is bound to their image view.
    CustomRgba([f32; 4]),
}

#[derive(Clone, Debug)]
pub struct SamplerInfo {
    pub mag: vk::Filter,
    pub min: vk::Filter,
    pub mipmap: vk::SamplerMipmapMode,
    pub address: [vk::SamplerAddressMode; 3],
    pub lod_bias: f32,
    pub lod: [f32; 2],
    pub anisotropy: Option<f32>,
    pub compare: Option<vk::CompareOp>,
    pub border: SamplerBorderColor,
    pub unnormalized: bool,
    /// How filtering combines texels; anything but the weighted average
    /// needs `samplerFilterMinmax`.
    pub reduction: vk::SamplerReductionMode,
}
impl Default for SamplerInfo {
    fn default() -> Self {
        Self {
            mag: vk::Filter::NEAREST,
            min: vk::Filter::NEAREST,
            mipmap: vk::SamplerMipmapMode::NEAREST,
            address: [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3],
            lod_bias: 0.0,
            lod: [0.0, vk::LOD_CLAMP_NONE],
            anisotropy: None,
            compare: None,
            border: SamplerBorderColor::Predefined(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
            unnormalized: false,
            reduction: vk::SamplerReductionMode::WEIGHTED_AVERAGE,
        }
    }
}
/// How a sampled declaration uses its guest sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SamplerUse {
    Comparison,
    Plain,
    TexelTaps,
}

/// One Vulkan sampler. A guest sampler owns its lazily created variants, which are samplers of
/// their own retained by the commands that use them.
pub struct NativeSampler {
    pub(crate) device: Arc<Device>,
    pub(crate) handle: vk::Sampler,
    custom_border: bool,
    pub(super) comparison: bool,
    pub(super) unnormalized: bool,
    pub(super) linear_filter: bool,
    pub(super) integer_border: Option<bool>,
    /// The guest sampler's creation state (a variant keeps its guest's), for the variants a
    /// shader's sampling instructions require.
    info: SamplerInfo,
    comparison_variant: OnceLock<Arc<NativeSampler>>,
    texel_tap_variant: OnceLock<Arc<NativeSampler>>,
    pub(super) retention: super::submission::RetentionMark,
}
impl NativeSampler {
    pub fn new(device: Arc<Device>, info: &SamplerInfo) -> Result<Arc<Self>> {
        Self::create(device, info, info.clone())
    }

    /// This sampler, or its variant that matches the shader's sampling instructions.
    pub(super) fn matching_use(self: &Arc<Self>, usage: SamplerUse) -> Result<&Arc<Self>> {
        if self.serves(usage) {
            Ok(self)
        } else {
            self.variant(usage)
        }
    }

    /// Whether this sampler's own state serves `usage`.
    fn serves(&self, usage: SamplerUse) -> bool {
        match usage {
            SamplerUse::Comparison => self.comparison,
            SamplerUse::Plain => !self.comparison,
            SamplerUse::TexelTaps => false,
        }
    }

    /// The variant for `usage`, created on first use.
    fn variant(&self, usage: SamplerUse) -> Result<&Arc<Self>> {
        let slot = match usage {
            SamplerUse::TexelTaps => &self.texel_tap_variant,
            SamplerUse::Comparison | SamplerUse::Plain => &self.comparison_variant,
        };
        match slot.get() {
            Some(variant) => Ok(variant),
            None => self.create_variant(slot, usage),
        }
    }

    /// Creates the variant for `usage` into `slot`, the variant slot `usage` selects.
    #[cold]
    #[inline(never)]
    fn create_variant<'a>(
        &'a self,
        slot: &'a OnceLock<Arc<Self>>,
        usage: SamplerUse,
    ) -> Result<&'a Arc<Self>> {
        let info = match usage {
            SamplerUse::TexelTaps => SamplerInfo {
                mag: vk::Filter::NEAREST,
                min: vk::Filter::NEAREST,
                mipmap: vk::SamplerMipmapMode::NEAREST,
                lod_bias: 0.0,
                lod: [0.0, vk::LOD_CLAMP_NONE],
                anisotropy: None,
                compare: None,
                ..self.info.clone()
            },
            SamplerUse::Comparison | SamplerUse::Plain => SamplerInfo {
                // A native comparison sample through a sampler with comparison disabled
                // compares as Never and reads zero. The console returns the filtered depth there,
                // which a native comparison cannot return.
                compare: if usage == SamplerUse::Comparison {
                    self.info.compare.or(Some(vk::CompareOp::NEVER))
                } else {
                    None
                },
                ..self.info.clone()
            },
        };
        let created = Self::create(self.device.clone(), &info, self.info.clone())?;
        // A variant another thread set meanwhile is kept; this one is dropped.
        Ok(slot.get_or_init(|| created))
    }
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }
    /// The Vulkan sampler with the depth comparison `comparison` requires, or this sampler's
    /// own without one.
    pub(crate) fn comparison_handle(&self, comparison: Option<bool>) -> Result<vk::Sampler> {
        let usage = match comparison {
            Some(true) => SamplerUse::Comparison,
            Some(false) => SamplerUse::Plain,
            None => return Ok(self.handle),
        };
        if self.serves(usage) {
            Ok(self.handle)
        } else {
            Ok(self.variant(usage)?.handle)
        }
    }
    /// `guest` is the guest sampler's state, kept by its variants.
    fn create(device: Arc<Device>, info: &SamplerInfo, guest: SamplerInfo) -> Result<Arc<Self>> {
        let (border_color, rgba) = match info.border {
            SamplerBorderColor::Predefined(color) => {
                if !matches!(
                    color,
                    vk::BorderColor::FLOAT_TRANSPARENT_BLACK
                        | vk::BorderColor::INT_TRANSPARENT_BLACK
                        | vk::BorderColor::FLOAT_OPAQUE_BLACK
                        | vk::BorderColor::INT_OPAQUE_BLACK
                        | vk::BorderColor::FLOAT_OPAQUE_WHITE
                        | vk::BorderColor::INT_OPAQUE_WHITE
                ) {
                    return Err(Error::Message(
                        "invalid predefined sampler border color".into(),
                    ));
                }
                (color, None)
            }
            SamplerBorderColor::CustomRgba(rgba) => {
                if !device.supports_custom_border_color() {
                    return Err(Error::Unsupported("customBorderColors without format"));
                }
                (vk::BorderColor::FLOAT_CUSTOM_EXT, Some(rgba))
            }
        };
        if info
            .address
            .contains(&vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE)
            && !device.supports_mirror_clamp_to_edge()
        {
            return Err(Error::Unsupported("samplerMirrorClampToEdge"));
        }
        let reduced = info.reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE;
        if reduced && !device.supports_sampler_filter_minmax() {
            return Err(Error::Unsupported("samplerFilterMinmax"));
        }
        if !info.lod_bias.is_finite()
            || info.lod_bias.abs() > device.limits().max_sampler_lod_bias
            || info.lod.iter().any(|v| !v.is_finite())
            || info.lod[0] > info.lod[1]
            || info.anisotropy.is_some_and(|v| {
                !v.is_finite() || v < 1.0 || v > device.limits().max_sampler_anisotropy
            })
            || (info.anisotropy.is_some() && device.features().sampler_anisotropy == 0)
        {
            return Err(Error::Message("invalid native sampler limits".into()));
        }
        if info.unnormalized
            && (info.min != info.mag
                || info.mipmap != vk::SamplerMipmapMode::NEAREST
                || info.lod != [0.0; 2]
                || info.anisotropy.is_some()
                || info.compare.is_some()
                || info.address[..2].iter().any(|v| {
                    !matches!(
                        *v,
                        vk::SamplerAddressMode::CLAMP_TO_EDGE
                            | vk::SamplerAddressMode::CLAMP_TO_BORDER
                    )
                }))
        {
            return Err(Error::Message("invalid unnormalized sampler".into()));
        }
        let mut create = vk::SamplerCreateInfo::default()
            .mag_filter(info.mag)
            .min_filter(info.min)
            .mipmap_mode(info.mipmap)
            .address_mode_u(info.address[0])
            .address_mode_v(info.address[1])
            .address_mode_w(info.address[2])
            .mip_lod_bias(info.lod_bias)
            .min_lod(info.lod[0])
            .max_lod(info.lod[1])
            .anisotropy_enable(info.anisotropy.is_some())
            .max_anisotropy(info.anisotropy.unwrap_or(1.0))
            .compare_enable(info.compare.is_some())
            .compare_op(info.compare.unwrap_or(vk::CompareOp::ALWAYS))
            .border_color(border_color)
            .unnormalized_coordinates(info.unnormalized);
        let mut custom = vk::SamplerCustomBorderColorCreateInfoEXT::default()
            .custom_border_color(vk::ClearColorValue {
                float32: rgba.unwrap_or([0.0; 4]),
            })
            .format(vk::Format::UNDEFINED);
        if rgba.is_some() {
            device.reserve_custom_sampler()?;
            create = create.push_next(&mut custom);
        }
        let mut reduction =
            vk::SamplerReductionModeCreateInfo::default().reduction_mode(info.reduction);
        if reduced {
            create = create.push_next(&mut reduction);
        }
        #[cfg(feature = "fault-injection")]
        let checkpoint = crate::fault::check(crate::fault::FaultPoint::SamplerCreate);
        #[cfg(not(feature = "fault-injection"))]
        let checkpoint: Result<()> = Ok(());
        let result = checkpoint.and_then(|()| {
            // SAFETY: The validated create info and its extension structs live through the call.
            unsafe { device.raw.create_sampler(&create, None) }.map_err(Error::from)
        });
        let handle = match result {
            Ok(handle) => handle,
            Err(error) => {
                if rgba.is_some() {
                    device.release_custom_sampler();
                }
                return Err(error);
            }
        };
        Ok(Arc::new(Self {
            device,
            handle,
            custom_border: rgba.is_some(),
            comparison: info.compare.is_some(),
            unnormalized: info.unnormalized,
            linear_filter: info.mag == vk::Filter::LINEAR
                || info.min == vk::Filter::LINEAR
                || info.mipmap == vk::SamplerMipmapMode::LINEAR,
            integer_border: info
                .address
                .contains(&vk::SamplerAddressMode::CLAMP_TO_BORDER)
                .then_some(matches!(
                    border_color,
                    vk::BorderColor::INT_TRANSPARENT_BLACK
                        | vk::BorderColor::INT_OPAQUE_BLACK
                        | vk::BorderColor::INT_OPAQUE_WHITE
                )),
            info: guest,
            comparison_variant: OnceLock::new(),
            texel_tap_variant: OnceLock::new(),
            retention: Default::default(),
        }))
    }
    pub(super) fn supports_format(&self, format: vk::Format) -> bool {
        !self.custom_border
            || !matches!(
                format,
                vk::Format::B4G4R4A4_UNORM_PACK16
                    | vk::Format::B5G6R5_UNORM_PACK16
                    | vk::Format::A1B5G5R5_UNORM_PACK16_KHR
                    | vk::Format::B5G5R5A1_UNORM_PACK16
            )
    }
}
impl Drop for NativeSampler {
    fn drop(&mut self) {
        // SAFETY: This handle owns the sampler, and pending commands retain it through completion.
        unsafe {
            self.device.raw.destroy_sampler(self.handle, None);
        }
        if self.custom_border {
            self.device.release_custom_sampler();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageInfo {
    pub kind: vk::ImageType,
    pub cube: bool,
    pub format: vk::Format,
    pub extent: [u32; 3],
    pub mip_levels: u32,
    pub layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
    pub residency: ImageResidency,
}
/// How device memory backs an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageResidency {
    /// One allocation, bound at creation, backs the whole image.
    Full,
    /// A 2D single-sample color image whose tiles take memory only while
    /// their regions are resident, on a device with
    /// [`sparse_resident_images`](crate::Capabilities::sparse_resident_images).
    /// Unbound tiles read zero and drop writes. The mip tail, the levels
    /// smaller than one tile, is bound whole at creation. Such an image has
    /// no format aliases.
    Sparse,
}
impl ImageInfo {
    /// Whether a view `info` of an image of this description addresses only the image's
    /// levels, layers and aspects, with a view type the image's kind admits.
    pub fn admits_view(&self, info: &ViewInfo) -> bool {
        let depth_slices = self.depth_slices(info);
        let layer_limit = if depth_slices {
            self.extent[2]
                .checked_shr(info.mips.start)
                .unwrap_or(0)
                .max(1)
        } else {
            self.layers
        };
        !(info.mips.start >= info.mips.end
            || info.mips.end > self.mip_levels
            || info.layers.start >= info.layers.end
            || info.layers.end > layer_limit
            || (depth_slices && info.mips.end - info.mips.start != 1)
            || !self.aspect().contains(info.aspect)
            || info.aspect.is_empty()
            || match info.kind {
                vk::ImageViewType::TYPE_1D => {
                    self.kind != vk::ImageType::TYPE_1D || info.layers.end - info.layers.start != 1
                }
                vk::ImageViewType::TYPE_1D_ARRAY => self.kind != vk::ImageType::TYPE_1D,
                vk::ImageViewType::TYPE_2D => {
                    (self.kind != vk::ImageType::TYPE_2D && !depth_slices)
                        || info.layers.end - info.layers.start != 1
                }
                vk::ImageViewType::TYPE_2D_ARRAY => {
                    self.kind != vk::ImageType::TYPE_2D && !depth_slices
                }
                vk::ImageViewType::TYPE_3D => self.kind != vk::ImageType::TYPE_3D,
                vk::ImageViewType::CUBE => !self.cube || info.layers.end - info.layers.start != 6,
                vk::ImageViewType::CUBE_ARRAY => {
                    !self.cube || !(info.layers.end - info.layers.start).is_multiple_of(6)
                }
                _ => true,
            })
    }
    /// Whether 2D view `info` of this 3D image shows its depth slices as layers.
    fn depth_slices(&self, info: &ViewInfo) -> bool {
        self.kind == vk::ImageType::TYPE_3D
            && matches!(
                info.kind,
                vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY
            )
    }
    /// Transfer block width, height and bytes for one storage aspect. Device
    /// format support is checked separately when the image is created.
    pub fn transfer_block(&self, aspect: vk::ImageAspectFlags) -> Result<[u32; 3]> {
        if aspect.as_raw().count_ones() != 1 || !self.aspect().contains(aspect) {
            return Err(Error::Message(
                "image transfer requires one valid aspect".into(),
            ));
        }
        if aspect == vk::ImageAspectFlags::STENCIL {
            return Ok([1, 1, 1]);
        }
        if aspect == vk::ImageAspectFlags::DEPTH {
            return Ok([
                1,
                1,
                if matches!(
                    self.format,
                    vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT
                ) {
                    2
                } else {
                    4
                },
            ]);
        }
        super::image_format::block(self.format)
    }
    pub(crate) fn integer_color(&self) -> bool {
        format_is_integer(self.format)
    }

    pub fn color(extent: [u32; 2]) -> Self {
        Self {
            kind: vk::ImageType::TYPE_2D,
            cube: false,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: [extent[0], extent[1], 1],
            mip_levels: 1,
            layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            residency: ImageResidency::Full,
        }
    }
    pub fn aspect(&self) -> vk::ImageAspectFlags {
        match self.format {
            vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => {
                vk::ImageAspectFlags::DEPTH
            }
            vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
            vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT => {
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
            }
            _ => vk::ImageAspectFlags::COLOR,
        }
    }
    /// The texel extent of the first level of `view`: one slice of a 3D image's level unless
    /// the view is 3D.
    pub fn view_extent(&self, view: &ViewInfo) -> [u32; 3] {
        let mut extent = self.extent.map(|n| (n >> view.mips.start).max(1));
        if self.kind == vk::ImageType::TYPE_3D && view.kind != vk::ImageViewType::TYPE_3D {
            extent[2] = 1;
        }
        extent
    }
}
/// A created image before its initialization. A sparse-resident one binds
/// its mip tail first: initialization refuses it until then.
pub(crate) struct ImageAllocation {
    image: Arc<NativeImage>,
    unbound_tail: bool,
}
impl ImageAllocation {
    pub(super) fn new(image: Arc<NativeImage>) -> Self {
        let unbound_tail = image.sparse().is_some_and(|sparse| sparse.has_mip_tail());
        Self {
            image,
            unbound_tail,
        }
    }
    pub(crate) fn image(&self) -> &Arc<NativeImage> {
        &self.image
    }
    pub(crate) fn has_unbound_tail(&self) -> bool {
        self.unbound_tail
    }

    /// Binds and retains this image's actual mip tail before its initialization.
    pub(crate) fn bind_mip_tail(
        &mut self,
        queue: &crate::Queue,
        pending: &mut super::ImageBinds,
    ) -> Result<()> {
        if self.unbound_tail {
            let sparse = self.image.sparse().expect("an allocated mip tail");
            let tail = [vk::SparseImageOpaqueMemoryBindInfo::default()
                .image(self.image.handle)
                .binds(sparse.mip_tail_binds())];
            pending.submit(queue, &self.image, |fence| {
                queue.bind_sparse(&[], &tail, &[], fence)
            })?;
            self.unbound_tail = false;
        }
        Ok(())
    }
    /// The image, for its initialization; an error while a sparse-resident
    /// image's mip tail is unbound, as its levels would read zero.
    pub(crate) fn into_image(self) -> Result<Arc<NativeImage>> {
        if self.unbound_tail {
            return Err(Error::Unsupported("sparse image without its mip tail"));
        }
        Ok(self.image)
    }
}

pub struct NativeImage {
    pub(super) history: super::render_access::RenderCell<super::hazards::ImageState>,
    pub(crate) device: Arc<Device>,
    pub(crate) handle: vk::Image,
    backing: ImageBacking,
    aliases: AliasCache,
    pub(crate) info: ImageInfo,
    pub(super) format_features: vk::FormatFeatureFlags,
    view_formats: Vec<vk::Format>,
    compatible_views: bool,
    pub(super) retention: super::submission::RetentionMark,
    /// Shared with the image's aliases, which bind the same memory.
    pub(super) queue_uses: Arc<super::image_queue_uses::ImageQueueUses>,
}

/// The flags, adjusted usage and view formats admitted for one image creation.
pub(crate) struct ImageDescriptor {
    info: ImageInfo,
    view_formats: Vec<vk::Format>,
    compatible_views: bool,
    flags: vk::ImageCreateFlags,
    features: vk::FormatFeatureFlags,
}

impl ImageDescriptor {
    pub(crate) fn new(
        device: &Device,
        info: ImageInfo,
        formats: &[vk::Format],
        compatible_views: bool,
    ) -> Result<Self> {
        let view_formats = if formats.is_empty() {
            Vec::new()
        } else {
            NativeImage::canonical_view_formats(info.format, formats)?
        };
        let (flags, info, features) =
            NativeImage::validate_create(device, info, &view_formats, compatible_views)?;
        Ok(Self {
            info,
            view_formats,
            compatible_views,
            flags,
            features,
        })
    }

    pub(crate) fn allow_sparse_aliases(&mut self, device: &Device) -> Result<()> {
        if device.enabled_features().sparse_residency_aliased {
            match NativeImage::admit(
                device,
                self.info,
                &self.view_formats,
                self.compatible_views,
                vk::ImageCreateFlags::SPARSE_ALIASED,
            ) {
                Ok((flags, _)) => self.flags = flags,
                Err(
                    Error::Unsupported(_) | Error::Vulkan(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
                ) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    pub(crate) fn pooled(self, pool: Arc<super::NativeMemoryPool>) -> Result<ImageAllocation> {
        let policy = pool.memory_policy();
        NativeImage::create_with_allocator(
            pool.device.clone(),
            self,
            MemorySource::Pool(pool),
            policy,
        )
    }

    pub(crate) fn sparse(
        self,
        tiles: Arc<super::sparse_image::TilePool>,
        mip_pool: Option<Arc<super::NativeMemoryPool>>,
        settings: &super::AllocationSettings,
    ) -> Result<ImageAllocation> {
        let device = tiles.device().clone();
        let policy = crate::allocation_policy::MemoryPolicy::new(&device, settings)?;
        NativeImage::create_with_allocator(
            device,
            self,
            MemorySource::Tiles { tiles, mip_pool },
            policy,
        )
    }
}

/// Where a new image's memory comes from.
enum MemorySource {
    /// A range of a shared image pool unless the image requires dedicated memory.
    Pool(Arc<super::NativeMemoryPool>),
    /// An allocation of its own, of the memory type its policy selects.
    Dedicated,
    /// Tiles of a sparse-resident image, with an optional shared image pool for mip tails.
    Tiles {
        tiles: Arc<super::sparse_image::TilePool>,
        mip_pool: Option<Arc<super::NativeMemoryPool>>,
    },
}
/// The device memory behind an image. Dropped after the image is destroyed.
enum ImageBacking {
    /// An allocation range bound at creation, for [`ImageResidency::Full`].
    Bound(BoundMemory),
    Sparse(Box<super::sparse_image::SparseImage>),
}
#[derive(Default)]
struct BoundMemory {
    memory: vk::DeviceMemory,
    owner: Arc<ImageMemory>,
    offset: u64,
    memory_type: u32,
}

fn supported_image_usage(
    device: &Device,
    format: vk::Format,
) -> (vk::ImageUsageFlags, vk::FormatFeatureFlags) {
    let properties = unsafe {
        device
            .instance
            .raw
            .get_physical_device_format_properties(device.physical, format)
    };
    let features = properties.optimal_tiling_features;
    let mut usage = vk::ImageUsageFlags::empty();
    for (required, admitted) in [
        (
            vk::FormatFeatureFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR,
            vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR,
        ),
        (
            vk::FormatFeatureFlags::TRANSFER_SRC,
            vk::ImageUsageFlags::TRANSFER_SRC,
        ),
        (
            vk::FormatFeatureFlags::TRANSFER_DST,
            vk::ImageUsageFlags::TRANSFER_DST,
        ),
        (
            vk::FormatFeatureFlags::SAMPLED_IMAGE,
            vk::ImageUsageFlags::SAMPLED,
        ),
        (
            vk::FormatFeatureFlags::STORAGE_IMAGE,
            vk::ImageUsageFlags::STORAGE,
        ),
        (
            vk::FormatFeatureFlags::COLOR_ATTACHMENT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ),
        (
            vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        ),
    ] {
        if features.contains(required) {
            usage |= admitted;
        }
    }
    if features.intersects(
        vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
    ) {
        usage |= vk::ImageUsageFlags::INPUT_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
        if device.enabled_features().attachment_feedback_loop_layout {
            usage |= vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
        }
    }
    (usage, features)
}

/// Adds feedback loop usage to sampled attachments when the device enables it.
/// Texture storage, aliases and helpers all pass through image admission, which
/// checks format support for the final usage. Images without sampled usage
/// keep their declared usage because they cannot be read in a feedback loop.
fn with_attachment_feedback_usage(device: &Device, mut info: ImageInfo) -> ImageInfo {
    if device.enabled_features().attachment_feedback_loop_layout
        && info.usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )
        && info.usage.contains(vk::ImageUsageFlags::SAMPLED)
    {
        info.usage |= vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
    }
    info
}

/// Feedback usage is only valid beside sampled or input-attachment usage. A
/// view format that can be an attachment but cannot be read drops it.
fn readable_feedback_usage(usage: vk::ImageUsageFlags) -> vk::ImageUsageFlags {
    if usage.intersects(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::INPUT_ATTACHMENT) {
        usage
    } else {
        usage & !vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT
    }
}

fn check_view_format_enabled(device: &Device, format: vk::Format) -> Result<()> {
    if (format == vk::Format::A4B4G4R4_UNORM_PACK16 && !device.enabled_features().format_a4b4g4r4)
        || (format == vk::Format::A4R4G4B4_UNORM_PACK16
            && !device.enabled_features().format_a4r4g4b4)
    {
        return Err(Error::Unsupported("native 4444 image format feature"));
    }
    Ok(())
}
fn image_create_flags(info: ImageInfo, mutable: bool) -> vk::ImageCreateFlags {
    let mut flags = if info.cube {
        vk::ImageCreateFlags::CUBE_COMPATIBLE
    } else {
        vk::ImageCreateFlags::empty()
    };
    if info.kind == vk::ImageType::TYPE_3D {
        flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
    }
    if mutable {
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
    }
    if info.residency == ImageResidency::Sparse {
        flags |= vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY;
    }
    flags
}
/// Whether the device binds `info`'s sparse-resident image tile by tile in
/// the standard block shape: a 2D single-sample color image of a format with
/// sparse support for its usage.
fn check_sparse_residency(device: &Device, info: ImageInfo) -> Result<()> {
    if !device.capabilities().sparse_resident_images
        || info.kind != vk::ImageType::TYPE_2D
        || info.samples != vk::SampleCountFlags::TYPE_1
    {
        return Err(Error::Unsupported(
            "sparse-resident 2D image capabilities or samples",
        ));
    }
    if info.aspect().as_raw().count_ones() != 1 {
        return Err(Error::Unsupported(
            "sparse-resident image with separate depth and stencil bindings",
        ));
    }
    // SAFETY: A query of the device's physical device with valid enums.
    let properties = unsafe {
        device
            .instance
            .raw
            .get_physical_device_sparse_image_format_properties(
                device.physical,
                info.format,
                info.kind,
                info.samples,
                info.usage,
                vk::ImageTiling::OPTIMAL,
            )
    };
    if !properties.iter().any(|properties| {
        properties.aspect_mask == info.aspect()
            && !properties
                .flags
                .contains(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE)
    }) {
        return Err(Error::Unsupported("sparse-resident image format"));
    }
    Ok(())
}
fn check_view_format_support(
    device: &Device,
    info: ImageInfo,
    format: vk::Format,
    flags: vk::ImageCreateFlags,
) -> Result<vk::ImageUsageFlags> {
    check_view_format_enabled(device, format)?;
    let usage = readable_feedback_usage(info.usage & supported_image_usage(device, format).0);
    if usage.is_empty() {
        return Err(Error::Unsupported("native image view format usage"));
    }
    let properties = unsafe {
        device
            .instance
            .raw
            .get_physical_device_image_format_properties(
                device.physical,
                format,
                info.kind,
                vk::ImageTiling::OPTIMAL,
                usage,
                flags & !vk::ImageCreateFlags::EXTENDED_USAGE,
            )
    }?;
    check_image_geometry(info, properties)?;
    Ok(usage)
}

fn check_image_geometry(info: ImageInfo, properties: vk::ImageFormatProperties) -> Result<()> {
    if info
        .extent
        .into_iter()
        .zip([
            properties.max_extent.width,
            properties.max_extent.height,
            properties.max_extent.depth,
        ])
        .any(|(a, b)| a > b)
        || info.layers > properties.max_array_layers
        || info.mip_levels > properties.max_mip_levels
        || !properties.sample_counts.contains(info.samples)
    {
        return Err(Error::Unsupported(
            "native image format/geometry/sample count",
        ));
    }
    Ok(())
}

/// Which formats the views of a self-managed image may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewFormats {
    /// The image's format and the listed ones.
    Listed,
    /// Any format compatible with the image's.
    Mutable,
}

impl NativeImage {
    /// Whether the images share whole-image hazard tracking. The host driver orders
    /// individual sparse tile aliases at their guest access boundaries.
    pub(crate) fn shares_memory(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.queue_uses, &other.queue_uses)
    }
    pub(crate) fn rgba_upload_info(size: [u32; 2], rgba: &[u8]) -> Result<ImageInfo> {
        let count = u64::from(size[0])
            .checked_mul(u64::from(size[1]))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::Message("RGBA image byte size overflows".into()))?;
        if size.contains(&0) || count != rgba.len() as u64 {
            return Err(Error::Message(
                "RGBA image dimensions do not match pixel bytes".into(),
            ));
        }
        Ok(ImageInfo::color(size))
    }

    pub(super) fn storage_barrier_range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(self.info.aspect())
            .level_count(self.info.mip_levels)
            // Both representations cover all depth slices without maintenance9;
            // REMAINING keeps that whole-storage meaning if it is later enabled.
            .layer_count(if self.info.kind == vk::ImageType::TYPE_3D {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                self.info.layers
            })
    }

    /// Records the transition to GENERAL on a command buffer of `queue`.
    pub(super) unsafe fn record_initial_transition(
        &self,
        command: vk::CommandBuffer,
        queue: crate::GpuQueue,
    ) {
        let destination = queue.barrier_scope(
            crate::channel_queues::BarrierScope {
                stages: vk::PipelineStageFlags::ALL_COMMANDS,
                access: vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            },
            crate::channel_queues::BarrierSide::Destination,
        );
        // SAFETY: The caller consumes the unpublished allocation and retains
        // this image on its creation lease before recording the transition.
        unsafe {
            self.device.raw.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                destination.stages,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .image(self.handle)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(destination.access)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .subresource_range(self.storage_barrier_range())],
            );
        }
    }

    /// An image whose owner records every layout transition itself, outside
    /// the renderer's initialization and hazard tracking.
    pub(crate) fn self_managed(device: Arc<Device>, info: ImageInfo) -> Result<Arc<Self>> {
        let descriptor = ImageDescriptor::new(&device, info, &[], false)?;
        let policy = crate::allocation_policy::MemoryPolicy::new(
            &device,
            &super::AllocationSettings::default(),
        )?;
        Self::create_with_allocator(device, descriptor, MemorySource::Dedicated, policy)
            .and_then(ImageAllocation::into_image)
    }
    /// Checks exact native format, flags, geometry, sample count and complete usage
    /// support without creating a VkImage or allocating device memory. Successful
    /// admission does not guarantee that a later device allocation will succeed.
    pub fn validate_info(device: &Device, info: ImageInfo) -> Result<()> {
        Self::validate_create(device, info, &[], false).map(|_| ())
    }
    /// Checks the creation contract of an image whose views take its own format and
    /// `view_formats`, as `ViewFormats::Listed` creates it, without creating native storage.
    pub fn validate_listed_info(
        device: &Device,
        info: ImageInfo,
        view_formats: &[vk::Format],
    ) -> Result<()> {
        if view_formats.is_empty() {
            return Self::validate_info(device, info);
        }
        let formats = Self::canonical_view_formats(info.format, view_formats)?;
        Self::validate_create(device, info, &formats, false).map(|_| ())
    }
    /// Checks the mutable creation contract without creating native storage.
    /// Canonicalizing usage witnesses may allocate host memory.
    pub fn validate_mutable_info(
        device: &Device,
        info: ImageInfo,
        usage_formats: &[vk::Format],
    ) -> Result<()> {
        let formats = Self::canonical_view_formats(info.format, usage_formats)?;
        Self::validate_create(device, info, &formats, true).map(|_| ())
    }
    fn canonical_view_formats(
        parent: vk::Format,
        formats: &[vk::Format],
    ) -> Result<Vec<vk::Format>> {
        let mut view_formats = Vec::new();
        for format in std::iter::once(parent).chain(formats.iter().copied()) {
            if !super::image_format::compatible(parent, format)? {
                return Err(Error::Unsupported("incompatible native image view format"));
            }
            if !view_formats.contains(&format) {
                view_formats
                    .try_reserve(1)
                    .map_err(|_| Error::Message("image view format allocation failed".into()))?;
                view_formats.push(format);
            }
        }
        view_formats.sort_unstable_by_key(|format| format.as_raw());
        Ok(view_formats)
    }
    fn validate_create(
        device: &Device,
        info: ImageInfo,
        view_formats: &[vk::Format],
        compatible_views: bool,
    ) -> Result<(vk::ImageCreateFlags, ImageInfo, vk::FormatFeatureFlags)> {
        let (flags, features) = Self::admit(
            device,
            info,
            view_formats,
            compatible_views,
            vk::ImageCreateFlags::empty(),
        )?;
        let adjusted = with_attachment_feedback_usage(device, info);
        if adjusted.usage == info.usage {
            return Ok((flags, info, features));
        }
        // A driver that rejects the added bit keeps the declared usage; the
        // feedback draw then stays in GENERAL (attachment_feedback.rs).
        match Self::admit(
            device,
            adjusted,
            view_formats,
            compatible_views,
            vk::ImageCreateFlags::empty(),
        ) {
            Ok((flags, features)) => Ok((flags, adjusted, features)),
            Err(Error::Unsupported(_) | Error::Vulkan(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)) => {
                Ok((flags, info, features))
            }
            Err(error) => Err(error),
        }
    }
    fn admit(
        device: &Device,
        info: ImageInfo,
        view_formats: &[vk::Format],
        compatible_views: bool,
        extra: vk::ImageCreateFlags,
    ) -> Result<(vk::ImageCreateFlags, vk::FormatFeatureFlags)> {
        if info.extent.contains(&0)
            || info.layers == 0
            || info.mip_levels == 0
            || info.mip_levels > 32 - info.extent.iter().max().unwrap().leading_zeros()
            || info.samples.as_raw().count_ones() != 1
            || info.usage.is_empty()
            || (info.samples != vk::SampleCountFlags::TYPE_1
                && (info.mip_levels != 1 || info.extent[2] != 1))
            || !matches!(
                info.kind,
                vk::ImageType::TYPE_1D | vk::ImageType::TYPE_2D | vk::ImageType::TYPE_3D
            )
            || (info.kind == vk::ImageType::TYPE_1D && (info.extent[1] != 1 || info.extent[2] != 1))
            || (info.kind == vk::ImageType::TYPE_2D && info.extent[2] != 1)
            || (info.kind == vk::ImageType::TYPE_3D && info.layers != 1)
            || (info.cube
                && (info.kind != vk::ImageType::TYPE_2D
                    || info.extent[0] != info.extent[1]
                    || info.layers < 6))
        {
            return Err(Error::Message("invalid native image geometry".into()));
        }
        let attachments = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::INPUT_ATTACHMENT;
        let feedback = vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
        if info.usage.contains(feedback) {
            if !device.enabled_features().attachment_feedback_loop_layout {
                return Err(Error::Unsupported("attachment feedback loop image feature"));
            }
            if !info.usage.intersects(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            ) || !info
                .usage
                .intersects(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::INPUT_ATTACHMENT)
            {
                return Err(Error::Unsupported("attachment feedback loop image usage"));
            }
        }
        let rate_attachment = if device.enabled_features().attachment_fragment_shading_rate {
            vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR
        } else {
            vk::ImageUsageFlags::empty()
        };
        let supported_usage = attachments
            | rate_attachment
            | feedback
            | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        if !(info.usage & !supported_usage).is_empty() {
            return Err(Error::Unsupported("native image extension usage"));
        }
        if info
            .usage
            .contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT)
            && (!info.usage.intersects(attachments)
                || !(info.usage & !(attachments | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT))
                    .is_empty())
        {
            return Err(Error::Message("invalid transient image usage".into()));
        }
        // Image-format support does not imply that the logical device enabled
        // multisampled storage images (VUID-VkImageCreateInfo-usage-00968).
        if info.samples != vk::SampleCountFlags::TYPE_1
            && info.usage.contains(vk::ImageUsageFlags::STORAGE)
            && device.features().shader_storage_image_multisample == 0
        {
            return Err(Error::Unsupported("multisampled storage images"));
        }
        if info.residency == ImageResidency::Sparse {
            check_sparse_residency(device, info)?;
        }
        let kind = info.kind;
        let flags = extra | image_create_flags(info, compatible_views || !view_formats.is_empty());
        let formats = if view_formats.is_empty() {
            std::slice::from_ref(&info.format)
        } else {
            view_formats
        };
        for &format in formats {
            check_view_format_enabled(device, format)?;
        }
        // Query the parent before deriving view usage so unavailable storage
        // formats retain the native unsupported-format admission result.
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(view_formats);
        let mut query = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(info.format)
            .ty(kind)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(info.usage)
            .flags(flags);
        if !compatible_views && !view_formats.is_empty() {
            query = query.push_next(&mut format_list);
        }
        let mut properties = vk::ImageFormatProperties2::default();
        unsafe {
            device
                .instance
                .raw
                .get_physical_device_image_format_properties2(
                    device.physical,
                    &query,
                    &mut properties,
                )?;
        }
        check_image_geometry(info, properties.image_format_properties)?;
        let mut admitted_usage = vk::ImageUsageFlags::empty();
        for &format in formats {
            admitted_usage |= check_view_format_support(device, info, format, flags)?;
        }
        if !admitted_usage.contains(info.usage) {
            return Err(Error::Unsupported("native image declared format usage"));
        }
        // Raw transfers address the parent VkImage, so another view format
        // cannot supply their missing storage-format features.
        let transfer_usage =
            info.usage & (vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
        let (supported, features) = supported_image_usage(device, info.format);
        if !supported.contains(transfer_usage) {
            return Err(Error::Unsupported("native image storage transfer usage"));
        }
        Ok((flags, features))
    }
    fn create_handle(&mut self, flags: vk::ImageCreateFlags) -> Result<()> {
        // SAFETY: validate_create admits this descriptor. This owner destroys
        // the created handle on every subsequent allocation or binding error.
        unsafe {
            let mut create_info = vk::ImageCreateInfo::default()
                .image_type(self.info.kind)
                .flags(flags)
                .format(self.info.format)
                .extent(vk::Extent3D {
                    width: self.info.extent[0],
                    height: self.info.extent[1],
                    depth: self.info.extent[2],
                })
                .mip_levels(self.info.mip_levels)
                .array_layers(self.info.layers)
                .samples(self.info.samples)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(self.info.usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            // Side channels on the compute queue use images in turn with the
            // graphics queue; concurrent sharing needs no ownership transfer.
            // On RADV it keeps DCC and HTILE in GENERAL, the only layout
            // images take.
            if let Some(families) = &self.device.channel_families {
                create_info = create_info
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(families);
            }
            let mut format_list =
                vk::ImageFormatListCreateInfo::default().view_formats(&self.view_formats);
            if !self.compatible_views && !self.view_formats.is_empty() {
                create_info = create_info.push_next(&mut format_list);
            }
            #[cfg(feature = "fault-injection")]
            crate::fault::check(crate::fault::FaultPoint::ImageCreate)?;
            self.handle = self.device.raw.create_image(&create_info, None)?;
        }
        Ok(())
    }
    fn memory_requirements(&self) -> (vk::MemoryRequirements, bool) {
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        // SAFETY: This owner holds a live image from the same device.
        unsafe {
            self.device.raw.get_image_memory_requirements2(
                &vk::ImageMemoryRequirementsInfo2::default().image(self.handle),
                &mut requirements,
            );
        }
        (
            requirements.memory_requirements,
            dedicated.requires_dedicated_allocation != 0,
        )
    }
    fn create_with_allocator(
        device: Arc<Device>,
        descriptor: ImageDescriptor,
        source: MemorySource,
        policy: crate::allocation_policy::MemoryPolicy,
    ) -> Result<ImageAllocation> {
        let ImageDescriptor {
            info,
            view_formats,
            compatible_views,
            flags,
            features: format_features,
        } = descriptor;
        if matches!(source, MemorySource::Tiles { .. })
            != (info.residency == ImageResidency::Sparse)
        {
            return Err(Error::Unsupported("image residency and memory source"));
        }
        let mut owner = Self {
            history: Default::default(),
            device,
            handle: vk::Image::null(),
            backing: ImageBacking::Bound(BoundMemory::default()),
            aliases: AliasCache::default(),
            info,
            format_features,
            view_formats,
            compatible_views,
            retention: Default::default(),
            queue_uses: Default::default(),
        };
        owner.create_handle(flags)?;
        let pool = match source {
            MemorySource::Tiles { tiles, mip_pool } => {
                owner.backing =
                    ImageBacking::Sparse(Box::new(super::sparse_image::SparseImage::new(
                        tiles,
                        mip_pool,
                        owner.handle,
                        info,
                        flags,
                    )?));
                return Ok(ImageAllocation::new(Arc::new(owner)));
            }
            MemorySource::Pool(pool) => Some(pool),
            MemorySource::Dedicated => None,
        };
        let (requirements, dedicated) = owner.memory_requirements();
        let mut bound = BoundMemory::default();
        let mut memory = ImageMemory::default();
        // SAFETY: The selected allocation meets this image's native requirements
        // and remains owned through image destruction.
        unsafe {
            if let Some(pool) = pool.filter(|_| !dedicated) {
                let (allocation, kind, slice) = pool.allocate_image(requirements)?;
                bound.memory = allocation;
                bound.memory_type = kind;
                bound.offset = slice.offset();
                memory.size = slice.size();
                memory.pooled = Some(slice);
            } else {
                let kind = policy.select(
                    &owner.device,
                    requirements,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )?;
                let mut dedicated_info =
                    vk::MemoryDedicatedAllocateInfo::default().image(owner.handle);
                let mut info = vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(kind);
                if dedicated {
                    info = info.push_next(&mut dedicated_info);
                }
                let allocation = crate::device_memory::MemoryBlock::new(
                    owner.device.clone(),
                    &info,
                    false,
                    Growth::Required,
                )?;
                bound.memory = allocation.memory;
                bound.memory_type = kind;
                memory.size = allocation.size;
                memory.dedicated = dedicated;
                memory.allocation = Some(allocation);
            }
            owner
                .device
                .raw
                .bind_image_memory(owner.handle, bound.memory, bound.offset)?;
            if let Some(slice) = &memory.pooled {
                slice.commit_binding();
            }
        }
        bound.owner = Arc::new(memory);
        owner.backing = ImageBacking::Bound(bound);
        Ok(ImageAllocation::new(Arc::new(owner)))
    }
    pub fn info(&self) -> ImageInfo {
        self.info
    }
    /// The offset of the image in its allocation; zero for a sparse-resident
    /// image, whose tiles lie at their own offsets.
    pub fn memory_offset(&self) -> u64 {
        match &self.backing {
            ImageBacking::Bound(bound) => bound.offset,
            ImageBacking::Sparse(_) => 0,
        }
    }
    /// First level in the always-bound mip tail, or zero for a fully resident image.
    pub fn tiled_levels(&self) -> u32 {
        self.sparse().map_or(0, |sparse| sparse.tiled_levels())
    }
    /// The tiles of a sparse-resident image.
    pub(crate) fn sparse(&self) -> Option<&super::sparse_image::SparseImage> {
        match &self.backing {
            ImageBacking::Bound(_) => None,
            ImageBacking::Sparse(sparse) => Some(sparse),
        }
    }
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }
    /// Whether this image's native format contract admits the requested view.
    /// Mutable compatible views include exact format/usage/sample admission.
    pub fn has_view_format(&self, format: vk::Format) -> bool {
        self.check_view_format(format).is_ok()
    }
    fn check_view_format(&self, format: vk::Format) -> Result<()> {
        if format == self.info.format || self.view_formats.contains(&format) {
            return Ok(());
        }
        if !self.compatible_views {
            return Err(Error::Unsupported("undeclared native image view format"));
        }
        Self::validate_compatible_view(&self.device, self.info, format)
    }
    /// Query mutable view support from an image descriptor without owning an image.
    pub fn validate_compatible_view(
        device: &Device,
        info: ImageInfo,
        format: vk::Format,
    ) -> Result<()> {
        if !super::image_format::compatible(info.format, format)? {
            return Err(Error::Unsupported("incompatible native image view format"));
        }
        let info = with_attachment_feedback_usage(device, info);
        check_view_format_support(device, info, format, image_create_flags(info, true)).map(|_| ())
    }
    pub fn view(self: &Arc<Self>, info: ViewInfo) -> Result<Arc<ImageView>> {
        self.view_with_format(info, self.info.format)
    }
    pub fn view_with_format(
        self: &Arc<Self>,
        info: ViewInfo,
        format: vk::Format,
    ) -> Result<Arc<ImageView>> {
        self.create_view(info, format, None)
    }
    /// A view `info` in `format` whose sampling and fetches read no level under `min_level`
    /// (`VkImageViewMinLodCreateInfoEXT`); size and level queries still count from the view's
    /// first level. Needs `Device::supports_view_min_level`, and `min_level` must lie among
    /// the view's levels.
    pub fn view_with_min_level(
        self: &Arc<Self>,
        info: ViewInfo,
        format: vk::Format,
        min_level: u32,
    ) -> Result<Arc<ImageView>> {
        if !self.device.supports_view_min_level() {
            return Err(Error::Unsupported("image views with a minimum level"));
        }
        if !info.mips.contains(&min_level) {
            return Err(Error::Unsupported(
                "a minimum level outside the view's levels",
            ));
        }
        self.create_view(info, format, Some(min_level))
    }
    fn create_view(
        self: &Arc<Self>,
        info: ViewInfo,
        format: vk::Format,
        min_level: Option<u32>,
    ) -> Result<Arc<ImageView>> {
        if !self.info.usage.intersects(
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::INPUT_ATTACHMENT
                | vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR
                | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
        ) {
            return Err(Error::Unsupported("native image view usage"));
        }
        self.check_view_format(format)?;
        let depth_slices = self.info.depth_slices(&info);
        if !self.info.admits_view(&info) {
            log::error!(target: "Gpu", "image view {info:?} exceeds the subresources of image {:?}", self.info);
            return Err(Error::Message(
                "native image view exceeds subresources".into(),
            ));
        }
        if info.kind == vk::ImageViewType::CUBE_ARRAY
            && self.device.features().image_cube_array == 0
        {
            return Err(Error::Unsupported("cube-array image views"));
        }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(info.aspect)
            .base_mip_level(info.mips.start)
            .level_count(info.mips.end - info.mips.start)
            .base_array_layer(info.layers.start)
            .layer_count(info.layers.end - info.layers.start);
        // 3D slices are attachment views. Descriptor use would require
        // separately enabled 2D-view-of-3D features and a different image flag.
        let format_usage = readable_feedback_usage(
            self.info.usage & supported_image_usage(&self.device, format).0,
        );
        let usage = if depth_slices {
            format_usage
                & (vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        } else {
            format_usage
        };
        if !usage.intersects(
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::INPUT_ATTACHMENT
                | vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR,
        ) {
            return Err(Error::Unsupported("native image format view usage"));
        }
        let mut restricted_usage = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let mut create = vk::ImageViewCreateInfo::default()
            .image(self.handle)
            .view_type(info.kind)
            .format(format)
            .subresource_range(range)
            .components(info.components);
        if usage != self.info.usage {
            create = create.push_next(&mut restricted_usage);
        }
        let mut min_lod = vk::ImageViewMinLodCreateInfoEXT::default();
        if let Some(level) = min_level {
            min_lod.min_lod = level as f32;
            create = create.push_next(&mut min_lod);
        }
        // Storage images and attachments need the identity swizzle.
        let identity = if identity_components(info.components) {
            None
        } else {
            Some(self.create_view(
                ViewInfo {
                    components: vk::ComponentMapping::default(),
                    ..info.clone()
                },
                format,
                min_level,
            )?)
        };
        #[cfg(feature = "fault-injection")]
        crate::fault::check(crate::fault::FaultPoint::ImageView)?;
        let handle = unsafe { self.device.raw.create_image_view(&create, None) }?;
        Ok(Arc::new(ImageView {
            image: self.clone(),
            handle,
            range,
            kind: info.kind,
            components: info.components,
            identity,
            format,
            usage,
            min_level,
            retention: Default::default(),
        }))
    }
    pub fn full_view(self: &Arc<Self>) -> Result<Arc<ImageView>> {
        self.view(ViewInfo {
            kind: match self.info.kind {
                vk::ImageType::TYPE_3D => vk::ImageViewType::TYPE_3D,
                vk::ImageType::TYPE_1D if self.info.layers > 1 => vk::ImageViewType::TYPE_1D_ARRAY,
                vk::ImageType::TYPE_1D => vk::ImageViewType::TYPE_1D,
                _ if self.info.layers > 1 => vk::ImageViewType::TYPE_2D_ARRAY,
                _ => vk::ImageViewType::TYPE_2D,
            },
            aspect: self.info.aspect(),
            mips: 0..self.info.mip_levels,
            layers: 0..self.info.layers,
            components: vk::ComponentMapping::default(),
        })
    }
}
impl Drop for NativeImage {
    fn drop(&mut self) {
        unsafe {
            self.device.raw.destroy_image(self.handle, None);
        }
    }
}
#[derive(Clone, Debug)]
pub struct ViewInfo {
    pub kind: vk::ImageViewType,
    pub aspect: vk::ImageAspectFlags,
    pub mips: std::ops::Range<u32>,
    /// Array layers, or depth slices for a one-mip 2D/2D-array view of a 3D image.
    /// Those 3D slice views support attachments and storage-byte transfers only.
    pub layers: std::ops::Range<u32>,
    pub components: vk::ComponentMapping,
}
pub struct ImageView {
    pub(crate) image: Arc<NativeImage>,
    pub(crate) handle: vk::ImageView,
    pub(crate) range: vk::ImageSubresourceRange,
    pub(crate) kind: vk::ImageViewType,
    components: vk::ComponentMapping,
    /// The view with the identity swizzle, when `components` is another.
    identity: Option<Arc<ImageView>>,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    /// The first level sampling and fetches read, when it lies above the view's first level.
    min_level: Option<u32>,
    pub(super) retention: super::submission::RetentionMark,
}
impl ImageView {
    /// Whether rendering the first `layers` of both views writes overlapping subresources.
    pub(crate) fn overlaps_attachment(&self, other: &Self, layers: u32) -> bool {
        Arc::ptr_eq(&self.image, &other.image)
            && self.range.aspect_mask.intersects(other.range.aspect_mask)
            && self.range.base_mip_level == other.range.base_mip_level
            && self.range.base_array_layer < other.range.base_array_layer + layers
            && other.range.base_array_layer < self.range.base_array_layer + layers
    }
    /// Whether a rendering instance may declare this view's attachment a feedback loop.
    pub(crate) fn admits_feedback_loop(&self) -> bool {
        self.usage
            .contains(vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT)
    }
    /// Selected native mip, layer and aspect range retained by this view.
    pub fn subresources(&self) -> vk::ImageSubresourceRange {
        self.range
    }
    pub(crate) fn component_mapping(&self) -> vk::ComponentMapping {
        self.components
    }
    /// The first level sampling and fetches read, when the view was made with one
    /// (`NativeImage::view_with_min_level`).
    pub fn min_level(&self) -> Option<u32> {
        self.min_level
    }
    /// Actual native view usage, which may be narrower than the parent image usage.
    pub fn usage(&self) -> vk::ImageUsageFlags {
        self.usage
    }
    /// Whether the view names slices of a 3D level as its layers.
    pub fn depth_slices(&self) -> bool {
        self.image.info.kind == vk::ImageType::TYPE_3D && self.kind != vk::ImageViewType::TYPE_3D
    }
    pub fn format(&self) -> vk::Format {
        self.format
    }
    pub fn kind(&self) -> vk::ImageViewType {
        self.kind
    }
    /// A storage descriptor sees the selected subresources with identity components and
    /// the shader's typed format, or the registered format (as linear UNORM for sRGB images)
    /// for a formatless declaration.
    pub fn storage_view(self: &Arc<Self>, format: rspirv::spirv::ImageFormat) -> Result<Arc<Self>> {
        let format = crate::compute::native_image_format(format)?;
        let format = format.unwrap_or_else(|| linear_storage_format(self.format));
        let view = if self.format == format {
            self.identity().clone()
        } else {
            self.image.create_view(
                ViewInfo {
                    kind: self.kind,
                    mips: self.range.base_mip_level
                        ..self.range.base_mip_level + self.range.level_count,
                    layers: self.range.base_array_layer
                        ..self.range.base_array_layer + self.range.layer_count,
                    aspect: self.range.aspect_mask,
                    components: vk::ComponentMapping::default(),
                },
                format,
                self.min_level,
            )?
        };
        if view.range.aspect_mask != vk::ImageAspectFlags::COLOR
            || !view.usage.contains(vk::ImageUsageFlags::STORAGE)
        {
            return Err(Error::Unsupported(
                "a storage image view without color storage usage",
            ));
        }
        Ok(view)
    }

    /// Reuse this view's selected base mip/layer, minimum level, format and component mapping.
    /// The projection cannot expose layers outside the existing selected view.
    pub fn project_layers(
        self: &Arc<Self>,
        kind: vk::ImageViewType,
        layers: u32,
    ) -> Result<Arc<Self>> {
        if layers == 0 || layers > self.range.layer_count {
            return Err(Error::Unsupported("native view projection layer bounds"));
        }
        self.image.create_view(
            ViewInfo {
                kind,
                mips: self.range.base_mip_level..self.range.base_mip_level + self.range.level_count,
                layers: self.range.base_array_layer..self.range.base_array_layer + layers,
                aspect: self.range.aspect_mask,
                components: self.components,
            },
            self.format,
            self.min_level,
        )
    }
    /// Transfer geometry uses parent storage, independently of view interpretation.
    pub fn transfer_block(&self) -> Result<[u32; 3]> {
        self.image.info.transfer_block(self.range.aspect_mask)
    }
    pub(crate) fn integer_color(&self) -> bool {
        ImageInfo {
            format: self.format,
            ..self.image.info
        }
        .integer_color()
    }
    pub(crate) fn identity_components(&self) -> bool {
        identity_components(self.components)
    }
    /// This view with the identity swizzle.
    pub(crate) fn identity(self: &Arc<Self>) -> &Arc<Self> {
        self.identity.as_ref().unwrap_or(self)
    }
    pub fn image(&self) -> &Arc<NativeImage> {
        &self.image
    }
    /// Mip dimensions. A 2D attachment slice view has depth one; its selected
    /// slice count is supplied by ViewInfo::layers.
    pub fn extent(&self) -> [u32; 3] {
        let mut extent = self
            .image
            .info
            .extent
            .map(|n| (n >> self.range.base_mip_level).max(1));
        if self.depth_slices() {
            extent[2] = 1;
        }
        extent
    }
}
/// Linear UNORM view format for a formatless storage access to an sRGB image.
/// Hardware surface load/store operates on raw UNORM bits without sRGB conversion,
/// and Vulkan forbids `STORAGE` usage on sRGB image views.
fn linear_storage_format(format: vk::Format) -> vk::Format {
    match format {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        vk::Format::A8B8G8R8_SRGB_PACK32 => vk::Format::A8B8G8R8_UNORM_PACK32,
        vk::Format::R8_SRGB => vk::Format::R8_UNORM,
        vk::Format::R8G8_SRGB => vk::Format::R8G8_UNORM,
        _ => format,
    }
}
fn identity_components(components: vk::ComponentMapping) -> bool {
    [
        (components.r, vk::ComponentSwizzle::R),
        (components.g, vk::ComponentSwizzle::G),
        (components.b, vk::ComponentSwizzle::B),
        (components.a, vk::ComponentSwizzle::A),
    ]
    .into_iter()
    .all(|(actual, expected)| actual == vk::ComponentSwizzle::IDENTITY || actual == expected)
}
impl Drop for ImageView {
    fn drop(&mut self) {
        unsafe {
            self.image.device.raw.destroy_image_view(self.handle, None);
        }
    }
}

#[cfg(test)]
mod feedback_usage_tests {
    use super::*;
    /// A view format that can be an attachment but cannot be
    /// read keeps no feedback usage without sampled or input-attachment usage.
    #[test]
    fn feedback_usage_needs_a_readable_usage_beside_it() {
        let feedback = vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
        let color = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        assert_eq!(readable_feedback_usage(color | feedback), color);
        for readable in [
            vk::ImageUsageFlags::SAMPLED,
            vk::ImageUsageFlags::INPUT_ATTACHMENT,
        ] {
            assert_eq!(
                readable_feedback_usage(color | readable | feedback),
                color | readable | feedback
            );
        }
        assert_eq!(readable_feedback_usage(color), color);
    }
}

#[cfg(test)]
mod sampler_comparison_tests {
    use super::*;
    /// Each sampler use selects the guest sampler or one of its variants.
    #[test]
    #[ignore = "requires headless Vulkan"]
    fn variants_keep_the_guest_comparison() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, _queue) = Device::headless(&instance).unwrap();
        let guest = NativeSampler::new(
            device.clone(),
            &SamplerInfo {
                mag: vk::Filter::LINEAR,
                compare: Some(vk::CompareOp::LESS),
                ..Default::default()
            },
        )
        .unwrap();
        let plain = guest.matching_use(SamplerUse::Plain).unwrap().clone();
        assert!(!plain.comparison);
        assert!(Arc::ptr_eq(
            &plain,
            guest.matching_use(SamplerUse::Plain).unwrap()
        ));
        let comparison = guest.matching_use(SamplerUse::Comparison).unwrap();
        assert!(Arc::ptr_eq(comparison, &guest));
        let taps = guest.matching_use(SamplerUse::TexelTaps).unwrap();
        assert!(
            !taps.linear_filter && guest.matching_use(SamplerUse::Plain).unwrap().linear_filter
        );
        let disabled = NativeSampler::new(device.clone(), &SamplerInfo::default()).unwrap();
        let shadow = disabled.matching_use(SamplerUse::Comparison).unwrap();
        assert!(shadow.comparison);
        assert!(Arc::ptr_eq(
            disabled.matching_use(SamplerUse::Plain).unwrap(),
            &disabled
        ));
        drop((guest, plain, disabled, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
