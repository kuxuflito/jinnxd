use crate::device_memory::HEAP_REFUSAL;
use crate::memory_pool::POOL_HEAP_REFUSAL;
use crate::{Device, Error, Result, mapped_memory::Growth};
use ash::vk;

/// A buffer padded for sparse binding needs a dedicated allocation, which padding cannot enlarge.
pub(crate) const PADDED_DEDICATED_REFUSAL: &str =
    "sparse-compatible buffer requires dedicated allocation";
/// No memory class the policy allows, within the requested memory types, took the buffer.
pub(crate) const MEMORY_CLASS_REFUSAL: &str = "buffer memory class";
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// The create info of a buffer of `size` bytes. With a compute queue for
/// side channels, buffers are shared by both queue families, so no ownership
/// transfer is needed when the queues use them in turn.
fn buffer_info(
    device: &Device,
    size: u64,
    usage: vk::BufferUsageFlags,
) -> vk::BufferCreateInfo<'_> {
    let info = vk::BufferCreateInfo::default().size(size).usage(usage);
    match &device.channel_families {
        Some(families) => info
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(families),
        None => info.sharing_mode(vk::SharingMode::EXCLUSIVE),
    }
}
/// The import functions of a device with device addresses.
fn guest_import(device: &Device) -> &crate::guest_memory::GuestImportApi {
    device
        .guest_import
        .as_ref()
        .expect("a device with device addresses has its guest memory import")
}
/// The allocation flags of memory that buffers with device addresses bind.
pub(crate) fn device_address_allocation() -> vk::MemoryAllocateFlagsInfo<'static> {
    vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS)
}
pub(crate) struct Buffer {
    pub device: Arc<Device>,
    pub handle: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    pub(crate) allocation_size: u64,
    pub(crate) memory_type: u32,
    pub(crate) memory_offset: u64,
    pub(crate) usage: vk::BufferUsageFlags,
    allocation: Option<crate::device_memory::MemoryBlock>,
    pub(crate) memory_class: Option<crate::buffer_memory::BufferMemoryClass>,
    pooled: Option<crate::memory_pool::MemorySlice>,
    /// The guest memory an imported buffer is bound to.
    imported: Option<crate::guest_memory::ImportedMemory>,
    /// Memory allocated with `VkMemoryDedicatedAllocateInfo` can only bind this buffer.
    dedicated: bool,
    /// Set once the buffer's device address is handed out: tables that
    /// shaders read may then name it. Atomic because the GPU thread reads
    /// addresses directly while the render thread deletes buffers.
    address_taken: AtomicBool,
    /// The device address, from its first query on. Buffers are shared between threads, so
    /// the first query of any of them sets it.
    address: std::sync::OnceLock<u64>,
}
impl Buffer {
    pub(crate) fn mapped_allocation_pointer(&self) -> Option<*const u8> {
        self.allocation
            .as_ref()?
            .mapped
            .map(|pointer| pointer as *const u8)
    }
    pub(crate) fn allocation_pool(&self) -> Option<&Arc<crate::graphics::NativeMemoryPool>> {
        self.pooled
            .as_ref()
            .map(crate::memory_pool::MemorySlice::pool)
    }
    pub(crate) fn with_memory_class(
        device: Arc<Device>,
        size: u64,
        usage: vk::BufferUsageFlags,
        allocation_alignment: u64,
        requested: crate::buffer_memory::BufferMemoryClass,
        policy: crate::allocation_policy::MemoryPolicy,
    ) -> Result<Self> {
        Self::with_memory_types(
            device,
            size,
            usage,
            allocation_alignment,
            requested,
            policy,
            u32::MAX,
        )
    }
    pub(crate) fn with_memory_types(
        device: Arc<Device>,
        size: u64,
        usage: vk::BufferUsageFlags,
        allocation_alignment: u64,
        requested: crate::buffer_memory::BufferMemoryClass,
        policy: crate::allocation_policy::MemoryPolicy,
        memory_types: u32,
    ) -> Result<Self> {
        if size == 0 || size > (usize::MAX / 4) as u64 || !allocation_alignment.is_power_of_two() {
            return Err(Error::Unsupported("buffer allocation extent"));
        }
        let mut owner = Self {
            device,
            handle: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size,
            allocation_size: 0,
            memory_type: 0,
            memory_offset: 0,
            usage,
            allocation: None,
            memory_class: None,
            pooled: None,
            imported: None,
            dedicated: false,
            address_taken: AtomicBool::new(false),
            address: std::sync::OnceLock::new(),
        };
        owner.handle = unsafe {
            owner
                .device
                .raw
                .create_buffer(&buffer_info(&owner.device, size, usage), None)
        }?;
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        unsafe {
            owner.device.raw.get_buffer_memory_requirements2(
                &vk::BufferMemoryRequirementsInfo2::default().buffer(owner.handle),
                &mut requirements,
            );
        }
        let mut requirements = requirements.memory_requirements;
        requirements.memory_type_bits &= memory_types;
        if dedicated.requires_dedicated_allocation != 0 && allocation_alignment > 1 {
            // Sparse-compatible padding cannot enlarge a required dedicated buffer.
            return Err(Error::Unsupported(PADDED_DEDICATED_REFUSAL));
        }
        owner.dedicated = dedicated.requires_dedicated_allocation != 0;
        requirements.size = requirements
            .size
            .checked_add(allocation_alignment - 1)
            .map(|size| size & !(allocation_alignment - 1))
            .ok_or(Error::Unsupported("buffer allocation alignment overflow"))?;
        let mut class = requested;
        let mut last_error = None;
        loop {
            // Buffer creation and binding are outside memory-class recovery.
            // Only allocation/mapping Vulkan errors and missing types retry.
            if let Ok(kind) = policy.select(&owner.device, requirements, class.flags()) {
                let mut dedicated_info =
                    vk::MemoryDedicatedAllocateInfo::default().buffer(owner.handle);
                let mut address_info = device_address_allocation();
                let mut info = vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(kind);
                if dedicated.requires_dedicated_allocation != 0 {
                    info = info.push_next(&mut dedicated_info);
                }
                if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
                    info = info.push_next(&mut address_info);
                }
                match crate::device_memory::MemoryBlock::new(
                    owner.device.clone(),
                    &info,
                    class.mapped(),
                    Growth::Required,
                ) {
                    Ok(allocation) => {
                        owner.memory = allocation.memory;
                        owner.allocation = Some(allocation);
                        owner.memory_type = kind;
                        owner.allocation_size = requirements.size;
                        owner.memory_class = Some(class);
                        break;
                    }
                    // Retry the previous memory class on allocation or mapping
                    // failure, including a heap too small.
                    Err(error @ (Error::Vulkan(_) | Error::Unsupported(HEAP_REFUSAL))) => {
                        last_error = Some(error);
                    }
                    Err(error) => return Err(error),
                }
            }
            class = match class.previous() {
                Some(class) => class,
                None => {
                    return Err(last_error.unwrap_or(Error::Unsupported(MEMORY_CLASS_REFUSAL)));
                }
            };
        }
        #[cfg(feature = "fault-injection")]
        crate::fault::check(crate::fault::FaultPoint::BufferBind)?;
        unsafe {
            owner
                .device
                .raw
                .bind_buffer_memory(owner.handle, owner.memory, 0)
        }?;
        Ok(owner)
    }
    pub fn new(device: Arc<Device>, size: u64, usage: vk::BufferUsageFlags) -> Result<Self> {
        let policy = crate::allocation_policy::MemoryPolicy::new(
            &device,
            &crate::graphics::AllocationSettings::default(),
        )?;
        Self::with_memory_class(
            device,
            size,
            usage,
            1,
            crate::buffer_memory::BufferMemoryClass::HostMapped,
            policy,
        )
    }
    pub(crate) fn pooled_class(
        pool: Arc<crate::graphics::NativeMemoryPool>,
        size: u64,
        usage: vk::BufferUsageFlags,
        allocation_alignment: u64,
        requested: crate::buffer_memory::BufferMemoryClass,
    ) -> Result<Self> {
        Self::pooled_with_memory_types(pool, size, usage, allocation_alignment, requested, None)
    }
    pub(crate) fn pooled_with_memory_types(
        pool: Arc<crate::graphics::NativeMemoryPool>,
        size: u64,
        usage: vk::BufferUsageFlags,
        allocation_alignment: u64,
        requested: crate::buffer_memory::BufferMemoryClass,
        memory_types: Option<u32>,
    ) -> Result<Self> {
        if pool.class() != crate::graphics::MemoryPoolClass::Buffer {
            return Err(Error::Unsupported("buffer allocation in image pool"));
        }
        if size == 0 || size > (usize::MAX / 4) as u64 {
            return Err(Error::Unsupported("pooled native buffer extent"));
        }
        let mut owner = Self {
            device: pool.device.clone(),
            handle: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size,
            allocation_size: 0,
            memory_type: 0,
            memory_offset: 0,
            usage,
            allocation: None,
            memory_class: None,
            pooled: None,
            imported: None,
            dedicated: false,
            address_taken: AtomicBool::new(false),
            address: std::sync::OnceLock::new(),
        };
        unsafe {
            owner.handle = owner
                .device
                .raw
                .create_buffer(&buffer_info(&owner.device, size, usage), None)?;
            let mut dedicated = vk::MemoryDedicatedRequirements::default();
            let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
            owner.device.raw.get_buffer_memory_requirements2(
                &vk::BufferMemoryRequirementsInfo2::default().buffer(owner.handle),
                &mut requirements,
            );
            let mut requirements = requirements.memory_requirements;
            if dedicated.requires_dedicated_allocation != 0 {
                return Err(Error::DedicatedAllocationRequired);
            }
            if let Some(mask) = memory_types {
                requirements.memory_type_bits &= mask;
                if requirements.memory_type_bits == 0 {
                    return Err(Error::Unsupported("native memory class unavailable"));
                }
            }
            requirements.alignment = requirements.alignment.max(allocation_alignment);
            requirements.size = requirements
                .size
                .checked_add(allocation_alignment - 1)
                .map(|size| size & !(allocation_alignment - 1))
                .ok_or(Error::Unsupported(
                    "pooled buffer allocation alignment overflow",
                ))?;
            // Memory a buffer with a device address binds needs the flag.
            let allocate_flags = if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
                vk::MemoryAllocateFlags::DEVICE_ADDRESS
            } else {
                vk::MemoryAllocateFlags::empty()
            };
            let (memory, kind, slice) = {
                let mut class = requested;
                loop {
                    match pool.allocate_in_class(requirements, class, allocate_flags) {
                        Ok(allocation) => {
                            owner.memory_class = Some(class);
                            break allocation;
                        }
                        Err(
                            error @ (Error::Vulkan(_)
                            | Error::Unsupported(
                                "native memory class unavailable"
                                | POOL_HEAP_REFUSAL
                                | HEAP_REFUSAL,
                            )),
                        ) => {
                            class = match class.previous() {
                                Some(class) => class,
                                None => return Err(error),
                            };
                        }
                        Err(error) => return Err(error),
                    }
                }
            };
            owner.memory = memory;
            owner.memory_type = kind;
            owner.memory_offset = slice.offset();
            owner.allocation_size = requirements.size;
            // Install the owner before fallible binding so failure returns its slice.
            owner.pooled = Some(slice);
            #[cfg(feature = "fault-injection")]
            crate::fault::check(crate::fault::FaultPoint::BufferBind)?;
            owner
                .device
                .raw
                .bind_buffer_memory(owner.handle, memory, owner.memory_offset)?;
            owner.pooled.as_ref().unwrap().commit_binding();
        }
        Ok(owner)
    }
    pub(crate) fn sparse(
        device: Arc<Device>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::sparse_with_external_memory(
            device,
            size,
            usage,
            vk::ExternalMemoryHandleTypeFlags::empty(),
        )
    }
    pub(crate) const SPARSE_ALIAS_FLAGS: vk::BufferCreateFlags = vk::BufferCreateFlags::from_raw(
        vk::BufferCreateFlags::SPARSE_BINDING.as_raw()
            | vk::BufferCreateFlags::SPARSE_ALIASED.as_raw(),
    );
    pub(crate) fn sparse_with_external_memory(
        device: Arc<Device>,
        size: u64,
        usage: vk::BufferUsageFlags,
        handle_type: vk::ExternalMemoryHandleTypeFlags,
    ) -> Result<Self> {
        Self::sparse_with_flags(device, size, Self::SPARSE_ALIAS_FLAGS, usage, handle_type)
    }
    /// The flags of an address segment: its unbound pages read zero and drop writes, and one
    /// import may be bound at several of its pages.
    pub(crate) const SEGMENT_FLAGS: vk::BufferCreateFlags = vk::BufferCreateFlags::from_raw(
        Self::SPARSE_ALIAS_FLAGS.as_raw() | vk::BufferCreateFlags::SPARSE_RESIDENCY.as_raw(),
    );
    /// The usage of an address segment: that of the guest memory bound in it, device addresses
    /// included.
    pub(crate) const SEGMENT_USAGE: vk::BufferUsageFlags = crate::GuestMemoryUse::Bindings.usage();
    /// Whether the buffer's memory is imported guest pages.
    pub(crate) fn holds_guest_pages(&self) -> bool {
        self.imported.is_some()
    }
    /// An address segment of the host driver's GPU address space, with nothing bound, whose
    /// pages bind imports of `handle_type`.
    pub(crate) fn address_segment(
        device: Arc<Device>,
        handle_type: vk::ExternalMemoryHandleTypeFlags,
    ) -> Result<Self> {
        let usage = Self::SEGMENT_USAGE | device.capture_usage;
        Self::sparse_with_flags(
            device,
            jinnxd_shader::device_address::SEGMENT_BYTES,
            Self::SEGMENT_FLAGS,
            usage,
            handle_type,
        )
    }
    /// The memory requirements of a buffer of `size` bytes made with `flags` and `usage` whose
    /// memory is an import of `handle_type`, or binds imports of it where sparse.
    pub(crate) fn import_requirements(
        device: &Device,
        (flags, usage): (vk::BufferCreateFlags, vk::BufferUsageFlags),
        handle_type: vk::ExternalMemoryHandleTypeFlags,
        size: u64,
    ) -> vk::MemoryRequirements {
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let info = buffer_info(device, size, usage)
            .flags(flags)
            .push_next(&mut external);
        let query = vk::DeviceBufferMemoryRequirements::default().create_info(&info);
        let mut requirements = vk::MemoryRequirements2::default();
        // SAFETY: The device enables Vulkan 1.3, and `info` describes a buffer it can create.
        unsafe {
            device
                .raw
                .get_device_buffer_memory_requirements(&query, &mut requirements)
        };
        requirements.memory_requirements
    }
    fn sparse_with_flags(
        device: Arc<Device>,
        size: u64,
        flags: vk::BufferCreateFlags,
        usage: vk::BufferUsageFlags,
        handle_type: vk::ExternalMemoryHandleTypeFlags,
    ) -> Result<Self> {
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let mut info = buffer_info(&device, size, usage).flags(flags);
        if !handle_type.is_empty() {
            info = info.push_next(&mut external);
        }
        // SAFETY: The caller admits the sparse flags and usage, including any external handle
        // type, through the device's capability checks.
        let handle = unsafe { device.raw.create_buffer(&info, None) }?;
        Ok(Self {
            device,
            handle,
            memory: vk::DeviceMemory::null(),
            size,
            allocation_size: 0,
            memory_type: 0,
            memory_offset: 0,
            usage,
            allocation: None,
            memory_class: None,
            pooled: None,
            imported: None,
            dedicated: false,
            address_taken: AtomicBool::new(false),
            address: std::sync::OnceLock::new(),
        })
    }
    /// A storage buffer over imported guest memory pages, with a device
    /// address.
    pub(crate) fn import_guest(
        device: Arc<Device>,
        pages: crate::GuestMemoryPages,
        uses: crate::GuestMemoryUse,
    ) -> Result<Self> {
        device.capabilities().device_addresses.import()?;
        let size = pages.size();
        let usage = match uses {
            crate::GuestMemoryUse::Addresses => uses.usage(),
            crate::GuestMemoryUse::Bindings => uses.usage() | device.capture_usage,
        };
        let mut external = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(guest_import(&device).handle_type());
        // SAFETY: The import's extensions are enabled and the create info is
        // complete.
        let handle = unsafe {
            device.raw.create_buffer(
                &buffer_info(&device, size, usage).push_next(&mut external),
                None,
            )
        }?;
        let mut owner = Self {
            device,
            handle,
            memory: vk::DeviceMemory::null(),
            size,
            allocation_size: size,
            memory_type: 0,
            memory_offset: 0,
            usage,
            allocation: None,
            memory_class: None,
            pooled: None,
            imported: None,
            dedicated: false,
            address_taken: AtomicBool::new(false),
            address: std::sync::OnceLock::new(),
        };
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        // SAFETY: `handle` is this device's buffer, not yet bound.
        unsafe {
            owner.device.raw.get_buffer_memory_requirements2(
                &vk::BufferMemoryRequirementsInfo2::default().buffer(handle),
                &mut requirements,
            );
        }
        let requirements = requirements.memory_requirements;
        owner.dedicated = dedicated.requires_dedicated_allocation != 0;
        let (imported, kind) = crate::guest_memory::import(
            &owner.device,
            guest_import(&owner.device),
            pages,
            &requirements,
            owner.dedicated.then_some(handle),
        )?;
        owner.memory = imported.memory;
        owner.memory_type = kind;
        owner.imported = Some(imported);
        // SAFETY: The memory was imported for this buffer, with a type its
        // requirements allow and at least its required size.
        unsafe { owner.device.raw.bind_buffer_memory(handle, owner.memory, 0) }?;
        Ok(owner)
    }
    /// Whether the buffer's device address was handed out, so that shaders
    /// may reach it without a binding.
    pub(crate) fn address_taken(&self) -> bool {
        self.address_taken.load(Ordering::Acquire)
    }
    /// The buffer's device address, kept after its first query.
    pub(crate) fn device_address(&self) -> Result<u64> {
        if let Some(&address) = self.address.get() {
            return Ok(address);
        }
        if !self.device.has_host_driver_device_addresses() {
            return Err(Error::Unsupported("device has no buffer device addresses"));
        }
        if !self
            .usage
            .contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        {
            return Err(Error::Unsupported("buffer has no device address usage"));
        }
        self.address_taken.store(true, Ordering::Release);
        // SAFETY: The buffer was created with device-address usage and bound
        // to memory allocated with the device-address flag (pool blocks
        // that hold such buffers, dedicated allocations and imports).
        let address = unsafe {
            self.device.raw.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(self.handle),
            )
        };
        Ok(*self.address.get_or_init(|| address))
    }
    pub(crate) fn is_pooled(&self) -> bool {
        self.pooled.is_some()
    }
    /// Whether the buffer is bound to imported guest memory, which other import buffers over
    /// the same pages reach too.
    pub(crate) fn is_imported(&self) -> bool {
        self.imported.is_some()
    }
    pub(crate) fn is_dedicated(&self) -> bool {
        self.dedicated
    }
    pub fn write(&self, data: &[u8]) -> Result<()> {
        self.write_at(0, data)
    }
    /// Copies `data` into the mapping at `offset`. Other threads may copy to
    /// or from the mapping meanwhile through `jinnxd_memory::copy`.
    pub(crate) fn write_at(&self, offset: u64, data: &[u8]) -> Result<()> {
        let mapped = self.mapping(offset, data.len() as u64)?;
        // SAFETY: `mapping` checked the range; every CPU access to a shared
        // mapping goes through `jinnxd_memory::copy`.
        unsafe { jinnxd_memory::copy::write(mapped, data) };
        Ok(())
    }
    /// Copies bytes out of the mapping at `offset` into `data`. Other threads may
    /// copy to or from the mapping meanwhile through `jinnxd_memory::copy`.
    pub(crate) fn read_at(&self, offset: u64, data: &mut [u8]) -> Result<()> {
        let mapped = self.mapping(offset, data.len() as u64)?;
        // SAFETY: `mapping` checked the range; every CPU access to a shared
        // mapping goes through `jinnxd_memory::copy`.
        unsafe { jinnxd_memory::copy::read(mapped.cast_const(), data) };
        Ok(())
    }
    /// The persistent mapping at `offset`, checked for `size` bytes.
    fn mapping(&self, offset: u64, size: u64) -> Result<*mut u8> {
        if !self.is_host_mapped() {
            return Err(Error::Unsupported("unmapped buffer CPU access"));
        }
        if offset.checked_add(size).is_none_or(|end| end > self.size) {
            return Err(Error::Message(
                "buffer CPU access exceeds allocation".into(),
            ));
        }
        let base = match &self.pooled {
            Some(slice) => slice.mapped_pointer()?,
            None => self
                .mapped_allocation_pointer()
                .ok_or(Error::Unsupported("mapped buffer allocation missing"))?,
        };
        // SAFETY: the range lies within the allocation, whose mapping lives
        // as long as this buffer.
        Ok(unsafe { base.add(offset as usize) }.cast_mut())
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        let length = usize::try_from(self.size)
            .map_err(|_| Error::Message("buffer read exceeds host address space".into()))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| Error::Message("buffer read output allocation failed".into()))?;
        bytes.resize(length, 0);
        self.read_into(&mut bytes)?;
        Ok(bytes)
    }
    pub fn read_into(&self, output: &mut [u8]) -> Result<()> {
        if output.len() as u64 != self.size {
            return Err(Error::Message("buffer read output size mismatch".into()));
        }
        self.read_range_into(0, output)
    }
    pub(crate) fn is_host_mapped(&self) -> bool {
        self.memory_class.is_some_and(|class| class.mapped())
    }
    /// Whether the mapping is cached for CPU reads. Without the cache every
    /// CPU load goes to memory, across the PCIe bus for device-local memory
    /// behind the BAR.
    pub(crate) fn is_host_cached(&self) -> bool {
        self.is_host_mapped()
            && self.device.memory.memory_types[self.memory_type as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_CACHED)
    }
    /// The mapped range as a slice, for a range only its caller accesses on
    /// the CPU.
    ///
    /// # Safety
    /// The caller must complete GPU access, exclude overlapping recording, and
    /// no other CPU access to the range exists while `operation` runs.
    pub(crate) unsafe fn with_owned_mapped_range_mut<T>(
        &self,
        offset: u64,
        size: u64,
        operation: impl FnOnce(&mut [u8]) -> T,
    ) -> Result<T> {
        if !self.is_host_mapped() || offset.checked_add(size).is_none_or(|end| end > self.size) {
            return Err(Error::Unsupported("mapped buffer mutable range"));
        }
        let pointer = if let Some(slice) = &self.pooled {
            slice.mapped_pointer()?
        } else {
            self.mapped_allocation_pointer()
                .ok_or(Error::Unsupported("mapped buffer allocation missing"))?
        };
        // SAFETY: the caller excludes other CPU references and GPU access, and
        // this retained mapping covers the checked range.
        Ok(operation(unsafe {
            std::slice::from_raw_parts_mut(pointer.add(offset as usize).cast_mut(), size as usize)
        }))
    }
    /// Copies the mapping at `offset` into `output`. Other threads may copy
    /// to or from the mapping meanwhile through `jinnxd_memory::copy`.
    pub(crate) fn read_range_into(&self, offset: u64, output: &mut [u8]) -> Result<()> {
        let mapped = self.mapping(offset, output.len() as u64)?;
        // SAFETY: as in `write_at`.
        unsafe { jinnxd_memory::copy::read(mapped, output) };
        Ok(())
    }
    /// Hands the index of each bit set in the little-endian bitmap of `size` bytes at `offset`
    /// to `visit`, in ascending order, and clears the bitmap's nonzero words. The work follows
    /// the nonzero words: a zero 64-byte line costs one test.
    ///
    /// # Safety
    /// The caller must exclude other CPU access to the range and complete earlier GPU access.
    pub(crate) unsafe fn take_mapped_bits(
        &self,
        offset: u64,
        size: u64,
        mut visit: impl FnMut(usize),
    ) -> Result<()> {
        const WORD_BYTES: usize = size_of::<u64>();
        const BITMAP_LINE_BYTES: usize = 8 * WORD_BYTES;
        if !size.is_multiple_of(WORD_BYTES as u64) {
            return Err(Error::Unsupported("mapped bitmap size"));
        }
        let word = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().unwrap());
        // SAFETY: The caller's contract.
        unsafe {
            self.with_owned_mapped_range_mut(offset, size, |bytes| {
                for (line_index, line) in bytes.chunks_mut(BITMAP_LINE_BYTES).enumerate() {
                    if line
                        .chunks_exact(WORD_BYTES)
                        .fold(0, |any, bytes| any | word(bytes))
                        == 0
                    {
                        continue;
                    }
                    let first_word = line_index * (BITMAP_LINE_BYTES / WORD_BYTES);
                    for (index, bytes) in line.chunks_exact_mut(WORD_BYTES).enumerate() {
                        let mut bits = word(bytes);
                        if bits == 0 {
                            continue;
                        }
                        bytes.fill(0);
                        let first_bit = (first_word + index) * u64::BITS as usize;
                        while bits != 0 {
                            visit(first_bit + bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                        }
                    }
                }
            })
        }
    }
    /// The mapped bytes at `offset`, read only through
    /// `jinnxd_memory::copy`, as other threads may copy to them meanwhile.
    pub(crate) fn mapped_bytes(
        &self,
        offset: u64,
        size: u64,
    ) -> Result<jinnxd_memory::copy::SharedBytes<'_>> {
        let len = usize::try_from(size).map_err(|_| Error::Unsupported("mapped read size"))?;
        let mapped = self.mapping(offset, size)?;
        // SAFETY: the mapping lives as long as this buffer, and every CPU
        // access to it goes through `jinnxd_memory::copy`.
        Ok(unsafe { jinnxd_memory::copy::SharedBytes::new(mapped, len) })
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.device.raw.destroy_buffer(self.handle, None);
        }
        if let Some(imported) = self.imported.take() {
            // SAFETY: The buffer bound to the memory is destroyed and its
            // submissions completed; the range's owner drops after the free.
            unsafe { imported.free(&self.device) };
        }
    }
}

// A memory error from a wait does not cancel GPU work. Keep the bounded owner
// alive and retry, allowing teardown to block on persistent driver failure.
// DEVICE_LOST is distinct: Vulkan permits destroying that device's resources.
pub(crate) fn complete_before_drop(mut wait: impl FnMut() -> Result<()>) {
    loop {
        match wait() {
            Ok(()) | Err(Error::Vulkan(vk::Result::ERROR_DEVICE_LOST)) => break,
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(10)),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum FencePurpose {
    Upload,
    Render,
    Present,
    Compute,
}

/// A recording owner has sixteen command buffers; presentation uses two.
/// Submitted slots can be reclaimed after their fence even if a result owner
/// still retains the old Commands lease. Generations make that old drop inert.
pub(crate) struct CommandPool {
    device: Arc<Device>,
    handle: vk::CommandPool,
    uses: Arc<SlotUses>,
    bits: Arc<crate::device::OwnershipBits>,
    epoch: std::sync::atomic::AtomicU64,
}
/// The use of each command buffer slot of one pool that is not yet released:
/// buffers record their uses per slot and test them against this table
/// without a lock.
pub(crate) struct SlotUses {
    /// Identifies the pool among the pools that recorded uses of a buffer.
    id: u64,
    /// The queue the pool's buffers are submitted to, with a compute queue
    /// for side channels; none for a pool whose submissions signal no queue
    /// timeline.
    queue: Option<crate::GpuQueue>,
    /// The device runs render work on two queues, so uses order between
    /// them.
    two_queues: bool,
    /// The lease generation of each slot's unreleased use; zero when none.
    live: Box<[std::sync::atomic::AtomicU64]>,
    state: std::sync::Mutex<PoolState>,
}
/// One pool lock protects slot ownership, submitted fences and teardown.
struct PoolState {
    slots: Vec<CommandSlot>,
    closed: bool,
}
impl SlotUses {
    fn new(
        buffers: Vec<vk::CommandBuffer>,
        queue: Option<crate::GpuQueue>,
        two_queues: bool,
    ) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            queue,
            two_queues,
            live: (0..buffers.len()).map(|_| Default::default()).collect(),
            state: std::sync::Mutex::new(PoolState {
                slots: buffers
                    .into_iter()
                    .map(|buffer| CommandSlot {
                        buffer,
                        generation: 0,
                        state: CommandState::Idle,
                    })
                    .collect(),
                closed: false,
            }),
        }
    }
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
    pub(crate) fn queue(&self) -> Option<crate::GpuQueue> {
        self.queue
    }
    /// Whether the device runs render work on two queues.
    pub(crate) fn two_queues(&self) -> bool {
        self.two_queues
    }
    /// Whether the pool is dropped and none of its uses is unreleased: no
    /// slot can be live again.
    pub(crate) fn dropped(&self) -> bool {
        self.state.lock().unwrap().closed
            && self
                .live
                .iter()
                .all(|live| live.load(std::sync::atomic::Ordering::Acquire) == 0)
    }
    pub(crate) fn len(&self) -> usize {
        self.live.len()
    }
    /// Whether `generation` is the unreleased use of `slot`.
    pub(crate) fn live(&self, slot: usize, generation: u64) -> bool {
        generation != 0 && self.live[slot].load(std::sync::atomic::Ordering::Acquire) == generation
    }
    /// The fence of `slot`'s lease `generation`, once submitted.
    pub(crate) fn fence(&self, slot: usize, generation: u64) -> Option<Arc<Fence>> {
        let state = self.state.lock().unwrap();
        let entry = &state.slots[slot];
        match &entry.state {
            CommandState::Submitted(owner) if entry.generation == generation => owner.fence(),
            _ => None,
        }
    }
}
struct CommandSlot {
    buffer: vk::CommandBuffer,
    generation: u64,
    state: CommandState,
}
enum CommandState {
    Idle,
    Recording,
    Submitted(Arc<CommandBufferUse>),
}
impl CommandPool {
    pub(crate) fn new(device: Arc<Device>, capacity: u32) -> Result<Self> {
        let family = device.family;
        Self::for_queue(device, capacity, None, family)
    }
    /// A pool of `family` whose submissions signal the timeline of `queue`.
    pub(crate) fn for_queue(
        device: Arc<Device>,
        capacity: u32,
        queue: Option<crate::GpuQueue>,
        family: u32,
    ) -> Result<Self> {
        let bits = Arc::new(device.ownership_bits.take(capacity)?);
        let (handle, buffers) = Self::create(&device, capacity, family)?;
        let two_queues = device.channel_families.is_some();
        Ok(Self {
            device,
            handle,
            uses: Arc::new(SlotUses::new(buffers, queue, two_queues)),
            bits,
            epoch: std::sync::atomic::AtomicU64::new(0),
        })
    }
    fn create(
        device: &Arc<Device>,
        capacity: u32,
        family: u32,
    ) -> Result<(vk::CommandPool, Vec<vk::CommandBuffer>)> {
        let handle = unsafe {
            device.raw.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(
                        vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER
                            | vk::CommandPoolCreateFlags::TRANSIENT,
                    ),
                None,
            )?
        };
        let buffers = match unsafe {
            device.raw.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(handle)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(capacity),
            )
        } {
            Ok(buffers) => buffers,
            Err(error) => {
                unsafe {
                    device.raw.destroy_command_pool(handle, None);
                }
                return Err(error.into());
            }
        };
        Ok((handle, buffers))
    }
    /// The oldest submitted slot, its lease generation and its use.
    fn oldest_submitted(slots: &[CommandSlot]) -> Option<(usize, u64, Arc<CommandBufferUse>)> {
        slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                if let CommandState::Submitted(owner) = &slot.state {
                    Some((index, slot.generation, owner.clone()))
                } else {
                    None
                }
            })
            .min_by_key(|(_, generation, _)| *generation)
    }
    /// Waits for the submission `generation` of `slot`, which `owner` uses, and frees the slot
    /// with everything its commands retain. The wait holds no lock.
    fn finish_slot(&self, slot: usize, generation: u64, owner: &CommandBufferUse) -> Result<()> {
        owner.submitted_fence().wait()?;
        let mut state = self.uses.state.lock().unwrap();
        let slots = &mut state.slots;
        if slots[slot].generation == generation {
            let retired = std::mem::replace(&mut slots[slot].state, CommandState::Idle);
            // SAFETY: The same generation is completed and retired under
            // the pool lock; no recording hook can still be published.
            unsafe {
                owner.release_dependants();
            }
            drop(state);
            drop(retired);
        }
        Ok(())
    }
    /// Waits for every submitted command buffer and frees what its commands retain. A slot
    /// whose result owner is gone otherwise keeps them until it is rented again.
    pub(crate) fn finish_submitted(&self) -> Result<()> {
        loop {
            let oldest = Self::oldest_submitted(&self.uses.state.lock().unwrap().slots);
            let Some((slot, generation, owner)) = oldest else {
                return Ok(());
            };
            self.finish_slot(slot, generation, &owner)?;
        }
    }
}
impl Drop for CommandPool {
    fn drop(&mut self) {
        // Every recording/release lease owns CommandPool, so none remains at
        // this exclusive destructor. Other SlotUses owners only read slot state.
        let slots = {
            let mut state = self.uses.state.lock().unwrap();
            state.closed = true;
            state.slots.as_ptr()
        };
        for index in 0..self.uses.len() {
            // SAFETY: The slot vector never resizes after construction. No lease
            // can mutate its state now; fence readers only read under the lock.
            // This immutable borrow ends before this destructor changes the slot.
            let slot = unsafe { &*slots.add(index) };
            if let CommandState::Submitted(owner) = &slot.state {
                complete_before_drop(|| {
                    let fence = owner.submitted_fence();
                    if fence.failed_before_submit() {
                        Ok(())
                    } else {
                        fence.wait()
                    }
                });
            } else {
                continue;
            }
            let retired = {
                let mut state = self.uses.state.lock().unwrap();
                let retired = std::mem::replace(&mut state.slots[index].state, CommandState::Idle);
                if let CommandState::Submitted(owner) = &retired {
                    // SAFETY: Recording ended; native completion or terminal
                    // handling precedes resource release, serialized with readers.
                    unsafe {
                        owner.release_dependants();
                    }
                }
                retired
            };
            // Token/fence destruction is outside the pool lock. The submitted
            // slot remained visible to concurrent fence lookups throughout wait.
            drop(retired);
        }
        // SAFETY: All leases/native users ended and dependants dropped first.
        unsafe {
            self.device.raw.destroy_command_pool(self.handle, None);
        }
    }
}
/// The use of one leased command buffer slot, released when the last
/// owner drops it.
pub(crate) struct CommandBufferUse {
    uses: Arc<SlotUses>,
    bits: Arc<crate::device::OwnershipBits>,
    slot: usize,
    generation: u64,
    fence: std::sync::OnceLock<Arc<Fence>>,
    /// The value of the other queue's timeline that this recording's
    /// submission waits for, zero for none. A use of a resource raises it
    /// when the other queue's unfinished submission has a conflicting use.
    /// Only recordings of the render thread's pools, which have a queue
    /// timeline, raise it; it is atomic because the use token is shared.
    other_queue_value: std::sync::atomic::AtomicU64,
    /// Recordings of the other side, background for a compute recording and
    /// compute for a background one, that met this recording on an image
    /// while one of the two had no fence (`graphics::image_queue_uses`). Its
    /// submission waits for those that have a fence by then.
    unordered: std::sync::Mutex<Vec<std::sync::Weak<CommandBufferUse>>>,
    dependants: std::cell::UnsafeCell<Vec<Box<dyn Send>>>,
}
// SAFETY: Only the !Send recording resource owner appends dependants, before
// releasing its lease. Retirement takes them under the pool ownership
// boundary after recording ends. Other token users inspect immutable identity,
// OnceLock fence or atomic liveness; they never access this cell.
unsafe impl Sync for CommandBufferUse {}
impl CommandBufferUse {
    pub(crate) fn fence(&self) -> Option<Arc<Fence>> {
        self.fence.get().cloned()
    }
    /// The queue timeline value the submission signals, zero without a
    /// timeline; none before submission.
    pub(crate) fn submitted_value(&self) -> Option<u64> {
        self.fence
            .get()
            .map(|fence| fence.timeline().map_or(0, |(_, value)| value))
    }
    /// `CommandState::Submitted` is installed only after this fence is set.
    fn submitted_fence(&self) -> &Fence {
        self.fence.get().expect("submitted command buffer fence")
    }
    pub(crate) fn slot_uses(&self) -> &Arc<SlotUses> {
        &self.uses
    }
    /// The queue the recording is submitted to.
    pub(crate) fn queue(&self) -> crate::GpuQueue {
        self.uses.queue().unwrap_or(crate::GpuQueue::Graphics)
    }
    /// Makes the submission wait for `value` on the other queue's timeline.
    pub(crate) fn follow_other_queue(&self, value: u64) {
        self.other_queue_value
            .fetch_max(value, std::sync::atomic::Ordering::Relaxed);
    }
    pub(crate) fn other_queue_value(&self) -> u64 {
        self.other_queue_value
            .load(std::sync::atomic::Ordering::Relaxed)
    }
    /// Whether `other` refers to this use.
    pub(crate) fn is(&self, other: &std::sync::Weak<CommandBufferUse>) -> bool {
        std::ptr::eq(other.as_ptr(), self)
    }
    /// Makes this recording's submission wait for `other` if that recording
    /// is submitted and unfinished by then.
    pub(crate) fn follow_at_submission(&self, other: &Arc<CommandBufferUse>) {
        let mut unordered = self.unordered.lock().unwrap();
        if !unordered.iter().any(|recorded| other.is(recorded)) {
            unordered.push(Arc::downgrade(other));
        }
    }
    /// Waits for the submitted, unfinished recordings that
    /// [`Self::follow_at_submission`] gave this recording.
    pub(crate) fn wait_at_submission(&self) -> Result<()> {
        let unordered = std::mem::take(&mut *self.unordered.lock().unwrap());
        for other in unordered {
            if let Some(fence) = other.upgrade().and_then(|other| other.fence())
                && !fence.ready()?
            {
                fence.wait()?;
            }
        }
        Ok(())
    }
    pub(crate) fn slot(&self) -> usize {
        self.slot
    }
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
    /// The ownership bit assigned to this slot.
    pub(crate) fn ownership(&self) -> u32 {
        self.bits.bit(self.slot)
    }
    /// The run the slot's bit belongs to, held by the lists that carry the
    /// bit until they clear it.
    pub(crate) fn ownership_bits(&self) -> &Arc<crate::device::OwnershipBits> {
        &self.bits
    }
    /// Retains a dependency on the recording lease.
    ///
    /// # Safety
    /// The recording thread still owns the lease. No retirement/release or
    /// other dependant mutation may run concurrently; all hooks precede release.
    pub(crate) unsafe fn retain_until_release(&self, dependants: Box<dyn Send>) {
        // SAFETY: The recording owner excludes retirement and other mutation.
        unsafe {
            (&mut *self.dependants.get()).push(dependants);
        }
    }
    /// # Safety
    /// Recording/dependant publication ended; the pool's release owner excludes
    /// another release. Drop these before making the slot available to rent.
    unsafe fn release_dependants(&self) {
        // SAFETY: The caller holds the unique release phase for this generation.
        unsafe {
            (&mut *self.dependants.get()).clear();
        }
    }
}
impl Drop for CommandBufferUse {
    fn drop(&mut self) {
        // A later lease of the slot, after this use's fence, keeps its own
        // generation and fence; only this use's are cleared.
        if let Err(later) = self.uses.live[self.slot].compare_exchange(
            self.generation,
            0,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Relaxed,
        ) {
            debug_assert!(later == 0 || later > self.generation);
        }
    }
}
#[cfg(test)]
impl Default for CommandBufferUse {
    /// The use of the one slot of a pool of its own.
    fn default() -> Self {
        let uses = Arc::new(SlotUses::new(vec![vk::CommandBuffer::null()], None, false));
        uses.live[0].store(1, std::sync::atomic::Ordering::Release);
        let space = Arc::new(crate::device::OwnershipSpace::default());
        Self {
            uses,
            bits: Arc::new(space.take(1).unwrap()),
            slot: 0,
            generation: 1,
            fence: std::sync::OnceLock::new(),
            other_queue_value: Default::default(),
            unordered: Default::default(),
            dependants: Default::default(),
        }
    }
}
/// A command buffer lease while it records. Vulkan requires externally
/// synchronized reset and recording. A pool is reached through its queue,
/// which is not `Sync`, and this recording lease is neither `Send` nor `Sync`.
/// Open recordings therefore stay on the thread that rented them, while pool
/// locking serializes slot rental and return with submission retirement.
pub(crate) struct Commands {
    pub buffers: [vk::CommandBuffer; 2],
    lease: CommandLease,
    _thread: std::marker::PhantomData<*const ()>,
}
/// The slots of a lease, released when it drops. A submission retains it until
/// its fence completes on any thread; it records nothing.
pub(crate) struct CommandLease {
    use_token: Arc<CommandBufferUse>,
    pool: Arc<CommandPool>,
    slots: [usize; 2],
    generations: [u64; 2],
    count: usize,
}
impl Commands {
    pub fn new(queue: &crate::Queue, count: u32) -> Result<Self> {
        Self::rent(queue.command_pool()?, count)
    }
    pub(crate) fn light(device: &Arc<Device>) -> Result<Self> {
        Self::rent(Arc::new(CommandPool::new(device.clone(), 2)?), 2)
    }
    /// Waits for the oldest submitted slot when none is idle. The wait holds no lock.
    pub(crate) fn rent(pool: Arc<CommandPool>, count: u32) -> Result<Self> {
        if !(1..=2).contains(&count) {
            return Err(Error::Unsupported("command buffer lease count"));
        }
        loop {
            let mut state = pool.uses.state.lock().unwrap();
            let slots = &mut state.slots;
            let mut indexes = [0; 2];
            let mut found = 0;
            for (index, slot) in slots.iter().enumerate() {
                if matches!(slot.state, CommandState::Idle) {
                    indexes[found] = index;
                    found += 1;
                    if found == count as usize {
                        break;
                    }
                }
            }
            if found == count as usize {
                let mut buffers = [vk::CommandBuffer::null(); 2];
                let mut generations = [0; 2];
                for i in 0..found {
                    let slot = &slots[indexes[i]];
                    // SAFETY: An idle slot has no pending native use, and the
                    // pool is used only by this thread (see `Commands`).
                    unsafe {
                        pool.device.raw.reset_command_buffer(
                            slot.buffer,
                            vk::CommandBufferResetFlags::empty(),
                        )?;
                    }
                    buffers[i] = slot.buffer;
                }
                for i in 0..found {
                    let slot = &mut slots[indexes[i]];
                    slot.generation = pool
                        .epoch
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                        + 1;
                    slot.state = CommandState::Recording;
                    generations[i] = slot.generation;
                }
                drop(state);
                pool.uses.live[indexes[0]]
                    .store(generations[0], std::sync::atomic::Ordering::Release);
                return Ok(Self {
                    buffers,
                    lease: CommandLease {
                        use_token: Arc::new(CommandBufferUse {
                            uses: pool.uses.clone(),
                            bits: pool.bits.clone(),
                            slot: indexes[0],
                            generation: generations[0],
                            fence: std::sync::OnceLock::new(),
                            other_queue_value: Default::default(),
                            unordered: Default::default(),
                            dependants: Default::default(),
                        }),
                        pool,
                        slots: indexes,
                        generations,
                        count: found,
                    },
                    _thread: std::marker::PhantomData,
                });
            }
            let oldest = CommandPool::oldest_submitted(slots);
            drop(state);
            let (slot, generation, owner) =
                oldest.ok_or(Error::Unsupported("all command buffers are recording"))?;
            pool.finish_slot(slot, generation, &owner)?;
        }
    }
    pub(crate) fn use_token(&self) -> Arc<CommandBufferUse> {
        self.lease.use_token.clone()
    }
    /// The use of the main command buffer, borrowed.
    pub(crate) fn command_use(&self) -> &Arc<CommandBufferUse> {
        &self.lease.use_token
    }
    /// The other queue's timeline value the submission waits for.
    pub(crate) fn other_queue_value(&self) -> u64 {
        self.lease.use_token.other_queue_value()
    }
    /// The pool, slot and lease generation of the main command buffer. A
    /// slot is leased anew only after its previous submission completed.
    pub(crate) fn slot(&self) -> (&Arc<CommandPool>, usize, u64) {
        let lease = &self.lease;
        (&lease.pool, lease.slots[0], lease.generations[0])
    }
    /// A second lease of the same pool, recorded beside this one.
    pub(crate) fn companion(&self) -> Result<Self> {
        Self::rent(self.lease.pool.clone(), 1)
    }
    pub fn submitted(&self, fence: Arc<Fence>) {
        self.lease.submitted(fence);
    }
    /// The slots, once nothing more is recorded.
    pub(crate) fn into_lease(self) -> CommandLease {
        self.lease
    }
}
impl CommandLease {
    /// The other queue's timeline value the submission waits for.
    #[cfg_attr(
        feature = "fault-injection",
        expect(dead_code, reason = "fault injection keeps one queue")
    )]
    pub(crate) fn other_queue_value(&self) -> u64 {
        self.use_token.other_queue_value()
    }
    /// Waits, before submission, for the recordings of the other side that
    /// met this recording on an image while one of the two had no fence and
    /// that are submitted by now (`graphics::image_queue_uses`).
    pub(crate) fn wait_at_submission(&self) -> Result<()> {
        self.use_token.wait_at_submission()
    }
    /// Returns a submitted lease to its pool's fence-based retirement.
    ///
    /// # Safety
    /// Submission has installed its fence in every leased slot and all native
    /// dependencies have been attached to the slots' release hooks. The pool
    /// retains those slots until completion or terminal device handling.
    pub(crate) unsafe fn return_submitted(self) {
        // The submitted slots already own this token. Consume the lease's
        // owners without running the recording-release path at all.
        let lease = std::mem::ManuallyDrop::new(self);
        // SAFETY: Both owned Arc fields are moved once; ManuallyDrop prevents
        // the consumed lease from releasing slots or dropping either again.
        unsafe {
            drop(std::ptr::read(&lease.use_token));
            drop(std::ptr::read(&lease.pool));
        }
    }
    pub(crate) fn submitted(&self, fence: Arc<Fence>) {
        assert!(self.use_token.fence.set(fence.clone()).is_ok());
        let mut state = self.pool.uses.state.lock().unwrap();
        let slots = &mut state.slots;
        for i in 0..self.count {
            let slot = &mut slots[self.slots[i]];
            assert_eq!(slot.generation, self.generations[i]);
            slot.state = CommandState::Submitted(self.use_token.clone());
        }
    }
}
impl Drop for CommandLease {
    fn drop(&mut self) {
        let mut released = [false; 2];
        let mut retired = [CommandState::Idle, CommandState::Idle];
        let mut state = self.pool.uses.state.lock().unwrap();
        let slots = &mut state.slots;
        for i in 0..self.count {
            let slot = &mut slots[self.slots[i]];
            if slot.generation == self.generations[i] {
                retired[i] = std::mem::replace(&mut slot.state, CommandState::Idle);
                released[i] = true;
            }
        }
        if released.iter().any(|released| *released) {
            // SAFETY: The lease's matching generation has left recording/submission;
            // this lock serializes release and resources drop before reuse.
            unsafe {
                self.use_token.release_dependants();
            }
        }
        drop(state);
        drop(retired);
    }
}

/// Idle fences kept for reuse. The capacity is reserved up front so returning a
/// fence on completion does not allocate.
const IDLE_FENCES: usize = 16;
pub(crate) struct FencePool {
    device: Arc<Device>,
    idle: std::sync::Mutex<Vec<vk::Fence>>,
}
impl FencePool {
    pub(crate) fn new(device: Arc<Device>) -> Self {
        Self {
            device,
            idle: std::sync::Mutex::new(Vec::with_capacity(IDLE_FENCES)),
        }
    }
}
impl Drop for FencePool {
    fn drop(&mut self) {
        for fence in self.idle.get_mut().unwrap().drain(..) {
            unsafe {
                self.device.raw.destroy_fence(fence, None);
            }
        }
    }
}

pub(crate) struct Fence {
    purpose: FencePurpose,
    device: Arc<Device>,
    pub handle: vk::Fence,
    pool: Option<Arc<FencePool>>,
    submission: std::sync::OnceLock<Arc<crate::async_submit::SubmissionStatus>>,
    /// The queue and the value its submission signals on the queue's
    /// timeline, with a compute queue for side channels.
    timeline: std::sync::OnceLock<(crate::GpuQueue, u64)>,
}
impl Fence {
    pub fn new(device: Arc<Device>, signaled: bool, purpose: FencePurpose) -> Result<Self> {
        let flags = if signaled {
            vk::FenceCreateFlags::SIGNALED
        } else {
            vk::FenceCreateFlags::empty()
        };
        let handle = unsafe {
            device
                .raw
                .create_fence(&vk::FenceCreateInfo::default().flags(flags), None)
        }?;
        Ok(Self {
            device,
            handle,
            purpose,
            pool: None,
            submission: std::sync::OnceLock::new(),
            timeline: std::sync::OnceLock::new(),
        })
    }
    pub fn pooled(queue: &crate::Queue, purpose: FencePurpose) -> Result<Self> {
        let cached = queue.fences.idle.lock().unwrap().pop();
        let mut fence = if let Some(handle) = cached {
            let fence = Self {
                purpose,
                device: queue.device.clone(),
                handle,
                pool: Some(queue.fences.clone()),
                submission: std::sync::OnceLock::new(),
                timeline: std::sync::OnceLock::new(),
            };
            fence.reset()?;
            fence
        } else {
            Self::new(queue.device.clone(), false, purpose)?
        };
        fence.pool = Some(queue.fences.clone());
        Ok(fence)
    }
    pub(crate) fn set_submission(&self, status: Arc<crate::async_submit::SubmissionStatus>) {
        assert!(
            self.submission.set(status).is_ok(),
            "fence submitted twice without recycling"
        );
    }
    pub(crate) fn set_timeline(&self, queue: crate::GpuQueue, value: u64) {
        assert!(self.timeline.set((queue, value)).is_ok());
    }
    pub(crate) fn timeline(&self) -> Option<(crate::GpuQueue, u64)> {
        self.timeline.get().copied()
    }
    pub(crate) fn failed_before_submit(&self) -> bool {
        self.submission
            .get()
            .is_some_and(|status| status.failed_before_submit())
    }
    pub(crate) fn wait_native(&self) -> std::result::Result<(), vk::Result> {
        unsafe {
            self.device
                .raw
                .wait_for_fences(&[self.handle], true, u64::MAX)
        }
    }
    pub fn wait(&self) -> Result<()> {
        if let Some(status) = self.submission.get() {
            status.wait_submitted()?;
        }
        #[cfg(feature = "fault-injection")]
        if let Some(point) = match self.purpose {
            FencePurpose::Upload => Some(crate::fault::FaultPoint::UploadWait),
            FencePurpose::Render => Some(crate::fault::FaultPoint::RenderWait),
            FencePurpose::Present => Some(crate::fault::FaultPoint::PresentWait),
            FencePurpose::Compute => None,
        } {
            crate::fault::check(point)?;
        }
        let _ = self.purpose;
        unsafe {
            self.device
                .raw
                .wait_for_fences(&[self.handle], true, u64::MAX)
        }?;
        self.completed_natively();
        Ok(())
    }
    pub fn wait_timeout(&self, timeout: std::time::Duration) -> Result<bool> {
        let start = std::time::Instant::now();
        if let Some(status) = self.submission.get()
            && !status.wait_submitted_timeout(timeout)?
        {
            return Ok(false);
        }
        let timeout = timeout.saturating_sub(start.elapsed());
        let timeout = timeout.as_nanos().min(u128::from(u64::MAX)) as u64;
        match unsafe {
            self.device
                .raw
                .wait_for_fences(&[self.handle], true, timeout)
        } {
            Ok(()) => {
                self.completed_natively();
                Ok(true)
            }
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }
    /// Does nothing for a fence the async submitter neither submitted nor
    /// watches.
    fn completed_natively(&self) {
        if let Some(status) = self.submission.get() {
            status.completed_natively();
        }
    }
    pub fn ready(&self) -> Result<bool> {
        #[cfg(feature = "fault-injection")]
        if matches!(self.purpose, FencePurpose::Render)
            && crate::fault::take(crate::fault::FaultPoint::RenderNotReady)
        {
            return Ok(false);
        }
        if let Some(status) = self.submission.get() {
            return status.ready();
        }
        unsafe { self.device.raw.get_fence_status(self.handle) }.map_err(Into::into)
    }
    pub fn reset(&self) -> Result<()> {
        assert!(
            self.submission.get().is_none(),
            "async fence reset before recycling"
        );
        unsafe { self.device.raw.reset_fences(&[self.handle]) }.map_err(Into::into)
    }
}
impl Drop for Fence {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            let mut idle = pool.idle.lock().unwrap();
            if idle.len() < IDLE_FENCES {
                idle.push(self.handle);
                return;
            }
        }
        unsafe {
            self.device.raw.destroy_fence(self.handle, None);
        }
    }
}

pub(crate) struct Semaphore {
    device: Arc<Device>,
    pub handle: vk::Semaphore,
}
impl Semaphore {
    pub fn new(device: Arc<Device>) -> Result<Self> {
        let handle = unsafe {
            device
                .raw
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }?;
        Ok(Self { device, handle })
    }
}
impl Drop for Semaphore {
    fn drop(&mut self) {
        unsafe {
            self.device.raw.destroy_semaphore(self.handle, None);
        }
    }
}

pub(crate) fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}
pub(crate) fn color_layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1)
}
#[expect(
    clippy::too_many_arguments,
    reason = "the Vulkan barrier specifies paired layouts, pipeline stages and access masks for one image"
)]
pub(crate) unsafe fn barrier(
    device: &ash::Device,
    command: vk::CommandBuffer,
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src: vk::PipelineStageFlags,
    dst: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) {
    unsafe {
        device.cmd_pipeline_barrier(
            command,
            src,
            dst,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(color_range())
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)],
        );
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    /// Concurrent CPU reads and writes complete; after joining, the last write is visible.
    #[test]
    #[ignore = "requires native Vulkan buffers and Khronos validation"]
    fn overlapping_cpu_copies_of_a_mapping_do_not_fail() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let buffer = Buffer::new(device.clone(), 4096, vk::BufferUsageFlags::TRANSFER_SRC).unwrap();
        buffer.write_at(3, &[7; 64]).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for value in 0..64u8 {
                    buffer.write_at(0, &[value; 4096]).unwrap();
                }
            });
            let mut output = [0; 4096];
            for _ in 0..64 {
                buffer.read_range_into(0, &mut output).unwrap();
            }
        });
        let mut output = [0; 4096];
        buffer.read_range_into(0, &mut output).unwrap();
        assert!(output.iter().all(|byte| *byte == 63));
        drop((buffer, queue, device, instance));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[cfg(feature = "fault-injection")]
    #[ignore = "requires Vulkan shader objects and Khronos validation"]
    fn bounded_command_slots_wait_without_owner_locks() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let gate = crate::fault::SubmissionGate::new(device.clone(), Arc::default()).unwrap();
        gate.arm();
        let mut owned = Vec::new();
        let mut fences = Vec::new();
        for _ in 0..16 {
            let commands = Commands::new(&queue, 1).unwrap();
            let fence = Arc::new(Fence::pooled(&queue, FencePurpose::Render).unwrap());
            unsafe {
                device
                    .raw
                    .begin_command_buffer(
                        commands.buffers[0],
                        &vk::CommandBufferBeginInfo::default(),
                    )
                    .unwrap();
                device.raw.end_command_buffer(commands.buffers[0]).unwrap();
                crate::fault::submit(
                    &queue,
                    &vk::SubmitInfo::default().command_buffers(&commands.buffers[..1]),
                    fence.handle,
                )
                .unwrap();
            }
            commands.submitted(fence.clone());
            owned.push(commands);
            fences.push(fence);
        }
        let pool = owned[0].lease.pool.clone();
        let first = owned[0].buffers[0];
        let mut owned: Vec<_> = owned.into_iter().map(Commands::into_lease).collect();
        assert_eq!(pool.uses.state.lock().unwrap().slots.len(), 16);
        // The rent waits for the oldest slot's fence, which the gate holds;
        // meanwhile another thread finds the slot lock free.
        let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let checker = std::thread::spawn({
            let (pool, released) = (pool.clone(), released.clone());
            move || {
                std::thread::sleep(std::time::Duration::from_millis(20));
                let unlocked = pool.uses.state.try_lock().is_ok();
                released.store(true, std::sync::atomic::Ordering::Release);
                gate.release();
                (unlocked, gate)
            }
        });
        let lease = Commands::new(&queue, 1).unwrap();
        assert!(released.load(std::sync::atomic::Ordering::Acquire));
        let (unlocked, gate) = checker.join().unwrap();
        assert!(unlocked, "saturation held the slot lock while waiting");
        let buffer = lease.buffers[0];
        let reused = lease.into_lease();
        assert_eq!(buffer, first);
        drop(owned.remove(0));
        assert!(matches!(
            pool.uses.state.lock().unwrap().slots[reused.slots[0]].state,
            CommandState::Recording
        ));
        for fence in &fences {
            fence.wait().unwrap();
        }
        drop(owned);
        drop(reused);
        assert_eq!(pool.uses.state.lock().unwrap().slots.len(), 16);
        assert!(
            pool.uses
                .state
                .lock()
                .unwrap()
                .slots
                .iter()
                .all(|slot| matches!(slot.state, CommandState::Idle))
        );
        let light = Commands::light(&device).unwrap();
        assert_eq!(light.lease.pool.uses.state.lock().unwrap().slots.len(), 2);
        drop((light, fences, pool, gate, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn a_slot_drops_what_its_leases_retain_when_it_is_released() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let (device, queue) = Device::headless(&instance).unwrap();
        let held = Arc::new(());
        let commands = Commands::new(&queue, 1).unwrap();
        // SAFETY: This is the still-held native recording lease.
        unsafe {
            commands
                .command_use()
                .retain_until_release(Box::new(held.clone()));
        }
        let token = commands.use_token();
        drop(commands);
        assert_eq!(Arc::strong_count(&held), 1);
        let again = Commands::new(&queue, 1).unwrap();
        assert_eq!(again.slot().1, token.slot());
        drop(again);
        drop(queue);
        let next = device.ownership_bits.take(16).unwrap();
        assert!(next.bit(0) > token.ownership());
        drop(next);
        drop(token);
        assert_eq!(device.ownership_bits.take(16).unwrap().bit(0), 0);
    }

    #[test]
    #[ignore = "requires Vulkan shader objects and Khronos validation"]
    fn native_resources_recycle_only_after_the_last_lease() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let commands = Commands::new(&queue, 1).unwrap();
        let first = commands.buffers[0];
        let other = Commands::new(&queue, 1).unwrap();
        assert_ne!(first, other.buffers[0]);
        assert!(Arc::ptr_eq(&commands.lease.pool, &other.lease.pool));
        let fence = Arc::new(Fence::pooled(&queue, FencePurpose::Render).unwrap());
        let observer = fence.clone();
        let handle = fence.handle;
        unsafe {
            device
                .raw
                .begin_command_buffer(first, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            device.raw.end_command_buffer(first).unwrap();
            device
                .raw
                .queue_submit(
                    *queue.lock(),
                    &[vk::SubmitInfo::default().command_buffers(&[first])],
                    handle,
                )
                .unwrap();
        }
        commands.submitted(fence.clone());
        fence.wait().unwrap();
        drop(commands);
        let commands = Commands::new(&queue, 1).unwrap();
        assert_eq!(first, commands.buffers[0]);
        drop(fence);
        let other_fence = Fence::pooled(&queue, FencePurpose::Render).unwrap();
        assert_ne!(handle, other_fence.handle);
        assert!(observer.ready().unwrap());
        drop(observer);
        let recycled = Fence::pooled(&queue, FencePurpose::Render).unwrap();
        assert_eq!(handle, recycled.handle);
        assert!(!recycled.ready().unwrap());
        drop((commands, other, other_fence, recycled, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
