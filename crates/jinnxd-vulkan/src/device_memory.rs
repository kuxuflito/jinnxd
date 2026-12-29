use crate::{Device, Error, Result, mapped_memory::Growth};
use ash::vk;
use std::sync::{Arc, atomic::Ordering};

/// Regular allocator block reservations across buffer and image domains.
/// Imported host payloads and driver-owned swapchain storage are separate owners.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceMemoryStats {
    pub blocks: u64,
    pub physical_bytes: u64,
    pub device_local_bytes: u64,
}

/// A memory block larger than its heap; buffer class loops fall back on it.
pub(crate) const HEAP_REFUSAL: &str = "native memory block exceeds heap";

/// One native memory owner. Ranges and resource bindings remain with their
/// callers; this owner provides teardown and allocator-wide heap accounting.
pub(crate) struct MemoryBlock {
    pub(crate) device: Arc<Device>,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) size: u64,
    pub(crate) mapped: Option<usize>,
    local_heap: bool,
    /// Whether the block counts against the kernel driver's limit on the processor's memory
    /// the GPU maps (`Device::mapped_memory`).
    under_mapped_limit: bool,
}
impl MemoryBlock {
    /// Allocates and, where `map` asks, maps the memory `info` describes. `growth` says what a
    /// refusal under the kernel driver's limit on the processor's memory the GPU maps means.
    pub(crate) fn new(
        device: Arc<Device>,
        info: &vk::MemoryAllocateInfo<'_>,
        map: bool,
        growth: Growth,
    ) -> Result<Self> {
        let size = info.allocation_size;
        if size == 0 || info.memory_type_index >= device.memory.memory_type_count {
            return Err(Error::Unsupported("native memory block extent/type"));
        }
        let ty = device.memory.memory_types[info.memory_type_index as usize];
        let heap = device.memory.memory_heaps[ty.heap_index as usize];
        #[cfg(feature = "fault-injection")]
        let too_small = crate::fault::take(crate::fault::FaultPoint::HeapTooSmall);
        #[cfg(not(feature = "fault-injection"))]
        let too_small = false;
        if size > heap.size || too_small {
            // Buffer allocation callers retry with the previous memory class.
            return Err(Error::Unsupported(HEAP_REFUSAL));
        }
        if map
            && (!ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                || usize::try_from(size).is_err())
        {
            return Err(Error::Unsupported("native memory block mapping"));
        }
        let local_heap = heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let mapped_limit = device.mapped_memory().filter(|_| !local_heap);
        if let Some(limit) = mapped_limit {
            limit.grow(size, growth)?;
        }
        let under_mapped_limit = mapped_limit.is_some();
        device
            .physical_memory_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_add(size)
            })
            .map_err(|_| {
                if let Some(limit) = mapped_limit {
                    limit.shrink(size);
                }
                Error::Unsupported("native physical memory accounting overflow")
            })?;
        if local_heap
            && device
                .local_memory_bytes
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                    current.checked_add(size)
                })
                .is_err()
        {
            device
                .physical_memory_bytes
                .fetch_sub(size, Ordering::AcqRel);
            return Err(Error::Unsupported(
                "native local memory accounting overflow",
            ));
        }
        device.memory_blocks.fetch_add(1, Ordering::AcqRel);
        let mut owner = Self {
            device,
            memory: vk::DeviceMemory::null(),
            size,
            mapped: None,
            local_heap,
            under_mapped_limit,
        };
        #[cfg(feature = "fault-injection")]
        crate::fault::check(crate::fault::FaultPoint::MemoryAllocate)?;
        owner.memory = unsafe { owner.device.raw.allocate_memory(info, None) }?;
        if map {
            #[cfg(feature = "fault-injection")]
            crate::fault::check(crate::fault::FaultPoint::MemoryMap)?;
            let pointer = unsafe {
                owner
                    .device
                    .raw
                    .map_memory(owner.memory, 0, size, vk::MemoryMapFlags::empty())
            }? as usize;
            owner.mapped = Some(pointer);
            if pointer == 0 {
                return Err(Error::Unsupported("native memory null mapped address"));
            }
            pointer
                .checked_add(size as usize)
                .ok_or(Error::Unsupported("native memory mapped address overflow"))?;
        }
        Ok(owner)
    }
    pub(crate) fn is_device_local(&self) -> bool {
        self.local_heap
    }
}
impl Drop for MemoryBlock {
    fn drop(&mut self) {
        unsafe {
            if self.mapped.is_some() {
                self.device.raw.unmap_memory(self.memory);
            }
            if self.memory != vk::DeviceMemory::null() {
                self.device.raw.free_memory(self.memory, None);
            }
        }
        self.device.memory_blocks.fetch_sub(1, Ordering::AcqRel);
        self.device
            .physical_memory_bytes
            .fetch_sub(self.size, Ordering::AcqRel);
        if self.local_heap {
            self.device
                .local_memory_bytes
                .fetch_sub(self.size, Ordering::AcqRel);
        }
        if self.under_mapped_limit
            && let Some(limit) = self.device.mapped_memory()
        {
            limit.shrink(self.size);
        }
    }
}
