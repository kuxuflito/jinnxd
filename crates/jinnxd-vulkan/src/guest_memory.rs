//! Guest DRAM imported into Vulkan by page ranges, so shaders reach it
//! through device addresses without a copy.
use crate::{Device, Error, Result, mapped_memory::Growth};
use ash::vk;
use jinnxd_memory::{ComposedPages, GuestBacking};
use std::ops::Range;
use std::sync::atomic::Ordering;

mod capture;
pub(crate) mod segments;
pub(crate) mod sparse_buffers;
pub(crate) use capture::capture_usage;
#[cfg(target_os = "linux")]
mod udmabuf;

/// The most bytes one import covers: udmabuf's default `size_limit_mb`.
pub const GUEST_IMPORT_MAX_BYTES: u64 = 64 << 20;
/// The most ranges one import of several backings covers: udmabuf's default
/// `list_limit` for a dma-buf, and the same bound for the views a host-pointer
/// import composes.
pub const GUEST_IMPORT_MAX_RANGES: usize = 1024;
/// The guest page size, the alignment of a dma-buf import's ranges.
const PAGE_BYTES: u64 = 1 << 12;

/// The usage of a buffer over imported guest memory.
pub(crate) const GUEST_MEMORY_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

/// What a buffer over imported guest memory serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestMemoryUse {
    /// Shader accesses through device addresses and storage bindings, and transfers.
    Addresses,
    /// Those, and vertex, index, uniform, texel buffer and indirect-argument bindings: the memory
    /// of a host driver's memory pools.
    Bindings,
}
impl GuestMemoryUse {
    pub(crate) const fn usage(self) -> vk::BufferUsageFlags {
        match self {
            Self::Addresses => GUEST_MEMORY_USAGE,
            Self::Bindings => vk::BufferUsageFlags::from_raw(
                GUEST_MEMORY_USAGE.as_raw()
                    | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER.as_raw()
                    | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER.as_raw()
                    | vk::BufferUsageFlags::VERTEX_BUFFER.as_raw()
                    | vk::BufferUsageFlags::INDEX_BUFFER.as_raw()
                    | vk::BufferUsageFlags::UNIFORM_BUFFER.as_raw()
                    | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw(),
            ),
        }
    }
}

/// How the device imports guest memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestMemoryImport {
    /// A dma-buf that udmabuf makes of ranges of the DRAM memfd, imported
    /// with `VK_KHR_external_memory_fd` and `VK_EXT_external_memory_dma_buf`.
    /// Linux only; amdgpu imports host pointers of anonymous memory only.
    DmaBuf,
    /// A pointer into the DRAM view, imported with
    /// `VK_EXT_external_memory_host`; `alignment` divides
    /// [`GUEST_IMPORT_MAX_BYTES`].
    HostPointer { alignment: u64 },
}

impl GuestMemoryImport {
    /// The most ranges one import of one backing covers. A host pointer covers
    /// one range here: only the cell imports of address segments compose
    /// several ranges into one view, up to [`GUEST_IMPORT_MAX_RANGES`], so a
    /// device whose segment probe refuses such imports keeps single-range
    /// imports.
    pub fn max_ranges(self) -> usize {
        match self {
            Self::DmaBuf => GUEST_IMPORT_MAX_RANGES,
            Self::HostPointer { .. } => 1,
        }
    }

    /// The alignment of the offset and size of an imported range.
    pub fn alignment(self) -> u64 {
        match self {
            Self::DmaBuf => PAGE_BYTES,
            Self::HostPointer { alignment } => alignment.max(PAGE_BYTES),
        }
    }
}

/// Ranges of guest DRAM backings that one import covers, back to back.
pub struct GuestMemoryPages {
    backings: Vec<GuestBacking>,
    /// Each range's backing, by its index in `backings`, and its bytes there.
    ranges: Vec<(usize, Range<u64>)>,
    size: u64,
}

impl GuestMemoryPages {
    /// The `ranges` of `backing`, which the import lays out back to back in
    /// this order. The pages keep a clone of `backing`, so the memory stays
    /// mapped while an import of them lives.
    ///
    /// # Errors
    /// When there are more ranges than `import` takes from one backing
    /// ([`GuestMemoryImport::max_ranges`]), or as [`Self::of_backings`].
    pub fn new(
        backing: &GuestBacking,
        ranges: Vec<Range<u64>>,
        import: GuestMemoryImport,
    ) -> Result<Self> {
        if ranges.len() > import.max_ranges() {
            return Err(uncoverable());
        }
        let ranges = ranges.into_iter().map(|range| (0, range)).collect();
        Self::of_backings(vec![backing.clone()], ranges, import)
    }

    /// The `ranges` of `backings`, each naming its backing by index, which
    /// the import lays out back to back in this order: a dma-buf list, or
    /// views a host-pointer import composes. The pages keep the backings, so
    /// the memory stays mapped while an import of them lives.
    ///
    /// # Errors
    /// When there are no ranges or more than [`GUEST_IMPORT_MAX_RANGES`], a
    /// range is empty, unaligned to the import's alignment or outside its
    /// backing, or the ranges exceed [`GUEST_IMPORT_MAX_BYTES`].
    pub fn of_backings(
        backings: Vec<GuestBacking>,
        ranges: Vec<(usize, Range<u64>)>,
        import: GuestMemoryImport,
    ) -> Result<Self> {
        let alignment = import.alignment();
        let fits = |(backing, range): &(usize, Range<u64>)| {
            range.start < range.end
                && range.start.is_multiple_of(alignment)
                && range.end.is_multiple_of(alignment)
                && backings
                    .get(*backing)
                    .is_some_and(|backing| range.end <= backing.size() as u64)
        };
        let size = ranges
            .iter()
            .map(|(_, range)| range.end - range.start)
            .sum();
        if ranges.is_empty()
            || ranges.len() > GUEST_IMPORT_MAX_RANGES
            || !ranges.iter().all(fits)
            || size > GUEST_IMPORT_MAX_BYTES
        {
            return Err(uncoverable());
        }
        Ok(Self {
            backings,
            ranges,
            size,
        })
    }

    /// The bytes the ranges cover together.
    pub fn size(&self) -> u64 {
        self.size
    }
}

fn uncoverable() -> Error {
    Error::Unsupported("guest memory ranges that one import cannot cover")
}

/// The device functions of the device's guest memory import.
pub(crate) enum GuestImportApi {
    #[cfg(target_os = "linux")]
    DmaBuf(ash::khr::external_memory_fd::Device),
    HostPointer(ash::ext::external_memory_host::Device),
}

impl GuestImportApi {
    pub(crate) fn new(
        import: GuestMemoryImport,
        instance: &ash::Instance,
        device: &ash::Device,
    ) -> Self {
        match import {
            #[cfg(target_os = "linux")]
            GuestMemoryImport::DmaBuf => {
                Self::DmaBuf(ash::khr::external_memory_fd::Device::new(instance, device))
            }
            #[cfg(not(target_os = "linux"))]
            GuestMemoryImport::DmaBuf => {
                unreachable!("selection offers dma-buf imports on Linux only")
            }
            GuestMemoryImport::HostPointer { .. } => Self::HostPointer(
                ash::ext::external_memory_host::Device::new(instance, device),
            ),
        }
    }

    /// Whether segment units bind imports of this kind. A unit's import mixes
    /// process pages with zero pages: a dma-buf list holds them, and on
    /// Windows a host pointer into a view composed of them. On Linux such a
    /// view takes up to [`GUEST_IMPORT_MAX_RANGES`] mappings per cell, which
    /// count against `vm.max_map_count`, so Linux host pointers stay out.
    pub(crate) fn binds_segment_units(&self) -> bool {
        match self {
            #[cfg(target_os = "linux")]
            Self::DmaBuf(_) => true,
            Self::HostPointer(_) => cfg!(target_os = "windows"),
        }
    }

    /// The external handle type buffers over imported pages are created with.
    pub(crate) fn handle_type(&self) -> vk::ExternalMemoryHandleTypeFlags {
        match self {
            #[cfg(target_os = "linux")]
            Self::DmaBuf(_) => vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            Self::HostPointer(_) => vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
        }
    }
}

/// Device memory imported from guest memory pages, and the backings and
/// composed view that keep the pages mapped until the memory is freed.
pub(crate) struct ImportedMemory {
    pub(crate) memory: vk::DeviceMemory,
    /// The import's size where its memory type lies in a `DEVICE_LOCAL` heap, else zero: its
    /// part of `Device::imported_local_bytes`.
    local_bytes: u64,
    /// The import's size where the device checks it against the kernel driver's limit on the
    /// processor's memory the GPU maps (`Device::mapped_memory`), else zero.
    mapped_bytes: u64,
    pub(crate) _backings: Vec<GuestBacking>,
    /// Boxed: every buffer has room for an `ImportedMemory`, and only composed
    /// host-pointer imports have a view.
    pub(crate) _composed: Option<Box<ComposedPages>>,
}

impl ImportedMemory {
    /// Frees the memory.
    ///
    /// # Safety
    ///
    /// No resource is bound to the memory and no pending submission uses it.
    pub(crate) unsafe fn free(self, device: &Device) {
        // SAFETY: The caller's contract.
        unsafe { device.raw.free_memory(self.memory, None) };
        device
            .imported_local_bytes
            .fetch_sub(self.local_bytes, Ordering::Relaxed);
        if let Some(limit) = device.mapped_memory() {
            limit.shrink(self.mapped_bytes);
        }
    }
}

/// Imports `pages` as memory with `requirements`: the memory of `dedicated`,
/// a buffer created with the import's handle type that requires its own
/// allocation, or memory of no buffer.
pub(crate) fn import(
    device: &Device,
    api: &GuestImportApi,
    pages: GuestMemoryPages,
    requirements: &vk::MemoryRequirements,
    dedicated: Option<vk::Buffer>,
) -> Result<(ImportedMemory, u32)> {
    if requirements.size > pages.size {
        return Err(Error::Unsupported(
            "a buffer over guest memory pages needs more memory than the pages",
        ));
    }
    // Every imported page counts against the limit, whatever memory type takes it: the pages
    // are the processor's memory.
    let limit = device.mapped_memory();
    if let Some(limit) = limit {
        limit.grow(pages.size, Growth::Required)?;
    }
    let mapped_bytes = limit.map_or(0, |_| pages.size);
    let imported = import_counted(device, api, pages, requirements, dedicated, mapped_bytes);
    if imported.is_err()
        && let Some(limit) = limit
    {
        limit.shrink(mapped_bytes);
    }
    imported
}

/// `import` once the import is counted: `mapped_bytes` under the mapped-memory limit.
fn import_counted(
    device: &Device,
    api: &GuestImportApi,
    pages: GuestMemoryPages,
    requirements: &vk::MemoryRequirements,
    dedicated: Option<vk::Buffer>,
    mapped_bytes: u64,
) -> Result<(ImportedMemory, u32)> {
    let mut dedication = vk::MemoryDedicatedAllocateInfo::default();
    let mut address = crate::resources::device_address_allocation();
    let mut info = vk::MemoryAllocateInfo::default()
        .allocation_size(pages.size)
        .push_next(&mut address);
    if let Some(buffer) = dedicated {
        dedication = dedication.buffer(buffer);
        info = info.push_next(&mut dedication);
    }
    // Marked first: once the import pins the pages, freeing them would leave
    // the device the old ones.
    for (backing, range) in &pages.ranges {
        pages.backings[*backing]
            .mark_imported(range.start, range.end - range.start)
            .map_err(Error::GuestPages)?;
    }
    let (memory, kind, composed) = match api {
        #[cfg(target_os = "linux")]
        GuestImportApi::DmaBuf(api) => {
            let items = pages
                .ranges
                .iter()
                .map(|(backing, range)| (pages.backings[*backing].memfd(), range.clone()));
            let dma_buf = udmabuf::create(items)?;
            let (memory, kind) = udmabuf::import(device, api, dma_buf, info, requirements)?;
            (memory, kind, None)
        }
        GuestImportApi::HostPointer(api) => {
            import_host_pointer(device, api, &pages, info, requirements)?
        }
    };
    let heap = device.memory.memory_types[kind as usize].heap_index;
    let local_bytes = match device.memory.memory_heaps[heap as usize]
        .flags
        .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
    {
        true => pages.size,
        false => 0,
    };
    device
        .imported_local_bytes
        .fetch_add(local_bytes, Ordering::Relaxed);
    Ok((
        ImportedMemory {
            memory,
            local_bytes,
            mapped_bytes,
            _backings: pages.backings,
            _composed: composed.map(Box::new),
        },
        kind,
    ))
}

/// Imports the pages through a host pointer: one range at its place in its
/// backing's view, or several through a view composed of them.
fn import_host_pointer(
    device: &Device,
    api: &ash::ext::external_memory_host::Device,
    pages: &GuestMemoryPages,
    info: vk::MemoryAllocateInfo<'_>,
    requirements: &vk::MemoryRequirements,
) -> Result<(vk::DeviceMemory, u32, Option<ComposedPages>)> {
    let composed = match pages.ranges.as_slice() {
        [_] => None,
        ranges => Some(
            ComposedPages::new(
                pages.size as usize,
                ranges
                    .iter()
                    .map(|(backing, range)| (&pages.backings[*backing], range.clone())),
            )
            .map_err(Error::GuestPages)?,
        ),
    };
    let pointer = match &composed {
        Some(composed) => composed.as_ptr(),
        None => {
            let (backing, range) = &pages.ranges[0];
            // SAFETY: The range lies within its backing's view, checked at the pages'
            // creation, and the pages' backing clone keeps the view mapped.
            unsafe {
                pages.backings[*backing]
                    .host_view()
                    .as_ptr()
                    .add(range.start as usize)
            }
        }
    };
    let crate::DeviceAddresses::Supported {
        import: GuestMemoryImport::HostPointer { alignment },
    } = device.capabilities().device_addresses
    else {
        return Err(Error::Unsupported(
            "a host-pointer import on a device that imports guest memory otherwise",
        ));
    };
    if !(pointer as usize).is_multiple_of(alignment as usize) {
        return Err(Error::Unsupported(
            "guest memory pages not aligned to minImportedHostPointerAlignment",
        ));
    }
    let mut properties = vk::MemoryHostPointerPropertiesEXT::default();
    // SAFETY: The function belongs to this device's enabled extension, and
    // the pointer is mapped for the call.
    unsafe {
        (api.fp().get_memory_host_pointer_properties_ext)(
            api.device(),
            vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
            pointer.cast(),
            &mut properties,
        )
    }
    .result()?;
    let kind = coherent_type(
        device,
        properties.memory_type_bits & requirements.memory_type_bits,
    )?;
    let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
        .host_pointer(pointer.cast());
    let info = info.memory_type_index(kind).push_next(&mut import);
    // SAFETY: The pointer was checked against the import alignment, which
    // divides the ranges' sizes; the returned composed view or the backing
    // clones of the memory's owner keep the pages mapped.
    let memory = unsafe { device.raw.allocate_memory(&info, None) }?;
    Ok((memory, kind, composed))
}

/// The memory type to import guest memory as, among `allowed`: host-coherent,
/// so CPU writes before a submission reach the GPU and GPU writes reach the
/// CPU once the submission's host-read barrier and fence complete, preferring
/// one that is also host-cached.
fn coherent_type(device: &Device, allowed: u32) -> Result<u32> {
    let types = &device.memory.memory_types[..device.memory.memory_type_count as usize];
    let find = |flags: vk::MemoryPropertyFlags| {
        (0..types.len() as u32).find(|&kind| {
            allowed & (1 << kind) != 0 && types[kind as usize].property_flags.contains(flags)
        })
    };
    find(vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED)
        .or_else(|| find(vk::MemoryPropertyFlags::HOST_COHERENT))
        .ok_or(Error::Unsupported(
            "no host-coherent memory type imports guest memory",
        ))
}
