use crate::{
    Device, Error, Result,
    graphics::{AllocationSettings, UmaVramCap},
};
use ash::vk;
use std::path::{Path, PathBuf};

/// The cap without a setting where the kernel driver reports no firmware-reserved memory.
const DEFAULT_UMA_VRAM_CAP: u64 = 512 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
/// The most of the firmware-reserved memory that the cap without a setting leaves to the
/// kernel driver and other programs, which took 476 to 700 MiB of 4 GiB on a ROG Ally.
const RESERVED_ROOM_MAX: u64 = 1024 * MIB;

/// Where an integrated GPU's cap on device-local memory comes from.
enum CapSource {
    Setting,
    /// The memory the firmware reserves for the GPU, of this many bytes, less half of it or
    /// 1 GiB, whichever is smaller.
    FromReserved(u64),
    /// The kernel driver reports no reserved memory.
    NoReservedSize,
}
/// Why a device's memory has no cap.
enum NoCap {
    Discrete,
    /// Every memory type is in a device-local heap, so the cap could move nothing.
    AllDeviceLocal,
    Setting,
}

#[derive(Clone, Copy)]
pub(crate) struct MemoryPolicy {
    cap: Option<u64>,
    max_redirect: Option<u64>,
}
impl MemoryPolicy {
    pub(crate) fn new(device: &Device, settings: &AllocationSettings) -> Result<Self> {
        let setting = match settings.uma_vram_cap {
            UmaVramCap::Bytes(bytes) => Some(bytes),
            UmaVramCap::FromReserved | UmaVramCap::Off => None,
        };
        if setting
            .into_iter()
            .chain(settings.uma_cap_max_redirect)
            .any(|bytes| bytes > i64::MAX as u64)
        {
            return Err(Error::Unsupported("UMA allocation policy extent"));
        }
        Ok(Self {
            cap: cap(device, settings).ok().map(|(bytes, _)| bytes),
            max_redirect: settings.uma_cap_max_redirect,
        })
    }
    /// Whether the cap moves a request of `size` bytes from a memory type of `flags` when
    /// `local_bytes` are device-local.
    fn redirects(&self, local_bytes: u64, size: u64, flags: vk::MemoryPropertyFlags) -> bool {
        flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && self
                .cap
                .is_some_and(|cap| u128::from(local_bytes) + u128::from(size) > u128::from(cap))
            && self.max_redirect.is_none_or(|maximum| size <= maximum)
    }
    /// The memory type that a request of `size` bytes with `flags`, in one of the memory types
    /// of `bits`, takes without the cap, where that type is device-local and the request would
    /// take the device-local memory past the cap. A request need not ask for device-local
    /// memory to take it: RADV allows descriptor buffers only its 32-bit types, and the first
    /// of them that the processor can map is device-local.
    pub(crate) fn type_past_cap(
        &self,
        device: &Device,
        bits: u32,
        size: u64,
        flags: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let kind = device.memory_type(bits, flags).ok()?;
        let kind_flags = device.memory.memory_types[kind as usize].property_flags;
        self.redirects(device.memory_stats().device_local_bytes, size, kind_flags)
            .then_some(kind)
    }
    /// The memory type outside the device-local heaps that a request of `size` bytes with
    /// `flags`, in one of the memory types of `bits`, takes past the cap; none under the cap or
    /// where no such type takes it.
    fn redirect_type(
        &self,
        device: &Device,
        bits: u32,
        size: u64,
        flags: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        self.type_past_cap(device, bits, size, flags)?;
        gtt_type(&device.memory, bits, flags)
    }
    /// Whether a new block of `size` bytes in `memory_type` would take the device-local memory
    /// past the cap, where a memory type outside the device-local heaps could hold it instead.
    pub(crate) fn block_over_cap(&self, device: &Device, memory_type: u32, size: u64) -> bool {
        let flags = device.memory.memory_types[memory_type as usize].property_flags;
        self.redirect_type(device, u32::MAX, size, flags).is_some()
    }
    pub(crate) fn select(
        &self,
        device: &Device,
        requirements: vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
    ) -> Result<u32> {
        match self.redirect_type(
            device,
            requirements.memory_type_bits,
            requirements.size,
            flags,
        ) {
            Some(kind) => Ok(kind),
            None => device.memory_type(requirements.memory_type_bits, flags),
        }
    }
}

/// The cap on the device's device-local memory under `settings`, and where it comes from.
fn cap(
    device: &Device,
    settings: &AllocationSettings,
) -> std::result::Result<(u64, CapSource), NoCap> {
    if !device.is_integrated() {
        return Err(NoCap::Discrete);
    }
    let memory = &device.memory;
    if memory.memory_types_as_slice().iter().all(|kind| {
        memory.memory_heaps[kind.heap_index as usize]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
    }) {
        return Err(NoCap::AllDeviceLocal);
    }
    // On AMD's integrated GPUs the device-local memory types take the memory the firmware
    // reserves for the GPU first, which the kernel driver also uses for the GPU's page tables
    // and other programs' buffers, so the default leaves them half of it or 1 GiB, whichever is
    // smaller (`RESERVED_ROOM_MAX`). The rest is memory the processor cannot use either; what
    // jinnxd places there stays out of the kernel's limit on the processor's memory the GPU
    // maps (`MappedMemoryLimit`), which imported guest memory fills.
    match settings.uma_vram_cap {
        UmaVramCap::Off => Err(NoCap::Setting),
        UmaVramCap::Bytes(bytes) => Ok((bytes, CapSource::Setting)),
        UmaVramCap::FromReserved => Ok(match device.reserved_vram_bytes() {
            Some(reserved) => (
                reserved - (reserved / 2).min(RESERVED_ROOM_MAX),
                CapSource::FromReserved(reserved),
            ),
            None => (DEFAULT_UMA_VRAM_CAP, CapSource::NoReservedSize),
        }),
    }
}

/// Logs the cap on an integrated GPU's device-local memory under `settings`, and where it comes
/// from, or why it has none.
pub fn log_uma_vram_cap(device: &Device, settings: &AllocationSettings) {
    match cap(device, settings) {
        Err(NoCap::Discrete) => {}
        Err(NoCap::AllDeviceLocal) => log::info!(
            target: "Gpu",
            "Device-local memory has no cap: every memory type is device-local"
        ),
        Err(NoCap::Setting) => {
            log::info!(target: "Gpu", "Device-local memory has no cap: the setting turns it off")
        }
        Ok((bytes, source)) => {
            let source = match source {
                CapSource::Setting => "as set".to_owned(),
                CapSource::FromReserved(reserved) => format!(
                    "the {} MiB the firmware reserves for the GPU less half of it or 1 GiB, \
                     whichever is smaller",
                    reserved / MIB
                ),
                CapSource::NoReservedSize => {
                    "as the kernel driver reports no memory reserved for the GPU".to_owned()
                }
            };
            log::info!(target: "Gpu", "Device-local memory cap: {} MiB, {source}", bytes / MIB);
        }
    }
}

/// The memory the firmware reserves for the GPU, as the kernel driver reports it for the GPU's
/// DRM node, by major and minor number: amdgpu's `mem_info_vram_total`. None where the device
/// names no node, as on systems other than Linux, or its kernel driver reports no such size.
pub(crate) fn read_reserved_vram_bytes(drm_node: Option<(i64, i64)>) -> Option<u64> {
    read_bytes(&node_file(drm_node?, "mem_info_vram_total"))
}

/// The path of the kernel driver's report `name` for the GPU of the DRM node of `major` and
/// `minor` number.
pub(crate) fn node_file((major, minor): (i64, i64), name: &str) -> PathBuf {
    PathBuf::from(format!("/sys/dev/char/{major}:{minor}/device/{name}"))
}

/// The number the kernel driver reports in `path`.
pub(crate) fn read_bytes(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The memory type of `bits` outside the device-local heaps with the properties of `flags`
/// other than device-local. A type the processor caches, whose reads by the GPU go through the
/// processor's caches, only where `bits` holds no other: RADV's 32-bit types, which descriptor
/// buffers take, have no other outside the device-local heaps.
fn gtt_type(
    memory: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    let required = flags & !vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let outside = |excluded: vk::MemoryPropertyFlags| {
        (0..memory.memory_type_count).find(|&kind| {
            let ty = memory.memory_types[kind as usize];
            bits & (1u32 << kind) != 0
                && !ty.property_flags.intersects(excluded)
                && ty.property_flags.contains(required)
                && !memory.memory_heaps[ty.heap_index as usize]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        })
    };
    let excluded = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD
        | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD;
    outside(excluded | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|| outside(excluded))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uma_cap_handles_threshold_zero_disabled_and_maximum() {
        let flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let mut policy = MemoryPolicy {
            cap: Some(512),
            max_redirect: None,
        };
        assert!(!policy.redirects(500, 12, flags));
        assert!(policy.redirects(500, 13, flags));
        assert!(!policy.redirects(600, 13, vk::MemoryPropertyFlags::HOST_VISIBLE));
        policy.max_redirect = Some(12);
        assert!(!policy.redirects(500, 13, flags));
        assert!(policy.redirects(501, 12, flags));
        policy.cap = Some(0);
        assert!(policy.redirects(0, 1, flags));
        policy.cap = None;
        assert!(!policy.redirects(u64::MAX, u64::MAX, flags));
        policy.cap = Some(i64::MAX as u64);
        policy.max_redirect = None;
        assert!(policy.redirects(u64::MAX, u64::MAX, flags));
    }

    #[test]
    fn gtt_selection_excludes_local_heaps_takes_cached_last() {
        use vk::MemoryPropertyFlags as F;
        let mut memory = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 7,
            memory_heap_count: 2,
            ..Default::default()
        };
        memory.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        let coherent = F::HOST_VISIBLE | F::HOST_COHERENT;
        for (index, flags) in [
            coherent,
            coherent | F::DEVICE_LOCAL,
            coherent | F::HOST_CACHED,
            coherent | F::DEVICE_COHERENT_AMD,
            coherent | F::DEVICE_UNCACHED_AMD,
            F::HOST_VISIBLE,
            coherent,
        ]
        .into_iter()
        .enumerate()
        {
            memory.memory_types[index] = vk::MemoryType {
                property_flags: flags,
                heap_index: u32::from(index != 0),
            };
        }
        let flags = coherent | F::DEVICE_LOCAL;
        assert_eq!(gtt_type(&memory, 0x7f, flags), Some(6));
        assert_eq!(gtt_type(&memory, 0x3b, flags), None);
        assert_eq!(gtt_type(&memory, 0x3f, flags), Some(2));
        assert_eq!(gtt_type(&memory, 0x7f, flags | F::HOST_CACHED), Some(2));
        assert_eq!(gtt_type(&memory, 1 << 5, F::DEVICE_LOCAL), Some(5));
    }
}
