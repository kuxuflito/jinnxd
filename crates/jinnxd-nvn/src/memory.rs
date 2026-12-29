//! Memory pools and buffers. A pool's GPU address is the guest address of its storage, so a
//! buffer address names (pool, offset) through the pools' address ranges; a virtual pool has no
//! storage and its GPU address lies in a window of its own (`virtual_pools`). The builder and
//! object layouts are the host's (`fields`), except that a buffer keeps its pool, offset and size
//! where the console driver keeps them; the flag values and defaults are API facts of 53.311 and
//! 53.312 (`release::family`).
//!
//! The executor imports the storage pages of pools the GPU addresses directly at their first
//! buffer use (`pools`). A pool's CPU access flag controls whether NVN returns its storage
//! address from a map call.
use super::{
    device,
    entries::{Driver, Entry},
    executor::Work,
    fields::{self, Accessor, u32_at, u64_at},
    guest::{self, Result},
    objects,
    pools::NewPool,
    virtual_pools::{self, VirtualPool},
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};

/// CPU mapping policy decoded from `NVNmemoryPoolFlags`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CpuAccess {
    NoAccess,
    Uncached,
    Cached,
}

/// What the host keeps for a memory pool.
pub(crate) struct Pool {
    /// The process address of the pool's storage; zero for a virtual pool.
    pub(crate) storage: u64,
    pub(crate) size: u64,
    pub(crate) kind: PoolKind,
    /// The nvmap handle that names the pool's storage to the video engines, made at the first
    /// surface description of a texture in the pool and released with the pool.
    pub(crate) nvmap: Option<u32>,
    /// Whether NVN gives the game a CPU mapping of this pool.
    pub(crate) cpu_mappable: bool,
    /// The number of this registration of the pool's id (`FinalizedPools::new_number`), which
    /// the driver's accesses to the pool's storage name.
    pub(crate) registration: std::num::NonZeroU64,
}

/// Whether a pool's pages are its own storage, which virtual pools can map, or mapped from the
/// storage of ordinary and physical pools (`virtual_pools`).
pub(crate) enum PoolKind {
    /// The executor holds the storage of an ordinary pool only when the GPU can access it.
    Ordinary {
        gpu_visible: bool,
    },
    Physical,
    Virtual(VirtualPool),
}

/// The process memory tracker bounds GPU addresses to this byte range.
pub(crate) const ADDRESS_SPACE_SIZE: u64 = 1 << 39;

/// `NVNmemoryPoolFlags` bits.
const CPU_NO_ACCESS: u32 = 0x1;
const CPU_UNCACHED: u32 = 0x2;
const CPU_CACHED: u32 = 0x4;
const GPU_NO_ACCESS: u32 = 0x8;
const GPU_UNCACHED: u32 = 0x10;
const GPU_CACHED: u32 = 0x20;
const SHADER_CODE: u32 = 0x40;
const ACCESS_BITS: u32 =
    CPU_NO_ACCESS | CPU_UNCACHED | CPU_CACHED | GPU_NO_ACCESS | GPU_UNCACHED | GPU_CACHED;
const PHYSICAL: u32 = 0x100;
const VIRTUAL: u32 = 0x200;
const COMPRESSIBLE: u32 = 0x80;
/// The alignment of a pool's storage and size, `NVN_MEMORY_POOL_STORAGE_ALIGNMENT` and
/// `NVN_MEMORY_POOL_STORAGE_GRANULARITY`.
pub(crate) const STORAGE_ALIGNMENT: u64 = 0x1000;

/// Device flag that selects cached CPU backing for API 231 memory pools.
const DEVICE_CPU_CACHED_POOLS: u32 = 1 << 15;

const BUILDER_DEVICE: u32 = 0x00;
const BUILDER_STORAGE: u32 = 0x08;
const BUILDER_SIZE: u32 = 0x10;
const BUILDER_FLAGS: u32 = 0x18;
const BUILDER_NATIVE_HANDLE: u32 = 0x1c;
pub(crate) const COMPACT_BUILDER_END: u32 = 0x1c;
pub(crate) const BUILDER_END: u32 = 0x20;
/// CPU no access and GPU cached, the default.
const DEFAULT_FLAGS: u64 = 0x21;
const DEFAULT_FIELDS: &[(fields::Field, u64)] = &[(u32_at(BUILDER_FLAGS), DEFAULT_FLAGS)];

/// The pool's arena id is at offset 0; these follow it, for the getters.
const POOL_FLAGS: u32 = 0x04;
const POOL_STORAGE: u32 = 0x08;
const POOL_SIZE: u32 = 0x10;
/// The `NvRmMemHandle` of a pool a Switch 2 driver initialized from a native handle.
const POOL_NATIVE_HANDLE: u32 = 0x18;

const BUFFER_BUILDER_DEVICE: u32 = 0x00;
const BUFFER_BUILDER_POOL: u32 = 0x08;
const BUFFER_BUILDER_OFFSET: u32 = 0x10;
const BUFFER_BUILDER_SIZE: u32 = 0x18;
pub(crate) const BUFFER_BUILDER_END: u32 = 0x20;
/// Where the console driver keeps the pool, offset and size. A game may store a new offset in an
/// initialized buffer, so the buffer's addresses follow from these fields at each call.
const BUFFER_POOL: u32 = 0x10;
const BUFFER_OFFSET: u32 = 0x18;
const BUFFER_SIZE: u32 = 0x20;
pub(crate) const BUFFER_END: u32 = BUFFER_SIZE + 8;

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnMemoryPoolBuilderSetDefaults",
        Entry::Call(builder_defaults),
    ),
    (
        "nvnMemoryPoolBuilderSetDevice",
        Entry::set(&[u64_at(BUILDER_DEVICE)]),
    ),
    (
        "nvnMemoryPoolBuilderGetDevice",
        Entry::get(u64_at(BUILDER_DEVICE)),
    ),
    (
        "nvnMemoryPoolBuilderSetStorage",
        Entry::Call(builder_storage),
    ),
    (
        "nvnMemoryPoolBuilderSetNativeHandleNVX",
        Entry::Call(builder_native_handle),
    ),
    (
        "nvnMemoryPoolBuilderGetNativeHandleNVX",
        Entry::get(u32_at(BUILDER_NATIVE_HANDLE)),
    ),
    (
        "nvnMemoryPoolBuilderGetMemory",
        Entry::get(u64_at(BUILDER_STORAGE)),
    ),
    (
        "nvnMemoryPoolBuilderGetSize",
        Entry::get(u64_at(BUILDER_SIZE)),
    ),
    (
        "nvnMemoryPoolBuilderSetFlags",
        Entry::set(&[u32_at(BUILDER_FLAGS)]),
    ),
    (
        "nvnMemoryPoolBuilderGetFlags",
        Entry::get(u32_at(BUILDER_FLAGS)),
    ),
    ("nvnMemoryPoolInitialize", Entry::Call(pool_initialize)),
    ("nvnMemoryPoolFinalize", Entry::Call(pool_finalize)),
    ("nvnMemoryPoolSetDebugLabel", Entry::NOTHING),
    ("nvnMemoryPoolMap", Entry::Call(pool_map)),
    (
        "nvnMemoryPoolGetBufferAddress",
        Entry::Call(pool_buffer_address),
    ),
    ("nvnMemoryPoolGetSize", Entry::get(u64_at(POOL_SIZE))),
    ("nvnMemoryPoolGetFlags", Entry::get(u32_at(POOL_FLAGS))),
    (
        "nvnMemoryPoolGetNativeHandleNVX",
        Entry::get(u32_at(POOL_NATIVE_HANDLE)),
    ),
    // CPU data-cache maintenance on the console; imported pool memory is host-coherent.
    ("nvnMemoryPoolFlushMappedRange", Entry::NOTHING),
    ("nvnMemoryPoolInvalidateMappedRange", Entry::NOTHING),
    (
        "nvnBufferBuilderSetDefaults",
        Entry::defaults(BUFFER_BUILDER_POOL..BUFFER_BUILDER_END, &[]),
    ),
    (
        "nvnBufferBuilderSetDevice",
        Entry::set(&[u64_at(BUFFER_BUILDER_DEVICE)]),
    ),
    (
        "nvnBufferBuilderGetDevice",
        Entry::get(u64_at(BUFFER_BUILDER_DEVICE)),
    ),
    (
        "nvnBufferBuilderSetStorage",
        Entry::set(&[
            u64_at(BUFFER_BUILDER_POOL),
            u64_at(BUFFER_BUILDER_OFFSET),
            u64_at(BUFFER_BUILDER_SIZE),
        ]),
    ),
    (
        "nvnBufferBuilderGetMemoryPool",
        Entry::get(u64_at(BUFFER_BUILDER_POOL)),
    ),
    (
        "nvnBufferBuilderGetMemoryOffset",
        Entry::get(u64_at(BUFFER_BUILDER_OFFSET)),
    ),
    (
        "nvnBufferBuilderGetSize",
        Entry::get(u64_at(BUFFER_BUILDER_SIZE)),
    ),
    ("nvnBufferInitialize", Entry::Call(buffer_initialize)),
    ("nvnBufferFinalize", Entry::Call(buffer_finalize)),
    ("nvnBufferSetDebugLabel", Entry::NOTHING),
    ("nvnBufferMap", Entry::Call(buffer_map)),
    ("nvnBufferGetAddress", Entry::Call(buffer_address)),
    ("nvnBufferGetMemoryPool", Entry::get(u64_at(BUFFER_POOL))),
    (
        "nvnBufferGetMemoryOffset",
        Entry::get(u64_at(BUFFER_OFFSET)),
    ),
    ("nvnBufferGetSize", Entry::get(u64_at(BUFFER_SIZE))),
    // The driver answers zero.
    ("nvnBufferGetDebugID", Entry::constant(0)),
    ("nvnBufferFlushMappedRange", Entry::NOTHING),
    ("nvnBufferInvalidateMappedRange", Entry::NOTHING),
];

fn builder_defaults(call: &mut HostCall<'_>) -> Result {
    let end = Driver::enter(call).release().build.memory_pool_builder_end;
    fields::access(
        call,
        Accessor::Defaults {
            cleared: BUILDER_STORAGE..end,
            values: DEFAULT_FIELDS,
        },
    )
}

fn builder_storage(call: &mut HostCall<'_>) -> Result {
    let end = Driver::enter(call).release().build.memory_pool_builder_end;
    let [builder, storage, size] = guest::arguments(call);
    guest::write_u64(call, builder + u64::from(BUILDER_STORAGE), storage)?;
    guest::write_u64(call, builder + u64::from(BUILDER_SIZE), size)?;
    if end > BUILDER_NATIVE_HANDLE {
        guest::write_u32(call, builder + u64::from(BUILDER_NATIVE_HANDLE), 0)?;
    }
    Ok(())
}

/// `nvnMemoryPoolBuilderSetNativeHandleNVX(builder, handle)`: clears storage
/// and size, storing the `NvRmMemHandle` at `BUILDER_NATIVE_HANDLE`.
fn builder_native_handle(call: &mut HostCall<'_>) -> Result {
    let end = Driver::enter(call).release().build.memory_pool_builder_end;
    let [builder, handle] = guest::arguments(call);
    guest::write_u64(call, builder + u64::from(BUILDER_STORAGE), 0)?;
    guest::write_u64(call, builder + u64::from(BUILDER_SIZE), 0)?;
    if end > BUILDER_NATIVE_HANDLE {
        guest::write_u32(
            call,
            builder + u64::from(BUILDER_NATIVE_HANDLE),
            handle as u32,
        )?;
    }
    Ok(())
}

/// `nvnMemoryPoolInitialize(pool, builder)`.
fn pool_initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let [pool, builder] = guest::arguments(call);
    let mut storage = guest::read_u64(call, builder + u64::from(BUILDER_STORAGE))?;
    let mut size = guest::read_u64(call, builder + u64::from(BUILDER_SIZE))?;
    let flags = guest::read_u32(call, builder + u64::from(BUILDER_FLAGS))?;
    let native_handle = if has_native_handles(driver.release().family) {
        guest::read_u32(call, builder + u64::from(BUILDER_NATIVE_HANDLE))?
    } else {
        0
    };
    if native_handle != 0 && storage == 0 && size == 0 {
        let Some(tree) = driver.nvrm_mem() else {
            log::error!(target: "Nvn",
                "nvnMemoryPoolInitialize: no NvRmMem layout is recorded for the nnSdk of NVN release {} to resolve NvRmMemHandle {native_handle:#x}",
                driver.release().marker,
            );
            guest::set_result(call, 0);
            return Ok(());
        };
        let Some(backing) = tree.resolve(call, driver, native_handle)? else {
            log::error!(target: "Nvn",
                "nvnMemoryPoolInitialize: NvRmMemHandle {native_handle:#x} names no memory a pool can use"
            );
            guest::set_result(call, 0);
            return Ok(());
        };
        (storage, size) = backing;
    }
    if storage % STORAGE_ALIGNMENT != 0 || size % STORAGE_ALIGNMENT != 0 || size == 0 {
        log::error!(target: "Nvn", "memory pool storage {storage:#x} of {size:#x} bytes");
        return Err(HostCallFailed);
    }
    let end = storage.checked_add(size).ok_or_else(|| {
        call.fail(super::unsupported::unsupported(
            "nvnMemoryPoolInitialize",
            "pool storage wrapping the address space",
        ))
    })?;
    let ampere = driver.release().family.gob == jinnxd_texture::GobArrangement::Turing;
    if ampere
        && flags & (PHYSICAL | VIRTUAL) != 0
        && !size.is_multiple_of(virtual_pools::MAPPING_UNIT)
    {
        guest::set_result(call, 0);
        return Ok(());
    }
    let uncached = if ampere
        && flags & VIRTUAL == 0
        && (flags & CPU_UNCACHED != 0 || flags & (CPU_CACHED | CPU_NO_ACCESS) == 0)
        && device::builder_device_flags(call, driver, builder + u64::from(BUILDER_DEVICE))?
            & DEVICE_CPU_CACHED_POOLS
            != 0
    {
        CPU_CACHED
    } else {
        CPU_UNCACHED
    };
    let stored = stored_flags(flags, uncached);
    // A physical pool keeps the GPU mode it requested for its host memory;
    // the stored word reports GPU no access.
    let backing_flags = if flags & PHYSICAL != 0 {
        stored_flags(flags & !PHYSICAL, uncached)
    } else {
        stored
    };
    let gpu_visible = backing_flags & GPU_NO_ACCESS == 0;
    let mut objects = driver.objects();
    driver.submissions().reclaim(&mut objects);
    let (kind, address) = match flags & (PHYSICAL | VIRTUAL) {
        0 => (PoolKind::Ordinary { gpu_visible }, storage),
        PHYSICAL => (PoolKind::Physical, storage),
        VIRTUAL if storage == 0 => {
            let address = objects.virtual_addresses.allocate(size).ok_or_else(|| {
                log::error!(target: "Nvn", "no GPU addresses left for a virtual pool");
                HostCallFailed
            })?;
            (PoolKind::Virtual(VirtualPool::new(address)), address)
        }
        _ => {
            log::error!(
                target: "Nvn",
                "memory pool flags {flags:#x} with storage {storage:#x}"
            );
            return Err(HostCallFailed);
        }
    };
    let virtual_pool = matches!(kind, PoolKind::Virtual(_));
    let track_storage = match kind {
        PoolKind::Ordinary { gpu_visible } => gpu_visible,
        PoolKind::Physical => true,
        PoolKind::Virtual(_) => false,
    };
    let registration = driver.finalized_pools().new_number();
    let cpu_access = if backing_flags & CPU_NO_ACCESS != 0 {
        CpuAccess::NoAccess
    } else if backing_flags & CPU_CACHED != 0 {
        CpuAccess::Cached
    } else {
        CpuAccess::Uncached
    };
    let cpu_mappable = stored & CPU_NO_ACCESS == 0;
    let physical = matches!(kind, PoolKind::Physical);
    let compressible = backing_flags & COMPRESSIBLE != 0;
    let shader_code = flags & SHADER_CODE != 0;
    let id = objects.pools.insert(Pool {
        storage,
        size,
        kind,
        nvmap: None,
        cpu_mappable,
        registration,
    });
    let pool_registration = jinnxd_gpu::PoolRegistration {
        id,
        number: registration,
    };
    driver.finalized_pools().register(pool_registration);
    if gpu_visible && track_storage {
        objects.pool_ranges.insert(storage, end, id);
    }
    // A physical pool can back a virtual mapping even if the GPU cannot address it directly.
    if track_storage {
        let initialized = objects.pool_ranges.initialized;
        driver
            .submit(
                &mut claim,
                Work::AddPool(NewPool {
                    id,
                    registration: pool_registration,
                    storage,
                    size,
                    initialized,
                    gpu_visible,
                    cpu_access,
                    cpu_mappable,
                    physical,
                    compressible,
                    shader_code,
                }),
            )
            .map_err(|error| call.fail(error))?;
    }
    if virtual_pool {
        driver
            .submit(&mut claim, Work::AddVirtualPool(address..address + size))
            .map_err(|error| call.fail(error))?;
    }
    if gpu_visible && track_storage {
        driver.publish_pool_ranges(&objects);
    }
    drop(objects);
    objects::store_id(call, pool, id)?;
    guest::write_u32(
        call,
        pool + u64::from(POOL_FLAGS),
        stored & driver.release().pool_flags_reported,
    )?;
    guest::write_u64(call, pool + u64::from(POOL_STORAGE), address)?;
    guest::write_u64(call, pool + u64::from(POOL_SIZE), size)?;
    if has_native_handles(driver.release().family) {
        guest::write_u32(call, pool + u64::from(POOL_NATIVE_HANDLE), native_handle)?;
    }
    guest::set_result(call, 1);
    Ok(())
}
/// Stored access modes, read in 3.5.1, 7.3.2, 8.2.0 and 20.5.22. CPU uncached precedes
/// cached and no access; GPU cached precedes uncached and no access. Unspecified access uses
/// the first mode. Physical pools force GPU no access and virtual pools force CPU no access.
/// The 11.4.3 path uses 8.2.0's rule; normalization was not read in 11.4.3.
fn stored_flags(flags: u32, uncached: u32) -> u32 {
    let cpu = if flags & VIRTUAL != 0 {
        CPU_NO_ACCESS
    } else if flags & CPU_UNCACHED != 0 {
        uncached
    } else if flags & CPU_CACHED != 0 {
        CPU_CACHED
    } else if flags & CPU_NO_ACCESS != 0 {
        CPU_NO_ACCESS
    } else {
        uncached
    };
    let gpu = if flags & PHYSICAL != 0 {
        GPU_NO_ACCESS
    } else if flags & GPU_CACHED != 0 {
        GPU_CACHED
    } else if flags & GPU_UNCACHED != 0 {
        GPU_UNCACHED
    } else if flags & GPU_NO_ACCESS != 0 {
        GPU_NO_ACCESS
    } else {
        GPU_CACHED
    };
    flags & !ACCESS_BITS | cpu | gpu
}

fn pool_finalize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let pool = guest::argument(call, 0);
    let Some(mut claim) = driver.claim_work(call, 2)? else {
        return Ok(());
    };
    let id = objects::load_id(call, pool, "memory pool")?;
    // Declared before the object guard so that the contents it ends drop after the guard.
    let mut released = Vec::new();
    let mut objects = driver.objects();
    let removed = objects.pools.remove_retained(id);
    if removed.is_some() {
        // From here the driver's images neither read nor write the pool's storage, which the
        // game may unmap or reuse once this call returns. Work submitted before the call runs.
        driver.finalized_pools().finalize(id);
    }
    // Command memory lies in pools the CPU writes, never in virtual pools.
    if let Some(pool) = removed
        .as_ref()
        .filter(|pool| !matches!(pool.kind, PoolKind::Virtual(_)))
    {
        objects.recordings.release_storage(
            &(u128::from(pool.storage)..u128::from(pool.storage.saturating_add(pool.size))),
            &driver.recording_objects.recordings,
            &mut released,
        );
    }
    objects.pool_ranges.remove(id);
    // Queued under the lock, so the executor applies them in the order the table changed. No
    // mapping names the pool's id once it can be reused.
    let mut mappings = Vec::new();
    let mut finalized_virtual = None;
    let images = match removed.as_ref().map(|pool| (&pool.kind, pool.size)) {
        Some((PoolKind::Virtual(virtual_pool), size)) => {
            finalized_virtual = Some(virtual_pool.address());
            objects.virtual_addresses.release(virtual_pool.address());
            virtual_pools::release(&mut objects.images, id, virtual_pool, size, &mut mappings)
        }
        // Only these kinds can be mapping sources (`virtual_pools::check`).
        Some((PoolKind::Ordinary { gpu_visible: true } | PoolKind::Physical, _)) => {
            virtual_pools::retire(&mut objects, id, &mut mappings)
        }
        Some((PoolKind::Ordinary { gpu_visible: false }, _)) | None => Vec::new(),
    };
    if !images.is_empty() || !mappings.is_empty() {
        driver
            .submit(
                &mut claim,
                Work::Reback {
                    images,
                    mappings,
                    finalized_virtual,
                },
            )
            .map_err(|error| call.fail(error))?;
    }
    objects.textures.release_pool(id, |texture| {
        driver.recording_objects.textures.publish(texture, None);
    });
    let images = objects.images.release_pool(id);
    driver
        .submit(&mut claim, Work::ReleasePool { id, images })
        .map_err(|error| call.fail(error))?;
    driver.publish_pool_ranges(&objects);
    drop(objects);
    if let Some(handle) = removed.and_then(|pool| pool.nvmap) {
        driver.release_nvmap_handle(handle);
    }
    objects::clear_id(call, pool)
}
/// The pool's CPU mapping address, or null when its flags deny CPU access.
fn pool_map(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let pool = guest::argument(call, 0);
    let address = if cpu_mappable(call, pool)? {
        guest::read_u64(call, pool + u64::from(POOL_STORAGE))?
    } else {
        0
    };
    guest::set_result(call, address);
    Ok(())
}
/// Whether the flags of the game's pool at `pool` give the CPU access to it.
fn cpu_mappable(call: &HostCall<'_>, pool: u64) -> Result<bool> {
    let flags = guest::read_u32(call, pool + u64::from(POOL_FLAGS))?;
    Ok(flags & CPU_NO_ACCESS == 0)
}

/// The GPU address of the game's pool at `pool`.
pub(crate) fn pool_address(call: &HostCall<'_>, pool: u64) -> Result<u64> {
    if pool == 0 {
        log::error!(target: "Nvn", "no memory pool given");
        return Err(HostCallFailed);
    }
    guest::read_u64(call, pool + u64::from(POOL_STORAGE))
}

fn pool_buffer_address(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let pool = guest::argument(call, 0);
    let address = guest::read_u64(call, pool + u64::from(POOL_STORAGE))?;
    virtual_pools::return_address(call, driver, address)
}

/// `nvnBufferInitialize(buffer, builder)`.
fn buffer_initialize(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [buffer, builder] = guest::arguments(call);
    let pool = guest::read_u64(call, builder + u64::from(BUFFER_BUILDER_POOL))?;
    let offset = guest::read_u64(call, builder + u64::from(BUFFER_BUILDER_OFFSET))?;
    let size = guest::read_u64(call, builder + u64::from(BUFFER_BUILDER_SIZE))?;
    // The console driver reads the pool here, so a builder without one stops at this call.
    pool_address(call, pool)?;
    guest::write_u64(call, buffer + u64::from(BUFFER_POOL), pool)?;
    guest::write_u64(call, buffer + u64::from(BUFFER_OFFSET), offset)?;
    guest::write_u64(call, buffer + u64::from(BUFFER_SIZE), size)?;
    guest::set_result(call, 1);
    Ok(())
}
/// `nvnBufferFinalize(buffer)`: the object holds no host state.
fn buffer_finalize(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    Ok(())
}

/// The buffer's CPU mapping address, or null when its pool's flags deny CPU access.
fn buffer_map(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let buffer = guest::argument(call, 0);
    let (pool, offset) = buffer_place(call, buffer)?;
    let address = if cpu_mappable(call, pool)? {
        pool_address(call, pool)?.wrapping_add(offset)
    } else {
        0
    };
    guest::set_result(call, address);
    Ok(())
}
fn buffer_address(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let buffer = guest::argument(call, 0);
    let (pool, offset) = buffer_place(call, buffer)?;
    let address = pool_address(call, pool)?.wrapping_add(offset);
    virtual_pools::return_address(call, driver, address)
}
/// The game's pool that holds the buffer at `buffer`, and the buffer's offset in it.
fn buffer_place(call: &HostCall<'_>, buffer: u64) -> Result<(u64, u64)> {
    const { assert!(BUFFER_OFFSET == BUFFER_POOL + 8) };
    let fields = guest::read_array::<16>(call, buffer + u64::from(BUFFER_POOL))?;
    let fields = u128::from_le_bytes(fields);
    Ok((fields as u64, (fields >> 64) as u64))
}

/// Whether the family's pools can be initialized from an `NvRmMemHandle`
/// (`nvnMemoryPoolBuilderSetNativeHandleNVX`): the Switch 2 drivers only.
fn has_native_handles(family: &crate::release::family::Family) -> bool {
    family.switch2
}

/// The end of the host's `NVNmemoryPool` layout for the family's drivers.
pub(crate) fn pool_end(family: &crate::release::family::Family) -> u32 {
    if has_native_handles(family) {
        POOL_NATIVE_HANDLE + 4
    } else {
        POOL_SIZE + 8
    }
}
