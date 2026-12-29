//! Events: a 32-bit value in pool memory that the CPU and command buffers write and wait on.
//! The builder and the event keep the driver's own layout, an API fact of 53.311 and 53.312
//! (`release::family`).
use super::{
    entries::{Driver, Entry},
    fields::u64_at,
    guest::{self, Result},
    memory, objects,
    unsupported::unsupported,
};
use jinnxd_cpu::guest::HostCall;

const BUILDER_POOL: u32 = 0x00;
const BUILDER_OFFSET: u32 = 0x08;
const GPU_ADDRESS: u32 = 0x00;
const CPU_ADDRESS: u32 = 0x08;
const POOL: u32 = 0x10;
const OFFSET: u32 = 0x18;
pub(crate) const BUILDER_END: u32 = BUILDER_OFFSET + 8;
pub(crate) const OBJECT_END: u32 = OFFSET + 8;
const VALUE_BYTES: u64 = size_of::<u32>() as u64;

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnEventBuilderSetDefaults",
        Entry::defaults(BUILDER_POOL..BUILDER_END, &[]),
    ),
    (
        "nvnEventBuilderSetStorage",
        Entry::set(&[u64_at(BUILDER_POOL), u64_at(BUILDER_OFFSET)]),
    ),
    ("nvnEventBuilderGetStorage", Entry::Call(builder_storage)),
    (
        "nvnEventBuilderGetMemoryPool",
        Entry::get(u64_at(BUILDER_POOL)),
    ),
    (
        "nvnEventBuilderGetMemoryOffset",
        Entry::get(u64_at(BUILDER_OFFSET)),
    ),
    ("nvnEventInitialize", Entry::Call(initialize)),
    ("nvnEventFinalize", Entry::NOTHING),
    ("nvnEventGetMemoryPool", Entry::get(u64_at(POOL))),
    ("nvnEventGetMemoryOffset", Entry::get(u64_at(OFFSET))),
    ("nvnEventGetValue", Entry::Call(value)),
    ("nvnEventSignal", Entry::Call(release)),
];

/// `nvnEventBuilderGetStorage(builder, offset)`: the pool, with the offset stored through the
/// pointer.
fn builder_storage(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [builder, offset] = guest::arguments(call);
    let stored = guest::read_u64(call, builder + u64::from(BUILDER_OFFSET))?;
    guest::write_u64(call, offset, stored)?;
    let pool = guest::read_u64(call, builder + u64::from(BUILDER_POOL))?;
    guest::set_result(call, pool);
    Ok(())
}

/// `nvnEventInitialize(event, builder)`.
fn initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [event, builder] = guest::arguments(call);
    let pool = guest::read_u64(call, builder + u64::from(BUILDER_POOL))?;
    let offset = guest::read_u64(call, builder + u64::from(BUILDER_OFFSET))?;
    let storage = memory::pool_address(call, pool)?;
    let id = objects::load_id(call, pool, "memory pool")?;
    let objects = driver.objects();
    let pool_state = objects::found(objects.pools.get(id), "memory pool")?;
    if offset
        .checked_add(VALUE_BYTES)
        .is_none_or(|end| end > pool_state.size)
    {
        return Err(call.fail(unsupported(
            "nvnEventInitialize",
            "event storage outside its memory pool",
        )));
    }
    let address = storage
        .checked_add(offset)
        .filter(|address| address.checked_add(VALUE_BYTES).is_some())
        .ok_or_else(|| {
            call.fail(unsupported(
                "nvnEventInitialize",
                "event storage wrapping the address space",
            ))
        })?;
    if matches!(pool_state.kind, memory::PoolKind::Virtual(_)) {
        return Err(call.fail(unsupported(
            "nvnEventInitialize",
            "event storage in a virtual pool",
        )));
    }
    let cpu_address = if pool_state.cpu_mappable { address } else { 0 };
    guest::write_u64(call, event + u64::from(GPU_ADDRESS), address)?;
    guest::write_u64(call, event + u64::from(CPU_ADDRESS), cpu_address)?;
    guest::write_u64(call, event + u64::from(POOL), pool)?;
    guest::write_u64(call, event + u64::from(OFFSET), offset)?;
    drop(objects);
    guest::set_result(call, 1);
    Ok(())
}
/// The event's word at `address`, for the caller to use. Before that, the storage of textures is
/// protected where it lacks GPU writes that precede the release that wrote the word: the game
/// may read their texels next.
fn read_word(call: &mut HostCall<'_>, driver: &Driver, address: u64) -> Result<u32> {
    let value = guest::read_u32(call, address)?;
    driver
        .open_saves()
        .protect_released()
        .map_err(|error| call.fail(error))?;
    Ok(value)
}
/// `nvnEventGetValue(event)`.
fn value(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let event = guest::argument(call, 0);
    let address = guest::read_u64(call, event + u64::from(CPU_ADDRESS))?;
    let value = read_word(call, driver, address)?;
    guest::set_result(call, u64::from(value));
    Ok(())
}
/// `nvnEventSignal(event, mode, value)` from the CPU: a store to the event's word in pool
/// memory, which the GPU reads in place. The value also meets each command buffer wait parked on
/// the event that it satisfies, so the wait sees it even when a later write replaces it first.
fn release(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [event, mode, value] = guest::arguments(call);
    let address = guest::read_u64(call, event + u64::from(CPU_ADDRESS))?;
    let value = if mode == 1 {
        read_word(call, driver, address)?.wrapping_add(value as u32)
    } else {
        value as u32
    };
    guest::write_u32(call, address, value)?;
    // Publishes the preceding stores to the published wait the value meets, and pairs with the
    // publishing thread's fence between publishing a wait and the read of the word that follows.
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    let published_waits = &driver.submissions().published_waits;
    if published_waits.any_published() {
        let gpu_address = guest::read_u64(call, event + u64::from(GPU_ADDRESS))?;
        published_waits.meet(gpu_address, value);
        // A published wait on another word may be released by a plain guest store to that
        // word, which wakes nothing; the executor reads it again on this wake.
        driver.wake_executor();
    }
    Ok(())
}

/// Captures the event's storage when recording the command, and whether the CPU can signal the
/// event: an event in a pool without a CPU mapping has no CPU address.
pub(crate) fn storage(
    call: &mut HostCall<'_>,
    memory: &jinnxd_kernel::RetainedProcessMemory,
    event: u64,
) -> Result<(Storage, bool)> {
    let mut words = [0; OFFSET as usize];
    memory
        .device_view()
        .read_untracked(event, &mut words)
        .map_err(|error| call.fail(Box::new(error)))?;
    let word = |start: u32| {
        let start = start as usize;
        u64::from_le_bytes(words[start..start + size_of::<u64>()].try_into().unwrap())
    };
    let pool = objects::load_id_untracked(call, memory, word(POOL))?;
    let storage = Storage {
        address: word(GPU_ADDRESS),
        pool,
    };
    Ok((storage, word(CPU_ADDRESS) != 0))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Storage {
    pub(crate) address: u64,
    pub(crate) pool: u32,
}

/// A release retains no pointer to the event object.
#[derive(Clone, Copy)]
pub(crate) struct Release {
    pub(crate) storage: Storage,
    pub(crate) mode: u64,
    pub(crate) value: u32,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Acquire {
    pub(crate) storage: Storage,
    pub(crate) cpu_signals: CpuSignals,
    pub(crate) mode: u64,
    pub(crate) value: u32,
}
impl Acquire {
    /// Whether the event word's value `observed` releases the wait.
    pub(crate) fn satisfied_by(self, observed: u32) -> bool {
        satisfies(self.mode, self.value, observed)
    }
}
/// Whether a CPU signal can meet a command buffer's event wait, and from which point.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CpuSignals {
    /// The event's pool has no CPU mapping.
    Never,
    /// From the submission: its queue had no wait or event release pending before it.
    FromSubmission,
    /// From the executor's first look at the wait.
    FromFirstLook,
}

/// Whether the event word's value `observed` releases a wait of `mode` for `value`.
pub(crate) fn satisfies(mode: u64, value: u32, observed: u32) -> bool {
    if mode == 1 {
        observed.wrapping_sub(value) as i32 >= 0
    } else {
        observed == value
    }
}
