//! Samplers and sampler pools. The builder and pool layouts are the host's (`fields`); a sampler
//! and a pool slot hold a copy of the builder's state. The enum values and defaults here are API
//! facts of 53.311 and 53.312 (`release::family`).
use super::{
    descriptor_tables::DescriptorChange,
    entries::{Driver, Entry},
    executor::Work,
    fields::{Bits, u32_at, u64_at},
    guest::{self, Result},
    memory, objects,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};

/// The builder's sampler state: every field after the device.
pub(crate) const STATE: u32 = 0x08;
pub(crate) const STATE_SIZE: usize = 0x28;
const DEVICE: u32 = 0x00;
/// The filters, wrap modes, compare mode and function and reduction mode, four bits each, which
/// holds every value the API defines.
const MODES: u32 = 0x08;
pub(crate) const MIN_FILTER: Bits = Bits::new(MODES, 0, 4);
pub(crate) const MAG_FILTER: Bits = Bits::new(MODES, 4, 4);
pub(crate) const WRAP: [Bits; 3] = [
    Bits::new(MODES, 8, 4),
    Bits::new(MODES, 12, 4),
    Bits::new(MODES, 16, 4),
];
pub(crate) const COMPARE_MODE: Bits = Bits::new(MODES, 20, 4);
pub(crate) const COMPARE_FUNCTION: Bits = Bits::new(MODES, 24, 4);
pub(crate) const REDUCTION: Bits = Bits::new(MODES, 28, 4);
pub(crate) const LOD_MIN: u32 = 0x0c;
pub(crate) const LOD_MAX: u32 = 0x10;
pub(crate) const LOD_BIAS: u32 = 0x14;
pub(crate) const MAX_ANISOTROPY: u32 = 0x18;
pub(crate) const LOD_SNAP: u32 = 0x1c;
pub(crate) const BORDER: u32 = 0x20;
const BORDER_SIZE: u32 = 0x10;
pub(crate) const BUILDER_END: u32 = BORDER + BORDER_SIZE;
/// `NVN_MIN_FILTER_NEAREST`, `NVN_MAG_FILTER_NEAREST`, `NVN_WRAP_MODE_REPEAT`; the
/// defaults.
const NEAREST: u64 = 1;
/// `NVN_WRAP_MODE_MIRROR_CLAMP_TO_BORDER`.
pub(crate) const MIRROR_CLAMP_TO_BORDER: u32 = 4;
const REPEAT: u64 = 1;
const ONE: u64 = 0x3f80_0000;
const THOUSAND: u64 = 0x447a_0000;
/// `NVN_COMPARE_FUNCTION_LESS`.
const LESS: u64 = 2;
/// The modes word of the defaults.
const DEFAULT_MODES: u64 = MIN_FILTER.with(0, NEAREST) as u64
    | MAG_FILTER.with(0, NEAREST) as u64
    | WRAP[0].with(0, REPEAT) as u64
    | WRAP[1].with(0, REPEAT) as u64
    | WRAP[2].with(0, REPEAT) as u64
    | COMPARE_FUNCTION.with(0, LESS) as u64;

/// A sampler's state as the builder held it, in the builder's layout from `STATE`.
#[derive(Clone, Copy)]
pub(crate) struct SamplerState(pub [u8; STATE_SIZE]);

/// The sampler object holds the builder's state at the builder's offsets.
const SAMPLER_STATE: u32 = STATE;
pub(crate) const SAMPLER_END: u32 = SAMPLER_STATE + STATE_SIZE as u32;

/// What the game's threads keep of a texture or sampler pool: where its descriptors are, for the
/// getters, and its slot count, which bounds registrations. The game's object holds only the
/// pool's arena id; the registrations live in the executor's descriptor tables.
pub(crate) struct DescriptorPool {
    memory: u64,
    offset: u64,
    pub(crate) slots: usize,
}

/// What a pool getter answers.
#[derive(Clone, Copy)]
pub(crate) enum PoolField {
    MemoryPool,
    MemoryOffset,
    Size,
}

/// Which arena a pool getter reads.
#[derive(Clone, Copy)]
pub(crate) enum PoolKind {
    Texture,
    Sampler,
}
impl PoolKind {
    fn name(self) -> &'static str {
        match self {
            Self::Texture => "texture pool",
            Self::Sampler => "sampler pool",
        }
    }
}
/// More descriptors than any pool of the console's driver.
const MAX_DESCRIPTORS: u64 = 1 << 20;

/// Each getter under the builder's and the sampler's name.
macro_rules! both {
    ($($name:literal => $entry:expr),* $(,)?) => {
        &[$(
            (concat!("nvnSamplerBuilder", $name), $entry),
            (concat!("nvnSampler", $name), $entry),
        )*]
    };
}

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnSamplerBuilderSetDefaults",
        Entry::defaults(
            STATE..BUILDER_END,
            &[
                (u32_at(MODES), DEFAULT_MODES),
                (u32_at(LOD_MAX), THOUSAND),
                (u32_at(MAX_ANISOTROPY), ONE),
            ],
        ),
    ),
    ("nvnSamplerBuilderSetDevice", Entry::set(&[u64_at(DEVICE)])),
    ("nvnSamplerBuilderGetDevice", Entry::get(u64_at(DEVICE))),
    (
        "nvnSamplerBuilderSetMinMagFilter",
        Entry::set_bits(&[MIN_FILTER, MAG_FILTER]),
    ),
    ("nvnSamplerBuilderSetWrapMode", Entry::set_bits(&WRAP)),
    (
        "nvnSamplerBuilderSetLodClamp",
        Entry::set_floats(&[u32_at(LOD_MIN), u32_at(LOD_MAX)]),
    ),
    (
        "nvnSamplerBuilderSetLodBias",
        Entry::set_floats(&[u32_at(LOD_BIAS)]),
    ),
    (
        "nvnSamplerBuilderSetCompare",
        Entry::set_bits(&[COMPARE_MODE, COMPARE_FUNCTION]),
    ),
    (
        "nvnSamplerBuilderSetBorderColor",
        Entry::set_from(BORDER, BORDER_SIZE),
    ),
    (
        "nvnSamplerBuilderSetBorderColori",
        Entry::set_from(BORDER, BORDER_SIZE),
    ),
    (
        "nvnSamplerBuilderSetBorderColorui",
        Entry::set_from(BORDER, BORDER_SIZE),
    ),
    (
        "nvnSamplerBuilderSetMaxAnisotropy",
        Entry::set_floats(&[u32_at(MAX_ANISOTROPY)]),
    ),
    (
        "nvnSamplerBuilderSetReductionFilter",
        Entry::set_bits(&[REDUCTION]),
    ),
    (
        "nvnSamplerBuilderSetLodSnap",
        Entry::set_floats(&[u32_at(LOD_SNAP)]),
    ),
    (
        "nvnSamplerBuilderGetLodSnap",
        Entry::get_float(u32_at(LOD_SNAP)),
    ),
    ("nvnSamplerInitialize", Entry::Call(initialize)),
    ("nvnSamplerFinalize", Entry::NOTHING),
    ("nvnSamplerSetDebugLabel", Entry::NOTHING),
    ("nvnSamplerCompare", Entry::Call(compare)),
    ("nvnSamplerGetDebugID", Entry::constant(0)),
    ("nvnSamplerPoolInitialize", Entry::Call(pool_initialize)),
    ("nvnSamplerPoolFinalize", Entry::Call(pool_finalize)),
    ("nvnSamplerPoolSetDebugLabel", Entry::NOTHING),
    (
        "nvnSamplerPoolGetMemoryPool",
        Entry::Call(|call| pool_get(call, PoolKind::Sampler, PoolField::MemoryPool)),
    ),
    (
        "nvnSamplerPoolGetMemoryOffset",
        Entry::Call(|call| pool_get(call, PoolKind::Sampler, PoolField::MemoryOffset)),
    ),
    (
        "nvnSamplerPoolGetSize",
        Entry::Call(|call| pool_get(call, PoolKind::Sampler, PoolField::Size)),
    ),
    (
        "nvnSamplerPoolRegisterSampler",
        Entry::Call(register_sampler),
    ),
    (
        "nvnSamplerPoolRegisterSamplerBuilder",
        Entry::Call(register_sampler_builder),
    ),
];

/// The getters, which the builder and the sampler share: a sampler keeps the builder's state at
/// the builder's offsets.
pub(crate) const GETTERS: &[(&str, Entry)] = both! {
    "GetMinMagFilter" => Entry::get_bits_through(&[MIN_FILTER, MAG_FILTER]),
    "GetWrapMode" => Entry::get_bits_through(&WRAP),
    "GetLodClamp" => Entry::get_through(&[u32_at(LOD_MIN), u32_at(LOD_MAX)]),
    "GetLodBias" => Entry::get_float(u32_at(LOD_BIAS)),
    "GetCompare" => Entry::get_bits_through(&[COMPARE_MODE, COMPARE_FUNCTION]),
    "GetBorderColor" => Entry::get_into(BORDER, BORDER_SIZE),
    "GetBorderColori" => Entry::get_into(BORDER, BORDER_SIZE),
    "GetBorderColorui" => Entry::get_into(BORDER, BORDER_SIZE),
    "GetMaxAnisotropy" => Entry::get_float(u32_at(MAX_ANISOTROPY)),
    "GetReductionFilter" => Entry::get_bits(REDUCTION),
};

fn read_state(call: &HostCall<'_>, address: u64) -> Result<SamplerState> {
    let mut state = [0; STATE_SIZE];
    guest::read(call, address, &mut state)?;
    Ok(SamplerState(state))
}

/// `nvnSamplerInitialize(sampler, builder)`.
fn initialize(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [sampler, builder] = guest::arguments(call);
    let state = read_state(call, builder + u64::from(STATE))?;
    guest::write(call, sampler + u64::from(SAMPLER_STATE), &state.0)?;
    guest::set_result(call, 1);
    Ok(())
}
fn compare(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [first, second] = guest::arguments(call);
    let first = read_state(call, first + u64::from(SAMPLER_STATE))?;
    let second = read_state(call, second + u64::from(SAMPLER_STATE))?;
    guest::set_result(call, u64::from(first.0 == second.0));
    Ok(())
}

/// The memory pool, offset and count arguments of a texture or sampler pool initialization.
pub(crate) fn pool_storage(call: &mut HostCall<'_>) -> Result<DescriptorPool> {
    let [_, pool, offset, count] = guest::arguments(call);
    if count > MAX_DESCRIPTORS {
        log::error!(target: "Nvn", "a pool of {count} descriptors");
        return Err(HostCallFailed);
    }
    memory::pool_address(call, pool)?;
    Ok(DescriptorPool {
        memory: pool,
        offset,
        slots: count as usize,
    })
}
/// Answers the getter of `field` of the `kind` pool in `x0` from its arena entry.
pub(crate) fn pool_get(call: &mut HostCall<'_>, kind: PoolKind, field: PoolField) -> Result {
    let driver = Driver::enter(call);
    let object = guest::argument(call, 0);
    let id = objects::load_id(call, object, kind.name())?;
    let mut objects = driver.objects();
    let pools = match kind {
        PoolKind::Texture => &mut objects.texture_pools,
        PoolKind::Sampler => &mut objects.sampler_pools,
    };
    let pool = objects::entry(pools, id, kind.name())?;
    let answer = match field {
        PoolField::MemoryPool => pool.memory,
        PoolField::MemoryOffset => pool.offset,
        PoolField::Size => pool.slots as u64,
    };
    drop(objects);
    guest::set_result(call, answer);
    Ok(())
}
/// `nvnSamplerPoolInitialize(pool, memoryPool, offset, numDescriptors)`.
fn pool_initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let object = guest::argument(call, 0);
    let pool = pool_storage(call)?;
    let slots = pool.slots;
    let mut objects = driver.objects();
    let id = objects.sampler_pools.insert(pool);
    driver
        .submit(
            &mut claim,
            Work::Descriptors(DescriptorChange::AddSamplerPool { id, slots }),
        )
        .map_err(|error| call.fail(error))?;
    drop(objects);
    objects::store_id(call, object, id)?;
    guest::set_result(call, 1);
    Ok(())
}
fn pool_finalize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let object = guest::argument(call, 0);
    let id = objects::load_id(call, object, "sampler pool")?;
    let mut objects = driver.objects();
    objects.sampler_pools.remove(id);
    driver
        .submit(
            &mut claim,
            Work::Descriptors(DescriptorChange::ReleaseSamplerPool(id)),
        )
        .map_err(|error| call.fail(error))?;
    drop(objects);
    objects::clear_id(call, object)
}
fn register(call: &mut HostCall<'_>, state: SamplerState) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let [object, slot] = guest::arguments(call);
    let id = objects::load_id(call, object, "sampler pool")?;
    let mut objects = driver.objects();
    let slots = objects::entry(&mut objects.sampler_pools, id, "sampler pool")?.slots;
    if slot >= slots as u64 {
        log::error!(target: "Nvn", "sampler slot {slot} is outside its pool");
        return Err(HostCallFailed);
    }
    let wake = driver
        .enqueue_passive(
            &mut claim,
            Work::Descriptors(DescriptorChange::RegisterSampler {
                pool: id,
                slot: slot as u32,
                state,
            }),
        )
        .map_err(|error| call.fail(error))?;
    drop(objects);
    if wake {
        driver.wake_executor();
    }
    Ok(())
}
/// `nvnSamplerPoolRegisterSampler(pool, id, sampler)`.
fn register_sampler(call: &mut HostCall<'_>) -> Result {
    let sampler = guest::argument(call, 2);
    let state = read_state(call, sampler + u64::from(SAMPLER_STATE))?;
    register(call, state)
}
/// `nvnSamplerPoolRegisterSamplerBuilder(pool, id, builder)`.
fn register_sampler_builder(call: &mut HostCall<'_>) -> Result {
    let builder = guest::argument(call, 2);
    let state = read_state(call, builder + u64::from(STATE))?;
    register(call, state)
}
