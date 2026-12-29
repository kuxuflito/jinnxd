//! Queues: their builder and the queue object. The builder layout is the host's (`fields`); the
//! defaults here are API facts of 53.311 and 53.312 (`release::family`).
use super::{
    entries::{Driver, Entry},
    executor::Work,
    fields::{self, Accessor, u8_at, u32_at, u64_at},
    guest::{self, Result},
    objects,
    release::build::SdkFacts,
};
use jinnxd_cpu::guest::HostCall;

/// What the host keeps for a queue.
pub(crate) struct Queue {
    supports_auxiliary: bool,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct MemoryUsage {
    pub(crate) command: u64,
    pub(crate) control: u64,
}
impl MemoryUsage {
    pub(crate) fn add(&mut self, other: Self) {
        self.command = self.command.wrapping_add(other.command);
        self.control = self.control.wrapping_add(other.control);
    }
}

const DEVICE: u32 = 0x00;
const QUEUE_MEMORY: u32 = 0x08;
const FLAGS: u32 = 0x10;
const COMMAND_MEMORY: u32 = 0x14;
const COMPUTE_MEMORY: u32 = 0x18;
const CONTROL_MEMORY: u32 = 0x1c;
const QUEUE_MEMORY_SIZE: u32 = 0x20;
const FLUSH_THRESHOLD: u32 = 0x24;
const PRIORITY: u32 = 0x28;
const COMMAND_MEMORY_SET: u32 = 0x2c;
const COMPUTE_MEMORY_SET: u32 = 0x2d;
const CONTROL_MEMORY_SET: u32 = 0x2e;
const FLUSH_THRESHOLD_SET: u32 = 0x2f;
const BUILDER_END: u32 = 0x30;
const PRIMARY_QUEUE: u32 = BUILDER_END;
const AUXILIARY_BUILDER_END: u32 = PRIMARY_QUEUE + 8;
/// API 231 queue flags. An auxiliary queue shares its designated primary's channel group.
const AUXILIARY: u32 = 1 << 2;
const SUPPORTS_AUXILIARY: u32 = 1 << 3;
/// The default priority.
const NORMAL_PRIORITY: u64 = 100;
const DEFAULT_FIELDS: &[(fields::Field, u64)] = &[(u32_at(PRIORITY), NORMAL_PRIORITY)];
/// The command and control memory sizes when the builder sets none.
const DEFAULT_COMMAND_MEMORY: u64 = 0x10000;
const DEFAULT_CONTROL_MEMORY: u64 = 0x4000;
/// Queue memory is a multiple of this.
const QUEUE_MEMORY_ALIGNMENT: u64 = 0x1000;
/// What the host adds to the command and control memory for its queue memory requirement: the
/// order of the driver's own fixed part, so the game's allocation stays in the console's range.
/// The host driver keeps no data in queue memory.
const QUEUE_MEMORY_BASE: u64 = 0x10000;

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    ("nvnQueueBuilderSetDefaults", Entry::Call(builder_defaults)),
    (
        "nvnQueueBuilderSetPrimaryQueue",
        Entry::set(&[u64_at(PRIMARY_QUEUE)]),
    ),
    ("nvnQueueBuilderSetDevice", Entry::set(&[u64_at(DEVICE)])),
    ("nvnQueueBuilderGetDevice", Entry::get(u64_at(DEVICE))),
    ("nvnQueueBuilderSetFlags", Entry::set(&[u32_at(FLAGS)])),
    ("nvnQueueBuilderGetFlags", Entry::get(u32_at(FLAGS))),
    (
        "nvnQueueBuilderSetCommandMemorySize",
        Entry::set_marked(u32_at(COMMAND_MEMORY), u8_at(COMMAND_MEMORY_SET)),
    ),
    (
        "nvnQueueBuilderGetCommandMemorySize",
        Entry::get_if_set(u32_at(COMMAND_MEMORY), u8_at(COMMAND_MEMORY_SET)),
    ),
    (
        "nvnQueueBuilderSetComputeMemorySize",
        Entry::set_marked(u32_at(COMPUTE_MEMORY), u8_at(COMPUTE_MEMORY_SET)),
    ),
    (
        "nvnQueueBuilderGetComputeMemorySize",
        Entry::get_if_set(u32_at(COMPUTE_MEMORY), u8_at(COMPUTE_MEMORY_SET)),
    ),
    (
        "nvnQueueBuilderSetControlMemorySize",
        Entry::set_marked(u32_at(CONTROL_MEMORY), u8_at(CONTROL_MEMORY_SET)),
    ),
    (
        "nvnQueueBuilderGetControlMemorySize",
        Entry::get_if_set(u32_at(CONTROL_MEMORY), u8_at(CONTROL_MEMORY_SET)),
    ),
    (
        "nvnQueueBuilderSetCommandFlushThreshold",
        Entry::set_marked(u32_at(FLUSH_THRESHOLD), u8_at(FLUSH_THRESHOLD_SET)),
    ),
    (
        "nvnQueueBuilderGetCommandFlushThreshold",
        Entry::get_if_set(u32_at(FLUSH_THRESHOLD), u8_at(FLUSH_THRESHOLD_SET)),
    ),
    (
        "nvnQueueBuilderSetQueueMemory",
        Entry::set(&[u64_at(QUEUE_MEMORY), u32_at(QUEUE_MEMORY_SIZE)]),
    ),
    ("nvnQueueBuilderGetMemory", Entry::get(u64_at(QUEUE_MEMORY))),
    (
        "nvnQueueBuilderGetMemorySize",
        Entry::get(u32_at(QUEUE_MEMORY_SIZE)),
    ),
    (
        "nvnQueueBuilderSetQueuePriority",
        Entry::set(&[u32_at(PRIORITY)]),
    ),
    (
        "nvnQueueBuilderGetQueuePriority",
        Entry::get(u32_at(PRIORITY)),
    ),
    (
        "nvnQueueBuilderGetQueueMemorySize",
        Entry::Call(queue_memory_size),
    ),
    ("nvnQueueInitialize", Entry::Call(initialize)),
    ("nvnQueueFinalize", Entry::Call(finalize)),
    ("nvnQueueSetDebugLabel", Entry::NOTHING),
    ("nvnQueueGetError", Entry::constant(0)),
    (
        "nvnQueueGetTotalCommandMemoryUsed",
        Entry::Call(|call| memory_used(call, |usage| usage.command)),
    ),
    (
        "nvnQueueGetTotalControlMemoryUsed",
        Entry::Call(|call| memory_used(call, |usage| usage.control)),
    ),
    (
        "nvnQueueResetMemoryUsageCounts",
        Entry::Call(reset_memory_usage),
    ),
];

pub(crate) fn builder_end(sdk: SdkFacts) -> u32 {
    match sdk {
        SdkFacts::Binder(_) => BUILDER_END,
        SdkFacts::DisplaySession { .. } => AUXILIARY_BUILDER_END,
    }
}

fn builder_defaults(call: &mut HostCall<'_>) -> Result {
    let end = builder_end(Driver::enter(call).release().sdk);
    fields::access(
        call,
        Accessor::Defaults {
            cleared: QUEUE_MEMORY..end,
            values: DEFAULT_FIELDS,
        },
    )
}

/// `nvnQueueBuilderGetQueueMemorySize(builder)`.
fn queue_memory_size(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let builder = guest::argument(call, 0);
    let size_or = |call: &HostCall<'_>, set: u32, size: u32, default: u64| -> Result<u64> {
        Ok(
            if guest::read_array::<1>(call, builder + u64::from(set))?[0] != 0 {
                u64::from(guest::read_u32(call, builder + u64::from(size))?)
            } else {
                default
            },
        )
    };
    let command = size_or(
        call,
        COMMAND_MEMORY_SET,
        COMMAND_MEMORY,
        DEFAULT_COMMAND_MEMORY,
    )?;
    let control = size_or(
        call,
        CONTROL_MEMORY_SET,
        CONTROL_MEMORY,
        DEFAULT_CONTROL_MEMORY,
    )?;
    let size = (command + control + QUEUE_MEMORY_BASE).next_multiple_of(QUEUE_MEMORY_ALIGNMENT);
    guest::set_result(call, size);
    Ok(())
}

/// `nvnQueueInitialize(queue, builder)`.
fn initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let [queue, builder] = guest::arguments(call);
    let flags = if matches!(driver.release().sdk, SdkFacts::DisplaySession { .. }) {
        guest::read_u32(call, builder + u64::from(FLAGS))?
    } else {
        0
    };
    let mut objects = driver.objects();
    if flags & AUXILIARY != 0 {
        let primary = guest::read_u64(call, builder + u64::from(PRIMARY_QUEUE))?;
        if primary == 0 {
            guest::set_result(call, 0);
            return Ok(());
        }
        let id = objects::load_id(call, primary, "primary queue")?;
        if !objects::entry(&mut objects.queues, id, "primary queue")?.supports_auxiliary {
            guest::set_result(call, 0);
            return Ok(());
        }
    }
    // Each logical queue has independent waits. All of them record and submit to the
    // same host queue, including auxiliary queues in their primary's channel group.
    let id = objects.queues.insert(Queue {
        supports_auxiliary: flags & SUPPORTS_AUXILIARY != 0,
    });
    drop(objects);
    objects::store_id(call, queue, id)?;
    driver
        .submissions()
        .prepare_queue(call, id, driver.timeline())
        .map_err(|error| call.fail(error))?;
    driver
        .submit(&mut claim, Work::AddQueue(id))
        .map_err(|error| call.fail(error))?;
    guest::set_result(call, 1);
    Ok(())
}
fn finalize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let queue = guest::argument(call, 0);
    let id = objects::load_id(call, queue, "queue")?;
    if !super::sync::finish_queue(call, driver, id)? {
        call.restart();
        return Ok(());
    }
    driver.objects().queues.remove(id);
    objects::clear_id(call, queue)
}

fn memory_used(call: &mut HostCall<'_>, read: impl FnOnce(MemoryUsage) -> u64) -> Result {
    let driver = Driver::enter(call);
    let queue = guest::argument(call, 0);
    let id = objects::load_id(call, queue, "queue")?;
    guest::set_result(call, read(driver.submissions().memory_usage(id)));
    Ok(())
}

fn reset_memory_usage(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let queue = guest::argument(call, 0);
    let id = objects::load_id(call, queue, "queue")?;
    driver.submissions().reset_memory_usage(id);
    Ok(())
}
