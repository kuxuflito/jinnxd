//! Ordering within a command buffer: barriers, and the syncs a command buffer fences.
use crate::{
    commands,
    entries::{Driver, Entry},
    event,
    executor::Executor,
    guest,
    images::Refresh,
    record::{ARGUMENTS, FLOATS, Recorded, Run},
};
use jinnxd_cpu::guest::HostCall;
use jinnxd_gpu::HostDriverError;
use jinnxd_vulkan::driver::GameBarrierScope;

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnCommandBufferBarrier",
        Entry::Record(
            &Recorded::plain(Run::Execute(|executor, command, _, _| {
                barrier(executor, command.argument(0))
            }))
            .taking(1, 0),
        ),
    ),
    (
        "nvnCommandBufferFenceSync",
        Entry::Record(&Recorded::by(record_fence, Run::FenceSync).taking(1, 0)),
    ),
    (
        "nvnCommandBufferWaitSync",
        Entry::Record(&Recorded::plain(Run::WaitSync).taking(1, 0)),
    ),
    (
        "nvnCommandBufferSignalEvent",
        Entry::Record(&Recorded::by(record_signal, Run::SignalEvent).taking(6, 0)),
    ),
    (
        "nvnCommandBufferWaitEvent",
        Entry::Record(&Recorded::by(record_wait, Run::WaitEvent).taking(5, 0)),
    ),
];

fn record_fence(call: &mut HostCall<'_>) -> guest::Result {
    let driver = Driver::enter(call);
    let [buffer, sync, condition, flags] = guest::arguments(call);
    append(call, driver, buffer, [sync, condition, flags, 0, 0, 0, 0])
}

fn record_signal(call: &mut HostCall<'_>) -> guest::Result {
    let driver = Driver::enter(call);
    let [buffer, object, mode, location, flags, value] = guest::arguments(call);
    let (storage, _) = event::storage(call, driver.memory(), object)?;
    append(
        call,
        driver,
        buffer,
        [
            storage.address,
            mode,
            location,
            flags,
            value,
            u64::from(storage.pool),
            0,
        ],
    )
}

fn record_wait(call: &mut HostCall<'_>) -> guest::Result {
    let driver = Driver::enter(call);
    let [buffer, object, mode, value] = guest::arguments(call);
    let (storage, cpu_can_signal) = event::storage(call, driver.memory(), object)?;
    append(
        call,
        driver,
        buffer,
        [
            storage.address,
            mode,
            value,
            u64::from(storage.pool),
            u64::from(cpu_can_signal),
            0,
            0,
        ],
    )
}

fn append(
    call: &mut HostCall<'_>,
    driver: &Driver,
    buffer: u64,
    arguments: [u64; ARGUMENTS],
) -> guest::Result {
    let out = commands::append(
        call,
        driver,
        buffer,
        call.data() as u16,
        arguments,
        [0.0; FLOATS],
        |_, _| Ok(()),
    )?;
    commands::call_back(call, buffer, out);
    Ok(())
}

/// `nvnCommandBufferBarrier(cmd, barrierBits)`. Each ordering and invalidation bit records a
/// barrier of the recorder, which ends rendering; its scope is the widest the bits order:
/// - Indirect-data ordering orders all later work, parameter reads included.
/// - Primitive ordering, and invalidation without an ordering bit, order the later draws.
/// - Fragment and tiled-fragment ordering order the later draws' fragment stages.
///
/// What each bit makes visible within the barrier's scope:
/// - Primitive, fragment and tiled-fragment ordering order shader memory writes before later
///   shader reads.
/// - Indirect-data ordering also orders the writes before indirect parameter reads, and
///   writes the reports before it, values, ticks and totals, for them.
/// - Texture invalidation orders image writes before later texture reads and loads marked
///   image regions.
/// - Shader invalidation orders shader memory writes before later shader loads, and writes the
///   reports before it for them.
/// - Texture-descriptor and ZCull invalidation have no host state to act on: the host binds
///   descriptors per draw and keeps no culling data.
///
/// Between barriers, the order of a GPU write against a later GPU access is taken as undefined:
/// the back end writes reports in pipeline order, and nothing orders a later shader load or store
/// against a report or a shader store unless the game places a barrier. This is inferred from how
/// the hardware works, not observed on a console. The driver adds no ordering the game did not
/// ask for, except for dependencies the driver itself creates: it writes the reports in flight
/// at these barriers, before commands whose ranges it sees read or overwrite them, for a report
/// whose words span pools, when its timestamp ring is full and at a part's end. A shader store
/// through an address writes none.
fn barrier(executor: &mut Executor, bits: u64) -> Result<(), HostDriverError> {
    if bits & (ORDER_INDIRECT_DATA | INVALIDATE_SHADER) != 0 {
        executor.draws.recorder().publish_reports();
    }
    if bits & ORDER_INDIRECT_DATA != 0 {
        executor.draws.operand_writes.order_address_stores();
    }
    if let Some(scope) = barrier_scope(bits) {
        executor.draws.images.flush_active_render_targets();
        executor.draws.recorder().game_barrier(scope);
    }
    if bits & INVALIDATE_TEXTURE != 0 {
        executor
            .draws
            .refresh_images(Refresh::Marks, crate::executor::SUBMIT_ENTRY)?;
    }
    Ok(())
}
/// `NVNbarrierBits` (totk-pc-recomp `runtime/nvn.h`, lines 765-774): primitive, fragment and
/// tiled-fragment ordering; indirect-data ordering; texture and shader invalidation. Bits 0x40
/// (texture descriptor) and 0x80 (ZCull) need nothing.
const ORDER_PRIMITIVES: u64 = 0x1;
const ORDER_FRAGMENTS: u64 = 0x6;
const ORDER_INDIRECT_DATA: u64 = 0x8;
const INVALIDATE_TEXTURE: u64 = 0x10;
const INVALIDATE_SHADER: u64 = 0x20;

/// The later work a barrier with `bits` orders, if any.
fn barrier_scope(bits: u64) -> Option<GameBarrierScope> {
    if bits & ORDER_INDIRECT_DATA != 0 {
        Some(GameBarrierScope::AllWork)
    } else if bits & ORDER_PRIMITIVES != 0
        || (bits & ORDER_FRAGMENTS == 0 && bits & (INVALIDATE_TEXTURE | INVALIDATE_SHADER) != 0)
    {
        Some(GameBarrierScope::Primitives)
    } else if bits & ORDER_FRAGMENTS != 0 {
        Some(GameBarrierScope::Fragments)
    } else {
        None
    }
}
