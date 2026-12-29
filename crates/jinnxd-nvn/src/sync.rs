//! Syncs and queue submissions. Submitted fences and successful window acquisition publish
//! host timeline values; an unfenced sync has no submitted value.
use super::{
    commands,
    entries::{Driver, Entry},
    executor::{InlineStep, ReleaseStep, Steps, Wait, Work, WorkClaim},
    guest::{self, Result},
    objects,
    record::{MAX_ITEMS, Run, copy},
    timeline::{FenceFailure, Reached},
    unsupported::unsupported,
};
use jinnxd_cpu::guest::HostCall;
use jinnxd_gpu::SyncpointWaiter;
use jinnxd_kernel::{HostWait, wait_in_host_function};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Host fences keep their timeline value at +0; the kind at +8 also identifies native imports.
/// Type 2 includes value zero when a queue fails before issuing a fence.
const VALUE: u64 = 0;
const KIND: usize = 8;
/// The ordinary sync layout. The fit bound is 0x10, the bytes this `nvnSyncInitialize` writes;
/// families with the native import entry give the object the 0x30 bytes
/// `nvnSyncInitializeFromNvRmSyncNVX` writes.
pub(crate) const OBJECT_END: usize = KIND + 8;
/// Native imported syncs keep their count at +0xc and four id/value pairs at +0x10.
const IMPORTED: u32 = 5;
const POINTS: u64 = 0x10;
const MAX_POINTS: usize = 4;
/// NvRmSync's empty and syncpoint types, header extent, and entry stride.
/// `NvRmSyncExtractSyncpoint` in the 19.3.3, 21.4.4 and 22.2.0 SDK modules
/// reads the type at 8, the entry count at 0xc, the inline capacity at 0x10,
/// the overflow entries' pointer at 0x18, and `{u32 id, u32 value}` entries
/// from [`RM_HEADER`], inline first.
const RM_EMPTY: u32 = 1;
const RM_POINTS: u32 = 3;
const RM_TYPE_OFFSET: u64 = 8;
const RM_CAPACITY_OFFSET: u64 = 0x10;
const RM_HEADER: usize = 0x24;
const RM_STRIDE: u64 = 0x18;
/// Host type 2 distinguishes a failed queue's fence at value zero from an unfenced sync.
const FENCED: u64 = 2;
/// `NVNsyncWaitResult`.
const ALREADY_SIGNALED: u64 = 0;
const CONDITION_SATISFIED: u64 = 1;
const TIMEOUT_EXPIRED: u64 = 2;
const WAIT_FAILED: u64 = 3;
/// `NVN_WAIT_TIMEOUT_MAXIMUM` waits without end.
const NO_TIMEOUT: u64 = u64::MAX;
/// The most handles one `nvnQueueSubmitCommands` reads.
pub(crate) const MAX_SUBMITTED: u64 = 4096;

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    ("nvnSyncInitialize", Entry::Call(initialize)),
    (
        "nvnSyncInitializeFromNvRmSyncNVX",
        Entry::Call(initialize_from_rm),
    ),
    ("nvnSyncGetNvRmSyncNVX", Entry::Call(get_rm)),
    ("nvnSyncFinalize", Entry::NOTHING),
    ("nvnSyncSetDebugLabel", Entry::NOTHING),
    ("nvnSyncWait", Entry::Call(wait)),
    ("nvnQueueFenceSync", Entry::Call(fence_sync)),
    ("nvnQueueWaitSync", Entry::Call(queue_wait)),
    ("nvnQueueSubmitCommands", Entry::Call(submit_commands)),
    ("nvnQueueFlush", Entry::Call(flush)),
    ("nvnQueueFinish", Entry::Call(finish)),
];

/// `nvnSyncInitialize(sync, device)`.
fn initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let sync = guest::argument(call, 0);
    driver
        .memory()
        .device_view()
        .write_untracked(sync, &[0; OBJECT_END])
        .map_err(|error| call.fail(Box::new(error)))?;
    guest::set_result(call, 1);
    Ok(())
}

/// `nvnQueueFenceSync(queue, sync, condition, flags)`.
fn fence_sync(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    // Both flag variants publish after preceding writes; the condition is unused.
    let [queue, sync, _, _] = guest::arguments(call);
    let queue = objects::load_id(call, queue, "queue")?;
    let value = driver
        .queue_fence(&mut claim, queue)
        .map_err(|error| call.fail(error))?;
    write_value(call, driver, sync, value)
}

/// Publishes `released`, the fence value of the acquired texture's last presentation, in the
/// opaque sync of a window acquisition. The display releases a slot only after the renderer
/// submitted that presentation's composition, which ends with a barrier from its reads of the
/// texture to later writes, so a queue's wait on the sync is met in queue order; a CPU wait lasts
/// until the GPU completed the presentation.
pub(crate) fn signal_acquired(
    call: &mut HostCall<'_>,
    driver: &Driver,
    sync: u64,
    released: u64,
) -> Result {
    write_value(call, driver, sync, released)
}

/// `nvnQueueSubmitCommands(queue, count, handles)`.
fn submit_commands(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [_, count, handles] = guest::arguments(call);
    if count > MAX_SUBMITTED {
        return Err(call.fail(unsupported(
            "nvnQueueSubmitCommands",
            "too many command handles",
        )));
    }
    driver.inline_gate.check_once(call)?;
    let queue = guest::argument(call, 0);
    let queue = objects::load_id(call, queue, "queue")?;
    driver
        .submissions()
        .commands(call, driver, queue, count, handles)?;
    driver.wake_executor();
    Ok(())
}

/// `nvnSyncWait(sync, timeout)`, with the timeout in nanoseconds.
fn wait(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [sync, timeout] = guest::arguments(call);
    let (value, kind) = read_value(call, driver, sync)?;
    let reached = if kind as u32 == IMPORTED {
        wait_imported(
            call,
            driver,
            sync,
            (kind >> 32) as u32,
            timeout,
            "nvnSyncWait",
        )?
    } else {
        if value == 0 && kind != FENCED {
            guest::set_result(call, WAIT_FAILED);
            return Ok(());
        }
        let Some(reached) = wait_host(call, driver, value, timeout)? else {
            guest::set_result(call, WAIT_FAILED);
            return Ok(());
        };
        reached
    };
    let result = match reached {
        Reached::Already => ALREADY_SIGNALED,
        Reached::Now => CONDITION_SATISFIED,
        Reached::TimedOut => TIMEOUT_EXPIRED,
        Reached::Interrupted => {
            call.restart();
            return Ok(());
        }
    };
    guest::set_result(call, result);
    Ok(())
}

/// What decoding a submission's submission-time commands writes into: the flat execution chunks
/// to patch in place, the retained recordings they name, the reserved fences, deferred bind
/// arrays, event releases and waits; and the queue with its pending waits and event releases.
pub(crate) struct Decoded<'a> {
    pub(crate) chunks: &'a mut [commands::ExecChunk],
    pub(crate) recordings: &'a [Arc<commands::Recording>],
    pub(crate) at_submit: &'a [commands::PendingAtSubmit],
    pub(crate) fences: &'a [(u64, super::timeline::Dependency)],
    pub(crate) deferred: &'a mut Vec<u8>,
    pub(crate) releases: &'a mut Vec<ReleaseStep>,
    pub(crate) waits: &'a mut Vec<Wait>,
    pub(crate) queue: u32,
    pub(crate) pending_syncs: u64,
}

/// Whether a submission's plan holds a wait or an event release, which its queue's submitted sync
/// count orders.
pub(crate) fn orders_queue(driver: &Driver, plan: &commands::ExecutionPlan) -> bool {
    plan.at_submit.iter().any(|pending| {
        let entry = plan.recordings[pending.recording as usize]
            .command(pending.command)
            .entry();
        driver
            .run(usize::from(entry))
            .is_some_and(Run::orders_queue)
    })
}

/// Decodes every submission-time command collected during `commands::reach`, patching its slot in
/// `decoded.chunks` in place.
pub(crate) fn decode(
    call: &mut HostCall<'_>,
    driver: &Driver,
    decoded: &mut Decoded<'_>,
) -> Result {
    let Decoded {
        chunks,
        recordings,
        at_submit,
        fences,
        deferred,
        releases,
        waits,
        queue,
        pending_syncs,
    } = decoded;
    let mut steps = SubmitSteps {
        fences,
        deferred,
        releases,
        waits,
        queue: *queue,
        pending_syncs: *pending_syncs,
        fence_index: 0,
    };
    for pending in at_submit.iter() {
        let recording = &recordings[pending.recording as usize];
        chunks[pending.chunk_index as usize] =
            steps.decode(call, driver, recording, pending.recording, pending.command)?;
    }
    Ok(())
}

/// The batch arrays the commands decoded at submission append to, and the next of the batch's
/// reserved fences.
struct SubmitSteps<'a> {
    fences: &'a [(u64, super::timeline::Dependency)],
    deferred: &'a mut Vec<u8>,
    releases: &'a mut Vec<ReleaseStep>,
    waits: &'a mut Vec<Wait>,
    queue: u32,
    /// The queue's waits and event releases pending before the batch.
    pending_syncs: u64,
    fence_index: u32,
}
impl SubmitSteps<'_> {
    /// Decodes the command of `recording`, the batch's recording `named`, whose record starts at
    /// word `index`, returning the chunk that replaces its placeholder in the batch.
    fn decode(
        &mut self,
        call: &mut HostCall<'_>,
        driver: &Driver,
        recording: &commands::Recording,
        named: u32,
        index: u32,
    ) -> Result<commands::ExecChunk> {
        let command = recording.command(index);
        let run = driver
            .run(usize::from(command.entry()))
            .expect("recorded commands have an execution kind");
        match run {
            Run::Deferred { item_bytes, .. } => {
                let [_, _, count, array] = command.arguments();
                if count > MAX_ITEMS {
                    return Err(call.fail(unsupported(
                        super::entries::name(usize::from(command.entry())),
                        "more than 1024 deferred items",
                    )));
                }
                let length = count as usize * item_bytes as usize;
                let start = self.deferred.len();
                if start.saturating_add(length) > u32::MAX as usize {
                    return Err(call.fail(unsupported(
                        super::entries::name(usize::from(command.entry())),
                        "deferred bind data exceeds 4 GiB",
                    )));
                }
                self.deferred.reserve(length);
                copy(call, array, length, self.deferred)?;
                Ok(commands::ExecChunk::Deferred {
                    recording: named,
                    command: index,
                    data_start: start as u32,
                    data_end: self.deferred.len() as u32,
                })
            }
            Run::FenceSync => {
                if let Some(value) = driver.timeline().failed_issue() {
                    write_value(call, driver, command.argument(0), value)?;
                    Ok(commands::ExecChunk::Skip)
                } else {
                    let index = self.fence_index;
                    self.fence_index += 1;
                    let value = self.fences[index as usize].0;
                    write_value(call, driver, command.argument(0), value)?;
                    Ok(commands::ExecChunk::Fence(index))
                }
            }
            run if run.orders_queue() => self.decode_sync(call, driver, run, command),
            Run::CallCommands => unreachable!("the recording plan indexes sync commands"),
            _ => unreachable!("ordinary commands form ranges"),
        }
    }
    /// Decodes a wait or an event release, adding it to the batch's waits or releases.
    fn decode_sync(
        &mut self,
        call: &mut HostCall<'_>,
        driver: &Driver,
        run: Run,
        command: &super::record::Command,
    ) -> Result<commands::ExecChunk> {
        match run {
            Run::WaitSync => {
                // Reading here fixes the dependency even if this sync is fenced again.
                let sync = command.argument(0);
                let (value, kind) = read_value(call, driver, sync)?;
                if kind as u32 == IMPORTED {
                    let (points, count) = imported_points(
                        call,
                        driver,
                        sync,
                        (kind >> 32) as u32,
                        "nvnCommandBufferWaitSync",
                    )?;
                    if count != 0 {
                        let acquire = queue_acquire(call, driver, &points[..count])?;
                        let index = self.waits.len() as u32;
                        self.waits.push(Wait::GuestSync(Box::new(acquire)));
                        return Ok(commands::ExecChunk::Wait(index));
                    }
                } else if let Some(dependency) = driver.timeline().dependency(value) {
                    let index = self.waits.len() as u32;
                    self.waits.push(Wait::HostSync(dependency));
                    return Ok(commands::ExecChunk::Wait(index));
                }
                Ok(commands::ExecChunk::Skip)
            }
            Run::SignalEvent => {
                // Omitting the flush changes no value; host releases order preceding writes.
                let [address, mode, location, _, value, pool] = command.arguments();
                let release = super::event::Release {
                    storage: super::event::Storage {
                        address,
                        pool: pool as u32,
                    },
                    mode,
                    value: value as u32,
                };
                if driver.timeline().failed_issue().is_none() {
                    let fence = self.fence_index;
                    self.fence_index += 1;
                    let index = self.releases.len() as u32;
                    self.releases.push(ReleaseStep {
                        release,
                        location,
                        fence,
                    });
                    Ok(commands::ExecChunk::Release(index))
                } else {
                    Ok(commands::ExecChunk::Skip)
                }
            }
            Run::WaitEvent => {
                let [address, mode, value, pool, cpu_can_signal] = command.arguments();
                let index = self.waits.len() as u32;
                let first_sync =
                    self.pending_syncs == 0 && self.waits.is_empty() && self.releases.is_empty();
                let cpu_signals = match (cpu_can_signal != 0, first_sync) {
                    (false, _) => super::event::CpuSignals::Never,
                    (true, true) => super::event::CpuSignals::FromSubmission,
                    (true, false) => super::event::CpuSignals::FromFirstLook,
                };
                let acquire = super::event::Acquire {
                    storage: super::event::Storage {
                        address,
                        pool: pool as u32,
                    },
                    cpu_signals,
                    mode,
                    value: value as u32,
                };
                if cpu_signals == super::event::CpuSignals::FromSubmission {
                    driver
                        .submissions()
                        .published_waits
                        .publish(self.queue as usize, acquire);
                }
                self.waits.push(Wait::Event(acquire));
                Ok(commands::ExecChunk::Wait(index))
            }
            _ => unreachable!("only the commands `Run::orders_queue` names order their queue"),
        }
    }
}

/// `nvnQueueWaitSync(queue, sync)`: captures the dependency before later submissions.
fn queue_wait(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let [queue, sync] = guest::arguments(call);
    let queue = objects::load_id(call, queue, "queue")?;
    let (value, kind) = read_value(call, driver, sync)?;
    if kind as u32 == IMPORTED {
        let (points, count) =
            imported_points(call, driver, sync, (kind >> 32) as u32, "nvnQueueWaitSync")?;
        if count != 0 {
            let wait = Wait::GuestSync(Box::new(queue_acquire(call, driver, &points[..count])?));
            let pools = driver.pool_ranges();
            submit_wait(
                call,
                driver,
                &mut claim,
                queue,
                InlineStep::Wait(wait),
                Some(pools),
            )?;
        }
        guest::set_result(call, 1);
        return Ok(());
    }
    let valid = value != 0 && driver.timeline().failed(value).is_none();
    if valid && let Some(dependency) = driver.timeline().dependency(value) {
        submit_wait(
            call,
            driver,
            &mut claim,
            queue,
            InlineStep::Wait(Wait::HostSync(dependency)),
            None,
        )?;
    }
    guest::set_result(call, u64::from(valid));
    Ok(())
}

/// `nvnQueueFinish(queue)`: waits for every submission so far.
fn finish(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let queue = guest::argument(call, 0);
    let queue = objects::load_id(call, queue, "queue")?;
    if !finish_queue(call, driver, queue)? {
        call.restart();
    }
    Ok(())
}

/// `nvnQueueFlush(queue)`: the work submitted so far starts on the GPU.
fn flush(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let queue = guest::argument(call, 0);
    let queue = objects::load_id(call, queue, "queue")?;
    driver
        .flush(&mut claim, queue)
        .map_err(|error| call.fail(error))?;
    Ok(())
}

/// Completes the queue; false means the kernel interrupted the wait.
pub(crate) fn finish_queue(call: &mut HostCall<'_>, driver: &Driver, queue: u32) -> Result<bool> {
    if driver.timeline().failure().is_some() {
        return Ok(true);
    }
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(false);
    };
    let value = driver
        .queue_fence(&mut claim, queue)
        .map_err(|error| call.fail(error))?;
    Ok(driver
        .timeline()
        .wait(value, NO_TIMEOUT)
        .map_err(|error| call.fail(error))?
        != Reached::Interrupted)
}

/// Queues `step`, a wait of `queue`, holding the queue's submitted sync count around its
/// publication. A failed submission adds nothing to the count.
fn submit_wait(
    call: &mut HostCall<'_>,
    driver: &Driver,
    claim: &mut WorkClaim<'_>,
    queue: u32,
    step: InlineStep,
    pools: Option<super::pools::PoolRanges>,
) -> Result {
    let held = driver.submissions().hold_syncs(queue);
    let submitted = driver.submit(
        claim,
        Work::Commands {
            queue,
            steps: Steps::Inline {
                step: Some(step),
                pools,
            },
        },
    );
    if submitted.is_ok() {
        held.add(1);
    }
    submitted.map_err(|error| call.fail(error))
}

/// Sync metadata is host-owned object state, not pool data consumed by the GPU.
fn write_value(call: &mut HostCall<'_>, driver: &Driver, sync: u64, value: u64) -> Result {
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&value.to_le_bytes());
    bytes[KIND..].copy_from_slice(&FENCED.to_le_bytes());
    driver
        .memory()
        .device_view()
        .write_untracked(sync, &bytes)
        .map_err(|error| call.fail(Box::new(error)))
}

fn read_value(call: &mut HostCall<'_>, driver: &Driver, sync: u64) -> Result<(u64, u64)> {
    let mut bytes = [0; OBJECT_END];
    driver
        .memory()
        .device_view()
        .read_untracked(sync + VALUE, &mut bytes)
        .map_err(|error| call.fail(Box::new(error)))?;
    Ok((
        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[KIND..].try_into().unwrap()),
    ))
}

/// Shares the host fence failure and interruption behavior of `nvnSyncWait`.
fn wait_host(
    call: &mut HostCall<'_>,
    driver: &Driver,
    value: u64,
    timeout: u64,
) -> Result<Option<Reached>> {
    match driver.timeline().wait(value, timeout) {
        Ok(reached) => Ok(Some(reached)),
        Err(error) if error.downcast_ref::<FenceFailure>().is_some() => Ok(None),
        Err(error) => Err(call.fail(error)),
    }
}

/// `nvnSyncInitializeFromNvRmSyncNVX(sync, device, rm)`: copy before the caller closes rm.
fn initialize_from_rm(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [sync, device, rm] = guest::arguments(call);
    let mut bytes = [0; POINTS as usize + 8 * MAX_POINTS];
    bytes[..8].copy_from_slice(&device.to_le_bytes());
    bytes[KIND..KIND + 4].copy_from_slice(&IMPORTED.to_le_bytes());
    let mut count = 0;
    if rm != 0 {
        let mut header = [0; RM_HEADER];
        driver
            .memory()
            .device_view()
            .read_untracked(rm, &mut header)
            .map_err(|error| call.fail(Box::new(error)))?;
        let word = |at| u32::from_le_bytes(header[at..at + 4].try_into().unwrap());
        if matches!(word(8), RM_EMPTY | RM_POINTS) {
            count = word(12);
            if count > MAX_POINTS as u32 {
                return Err(call.fail(unsupported(
                    "nvnSyncInitializeFromNvRmSyncNVX",
                    "more than four imported syncpoints",
                )));
            }
            let capacity = word(16);
            let overflow = u64::from_le_bytes(header[24..32].try_into().unwrap());
            let overflow_capacity = word(32);
            for index in 0..count {
                let address = if index < capacity {
                    rm + RM_HEADER as u64 + RM_STRIDE * u64::from(index)
                } else {
                    if overflow == 0 || index - capacity >= overflow_capacity {
                        return Err(call.fail(unsupported(
                            "nvnSyncInitializeFromNvRmSyncNVX",
                            "an NvRmSync entry outside its storage capacity",
                        )));
                    }
                    overflow + RM_STRIDE * u64::from(index - capacity)
                };
                let start = POINTS as usize + 8 * index as usize;
                driver
                    .memory()
                    .device_view()
                    .read_untracked(address, &mut bytes[start..start + 8])
                    .map_err(|error| call.fail(Box::new(error)))?;
            }
        }
    }
    bytes[12..16].copy_from_slice(&count.to_le_bytes());
    // The native entry clears 0x20 bytes, then copies just the pairs it retains.
    let end = (POINTS as usize + 8 * count as usize).max(0x20);
    driver
        .memory()
        .device_view()
        .write_untracked(sync, &bytes[..end])
        .map_err(|error| call.fail(Box::new(error)))?;
    guest::set_result(call, 1);
    Ok(())
}

/// `nvnSyncGetNvRmSyncNVX(sync, rm)`: finish host work before returning an empty fence.
fn get_rm(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [sync, rm] = guest::arguments(call);
    let (value, kind) = read_value(call, driver, sync)?;
    if kind as u32 == IMPORTED {
        let reached = wait_imported(
            call,
            driver,
            sync,
            (kind >> 32) as u32,
            NO_TIMEOUT,
            "nvnSyncGetNvRmSyncNVX",
        )?;
        if reached == Reached::Interrupted {
            call.restart();
            return Ok(());
        }
    } else if kind == FENCED {
        let Some(reached) = wait_host(call, driver, value, NO_TIMEOUT)? else {
            guest::set_result(call, 0);
            return Ok(());
        };
        if reached == Reached::Interrupted {
            call.restart();
            return Ok(());
        }
    } else if kind > 1 {
        guest::set_result(call, 0);
        return Ok(());
    }
    // Type 1 needs no class pointer when the guest closes this completed fence.
    // On Switch 2 (API 231), `nn::movie` unconditionally calls
    // `NvRmSyncExtractSyncpoint(rm, 0, &fence)` after `nvnSyncGetNvRmSyncNVX`
    // on a fenced sync and aborts if `count == 0`. Publishing one already-reached
    // syncpoint in the caller's inline slot satisfies `NvRmSyncExtractSyncpoint`
    // while keeping `type = RM_EMPTY` so `NvRmSyncClose` skips any vtable call.
    let count = if driver.release().family.switch2 && kind == FENCED {
        let mut cap_bytes = [0; 4];
        driver
            .memory()
            .device_view()
            .read_untracked(rm + RM_CAPACITY_OFFSET, &mut cap_bytes)
            .map_err(|error| call.fail(Box::new(error)))?;
        let capacity = u32::from_le_bytes(cap_bytes);
        if capacity >= 1 {
            let reached_value = driver.syncpoints().value(0).unwrap_or(0);
            let mut entry = [0; 8];
            entry[4..8].copy_from_slice(&reached_value.to_le_bytes());
            driver
                .memory()
                .device_view()
                .write_untracked(rm + RM_HEADER as u64, &entry)
                .map_err(|error| call.fail(Box::new(error)))?;
            1u32
        } else {
            0u32
        }
    } else {
        0u32
    };
    // The type and the entry count that follows it.
    let mut output = [0; 8];
    output[..4].copy_from_slice(&RM_EMPTY.to_le_bytes());
    output[4..8].copy_from_slice(&count.to_le_bytes());
    driver
        .memory()
        .device_view()
        .write_untracked(rm + RM_TYPE_OFFSET, &output)
        .map_err(|error| call.fail(Box::new(error)))?;
    guest::set_result(call, 1);
    Ok(())
}

/// The snapshot of an imported dependency at the CPU wait or submission boundary.
#[cold]
fn imported_points(
    call: &mut HostCall<'_>,
    driver: &Driver,
    sync: u64,
    count: u32,
    entry: &'static str,
) -> Result<([(u32, u32); MAX_POINTS], usize)> {
    if count > MAX_POINTS as u32 {
        return Err(call.fail(unsupported(entry, "more than four imported syncpoints")));
    }
    let mut bytes = [0; 8 * MAX_POINTS];
    driver
        .memory()
        .device_view()
        .read_untracked(sync + POINTS, &mut bytes[..8 * count as usize])
        .map_err(|error| call.fail(Box::new(error)))?;
    let count = count as usize;
    let mut points = [(0, 0); MAX_POINTS];
    for (point, pair) in points[..count].iter_mut().zip(bytes.chunks_exact(8)) {
        *point = (
            u32::from_le_bytes(pair[..4].try_into().unwrap()),
            u32::from_le_bytes(pair[4..].try_into().unwrap()),
        );
    }
    Ok((points, count))
}

/// Owns guest syncpoint registrations until this dependency completes or its work is discarded.
/// The callbacks share only the completion count; each registration is cancelled on drop.
pub(crate) struct ImportedAcquire {
    remaining: Arc<AtomicUsize>,
    _waiters: [Option<SyncpointWaiter>; MAX_POINTS],
}
impl ImportedAcquire {
    #[cold]
    fn new(
        driver: &Driver,
        points: &[(u32, u32)],
        wake: impl FnOnce() + Clone + Send + 'static,
    ) -> std::result::Result<Self, jinnxd_gpu::HostDriverError> {
        let remaining = Arc::new(AtomicUsize::new(points.len()));
        let mut waiters = std::array::from_fn(|_| None);
        for (index, &(id, value)) in points.iter().enumerate() {
            let remaining = remaining.clone();
            let wake = wake.clone();
            waiters[index] = driver.syncpoints().register(id, value, move || {
                if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                    wake();
                }
            })?;
        }
        Ok(Self {
            remaining,
            _waiters: waiters,
        })
    }
    pub(crate) fn reached(&self) -> bool {
        self.remaining.load(Ordering::Acquire) == 0
    }
}

#[cold]
fn queue_acquire(
    call: &mut HostCall<'_>,
    driver: &Driver,
    points: &[(u32, u32)],
) -> Result<ImportedAcquire> {
    let timeline = driver.timeline().clone();
    ImportedAcquire::new(driver, points, move || timeline.wake_executor())
        .map_err(|error| call.fail(error))
}

#[cold]
fn wait_imported(
    call: &mut HostCall<'_>,
    driver: &Driver,
    sync: u64,
    count: u32,
    timeout: u64,
    entry: &'static str,
) -> Result<Reached> {
    let (points, count) = imported_points(call, driver, sync, count, entry)?;
    if count == 0 {
        return Ok(Reached::Already);
    }
    let (readable, writable) = driver.timeline().host_wait_event();
    let acquire = ImportedAcquire::new(driver, &points[..count], move || writable.signal())
        .map_err(|error| call.fail(error))?;
    if acquire.reached() {
        return Ok(Reached::Already);
    }
    let mut remaining = timeout;
    loop {
        let slice = remaining.min(i64::MAX as u64);
        let end = wait_in_host_function(
            &readable,
            if timeout == NO_TIMEOUT {
                -1
            } else {
                slice as i64
            },
        )
        .map_err(|error| call.fail(Box::new(error)))?;
        match end {
            HostWait::Interrupted => return Ok(Reached::Interrupted),
            HostWait::Signaled => return Ok(Reached::Now),
            HostWait::TimedOut if acquire.reached() => return Ok(Reached::Now),
            HostWait::TimedOut if remaining > slice => remaining -= slice,
            HostWait::TimedOut => return Ok(Reached::TimedOut),
        }
    }
}
