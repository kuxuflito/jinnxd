//! Runs the QMDs a scheduling action makes ready, on the channel whose method
//! made them ready.
use super::{
    Batched, ChannelContext, ComputeCompiler, Devices, GuestResources, OrderingEffects,
    ThreedError, compute_dispatch, flush, macro_symbols, release, signal_after_counters,
    transfer_error,
};
use crate::compute::{GroupCounts, QmdTracking, dispatches_any_group_counts};
use crate::compute_qmd::{
    DependentAction, FIRST_GROUP_COUNT_WORD, GROUP_COUNT_WORDS, QmdError, QmdField,
};
use crate::compute_schedule::{QmdAction, QmdScheduler, ScheduleError};
use crate::macro_values::{self, Home};
use crate::{GpuArchitecture, TransferSink};

/// Most QMDs one method may run, its own and their dependents'.
const MAXIMUM_RUNS: usize = 256;
/// The bytes of a QMD.
const QMD_BYTES: u64 = 256;
/// The byte offset of a QMD's group counts, and the bytes of their words.
const GROUP_COUNTS: u64 = FIRST_GROUP_COUNT_WORD as u64 * 4;
const GROUP_COUNT_BYTES: u64 = GROUP_COUNT_WORDS as u64 * 4;
/// The bytes a dispatch reads of each group count word: the width, and the
/// low halves of the height and depth words.
const GROUP_COUNT_SIZES: [u64; GROUP_COUNT_WORDS] = [4, 2, 2];
/// The channel a QMD runs on.
pub(super) struct Channel<'a, 'r> {
    pub(super) devices: &'a mut Devices,
    pub(super) context: &'a ChannelContext,
    pub(super) resources: &'a mut GuestResources<'r>,
    pub(super) compiler: &'a ComputeCompiler,
}

/// Writes the class's inline QMD to its address, ordered as an
/// inline-to-memory write, then schedules it when the load does.
pub(super) fn load_inline(
    mut channel: Channel<'_, '_>,
    qmds: &mut QmdScheduler,
) -> Result<(), ThreedError> {
    let crate::compute::InlineQmd {
        address,
        bytes,
        schedule,
        homes,
    } = channel.devices.compute.inline_qmd();
    let mut ordering = OrderingEffects::new(channel.context, GpuArchitecture::Ampere);
    channel
        .devices
        .transfers
        .with_sink(channel.resources, &mut ordering, |sink| {
            sink.write(address, &bytes, true)
        })
        .map_err(transfer_error)?;
    ordering.signal_after_counters(channel.resources)?;
    if homes.iter().any(Option::is_some) {
        copy_homes(&mut channel, address, &homes)?;
    }
    if !schedule {
        return Ok(());
    }
    apply(channel, qmds, address, QmdAction::Schedule)
}

/// Copies the values of a loaded QMD's symbolic words from their homes over
/// the zeros the QMD's write left, a run of consecutive homes at a time.
fn copy_homes(
    channel: &mut Channel<'_, '_>,
    address: u64,
    homes: &[Option<Home>; GROUP_COUNT_WORDS],
) -> Result<(), ThreedError> {
    flush(
        channel.devices,
        channel.context,
        channel.resources,
        channel.compiler,
        Batched::DrawsAndUniforms,
    )?;
    let values = macro_symbols::values(channel.devices, channel.resources)?;
    let mut word = 0;
    while word < homes.len() {
        let Some(home) = homes[word] else {
            word += 1;
            continue;
        };
        let mut count = 1;
        while homes
            .get(word + count)
            .is_some_and(|next| *next == Some(home.offset(count as u8)))
        {
            count += 1;
        }
        let destination = macro_values::guest_range(
            channel.resources,
            address + GROUP_COUNTS + word as u64 * 4,
            count as u64 * 4,
            true,
        )?;
        macro_values::copy(
            channel.resources,
            values.range(home, count as i32),
            destination,
        )?;
        word += count;
    }
    Ok(())
}

/// The GPU range a QMD's dispatch reads its group counts from, when the GPU
/// wrote them and guest memory does not hold them yet: the channel's
/// dispatch argument slot, which receives the width and the low halves of
/// the height and depth words.
fn gpu_group_counts(
    devices: &mut Devices,
    context: &ChannelContext,
    resources: &mut GuestResources<'_>,
    compiler: &ComputeCompiler,
    address: u64,
) -> Result<jinnxd_vulkan::gal::BufferRange, ThreedError> {
    flush(
        devices,
        context,
        resources,
        compiler,
        Batched::DrawsAndUniforms,
    )?;
    let values = macro_symbols::values(devices, resources)?;
    let slot = values.dispatch_arguments();
    resources
        .renderer_resources
        .gal
        .pipeline()
        .clear_buffer(slot, 0)
        .map_err(ThreedError::backend)?;
    for (index, size) in GROUP_COUNT_SIZES.into_iter().enumerate() {
        let source = macro_values::guest_range(
            resources,
            address + GROUP_COUNTS + index as u64 * 4,
            size,
            false,
        )?;
        let destination = jinnxd_vulkan::gal::BufferRange::new(
            slot.buffer,
            slot.offset + index as i32 * 4,
            size as i32,
        );
        macro_values::copy(resources, source, destination)?;
    }
    Ok(slot)
}

/// How the back reads the QMD at `address`. Guest memory holds what the GPU
/// has not written. A QMD whose group counts alone the GPU wrote dispatches
/// them from GPU memory where the host takes every count; any other GPU
/// write to it is read with tracking, which waits for it.
fn qmd_read(
    resources: &GuestResources<'_>,
    architecture: GpuArchitecture,
    address: u64,
) -> Result<QmdRead, ThreedError> {
    if architecture == GpuArchitecture::Maxwell {
        return Ok(QmdRead::Memory);
    }
    let counts_end = GROUP_COUNTS + GROUP_COUNT_BYTES;
    let [before, counts, after] = resources
        .buffers
        .parts_modified(
            resources.maps,
            address,
            [GROUP_COUNTS, GROUP_COUNT_BYTES, QMD_BYTES - counts_end],
        )
        .map_err(ThreedError::backend)?;
    if before || after {
        return Ok(QmdRead::Tracked);
    }
    if !counts {
        return Ok(QmdRead::Memory);
    }
    Ok(
        if dispatches_any_group_counts(resources.renderer_resources.gal.device()) {
            QmdRead::GpuCounts
        } else {
            QmdRead::Tracked
        },
    )
}

/// How the back reads a QMD.
#[derive(Clone, Copy, PartialEq, Eq)]
enum QmdRead {
    /// Guest memory holds it.
    Memory,
    /// Guest memory holds all of it except the group counts, which the
    /// dispatch reads from GPU memory.
    GpuCounts,
    /// The GPU wrote it: a tracked read waits for the writes.
    Tracked,
}
impl QmdRead {
    /// How the read meets the GPU's writes.
    fn tracking(self) -> QmdTracking {
        match self {
            Self::Memory | Self::GpuCounts => QmdTracking::Untracked,
            Self::Tracked => QmdTracking::Tracked,
        }
    }
}

/// Applies `action` to the QMD at `address`, then runs every QMD that
/// becomes ready, and the actions of their dependents, in order.
pub(super) fn apply(
    channel: Channel<'_, '_>,
    qmds: &mut QmdScheduler,
    address: u64,
    action: QmdAction,
) -> Result<(), ThreedError> {
    let Channel {
        devices,
        context,
        resources,
        compiler,
    } = channel;
    // Each run takes its action and adds at most its dependent's, so one
    // pending action is enough.
    let mut next = Some((address, action));
    let mut from_dependent = false;
    let mut runs = 0;
    while let Some((address, action)) = next.take() {
        // The schedule's read and the run's read of the same QMD meet the
        // same GPU writes: nothing is recorded between them.
        let mut read = None;
        let ready = qmds.apply(address, action, || {
            let classified = qmd_read(resources, devices.architecture, address)?;
            read = Some(classified);
            let tracking = classified.tracking();
            let Some(qmd) = devices
                .compute
                .read_scheduled_qmd(address, resources, tracking)?
            else {
                return Ok(None);
            };
            // Whether a dependent QMD's schedule counts as the scheduling
            // PCAS such a QMD waits for is not documented.
            if from_dependent && qmd.requires_scheduling_pcas() {
                return Err(ThreedError::backend(QmdError::Unsupported {
                    field: QmdField::RequireSchedulingPcas,
                    value: 1,
                }));
            }
            Ok(Some(qmd.dependence_counter()))
        })?;
        if !ready {
            continue;
        }
        runs += 1;
        if runs > MAXIMUM_RUNS {
            return Err(ScheduleError::ChainLimit.into());
        }
        // Read again: the program may patch a release while the QMD waits.
        let read = match read {
            Some(read) => read,
            None => qmd_read(resources, devices.architecture, address)?,
        };
        let qmd = devices
            .compute
            .read_qmd(address, resources, read.tracking())?;
        if read == QmdRead::GpuCounts {
            let counts = gpu_group_counts(devices, context, resources, compiler, address)?;
            compute_dispatch(
                devices,
                &qmd,
                GroupCounts::Gpu(counts),
                context,
                resources,
                compiler,
            )?;
        } else if !qmd.is_empty_grid() {
            compute_dispatch(
                devices,
                &qmd,
                GroupCounts::Qmd,
                context,
                resources,
                compiler,
            )?;
        } else if qmd.releases().next().is_some() {
            // An empty grid dispatches nothing, and its release follows the
            // 3D engine's deferred draws as a dispatch's does.
            flush(devices, context, resources, compiler, Batched::Draws)?;
        }
        if qmd.releases().next().is_some() {
            resources.apply_address_writes()?;
        }
        for completion in qmd.releases() {
            let held = release(context, completion, GpuArchitecture::Ampere);
            signal_after_counters(held, resources)?;
            context.advance_sequence();
        }
        next = qmd.dependent().map(|(dependent, kind)| {
            (
                dependent,
                match kind {
                    DependentAction::Schedule => QmdAction::Schedule,
                    DependentAction::DecrementDependence => QmdAction::DecrementDependence(1),
                },
            )
        });
        from_dependent = true;
    }
    Ok(())
}
