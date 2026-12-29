//! Compute dispatches.
use crate::{
    entries::{self, Entry},
    executor::{Executor, StateCommand},
    record::{Command, Dispatch, Length, Recorded, Run},
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_vulkan::driver::DispatchCommand;

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnCommandBufferPushComputeConstants",
        Entry::Record(
            &Recorded::with(
                &[(4, Length::ComputePushConstants)],
                Run::State(Dispatch::Direct(StateCommand::PushComputeConstants)),
            )
            .taking(2, 0),
        ),
    ),
    (
        "nvnCommandBufferDispatchCompute",
        Entry::Record(&Recorded::plain(Run::Write(dispatch)).taking(3, 0)),
    ),
    (
        "nvnCommandBufferDispatchComputeIndirect",
        Entry::Record(&Recorded::plain(Run::Write(dispatch_indirect)).taking(1, 0)),
    ),
];

/// Writes the pushed bytes into the compute push block the command names.
#[inline(always)]
pub(crate) fn push_compute(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.push_compute(command, data)
}

/// `nvnCommandBufferDispatchCompute(cmd, groupsX, groupsY, groupsZ)`.
fn dispatch(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [x, y, z] = command.arguments();
    let groups = [x, y, z].map(|count| count as u32);
    let entry = entries::name(usize::from(command.entry()));
    executor.run_resolved(|executor| {
        executor
            .draws
            .dispatch(DispatchCommand::Direct { groups }, entry, context)
    })
}

/// `nvnCommandBufferDispatchComputeIndirect(cmd, indirect)`.
fn dispatch_indirect(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let entry = entries::name(usize::from(command.entry()));
    executor.run_resolved(|executor| {
        executor
            .draws
            .dispatch_indirect(command.argument(0), entry, context)
    })
}
