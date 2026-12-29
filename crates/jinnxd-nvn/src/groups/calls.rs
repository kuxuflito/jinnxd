//! Commands about the recording itself: calls of other recordings, checkpoints and debug
//! markers and groups, which have no effect on the host.
use crate::{
    commands::CallKind,
    entries::Entry,
    record::{Charge, Length, Recorded, Run},
};

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnCommandBufferCallCommands",
        Entry::Record(&Recorded {
            charge: Charge::Calls,
            ..Recorded::with(&[(2, Length::Commands(CallKind::Call))], Run::CallCommands)
        }),
    ),
    (
        "nvnCommandBufferCopyCommands",
        Entry::Record(&Recorded::with(
            &[(2, Length::Commands(CallKind::Copy))],
            Run::CallCommands,
        )),
    ),
    ("nvnCommandBufferInsertCheckpointStatic", Entry::constant(1)),
    (
        "nvnCommandBufferInsertCheckpointDynamic",
        Entry::constant(1),
    ),
    ("nvnCommandBufferInsertDebugMarker", Entry::NOTHING),
    ("nvnCommandBufferInsertDebugMarkerStatic", Entry::NOTHING),
    ("nvnCommandBufferInsertDebugMarkerDynamic", Entry::NOTHING),
    ("nvnCommandBufferPushDebugGroup", Entry::NOTHING),
    ("nvnCommandBufferPushDebugGroupStatic", Entry::NOTHING),
    ("nvnCommandBufferPushDebugGroupDynamic", Entry::NOTHING),
    ("nvnCommandBufferPopDebugGroup", Entry::NOTHING),
    ("nvnCommandBufferPopDebugGroupId", Entry::NOTHING),
];

pub(crate) const SWITCH2_ENTRIES: &[(&str, Entry)] = &[
    // Split debug annotations have no effect on execution.
    ("nvnCommandBufferInsertDebugMarkerGraphics", Entry::NOTHING),
    ("nvnCommandBufferInsertDebugMarkerCompute", Entry::NOTHING),
    ("nvnCommandBufferPushDebugGroupGraphics", Entry::NOTHING),
    ("nvnCommandBufferPushDebugGroupCompute", Entry::NOTHING),
    ("nvnCommandBufferPopDebugGroupGraphics", Entry::NOTHING),
    ("nvnCommandBufferPopDebugGroupCompute", Entry::NOTHING),
    // Workload priority has no effect on execution.
    (
        "nvnCommandBufferSetGraphicsWorkloadPriority",
        Entry::NOTHING,
    ),
    ("nvnCommandBufferSetComputeWorkloadPriority", Entry::NOTHING),
];
