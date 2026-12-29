//! Queries and counters: counter reports written to guest memory.
use crate::{
    entries::Entry,
    executor::Executor,
    pools::PoolSpan,
    record::{Command, Dispatch, Recorded, Run},
    reports::{REPORT_BYTES, ReportWord},
    unsupported::unsupported,
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_vulkan::{driver::DriverRange, graphics::CounterKind};

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnCommandBufferReportCounter",
        Entry::Record(&Recorded::plain(Run::Write(report_counter)).taking(2, 0)),
    ),
    (
        "nvnCommandBufferResetCounter",
        Entry::Record(&Recorded::plain(Run::State(Dispatch::Call(reset_counter))).taking(1, 0)),
    ),
    (
        "nvnCommandBufferReportValue",
        Entry::Record(&Recorded::plain(Run::Write(report_value)).taking(2, 0)),
    ),
];

fn report_counter(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    const ENTRY: &str = "nvnCommandBufferReportCounter";
    let [counter, address] = command.arguments();
    let kind = match counter {
        // Timestamp reports write a zero value word.
        0 | 16 => return report_value_word(executor, address, 0, ENTRY, context),
        STATISTICS_COUNTERS_LOW..=STATISTICS_COUNTERS_HIGH | ZCULL_STATISTICS
            if reports_statistics_as_zero(executor) =>
        {
            return report_value_word(executor, address, 0, ENTRY, context);
        }
        // Where the host records no captures no draw writes transform feedback, so the count
        // is exactly zero; a known zero needs no stream query and no device support for one.
        TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN if !executor.draws.recorder().records_captures() => {
            return report_value_word(executor, address, 0, ENTRY, context);
        }
        1 => CounterKind::SamplesPassed,
        13 => CounterKind::PrimitivesGenerated,
        TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN => CounterKind::TransformFeedbackPrimitivesWritten,
        _ => return Err(unsupported_counter(ENTRY, counter)),
    };
    require_counter(executor, kind, counter, ENTRY)?;
    let (report, destination) = report_destination(executor, address, ENTRY, context)?;
    let number = executor
        .draws
        .recorder()
        .report_counter(kind, &destination)?;
    record_report(executor, report, ReportWord::Counter(number));
    executor.draws.report_storage_written(report, ENTRY)
}

/// Types 0, 1 and 16 select the same samples-passed reset operation.
fn reset_counter(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    const ENTRY: &str = "nvnCommandBufferResetCounter";
    let counter = command.argument(0);
    let kind = match counter {
        0 | 1 | 16 => CounterKind::SamplesPassed,
        STATISTICS_COUNTERS_LOW..=STATISTICS_COUNTERS_HIGH | ZCULL_STATISTICS
            if reports_statistics_as_zero(executor) =>
        {
            return Ok(());
        }
        // A total that stays zero, as in `report_counter`, needs no reset.
        TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN if !executor.draws.recorder().records_captures() => {
            return Ok(());
        }
        13 => CounterKind::PrimitivesGenerated,
        TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN => CounterKind::TransformFeedbackPrimitivesWritten,
        _ => return Err(unsupported_counter(ENTRY, counter)),
    };
    require_counter(executor, kind, counter, ENTRY)?;
    Ok(executor.draws.recorder().reset_counter(kind)?)
}

/// The pipeline-statistics counters, `NVNcounterType` 2 to 12.
const STATISTICS_COUNTERS_LOW: u64 = 2;
const STATISTICS_COUNTERS_HIGH: u64 = 12;
/// `NVN_COUNTER_TYPE_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN`: the primitives transform feedback
/// wrote to its buffers, which the console counts as the 3D class's streaming primitives
/// succeeded report and resets with its clear. The host counts them where it records
/// captures and reports a known zero on a device that records none.
const TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN: u64 = 14;
/// `NVN_COUNTER_TYPE_ZCULL_STATS`, a statistics counter of the depth-cull unit.
const ZCULL_STATISTICS: u64 = 15;

/// Whether the statistics counters report zero: on Switch 2, where titles
/// report them as telemetry and the console's counts are not reproduced.
/// Other families refuse them.
fn reports_statistics_as_zero(executor: &Executor) -> bool {
    executor.draws.family().switch2
}

fn require_counter(
    executor: &mut Executor,
    kind: CounterKind,
    counter: u64,
    entry: &'static str,
) -> Result<(), HostDriverError> {
    if !executor.draws.recorder().supports_counter(kind) {
        return Err(unsupported_counter(entry, counter));
    }
    Ok(())
}

fn report_value(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [value, address] = command.arguments();
    report_value_word(
        executor,
        address,
        u64::from(value as u32),
        "nvnCommandBufferReportValue",
        context,
    )
}

/// A report whose value word the executor knows: render conditions decide on it, and the
/// recorder writes it into the report's pool memory in command order.
fn report_value_word(
    executor: &mut Executor,
    address: u64,
    value: u64,
    entry: &'static str,
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let (report, destination) = report_destination(executor, address, entry, context)?;
    executor.draws.recorder().report_value(&destination, value);
    record_report(executor, report, ReportWord::Known(value));
    executor.draws.report_storage_written(report, entry)
}

/// Saves rendered texels under the report before placing its destination. The CPU can meet the
/// report inside the epoch, so saves can read the first texels written before it.
fn report_destination(
    executor: &mut Executor,
    address: u64,
    entry: &'static str,
    context: &mut HostDriverContext<'_>,
) -> Result<(PoolSpan, DriverRange), HostDriverError> {
    let report = executor
        .draws
        .pools
        .resolve_range((address, REPORT_BYTES), 1, entry)?;
    executor.draws.save_report_storage(report)?;
    let destination = executor.draws.report_range(report, entry, context)?;
    executor.draws.send_writes();
    Ok((report, destination))
}

fn record_report(executor: &mut Executor, span: PoolSpan, word: ReportWord) {
    let report = executor.next_report();
    executor.draws.record_buffer_report(span, report, word);
}

#[cold]
fn unsupported_counter(entry: &'static str, counter: u64) -> HostDriverError {
    let source = match counter {
        0 | 1 | 16 => "samples-passed reports",
        2 => "input-vertex reports",
        3 => "input-primitive reports",
        4 => "vertex-shader invocation reports",
        5 => "tessellation-control invocation reports",
        6 => "tessellation-evaluation invocation reports",
        7 => "geometry-shader invocation reports",
        8 => "fragment-shader invocation reports",
        9 => "tessellation-evaluation primitive reports",
        10 => "geometry-shader primitive reports",
        11 => "clipper invocation reports",
        12 => "clipper primitive reports",
        13 => "primitives-generated reports",
        TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN => "transform-feedback primitive reports",
        ZCULL_STATISTICS => "depth-cull statistics reports",
        _ => "an unknown counter source",
    };
    unsupported(entry, source)
}
