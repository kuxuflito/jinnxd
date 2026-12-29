//! Transform feedback: the buffer bindings and the commands that switch capture on and off,
//! which write and load the control buffer's positions (`draw::transform_feedback`).
use crate::{
    entries::Entry,
    executor::Executor,
    record::{Charge, Command, Dispatch, Length, Recorded, Run},
    unsupported::unsupported,
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};

const BIND: &str = "nvnCommandBufferBindTransformFeedbackBuffer";
const BIND_RANGES: &str = "nvnCommandBufferBindTransformFeedbackBuffers";
const BEGIN: &str = "nvnCommandBufferBeginTransformFeedback";
const END: &str = "nvnCommandBufferEndTransformFeedback";
const PAUSE: &str = "nvnCommandBufferPauseTransformFeedback";
const RESUME: &str = "nvnCommandBufferResumeTransformFeedback";
/// `NVNbufferRange`: an address and a size.
const RANGE: u32 = 16;

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        BIND,
        Entry::Record(
            &Recorded {
                charge: Charge::Fixed(24),
                ..Recorded::plain(Run::State(Dispatch::Call(bind)))
            }
            .taking(3, 0),
        ),
    ),
    (
        BIND_RANGES,
        Entry::Record(
            &Recorded::with(
                &[(
                    3,
                    Length::Counted {
                        count: 2,
                        size: RANGE,
                    },
                )],
                Run::State(Dispatch::Call(bind_ranges)),
            )
            .taking(1, 0),
        ),
    ),
    (
        BEGIN,
        Entry::Record(
            &Recorded {
                charge: Charge::Fixed(12),
                ..Recorded::plain(Run::State(Dispatch::Call(begin)))
            }
            .taking(0, 0),
        ),
    ),
    (
        END,
        Entry::Record(
            &Recorded {
                charge: Charge::Fixed(84),
                ..Recorded::plain(Run::Write(end))
            }
            .taking(1, 0),
        ),
    ),
    (
        PAUSE,
        Entry::Record(&Recorded::plain(Run::Write(pause)).taking(1, 0)),
    ),
    (
        RESUME,
        Entry::Record(&Recorded::plain(Run::Write(resume)).taking(1, 0)),
    ),
];

fn bind(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [index, address, size] = command.arguments();
    executor
        .draws
        .bind_transform_feedback_buffer(BIND, (index, address, size))
}

fn bind_ranges(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let first = command.argument(0);
    for (offset, range) in data.chunks_exact(RANGE as usize).enumerate() {
        let (address, size) = range.split_at(8);
        executor.draws.bind_transform_feedback_buffer(
            BIND_RANGES,
            (
                first.saturating_add(offset as u64),
                u64::from_le_bytes(address.try_into().expect("an 8-byte address")),
                u64::from_le_bytes(size.try_into().expect("an 8-byte size")),
            ),
        )?;
    }
    Ok(())
}

fn begin(
    executor: &mut Executor,
    _: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor.draws.begin_transform_feedback()
}

fn end(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let control = command.argument(0);
    if control == 0 {
        return Err(unsupported(
            END,
            "ending transform feedback without a control buffer",
        ));
    }
    executor.draws.end_transform_feedback(END, control, context)
}

/// Without a control buffer, a pause keeps the positions; with one, it ends capture.
fn pause(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    match command.argument(0) {
        0 => {
            executor.draws.pause_transform_feedback();
            Ok(())
        }
        control => executor
            .draws
            .end_transform_feedback(PAUSE, control, context),
    }
}

fn resume(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    executor
        .draws
        .resume_transform_feedback(RESUME, command.argument(0), context)
}
