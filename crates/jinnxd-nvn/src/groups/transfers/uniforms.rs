//! Uniform data copied at recording and applied in execution order.
use crate::{
    commands,
    entries::Driver,
    executor::Executor,
    guest,
    memory::ADDRESS_SPACE_SIZE,
    record::{ARGUMENTS, Command, FLOATS},
    unsupported::unsupported,
    virtual_pools,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};
use jinnxd_gpu::{HostDriverContext, HostDriverError};

const ENTRY: &str = "nvnCommandBufferUpdateUniformBuffer";
const WORD_BYTES: u64 = 4;
/// The observed stream has seven words before its copied payload.
pub(super) const COMMAND_BYTES: u64 = 7 * WORD_BYTES;

/// The source belongs to the game again as soon as the entry returns.
pub(super) fn record_update_uniform(call: &mut HostCall<'_>) -> guest::Result {
    let driver = Driver::enter(call);
    let all: [u64; ARGUMENTS + 1] = guest::arguments(call);
    let [object, buffer, size, offset, data_size, source, ..] = all;
    if data_size == 0 {
        return Err(shape_fault(call, "zero dataSize: behaviour not observed"));
    }
    if !offset.is_multiple_of(WORD_BYTES) || !data_size.is_multiple_of(WORD_BYTES) {
        return Err(shape_fault(
            call,
            "unaligned offset or dataSize: behaviour not observed",
        ));
    }
    if (offset as i64) < 0 || offset.checked_add(data_size).is_none_or(|end| end > size) {
        return Err(shape_fault(
            call,
            "update outside buffer size: behaviour not observed",
        ));
    }
    let (address, end) = buffer
        .checked_add(offset)
        .and_then(|start| Some((start, start.checked_add(data_size)?)))
        .filter(|&(start, end)| end <= ADDRESS_SPACE_SIZE || virtual_pools::WINDOW.contains(&start))
        .ok_or_else(|| shape_fault(call, "update outside process address space"))?;
    let length = usize::try_from(data_size)
        .ok()
        .filter(|&length| length <= u32::MAX as usize)
        .ok_or_else(|| shape_fault(call, "payload exceeds recording data range"))?;
    let arguments = std::array::from_fn(|index| all[index + 1]);
    let mut failure: Option<HostDriverError> = None;
    let entry = call.data() as u16;
    let appended = commands::append(
        call,
        driver,
        object,
        entry,
        arguments,
        [0.0; FLOATS],
        |call, recording| {
            let data = &mut recording.storage.data;
            let start = data.len();
            if start
                .checked_add(length)
                .is_none_or(|end| end > u32::MAX as usize)
            {
                failure = Some(unsupported(ENTRY, "payload exceeds recording data range"));
                return Err(HostCallFailed);
            }
            if data.capacity() - start < length {
                reserve_payload(call, data, length)?;
            }
            data.resize(start + length, 0);
            call.memory()
                .read(source, &mut data[start..])
                .map_err(|error| {
                    failure = Some(source_fault(error));
                    HostCallFailed
                })?;
            if end <= ADDRESS_SPACE_SIZE {
                driver.reserve_uniform(address, data_size);
            }
            Ok(())
        },
    );
    if let Some(failure) = failure {
        return Err(call.fail(failure));
    }
    let out = appended?;
    commands::call_back(call, object, out);
    Ok(())
}

/// Uniform updates can exceed the bounded arrays of the other recording entries.
#[cold]
#[inline(never)]
fn reserve_payload(call: &mut HostCall<'_>, data: &mut Vec<u8>, length: usize) -> guest::Result {
    data.try_reserve(length)
        .map_err(|_| shape_fault(call, "uniform payload exceeds host storage capacity"))
}

#[cold]
fn shape_fault(call: &mut HostCall<'_>, what: &'static str) -> HostCallFailed {
    call.fail(unsupported(ENTRY, what))
}

#[cold]
fn source_fault(error: jinnxd_memory::GuestMemoryError) -> HostDriverError {
    Box::new(error)
}

pub(super) fn update_uniform(
    executor: &mut Executor,
    command: &Command,
    data: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    let [buffer, _, offset] = command.arguments();
    let completion = executor.next_completion();
    executor
        .draws
        .update_uniform(buffer + offset, data, completion, ENTRY, context)
}
