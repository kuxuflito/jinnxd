//! Ordered buffer fills and copies, recorded in command order.
use crate::{executor::Executor, images::Access, record::Command, unsupported::unsupported};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
/// Vulkan buffer fills repeat one 32-bit word.
const CLEAR_WORD_BYTES: u64 = 4;

/// `nvnCommandBufferClearBuffer(cmd, address, size, value)`: fills a word-aligned range with
/// the repeated 32-bit value, in the pool's buffer in command order.
pub(super) fn clear_buffer(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    const ENTRY: &str = "nvnCommandBufferClearBuffer";
    let [address, size, value] = command.arguments();
    if !address.is_multiple_of(CLEAR_WORD_BYTES) || !size.is_multiple_of(CLEAR_WORD_BYTES) {
        return Err(unsupported(
            ENTRY,
            format!("a buffer clear not aligned to a word ({address:#x}, {size:#x})"),
        ));
    }
    if size == 0 {
        return Ok(());
    }
    let draws = &mut executor.draws;
    let span = draws.pools.resolve_range((address, size), 1, ENTRY)?;
    draws.save_buffer_storage(span)?;
    let range = draws.transfer_range(((address, size), span), Access::Written, ENTRY, context)?;
    draws.recorder().fill_buffer(&range, value as u32);
    draws.buffer_storage_written(span, ENTRY)
}

/// Copies `size` bytes between buffer addresses. Flags and overlapping physical backing are
/// unsupported.
pub(super) fn copy_buffer(
    executor: &mut Executor,
    command: &Command,
    _: &[u8],
    context: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    const ENTRY: &str = "nvnCommandBufferCopyBufferToBuffer";
    let [source, destination, size, flags] = command.arguments();
    if flags != 0 {
        return Err(unsupported(ENTRY, format!("copy flags {flags:#x}")));
    }
    if size == 0 {
        return Ok(());
    }
    let draws = &mut executor.draws;
    let read = draws.pools.resolve_range((source, size), 1, ENTRY)?;
    let written = draws.pools.resolve_range((destination, size), 1, ENTRY)?;
    if draws.pools.buffer_spans_overlap(read, written) {
        return Err(unsupported(
            ENTRY,
            format!("an overlapping copy of {size:#x} bytes from {source:#x} to {destination:#x}"),
        ));
    }
    draws.save_buffer_storage(read)?;
    draws.save_buffer_storage(written)?;
    draws.read_buffer_storage(read);
    let source = draws.transfer_range(((source, size), read), Access::Read, ENTRY, context)?;
    let destination = draws.transfer_range(
        ((destination, size), written),
        Access::Written,
        ENTRY,
        context,
    )?;
    draws.recorder().copy_buffer(source, &destination);
    draws.buffer_storage_written(written, ENTRY)
}
