//! A call's arguments and results, and the guest memory its pointers name.
use jinnxd_cpu::guest::{HostCall, HostCallFailed};
use jinnxd_memory::GuestMemoryError;

pub(crate) type Result<T = ()> = std::result::Result<T, HostCallFailed>;

/// Integer argument `index` (`x0`..`x7`).
pub(crate) fn argument(call: &mut HostCall<'_>, index: usize) -> u64 {
    call.state(|state| state.registers.x[index])
}
/// The first `N` integer arguments.
pub(crate) fn arguments<const N: usize>(call: &mut HostCall<'_>) -> [u64; N] {
    call.state(|state| std::array::from_fn(|index| state.registers.x[index]))
}
/// Floating-point argument `index` (`s0`..`s7`).
pub(crate) fn float_argument(call: &mut HostCall<'_>, index: usize) -> f32 {
    call.state(|state| f32::from_bits(state.registers.v[index][0] as u32))
}
pub(crate) fn set_result(call: &mut HostCall<'_>, value: u64) {
    call.state(|state| state.registers.x[0] = value);
}
/// Returns `value` in `s0`, with the rest of `v0` cleared as a scalar write clears it.
pub(crate) fn set_float_result(call: &mut HostCall<'_>, value: f32) {
    call.state(|state| state.registers.v[0] = [u64::from(value.to_bits()), 0]);
}

pub(crate) fn read(call: &HostCall<'_>, address: u64, bytes: &mut [u8]) -> Result {
    call.memory()
        .read(address, bytes)
        .map_err(|error| read_failed(address, bytes.len(), error))
}
pub(crate) fn write(call: &HostCall<'_>, address: u64, bytes: &[u8]) -> Result {
    call.memory()
        .write(address, bytes)
        .map_err(|error| write_failed(address, bytes.len(), error))
}
#[cold]
pub(crate) fn read_failed(address: u64, length: usize, error: GuestMemoryError) -> HostCallFailed {
    log::error!(target: "Nvn", "cannot read {length} bytes at {address:#x}: {error:?}");
    HostCallFailed
}
#[cold]
pub(crate) fn write_failed(address: u64, length: usize, error: GuestMemoryError) -> HostCallFailed {
    log::error!(target: "Nvn", "cannot write {length} bytes at {address:#x}: {error:?}");
    HostCallFailed
}
pub(crate) fn read_array<const N: usize>(call: &HostCall<'_>, address: u64) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    read(call, address, &mut bytes)?;
    Ok(bytes)
}
pub(crate) fn read_u32(call: &HostCall<'_>, address: u64) -> Result<u32> {
    read_array(call, address).map(u32::from_le_bytes)
}
pub(crate) fn read_u64(call: &HostCall<'_>, address: u64) -> Result<u64> {
    read_array(call, address).map(u64::from_le_bytes)
}
pub(crate) fn write_u32(call: &HostCall<'_>, address: u64, value: u32) -> Result {
    write(call, address, &value.to_le_bytes())
}
pub(crate) fn write_u64(call: &HostCall<'_>, address: u64, value: u64) -> Result {
    write(call, address, &value.to_le_bytes())
}
