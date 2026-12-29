//! Window state access under the native Surface's nonrecursive guest mutex.
use crate::{
    guest::{self, Result},
    release::build::BinderWindow,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};
use jinnxd_kernel::with_user_mutex_in_host_function;

/// MutexType's recursion count, owner Thread pointer and inner arbitration word.
const MUTEX_COUNT: u64 = 0x08;
const MUTEX_OWNER: u64 = 0x10;
const MUTEX_WORD: u64 = 0x18;

/// Runs a window operation while sharing the native setters' and queue's guest mutex.
/// None means the acquisition was interrupted before the operation ran.
pub(super) fn with_state<T>(
    call: &mut HostCall<'_>,
    native: u64,
    sdk: BinderWindow,
    operation: impl FnOnce(&mut HostCall<'_>) -> Result<T>,
) -> Result<Option<T>> {
    let tls = call.state(|state| state.registers.tpidrro_el0);
    let thread = guest::read_u64(call, tls + sdk.sdk_thread_pointer)?;
    let tag = guest::read_u32(call, thread + sdk.sdk_thread_mutex_tag)?;
    let mutex = native + sdk.native_window_mutex;
    let result = with_user_mutex_in_host_function(mutex + MUTEX_WORD, tag, || {
        // Surface initializes a nonrecursive MutexType. Its inner word supplies exclusion;
        // its count and owner remain visible to the SDK's ownership queries.
        let count = guest::read_u32(call, mutex + MUTEX_COUNT)?.wrapping_add(1);
        guest::write_u32(call, mutex + MUTEX_COUNT, count)?;
        guest::write_u64(call, mutex + MUTEX_OWNER, thread)?;
        let result = operation(call);
        let count = guest::read_u32(call, mutex + MUTEX_COUNT)?.wrapping_sub(1);
        guest::write_u32(call, mutex + MUTEX_COUNT, count)?;
        if count == 0 {
            guest::write_u64(call, mutex + MUTEX_OWNER, 0)?;
        }
        result
    })
    .map_err(|error| {
        log::error!(target: "Nvn", "native window state mutex: {error}");
        HostCallFailed
    })?;
    result.transpose()
}
