use super::{Recovery, landing::OutsideFault, recover};
use crate::tracking::Permission;
use std::{io, sync::OnceLock};
use windows_sys::Win32::System::{
    Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS},
    Memory::{PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE},
};

static INSTALLED: OnceLock<usize> = OnceLock::new();
/// Makes the handler commit a reserved page of a view's lazy span that an
/// access reaches, then retry the access.
pub(super) fn enable_commit_on_access() -> io::Result<()> {
    install()?;
    crate::partial_unmap::enable_commit_on_access();
    Ok(())
}

pub(super) fn install() -> io::Result<()> {
    if INSTALLED.get().is_some() {
        return Ok(());
    }
    let token = unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
    if token.is_null() {
        return Err(io::Error::last_os_error());
    }
    let _ = INSTALLED.set(token as usize);
    Ok(())
}

pub(super) unsafe fn protect(base: *mut u8, size: usize, permission: Permission) -> bool {
    let permission = match permission {
        Permission::None => PAGE_NOACCESS,
        Permission::Read => PAGE_READONLY,
        Permission::ReadWrite => PAGE_READWRITE,
    };
    // SAFETY: the retained registration owns this checked protection range.
    unsafe { crate::partial_unmap::protect(base, size, permission) }
}

unsafe extern "system" fn handler(exception: *mut EXCEPTION_POINTERS) -> i32 {
    let exception = unsafe { &mut *exception };
    let record = unsafe { &*exception.ExceptionRecord };
    if record.ExceptionCode != 0xc0000005u32 as i32
        || record.NumberParameters < 2
        || record.ExceptionInformation[0] > 1
    {
        return 0;
    }
    let address = record.ExceptionInformation[1];
    let write = record.ExceptionInformation[0] == 1;
    let previous_error = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    // Only a reserved page inside a lazy span the views recorded commits;
    // any other fault passes on to the registrations and the next handler.
    // SAFETY: the address comes from this access fault; the helper only
    // queries and commits the page it lies in.
    if unsafe { crate::partial_unmap::commit_reserved_view_page(address) } {
        unsafe { windows_sys::Win32::Foundation::SetLastError(previous_error) };
        return -1;
    }
    // SAFETY: this OS exception frame supplies the fault address/write bit;
    // recover admits a matching registration until the callback returns.
    let recovery = unsafe { recover(address, write) };
    unsafe { windows_sys::Win32::Foundation::SetLastError(previous_error) };
    let context = unsafe { &mut *exception.ContextRecord };
    let instruction = context.Rip as usize;
    let landing = match recovery {
        Recovery::Unhandled => None,
        Recovery::Retry { mapping, noticed } => {
            if noticed {
                super::landing::notice(instruction, mapping);
            }
            return -1;
        }
        Recovery::Failed {
            mapping,
            address,
            error,
        } => super::landing::recover(instruction, mapping, address, error),
        Recovery::Unregistered => {
            let fault = if address == NO_ADDRESS {
                OutsideFault::GeneralProtection
            } else {
                OutsideFault::Page(address)
            };
            let registers = [
                context.Rax,
                context.Rcx,
                context.Rdx,
                context.Rbx,
                context.Rsp,
                context.Rbp,
                context.Rsi,
                context.Rdi,
                context.R8,
                context.R9,
                context.R10,
                context.R11,
                context.R12,
                context.R13,
                context.R14,
                context.R15,
            ];
            super::landing::recover_outside(instruction, fault, &registers)
        }
    };
    match landing {
        Some(landing) => {
            context.Rip = landing as u64;
            -1
        }
        None => 0,
    }
}

/// The access-violation address Windows reports for a general protection
/// fault, such as an access at a non-canonical address.
const NO_ADDRESS: usize = usize::MAX;
