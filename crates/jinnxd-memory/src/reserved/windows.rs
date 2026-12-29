use super::Protection;
use std::{io, ptr::NonNull};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY,
    PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
};

pub(super) fn reserve(size: usize) -> io::Result<NonNull<u8>> {
    // SAFETY: OS selects a free reservation; checked size is nonzero and aligned.
    let ptr = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS) };
    NonNull::new(ptr.cast()).ok_or_else(io::Error::last_os_error)
}

/// Caller owns this aligned, wholly uncommitted range and has ended access.
pub(super) unsafe fn commit(ptr: *mut u8, size: usize) -> io::Result<()> {
    // SAFETY: range belongs to a live reservation; no references are exposed.
    let result = unsafe { VirtualAlloc(ptr.cast(), size, MEM_COMMIT, PAGE_READWRITE) };
    if result.is_null() {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Caller owns this aligned private range and has ended access.
pub(super) unsafe fn decommit(ptr: *mut u8, size: usize) -> io::Result<()> {
    // SAFETY: decommit preserves the enclosing reservation, including holes.
    if unsafe { VirtualFree(ptr.cast(), size, MEM_DECOMMIT) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Caller owns this aligned committed range and has ended access.
pub(super) unsafe fn protect(ptr: *mut u8, size: usize, protection: Protection) -> io::Result<()> {
    let flags = match protection {
        Protection::None => PAGE_NOACCESS,
        Protection::ReadOnly => PAGE_READONLY,
        Protection::ReadWrite => PAGE_READWRITE,
    };
    let mut old = 0;
    // SAFETY: checked committed range in one live reservation; output is valid.
    if unsafe { VirtualProtect(ptr.cast(), size, flags, &mut old) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Caller owns the complete original reservation and has ended all access.
pub(super) unsafe fn release(ptr: NonNull<u8>, _size: usize) -> io::Result<()> {
    // SAFETY: MEM_RELEASE requires original base and zero size.
    if unsafe { VirtualFree(ptr.as_ptr().cast(), 0, MEM_RELEASE) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
