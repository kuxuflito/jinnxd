use crate::{Protection, shared::platform::BackingHandle};
use std::{io, os::windows::io::AsRawHandle, ptr::NonNull};
use windows_sys::Win32::{
    Foundation::HANDLE,
    System::{Memory::*, SystemServices::MEM_COALESCE_PLACEHOLDERS},
};

// The documented current-process pseudo-handle requires no owned handle.
const CURRENT_PROCESS: HANDLE = -1_isize as HANDLE;

pub(super) fn reserve(size: usize) -> io::Result<NonNull<u8>> {
    // SAFETY: OS-selected address, page-aligned size and inaccessible placeholder.
    let ptr = unsafe {
        VirtualAlloc2(
            CURRENT_PROCESS,
            std::ptr::null(),
            size,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        )
    };
    NonNull::new(ptr.cast()).ok_or_else(io::Error::last_os_error)
}

fn result(success: i32) -> io::Result<()> {
    if success == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// The caller owns this exact placeholder and the checked backing range.
pub(super) unsafe fn map(
    ptr: *mut u8,
    size: usize,
    backing: &BackingHandle,
    offset: usize,
) -> io::Result<()> {
    // SAFETY: replacement preserves ownership; offsets use host-page alignment.
    let mapped = unsafe {
        MapViewOfFile3(
            backing.section.as_raw_handle(),
            CURRENT_PROCESS,
            ptr.cast(),
            offset as u64,
            size,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    if mapped.Value.is_null() {
        return Err(io::Error::last_os_error());
    }
    backing.add_view(ptr, offset, size);
    crate::partial_unmap::add_view(ptr as usize, size);
    Ok(())
}

/// The caller owns this exact native view and has ended access.
pub(super) unsafe fn unmap(ptr: *mut u8, size: usize) -> io::Result<()> {
    crate::partial_unmap::remove_view(ptr as usize, size);
    // SAFETY: returns the complete owned view to a placeholder, never free space.
    result(unsafe {
        UnmapViewOfFile2(
            CURRENT_PROCESS,
            MEMORY_MAPPED_VIEW_ADDRESS { Value: ptr.cast() },
            MEM_PRESERVE_PLACEHOLDER,
        )
    })
}

/// The caller owns a placeholder larger than the nonzero left portion.
pub(super) unsafe fn split(ptr: *mut u8, left_size: usize) -> io::Result<()> {
    // SAFETY: splitting preserves both resulting placeholder reservations.
    result(unsafe {
        VirtualFree(
            ptr.cast(),
            left_size,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        )
    })
}

/// The range consists of consecutive complete owned placeholders.
pub(super) unsafe fn coalesce(ptr: *mut u8, size: usize) -> io::Result<()> {
    // SAFETY: exact combined placeholder extent, preserving every owned address.
    result(unsafe { VirtualFree(ptr.cast(), size, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) })
}

/// The caller owns an entirely mapped range within one native view.
pub(super) unsafe fn protect(ptr: *mut u8, size: usize, access: Protection) -> io::Result<()> {
    let protection = match access {
        Protection::None => PAGE_NOACCESS,
        Protection::ReadOnly => PAGE_READONLY,
        Protection::ReadWrite => PAGE_READWRITE,
    };
    // SAFETY: mapped pages within one native allocation.
    if unsafe { crate::partial_unmap::protect_view(ptr, size, protection) } {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// The caller owns a single complete placeholder and has ended all access.
pub(super) unsafe fn release(ptr: NonNull<u8>, size: usize) -> io::Result<()> {
    // SAFETY: original base of the sole remaining placeholder, release size zero.
    result(unsafe { VirtualFree(ptr.as_ptr().cast(), 0, MEM_RELEASE) })?;
    crate::partial_unmap::forget(ptr.as_ptr() as usize, size);
    Ok(())
}
