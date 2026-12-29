use super::{Access, HostMemoryLayout};
use std::{
    io,
    mem::MaybeUninit,
    ops::Range,
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    ptr::NonNull,
};
use windows_sys::Win32::{
    Foundation::INVALID_HANDLE_VALUE,
    System::{
        Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEM_COMMIT,
            MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, SEC_COMMIT, SEC_RESERVE,
            UnmapViewOfFile, VirtualAlloc,
        },
        SystemInformation::{GetSystemInfo, SYSTEM_INFO},
    },
};

/// A section and the offsets of it whose pages commit on first access.
#[derive(Debug)]
pub(super) struct BackingHandle {
    pub(super) section: OwnedHandle,
    lazy: Range<usize>,
}

impl BackingHandle {
    /// Records the part of a new view of `offset..offset + size` at `base`
    /// that maps the lazy range, so the access fault handler commits its
    /// pages.
    pub(super) fn add_view(&self, base: *mut u8, offset: usize, size: usize) {
        let start = offset.max(self.lazy.start);
        let end = (offset + size).min(self.lazy.end);
        if start < end {
            let view = base as usize;
            crate::partial_unmap::add_lazy_view(view + (start - offset)..view + (end - offset));
        }
    }
}

pub(super) fn layout() -> HostMemoryLayout {
    let mut info = MaybeUninit::<SYSTEM_INFO>::uninit();
    // SAFETY: GetSystemInfo initializes the complete output structure.
    let info = unsafe {
        GetSystemInfo(info.as_mut_ptr());
        info.assume_init()
    };
    HostMemoryLayout {
        page_size: info.dwPageSize as usize,
        mapping_alignment: info.dwAllocationGranularity as usize,
    }
}

pub(super) fn create(size: usize, reserved: bool, lazy: Range<usize>) -> io::Result<BackingHandle> {
    // SAFETY: INVALID_HANDLE_VALUE requests private pagefile backing, with no
    // name or inherited handle; checked nonzero size fits the high/low pair.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE | if reserved { SEC_RESERVE } else { SEC_COMMIT },
            ((size as u64) >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    if handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: successful CreateFileMappingW returned a new exclusively owned handle.
    let section = unsafe { OwnedHandle::from_raw_handle(handle) };
    Ok(BackingHandle { section, lazy })
}

pub(super) fn map(
    handle: &BackingHandle,
    offset: usize,
    size: usize,
    access: Access,
) -> io::Result<NonNull<u8>> {
    let flags = match access {
        Access::ReadOnly => FILE_MAP_READ,
        Access::ReadWrite => FILE_MAP_WRITE,
    };
    // SAFETY: live section handle, aligned offset and checked nonzero length
    // within the immutable section size. The OS selects a free virtual address.
    let view = unsafe {
        MapViewOfFile(
            handle.section.as_raw_handle(),
            flags,
            ((offset as u64) >> 32) as u32,
            offset as u32,
            size,
        )
    };
    let view = NonNull::new(view.Value.cast::<u8>()).ok_or_else(io::Error::last_os_error)?;
    handle.add_view(view.as_ptr(), offset, size);
    crate::partial_unmap::add_view(view.as_ptr() as usize, size);
    Ok(view)
}

/// Caller owns this complete mapping and has ended all access to it.
pub(super) unsafe fn unmap(ptr: NonNull<u8>, size: usize) -> io::Result<()> {
    crate::partial_unmap::remove_view(ptr.as_ptr() as usize, size);
    // SAFETY: pointer is the original MapViewOfFile base, uniquely owned here.
    if unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: ptr.as_ptr().cast(),
        })
    } == 0
    {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Commits a checked page-aligned range in a retained SEC_RESERVE section view.
pub(super) unsafe fn commit(ptr: *mut u8, size: usize) -> io::Result<()> {
    // SAFETY: supplied pointer is inside the live retained shared section view.
    if unsafe { VirtualAlloc(ptr.cast(), size, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
