use super::{Access, HostMemoryLayout};
use rustix::{
    fd::OwnedFd,
    fs::{
        FallocateFlags, MemfdFlags, SealFlags, SeekFrom, fallocate, fcntl_add_seals, ftruncate,
        memfd_create, seek,
    },
    mm::{MapFlags, ProtFlags, mmap, munmap},
};
use std::{io, ops::Range, ptr::NonNull};

pub(super) type BackingHandle = OwnedFd;

pub(super) fn layout() -> HostMemoryLayout {
    let page_size = rustix::param::page_size();
    HostMemoryLayout {
        page_size,
        mapping_alignment: page_size,
    }
}

/// Memfd pages are demand-paged, so a reservation and its lazy range need no
/// record.
pub(super) fn create(
    size: usize,
    _reserved: bool,
    _lazy: Range<usize>,
) -> io::Result<BackingHandle> {
    let fd = memfd_create(
        c"jinnxd-memory",
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
    )?;
    ftruncate(&fd, size as u64)?;
    // A fixed size lets the GPU import the file through udmabuf, which
    // needs it sealed against shrinking; punching holes keeps the size.
    fcntl_add_seals(&fd, SealFlags::SHRINK | SealFlags::GROW)?;
    Ok(fd)
}

/// Punches a hole in the memfd: its pages are freed and read zero through
/// every mapping, and the file keeps its size.
pub(super) fn release(handle: &BackingHandle, offset: usize, size: usize) -> io::Result<()> {
    fallocate(
        handle,
        FallocateFlags::PUNCH_HOLE | FallocateFlags::KEEP_SIZE,
        offset as u64,
        size as u64,
    )?;
    Ok(())
}

/// The pages `mincore` reports on per call.
const RESIDENCY_PAGES: usize = 4096;

/// Finds the memfd's data in `offset..end`, which `base`, a mapping of the
/// whole memfd, covers. `SEEK_DATA` finds where data starts. `SEEK_HOLE`
/// would walk the page cache to the end of the data, however far past
/// `end` it reaches, so `mincore` on the mapping finds where it stops
/// within the range instead. `mincore` reports a page swapped out as
/// absent, so `SEEK_DATA` tells such a page from a hole. None of these
/// allocate pages.
pub(super) fn data_ranges(
    handle: &BackingHandle,
    base: NonNull<u8>,
    offset: u64,
    end: u64,
    mut found: impl FnMut(u64, u64),
) -> io::Result<()> {
    let page = layout().page_size as u64;
    let mut residency = [0u8; RESIDENCY_PAGES];
    let mut next = offset;
    while next < end {
        let start = match seek(handle, SeekFrom::Data(next)) {
            Ok(start) => start,
            // No data at or after `next`.
            Err(rustix::io::Errno::NXIO) => break,
            Err(error) => return Err(error.into()),
        };
        if start >= end {
            break;
        }
        let mut stop = start;
        'data: while stop < end {
            let pages = ((end - stop) / page).min(RESIDENCY_PAGES as u64) as usize;
            // SAFETY: `stop..stop + pages` pages lie within the mapping at
            // `base`, and `residency` holds a byte per page.
            let result = unsafe {
                libc::mincore(
                    base.as_ptr().add(stop as usize).cast(),
                    pages * page as usize,
                    residency.as_mut_ptr(),
                )
            };
            if result != 0 {
                return Err(io::Error::last_os_error());
            }
            for &resident in &residency[..pages] {
                if resident & 1 == 0 && !holds_data(handle, stop)? {
                    break 'data;
                }
                stop += page;
            }
        }
        found(start, stop);
        next = stop;
    }
    Ok(())
}

/// Whether the memfd page at `offset` holds data.
fn holds_data(handle: &BackingHandle, offset: u64) -> io::Result<bool> {
    match seek(handle, SeekFrom::Data(offset)) {
        Ok(start) => Ok(start == offset),
        Err(rustix::io::Errno::NXIO) => Ok(false),
        Err(error) => Err(error.into()),
    }
}

pub(super) fn map(
    handle: &BackingHandle,
    offset: usize,
    size: usize,
    access: Access,
) -> io::Result<NonNull<u8>> {
    let protection = match access {
        Access::ReadOnly => ProtFlags::READ,
        Access::ReadWrite => ProtFlags::READ | ProtFlags::WRITE,
    };
    // SAFETY: no fixed address, checked aligned range within the private backing,
    // which cannot be truncated. SharedView never constructs mapped references.
    let ptr = unsafe {
        mmap(
            std::ptr::null_mut(),
            size,
            protection,
            MapFlags::SHARED,
            handle,
            offset as u64,
        )?
    };
    if let Some(ptr) = NonNull::new(ptr.cast()) {
        Ok(ptr)
    } else {
        // A mapping at address zero cannot be used by Rust pointer operations.
        // SAFETY: mmap just returned this complete mapping; no access occurred.
        unsafe { munmap(ptr, size)? };
        Err(io::Error::other("OS mapped memory at address zero"))
    }
}

/// Caller owns this complete mapping and has ended all access to it.
pub(super) unsafe fn unmap(ptr: NonNull<u8>, size: usize) -> io::Result<()> {
    // SAFETY: delegated ownership contract; no Rust mapped references exist.
    unsafe { munmap(ptr.as_ptr().cast(), size)? };
    Ok(())
}
