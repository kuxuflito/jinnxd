use super::Protection;
use rustix::mm::{
    Advice, MapFlags, MprotectFlags, ProtFlags, madvise, mmap_anonymous, mprotect, munmap,
};
use std::{io, ptr::NonNull};

pub(super) fn reserve(size: usize) -> io::Result<NonNull<u8>> {
    // SAFETY: OS selects a new private mapping. Checked size fits isize; no
    // mapped references are formed and there is no preexisting address to replace.
    let ptr = unsafe {
        mmap_anonymous(
            std::ptr::null_mut(),
            size,
            ProtFlags::empty(),
            MapFlags::PRIVATE,
        )?
    };
    if let Some(ptr) = NonNull::new(ptr.cast()) {
        Ok(ptr)
    } else {
        // SAFETY: owns the mapping just returned, including an unusable zero base.
        unsafe { munmap(ptr, size)? };
        Err(io::Error::other("OS reserved memory at address zero"))
    }
}

/// Caller owns this aligned, wholly uncommitted range and has ended access.
pub(super) unsafe fn commit(ptr: *mut u8, size: usize) -> io::Result<()> {
    // SAFETY: delegates the checked reservation contract to mprotect.
    unsafe { protect(ptr, size, Protection::ReadWrite) }
}

/// Caller owns this aligned private anonymous range and has ended access.
pub(super) unsafe fn decommit(ptr: *mut u8, size: usize) -> io::Result<()> {
    // Make pages inaccessible before discarding; never unmap the reservation.
    // A failure may leave changed permissions, but cannot release addresses.
    // SAFETY: owned private pages; no aliases or mapped references exist.
    unsafe {
        protect(ptr, size, Protection::None)?;
        madvise(ptr.cast(), size, Advice::LinuxDontNeed)?;
    }
    Ok(())
}

/// Caller owns this aligned range and has ended access and mapped references.
pub(super) unsafe fn protect(ptr: *mut u8, size: usize, protection: Protection) -> io::Result<()> {
    let flags = match protection {
        Protection::None => MprotectFlags::empty(),
        Protection::ReadOnly => MprotectFlags::READ,
        Protection::ReadWrite => MprotectFlags::READ | MprotectFlags::WRITE,
    };
    // SAFETY: complete checked range is retained by its reservation owner.
    unsafe { mprotect(ptr.cast(), size, flags)? };
    Ok(())
}

/// Caller owns the entire reservation and has ended all access.
pub(super) unsafe fn release(ptr: NonNull<u8>, size: usize) -> io::Result<()> {
    // SAFETY: complete original reservation; no safe mapped references exist.
    unsafe { munmap(ptr.as_ptr().cast(), size)? };
    Ok(())
}
