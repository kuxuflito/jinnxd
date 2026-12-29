use crate::{Protection, shared::platform::BackingHandle};
use rustix::mm::{MapFlags, MprotectFlags, ProtFlags, mmap, mmap_anonymous, mprotect, munmap};
use std::{io, ptr::NonNull};

pub(super) fn reserve(size: usize) -> io::Result<NonNull<u8>> {
    // SAFETY: OS-selected address, inaccessible anonymous reservation.
    let ptr = unsafe {
        mmap_anonymous(
            std::ptr::null_mut(),
            size,
            ProtFlags::empty(),
            MapFlags::PRIVATE | MapFlags::NORESERVE,
        )?
    };
    if let Some(ptr) = NonNull::new(ptr.cast()) {
        Ok(ptr)
    } else {
        // SAFETY: owns the mapping just returned; it has never been accessed.
        unsafe {
            munmap(ptr, size)?;
        }
        Err(io::Error::other("OS mapped memory at address zero"))
    }
}

fn protection(value: Protection) -> ProtFlags {
    match value {
        Protection::None => ProtFlags::empty(),
        Protection::ReadOnly => ProtFlags::READ,
        Protection::ReadWrite => ProtFlags::READ | ProtFlags::WRITE,
    }
}

// MAP_FIXED can discard the destination before a later failure. Do not unwind,
// return an owner or reacquire the address: another allocator may now own it.
fn replacement_failed(error: rustix::io::Errno) -> ! {
    use std::io::Write;
    let _ = rustix::io::write(
        std::io::stderr(),
        b"jinnxd-memory: fatal MAP_FIXED failure; address ownership is uncertain\n",
    );
    if error == rustix::io::Errno::NOMEM {
        // Splitting or adding a mapping past the host's mapping limit fails
        // with ENOMEM. Format on the stack: this path must not allocate.
        let mut message = std::io::Cursor::new([0u8; 192]);
        let _ = match crate::max_map_count() {
            Some(limit) => writeln!(
                message,
                "jinnxd-memory: out of host mappings: vm.max_map_count is {limit}; \
                 {} or more is recommended",
                crate::RECOMMENDED_MAX_MAP_COUNT
            ),
            None => writeln!(
                message,
                "jinnxd-memory: out of host memory or host mappings (vm.max_map_count)"
            ),
        };
        let length = message.position() as usize;
        let _ = rustix::io::write(std::io::stderr(), &message.get_ref()[..length]);
    }
    std::process::abort()
}

/// The caller owns the entire destination and retains the checked backing range.
pub(super) unsafe fn map(
    ptr: *mut u8,
    size: usize,
    backing: &BackingHandle,
    offset: usize,
    access: Protection,
) -> io::Result<()> {
    // SAFETY: delegated owned-range and backing lifetime contract.
    if let Err(error) = unsafe {
        mmap(
            ptr.cast(),
            size,
            protection(access),
            MapFlags::FIXED | MapFlags::SHARED,
            backing,
            offset as u64,
        )
    } {
        replacement_failed(error);
    }
    Ok(())
}

/// The caller owns every address in this range and has ended access.
pub(super) unsafe fn unmap(ptr: *mut u8, size: usize) -> io::Result<()> {
    // SAFETY: replaces only the owned range, with no explicit unmap/reacquire gap.
    if let Err(error) = unsafe {
        mmap_anonymous(
            ptr.cast(),
            size,
            ProtFlags::empty(),
            MapFlags::FIXED | MapFlags::PRIVATE | MapFlags::NORESERVE,
        )
    } {
        replacement_failed(error);
    }
    Ok(())
}

/// The caller owns the checked mapped range and has ended access.
pub(super) unsafe fn protect(ptr: *mut u8, size: usize, access: Protection) -> io::Result<()> {
    let flags = match access {
        Protection::None => MprotectFlags::empty(),
        Protection::ReadOnly => MprotectFlags::READ,
        Protection::ReadWrite => MprotectFlags::READ | MprotectFlags::WRITE,
    };
    // SAFETY: delegated checked-range ownership contract.
    unsafe {
        mprotect(ptr.cast(), size, flags)?;
    }
    Ok(())
}

/// The caller owns this entire reservation and has ended all access.
pub(super) unsafe fn release(ptr: NonNull<u8>, size: usize) -> io::Result<()> {
    // SAFETY: complete owned range, never containing externally owned holes.
    unsafe {
        munmap(ptr.as_ptr().cast(), size)?;
    }
    Ok(())
}
