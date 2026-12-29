//! Private host reservations for incrementally committed data, such as native
//! page tables. Shared fixed-address views and executable memory are separate.

use crate::HostMemoryLayout;
use std::{io, ops::Range, ptr::NonNull};

#[cfg(target_os = "linux")]
#[path = "reserved/linux.rs"]
mod platform;
#[cfg(target_os = "windows")]
#[path = "reserved/windows.rs"]
mod platform;

/// Host access permissions for committed data pages. None preserves contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protection {
    None,
    ReadOnly,
    ReadWrite,
}

/// A stable, initially inaccessible private reservation, movable between threads, but not Sync.
///
/// Committed intervals are stored sparsely, independent of reservation size.
/// Mutations require caller synchronization with raw-pointer users, including
/// guest execution. No safe references into the allocation are provided.
///
/// Validation errors do not change OS state. After a native transition failure,
/// affected permissions and contents may have partially changed; stop access and
/// successfully decommit the affected range before reusing it. Address ownership
/// is retained throughout. Linux commitment is subject to host overcommit policy;
/// a successful commit does not guarantee that later page faults cannot OOM.
#[derive(Debug)]
pub struct ReservedMemory {
    ptr: NonNull<u8>,
    size: usize,
    page_size: usize,
    committed: Vec<Range<usize>>,
    reserved: bool,
}

// SAFETY: virtual reservations and their platform handles are thread-neutral.
// Moving the owner exposes no references. Callers must end or synchronize every
// raw access before ownership transfer, transitions and release; &mut operations
// remain exclusive and this type is not Sync.
unsafe impl Send for ReservedMemory {}

impl ReservedMemory {
    /// Reserves a nonzero host-page-aligned length no larger than `isize::MAX`.
    pub fn new(size: usize) -> io::Result<Self> {
        let page_size = HostMemoryLayout::query().page_size;
        if size == 0 || size > isize::MAX as usize || !size.is_multiple_of(page_size) {
            return Err(invalid("size must be nonzero, page-aligned and fit isize"));
        }
        Ok(Self {
            ptr: platform::reserve(size)?,
            size,
            page_size,
            committed: Vec::new(),
            reserved: true,
        })
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Base address, stable until release or Drop. Dereference only committed
    /// pages with appropriate permissions, with all conflicting access excluded.
    /// End all accesses and mapped Rust references before changing the affected
    /// range or releasing the owner. Never externally unmap or remap. An owner-coordinated tracking protocol may
    /// overlay protections; retire it before changing or releasing its range.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Commits an entirely uncommitted range as zeroed read/write pages.
    /// Overlap with any committed page is an error, even if it is inaccessible.
    /// Offset and nonzero size must be host-page-aligned and within this owner.
    pub fn commit(&mut self, offset: usize, size: usize) -> io::Result<()> {
        let mut range = self.range(offset, size)?;
        if self
            .committed
            .iter()
            .any(|old| old.start < range.end && range.start < old.end)
        {
            return Err(invalid("commit overlaps committed pages"));
        }
        // Secure metadata space before changing native state.
        self.reserve_interval()?;
        // SAFETY: checked owned range, no safe mapped references escape.
        unsafe { platform::commit(self.ptr.as_ptr().add(offset), size)? };
        let index = self.committed.partition_point(|old| old.end < range.start);
        while index < self.committed.len() && self.committed[index].start <= range.end {
            let old = self.committed.remove(index);
            range.start = range.start.min(old.start);
            range.end = range.end.max(old.end);
        }
        self.committed.insert(index, range);
        Ok(())
    }

    /// Discards contents and makes the range inaccessible, retaining all virtual
    /// addresses. Already uncommitted pages are accepted. A later commit yields
    /// zeroes. Alignment and range requirements are the same as `commit`.
    pub fn decommit(&mut self, offset: usize, size: usize) -> io::Result<()> {
        let range = self.range(offset, size)?;
        // Removing a middle portion may split one interval into two.
        self.reserve_interval()?;
        // SAFETY: checked owned range; callers end access before transitions.
        unsafe { platform::decommit(self.ptr.as_ptr().add(offset), size)? };
        let mut index = 0;
        while index < self.committed.len() {
            let old = self.committed[index].clone();
            if old.start >= range.end {
                break;
            }
            if old.end <= range.start {
                index += 1;
            } else if old.start < range.start {
                self.committed[index].end = range.start;
                if old.end > range.end {
                    self.committed.insert(index + 1, range.end..old.end);
                    break;
                }
                index += 1;
            } else if old.end > range.end {
                self.committed[index].start = range.end;
                break;
            } else {
                self.committed.remove(index);
            }
        }
        Ok(())
    }

    /// Changes permissions without discarding bytes. The entire nonzero aligned
    /// range must be committed; spanning an uncommitted hole is an error.
    pub fn protect(
        &mut self,
        offset: usize,
        size: usize,
        protection: Protection,
    ) -> io::Result<()> {
        let range = self.range(offset, size)?;
        if !self
            .committed
            .iter()
            .any(|old| old.start <= range.start && old.end >= range.end)
        {
            return Err(invalid("protection range contains uncommitted pages"));
        }
        // SAFETY: checked committed range belongs to this reservation.
        unsafe { platform::protect(self.ptr.as_ptr().add(offset), size, protection) }
    }

    /// Releases the entire reservation. On failure returns the still-owned
    /// reservation and error; dropping that owner retries cleanup.
    pub fn release(mut self) -> Result<(), (Self, io::Error)> {
        // SAFETY: this owner retains the complete original native reservation.
        if let Err(error) = unsafe { platform::release(self.ptr, self.size) } {
            return Err((self, error));
        }
        self.reserved = false;
        Ok(())
    }

    fn range(&self, offset: usize, size: usize) -> io::Result<Range<usize>> {
        if size == 0
            || !offset.is_multiple_of(self.page_size)
            || !size.is_multiple_of(self.page_size)
        {
            return Err(invalid("range must be nonempty and page-aligned"));
        }
        let end = offset
            .checked_add(size)
            .filter(|end| *end <= self.size)
            .ok_or_else(|| invalid("range exceeds reservation"))?;
        Ok(offset..end)
    }

    fn reserve_interval(&mut self) -> io::Result<()> {
        self.committed.try_reserve(1).map_err(io::Error::other)
    }
}

impl Drop for ReservedMemory {
    fn drop(&mut self) {
        if self.reserved {
            // SAFETY: uniquely owned complete reservation. Drop cannot report
            // errors; a native release failure leaks the address range.
            let _ = unsafe { platform::release(self.ptr, self.size) };
        }
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
