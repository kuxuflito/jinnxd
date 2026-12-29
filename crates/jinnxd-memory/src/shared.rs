//! Shared host storage. Guest address translation and execution synchronization
//! belong to callers; this module only owns backing objects and mappings.

use std::{
    io,
    ops::Range,
    ptr::NonNull,
    sync::{Arc, Weak},
};

#[path = "fixed.rs"]
mod fixed;
pub use fixed::FixedMemory;

#[cfg(target_os = "linux")]
#[path = "shared/linux.rs"]
mod platform;
#[cfg(target_os = "windows")]
#[path = "shared/windows.rs"]
mod platform;

/// Host geometry, independent of the guest's 4 KiB pages.
#[derive(Clone, Copy, Debug)]
pub struct HostMemoryLayout {
    /// Required alignment of backing and view lengths, in bytes.
    pub page_size: usize,
    /// Required alignment of OS-selected view offsets within backing, in bytes.
    /// FixedMemory placeholder views instead use `page_size`.
    pub mapping_alignment: usize,
}

impl HostMemoryLayout {
    pub fn query() -> Self {
        platform::layout()
    }
}

/// Permissions for one view; writable aliases may exist for read-only views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    ReadOnly,
    ReadWrite,
}

#[derive(Debug)]
struct Backing {
    handle: platform::BackingHandle,
    size: usize,
    layout: HostMemoryLayout,
    reserved: bool,
}

/// Anonymous shared backing whose size cannot change. Clones share ownership.
///
/// `new` commits Windows section capacity; `reserve` permits incremental
/// commitment. Linux allocates physical pages on demand for either constructor.
#[derive(Clone, Debug)]
pub struct SharedMemory(Arc<Backing>);

/// Reaches a shared backing without keeping it.
#[derive(Debug)]
pub struct WeakSharedMemory(Weak<Backing>);

impl WeakSharedMemory {
    /// How many owners and mapped views keep the backing.
    pub fn references(&self) -> usize {
        self.0.strong_count()
    }

    /// Returns every host page of a backing something still keeps to the
    /// system, even pages a device imports: all aliases then read zero, and
    /// a device that pinned its pages keeps those until it lets them go.
    /// Fails on Windows, where section pages stay committed until the last
    /// owner and view are gone.
    pub fn release(&self) -> io::Result<()> {
        let Some(backing) = self.0.upgrade() else {
            return Ok(());
        };
        #[cfg(target_os = "linux")]
        {
            platform::release(&backing.handle, 0, backing.size)
        }
        #[cfg(target_os = "windows")]
        {
            drop(backing);
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Windows frees section pages only with their last owner",
            ))
        }
    }
}

impl SharedMemory {
    pub(crate) fn downgrade(&self) -> WeakSharedMemory {
        WeakSharedMemory(Arc::downgrade(&self.0))
    }

    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn size(&self) -> usize {
        self.0.size
    }

    /// Creates zero-initialized backing. Size must be nonzero, host-page-aligned
    /// and no larger than `isize::MAX`. OS resource failures are returned.
    pub fn new(size: usize) -> io::Result<Self> {
        Self::create(size, false, 0..0)
    }

    /// Reserves shared capacity without committing all pages on Windows. Linux
    /// memfd backing is demand-paged for either constructor. Commit required
    /// ranges before access; commitment is visible through every existing alias.
    /// Windows section pages cannot be decommitted; release all owners/views to
    /// reclaim them. This is the DRAM reserve/commit boundary.
    pub fn reserve(size: usize) -> io::Result<Self> {
        Self::create(size, true, 0..0)
    }

    /// As [`reserve`](Self::reserve), with the pages of the `lazy` offsets
    /// committed by the first access through any view rather than by
    /// [`commit`](Self::commit). On Windows the views record their part of
    /// the range for the access fault handler, which commits only there.
    pub(crate) fn reserve_with_lazy_range(size: usize, lazy: Range<usize>) -> io::Result<Self> {
        Self::create(size, true, lazy)
    }

    fn create(size: usize, reserved: bool, lazy: Range<usize>) -> io::Result<Self> {
        let layout = HostMemoryLayout::query();
        validate_size(size, layout.page_size)?;
        let handle = platform::create(size, reserved, lazy)?;
        Ok(Self(Arc::new(Backing {
            handle,
            size,
            layout,
            reserved,
        })))
    }

    /// Commits a nonempty aligned physical range, retaining existing contents.
    /// Repeated or concurrent commitment is accepted. Linux commitment is a
    /// validated no-op, matching its demand-paged shared storage. This does not
    /// synchronize reads/writes or change other aliases' protection policy.
    pub fn commit(&self, offset: usize, size: usize) -> io::Result<()> {
        validate_commit_range(offset, size, self.size(), self.0.layout.page_size)?;
        if !self.0.reserved {
            return Ok(());
        }
        #[cfg(target_os = "windows")]
        {
            // Only the view offset needs allocation-granularity alignment.
            // Keep the temporary view bounded to the commit and its prefix,
            // even when the section reserves several GiB of DRAM capacity.
            let view_offset = offset - offset % self.0.layout.mapping_alignment;
            let relative = offset - view_offset;
            let view = self.map(view_offset, relative + size, Access::ReadWrite)?;
            view.commit(relative, size)?;
            view.unmap().map_err(|(_view, error)| error)?;
        }
        Ok(())
    }

    /// Returns the host pages of a range to the system: every alias then
    /// reads zero there, and the range holds no host memory until it is
    /// written again. Host pages the range covers only in part are zeroed.
    #[cfg(target_os = "linux")]
    pub(crate) fn release(&self, offset: usize, size: usize) -> io::Result<()> {
        checked_range(offset, size, self.0.size)?;
        platform::release(&self.0.handle, offset, size)
    }

    /// Calls `found` with each range of `offset..end` whose host pages hold
    /// data, in increasing order, without allocating host memory for the
    /// others. A page holds data from its first write until it is released;
    /// a page swapped out still does. `view` maps the storage from its start
    /// and covers the range.
    #[cfg(target_os = "linux")]
    pub(crate) fn data_ranges(
        &self,
        view: &SharedView,
        offset: u64,
        end: u64,
        found: impl FnMut(u64, u64),
    ) -> io::Result<()> {
        checked_range(offset as usize, (end - offset) as usize, view.size)?;
        platform::data_ranges(&self.0.handle, view.ptr, offset, end, found)
    }

    /// The memfd that holds the storage, sealed against resizing.
    #[cfg(target_os = "linux")]
    pub fn memfd(&self) -> std::os::fd::BorrowedFd<'_> {
        use std::os::fd::AsFd;
        self.0.handle.as_fd()
    }

    /// Maps a new view at an OS-selected address. Offset must be aligned to
    /// `mapping_alignment`; size must be nonzero and host-page-aligned.
    pub fn map(&self, offset: usize, size: usize, access: Access) -> io::Result<SharedView> {
        validate_size(size, self.0.layout.page_size)?;
        checked_range(offset, size, self.0.size)?;
        if !offset.is_multiple_of(self.0.layout.mapping_alignment) {
            return Err(invalid("mapping offset is not aligned"));
        }
        let ptr = platform::map(&self.0.handle, offset, size, access)?;
        Ok(SharedView {
            ptr,
            size,
            access,
            _backing: self.0.clone(),
            mapped: true,
        })
    }
}

/// An independently owned mapping. Dropping it unmaps only this view.
///
/// Views may be moved between threads but do not implement Sync. No operation
/// synchronizes access through aliases or generated guest code. The backing remains alive
/// until all its views and `SharedMemory` owners are dropped.
#[derive(Debug)]
pub struct SharedView {
    ptr: NonNull<u8>,
    size: usize,
    access: Access,
    _backing: Arc<Backing>,
    mapped: bool,
}

// SAFETY: mmap views and Windows section mappings have no thread affinity.
// Moving ownership does not dereference storage. Raw-pointer users must stop or
// externally synchronize access before moving/unmapping the owner; unsafe copy
// methods already require exclusion across aliases. The retained handle is Send.
unsafe impl Send for SharedView {}

impl SharedView {
    pub fn size(&self) -> usize {
        self.size
    }

    /// Commits within a retained writable view, avoiding a temporary alias.
    /// Concurrent and repeated commits are safe. The private path exposes no
    /// pointers and does not change another view's protection policy.
    pub(crate) fn commit(&self, offset: usize, size: usize) -> io::Result<()> {
        validate_commit_range(offset, size, self.size, self._backing.layout.page_size)?;
        if self.access != Access::ReadWrite {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "commit view is read-only",
            ));
        }
        if !self._backing.reserved {
            return Ok(());
        }
        #[cfg(target_os = "windows")]
        {
            // SAFETY: retained writable section view contains the checked range;
            // commitment preserves bytes and never requires a borrowed slice.
            unsafe { platform::commit(self.ptr.as_ptr().add(offset), size)? };
        }
        Ok(())
    }

    /// Writes zeros over the committed pages of a range and leaves its
    /// reserved pages, which read zero once committed, so zeroing commits
    /// and touches nothing new.
    #[cfg(target_os = "windows")]
    pub(crate) fn zero_committed(&self, offset: usize, size: usize) -> io::Result<()> {
        checked_range(offset, size, self.size)?;
        let base = self.as_mut_ptr()? as usize + offset;
        let end = base + size;
        let mut next = base;
        while next < end {
            let info = crate::partial_unmap::query(next).ok_or_else(io::Error::last_os_error)?;
            let run_end = (info.BaseAddress as usize + info.RegionSize).min(end);
            if info.State == windows_sys::Win32::System::Memory::MEM_COMMIT {
                // SAFETY: committed pages inside this retained writable view;
                // no Rust reference covers them.
                unsafe { crate::copy::fill(next as *mut u8, run_end - next, 0) };
            }
            next = run_end;
        }
        Ok(())
    }

    /// Raw pointer valid until this view is unmapped or dropped. Dereferencing
    /// requires synchronization with all aliases. A tracking protocol coordinated
    /// by the owner may change protections. Never unmap externally or construct
    /// references that conflict with alias access.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Writable raw pointer, subject to the lifetime and alias rules of `as_ptr`.
    pub fn as_mut_ptr(&self) -> io::Result<*mut u8> {
        if self.access != Access::ReadWrite {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "view is read-only",
            ));
        }
        Ok(self.ptr.as_ptr())
    }

    /// Copies bytes into a caller-owned buffer, including empty end-of-view reads.
    ///
    /// # Safety
    /// The range must be committed and readable. Exclude concurrent writes to
    /// the source through every alias or guest thread for the entire call. `output` must not overlap the backing storage
    /// through this or any other mapping. Do not externally unmap or reprotect
    /// the view. These requirements also apply to raw pointer access.
    pub unsafe fn read(&self, offset: usize, output: &mut [u8]) -> io::Result<()> {
        checked_range(offset, output.len(), self.size)?;
        // SAFETY: range checked above; caller guarantees no conflicting access
        // or physical alias overlap. No references to mapped bytes are formed.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.ptr.as_ptr().add(offset),
                output.as_mut_ptr(),
                output.len(),
            )
        };
        Ok(())
    }

    /// Copies bytes from a caller-owned buffer, including empty end-of-view writes.
    ///
    /// # Safety
    /// The range must be committed and writable. Exclude all concurrent reads
    /// and writes of the destination through every alias or guest thread for the
    /// entire call. `input` must not overlap the
    /// backing through any mapping. No live Rust reference may cover the
    /// destination. Do not externally unmap or reprotect the view.
    pub unsafe fn write(&self, offset: usize, input: &[u8]) -> io::Result<()> {
        checked_range(offset, input.len(), self.size)?;
        let ptr = self.as_mut_ptr()?;
        // SAFETY: writable view and range checked; caller supplies the exclusive
        // access and non-overlap guarantees across all backing aliases.
        unsafe { std::ptr::copy_nonoverlapping(input.as_ptr(), ptr.add(offset), input.len()) };
        Ok(())
    }

    /// Releases this mapping. On OS failure returns the still-owned view and
    /// error, so the caller may retry; dropping that view retries cleanup.
    pub fn unmap(mut self) -> Result<(), (Self, io::Error)> {
        // SAFETY: this object owns the complete mapping; raw-pointer users must
        // stop accessing it before its owner is consumed.
        if let Err(error) = unsafe { platform::unmap(self.ptr, self.size) } {
            return Err((self, error));
        }
        self.mapped = false;
        Ok(())
    }
}

impl Drop for SharedView {
    fn drop(&mut self) {
        if self.mapped {
            // SAFETY: the owner uniquely owns this virtual mapping, retains the
            // backing, and exposes no safe references to its contents.
            // Drop cannot report errors: an OS failure leaks this virtual view.
            let _ = unsafe { platform::unmap(self.ptr, self.size) };
        }
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn validate_size(size: usize, alignment: usize) -> io::Result<()> {
    if size == 0 || size > isize::MAX as usize || !size.is_multiple_of(alignment) {
        return Err(invalid("size must be nonzero, page-aligned and fit isize"));
    }
    Ok(())
}

fn validate_commit_range(
    offset: usize,
    size: usize,
    limit: usize,
    page_size: usize,
) -> io::Result<()> {
    validate_size(size, page_size)?;
    checked_range(offset, size, limit)?;
    if !offset.is_multiple_of(page_size) {
        return Err(invalid("commit offset is not page-aligned"));
    }
    Ok(())
}

fn checked_range(offset: usize, size: usize, limit: usize) -> io::Result<()> {
    if offset.checked_add(size).is_none_or(|end| end > limit) {
        return Err(invalid("range exceeds memory size"));
    }
    Ok(())
}
