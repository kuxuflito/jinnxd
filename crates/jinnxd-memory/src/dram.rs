//! Physical guest memory: one shared-memory object addressed by offset, with a
//! single read-write view that every physical access uses without a lock.

use crate::{
    Access, GuestMemoryError, PAGE_BITS, PAGE_MASK, SharedMemory, SharedView, WeakSharedMemory,
    copy,
};
use std::{
    io,
    ops::Range,
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

pub(crate) struct Dram {
    shared: SharedMemory,
    view: SharedView,
    size: u64,
    /// One bit per guest page; `None` when every page is committed. Bits are
    /// only ever set, after the host commit succeeds.
    committed: Option<Box<[AtomicU64]>>,
    /// Offsets whose pages commit on their first access rather than when
    /// they are handed out; empty for most backings.
    lazy: Range<u64>,
    /// One bit per page a device imports, set before the import and never
    /// cleared; empty until the first import. The GPU thread sets bits while
    /// kernel threads free pages; the lock keeps a page from being marked
    /// between a free's check of its bit and the free.
    imported: std::sync::Mutex<Vec<u64>>,
}

// SAFETY: the view stays mapped while this object lives and is only accessed
// through native byte operations or OS file reads, without Rust guest-byte
// references or Rust atomic accesses. Copies may tear; atomic methods use host atomic
// instructions. Commit is a host call that is safe to repeat concurrently.
unsafe impl Sync for Dram {}

/// Zero-initialized physical memory shared by guest address spaces.
///
/// The kernel creates one for all of DRAM, addressed by physical address minus
/// the DRAM base; pool regions and the TLS slab are offset ranges of it. Tests
/// and pool-less processes create small ones. Clones retain the same storage.
///
/// Copies run without a lock through one physical view. Aliases of the same
/// bytes (other offsets mapped at several guest addresses, other processes)
/// are coherent; a copy is not a transaction against concurrent writers, and
/// ordinary aligned word reads are indivisible on x86-64. Invalid ranges fail
/// before any byte changes.
#[derive(Clone)]
pub struct GuestBacking(pub(crate) Arc<Dram>);

impl GuestBacking {
    /// Size must be nonzero, aligned to host and guest pages and fit isize.
    /// Every page is committed.
    pub fn new(size: usize) -> Result<Self, GuestMemoryError> {
        Self::create(size, false, 0..0)
    }

    /// Reserves physical capacity committed later with [`commit`](Self::commit).
    /// Windows uses a reserved shared section; Linux storage is demand-paged.
    /// Copies and mapping admission reject uncommitted ranges. Commitment
    /// never shrinks; dropping all owners and aliases releases the storage.
    pub fn reserve(size: usize) -> Result<Self, GuestMemoryError> {
        Self::create(size, true, 0..0)
    }

    /// As [`reserve`](Self::reserve), with the pages of the page-aligned
    /// `lazy` offsets committed on their first access instead: mapping
    /// admission accepts them, [`commit`](Self::commit) leaves them, and a
    /// copy or a native access through any view commits the pages it
    /// reaches. A remote memory pool uses this, so a region its owner never
    /// touches costs no host memory or commit charge.
    pub fn reserve_with_lazy_range(
        size: usize,
        lazy: Range<u64>,
    ) -> Result<Self, GuestMemoryError> {
        aligned(lazy.start | lazy.end)?;
        if lazy.start > lazy.end {
            return Err(GuestMemoryError::OutOfRange);
        }
        checked_end(lazy.start, lazy.end - lazy.start, size as u64)?;
        enable_commit_on_access().map_err(GuestMemoryError::Host)?;
        Self::create(size, true, lazy)
    }

    fn create(size: usize, reserved: bool, lazy: Range<u64>) -> Result<Self, GuestMemoryError> {
        if (size as u64) & PAGE_MASK != 0 {
            return Err(GuestMemoryError::Unaligned);
        }
        let committed = if reserved {
            let words = (size as u64 >> PAGE_BITS).div_ceil(64) as usize;
            let mut bits = Vec::new();
            bits.try_reserve_exact(words)
                .map_err(GuestMemoryError::Allocation)?;
            bits.resize_with(words, || AtomicU64::new(0));
            Some(bits.into_boxed_slice())
        } else {
            None
        };
        let shared = if reserved {
            SharedMemory::reserve_with_lazy_range(size, lazy.start as usize..lazy.end as usize)
        } else {
            SharedMemory::new(size)
        }
        .map_err(GuestMemoryError::Host)?;
        let view = shared
            .map(0, size, Access::ReadWrite)
            .map_err(GuestMemoryError::Host)?;
        Ok(Self(Arc::new(Dram {
            shared,
            view,
            size: size as u64,
            committed,
            lazy,
            imported: std::sync::Mutex::new(Vec::new()),
        })))
    }

    pub fn size(&self) -> usize {
        self.0.size as usize
    }

    /// The start of the read-write host view of the whole backing, which
    /// stays mapped while any clone of this backing lives. Accesses through
    /// it follow the rules of this type's copies; a device that imports a
    /// range of it keeps a clone as the range's owner.
    pub fn host_view(&self) -> NonNull<u8> {
        NonNull::new(self.0.view.as_ptr().cast_mut()).expect("a mapped view is not null")
    }

    /// The memfd that holds the backing, sealed against resizing, from
    /// which a device imports ranges through udmabuf.
    #[cfg(target_os = "linux")]
    pub fn memfd(&self) -> std::os::fd::BorrowedFd<'_> {
        self.0.shared.memfd()
    }

    /// Records that a device imports the pages of `offset..offset + size`,
    /// a page-aligned range inside the backing. The import pins the pages,
    /// so from then on [`zero`](Self::zero) writes zeros over them instead
    /// of freeing them, which would leave the device the old pages. Commits
    /// the range's lazy pages: a Windows host-pointer import refuses
    /// uncommitted pages.
    pub fn mark_imported(&self, offset: u64, size: u64) -> Result<(), GuestMemoryError> {
        aligned(offset | size)?;
        self.admit(offset, size)?;
        let mut imported = self.0.imported.lock().unwrap();
        if imported.is_empty() {
            let words = (self.0.size >> PAGE_BITS).div_ceil(64) as usize;
            imported
                .try_reserve_exact(words)
                .map_err(GuestMemoryError::Allocation)?;
            imported.resize(words, 0);
        }
        for page in offset >> PAGE_BITS..(offset + size) >> PAGE_BITS {
            imported[(page / 64) as usize] |= 1 << (page % 64);
        }
        Ok(())
    }

    /// Calls `found` with each range of `offset..offset + size` whose host
    /// pages hold data, in increasing order and without allocating host
    /// memory for the rest, which reads zero. A page holds data from its
    /// first write until [`zero`](Self::zero) frees it. Hosts that cannot
    /// tell report the whole range.
    pub fn resident_ranges(
        &self,
        offset: u64,
        size: u64,
        mut found: impl FnMut(u64, u64),
    ) -> Result<(), GuestMemoryError> {
        self.validate_range(offset, size)?;
        #[cfg(target_os = "linux")]
        {
            self.0
                .shared
                .data_ranges(&self.0.view, offset, offset + size, |start, end| {
                    // Host pages may exceed guest pages; the range stays
                    // inside the request.
                    found(start.max(offset), end.min(offset + size));
                })
                .map_err(GuestMemoryError::Host)
        }
        #[cfg(not(target_os = "linux"))]
        {
            found(offset, offset + size);
            Ok(())
        }
    }

    /// True when both owners retain the same storage, regardless of offsets.
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// The backing's storage without keeping it: views of it count as
    /// references too.
    pub fn downgrade(&self) -> WeakSharedMemory {
        self.0.shared.downgrade()
    }

    pub(crate) fn shared(&self) -> &SharedMemory {
        &self.0.shared
    }

    /// Commits a nonempty host- and guest-page-aligned range, except its
    /// pages in the lazy range, which commit on first access. Repeated and
    /// concurrent commits preserve existing bytes; a failure commits nothing
    /// new and can be retried.
    pub fn commit(&self, offset: u64, size: u64) -> Result<(), GuestMemoryError> {
        aligned(offset | size)?;
        if size == 0 {
            return Err(GuestMemoryError::Host(io::Error::new(
                io::ErrorKind::InvalidInput,
                "commit range is empty",
            )));
        }
        let end = checked_end(offset, size, self.0.size)?;
        for (start, end) in self.outside_lazy(offset, end) {
            self.commit_pages(start, end)?;
        }
        Ok(())
    }

    /// Commits the aligned pages `offset..end`, which may be empty.
    fn commit_pages(&self, offset: u64, end: u64) -> Result<(), GuestMemoryError> {
        if offset == end {
            return Ok(());
        }
        let size = end - offset;
        self.0
            .view
            .commit(offset as usize, size as usize)
            .map_err(GuestMemoryError::Host)?;
        if let Some(bits) = &self.0.committed {
            for_each_word(offset, end, |word, mask| {
                bits[word].fetch_or(mask, Ordering::Release);
                true
            });
        }
        Ok(())
    }

    /// Checks the complete range without copying bytes. Commitment only grows,
    /// so a range admitted once stays valid. Empty ranges check endpoints only.
    pub fn validate_range(&self, offset: u64, size: u64) -> Result<(), GuestMemoryError> {
        let end = checked_end(offset, size, self.0.size)?;
        self.validate_commitment(offset, end)
    }

    /// The parts of `offset..end` before and after the lazy range.
    fn outside_lazy(&self, offset: u64, end: u64) -> [(u64, u64); 2] {
        let lazy = &self.0.lazy;
        [
            (offset, end.min(lazy.start).max(offset)),
            (offset.max(lazy.end).min(end), end),
        ]
    }

    /// Fails at the first uncommitted page outside the lazy range.
    fn validate_commitment(&self, offset: u64, end: u64) -> Result<(), GuestMemoryError> {
        if self.0.committed.is_none() {
            return Ok(());
        }
        if self.0.lazy.is_empty() {
            return self.check_committed(offset, end);
        }
        for (start, end) in self.outside_lazy(offset, end) {
            self.check_committed(start, end)?;
        }
        Ok(())
    }

    fn check_committed(&self, offset: u64, end: u64) -> Result<(), GuestMemoryError> {
        let Some(bits) = &self.0.committed else {
            return Ok(());
        };
        let mut missing = None;
        for_each_word(offset, end, |word, mask| {
            let absent = !bits[word].load(Ordering::Acquire) & mask;
            if absent != 0 {
                let page = word as u64 * 64 + u64::from(absent.trailing_zeros());
                missing = Some(offset.max(page << PAGE_BITS));
            }
            absent == 0
        });
        missing.map_or(Ok(()), |offset| {
            Err(GuestMemoryError::Uncommitted { offset })
        })
    }

    /// Checks a range, commits its lazy pages and returns its address in the
    /// physical view.
    fn admit(&self, offset: u64, size: u64) -> Result<*mut u8, GuestMemoryError> {
        let end = checked_end(offset, size, self.0.size)?;
        self.validate_commitment(offset, end)?;
        let lazy = &self.0.lazy;
        if !lazy.is_empty() && offset < lazy.end && end > lazy.start {
            self.commit_lazy(offset, end)?;
        }
        let base = self.0.view.as_mut_ptr().map_err(GuestMemoryError::Host)?;
        // SAFETY: the checked range lies inside the view.
        Ok(unsafe { base.add(offset as usize) })
    }

    /// Commits the lazy pages of `offset..end`, which overlaps the lazy
    /// range, that no commit recorded yet.
    #[cold]
    fn commit_lazy(&self, offset: u64, end: u64) -> Result<(), GuestMemoryError> {
        let lazy = &self.0.lazy;
        let start = offset.max(lazy.start);
        let end = end.min(lazy.end);
        if self.check_committed(start, end).is_ok() {
            return Ok(());
        }
        self.commit_pages(start & !PAGE_MASK, (end + PAGE_MASK) & !PAGE_MASK)
    }

    /// Copies physical bytes; invalid ranges leave the output unchanged.
    pub fn read(&self, offset: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        let source = self.admit(offset, output.len() as u64)?;
        // SAFETY: committed range inside the retained physical view.
        unsafe { copy::read(source, output) };
        Ok(())
    }

    /// Reads one little-endian word through the native concurrent-memory boundary.
    /// On x86-64 this is an ordinary MOV, including for unaligned addresses;
    /// aligned reads are indivisible, while unaligned reads may tear. No writeback
    /// or guest Rust reference is used. The retained backing keeps the view alive.
    #[inline]
    pub fn read_u32(&self, offset: u64) -> Result<u32, GuestMemoryError> {
        let source = self.admit(offset, 4)?;
        // SAFETY: all four bytes are committed in this retained physical view.
        Ok(unsafe { copy::read_u32(source) })
    }

    /// # Safety
    /// The four-byte range must already be validated inside committed storage
    /// or the lazy range, whose pages commit on this access. Commitment only
    /// grows; retaining this backing retains its physical view.
    #[inline]
    pub(crate) unsafe fn read_u32_validated(&self, offset: u64) -> u32 {
        // SAFETY: delegated committed range within the retained physical view.
        unsafe { copy::read_u32(self.0.view.as_ptr().add(offset as usize)) }
    }

    /// Copies bytes in, visible through every alias at once. Invalid ranges
    /// leave storage unchanged.
    pub fn write(&self, offset: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        let destination = self.admit(offset, input.len() as u64)?;
        // SAFETY: committed range inside the retained writable view.
        unsafe { copy::write(destination, input) };
        Ok(())
    }

    /// Reads once from a synchronous host file into retained physical storage.
    /// No Rust reference to the destination bytes is formed.
    pub fn read_file(
        &self,
        offset: u64,
        size: usize,
        file: &mut std::fs::File,
    ) -> io::Result<usize> {
        let destination = self.admit(offset, size as u64).map_err(io::Error::other)?;
        // SAFETY: the complete committed range remains mapped through this borrow.
        unsafe { read_file_native(file, destination, size) }
    }

    /// Sets a physical range to `value` with one fill.
    pub fn fill(&self, offset: u64, size: u64, value: u8) -> Result<(), GuestMemoryError> {
        let destination = self.admit(offset, size)?;
        // SAFETY: committed range inside the retained writable view.
        unsafe { copy::fill(destination, size as usize, value) };
        Ok(())
    }

    /// Sets a committed or lazy range to zero without allocating host memory
    /// for it where the host allows: Linux frees the range's host pages,
    /// which then read zero, except pages a device imported, which it
    /// overwrites with zeros. Windows cannot free pages of a section, so it
    /// writes zeros over the committed ones and leaves reserved pages, which
    /// read zero once committed.
    pub fn zero(&self, offset: u64, size: u64) -> Result<(), GuestMemoryError> {
        aligned(offset | size)?;
        self.validate_range(offset, size)?;
        #[cfg(target_os = "linux")]
        {
            // Held across each check and free, so no page is imported
            // between them.
            let imported = self.0.imported.lock().unwrap();
            if imported.is_empty() {
                return self
                    .0
                    .shared
                    .release(offset as usize, size as usize)
                    .map_err(GuestMemoryError::Host);
            }
            let is_imported = |page: u64| {
                imported
                    .get((page / 64) as usize)
                    .is_some_and(|word| word & (1 << (page % 64)) != 0)
            };
            let end = (offset + size) >> PAGE_BITS;
            let mut page = offset >> PAGE_BITS;
            while page < end {
                let pinned = is_imported(page);
                let run_start = page;
                while page < end && is_imported(page) == pinned {
                    page += 1;
                }
                let (start, length) = (run_start << PAGE_BITS, (page - run_start) << PAGE_BITS);
                if pinned {
                    // SAFETY: the range lies inside the retained writable
                    // view; an import pinned its pages, which read zero
                    // until written.
                    unsafe {
                        copy::fill(
                            self.0.view.as_ptr().add(start as usize).cast_mut(),
                            length as usize,
                            0,
                        )
                    };
                } else {
                    self.0
                        .shared
                        .release(start as usize, length as usize)
                        .map_err(GuestMemoryError::Host)?;
                }
            }
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.0
                .view
                .zero_committed(offset as usize, size as usize)
                .map_err(GuestMemoryError::Host)
        }
    }

    /// Copies several spans in order, for callers that write many small pieces
    /// of one region, such as converted video planes. Every span is validated
    /// before any byte is written, so an invalid span leaves storage unchanged.
    /// Later spans overwrite earlier ones where they overlap.
    pub fn write_spans(&self, spans: &[(u64, &[u8])]) -> Result<(), GuestMemoryError> {
        self.write_spans_iter(spans.iter().copied())
    }

    /// `write_spans` without a caller-built slice. Spans are validated before
    /// copying and checked again before each copy. The no-partial-write
    /// promise holds only when clones of the iterator yield the same spans; a
    /// changing iterator can fail after earlier writes but never writes
    /// outside committed storage.
    pub fn write_spans_iter<'a, I>(&self, spans: I) -> Result<(), GuestMemoryError>
    where
        I: Iterator<Item = (u64, &'a [u8])> + Clone,
    {
        for (offset, input) in spans.clone() {
            self.admit(offset, input.len() as u64)?;
        }
        for (offset, input) in spans {
            let destination = self.admit(offset, input.len() as u64)?;
            // SAFETY: this span was just checked to be committed storage.
            unsafe { copy::write(destination, input) };
        }
        Ok(())
    }

    /// Copies one physical span, preserving overlapping aliases like memmove.
    /// Both complete ranges are validated before any byte changes.
    pub fn copy_from(
        &self,
        source: &Self,
        source_offset: u64,
        destination_offset: u64,
        size: u64,
    ) -> Result<(), GuestMemoryError> {
        let from = source.admit(source_offset, size)?;
        let to = self.admit(destination_offset, size)?;
        // SAFETY: both committed ranges lie inside retained physical views.
        unsafe { copy::copy(from, to, size as usize) };
        Ok(())
    }
}

/// Lets accesses commit lazy pages. Linux backings are demand-paged, so
/// nothing is needed there; Windows commits reserved section pages in its
/// access fault handler.
fn enable_commit_on_access() -> io::Result<()> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        crate::fault::enable_commit_on_access()
    }
    #[cfg(target_os = "linux")]
    {
        Ok(())
    }
    #[cfg(all(target_os = "windows", not(target_arch = "x86_64")))]
    {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "lazy commitment needs the x86-64 access fault handler",
        ))
    }
}

/// Calls `visit(word, mask)` for the bitmap words covering the guest pages of
/// `offset..end` until it returns false.
fn for_each_word(offset: u64, end: u64, mut visit: impl FnMut(usize, u64) -> bool) {
    if offset == end {
        return;
    }
    let mut page = offset >> PAGE_BITS;
    let last = (end - 1) >> PAGE_BITS;
    while page <= last {
        let shift = page % 64;
        let count = (64 - shift).min(last - page + 1);
        let mask = if count == 64 {
            u64::MAX
        } else {
            ((1u64 << count) - 1) << shift
        };
        if !visit((page / 64) as usize, mask) {
            return;
        }
        page += count;
    }
}

pub(crate) fn aligned(value: u64) -> Result<(), GuestMemoryError> {
    if value & PAGE_MASK != 0 {
        Err(GuestMemoryError::Unaligned)
    } else {
        Ok(())
    }
}

pub(crate) fn checked_end(address: u64, size: u64, limit: u64) -> Result<u64, GuestMemoryError> {
    address
        .checked_add(size)
        .filter(|&end| end <= limit)
        .ok_or(GuestMemoryError::OutOfRange)
}

#[cfg(target_os = "linux")]
unsafe fn read_file_native(
    file: &mut std::fs::File,
    destination: *mut u8,
    size: usize,
) -> io::Result<usize> {
    use std::os::fd::AsRawFd;
    // SAFETY: the caller retains the writable destination and file handle.
    let count = unsafe {
        libc::read(
            file.as_raw_fd(),
            destination.cast(),
            size.min(isize::MAX as usize),
        )
    };
    if count < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(count as usize)
    }
}
#[cfg(target_os = "windows")]
unsafe fn read_file_native(
    file: &mut std::fs::File,
    destination: *mut u8,
    size: usize,
) -> io::Result<usize> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::{
        Wdk::Storage::FileSystem::NtReadFile,
        Win32::{
            Foundation::{RtlNtStatusToDosError, STATUS_END_OF_FILE, STATUS_PENDING},
            System::{
                IO::{IO_STATUS_BLOCK, IO_STATUS_BLOCK_0},
                Threading::{INFINITE, WaitForSingleObject},
            },
        },
    };
    let mut completion = IO_STATUS_BLOCK {
        Anonymous: IO_STATUS_BLOCK_0 {
            Status: STATUS_PENDING,
        },
        Information: 0,
    };
    // SAFETY: the file and committed destination remain alive until completion.
    // A null byte offset uses and advances the synchronous handle's cursor.
    let mut status = unsafe {
        NtReadFile(
            file.as_raw_handle(),
            std::ptr::null_mut(),
            None,
            std::ptr::null(),
            &mut completion,
            destination.cast(),
            size.min(u32::MAX as usize) as u32,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if status == STATUS_PENDING {
        // Match std::fs::File's synchronous completion boundary for custom handles.
        // Returning with pending I/O would let the OS outlive these stack/backing owners.
        unsafe {
            WaitForSingleObject(file.as_raw_handle(), INFINITE);
        }
        status = unsafe { completion.Anonymous.Status };
        if status == STATUS_PENDING {
            std::process::abort();
        }
    }
    if status == STATUS_END_OF_FILE {
        return Ok(0);
    }
    if status >= 0 {
        return Ok(completion.Information);
    }
    // SAFETY: status conversion has no pointer arguments.
    let error = io::Error::from_raw_os_error(unsafe { RtlNtStatusToDosError(status) } as i32);
    if error.kind() == io::ErrorKind::BrokenPipe {
        Ok(0)
    } else {
        Err(error)
    }
}
