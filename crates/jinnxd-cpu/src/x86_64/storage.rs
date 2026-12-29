//! Packed executable intervals; allocations retain only their reserved region.
use dynasmrt::AssemblyOffset;
use std::{
    io,
    sync::{Arc, Mutex},
};

const REGION_SIZE: usize = 256 * 1024 * 1024;
const COMMIT_SIZE: usize = 64 * 1024;

#[derive(Debug)]
pub(crate) struct CodeStorage {
    regions: Mutex<Vec<Arc<Region>>>,
    region_size: usize,
}
impl CodeStorage {
    pub(crate) fn new() -> Self {
        Self {
            regions: Mutex::new(Vec::new()),
            region_size: REGION_SIZE,
        }
    }
    pub(super) fn publish(&self, bytes: &[u8]) -> io::Result<ExecutableCode> {
        let size = bytes
            .len()
            .checked_add(3)
            .map(|size| size & !3)
            .filter(|size| *size != 0 && *size <= self.region_size)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "native image exceeds code region",
                )
            })?;
        // Inventory always precedes the region lock. Interval return needs only
        // the region lock and cannot retain or reacquire the inventory.
        let mut regions = self.regions.lock().unwrap();
        for region in regions.iter() {
            if let Some(code) = region.publish(bytes, size)? {
                return Ok(code);
            }
        }
        let region = Arc::new(Region::new(self.region_size)?);
        let code = region
            .publish(bytes, size)?
            .expect("fresh code region fits validated image");
        regions.push(region);
        Ok(code)
    }
    #[cfg(test)]
    pub(super) fn test_small() -> Self {
        Self {
            regions: Mutex::new(Vec::new()),
            region_size: COMMIT_SIZE,
        }
    }
    pub(super) fn from_region(code: &ExecutableCode) -> Self {
        Self {
            regions: Mutex::new(vec![code.region.clone()]),
            region_size: code.region.mapping.len(),
        }
    }
}

#[derive(Debug)]
struct State {
    /// Free intervals sorted by offset, coalesced.
    free: Vec<(usize, usize)>,
    /// Intervals returned since the last allocation, in retirement order.
    /// `allocate` merges them into `free` in one pass; inserting each into the
    /// sorted list would be quadratic for a large cache.
    released: Vec<(usize, usize)>,
    committed: usize,
}
impl State {
    fn new(size: usize) -> Self {
        Self {
            free: vec![(0, size)],
            released: Vec::new(),
            committed: 0,
        }
    }
    /// First fit by address.
    fn allocate(&mut self, size: usize) -> Option<usize> {
        self.merge_released();
        let index = self.free.iter().position(|&(_, length)| length >= size)?;
        let (offset, length) = self.free[index];
        if length == size {
            self.free.remove(index);
        } else {
            self.free[index] = (offset + size, length - size);
        }
        Some(offset)
    }
    fn release(&mut self, offset: usize, size: usize) {
        self.released.push((offset, size));
    }
    fn merge_released(&mut self) {
        match self.released.len() {
            0 => {}
            1 => {
                let (offset, size) = self.released.pop().unwrap();
                self.insert_free(offset, size);
            }
            _ => {
                self.released.sort_unstable();
                let merged = merge_sorted(self.free.drain(..), self.released.drain(..));
                self.free = merged;
            }
        }
    }
    fn insert_free(&mut self, mut offset: usize, mut size: usize) {
        let mut index = self.free.partition_point(|&(start, _)| start < offset);
        // An overlap means one interval was released twice.
        debug_assert!(
            index == self.free.len() || offset + size <= self.free[index].0,
            "released code interval overlaps a free interval"
        );
        debug_assert!(
            index == 0 || self.free[index - 1].0 + self.free[index - 1].1 <= offset,
            "released code interval overlaps a free interval"
        );
        if index < self.free.len() && offset + size == self.free[index].0 {
            size += self.free.remove(index).1;
        }
        if index > 0 && self.free[index - 1].0 + self.free[index - 1].1 == offset {
            index -= 1;
            let previous = self.free.remove(index);
            offset = previous.0;
            size += previous.1;
        }
        self.free.insert(index, (offset, size));
    }
}

fn merge_sorted(
    free: impl ExactSizeIterator<Item = (usize, usize)>,
    released: impl ExactSizeIterator<Item = (usize, usize)>,
) -> Vec<(usize, usize)> {
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(free.len() + released.len());
    let mut free = free.peekable();
    let mut released = released.peekable();
    loop {
        let next = match (free.peek(), released.peek()) {
            (Some(a), Some(b)) if a.0 < b.0 => free.next(),
            (Some(_), Some(_)) | (None, Some(_)) => released.next(),
            (Some(_), None) => free.next(),
            (None, None) => break,
        };
        let (offset, size) = next.unwrap();
        // An overlap means one interval was released twice.
        debug_assert!(
            merged.last().is_none_or(|last| last.0 + last.1 <= offset),
            "released code interval overlaps a free interval"
        );
        match merged.last_mut() {
            Some(last) if last.0 + last.1 == offset => last.1 += size,
            _ => merged.push((offset, size)),
        }
    }
    merged
}

#[derive(Debug)]
struct Region {
    #[cfg(target_os = "windows")]
    unwind: super::windows::FunctionTable,
    mapping: std::mem::ManuallyDrop<Mapping>,
    state: Mutex<State>,
}
impl Region {
    fn new(size: usize) -> io::Result<Self> {
        #[cfg(test)]
        check_failure(Failure::Reserve)?;
        let mapping = Mapping::reserve(size)?;
        Ok(Self {
            #[cfg(target_os = "windows")]
            unwind: super::windows::FunctionTable::new(mapping.base() as usize, size)?,
            mapping: std::mem::ManuallyDrop::new(mapping),
            state: Mutex::new(State::new(size)),
        })
    }
    fn commit(&self, offset: usize, length: usize) -> io::Result<()> {
        #[cfg(test)]
        check_failure(Failure::Commit)?;
        self.mapping.commit(offset, length)
    }
    fn protect(&self, offset: usize, length: usize, writable: bool) -> io::Result<()> {
        #[cfg(test)]
        check_failure(if writable {
            Failure::Writable
        } else {
            Failure::Executable
        })?;
        self.mapping.protect(offset, length, writable)
    }
    fn flush(&self, offset: usize, length: usize) -> io::Result<()> {
        #[cfg(test)]
        check_failure(Failure::Flush)?;
        self.mapping.flush(offset, length)
    }
    fn publish(self: &Arc<Self>, bytes: &[u8], size: usize) -> io::Result<Option<ExecutableCode>> {
        let mut state = self.state.lock().unwrap();
        let Some(offset) = state.allocate(size) else {
            return Ok(None);
        };
        let end = offset + size;
        if end > state.committed {
            let committed = (end + COMMIT_SIZE - 1) & !(COMMIT_SIZE - 1);
            if let Err(error) = self.commit(state.committed, committed - state.committed) {
                state.release(offset, size);
                return Err(error);
            }
            state.committed = committed;
        }
        let page = self.mapping.page_size();
        let start = offset & !(page - 1);
        let length = ((end + page - 1) & !(page - 1)) - start;
        if let Err(error) = self.protect(start, length, true) {
            // mprotect can change a prefix before failing. Restore the complete
            // range before returning it to the allocator; neighbors stay executable.
            if self.protect(start, length, false).is_ok() {
                state.release(offset, size);
            }
            return Err(error);
        }
        // SAFETY: The allocator exclusively owns this interval and the region
        // lock serializes page protection with every other publisher. Live
        // neighbors remain executable while these pages are temporarily RWX.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.mapping.base().add(offset),
                bytes.len(),
            );
        }
        // A failed RX restoration quarantines the interval until region disposal.
        // Returning it here could expose partially protected storage for reuse.
        self.protect(start, length, false)?;
        if let Err(error) = self.flush(offset, bytes.len()) {
            state.release(offset, size);
            return Err(error);
        }
        Ok(Some(ExecutableCode {
            region: self.clone(),
            offset,
            length: bytes.len(),
            allocated: size,
        }))
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        if !self.unwind.delete() {
            // A failed deletion leaves the OS holding the callback context.
            // Retain both context and reservation rather than leave dangling data.
            self.unwind.retain_context();
            return;
        }
        // SAFETY: Last allocation is gone and region callback deletion completed.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.mapping);
        }
    }
}

#[derive(Debug)]
pub(super) struct ExecutableCode {
    region: Arc<Region>,
    offset: usize,
    length: usize,
    allocated: usize,
}
impl ExecutableCode {
    pub(super) fn len(&self) -> usize {
        self.length
    }
    pub(super) fn append_body_range(&self, offset: usize, body_len: usize, output: &mut Vec<u8>) {
        assert!(
            body_len != 0
                && offset
                    .checked_add(body_len)
                    .is_some_and(|end| end <= self.length)
        );
        // SAFETY: Borrowing this live ExecutableCode reserves its exclusive
        // interval; a region Arc alone would not prevent interval reuse. No
        // writer changes published body bytes. Neighbor publication writes only
        // disjoint intervals and transitions shared pages RX <-> RWX, retaining
        // READ on Linux and Windows even on partial protection failures. Failed
        // unpublished intervals are quarantined/released without invalidating
        // this owner, and the retained region cannot be unmapped during this
        // borrow. The validated prefix is within this <=256 MiB allocation.
        let body =
            unsafe { std::slice::from_raw_parts(self.ptr(AssemblyOffset(offset)), body_len) };
        output.extend_from_slice(body);
    }
    pub(super) fn ptr(&self, offset: AssemblyOffset) -> *const u8 {
        assert!(offset.0 < self.length);
        // SAFETY: Both offsets are within this live region allocation.
        unsafe { self.region.mapping.base().add(self.offset + offset.0) }
    }
    #[cfg(target_os = "windows")]
    pub(super) fn register_unwind(&self, length: usize) -> io::Result<super::windows::Membership> {
        self.region.unwind.insert(self.offset, length, self.length)
    }
}
impl Drop for ExecutableCode {
    fn drop(&mut self) {
        // Owners remove fault sites and unwind membership before this field drops.
        self.region
            .state
            .lock()
            .unwrap()
            .release(self.offset, self.allocated);
    }
}

#[cfg(target_os = "windows")]
use super::windows::Mapping;
#[cfg(target_os = "linux")]
#[derive(Debug)]
struct Mapping {
    base: std::ptr::NonNull<u8>,
    length: usize,
    page: usize,
}
#[cfg(target_os = "linux")]
// SAFETY: Access is restricted to disjoint allocated intervals; publication
// serializes protection changes. The reservation has no thread affinity.
unsafe impl Send for Mapping {}
#[cfg(target_os = "linux")]
unsafe impl Sync for Mapping {}
#[cfg(target_os = "linux")]
impl Mapping {
    fn reserve(length: usize) -> io::Result<Self> {
        // SAFETY: Anonymous private reservation with no initial access.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: Linux supplies a positive power-of-two page size.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        Ok(Self {
            base: std::ptr::NonNull::new(base.cast()).expect("non-null mmap"),
            length,
            page,
        })
    }
    fn base(&self) -> *mut u8 {
        self.base.as_ptr()
    }
    fn len(&self) -> usize {
        self.length
    }
    fn page_size(&self) -> usize {
        self.page
    }
    fn commit(&self, offset: usize, length: usize) -> io::Result<()> {
        self.protect(offset, length, false)
    }
    fn protect(&self, offset: usize, length: usize, writable: bool) -> io::Result<()> {
        let protection =
            libc::PROT_READ | libc::PROT_EXEC | if writable { libc::PROT_WRITE } else { 0 };
        // SAFETY: The caller holds the publication lock and supplies complete
        // pages inside this reservation, retaining EXEC for immutable neighbors.
        if unsafe { libc::mprotect(self.base().add(offset).cast(), length, protection) } != 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
    fn flush(&self, _: usize, _: usize) -> io::Result<()> {
        Ok(())
    }
}
#[cfg(target_os = "linux")]
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: Last region owner; all executable intervals and metadata drained.
        unsafe {
            libc::munmap(self.base().cast(), self.length);
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Failure {
    Reserve,
    Commit,
    Writable,
    Executable,
    Flush,
}
#[cfg(test)]
thread_local! { static FAILURE: std::cell::Cell<Option<Failure>> = const { std::cell::Cell::new(None) }; }
#[cfg(test)]
pub(super) fn check_failure(operation: Failure) -> io::Result<()> {
    FAILURE.with(|failure| {
        if failure.get() == Some(operation) {
            failure.set(None);
            Err(io::Error::other("injected executable storage failure"))
        } else {
            Ok(())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn storage() -> CodeStorage {
        CodeStorage::test_small()
    }
    fn call(code: &ExecutableCode) -> u32 {
        // SAFETY: Test publishes MOV EAX,imm32; RET and retains its owner.
        unsafe {
            let function: unsafe extern "C" fn() -> u32 =
                std::mem::transmute(code.ptr(AssemblyOffset(0)));
            function()
        }
    }
    #[test]
    fn body_readback_excludes_suffix_and_retains_interval() {
        let storage = storage();
        let body = [0xb8, 42, 0, 0, 0, 0xc3];
        let mut wrapped = body.to_vec();
        wrapped.extend_from_slice(&[0xaa, 0xbb, 0xcc, 0xdd]);
        let code = storage.publish(&wrapped).unwrap();
        drop(storage);
        let mut output = vec![0x55];
        code.append_body_range(0, body.len(), &mut output);
        assert_eq!(output, [0x55, 0xb8, 42, 0, 0, 0, 0xc3]);
        assert_eq!(call(&code), 42);
    }

    #[test]
    fn packed_neighbors_execute_and_freed_intervals_reuse() {
        let storage = storage();
        let first = storage.publish(&[0xb8, 17, 0, 0, 0, 0xc3]).unwrap();
        let second = storage.publish(&[0xb8, 29, 0, 0, 0, 0xc3]).unwrap();
        assert_eq!(
            second.ptr(AssemblyOffset(0)) as usize - first.ptr(AssemblyOffset(0)) as usize,
            8
        );
        assert_eq!(call(&first), 17);
        assert_eq!(call(&second), 29);
        let address = first.ptr(AssemblyOffset(0));
        drop(first);
        let replacement = storage.publish(&[0xb8, 41, 0, 0, 0, 0xc3]).unwrap();
        assert_eq!(replacement.ptr(AssemblyOffset(0)), address);
        assert_eq!(call(&second), 29);
        assert_eq!(call(&replacement), 41);
    }
    #[test]
    fn outside_allocation_retains_only_its_region() {
        let storage = storage();
        let retained = storage.publish(&[0xb8, 17, 0, 0, 0, 0xc3]).unwrap();
        let full = storage.publish(&vec![0xc3; COMMIT_SIZE]).unwrap();
        let required = Arc::downgrade(&retained.region);
        let unrelated = Arc::downgrade(&full.region);
        drop(full);
        drop(storage);
        assert!(required.upgrade().is_some());
        assert!(unrelated.upgrade().is_none());
        assert_eq!(call(&retained), 17);
        drop(retained);
        assert!(required.upgrade().is_none());
    }
    #[test]
    fn publication_failure_keeps_neighbors_and_quarantines_rx() {
        for operation in [
            Failure::Reserve,
            Failure::Commit,
            Failure::Writable,
            Failure::Executable,
            Failure::Flush,
        ] {
            let storage = storage();
            let first = storage.publish(&[0xb8, 17, 0, 0, 0, 0xc3]).unwrap();
            let region = first.region.clone();
            let bytes = if matches!(operation, Failure::Reserve | Failure::Commit) {
                vec![0xc3; COMMIT_SIZE]
            } else {
                vec![0xc3]
            };
            FAILURE.with(|failure| failure.set(Some(operation)));
            assert!(storage.publish(&bytes).is_err());
            assert_eq!(call(&first), 17);
            let next = storage.publish(&[0xc3]).unwrap();
            if matches!(operation, Failure::Executable) {
                assert_eq!(next.offset, 12, "failed RX interval must not be reused");
            } else if matches!(operation, Failure::Writable | Failure::Flush) {
                assert_eq!(
                    next.offset, 8,
                    "safe failed publication returns its interval"
                );
            }
            assert!(Arc::ptr_eq(&region, &next.region));
        }
    }
    #[cfg(target_os = "windows")]
    #[test]
    fn every_region_has_stable_unwind_lookup_membership() {
        use super::super::compiler::unwind::{self, Registration};
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
        let storage = storage();
        let mut owners = Vec::new();
        for _ in 0..3 {
            let mut bytes = vec![0xc3; COMMIT_SIZE - 4];
            bytes[0] = 0xc3;
            let code = storage.publish(&unwind::image(&bytes, 0)).unwrap();
            let registration = Registration::new(&code, bytes.len(), 0).unwrap();
            let pc = code.ptr(AssemblyOffset(0)) as u64;
            let mut base = 0;
            // SAFETY: Both code and metadata are retained through lookup/consumption.
            let record = unsafe { RtlLookupFunctionEntry(pc, &mut base, std::ptr::null_mut()) };
            assert!(!record.is_null());
            assert_eq!(base, code.region.mapping.base() as u64);
            assert_eq!(unsafe { (*record).BeginAddress }, 0);
            owners.push((registration, code, record));
        }
        for (_, code, record) in &owners {
            let mut base = 0;
            let found = unsafe {
                RtlLookupFunctionEntry(
                    code.ptr(AssemblyOffset(0)) as u64,
                    &mut base,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(
                found, *record,
                "other region publications must not replace stable records"
            );
        }
    }
    /// Code retirement returns intervals in table order. Releasing a large
    /// cache merges in one pass and coalesces back into one first-fit interval.
    #[test]
    fn random_order_release_merges_in_one_pass_and_coalesces() {
        const UNITS: usize = 300_000;
        const SIZE: usize = 640;
        let mut state = State::new(REGION_SIZE);
        let offsets: Vec<_> = (0..UNITS).map(|_| state.allocate(SIZE).unwrap()).collect();
        let mut order: Vec<_> = (0..UNITS).collect();
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for index in (1..order.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            order.swap(index, (seed % (index as u64 + 1)) as usize);
        }
        let (kept, released) = order.split_at(2);
        let free_before = state.free.clone();
        for &unit in released {
            state.release(offsets[unit], SIZE);
        }
        assert_eq!(state.free, free_before, "releases must remain deferred");
        assert_eq!(
            state.released,
            released
                .iter()
                .map(|&unit| (offsets[unit], SIZE))
                .collect::<Vec<_>>()
        );
        let mut pending = state.released.clone();
        pending.sort_unstable();
        let free_visits = std::cell::Cell::new(0);
        let released_visits = std::cell::Cell::new(0);
        let merged = merge_sorted(
            state
                .free
                .iter()
                .copied()
                .inspect(|_| free_visits.set(free_visits.get() + 1)),
            pending
                .iter()
                .copied()
                .inspect(|_| released_visits.set(released_visits.get() + 1)),
        );
        assert_eq!(free_visits.get(), state.free.len());
        assert_eq!(released_visits.get(), pending.len());
        let mut retained = kept.iter().map(|&unit| offsets[unit]).collect::<Vec<_>>();
        retained.sort_unstable();
        let mut expected = Vec::new();
        let mut start = 0;
        for offset in retained {
            if start < offset {
                expected.push((start, offset - start));
            }
            start = offset + SIZE;
        }
        if start < REGION_SIZE {
            expected.push((start, REGION_SIZE - start));
        }
        assert_eq!(merged, expected);
        // First fit by address, over intervals released together.
        let lowest = released.iter().map(|&unit| offsets[unit]).min();
        assert_eq!(state.allocate(SIZE), lowest);
        state.release(lowest.unwrap(), SIZE);
        for &unit in kept {
            state.release(offsets[unit], SIZE);
        }
        assert_eq!(state.allocate(REGION_SIZE), Some(0));
        assert!(state.free.is_empty());
        assert!(
            free_visits.get() + released_visits.get() <= 2 * UNITS,
            "bulk merge must consume each free or released interval once"
        );
    }
    #[test]
    fn neighbor_executes_during_shared_page_publications() {
        let storage = storage();
        let neighbor = storage.publish(&[0xb8, 17, 0, 0, 0, 0xc3]).unwrap();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let ready = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let executor = scope.spawn(|| {
                ready.wait();
                while !stop.load(std::sync::atomic::Ordering::Acquire) {
                    assert_eq!(call(&neighbor), 17);
                    let mut body = Vec::new();
                    neighbor.append_body_range(0, 6, &mut body);
                    assert_eq!(body, [0xb8, 17, 0, 0, 0, 0xc3]);
                }
            });
            ready.wait();
            for value in 20..36 {
                let code = storage.publish(&[0xb8, value, 0, 0, 0, 0xc3]).unwrap();
                assert_eq!(call(&code), u32::from(value));
            }
            stop.store(true, std::sync::atomic::Ordering::Release);
            executor.join().unwrap();
        });
        assert_eq!(call(&neighbor), 17);
    }
}
