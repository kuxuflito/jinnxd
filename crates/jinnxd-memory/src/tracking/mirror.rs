use super::MemoryTracker;
use crate::GuestMemoryError;

/// Current-VA reads owned by the tracked memory manager, without tracking signals.
pub trait UntrackedMemory: Send + Sync {
    fn read_untracked(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError>;
    fn matches_untracked(&self, address: u64, expected: &[u8]) -> Result<bool, GuestMemoryError>;
}

impl MemoryTracker {
    pub fn bind_memory(
        &self,
        memory: std::sync::Weak<dyn UntrackedMemory>,
    ) -> Result<(), GuestMemoryError> {
        self.0.memory.set(memory).map_err(|_| {
            GuestMemoryError::Host(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "tracker memory owner is already bound",
            ))
        })
    }

    pub(super) fn memory(&self) -> Result<std::sync::Arc<dyn UntrackedMemory>, GuestMemoryError> {
        self.0
            .memory
            .get()
            .and_then(std::sync::Weak::upgrade)
            .ok_or(GuestMemoryError::UnsupportedAccess)
    }

    /// Bounds the access to the mirror. Mapping is validated by the caller.
    fn mirror_offset(&self, address: u64, size: usize) -> Result<usize, GuestMemoryError> {
        Ok(self.0.offset(address, size as u64)? as usize)
    }

    /// # Safety
    /// `mirror` is the writable, stable address-zero mirror retained by the caller
    /// for this tracker. The caller validated the range as mapped, by
    /// `signal_memory_tracking` for tracked accesses or `validate_mapped_range`
    /// for untracked ones. No references to guest bytes or mutable mapping
    /// metadata span this access.
    pub unsafe fn read_mirror(
        &self,
        mirror: *mut u8,
        address: u64,
        output: &mut [u8],
    ) -> Result<(), GuestMemoryError> {
        // SAFETY: this initialized host slice is writable for its full extent.
        unsafe { self.read_mirror_to(mirror, address, output.as_mut_ptr(), output.len()) }
    }

    /// The mirror bytes of `address..address + size`, read in place.
    ///
    /// # Safety
    /// Same mirror ownership and validation as `read_mirror`, for `'a`: the
    /// caller retains the mirror while the bytes are read. A guest unmapping
    /// the range meanwhile makes later reads fault; the reads are assembly, so
    /// Rust assumes nothing of them.
    pub unsafe fn mirror_bytes<'a>(
        &self,
        mirror: *const u8,
        address: u64,
        size: usize,
    ) -> Result<crate::copy::SharedBytes<'a>, GuestMemoryError> {
        let offset = self.mirror_offset(address, size)?;
        // SAFETY: the caller's retained, validated range; other threads
        // change it only through guest code and the copy module.
        Ok(unsafe { crate::copy::SharedBytes::new(mirror.add(offset), size) })
    }

    /// # Safety
    /// Same mirror ownership, validation and disjointness as `read_mirror`.
    /// On success every destination byte is initialized; failure publishes none.
    pub unsafe fn read_mirror_uninit(
        &self,
        mirror: *mut u8,
        address: u64,
        output: &mut [std::mem::MaybeUninit<u8>],
    ) -> Result<(), GuestMemoryError> {
        // SAFETY: MaybeUninit storage is writable without an initialized slice.
        unsafe { self.read_mirror_to(mirror, address, output.as_mut_ptr().cast(), output.len()) }
    }

    unsafe fn read_mirror_to(
        &self,
        mirror: *mut u8,
        address: u64,
        output: *mut u8,
        length: usize,
    ) -> Result<(), GuestMemoryError> {
        let offset = self.mirror_offset(address, length)?;
        // SAFETY: the caller retains the mirror, validated the mapped source,
        // and supplies a separate writable destination of this length.
        unsafe { crate::fault::width::read(mirror.add(offset), output, length) };
        Ok(())
    }

    /// # Safety
    /// Same retained mirror and aliasing requirements as `read_mirror`.
    pub unsafe fn write_mirror(
        &self,
        mirror: *mut u8,
        address: u64,
        input: &[u8],
    ) -> Result<(), GuestMemoryError> {
        let offset = self.mirror_offset(address, input.len())?;
        // SAFETY: the caller retains the writable mirror and separate input.
        unsafe { crate::fault::width::write(mirror.add(offset), input) };
        Ok(())
    }

    /// As `write_mirror`, from bytes other threads may change meanwhile.
    ///
    /// # Safety
    /// Same retained mirror and aliasing requirements as `write_mirror`.
    pub unsafe fn write_mirror_shared(
        &self,
        mirror: *mut u8,
        address: u64,
        input: crate::copy::SharedBytes<'_>,
    ) -> Result<(), GuestMemoryError> {
        let offset = self.mirror_offset(address, input.len())?;
        // SAFETY: the caller retains the writable mirror and separate input.
        unsafe { crate::fault::width::write_shared(mirror.add(offset), input) };
        Ok(())
    }

    /// # Safety
    /// Same retained mirror and aliasing requirements as `write_mirror`.
    pub unsafe fn fill_mirror(
        &self,
        mirror: *mut u8,
        address: u64,
        size: u64,
        value: u32,
    ) -> Result<(), GuestMemoryError> {
        if !size.is_multiple_of(4) {
            return Err(GuestMemoryError::OutOfRange);
        }
        let size = usize::try_from(size).map_err(|_| GuestMemoryError::OutOfRange)?;
        let offset = self.mirror_offset(address, size)?;
        // SAFETY: the caller retains the writable mirror for the entire fill.
        unsafe { crate::copy::fill_u32(mirror.add(offset), size, value) };
        Ok(())
    }

    /// # Safety
    /// Same retained mirror and aliasing requirements as `read_mirror`.
    pub unsafe fn matches_mirror(
        &self,
        mirror: *mut u8,
        address: u64,
        expected: &[u8],
    ) -> Result<bool, GuestMemoryError> {
        let offset = self.mirror_offset(address, expected.len())?;
        // SAFETY: the caller validated the mapped span; expected is host storage.
        Ok(unsafe { crate::copy::matches(mirror.add(offset), expected) })
    }

    /// # Safety
    /// Same retained mirror and aliasing requirements as `read_mirror`.
    pub unsafe fn atomic_read_mirror(
        &self,
        mirror: *mut u8,
        address: u64,
        bytes: u8,
    ) -> Result<u128, GuestMemoryError> {
        crate::validate_atomic_access(address, bytes)?;
        let offset = self.mirror_offset(address, bytes as usize)?;
        // SAFETY: the validated mirror span is readable and writable for CAS.
        unsafe { crate::copy::load(mirror.add(offset), bytes) }
    }

    /// # Safety
    /// Same retained mirror and aliasing requirements as `write_mirror`.
    pub unsafe fn compare_exchange_mirror(
        &self,
        mirror: *mut u8,
        address: u64,
        bytes: u8,
        expected: u128,
        value: u128,
    ) -> Result<u128, GuestMemoryError> {
        crate::validate_atomic_access(address, bytes)?;
        let offset = self.mirror_offset(address, bytes as usize)?;
        // SAFETY: the retained mirror supports atomic accesses across aliases.
        unsafe { crate::copy::compare_exchange(mirror.add(offset), bytes, expected, value) }
    }
}
