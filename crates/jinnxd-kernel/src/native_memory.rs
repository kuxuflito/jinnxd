//! Host-mapped access retains reservations without borrowing mapping metadata.
use crate::process::MemoryOwner;
use jinnxd_memory::{GuestMemory, GuestMemoryError};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadTracking {
    Tracked,
    Untracked,
}

pub(crate) struct CpuMemoryView<'a>(pub(crate) &'a MemoryOwner);
impl jinnxd_memory::UntrackedMemory for MemoryOwner {
    fn read_untracked(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        CpuMemoryView(self).read_with_tracking(address, output, ReadTracking::Untracked)
    }

    fn matches_untracked(&self, address: u64, expected: &[u8]) -> Result<bool, GuestMemoryError> {
        self.tracker
            .validate_mapped_range(address, expected.len() as u64)?;
        // SAFETY: this owner retains the mirror; the range was validated as mapped.
        unsafe {
            self.tracker
                .matches_mirror(self.mirror as *mut u8, address, expected)
        }
    }
}

impl<'a> CpuMemoryView<'a> {
    pub(crate) fn prepare_read(
        &self,
        address: u64,
        size: usize,
    ) -> Result<PreparedRead<'a>, GuestMemoryError> {
        self.0.tracker.validate_mapped_range(address, size as u64)?;
        Ok(PreparedRead {
            memory: self.0,
            address,
            size,
        })
    }
    /// The current bytes of a mapped range, read in place while the view
    /// lives, with read tracking signalled first when `tracking` asks.
    pub(crate) fn shared_bytes(
        &self,
        address: u64,
        size: usize,
        tracking: ReadTracking,
    ) -> Result<jinnxd_memory::copy::SharedBytes<'a>, GuestMemoryError> {
        match tracking {
            ReadTracking::Tracked => {
                self.0
                    .tracker
                    .signal_memory_tracking(address, size as u64, false)?
            }
            ReadTracking::Untracked => {
                self.0.tracker.validate_mapped_range(address, size as u64)?
            }
        }
        // SAFETY: MemoryOwner retains this stable mirror for 'a, and the range
        // was validated as mapped.
        unsafe {
            self.0
                .tracker
                .mirror_bytes(self.0.mirror as *const u8, address, size)
        }
    }
    pub(crate) fn atomic_read_untracked(
        &self,
        address: u64,
        bytes: u8,
    ) -> Result<u128, GuestMemoryError> {
        // SAFETY: the retained writable mirror supports CAS loads across aliases.
        unsafe {
            self.0
                .tracker
                .atomic_read_mirror(self.0.mirror as *mut u8, address, bytes)
        }
    }
    pub(crate) fn read_with_tracking(
        &self,
        address: u64,
        output: &mut [u8],
        tracking: ReadTracking,
    ) -> Result<(), GuestMemoryError> {
        let size = output.len() as u64;
        match tracking {
            ReadTracking::Tracked => self
                .0
                .tracker
                .signal_memory_tracking(address, size, false)?,
            ReadTracking::Untracked => self.0.tracker.validate_mapped_range(address, size)?,
        }
        // SAFETY: MemoryOwner retains this stable mirror and its backing. No
        // GuestAddressSpace or architectural reference spans the raw copy.
        unsafe {
            self.0
                .tracker
                .read_mirror(self.0.mirror as *mut u8, address, output)
        }
    }
    pub(crate) fn fill_untracked(
        &self,
        address: u64,
        size: u64,
        value: u32,
    ) -> Result<(), GuestMemoryError> {
        self.0.tracker.validate_mapped_range(address, size)?;
        // SAFETY: MemoryOwner retains the writable mirror and backing mappings.
        unsafe {
            self.0
                .tracker
                .fill_mirror(self.0.mirror as *mut u8, address, size, value)
        }
    }
    pub(crate) fn write_untracked(
        &self,
        address: u64,
        input: &[u8],
    ) -> Result<(), GuestMemoryError> {
        self.0
            .tracker
            .validate_mapped_range(address, input.len() as u64)?;
        // SAFETY: the owner retains the writable mirror and input is host storage.
        unsafe {
            self.0
                .tracker
                .write_mirror(self.0.mirror as *mut u8, address, input)
        }
    }
    pub(crate) fn write_untracked_shared(
        &self,
        address: u64,
        input: jinnxd_memory::copy::SharedBytes<'_>,
    ) -> Result<(), GuestMemoryError> {
        self.0
            .tracker
            .validate_mapped_range(address, input.len() as u64)?;
        // SAFETY: the owner retains the writable mirror; input lies outside it.
        unsafe {
            self.0
                .tracker
                .write_mirror_shared(self.0.mirror as *mut u8, address, input)
        }
    }
}
impl GuestMemory for CpuMemoryView<'_> {
    fn mapped_size(&self, address: u64, maximum: u64) -> Option<u64> {
        Some(self.0.tracker.mapped_size(address, maximum))
    }
    fn native_view(&self) -> Option<jinnxd_memory::NativeMemoryView> {
        self.0.native.as_ref()?.native_view()
    }
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        self.read_with_tracking(address, output, ReadTracking::Tracked)
    }
    fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        let tracker = &self.0.tracker;
        tracker.tracked_write(address, input.len() as u64, || {
            // SAFETY: the owner retains the writable mirror, the tracker validated the range as
            // mapped, and input is host storage.
            unsafe { tracker.write_mirror(self.0.mirror as *mut u8, address, input) }
        })?
    }
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
        let mut output = [0; 4];
        self.read_with_tracking(address, &mut output, ReadTracking::Untracked)?;
        Ok(u32::from_le_bytes(output))
    }
    fn fetch_halfword(&self, address: u64) -> Result<u16, GuestMemoryError> {
        let mut output = [0; 2];
        self.read_with_tracking(address, &mut output, ReadTracking::Untracked)?;
        Ok(u16::from_le_bytes(output))
    }
    fn atomic_read(&self, address: u64, bytes: u8) -> Result<u128, GuestMemoryError> {
        jinnxd_memory::validate_atomic_access(address, bytes)?;
        self.0
            .tracker
            .signal_memory_tracking(address, bytes.into(), false)?;
        self.atomic_read_untracked(address, bytes)
    }
    fn compare_exchange(
        &self,
        address: u64,
        bytes: u8,
        expected: u128,
        value: u128,
    ) -> Result<u128, GuestMemoryError> {
        jinnxd_memory::validate_atomic_access(address, bytes)?;
        let tracker = &self.0.tracker;
        // A failed exchange is reported as a landed write too: the tracker learns of a write
        // before it knows whether the exchange stores, and an extra mark costs only an upload.
        tracker.tracked_write(address, bytes.into(), || {
            // SAFETY: the validated mirror span supports the requested atomic width.
            unsafe {
                tracker.compare_exchange_mirror(
                    self.0.mirror as *mut u8,
                    address,
                    bytes,
                    expected,
                    value,
                )
            }
        })?
    }
}

pub(crate) struct PreparedRead<'a> {
    memory: &'a MemoryOwner,
    address: u64,
    size: usize,
}
// SAFETY: The prepared source reports its exact range length. Success follows
// a full raw copy into a destination of that length; errors precede the copy
// and unwind never reports completion. No guest reference is formed.
unsafe impl jinnxd_memory::copy::ByteSource for super::device_memory::DeviceMemoryRead<'_> {
    fn byte_len(&self) -> usize {
        self.0.size
    }
    fn initialize(self, output: &mut [std::mem::MaybeUninit<u8>]) -> Result<(), GuestMemoryError> {
        let source = self.0;
        if output.len() != source.size {
            return Err(GuestMemoryError::OutOfRange);
        }
        // SAFETY: Preparation validated this bounded source; memory retains its
        // mirror reservation. Mapping changes retain the native fault/remap
        // window. Raw reads initialize the full output only on success.
        unsafe {
            source.memory.tracker.read_mirror_uninit(
                source.memory.mirror as *mut u8,
                source.address,
                output,
            )
        }
    }
}

pub(crate) fn register(
    tracker: jinnxd_memory::MemoryTracker,
    base: *mut u8,
    mirror: usize,
    storage: Arc<std::sync::RwLock<crate::process::MemoryInner>>,
) -> Result<jinnxd_memory::FaultMapping, GuestMemoryError> {
    // SAFETY: the storage owns both stable reservations and backing. Generated
    // code retains registration ownership through compilation and execution.
    unsafe {
        jinnxd_memory::FaultMapping::new_guarded_with_mirror(
            tracker,
            base,
            mirror as *mut u8,
            storage,
        )
    }
}
