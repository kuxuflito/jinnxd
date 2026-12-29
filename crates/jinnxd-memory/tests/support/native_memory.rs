//! Native fixtures own the production address space, registration and mirror.
use super::memory_api::{
    FaultMapping, GuestAddressSpace, GuestBacking, GuestMemory, GuestMemoryError, MemoryTracker,
    NativeMemoryView, PAGE_SIZE,
};
use std::sync::{Arc, Mutex};

pub fn space(backing: GuestBacking, size: usize) -> Result<GuestAddressSpace, GuestMemoryError> {
    let bits = usize::BITS
        - size
            .max(PAGE_SIZE as usize)
            .next_power_of_two()
            .leading_zeros()
        - 1;
    GuestAddressSpace::with_base_view(backing, bits)
}

pub struct NativeMemory {
    registration: Arc<FaultMapping>,
    pub tracker: MemoryTracker,
    pub(super) _owner: Arc<Mutex<GuestAddressSpace>>,
    mirror: usize,
}
impl NativeMemory {
    /// # Safety
    /// The owner stays in this container until the registration and all native
    /// views retire. Mapping transitions use the fixture's publish protocol.
    pub unsafe fn register(
        tracker: MemoryTracker,
        owner: Arc<Mutex<GuestAddressSpace>>,
    ) -> Result<Self, GuestMemoryError> {
        let (base, mirror) = {
            let mut space = owner.lock().unwrap();
            assert!(tracker.address() + tracker.size() <= space.size());
            (space.base_view().unwrap(), space.ensure_mirror().unwrap())
        };
        // SAFETY: the fixture retains both production reservations, including
        // the base guard. No mapping metadata borrow spans native access.
        let registration = Arc::new(unsafe {
            FaultMapping::new_guarded_with_mirror(tracker.clone(), base, mirror, owner.clone())?
        });
        Ok(Self {
            registration,
            tracker,
            _owner: owner,
            mirror: mirror as usize,
        })
    }
    pub fn native_view(&self) -> Option<NativeMemoryView> {
        self.registration.native_view()
    }
    fn read_untracked(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        self.tracker
            .validate_mapped_range(address, output.len() as u64)?;
        self.read_mirror(address, output)
    }
    /// Reads a range the caller validated as mapped.
    fn read_mirror(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        // SAFETY: the owned production space retains the mirror and the caller
        // validated the mapped range.
        unsafe {
            self.tracker
                .read_mirror(self.mirror as *mut u8, address, output)
        }
    }
    /// Writes a range the caller validated as mapped.
    fn write_mirror(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        // SAFETY: the owned mirror is writable and the caller validated the
        // mapped range.
        unsafe {
            self.tracker
                .write_mirror(self.mirror as *mut u8, address, input)
        }
    }
}
impl GuestMemory for NativeMemory {
    fn native_view(&self) -> Option<NativeMemoryView> {
        self.native_view()
    }
    fn mapped_size(&self, address: u64, size: u64) -> Option<u64> {
        Some(self.tracker.mapped_size(address, size))
    }
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        self.tracker
            .signal_memory_tracking(address, output.len() as u64, false)?;
        self.read_mirror(address, output)
    }
    fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        self.tracker
            .signal_memory_tracking(address, input.len() as u64, true)?;
        self.write_mirror(address, input)
    }
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
        let mut output = [0; 4];
        self.read_untracked(address, &mut output)?;
        Ok(u32::from_le_bytes(output))
    }
    fn fetch_halfword(&self, address: u64) -> Result<u16, GuestMemoryError> {
        let mut output = [0; 2];
        self.read_untracked(address, &mut output)?;
        Ok(u16::from_le_bytes(output))
    }
    fn atomic_read(&self, address: u64, bytes: u8) -> Result<u128, GuestMemoryError> {
        super::memory_api::validate_atomic_access(address, bytes)?;
        self.tracker
            .signal_memory_tracking(address, bytes.into(), false)?;
        // SAFETY: the fixture owns the admitted writable mirror and backing.
        unsafe {
            self.tracker
                .atomic_read_mirror(self.mirror as *mut u8, address, bytes)
        }
    }
    fn compare_exchange(
        &self,
        address: u64,
        bytes: u8,
        expected: u128,
        value: u128,
    ) -> Result<u128, GuestMemoryError> {
        super::memory_api::validate_atomic_access(address, bytes)?;
        self.tracker
            .signal_memory_tracking(address, bytes.into(), true)?;
        // SAFETY: the fixture owns the admitted writable mirror and backing.
        unsafe {
            self.tracker.compare_exchange_mirror(
                self.mirror as *mut u8,
                address,
                bytes,
                expected,
                value,
            )
        }
    }
}
