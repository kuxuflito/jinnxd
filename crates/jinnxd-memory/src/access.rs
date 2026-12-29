use crate::{GuestAddressSpace, GuestMemoryError};

/// Logs a guest access to an unmapped address and flushes the log, so the
/// line is written before the halt or crash that follows.
pub fn log_invalid_access(address: u64) {
    log::error!(target: "Cpu", "Invalid memory access at virtual address 0x{address:016X}.");
    log::logger().flush();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessKind {
    Read,
    Write,
    Execute,
}

/// Synchronous guest byte access with policy owned by the memory implementation.
///
/// Copies validate their full range before changing output or storage. Fetch is
/// separate from data reads so an owner can enforce execute permission. These are
/// host access results, not delivered architectural exceptions. These checked
/// copy/fetch methods expose no guest pointer or borrowed storage. The optional
/// native capability below separately retains the generated-access reservation.
/// Instruction alignment and partial multi-transfer effects belong to the CPU.
pub trait GuestMemory {
    /// Stable guarded base view for generated accesses. The capability retains its
    /// reservation and fault policy; host callers still use checked methods.
    fn native_view(&self) -> Option<crate::NativeMemoryView> {
        None
    }
    /// Runs the owner's diagnostics for a failed CPU data access. The CPU then
    /// ends the invocation with a typed fault; host copies and instruction
    /// fetch return their checked errors without these diagnostics.
    fn report_invalid_access(&self, address: u64) {
        match self.native_view() {
            Some(view) => view.report_invalid_access(address),
            None => log_invalid_access(address),
        }
    }
    /// Mapping-only contiguous prefix. None means this facade does not expose
    /// mapping queries; zero means its actual mapping has no byte at address.
    /// This query neither reads guest bytes nor checks R/W/X permissions.
    fn mapped_size(&self, _address: u64, _maximum: u64) -> Option<u64> {
        None
    }
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError>;
    fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError>;
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError>;
    fn fetch_halfword(&self, _address: u64) -> Result<u16, GuestMemoryError> {
        Err(GuestMemoryError::UnsupportedAccess)
    }
    /// Little-endian atomic load of 1, 2, 4, 8 or 16 bytes.
    /// Implementations must serialize against copies and native access aliases.
    fn atomic_read(&self, _address: u64, _bytes: u8) -> Result<u128, GuestMemoryError> {
        Err(GuestMemoryError::UnsupportedAccess)
    }
    /// Returns the observed prior value, writing only when it equals expected.
    /// Successful and failed comparisons provide acquire and release ordering.
    /// Checks write permission and tracking, as an exclusive store does.
    /// There is no default read/write emulation of this operation.
    fn compare_exchange(
        &self,
        _address: u64,
        _bytes: u8,
        _expected: u128,
        _value: u128,
    ) -> Result<u128, GuestMemoryError> {
        Err(GuestMemoryError::UnsupportedAccess)
    }
}

impl GuestMemory for GuestAddressSpace {
    fn mapped_size(&self, address: u64, maximum: u64) -> Option<u64> {
        Some(GuestAddressSpace::mapped_size(self, address, maximum))
    }

    fn fetch_halfword(&self, address: u64) -> Result<u16, GuestMemoryError> {
        let mut bytes = [0; 2];
        self.read(address, &mut bytes)?;
        Ok(u16::from_le_bytes(bytes))
    }
    fn atomic_read(&self, address: u64, bytes: u8) -> Result<u128, GuestMemoryError> {
        GuestAddressSpace::atomic_read(self, address, bytes)
    }
    fn compare_exchange(
        &self,
        address: u64,
        bytes: u8,
        expected: u128,
        value: u128,
    ) -> Result<u128, GuestMemoryError> {
        GuestAddressSpace::compare_exchange(self, address, bytes, expected, value)
    }
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        GuestAddressSpace::read(self, address, output)
    }
    fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        GuestAddressSpace::write(self, address, input)
    }
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
        // This software address space has mappings but no permission metadata.
        let mut bytes = [0; 4];
        self.read(address, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }
}

/// Validates the supported host atomic width and alignment before access policy runs.
pub fn validate_atomic_access(address: u64, bytes: u8) -> Result<(), GuestMemoryError> {
    if !matches!(bytes, 1 | 2 | 4 | 8 | 16) {
        return Err(GuestMemoryError::InvalidAtomicWidth(bytes));
    }
    // CMPXCHG16B faults on the host for an address that is not 16-byte
    // aligned.
    // This is a host contract error, not an emulated guest alignment exception.
    if bytes == 16 && address & 15 != 0 {
        return Err(GuestMemoryError::UnsupportedAccess);
    }
    Ok(())
}
