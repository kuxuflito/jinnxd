use jinnxd_memory::{GuestAddressSpace, GuestMemoryError};

/// Borrowed, mapped and untracked audio access. CPU permissions do not apply.
/// The caller retains the process and protects its mappings during a quantum.
/// Admission checks the full declaration without copying its bytes; reads copy
/// only the consumed window and expose no guest pointer or retained span.
/// Writes are sink output and notify memory tracking as device writes.
pub trait AudioMemory {
    fn admit_range(&self, address: u64, size: u64) -> Result<(), GuestMemoryError>;
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError>;
    fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError>;
}

impl AudioMemory for GuestAddressSpace {
    fn admit_range(&self, address: u64, size: u64) -> Result<(), GuestMemoryError> {
        self.validate_mapped_range(address, size)
    }
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        GuestAddressSpace::read(self, address, output)
    }
    fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        GuestAddressSpace::write(self, address, input)
    }
}
