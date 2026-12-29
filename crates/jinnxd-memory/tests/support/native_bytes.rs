use super::{memory_api::GuestMemoryError, native_memory::NativeMemory};
#[path = "fault_access.rs"]
pub mod fault_access;

impl NativeMemory {
    /// # Safety
    /// Native access stays within this retained view; faults run only in an
    /// isolated child or with a handler that resolves them without unwinding.
    pub unsafe fn read_native_byte(&self, address: u64) -> Result<u8, GuestMemoryError> {
        if address >= self.tracker.size() {
            return Err(GuestMemoryError::OutOfRange);
        }
        let base = self.native_view().unwrap().base();
        // SAFETY: the caller retains the registered view and its fault policy.
        Ok(unsafe { fault_access::read_byte(base + address as usize) })
    }
    /// # Safety
    /// The retained byte is writable or its synchronous handler resolves it;
    /// no Rust guest-byte reference spans the native store.
    pub unsafe fn write_native_byte(
        &self,
        address: u64,
        value: u8,
    ) -> Result<(), GuestMemoryError> {
        if address >= self.tracker.size() {
            return Err(GuestMemoryError::OutOfRange);
        }
        let base = self.native_view().unwrap().base();
        // SAFETY: the caller retains the registered view and its fault policy.
        unsafe { fault_access::write_byte(base + address as usize, value) };
        Ok(())
    }
}
