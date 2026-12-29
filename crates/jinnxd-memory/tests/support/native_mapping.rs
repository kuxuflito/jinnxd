use super::{
    memory_api::{GuestAddressSpace, GuestMemoryError},
    native_memory::NativeMemory,
};

impl NativeMemory {
    pub fn change_mapping(
        &self,
        address: u64,
        size: u64,
        mapped: bool,
        change: impl FnOnce(&mut GuestAddressSpace) -> Result<(), GuestMemoryError>,
    ) -> Result<(), GuestMemoryError> {
        self.tracker.notify_unmap(address, size)?;
        let result = {
            let mut space = self._owner.lock().unwrap();
            change(&mut space)
        };
        if result.is_ok() && mapped {
            self.tracker.notify_map(address, size)?;
        }
        result
    }
}
