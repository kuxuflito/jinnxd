use jinnxd_memory::{GuestMemoryError, MemoryRange, MultiRegionHandle, RegionHandle};

/// Collect public tracking observations for byte/range assertions. Single-region
/// owners consume their own real range; granular owners stream their real query.
pub trait RegionQueries {
    fn modified_ranges(&self) -> Result<Vec<MemoryRange>, GuestMemoryError>;
}
impl RegionQueries for RegionHandle {
    fn modified_ranges(&self) -> Result<Vec<MemoryRange>, GuestMemoryError> {
        let dirty = self.dirty();
        self.reprotect(false)?;
        Ok(if dirty {
            vec![MemoryRange::new(self.real_address(), self.real_size())]
        } else {
            Vec::new()
        })
    }
}
impl RegionQueries for MultiRegionHandle {
    fn modified_ranges(&self) -> Result<Vec<MemoryRange>, GuestMemoryError> {
        let mut ranges = Vec::new();
        self.query_modified(|address, size| ranges.push(MemoryRange::new(address, size)))?;
        Ok(ranges)
    }
}
