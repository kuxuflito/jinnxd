//! Switch 2 remote memory: pages of the remote memory pool mapped into a
//! process's remote region, which the graphics server uses as GPU-only
//! memory. Nothing else maps into that region.
use crate::memory::checked_range;
use crate::{
    KernelError, PageInfo, PageState, Permission, PreparationError, RetainedProcessMemory,
};
use jinnxd_memory::{PAGE_MASK, PAGE_SIZE};

/// Remote mappings start at multiples of this, the alignment nn::os's remote
/// region manager allocates addresses of the region with.
const REMOTE_ALIGNMENT: u64 = 0x10000;

/// A process's remote memory in bytes, as GetInfo 31 and 32 report it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RemoteMemoryUsage {
    pub(crate) current: u64,
    pub(crate) peak: u64,
}

impl RetainedProcessMemory {
    /// Maps `size` bytes of zeroed remote memory, readable and writable, into
    /// the remote region and returns its address. The pages count against
    /// the remote memory pool, not the process's pool or resource limit.
    ///
    /// Fails with `InvalidState` without a remote region, `InvalidSize` for a
    /// size that is zero, not whole pages or larger than the region,
    /// `OutOfAddressSpace` when the region has no free range that large and
    /// `OutOfMemory` when the pool is short.
    pub fn allocate_remote(&self, size: u64) -> Result<u64, PreparationError> {
        let region = self.layout().remote.clone();
        if region.is_empty() {
            return Err(KernelError::InvalidState.into());
        }
        if size == 0 || size & PAGE_MASK != 0 || size > region.end - region.start {
            return Err(KernelError::InvalidSize.into());
        }
        let mut owner = self.lock_mut();
        let range = owner
            .allocate_va(region, size, REMOTE_ALIGNMENT)?
            .ok_or(KernelError::OutOfAddressSpace)?;
        owner.check_block_capacity(2)?;
        owner.permissions.reserve(1)?;
        let pools = owner
            .pools
            .as_ref()
            .ok_or(KernelError::InvalidState)?
            .0
            .clone();
        let pages = pools.allocate_remote(size / PAGE_SIZE)?;
        owner.map_pages_storage(range.start, &pages)?;
        owner.edit_permissions(|permissions| {
            permissions.replace(
                range.clone(),
                PageInfo::new(range.clone(), PageState::Io, Permission::ReadWrite),
            )
        });
        let usage = &mut owner.remote_usage;
        usage.current += size;
        usage.peak = usage.peak.max(usage.current);
        Ok(range.start)
    }

    /// Unmaps remote memory that [`allocate_remote`](Self::allocate_remote)
    /// mapped. Its pages return to the pool once work that retained them,
    /// such as resolved GPU ranges, releases them.
    pub fn free_remote(&self, address: u64, size: u64) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        let range = checked_range(address, size, owner.memory.size())?;
        let region = &self.layout().remote;
        if range.start < region.start || range.end > region.end {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        let blocks = owner
            .permissions
            .regions(range.clone(), owner.memory.size())?;
        if blocks.iter().any(|info| info.state != PageState::Io) {
            return Err(KernelError::InvalidMemoryState.into());
        }
        owner.check_block_capacity(2)?;
        owner.permissions.reserve(1)?;
        owner.unmap_storage(address, size)?;
        owner.edit_permissions(|permissions| {
            permissions.replace(
                range.clone(),
                PageInfo::new(range, PageState::Unmapped, Permission::None),
            )
        });
        owner.remote_usage.current -= size;
        Ok(())
    }

    /// The remote memory currently mapped and the most mapped at once.
    pub(crate) fn remote_usage(&self) -> RemoteMemoryUsage {
        self.lock().remote_usage
    }
}
