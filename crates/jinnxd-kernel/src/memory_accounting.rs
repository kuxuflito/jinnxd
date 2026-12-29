use crate::memory::checked_range;
use crate::{
    KernelError, PageInfo, PageState, Permission, PreparationError, RetainedProcessMemory,
};
use jinnxd_memory::PAGE_MASK;
impl RetainedProcessMemory {
    pub fn heap_size(&self) -> u64 {
        self.lock().heap_size
    }
    pub fn physical_memory_usage(&self) -> u64 {
        self.lock().physical_usage
    }
    pub fn total_heap_size(&self) -> u64 {
        let owner = self.lock();
        owner.heap_size + owner.physical_usage
    }
}
impl RetainedProcessMemory {
    pub fn bind_resource_limit(
        &self,
        limit: std::sync::Arc<crate::ResourceLimit>,
    ) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        if owner.resource_limit.is_some() || owner.heap_size != 0 || owner.physical_usage != 0 {
            return Err(KernelError::InvalidState.into());
        }
        owner.resource_limit = Some(limit);
        Ok(())
    }
    pub fn set_heap_capacity(&self, capacity: u64) {
        self.lock_mut().heap_capacity = capacity;
    }
    pub fn set_heap_size(&self, size: u64) -> Result<u64, PreparationError> {
        if size & PAGE_MASK != 0 {
            return Err(KernelError::InvalidSize.into());
        }
        let mut owner = self.lock_mut();
        if size > self.layout().heap.end - self.layout().heap.start || size > owner.heap_capacity {
            return Err(KernelError::OutOfMemory.into());
        }
        let base = self.layout().heap.start;
        if size == owner.heap_size {
            // An empty heap change allocates and maps nothing, but block admission is
            // checked pessimistically before the zero-page insert.
            owner.check_block_capacity(2)?;
            return Ok(base);
        }
        if size > owner.heap_size {
            let delta = size - owner.heap_size;
            let charge = owner
                .resource_limit
                .as_ref()
                .map(|limit| limit.reserve(crate::Resource::Memory, delta as i64))
                .transpose()?;
            owner.heap_charges.try_reserve(1)?;
            let range = base + owner.heap_size..base + size;
            let pages = owner.allocate_storage(delta, PageState::Heap)?;
            owner.check_block_capacity(2)?;
            owner.permissions.check_range(
                range.clone(),
                owner.memory.size(),
                u32::MAX,
                0,
                255,
                0,
                255,
                0,
                6,
            )?;
            owner.permissions.reserve(1)?;
            pages.zero()?;
            owner.map_pages_storage(range.start, &pages)?;
            owner.edit_permissions(|permissions| {
                permissions.replace(
                    range.clone(),
                    PageInfo::new(range, PageState::Heap, Permission::ReadWrite),
                )
            });
            if let Some(charge) = charge {
                owner.heap_charges.push(charge);
            }
        } else {
            let range = base + size..base + owner.heap_size;
            owner.check_block_capacity(2)?;
            owner.permissions.check_range(
                range.clone(),
                owner.memory.size(),
                u32::MAX,
                PageState::Heap.flags(),
                255,
                3,
                255,
                0,
                6,
            )?;
            owner.permissions.reserve(1)?;
            owner.unmap_storage(range.start, range.end - range.start)?;
            owner.edit_permissions(|permissions| {
                permissions.replace(
                    range.clone(),
                    PageInfo::new(range, PageState::Unmapped, Permission::None),
                )
            });
            let mut released = owner.heap_size - size;
            while released != 0 && !owner.heap_charges.is_empty() {
                let charge = owner.heap_charges.last().unwrap();
                let amount = released.min(charge.amount() as u64);
                charge.release_amount(amount as i64)?;
                released -= amount;
                if charge.amount() == 0 {
                    owner.heap_charges.pop();
                }
            }
        }
        owner.heap_size = size;
        Ok(base)
    }
    pub fn map_physical_memory(&self, address: u64, size: u64) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        let range = checked_range(address, size, owner.memory.size())?;
        if range.start < self.layout().alias.start || range.end > self.layout().alias.end {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        let regions = owner.permissions.regions(range, owner.memory.size())?;
        let missing = regions
            .iter()
            .filter(|info| info.state == PageState::Unmapped)
            .map(|info| info.range.end - info.range.start)
            .sum::<u64>();
        if missing == 0 {
            return Ok(());
        }
        let charge = owner
            .resource_limit
            .as_ref()
            .map(|limit| {
                limit
                    .reserve(crate::Resource::Memory, missing as i64)
                    .map(std::sync::Arc::new)
            })
            .transpose()?;
        let allocated = owner.allocate_storage(missing, PageState::Heap)?;
        owner.check_block_capacity(2)?;
        let mut allocation_offset = 0;
        let mut charges = Vec::new();
        charges.try_reserve(regions.len())?;
        let mut pieces = Vec::new();
        pieces.try_reserve(regions.len())?;
        let holes = || {
            regions
                .iter()
                .filter(|info| info.state == PageState::Unmapped)
        };
        owner.permissions.reserve(holes().count())?;
        for info in holes() {
            let size = info.range.end - info.range.start;
            let pages = allocated.slice(allocation_offset, size)?;
            allocation_offset += size;
            pieces.push((info.range.start - address, pages));
            if let Some(charge) = &charge {
                charges.push((info.range.start, (info.range.end, charge.clone())));
            }
        }
        owner.map_pieces_storage(address, size, &pieces)?;
        owner.edit_permissions(|permissions| {
            for info in holes() {
                permissions.replace(
                    info.range.clone(),
                    PageInfo::new(info.range.clone(), PageState::Heap, Permission::ReadWrite),
                );
            }
        });
        owner.physical_usage += missing;
        owner.physical_charges.extend(charges);
        Ok(())
    }
    pub fn unmap_physical_memory(&self, address: u64, size: u64) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        let range = checked_range(address, size, owner.memory.size())?;
        if range.start < self.layout().alias.start || range.end > self.layout().alias.end {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        let regions = owner
            .permissions
            .regions(range.clone(), owner.memory.size())?;
        if regions.iter().any(|info| {
            !matches!(info.state, PageState::Heap | PageState::Unmapped)
                || info.state == PageState::Heap && info.attribute != 0
        }) {
            return Err(KernelError::InvalidMemoryState.into());
        }
        let released = regions
            .iter()
            .filter(|info| info.state == PageState::Heap)
            .map(|info| info.range.end - info.range.start)
            .sum::<u64>();
        if released == 0 {
            return Ok(());
        }
        owner.check_block_capacity(2)?;
        owner.permissions.reserve(1)?;
        // Collect only the disjoint charges that overlap `range` (at most one predecessor before
        // `range.start`, plus entries starting within `range`).
        let mut touched = Vec::new();
        if let Some((&alloc_start, &(alloc_end, ref charge))) =
            owner.physical_charges.range(..range.start).next_back()
            && alloc_end > range.start
        {
            touched.try_reserve(1)?;
            touched.push((alloc_start, alloc_end, charge.clone()));
        }
        for (&alloc_start, &(alloc_end, ref charge)) in
            owner.physical_charges.range(range.start..range.end)
        {
            touched.try_reserve(1)?;
            touched.push((alloc_start, alloc_end, charge.clone()));
        }
        owner.unmap_storage(address, size)?;
        owner.edit_permissions(|permissions| {
            permissions.replace(
                range.clone(),
                PageInfo::new(range.clone(), PageState::Unmapped, Permission::None),
            )
        });
        owner.physical_usage -= released;
        for (alloc_start, alloc_end, charge) in touched {
            let overlap_start = range.start.max(alloc_start);
            let overlap_end = range.end.min(alloc_end);
            charge.release_amount((overlap_end - overlap_start) as i64)?;
            owner.physical_charges.remove(&alloc_start);
            if charge.amount() != 0 {
                if alloc_start < overlap_start {
                    owner
                        .physical_charges
                        .insert(alloc_start, (overlap_start, charge.clone()));
                }
                if overlap_end < alloc_end {
                    owner
                        .physical_charges
                        .insert(overlap_end, (alloc_end, charge));
                }
            }
        }
        Ok(())
    }
}

impl RetainedProcessMemory {
    pub fn prepare_reservations(&self, additional: usize) -> Result<(), PreparationError> {
        self.lock_mut().process_charges.try_reserve(additional)?;
        Ok(())
    }
    pub fn retain_reservation(
        &self,
        reservation: crate::ResourceReservation,
    ) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        owner.process_charges.try_reserve(1)?;
        owner.process_charges.push(reservation);
        Ok(())
    }
    pub fn release_process_reservations(&self) {
        let owner = self.lock_mut();
        for charge in &owner.process_charges {
            charge.release();
        }
        for charge in &owner.heap_charges {
            charge.release();
        }
        for (_, charge) in owner.physical_charges.values() {
            charge.release();
        }
    }
    pub fn policy_block_count(&self) -> usize {
        let owner = self.lock();
        owner.permissions.block_count(owner.memory.size())
    }
    pub fn mm_used_pages(&self) -> u64 {
        (self.policy_block_count() as u64 * 0x40).div_ceil(0x1000)
    }
}
