use crate::permissions::attribute;
use crate::{
    AddressSpaceLayout, KernelError, MemoryPages, PageInfo, PageState, Permission,
    PreparationError, PreparedProcessMemory, RetainedProcessMemory,
};
use jinnxd_memory::{AccessKind, PAGE_MASK};
use std::ops::Range;

pub(crate) fn checked_range(
    address: u64,
    size: u64,
    space_size: u64,
) -> Result<Range<u64>, KernelError> {
    if address & PAGE_MASK != 0 {
        return Err(KernelError::InvalidAddress);
    }
    if size == 0 || size & PAGE_MASK != 0 {
        return Err(KernelError::InvalidSize);
    }
    let end = address
        .checked_add(size)
        .filter(|end| *end <= space_size)
        .ok_or(KernelError::InvalidMemoryState)?;
    Ok(address..end)
}

impl AddressSpaceLayout {
    pub fn can_contain(&self, range: Range<u64>, state: PageState) -> bool {
        let floor = self.mode.aslr_start();
        let region = match state {
            PageState::Io | PageState::Normal | PageState::ThreadLocal => self.tls_io.clone(),
            PageState::Stack => self.stack.clone(),
            PageState::Heap => self.heap.clone(),
            PageState::IpcBuffer0 | PageState::IpcBuffer1 | PageState::IpcBuffer3 => {
                self.alias.clone()
            }
            PageState::KernelStack => self.address_space.clone(),
            PageState::Unmapped | PageState::Reserved => return false,
            _ => floor..self.address_space.end,
        };
        let overlaps = |other: &Range<u64>| range.start < other.end && other.start < range.end;
        range.start >= region.start
            && range.end > range.start
            && range.end <= region.end
            && (state == PageState::KernelStack
                || !overlaps(&self.alias)
                || matches!(
                    state,
                    PageState::IpcBuffer0 | PageState::IpcBuffer1 | PageState::IpcBuffer3
                ))
            && (matches!(state, PageState::Heap | PageState::KernelStack) || !overlaps(&self.heap))
            && !overlaps(&self.remote)
    }
}

impl RetainedProcessMemory {
    pub fn query_memory(&self, address: u64) -> Result<PageInfo, PreparationError> {
        let owner = self.lock();
        owner.permissions.query(address, owner.memory.size())
    }
    pub fn resolve_pages(&self, address: u64, size: u64) -> Result<MemoryPages, PreparationError> {
        let owner = self.lock();
        checked_range(address, size, owner.memory.size())?;
        owner.resolve_pages_storage(address, size)
    }
    pub fn unmap_pages(
        &self,
        address: u64,
        pages: &MemoryPages,
        state: PageState,
    ) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        let range = checked_range(address, pages.size(), owner.memory.size())?;
        let actual = owner
            .resolve_pages_storage(address, pages.size())
            .map_err(|error| {
                if matches!(
                    error,
                    PreparationError::Memory(
                        jinnxd_memory::GuestMemoryError::Unmapped { .. }
                            | jinnxd_memory::GuestMemoryError::OutOfRange
                    )
                ) {
                    PreparationError::Kernel(KernelError::InvalidMemoryRange)
                } else {
                    error
                }
            })?;
        if !pages.same_pages(&actual) {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        owner.permissions.check_range(
            range.clone(),
            owner.memory.size(),
            u32::MAX,
            state.flags(),
            0,
            0,
            255,
            0,
            6,
        )?;
        owner.check_block_capacity(2)?;
        owner.permissions.reserve(1)?;
        owner.unmap_storage(address, pages.size())?;
        owner.edit_permissions(|permissions| {
            permissions.replace(
                range.clone(),
                PageInfo::new(range, PageState::Unmapped, Permission::None),
            )
        });
        Ok(())
    }
}

impl RetainedProcessMemory {
    pub(crate) fn map_pages_raw(
        &self,
        address: u64,
        pages: &MemoryPages,
        state: PageState,
        permission: Permission,
    ) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        let end = address
            .checked_add(pages.size())
            .ok_or(KernelError::InvalidMemoryState)?;
        let range = address..end;
        if !self.layout().can_contain(range.clone(), state) {
            return Err(KernelError::InvalidMemoryState.into());
        }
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
        owner.check_block_capacity(2)?;
        owner.permissions.reserve(1)?;
        owner.map_pages_storage(address & !PAGE_MASK, pages)?;
        owner.edit_permissions(|permissions| {
            permissions.replace(range.clone(), PageInfo::new(range, state, permission))
        });
        Ok(())
    }
    pub(crate) fn unmap_pages_raw(
        &self,
        address: u64,
        pages: &MemoryPages,
        state: PageState,
    ) -> Result<(), PreparationError> {
        if address & PAGE_MASK == 0 {
            return self.unmap_pages(address, pages, state);
        }
        let owner = self.lock();
        address
            .checked_add(pages.size())
            .filter(|end| *end <= owner.memory.size())
            .ok_or(KernelError::InvalidMemoryState)?;
        // Physical-region lookup rounds both ends and includes one extra page.
        // Its page list therefore cannot equal this full-page object list.
        Err(KernelError::InvalidMemoryRange.into())
    }
    pub fn map_pages(
        &self,
        address: u64,
        pages: &MemoryPages,
        state: PageState,
        permission: Permission,
    ) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        let range = checked_range(address, pages.size(), owner.memory.size())?;
        if !self.layout().can_contain(range.clone(), state) {
            return Err(KernelError::InvalidMemoryState.into());
        }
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
        owner.check_block_capacity(2)?;
        owner.permissions.reserve(1)?;
        owner.map_pages_storage(address, pages)?;
        owner.edit_permissions(|permissions| {
            permissions.replace(range.clone(), PageInfo::new(range, state, permission))
        });
        Ok(())
    }
    pub fn allocate_pages(
        &self,
        region: Range<u64>,
        size: u64,
        state: PageState,
        permission: Permission,
    ) -> Result<u64, PreparationError> {
        if size == 0 || size & PAGE_MASK != 0 {
            return Err(KernelError::InvalidSize.into());
        }
        if !self.layout().can_contain(region.clone(), state) {
            return Err(KernelError::InvalidMemoryState.into());
        }
        let mut owner = self.lock_mut();
        let tls_pages = if state == PageState::ThreadLocal {
            Some(owner.allocate_storage(size, state)?)
        } else {
            None
        };
        let range = owner
            .allocate_va(region, size, 0x1000)?
            .ok_or(KernelError::OutOfMemory)?;
        if !self.layout().can_contain(range.clone(), state) {
            return Err(KernelError::InvalidMemoryState.into());
        }
        owner.check_block_capacity(2)?;
        let pages = match tls_pages {
            Some(pages) => pages,
            None => owner.allocate_storage(size, state)?,
        };
        owner.permissions.reserve(1)?;
        if state == PageState::ThreadLocal {
            owner.map_tls_storage(range.start, &pages)?;
            pages.fill(0)?;
        } else {
            owner.map_pages_storage(range.start, &pages)?;
        }
        let address = range.start;
        owner.edit_permissions(|permissions| {
            permissions.replace(range.clone(), PageInfo::new(range, state, permission))
        });
        Ok(address)
    }
    pub fn free_pages(
        &self,
        address: u64,
        size: u64,
        state: PageState,
    ) -> Result<(), PreparationError> {
        let pages = self.resolve_pages(address, size)?;
        self.unmap_pages(address, &pages, state)
    }
    pub fn release_startup(
        &self,
        range: Range<u64>,
        state: PageState,
    ) -> Result<(), PreparationError> {
        self.free_pages(range.start, range.end - range.start, state)
    }
    pub fn set_memory_permission(
        &self,
        address: u64,
        size: u64,
        permission: Permission,
    ) -> Result<(), PreparationError> {
        self.change_permission(address, size, permission, false, false)
    }
    pub fn set_process_memory_permission(
        &self,
        address: u64,
        size: u64,
        permission: Permission,
    ) -> Result<(), PreparationError> {
        self.change_permission(address, size, permission, true, false)
    }
    /// Direct page-table call for loaders; SVC callers must validate ranges first.
    pub fn set_process_memory_permission_raw(
        &self,
        address: u64,
        size: u64,
        permission: Permission,
    ) -> Result<(), PreparationError> {
        self.change_permission(address, size, permission, true, true)
    }
    fn change_permission(
        &self,
        address: u64,
        size: u64,
        permission: Permission,
        process: bool,
        raw: bool,
    ) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        let range = if raw {
            // The SVC rejects an empty range before checking any block.
            if size == 0 {
                return Err(KernelError::InvalidSize.into());
            }
            address..address.wrapping_add(size)
        } else {
            checked_range(address, size, owner.memory.size())?
        };
        let mask = if process { 1 << 14 } else { 1 << 8 };
        let mut info = owner.permissions.check_range(
            range.clone(),
            owner.memory.size(),
            mask,
            mask,
            0,
            0,
            255,
            0,
            6,
        )?;
        let old_state = info.state;
        let old_permission = info.permission;
        if process && permission == Permission::ReadWrite {
            info.state = match info.state {
                PageState::CodeStatic => PageState::CodeMutable,
                PageState::ModCodeStatic => PageState::ModCodeMutable,
                _ => return Err(PreparationError::PermissionTransitionFault),
            };
        }
        if info.state == old_state && permission == old_permission {
            return Ok(());
        }
        owner.check_block_capacity(2)?;
        info.permission = permission;
        owner.replace_permissions(range, info)?;
        // A change away from an executable permission drops the range's
        // translations, so code translated from it does not run again.
        if old_permission.allows(AccessKind::Execute) {
            owner.invalidate_translations(address, size);
        }
        Ok(())
    }
    pub fn set_memory_attribute(
        &self,
        address: u64,
        size: u64,
        mask: u8,
        value: u8,
    ) -> Result<(), PreparationError> {
        if mask & !(attribute::UNCACHED | attribute::PERMISSION_LOCKED) != 0 || value & !mask != 0 {
            return Err(KernelError::InvalidCombination.into());
        }
        let state_mask = (if mask & attribute::UNCACHED != 0 {
            1 << 24
        } else {
            0
        }) | (if mask & attribute::PERMISSION_LOCKED != 0 {
            1 << 27
        } else {
            0
        });
        self.change_attribute(address, size, mask, value, state_mask)
    }
    /// Whether every page of the range carries GpuSharable, which
    /// SetGpuMemoryAttribute sets.
    pub fn is_gpu_sharable(&self, address: u64, size: u64) -> Result<bool, PreparationError> {
        let owner = self.lock();
        let range = checked_range(address, size, owner.memory.size())?;
        let mut page = range.start;
        while page < range.end {
            let info = owner.permissions.query(page, owner.memory.size())?;
            if info.attribute & attribute::GPU_SHARABLE == 0 {
                return Ok(false);
            }
            page = info.range.end;
        }
        Ok(true)
    }
    /// Sets or clears GpuSharable on a range whose state allows attribute
    /// changes, the condition SetMemoryAttribute's Uncached has.
    pub(crate) fn set_gpu_memory_attribute(
        &self,
        address: u64,
        size: u64,
        sharable: bool,
    ) -> Result<(), PreparationError> {
        let value = if sharable { attribute::GPU_SHARABLE } else { 0 };
        self.change_attribute(address, size, attribute::GPU_SHARABLE, value, 1 << 24)
    }
    /// Replaces the `mask` attributes of a range whose blocks all have every
    /// `state_mask` flag and no attribute but the ones these calls set and
    /// device mapping.
    fn change_attribute(
        &self,
        address: u64,
        size: u64,
        mask: u8,
        value: u8,
        state_mask: u32,
    ) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        let range = checked_range(address, size, owner.memory.size())?;
        let ignored = attribute::DEVICE_MAPPED
            | attribute::UNCACHED
            | attribute::PERMISSION_LOCKED
            | attribute::GPU_SHARABLE;
        owner.permissions.check_range(
            range.clone(),
            owner.memory.size(),
            state_mask,
            state_mask,
            0,
            0,
            !ignored,
            0,
            ignored,
        )?;
        owner.check_block_capacity(2)?;
        owner.permissions.reserve(1)?;
        owner.edit_permissions(|permissions| permissions.set_attribute(range, mask, value));
        Ok(())
    }
    pub fn map_memory(&self, dst: u64, src: u64, size: u64) -> Result<(), PreparationError> {
        self.map_alias(dst, src, size, false)
    }
    pub fn map_process_code_memory(
        &self,
        dst: u64,
        src: u64,
        size: u64,
    ) -> Result<(), PreparationError> {
        self.map_alias(dst, src, size, true)
    }
    fn map_alias(&self, dst: u64, src: u64, size: u64, code: bool) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        let source = checked_range(src, size, owner.memory.size())?;
        let destination = checked_range(dst, size, owner.memory.size())?;
        let destination_state = if code {
            PageState::ModCodeStatic
        } else {
            PageState::Stack
        };
        if !self
            .layout()
            .can_contain(destination.clone(), destination_state)
        {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        let (mask, expected) = if code {
            (u32::MAX, PageState::Heap.flags())
        } else {
            (1 << 15, 1 << 15)
        };
        let mut info = owner.permissions.check_range(
            source.clone(),
            owner.memory.size(),
            mask,
            expected,
            255,
            3,
            255,
            0,
            6,
        )?;
        owner.permissions.check_range(
            destination.clone(),
            owner.memory.size(),
            u32::MAX,
            0,
            255,
            0,
            255,
            0,
            6,
        )?;
        owner.check_block_capacity(4)?;
        let pages = owner.resolve_pages_storage(src, size)?;
        info.permission = Permission::None;
        info.attribute = attribute::BORROWED;
        owner.permissions.reserve(2)?;
        owner.map_pages_storage(dst, &pages)?;
        owner.edit_permissions(|permissions| {
            permissions.replace(source, info);
            permissions.replace(
                destination.clone(),
                PageInfo::new(
                    destination,
                    destination_state,
                    if code {
                        Permission::None
                    } else {
                        Permission::ReadWrite
                    },
                ),
            );
        });
        Ok(())
    }
    pub fn unmap_memory(&self, dst: u64, src: u64, size: u64) -> Result<(), PreparationError> {
        self.unmap_alias(dst, src, size)
    }
    pub fn unmap_process_code_memory(
        &self,
        dst: u64,
        src: u64,
        size: u64,
    ) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        let source = checked_range(src, size, owner.memory.size())?;
        let destination = checked_range(dst, size, owner.memory.size())?;
        owner.permissions.check_range(
            source.clone(),
            owner.memory.size(),
            u32::MAX,
            PageState::Heap.flags(),
            0,
            0,
            255,
            1,
            6,
        )?;
        // The module's static and mutable code blocks differ in state, and
        // each only needs to allow code aliasing.
        owner.permissions.check_each(
            destination.clone(),
            owner.memory.size(),
            1 << 16,
            1 << 16,
            0,
            0,
            !attribute::PERMISSION_LOCKED,
            0,
        )?;
        let src_pages = owner.resolve_pages_storage(src, size)?;
        let dst_pages = owner.resolve_pages_storage(dst, size)?;
        if !src_pages.same_pages(&dst_pages) {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        owner.permissions.reserve(2)?;
        owner.unmap_storage(dst, size)?;
        owner.check_block_capacity(4)?;
        owner.edit_permissions(|permissions| {
            permissions.replace(
                destination.clone(),
                PageInfo::new(destination, PageState::Unmapped, Permission::None),
            );
            permissions.replace(
                source.clone(),
                PageInfo::new(source, PageState::Heap, Permission::ReadWrite),
            );
        });
        Ok(())
    }
    fn unmap_alias(&self, dst: u64, src: u64, size: u64) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        let source = checked_range(src, size, owner.memory.size())?;
        let destination = checked_range(dst, size, owner.memory.size())?;
        let (mask, expected) = (1 << 15, 1 << 15);
        let mut info = owner.permissions.check_range(
            source.clone(),
            owner.memory.size(),
            mask,
            expected,
            255,
            0,
            255,
            1,
            6,
        )?;
        owner.permissions.check_range(
            destination.clone(),
            owner.memory.size(),
            u32::MAX,
            PageState::Stack.flags(),
            0,
            0,
            255,
            0,
            6,
        )?;
        owner.check_block_capacity(4)?;
        let src_pages = owner.resolve_pages_storage(src, size)?;
        let dst_pages = owner.resolve_pages_storage(dst, size)?;
        if !src_pages.same_pages(&dst_pages) {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        info.permission = Permission::ReadWrite;
        info.attribute = 0;
        owner.permissions.reserve(2)?;
        owner.unmap_storage(dst, size)?;
        owner.edit_permissions(|permissions| {
            permissions.replace(source, info);
            permissions.replace(
                destination.clone(),
                PageInfo::new(destination, PageState::Unmapped, Permission::None),
            );
        });
        Ok(())
    }
}

impl RetainedProcessMemory {
    pub fn map_process_memory(
        &self,
        dst: u64,
        source: &RetainedProcessMemory,
        src: u64,
        size: u64,
    ) -> Result<(), PreparationError> {
        let pages = {
            let owner = source.lock();
            let range = checked_range(src, size, owner.memory.size())?;
            owner.permissions.check_range(
                range,
                owner.memory.size(),
                1 << 23,
                1 << 23,
                0,
                0,
                255,
                0,
                6,
            )?;
            owner.resolve_pages_storage(src, size)?
        };
        self.map_pages(dst, &pages, PageState::ProcessMemory, Permission::ReadWrite)
    }
    pub fn unmap_process_memory(
        &self,
        dst: u64,
        source: &RetainedProcessMemory,
        src: u64,
        size: u64,
    ) -> Result<(), PreparationError> {
        let same = std::sync::Arc::ptr_eq(&self.0, &source.0);
        let target_first = std::sync::Arc::as_ptr(&self.0) < std::sync::Arc::as_ptr(&source.0);
        if same {
            let mut owner = self.lock_mut();
            validate_process_unmap(&owner, dst, &owner, src, size)?;
            finish_process_unmap(&mut owner, dst, size)
        } else if target_first {
            let mut target = self.lock_mut();
            let source = source.lock();
            validate_process_unmap(&target, dst, &source, src, size)?;
            finish_process_unmap(&mut target, dst, size)
        } else {
            let source = source.lock();
            let mut target = self.lock_mut();
            validate_process_unmap(&target, dst, &source, src, size)?;
            finish_process_unmap(&mut target, dst, size)
        }
    }
}

fn validate_process_unmap(
    target: &crate::process::MemoryInner,
    dst: u64,
    source: &crate::process::MemoryInner,
    src: u64,
    size: u64,
) -> Result<(), PreparationError> {
    let destination = checked_range(dst, size, target.memory.size())?;
    let source_range = checked_range(src, size, source.memory.size())?;
    target.permissions.check_range(
        destination,
        target.memory.size(),
        u32::MAX,
        PageState::ProcessMemory.flags(),
        3,
        3,
        255,
        0,
        6,
    )?;
    source.permissions.check_range(
        source_range,
        source.memory.size(),
        1 << 23,
        1 << 23,
        0,
        0,
        255,
        0,
        6,
    )?;
    let a = target.resolve_pages_storage(dst, size)?;
    let b = source.resolve_pages_storage(src, size)?;
    if !a.same_pages(&b) {
        return Err(KernelError::InvalidMemoryRange.into());
    }
    Ok(())
}
fn finish_process_unmap(
    target: &mut crate::process::MemoryInner,
    dst: u64,
    size: u64,
) -> Result<(), PreparationError> {
    let range = dst..dst + size;
    target.check_block_capacity(2)?;
    target.permissions.reserve(1)?;
    target.unmap_storage(dst, size)?;
    target.edit_permissions(|permissions| {
        permissions.replace(
            range.clone(),
            PageInfo::new(range, PageState::Unmapped, Permission::None),
        )
    });
    Ok(())
}

impl std::ops::Deref for PreparedProcessMemory {
    type Target = RetainedProcessMemory;
    fn deref(&self) -> &Self::Target {
        &self.owner
    }
}
