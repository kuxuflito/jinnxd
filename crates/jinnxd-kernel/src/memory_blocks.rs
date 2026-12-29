use crate::permissions::Permissions;
use crate::process::MemoryInner;
use crate::{KernelError, PageInfo, PreparationError, RetainedProcessMemory};
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// Shared admission and count for memory-policy blocks. The initial unmapped
/// block is checked but not charged.
pub struct MemoryBlockSlab {
    capacity_elements: u64,
    count: Mutex<i32>,
}
impl MemoryBlockSlab {
    pub fn new(capacity_elements: u64) -> Arc<Self> {
        Arc::new(Self {
            capacity_elements,
            count: Mutex::new(0),
        })
    }
    pub fn count(&self) -> i32 {
        *self
            .count
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
    pub fn can_allocate(&self, additional: i32) -> bool {
        (self.count().wrapping_add(additional) as i64 as u64) <= self.capacity_elements
    }
    fn add(&self, delta: i32) {
        let mut count = self
            .count
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        *count = count.wrapping_add(delta);
    }
    fn initialize(&self) -> Result<(), KernelError> {
        if !self.can_allocate(1) {
            return Err(KernelError::OutOfResource);
        }
        Ok(())
    }
}
impl MemoryInner {
    pub(crate) fn check_block_capacity(&self, additional: i32) -> Result<(), KernelError> {
        if self
            .block_slab
            .as_ref()
            .is_some_and(|slab| !slab.can_allocate(additional))
        {
            return Err(KernelError::OutOfResource);
        }
        Ok(())
    }
    /// Applies edits reserved with `Permissions::reserve` and charges the slab
    /// once for the blocks they add or remove.
    pub(crate) fn edit_permissions(&mut self, edit: impl FnOnce(&mut Permissions)) {
        let before = self.permissions.block_count(self.memory.size());
        edit(&mut self.permissions);
        self.charge_blocks(before);
    }
    /// A failed edit keeps the changes made before the failure and skips the slab update.
    pub(crate) fn try_edit_permissions(
        &mut self,
        edit: impl FnOnce(&mut Permissions) -> Result<(), PreparationError>,
    ) -> Result<(), PreparationError> {
        let before = self.permissions.block_count(self.memory.size());
        edit(&mut self.permissions)?;
        self.charge_blocks(before);
        Ok(())
    }
    /// Replaces one range when nothing that can fail follows the edit.
    pub(crate) fn replace_permissions(
        &mut self,
        range: Range<u64>,
        info: PageInfo,
    ) -> Result<(), PreparationError> {
        self.permissions.reserve(1)?;
        self.edit_permissions(|permissions| permissions.replace(range, info));
        Ok(())
    }
    fn charge_blocks(&self, before: usize) {
        if let Some(slab) = &self.block_slab {
            let after = self.permissions.block_count(self.memory.size()) as i32;
            slab.add(after.wrapping_sub(before as i32));
        }
    }
}
impl RetainedProcessMemory {
    /// Binds the block slab before the initial code mapping.
    pub fn bind_block_slab(&self, slab: Arc<MemoryBlockSlab>) -> Result<(), PreparationError> {
        let mut owner = self.lock_mut();
        if owner.block_slab.is_some() || owner.permissions.block_count(owner.memory.size()) != 1 {
            return Err(KernelError::InvalidState.into());
        }
        owner.block_slab = Some(slab.clone());
        slab.initialize()?;
        Ok(())
    }
}
