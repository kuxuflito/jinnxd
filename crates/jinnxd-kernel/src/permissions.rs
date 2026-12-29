use crate::policy_index::{NodeId, PolicyIndex};
use crate::{KernelError, PreparationError};
use jinnxd_memory::{AccessKind, PAGE_MASK, PAGE_SIZE};
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Permission {
    None = 0,
    Read = 1,
    Write = 2,
    ReadWrite = 3,
    Execute = 4,
    ReadExecute = 5,
    WriteExecute = 6,
    ReadWriteExecute = 7,
}
impl Permission {
    fn from_bits(value: u8) -> Result<Self, PreparationError> {
        Ok(match value {
            0 => Self::None,
            1 => Self::Read,
            2 => Self::Write,
            3 => Self::ReadWrite,
            4 => Self::Execute,
            5 => Self::ReadExecute,
            6 => Self::WriteExecute,
            7 => Self::ReadWriteExecute,
            _ => return Err(KernelError::InvalidPermission.into()),
        })
    }

    pub(crate) fn allows(self, access: AccessKind) -> bool {
        (self as u8)
            & match access {
                AccessKind::Read => 1,
                AccessKind::Write => 2,
                AccessKind::Execute => 4,
            }
            != 0
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PageState {
    Unmapped = 0,
    Io = 1,
    Normal = 2,
    CodeStatic = 3,
    CodeMutable = 4,
    Heap = 5,
    SharedMemory = 6,
    ModCodeStatic = 8,
    ModCodeMutable = 9,
    IpcBuffer0 = 10,
    Stack = 11,
    ThreadLocal = 12,
    TransferMemoryIsolated = 13,
    TransferMemory = 14,
    ProcessMemory = 15,
    Reserved = 16,
    IpcBuffer1 = 17,
    IpcBuffer3 = 18,
    KernelStack = 19,
    CodeReadOnly = 20,
    CodeWritable = 21,
}

impl PageState {
    pub fn flags(self) -> u32 {
        let flags = match self {
            Self::Unmapped | Self::Reserved => 0,
            Self::Io | Self::KernelStack => 1 << 13,
            Self::Normal => (1 << 13) | (1 << 18),
            Self::CodeStatic => 0x04dc7e00,
            Self::CodeMutable => 0x0ffebd00,
            Self::Heap => 0x077ebd00,
            Self::SharedMemory | Self::ThreadLocal | Self::CodeWritable => 0x04402000,
            Self::ModCodeStatic => 0x04dc7e00 | (1 << 16),
            Self::ModCodeMutable => 0x0ffebd00 | (1 << 16),
            Self::IpcBuffer0 | Self::Stack => 0x045c3c00,
            Self::TransferMemoryIsolated => 0x055c3c00,
            Self::TransferMemory | Self::IpcBuffer1 => 0x045c3800,
            Self::ProcessMemory => 0x04403800,
            Self::IpcBuffer3 => 0x044c2800,
            Self::CodeReadOnly => 0x04402200,
        };
        flags | self as u32
    }
}

pub mod attribute {
    pub const BORROWED: u8 = 1;
    pub const IPC_MAPPED: u8 = 2;
    pub const DEVICE_MAPPED: u8 = 4;
    pub const UNCACHED: u8 = 8;
    pub const PERMISSION_LOCKED: u8 = 16;
    /// Switch 2: the application lets the graphics server share the range
    /// with the GPU.
    pub(crate) const GPU_SHARABLE: u8 = 0x20;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageInfo {
    pub range: Range<u64>,
    pub state: PageState,
    pub permission: Permission,
    pub attribute: u8,
    pub source_permission: Permission,
    pub ipc_ref_count: u32,
    pub device_ref_count: u32,
}
impl PageInfo {
    pub fn size(&self) -> u64 {
        if self.state == PageState::Reserved {
            self.range.start.wrapping_neg()
        } else {
            self.range.end.wrapping_sub(self.range.start)
        }
    }
    pub(crate) fn new(range: Range<u64>, state: PageState, permission: Permission) -> Self {
        Self {
            range,
            state,
            permission,
            attribute: 0,
            source_permission: Permission::None,
            ipc_ref_count: 0,
            device_ref_count: 0,
        }
    }
}

pub(crate) struct Permissions {
    // Payload slots share the index allocator; removed slots are reused without
    // moving live blocks. Only index links define traversal order.
    pages: Vec<PageInfo>,
    index: PolicyIndex,
}
impl Permissions {
    pub(crate) fn block_count(&self, _space_size: u64) -> usize {
        self.index.len()
    }
    /// Reserves split slots before a fallible storage change, so the following
    /// edits allocate nothing. Failure leaves policy unchanged.
    pub(crate) fn reserve(&mut self, edits: usize) -> Result<(), PreparationError> {
        // An update splits at most its first and its last block.
        let blocks = edits.checked_mul(2).ok_or(PreparationError::SizeOverflow)?;
        let free = self.pages.len() - self.index.len();
        self.pages.try_reserve(blocks.saturating_sub(free))?;
        self.index.try_reserve(blocks)?;
        Ok(())
    }
    fn has_reserved_update(&self) -> bool {
        self.pages.capacity() - self.index.len() >= 2 && self.index.spare_nodes() >= 2
    }
    fn index_at(&self, address: u64) -> Option<NodeId> {
        self.index.find(address)
    }
    fn pages_from(&self, first: Option<NodeId>) -> impl Iterator<Item = &PageInfo> {
        std::iter::successors(first, |&id| self.index.successor(id))
            .map(|id| &self.pages[id.slot()])
    }
    #[cfg(test)]
    pub(crate) fn access_regions(&self, range: Range<u64>) -> impl Iterator<Item = &PageInfo> {
        self.pages_from(self.index.first_ending_after(range.start))
            .take_while(move |page| page.range.start < range.end)
    }
    pub(crate) fn query(
        &self,
        address: u64,
        space_size: u64,
    ) -> Result<PageInfo, PreparationError> {
        if address >= space_size {
            return Ok(PageInfo::new(
                space_size..u64::MAX,
                PageState::Reserved,
                Permission::None,
            ));
        }
        self.index_at(address)
            .map(|index| self.pages[index.slot()].clone())
            .ok_or(PreparationError::MissingMemoryBlock { address })
    }

    pub(crate) fn regions(
        &self,
        range: Range<u64>,
        _space_size: u64,
    ) -> Result<Vec<PageInfo>, PreparationError> {
        let mut result = Vec::new();
        if range.is_empty() {
            return Ok(result);
        }
        let index = self
            .index_at(range.start)
            .ok_or(PreparationError::MissingMemoryBlock {
                address: range.start,
            })?;
        for page in self.pages_from(Some(index)) {
            result.try_reserve(1)?;
            let mut info = page.clone();
            info.range = range.start.max(info.range.start)..info.range.end.min(range.end);
            result.push(info);
            if page.range.end.wrapping_sub(1) >= range.end.wrapping_sub(1) {
                break;
            }
        }
        Ok(result)
    }

    /// Applies `check` to each block from the one holding `range.start`
    /// through the one holding the range's last address, as the kernel's
    /// memory state checks do. A range that runs past the final block is
    /// invalid memory.
    fn check_blocks(
        &self,
        range: Range<u64>,
        mut check: impl FnMut(&PageInfo) -> bool,
    ) -> Result<(), PreparationError> {
        let first = self
            .index_at(range.start)
            .ok_or(PreparationError::MissingMemoryBlock {
                address: range.start,
            })?;
        let last_address = range.end.wrapping_sub(1);
        for page in self.pages_from(Some(first)) {
            if !check(page) {
                return Err(KernelError::InvalidMemoryState.into());
            }
            if page.range.end.wrapping_sub(1) >= last_address {
                return Ok(());
            }
        }
        Err(KernelError::InvalidMemoryState.into())
    }

    /// Checks that every block the range touches matches the masks and has
    /// the first block's state, permission and attribute, ignoring the
    /// `attribute_ignore` bits. Returns the first block without those bits.
    #[expect(
        clippy::too_many_arguments,
        reason = "range validation compares independent state, permission and attribute mask/value pairs"
    )]
    pub(crate) fn check_range(
        &self,
        range: Range<u64>,
        space_size: u64,
        state_mask: u32,
        state_expected: u32,
        permission_mask: u8,
        permission_expected: u8,
        attribute_mask: u8,
        attribute_expected: u8,
        attribute_ignore: u8,
    ) -> Result<PageInfo, PreparationError> {
        let first = self.query(range.start, space_size)?;
        self.check_blocks(range, |page| {
            first.state == page.state
                && first.permission == page.permission
                && first.attribute | attribute_ignore == page.attribute | attribute_ignore
                && page.state.flags() & state_mask == state_expected
                && page.permission as u8 & permission_mask == permission_expected
                && page.attribute & attribute_mask == attribute_expected
        })?;
        Ok(PageInfo {
            attribute: first.attribute & !attribute_ignore,
            ..first
        })
    }

    /// Checks that every block the range touches matches the masks. Unlike
    /// [`Self::check_range`], the blocks may differ from one another.
    #[expect(
        clippy::too_many_arguments,
        reason = "range validation compares independent state, permission and attribute mask/value pairs"
    )]
    pub(crate) fn check_each(
        &self,
        range: Range<u64>,
        _space_size: u64,
        state_mask: u32,
        state_expected: u32,
        permission_mask: u8,
        permission_expected: u8,
        attribute_mask: u8,
        attribute_expected: u8,
    ) -> Result<(), PreparationError> {
        self.check_blocks(range, |page| {
            page.state.flags() & state_mask == state_expected
                && page.permission as u8 & permission_mask == permission_expected
                && page.attribute & attribute_mask == attribute_expected
        })
    }

    pub(crate) fn first_fit_aligned(
        &self,
        region: Range<u64>,
        size: u64,
        alignment: u64,
        guard: u64,
        _space_size: u64,
    ) -> Result<Option<Range<u64>>, PreparationError> {
        if region.is_empty() {
            return Ok(None);
        }
        let index = self
            .index_at(region.start)
            .ok_or(PreparationError::MissingMemoryBlock {
                address: region.start,
            })?;
        for info in self.pages_from(Some(index)) {
            if info.state == PageState::Unmapped {
                let Some(start) = info
                    .range
                    .start
                    .max(region.start)
                    .checked_add(guard)
                    .and_then(|start| start.checked_add(alignment - 1))
                else {
                    return Ok(None);
                };
                let start = start & !(alignment - 1);
                let Some(end) = start.checked_add(size) else {
                    return Ok(None);
                };
                if end
                    .checked_add(guard)
                    .is_some_and(|guard_end| guard_end <= info.range.end.min(region.end))
                {
                    return Ok(Some(start..end));
                }
            }
            if info.range.end >= region.end {
                break;
            }
        }
        Ok(None)
    }
    /// Sets the state, permission and attribute of the blocks in `range`,
    /// keeping their IPC and device mapping flags. Call `reserve` first.
    pub(crate) fn replace(&mut self, range: Range<u64>, info: PageInfo) {
        let Ok(()) = self.update_blocks(range, |page| {
            page.state = info.state;
            page.permission = info.permission;
            page.attribute = (page.attribute & 6) | info.attribute;
            Ok::<(), std::convert::Infallible>(())
        });
    }
    /// Sets the `mask` bits of each block's attribute in `range` to `value`,
    /// keeping every other bit and field of each block.
    pub(crate) fn set_attribute(&mut self, range: Range<u64>, mask: u8, value: u8) {
        let Ok(()) = self.update_blocks(range, |page| {
            page.attribute = (page.attribute & !mask) | (value & mask);
            Ok::<(), std::convert::Infallible>(())
        });
    }
    /// Edits in place without allocating; `reserve` has made room for the
    /// splits. An `update` error stops the walk and keeps earlier changes.
    fn update_blocks<E>(
        &mut self,
        range: Range<u64>,
        mut update: impl FnMut(&mut PageInfo) -> Result<(), E>,
    ) -> Result<(), E> {
        debug_assert!(
            self.has_reserved_update(),
            "permission edit without reservation"
        );
        let Some(mut index) = self.index_at(range.start) else {
            return Ok(());
        };
        loop {
            let old_start = self.pages[index.slot()].range.start;
            let old_end = self.pages[index.slot()].range.end;
            if range.start < old_end && old_start < range.end {
                if range.start > old_start {
                    self.split(index, range.start);
                }
                if range.end < old_end {
                    index = self.split(index, range.end);
                }
                update(&mut self.pages[index.slot()])?;
                let previous = self.index.predecessor(index);
                let next = self.index.successor(index);
                if let Some(previous) = previous
                    && Self::same_state(&self.pages[previous.slot()], &self.pages[index.slot()])
                {
                    self.merge(previous, index);
                    index = previous;
                }
                if let Some(next) = next
                    && Self::same_state(&self.pages[index.slot()], &self.pages[next.slot()])
                {
                    self.merge(index, next);
                }
            }
            if old_end.wrapping_sub(1) >= range.end.wrapping_sub(1) {
                break;
            }
            let Some(next) = self.index.successor(index) else {
                break;
            };
            index = next;
        }
        Ok(())
    }
    /// Mutates blocks in order. A failed reservation changes nothing; a counter
    /// fault leaves earlier mutations and splits visible, and the
    /// caller does not update slab counts.
    pub(crate) fn set_ipc_mapping_permission(
        &mut self,
        range: Range<u64>,
        permission: Permission,
    ) -> Result<(), PreparationError> {
        self.reserve(1)?;
        self.update_blocks(range, |page| {
            let old = page.ipc_ref_count;
            page.ipc_ref_count = old.wrapping_add(1);
            if page.ipc_ref_count as u16 == 0 {
                return Err(PreparationError::IpcReferenceCount {
                    address: page.range.start,
                    count: page.ipc_ref_count as i32,
                    restoring: false,
                });
            }
            if old == 0 {
                page.source_permission = page.permission;
                page.permission =
                    Permission::from_bits((page.permission as u8 & !3) | (permission as u8 & 3))?;
            }
            page.attribute |= attribute::IPC_MAPPED;
            Ok(())
        })
    }
    pub(crate) fn restore_ipc_mapping_permission(
        &mut self,
        range: Range<u64>,
    ) -> Result<(), PreparationError> {
        self.reserve(1)?;
        self.update_blocks(range, |page| {
            let old = page.ipc_ref_count;
            page.ipc_ref_count = old.wrapping_sub(1);
            if old == 0 {
                return Err(PreparationError::IpcReferenceCount {
                    address: page.range.start,
                    count: page.ipc_ref_count as i32,
                    restoring: true,
                });
            }
            if old == 1 {
                page.permission = page.source_permission;
                page.source_permission = Permission::None;
                page.attribute &= !attribute::IPC_MAPPED;
            }
            Ok(())
        })
    }
    fn split(&mut self, index: NodeId, address: u64) -> NodeId {
        let mut left = self.pages[index.slot()].clone();
        left.source_permission = Permission::None;
        let left_size = (address - left.range.start) & !PAGE_MASK;
        left.range.end = left.range.start.wrapping_add(left_size);
        let right = &mut self.pages[index.slot()];
        right.range.end = address.wrapping_add(right.size().wrapping_sub(left_size));
        right.range.start = address;
        self.index.update_range(index, right.range.clone());
        let id = self.index.insert_before(index, left.range.clone());
        if id.slot() == self.pages.len() {
            self.pages.push(left);
        } else {
            self.pages[id.slot()] = left;
        }
        id
    }
    fn merge(&mut self, left: NodeId, right: NodeId) {
        let size = self.pages[right.slot()].size();
        self.index.remove(right);
        let page = &mut self.pages[left.slot()];
        page.range.end = page.range.end.wrapping_add(size);
        self.index.update_range(left, page.range.clone());
    }
    fn same_state(a: &PageInfo, b: &PageInfo) -> bool {
        a.state == b.state
            && a.permission == b.permission
            && a.attribute == b.attribute
            && a.source_permission == b.source_permission
            && a.ipc_ref_count == b.ipc_ref_count
            && a.device_ref_count == b.device_ref_count
    }
    pub(crate) fn unmapped(space_size: u64) -> Result<Self, PreparationError> {
        let mut pages = Vec::new();
        pages.try_reserve_exact(1)?;
        pages.push(PageInfo::new(
            0..space_size,
            PageState::Unmapped,
            Permission::None,
        ));
        let mut index = PolicyIndex::new();
        index.try_reserve(1)?;
        index.insert_initial(0..space_size);
        Ok(Self { pages, index })
    }
    #[cfg(test)]
    pub(crate) fn new(range: Range<u64>, space_size: u64) -> Result<Self, PreparationError> {
        let mut permissions = Self::unmapped(space_size)?;
        permissions.reserve(1)?;
        permissions.replace(
            range.clone(),
            PageInfo::new(range, PageState::CodeStatic, Permission::None),
        );
        Ok(permissions)
    }
    #[cfg(test)]
    pub(crate) fn first_fit(&self, region: Range<u64>, size: u64) -> Option<Range<u64>> {
        self.first_fit_aligned(region.clone(), size, PAGE_SIZE, 0x4000, region.end)
            .unwrap()
    }

    #[cfg(test)]
    pub(crate) fn with_startup_region(
        &mut self,
        range: Range<u64>,
        state: PageState,
    ) -> Result<(), crate::ProcessError> {
        assert!(matches!(state, PageState::Stack | PageState::ThreadLocal));
        if range.is_empty()
            || (range.start | range.end) & PAGE_MASK != 0
            || self
                .regions(range.clone(), 0)
                .map_err(crate::ProcessError::from)?
                .iter()
                .any(|page| page.state != PageState::Unmapped)
        {
            return Err(KernelError::InvalidMemoryRange.into());
        }
        self.reserve(1).map_err(crate::ProcessError::from)?;
        self.replace(
            range.clone(),
            PageInfo::new(range, state, Permission::ReadWrite),
        );
        Ok(())
    }

    pub(crate) fn page_at(&self, address: u64) -> Option<PageInfo> {
        self.index_at(address)
            .map(|index| &self.pages[index.slot()])
            .filter(|page| page.state != PageState::Unmapped)
            .map(|page| PageInfo {
                range: (address & !PAGE_MASK)..(address & !PAGE_MASK) + PAGE_SIZE,
                ..page.clone()
            })
    }
}

#[cfg(test)]
mod raw_reference_tests {
    use super::*;
    fn blocks(policy: &Permissions) -> String {
        policy
            .pages_from(policy.index.first())
            .map(|page| {
                format!(
                    "{:x}:{}:{}:{}:{}",
                    page.range.start,
                    page.size() / PAGE_SIZE,
                    page.state as u8,
                    page.permission as u8,
                    page.attribute
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    }
    fn ipc_fields(policy: &Permissions) -> String {
        policy
            .pages_from(policy.index.first())
            .filter(|page| page.range.start >= 0x2000 && page.range.start < 0x6000)
            .map(|page| {
                format!(
                    "{:x}:{}:{}:{}",
                    page.range.start,
                    page.source_permission as u8,
                    page.ipc_ref_count,
                    page.device_ref_count
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    }
    fn update(
        policy: &mut Permissions,
        range: Range<u64>,
        state: PageState,
        permission: Permission,
        attribute: u8,
    ) {
        let mut info = PageInfo::new(range.clone(), state, permission);
        info.attribute = attribute;
        policy.reserve(1).unwrap();
        policy.replace(range, info);
    }
    // Edits applied after a storage change cannot fail because they never
    // allocate: the reservation covers every split they make.
    #[test]
    fn reserved_edits_split_blocks_without_allocating() {
        let mut policy = Permissions::new(0..0, 0x10000).unwrap();
        update(
            &mut policy,
            0x2000..0xa000,
            PageState::Heap,
            Permission::ReadWrite,
            0,
        );
        let blocks = policy.block_count(0x10000);
        policy.reserve(3).unwrap();
        let capacity = |policy: &Permissions| policy.pages.capacity();
        let reserved = capacity(&policy);
        let spare_nodes = policy.index.spare_nodes();
        assert!(spare_nodes >= 6);
        for start in [0x3000, 0x5000, 0x7000] {
            let range = start..start + PAGE_SIZE;
            policy.replace(
                range.clone(),
                PageInfo::new(range, PageState::Heap, Permission::Read),
            );
        }
        assert_eq!(policy.block_count(0x10000), blocks + 6);
        assert_eq!(capacity(&policy), reserved);
        assert_eq!(policy.index.spare_nodes(), spare_nodes - 6);
        assert_eq!(policy.query(0x5000, 0x10000).unwrap().range, 0x5000..0x6000);
    }
    #[test]
    fn ipc_counter_fault_preserves_split_and_count_before_throw() {
        let mut policy = Permissions::new(0..0, 0x10000).unwrap();
        update(
            &mut policy,
            0x2000..0x6000,
            PageState::Heap,
            Permission::ReadWrite,
            0,
        );
        let index = policy.index_at(0x2000).unwrap();
        policy.pages[index.slot()].ipc_ref_count = 0xffff;
        policy.pages[index.slot()].source_permission = Permission::ReadWrite;
        assert!(matches!(
            policy.set_ipc_mapping_permission(0x3000..0x4000, Permission::Read),
            Err(PreparationError::IpcReferenceCount {
                address: 0x3000,
                count: 0x10000,
                restoring: false
            })
        ));
        assert_eq!(policy.query(0x2000, 0x10000).unwrap().ipc_ref_count, 0xffff);
        let mutated = policy.query(0x3000, 0x10000).unwrap();
        assert_eq!(mutated.ipc_ref_count, 0x10000);
        assert_eq!(mutated.source_permission, Permission::None);
        assert_eq!(mutated.permission, Permission::ReadWrite);
        assert_eq!(mutated.attribute, 0);
        assert_eq!(
            policy.query(0x4000, 0x10000).unwrap().source_permission,
            Permission::ReadWrite
        );
    }
    #[test]
    fn merged_slots_are_reused_without_changing_neighbor_queries() {
        let mut policy = Permissions::unmapped(0x10000).unwrap();
        update(
            &mut policy,
            0x2000..0xa000,
            PageState::Heap,
            Permission::ReadWrite,
            0,
        );
        update(
            &mut policy,
            0x3000..0x4000,
            PageState::Heap,
            Permission::Read,
            0,
        );
        update(
            &mut policy,
            0x3000..0x4000,
            PageState::Heap,
            Permission::ReadWrite,
            0,
        );
        assert_eq!(policy.block_count(0x10000), 3);
        assert_eq!(policy.query(0x3000, 0x10000).unwrap().range, 0x2000..0xa000);
        policy.reserve(1).unwrap();
        let capacity = policy.pages.capacity();
        let slots = policy.pages.len();
        policy.replace(
            0x6000..0x7000,
            PageInfo::new(0x6000..0x7000, PageState::Heap, Permission::Read),
        );
        assert_eq!(policy.pages.capacity(), capacity);
        assert_eq!(policy.pages.len(), slots);
        let regions = policy.regions(0..0x10000, 0x10000).unwrap();
        assert_eq!(
            regions
                .iter()
                .map(|page| page.range.clone())
                .collect::<Vec<_>>(),
            [
                0..0x2000,
                0x2000..0x6000,
                0x6000..0x7000,
                0x7000..0xa000,
                0xa000..0x10000
            ]
        );
        for page in regions {
            assert_eq!(policy.query(page.range.start, 0x10000).unwrap(), page);
        }

        assert_eq!(
            policy
                .access_regions(0x5000..0x8000)
                .map(|page| page.range.clone())
                .collect::<Vec<_>>(),
            [0x2000..0x6000, 0x6000..0x7000, 0x7000..0xa000]
        );
        assert_eq!(
            policy
                .first_fit_aligned(0..0x10000, 0x3000, PAGE_SIZE, 0, 0x10000)
                .unwrap(),
            Some(0xa000..0xd000)
        );
        let reserved = policy.query(0x10000, 0x10000).unwrap();
        assert_eq!(reserved.state, PageState::Reserved);
        assert_eq!(reserved.size(), 0x10000u64.wrapping_neg());
    }

    #[test]
    fn counter_failure_keeps_prior_edit_and_skips_later_blocks() {
        let mut policy = Permissions::unmapped(0x10000).unwrap();
        update(
            &mut policy,
            0x2000..0x8000,
            PageState::Heap,
            Permission::ReadWrite,
            0,
        );
        update(
            &mut policy,
            0x4000..0x6000,
            PageState::Heap,
            Permission::Read,
            0,
        );
        let failing = policy.index_at(0x4000).unwrap();
        policy.pages[failing.slot()].ipc_ref_count = 0xffff;
        let later = policy.query(0x6000, 0x10000).unwrap();
        assert!(matches!(
            policy.set_ipc_mapping_permission(0x3000..0x7000, Permission::Read),
            Err(PreparationError::IpcReferenceCount {
                address: 0x4000,
                count: 0x10000,
                restoring: false
            })
        ));
        let earlier = policy.query(0x3000, 0x10000).unwrap();
        assert_eq!(earlier.range, 0x3000..0x4000);
        assert_eq!(earlier.ipc_ref_count, 1);
        assert_eq!(earlier.source_permission, Permission::ReadWrite);
        assert_eq!(earlier.permission, Permission::Read);
        assert_eq!(earlier.attribute, attribute::IPC_MAPPED);
        let fault = policy.query(0x4000, 0x10000).unwrap();
        assert_eq!(fault.ipc_ref_count, 0x10000);
        assert_eq!(fault.attribute, 0);
        assert_eq!(policy.query(0x6000, 0x10000).unwrap(), later);

        let before = policy.regions(0..0x10000, 0x10000).unwrap();
        assert!(policy.reserve(usize::MAX / 2).is_err());
        assert_eq!(policy.regions(0..0x10000, 0x10000).unwrap(), before);
    }

    #[test]
    fn access_walk_includes_raw_overlap_and_skips_split_gap() {
        let mut policy = Permissions::unmapped(0x10000).unwrap();
        update(
            &mut policy,
            0x2000..0x6000,
            PageState::Heap,
            Permission::ReadWrite,
            0,
        );
        update(
            &mut policy,
            0x2001..0x3001,
            PageState::Heap,
            Permission::ReadWrite,
            attribute::BORROWED,
        );
        assert_eq!(
            policy
                .access_regions(0x2000..0x4000)
                .map(|page| page.range.clone())
                .collect::<Vec<_>>(),
            [0x2001..0x3001, 0x3001..0x6001]
        );
        assert_eq!(
            policy
                .access_regions(0x6000..0x7000)
                .map(|page| page.range.clone())
                .collect::<Vec<_>>(),
            [0x3001..0x6001, 0x6000..0x10000]
        );
        assert!(matches!(
            policy.query(0x2000, 0x10000),
            Err(PreparationError::MissingMemoryBlock { address: 0x2000 })
        ));
    }

    #[test]
    fn raw_block_queries_and_cleanup_match_recording() {
        for line in include_str!("../tests/fixtures/kernel-raw.tsv")
            .lines()
            .chain(include_str!("../tests/fixtures/kernel-raw-followup.tsv").lines())
        {
            let mut row: Vec<_> = line.split('\t').collect();
            let history = if row.len() == 14 {
                Some(row.remove(4))
            } else {
                None
            };
            let address: u64 = row[2].parse().unwrap();
            let size: u64 = row[3].parse().unwrap();
            let mut policy = Permissions::new(0..0, 0x10000).unwrap();
            update(
                &mut policy,
                0x2000..0x6000,
                PageState::Heap,
                Permission::ReadWrite,
                0,
            );
            if let Some(history) = history {
                for address in history
                    .split(',')
                    .map(|address| address.parse::<u64>().unwrap())
                {
                    update(
                        &mut policy,
                        address..address + PAGE_SIZE,
                        PageState::CodeStatic,
                        Permission::ReadWrite,
                        0,
                    );
                }
            }
            match row[0] {
                "ipc-attribute" => {
                    policy
                        .set_ipc_mapping_permission(0x2000..0x6000, Permission::Read)
                        .unwrap();
                    let mut info = policy.query(address, 0x10000).unwrap();
                    info.attribute |= attribute::UNCACHED;
                    policy.reserve(1).unwrap();
                    policy.replace(address..address + size, info);
                    assert_eq!(
                        format!("{}|{}", blocks(&policy), ipc_fields(&policy)),
                        row[10]
                    );
                    policy
                        .restore_ipc_mapping_permission(0x2000..0x6000)
                        .unwrap();
                    assert_eq!(ipc_fields(&policy), row[5]);
                }
                "code-map" => {
                    update(
                        &mut policy,
                        0x2000..0x3000,
                        PageState::Heap,
                        Permission::ReadWrite,
                        1,
                    );
                    update(
                        &mut policy,
                        address..address + 4096,
                        PageState::CodeWritable,
                        Permission::ReadWrite,
                        0,
                    );
                }
                _ if size != 0 => {
                    let before = policy.query(address, 0x10000).unwrap();
                    update(
                        &mut policy,
                        address..address + (size & !PAGE_MASK),
                        before.state,
                        before.permission,
                        1,
                    );
                    if row[0] == "ipc-roundtrip" {
                        update(
                            &mut policy,
                            address..address + (size & !PAGE_MASK),
                            PageState::Heap,
                            Permission::ReadWrite,
                            0,
                        );
                    }
                }
                _ => {}
            }
            assert_eq!(blocks(&policy), row[6], "{} blocks", row[1]);
            let counts: Vec<usize> = row[12]
                .split(':')
                .map(|value| value.parse().unwrap())
                .collect();
            assert_eq!(policy.block_count(0x10000), counts[0]);
            assert_eq!(policy.block_count(0x10000) - 1, counts[1]);
            for expected in row[8].split(',') {
                let (at, value) = expected.split_once('=').unwrap();
                let at = u64::from_str_radix(at, 16).unwrap();
                let actual = match policy.query(at, 0x10000) {
                    Ok(info) => format!(
                        "{:x}:{:x}:{}:{}:{}",
                        info.range.start,
                        info.size(),
                        info.state as u8,
                        info.permission as u8,
                        info.attribute
                    ),
                    Err(PreparationError::MissingMemoryBlock { address }) if address == at => {
                        "exception:NullReferenceException".to_owned()
                    }
                    other => panic!("unexpected query {other:?}"),
                };
                assert_eq!(actual, value, "{} query {at:#x}", row[1]);
            }
        }
    }
}
