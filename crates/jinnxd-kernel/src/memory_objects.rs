use crate::permissions::attribute;
use crate::references::{OwnedObject, RetirementContext, RetirementResult, release_raw};
use crate::{
    CountedObject, KernelError, KernelReference, KernelReferences, KernelRetirementFault,
    MemoryPages, PageState, Permission, PreparationError, Resource, ResourceLimit,
    RetainedProcessMemory, WeakProcessMemory,
};
use jinnxd_memory::{GuestMemoryError, WATCH_RESOURCE};
use std::sync::{Arc, Mutex};

/// The process mappings of a memory object's pages. A write a service makes
/// through the pages reaches their backing, which every mapping shares, so
/// it is signalled at each mapping as a CPU write there would be. Before
/// the write, cached GPU copies flush and are marked written. After it,
/// write watches are marked: a watch that a table update protects again
/// while the write runs still sees it.
#[derive(Default)]
struct Mappings(Mutex<Vec<(WeakProcessMemory, u64)>>);
impl Mappings {
    fn add(&self, target: &RetainedProcessMemory, address: u64) {
        self.0.lock().unwrap().push((target.downgrade(), address));
    }
    fn remove(&self, target: &RetainedProcessMemory, address: u64) {
        self.0.lock().unwrap().retain(|(memory, mapped)| {
            memory
                .upgrade()
                .is_some_and(|memory| !(*mapped == address && memory.same_memory_owner(target)))
        });
    }
    /// Writes `input` at byte `offset` of `pages`, signalled at each mapping.
    fn write(
        &self,
        pages: &MemoryPages,
        offset: u64,
        input: &[u8],
    ) -> Result<(), PreparationError> {
        self.signalled(offset, input.len() as u64, || pages.write(offset, input))?
    }
    /// Fills `pages` with `value`, signalled at each mapping.
    fn fill(&self, pages: &MemoryPages, value: u8) -> Result<(), PreparationError> {
        self.signalled(0, pages.size(), || pages.fill(value))?
    }
    /// Runs `write`, which changes bytes `offset..offset + size` of the
    /// pages, between the signals at each mapping that is still alive. The
    /// kernel unmaps a mapping whole (`check_size`), and the creator's range
    /// stays mapped while the object lives, so a mapping is mapped either in
    /// full or not at all: an unmapped signal skips no mapped part's flush,
    /// and a mapping unmapped since it was recorded has nothing to signal.
    fn signalled<T>(
        &self,
        offset: u64,
        size: u64,
        write: impl FnOnce() -> T,
    ) -> Result<T, PreparationError> {
        let mappings: Vec<_> = self
            .0
            .lock()
            .unwrap()
            .iter()
            .filter_map(|(memory, address)| Some((memory.upgrade()?, address + offset)))
            .collect();
        for (memory, address) in &mappings {
            mapped(memory.device_view().notify_write(*address, size))?;
        }
        let written = write();
        for (memory, address) in &mappings {
            let view = memory.device_view();
            mapped(view.signal_untracked_write(*address, size, WATCH_RESOURCE))?;
            mapped(view.landed(*address, size))?;
        }
        Ok(written)
    }
}

/// `result`, with an unmapped range counted as signalled.
fn mapped(result: Result<(), GuestMemoryError>) -> Result<(), GuestMemoryError> {
    match result {
        Err(GuestMemoryError::Unmapped { .. }) => Ok(()),
        result => result,
    }
}

/// Retains the references that stay unreleased when object destruction fails.
pub struct MemoryRetirementFault {
    pub address: u64,
    pub size: u64,
    pub error: PreparationError,
    retained: Arc<MemoryRetirementReferences>,
}
/// Only a storage-backed transfer memory, which has no creator, fails its
/// destruction, so its pages are all a fault keeps.
struct MemoryRetirementReferences {
    _pages: MemoryPages,
}
impl std::fmt::Debug for MemoryRetirementFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryRetirementFault")
            .field("address", &self.address)
            .field("size", &self.size)
            .field("error", &self.error)
            .finish()
    }
}

/// Kernel-owned backing for kernel references skipped by failed destruction.
/// Incidental owners use the shared native backing-retention owner.
pub struct MemoryRetirementOwner {
    retained: Mutex<RetirementRetention>,
    retirement_owner: Arc<crate::KernelRetirementOwner>,
}
#[derive(Default)]
struct RetirementRetention {
    sealed: bool,
    references: Vec<Arc<MemoryRetirementReferences>>,
}
impl MemoryRetirementOwner {
    pub fn new() -> Arc<Self> {
        Self::with_retirement_owner(crate::KernelRetirementOwner::new())
    }
    pub fn with_retirement_owner(retirement_owner: Arc<crate::KernelRetirementOwner>) -> Arc<Self> {
        Arc::new(Self {
            retained: Mutex::new(RetirementRetention::default()),
            retirement_owner,
        })
    }
    pub fn retirement_owner(&self) -> Arc<crate::KernelRetirementOwner> {
        self.retirement_owner.clone()
    }
    /// Final native teardown drops backing, without applying skipped kernel releases.
    /// The shared backing owner is sealed separately by the kernel teardown caller.
    pub fn seal_and_drain(&self) {
        let references = {
            let mut retained = self
                .retained
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            retained.sealed = true;
            std::mem::take(&mut retained.references)
        };
        // A creator can retain this owner through its process memory. Release
        // those backing references after unlocking, including that cycle.
        drop(references);
    }
    fn retain_references(&self, fault: &MemoryRetirementFault) {
        let mut retained = self
            .retained
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if !retained.sealed {
            retained.references.push(fault.retained.clone());
        }
    }
}

/// Failed CodeMemory initialization runs its scope cleanup. A cleanup fault
/// replaces the original initialization result or fault.
#[derive(Debug)]
pub struct MemoryObjectInitializationError {
    pub original: PreparationError,
    pub owner: OwnedObject,
}

pub struct SharedMemory {
    pages: MemoryPages,
    mappings: Mappings,
    owner_pid: u64,
    owner_permission: Permission,
    user_permission: Permission,
}
impl SharedMemory {
    pub fn new(
        pages: MemoryPages,
        owner_pid: u64,
        owner_permission: Permission,
        user_permission: Permission,
    ) -> Self {
        // Shared-memory storage owns the allocation reference until kernel
        // teardown; closing a shared-memory handle does not release that reference.
        pages.abandon_mapping();
        Self {
            pages,
            mappings: Mappings::default(),
            owner_pid,
            owner_permission,
            user_permission,
        }
    }
    pub fn pages(&self) -> &MemoryPages {
        &self.pages
    }
    /// Writes `input` at byte `offset`, as a CPU write at each mapping.
    pub fn write(&self, offset: u64, input: &[u8]) -> Result<(), PreparationError> {
        self.mappings.write(&self.pages, offset, input)
    }
    /// Runs `update`, which may write anywhere in the pages, as one CPU write
    /// at each mapping. A writer of many small fields signals the mappings
    /// once instead of once per field.
    pub fn update<T, E: From<PreparationError>>(
        &self,
        update: impl FnOnce(&MemoryPages) -> Result<T, E>,
    ) -> Result<T, E> {
        self.mappings
            .signalled(0, self.pages.size(), || update(&self.pages))?
    }
    /// Fills the pages with `value`, as a CPU write at each mapping.
    pub fn fill(&self, value: u8) -> Result<(), PreparationError> {
        self.mappings.fill(&self.pages, value)
    }
    pub fn map(
        &self,
        target: &RetainedProcessMemory,
        address: u64,
        size: u64,
        pid: u64,
        permission: Permission,
    ) -> Result<(), PreparationError> {
        self.check_size(size)?;
        let expected = if pid == self.owner_pid {
            self.owner_permission
        } else {
            self.user_permission
        };
        if permission != expected {
            return Err(KernelError::InvalidPermission.into());
        }
        target.map_pages(address, &self.pages, PageState::SharedMemory, permission)?;
        self.mappings.add(target, address);
        Ok(())
    }
    pub fn unmap(
        &self,
        target: &RetainedProcessMemory,
        address: u64,
        size: u64,
    ) -> Result<(), PreparationError> {
        self.check_size(size)?;
        target.unmap_pages(address, &self.pages, PageState::SharedMemory)?;
        self.mappings.remove(target, address);
        Ok(())
    }
    fn check_size(&self, size: u64) -> Result<(), PreparationError> {
        if size.checked_add(4095).map(|value| value & !4095) != Some(self.pages.size()) {
            return Err(KernelError::InvalidSize.into());
        }
        Ok(())
    }
}

pub struct TransferMemory {
    references: KernelReferences,
    creator: Option<RetainedProcessMemory>,
    creator_process: Option<Arc<dyn CountedObject>>,
    creator_reference: Mutex<Option<KernelReference>>,
    resource_limit: Option<Arc<ResourceLimit>>,
    pages: MemoryPages,
    /// The creator's range, while it exists, and the mapping of the pages.
    mappings: Mappings,
    address: u64,
    size: u64,
    permission: Permission,
    mapped: Mutex<bool>,
    retirement_owner: Arc<MemoryRetirementOwner>,
}
impl TransferMemory {
    pub fn new(
        creator: RetainedProcessMemory,
        address: u64,
        size: u64,
        permission: Permission,
    ) -> Result<Self, PreparationError> {
        let resource_limit = creator.lock().resource_limit.clone();
        let reservation = resource_limit
            .as_ref()
            .map(|limit| limit.reserve(Resource::TransferMemory, 1))
            .transpose()?;
        let retirement_owner = creator.retirement_owner();
        let creator_process = creator.process_owner();
        let pages = match borrow(&creator, address, size, permission, 1 << 17) {
            Ok(pages) => pages,
            Err(error) => {
                // CreateTransferMemory releases its reservation for returned results;
                // a borrow fault skips that caller's cleanup entirely.
                if !matches!(error, PreparationError::Kernel(_))
                    && let Some(reservation) = &reservation
                {
                    reservation.abandon();
                }
                return Err(error);
            }
        };
        let creator_reference = creator_process
            .as_ref()
            .map(|creator| KernelReference::retain_dyn(creator.clone()));
        if let Some(reservation) = reservation {
            reservation.abandon();
        }
        let mappings = Mappings::default();
        mappings.add(&creator, address);
        Ok(Self {
            references: KernelReferences::new(),
            creator: Some(creator),
            creator_process,
            creator_reference: Mutex::new(creator_reference),
            resource_limit,
            pages,
            mappings,
            address,
            size,
            permission,
            mapped: Mutex::new(false),
            retirement_owner,
        })
    }
    /// Horizon's capture storage constructor has no creator or transfer charge.
    /// Destroying it after initialization accesses the missing creator.
    pub fn from_storage(pages: MemoryPages, retirement_owner: Arc<MemoryRetirementOwner>) -> Self {
        pages.abandon_mapping();
        Self {
            references: KernelReferences::new(),
            creator: None,
            creator_process: None,
            creator_reference: Mutex::new(None),
            resource_limit: None,
            pages,
            mappings: Mappings::default(),
            address: 0,
            size: 0,
            permission: Permission::ReadWrite,
            mapped: Mutex::new(false),
            retirement_owner,
        }
    }
    pub fn creator(&self) -> Option<&RetainedProcessMemory> {
        self.creator.as_ref()
    }
    pub fn address(&self) -> u64 {
        self.address
    }
    pub fn size(&self) -> u64 {
        self.size
    }
    pub fn permission(&self) -> Permission {
        self.permission
    }
    pub fn pages(&self) -> &MemoryPages {
        &self.pages
    }
    /// Writes `input` at byte `offset`, as a CPU write at the creator's
    /// range and at the mapping.
    pub fn write(&self, offset: u64, input: &[u8]) -> Result<(), PreparationError> {
        self.mappings.write(&self.pages, offset, input)
    }
    pub fn map(
        &self,
        target: &RetainedProcessMemory,
        address: u64,
        size: u64,
        permission: Permission,
    ) -> Result<(), PreparationError> {
        self.check_size(size)?;
        let mut mapped = self.mapped.lock().unwrap();
        if permission != self.permission || *mapped {
            return Err(KernelError::InvalidState.into());
        }
        target.map_pages(address, &self.pages, self.state(), Permission::ReadWrite)?;
        self.mappings.add(target, address);
        *mapped = true;
        Ok(())
    }
    pub fn unmap(
        &self,
        target: &RetainedProcessMemory,
        address: u64,
        size: u64,
    ) -> Result<(), PreparationError> {
        self.check_size(size)?;
        let mut mapped = self.mapped.lock().unwrap();
        target.unmap_pages(address, &self.pages, self.state())?;
        self.mappings.remove(target, address);
        *mapped = false;
        Ok(())
    }
    fn state(&self) -> PageState {
        if self.permission == Permission::None {
            PageState::TransferMemoryIsolated
        } else {
            PageState::TransferMemory
        }
    }
    fn check_size(&self, size: u64) -> Result<(), PreparationError> {
        if size.checked_add(4095).map(|value| value & !4095) != Some(self.pages.size()) {
            return Err(KernelError::InvalidSize.into());
        }
        Ok(())
    }
}
impl TransferMemory {
    fn failure(&self, error: PreparationError) -> MemoryRetirementFault {
        let fault = MemoryRetirementFault {
            address: self.address,
            size: self.size(),
            error,
            retained: Arc::new(MemoryRetirementReferences {
                _pages: self.pages.clone(),
            }),
        };
        self.retirement_owner.retain_references(&fault);
        fault
    }
}
impl CountedObject for TransferMemory {
    fn references(&self) -> &KernelReferences {
        &self.references
    }
    fn retire(&self, context: &RetirementContext) -> RetirementResult {
        let creator = self.creator.as_ref().ok_or_else(|| {
            KernelRetirementFault::Memory(self.failure(PreparationError::MissingMemoryOwner))
        })?;
        if !*self
            .mapped
            .lock()
            .unwrap_or_else(|error| error.into_inner())
        {
            unborrow(creator, self.address, self.size, &self.pages, 1 << 17);
        }
        if let Some(limit) = &self.resource_limit {
            limit.release_unreserved(Resource::TransferMemory, 1);
        }
        if let Some(reference) = self.creator_reference.lock().unwrap().take() {
            reference.abandon();
        }
        if let Some(creator) = &self.creator_process {
            return release_raw(creator.clone(), context);
        }
        Ok(())
    }
    fn retain_retirement_backing(&self, object: Arc<dyn CountedObject>) {
        self.retirement_owner
            .retirement_owner
            .retain_backing(object);
    }
}
impl Drop for TransferMemory {
    fn drop(&mut self) {
        if let Some(reference) = self
            .creator_reference
            .get_mut()
            .unwrap_or_else(|error| error.into_inner())
            .take()
        {
            reference.abandon();
        }
    }
}

#[derive(Default)]
struct CodeMappings {
    user: bool,
    owner: Option<u64>,
}
pub struct CodeMemory {
    references: KernelReferences,
    owner: RetainedProcessMemory,
    owner_process: Option<Arc<dyn CountedObject>>,
    owner_reference: Mutex<Option<KernelReference>>,
    pages: MemoryPages,
    address: u64,
    mappings: Mutex<CodeMappings>,
    retirement_owner: Arc<MemoryRetirementOwner>,
}
impl CodeMemory {
    pub fn new(
        owner: RetainedProcessMemory,
        address: u64,
        size: u64,
    ) -> Result<Self, MemoryObjectInitializationError> {
        let retirement_owner = owner.retirement_owner();
        let owner_process = owner.process_owner();
        let mut result = Self {
            references: KernelReferences::new(),
            owner,
            owner_process,
            owner_reference: Mutex::new(None),
            pages: MemoryPages::empty(),
            address: 0,
            mappings: Mutex::new(CodeMappings::default()),
            retirement_owner,
        };
        if let Err(original) = result.initialize(address, size) {
            // The actual caller releases this initial owner outside its memory borrow.
            let object = Arc::new(result);
            let owner = OwnedObject::initial(object);
            return Err(MemoryObjectInitializationError { original, owner });
        }
        Ok(result)
    }
    fn initialize(&mut self, address: u64, size: u64) -> Result<(), PreparationError> {
        self.pages = borrow(&self.owner, address, size, Permission::None, 1 << 25)?;
        self.address = address;
        self.owner.lock().memory.fill(address, size, 0xff)?;
        *self.owner_reference.get_mut().unwrap() = self
            .owner_process
            .as_ref()
            .map(|owner| KernelReference::retain_dyn(owner.clone()));
        Ok(())
    }
    pub fn owner(&self) -> &RetainedProcessMemory {
        &self.owner
    }
    pub fn pages(&self) -> &MemoryPages {
        &self.pages
    }
    pub fn address(&self) -> u64 {
        self.address
    }
    pub fn size(&self) -> u64 {
        self.pages.size()
    }
    pub fn map(
        &self,
        target: &RetainedProcessMemory,
        address: u64,
        size: u64,
        _permission: Permission,
    ) -> Result<(), PreparationError> {
        self.check_size(size)?;
        let mut mappings = self.mappings.lock().unwrap();
        if mappings.user {
            return Err(KernelError::InvalidState.into());
        }
        target.map_pages_raw(
            address,
            &self.pages,
            PageState::CodeWritable,
            Permission::ReadWrite,
        )?;
        mappings.user = true;
        Ok(())
    }
    pub fn map_to_owner(
        &self,
        address: u64,
        size: u64,
        permission: Permission,
    ) -> Result<(), PreparationError> {
        self.check_size(size)?;
        if !matches!(permission, Permission::Read | Permission::ReadExecute) {
            return Err(KernelError::InvalidPermission.into());
        }
        let mut mappings = self.mappings.lock().unwrap();
        if mappings.owner.is_some() {
            return Err(KernelError::InvalidState.into());
        }
        self.owner
            .map_pages_raw(address, &self.pages, PageState::CodeReadOnly, permission)?;
        mappings.owner = Some(address);
        Ok(())
    }
    pub fn unmap(
        &self,
        target: &RetainedProcessMemory,
        address: u64,
        size: u64,
    ) -> Result<(), PreparationError> {
        self.check_size(size)?;
        let mut mappings = self.mappings.lock().unwrap();
        target.unmap_pages_raw(address, &self.pages, PageState::CodeWritable)?;
        mappings.user = false;
        Ok(())
    }
    pub fn unmap_from_owner(&self, address: u64, size: u64) -> Result<(), PreparationError> {
        self.check_size(size)?;
        let mut mappings = self.mappings.lock().unwrap();
        self.owner
            .unmap_pages_raw(address, &self.pages, PageState::CodeReadOnly)?;
        mappings.owner = None;
        Ok(())
    }
    /// Publishes service writes to future executions through the owner's alias.
    pub fn publish_owner_code(&self, offset: u64, size: u64) -> Result<(), KernelError> {
        let mappings = self.mappings.lock().unwrap();
        let address = mappings.owner.ok_or(KernelError::InvalidState)?;
        if offset.checked_add(size).is_none_or(|end| end > self.size()) {
            return Err(KernelError::InvalidSize);
        }
        let translations = self.owner.lock().translations.clone();
        // Keep the alias stable, but release the memory lock before compiler locks.
        if let Some(translations) = translations {
            translations.invalidate(address + offset, size);
        }
        Ok(())
    }
    fn check_size(&self, size: u64) -> Result<(), PreparationError> {
        if size.checked_add(4095).map(|value| value & !4095) != Some(self.pages.size()) {
            return Err(KernelError::InvalidSize.into());
        }
        Ok(())
    }
}
impl CountedObject for CodeMemory {
    fn references(&self) -> &KernelReferences {
        &self.references
    }
    fn retire(&self, context: &RetirementContext) -> RetirementResult {
        let mappings = self
            .mappings
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        // A failed borrow leaves `pages` empty, so there is nothing to return.
        if !mappings.user && mappings.owner.is_none() && self.pages.size() != 0 {
            unborrow(
                &self.owner,
                self.address,
                self.pages.size(),
                &self.pages,
                1 << 25,
            );
        }
        drop(mappings);
        if let Some(reference) = self.owner_reference.lock().unwrap().take() {
            reference.abandon();
        }
        if let Some(owner) = &self.owner_process {
            return release_raw(owner.clone(), context);
        }
        Ok(())
    }
    fn retain_retirement_backing(&self, object: Arc<dyn CountedObject>) {
        self.retirement_owner
            .retirement_owner
            .retain_backing(object);
    }
}
impl Drop for CodeMemory {
    fn drop(&mut self) {
        if let Some(reference) = self
            .owner_reference
            .get_mut()
            .unwrap_or_else(|error| error.into_inner())
            .take()
        {
            reference.abandon();
        }
    }
}

fn borrow(
    owner: &RetainedProcessMemory,
    address: u64,
    size: u64,
    permission: Permission,
    state_mask: u32,
) -> Result<MemoryPages, PreparationError> {
    let mut owner = owner.lock_mut();
    let range = attribute_range(address, size, owner.memory.size())?;
    let mask = state_mask | 1 << 22;
    let mut info = owner.permissions.check_range(
        range.clone(),
        owner.memory.size(),
        mask,
        mask,
        255,
        3,
        255,
        0,
        6,
    )?;
    let borrowed = owner.resolve_page_descriptors(address, size & !jinnxd_memory::PAGE_MASK)?;
    owner.check_block_capacity(2)?;
    // `Permission::None` keeps the old permission here.
    if permission != Permission::None {
        info.permission = permission;
    }
    info.attribute |= attribute::BORROWED;
    let block_end = address.wrapping_add(size & !jinnxd_memory::PAGE_MASK);
    owner.replace_permissions(address..block_end, info)?;
    Ok(borrowed)
}
/// Returns memory borrowed by a transfer or code memory object that is not
/// mapped anywhere.
///
/// # Panics
///
/// While borrowed, the range keeps its state, the borrowed attribute and the
/// pages captured by `borrow`: no guest call can change borrowed memory. A
/// failure here is a kernel defect, as on the console, which aborts when it
/// cannot unlock a finalized object's memory.
fn unborrow(
    owner: &RetainedProcessMemory,
    address: u64,
    size: u64,
    pages: &MemoryPages,
    state_mask: u32,
) {
    if let Err(error) = try_unborrow(owner, address, size, pages, state_mask) {
        panic!("returning borrowed memory at {address:#x} ({size:#x} bytes) failed: {error:?}");
    }
}
fn try_unborrow(
    owner: &RetainedProcessMemory,
    address: u64,
    size: u64,
    pages: &MemoryPages,
    state_mask: u32,
) -> Result<(), PreparationError> {
    let mut owner = owner.lock_mut();
    let range = attribute_range(address, size, owner.memory.size())?;
    let mask = state_mask | 1 << 22;
    let mut info = owner.permissions.check_range(
        range.clone(),
        owner.memory.size(),
        mask,
        mask,
        0,
        0,
        255,
        1,
        6,
    )?;
    let actual = owner.resolve_page_descriptors(address, size & !jinnxd_memory::PAGE_MASK)?;
    if !pages.same_pages(&actual) {
        return Err(KernelError::InvalidMemoryRange.into());
    }
    owner.check_block_capacity(2)?;
    info.permission = Permission::ReadWrite;
    info.attribute &= !attribute::BORROWED;
    let block_end = address.wrapping_add(size & !jinnxd_memory::PAGE_MASK);
    owner.replace_permissions(address..block_end, info)?;
    Ok(())
}

fn attribute_range(
    address: u64,
    size: u64,
    space_size: u64,
) -> Result<std::ops::Range<u64>, KernelError> {
    address
        .checked_add(size)
        .filter(|end| *end > address && *end <= space_size)
        .map(|end| address..end)
        .ok_or(KernelError::InvalidMemoryState)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::permissions::{PageInfo, Permissions};
    use crate::{AddressSpaceLayout, AddressSpaceMode};
    use jinnxd_memory::{GuestAddressSpace, GuestBacking};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Creator {
        references: KernelReferences,
        retirements: AtomicUsize,
        retirement_owner: Arc<crate::KernelRetirementOwner>,
    }
    impl CountedObject for Creator {
        fn references(&self) -> &KernelReferences {
            &self.references
        }
        fn retire(&self, _: &RetirementContext) -> RetirementResult {
            self.retirements.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }
        fn retain_retirement_backing(&self, object: Arc<dyn CountedObject>) {
            self.retirement_owner.retain_backing(object);
        }
    }

    fn raw_memory() -> (RetainedProcessMemory, Arc<Creator>) {
        let backing = GuestBacking::new(0x10000).unwrap();
        let mut memory = GuestAddressSpace::new(backing, 16).unwrap();
        let mut permissions = Permissions::new(0..0, 0x10000).unwrap();
        memory.map(0x2000, 0x2000, 0x4000).unwrap();
        permissions.reserve(1).unwrap();
        permissions.replace(
            0x2000..0x6000,
            PageInfo::new(0x2000..0x6000, PageState::Heap, Permission::ReadWrite),
        );
        let retirement_owner = crate::KernelRetirementOwner::new();
        let retention = MemoryRetirementOwner::with_retirement_owner(retirement_owner.clone());
        let inner = crate::process::MemoryInner::new(
            memory,
            permissions,
            false,
            crate::random::AddressRandom::new(0),
        )
        .unwrap();
        let owner = RetainedProcessMemory(
            crate::process::MemoryOwner::new(inner).unwrap(),
            Arc::new(AddressSpaceLayout {
                mode: AddressSpaceMode::Bit32,
                address_space: 0..0x10000,
                code: 0..0,
                alias: 0..0,
                heap: 0x2000..0x6000,
                stack: 0..0x10000,
                tls_io: 0..0,
                remote: 0..0,
            }),
            retention,
        );
        let creator = Arc::new(Creator {
            references: KernelReferences::new(),
            retirements: AtomicUsize::new(0),
            retirement_owner,
        });
        let counted: Arc<dyn CountedObject> = creator.clone();
        owner.bind_process_owner(Arc::downgrade(&counted));
        (owner, creator)
    }

    // A borrow that fails after capturing the pages leaves nothing borrowed,
    // so releasing the failed object does not touch the heap.
    #[test]
    fn code_capacity_failure_leaves_heap_unborrowed() {
        let (memory, creator) = raw_memory();
        memory.lock_mut().block_slab = Some(crate::MemoryBlockSlab::new(1));
        let error = CodeMemory::new(memory.clone(), 0x2000, 0x1000)
            .err()
            .unwrap();
        assert!(matches!(
            error.original,
            PreparationError::Kernel(KernelError::OutOfResource)
        ));
        error.owner.release(&RetirementContext::native()).unwrap();
        assert_eq!(memory.query_memory(0x2000).unwrap().attribute, 0);
        assert_eq!(creator.references.count(), 0);
        assert_eq!(creator.retirements.load(Ordering::Acquire), 1);
    }

    #[test]
    fn transfer_borrow_fault_keeps_charge_and_returned_error_frees() {
        let (memory, creator) = raw_memory();
        let limit = Arc::new(ResourceLimit::new(&crate::reference_tests::fixture_wake()));
        limit.set_limit(Resource::TransferMemory, 1).unwrap();
        memory.lock_mut().resource_limit = Some(limit.clone());
        let returned = TransferMemory::new(memory.clone(), 0x10000, 0x1000, Permission::None)
            .err()
            .unwrap();
        assert!(matches!(
            returned,
            PreparationError::Kernel(KernelError::InvalidMemoryState)
        ));
        assert_eq!(limit.values(Resource::TransferMemory).current, 0);
        let gap = 0x2001..0x3001;
        let mut owner = memory.lock_mut();
        owner.permissions.reserve(1).unwrap();
        owner.permissions.replace(
            gap.clone(),
            PageInfo::new(gap, PageState::CodeWritable, Permission::ReadWrite),
        );
        drop(owner);
        let fault = TransferMemory::new(memory.clone(), 0x2000, 0x1000, Permission::None)
            .err()
            .unwrap();
        assert!(matches!(
            fault,
            PreparationError::MissingMemoryBlock { address: 0x2000 }
        ));
        assert_eq!(limit.values(Resource::TransferMemory).current, 1);
        assert_eq!(creator.references.count(), 1);
        assert_eq!(creator.retirements.load(Ordering::Acquire), 0);
    }

    #[test]
    fn abandoned_payload_keeps_positive_kernel_count_and_charge() {
        let (memory, creator) = raw_memory();
        let limit = Arc::new(ResourceLimit::new(&crate::reference_tests::fixture_wake()));
        limit.set_limit(Resource::TransferMemory, 1).unwrap();
        memory.lock_mut().resource_limit = Some(limit.clone());
        let transfer = Arc::new(
            TransferMemory::new(memory.clone(), 0x2000, 0x1000, Permission::None).unwrap(),
        );
        let weak = Arc::downgrade(&transfer);
        KernelReference::initial(transfer.clone()).abandon();
        drop(transfer);
        assert!(weak.upgrade().is_none());
        assert_eq!(creator.references.count(), 2);
        assert_eq!(creator.retirements.load(Ordering::Acquire), 0);
        assert_eq!(memory.query_memory(0x2000).unwrap().attribute, 1);
        assert_eq!(limit.values(Resource::TransferMemory).current, 1);
    }
}
