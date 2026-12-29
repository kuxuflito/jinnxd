use crate::{
    AddressSpaceLayout, Capabilities, PageInfo, PreparationError, permissions::Permissions,
};
use jinnxd_content::{ExecutableImage, SegmentKind};
use jinnxd_cpu::{
    dispatch::lifecycle::{ExecutionControl, ProcessArchitecture, TranslationInvalidator},
    guest::ExecutionMode,
};
use jinnxd_memory::{
    GuestAddressSpace, GuestMemory, GuestMemoryError, MemoryTracker, MultiRegionHandle,
    RegionFlags, RegionHandle,
};
use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard, Weak},
};

#[derive(Clone, Copy, Debug)]
pub struct PreparationLimits {
    pub max_modules: usize,
    pub max_code_bytes: u64,
    pub max_metadata_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct OwnedAccessControl {
    pub filesystem: Vec<u8>,
    pub services: Vec<u8>,
    pub kernel_capabilities: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct ProcessMetadata {
    pub name: Vec<u8>,
    pub program_id: u64,
    pub version: i32,
    pub creation_flags: u32,
    pub main_thread_priority: u8,
    pub default_cpu_id: u8,
    pub main_thread_stack_size: u64,
    pub system_resource_size: u64,
    pub access_control: OwnedAccessControl,
    pub descriptors: OwnedAccessControl,
}

impl ProcessMetadata {
    /// The `Is64Bit` creation flag fixes the instruction set of the process.
    pub fn architecture(&self) -> ProcessArchitecture {
        const IS_64_BIT: u32 = 1;
        if self.creation_flags & IS_64_BIT != 0 {
            ProcessArchitecture::Aarch64
        } else {
            ProcessArchitecture::Aarch32
        }
    }
    /// The instruction set state a thread of this process starts in.
    pub(crate) fn entry_mode(&self) -> ExecutionMode {
        match self.architecture() {
            ProcessArchitecture::Aarch64 => ExecutionMode::A64,
            ProcessArchitecture::Aarch32 => ExecutionMode::Arm,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleInfo {
    pub base_address: u64,
    pub allocation: Range<u64>,
    pub text: Range<u64>,
    pub ro: Range<u64>,
    pub data: Range<u64>,
    pub bss: Range<u64>,
    pub build_id: [u8; 32],
}

/// Owns loaded modules and their guest memory policy.
/// Checked copies go through the address space's mirror and may be shared
/// across threads; aliases are coherent, and only atomics are atomic.
/// Permission and mapping changes require exclusive owner access. No raw address
/// space or pointer escapes; native execution uses a separate memory boundary.
pub struct PreparedProcessMemory {
    pub(crate) owner: RetainedProcessMemory,
    pub(crate) layout: AddressSpaceLayout,
    pub(crate) modules: Vec<ModuleInfo>,
    pub(crate) metadata: ProcessMetadata,
    pub(crate) capabilities: Capabilities,
    pub(crate) code: Range<u64>,
}

pub(crate) struct MemoryInner {
    pub(crate) memory: GuestAddressSpace,
    pub(crate) tracker: MemoryTracker,
    pub(crate) permissions: Permissions,
    pub(crate) heap_size: u64,
    pub(crate) heap_capacity: u64,
    pub(crate) physical_usage: u64,
    /// Switch 2 remote memory mapped into the remote region.
    pub(crate) remote_usage: crate::remote_memory::RemoteMemoryUsage,
    pub(crate) block_slab: Option<Arc<crate::MemoryBlockSlab>>,
    pub(crate) resource_limit: Option<Arc<crate::ResourceLimit>>,
    pub(crate) heap_charges: Vec<crate::ResourceReservation>,
    pub(crate) process_charges: Vec<crate::ResourceReservation>,
    pub(crate) aslr_enabled: bool,
    pub(crate) address_random: crate::random::AddressRandom,
    pub(crate) pools: Option<(Arc<crate::MemoryPools>, crate::MemoryRegion)>,
    pub(crate) storage: Vec<crate::memory_storage::StorageMapping>,
    pub(crate) process_owner: Option<std::sync::Weak<dyn crate::CountedObject>>,
    pub(crate) retirement_owner: Option<std::sync::Weak<crate::MemoryRetirementOwner>>,
    /// Disjoint alias-region physical memory charges keyed by range start: `(range_end, charge)`.
    pub(crate) physical_charges: BTreeMap<u64, (u64, Arc<crate::ResourceReservation>)>,
    /// Translations of the process's CPU engine, dropped when the code under
    /// a mapping can change.
    pub(crate) translations: Option<TranslationInvalidator>,
}

impl MemoryInner {
    pub(crate) fn new(
        memory: GuestAddressSpace,
        permissions: Permissions,
        aslr_enabled: bool,
        address_random: crate::random::AddressRandom,
    ) -> Result<Self, GuestMemoryError> {
        let tracker = MemoryTracker::new(0, memory.size())?;
        for range in memory.mapped_ranges() {
            tracker.notify_map(range.start, range.end - range.start)?;
        }
        Ok(Self {
            memory,
            tracker,
            permissions,
            heap_size: 0,
            heap_capacity: 0,
            physical_usage: 0,
            remote_usage: crate::remote_memory::RemoteMemoryUsage::default(),
            block_slab: None,
            resource_limit: None,
            heap_charges: Vec::new(),
            process_charges: Vec::new(),
            aslr_enabled,
            address_random,
            pools: None,
            storage: Vec::new(),
            process_owner: None,
            retirement_owner: None,
            physical_charges: BTreeMap::new(),
            translations: None,
        })
    }
    /// Called under the mapping write guard; it never waits for compile workers.
    pub(crate) fn invalidate_translations(&self, address: u64, size: u64) {
        if let Some(translations) = &self.translations {
            translations.invalidate(address, size);
        }
    }
}

impl Drop for MemoryInner {
    fn drop(&mut self) {
        // Disposing the CPU address space neither unmaps the remaining pages nor
        // returns exception TLS to the slab. Pool occupancy is retained until
        // kernel teardown; canonical backing owners retire normally.
        for mapping in &self.storage {
            mapping.pages.abandon_mapping();
        }
        // Destroy does not release the resource-limit charge that a process exit releases.
        for charge in &self.process_charges {
            charge.abandon();
        }
        for charge in &self.heap_charges {
            charge.abandon();
        }
        for (_, charge) in self.physical_charges.values() {
            charge.abandon();
        }
    }
}

/// Mapping writers own metadata; copies use the retained mirror and page flags.
pub(crate) struct MemoryOwner {
    pub(crate) page_table: jinnxd_memory::MemoryMonitor,
    // Retirement removes the handler registration before releasing the views.
    pub(crate) native: Option<Arc<jinnxd_memory::FaultMapping>>,
    pub(crate) tracker: MemoryTracker,
    pub(crate) mirror: usize,
    inner: Arc<RwLock<MemoryInner>>,
}
impl MemoryOwner {
    pub(crate) fn new(mut inner: MemoryInner) -> Result<Arc<Self>, GuestMemoryError> {
        let tracker = inner.tracker.clone();
        let base = inner.memory.base_view();
        let mirror = inner.memory.ensure_mirror()? as usize;
        let inner = Arc::new(RwLock::new(inner));
        let native = if let Some(base) = base {
            // SAFETY: MemoryOwner retains the reservation, and drops this
            // registration before its address space. Accessors retain the owner.
            Some(Arc::new(super::native_memory::register(
                tracker.clone(),
                base,
                mirror,
                inner.clone(),
            )?))
        } else {
            None
        };
        let owner = Arc::new(Self {
            page_table: jinnxd_memory::MemoryMonitor::default(),
            native,
            tracker: tracker.clone(),
            mirror,
            inner,
        });
        let memory: Arc<dyn jinnxd_memory::UntrackedMemory> = owner.clone();
        tracker.bind_memory(Arc::downgrade(&memory))?;
        Ok(owner)
    }
    pub(crate) fn read(&self) -> RwLockReadGuard<'_, MemoryInner> {
        self.inner
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
    }
    pub(crate) fn write(&self) -> MemoryWriteGuard<'_> {
        let policy = self.page_table.enter();
        MemoryWriteGuard {
            inner: self
                .inner
                .write()
                .unwrap_or_else(|poison| poison.into_inner()),
            _policy: policy,
        }
    }
}
pub(crate) struct MemoryWriteGuard<'a> {
    inner: RwLockWriteGuard<'a, MemoryInner>,
    _policy: jinnxd_memory::MemoryMonitorGuard<'a>,
}
impl std::ops::Deref for MemoryWriteGuard<'_> {
    type Target = MemoryInner;
    fn deref(&self) -> &MemoryInner {
        &self.inner
    }
}
impl std::ops::DerefMut for MemoryWriteGuard<'_> {
    fn deref_mut(&mut self) -> &mut MemoryInner {
        &mut self.inner
    }
}
pub(crate) type LeaseMemoryView<'a> = super::native_memory::CpuMemoryView<'a>;

/// Retains mappings, backing storage and policy after a process leaves the registry.
#[derive(Clone)]
pub struct RetainedProcessMemory(
    pub(crate) Arc<MemoryOwner>,
    pub(crate) Arc<AddressSpaceLayout>,
    pub(crate) Arc<crate::MemoryRetirementOwner>,
);
/// Observes memory availability without keeping its backing owners alive.
#[derive(Clone)]
pub struct WeakProcessMemory(
    Weak<MemoryOwner>,
    Weak<AddressSpaceLayout>,
    Weak<crate::MemoryRetirementOwner>,
);
impl WeakProcessMemory {
    pub fn upgrade(&self) -> Option<RetainedProcessMemory> {
        Some(RetainedProcessMemory(
            self.0.upgrade()?,
            self.1.upgrade()?,
            self.2.upgrade()?,
        ))
    }
}
impl RetainedProcessMemory {
    /// Identity of the retained process mapping owner, independent of PID reuse.
    pub fn same_memory_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn downgrade(&self) -> WeakProcessMemory {
        WeakProcessMemory(
            Arc::downgrade(&self.0),
            Arc::downgrade(&self.1),
            Arc::downgrade(&self.2),
        )
    }
    pub(crate) fn lock(&self) -> RwLockReadGuard<'_, MemoryInner> {
        self.0.read()
    }
    pub(crate) fn lock_mut(&self) -> MemoryWriteGuard<'_> {
        self.0.write()
    }
    pub fn bind_process_owner(&self, owner: std::sync::Weak<dyn crate::CountedObject>) {
        self.lock_mut().process_owner = Some(owner);
    }
    pub(crate) fn process_owner(&self) -> Option<Arc<dyn crate::CountedObject>> {
        self.lock()
            .process_owner
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
    }
    pub fn bind_retirement_owner(&self, owner: &Arc<crate::MemoryRetirementOwner>) {
        self.lock_mut().retirement_owner = Some(Arc::downgrade(owner));
    }
    /// Unmap, mapping replacement and Execute removal invalidate these translations.
    pub(crate) fn bind_translations(&self, translations: TranslationInvalidator) {
        self.lock_mut().translations = Some(translations);
    }
    pub fn retirement_owner(&self) -> Arc<crate::MemoryRetirementOwner> {
        self.lock()
            .retirement_owner
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .unwrap_or_else(|| self.2.clone())
    }
    pub fn layout(&self) -> &AddressSpaceLayout {
        &self.1
    }
    pub fn checked_view(&self) -> CheckedMemoryView<'_> {
        CheckedMemoryView(&self.0, crate::native_memory::ReadTracking::Untracked)
    }
    /// CPU data reads service tracking; instruction fetch uses the untracked mirror.
    pub fn cpu_view(&self) -> CheckedMemoryView<'_> {
        CheckedMemoryView(&self.0, crate::native_memory::ReadTracking::Tracked)
    }
    /// Retains the stable base for guest execution without taking a mapping guard.
    pub(crate) fn lease_view(&self, control: &Arc<ExecutionControl>) -> LeaseMemoryView<'_> {
        let _ = control;
        super::native_memory::CpuMemoryView(&self.0)
    }
    /// Host tools inspect mappings without the guest's permission checks.
    pub fn is_mapped(&self, address: u64) -> bool {
        self.0.tracker.is_range_mapped(address, 1)
    }
    pub fn is_range_mapped(&self, address: u64, size: u64) -> bool {
        self.0.tracker.is_range_mapped(address, size)
    }
    /// Cheat reads use the unprotected mapped view without a tracking signal.
    pub fn read_mapped(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        super::native_memory::CpuMemoryView(&self.0).read_with_tracking(
            address,
            output,
            crate::native_memory::ReadTracking::Untracked,
        )
    }
    /// Cheat writes use the unprotected mapped view and notify write tracking.
    pub fn write_mapped(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        self.device_view().write(address, input)
    }
    pub fn begin_tracking(
        &self,
        address: u64,
        size: u64,
        id: i32,
        flags: RegionFlags,
    ) -> Result<RegionHandle, GuestMemoryError> {
        self.0.tracker.begin_tracking(address, size, id, flags)
    }
    pub fn begin_tracking_batch(
        &self,
        ranges: &[(u64, u64)],
        id: i32,
        flags: RegionFlags,
    ) -> Result<Vec<RegionHandle>, GuestMemoryError> {
        self.0.tracker.begin_tracking_batch(ranges, id, flags)
    }
    pub fn begin_granular_tracking(
        &self,
        address: u64,
        size: u64,
        inherited: Vec<RegionHandle>,
        granularity: u64,
        id: i32,
        flags: RegionFlags,
    ) -> Result<MultiRegionHandle, GuestMemoryError> {
        self.0
            .tracker
            .begin_granular_tracking(address, size, inherited, granularity, id, flags)
    }
}

impl PreparedProcessMemory {
    pub fn retained_owner(&self) -> RetainedProcessMemory {
        self.owner.clone()
    }
    pub fn layout(&self) -> &AddressSpaceLayout {
        &self.layout
    }
    pub fn modules(&self) -> &[ModuleInfo] {
        &self.modules
    }
    pub fn metadata(&self) -> &ProcessMetadata {
        &self.metadata
    }
    pub fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }
    pub fn code_range(&self) -> Range<u64> {
        self.code.clone()
    }
    pub fn entrypoint(&self) -> u64 {
        self.code.start
    }
    pub fn page_at(&self, address: u64) -> Option<PageInfo> {
        self.owner.lock().permissions.page_at(address)
    }
}

pub struct CheckedMemoryView<'a>(
    pub(crate) &'a MemoryOwner,
    pub(crate) crate::native_memory::ReadTracking,
);
impl GuestMemory for CheckedMemoryView<'_> {
    fn report_invalid_access(&self, address: u64) {
        super::native_memory::CpuMemoryView(self.0).report_invalid_access(address)
    }
    fn mapped_size(&self, address: u64, maximum: u64) -> Option<u64> {
        Some(self.0.tracker.mapped_size(address, maximum))
    }
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        super::native_memory::CpuMemoryView(self.0).read_with_tracking(address, output, self.1)
    }
    fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        super::native_memory::CpuMemoryView(self.0).write(address, input)
    }
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
        super::native_memory::CpuMemoryView(self.0).fetch_word(address)
    }
    fn fetch_halfword(&self, address: u64) -> Result<u16, GuestMemoryError> {
        super::native_memory::CpuMemoryView(self.0).fetch_halfword(address)
    }
    fn atomic_read(&self, address: u64, bytes: u8) -> Result<u128, GuestMemoryError> {
        super::native_memory::CpuMemoryView(self.0).atomic_read(address, bytes)
    }
    fn compare_exchange(
        &self,
        address: u64,
        bytes: u8,
        expected: u128,
        value: u128,
    ) -> Result<u128, GuestMemoryError> {
        super::native_memory::CpuMemoryView(self.0)
            .compare_exchange(address, bytes, expected, value)
    }
}

impl GuestMemory for PreparedProcessMemory {
    fn report_invalid_access(&self, address: u64) {
        self.owner.report_invalid_access(address)
    }
    fn mapped_size(&self, address: u64, maximum: u64) -> Option<u64> {
        self.owner.mapped_size(address, maximum)
    }
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        self.owner.read(address, output)
    }
    fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        self.owner.write(address, input)
    }
    fn fetch_halfword(&self, address: u64) -> Result<u16, GuestMemoryError> {
        self.owner.fetch_halfword(address)
    }
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
        self.owner.fetch_word(address)
    }
    fn atomic_read(&self, address: u64, bytes: u8) -> Result<u128, GuestMemoryError> {
        self.owner.atomic_read(address, bytes)
    }
    fn compare_exchange(
        &self,
        address: u64,
        bytes: u8,
        expected: u128,
        value: u128,
    ) -> Result<u128, GuestMemoryError> {
        self.owner.compare_exchange(address, bytes, expected, value)
    }
}

impl GuestMemory for RetainedProcessMemory {
    fn report_invalid_access(&self, address: u64) {
        super::native_memory::CpuMemoryView(self.0.as_ref()).report_invalid_access(address)
    }
    fn mapped_size(&self, address: u64, maximum: u64) -> Option<u64> {
        Some(self.0.tracker.mapped_size(address, maximum))
    }
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), GuestMemoryError> {
        self.checked_view().read(address, output)
    }
    fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
        self.checked_view().write(address, input)
    }
    fn fetch_halfword(&self, address: u64) -> Result<u16, GuestMemoryError> {
        self.checked_view().fetch_halfword(address)
    }
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
        self.checked_view().fetch_word(address)
    }
    fn atomic_read(&self, address: u64, bytes: u8) -> Result<u128, GuestMemoryError> {
        self.checked_view().atomic_read(address, bytes)
    }
    fn compare_exchange(
        &self,
        address: u64,
        bytes: u8,
        expected: u128,
        value: u128,
    ) -> Result<u128, GuestMemoryError> {
        self.checked_view()
            .compare_exchange(address, bytes, expected, value)
    }
}

pub(crate) fn end(start: u64, size: u64) -> Result<u64, PreparationError> {
    start
        .checked_add(size)
        .ok_or(PreparationError::SizeOverflow)
}
pub(crate) fn segment(
    base: u64,
    image: &ExecutableImage,
    kind: SegmentKind,
) -> Result<Range<u64>, PreparationError> {
    let segment = image.segment(kind);
    let start = end(base, u64::from(segment.memory_offset))?;
    Ok(start..end(start, segment.data.len() as u64)?)
}
pub(crate) fn copy(bytes: &[u8]) -> Result<Vec<u8>, PreparationError> {
    let mut result = Vec::new();
    result.try_reserve_exact(bytes.len())?;
    result.extend_from_slice(bytes);
    Ok(result)
}
pub(crate) fn owned(
    control: jinnxd_content::npdm::AccessControl<'_>,
) -> Result<OwnedAccessControl, PreparationError> {
    Ok(OwnedAccessControl {
        filesystem: copy(control.filesystem)?,
        services: copy(control.services)?,
        kernel_capabilities: copy(control.kernel_capabilities)?,
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PreparationOptions<'a> {
    pub aslr_seed: u32,
    pub large_memory: bool,
    pub extra_alias_region: bool,
    /// Argument pages are reserved after the first module, but the arguments are
    /// not written.
    pub arguments: Option<&'a [u8]>,
}

#[cfg(test)]
mod memory_tests {
    mod region_queries {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../jinnxd-memory/tests/support/region_queries.rs"
        ));
    }
    use region_queries::RegionQueries;

    use super::*;
    use crate::Permission;
    use jinnxd_memory::PAGE_SIZE;
    fn prepared() -> PreparedProcessMemory {
        crate::test_support::load(input()).unwrap()
    }
    fn input() -> crate::ProcessMemoryInput {
        let mut bytes = vec![0; 0x10c];
        bytes[..4].copy_from_slice(b"NSO0");
        for (header, file, offset) in [
            (0x10, 0x100u32, 0u32),
            (0x20, 0x104, 0x1000),
            (0x30, 0x108, 0x2000),
        ] {
            for (at, value) in [(header, file), (header + 4, offset), (header + 8, 4)] {
                bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        crate::ProcessMemoryInput::application(
            &[jinnxd_content::parse_nso(&bytes, 0x10000).unwrap()],
            &jinnxd_content::npdm::homebrew_default(),
            b"startup",
            1,
            PreparationLimits {
                max_modules: 1,
                max_code_bytes: 0x10000,
                max_metadata_bytes: 0x10000,
            },
            crate::PreparationOptions::default(),
        )
        .unwrap()
    }
    #[test]
    fn host_tracking_rearms_and_atomic_copies_keep_values() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let owner = memory.retained_owner();
        owner.set_heap_capacity(2 * PAGE_SIZE);
        let address = owner.set_heap_size(2 * PAGE_SIZE).unwrap();
        let first = owner
            .begin_tracking(address, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        let neighbor = owner
            .begin_tracking(
                address + PAGE_SIZE,
                PAGE_SIZE,
                2,
                jinnxd_memory::RegionFlags::NONE,
            )
            .unwrap();
        first.modified_ranges().unwrap();
        neighbor.modified_ranges().unwrap();
        let cpu = crate::native_memory::CpuMemoryView(&owner.0);
        for width in [1u8, 2, 4, 8, 16] {
            cpu.write(address, &vec![0; width as usize]).unwrap();
            assert!(first.dirty());
            assert!(!neighbor.dirty());
            first.modified_ranges().unwrap();
            assert_eq!(cpu.compare_exchange(address, width, 0, 37).unwrap(), 0);
            assert!(first.dirty());
            assert_eq!(cpu.atomic_read(address, width).unwrap(), 37);
            first.modified_ranges().unwrap();
            assert_eq!(cpu.compare_exchange(address, width, 12, 90).unwrap(), 37);
            assert_eq!(cpu.atomic_read(address, width).unwrap(), 37);
            first.modified_ranges().unwrap();
        }
        // The managed atomic copy services its pre-action before using the mirror.
        first
            .register_action(Some(std::sync::Arc::new({
                let owner = owner.clone();
                move |_, _| {
                    (owner.device_view().write_untracked(address, &[9]))
                        .expect("fixture readback failed");
                }
            })))
            .unwrap();
        assert_eq!(cpu.compare_exchange(address, 16, 9, 18).unwrap(), 9);
        assert_eq!(cpu.atomic_read(address, 16).unwrap(), 18);
    }

    #[test]
    fn device_capture_keeps_admission_and_unmapped_storage() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let owner = memory.retained_owner();
        owner.set_heap_capacity(2 * PAGE_SIZE);
        let address = owner.set_heap_size(2 * PAGE_SIZE).unwrap();
        owner.write(address, &[73]).unwrap();
        let view = owner.device_view();
        let capture = view.capture_mappings();
        let count = capture
            .physical_segments(address, 2 * PAGE_SIZE)
            .unwrap()
            .len();
        let (started, wait_started) = std::sync::mpsc::channel();
        let writer = std::thread::spawn({
            let owner = owner.clone();
            move || {
                started.send(()).unwrap();
                owner.set_heap_size(0).unwrap();
            }
        });
        wait_started.recv().unwrap();
        let segments: Vec<_> = capture
            .physical_segments(address, 2 * PAGE_SIZE)
            .unwrap()
            .collect();
        assert_eq!(segments.len(), count);
        drop(capture);
        writer.join().unwrap();
        assert!(!owner.is_mapped(address));
        let mut byte = [0];
        segments[0]
            .backing()
            .read(segments[0].offset(), &mut byte)
            .unwrap();
        assert_eq!(byte, [73]);
    }

    #[test]
    fn managed_atomic_read_128_preserves_clean_tracking() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let owner = memory.retained_owner();
        owner.set_heap_capacity(PAGE_SIZE);
        let address = owner.set_heap_size(PAGE_SIZE).unwrap();
        let cpu = crate::native_memory::CpuMemoryView(&owner.0);
        let value = 0x123456789abcdef00123456789abcdefu128;
        cpu.write(address, &value.to_le_bytes()).unwrap();
        assert_eq!(cpu.atomic_read(address, 16).unwrap(), value);
        let tracked = owner
            .begin_tracking(address, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        tracked.modified_ranges().unwrap();
        assert_eq!(cpu.atomic_read(address, 16).unwrap(), value);
        assert!(!tracked.dirty());
        owner
            .set_memory_permission(address, PAGE_SIZE, Permission::Read)
            .unwrap();
        assert_eq!(cpu.atomic_read(address, 16).unwrap(), value);
        assert!(!tracked.dirty());
        let dirty = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        tracked.register_dirty_event(std::sync::Arc::new({
            let dirty = dirty.clone();
            move || {
                dirty.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }));
        tracked
            .register_action(Some(std::sync::Arc::new({
                let owner = owner.clone();
                move |_, _| {
                    (owner
                        .device_view()
                        .write_untracked(address, &(value + 1).to_le_bytes()))
                    .expect("fixture readback failed");
                }
            })))
            .unwrap();
        assert_eq!(cpu.atomic_read(address, 16).unwrap(), value + 1);
        assert!(!tracked.dirty());
        assert_eq!(dirty.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    #[test]
    fn host_mapped_copies_do_not_enforce_guest_page_permissions() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let owner = memory.retained_owner();
        owner.set_heap_capacity(PAGE_SIZE);
        let address = owner.set_heap_size(PAGE_SIZE).unwrap();
        owner
            .set_memory_permission(address, PAGE_SIZE, Permission::Write)
            .unwrap();
        let cpu = crate::native_memory::CpuMemoryView(&owner.0);
        cpu.write(address, &[42]).unwrap();
        let mut byte = [91];
        cpu.read(address, &mut byte).unwrap();
        assert_eq!(byte, [42]);
        owner
            .set_memory_permission(address, PAGE_SIZE, Permission::Read)
            .unwrap();
        cpu.read(address, &mut byte).unwrap();
        assert_eq!(byte, [42]);
    }

    #[test]
    fn ordinary_writes_are_coarse_and_resource_writes_absorb() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let owner = memory.retained_owner();
        owner.set_heap_capacity(PAGE_SIZE);
        let address = owner.set_heap_size(PAGE_SIZE).unwrap();
        let mut writer = owner.claim_resource_writer().unwrap();
        let (query, registration) = writer
            .prepare_precise_tracking(
                address,
                PAGE_SIZE,
                Vec::new(),
                None,
                1,
                jinnxd_memory::RegionFlags::NONE,
            )
            .unwrap();
        let jinnxd_memory::PreciseQuery::Single(query) = query else {
            unreachable!()
        };
        let handle = query.handle();
        handle.modified_ranges().unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        registration.commit(std::sync::Arc::new({
            let calls = calls.clone();
            move |event_address, event_size, event_write| {
                assert!(event_write);
                assert_eq!(event_address, address + 3);
                assert_eq!(event_size, 2);
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
        }));
        crate::native_memory::CpuMemoryView(&owner.0)
            .write(address + 3, &[7, 8])
            .unwrap();
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert!(handle.dirty());
        handle.modified_ranges().unwrap();
        writer
            .write_tracked_resource(address + 3, &[9, 10], None)
            .unwrap();
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(!handle.dirty());
        let mut bytes = [0; 2];
        owner.read(address + 3, &mut bytes).unwrap();
        assert_eq!(bytes, [9, 10]);
    }

    #[test]
    fn flush_releases_mapping_guard_before_waiting_for_writer() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let owner = memory.retained_owner();
        owner.set_heap_capacity(PAGE_SIZE);
        let address = owner.set_heap_size(PAGE_SIZE).unwrap();
        let handle = owner
            .begin_tracking(address, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        let entered = Arc::new(std::sync::Barrier::new(2));
        let finish = Arc::new(std::sync::Barrier::new(2));
        handle
            .register_action(Some(std::sync::Arc::new({
                let entered = entered.clone();
                let finish = finish.clone();
                let owner = owner.clone();
                move |_, _| {
                    entered.wait();
                    finish.wait();
                    (owner.device_view().write_untracked(address, &[61]))
                        .expect("fixture readback failed");
                }
            })))
            .unwrap();
        let reader = std::thread::spawn({
            let owner = owner.clone();
            move || {
                let mut byte = [0];
                crate::native_memory::CpuMemoryView(&owner.0)
                    .read(address, &mut byte)
                    .unwrap();
                byte
            }
        });
        entered.wait();
        // This writer must complete while the readback is blocked.
        owner.set_heap_capacity(2 * PAGE_SIZE);
        finish.wait();
        assert_eq!(reader.join().unwrap(), [61]);
    }

    #[test]
    fn copied_reads_skip_pending_flush_but_cpu_reads_service_it() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let owner = memory.retained_owner();
        owner.set_heap_capacity(0x1000);
        let address = owner.set_heap_size(0x1000).unwrap();
        owner.write(address, &[1]).unwrap();
        let handle = owner
            .begin_tracking(address, 1, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        handle.modified_ranges().unwrap();
        let physical = owner.lock().memory.resolve(address, 1).unwrap();
        handle
            .register_action(Some(std::sync::Arc::new(move |_, _| {
                (physical[0].backing().write(physical[0].offset(), &[7]))
                    .expect("fixture readback failed");
            })))
            .unwrap();
        let mut output = [0];
        owner.read(address, &mut output).unwrap();
        assert_eq!(output, [1]);
        owner.cpu_view().read(address, &mut output).unwrap();
        assert_eq!(output, [7]);
    }

    #[test]
    fn process_callbacks_use_access_bytes_and_coarse_dirty_ranges() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        for role in ["cpu_read", "cpu_write", "copied_write"] {
            let memory = prepared();
            let owner = memory.retained_owner();
            owner.set_heap_capacity(PAGE_SIZE);
            let address = owner.set_heap_size(PAGE_SIZE).unwrap();
            owner.write(address, &[1; 16]).unwrap();
            let handle = owner
                .begin_tracking(address, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
                .unwrap();
            handle.modified_ranges().unwrap();
            let physical = owner.lock().memory.resolve(address, PAGE_SIZE).unwrap();
            let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
            let events = observed.clone();
            handle
                .register_action(Some(std::sync::Arc::new(
                    move |event_address, event_size| {
                        let event = jinnxd_memory::MemoryRange::new(event_address, event_size);
                        events.lock().unwrap().push(event);
                        let bytes = [7; 4096];
                        (physical[0].backing().write(
                            physical[0].offset() + event.address - address,
                            &bytes[..event.size as usize],
                        ))
                        .expect("fixture readback failed");
                    },
                )))
                .unwrap();
            let mut output = [0; 2];
            match role {
                "cpu_read" => owner.cpu_view().read(address + 3, &mut output).unwrap(),
                "cpu_write" => owner.cpu_view().write(address + 3, &[8; 2]).unwrap(),
                "copied_write" => owner.write(address + 3, &[8; 2]).unwrap(),
                _ => unreachable!(),
            }
            assert_eq!(
                *observed.lock().unwrap(),
                vec![jinnxd_memory::MemoryRange::new(address + 3, 2)],
                "{role}"
            );
            let mut contents = [0; 16];
            owner.read(address, &mut contents).unwrap();
            let mut expected = [1; 16];
            expected[3..5].fill(if role == "cpu_read" { 7 } else { 8 });
            assert_eq!(contents, expected, "{role}");
            if role == "cpu_read" {
                assert_eq!(output, [7; 2]);
                assert!(handle.modified_ranges().unwrap().is_empty());
            } else {
                assert_eq!(
                    handle.modified_ranges().unwrap(),
                    vec![jinnxd_memory::MemoryRange::new(address, PAGE_SIZE)]
                );
            }
        }
    }

    #[test]
    fn same_page_neighbor_flushes_captured_texture_slice() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        for write in [false, true] {
            let memory = prepared();
            let owner = memory.retained_owner();
            owner.set_heap_capacity(PAGE_SIZE);
            let address = owner.set_heap_size(PAGE_SIZE).unwrap();
            owner.write(address, &[1; 16]).unwrap();
            let handle = owner
                .begin_tracking(address + 8, 2, 2, jinnxd_memory::RegionFlags::NONE)
                .unwrap();
            handle.modified_ranges().unwrap();
            let physical = owner.lock().memory.resolve(address + 8, 2).unwrap();
            let captured = physical.clone();
            handle
                .register_action(Some(std::sync::Arc::new(
                    move |event_address, event_size| {
                        let event = jinnxd_memory::MemoryRange::new(event_address, event_size);

                        assert_eq!(event.size, 0);
                        (
                            // A texture flush writes back its whole captured slice rather
                            // than only the callback's access bytes.
                            captured[0].backing().write(captured[0].offset(), &[7; 2])
                        )
                        .expect("fixture readback failed");
                    },
                )))
                .unwrap();
            let mut output = [0];
            if write {
                owner.cpu_view().write(address + 2, &[3]).unwrap();
            } else {
                owner.cpu_view().read(address + 2, &mut output).unwrap();
                assert_eq!(output, [1]);
            }
            let mut contents = [0; 16];
            owner.read(address, &mut contents).unwrap();
            let mut expected = [1; 16];
            expected[8..10].fill(7);
            if write {
                expected[2] = 3;
            }
            assert_eq!(contents, expected);
            physical[0]
                .backing()
                .write(physical[0].offset(), &[9; 2])
                .unwrap();
            owner.cpu_view().read(address + 2, &mut output).unwrap();
            let mut slice = [0; 2];
            owner.read(address + 8, &mut slice).unwrap();
            assert_eq!(slice, [9; 2], "the completed action must be consumed");
            if write {
                assert_eq!(
                    handle.modified_ranges().unwrap(),
                    vec![jinnxd_memory::MemoryRange::new(address + 8, 2)]
                );
            } else {
                assert!(handle.modified_ranges().unwrap().is_empty());
            }
        }
    }

    #[test]
    fn invalid_atomic_does_not_service_pending_flush() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let owner = memory.retained_owner();
        owner.set_heap_capacity(PAGE_SIZE);
        let address = owner.set_heap_size(PAGE_SIZE).unwrap();
        owner.write(address, &[1]).unwrap();
        let handle = owner
            .begin_tracking(address, 1, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        let physical = owner.lock().memory.resolve(address, 1).unwrap();
        handle
            .register_action(Some(std::sync::Arc::new(move |_, _| {
                (physical[0].backing().write(physical[0].offset(), &[9]))
                    .expect("fixture readback failed");
            })))
            .unwrap();
        assert!(matches!(
            owner.cpu_view().compare_exchange(address, 3, 1, 2),
            Err(GuestMemoryError::InvalidAtomicWidth(3))
        ));
        let mut output = [0];
        owner.read(address, &mut output).unwrap();
        assert_eq!(output, [1]);
        assert_eq!(owner.cpu_view().atomic_read(address, 1).unwrap(), 9);
    }

    #[test]
    fn tracking_separates_cpu_virtual_alias_notifications() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let owner = memory.retained_owner();
        owner.set_heap_capacity(0x2000);
        let address = owner.set_heap_size(0x2000).unwrap();
        {
            let mut inner = owner.lock_mut();
            let pages = inner.resolve_pages_storage(address, PAGE_SIZE).unwrap();
            inner
                .map_pages_storage(address + PAGE_SIZE, &pages)
                .unwrap();
        }
        let first = owner
            .begin_tracking(address, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        let alias = owner
            .begin_tracking(
                address + PAGE_SIZE,
                PAGE_SIZE,
                1,
                jinnxd_memory::RegionFlags::NONE,
            )
            .unwrap();
        first.modified_ranges().unwrap();
        alias.modified_ranges().unwrap();
        owner.write(address + PAGE_SIZE, &[8]).unwrap();
        assert!(first.modified_ranges().unwrap().is_empty());
        assert_eq!(alias.modified_ranges().unwrap().len(), 1);
        let mut output = [0];
        owner.read(address, &mut output).unwrap();
        assert_eq!(output, [8]);
    }

    #[test]
    fn two_pending_flushes_copy_untracked_before_cpu_write() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let owner = memory.retained_owner();
        owner.set_heap_capacity(0x1000);
        let address = owner.set_heap_size(0x1000).unwrap();
        let first = owner
            .begin_tracking(address, 2, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        let second = owner
            .begin_tracking(address, 2, 2, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        first.modified_ranges().unwrap();
        second.modified_ranges().unwrap();
        for (handle, offset, value) in [(&first, 0, 11), (&second, 1, 22)] {
            let physical = owner.lock().memory.resolve(address + offset, 1).unwrap();
            handle
                .register_action(Some(std::sync::Arc::new(move |_, _| {
                    (physical[0].backing().write(physical[0].offset(), &[value]))
                        .expect("fixture readback failed");
                })))
                .unwrap();
        }
        owner.cpu_view().write(address, &[33]).unwrap();
        let mut output = [0; 2];
        owner.read(address, &mut output).unwrap();
        assert_eq!(output, [33, 22]);
        assert_eq!(first.modified_ranges().unwrap().len(), 1);
        assert_eq!(second.modified_ranges().unwrap().len(), 1);
    }

    #[test]
    fn remapped_pre_action_writes_current_va_and_keeps_backing() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let owner = memory.retained_owner();
        owner.set_heap_capacity(0x1000);
        let address = owner.set_heap_size(0x1000).unwrap();
        owner.write(address, &[1]).unwrap();
        let handle = owner
            .begin_tracking(address, 1, 1, jinnxd_memory::RegionFlags::NONE)
            .unwrap();
        let retained = owner.lock().memory.resolve(address, 1).unwrap();
        let target = owner.clone();
        handle
            .register_action(Some(std::sync::Arc::new(move |_, _| {
                (target.device_view().write_untracked(address, &[99]))
                    .expect("fixture readback failed");
            })))
            .unwrap();
        owner.set_heap_size(0).unwrap();
        owner.set_heap_size(0x1000).unwrap();
        let mut output = [0];
        owner.cpu_view().read(address, &mut output).unwrap();
        assert_eq!(output, [99]);
        retained[0]
            .backing()
            .read(retained[0].offset(), &mut output)
            .unwrap();
        assert_eq!(output, [1]);
    }

    #[test]
    fn allocations_choose_distinct_addresses_and_preserve_backing() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let memory = prepared();
        let region = memory.layout().stack.clone();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let threads: Vec<_> = (1..=2)
            .map(|byte| {
                let owner = memory.retained_owner();
                let region = region.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    let address = owner
                        .allocate_pages(
                            region,
                            0x1000,
                            crate::PageState::Stack,
                            Permission::ReadWrite,
                        )
                        .unwrap();
                    owner.write(address, &[byte]).unwrap();
                    (address, byte)
                })
            })
            .collect();
        let results: Vec<_> = threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect();
        assert_ne!(results[0].0, results[1].0);
        for (address, byte) in results {
            let mut actual = [0];
            memory.read(address, &mut actual).unwrap();
            assert_eq!(actual, [byte]);
            assert_eq!(
                memory.query_memory(address).unwrap().state,
                crate::PageState::Stack
            );
        }
    }
    #[test]
    fn tls_exhaustion_precedes_va_and_map_failure_keeps_reused_data() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let input = input();
        let slab = crate::MemoryBlockSlab::new(6);
        let pools =
            crate::MemoryPools::new(std::array::from_fn(|index| crate::MemoryRegionConfig {
                address: 0x90000000 + index as u64 * 0x10000000,
                size: 0x8000,
            }))
            .unwrap();
        let mut initialization = input
            .create_address_space(Some(pools))
            .and_then(|space| {
                space
                    .initialize_memory_with_context_ids(Some(slab), &crate::KernelContextIds::new())
            })
            .unwrap();
        initialization
            .initialize_capabilities(crate::GuestPlatform::for_target(
                jinnxd_content::GuestTarget::Nx1,
            ))
            .unwrap();
        let memory = initialization.load_modules().unwrap();
        memory.set_heap_capacity(0x1000);
        memory.set_heap_size(0x1000).unwrap();
        let mut allocated = Vec::new();
        loop {
            match memory
                .owner
                .lock()
                .allocate_storage(PAGE_SIZE, crate::PageState::ThreadLocal)
            {
                Ok(pages) => allocated.push(pages),
                Err(PreparationError::Kernel(crate::KernelError::OutOfMemory)) => break,
                Err(error) => panic!("unexpected TLS allocation failure: {error:?}"),
            }
        }
        assert_eq!(allocated.len(), 0x3de);
        let mut expected = {
            let mut owner = memory.owner.lock_mut();
            owner.aslr_enabled = true;
            owner.address_random.clone()
        };
        let region = memory.layout.tls_io.clone();
        assert!(matches!(
            memory.allocate_pages(
                region.clone(),
                PAGE_SIZE,
                crate::PageState::ThreadLocal,
                Permission::ReadWrite
            ),
            Err(PreparationError::Kernel(crate::KernelError::OutOfMemory))
        ));
        assert_eq!(
            memory
                .owner
                .lock_mut()
                .address_random
                .inclusive(u32::MAX as u64),
            expected.inclusive(u32::MAX as u64)
        );
        let returned = allocated.pop().unwrap();
        let descriptor = returned.descriptor_slice(0, PAGE_SIZE).unwrap();
        let address = descriptor.physical_address(0);
        descriptor.fill(0x61).unwrap();
        drop(returned);
        assert!(matches!(
            memory.allocate_pages(
                region,
                PAGE_SIZE,
                crate::PageState::ThreadLocal,
                Permission::ReadWrite
            ),
            Err(PreparationError::Kernel(crate::KernelError::OutOfResource))
        ));
        let mut bytes = [0; 0x1000];
        descriptor.read(0, &mut bytes).unwrap();
        assert_eq!(bytes, [0x61; 0x1000]);
        let reused = memory
            .owner
            .lock()
            .allocate_storage(PAGE_SIZE, crate::PageState::ThreadLocal)
            .unwrap();
        assert_eq!(reused.physical_address(0), address);
    }
}
