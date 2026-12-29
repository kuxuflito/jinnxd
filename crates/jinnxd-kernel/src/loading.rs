use crate::{
    AddressSpaceMode, MemoryBlockSlab, MemoryPools, MemoryRegion, ModuleInfo, OwnedAccessControl,
    PageInfo, PageState, Permission, PreparationError, PreparationLimits, PreparationOptions,
    PreparedProcessMemory, ProcessMetadata, RetainedProcessMemory,
};
use crate::{
    capabilities, layout,
    permissions::Permissions,
    process::{MemoryInner, MemoryOwner, copy, end, owned, segment},
};
use jinnxd_content::{ExecutableImage, SegmentKind, npdm::Npdm};
use jinnxd_memory::{
    GuestAddressSpace, GuestBacking, GuestMemory, GuestMemoryError, PAGE_MASK, PAGE_SIZE,
};
use std::sync::Arc;

/// A module's program buffer: every segment at its memory offset and the
/// bytes between segments, which patches may have written.
struct ModulePayload {
    program: Vec<u8>,
}
#[derive(Clone, Copy)]
struct LoadOptions {
    seed: u32,
    large: bool,
    extra_alias: bool,
}

/// Owns decoded loader inputs before any kernel creation effects occur.
pub struct ProcessMemoryInput {
    metadata: ProcessMetadata,
    modules: Vec<ModuleInfo>,
    payloads: Vec<ModulePayload>,
    code: std::ops::Range<u64>,
    options: LoadOptions,
    memory_region: MemoryRegion,
}
impl ProcessMemoryInput {
    /// Horizon's custom service processes use one code page without an image.
    pub fn hosted_service(
        name: &[u8],
        options: PreparationOptions<'_>,
    ) -> Result<Self, PreparationError> {
        let capabilities = [
            0x030363f7u32,
            0x1fffffcf,
            0x207fffef,
            0x47e0060f,
            0x0048bfff,
            0x01007fff,
        ];
        let mut kernel_capabilities = Vec::new();
        kernel_capabilities.try_reserve_exact(capabilities.len() * 4)?;
        for capability in capabilities {
            kernel_capabilities.extend_from_slice(&capability.to_le_bytes());
        }
        Ok(Self {
            metadata: ProcessMetadata {
                name: copy(name)?,
                program_id: 0,
                version: 1,
                creation_flags: 0x127,
                main_thread_priority: 44,
                default_cpu_id: 3,
                main_thread_stack_size: PAGE_SIZE,
                system_resource_size: 0,
                access_control: OwnedAccessControl {
                    filesystem: Vec::new(),
                    services: Vec::new(),
                    kernel_capabilities,
                },
                descriptors: OwnedAccessControl {
                    filesystem: Vec::new(),
                    services: Vec::new(),
                    kernel_capabilities: Vec::new(),
                },
            },
            modules: Vec::new(),
            payloads: Vec::new(),
            code: 0x8000000..0x8001000,
            options: LoadOptions {
                seed: options.aslr_seed,
                large: options.large_memory,
                extra_alias: options.extra_alias_region,
            },
            memory_region: MemoryRegion::System,
        })
    }
    /// Gives a native service that executes guest callbacks an explicit stack bound.
    pub fn hosted_guest_service(
        name: &[u8],
        stack_size: u64,
        program_id: u64,
        core: u8,
        capabilities: &[u32],
    ) -> Result<Self, PreparationError> {
        if stack_size == 0 || stack_size & PAGE_MASK != 0 {
            return Err(crate::KernelError::InvalidSize.into());
        }
        let mut input = Self::hosted_service(name, PreparationOptions::default())?;
        input.metadata.main_thread_stack_size = stack_size;
        input.metadata.program_id = program_id;
        input.metadata.default_cpu_id = core;
        input.metadata.access_control.kernel_capabilities = capabilities
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        Ok(input)
    }
    pub fn application(
        images: &[ExecutableImage],
        npdm: &Npdm<'_>,
        name: &[u8],
        program_id: u64,
        limits: PreparationLimits,
        options: PreparationOptions<'_>,
    ) -> Result<Self, PreparationError> {
        let flags = npdm.flags();
        if images.is_empty() {
            return Err(PreparationError::EmptyImages);
        }
        if images.len() > limits.max_modules {
            return Err(PreparationError::LimitExceeded);
        }
        let aci = npdm.access_control();
        let acid = npdm.descriptors();
        let metadata_size = [
            name,
            aci.filesystem,
            aci.services,
            aci.kernel_capabilities,
            acid.filesystem,
            acid.services,
            acid.kernel_capabilities,
        ]
        .iter()
        .try_fold(0usize, |size, bytes| size.checked_add(bytes.len()))
        .ok_or(PreparationError::SizeOverflow)?;
        if metadata_size > limits.max_metadata_bytes {
            return Err(PreparationError::LimitExceeded);
        }
        let code_start = if flags & 1 != 0 { 0x8500000 } else { 0x700000 };
        let mut modules = Vec::new();
        modules.try_reserve_exact(images.len())?;
        let mut payloads = Vec::new();
        payloads.try_reserve_exact(images.len())?;
        let mut offset = 0u64;
        let mut arguments_reserved = false;
        for image in images {
            let base = end(code_start, offset)?;
            let text = segment(base, image, SegmentKind::Text)?;
            let ro = segment(base, image, SegmentKind::Ro)?;
            let data = segment(base, image, SegmentKind::Data)?;
            let raw_bss = image.bss_range();
            let bss = end(base, u64::from(raw_bss.start))?..end(base, u64::from(raw_bss.end))?;
            // The program buffer through the last segment end holds every
            // segment at its memory offset and the padding between them.
            let program_end = [text.end, ro.end, data.end].into_iter().max().unwrap() - base;
            let extent = program_end.max(u64::from(raw_bss.end));
            let module_size = layout::round_up(extent, PAGE_SIZE)?;
            offset = end(offset, module_size)?;
            if offset > u64::from(u32::MAX) {
                return Err(PreparationError::SizeOverflow);
            }
            if offset > limits.max_code_bytes {
                return Err(PreparationError::LimitExceeded);
            }
            let allocation = base..end(base, module_size)?;
            modules.push(ModuleInfo {
                base_address: base,
                allocation,
                text,
                ro,
                data,
                bss,
                build_id: *image.build_id(),
            });
            payloads.push(ModulePayload {
                program: copy(&image.program()[..program_end as usize])?,
            });
            if !arguments_reserved && let Some(arguments) = options.arguments {
                let size = (arguments.len() as u64)
                    .checked_mul(2)
                    .and_then(|size| size.checked_add(0x9008 - 1))
                    .ok_or(PreparationError::SizeOverflow)?
                    & !PAGE_MASK;
                offset = end(offset, size)?;
                if offset > limits.max_code_bytes {
                    return Err(PreparationError::LimitExceeded);
                }
                arguments_reserved = size != 0;
            }
        }
        if offset == 0 {
            return Err(PreparationError::EmptyImages);
        }
        let code = code_start..end(code_start, offset)?;
        let metadata = ProcessMetadata {
            name: copy(name)?,
            program_id,
            version: npdm.version() as i32,
            creation_flags: u32::from(flags) | 0x40,
            main_thread_priority: npdm.main_thread_priority(),
            default_cpu_id: npdm.default_cpu_id(),
            main_thread_stack_size: u64::from(npdm.main_thread_stack_size()),
            system_resource_size: u64::from(npdm.system_resource_size()) & !PAGE_MASK,
            access_control: owned(aci)?,
            descriptors: owned(acid)?,
        };
        Ok(Self {
            metadata,
            modules,
            payloads,
            code,
            options: LoadOptions {
                seed: options.aslr_seed,
                large: options.large_memory,
                extra_alias: options.extra_alias_region,
            },
            memory_region: MemoryRegion::from_index(((npdm.acid_flags() >> 2) & 0xf) as usize)?,
        })
    }
    pub fn metadata(&self) -> &ProcessMetadata {
        &self.metadata
    }
    pub fn code_size(&self) -> u64 {
        self.code.end - self.code.start
    }
    pub fn memory_region(&self) -> MemoryRegion {
        self.memory_region
    }
    pub(crate) fn has_guest_code(&self) -> bool {
        !self.modules.is_empty()
    }
    pub fn create_address_space(
        self,
        pools: Option<Arc<MemoryPools>>,
    ) -> Result<ProcessAddressSpace, PreparationError> {
        let flags = self.metadata.creation_flags;
        let bits = match flags & 0xe {
            0 | 4 => 32,
            2 => 36,
            _ => 39,
        };
        let backing = if let Some(pools) = &pools {
            pools.dram().clone()
        } else {
            GuestBacking::reserve(PAGE_SIZE as usize)?
        };
        // Module-free address spaces need only a mirror; executable images also
        // reserve a base view before process memory initialization.
        let memory = if self.has_guest_code() {
            GuestAddressSpace::with_base_view(backing, bits)?
        } else {
            GuestAddressSpace::new(backing, bits)?
        };
        let policy = Permissions::unmapped(1u64 << bits)?;
        let mut inner = MemoryInner::new(
            memory,
            policy,
            flags & 0x20 != 0,
            crate::random::AddressRandom::new(self.options.seed),
        )?;
        inner.pools = pools.map(|pools| (pools, self.memory_region));
        Ok(ProcessAddressSpace {
            input: self,
            memory: Arc::new(AddressSpaceMemory(MemoryOwner::new(inner)?)),
        })
    }
}

/// CPU backing exists before the process memory-manager admission and code map.
pub struct ProcessAddressSpace {
    input: ProcessMemoryInput,
    memory: Arc<AddressSpaceMemory>,
}
impl ProcessAddressSpace {
    pub fn cpu_memory(&self) -> Arc<dyn GuestMemory + Send + Sync> {
        self.memory.clone()
    }
    pub fn initialize_memory_with_context_ids(
        self,
        slab: Option<Arc<MemoryBlockSlab>>,
        context_ids: &crate::KernelContextIds,
    ) -> Result<ProcessMemoryInitialization, PreparationError> {
        let input = self.input;
        let flags = input.metadata.creation_flags;
        context_ids.acquire()?;
        let (layout, owner) = {
            let mode = AddressSpaceMode::from_flags(flags as u8)
                .map_err(|_| PreparationError::AddressSpaceFlags { flags })?;
            let layout = {
                let mut inner = self.memory.0.write();
                let remote = match &inner.pools {
                    Some((pools, _)) if pools.has_remote() => layout::RemoteRegion::Reserved,
                    _ => layout::RemoteRegion::Absent,
                };
                layout::layout_with_random(
                    mode,
                    input.code.clone(),
                    flags & 0x20 != 0,
                    &mut inner.address_random,
                    input.options.large,
                    input.options.extra_alias,
                    remote,
                )?
            };
            let owner = RetainedProcessMemory(
                self.memory.0.clone(),
                Arc::new(layout.clone()),
                crate::MemoryRetirementOwner::new(),
            );
            if let Some(slab) = slab {
                owner.bind_block_slab(slab)?;
            }
            (layout, owner)
        };
        {
            let mut inner = owner.lock_mut();
            if !layout.can_contain(input.code.clone(), PageState::ModCodeStatic) {
                return Err(crate::KernelError::InvalidMemoryRange.into());
            }
            inner.permissions.check_range(
                input.code.clone(),
                inner.memory.size(),
                u32::MAX,
                0,
                255,
                0,
                255,
                0,
                6,
            )?;
            inner.check_block_capacity(2)?;
            let pages = inner.allocate_storage(input.code_size(), PageState::CodeStatic)?;
            inner.permissions.reserve(1)?;
            inner.map_pages_storage(input.code.start, &pages)?;
            inner.edit_permissions(|permissions| {
                permissions.replace(
                    input.code.clone(),
                    PageInfo::new(input.code.clone(), PageState::CodeStatic, Permission::None),
                )
            });
        }
        let memory = PreparedProcessMemory {
            owner,
            layout,
            modules: input.modules,
            metadata: input.metadata,
            // An empty list decodes the same for every platform;
            // `initialize_capabilities` replaces it with the process's own.
            capabilities: capabilities::decode(
                &[],
                crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
            )?,
            code: input.code,
        };
        Ok(ProcessMemoryInitialization {
            memory,
            payloads: input.payloads,
            capabilities_initialized: false,
        })
    }
}
struct AddressSpaceMemory(Arc<MemoryOwner>);
pub(crate) fn retained_cpu_memory(
    owner: &RetainedProcessMemory,
) -> Arc<dyn GuestMemory + Send + Sync> {
    Arc::new(AddressSpaceMemory(owner.0.clone()))
}
impl AddressSpaceMemory {
    fn checked_view(&self) -> crate::CheckedMemoryView<'_> {
        crate::CheckedMemoryView(&self.0, crate::native_memory::ReadTracking::Tracked)
    }
}
impl GuestMemory for AddressSpaceMemory {
    fn native_view(&self) -> Option<jinnxd_memory::NativeMemoryView> {
        self.0.native.as_ref()?.native_view()
    }
    fn mapped_size(&self, address: u64, maximum: u64) -> Option<u64> {
        self.checked_view().mapped_size(address, maximum)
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

pub struct ProcessMemoryInitialization {
    memory: PreparedProcessMemory,
    payloads: Vec<ModulePayload>,
    capabilities_initialized: bool,
}
impl ProcessMemoryInitialization {
    pub fn memory(&self) -> &PreparedProcessMemory {
        &self.memory
    }
    pub fn memory_mut(&mut self) -> &mut PreparedProcessMemory {
        &mut self.memory
    }
    pub(crate) fn initialize_capabilities(
        &mut self,
        platform: crate::GuestPlatform,
    ) -> Result<(), PreparationError> {
        self.memory.capabilities = capabilities::decode(
            &self.memory.metadata.access_control.kernel_capabilities,
            platform,
        )?;
        self.capabilities_initialized = true;
        Ok(())
    }
    pub fn load_modules(self) -> Result<PreparedProcessMemory, PreparationError> {
        if !self.capabilities_initialized {
            return Err(crate::KernelError::InvalidState.into());
        }
        for (module, payload) in self.memory.modules.iter().zip(self.payloads) {
            {
                let owner = self.memory.owner.lock();
                // Patches may place code in the padding after a segment's
                // declared end; that page keeps the segment's permission.
                owner.memory.write(module.base_address, &payload.program)?;
                owner.memory.fill(
                    module.bss.start,
                    module.bss.end.wrapping_sub(module.bss.start),
                    0,
                )?;
            }
            let writable_end = if !module.bss.is_empty() {
                module.bss.end
            } else {
                module.data.end
            };
            for (range, permission) in [
                (&module.text, Permission::ReadExecute),
                (&module.ro, Permission::Read),
                (&(module.data.start..writable_end), Permission::ReadWrite),
            ] {
                let size = range.end.wrapping_sub(range.start);
                if size != 0 {
                    self.memory.owner.set_process_memory_permission_raw(
                        range.start,
                        size.wrapping_add(PAGE_MASK) & !PAGE_MASK,
                        permission,
                    )?;
                }
            }
        }
        Ok(self.memory)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KernelError, Resource, ResourceLimit};
    fn limits() -> PreparationLimits {
        PreparationLimits {
            max_modules: 1,
            max_code_bytes: 0x10000,
            max_metadata_bytes: 0x10000,
        }
    }
    fn pools() -> Arc<MemoryPools> {
        MemoryPools::new(std::array::from_fn(|index| crate::MemoryRegionConfig {
            address: 0x90000000 + index as u64 * 0x10000000,
            size: 0x10000,
        }))
        .unwrap()
    }
    fn application() -> ProcessMemoryInput {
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
        bytes[0x100..0x104].copy_from_slice(&0xd503201fu32.to_le_bytes());
        ProcessMemoryInput::application(
            &[jinnxd_content::parse_nso(&bytes, 0x10000).unwrap()],
            &jinnxd_content::npdm::homebrew_default(),
            b"phases",
            1,
            limits(),
            PreparationOptions::default(),
        )
        .unwrap()
    }
    #[test]
    fn hosted_service_uses_system_code_without_loading_modules() {
        let pools = pools();
        let dirty = pools.allocate(MemoryRegion::System, 1).unwrap();
        dirty.fill(0xa5).unwrap();
        drop(dirty);
        let input =
            ProcessMemoryInput::hosted_service(b"sm", PreparationOptions::default()).unwrap();
        assert_eq!(input.metadata.program_id, 0);
        assert_eq!(input.metadata.version, 1);
        assert_eq!(input.metadata.creation_flags, 0x127);
        let mut initialized = input
            .create_address_space(Some(pools.clone()))
            .and_then(|space| {
                space.initialize_memory_with_context_ids(
                    Some(MemoryBlockSlab::new(64)),
                    &crate::KernelContextIds::new(),
                )
            })
            .unwrap();
        initialized
            .initialize_capabilities(crate::GuestPlatform::for_target(
                jinnxd_content::GuestTarget::Nx1,
            ))
            .unwrap();
        let memory = initialized.load_modules().unwrap();
        assert!(memory.modules().is_empty());
        assert_eq!(memory.capabilities().allowed_cpu_cores, 8);
        assert!(memory.capabilities().permits_priority(44));
        assert_eq!(
            memory.query_memory(memory.entrypoint()).unwrap().permission,
            Permission::None
        );
        let mut bytes = [0; 4];
        memory
            .resolve_pages(memory.entrypoint(), PAGE_SIZE)
            .unwrap()
            .read(0, &mut bytes)
            .unwrap();
        assert_eq!(bytes, [0xa5; 4]);
        assert_eq!(
            pools
                .region_info(MemoryRegion::System as usize)
                .unwrap()
                .free_pages,
            15
        );
        assert_eq!(
            pools
                .region_info(MemoryRegion::Application as usize)
                .unwrap()
                .free_pages,
            16
        );
    }
    #[test]
    fn manager_errors_and_faults_consume_context_attempts() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let ids = crate::KernelContextIds::new();
        let address_space = application().create_address_space(None).unwrap();
        assert!(matches!(
            address_space.initialize_memory_with_context_ids(Some(MemoryBlockSlab::new(0)), &ids),
            Err(PreparationError::Kernel(KernelError::OutOfResource))
        ));
        assert_eq!(ids.attempts(), 1);

        let mut input = application();
        input.metadata.creation_flags = 9;
        let address_space = input.create_address_space(None).unwrap();
        let cpu_memory = address_space.cpu_memory();
        assert!(cpu_memory.fetch_word(0x8000000).is_err());
        assert!(matches!(
            address_space.initialize_memory_with_context_ids(Some(MemoryBlockSlab::new(64)), &ids),
            Err(PreparationError::AddressSpaceFlags { flags: 9 })
        ));
        assert_eq!(ids.attempts(), 2);
        assert!(cpu_memory.fetch_word(0x8000000).is_err());

        // This failure comes from allocating and mapping pages after the manager
        // succeeded.
        let address_space = application().create_address_space(None).unwrap();
        assert!(matches!(
            address_space.initialize_memory_with_context_ids(Some(MemoryBlockSlab::new(1)), &ids),
            Err(PreparationError::Kernel(KernelError::OutOfResource))
        ));
        assert_eq!(ids.attempts(), 3);
        let address_space = application().create_address_space(None).unwrap();
        let initialized = address_space
            .initialize_memory_with_context_ids(Some(MemoryBlockSlab::new(64)), &ids)
            .unwrap();
        drop(initialized);
        assert_eq!(ids.attempts(), 4);
    }
    #[test]
    fn capability_checks_follow_code_map_and_precede_payload() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let pools = pools();
        let dirty = pools.allocate(MemoryRegion::Application, 3).unwrap();
        dirty.fill(0xa5).unwrap();
        drop(dirty);
        let mut input = application();
        input.metadata.access_control.kernel_capabilities = 0u32.to_le_bytes().to_vec();
        let mut initialization = input
            .create_address_space(Some(pools.clone()))
            .and_then(|space| {
                space.initialize_memory_with_context_ids(
                    Some(MemoryBlockSlab::new(32)),
                    &crate::KernelContextIds::new(),
                )
            })
            .unwrap();
        let entry = initialization.memory.entrypoint();
        assert_eq!(pools.region_info(0).unwrap().free_pages, 13);
        assert!(matches!(
            initialization.initialize_capabilities(crate::GuestPlatform::for_target(
                jinnxd_content::GuestTarget::Nx1
            )),
            Err(PreparationError::Kernel(KernelError::InvalidCapability))
        ));
        let mut bytes = [0; 4];
        initialization
            .memory
            .resolve_pages(entry, 4096)
            .unwrap()
            .read(0, &mut bytes)
            .unwrap();
        assert_eq!(bytes, [0xa5; 4]);
        assert_eq!(
            initialization
                .memory
                .query_memory(entry)
                .unwrap()
                .permission,
            Permission::None
        );
        drop(initialization);
        assert_eq!(pools.region_info(0).unwrap().free_pages, 13);
    }
    #[test]
    fn load_permission_failure_keeps_tls_charge_and_written_bytes() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let pools = pools();
        let slab = MemoryBlockSlab::new(4);
        let mut initialization = application()
            .create_address_space(Some(pools.clone()))
            .and_then(|space| {
                space.initialize_memory_with_context_ids(
                    Some(slab.clone()),
                    &crate::KernelContextIds::new(),
                )
            })
            .unwrap();
        initialization
            .initialize_capabilities(crate::GuestPlatform::for_target(
                jinnxd_content::GuestTarget::Nx1,
            ))
            .unwrap();
        let entry = initialization.memory.entrypoint();
        let owner = initialization.memory.retained_owner();
        let resource = Arc::new(ResourceLimit::new(&crate::reference_tests::fixture_wake()));
        resource.set_limit(Resource::Memory, 0x10000).unwrap();
        owner.bind_resource_limit(resource.clone()).unwrap();
        owner
            .retain_reservation(resource.reserve(Resource::Memory, 0x3000).unwrap())
            .unwrap();
        let tls = owner
            .allocate_pages(
                owner.layout().tls_io.clone(),
                PAGE_SIZE,
                PageState::ThreadLocal,
                Permission::ReadWrite,
            )
            .unwrap();
        assert_eq!(slab.count(), 4);
        assert!(matches!(
            initialization.load_modules(),
            Err(PreparationError::Kernel(KernelError::OutOfResource))
        ));
        assert_eq!(
            owner.query_memory(tls).unwrap().state,
            PageState::ThreadLocal
        );
        assert_eq!(
            owner.query_memory(entry).unwrap().permission,
            Permission::None
        );
        let mut bytes = [0; 4];
        owner
            .resolve_pages(entry, PAGE_SIZE)
            .unwrap()
            .read(0, &mut bytes)
            .unwrap();
        assert_eq!(u32::from_le_bytes(bytes), 0xd503201f);
        drop(owner);
        assert_eq!(resource.values(Resource::Memory).current, 0x3000);
        assert_eq!(pools.region_info(0).unwrap().free_pages, 13);
    }
}
