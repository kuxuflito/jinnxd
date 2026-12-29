#[cfg(test)]
mod disposal_tests;
mod hosted;
mod memory_config;
use crate::{
    KernelError, Process, ProcessConfig, ProcessError, ProcessIdentity, ProcessStatus, Resource,
    ResourceLimit, scheduler::Scheduler,
};
pub use hosted::{
    HostedCallback, HostedCallbackResult, check_hosted_callbacks, join_hosted_callback,
    shutdown_hosted, spawn_hosted_callback,
};
pub use memory_config::{KernelMemoryConfiguration, MemoryArrangement, MemorySize};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex, PoisonError, RwLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

pub(crate) fn unpin_for_termination(
    scheduler: &mut Scheduler,
    process_id: u64,
    target: crate::ThreadId,
    context: &crate::RetirementContext,
) -> Result<(), ProcessError> {
    if let Some(caller) = context.caller() {
        let core = usize::try_from(caller.core)
            .ok()
            .filter(|&core| core < scheduler.cores.len())
            .ok_or(ProcessError::CallerCoreIndex(caller.core))?;
        if scheduler.pinned_thread(process_id, core) == Some(target) {
            scheduler.unpin(target)?;
        }
    }
    Ok(())
}

/// Shared kernel lookup keeps weak process entries; handles own their resources.
pub struct KernelRegistry {
    pub retirement_owner: Arc<crate::KernelRetirementOwner>,
    pub boot_memory: Arc<crate::BootSharedMemory>,
    pub context_ids: Arc<crate::KernelContextIds>,
    pub resource_limit: Arc<ResourceLimit>,
    pub memory_pools: Arc<crate::MemoryPools>,
    pub small_memory_blocks: Arc<crate::MemoryBlockSlab>,
    pub large_memory_blocks: Arc<crate::MemoryBlockSlab>,
    pub memory_retirement_owner: Arc<crate::MemoryRetirementOwner>,
    pub scheduler: Arc<crate::SchedulerLock>,
    pub named_ports: Arc<crate::ipc::NamedPorts>,
    pub(crate) processes: Mutex<BTreeMap<u64, Weak<ProcessIdentity>>>,
    /// Outlives this registry to name the processes that keep guest memory.
    created_processes: Arc<CreatedProcesses>,
    pub(crate) stopped_teardowns: Mutex<Vec<crate::runtime::RetainedProcessTeardown>>,
    pub privileged_process_ids: std::ops::RangeInclusive<u64>,
    pub(crate) guest_counter: RwLock<Option<Arc<dyn Fn() -> u64 + Send + Sync>>>,
}
impl KernelRegistry {
    pub(crate) fn register_process(&self, id: u64, identity: &Arc<ProcessIdentity>) {
        self.processes
            .lock()
            .unwrap()
            .insert(id, Arc::downgrade(identity));
        self.created_processes.push(identity);
    }
    /// What gives the session's guest memory back at its end.
    pub fn guest_memory_release(&self) -> GuestMemoryRelease {
        GuestMemoryRelease {
            memory: self.memory_pools.dram().downgrade(),
            processes: self.created_processes.clone(),
        }
    }
    pub fn set_guest_counter(&self, counter: Option<Arc<dyn Fn() -> u64 + Send + Sync>>) {
        *self.guest_counter.write().unwrap() = counter;
    }
    pub fn sample_guest_counter(&self) -> Option<u64> {
        let counter = self.guest_counter.read().unwrap().clone();
        counter.map(|counter| counter())
    }
    pub(crate) fn begin_termination_with_context(
        &self,
        process: Arc<ProcessIdentity>,
        request: crate::runtime::TerminationRequest,
        context: &crate::RetirementContext,
    ) -> Result<(), ProcessError> {
        if let Some(backing) = process.execution.get().and_then(Weak::upgrade) {
            return backing.terminate_with_context(request, context);
        }
        let status = process.status();
        let admitted = matches!(status, ProcessStatus::Exiting | ProcessStatus::Exited);
        if !(admitted && matches!(request, crate::runtime::TerminationRequest::LastThread))
            && let Some(halt) = process.retained_halt.lock().unwrap().clone()
        {
            return Err(ProcessError::Termination(halt));
        }
        match status {
            ProcessStatus::Created => Err(KernelError::InvalidState.into()),
            ProcessStatus::Exiting | ProcessStatus::Exited => Ok(()),
            ProcessStatus::Started => Err(KernelError::InvalidState.into()),
        }
    }
    pub fn region_info(&self, id: u32, index: usize) -> Result<u64, KernelError> {
        let info = self.memory_pools.region_info(index)?;
        match id {
            0 => Ok(info.size),
            1 => Ok(info.free_pages * 0x1000),
            _ => Err(KernelError::InvalidEnumValue),
        }
    }
    pub fn process_ids(&self) -> Vec<u64> {
        self.processes.lock().unwrap().keys().copied().collect()
    }
    pub fn process(&self, id: u64) -> Option<Arc<ProcessIdentity>> {
        self.processes
            .lock()
            .unwrap()
            .get(&id)
            .and_then(Weak::upgrade)
    }
    pub fn request_termination(&self, id: u64) -> Result<(), ProcessError> {
        let process = self.process(id).ok_or(KernelError::InvalidHandle)?;
        let context = match crate::runtime::current::current() {
            Some(caller) => caller.process.owner_retirement_context(),
            None => crate::RetirementContext::native(),
        };
        self.begin_termination_with_context(
            process,
            crate::runtime::TerminationRequest::Caller,
            &context,
        )
    }
}

impl KernelRegistry {
    /// Drops what the ended processes left with the kernel, without
    /// replaying their unfinished kernel cleanup. Retained objects can hold
    /// each other and this registry, so a session calls this at its end,
    /// once no guest or service thread runs; repeating it is harmless.
    pub fn close(&self) {
        // Seal before dropping scopes: their field disposal may retain backing
        // or report faults, and must not recreate the same ownership cycles.
        self.retirement_owner.seal_and_drain_backing();
        let mut identities: Vec<_> = self
            .processes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .filter_map(Weak::upgrade)
            .collect();
        let scopes = std::mem::take(
            &mut *self
                .stopped_teardowns
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        // ProcessRegistry shutdown has already removed these identities from
        // the lookup map. Their pending callers can retain each other.
        identities.extend(scopes.iter().map(|scope| scope.identity.clone()));
        let mut memory_owners = vec![self.memory_retirement_owner.clone()];
        for identity in &identities {
            memory_owners.push(identity.resources.memory.retirement_owner());
            memory_owners.push(identity.resources.memory.2.clone());
        }
        for scope in &scopes {
            memory_owners.push(scope.resources_memory_owner());
            memory_owners.push(scope.fallback_memory_owner());
        }
        for owner in &memory_owners {
            owner.retirement_owner().seal_and_drain_backing();
            owner.seal_and_drain();
        }
        for identity in identities {
            // A failed memory destructor retains its creator. The cached halt
            // can therefore retain this identity itself; final native disposal
            // drops that cache without replaying the failed kernel cleanup.
            let halt = identity
                .retained_halt
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            drop(halt);
        }
        drop(scopes);
    }
}

impl Drop for KernelRegistry {
    fn drop(&mut self) {
        self.close();
    }
}

/// The processes a registry created that something still holds.
#[derive(Default)]
struct CreatedProcesses(Mutex<Vec<Weak<ProcessIdentity>>>);
impl CreatedProcesses {
    fn push(&self, identity: &Arc<ProcessIdentity>) {
        let mut created = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        created.retain(|process| process.strong_count() != 0);
        created.push(Arc::downgrade(identity));
    }
    fn names(&self) -> Vec<String> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter_map(Weak::upgrade)
            .map(|process| {
                let name = String::from_utf8_lossy(&process.metadata.name);
                format!("{} {name}", process.id)
            })
            .collect()
    }
}

/// Gives guest memory that something holds past its session back to the
/// system. Memory nothing holds is already free.
///
/// Dropping it leaves the memory to its holders, so a path that cannot tell
/// whether a thread or the GPU uses the memory frees nothing.
pub struct GuestMemoryRelease {
    memory: jinnxd_memory::WeakSharedMemory,
    processes: Arc<CreatedProcesses>,
}
impl GuestMemoryRelease {
    /// Frees the pages if something still holds the memory, and reports the
    /// holders as an error.
    ///
    /// The session's owner calls it once no guest or service thread runs and
    /// the GPU has completed its work on the memory. A holder that is left
    /// can only be idle: its mappings stay valid and read zero. A GPU import
    /// keeps the pages it pinned until it ends. Windows can only report the
    /// holders.
    pub fn release(self) {
        let references = self.memory.references();
        if references == 0 {
            return;
        }
        let released = match self.memory.release() {
            Ok(()) => "its pages were freed, except those a GPU import holds".to_owned(),
            Err(error) => format!("its pages stay allocated: {error}"),
        };
        log::error!(
            target: "Kernel",
            "Guest memory outlives its session: {references} references remain, live processes {:?}; {released}",
            self.processes.names()
        );
    }
    /// Leaves memory that something still holds to its holders, because the
    /// GPU may use it, and logs `reason`.
    pub fn leave_to_gpu(self, reason: &dyn std::fmt::Display) {
        if self.memory.references() != 0 {
            log::error!(
                target: "Kernel",
                "Guest memory stays allocated, because the GPU may still use it: {reason}"
            );
        }
    }
}

/// Owns registered execution owners and their shared admission and scheduler state.
pub struct ProcessRegistry {
    pub kernel: Arc<KernelRegistry>,
    processes: BTreeMap<u64, crate::ProcessExecutionOwner>,
    hosted_processes: BTreeMap<u64, crate::ProcessExecutionOwner>,
    hosted_callbacks: BTreeMap<u64, hosted::CallbackState>,
    next_process_id: u64,
    next_thread_id: Arc<AtomicU64>,
    kernel_memory: Option<crate::ResourceReservation>,
}
impl ProcessRegistry {
    pub fn configured(
        configuration: KernelMemoryConfiguration,
        platform: crate::GuestPlatform,
    ) -> Result<Self, ProcessError> {
        let memory_pools = crate::MemoryPools::with_remote(
            configuration.regions()?,
            configuration.remote_region(),
        )?;
        let scheduler =
            crate::SchedulerLock::new(Scheduler::realtime(platform).map_err(ProcessError::Host)?);
        let resource_limit = Arc::new(ResourceLimit::new(scheduler.wake()));
        resource_limit.set_limit(
            Resource::Memory,
            i64::try_from(configuration.dram_bytes()).map_err(|_| ProcessError::InvalidConfig)?,
        )?;
        resource_limit.set_limit(Resource::Thread, 800)?;
        resource_limit.set_limit(Resource::Event, 700)?;
        resource_limit.set_limit(Resource::TransferMemory, 200)?;
        resource_limit.set_limit(Resource::Session, 900)?;
        let kernel_memory = resource_limit.reserve(Resource::Memory, 0x60000)?;
        let retirement_owner = crate::KernelRetirementOwner::new();
        let memory_retirement_owner =
            crate::MemoryRetirementOwner::with_retirement_owner(retirement_owner.clone());
        let boot_memory = Arc::new(crate::BootSharedMemory::new(
            &memory_pools,
            &memory_retirement_owner,
        )?);
        Ok(Self {
            kernel: Arc::new(KernelRegistry {
                boot_memory,
                context_ids: crate::KernelContextIds::new(),
                memory_retirement_owner,
                retirement_owner,
                resource_limit,
                memory_pools,
                small_memory_blocks: crate::MemoryBlockSlab::new(0x2710),
                large_memory_blocks: crate::MemoryBlockSlab::new(0x4e20),
                scheduler,
                named_ports: Arc::new(crate::ipc::NamedPorts::new()),
                processes: Mutex::new(BTreeMap::new()),
                created_processes: Arc::default(),
                stopped_teardowns: Mutex::new(Vec::new()),
                privileged_process_ids: 1..=8,
                guest_counter: RwLock::new(None),
            }),
            processes: BTreeMap::new(),
            hosted_processes: BTreeMap::new(),
            hosted_callbacks: BTreeMap::new(),
            next_process_id: 0x51,
            next_thread_id: Arc::new(AtomicU64::new(0)),
            kernel_memory: Some(kernel_memory),
        })
    }
    pub fn process(&self, id: u64) -> Option<Arc<Process>> {
        self.processes
            .get(&id)
            .map(crate::ProcessExecutionOwner::backing)
    }
    pub fn guest_processes(&self) -> Vec<Arc<Process>> {
        self.processes
            .values()
            .map(crate::ProcessExecutionOwner::backing)
            .chain(
                self.hosted_processes
                    .values()
                    .map(crate::ProcessExecutionOwner::backing)
                    .filter(|process| process.cpu_engine().is_some()),
            )
            .collect()
    }

    /// Resource admission precedes PID allocation; later failures consume the PID.
    pub fn create_application(
        &mut self,
        input: crate::ProcessMemoryInput,
        mut config: ProcessConfig,
    ) -> Result<u64, ProcessError> {
        let limit = Arc::new(ResourceLimit::new(self.kernel.scheduler.wake()));
        let capacity = self
            .kernel
            .memory_pools
            .region_info(crate::MemoryRegion::Application as usize)?
            .size;
        limit.set_limit(
            Resource::Memory,
            i64::try_from(capacity).map_err(|_| ProcessError::InvalidConfig)?,
        )?;
        limit.set_limit(Resource::Thread, 608)?;
        limit.set_limit(Resource::Event, 700)?;
        limit.set_limit(Resource::TransferMemory, 128)?;
        limit.set_limit(Resource::Session, 894)?;
        let charge = Process::reserve_image(&input, &limit)?;
        let id = self.next_process_id;
        self.next_process_id = self.next_process_id.wrapping_add(1);
        config.process_id = id;
        config.memory_limit = capacity;
        config.thread_limit = 608;
        config.tls_page_limit = u32::MAX;
        let process = Process::new_from_input(
            input,
            config,
            limit,
            self.kernel.clone(),
            self.next_thread_id.clone(),
            charge,
        )?;
        self.processes.insert(id, process);
        Ok(id)
    }

    pub fn remove(&mut self, id: u64) -> Option<crate::ProcessExecutionOwner> {
        self.processes.remove(&id)
    }
    /// Extract lifecycle ownership; cancel and join only after releasing the registry guard.
    pub fn detach_all(&mut self) -> RegistryTeardown {
        let mut processes: Vec<_> = std::mem::take(&mut self.processes).into_values().collect();
        processes.extend(std::mem::take(&mut self.hosted_processes).into_values());
        self.kernel.processes.lock().unwrap().clear();
        RegistryTeardown {
            processes,
            _kernel_memory: self.kernel_memory.take(),
        }
    }
}

pub struct RegistryTeardown {
    pub processes: Vec<crate::ProcessExecutionOwner>,
    _kernel_memory: Option<crate::ResourceReservation>,
}
impl RegistryTeardown {
    pub fn shutdown(&self) -> Result<(), ProcessError> {
        let mut failure = None;
        for process in &self.processes {
            if let Err(error) = process.shutdown()
                && failure.is_none()
            {
                failure = Some(error);
            }
        }
        failure.map_or(Ok(()), Err)
    }
}
impl Drop for ProcessRegistry {
    fn drop(&mut self) {
        // Final registry disposal is exclusive; shared callers use detach_all.
        drop(self.detach_all());
    }
}

#[cfg(test)]
mod routing_tests {
    use super::*;
    #[test]
    fn detached_owner_cannot_shutdown_replacement_with_wrapped_pid() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        let prepared =
            || crate::runtime::tests::prepared_instructions(7, 0x1000, 44, 2, &[], &[0x14000000]);
        let config = crate::runtime::tests::config();
        let id = registry.create_application(prepared(), config).unwrap();
        let process = registry.process(id).unwrap();
        process.set_execution_paused(true).unwrap();
        process.start().unwrap();
        let original = registry.remove(id).unwrap();
        // Reach wrapping without unrelated creations; use the actual loader.
        registry.next_process_id = id;
        assert_eq!(registry.create_application(prepared(), config).unwrap(), id);
        let replacement = registry.process(id).unwrap();
        assert!(!Arc::ptr_eq(&original.identity(), &replacement.identity()));
        original.shutdown().unwrap();
        assert_eq!(original.status(), ProcessStatus::Exited);
        assert_eq!(replacement.status(), ProcessStatus::Created);
        assert_eq!(
            replacement
                .resources
                .resource_limit
                .values(Resource::Thread)
                .current,
            0
        );
    }
}
