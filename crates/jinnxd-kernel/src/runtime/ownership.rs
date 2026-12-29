use crate::{
    AddressSpaceLayout, Capabilities, ProcessMetadata, ProcessStatus, ResourceLimit,
    RetainedProcessMemory, synchronization::SyncObject,
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, Ordering},
    },
};

pub(crate) struct ThreadLocals {
    pub pages: BTreeMap<u64, u8>,
    /// Physical memory of each page in `pages`.
    pub frames: BTreeMap<u64, TlsFrame>,
    pub threads: BTreeMap<crate::thread::ThreadId, u64>,
    pub page_limit: u32,
}

/// Physical memory of a thread's TLS slot. The kernel reads the user-disable count and sets and
/// clears the pin flag through it while it holds the registry, process or scheduler lock, where it
/// must not wait for the process memory lock or run a tracking callback, as an access through the
/// process's tracked virtual memory could. A device that cached a guest TLS page would miss these
/// writes, and a pending GPU flush of a TLS page would later overwrite them; GPUs do not write TLS,
/// so both cases are theoretical.
#[derive(Clone)]
pub(crate) struct TlsFrame {
    backing: jinnxd_memory::GuestBacking,
    offset: u64,
}
impl TlsFrame {
    /// The frame of a mapped kernel-owned TLS page.
    pub(crate) fn resolve(
        memory: &RetainedProcessMemory,
        page: u64,
    ) -> Result<Self, crate::PreparationError> {
        let segment = memory
            .lock()
            .memory
            .resolve_contiguous(page, 0x1000)
            .ok_or(crate::KernelError::InvalidMemoryState)?;
        Ok(Self {
            backing: segment.backing().clone(),
            offset: segment.offset(),
        })
    }
    fn at(&self, offset: u64) -> Self {
        Self {
            backing: self.backing.clone(),
            offset: self.offset + offset,
        }
    }
    pub(crate) fn read(
        &self,
        offset: u64,
        output: &mut [u8],
    ) -> Result<(), jinnxd_memory::GuestMemoryError> {
        self.backing.read(self.offset + offset, output)
    }
    pub(crate) fn write(
        &self,
        offset: u64,
        input: &[u8],
    ) -> Result<(), jinnxd_memory::GuestMemoryError> {
        self.backing.write(self.offset + offset, input)
    }
    /// Stores the thread's handle in its own TLS slot, as the kernel does when
    /// it adds a new thread to the process's handle table. Newer SDKs read it
    /// to identify the current thread, for example to check a mutex's owner.
    pub(crate) fn write_current_thread_handle(
        &self,
        handle: u32,
    ) -> Result<(), jinnxd_memory::GuestMemoryError> {
        self.write(CURRENT_THREAD_HANDLE, &handle.to_le_bytes())
    }
}

/// Offset of the current thread's handle in a TLS slot.
const CURRENT_THREAD_HANDLE: u64 = 0x110;

/// Retained by process and thread handles without retaining handle tables or threads.
pub struct ProcessResources {
    pub memory: RetainedProcessMemory,
    pub resource_limit: Arc<ResourceLimit>,
    pub(crate) termination_requested: Arc<AtomicBool>,
    pub(crate) thread_count: AtomicI32,
    pub(crate) status: Arc<AtomicU8>,
    pub(crate) tls: Mutex<ThreadLocals>,
}
impl ProcessResources {
    pub(crate) fn release_memory(&self) {
        self.memory.release_process_reservations();
    }
    pub fn thread_count(&self) -> i32 {
        self.thread_count.load(Ordering::Acquire)
    }
    pub(crate) fn decrement_self_termination_count(&self) -> i32 {
        self.thread_count
            .fetch_sub(1, Ordering::AcqRel)
            .wrapping_sub(1)
    }
    pub(crate) fn attach_thread_tls(&self, id: crate::thread::ThreadId, tls: u64) {
        assert!(self.tls.lock().unwrap().threads.insert(id, tls).is_none());
        self.thread_count.fetch_add(1, Ordering::AcqRel);
    }
    pub fn detach_thread(
        &self,
        id: crate::thread::ThreadId,
    ) -> Result<(), crate::PreparationError> {
        self.detach_thread_node(id).map(|_| ())
    }
    pub(crate) fn detach_thread_node(
        &self,
        id: crate::thread::ThreadId,
    ) -> Result<bool, crate::PreparationError> {
        let mut tls = self.tls.lock().unwrap();
        let Some(address) = tls.threads.remove(&id) else {
            return Ok(false);
        };
        Self::free_tls_locked(&self.memory, &mut tls, address)?;
        Ok(true)
    }
    pub(crate) fn finish_thread_retirement(&self) -> bool {
        self.thread_count.fetch_sub(1, Ordering::AcqRel) == 1
    }
    fn free_tls_locked(
        memory: &RetainedProcessMemory,
        tls: &mut ThreadLocals,
        address: u64,
    ) -> Result<(), crate::PreparationError> {
        let page = address & !0xfff;
        let slot = ((address - page) / 0x200) as u8;
        let mask = tls
            .pages
            .get_mut(&page)
            .expect("thread retains allocated TLS page");
        *mask &= !(1 << slot);
        if *mask == 0 {
            tls.pages.remove(&page);
            tls.frames.remove(&page);
            // Freeing the page removes its node but ignores the unmap result; the
            // remaining thread cleanup runs.
            match memory.release_startup(page..page + 0x1000, crate::PageState::ThreadLocal) {
                Ok(()) | Err(crate::PreparationError::Kernel(_)) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
    /// Allocates a 0x200-byte TLS slot, returning its address and frame.
    pub(crate) fn allocate_tls(&self) -> Result<(u64, TlsFrame), crate::PreparationError> {
        let mut tls = self.tls.lock().unwrap();
        if let Some((&page, mask)) = tls.pages.iter_mut().find(|(_, mask)| **mask != 0xff) {
            let slot = (!*mask).trailing_zeros();
            *mask |= 1 << slot;
            let offset = u64::from(slot) * 0x200;
            let frame = tls.frames[&page].at(offset);
            return Ok((page + offset, frame));
        }
        if tls.pages.len() >= tls.page_limit as usize {
            return Err(crate::KernelError::OutOfMemory.into());
        }
        let page = self.memory.allocate_pages(
            self.memory.layout().tls_io.clone(),
            0x1000,
            crate::PageState::ThreadLocal,
            crate::Permission::ReadWrite,
        )?;
        let frame = TlsFrame::resolve(&self.memory, page)?;
        tls.pages.insert(page, 1);
        tls.frames.insert(page, frame.clone());
        Ok((page, frame))
    }
}

pub struct ProcessIdentity {
    pub(crate) execution: std::sync::OnceLock<std::sync::Weak<super::Process>>,
    pub(crate) lifecycle: Mutex<()>,
    pub(crate) references: crate::KernelReferences,
    pub(crate) retirement_owner: std::sync::Weak<crate::KernelRetirementOwner>,
    pub(crate) context_disposed: AtomicBool,
    pub(crate) retained_halt: Mutex<Option<Arc<super::ProcessHalt>>>,
    pub id: u64,
    pub resources: Arc<ProcessResources>,
    pub metadata: Arc<ProcessMetadata>,
    pub layout: AddressSpaceLayout,
    pub capabilities: Capabilities,
    pub image_size: u64,
    pub personal_mm_heap_size: u64,
    pub memory_capacity: u64,
    pub allow_code_memory_for_jit: bool,
    pub exception_tls: u64,
    pub random_entropy: [u64; 4],
    pub(crate) synchronization: crate::synchronization::SourceState,
    pub(crate) signaled: AtomicBool,
    pub(crate) status: Arc<AtomicU8>,
    pub paused: AtomicBool,
    pub memory_usage: AtomicU64,
    pub heap_capacity: AtomicU64,
    pub cpu_time_ns: AtomicU64,
    pub termination_requested: Arc<AtomicBool>,
    /// Wakes this process's drivers when its process-side state changes.
    pub(crate) event: Arc<crate::wake::ProcessEvent>,
}
impl crate::CountedObject for ProcessIdentity {
    fn references(&self) -> &crate::KernelReferences {
        &self.references
    }
    fn retire(
        &self,
        _: &crate::references::RetirementContext,
    ) -> crate::references::RetirementResult {
        self.dispose_context();
        // Context disposal flushes persistent CPU state; it does not
        // stop execution or unwind an in-progress syscall callback.
        Ok(())
    }
    fn retain_retirement_backing(&self, object: Arc<dyn crate::CountedObject>) {
        if let Some(owner) = self.retirement_owner.upgrade() {
            owner.retain_backing(object);
        } else {
            drop(object);
        }
    }
}
impl ProcessIdentity {
    pub fn wait_source(self: &Arc<Self>) -> Arc<SyncObject> {
        self.clone()
    }
    pub(crate) fn dispose_context(&self) {
        self.context_disposed.store(true, Ordering::Release);
        if let Some(process) = self.execution.get().and_then(std::sync::Weak::upgrade) {
            process.close_cpu_persistence();
        }
    }
    pub fn status(&self) -> ProcessStatus {
        match self.status.load(Ordering::Acquire) {
            0 => ProcessStatus::Created,
            1 => ProcessStatus::Started,
            2 => ProcessStatus::Exiting,
            _ => ProcessStatus::Exited,
        }
    }
    pub(crate) fn set_status(&self, status: ProcessStatus) {
        self.synchronization.wake().with_scheduler(|scheduler| {
            let previous = self.status.swap(status as u8, Ordering::AcqRel);
            if previous != status as u8 {
                self.signaled.store(true, Ordering::Release);
                scheduler.signal_object(self);
            }
        });
    }
    pub fn clear_signal(&self) -> Result<(), crate::KernelError> {
        self.synchronization.wake().with_scheduler(|_| {
            if self.status() == ProcessStatus::Exited
                || !self.signaled.swap(false, Ordering::AcqRel)
            {
                return Err(crate::KernelError::InvalidState);
            }
            Ok(())
        })
    }
}

impl crate::synchronization::WaitSource for ProcessIdentity {
    fn source(&self) -> &crate::synchronization::SourceState {
        &self.synchronization
    }
    fn readiness(&self, _scheduler: &crate::Scheduler) -> bool {
        self.signaled.load(Ordering::Acquire)
    }
}

#[derive(Debug)]
pub enum ThreadRetirementError {
    Scheduler(crate::SchedulerError),
    Preparation(crate::PreparationError),
}
pub struct ThreadRetirementFault {
    pub error: ThreadRetirementError,
    pub(crate) _resources: Arc<ProcessResources>,
    pub(crate) charge: Arc<crate::ResourceReservation>,
    pub(crate) owner_reference: Option<crate::KernelReference>,
}
impl std::fmt::Debug for ThreadRetirementFault {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ThreadRetirementFault")
            .field("error", &self.error)
            .field("charge", &self.charge.amount())
            .finish()
    }
}
impl Drop for ThreadRetirementFault {
    fn drop(&mut self) {
        self.charge.detach_charge();
        if let Some(owner) = self.owner_reference.take() {
            owner.abandon();
        }
    }
}
