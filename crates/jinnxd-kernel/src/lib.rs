//! Guest process memory, retained kernel resources, and guest IPC endpoints.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(test)]
mod boundary_tests;

mod address_allocation;
mod arbitration;
mod boot_memory;
mod capabilities;
mod context_ids;
mod device_memory;
mod error;
#[cfg(any(test, feature = "fault-injection"))]
pub mod fault;
mod handles;
pub mod ipc;
mod ipc_memory;
mod layout;
mod loading;
mod memory;
mod memory_accounting;
mod memory_blocks;
mod memory_objects;
mod memory_pages;
mod memory_storage;
mod permissions;
mod physical_pools;
mod platform;
mod policy_index;
mod process;
mod random;
mod references;
mod registry;
mod remote_memory;
mod resources;
mod runtime;
mod scheduler;
mod scheduler_lock;
pub mod service_host;
mod svc;
mod synchronization;
mod thread;
mod timer;
mod wake;
pub use arbitration::{AddressWait, ArbitrationType, UserMutex};
pub use boot_memory::BootSharedMemory;
pub use context_ids::KernelContextIds;
pub(crate) use handles::HandleTableLock;
pub use handles::{HandleTable, RetainedObject, SELF_PROCESS_HANDLE, SELF_THREAD_HANDLE};
pub use platform::GuestPlatform;
pub use references::{
    CountedObject, KernelReference, KernelReferences, KernelRetirementFault, KernelRetirementOwner,
    OwnedObject, RetirementCaller, RetirementContext, RetirementResult, release_raw,
};
pub use registry::{
    GuestMemoryRelease, HostedCallback, HostedCallbackResult, KernelMemoryConfiguration,
    KernelRegistry, MemoryArrangement, MemorySize, ProcessRegistry, RegistryTeardown,
    check_hosted_callbacks, join_hosted_callback, shutdown_hosted, spawn_hosted_callback,
};
pub use resources::{Resource, ResourceLimit, ResourceReservation, ResourceValues};
pub use runtime::{
    CpuFaultSnapshot, DebugStop, DebugThreadInfo, GpuReady, HostWait, HostedCallbackGuard,
    HostedRetirementCaller, HostedThread, HostedThreadError, Process, ProcessConfig, ProcessError,
    ProcessExecutionEnvironment, ProcessExecutionOwner, ProcessHalt, ProcessIdentity,
    ProcessNotification, ProcessResources, ProcessStatus, ThreadRetirementError,
    ThreadRetirementFault, ThreadSlot, current_retirement_caller, wait_in_host_function,
    with_user_mutex_in_host_function,
};
pub use scheduler::{
    PRIORITIES, PauseReason, Scheduler, SchedulerError, SchedulingThread, ThreadStatus,
    WaitCompletion, WaitStart,
};
pub use scheduler_lock::{SchedulerGuard, SchedulerLock};
pub use svc::{SvcCall, SvcFault, SvcReply};
pub use synchronization::{ReadableEvent, SyncObject, WritableEvent, event_pair};
pub use thread::{ThreadId, ThreadIdentity};
pub use timer::DEFAULT_TIME_INCREMENT_NS;
pub use wake::SchedulerWake;

pub use capabilities::Capabilities;
pub use device_memory::{DeviceMappingCapture, DeviceMemoryView, ResourceWriter};
pub use error::{KernelError, PreparationError};
pub use layout::{AddressSpaceLayout, AddressSpaceMode};
pub use loading::{ProcessAddressSpace, ProcessMemoryInitialization, ProcessMemoryInput};
pub use memory_blocks::MemoryBlockSlab;
pub use memory_objects::{
    CodeMemory, MemoryObjectInitializationError, MemoryRetirementFault, MemoryRetirementOwner,
    SharedMemory, TransferMemory,
};
pub use memory_pages::MemoryPages;
pub use permissions::{PageInfo, PageState, Permission, attribute};
pub use physical_pools::{MemoryPools, MemoryRegion, MemoryRegionConfig, MemoryRegionInfo};
pub use process::{
    CheckedMemoryView, ModuleInfo, OwnedAccessControl, PreparationLimits, PreparationOptions,
    PreparedProcessMemory, ProcessMetadata, RetainedProcessMemory, WeakProcessMemory,
};

#[cfg(test)]
mod reference_tests;
#[cfg(test)]
mod test_support;

#[expect(
    unsafe_code,
    reason = "host-mapped accesses borrow raw mirror pointers while their memory owner retains the mapping"
)]
mod native_memory;
