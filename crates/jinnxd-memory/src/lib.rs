#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(target_os = "windows")]
mod partial_unmap;
#[cfg(target_os = "windows")]
mod view_spans;

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[expect(
    unsafe_code,
    reason = "native shared mappings require OS calls and owned raw views"
)]
mod shared;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use shared::{
    Access, FixedMemory, HostMemoryLayout, SharedMemory, SharedView, WeakSharedMemory,
};

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[expect(
    unsafe_code,
    reason = "native reservations require OS calls and raw mapping addresses"
)]
mod reserved;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use reserved::{Protection, ReservedMemory};

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[expect(
    unsafe_code,
    reason = "guest byte copies and atomics operate on validated raw addresses"
)]
pub mod copy;

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[expect(
    unsafe_code,
    reason = "guest backing accesses operate on retained native mappings"
)]
mod dram;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use dram::GuestBacking;

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[expect(
    unsafe_code,
    reason = "composed views are shared once mapped and never changed"
)]
mod composed;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use composed::ComposedPages;

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[expect(
    unsafe_code,
    reason = "guest views copy through retained mappings and publish shared raw addresses"
)]
mod guest;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use guest::{AccessFailure, GuestAddressSpace, GuestMemoryError, GuestPhysicalSegment};

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod access;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use access::{AccessKind, GuestMemory, log_invalid_access, validate_atomic_access};

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[expect(
    unsafe_code,
    reason = "tracking publishes atomic bitmap bindings and protects native pages"
)]
mod tracking;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub use tracking::{
    AccessEvent, ActionHold, DirtyNotices, DirtySignal, FallibleRegionSignal,
    HOST_DRIVER_BUFFER_RESOURCE, HOST_DRIVER_IMAGE_RESOURCE, MemoryMonitor, MemoryMonitorGuard,
    MemoryTracker, MultiRegionHandle, MultiRegionQuery, PreciseQuery, PreciseRegionSignal,
    PreciseRegistration, RegionFlags, RegionHandle, RegionQuery, RegionSignal, RegionTarget,
    ResourceRegistration, ResourceTrackingOwner, UnflushedQuery, UnsavedWrites, UnsavedWritesBelow,
    UntrackedMemory, WATCH_RESOURCE, WriteAddresses, WrittenRuns,
};

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[expect(
    unsafe_code,
    reason = "fault handlers inspect native contexts and access registered raw mappings"
)]
mod fault;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub use fault::{
    FaultMapping, FaultRange, GuestMemoryScope, NativeCodeRange, NativeFailureScope,
    NativeMemoryAccess, NativeMemoryView, NoticeTables, native_landings_available,
};

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[expect(
    unsafe_code,
    reason = "fault-driven sparse pages publish and access native mapping pointers"
)]
mod sparse;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub use sparse::SparseMemoryBlock;

mod range;
pub use range::{
    EMPTY, INVALID_ADDRESS, MemoryRange, MultiRange, MultiRangeItem, MultiRangeList,
    NonOverlappingRange, NonOverlappingRangeList,
};

mod host_limits;
pub use host_limits::{RECOMMENDED_MAX_MAP_COUNT, max_map_count};

/// Guest page geometry; host mapping granularity must be queried separately.
pub const PAGE_BITS: u32 = 12;
pub const PAGE_SIZE: u64 = 1 << PAGE_BITS;
pub const PAGE_MASK: u64 = PAGE_SIZE - 1;

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[expect(
    unsafe_code,
    reason = "address table traversal dereferences retained atomic page pointers"
)]
mod table;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use table::{AddressTable, AddressTableLevel};

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod allocation;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use allocation::{BackingPool, SharedAllocation};

#[cfg(test)]
#[path = "../tests/support/fail_allocation.rs"]
#[expect(
    unsafe_code,
    reason = "the test allocator implements GlobalAlloc and delegates to System"
)]
mod fail_allocation;
#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: fail_allocation::Allocator = fail_allocation::Allocator;
