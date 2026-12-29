//! The unit tests' global allocator, which can fail an allocation on demand.
#[path = "../tests/common/allocations.rs"]
// The test allocator forwards unchanged layouts and ownership to System.
#[expect(
    unsafe_code,
    reason = "the test allocator forwards allocation layouts and ownership to System"
)]
mod allocations;
#[global_allocator]
static ALLOCATOR: allocations::Allocator = allocations::Allocator;

/// The next allocation on this thread fails, as a host allocation failure.
pub(crate) fn fail_next_allocation() {
    allocations::fail_next();
}
