use jinnxd_memory as memory_api;
#[path = "support/native_bytes.rs"]
mod native_bytes;
#[path = "support/native_memory.rs"]
mod native_memory;
use native_memory::NativeMemory;
#[path = "../../jinnxd-memory/tests/support/region_queries.rs"]
mod region_queries;
use jinnxd_memory::{GuestBacking, HostMemoryLayout, MemoryTracker};
use region_queries::RegionQueries;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

struct CountingAllocator;
static COUNT: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
// SAFETY: ownership/layouts are delegated unchanged to System.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if COUNT.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(pointer, layout, size) }
    }
}
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn same_pc_fault_notifies_and_warmed_access_does_not_allocate() {
    let page = HostMemoryLayout::query().page_size;
    let backing = GuestBacking::new(page).unwrap();
    let mut space = native_memory::space(backing, page).unwrap();
    space.map(0, 0, page as u64).unwrap();
    let owner = Arc::new(Mutex::new(space));
    let tracker = MemoryTracker::new(0, page as u64).unwrap();
    tracker.notify_map(0, page as u64).unwrap();
    let handle = tracker
        .begin_tracking(0, page as u64, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    // SAFETY: the fixture retains both guarded views and publishes every mapping transition.
    let mapping = unsafe { NativeMemory::register(tracker, owner) }.unwrap();
    handle.modified_ranges().unwrap();
    // First write enters the actual OS fault handler on a read-only tracked page.
    // SAFETY: the retained registered byte resolves tracking without lending a Rust reference.
    unsafe {
        mapping.write_native_byte(7, 73).unwrap();
    }
    assert!(handle.dirty());
    COUNT.store(true, Ordering::SeqCst);
    for value in 0..1000u16 {
        // SAFETY: the retained registered byte has one accessor and no Rust byte references.
        unsafe {
            mapping.write_native_byte(7, value as u8).unwrap();
            assert_eq!(mapping.read_native_byte(7).unwrap(), value as u8);
        }
    }
    COUNT.store(false, Ordering::SeqCst);
    assert_eq!(ALLOCATIONS.load(Ordering::Relaxed), 0);
    assert_eq!(handle.modified_ranges().unwrap().len(), 1);
    // SAFETY: the retained registration resolves the reprotected byte on this thread.
    unsafe {
        mapping.write_native_byte(7, 91).unwrap();
    }
    // SAFETY: the completed native store and this load share the retained registered byte.
    assert_eq!(unsafe { mapping.read_native_byte(7).unwrap() }, 91);
    assert_eq!(handle.modified_ranges().unwrap().len(), 1);
}
