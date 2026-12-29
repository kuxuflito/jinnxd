//! Per-thread requested live-allocation measurements for bounded content readers.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};
struct Allocator;
thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static LIVE: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
    static TOTAL: Cell<usize> = const { Cell::new(0) };
}
fn allocated(size: usize) {
    if TRACK.try_with(Cell::get).unwrap_or(false) {
        LIVE.with(|live| {
            let next = live.get() + size;
            live.set(next);
            PEAK.with(|p| p.set(p.get().max(next)));
        });
        TOTAL.with(|v| v.set(v.get() + size));
    }
}
fn freed(size: usize) {
    if TRACK.try_with(Cell::get).unwrap_or(false) {
        LIVE.with(|v| v.set(v.get().saturating_sub(size)));
    }
}
// Allocation/deallocation still use System with exactly the original layouts.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        allocated(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        allocated(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        freed(layout.size());
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        freed(layout.size());
        allocated(size);
        unsafe { System.realloc(pointer, layout, size) }
    }
}
#[global_allocator]
static ALLOCATOR: Allocator = Allocator;
pub fn measure<T>(operation: impl FnOnce() -> T) -> (T, usize, usize) {
    LIVE.with(|v| v.set(0));
    PEAK.with(|v| v.set(0));
    TOTAL.with(|v| v.set(0));
    TRACK.with(|v| v.set(true));
    let result = operation();
    TRACK.with(|v| v.set(false));
    (result, PEAK.with(Cell::get), TOTAL.with(Cell::get))
}
