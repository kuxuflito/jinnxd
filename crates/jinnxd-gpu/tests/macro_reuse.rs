use jinnxd_gpu::{MacroDevice, MacroEngine, MacroError};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

struct CountingAllocator;
thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static ALLOCATED_BYTES: Cell<usize> = const { Cell::new(0) };
}
fn record_allocation(size: usize) {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        let _ = ALLOCATED_BYTES.try_with(|count| count.set(count.get() + size));
    }
}
// Forward every allocation with its original layout to the system allocator;
// only the current test thread's warmed execution interval is counted.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_allocation(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record_allocation(size);
        unsafe { System.realloc(pointer, layout, size) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[derive(Default)]
struct Device {
    writes: u32,
    sum: u32,
}
impl MacroDevice for Device {
    type Error = MacroError;
    fn read(&mut self, _: u32) -> Result<u32, Self::Error> {
        Ok(0)
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), Self::Error> {
        assert_eq!(offset, 0x180);
        self.writes += 1;
        self.sum += value;
        Ok(())
    }
}
fn imm(assignment: u32, dst: u32, src: u32, value: i32) -> u32 {
    1 | assignment << 4 | dst << 8 | src << 11 | (value as u32) << 14
}

#[test]
fn warmed_interpreter_reuses_execution_storage() {
    warmed_executor(false);
}
#[test]
fn warmed_native_jit_reuses_executable_and_execution_storage() {
    warmed_executor(true);
}
fn warmed_executor(jit: bool) {
    let mut engine = MacroEngine::new(jinnxd_gpu::GpuArchitecture::Maxwell);
    engine.set_hle_enabled(false, false);
    engine.set_jit_enabled(jit);
    engine.write_upload(0x114, 0).unwrap();
    for word in [
        imm(2, 0, 0, 0x1060),
        imm(0, 2, 0, 0),
        imm(4, 0, 2, 0) | 0x80,
        imm(1, 0, 0, 0),
        0,
    ] {
        engine.write_upload(0x118, word).unwrap();
    }
    engine.write_upload(0x11c, 0).unwrap();
    engine.write_upload(0x120, 0).unwrap();
    let mut device = Device::default();
    // Select the interpreter, initialize execution storage and warm its FIFO.
    engine.start(0, 0).unwrap();
    engine.argument(0, 0x1000, 0).unwrap();
    engine.execute(0, &mut device).unwrap();
    ALLOCATIONS.set(0);
    COUNTING.set(true);
    for value in 1..=64 {
        engine.start(0, 0).unwrap();
        engine.argument(0, 0x1000, value).unwrap();
        engine.execute(0, &mut device).unwrap();
    }
    COUNTING.set(false);
    let allocations = ALLOCATIONS.get();
    assert_eq!((device.writes, device.sum), (65, 64 * 65 / 2));
    assert_eq!(allocations, 0, "warmed executor execution allocated");
}

// Compilation stops at the exit and required delay, ignoring unused RAM
// behind it. Compare real scratch allocations for identical emitted work,
// with no arbitrary compiler-memory limit imposed on valid larger programs.
#[test]
fn native_compile_allocates_only_for_emitted_prefix() {
    fn compile_at(start: u32) -> (usize, u32, u32) {
        let mut engine = MacroEngine::new(jinnxd_gpu::GpuArchitecture::Maxwell);
        engine.set_hle_enabled(false, false);
        engine.write_upload(0x114, start).unwrap();
        for word in [imm(2, 0, 0, 0x60) | 0x80, imm(4, 0, 0, 17)] {
            engine.write_upload(0x118, word).unwrap();
        }
        engine.write_upload(0x11c, 0).unwrap();
        engine.write_upload(0x120, start).unwrap();
        engine.start(0, 0).unwrap();
        let mut device = Device::default();
        ALLOCATED_BYTES.set(0);
        COUNTING.set(true);
        let status = engine.execute(0, &mut device);
        COUNTING.set(false);
        assert_eq!(status, Ok(()));
        (ALLOCATED_BYTES.get(), device.writes, device.sum)
    }
    let short = compile_at(65534);
    let long = compile_at(0);
    assert_eq!((short.1, short.2), (1, 17));
    assert_eq!((long.1, long.2), (1, 17));
    eprintln!(
        "first native compile Rust allocation bytes: RAM0={}, RAM65534={}",
        long.0, short.0
    );
    assert_eq!(
        long.0, short.0,
        "unused RAM suffix expanded compiler scratch allocations"
    );
}
