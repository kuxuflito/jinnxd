use jinnxd_audio::{AdpcmContext, decode_adpcm, decode_pcm_float, decode_pcm16};
use jinnxd_audio::{ResampleQuality, resample};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

#[test]
fn repeated_resampling_reuses_storage_without_allocation() {
    let input = [123i16; 64];
    let mut output = [0.0f32; 16];
    ALLOCATIONS.set(0);
    COUNTING.set(true);
    for _ in 0..1000 {
        for quality in [
            ResampleQuality::Default,
            ResampleQuality::High,
            ResampleQuality::Low,
        ] {
            resample(&input, &mut output, 1.25, &mut 0.25, quality).unwrap();
        }
    }
    COUNTING.set(false);
    assert_eq!(ALLOCATIONS.get(), 0);
}
struct CountingAllocator;
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.get() {
            ALLOCATIONS.set(ALLOCATIONS.get() + 1);
        }
        // Forward the unchanged allocation request to the system allocator.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // GlobalAlloc supplies the pointer and layout from the matching allocation.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn repeated_decodes_reuse_storage_without_allocation() {
    let mut context = AdpcmContext::default();
    let mut output = [0; 28];
    let adpcm = [0; 16];
    let pcm = [0; 28 * 2 * 4];
    COUNTING.set(true);
    for _ in 0..1000 {
        decode_adpcm(&adpcm, 0..28, &[0; 16], &mut context, &mut output).unwrap();
        decode_pcm16(&pcm, 0..28, 1, 2, &mut output).unwrap();
        decode_pcm_float(&pcm, 0..28, 1, 2, &mut output).unwrap();
    }
    COUNTING.set(false);
    assert_eq!(ALLOCATIONS.get(), 0);
    assert_eq!(output, [0; 28]);
}
