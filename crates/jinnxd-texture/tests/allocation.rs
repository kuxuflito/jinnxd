mod common;
use jinnxd_texture::{
    AstcFormat, BcFormat, Etc2Format, LayoutError, MemoryLayout, PackedConversion,
    TextureDescriptor, TextureExtent, TextureLayout, encode_bc7,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static FAILING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static ALLOCATED_BYTES: Cell<usize> = const { Cell::new(0) };
    static FREED_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct Allocator;
#[global_allocator]
static ALLOCATOR: Allocator = Allocator;

unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if FAILING.get() {
            return std::ptr::null_mut();
        }
        let pointer = unsafe { System.alloc(layout) };
        if TRACKING.get() && !pointer.is_null() {
            ALLOCATIONS.set(ALLOCATIONS.get() + 1);
            ALLOCATED_BYTES.set(ALLOCATED_BYTES.get() + layout.size());
        }
        pointer
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        if TRACKING.get() {
            FREED_BYTES.set(FREED_BYTES.get() + layout.size());
        }
        // Forward the pointer and matching layout supplied by GlobalAlloc.
        unsafe { System.dealloc(pointer, layout) }
    }
}

fn descriptor() -> TextureDescriptor {
    TextureDescriptor {
        width: 17,
        height: 9,
        depth: 1,
        levels: 1,
        layers: 1,
        block_width: 1,
        block_height: 1,
        bytes_per_block: 12,
        memory_layout: MemoryLayout::BlockLinear {
            gob_blocks_y: 1,
            gob_blocks_z: 1,
            gob_blocks_x: 1,
            layer_stride: 0,
            gob: jinnxd_texture::GobArrangement::Tegra,
        },
    }
}

#[test]
fn transfers_reuse_buffers_and_release_layout_metadata() {
    let mut guest = [0; 4096];
    let mut host = [0; 17 * 12 * 9];
    ALLOCATIONS.set(0);
    ALLOCATED_BYTES.set(0);
    FREED_BYTES.set(0);
    TRACKING.set(true);
    let layout = TextureLayout::new(descriptor()).unwrap();
    let construction = ALLOCATIONS.get();
    for _ in 0..100 {
        layout.linearize(&guest, &mut host).unwrap();
        layout.swizzle(&host, &mut guest).unwrap();
        layout
            .linearize_slice(0, 0, 0, 0, &guest, &mut host)
            .unwrap();
        layout.swizzle_slice(0, 0, 0, 0, &host, &mut guest).unwrap();
    }
    let after_transfers = ALLOCATIONS.get();
    drop(layout);
    TRACKING.set(false);
    assert_eq!(after_transfers, construction, "transfer allocated storage");
    assert!(ALLOCATED_BYTES.get() > 0);
    assert!(ALLOCATED_BYTES.get() <= 32 * std::mem::size_of::<jinnxd_texture::MipLayout>());
    assert_eq!(
        ALLOCATED_BYTES.get(),
        FREED_BYTES.get(),
        "layout leaked metadata"
    );
}

#[test]
fn metadata_allocation_failure_allows_retry() {
    FAILING.set(true);
    let result = TextureLayout::new(descriptor());
    FAILING.set(false);
    assert_eq!(result.unwrap_err(), LayoutError::AllocationFailed);
    assert!(TextureLayout::new(descriptor()).is_ok());
}

#[test]
fn bc_decoding_allocates_only_the_returned_output() {
    let extent = TextureExtent {
        width: 17,
        height: 9,
        depth: 1,
        levels: 3,
        layers: 2,
    };
    for format in [
        BcFormat::Bc1,
        BcFormat::Bc3,
        BcFormat::Bc5 { signed: true },
        BcFormat::Bc6h { signed: true },
        BcFormat::Bc7,
    ] {
        let input = vec![0x5a; common::linear_bytes(extent, [4, 4], format.block_bytes() as u32)];
        let size = format.decode(extent, &input).unwrap().len();
        let mut output = vec![0; size];
        ALLOCATIONS.set(0);
        ALLOCATED_BYTES.set(0);
        TRACKING.set(true);
        format.decode_into(extent, &input, &mut output).unwrap();
        let into_allocations = ALLOCATIONS.get();
        let decoded = format.decode(extent, &input).unwrap();
        TRACKING.set(false);
        assert_eq!(into_allocations, 0, "{format:?}: decode_into allocated");
        assert_eq!(ALLOCATIONS.get(), 1, "{format:?}: decode allocations");
        assert_eq!(ALLOCATED_BYTES.get(), size, "{format:?}: decode bytes");
        assert_eq!(decoded, output, "{format:?}");

        FAILING.set(true);
        let result = format.decode(extent, &input);
        FAILING.set(false);
        assert_eq!(result, Err(LayoutError::AllocationFailed), "{format:?}");
    }
}

#[test]
fn astc_decoding_allocates_only_the_returned_output() {
    let extent = TextureExtent {
        width: 17,
        height: 9,
        depth: 3,
        levels: 3,
        layers: 1,
    };
    let format = AstcFormat::new(6, 5).unwrap();
    // Two-partition blocks whose endpoints and weights come from the filler bytes.
    let input: Vec<u8> = [0x42, 0x0d, 0x5a, 0xa5]
        .into_iter()
        .cycle()
        .take(common::linear_bytes(
            extent,
            [format.block_width(), format.block_height()],
            16,
        ))
        .collect();
    let size = format.decode(extent, &input).unwrap().0.len();
    let mut output = vec![0; size];
    ALLOCATIONS.set(0);
    ALLOCATED_BYTES.set(0);
    TRACKING.set(true);
    let rejected = format.decode_into(extent, &input, &mut output).unwrap();
    let into_allocations = ALLOCATIONS.get();
    let decoded = format.decode(extent, &input).unwrap();
    TRACKING.set(false);
    assert_eq!(into_allocations, 0, "decode_into allocated");
    assert_eq!(ALLOCATIONS.get(), 1, "decode allocations");
    assert_eq!(ALLOCATED_BYTES.get(), size, "decode bytes");
    assert_eq!(decoded, (output, rejected));

    FAILING.set(true);
    let result = format.decode(extent, &input);
    FAILING.set(false);
    assert_eq!(result, Err(LayoutError::AllocationFailed));
}

#[test]
fn host_conversions_reuse_buffers_and_retry_allocations() {
    let extent = TextureExtent {
        width: 5,
        height: 6,
        depth: 3,
        levels: 2,
        layers: 1,
    };
    for format in [Etc2Format::Rgb, Etc2Format::Rgba, Etc2Format::PunchThrough] {
        let input = vec![0x5a; common::linear_bytes(extent, [4, 4], format.block_bytes() as u32)];
        let mut output = vec![0; format.decode(extent, &input).unwrap().len()];
        ALLOCATIONS.set(0);
        TRACKING.set(true);
        format.decode_into(extent, &input, &mut output).unwrap();
        let borrowed = ALLOCATIONS.get();
        let decoded = format.decode(extent, &input).unwrap();
        TRACKING.set(false);
        assert_eq!(borrowed, 0);
        assert_eq!(ALLOCATIONS.get(), 1);
        assert_eq!(decoded, output);
        FAILING.set(true);
        let result = format.decode(extent, &input);
        FAILING.set(false);
        assert_eq!(result, Err(LayoutError::AllocationFailed));
        assert_eq!(format.decode(extent, &input).unwrap(), output);
    }
    let conversion = PackedConversion::A1B5G5R5ToRgba8;
    let input = [0x5a; 48];
    let mut output = [0; 96];
    ALLOCATIONS.set(0);
    TRACKING.set(true);
    conversion.convert_into(&input, 5, &mut output).unwrap();
    let borrowed = ALLOCATIONS.get();
    let converted = conversion.convert(&input, 5).unwrap();
    TRACKING.set(false);
    assert_eq!(borrowed, 0);
    assert_eq!(ALLOCATIONS.get(), 1);
    assert_eq!(converted, output);
    FAILING.set(true);
    let result = conversion.convert(&input, 5);
    FAILING.set(false);
    assert_eq!(result, Err(LayoutError::AllocationFailed));
    assert_eq!(conversion.convert(&input, 5).unwrap(), output);

    let input = vec![0x5a; common::linear_bytes(extent, [1, 1], 4)];
    let output = encode_bc7(extent, &input).unwrap();
    FAILING.set(true);
    let result = encode_bc7(extent, &input);
    FAILING.set(false);
    assert_eq!(result, Err(LayoutError::AllocationFailed));
    assert_eq!(encode_bc7(extent, &input).unwrap(), output);
}
