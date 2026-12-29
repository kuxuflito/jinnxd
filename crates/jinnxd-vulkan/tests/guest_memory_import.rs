//! Guest DRAM imported as a device-address buffer on a real Vulkan driver.
#[path = "common/headless_renderer.rs"]
mod headless;

use headless::NoWindow;
use jinnxd_memory::GuestBacking;
use jinnxd_vulkan::{
    Device, DeviceAddresses, GuestMemoryPages, Instance,
    compute::{CompileLimits, ComputeCompiler},
    gal::BufferRange,
};
use std::sync::Arc;

/// Device and host see the same bytes through imported pages of reserved
/// DRAM, laid out back to back: GPU writes reach the backing once the work
/// completes, and CPU writes reach the GPU.
#[test]
#[ignore = "requires Vulkan device addresses, a guest memory import and Khronos validation"]
fn imported_dram_pages_share_bytes_with_the_backing() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let addresses = device.capabilities().device_addresses;
    let DeviceAddresses::Supported { import } = addresses else {
        panic!("{addresses:?}");
    };
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    let (producer, mut consumer) = headless::renderer(queue, compiler);
    let alignment = import.alignment();
    let backing = GuestBacking::reserve(8 * alignment as usize).unwrap();
    backing.commit(0, 8 * alignment).unwrap();
    // The second range starts one alignment after the first in the import.
    let (first, second) = (alignment, 5 * alignment);
    backing.write(second + 64, &[5; 16]).unwrap();
    let mut ranges = vec![first..first + alignment, second..second + alignment];
    // A host-pointer import takes one range.
    ranges.drain(..ranges.len() - import.max_ranges().min(2));
    let at = (ranges.len() as u64 - 1) * alignment;
    let pages = GuestMemoryPages::new(&backing, ranges, import).unwrap();
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            // As the GPU thread, readbacks follow the commands this thread sent.
            producer.bind_gpu_thread();
            let imported = producer
                .import_guest_memory(pages, jinnxd_vulkan::GuestMemoryUse::Addresses)
                .unwrap();
            assert_ne!(imported.device_address, 0);
            assert_eq!(
                producer.buffer_device_address(&imported.buffer).unwrap(),
                imported.device_address
            );
            let mut read = [0; 16];
            producer
                .get_buffer_data(&imported.buffer, at + 64, &mut read)
                .unwrap();
            assert_eq!(read, [5; 16]);
            producer
                .pipeline()
                .clear_buffer(
                    BufferRange::new(*imported.buffer, at as i32 + 32, 16),
                    0x0707_0707,
                )
                .unwrap();
            // The flush submits the clear, whose completion the readback
            // waits for.
            producer.flush().unwrap();
            producer
                .get_buffer_data(&imported.buffer, at + 32, &mut read)
                .unwrap();
            assert_eq!(read, [7; 16]);
            let mut host = [0; 16];
            backing.read(second + 32, &mut host).unwrap();
            assert_eq!(host, [7; 16]);
            drop(imported);
            producer.close();
        });
        while !worker.is_finished() {
            consumer.poll(&mut NoWindow).unwrap();
        }
        worker.join().unwrap();
    });
    while consumer.poll(&mut NoWindow).unwrap() {}
    drop((consumer, producer, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}
