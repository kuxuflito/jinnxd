#[path = "common/gal.rs"]
mod gal;

use jinnxd_vulkan::{
    Device, Instance,
    gal::{BufferAccess, BufferRange},
};

#[test]
#[ignore = "requires native Vulkan buffers and Khronos validation"]
fn foreign_reads_return_device_buffer_contents() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let native = gal::Native::new(device, queue);
    let a = native
        .renderer
        .create_buffer(32, BufferAccess::DEVICE_MEMORY)
        .unwrap();
    let b = native
        .renderer
        .create_buffer(64, BufferAccess::DEVICE_MEMORY)
        .unwrap();
    for (buffer, size, value) in [(&a, 32, 0x12345678u32), (&b, 64, 0x90abcdef)] {
        native
            .renderer
            .pipeline()
            .clear_buffer(BufferRange::new(*buffer, 0, size), value)
            .unwrap();
    }
    let mut sync = 0;
    gal::wait_for_gpu(&native.renderer, &mut sync);
    let foreign = native.renderer.clone();
    let (first, second) = (a, b);
    // Without host-cached memory, the reads copy through the flush buffer, and
    // the second read needs a larger one than the first.
    let (a_bytes, b_bytes) = std::thread::spawn(move || {
        let mut a_bytes = [0; 32];
        foreign.get_buffer_data(&first, 0, &mut a_bytes).unwrap();
        let mut b_bytes = [0; 64];
        foreign.get_buffer_data(&second, 0, &mut b_bytes).unwrap();
        (a_bytes, b_bytes)
    })
    .join()
    .unwrap();
    assert_eq!(a_bytes[..], 0x12345678u32.to_le_bytes().repeat(8));
    assert_eq!(b_bytes[..], 0x90abcdefu32.to_le_bytes().repeat(16));
    drop((a, b, native));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}
