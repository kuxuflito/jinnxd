#[path = "common/headless_renderer.rs"]
mod headless;

use headless::NoWindow;
use jinnxd_vulkan::{
    Device, Instance,
    compute::{CompileLimits, ComputeCompiler},
    gal::{BufferAccess, GalProducer, RenderLoop},
};
use std::sync::Arc;

fn renderer(instance: &Arc<Instance>) -> (GalProducer, RenderLoop) {
    let (device, queue) = Device::headless(instance).unwrap();
    let compiler = Arc::new(ComputeCompiler::new(device, CompileLimits::default()).unwrap());
    headless::renderer(queue, compiler)
}

/// A renderer resolves and releases IDs only in its own tables, so another
/// renderer's release never reaches the owner's buffer.
#[test]
#[ignore = "requires native Vulkan buffers and Khronos validation"]
fn a_foreign_renderer_release_never_reaches_the_owners_buffer() {
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (owner, mut consumer) = renderer(&instance);
    let buffer = owner.create_buffer(16, BufferAccess::HOST_MEMORY).unwrap();
    owner.set_buffer_data(buffer, 0, &[7; 16]).unwrap();
    assert!(consumer.poll(&mut NoWindow).unwrap());

    let (foreign, mut foreign_consumer) = renderer(&instance);
    foreign.delete_buffer(buffer).unwrap();
    // The foreign renderer never issued the id, so it stays unissued there.
    let issued = foreign
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    assert_eq!(issued, buffer);
    foreign.close();
    assert!(!foreign_consumer.poll(&mut NoWindow).unwrap());
    drop((foreign, foreign_consumer));
    let mut bytes = [0; 16];
    owner.get_buffer_data(&buffer, 0, &mut bytes).unwrap();
    assert_eq!(bytes, [7; 16]);

    owner.delete_buffer(buffer).unwrap();
    owner.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    drop((consumer, owner, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}
