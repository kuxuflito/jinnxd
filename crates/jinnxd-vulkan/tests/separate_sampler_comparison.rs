//! Separate shadow sampler metadata preserves the instruction shape.
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/texture_capture.rs"]
mod capture;
#[path = "common/pool_sampler.rs"]
mod pool_sampler;

use jinnxd_shader::Stage;
use jinnxd_vulkan::{
    Device, Instance,
    compute::{CompileLimits, ComputeCompiler},
};
use pool_sampler::program;

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn separate_sampler_metadata_preserves_shadow_instruction() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let shadow = program(&compiler, &device, true);
    assert!(
        shadow
            .guest_metadata(Stage::Compute)
            .unwrap()
            .textures
            .iter()
            .any(|resource| resource.shape.is_some_and(|shape| shape.shadow))
    );
    compiler.shutdown();
    drop((shadow, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
