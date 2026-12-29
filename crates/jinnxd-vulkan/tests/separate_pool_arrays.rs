#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/texture_capture.rs"]
mod capture;

use ash::vk;
use jinnxd_vulkan::{
    Device, Instance,
    compute::{CompileLimits, ComputeCompiler, Priority, ProgramSource, ProgramStatus},
    graphics::*,
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn prepared(compiler: &ComputeCompiler, source: ProgramSource) -> Arc<ShaderProgram> {
    let ticket = compiler
        .try_prepare_program(source, Priority::Demand)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match ticket.poll() {
            ProgramStatus::Ready(program) => return program,
            ProgramStatus::Pending => assert!(Instant::now() < deadline),
            status => panic!("pool shader preparation: {status:?}"),
        }
        std::thread::yield_now();
    }
}
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn separate_pool_programs_preserve_independent_array_lengths() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let mut compared = 0;
    for line in include_str!("../../../tests/fixtures/shader-pool-handle-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        if record["validation_gap"].is_string() {
            continue;
        }
        let rust = prepared(
            &compiler,
            ProgramSource::guest(capture::recorded(
                &record["input"],
                device.capabilities().shader_host(),
            ))
            .unwrap(),
        );
        assert_eq!(
            rust.layout()
                .descriptors
                .iter()
                .filter(|d| d.kind == vk::DescriptorType::SAMPLED_IMAGE)
                .map(|d| d.count)
                .collect::<Vec<_>>(),
            [3]
        );
        assert_eq!(
            rust.layout()
                .descriptors
                .iter()
                .filter(|d| d.kind == vk::DescriptorType::SAMPLER)
                .map(|d| d.count)
                .collect::<Vec<_>>(),
            [4]
        );
        compared += 1;
    }
    assert_eq!(compared, 2);
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
