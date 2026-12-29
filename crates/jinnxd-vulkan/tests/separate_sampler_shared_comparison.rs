//! Shadow and plain texture metadata shares the captured separate sampler.
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/texture_capture.rs"]
mod capture;
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "common/pool_sampler.rs"]
mod separate;

use jinnxd_shader::Stage;
use jinnxd_vulkan::{
    Instance,
    compute::{CompileLimits, ComputeCompiler, ProgramSource},
};

#[test]
#[ignore = "requires native shader objects"]
fn shadow_and_plain_textures_share_separate_sampler_metadata() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let mut record: serde_json::Value =
        include_str!("../../../tests/fixtures/shader-pool-handle-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "pool-handle-sample-debug")
            .unwrap();
    let words = record["input"]["words"].as_array_mut().unwrap();
    assert_eq!(words[9], "de800020a0670104");
    assert_eq!(words[10], "eedc000000070804");
    assert_eq!(words[11], "e30000000007000f");
    // TEX R4 (plain), TEX.DC R5 (reference R7), STG [R8] R4, STG [R8+4] R5.
    let dc = 0xde800020a0670105u64 | (1 << 50);
    words.truncate(10);
    for word in [
        format!("{dc:016x}"),
        "eedc000000070804".into(),
        "0000000000000000".into(),
        "eedc000000470805".into(),
        "e30000000007000f".into(),
    ] {
        words.push(word.into());
    }
    let program = separate::prepared(
        &compiler,
        ProgramSource::guest(capture::recorded(
            &record["input"],
            device.capabilities().shader_host(),
        ))
        .unwrap(),
    );
    let metadata = program.guest_metadata(Stage::Compute).unwrap();
    let shapes: Vec<_> = metadata
        .textures
        .iter()
        .filter_map(|resource| resource.shape.map(|shape| shape.shadow))
        .collect();
    assert!(shapes.contains(&true) && shapes.contains(&false));
    assert_eq!(metadata.sampled_image_samplers.len(), 2);
    assert_eq!(
        metadata.sampled_image_samplers[0].sampler, metadata.sampled_image_samplers[1].sampler,
        "both textures share one separate sampler binding"
    );
    compiler.shutdown();
    drop((program, compiler, queue, device, instance));
}
