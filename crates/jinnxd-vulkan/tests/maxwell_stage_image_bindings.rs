#![cfg(feature = "fault-injection")]

use jinnxd_shader::{Stage, spirv::compile_graphics};
use jinnxd_vulkan::{
    Device, Instance,
    compute::{CompileLimits, ComputeCompiler, Priority, ProgramSource, ProgramStatus},
};
use std::time::{Duration, Instant};

#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "common/maxwell_graphics.rs"]
mod capture;
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/texture_capture.rs"]
mod texture_capture;

fn validate(words: &[u32]) {
    let path = std::env::temp_dir().join(format!("stage-image-binding-{}.spv", std::process::id()));
    std::fs::write(
        &path,
        words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let result = std::process::Command::new(
        std::env::var_os("SPIRV_VAL").unwrap_or_else(|| "spirv-val".into()),
    )
    .args(["--target-env", "vulkan1.1"])
    .arg(&path)
    .output()
    .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
#[ignore = "requires native shader objects, geometry/tessellation, Khronos validation and SPIRV_VAL"]
fn geometry_and_tessellation_keep_image_metadata() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    for line in include_str!("../../../tests/fixtures/shader-stage-pipeline-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let expected_stage = match input["id"].as_str().unwrap() {
            "stage-geometry-review-storage-live" => Stage::Geometry,
            "stage-tessellation-review-storage-control-live" => Stage::TessellationControl,
            "stage-tessellation-review-storage-evaluation-live" => Stage::TessellationEvaluation,
            _ => continue,
        };
        // Validate the recorded module before using its guest instructions.
        for stage in record["stages"].as_array().unwrap() {
            let words: Vec<_> = stage["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| word.as_u64().unwrap() as u32)
                .collect();
            validate(&words);
        }
        let captured = capture::recorded_with_textures(
            input,
            device.capabilities().shader_host(),
            &texture_capture::states(input),
        );
        let translated = compile_graphics(&captured).unwrap();
        for stage in translated.stages() {
            validate(stage.words());
        }
        let ticket = compiler
            .try_prepare_program(ProgramSource::guest(captured).unwrap(), Priority::Demand)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        let program = loop {
            match ticket.poll() {
                ProgramStatus::Pending if Instant::now() < deadline => std::thread::yield_now(),
                ProgramStatus::Ready(program) => break program,
                status => panic!("{status:?}"),
            }
        };
        assert_eq!(
            program.guest_metadata(expected_stage).unwrap().images.len(),
            1
        );
    }
    compiler.shutdown();
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
