#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/texture_capture.rs"]
mod capture;
use jinnxd_shader::{CaptureError, Stage, TextureKey, TextureState, spirv::ShaderError};
use jinnxd_vulkan::{
    Device, Instance,
    compute::{CompileLimits, ComputeCompiler, Priority, ProgramSource, ProgramStatus},
};
use rspirv::spirv::{Dim, ImageFormat};
use std::time::{Duration, Instant};

#[test]
#[ignore = "requires Vulkan shader objects and Khronos validation"]
fn failed_texture_queries_persist_until_descriptor_supplied() {
    let record: serde_json::Value =
        include_str!("../../../tests/fixtures/shader-texture-advanced-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "advanced-sample-offset-constant")
            .unwrap();
    let words: Vec<u64> = record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
        .collect();
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let source = |textures: &[(TextureKey, TextureState)]| {
        ProgramSource::guest(capture::captured(
            device.capabilities().shader_host(),
            &words,
            textures,
            0,
        ))
        .unwrap()
    };
    let deadline = Instant::now() + Duration::from_secs(30);
    for _ in 0..3 {
        let ticket = compiler
            .try_prepare_program(source(&[]), Priority::Demand)
            .unwrap();
        loop {
            match ticket.poll() {
                ProgramStatus::Pending if Instant::now() < deadline => std::thread::yield_now(),
                ProgramStatus::Failed(error) => {
                    assert!(matches!(
                        error.as_ref(),
                        jinnxd_vulkan::Error::GuestShader(ShaderError::Capture(
                            CaptureError::MissingTexture(_)
                        ))
                    ));
                    break;
                }
                status => panic!("{status:?}"),
            }
        }
    }
    let repaired = source(&[(
        TextureKey {
            constant_buffer_slot: -1,
            handle: 0,
        },
        TextureState {
            dimension: Dim::Dim2D,
            array: false,
            multisample: false,
            shadow: false,
            format: ImageFormat::Unknown,
            normalized_coordinates: true,
        },
    )]);
    let ticket = compiler
        .try_prepare_program(repaired, Priority::Demand)
        .unwrap();
    loop {
        match ticket.poll() {
            ProgramStatus::Pending if Instant::now() < deadline => std::thread::yield_now(),
            ProgramStatus::Ready(program) => {
                assert_eq!(
                    program
                        .guest_metadata(Stage::Compute)
                        .unwrap()
                        .textures
                        .len(),
                    1
                );
                break;
            }
            status => panic!("{status:?}"),
        }
    }
    drop((ticket, compiler, queue, device, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}
