#![cfg(feature = "fault-injection")]

use ash::vk;
use jinnxd_shader::{CompilationInput, HostCapabilities, Stage, TextureKey, TextureState};
use jinnxd_vulkan::{
    Device, Instance,
    compute::{CompileLimits, ComputeCompiler, Priority, ProgramSource, ProgramStatus},
    fault::device_without_legacy_storage_image_features,
    graphics::*,
};
use rspirv::spirv::{Dim, ImageFormat};
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/texture_capture.rs"]
mod capture;

static BINDING_TESTS: Mutex<()> = Mutex::new(());

fn ready(compiler: &ComputeCompiler, input: CompilationInput) -> Arc<ShaderProgram> {
    let ticket = compiler
        .try_prepare_program(ProgramSource::guest(input).unwrap(), Priority::Demand)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match ticket.poll() {
            ProgramStatus::Pending if Instant::now() < deadline => std::thread::yield_now(),
            ProgramStatus::Ready(program) => return program,
            status => panic!("{status:?}"),
        }
    }
}

fn buffer_capture(
    host: HostCapabilities,
    instructions: &[u64],
    format: ImageFormat,
) -> CompilationInput {
    let mut words = vec![0];
    for &instruction in instructions
        .iter()
        .chain(std::iter::once(&0xe30000000007000f))
    {
        if words.len().is_multiple_of(4) {
            words.push(0);
        }
        words.push(instruction);
    }
    capture::captured(
        host,
        &words,
        &[(
            TextureKey {
                constant_buffer_slot: -1,
                handle: 0,
            },
            TextureState {
                dimension: Dim::DimBuffer,
                array: false,
                multisample: false,
                shadow: false,
                format,
                normalized_coordinates: true,
            },
        )],
        0,
    )
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn texel_fetch_metadata_excludes_support_and_uniform_buffers() {
    let _serial = BINDING_TESTS.lock().unwrap();
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let query = (0x37d2u64 << 50) | (1 << 22) | (1 << 31) | (255 << 8) | (7 << 16) | 5;
    let program = ready(
        &compiler,
        buffer_capture(
            device.capabilities().shader_host(),
            &[
                0x4c98000000070008,
                0x010000000017f001,
                0xdc0000008ff70104,
                0xeedc000000070804,
                query,
                0xeedc000000470805,
            ],
            ImageFormat::R32f,
        ),
    );
    let metadata = program.guest_metadata(Stage::Compute).unwrap();
    assert!(metadata.support_buffer.is_none());
    assert_eq!(
        metadata.textures[0].shape.unwrap().dimension,
        Dim::DimBuffer
    );
    // The one uniform buffer is the support buffer every program declares.
    assert_eq!(
        program
            .layout()
            .descriptors
            .iter()
            .filter(|declaration| declaration.kind == vk::DescriptorType::UNIFORM_BUFFER)
            .map(|declaration| (declaration.set, declaration.binding))
            .collect::<Vec<_>>(),
        [(0, 0)]
    );
    compiler.shutdown();
    drop((compiler, program, queue, device));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn unformatted_texel_access_keeps_unknown_format_metadata() {
    let _serial = BINDING_TESTS.lock().unwrap();
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = device_without_legacy_storage_image_features(&instance).unwrap();
    assert_eq!(
        device.features().shader_storage_image_read_without_format,
        0
    );
    assert_eq!(
        device.features().shader_storage_image_write_without_format,
        0
    );
    let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let host = device.capabilities().shader_host();
    assert!(host.image_load_formatted);
    let load = ready(
        &compiler,
        buffer_capture(
            host,
            &[
                0x4c98000000070008,
                0x010000000017f001,
                0xeb08000200170104,
                0xeedc000000070804,
            ],
            ImageFormat::R32ui,
        ),
    );
    let store = ready(
        &compiler,
        buffer_capture(
            host,
            &[
                0x4c98000000070008,
                0x010000000017f001,
                0x0103f8000007f004,
                0xeb28000200170104,
                0xeb08000200170104,
                0xeedc000000070804,
            ],
            ImageFormat::R32ui,
        ),
    );
    assert_eq!(
        store.guest_metadata(Stage::Compute).unwrap().images[0].format,
        ImageFormat::Unknown
    );
    assert!(
        store
            .guest_metadata(Stage::Compute)
            .unwrap()
            .support_buffer
            .is_none()
    );
    drop((store, load, compiler, queue, device));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn captured_texel_atomic_metadata_preserves_format_and_access() {
    let _serial = BINDING_TESTS.lock().unwrap();
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let program = ready(
        &compiler,
        capture::texel_atomic(device.capabilities().shader_host()),
    );
    let metadata = program.guest_metadata(Stage::Compute).unwrap();
    assert_eq!(metadata.images[0].format, ImageFormat::R32ui);
    assert!(metadata.images[0].usage.image_atomic && metadata.images[0].usage.image_store);
    assert!(metadata.support_buffer.is_none());
    drop((program, compiler, queue, device));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
