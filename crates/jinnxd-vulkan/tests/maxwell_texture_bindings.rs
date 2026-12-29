#![cfg(feature = "fault-injection")]

#[path = "common/image_creation.rs"]
mod image_creation;
use ash::vk;
use jinnxd_shader::{
    CompilationInput, HostCapabilities, Stage, TextureKey, TextureShape, TextureState,
};
use jinnxd_vulkan::{
    Device, Format, Instance, Queue,
    compute::{
        CompileLimits, ComputeCompiler, Priority, ProgramCompileTicket, ProgramSelection,
        ProgramSource, ProgramStatus,
    },
    fault::device_without_legacy_storage_image_features,
    gal::{Binding, DescriptorBinding, ImageCrop, TextureInfo, ThreadedRenderer, WindowPresenter},
    graphics::*,
};
use rspirv::spirv::{Dim, ImageFormat};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/texture_capture.rs"]
mod capture;

fn ready(compiler: &ComputeCompiler, input: CompilationInput) -> Arc<ShaderProgram> {
    let ticket = compiler
        .try_prepare_program(ProgramSource::guest(input).unwrap(), Priority::Demand)
        .unwrap();
    match terminal(&ticket) {
        ProgramStatus::Ready(program) => program,
        status => panic!("{status:?}"),
    }
}

fn terminal(ticket: &ProgramCompileTicket) -> ProgramStatus {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let status = ticket.poll();
        if !matches!(status, ProgramStatus::Pending) || Instant::now() >= deadline {
            return status;
        }
        std::thread::yield_now();
    }
}

fn shape_capture(
    host: HostCapabilities,
    instructions: &[u64],
    state: TextureState,
) -> CompilationInput {
    let mut words = vec![0];
    for &instruction in instructions
        .iter()
        .chain(std::iter::once(&0xe300_0000_0007_000f))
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
            state,
        )],
        0,
    )
}

/// A TEX of texture handle 0 in dimension `encoded`, with depth comparison
/// when `shadow`, from coordinates in R1-R4, stored to global memory.
fn sample_and_store(encoded: u64, shadow: bool) -> [u64; 7] {
    let tex = (0x3000u64 << 50)
        | (1 << 55)
        | (encoded << 28)
        | (1 << 31)
        | (u64::from(shadow) << 50)
        | (1 << 8)
        | (255 << 20)
        | (7 << 16)
        | 4;
    [
        0x4c98000000070008,
        0x010000000007f001,
        0x010000000007f002,
        0x0103f8000007f003,
        0x0103f8000007f004,
        tex,
        0xeedc000000070804,
    ]
}

/// A multisample TLD and a TXQ of texture handle 0, each stored to global
/// memory.
fn multisample_fetch_query_and_store() -> [u64; 5] {
    let fetch = (0x3700u64 << 50)
        | (1 << 50)
        | (2 << 28)
        | (1 << 31)
        | (255 << 8)
        | (255 << 20)
        | (7 << 16)
        | 4;
    let query = (0x37d2u64 << 50) | (2 << 22) | (4 << 31) | (255 << 8) | (7 << 16) | 5;
    [
        0x4c98000000070008,
        fetch,
        0xeedc000000070804,
        query,
        0xeedc000000470805,
    ]
}

fn texture_state(dimension: Dim, multisample: bool, shadow: bool) -> TextureState {
    TextureState {
        dimension,
        array: false,
        multisample,
        shadow,
        format: ImageFormat::Rgba8,
        normalized_coordinates: true,
    }
}

struct NoWindow;
impl WindowPresenter for NoWindow {
    fn drain(&mut self, _: &mut Queue) -> jinnxd_vulkan::Result<()> {
        Ok(())
    }
    fn present(
        &mut self,
        _: &mut Queue,
        _main: &mut impl jinnxd_vulkan::gal::PresentationCommands,
        _: Arc<ImageView>,
        _: ImageCrop,
        _: Box<dyn FnOnce() + Send>,
    ) -> jinnxd_vulkan::Result<()> {
        unreachable!("dispatches do not present")
    }
}

/// A texture slot without a view, or with a 2D color view, binds a zero dummy
/// of the declared view type, sample count and aspect (cube, shadow,
/// multisample), and the render loop continues. Validation checks the bound
/// view against the shader.
#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn unfitting_texture_binds_a_dummy_of_the_declared_view() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let host = device.capabilities().shader_host();
    // The renderer queues its helper programs on the same compiler, which can
    // fill the compile queue; compile the test programs first.
    let tickets: Vec<_> = [
        shape_capture(
            host,
            &sample_and_store(6, false),
            texture_state(Dim::DimCube, false, false),
        ),
        shape_capture(
            host,
            &sample_and_store(2, true),
            texture_state(Dim::Dim2D, false, true),
        ),
        shape_capture(
            host,
            &multisample_fetch_query_and_store(),
            texture_state(Dim::Dim2D, true, false),
        ),
    ]
    .into_iter()
    .map(|input| {
        let ticket = compiler
            .try_prepare_program(ProgramSource::guest(input).unwrap(), Priority::Demand)
            .unwrap();
        assert!(matches!(terminal(&ticket), ProgramStatus::Ready(_)));
        ticket
    })
    .collect();
    let settings = jinnxd_vulkan::graphics::AllocationSettings::default();
    let profile = jinnxd_vulkan::AllocationProfile::lazy(queue.device(), &settings);
    let images = Arc::new(
        jinnxd_vulkan::graphics::MemoryAllocationDomain::new_profiled(
            queue.device().clone(),
            jinnxd_vulkan::graphics::MemoryPoolClass::OptimalImage,
            settings.clone(),
            profile.clone(),
        ),
    );
    let buffers = Arc::new(
        jinnxd_vulkan::graphics::MemoryAllocationDomain::new_profiled(
            queue.device().clone(),
            jinnxd_vulkan::graphics::MemoryPoolClass::Buffer,
            settings,
            profile,
        ),
    );
    let (renderer, mut consumer) =
        ThreadedRenderer::with_domains(queue, compiler.clone(), images, buffers).unwrap();
    let flat = renderer
        .create_texture_with_view_formats(
            TextureInfo {
                image: ImageInfo::color([1, 1]),
                format: Format::R8G8B8A8Unorm,
                samples: 1,
            },
            &[],
            false,
        )
        .unwrap();
    let flat = renderer
        .create_texture_view(
            flat,
            ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips: 0..1,
                layers: 0..1,
                components: vk::ComponentMapping::default(),
            },
        )
        .unwrap();
    for ticket in &tickets {
        let ProgramSelection::Linked(program) = renderer.select_program(ticket).unwrap() else {
            panic!("program not linked");
        };
        let pipeline = renderer.pipeline();
        pipeline.set_program(program.program()).unwrap();
        pipeline.dispatch_compute([1; 3]).unwrap();
        let texture = program
            .metadata()
            .guest_metadata(Stage::Compute)
            .unwrap()
            .textures[0]
            .binding;
        pipeline
            .update_bindings(&mut vec![DescriptorBinding {
                set: texture.set,
                binding: texture.binding,
                elements: smallvec::smallvec![Binding::Image {
                    view: flat.id(),
                    sampler: None,
                }],
            }])
            .unwrap();
        pipeline.dispatch_compute([1; 3]).unwrap();
        assert!(consumer.poll(&mut NoWindow).unwrap());
    }
    renderer.close();
    assert!(!consumer.poll(&mut NoWindow).unwrap());
    drop((
        tickets, flat, consumer, renderer, compiler, device, instance,
    ));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn sampled_array_volume_cube_and_shadow_keep_shape() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    for (encoded, dimension, array) in [
        (2, Dim::Dim2D, false),
        (3, Dim::Dim2D, true),
        (4, Dim::Dim3D, false),
        (6, Dim::DimCube, false),
        (7, Dim::DimCube, true),
    ] {
        for shadow in [false, true] {
            if (dimension == Dim::Dim3D && shadow) || (encoded == 2 && !shadow) {
                continue;
            }
            let mut compiler =
                ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
            let program = ready(
                &compiler,
                shape_capture(
                    device.capabilities().shader_host(),
                    &sample_and_store(encoded, shadow),
                    TextureState {
                        dimension,
                        array,
                        multisample: false,
                        shadow,
                        format: ImageFormat::Rgba8,
                        normalized_coordinates: true,
                    },
                ),
            );
            let metadata = program.guest_metadata(Stage::Compute).unwrap();
            assert_eq!(
                metadata.textures[0].shape,
                Some(TextureShape {
                    dimension,
                    array,
                    multisample: false,
                    shadow,
                })
            );
            compiler.shutdown();
            drop((compiler, program));
        }
    }
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn multisample_fetch_query_metadata_preserves_shape() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let program = ready(
        &compiler,
        shape_capture(
            device.capabilities().shader_host(),
            &multisample_fetch_query_and_store(),
            TextureState {
                dimension: Dim::Dim2D,
                array: false,
                multisample: true,
                shadow: false,
                format: ImageFormat::Rgba8,
                normalized_coordinates: true,
            },
        ),
    );
    assert!(
        program.guest_metadata(Stage::Compute).unwrap().textures[0]
            .shape
            .unwrap()
            .multisample
    );
    compiler.shutdown();
    drop((compiler, program, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn samples_and_queries_keep_emitted_texture_shape() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    for (dimension, array) in [
        (Dim::Dim1D, false),
        (Dim::Dim1D, true),
        (Dim::Dim2D, false),
        (Dim::Dim2D, true),
    ] {
        let encoded = if dimension == Dim::Dim1D { 0 } else { 2 } + u64::from(array);
        let sample = (0x3000u64 << 50)
            | (1 << 55)
            | (encoded << 28)
            | (1 << 31)
            | (255 << 8)
            | (255 << 20)
            | (7 << 16)
            | 4;
        let height = (0x37d2u64 << 50) | (1 << 22) | (2 << 31) | (255 << 8) | (7 << 16) | 5;
        let mut instructions = vec![0x4c98000000070008, sample, 0xeedc000000070804];
        if dimension == Dim::Dim2D {
            instructions.extend([height, 0xeedc000000470805]);
        }
        let program = ready(
            &compiler,
            shape_capture(
                device.capabilities().shader_host(),
                &instructions,
                TextureState {
                    dimension,
                    array,
                    multisample: false,
                    shadow: false,
                    format: ImageFormat::Rgba8,
                    normalized_coordinates: true,
                },
            ),
        );
        let metadata = program.guest_metadata(Stage::Compute).unwrap();
        assert_eq!(metadata.textures.len(), 1);
        assert_eq!(metadata.textures[0].shape.unwrap().dimension, Dim::Dim2D);
        drop(program);
    }
    compiler.shutdown();
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn standalone_1d_query_capture_rejects_before_native_creation() {
    use jinnxd_vulkan::fault::ComputeBuildGate;
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    for array in [false, true] {
        let query = (0x37d2u64 << 50) | (1 << 22) | (1 << 31) | (255 << 8) | (7 << 16) | 4;
        let input = shape_capture(
            device.capabilities().shader_host(),
            &[0x4c98000000070008, query, 0xeedc000000070804],
            TextureState {
                dimension: Dim::Dim1D,
                array,
                multisample: false,
                shadow: false,
                format: ImageFormat::Rgba8,
                normalized_coordinates: true,
            },
        );
        // Translation preserves the recorded metadata; native guest-pool admission is narrower.
        assert_eq!(
            jinnxd_shader::spirv::compile_compute(&input)
                .unwrap()
                .metadata()
                .textures[0]
                .shape
                .unwrap()
                .dimension,
            Dim::Dim1D
        );
        let gate = ComputeBuildGate::arm();
        let ticket = compiler
            .try_prepare_program(ProgramSource::guest(input).unwrap(), Priority::Demand)
            .unwrap();
        let status = terminal(&ticket);
        // A native arrival would remain pending at the unreleased gate. Release
        // before asserting so a regression cannot strand compiler shutdown.
        drop(gate);
        assert!(matches!(status, ProgramStatus::Failed(error)
            if matches!(&*error, jinnxd_vulkan::Error::Unsupported("guest standalone 1D query route"))));
    }
    compiler.shutdown();
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn sampled_program_metadata_has_one_texture() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let program = ready(
        &compiler,
        capture::sampled(device.capabilities().shader_host()),
    );
    assert_eq!(
        program
            .guest_metadata(Stage::Compute)
            .unwrap()
            .textures
            .len(),
        1
    );
    compiler.shutdown();
    drop((compiler, program, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn atomic_metadata_and_signed_aliases_keep_formats() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let record: serde_json::Value =
        include_str!("../../../tests/fixtures/shader-texture-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "image-atomic-add")
            .unwrap();
    let program = ready(
        &compiler,
        capture::recorded(&record["input"], device.capabilities().shader_host()),
    );
    let metadata = program.guest_metadata(Stage::Compute).unwrap();
    assert_eq!(metadata.images[0].format, rspirv::spirv::ImageFormat::R32ui);
    assert!(metadata.images[0].usage.image_atomic && metadata.images[0].usage.image_store);
    let image = image_creation::create(
        &queue,
        ImageInfo {
            format: vk::Format::R32_UINT,
            usage: ImageInfo::color([2, 2]).usage | vk::ImageUsageFlags::STORAGE,
            ..ImageInfo::color([2, 2])
        },
        &[vk::Format::R32_SINT],
        false,
    )
    .unwrap();
    let view = image
        .view_with_format(
            ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                aspect: vk::ImageAspectFlags::COLOR,
                mips: 0..1,
                layers: 0..1,
                components: vk::ComponentMapping::default(),
            },
            vk::Format::R32_SINT,
        )
        .unwrap();
    assert_eq!(view.image().info().format, vk::Format::R32_UINT);
    assert_eq!(view.format(), vk::Format::R32_SINT);
    compiler.shutdown();
    drop((program, view, image, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn vulkan13_unformatted_preparation_preserves_recorded_metadata() {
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
    let host = device.capabilities().shader_host();
    assert!(host.image_load_formatted);
    // The recorded load/store fixture with MOV 1.0 replacing MOV 37.
    let words = [
        0,
        0x4c98_0000_0007_0008,
        0x0100_0000_0017_f001,
        0x0100_0000_0017_f002,
        0,
        0x0103_f800_0007_f004,
        0xeb28_0006_0017_0104,
        0xeb08_0006_0017_0104,
        0,
        0xeedc_0000_0007_0804,
        0xe300_0000_0007_000f,
    ];
    let texture = TextureState {
        dimension: rspirv::spirv::Dim::Dim2D,
        array: false,
        multisample: false,
        shadow: false,
        format: rspirv::spirv::ImageFormat::Unknown,
        normalized_coordinates: true,
    };
    let input = capture::captured(
        host,
        &words,
        &[(
            TextureKey {
                constant_buffer_slot: -1,
                handle: 0,
            },
            texture,
        )],
        0,
    );
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let program = ready(&compiler, input);
    let metadata = program.guest_metadata(Stage::Compute).unwrap();
    assert_eq!(
        metadata.images[0].format,
        rspirv::spirv::ImageFormat::Unknown
    );
    assert!(metadata.images[0].usage.image_load && metadata.images[0].usage.image_store);
    compiler.shutdown();
    drop((compiler, program, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
