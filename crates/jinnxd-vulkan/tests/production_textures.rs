#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/texture_capture.rs"]
mod capture;
#[path = "common/headless_renderer.rs"]
mod headless;

use jinnxd_shader::{Stage, spirv::compile_compute};
use jinnxd_vulkan::{
    Device, Instance,
    compute::{CompileLimits, ComputeCompiler, Priority, ProgramSource, ProgramStatus},
    graphics::ShaderProgram,
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn validation(words: &[u32], id: &str) -> std::result::Result<(), String> {
    let path = std::env::temp_dir().join(format!("texture-{id}-{}.spv", std::process::id()));
    std::fs::write(
        &path,
        words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let output = std::process::Command::new(
        std::env::var_os("SPIRV_VAL").unwrap_or_else(|| "spirv-val".into()),
    )
    .args(["--target-env", "vulkan1.1"])
    .arg(&path)
    .output()
    .unwrap();
    std::fs::remove_file(path).unwrap();
    if output.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).into_owned())
    }
}
fn validate(words: &[u32], id: &str) {
    validation(words, id).unwrap_or_else(|error| panic!("{id}: {error}"));
}
fn prepare(compiler: &ComputeCompiler, source: ProgramSource) -> Arc<ShaderProgram> {
    let ticket = compiler
        .try_prepare_program(source, Priority::Demand)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match ticket.poll() {
            ProgramStatus::Ready(program) => return program,
            ProgramStatus::Failed(error) => panic!("{error}"),
            ProgramStatus::Cancelled => panic!("unexpected cancellation"),
            ProgramStatus::CaptureRequired(error) => {
                panic!("unexpected capture requirement: {error}")
            }
            ProgramStatus::Pending => assert!(Instant::now() < deadline),
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}
#[test]
#[ignore = "requires native shader objects, Khronos validation and SPIRV_VAL"]
fn texture_and_image_programs_keep_validity_and_worker_metadata() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    for line in include_str!("../../../tests/fixtures/shader-texture-spirv.jsonl")
        .lines()
        .chain(include_str!("../../../tests/fixtures/shader-texture-shape-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-texel-buffer-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-texture-advanced-spirv.jsonl").lines())
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        let mut capture = capture::recorded(input, device.capabilities().shader_host());
        let compiled = compile_compute(&capture);
        if record["source_elimination"].as_bool() == Some(true) {
            let shader = compiled.as_ref().unwrap();
            assert!(
                shader.metadata().images[0].usage.image_atomic
                    && shader.metadata().images[0].usage.image_store
            );
            continue;
        }
        if let Some(gap) = record["unsupported"].as_str() {
            assert!(matches!(compiled,
                Err(jinnxd_shader::spirv::ShaderError::InvalidSsa { reason, .. }) if reason == gap
            ));
            continue;
        }
        let emitted = compiled.unwrap();
        validate(emitted.words(), id);
        let rust = prepare(&compiler, ProgramSource::guest(capture.clone()).unwrap());
        assert_eq!(
            rust.guest_metadata(Stage::Compute).unwrap(),
            emitted.metadata()
        );
        if id.starts_with("image-")
            && emitted
                .metadata()
                .images
                .iter()
                .any(|image| image.format == rspirv::spirv::ImageFormat::Unknown)
        {
            let mut conservative = *capture.host();
            conservative.image_load_formatted = false;
            capture = capture::recorded(input, conservative);
            let typed = compile_compute(&capture).unwrap();
            validate(typed.words(), id);
        }
    }
    compiler.shutdown();
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

fn check_sampled_texture_forms(records: impl Iterator<Item = &'static str>) {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    for line in records {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        let captured = capture::recorded(input, device.capabilities().shader_host());
        let emitted = compile_compute(&captured).unwrap();
        validate(emitted.words(), id);
        if captured.host() != &device.capabilities().shader_host() {
            assert!(matches!(
                compiler
                    .try_prepare_program(ProgramSource::guest(captured).unwrap(), Priority::Demand),
                Err(jinnxd_vulkan::compute::ProgramCompileRejected {
                    reason: jinnxd_vulkan::compute::CompileRejectReason::InvalidInput,
                    ..
                })
            ));
        }
    }
    compiler.shutdown();
    drop((compiler, queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, Khronos validation and SPIRV_VAL"]
fn sampled_texture_forms_keep_validity_and_host_admission() {
    check_sampled_texture_forms(
        include_str!("../../../tests/fixtures/shader-texture-sampled-spirv.jsonl").lines(),
    );
}

#[test]
#[ignore = "requires native shader objects, Khronos validation and SPIRV_VAL"]
fn sampled_texture_nan_inputs_keep_validity_and_admission() {
    let controls = include_str!("../../../tests/fixtures/shader-texture-sampled-spirv.jsonl")
        .lines()
        .filter(|line| {
            let record: serde_json::Value = serde_json::from_str(line).unwrap();
            matches!(
                record["input"]["id"].as_str().unwrap(),
                "sampled-implicit"
                    | "sampled-gather-single"
                    | "sampled-gather-four-fallback"
                    | "sampled-shadow-four-fallback"
                    | "sampled-gather-precision"
            )
        });
    check_sampled_texture_forms(
        include_str!("../../../tests/fixtures/shader-texture-sampled-nan-spirv.jsonl")
            .lines()
            .chain(controls),
    );
}

#[test]
#[ignore = "requires native shader objects, Khronos validation and SPIRV_VAL"]
fn sust_component_mask_capture_emits_valid_spirv() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut record: serde_json::Value =
        include_str!("../../../tests/fixtures/shader-texture-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "image-store-load")
            .unwrap();
    let old = u64::from_str_radix(record["input"]["words"][6].as_str().unwrap(), 16).unwrap();
    record["input"]["words"][6] = format!("{:016x}", (old & !(15 << 20)) | (2 << 20)).into();
    let mut host = device.capabilities().shader_host();
    host.image_load_formatted = false;
    let input = capture::recorded(&record["input"], host);
    let emitted = compile_compute(&input).unwrap();
    validate(emitted.words(), "sust-mask-g");
    drop((queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, Khronos validation and SPIRV_VAL"]
fn direct_cb_sd32_min_max_captures_emit_valid_spirv() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    for (op, payload) in [(1u64, 7i32), (2, 3)] {
        let atomic = (0x3a9cu64 << 50)
            | (3 << 33)
            | (6 << 36)
            | (1 << 8)
            | (3 << 20)
            | (7 << 16)
            | (6 << 39)
            | (op << 29)
            | 4;
        let instructions = [
            0x4c98000000070008,
            0x010000000017f001,
            0x010000000017f002,
            0x010000000007f003 | (u64::from(payload as u32) << 20),
            0x4c98000000470006,
            atomic,
            0xeedc000000070804,
            0xe30000000007000f,
        ];
        let words: Vec<_> = instructions
            .chunks(3)
            .flat_map(|chunk| std::iter::once(0).chain(chunk.iter().copied()))
            .collect();
        let input = capture::captured(
            device.capabilities().shader_host(),
            &words,
            &[(
                jinnxd_shader::TextureKey {
                    constant_buffer_slot: 0,
                    handle: 4,
                },
                jinnxd_shader::TextureState {
                    dimension: rspirv::spirv::Dim::Dim2D,
                    array: false,
                    multisample: false,
                    shadow: false,
                    format: rspirv::spirv::ImageFormat::R32i,
                    normalized_coordinates: true,
                },
            )],
            0,
        );
        let emitted = compile_compute(&input).unwrap();
        validate(emitted.words(), "bindless-sd32");
    }
    drop((queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, Khronos validation and SPIRV_VAL"]
fn direct_cb_integer_image_load_store_captures_emit_valid_spirv() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    for (format, payload, id) in [
        (
            rspirv::spirv::ImageFormat::R32ui,
            37u32,
            "image-bindless-load-store",
        ),
        (
            rspirv::spirv::ImageFormat::R32i,
            (-7i32) as u32,
            "image-signed-load-store",
        ),
    ] {
        let surface = |prefix: u64| {
            (prefix << 50) | (3 << 33) | (1 << 20) | (1 << 8) | (7 << 16) | (6 << 39) | 4
        };
        let instructions = [
            0x4c98000000070008,
            0x010000000017f001,
            0x010000000017f002,
            0x010000000007f004 | (u64::from(payload) << 20),
            0x4c98000000470006,
            surface(0x3ac8),
            surface(0x3ac0),
            0xeedc000000070804,
            0xe30000000007000f,
        ];
        let words: Vec<_> = instructions
            .chunks(3)
            .flat_map(|chunk| std::iter::once(0).chain(chunk.iter().copied()))
            .collect();
        let mut host = device.capabilities().shader_host();
        host.image_load_formatted = false;
        let input = capture::captured(
            host,
            &words,
            &[(
                jinnxd_shader::TextureKey {
                    constant_buffer_slot: 0,
                    handle: 4,
                },
                jinnxd_shader::TextureState {
                    dimension: rspirv::spirv::Dim::Dim2D,
                    array: false,
                    multisample: false,
                    shadow: false,
                    format,
                    normalized_coordinates: true,
                },
            )],
            0,
        );
        let emitted = compile_compute(&input).unwrap();
        validate(emitted.words(), id);
    }
    drop((queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, Khronos validation and SPIRV_VAL"]
fn repeated_shared_constant_offset_capture_emits_valid_spirv() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let input = capture::repeated_shared_offset(device.capabilities().shader_host());
    let emitted = compile_compute(&input).unwrap();
    validate(emitted.words(), "shared-offset");
    drop((queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, Khronos validation and SPIRV_VAL"]
fn static_split_handles_preserve_recorded_descriptor_keys() {
    use jinnxd_shader::{CompilationInput, CompileOptions};
    let path = std::env::var_os("SHADER_SPLIT_HANDLE_REFERENCE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/shader-split-handle-spirv.jsonl")
        });
    let records = std::fs::read_to_string(path).unwrap();
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compared = 0;
    for line in records.lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let captured = capture::recorded(&record["input"], device.capabilities().shader_host());
        let input = CompilationInput::compute(
            captured.stages()[0].clone(),
            *captured.host(),
            captured.bindings(),
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                address_translation: jinnxd_shader::AddressTranslation::Tables,
                task_stage: jinnxd_shader::TaskStage::Native,
            },
        )
        .unwrap();
        let shader = compile_compute(&input).unwrap();
        let name = record["input"]["id"].as_str().unwrap();
        validate(shader.words(), name);
        let descriptor = shader.metadata().textures[0];
        assert_eq!(
            descriptor.key.constant_buffer_slot,
            record["textures"][0]["slot"].as_i64().unwrap() as i32
        );
        assert_eq!(
            descriptor.key.handle,
            record["textures"][0]["handle"].as_i64().unwrap() as i32
        );
        compared += 1;
    }
    assert_eq!(compared, 6);
    drop((queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, image readback and SPIRV_VAL"]
fn unused_surface_atomics_keep_usage_and_descriptors() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compared = 0;
    for line in include_str!("../../../tests/fixtures/shader-surface-unused-spirv.jsonl")
        .lines()
        .chain(include_str!("../../../tests/fixtures/shader-texel-buffer-spirv.jsonl").lines())
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = record["input"]["id"].as_str().unwrap();
        if !id.starts_with("sured-") && record["source_elimination"].as_bool() != Some(true) {
            continue;
        }
        let input = capture::recorded(&record["input"], device.capabilities().shader_host());
        let compiled = compile_compute(&input).unwrap_or_else(|error| panic!("{id}: {error}"));
        validate(compiled.words(), id);
        let descriptors = &compiled.metadata().images;
        assert_eq!(descriptors.len(), 1);
        assert!(descriptors[0].usage.image_atomic && descriptors[0].usage.image_store);
        assert_eq!(
            (
                descriptors[0].binding.set,
                descriptors[0].binding.binding,
                descriptors[0].key.constant_buffer_slot,
                descriptors[0].key.handle
            ),
            (
                record["images"][0]["set"].as_u64().unwrap() as u32,
                record["images"][0]["binding"].as_u64().unwrap() as u32,
                record["images"][0]["slot"].as_i64().unwrap() as i32,
                record["images"][0]["handle"].as_i64().unwrap() as i32
            )
        );
        assert!(compiled.metadata().constant_buffers.is_empty());
        compared += 1;
    }
    assert_eq!(compared, 3);
    drop(queue);
    drop(device);
    drop(instance);
}

#[test]
#[ignore = "requires native shader objects, image readback and SPIRV_VAL"]
fn surface_atomics_keep_format_admission_and_descriptors() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compared = 0;
    let mut rejected = 0;
    for line in include_str!("../../../tests/fixtures/shader-surface-atomic-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = record["input"]["id"].as_str().unwrap();
        let input = capture::recorded(&record["input"], device.capabilities().shader_host());
        if !record["source_validation"]["valid"].as_bool().unwrap() {
            assert!(id.starts_with("surface-atomic-format-"), "{id}");
            let error = compile_compute(&input).unwrap_err();
            assert!(
                matches!(
                    error,
                    jinnxd_shader::spirv::ShaderError::Assembly(
                        jinnxd_shader::AssemblyError::Lowering(_)
                    )
                ),
                "{id}: {error}"
            );
            assert!(
                !record["source_validation"]["diagnostic"]
                    .as_str()
                    .unwrap()
                    .is_empty()
            );
            rejected += 1;
            continue;
        }
        let compiled = compile_compute(&input).unwrap_or_else(|error| panic!("{id}: {error}"));
        validate(compiled.words(), id);
        assert!(compiled.metadata().warnings.is_empty(), "{id}");
        let images = &compiled.metadata().images;
        assert_eq!(images.len(), 1, "{id}");
        let actual = &images[0];
        let recorded_image = &record["images"][0];
        assert!(actual.usage.image_atomic && actual.usage.image_store);
        assert_eq!(
            (
                actual.binding.set,
                actual.binding.binding,
                actual.key.constant_buffer_slot,
                actual.key.handle,
                format!("{:?}", actual.format)
            ),
            (
                recorded_image["set"].as_u64().unwrap() as u32,
                recorded_image["binding"].as_u64().unwrap() as u32,
                recorded_image["slot"].as_i64().unwrap() as i32,
                recorded_image["handle"].as_i64().unwrap() as i32,
                recorded_image["format"].as_str().unwrap().to_owned()
            ),
            "{id}: descriptor"
        );
        compared += 1;
    }
    assert_eq!((compared, rejected), (26, 4));
    drop((queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, Khronos validation and SPIRV_VAL"]
fn gradient_sample_reads_interleaved_gradients() {
    use ash::vk;
    use headless::NoWindow;
    use jinnxd_shader::{TextureKey, TextureState};
    use jinnxd_vulkan::{
        Format,
        compute::ProgramSelection,
        gal::{Binding, BufferAccess, BufferRange, DescriptorBinding, TextureInfo},
        graphics::{ImageInfo, SamplerInfo, ViewInfo},
    };
    // NVIDIA ptxas 12.9 output for `data/maxwell_gradients.ptx` at sm_52, cut
    // after its EXIT. Its TXD names texture handle 0x52 and reads its output
    // address at c[0x0][0x140].
    let code: Vec<u64> = include_bytes!("data/maxwell_gradients.sm52")
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let key = TextureKey {
        constant_buffer_slot: -1,
        handle: 0x52,
    };
    let state = TextureState {
        dimension: rspirv::spirv::Dim::Dim2D,
        array: false,
        multisample: false,
        shadow: false,
        format: rspirv::spirv::ImageFormat::Unknown,
        normalized_coordinates: true,
    };
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let input = capture::captured(
        device.capabilities().shader_host(),
        &code,
        &[(key, state)],
        0,
    );
    validate(compile_compute(&input).unwrap().words(), "gradients");
    let compiler =
        Arc::new(ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap());
    let ticket = compiler
        .try_prepare_program(ProgramSource::guest(input).unwrap(), Priority::Demand)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while matches!(ticket.poll(), ProgramStatus::Pending) && Instant::now() < deadline {
        std::thread::yield_now();
    }
    let (renderer, mut consumer) = headless::renderer(queue, compiler.clone());
    let ProgramSelection::Linked(program) = renderer.select_program(&ticket).unwrap() else {
        panic!("Maxwell program not linked");
    };
    // A 1x4 texture of three levels; every texel of level i holds
    // 200+10i+1..200+10i+4 as floats, so the result names the level.
    let texture = renderer
        .create_texture_with_view_formats(
            TextureInfo {
                image: ImageInfo {
                    format: vk::Format::R32G32B32A32_SFLOAT,
                    usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                    mip_levels: 3,
                    ..ImageInfo::color([1, 4])
                },
                format: Format::R32G32B32A32Float,
                samples: 1,
            },
            &[],
            false,
        )
        .unwrap();
    let view = |mips: std::ops::Range<u32>| {
        renderer
            .create_texture_view(
                texture.clone(),
                ViewInfo {
                    kind: vk::ImageViewType::TYPE_2D,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mips,
                    layers: 0..1,
                    components: vk::ComponentMapping::default(),
                },
            )
            .unwrap()
    };
    let sampled = view(0..3);
    let levels = [view(0..1), view(1..2), view(2..3)];
    for (level, view) in levels.iter().enumerate() {
        let texel = (1..=4).map(|component| ((200 + 10 * level + component) as f32).to_bits());
        let bytes: Box<[u8]> = texel
            .cycle()
            .take(16 >> level)
            .flat_map(u32::to_le_bytes)
            .collect();
        renderer.set_texture_data(view.id(), bytes.into()).unwrap();
    }
    let sampler = renderer.create_sampler(SamplerInfo::default()).unwrap();
    let output = renderer
        .create_buffer(16, BufferAccess::HOST_MEMORY)
        .unwrap();
    let constants = renderer
        .create_buffer(65_536, BufferAccess::HOST_MEMORY)
        .unwrap();
    let mut bytes = vec![0u8; 65_536];
    bytes[0x140..0x148].copy_from_slice(&0x1_0000_1000u64.to_le_bytes());
    renderer.set_buffer_data(constants, 0, &bytes).unwrap();
    let metadata = program.metadata().guest_metadata(Stage::Compute).unwrap();
    let buffer = |binding: jinnxd_shader::Binding, range: BufferRange| DescriptorBinding {
        set: binding.set,
        binding: binding.binding,
        elements: smallvec::smallvec![Binding::Buffer(range)],
    };
    let mut bindings: Vec<_> = metadata
        .constant_buffers
        .iter()
        .map(|descriptor| buffer(descriptor.binding, BufferRange::new(constants, 0, 65_536)))
        .chain(metadata.storage_buffers.iter().map(|descriptor| {
            buffer(
                descriptor.binding,
                BufferRange {
                    write: descriptor.write,
                    ..BufferRange::new(output, 0, 16)
                },
            )
        }))
        .chain(
            metadata
                .textures
                .iter()
                .map(|descriptor| DescriptorBinding {
                    set: descriptor.binding.set,
                    binding: descriptor.binding.binding,
                    elements: smallvec::smallvec![Binding::Image {
                        view: sampled.id(),
                        sampler: Some(sampler.id()),
                    }],
                }),
        )
        .collect();
    let pipeline = renderer.pipeline();
    pipeline.set_program(program.program()).unwrap();
    pipeline.update_bindings(&mut bindings).unwrap();
    pipeline.dispatch_compute([1; 3]).unwrap();
    renderer.close();
    while consumer.poll(&mut NoWindow).unwrap() {}
    let mut actual = vec![0; 16];
    renderer.get_buffer_data(&output, 0, &mut actual).unwrap();
    let words: Vec<u32> = actual
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    // A dP/dx of (0, 0.5) on a texture four texels high is LOD 1.
    assert_eq!(
        words,
        [211, 212, 213, 214].map(|value: u32| (value as f32).to_bits())
    );
    drop((program, consumer, renderer, compiler, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
