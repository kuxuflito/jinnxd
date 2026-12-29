use jinnxd_shader::{
    CompilationInput, CompileOptions, ComputeState, HostCapabilities, ResourceCapture, Stage,
    StageCapture, TextureKey, TextureState, TransformFeedback,
};
use jinnxd_vulkan::{
    Device, Instance,
    compute::{CompileLimits, ComputeCompiler, Priority, ProgramSource, ProgramStatus},
    graphics::ShaderProgram,
};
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
#[path = "../../jinnxd-shader/tests/common/spirv_val.rs"]
mod spirv_val;

fn prepare(compiler: &ComputeCompiler, input: CompilationInput) -> Arc<ShaderProgram> {
    prepare_source(compiler, ProgramSource::guest(input).unwrap())
}

fn prepare_source(compiler: &ComputeCompiler, source: ProgramSource) -> Arc<ShaderProgram> {
    let ticket = compiler
        .try_prepare_program(source, Priority::Demand)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match ticket.poll() {
            ProgramStatus::Pending if Instant::now() < deadline => std::thread::yield_now(),
            ProgramStatus::Ready(program) => return program,
            state => panic!("{state:?}"),
        }
    }
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn combined_array_metadata_preserves_captured_lengths() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    for (storage, typed) in [(false, false), (true, false), (true, true)] {
        let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
        let program = prepare(
            &compiler,
            if typed {
                capture::indexed_typed_store_load(device.capabilities().shader_host())
            } else {
                capture::indexed(device.capabilities().shader_host(), storage)
            },
        );
        let metadata = program.guest_metadata(Stage::Compute).unwrap();
        let resources = if storage {
            &metadata.images
        } else {
            &metadata.textures
        };
        assert_eq!(resources[0].array_length, 3);
        compiler.shutdown();
        drop((compiler, program));
    }
    drop((queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[derive(Clone, Copy)]
enum DescriptorWord {
    Lower32,
    Upper32,
}

fn indexed_runtime_input(
    host: HostCapabilities,
    query_mask: Option<u64>,
    descriptor_word: DescriptorWord,
    mixed: bool,
) -> CompilationInput {
    let mov = |register: u64, value: u32| 0x010000000007f000 | (u64::from(value) << 20) | register;
    let size = 4;
    let handle = 6;
    let store = (0x3bb6u64 << 50) | (4 << 48) | (8 << 8) | (7 << 16) | 4;
    // CB2 entries hold two words. Each lane selects one entry; lane 3 clamps to entry 2.
    let mut code = vec![
        0x4c98000000070008,
        (0x3c32u64 << 50) | (33 << 20) | (7 << 16) | 14,
        (0x0e12u64 << 50) | (3 << 20) | (7 << 16) | (14 << 8) | 16,
        0xef90000000000000
            | (size << 48)
            | (2 << 36)
            | (16 << 8)
            | (7 << 16)
            | 6
            | if matches!(descriptor_word, DescriptorWord::Upper32) {
                4 << 20
            } else {
                0
            },
        (0x0e12u64 << 50) | (2 << 20) | (7 << 16) | (14 << 8) | 20,
        0x5c10000001470808,
        0x5c98078000e70001,
        mov(2, 1),
    ];
    if let Some(mask) = query_mask {
        code.push(mov(7, 0));
        code.push((0x37d4u64 << 50) | (1 << 22) | (mask << 31) | (6 << 8) | (7 << 16) | 4);
    } else {
        code.push(
            (0x3740u64 << 50) | (2 << 28) | (handle << 20) | (1 << 31) | (1 << 8) | (7 << 16) | 4,
        );
    }
    code.push(store);
    if mixed {
        code.extend([
            mov(1, 1),
            mov(2, 1),
            (0x3700u64 << 50) | (2 << 28) | (1 << 31) | (1 << 8) | (7 << 16) | 4,
            mov(20, 16),
            0x5c10000001470808,
            store,
        ]);
    }
    code.push(0xe30000000007000f);
    let mut words = Vec::new();
    for chunk in code.chunks(3) {
        words.push(0);
        words.extend(chunk);
    }
    let mut lengths = [Some(65_536); 18];
    lengths[2] = Some(3);
    let static_texture = (
        TextureKey {
            constant_buffer_slot: -1,
            handle: 0,
        },
        TextureState {
            dimension: rspirv::spirv::Dim::Dim2D,
            array: false,
            multisample: false,
            shadow: false,
            format: rspirv::spirv::ImageFormat::Unknown,
            normalized_coordinates: true,
        },
    );
    CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &words,
            &[],
            ComputeState {
                local_size: [4, 1, 1],
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            ResourceCapture::capture(
                5,
                false,
                &lengths,
                1,
                1,
                if mixed {
                    std::slice::from_ref(&static_texture)
                } else {
                    &[]
                },
                TransformFeedback::Disabled,
            )
            .unwrap(),
        )
        .unwrap(),
        host,
        capture::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap()
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn indexed_runtime_query_preparation_excludes_support_buffers() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    for (query, descriptor_word) in [
        (None, DescriptorWord::Upper32),
        (Some(1), DescriptorWord::Lower32),
        (Some(2), DescriptorWord::Lower32),
        (Some(8), DescriptorWord::Lower32),
    ] {
        let program = prepare(
            &compiler,
            indexed_runtime_input(
                device.capabilities().shader_host(),
                query,
                descriptor_word,
                false,
            ),
        );
        assert!(
            program
                .guest_metadata(Stage::Compute)
                .unwrap()
                .support_buffer
                .is_none()
        );
    }
    compiler.shutdown();
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects and Khronos validation"]
fn indexed_runtime_arrays_separate_static_texture_scale() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let program = prepare(
        &compiler,
        indexed_runtime_input(
            device.capabilities().shader_host(),
            None,
            DescriptorWord::Lower32,
            true,
        ),
    );
    let metadata = program.guest_metadata(Stage::Compute).unwrap();
    assert!(metadata.support_buffer.is_some());
    assert_eq!(metadata.textures.len(), 2);
    assert_eq!(metadata.textures[0].array_length, 1);
    assert!(metadata.textures[0].usage.needs_scale_value);
    assert_eq!(metadata.textures[1].array_length, 3);
    assert!(metadata.textures[1].usage.resolution_scale_unsupported);
    compiler.shutdown();
    drop((compiler, program, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Khronos validation and SPIRV_VAL"]
fn indexed_dynamic_or_handles_keep_recorded_metadata() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut validated_groups = 0;
    for line in include_str!("../../../tests/fixtures/shader-texture-indexed-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = record["input"]["id"].as_str().unwrap();
        if !id.starts_with("indexed-cb-split-") {
            continue;
        }
        let words = record["input"]["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect::<Vec<_>>();
        let mut lengths = [Some(65_536); 18];
        lengths[2] = Some(3);
        let input = CompilationInput::compute(
            StageCapture::compute(
                jinnxd_shader::ShaderIsa::Maxwell,
                &words,
                &[],
                ComputeState {
                    local_size: [4, 1, 1],
                    local_memory_bytes: 0,
                    shared_memory_bytes: 0,
                },
                ResourceCapture::capture(
                    7,
                    false,
                    &lengths,
                    1,
                    1,
                    &[],
                    TransformFeedback::Disabled,
                )
                .unwrap(),
            )
            .unwrap(),
            device.capabilities().shader_host(),
            capture::policy(),
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                address_translation: jinnxd_shader::AddressTranslation::Tables,
                task_stage: jinnxd_shader::TaskStage::Native,
            },
        )
        .unwrap();
        let artifact = jinnxd_shader::spirv::compile_compute(&input).unwrap();
        assert!(artifact.metadata().warnings.is_empty(), "{id}");
        assert_eq!(artifact.metadata().textures.len(), 1, "{id}");
        let actual = &artifact.metadata().textures[0];
        let recorded_texture = &record["textures"][0];
        assert_eq!(
            (
                actual.key.constant_buffer_slot,
                actual.key.handle,
                actual.array_length,
                actual.binding.set,
                actual.binding.binding,
                actual.separate
            ),
            (
                recorded_texture["slot"].as_i64().unwrap() as i32,
                recorded_texture["handle"].as_i64().unwrap() as i32,
                recorded_texture["count"].as_u64().unwrap() as u32,
                recorded_texture["set"].as_u64().unwrap() as u32,
                recorded_texture["binding"].as_u64().unwrap() as u32,
                recorded_texture["separate"].as_bool().unwrap()
            ),
            "{id}: actual packed-key array declaration"
        );
        let recorded = record["spirv"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| word.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        for (name, words) in [
            ("recorded", recorded.as_slice()),
            ("emitted", artifact.words()),
        ] {
            spirv_val::validate(&format!("{id}-{name}"), words);
        }
        validated_groups += 1;
    }
    assert_eq!(validated_groups, 4);
    drop((queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, Khronos validation and SPIRV_VAL"]
fn indexed_texel_array_preserves_recorded_metadata() {
    let record: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/shader-texture-texel-array-spirv.jsonl"
    ))
    .unwrap();
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let words = record["input"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
        .collect::<Vec<_>>();
    let mut lengths = [Some(65_536); 18];
    lengths[2] = Some(3);
    let input = CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &words,
            &[],
            ComputeState {
                local_size: [4, 1, 1],
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            ResourceCapture::capture(1, false, &lengths, 1, 1, &[], TransformFeedback::Disabled)
                .unwrap(),
        )
        .unwrap(),
        device.capabilities().shader_host(),
        capture::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
            address_translation: jinnxd_shader::AddressTranslation::Tables,
            task_stage: jinnxd_shader::TaskStage::Native,
        },
    )
    .unwrap();
    let artifact = jinnxd_shader::spirv::compile_compute(&input).unwrap();
    let resource = &artifact.metadata().textures[0];
    assert_eq!(artifact.metadata().textures.len(), 1);
    assert_eq!(
        (
            resource.key.constant_buffer_slot,
            resource.key.handle,
            resource.array_length
        ),
        (2, 0, 3)
    );
    assert_eq!(
        resource.shape.unwrap().dimension,
        rspirv::spirv::Dim::DimBuffer
    );
    assert_eq!(
        resource.binding.set,
        record["textures"][0]["set"].as_u64().unwrap() as u32
    );
    assert_eq!(
        resource.binding.binding,
        record["textures"][0]["binding"].as_u64().unwrap() as u32
    );
    assert!(artifact.metadata().warnings.is_empty());
    drop((queue, device, instance));
}
