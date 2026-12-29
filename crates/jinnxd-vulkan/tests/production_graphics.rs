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
use ash::vk;
use jinnxd_shader::{Stage, spirv::compile_graphics};
use jinnxd_vulkan::{Device, Instance, compute::*, graphics::*};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn validate(words: &[u32]) {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "graphics-{}-{}.spv",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::write(
        &path,
        words
            .iter()
            .flat_map(|w| w.to_le_bytes())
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
            ProgramStatus::Pending if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(1))
            }
            ProgramStatus::Pending => panic!("graphics compilation deadline"),
        }
    }
}
#[test]
#[ignore = "requires native shader objects, geometry/tessellation, transform feedback, Vulkan validation and SPIRV_VAL"]
fn captured_stages_keep_validity_and_host_admission() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let selected = std::env::var("JINNXD_STAGE_CASE").ok();
    let mut compared = 0;
    for line in include_str!("../../../tests/fixtures/shader-stage-pipeline-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        if selected.as_ref().is_some_and(|selected| selected != id) {
            continue;
        }
        if !(matches!(
            id,
            "stage-geometry-triangle"
                | "stage-geometry-builtins"
                | "stage-geometry-swizzle"
                | "stage-geometry-depth-remap"
                | "stage-tessellation-geometry"
                | "stage-tessellation-builtins"
        ) || id.contains("-review-")
            || id.starts_with("stage-tessellation-1")
            || id.starts_with("stage-tessellation-0")
            || id.starts_with("stage-tessellation-2"))
        {
            continue;
        }
        compared += 1;
        let captured = capture::recorded_with_textures(
            input,
            device.capabilities().shader_host(),
            &texture_capture::states(input),
        );
        let translated = compile_graphics(&captured).unwrap();
        for shader in translated.stages() {
            validate(shader.words());
        }
        if captured.host() != &device.capabilities().shader_host() {
            assert_eq!(id, "stage-geometry-depth-remap");
            assert!(matches!(
                compiler
                    .try_prepare_program(ProgramSource::guest(captured).unwrap(), Priority::Demand),
                Err(ProgramCompileRejected {
                    reason: CompileRejectReason::InvalidInput,
                    ..
                })
            ));
        }
    }
    assert!(compared > 0, "no selected stage fixture");
    compiler.shutdown();
    drop((compiler, queue, device, instance));
}
#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn owned_maxwell_graphics_and_memory_barriers_emit_valid_spirv() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    let memory = (0x3be6u64 << 50) | (1 << 8) | (7 << 16);
    let with_memory_barriers = capture::group(
        host,
        capture::stage(
            Stage::Vertex,
            &[
                0xefd9_8000_0807_ff00,
                0xeff1_8000_0707_ff00,
                memory,
                capture::EXIT,
            ],
            capture::state(),
            0,
            0,
        ),
        capture::stage(
            Stage::Fragment,
            &[
                capture::mov(0, 1f32.to_bits()),
                capture::mov(1, 0),
                capture::mov(2, 0),
                capture::mov(3, 1f32.to_bits()),
                memory,
                capture::EXIT,
            ],
            capture::state(),
            15,
            0,
        ),
    );
    for input in [capture::capture(host), with_memory_barriers] {
        for shader in compile_graphics(&input).unwrap().stages() {
            validate(shader.words());
        }
    }
    drop((queue, device, instance));
}
/// An Ampere stage: the 128-byte version 4 header of `dword0` with
/// `fragment` header words 6 and 18, then `code`.
fn ampere_stage(dword0: u64, fragment: [u64; 2], code: &[[u64; 2]]) -> jinnxd_shader::StageCapture {
    let mut words = vec![0; 16];
    words[0] = dword0;
    words[3] = fragment[0];
    words[9] = fragment[1];
    words.extend(code.iter().flatten());
    jinnxd_shader::StageCapture::graphics(
        jinnxd_shader::ShaderIsa::Ampere,
        &words,
        &[],
        capture::state(),
        jinnxd_shader::ResourceCapture::capture(
            0,
            false,
            &[None; 18],
            0,
            0,
            &[],
            jinnxd_shader::TransformFeedback::Disabled,
        )
        .unwrap(),
    )
    .unwrap()
}

#[test]
#[ignore = "requires native shader objects and Vulkan validation"]
fn ampere_root_tables_have_native_bindings() {
    const SCHEDULE: u64 = 0x000f_e200_0000_0000;
    const EXIT: [u64; 2] = [0x794d, 0x000f_ea00_0380_0000];
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    // MOV R0, c[0x19][0x8]; AST a[0x70], R0: root table 1 to Position.x.
    let vertex = ampere_stage(
        (4 << 5) | (1 << 10) | 1,
        [0, 0],
        &[
            [(0x19 << 54) | (8 << 38) | 0x7a02, SCHEDULE | 0xf00],
            [0x0000_7000_ff00_7322, SCHEDULE | 0xff],
            EXIT,
        ],
    );
    let fragment = ampere_stage((5 << 10) | (4 << 5) | 2, [0, 0], &[EXIT]);
    let input = capture::group(device.capabilities().shader_host(), vertex, fragment);
    let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let program = prepare(&compiler, ProgramSource::guest(input).unwrap());
    drop((program, compiler, queue, device, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn ampere_attribute_stages_emit_valid_admitted_spirv() {
    const SCHEDULE: u64 = 0x000f_e200_0000_0000;
    const EXIT: [u64; 2] = [0x794d, 0x000f_ea00_0380_0000];
    let instance = Instance::new(&[], true).unwrap();
    let validation = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let host = device.capabilities().shader_host();
    // ALD.128 R0, a[0x80]; AST.128 a[0x70], R0; ALD.128 R4, a[0x90];
    // AST.128 a[0x80], R4: input 0 to Position and input 1 to output 0.
    let vertex = ampere_stage(
        (4 << 5) | (1 << 10) | 1,
        [0, 0],
        &[
            [0x0000_80ff_ff00_7321, SCHEDULE | 0xc00],
            [0x0000_7000_ff00_7322, SCHEDULE | 0xcff],
            [0x0000_90ff_ff04_7321, SCHEDULE | 0xc00],
            [0x0000_8004_ff00_7322, SCHEDULE | 0xcff],
            EXIT,
        ],
    );
    // IPA.PASS R0..R3, a[0x80..0x8c] of a perspective input 0; @P0 KILL;
    // color target 0 from R0..R3.
    let interpolate = |register: u64, word: u64| {
        [
            0x0000_00ff_ff00_7326 | (register << 16),
            SCHEDULE | 0xe_0000 | (0x20 + word),
        ]
    };
    let fragment = ampere_stage(
        (5 << 10) | (4 << 5) | 2,
        [0xaa, 0xf],
        &[
            interpolate(0, 0),
            interpolate(1, 1),
            interpolate(2, 2),
            interpolate(3, 3),
            [0x0000_0000_0000_095b, 0x000f_ea00_0380_0000],
            EXIT,
        ],
    );
    let input = capture::group(host, vertex, fragment);
    let translated = compile_graphics(&input).unwrap();
    for shader in translated.stages() {
        validate(shader.words());
    }
    let discards = |words: &[u32]| {
        let mut offset = 5;
        std::iter::from_fn(|| {
            let word = *words.get(offset)?;
            offset += (word >> 16).max(1) as usize;
            Some(word & 0xffff)
        })
        .any(|opcode| matches!(opcode, 252 | 4416 | 5380))
    };
    assert!(discards(translated.stages()[1].words()));
    assert_eq!(translated.stages()[1].metadata().fragment_output_map, 15);
    let compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let program = prepare(&compiler, ProgramSource::guest(input).unwrap());
    assert_eq!(
        program.guest_metadata(Stage::Fragment).unwrap(),
        translated.stages()[1].metadata()
    );
    drop((program, compiler, queue, device, instance));
    assert!(
        validation.messages().is_empty(),
        "{:?}",
        validation.messages()
    );
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn fragment_lod_offset_captures_emit_valid_spirv() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    for line in include_str!("../../../tests/fixtures/shader-graphics-texture-spirv.jsonl").lines()
    {
        let reference: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &reference["input"];
        let captured = capture::recorded_with_textures(
            input,
            device.capabilities().shader_host(),
            &texture_capture::states(input),
        );
        for shader in compile_graphics(&captured).unwrap().stages() {
            validate(shader.words());
        }
    }
    drop((queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn sampled_texture_fragment_captures_emit_valid_spirv() {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    for line in include_str!("../../../tests/fixtures/shader-graphics-sampled-spirv.jsonl")
        .lines()
        .chain(include_str!("../../../tests/fixtures/shader-control-graphics-spirv.jsonl").lines())
    {
        let reference: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &reference["input"];
        let captured = capture::recorded_with_textures(
            input,
            device.capabilities().shader_host(),
            &texture_capture::states(input),
        );
        for shader in compile_graphics(&captured).unwrap().stages() {
            validate(shader.words());
        }
    }
    drop((queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn implicit_lod_branch_and_discard_captures_emit_valid_spirv() {
    // Built on sampled-fragment-control-selection: R1/R2 hold the pixel
    // centre over 16, R4 the pixel x and P0 = x < R5. The branch and discard
    // boundaries fall between quads, so every surviving quad samples with
    // complete derivatives and level 0.
    let reference: serde_json::Value = serde_json::from_str(
        include_str!("../../../tests/fixtures/shader-control-graphics-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    let mov32i = |register: u64, value: f32| {
        0x0100_0000_0007_f000 | (u64::from(value.to_bits()) << 20) | register
    };
    let branch =
        |predicate: u64, offset: u64| 0xe240_0000_0000_000f | (predicate << 16) | (offset << 20);
    let prologue = [
        0,
        0xefd8_0000_0707_ff01,
        0xefd8_0000_0747_ff02,
        mov32i(10, 1.0 / 16.0),
        0,
        0x5c68_0000_00a7_0101,
        0x5c68_0000_00a7_0202,
        0xefd8_0000_0707_ff04,
        0,
    ];
    let sample = 0xc000_0000_aff7_0100;
    let epilogue = [
        mov32i(12, 1.0 / 32.0),
        0x5c68_0000_00c7_0000,
        0,
        mov32i(1, 0.0),
        mov32i(2, 0.0),
        mov32i(3, 1.0),
        0,
        0xe300_0000_0007_000f,
    ];
    // P0 = x < 8; x < 8 samples at the pixel centre, x >= 8 at u = 0.75.
    let branches = [
        mov32i(5, 8.0),
        0x5b62_0380_0057_0407,
        branch(0, 0x28),
        0,
        mov32i(1, 0.75),
        sample,
        branch(7, 0x10),
        0,
        sample,
    ];
    // P0 = x < 4 discards, then every remaining pixel samples at its centre.
    let discard = [
        mov32i(5, 4.0),
        0x5b62_0380_0057_0407,
        0xe330_0000_0000_000f,
        0,
        sample,
    ];
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    for (name, body) in [("branches", &branches[..]), ("discard", &discard[..])] {
        let mut input = reference["input"].clone();
        let mut words: Vec<u64> = input["fragment_words"].as_array().unwrap()[..10]
            .iter()
            .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect();
        words[0] |= 1 << 15;
        words.extend(prologue.iter().chain(body).chain(&epilogue));
        let id = format!("sampled-fragment-control-{name}");
        input["id"] = id.clone().into();
        input["fragment_words"] = words.iter().map(|word| format!("{word:016x}")).collect();
        let captured = capture::recorded_with_textures(
            &input,
            device.capabilities().shader_host(),
            &texture_capture::states(&input),
        );
        let fragment = compile_graphics(&captured)
            .unwrap()
            .stages()
            .iter()
            .find(|shader| shader.stage() == Stage::Fragment)
            .unwrap()
            .words()
            .to_vec();
        validate(&fragment);
    }
    drop((queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, transform feedback, Vulkan validation and SPIRV_VAL"]
fn owned_feedback_matches_worker_metadata_and_declarations() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    for line in include_str!("../../../tests/fixtures/shader-graphics-feedback-spirv.jsonl").lines()
    {
        let reference: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &reference["input"];
        let id = input["id"].as_str().unwrap();
        if std::env::var("SHADER_FEEDBACK_CASE_ONLY").is_ok_and(|selected| selected != id) {
            continue;
        }
        let captured = capture::recorded(input, device.capabilities().shader_host());
        let translated = compile_graphics(&captured).unwrap();
        for shader in translated.stages() {
            validate(shader.words());
        }
        let declarations: Vec<_> = translated.stages()[0]
            .metadata()
            .transform_feedback
            .as_ref()
            .unwrap()
            .iter()
            .map(|declaration| {
                (
                    declaration.buffer,
                    declaration.stride,
                    declaration.data_size,
                )
            })
            .collect();
        assert!(
            translated.stages()[1]
                .metadata()
                .transform_feedback
                .is_none()
        );
        if captured.host() != &device.capabilities().shader_host() {
            assert_eq!(id, "feedback-depth-remap");
            assert!(matches!(
                compiler
                    .try_prepare_program(ProgramSource::guest(captured).unwrap(), Priority::Demand),
                Err(ProgramCompileRejected {
                    reason: CompileRejectReason::InvalidInput,
                    ..
                })
            ));
        } else if id != "feedback-depth-remap" {
            let rust = prepare(&compiler, ProgramSource::guest(captured).unwrap());
            assert_eq!(
                rust.guest_metadata(Stage::Vertex).unwrap(),
                translated.stages()[0].metadata()
            );
            assert!(
                rust.guest_metadata(Stage::Fragment)
                    .unwrap()
                    .transform_feedback
                    .is_none()
            );
        }
        for shader in reference["stages"].as_array().unwrap() {
            if shader["stage"] == "Vertex" {
                let words: Vec<_> = shader["spirv"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|word| word.as_u64().unwrap() as u32)
                    .collect();
                let emitted: Vec<_> = capture::feedback_declarations(&words)
                    .into_iter()
                    .map(|declaration| {
                        (
                            declaration.buffer,
                            declaration.stride,
                            declaration.data_size,
                        )
                    })
                    .collect();
                assert_eq!(emitted, declarations, "{id}");
            }
        }
    }
    compiler.shutdown();
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, transform feedback, Vulkan validation and SPIRV_VAL"]
fn owned_vertex_pairs_match_worker_metadata_and_declarations() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    for line in include_str!("../../../tests/fixtures/shader-vertex-pair-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        if record["validation"] != "source-valid" {
            continue;
        }
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        let captured = capture::recorded(input, device.capabilities().shader_host());
        let translated = compile_graphics(&captured).unwrap();
        let declarations: Vec<_> = translated.stages()[0]
            .metadata()
            .transform_feedback
            .as_ref()
            .unwrap()
            .iter()
            .map(|d| (d.buffer, d.stride, d.data_size))
            .collect();
        for shader in translated.stages() {
            validate(shader.words());
        }
        // The worker owns the capture after this call; no adapter storage remains borrowed.
        let rust = prepare(&compiler, ProgramSource::guest(captured).unwrap());
        assert_eq!(
            rust.guest_metadata(Stage::Vertex).unwrap(),
            translated.stages()[0].metadata(),
            "{id}"
        );
        for shader in record["stages"].as_array().unwrap() {
            if shader["stage"] == "Vertex" {
                let words: Vec<_> = shader["spirv"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|word| word.as_u64().unwrap() as u32)
                    .collect();
                let emitted: Vec<_> = capture::feedback_declarations(&words)
                    .into_iter()
                    .map(|d| (d.buffer, d.stride, d.data_size))
                    .collect();
                assert_eq!(emitted, declarations, "{id}");
            }
        }
    }
    compiler.shutdown();
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, transform feedback, Vulkan validation and SPIRV_VAL"]
fn normalized_programs_keep_validity_admission_and_metadata() {
    compare_program_compilation(|instance| Device::headless(instance).unwrap());
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires a real feedback-disabled device, shader objects, Vulkan validation and SPIRV_VAL"]
fn software_feedback_keeps_compiler_policy_and_metadata() {
    compare_program_compilation(|instance| {
        let device =
            jinnxd_vulkan::fault::device_without_feedback_and_primitive_queries(instance).unwrap();
        assert!(!device.0.enabled_features().transform_feedback);
        assert!(!device.0.capabilities().shader_host().transform_feedback);
        device
    });
}

fn compare_program_compilation(
    create_device: impl FnOnce(&Arc<Instance>) -> (Arc<Device>, jinnxd_vulkan::Queue),
) {
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = create_device(&instance);
    let feedback_emulated = !device.enabled_features().transform_feedback;
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    for line in include_str!("../../../tests/fixtures/shader-program-normalization-spirv.jsonl")
        .lines()
        .chain(include_str!("../../../tests/fixtures/shader-input-analysis-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-optimizer-history-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-compiler-boundary-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-program-flow-spirv.jsonl").lines())
        .chain(
            include_str!("../../../tests/fixtures/shader-program-flow-review-spirv.jsonl").lines(),
        )
        .chain(include_str!("../../../tests/fixtures/shader-stage-state-spirv.jsonl").lines())
        .chain(
            include_str!("../../../tests/fixtures/shader-derivative-pattern-spirv.jsonl").lines(),
        )
        .chain(
            include_str!("../../../tests/fixtures/shader-graphics-interlock-spirv.jsonl").lines(),
        )
        .chain(include_str!("../../../tests/fixtures/shader-attribute-indexed-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-feedback-emulated-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-compiler-final-spirv.jsonl").lines())
        .chain(
            include_str!("../../../tests/fixtures/shader-compiler-remaining-spirv.jsonl").lines(),
        )
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        if id == "input-analysis-float64-fallback-helper" {
            continue;
        }
        if id.starts_with("vtg-compiler-") {
            continue;
        }
        if std::env::var_os("SHADER_COMPILER_REMAINING_ONLY").is_some()
            && id != "compiler-fixed-clip-feedback"
        {
            continue;
        }
        if std::env::var_os("SHADER_HOISTED_DERIVATIVES_ONLY").is_some()
            && id != "sampled-fragment-hoisted-bias"
        {
            continue;
        }
        if (id == "feedback-emulated-vertex") != feedback_emulated {
            continue;
        }
        if std::env::var_os("SHADER_ATTRIBUTE_INDEXED_ONLY").is_some()
            && !id.starts_with("attribute-indexed-")
        {
            continue;
        }
        if std::env::var_os("SHADER_INTERLOCK_CALLER_ONLY").is_some()
            && !id.starts_with("fragment-interlock-")
        {
            continue;
        }
        if std::env::var_os("SHADER_DERIVATIVE_PATTERN_ONLY").is_some()
            && id != "gradient-derivative-pattern"
        {
            continue;
        }
        if std::env::var_os("SHADER_STAGE_STATE_ONLY").is_some() && !id.starts_with("stage-state-")
        {
            continue;
        }
        if std::env::var_os("SHADER_PROGRAM_FLOW_ONLY").is_some()
            && !id.starts_with("program-flow-")
        {
            continue;
        }
        let captured = capture::recorded_with_textures(
            input,
            device.capabilities().shader_host(),
            &texture_capture::states(input),
        );
        let translated = compile_graphics(&captured).unwrap();
        if id.starts_with("fragment-interlock-")
            && captured.host() != &device.capabilities().shader_host()
        {
            for shader in translated.stages() {
                validate(shader.words());
            }
            for shader in record["stages"].as_array().unwrap() {
                let words: Vec<_> = shader["spirv"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|word| word.as_u64().unwrap() as u32)
                    .collect();
                validate(&words);
            }
            let rejected = compiler
                .try_prepare_program(ProgramSource::guest(captured).unwrap(), Priority::Demand)
                .expect_err("captured host mismatch must reject");
            assert_eq!(rejected.reason, CompileRejectReason::InvalidInput);
            eprintln!("{id}: captured-host mismatch rejected");
            continue;
        }

        for shader in translated.stages() {
            validate(shader.words());
        }
        let raw_shuffle = id.starts_with("input-analysis-warp-shuffle-");
        if raw_shuffle
            && !device
                .capabilities()
                .subgroups
                .stages
                .contains(vk::ShaderStageFlags::VERTEX)
        {
            for shader in record["stages"].as_array().unwrap() {
                let words: Vec<_> = shader["spirv"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|word| word.as_u64().unwrap() as u32)
                    .collect();
                validate(&words);
            }
            assert_eq!(captured.host(), &device.capabilities().shader_host());
            let ticket = compiler
                .try_prepare_program(ProgramSource::guest(captured).unwrap(), Priority::Demand)
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                match ticket.poll() {
                    ProgramStatus::Failed(error)
                        if matches!(
                            error.as_ref(),
                            jinnxd_vulkan::Error::Unsupported(
                                "guest subgroup width, stage or operations"
                            )
                        ) =>
                    {
                        eprintln!("{id}: vertex subgroup preparation rejected");
                        break;
                    }
                    ProgramStatus::Pending if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(1))
                    }
                    other => {
                        panic!("{id}: expected native subgroup stage rejection, got {other:?}")
                    }
                }
            }
            continue;
        }
        if captured.host() != &device.capabilities().shader_host() {
            assert!(
                matches!(
                    compiler.try_prepare_program(
                        ProgramSource::guest(captured).unwrap(),
                        Priority::Demand
                    ),
                    Err(ProgramCompileRejected {
                        reason: CompileRejectReason::InvalidInput,
                        ..
                    })
                ),
                "{id}: host mismatch"
            );
            continue;
        }
        let rust = prepare(&compiler, ProgramSource::guest(captured).unwrap());
        if feedback_emulated {
            assert!(
                rust.guest_metadata(Stage::Vertex)
                    .unwrap()
                    .uses_draw_parameters
            );
            assert!(rust.vertex_as_compute().is_none());
        }
        if let Some(metadata) = rust.guest_metadata(Stage::Vertex) {
            assert_eq!(
                metadata,
                translated.stages()[0].metadata(),
                "{id}: worker metadata"
            );
        }
    }
    compiler.shutdown();
    drop((compiler, queue, device, instance));
}

#[test]
#[ignore = "requires native shader objects, transform feedback, Vulkan validation and SPIRV_VAL"]
fn feedback_attribution_separates_earlier_and_final_stages() {
    use jinnxd_shader::{
        CompilationInput, ResourceCapture, StageCapture, StageParameters, TransformFeedback,
    };
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) = Device::headless(&instance).unwrap();
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let record: serde_json::Value =
        include_str!("../../../tests/fixtures/shader-program-normalization-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "geometry-passthrough-private-return")
            .unwrap();
    let captured = capture::recorded(&record["input"], device.capabilities().shader_host());
    let words: Vec<_> = record["input"]["geometry_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
        .collect();
    let mut stages = captured.stages().to_vec();
    let StageParameters::Graphics { state, .. } = stages[1].parameters() else {
        unreachable!()
    };
    stages[1] = StageCapture::graphics(
        jinnxd_shader::ShaderIsa::Maxwell,
        &words,
        &[],
        (**state).clone(),
        ResourceCapture::capture(
            0,
            false,
            &[None; 18],
            0,
            0,
            &[],
            TransformFeedback::Disabled,
        )
        .unwrap(),
    )
    .unwrap();
    let captured = CompilationInput::graphics(
        stages,
        None,
        *captured.host(),
        captured.bindings(),
        captured.options(),
    )
    .unwrap();
    let translated = compile_graphics(&captured).unwrap();
    assert!(
        translated.stages()[0]
            .metadata()
            .transform_feedback
            .is_some()
    );
    assert!(
        translated.stages()[1]
            .metadata()
            .transform_feedback
            .is_none()
    );
    for shader in translated.stages() {
        validate(shader.words());
    }
    let program = prepare(&compiler, ProgramSource::guest(captured).unwrap());
    assert!(
        program
            .guest_metadata(Stage::Vertex)
            .unwrap()
            .transform_feedback
            .is_some()
    );
    assert!(
        program
            .guest_metadata(Stage::Geometry)
            .unwrap()
            .transform_feedback
            .is_none()
    );
    compiler.shutdown();
    drop((program, compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[cfg(feature = "fault-injection")]
fn graphics_transform_owned_program(case: &str) {
    for line in
        include_str!("../../../tests/fixtures/shader-graphics-transforms-spirv.jsonl").lines()
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = record["input"]["id"].as_str().unwrap();
        if id != case {
            continue;
        }
        let input = &record["input"];
        let flag = |name: &str| input[name].as_bool().unwrap_or(false);
        let instance = Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = jinnxd_vulkan::fault::device_for_graphics_transforms(
            &instance,
            !flag("vertex_as_compute"),
            !flag("geometry_as_compute"),
            !flag("layer_geometry"),
        )
        .unwrap();
        let host = device.capabilities().shader_host();
        assert_eq!(
            host.vertex_store_and_atomics,
            device.enabled_features().vertex_pipeline_stores_and_atomics
        );
        assert_eq!(
            host.geometry_shaders,
            device.enabled_features().geometry_shader
        );
        assert_eq!(
            host.layer_vertex_tessellation,
            device.enabled_features().shader_output_layer
        );
        let captured = capture::recorded(input, host);
        assert_eq!(*captured.host(), host, "{id}: exact owned admission policy");
        let translated = compile_graphics(&captured).unwrap();
        for shader in translated
            .stages()
            .iter()
            .chain(translated.vertex_as_compute())
            .chain(translated.geometry_as_compute())
        {
            validate(shader.words());
        }
        for shader in record["stages"]
            .as_array()
            .unwrap()
            .iter()
            .chain(
                record
                    .get("vertex_as_compute")
                    .filter(|value| !value.is_null()),
            )
            .chain(
                record
                    .get("geometry_as_compute")
                    .filter(|value| !value.is_null()),
            )
        {
            let words: Vec<_> = shader["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| word.as_u64().unwrap() as u32)
                .collect();
            validate(&words);
        }
        let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
        let ticket = compiler
            .try_prepare_program(ProgramSource::guest(captured).unwrap(), Priority::Demand)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let program = loop {
            match ticket.poll() {
                ProgramStatus::Ready(program) => break program,
                ProgramStatus::Pending if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(1))
                }
                status => panic!("{id}: complete owned program expected, got {status:?}"),
            }
        };
        let child = program.vertex_as_compute().cloned();
        let geometry = program.geometry_as_compute().cloned();
        assert_eq!(
            child.is_some(),
            !record["vertex_as_compute"].is_null(),
            "{id}"
        );
        assert_eq!(
            geometry.is_some(),
            !record["geometry_as_compute"].is_null(),
            "{id}"
        );
        for companion in child.iter().chain(&geometry) {
            assert_eq!(companion.local_size(), Some([32, 32, 1]));
        }
        compiler.shutdown();
        drop((program, ticket, child, geometry));
        drop((compiler, queue, device, instance));
        assert!(log.messages().is_empty(), "{id}: {:?}", log.messages());
        return;
    }
    panic!("missing transform case {case}");
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn vertex_transform_keeps_device_policy_and_child_quota() {
    graphics_transform_owned_program("vtg-vertex-store");
}

#[cfg(feature = "fault-injection")]
fn vertex_storage_requires_stores(words: &[u32]) -> bool {
    use rspirv::{
        dr::Operand,
        spirv::{Decoration, Op, StorageClass},
    };
    let module = rspirv::dr::load_words(words).unwrap();
    let storage_blocks: std::collections::BTreeSet<_> = module
        .annotations
        .iter()
        .filter_map(|instruction| {
            if instruction.class.opcode == Op::Decorate
                && let [
                    Operand::IdRef(id),
                    Operand::Decoration(Decoration::BufferBlock),
                ] = &instruction.operands[..]
            {
                Some(*id)
            } else {
                None
            }
        })
        .collect();
    let storage_pointers: std::collections::BTreeSet<_> = module
        .types_global_values
        .iter()
        .filter_map(|instruction| {
            if instruction.class.opcode == Op::TypePointer
                && let [
                    Operand::StorageClass(StorageClass::Uniform),
                    Operand::IdRef(block),
                ] = &instruction.operands[..]
                && storage_blocks.contains(block)
            {
                instruction.result_id
            } else {
                None
            }
        })
        .collect();
    let readonly: std::collections::BTreeSet<_> = module
        .annotations
        .iter()
        .filter_map(|instruction| {
            if instruction.class.opcode == Op::Decorate
                && let [
                    Operand::IdRef(id),
                    Operand::Decoration(Decoration::NonWritable),
                ] = &instruction.operands[..]
            {
                Some(*id)
            } else {
                None
            }
        })
        .collect();
    module.types_global_values.iter().any(|instruction| {
        instruction.class.opcode == Op::Variable
            && (instruction.operands.first()
                == Some(&Operand::StorageClass(StorageClass::StorageBuffer))
                || instruction
                    .result_type
                    .is_some_and(|pointer| storage_pointers.contains(&pointer)))
            && !readonly.contains(&instruction.result_id.unwrap())
    })
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn graphics_transforms_keep_policy_and_check_host_admission() {
    for line in include_str!("../../../tests/fixtures/shader-graphics-transforms-spirv.jsonl")
        .lines()
        .chain(
            include_str!("../../../tests/fixtures/shader-compiler-remaining-spirv.jsonl").lines(),
        )
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        if id == "compiler-fixed-clip-feedback" {
            continue;
        }
        if std::env::var_os("SHADER_COMPILER_REMAINING_ONLY").is_some()
            && id != "vtg-compiler-vertex-a-indexed"
        {
            continue;
        }
        let flag = |name: &str| input[name].as_bool().unwrap_or(false);
        let instance = Instance::new(&[], true).unwrap();
        let (device, queue) = jinnxd_vulkan::fault::device_for_graphics_transforms(
            &instance,
            !flag("vertex_as_compute"),
            !flag("geometry_as_compute"),
            !flag("layer_geometry"),
        )
        .unwrap();
        let host = device.capabilities().shader_host();
        assert_eq!(
            host.vertex_store_and_atomics,
            device.enabled_features().vertex_pipeline_stores_and_atomics
        );
        assert_eq!(
            host.geometry_shaders,
            device.enabled_features().geometry_shader
        );
        assert_eq!(
            host.layer_vertex_tessellation,
            device.enabled_features().shader_output_layer
        );
        let captured = capture::recorded(input, host);
        assert_eq!(*captured.host(), host);
        let translated = compile_graphics(&captured).unwrap();
        for shader in translated
            .stages()
            .iter()
            .chain(translated.vertex_as_compute())
            .chain(translated.geometry_as_compute())
        {
            validate(shader.words());
        }
        let graphics: Vec<_> = record["stages"].as_array().unwrap().iter().collect();
        let reference_needs_stores = graphics.iter().any(|shader| {
            let words: Vec<_> = shader["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| word.as_u64().unwrap() as u32)
                .collect();
            shader["stage"] == "Vertex" && vertex_storage_requires_stores(&words)
        });
        if !host.vertex_store_and_atomics {
            for shader in translated
                .stages()
                .iter()
                .filter(|shader| shader.stage() == Stage::Vertex)
            {
                assert!(
                    !vertex_storage_requires_stores(shader.words()),
                    "{id}: disabled-device vertex declarations are read-only"
                );
            }
        }
        let separate_reference = reference_needs_stores && !host.vertex_store_and_atomics;
        if separate_reference {
            // The recorded read-only storage variable lacks NonWritable.
            // That module needs a separate device with vertex stores enabled.
            assert!(matches!(
                id,
                "vtg-vertex-store" | "vtg-compiler-vertex-a-indexed"
            ));
            let (reference_device, reference_queue) =
                jinnxd_vulkan::fault::device_for_graphics_transforms(
                    &instance,
                    true,
                    !flag("geometry_as_compute"),
                    !flag("layer_geometry"),
                )
                .unwrap();
            assert!(
                reference_device
                    .enabled_features()
                    .vertex_pipeline_stores_and_atomics
            );
            assert!(
                reference_device
                    .capabilities()
                    .shader_host()
                    .vertex_store_and_atomics
            );
            let mut reference_compiler =
                ComputeCompiler::new(reference_device.clone(), CompileLimits::default()).unwrap();
            let mut reference_host = reference_device.capabilities().shader_host();
            reference_host.vertex_store_and_atomics = false;
            assert_eq!(
                reference_host, host,
                "{id}: reference policy differs only in required stores feature"
            );
            assert!(
                matches!(
                    reference_compiler.try_prepare_program(
                        ProgramSource::guest(captured).unwrap(),
                        Priority::Demand
                    ),
                    Err(ProgramCompileRejected {
                        reason: CompileRejectReason::InvalidInput,
                        ..
                    })
                ),
                "{id}: production capture rejects the different enabled host"
            );
            reference_compiler.shutdown();
            drop((reference_compiler, reference_queue, reference_device));
        }
        drop((queue, device, instance));
    }
}
#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn geometry_transform_keeps_device_policy_and_child_quota() {
    graphics_transform_owned_program("vtg-geometry-triangle");
}
#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn layer_transform_owned_program_matches_device_policy() {
    graphics_transform_owned_program("layer-generated-geometry");
}

#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn invalid_layer_conversion_releases_quota_and_allows_retry() {
    let record: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/shader-graphics-transform-combined-spirv.jsonl"
    ))
    .unwrap();
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, queue) =
        jinnxd_vulkan::fault::device_for_graphics_transforms(&instance, false, true, false)
            .unwrap();
    let host = device.capabilities().shader_host();
    assert!(!host.vertex_store_and_atomics && !host.layer_vertex_tessellation);
    assert_eq!(
        host.vertex_store_and_atomics,
        device.enabled_features().vertex_pipeline_stores_and_atomics
    );
    assert_eq!(
        host.layer_vertex_tessellation,
        device.enabled_features().shader_output_layer
    );
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    let ticket = compiler
        .try_prepare_program(
            ProgramSource::guest(capture::recorded(&record["input"], host)).unwrap(),
            Priority::Demand,
        )
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match ticket.poll() {
            ProgramStatus::Failed(error)
                if matches!(
                    error.as_ref(),
                    jinnxd_vulkan::Error::GuestShader(
                        jinnxd_shader::spirv::ShaderError::UnsupportedState(
                            "vertex compute Layer emulation (invalid SPIR-V)"
                        )
                    )
                ) =>
            {
                break;
            }
            ProgramStatus::Pending if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(1))
            }
            status => {
                panic!("invalid combined artifact must fail before creation: {status:?}")
            }
        }
    }
    drop(ticket);
    let mut unaffected: serde_json::Value = serde_json::from_str(
        include_str!("../../../tests/fixtures/shader-graphics-transforms-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    unaffected["input"]["layer_geometry"] = true.into();
    let captured = capture::recorded(&unaffected["input"], host);
    assert_eq!(*captured.host(), host);
    let translated = compile_graphics(&captured).unwrap();
    for shader in translated
        .stages()
        .iter()
        .chain(translated.vertex_as_compute())
    {
        validate(shader.words());
    }
    let program = prepare(&compiler, ProgramSource::guest(captured).unwrap());
    let child = program.vertex_as_compute().unwrap().clone();
    assert!(program.geometry_as_compute().is_none());
    compiler.shutdown();
    drop(program);
    drop(child);
    drop((compiler, queue, device, instance));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
