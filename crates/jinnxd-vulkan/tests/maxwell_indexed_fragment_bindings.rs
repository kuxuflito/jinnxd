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
#[path = "../../jinnxd-shader/tests/common/system_capture.rs"]
mod system_capture;
#[expect(
    dead_code,
    reason = "shared capture helpers are imported by tests that use only part of their API"
)]
#[path = "../../jinnxd-shader/tests/common/texture_capture.rs"]
mod texture_capture;

use jinnxd_shader::{
    CompilationInput, HostCapabilities, ResourceCapture, Stage, StageCapture, TextureKey,
    TransformFeedback, spirv::compile_graphics,
};
use jinnxd_vulkan::{Device, Instance, compute::*};
use serde_json::Value;

fn references() -> Vec<Value> {
    include_str!("../../../tests/fixtures/shader-graphics-indexed-spirv.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn recorded(input: &Value, mut host: HostCapabilities) -> CompilationInput {
    host.shader_non_uniform_indexing = input["non_uniform_indexing"].as_bool().unwrap();
    host.quad_divergent_implicit_lod = input["quad_divergent_implicit_lod"].as_bool().unwrap();
    host.gather_bias_precision = input["gather_bias_precision"]
        .as_u64()
        .unwrap()
        .try_into()
        .unwrap();
    let textures = texture_capture::states(input);
    let mut lengths = [Some(65_536); 18];
    lengths[2] = Some(input["texture_array_lengths"]["2"].as_u64().unwrap() as u32);
    let stages = ["vertex_words", "fragment_words"].map(|name| {
        let words: Vec<_> = input[name]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect();
        StageCapture::graphics(
            jinnxd_shader::ShaderIsa::Maxwell,
            &words,
            &[],
            capture::state(),
            ResourceCapture::capture(
                1,
                false,
                &lengths,
                1,
                1,
                &textures,
                TransformFeedback::Disabled,
            )
            .unwrap(),
        )
        .unwrap()
    });
    capture::group(host, stages[0].clone(), stages[1].clone())
}

fn validate(words: &[u32]) {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "indexed-fragment-{}-{}.spv",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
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
    .args(["--target-env", "vulkan1.3"])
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

fn recorded_stages(reference: &Value) -> Vec<(Stage, Vec<u32>)> {
    reference["stages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|shader| {
            let stage = match shader["stage"].as_str().unwrap() {
                "Vertex" => Stage::Vertex,
                "Fragment" => Stage::Fragment,
                _ => panic!("unexpected recorded stage"),
            };
            let words = shader["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| word.as_u64().unwrap() as u32)
                .collect();
            (stage, words)
        })
        .collect()
}

#[test]
#[ignore = "requires SPIRV_VAL"]
fn indexed_fragment_modules_keep_selected_array_metadata() {
    let references = references();
    assert_eq!(references.len(), 3);
    for reference in references {
        for (_, words) in recorded_stages(&reference) {
            validate(&words);
        }
        let program =
            compile_graphics(&recorded(&reference["input"], system_capture::host(32))).unwrap();
        for shader in program.stages() {
            validate(shader.words());
        }
        let metadata = program
            .stages()
            .iter()
            .find(|shader| shader.stage() == Stage::Fragment)
            .unwrap()
            .metadata();
        assert_eq!(metadata.textures.len(), 1);
        let texture = &metadata.textures[0];
        assert_eq!(texture.array_length, 2);
        assert_eq!(
            texture.key,
            TextureKey {
                constant_buffer_slot: 2,
                handle: 0
            }
        );
        let recorded_stage = reference["stages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|shader| shader["stage"] == "Fragment")
            .unwrap();
        let recorded_texture = &recorded_stage["textures"][0];
        assert_eq!(
            texture.binding.set,
            recorded_texture["set"].as_u64().unwrap() as u32
        );
        assert_eq!(
            texture.binding.binding,
            recorded_texture["binding"].as_u64().unwrap() as u32
        );
        assert_eq!(
            texture.array_length,
            recorded_texture["count"].as_u64().unwrap() as u32
        );
        let usage = recorded_texture["flags"].as_u64().unwrap();
        assert_eq!(texture.usage.resolution_scale_unsupported, usage & 1 != 0);
        assert_eq!(texture.usage.needs_scale_value, usage & 2 != 0);
        // Color outputs read their unorm widths from the support buffer.
        assert_eq!(
            metadata
                .support_buffer
                .map(|binding| (binding.set, binding.binding)),
            Some((0, 0))
        );
    }
}

#[test]
#[ignore = "requires native shader objects, nonuniform indexing, Vulkan validation and SPIRV_VAL"]
fn indexed_fragment_checks_host_specialization_at_admission() {
    let references = references();
    // Both recorded and emitted modules satisfy the captured SPIR-V contract.
    for reference in &references {
        for (_, words) in recorded_stages(reference) {
            validate(&words);
        }
    }
    let instance = Instance::new(&[], true).unwrap();
    let (device, queue) = Device::headless(&instance).unwrap();
    let actual_host = device.capabilities().shader_host();
    assert!(actual_host.shader_non_uniform_indexing);
    let mut compiler = ComputeCompiler::new(device.clone(), CompileLimits::default()).unwrap();
    for reference in references {
        let input = &reference["input"];
        let captured = recorded(input, actual_host);
        let translated = compile_graphics(&captured).unwrap();
        for shader in translated.stages() {
            validate(shader.words());
        }
        if captured.host() != &actual_host {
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
    compiler.shutdown();
    drop((compiler, queue, device, instance));
}
