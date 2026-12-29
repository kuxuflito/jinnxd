use jinnxd_shader::{
    BindingPolicy, CompilationInput, CompileOptions, ComputeState, HostCapabilities,
    ResourceCapture, StageCapture, TransformFeedback,
};
use serde_json::Value as Json;

pub fn records() -> impl Iterator<Item = Json> {
    include_str!("../../../../tests/fixtures/shader-float64-spirv.jsonl")
        .lines()
        .chain(include_str!("../../../../tests/fixtures/shader-float64-debug-spirv.jsonl").lines())
        .chain(include_str!("../../../../tests/fixtures/shader-float64-static-spirv.jsonl").lines())
        .chain(include_str!("../../../../tests/fixtures/shader-float64-call-spirv.jsonl").lines())
        .map(|line| serde_json::from_str(line).unwrap())
}

pub fn input(
    record: &Json,
    mut host: HostCapabilities,
    bindings: BindingPolicy,
) -> CompilationInput {
    let captured = &record["input"];
    host.shader_float64 = captured["shader_float64"].as_bool().unwrap();
    let words: Vec<_> = captured["words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
        .collect();
    CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &words,
            &[],
            ComputeState {
                local_size: std::array::from_fn(|i| {
                    captured["local_size"][i].as_u64().unwrap() as u32
                }),
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            ResourceCapture::capture(
                1,
                false,
                &[None; 18],
                0,
                0,
                &[],
                TransformFeedback::Disabled,
            )
            .unwrap(),
        )
        .unwrap(),
        host,
        bindings,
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

pub fn valid(record: &Json) -> bool {
    record.get("error").is_none()
        && !matches!(
            record["input"]["id"].as_str().unwrap(),
            "fp64-native-call-debug"
                | "fp64-native-compare-minmax"
                | "fp64-native-invalid-format-1-3"
                | "fp64-native-invalid-format-3-1"
        )
}
