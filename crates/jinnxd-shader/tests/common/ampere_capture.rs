use super::constant;
use jinnxd_shader::{
    CompilationInput, CompileOptions, ComputeState, HostCapabilities, ShaderIsa, StageCapture,
};

include!("ampere_code.rs");

pub(crate) fn input(host: HostCapabilities, isa: ShaderIsa, words: &[u64]) -> CompilationInput {
    CompilationInput::compute(
        StageCapture::compute(
            isa,
            words,
            &[],
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            constant::resources(1),
        )
        .unwrap(),
        host,
        constant::policy(),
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
