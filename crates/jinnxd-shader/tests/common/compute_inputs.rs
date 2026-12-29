use jinnxd_shader::{
    BindingPolicy, CompilationInput, CompileOptions, ComputeState, HostCapabilities,
    ResourceCapture, StageCapture, TextureKey, TextureState, TransformFeedback,
};
/// A compute program that reads [`CB1_WORDS`] from constant buffer 1.
pub const WORDS: [u64; 8] = [
    0,
    0x3820038000270000,
    0x3848000000270000,
    0xef90001001070000,
    0,
    0xe25000000007000f,
    0xe30000000007000f,
    0xe30000000007000f,
];
/// The constant buffer 1 words [`WORDS`] reads: (byte offset, value).
pub const CB1_WORDS: [(u32, u32); 3] = [(16, 0), (20, 8), (24, 8)];
/// The constant buffer 1 bytes that hold [`CB1_WORDS`].
pub fn cb1_bytes() -> Vec<u8> {
    let mut cb1 = vec![0; 28];
    for (offset, value) in CB1_WORDS {
        cb1[offset as usize..][..4].copy_from_slice(&value.to_le_bytes());
    }
    cb1
}
/// [`WORDS`] captured with the constant buffer 1 bytes `cb1`.
pub fn cb1_program(
    cb1: &[u8],
    host: HostCapabilities,
    bindings: BindingPolicy,
) -> CompilationInput {
    CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &WORDS,
            cb1,
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            ResourceCapture::capture_guest_sparse(
                std::array::from_fn(|i| (i == 1).then(|| std::sync::Arc::from([]))),
                false,
                0,
                0,
                1,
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
pub const SPARSE_WORDS: [u64; 4] = [
    0,
    (0x3000u64 << 50) | (2 << 28) | (1 << 31) | (1 << 8) | (7 << 16) | 4,
    (0x3bd6u64 << 50) | (4 << 48) | (255 << 8) | (7 << 16) | 4,
    0xe30000000007000f,
];
/// [`SPARSE_WORDS`] with a sparse texture pool: descriptor 3 is not captured.
pub fn sparse_texture(host: HostCapabilities, bindings: BindingPolicy) -> CompilationInput {
    texture_program(
        ResourceCapture::capture_guest_sparse(
            std::array::from_fn(|i| (i == 0).then_some(std::sync::Arc::<[u32]>::from([3]))),
            false,
            1 << 22,
            1,
            0,
            TransformFeedback::Disabled,
        )
        .unwrap(),
        host,
        bindings,
    )
}
/// [`SPARSE_WORDS`] with the handle for descriptor 3 resolved.
pub fn texture_descriptor_three(
    state: TextureState,
    host: HostCapabilities,
    bindings: BindingPolicy,
) -> CompilationInput {
    texture_program(
        ResourceCapture::capture(
            1,
            false,
            &std::array::from_fn(|i| (i == 0).then_some(0)),
            4,
            1,
            &[(
                TextureKey {
                    constant_buffer_slot: -1,
                    handle: 0,
                },
                state,
            )],
            TransformFeedback::Disabled,
        )
        .unwrap(),
        host,
        bindings,
    )
}
fn texture_program(
    resources: ResourceCapture,
    host: HostCapabilities,
    bindings: BindingPolicy,
) -> CompilationInput {
    CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &SPARSE_WORDS,
            &[],
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: 0,
                shared_memory_bytes: 16,
            },
            resources,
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
pub const GAP_BRANCH: u64 = 0xe240_0000_0007_000f | (24 << 20);
pub const GAP_WORDS: [u64; 6] = [0, GAP_BRANCH, 11, 22, 33, 0xe30000000007000f];
/// The first two words of [`GAP_WORDS`]: the branch skips code it does not hold.
pub fn skipped_gap(host: HostCapabilities, bindings: BindingPolicy) -> CompilationInput {
    gap_code(&GAP_WORDS[..2], host, bindings)
}
/// All of [`GAP_WORDS`], including the skipped bytes.
pub fn complete_gap(host: HostCapabilities, bindings: BindingPolicy) -> CompilationInput {
    gap_code(&GAP_WORDS, host, bindings)
}
/// A compute program of `words` without constant buffers or textures.
pub fn gap_code(
    words: &[u64],
    host: HostCapabilities,
    bindings: BindingPolicy,
) -> CompilationInput {
    CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            words,
            &[],
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            ResourceCapture::capture_guest_sparse(
                std::array::from_fn(|_| None),
                false,
                0,
                0,
                1,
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
