use jinnxd_shader::{
    BindingLimits, BindingPolicy, CompilationInput, CompileOptions, ComputeState, HostCapabilities,
    ResourceCapture, StageCapture, TextureKey, TextureState, TransformFeedback,
};
use rspirv::spirv::{Dim, ImageFormat};

pub fn policy() -> BindingPolicy {
    BindingPolicy {
        constant_buffers: BindingLimits {
            set: 0,
            per_stage: 18,
        },
        storage_buffers: BindingLimits {
            set: 1,
            per_stage: 16,
        },
        textures: BindingLimits {
            set: 2,
            per_stage: 32,
        },
        images: BindingLimits {
            set: 3,
            per_stage: 8,
        },
        extra_set_base: 4,
        extra_sets: 2,
    }
}

pub fn captured(
    host: HostCapabilities,
    words: &[u64],
    textures: &[(TextureKey, TextureState)],
    shared_memory_bytes: u32,
) -> CompilationInput {
    CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            words,
            &[],
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: 0,
                shared_memory_bytes,
            },
            ResourceCapture::capture(
                1,
                false,
                &[Some(65_536); 18],
                1,
                1,
                textures,
                TransformFeedback::Disabled,
            )
            .unwrap(),
        )
        .unwrap(),
        host,
        policy(),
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

pub fn recorded(input: &serde_json::Value, mut host: HostCapabilities) -> CompilationInput {
    if let Some(value) = input["non_constant_texture_offset"].as_bool() {
        host.non_constant_texture_offset = value;
    }
    if let Some(value) = input["gather_bias_precision"].as_u64() {
        host.gather_bias_precision = value.try_into().unwrap();
    }
    if let Some(value) = input["texture_gather_offsets"].as_bool() {
        host.texture_gather_offsets = value;
    }
    let words: Vec<_> = input["words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
        .collect();
    let textures = states(input);
    let local_size = std::array::from_fn(|i| input["local_size"][i].as_u64().unwrap_or(1) as u32);
    CompilationInput::compute(
        StageCapture::compute(
            jinnxd_shader::ShaderIsa::Maxwell,
            &words,
            &[],
            ComputeState {
                local_size,
                local_memory_bytes: input["local_memory_bytes"].as_u64().unwrap_or(0) as u32,
                shared_memory_bytes: input["shared_memory_bytes"].as_u64().unwrap_or(0) as u32,
            },
            ResourceCapture::capture(
                1,
                false,
                &[Some(65_536); 18],
                input["texture_pool_length"].as_u64().unwrap_or(1) as u32,
                input["sampler_pool_length"].as_u64().unwrap_or(1) as u32,
                &textures,
                TransformFeedback::Disabled,
            )
            .unwrap(),
        )
        .unwrap(),
        host,
        policy(),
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

pub fn indexed(host: HostCapabilities, store_load: bool) -> CompilationInput {
    indexed_operation(
        host,
        if store_load {
            IndexedOperation::StoreLoad
        } else {
            IndexedOperation::Fetch
        },
    )
}

pub fn indexed_sample(host: HostCapabilities) -> CompilationInput {
    indexed_operation(host, IndexedOperation::Sample)
}

pub fn indexed_typed_store_load(host: HostCapabilities) -> CompilationInput {
    indexed_operation(host, IndexedOperation::TypedStoreLoad)
}

#[derive(Clone, Copy)]
enum IndexedOperation {
    Fetch,
    Sample,
    StoreLoad,
    TypedStoreLoad,
}

fn indexed_operation(host: HostCapabilities, operation: IndexedOperation) -> CompilationInput {
    let mov = |register: u64, value: u32| 0x010000000007f000 | (u64::from(value) << 20) | register;
    let instructions = [
        0x4c98000000070008, // Captured storage base from CB0.
        (0x3c32u64 << 50) | (33 << 20) | (7 << 16) | 14,
        (0x0e12u64 << 50) | (3 << 20) | (7 << 16) | (14 << 8) | 16,
        0xef90000000000000 | (4 << 48) | (2 << 36) | (16 << 8) | (7 << 16) | 6,
        (0x0e12u64 << 50) | (2 << 20) | (7 << 16) | (14 << 8) | 20,
        0x5c10000001470808,
        0x5c98078000e70001,
        mov(2, 1),
    ];
    let mut instructions = instructions.to_vec();
    match operation {
        IndexedOperation::StoreLoad => instructions.extend([
            mov(4, 1.0f32.to_bits()),
            (0x3ac8u64 << 50) | (3 << 33) | (6 << 39) | (1 << 20) | (1 << 8) | (7 << 16) | 4,
            (0x3ac0u64 << 50) | (3 << 33) | (6 << 39) | (1 << 20) | (1 << 8) | (7 << 16) | 4,
        ]),
        IndexedOperation::TypedStoreLoad => instructions.extend([
            mov(4, 37),
            (0x3accu64 << 50) | (3 << 33) | (6 << 39) | (4 << 20) | (1 << 8) | (7 << 16) | 4,
            (0x3ac4u64 << 50) | (3 << 33) | (6 << 39) | (4 << 20) | (1 << 8) | (7 << 16) | 4,
        ]),
        IndexedOperation::Fetch => instructions
            .push((0x3740u64 << 50) | (2 << 28) | (6 << 20) | (1 << 31) | (1 << 8) | (7 << 16) | 4),
        IndexedOperation::Sample => instructions.extend([
            mov(1, (-0.25f32).to_bits()),
            mov(2, 0.375f32.to_bits()),
            (0x37a0u64 << 50)
                | (1 << 37)
                | (2 << 28)
                | (6 << 20)
                | (1 << 31)
                | (1 << 8)
                | (7 << 16)
                | 4,
        ]),
    }
    instructions.extend([
        (0x3bb6u64 << 50) | (4 << 48) | (8 << 8) | (7 << 16) | 4,
        0xe30000000007000f,
    ]);
    let mut words = Vec::new();
    for chunk in instructions.chunks(3) {
        words.push(0);
        words.extend(chunk);
    }
    let mut lengths = [Some(65_536); 18];
    lengths[2] = Some(3);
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
            ResourceCapture::capture(5, false, &lengths, 1, 1, &[], TransformFeedback::Disabled)
                .unwrap(),
        )
        .unwrap(),
        host,
        policy(),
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

pub fn states(input: &serde_json::Value) -> Vec<(TextureKey, TextureState)> {
    if input["textures"].is_null() {
        return vec![];
    }
    input["textures"]
        .as_array()
        .unwrap()
        .iter()
        .map(|texture| {
            let shape = texture["type"].as_u64().unwrap();
            (
                TextureKey {
                    constant_buffer_slot: texture["slot"].as_i64().unwrap() as i32,
                    handle: texture["handle"].as_i64().unwrap() as i32,
                },
                TextureState {
                    dimension: match shape & 255 {
                        1 => Dim::Dim1D,
                        2 => Dim::DimBuffer,
                        3 => Dim::Dim2D,
                        4 => Dim::Dim3D,
                        5 => Dim::DimCube,
                        other => panic!("uncaptured texture dimension {other}"),
                    },
                    array: shape & 256 != 0,
                    multisample: shape & 512 != 0,
                    shadow: shape & 1024 != 0,
                    format: match texture["format"].as_str().unwrap() {
                        "R8G8B8A8Unorm" => ImageFormat::Rgba8,
                        "R32Uint" => ImageFormat::R32ui,
                        "R32Sint" => ImageFormat::R32i,
                        "R32Float" => ImageFormat::R32f,
                        "R16G16Float" => ImageFormat::Rg16f,
                        "R32G32B32A32Float" => ImageFormat::Rgba32f,
                        "R8Uint" => ImageFormat::R8ui,
                        "R8Sint" => ImageFormat::R8i,
                        "R16Uint" => ImageFormat::R16ui,
                        "R16Sint" => ImageFormat::R16i,
                        "R32G32Uint" => ImageFormat::Rg32ui,
                        "R32G32B32A32Uint" => ImageFormat::Rgba32ui,
                        other => panic!("uncaptured texture format {other}"),
                    },
                    normalized_coordinates: texture["normalized"].as_bool().unwrap(),
                },
            )
        })
        .collect()
}

pub fn sampled(host: HostCapabilities) -> CompilationInput {
    recorded(
        &serde_json::json!({
            "words": ["0000000000000000", "4c98000000070008", "0103ec000007f001", "0103ec000007f002",
                      "0000000000000000", "c0800000aff70104", "eedc000000070804", "e30000000007000f"],
            "textures": [{"slot": -1, "handle": 0, "type": 3, "format": "R8G8B8A8Unorm", "normalized": true}]
        }),
        host,
    )
}

pub fn image_load_store(host: HostCapabilities) -> CompilationInput {
    recorded(
        &serde_json::json!({
            "words": ["0000000000000000", "4c98000000070008", "010000000017f001", "010000000017f002",
                      "0000000000000000", "010000000257f004", "eb28000600170104", "eb08000600170104",
                      "0000000000000000", "eedc000000070804", "e30000000007000f"],
            "textures": [{"slot": -1, "handle": 0, "type": 3, "format": "R32Uint", "normalized": true}]
        }),
        host,
    )
}

/// A scalar buffer fetch at texel 1, stored through CB0's guest output address.
pub fn texel_fetch(host: HostCapabilities) -> CompilationInput {
    recorded(
        &serde_json::json!({
            "words": ["0000000000000000", "4c98000000070008", "010000000017f001",
                      "dc0000008ff70104", "0000000000000000", "eedc000000070804",
                      "e30000000007000f"],
            "textures": [{"slot": -1, "handle": 0, "type": 2,
                          "format": "R32Float", "normalized": true}]
        }),
        host,
    )
}

/// A byte-addressed R32ui buffer atomic: texel 1 adds 7 and stores its old word.
pub fn texel_atomic(host: HostCapabilities) -> CompilationInput {
    recorded(
        &serde_json::json!({
            "words": ["0000000000000000", "4c98000000070008", "010000000047f001",
                      "010000000077f003", "0000000000000000", "ea00000210370104",
                      "eedc000000070804", "e30000000007000f"],
            "textures": [{"slot": -1, "handle": 0, "type": 2,
                          "format": "R32Uint", "normalized": true}]
        }),
        host,
    )
}

pub fn repeated_shared_offset_words() -> Vec<u64> {
    let mov = |register: u64, bits: u64| 0x0100_0000_0007_f000 | register | (bits << 20);
    let mut instructions = vec![
        0x4c98_0000_0007_0008,
        mov(1, 0x3f20_0000),
        mov(2, 0x3e00_0000),
        mov(10, 0x3f80_0000),
        mov(11, 1),
    ];
    // Each doubled word consumes the preceding SSA value twice. The final sign
    // bits plus twelve form packed X offset -2, with zero Y offset.
    instructions.extend([0x5c10_0000_00b7_0b0b; 31]);
    instructions.extend([
        0x3800_0000_21e7_0b0b,
        0x3810_0000_00c7_0b0b,
        0xc1c0_0000_a0a7_0104,
        0xeedc_0000_0007_0804,
        0xe300_0000_0007_000f,
    ]);
    let mut words = vec![];
    for instruction in instructions {
        if words.len().is_multiple_of(4) {
            words.push(0);
        }
        words.push(instruction);
    }
    words
}
pub fn repeated_shared_offset(host: HostCapabilities) -> CompilationInput {
    captured(
        host,
        &repeated_shared_offset_words(),
        &[(
            TextureKey {
                constant_buffer_slot: -1,
                handle: 0,
            },
            TextureState {
                dimension: Dim::Dim2D,
                array: false,
                multisample: false,
                shadow: false,
                format: ImageFormat::R32f,
                normalized_coordinates: true,
            },
        )],
        0,
    )
}
