use crate::tests::common::system_capture;
use crate::tests::common::texture_capture;
use crate::{
    CaptureError, GraphicsHeader, ResourceCapture, Stage, TextureKey, TextureState,
    TransformFeedback, TransformFeedbackBuffer,
};
use rspirv::spirv::{Dim, ImageFormat};

#[test]
fn graphics_header_decodes_memory_outputs_and_interpolation() {
    let mut words = [0u64; 10];
    words[0] = 0x0500001001001000;
    words[1] = 0x0600006003000020;
    words[2] = 0x12034005;
    words[3] = 0xe4;
    words[9] = 0x30000000f;
    let header = GraphicsHeader::parse(crate::ShaderIsa::Maxwell, &words).unwrap();
    assert_eq!(header.stage, Stage::Geometry);
    assert!(header.geometry_passthrough);
    assert_eq!(header.local_memory_bytes, 51);
    assert_eq!(header.threads_per_input_primitive, 3);
    assert_eq!(header.output_topology, 6);
    assert_eq!(header.max_output_vertices, 5);
    assert_eq!(header.interpolation[0], [0, 1, 2, 3]);
    assert_eq!(header.fragment_output_map, 15);
    assert!(header.fragment_sample_mask);
    assert!(header.fragment_depth);
    assert_eq!(
        GraphicsHeader::parse(crate::ShaderIsa::Maxwell, &[0; 9]),
        Err(CaptureError::MissingGraphicsHeader)
    );
    assert_eq!(
        GraphicsHeader::parse(crate::ShaderIsa::Maxwell, &[0; 10])
            .unwrap()
            .stage,
        Stage::Vertex
    );
}

#[test]
fn feedback_layout_keeps_every_capture_of_a_word() {
    let mut locations = [3, 191, 192, 3];
    let feedback = TransformFeedback::Enabled([
        TransformFeedbackBuffer::capture(&locations, 16),
        TransformFeedbackBuffer::capture(&[3, 8], 8),
        TransformFeedbackBuffer::capture(&[], 0),
        TransformFeedbackBuffer::capture(&[], 0),
    ]);
    locations.fill(0xff);
    let layout = feedback.native_layout(true).unwrap();
    let captures = |word: usize| -> Vec<_> {
        layout.outputs[word]
            .iter()
            .map(|output| (output.buffer, output.offset, output.stride))
            .collect()
    };
    assert_eq!(captures(3), [(0, 0, 16), (0, 12, 16), (1, 0, 8)]);
    assert_eq!(captures(8), [(1, 4, 8)]);
    assert_eq!(captures(191), [(0, 4, 16)]);
    let captured = layout
        .outputs
        .iter()
        .filter(|word| !word.is_empty())
        .count();
    assert_eq!(captured, 3);
    assert!(feedback.native_layout(false).is_none());
    assert!(TransformFeedback::Disabled.native_layout(true).is_none());
}

#[test]
fn resource_capture_keeps_exact_keys_and_missing_queries() {
    let key = TextureKey {
        constant_buffer_slot: -1,
        handle: 16,
    };
    let state = TextureState {
        dimension: Dim::Dim2D,
        array: true,
        multisample: false,
        shadow: false,
        format: ImageFormat::Rgba8,
        normalized_coordinates: false,
    };
    let mut textures = [(key, state)];
    let mut lengths = [None; 18];
    lengths[4] = Some(9);
    let capture = ResourceCapture::capture(
        0x11,
        true,
        &lengths,
        20,
        10,
        &textures,
        TransformFeedback::Disabled,
    )
    .unwrap();
    textures[0].1.normalized_coordinates = true;
    lengths[4] = Some(99);
    let changed = ResourceCapture::capture(
        0x11,
        true,
        &lengths,
        20,
        10,
        &textures,
        TransformFeedback::Disabled,
    )
    .unwrap();
    assert!(changed.texture(key).unwrap().normalized_coordinates);
    assert_eq!(changed.constant_buffer_array_length(4).unwrap(), 99);
    assert_eq!(capture.texture(key).unwrap(), state);
    assert_eq!(capture.constant_buffer_array_length(4).unwrap(), 9);
    assert_eq!(
        capture.constant_buffer_array_length(5),
        Err(CaptureError::MissingConstantBufferLength(5))
    );
    let missing = TextureKey {
        constant_buffer_slot: 0,
        handle: 16,
    };
    assert_eq!(
        capture.texture(missing),
        Err(CaptureError::MissingTexture(missing))
    );
    assert_eq!(capture.constant_buffer_use(), 0x11);
    assert!(capture.unaligned_storage_buffers());
    assert_eq!(
        (capture.texture_pool_length(), capture.sampler_pool_length()),
        (20, 10)
    );

    let mut conflicting = state;
    conflicting.normalized_coordinates = true;
    assert_eq!(
        ResourceCapture::capture(
            0,
            false,
            &[None; 18],
            0,
            0,
            &[(key, state), (key, conflicting)],
            TransformFeedback::Disabled
        ),
        Err(CaptureError::ConflictingTexture(key))
    );
}

#[test]
fn split_handles_require_exact_words_and_preserve_stage() {
    use crate::{CompilationInput, CompileOptions, ComputeState, StageCapture};
    let resources = ResourceCapture::capture_guest_sparse(
        std::array::from_fn(|_| None),
        false,
        4,
        4,
        0,
        TransformFeedback::Disabled,
    )
    .unwrap();
    let stage = StageCapture::compute(
        crate::ShaderIsa::Maxwell,
        &[],
        &[],
        ComputeState {
            local_size: [1; 3],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        },
        resources,
    )
    .unwrap();
    let input = CompilationInput::compute(
        stage,
        system_capture::host(32),
        texture_capture::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let key = TextureKey {
        constant_buffer_slot: 2 | (4 << 16),
        handle: (1 << 28) | (9 << 14) | 7,
    };
    assert_eq!(
        input.stages()[0].resources().texture(key),
        Err(CaptureError::RequiredTextureWords(vec![
            (Stage::Compute, key, 2, 7),
            (Stage::Compute, key, 3, 9),
        ]))
    );
}

/// One worker failure returns both direct handles outside the eager prefix.
#[test]
fn missing_direct_handles_are_returned_together() {
    use crate::{
        CompilationInput, CompileOptions, ComputeState, StageCapture,
        spirv::{ShaderError, compile_compute},
    };
    let words = [
        0,
        0xc0800000aff70104u64 | (200 << 36),
        0xc0800000aff70104u64 | (220 << 36),
        0xe30000000007000f,
    ];
    let resources = ResourceCapture::capture_guest_sparse(
        std::array::from_fn(|_| None),
        false,
        0,
        0,
        2,
        TransformFeedback::Disabled,
    )
    .unwrap();
    let input = CompilationInput::compute(
        StageCapture::compute(
            crate::ShaderIsa::Maxwell,
            &words,
            &[],
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: 0,
                shared_memory_bytes: 0,
            },
            resources,
        )
        .unwrap(),
        system_capture::host(32),
        texture_capture::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let Err(ShaderError::Capture(CaptureError::RequiredTextureWords(missing))) =
        compile_compute(&input)
    else {
        panic!("expected grouped capture requirement");
    };
    assert_eq!(
        missing
            .iter()
            .map(|&(stage, _, slot, offset)| (stage, slot, offset))
            .collect::<Vec<_>>(),
        [(Stage::Compute, 2, 200), (Stage::Compute, 2, 220)]
    );
}
