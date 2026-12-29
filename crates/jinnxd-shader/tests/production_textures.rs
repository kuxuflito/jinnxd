use super::lower_instruction;
use crate::tests::common::system_capture as capture;
use crate::tests::common::texture_capture;

use crate::tests::common::scalar;

use crate::{
    Binding, BindingAllocator, CompilationInput, HelperFunctionManager, IrFunction,
    ResourceRegistry, ShaderIrProgram, Stage, TextureKey, TextureOperation, TextureRequest,
    TextureShape, TextureState, context, ir, maxwell::*, spirv::compile_compute,
};
use rspirv::spirv::{Dim, ImageFormat};

fn input(instructions: &[u64], format: ImageFormat) -> CompilationInput {
    shaped_input(
        instructions,
        TextureState {
            dimension: Dim::Dim2D,
            array: false,
            multisample: false,
            shadow: false,
            format,
            normalized_coordinates: true,
        },
    )
}

fn shaped_input(instructions: &[u64], state: TextureState) -> CompilationInput {
    let key = TextureKey {
        constant_buffer_slot: -1,
        handle: 0,
    };
    bound_input(instructions, &[(key, state)])
}

fn bound_input(instructions: &[u64], textures: &[(TextureKey, TextureState)]) -> CompilationInput {
    let mut words = vec![0];
    for &instruction in instructions {
        if words.len().is_multiple_of(4) {
            words.push(0);
        }
        words.push(instruction);
    }
    if words.len().is_multiple_of(4) {
        words.push(0);
    }
    words.push(0xe300_0000_0007_000f);
    let mut host = capture::host(32);
    host.image_load_formatted = false;
    host.non_constant_texture_offset = false;
    texture_capture::captured(host, &words, textures, 16)
}

// STS observes R4 so resource reads remain observable through legalization.
const STORE_RESULT: u64 = (0x3bd6u64 << 50) | (4 << 48) | (255 << 8) | (7 << 16) | 4;

#[test]
fn indexed_sample_and_typed_storage_keep_instruction_contracts() {
    let mut host = capture::host(32);
    host.shader_non_uniform_indexing = true;
    let sampled = compile_compute(&texture_capture::indexed_sample(host)).unwrap();
    assert_eq!(sampled.metadata().textures[0].array_length, 3);
    assert!(sampled.metadata().support_buffer.is_none());
    let storage = compile_compute(&texture_capture::indexed_typed_store_load(host)).unwrap();
    let image = &storage.metadata().images[0];
    assert_eq!(image.format, ImageFormat::R32ui);
    assert!(image.usage.image_store && image.usage.image_load);
    assert_eq!(image.array_length, 3);
}

#[test]
fn indexed_texture_cb_requires_actual_nonuniform_capability() {
    let mut host = capture::host(32);
    host.shader_non_uniform_indexing = false;
    assert!(matches!(
        compile_compute(&texture_capture::indexed(host, false)),
        Err(spirv::ShaderError::UnsupportedState(
            "indexed texture nonuniform capability"
        ))
    ));
}

#[test]
fn indexed_fetch_keeps_full_array_without_support_scale() {
    let mut host = capture::host(32);
    host.shader_non_uniform_indexing = true;
    let artifact = compile_compute(&texture_capture::indexed(host, false)).unwrap();
    let descriptor = &artifact.metadata().textures[0];
    assert_eq!(descriptor.array_length, 3);
    assert_eq!(descriptor.key.constant_buffer_slot, 2);
    assert_eq!(descriptor.key.handle, 0);
    assert!(descriptor.usage.resolution_scale_unsupported);
    assert!(descriptor.usage.needs_scale_value);
    assert!(artifact.metadata().support_buffer.is_none());
}

#[test]
fn indexed_store_load_merges_element_access_requirements() {
    let mut host = capture::host(32);
    host.shader_non_uniform_indexing = true;
    let artifact = compile_compute(&texture_capture::indexed(host, true)).unwrap();
    let descriptor = &artifact.metadata().images[0];
    assert_eq!(descriptor.array_length, 3);
    assert!(descriptor.usage.image_load && descriptor.usage.image_store);
    assert!(!descriptor.usage.image_atomic);
    assert_eq!(descriptor.format, ImageFormat::Unknown);
    assert!(artifact.metadata().support_buffer.is_none());
}

#[test]
fn sampled_implicit_and_bias_keep_register_consumption() {
    for mode in [0u64, 2, 6] {
        let word = (0x3000u64 << 50)
            | (2 << 28)
            | (1 << 31)
            | (mode << 55)
            | (1 << 54)
            | (1 << 50)
            | (1 << 8)
            | (10 << 20)
            | (7 << 16)
            | 4;
        let body = lower_instruction(identify(0, word)).unwrap();
        let mut registers = [0; 266];
        registers[1] = 0.25f32.to_bits();
        registers[2] = 0.75f32.to_bits();
        let mut expected = vec![registers[1], registers[2], 0.5f32.to_bits()];
        if mode == 0 {
            registers[10..12].copy_from_slice(&[0x2f, 0.5f32.to_bits()]);
        } else {
            registers[10..13].copy_from_slice(&[1.25f32.to_bits(), 0x2f, 0.5f32.to_bits()]);
            expected.push(1.25f32.to_bits());
        }
        expected.extend([(-1i32) as u32, 2]);
        let mut reads = Vec::new();
        scalar::evaluate_with_memory(&body, &mut registers, |_, sources| {
            reads.push(sources.to_vec());
            0.625f32.to_bits()
        });
        assert_eq!(reads, [expected]);
        assert_eq!(registers[4], 0.625f32.to_bits());
        let mut state = TextureState {
            dimension: Dim::Dim2D,
            array: false,
            multisample: false,
            shadow: true,
            format: ImageFormat::Rgba8,
            normalized_coordinates: true,
        };
        // The captured compute route converts implicit sampling to explicit LOD.
        let no_offset = word & !(1 << 54);
        state.shadow = false;
        compile_compute(&shaped_input(
            &[no_offset & !(1 << 50), STORE_RESULT],
            state,
        ))
        .unwrap();
    }
}

#[test]
fn sampled_texture_gather_decodes_signed_six_bit_offsets() {
    for (prefix, bindless) in [(0x3200u64, false), (0x37b0, true)] {
        let word = (prefix << 50)
            | (2 << 28)
            | (1 << 31)
            | (1 << if bindless { 36 } else { 54 })
            | (1 << 8)
            | (10 << 20)
            | (7 << 16)
            | 4;
        let body = lower_instruction(identify(0, word)).unwrap();
        let mut registers = [0; 266];
        registers[1] = 0.25f32.to_bits();
        registers[2] = 0.75f32.to_bits();
        registers[10] = if bindless { 0x1234 } else { 0x023f };
        registers[11] = 0x023f;
        let mut reads = Vec::new();
        scalar::evaluate_with_memory(&body, &mut registers, |_, sources| {
            reads.push(sources.to_vec());
            0.5f32.to_bits()
        });
        let mut expected = vec![registers[1], registers[2], (-1i32) as u32, 2];
        if bindless {
            expected.insert(0, 0x1234);
        }
        assert_eq!(reads, [expected]);
        assert_eq!(registers[4], 0.5f32.to_bits());
    }
}

#[test]
fn sampled_texture_lod_query_converts_to_signed_fixed_point() {
    let word = (0x37d6u64 << 50) | (2 << 28) | (1 << 31) | (1 << 8) | (7 << 16) | 4;
    let body = lower_instruction(identify(0, word)).unwrap();
    let mut registers = [0; 266];
    registers[1] = 0.25f32.to_bits();
    registers[2] = 0.75f32.to_bits();
    let mut reads = Vec::new();
    scalar::evaluate_with_memory(&body, &mut registers, |_, sources| {
        reads.push(sources.to_vec());
        (-1.25f32).to_bits()
    });
    assert_eq!(reads, [vec![registers[1], registers[2]]]);
    assert_eq!(registers[4], (-320i32) as u32);
}

#[test]
fn sampled_gather_checks_offsets_and_emulates_four_vectors() {
    let gather = (0x3200u64 << 50)
        | (2 << 28)
        | (1 << 31)
        | (1 << 54)
        | (255 << 8)
        | (10 << 20)
        | (7 << 16)
        | 4;
    let mov = (0x0040u64 << 50) | (7 << 16) | (0x0838 << 20) | 10;
    let captured = input(&[mov, gather, STORE_RESULT], ImageFormat::Rgba8);
    assert!(matches!(
        compile_compute(&captured),
        Err(spirv::ShaderError::InvalidSsa {
            reason: "texture constant offset range",
            ..
        })
    ));
    let mut host = *captured.host();
    host.texture_gather_offset_range = [-16, 15];
    let wider = CompilationInput::compute(
        captured.stages()[0].clone(),
        host,
        captured.bindings(),
        captured.options(),
    )
    .unwrap();
    compile_compute(&wider).unwrap();
    for four_supported in [false, true] {
        host.texture_gather_offsets = four_supported;
        let four = (gather & !(3 << 54)) | (2 << 54);
        let captured = input(
            &[
                packed_mov(10, 0x0001_003f),
                packed_mov(11, 0x3f00_0100),
                four,
                STORE_RESULT,
            ],
            ImageFormat::Rgba8,
        );
        let captured = CompilationInput::compute(
            captured.stages()[0].clone(),
            host,
            captured.bindings(),
            captured.options(),
        )
        .unwrap();
        compile_compute(&captured).unwrap();
    }
}

fn packed_mov(register: u8, bits: u32) -> u64 {
    (0x0040u64 << 50) | (7 << 16) | (u64::from(bits) << 20) | u64::from(register)
}

#[test]
fn lod_query_rejects_compute_and_keeps_zero_components() {
    let word = (0x37d6u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (7 << 16) | 4;
    assert!(matches!(
        compile_compute(&input(&[word, STORE_RESULT], ImageFormat::Rgba8)),
        Err(spirv::ShaderError::UnsupportedState(
            "nonfragment texture LOD query"
        ))
    ));
    let zero = (word & !(15 << 31)) | (4 << 31);
    let body = lower_instruction(identify(0, zero)).unwrap();
    let mut registers = [0; 266];
    registers[4] = u32::MAX;
    scalar::evaluate(&body, &mut registers, |_, _| unreachable!());
    assert_eq!(registers[4], 0);
    compile_compute(&input(&[zero, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
}

#[test]
fn texture_gradients_keep_packed_arrays_and_operand_order() {
    for (prefix, bindless) in [(0x3780u64, false), (0x3790, true)] {
        let word = (prefix << 50)
            | (3 << 28)
            | (1 << 31)
            | (1 << 35)
            | (1 << 8)
            | (10 << 20)
            | (7 << 16)
            | 4;
        let body = lower_instruction(identify(0, word)).unwrap();
        let mut registers = [0; 266];
        let start = 1 + usize::from(bindless);
        registers[1] = 0x1234;
        registers[start] = 0.25f32.to_bits();
        registers[start + 1] = 0.75f32.to_bits();
        registers[start + 2] = 0x002d_0002;
        registers[10..14].copy_from_slice(&[11, 12, 13, 14]);
        let mut reads = Vec::new();
        scalar::evaluate_with_memory(&body, &mut registers, |_, sources| {
            reads.push(sources.to_vec());
            37
        });
        // R10..R13 hold dP/dx.x, dP/dy.x, dP/dx.y and dP/dy.y; the shared
        // order is dP/dx, then dP/dy.
        let mut expected = vec![
            0.25f32.to_bits(),
            0.75f32.to_bits(),
            2,
            11,
            13,
            12,
            14,
            (-3i32) as u32,
            2,
        ];
        if bindless {
            expected.insert(0, 0x1234);
        }
        assert_eq!(reads, [expected]);
        assert_eq!(registers[4], 37);
        let state = TextureState {
            dimension: Dim::Dim2D,
            array: true,
            multisample: false,
            shadow: false,
            format: ImageFormat::Rgba8,
            normalized_coordinates: true,
        };
        let captured = if bindless {
            let resolved = (word & !(255 << 8)) | (6 << 8);
            bindless_shaped_input(&[resolved, STORE_RESULT], state)
        } else {
            shaped_input(&[word, STORE_RESULT], state)
        };
        compile_compute(&captured).unwrap();
    }
}

#[test]
fn texture_offsets_keep_signed_fields_and_shadow_lod_order() {
    let sample = (0x3000u64 << 50)
        | (2 << 28)
        | (1 << 31)
        | (3 << 55)
        | (1 << 54)
        | (1 << 50)
        | (1 << 8)
        | (10 << 20)
        | (7 << 16)
        | 4;
    let fetch = (0x3700u64 << 50)
        | (2 << 28)
        | (1 << 31)
        | (1 << 35)
        | (1 << 8)
        | (10 << 20)
        | (7 << 16)
        | 4;
    let compact =
        (0x3680u64 << 50) | (4 << 53) | (255 << 28) | (1 << 8) | (10 << 20) | (7 << 16) | 4;
    for (word, expected) in [
        (
            sample,
            vec![11, 12, 0.75f32.to_bits(), 1f32.to_bits(), (-1i32) as u32, 2],
        ),
        (fetch, vec![11, 12, 0, (-1i32) as u32, 2]),
        (compact, vec![11, 12, 0, (-1i32) as u32, 2]),
    ] {
        let body = lower_instruction(identify(0, word)).unwrap();
        let mut registers = [0; 266];
        registers[1] = 11;
        registers[2] = 12;
        if word == sample {
            registers[10..13].copy_from_slice(&[1f32.to_bits(), 0x2f, 0.75f32.to_bits()]);
        } else {
            registers[10] = 0x2f;
        }
        let mut reads = Vec::new();
        scalar::evaluate_with_memory(&body, &mut registers, |_, sources| {
            reads.push(sources.to_vec());
            91
        });
        assert_eq!(reads, [expected]);
        assert_eq!(registers[4], 91);
    }
    let native_offsets = texture_capture::captured(
        capture::host(32),
        &[0, fetch, STORE_RESULT, 0xe300_0000_0007_000f],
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
                format: ImageFormat::Rgba8,
                normalized_coordinates: true,
            },
        )],
        16,
    );
    assert!(matches!(
        compile_compute(&native_offsets),
        Err(spirv::ShaderError::UnsupportedState(
            "nonconstant native texture offsets"
        ))
    ));
}

#[test]
fn compact_half_texture_results_zero_unused_high_lane() {
    for prefix in [0x3400u64, 0x3480] {
        let word = (prefix << 50) | (2 << 53) | (255 << 28) | (1 << 8) | (10 << 20) | (7 << 16) | 4;
        let body = lower_instruction(identify(0, word)).unwrap();
        let mut registers = [0; 266];
        registers[4] = u32::MAX;
        scalar::evaluate_with_memory(&body, &mut registers, |_, _| 1.5f32.to_bits());
        assert_eq!(registers[4], 0x3e00);
        compile_compute(&input(&[word, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
    }
}

#[test]
fn sized_texel_loads_extend_words_and_shift_signed_addresses() {
    use ir::{Opcode, TextureKind};
    for (size, raw, expected, shift) in [
        (0u64, 0xdead_beff, 255, 0),
        (1, 0xdead_be80, (-128i32) as u32, 0),
        (2, 0xdead_ffff, 65535, 1),
        (3, 0xdead_8000, (-32768i32) as u32, 1),
        (4, 0xdead_beef, 0xdead_beef, 2),
    ] {
        let word =
            (0x3ac6u64 << 50) | (1 << 33) | (size << 20) | (1 << 23) | (1 << 8) | (7 << 16) | 4;
        let body = lower_instruction(identify(0, word)).unwrap();
        for address in [23i32, -17] {
            let mut registers = [0; 266];
            registers[1] = address as u32;
            let mut reads = Vec::new();
            scalar::evaluate_with_memory(&body, &mut registers, |opcode, sources| {
                assert!(
                    matches!(opcode, Opcode::Texture(texture) if texture.kind == TextureKind::Load)
                );
                reads.push(sources.to_vec());
                raw
            });
            assert_eq!(reads, [vec![(address >> shift) as u32]]);
            assert_eq!(registers[4], expected);
        }
    }
    // A byte coordinate addresses the complete multiword texel, not each component.
    for (size, shift, count) in [(5u64, 3, 2), (6, 4, 4), (7, 4, 4)] {
        let word =
            (0x3aceu64 << 50) | (1 << 33) | (size << 20) | (1 << 23) | (1 << 8) | (7 << 16) | 4;
        let body = lower_instruction(identify(0, word)).unwrap();
        let mut registers = [0; 266];
        registers[1] = (-17i32) as u32;
        registers[4..8].copy_from_slice(&[11, 22, 33, 44]);
        let mut writes = Vec::new();
        scalar::evaluate_with_memory(&body, &mut registers, |opcode, sources| {
            assert!(
                matches!(opcode, Opcode::Texture(texture) if texture.kind == TextureKind::Store)
            );
            writes.push(sources.to_vec());
            0
        });
        let mut expected = vec![(-17i32 >> shift) as u32];
        expected.extend_from_slice(&[11, 22, 33, 44][..count]);
        assert_eq!(writes, [expected]);
    }
}

#[test]
fn texel_atomics_keep_signed_indices_and_payloads() {
    use ir::{Opcode, TextureKind};
    for (prefix, byte_bit, reduction) in [(0x3a80u64, 28, false), (0x3ad6, 23, true)] {
        let word = (prefix << 50)
            | (1 << 33)
            | (1 << byte_bit)
            | (1 << 8)
            | (if reduction { 0 } else { 2 << 20 })
            | (7 << 16)
            | 4;
        let body = lower_instruction(identify(0, word)).unwrap();
        let mut registers = [0; 266];
        registers[1] = (-17i32) as u32;
        registers[if reduction { 4 } else { 2 }] = 37;
        let mut effects = Vec::new();
        scalar::evaluate_with_memory(&body, &mut registers, |opcode, sources| {
            assert!(
                matches!(opcode, Opcode::Texture(texture) if matches!(texture.kind, TextureKind::Atomic(_)))
            );
            effects.push(sources.to_vec());
            91
        });
        assert_eq!(effects, [vec![(-5i32) as u32, 37]]);
        assert_eq!(registers[4], if reduction { 37 } else { 91 });
    }
}

#[test]
fn surface_reductions_keep_result_history_and_descriptors() {
    for (prefix, encoding) in [(0x3ad6u64, Encoding::Sured), (0x3ad4, Encoding::SuredB)] {
        let word = (prefix << 50)
            | (1 << 33)
            | (1 << 23)
            | (1 << 8)
            | (7 << 16)
            | (if encoding == Encoding::SuredB {
                6 << 39
            } else {
                0
            })
            | 4;
        let state = TextureState {
            dimension: Dim::DimBuffer,
            array: false,
            multisample: false,
            shadow: false,
            format: ImageFormat::R32ui,
            normalized_coordinates: true,
        };
        let capture = if encoding == Encoding::SuredB {
            bindless_shaped_input(&[word], state)
        } else {
            shaped_input(&[word], state)
        };
        let shader = compile_compute(&capture).unwrap();
        assert_eq!(shader.metadata().images.len(), 1);
        assert!(shader.metadata().images[0].usage.image_atomic);
        assert!(shader.metadata().images[0].usage.image_store);
        // An always-false instruction is skipped before its unused result is created.
        let inert = (word & !(15 << 16)) | (15 << 16);
        compile_compute(&shaped_input(&[inert], state)).unwrap();
    }
}

#[test]
fn texel_fetch_and_size_queries_keep_scalar_unscaled_resources() {
    for fetch in [
        (0x3700u64 << 50) | (1 << 31) | (1 << 8) | (255 << 20) | (7 << 16) | 4,
        (0x3680u64 << 50) | (255 << 28) | (1 << 8) | (255 << 20) | (7 << 16) | 4,
    ] {
        let query = (0x37d2u64 << 50) | (255 << 8) | (7 << 16) | (1 << 22) | (1 << 31) | 4;
        let shader = compile_compute(&shaped_input(
            &[fetch, STORE_RESULT, query, STORE_RESULT],
            TextureState {
                dimension: Dim::DimBuffer,
                array: false,
                multisample: false,
                shadow: false,
                format: ImageFormat::R32f,
                normalized_coordinates: true,
            },
        ))
        .unwrap();
        let descriptor = &shader.metadata().textures[0];
        assert_eq!(descriptor.shape.unwrap().dimension, Dim::DimBuffer);
        assert_eq!(descriptor.format, ImageFormat::Unknown);
        assert!(!descriptor.usage.queries_coordinate_normalization);
        assert!(descriptor.usage.needs_scale_value);
        assert!(descriptor.usage.resolution_scale_unsupported);
        assert!(shader.metadata().support_buffer.is_none());
    }
}

#[test]
fn sized_texel_storage_keeps_components_and_write_ownership() {
    for (size, format) in [
        (0u64, ImageFormat::R8ui),
        (1, ImageFormat::R8i),
        (2, ImageFormat::R16ui),
        (3, ImageFormat::R16i),
        (4, ImageFormat::R32ui),
        (5, ImageFormat::Rg32ui),
        (6, ImageFormat::Rgba32ui),
        (7, ImageFormat::Rgba32ui),
    ] {
        let surface = |prefix: u64| {
            (prefix << 50) | (1 << 33) | (size << 20) | (1 << 23) | (1 << 8) | (7 << 16) | 4
        };
        let shader = compile_compute(&shaped_input(
            &[surface(0x3ac6u64), STORE_RESULT, surface(0x3ace)],
            TextureState {
                dimension: Dim::DimBuffer,
                array: false,
                multisample: false,
                shadow: false,
                format,
                normalized_coordinates: true,
            },
        ))
        .unwrap();
        let descriptor = &shader.metadata().images[0];
        assert_eq!(descriptor.shape.unwrap().dimension, Dim::DimBuffer);
        assert_eq!(descriptor.format, format);
        assert!(descriptor.usage.image_load && descriptor.usage.image_store);
        assert!(shader.metadata().support_buffer.is_none());
    }
}

#[test]
fn texture_shapes_preserve_layers_volume_and_cube_coordinates() {
    for (encoded, dimension, array) in [
        (0, Dim::Dim1D, false),
        (1, Dim::Dim1D, true),
        (3, Dim::Dim2D, true),
        (4, Dim::Dim3D, false),
        (6, Dim::DimCube, false),
        (7, Dim::DimCube, true),
    ] {
        let tex = (0x3000u64 << 50)
            | (1 << 55)
            | (encoded << 28)
            | (1 << 31)
            | (255 << 8)
            | (255 << 20)
            | (7 << 16)
            | 4;
        let shader = compile_compute(&shaped_input(
            &[tex, STORE_RESULT],
            TextureState {
                dimension,
                array,
                multisample: false,
                shadow: false,
                format: ImageFormat::Rgba8,
                normalized_coordinates: true,
            },
        ))
        .unwrap();
        let shape = shader.metadata().textures[0].shape.unwrap();
        assert_eq!(
            shape.dimension,
            if dimension == Dim::Dim1D {
                Dim::Dim2D
            } else {
                dimension
            }
        );
        assert_eq!(shape.array, array);
        assert!(shader.metadata().support_buffer.is_none());
    }
}

#[test]
fn surface_shapes_preserve_array_layers_and_volume_depth() {
    for (encoded, dimension, array) in [
        (0, Dim::Dim1D, false),
        (2, Dim::Dim1D, true),
        (4, Dim::Dim2D, true),
        (5, Dim::Dim3D, false),
    ] {
        let store = (0x3acau64 << 50) | (encoded << 33) | (1 << 20) | (255 << 8) | (7 << 16) | 4;
        let shader = compile_compute(&shaped_input(
            &[store],
            TextureState {
                dimension,
                array,
                multisample: false,
                shadow: false,
                format: ImageFormat::R32ui,
                normalized_coordinates: true,
            },
        ))
        .unwrap();
        let descriptor = shader.metadata().images[0];
        assert_eq!(
            descriptor.shape.unwrap().dimension,
            if dimension == Dim::Dim1D {
                Dim::Dim2D
            } else {
                dimension
            }
        );
        assert_eq!(descriptor.shape.unwrap().array, array);
        assert!(descriptor.usage.image_store);
        assert!(shader.metadata().support_buffer.is_none());
    }
}

#[test]
fn depth_comparison_and_multisample_fetch_keep_distinct_shapes() {
    for (fetch, array) in [(false, false), (false, true), (true, false)] {
        let op = (if fetch { 0x3700u64 } else { 0x3000u64 } << 50)
            | (if fetch { 0 } else { 1 << 55 })
            | (1 << 50)
            | ((if array { 3 } else { 2 }) << 28)
            | (1 << 31)
            | (255 << 8)
            | (255 << 20)
            | (7 << 16)
            | 4;
        let shader = compile_compute(&shaped_input(
            &[op, STORE_RESULT],
            TextureState {
                dimension: Dim::Dim2D,
                array,
                multisample: fetch,
                shadow: !fetch,
                format: ImageFormat::Rgba8,
                normalized_coordinates: true,
            },
        ))
        .unwrap();
        let shape = shader.metadata().textures[0].shape.unwrap();
        assert_eq!(shape.multisample, fetch);
        assert_eq!(shape.shadow, !fetch);
        assert_eq!(shape.array, array);
    }
}

#[test]
fn shape_queries_include_volume_or_array_depth_and_sample_count() {
    for (dimension, array, multisample, query, mask) in [
        (Dim::Dim3D, false, false, 1, 4),
        (Dim::Dim2D, true, false, 1, 4),
        (Dim::DimCube, true, false, 1, 4),
        (Dim::Dim2D, false, true, 2, 4),
    ] {
        let op = (0x37d2u64 << 50) | (255 << 8) | (7 << 16) | (query << 22) | (mask << 31) | 4;
        let shader = compile_compute(&shaped_input(
            &[op, STORE_RESULT],
            TextureState {
                dimension,
                array,
                multisample,
                shadow: false,
                format: ImageFormat::Rgba8,
                normalized_coordinates: true,
            },
        ))
        .unwrap();
        assert_eq!(
            shader.metadata().textures[0].shape.unwrap(),
            TextureShape {
                dimension,
                array,
                multisample,
                shadow: false,
            }
        );
    }
}

#[test]
fn non_multisample_sample_queries_return_errors() {
    let query = (0x37d2u64 << 50) | (255 << 8) | (7 << 16) | (2 << 22) | (4 << 31) | 4;
    assert!(matches!(
        compile_compute(&input(&[query, STORE_RESULT], ImageFormat::Rgba8)),
        Err(crate::spirv::ShaderError::InvalidSsa { .. })
    ));
}

#[test]
fn static_sample_and_fetch_keep_distinct_resource_semantics() {
    let tex = (0x3000u64 << 50)
        | (1 << 55)
        | (2 << 28)
        | (1 << 31)
        | (255 << 8)
        | (255 << 20)
        | (7 << 16)
        | 4;
    let sample = compile_compute(&input(&[tex, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
    assert_eq!(sample.metadata().textures.len(), 1);
    let descriptor = sample.metadata().textures[0];
    assert_eq!(descriptor.shape.unwrap().dimension, Dim::Dim2D);
    assert!(!descriptor.usage.needs_scale_value);
    assert!(descriptor.usage.queries_coordinate_normalization);
    assert!(!descriptor.usage.image_store);

    let tld = (0x3700u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16) | 4;
    let fetch = compile_compute(&input(&[tld, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
    assert!(
        !fetch.metadata().textures[0]
            .usage
            .queries_coordinate_normalization
    );
    assert!(fetch.metadata().textures[0].usage.needs_scale_value);
    assert!(!fetch.metadata().textures[0].usage.image_store);
}

/// A one-coordinate fetch reads a buffer or a texture by what is bound, so a translation made
/// with an empty slot does not serve a slot that holds a buffer, for the short encodings too; a
/// two-coordinate fetch reads a texture whatever is bound.
#[test]
fn one_coordinate_fetches_refuse_a_buffer_bound_later() {
    let tld = |coordinates: u64| {
        (0x3700u64 << 50) | (coordinates << 28) | (1 << 31) | (255 << 20) | (7 << 16) | 4
    };
    let tlds =
        |opcode: u64| (opcode << 50) | (255 << 28) | (255 << 8) | (255 << 20) | (7 << 16) | 4;
    let fetch = |instruction: u64, bound: Option<Dim>| {
        let key = TextureKey {
            constant_buffer_slot: -1,
            handle: 0,
        };
        let textures: Vec<_> = bound
            .map(|dimension| TextureState {
                dimension,
                array: false,
                multisample: false,
                shadow: false,
                format: ImageFormat::Rgba8,
                normalized_coordinates: true,
            })
            .map(|state| (key, state))
            .into_iter()
            .collect();
        let source = bound_input(&[instruction, STORE_RESULT], &textures);
        let options = crate::CompileOptions {
            pool_handles: Some(2),
            ..source.options()
        };
        let stage = source.stages()[0].clone();
        CompilationInput::compute(stage, *source.host(), source.bindings(), options).unwrap()
    };
    let cases = [
        (tld(0), false),
        (tlds(0x3680), false),
        (tlds(0x3480), false),
        (tld(2), true),
    ];
    for (instruction, serves_buffer) in cases {
        let empty = fetch(instruction, None);
        let program = compile_compute(&empty).unwrap();
        let canonical = empty.specialization_only(&program);
        let specialization = canonical.successful_specialization(&program).unwrap();
        for (dimension, serves) in [(Dim::Dim2D, true), (Dim::DimBuffer, serves_buffer)] {
            let later = fetch(instruction, Some(dimension));
            assert_eq!(canonical.matches_canonical(&later), serves);
            assert_eq!(
                canonical.matches_successful(&later, &specialization),
                serves
            );
        }
    }
}

#[test]
fn image_load_and_store_share_typed_writable_resource() {
    let suld = (0x3ac2u64 << 50) | (3 << 33) | (1 << 20) | (255 << 8) | (7 << 16) | 4;
    let sust = (0x3acau64 << 50) | (3 << 33) | (1 << 20) | (255 << 8) | (7 << 16) | 4;
    let shader = compile_compute(&input(&[suld, sust], ImageFormat::R32ui)).unwrap();
    assert!(shader.metadata().textures.is_empty());
    assert_eq!(shader.metadata().images.len(), 1);
    let image = shader.metadata().images[0];
    assert_eq!(image.format, ImageFormat::R32ui);
    assert!(image.usage.image_store);
    assert!(image.usage.resolution_scale_unsupported);
}

#[test]
fn captured_atomic_effect_survives_an_unused_old_value() {
    let atomic = (0x3a80u64 << 50) | (3 << 33) | (255 << 8) | (255 << 20) | (7 << 16) | 4;
    let shader = compile_compute(&input(&[atomic], ImageFormat::R32ui)).unwrap();
    assert_eq!(shader.metadata().images.len(), 1);
    assert!(shader.metadata().images[0].usage.image_store);
}

#[test]
fn size_queries_and_compact_forms_keep_resource_ownership() {
    let query = (0x37d2u64 << 50) | (255 << 8) | (7 << 16) | (1 << 22) | (3 << 31) | 4;
    let size = compile_compute(&input(&[query, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
    assert_eq!(
        size.metadata().support_buffer,
        Some(Binding { set: 0, binding: 0 })
    );

    let levels = (query & !(15 << 31)) | (8 << 31);
    let levels = compile_compute(&input(&[levels, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
    assert!(levels.metadata().support_buffer.is_none());

    let texs =
        (0x3600u64 << 50) | (2 << 53) | (255 << 28) | (255 << 8) | (255 << 20) | (7 << 16) | 4;
    let sample = compile_compute(&input(&[texs, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
    assert_eq!(sample.metadata().textures.len(), 1);
    assert!(sample.metadata().support_buffer.is_none());

    let tlds =
        (0x3680u64 << 50) | (2 << 53) | (255 << 28) | (255 << 8) | (255 << 20) | (7 << 16) | 4;
    let fetch = compile_compute(&input(&[tlds, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
    assert_eq!(
        fetch.metadata().support_buffer,
        Some(Binding { set: 0, binding: 0 })
    );
}

#[test]
#[ignore = "requires external spirv-val"]
fn emitted_texture_resources_validate_for_vulkan() {
    let mut host = capture::host(32);
    host.shader_non_uniform_indexing = true;
    for (name, input) in [
        ("indexed-fetch", texture_capture::indexed(host, false)),
        ("indexed-store-load", texture_capture::indexed(host, true)),
        ("indexed-sample", texture_capture::indexed_sample(host)),
        (
            "indexed-typed-store-load",
            texture_capture::indexed_typed_store_load(host),
        ),
    ] {
        validate(name, compile_compute(&input).unwrap().words());
    }
    for mode in [0u64, 2, 6] {
        let word = (0x3000u64 << 50)
            | (mode << 55)
            | (2 << 28)
            | (1 << 31)
            | (255 << 8)
            | (255 << 20)
            | (7 << 16)
            | 4;
        let shader = compile_compute(&input(&[word, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
        validate("sampled-implicit-bias-compute", shader.words());
    }
    for target in [1u64, 4, 7, 10, 12] {
        for prefix in [0x3600u64, 0x3400] {
            let word = (prefix << 50)
                | (target << 53)
                | (255 << 28)
                | (255 << 8)
                | (255 << 20)
                | (7 << 16)
                | 4;
            let shader =
                compile_compute(&input(&[word, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
            validate("sampled-compact-implicit", shader.words());
        }
    }
    for offset in [0u64, 1, 2] {
        for shadow in [false, true] {
            let word = (0x3200u64 << 50)
                | (2 << 28)
                | (1 << 31)
                | (offset << 54)
                | (u64::from(shadow) << 50)
                | (255 << 8)
                | (255 << 20)
                | (7 << 16)
                | 4;
            let captured = input(&[word, STORE_RESULT], ImageFormat::Rgba8);
            for four_supported in [false, true] {
                let mut host = *captured.host();
                host.texture_gather_offsets = four_supported;
                let captured = CompilationInput::compute(
                    captured.stages()[0].clone(),
                    host,
                    captured.bindings(),
                    captured.options(),
                )
                .unwrap();
                let shader = compile_compute(&captured).unwrap();
                validate("sampled-gather-operands", shader.words());
            }
        }
    }
    let grad = (0x3780u64 << 50) | (2 << 28) | (1 << 31) | (1 << 8) | (10 << 20) | (7 << 16) | 4;
    for word in [
        grad,
        grad | (1 << 35),
        (0x3000u64 << 50)
            | (2 << 28)
            | (1 << 31)
            | (3 << 55)
            | (1 << 54)
            | (1 << 8)
            | (10 << 20)
            | (7 << 16)
            | 4,
        (0x3700u64 << 50)
            | (2 << 28)
            | (1 << 31)
            | (1 << 35)
            | (1 << 8)
            | (10 << 20)
            | (7 << 16)
            | 4,
        (0x3480u64 << 50) | (4 << 53) | (255 << 28) | (1 << 8) | (10 << 20) | (7 << 16) | 4,
    ] {
        let emitted = compile_compute(&input(&[word, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
        validate("advanced-texture-operands", emitted.words());
        let mov = (0x0040u64 << 50) | (7 << 16) | (0x2f << 20) | 10;
        let emitted =
            compile_compute(&input(&[mov, word, STORE_RESULT], ImageFormat::Rgba8)).unwrap();
        validate("advanced-texture-constant-offset", emitted.words());
    }
    let sample = (0x3000u64 << 50)
        | (1 << 55)
        | (2 << 28)
        | (1 << 31)
        | (255 << 8)
        | (255 << 20)
        | (7 << 16)
        | 4;
    let fetch =
        (0x3700u64 << 50) | (2 << 28) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16) | 4;
    let load = (0x3ac2u64 << 50) | (3 << 33) | (1 << 20) | (255 << 8) | (7 << 16) | 4;
    let store = (0x3acau64 << 50) | (3 << 33) | (1 << 20) | (255 << 8) | (7 << 16) | 4;
    let atomic = (0x3a80u64 << 50) | (3 << 33) | (255 << 8) | (255 << 20) | (7 << 16) | 4;
    for (name, code, format) in [
        ("sample", vec![sample, STORE_RESULT], ImageFormat::Rgba8),
        ("fetch", vec![fetch, STORE_RESULT], ImageFormat::Rgba8),
        ("image-load-store", vec![load, store], ImageFormat::R32ui),
        ("image-atomic", vec![atomic], ImageFormat::R32ui),
    ] {
        let shader = compile_compute(&input(&code, format)).unwrap();
        validate(name, shader.words());
    }
    for (size, format) in [
        (0u64, ImageFormat::R8ui),
        (1, ImageFormat::R8i),
        (2, ImageFormat::R16ui),
        (3, ImageFormat::R16i),
        (4, ImageFormat::R32ui),
        (5, ImageFormat::Rg32ui),
        (6, ImageFormat::Rgba32ui),
        (7, ImageFormat::Rgba32ui),
    ] {
        let word = |prefix: u64| {
            (prefix << 50) | (1 << 33) | (size << 20) | (1 << 23) | (1 << 8) | (7 << 16) | 4
        };
        let shader = compile_compute(&shaped_input(
            &[word(0x3ac6), STORE_RESULT, word(0x3ace)],
            TextureState {
                dimension: Dim::DimBuffer,
                array: false,
                multisample: false,
                shadow: false,
                format,
                normalized_coordinates: true,
            },
        ))
        .unwrap();
        validate(&format!("texel-buffer-sized-{size}"), shader.words());
    }
    for prefix in [0x3700u64, 0x3680] {
        let fetch = (prefix << 50)
            | (if prefix == 0x3680 { 255 << 28 } else { 1 << 31 })
            | (1 << 8)
            | (255 << 20)
            | (7 << 16)
            | 4;
        let query = (0x37d2u64 << 50) | (255 << 8) | (7 << 16) | (1 << 22) | (1 << 31) | 4;
        let shader = compile_compute(&shaped_input(
            &[fetch, STORE_RESULT, query, STORE_RESULT],
            TextureState {
                dimension: Dim::DimBuffer,
                array: false,
                multisample: false,
                shadow: false,
                format: ImageFormat::R32f,
                normalized_coordinates: true,
            },
        ))
        .unwrap();
        validate(&format!("texel-buffer-fetch-{prefix}"), shader.words());
    }
    for line in include_str!("../../../tests/fixtures/shader-texture-spirv.jsonl")
        .lines()
        .chain(include_str!("../../../tests/fixtures/shader-texture-shape-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-texel-buffer-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-texture-advanced-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-texture-sampled-spirv.jsonl").lines())
        .chain(
            include_str!("../../../tests/fixtures/shader-texture-sampled-nan-spirv.jsonl").lines(),
        )
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let result = compile_compute(&texture_capture::recorded(input, capture::host(32)));
        if record["source_elimination"].as_bool() == Some(true) {
            let shader = result.as_ref().unwrap();
            assert!(shader.metadata().images[0].usage.image_atomic);
            assert!(shader.metadata().images[0].usage.image_store);
        }
        if let Some(gap) = record["unsupported"].as_str() {
            assert!(matches!(result,
                Err(crate::spirv::ShaderError::InvalidSsa { reason, .. }) if reason == gap
            ));
            continue;
        }
        let shader = result.unwrap();
        validate(input["id"].as_str().unwrap(), shader.words());
    }
    for (dim, dimension, array) in [
        (0, Dim::Dim1D, false),
        (1, Dim::Dim1D, true),
        (3, Dim::Dim2D, true),
        (4, Dim::Dim3D, false),
        (6, Dim::DimCube, false),
        (7, Dim::DimCube, true),
    ] {
        for shadow in [false, true] {
            if dimension == Dim::Dim3D && shadow {
                continue;
            }
            for normalized in [false, true] {
                let tex = (0x3000u64 << 50)
                    | (1 << 55)
                    | (dim << 28)
                    | (1 << 31)
                    | (u64::from(shadow) << 50)
                    | (255 << 8)
                    | (255 << 20)
                    | (7 << 16)
                    | 4;
                let shader = compile_compute(&shaped_input(
                    &[tex, STORE_RESULT],
                    TextureState {
                        dimension,
                        array,
                        multisample: false,
                        shadow,
                        format: ImageFormat::Rgba8,
                        normalized_coordinates: normalized,
                    },
                ))
                .unwrap();
                validate(
                    &format!("shape-{dim}-{shadow}-{normalized}"),
                    shader.words(),
                );
            }
        }
    }
    for (dim, dimension, array) in [
        (0, Dim::Dim1D, false),
        (2, Dim::Dim1D, true),
        (4, Dim::Dim2D, true),
        (5, Dim::Dim3D, false),
    ] {
        let store = (0x3acau64 << 50) | (dim << 33) | (1 << 20) | (255 << 8) | (7 << 16) | 4;
        let load = (0x3ac2u64 << 50) | (dim << 33) | (1 << 20) | (255 << 8) | (7 << 16) | 4;
        let atomic = (0x3a80u64 << 50) | (dim << 33) | (255 << 20) | (255 << 8) | (7 << 16) | 4;
        let shader = compile_compute(&shaped_input(
            &[store, load, STORE_RESULT, atomic],
            TextureState {
                dimension,
                array,
                multisample: false,
                shadow: false,
                format: ImageFormat::R32ui,
                normalized_coordinates: true,
            },
        ))
        .unwrap();
        validate(&format!("surface-{dim}"), shader.words());
    }
    let fetch = (0x3700u64 << 50)
        | (1 << 50)
        | (2 << 28)
        | (1 << 31)
        | (255 << 8)
        | (255 << 20)
        | (7 << 16)
        | 4;
    let query = (0x37d2u64 << 50) | (2 << 22) | (4 << 31) | (255 << 8) | (7 << 16) | 4;
    let shader = compile_compute(&shaped_input(
        &[fetch, STORE_RESULT, query, STORE_RESULT],
        TextureState {
            dimension: Dim::Dim2D,
            array: false,
            multisample: true,
            shadow: false,
            format: ImageFormat::Rgba8,
            normalized_coordinates: true,
        },
    ))
    .unwrap();
    validate("multisample-fetch-query", shader.words());
}

fn validate(name: &str, words: &[u32]) {
    let path =
        std::env::temp_dir().join(format!("jinnxd-texture-{name}-{}.spv", std::process::id()));
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    let validator = std::env::var_os("SPIRV_VAL").unwrap_or_else(|| "spirv-val".into());
    let output = std::process::Command::new(validator)
        .args(["--target-env", "vulkan1.1"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(
        output.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn resource_fixtures_compile_through_production_entry() {
    for line in include_str!("../../../tests/fixtures/shader-texture-spirv.jsonl")
        .lines()
        .chain(include_str!("../../../tests/fixtures/shader-texture-shape-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-texel-buffer-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-texture-advanced-spirv.jsonl").lines())
        .chain(include_str!("../../../tests/fixtures/shader-texture-sampled-spirv.jsonl").lines())
        .chain(
            include_str!("../../../tests/fixtures/shader-texture-sampled-nan-spirv.jsonl").lines(),
        )
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let result = compile_compute(&texture_capture::recorded(input, capture::host(32)));
        if record["source_elimination"].as_bool() == Some(true) {
            let shader = result.as_ref().unwrap();
            assert!(shader.metadata().images[0].usage.image_atomic);
            assert!(shader.metadata().images[0].usage.image_store);
        }
        if let Some(gap) = record["unsupported"].as_str() {
            assert!(matches!(result,
                Err(crate::spirv::ShaderError::InvalidSsa { reason, .. }) if reason == gap
            ));
            continue;
        }
        let shader = result.unwrap_or_else(|error| panic!("{}: {error}", input["id"]));
        assert!(shader.metadata().storage_buffers[0].write);
        assert_eq!(
            shader.metadata().textures.len() + shader.metadata().images.len(),
            1
        );
        let id = input["id"].as_str().unwrap();
        if std::env::var_os("SPIRV_VAL").is_some()
            && matches!(
                id,
                "texture-unnormalized"
                    | "texture-fetch"
                    | "sampled-gather-four-fallback"
                    | "sampled-shadow-four-fallback"
                    | "sampled-gather-unnormalized"
                    | "sampled-gather-precision"
            )
        {
            validate(id, shader.words());
        }
        let image = id.starts_with("image-")
            || id.starts_with("shape-image-")
            || id.starts_with("buffer-raw-")
            || id.contains("buffer-bindless-raw-")
            || id == "buffer-component-store-load"
            || id.starts_with("buffer-atomic-")
            || id.starts_with("buffer-reduction-");
        assert_eq!(!shader.metadata().images.is_empty(), image, "{id}");
    }
    for input in [
        texture_capture::sampled(capture::host(32)),
        texture_capture::image_load_store(capture::host(32)),
    ] {
        compile_compute(&input).unwrap();
    }
}

fn bindless_input(code: &[u64], format: ImageFormat) -> CompilationInput {
    bindless_shaped_input(
        code,
        TextureState {
            dimension: Dim::Dim2D,
            array: false,
            multisample: false,
            shadow: false,
            format,
            normalized_coordinates: true,
        },
    )
}

fn bindless_shaped_input(code: &[u64], state: TextureState) -> CompilationInput {
    let mut words = vec![0, (0x1326u64 << 50) | 6 | (7 << 16) | (4 << 20)];
    for &word in code {
        if words.len().is_multiple_of(4) {
            words.push(0);
        }
        words.push(word);
    }
    if words.len().is_multiple_of(4) {
        words.push(0);
    }
    words.push(0xe300_0000_0007_000f);
    let mut host = capture::host(32);
    host.image_load_formatted = false;
    host.non_constant_texture_offset = false;
    texture_capture::captured(
        host,
        &words,
        &[(
            TextureKey {
                constant_buffer_slot: 0,
                handle: 4,
            },
            state,
        )],
        16,
    )
}

#[test]
fn static_cb_texel_handles_keep_buffers_or_rewrite_1d() {
    let fetch = (0x3740u64 << 50) | (1 << 31) | (1 << 8) | (6 << 20) | (7 << 16) | 4;
    let load = (0x3ac0u64 << 50) | (1 << 33) | (1 << 20) | (1 << 8) | (6 << 39) | (7 << 16) | 4;
    let raw = (0x3ac4u64 << 50)
        | (1 << 33)
        | (4 << 20)
        | (1 << 23)
        | (1 << 8)
        | (6 << 39)
        | (7 << 16)
        | 4;
    for dimension in [Dim::DimBuffer, Dim::Dim1D] {
        for word in [fetch, load, raw] {
            let state = TextureState {
                dimension,
                array: false,
                multisample: false,
                shadow: false,
                format: ImageFormat::R32ui,
                normalized_coordinates: true,
            };
            let shader =
                compile_compute(&bindless_shaped_input(&[word, STORE_RESULT], state)).unwrap();
            let descriptor = shader
                .metadata()
                .textures
                .iter()
                .chain(&shader.metadata().images)
                .next()
                .unwrap();
            assert_eq!(
                descriptor.key,
                TextureKey {
                    constant_buffer_slot: 0,
                    handle: 4
                }
            );
            assert_eq!(
                descriptor.shape.unwrap().dimension,
                if dimension == Dim::DimBuffer {
                    Dim::DimBuffer
                } else {
                    Dim::Dim2D
                }
            );
            assert_eq!(
                shader.metadata().support_buffer.is_some(),
                dimension == Dim::Dim1D
            );
        }
    }
    for capture in [
        texture_capture::texel_fetch(capture::host(32)),
        texture_capture::texel_atomic(capture::host(32)),
    ] {
        let shader = compile_compute(&capture).unwrap();
        assert!(shader.metadata().support_buffer.is_none());
        assert!(shader.metadata().storage_buffers[0].write);
    }
}

#[test]
fn texel_buffer_rejects_filtered_lod_and_nonscalar_queries() {
    let state = TextureState {
        dimension: Dim::DimBuffer,
        array: false,
        multisample: false,
        shadow: false,
        format: ImageFormat::R32f,
        normalized_coordinates: true,
    };
    let sample =
        (0x3000u64 << 50) | (1 << 55) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16) | 4;
    let fetch_lod =
        (0x3700u64 << 50) | (1 << 55) | (1 << 31) | (255 << 8) | (255 << 20) | (7 << 16) | 4;
    let query = (0x37d2u64 << 50) | (255 << 8) | (7 << 16) | (1 << 22) | 4;
    for word in [
        sample,
        fetch_lod,
        query | (2 << 31),
        query | (8 << 31),
        (query & !(63 << 22)) | (2 << 22) | (4 << 31),
    ] {
        assert!(compile_compute(&shaped_input(&[word, STORE_RESULT], state)).is_err());
    }
}

#[test]
fn direct_cb_bindless_images_preserve_captured_integer_formats() {
    let load = (0x3ac0u64 << 50) | (3 << 33) | (1 << 20) | (255 << 8) | (7 << 16) | (6 << 39) | 4;
    let store = (0x3ac8u64 << 50) | (3 << 33) | (1 << 20) | (255 << 8) | (7 << 16) | (6 << 39) | 4;
    let sd32 = (0x3a9cu64 << 50)
        | (3 << 33)
        | (6 << 36)
        | (255 << 8)
        | (255 << 20)
        | (7 << 16)
        | (6 << 39)
        | 4;
    for format in [ImageFormat::R32ui, ImageFormat::R32i] {
        for code in [vec![load, store, STORE_RESULT], vec![sd32]] {
            let shader = compile_compute(&bindless_input(&code, format)).unwrap();
            assert_eq!(shader.metadata().images[0].format, format);
            assert!(shader.metadata().images[0].usage.image_store);
        }
    }
}

#[test]
fn bindless_b2_size_ignores_destination_predicate_bits() {
    let atomic = (0x3ae0u64 << 50)
        | (3 << 33)
        | (1 << 36)
        | (7 << 51)
        | (255 << 8)
        | (255 << 20)
        | (7 << 16)
        | (6 << 39)
        | (1 << 29)
        | 4;
    let shader = compile_compute(&bindless_input(&[atomic], ImageFormat::R32i)).unwrap();
    assert_eq!(shader.metadata().images[0].format, ImageFormat::R32i);
    assert!(shader.metadata().images[0].usage.image_atomic);
}

#[test]
fn unnormalized_sampling_advertises_required_runtime_scale() {
    let record: serde_json::Value =
        include_str!("../../../tests/fixtures/shader-texture-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|record| record["input"]["id"] == "texture-unnormalized")
            .unwrap();
    let shader = compile_compute(&texture_capture::recorded(
        &record["input"],
        capture::host(32),
    ))
    .unwrap();
    assert!(shader.metadata().support_buffer.is_some());
    assert!(shader.metadata().textures[0].usage.needs_scale_value);
}

#[test]
fn malformed_typed_texture_ssa_returns_errors_before_emission() {
    use crate::{
        cfg::{Block, ControlFlowGraph, Terminator},
        ir::{
            Opcode, Operation, TextureBinding, TextureInstruction, TextureKind, TextureOffset,
            Value,
        },
        ssa::SsaGraph,
    };
    let input = input(&[], ImageFormat::Rgba8);
    let cases = [
        (TextureKind::QuerySize, 4, 1, true, Some(0), 1, Dim::Dim2D),
        (TextureKind::QueryLevels, 2, 1, true, None, 1, Dim::Dim2D),
        (TextureKind::QuerySamples, 2, 1, true, None, 1, Dim::Dim2D),
        (TextureKind::QuerySamples, 1, 1, true, None, 1, Dim::Dim2D),
        (TextureKind::QuerySize, 3, 1, true, Some(0), 1, Dim::Dim2D),
        (TextureKind::Sample, 1, 1, false, None, 3, Dim::Dim2D),
        (TextureKind::Sample, 1, 1, false, Some(0), 3, Dim::Dim2D),
        (TextureKind::QuerySize, 1, 1, true, None, 1, Dim::DimRect),
        (TextureKind::QuerySize, 1, 1, true, None, 1, Dim::Dim1D),
    ]
    .into_iter()
    .map(|case| (case, TextureOffset::None))
    .chain([
        (
            (TextureKind::Sample, 1, 1, true, None, 5, Dim::Dim2D),
            TextureOffset::Single,
        ),
        (
            (
                TextureKind::Gather { component: Some(0) },
                1,
                1,
                true,
                None,
                10,
                Dim::Dim2D,
            ),
            TextureOffset::Four,
        ),
    ]);
    for ((kind, mask, count, normalized, scale_index, sources, instruction_dimension), offset) in
        cases
    {
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        let shape = TextureShape {
            dimension: Dim::Dim2D,
            array: false,
            multisample: false,
            shadow: false,
        };
        let binding = registry
            .texture(
                input.stages()[0].resources(),
                &mut BindingAllocator::new(input.bindings()),
                TextureRequest {
                    key: TextureKey {
                        constant_buffer_slot: -1,
                        handle: 0,
                    },
                    operation: if matches!(kind, TextureKind::Sample | TextureKind::Gather { .. }) {
                        TextureOperation::Sample
                    } else {
                        TextureOperation::QuerySize
                    },
                    shape: Some(shape),
                    format: ImageFormat::Unknown,
                    array_length: 1,
                    separate: false,
                    integer_coordinates: false,
                    queries_coordinate_normalization: true,
                    coherent: false,
                    comparison: false,
                },
            )
            .unwrap();
        let graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations: vec![Operation {
                        opcode: Opcode::Texture(TextureInstruction {
                            shape_from_texture: false,
                            kind,
                            lod: ir::TextureLod::Level,
                            offset,
                            binding: TextureBinding::Resolved(binding),
                            shape: Some(TextureShape {
                                dimension: instruction_dimension,
                                ..shape
                            }),
                            mask,
                            format: ImageFormat::Unknown,
                            coherent: false,
                            normalized,
                            shader_comparison: None,
                            scale_index,
                        }),
                        destinations: (0..count).map(Value::Local).collect(),
                        sources: vec![Value::Constant(0); sources].into(),
                    }],
                    terminator: Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        if kind == TextureKind::Sample && offset == TextureOffset::Single {
            let mut missing_shape = graph.clone();
            let Opcode::Texture(ref mut texture) =
                missing_shape.graph.blocks[0].operations[0].opcode
            else {
                unreachable!()
            };
            texture.shape = None;
            assert!(
                HelperFunctionManager::new(
                    1,
                    Stage::Compute,
                    crate::ampere::FragmentMovement::Shuffle
                )
                .finish(
                    vec![missing_shape],
                    vec![context::FunctionRegisters {
                        inputs: vec![],
                        outputs: vec![]
                    }],
                    input.host(),
                )
                .is_err()
            );
            let mut missing_coordinates = graph.clone();
            missing_coordinates.graph.blocks[0].operations[0].sources = Vec::new().into();
            assert!(
                HelperFunctionManager::new(
                    1,
                    Stage::Compute,
                    crate::ampere::FragmentMovement::Shuffle
                )
                .finish(
                    vec![missing_coordinates],
                    vec![context::FunctionRegisters {
                        inputs: vec![],
                        outputs: vec![]
                    }],
                    input.host(),
                )
                .is_err()
            );
        }
        let result = crate::spirv::prepare_compute_program(
            ShaderIrProgram {
                functions: vec![IrFunction {
                    graph,
                    registers: context::FunctionRegisters {
                        inputs: vec![],
                        outputs: vec![],
                    },
                    returns_value: false,
                }],
            },
            registry,
            &input,
            crate::ampere::SubgroupWidth::Reported,
            crate::stage_program::FloatModel::Host,
        )
        .and_then(|p| p.generate());
        if offset != TextureOffset::None {
            assert!(
                matches!(
                    result,
                    Err(crate::spirv::ShaderError::InvalidSsa {
                        reason: "texture pass precondition",
                        ..
                    })
                ),
                "{kind:?} {offset:?}"
            );
        } else {
            assert!(result.is_err(), "{kind:?} mask {mask}");
        }
    }
}

#[test]
#[ignore = "requires external spirv-val"]
fn unknown_image_formats_keep_numeric_types_and_specialization() {
    use crate::spirv::CompiledShaderMetadata;
    use rspirv::{dr::Operand, spirv::Op};
    let sample = (0x3000u64 << 50)
        | (1 << 55)
        | (2 << 28)
        | (1 << 31)
        | (255 << 8)
        | (255 << 20)
        | (7 << 16)
        | 4;
    let load = (0x3ac0u64 << 50) | (3 << 33) | (1 << 20) | (255 << 8) | (7 << 16) | (6 << 39) | 4;
    for storage in [false, true] {
        let source = |format| {
            let source = if storage {
                bindless_input(&[load, STORE_RESULT], format)
            } else {
                input(&[sample, STORE_RESULT], format)
            };
            let mut host = *source.host();
            host.image_load_formatted = true;
            CompilationInput::compute(
                source.stages()[0].clone(),
                host,
                source.bindings(),
                source.options(),
            )
            .unwrap()
        };
        for (format, signed) in [(ImageFormat::R8ui, 0), (ImageFormat::R32i, 1)] {
            let input = source(format);
            let prepared = crate::spirv::prepare_compute(&input).unwrap();
            let canonical = input.specialization_only(&prepared);
            let specialization = canonical.successful_specialization(&prepared).unwrap();
            assert!(specialization.matches(&input));
            assert!(canonical.matches_canonical(&input));
            let changed = source(ImageFormat::R32f);
            assert!(!canonical.matches_canonical(&changed));
            assert!(!specialization.matches(&changed));
            assert!(!canonical.matches_successful(&changed, &specialization));
            let metadata = prepared.stage_metadata(Stage::Compute).unwrap();
            let descriptor = metadata
                .textures
                .iter()
                .chain(&metadata.images)
                .next()
                .unwrap();
            let resources = canonical.stages()[0].resources();
            let current = changed.stages()[0]
                .resources()
                .texture(descriptor.key)
                .unwrap();
            assert!(!resources.matches_texture_specialization(descriptor, current, storage));
            let shader = prepared.generate().unwrap();
            validate("numeric-image-format", shader.words());
            let module = rspirv::dr::load_words(shader.words()).unwrap();
            let image = module
                .types_global_values
                .iter()
                .find(|instruction| instruction.class.opcode == Op::TypeImage)
                .unwrap();
            assert_eq!(
                image.operands[6],
                Operand::ImageFormat(ImageFormat::Unknown)
            );
            let Operand::IdRef(scalar) = image.operands[0] else {
                panic!("image scalar")
            };
            let scalar = module
                .types_global_values
                .iter()
                .find(|instruction| instruction.result_id == Some(scalar))
                .unwrap();
            assert_eq!(scalar.class.opcode, Op::TypeInt);
            assert_eq!(
                scalar.operands,
                [Operand::LiteralBit32(32), Operand::LiteralBit32(signed)]
            );
        }
    }
}

#[test]
fn surface_formats_keep_unformatted_access_and_fallback_warning() {
    let load = (0x3ac0u64 << 50) | (3 << 33) | (1 << 20) | (255 << 8) | (7 << 16) | (6 << 39) | 4;
    let mut source = bindless_input(&[load, STORE_RESULT], ImageFormat::R32ui);
    let mut host = source.host().to_owned();
    host.image_load_formatted = true;
    source = CompilationInput::compute(
        source.stages()[0].clone(),
        host,
        source.bindings(),
        source.options(),
    )
    .unwrap();
    let formatted = compile_compute(&source).unwrap();
    assert_eq!(formatted.metadata().images[0].format, ImageFormat::Unknown);
    let fallback =
        compile_compute(&bindless_input(&[load, STORE_RESULT], ImageFormat::Unknown)).unwrap();
    assert_eq!(fallback.metadata().images[0].format, ImageFormat::Rgba8);
    assert!(!fallback.metadata().warnings.is_empty());
    let atomic = (0x3a9cu64 << 50)
        | (3 << 33)
        | (6 << 36)
        | (255 << 8)
        | (255 << 20)
        | (7 << 16)
        | (6 << 39)
        | 4;
    let fallback = compile_compute(&bindless_input(&[atomic], ImageFormat::Rgba8)).unwrap();
    assert_eq!(fallback.metadata().images[0].format, ImageFormat::R32i);
    assert!(!fallback.metadata().warnings.is_empty());
}

#[test]
fn shared_constant_offset_capture_decodes_negative_fields() {
    let mut registers = [0; 266];
    let mut offsets = vec![];
    for (index, word) in texture_capture::repeated_shared_offset_words()
        .into_iter()
        .enumerate()
    {
        if index.is_multiple_of(4) || word == 0xe300_0000_0007_000f {
            continue;
        }
        let decoded = identify(index as u64 * 8, word);
        if matches!(decoded.encoding, Encoding::MovC | Encoding::Stg) {
            continue;
        }
        let body = lower_instruction(decoded).unwrap();
        scalar::evaluate_with_memory(&body, &mut registers, |opcode, sources| {
            if matches!(opcode, ir::Opcode::Texture(_)) {
                offsets.push(sources[sources.len() - 2..].to_vec());
                21f32.to_bits()
            } else {
                0
            }
        });
    }
    assert_eq!(offsets, [vec![(-2i32) as u32, 0]]);
    // A constant offset remains legal under the host policy that rejects runtime
    // nonconstant offsets. Production resource resolution must fold the DAG.
    let host = capture::host(32);
    assert!(host.non_constant_texture_offset);
    compile_compute(&texture_capture::repeated_shared_offset(host)).unwrap();
}
