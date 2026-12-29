use crate::tests::common::emission;
use crate::tests::common::graphics_capture;
use crate::tests::common::system_capture as capture;
use crate::tests::common::texture_capture;

use crate::{
    Binding, BindingAllocator, CaptureError, CompilationInput, CompileOptions, ComputeState,
    HandleWord, PoolTextureHandle, ResourceCapture, ResourceRegistry, Stage, StageCapture,
    TextureKey, TextureOperation, TextureRequest, TextureShape, TextureState, TransformFeedback,
    spirv::*,
};
use rspirv::{
    dr::{Operand, load_words},
    spirv as spv,
};

const EXIT: u64 = 0xe300_0000_0007_000f;
const LANE: u64 = (0x3c32u64 << 50) | (33 << 20) | (7 << 16) | 14;
const ADDRESS: u64 = (0x0e12u64 << 50) | (3 << 20) | (7 << 16) | (14 << 8) | 16;
const LDC: u64 = 0xef90000000000000 | (4 << 48) | (2 << 36) | (16 << 8) | (7 << 16) | 6;
const FETCH: u64 = (0x3740u64 << 50) | (2 << 28) | (6 << 20) | (1 << 31) | (1 << 8) | (7 << 16) | 4;
/// MOV R6, c[0][4 * 4].
const TEXTURE_WORD: u64 = (0x1326u64 << 50) | (4 << 20) | (7 << 16) | 6;
/// MOV R7, c[1][12 * 4].
const SAMPLER_WORD: u64 = (0x1326u64 << 50) | (1 << 34) | (12 << 20) | (7 << 16) | 7;
/// LOP.OR R6, R6, R7.
const COMBINE_WORDS: u64 =
    (0x1710u64 << 50) | (1 << 41) | (7 << 48) | (7 << 20) | (6 << 8) | (7 << 16) | 6;
/// A sampled two-dimensional texture.
const PLANE: TextureState = TextureState {
    dimension: spv::Dim::Dim2D,
    array: false,
    multisample: false,
    shadow: false,
    format: spv::ImageFormat::Unknown,
    normalized_coordinates: true,
};
const OBSERVE: u64 = (0x3bd6u64 << 50) | (4 << 48) | (255 << 8) | (7 << 16) | 4;

fn mov(register: u8, value: u32) -> u64 {
    0x0100_0000_0007_f000 | (u64::from(value) << 20) | u64::from(register)
}

fn code(instructions: &[u64]) -> Vec<u64> {
    instructions
        .chunks(3)
        .flat_map(|chunk| std::iter::once(0).chain(chunk.iter().copied()))
        .collect()
}

fn address(instruction: usize) -> u64 {
    (instruction / 3 * 4 + instruction % 3 + 1) as u64 * 8
}

fn branch(instruction: usize, target: usize, predicate: u8) -> u64 {
    0xe240_0000_0000_000f
        | ((address(target).wrapping_sub(address(instruction) + 8) & 0xff_ffff) << 20)
        | (u64::from(predicate) << 16)
}

fn call(instruction: usize, target: usize) -> u64 {
    0xe260_0000_0000_0040
        | ((address(target).wrapping_sub(address(instruction) + 8) & 0xff_ffff) << 20)
}

fn resources(length: u32, textures: &[(TextureKey, TextureState)]) -> ResourceCapture {
    let mut lengths = [Some(65_536); 18];
    lengths[2] = Some(length);
    ResourceCapture::capture(
        5,
        false,
        &lengths,
        1,
        1,
        textures,
        TransformFeedback::Disabled,
    )
    .unwrap()
}

fn compute(
    instructions: &[u64],
    length: u32,
    textures: &[(TextureKey, TextureState)],
) -> CompilationInput {
    compute_with_handles(instructions, length, textures, None)
}

/// `compute`, with the bank of the bound handles of a program that indexes the texture pool.
fn compute_with_handles(
    instructions: &[u64],
    length: u32,
    textures: &[(TextureKey, TextureState)],
    pool_handles: Option<u8>,
) -> CompilationInput {
    CompilationInput::compute(
        StageCapture::compute(
            crate::ShaderIsa::Maxwell,
            &code(instructions),
            &[],
            ComputeState {
                local_size: [4, 1, 1],
                local_memory_bytes: 0,
                shared_memory_bytes: 16,
            },
            resources(length, textures),
        )
        .unwrap(),
        capture::host(32),
        texture_capture::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap()
}

fn fetch(ldc: u64) -> Vec<u64> {
    vec![
        LANE,
        ADDRESS,
        ldc,
        0x5c98078000e70001,
        mov(2, 1),
        FETCH,
        OBSERVE,
        EXIT,
    ]
}

#[test]
fn contextual_phi_handles_resolve_to_the_recorded_descriptor() {
    for line in include_str!("../../../tests/fixtures/shader-texture-context-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = texture_capture::recorded(&record["input"], capture::host(32));
        let artifact = compile_compute(&input).unwrap();
        let descriptors = &artifact.metadata().textures;
        assert_eq!(descriptors.len(), 1);
        let actual = &descriptors[0];
        let recorded = &record["textures"][0];
        assert_eq!(
            actual.key.constant_buffer_slot,
            recorded["slot"].as_i64().unwrap() as i32
        );
        assert_eq!(
            actual.key.handle,
            recorded["handle"].as_i64().unwrap() as i32
        );
        assert_eq!(
            actual.array_length,
            recorded["count"].as_u64().unwrap() as u32
        );
        assert_eq!(actual.binding.set, recorded["set"].as_u64().unwrap() as u32);
        assert_eq!(
            actual.binding.binding,
            recorded["binding"].as_u64().unwrap() as u32
        );
        assert_eq!(actual.separate, recorded["separate"].as_bool().unwrap());
        assert!(artifact.metadata().sampled_image_samplers.is_empty());
        assert!(artifact.metadata().constant_buffers.is_empty());
        assert_eq!(artifact.metadata().storage_buffers.len(), 1);
        assert_eq!(
            artifact.metadata().storage_buffers[0].constant_buffer_slot,
            0
        );
        assert_eq!(
            artifact.metadata().storage_buffers[0].constant_buffer_offset,
            0
        );
        assert!(artifact.metadata().storage_buffers[0].write);
        if let Some(validator) = std::env::var_os("SPIRV_VAL") {
            let path =
                std::env::temp_dir().join(format!("texture-context-{}.spv", std::process::id()));
            let bytes: Vec<_> = artifact
                .words()
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            std::fs::write(&path, bytes).unwrap();
            let output = std::process::Command::new(validator)
                .arg("--target-env")
                .arg("vulkan1.3")
                .arg(&path)
                .output()
                .unwrap();
            std::fs::remove_file(path).unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}

#[test]
fn indexed_fixed_load_accepts_copy_phi_and_helper_offsets() {
    let mut copied = fetch(LDC);
    copied.insert(3, 0x5c9807800067000a);
    copied[6] = (FETCH & !(255 << 20)) | (10 << 20);
    let phi = [
        LANE,
        mov(2, 1),
        0x5b62038000270e07,
        branch(3, 6, 0),
        mov(16, 8),
        branch(5, 7, 7),
        mov(16, 16),
        LDC,
        0x5c98078000e70001,
        mov(2, 1),
        FETCH,
        OBSERVE,
        EXIT,
    ];
    let helper = [
        LANE,
        call(1, 8),
        LDC,
        0x5c98078000e70001,
        mov(2, 1),
        FETCH,
        OBSERVE,
        EXIT,
        ADDRESS,
        0xe320_0000_0007_000f,
    ];
    for instructions in [&copied[..], &phi, &helper] {
        let artifact = compile_compute(&compute(instructions, 3, &[])).unwrap();
        assert_eq!(artifact.metadata().textures.len(), 1);
        assert_eq!(artifact.metadata().textures[0].array_length, 3);
        assert!(artifact.metadata().support_buffer.is_none());
    }
}

/// Predicated instructions become a chain of branches on one predicate. The
/// fetch's handle phi has an undefined input on the skipped path, so the handle
/// search finds the LDC on an earlier guarded branch, which does not dominate
/// the fetch. Thousands of guarded instructions between them make a chain far
/// deeper than a recursive walk could take on a worker stack.
#[test]
fn guarded_indexed_fetch_carries_its_offset_to_the_fetch() {
    let guarded = |instruction: u64| instruction & !(0xf << 16);
    for padding in [0, 3000] {
        let mut instructions = vec![LANE, mov(2, 1), 0x5b62038000270e07, ADDRESS, guarded(LDC)];
        instructions.extend((0..padding).map(|value| guarded(mov(20, value))));
        instructions.extend([
            guarded(0x5c98078000e70001),
            guarded(mov(2, 1)),
            guarded(FETCH),
            OBSERVE,
            EXIT,
        ]);
        let artifact = compile_compute(&compute(&instructions, 3, &[])).unwrap();
        assert_eq!(artifact.metadata().textures.len(), 1);
        assert_eq!(artifact.metadata().textures[0].array_length, 3);
    }
}

/// Handle words that a fetch's own predicate loads name its texture and sampler, whatever the
/// register held before, and the element it reads of a texture pool. A write under another
/// predicate in between leaves the handle computed.
#[test]
fn predicated_handle_words_resolve_under_their_own_predicate() {
    const PAIR: TextureKey = TextureKey {
        constant_buffer_slot: 2 << 16,
        handle: 4 | (12 << 14) | (1 << 28),
    };
    const COMPARE: u64 = 0x5b62_0380_0027_0e07;
    const COMPARE_IMMEDIATE_INTO_P1: u64 = 0x3662_0380_0037_0e0f;
    let guarded = |instruction: u64, predicate: u64| instruction & !(0xf << 16) | (predicate << 16);
    let fetched = |between: &[u64], pool_handles: Option<u8>| {
        let mut instructions = vec![
            LANE,
            mov(1, 0),
            mov(2, 1),
            mov(6, 42),
            COMPARE,
            COMPARE_IMMEDIATE_INTO_P1,
            guarded(TEXTURE_WORD, 0),
            SAMPLER_WORD,
            guarded(COMBINE_WORDS, 0),
        ];
        instructions.extend(between);
        instructions.extend([guarded(FETCH, 0), OBSERVE, EXIT]);
        let textures = [(PAIR, PLANE)];
        let input = compute_with_handles(&instructions, 3, &textures, pool_handles);
        compile_compute(&input).unwrap()
    };
    let other_write = [guarded(mov(6, 42), 1)];
    let named = |between: &[u64]| {
        let artifact = fetched(between, None);
        let mut textures = artifact.metadata().textures.iter();
        textures.any(|descriptor| descriptor.key == PAIR)
    };
    assert!(named(&[]));
    assert!(!named(&other_write));
    let pool_handles = |between: &[u64]| {
        let artifact = fetched(between, Some(2));
        let [reads] = &artifact.metadata().pool_texture_reads[..] else {
            panic!("one pool the program reads");
        };
        reads.handles.clone()
    };
    let words = [(0, 4), (1, 12)].map(|(slot, word)| HandleWord { slot, word });
    assert_eq!(
        pool_handles(&[]),
        Some(vec![PoolTextureHandle::Combined(words)])
    );
    assert_eq!(pool_handles(&other_write), None);
}

/// A handle word a loop carries around keeps the word the iteration before loaded: the outcome
/// that loaded this iteration's word does not name it, for a texture or for a pool element.
#[test]
fn handle_words_of_the_previous_iteration_stay_computed() {
    /// MOV R6, c[0][5 * 4].
    const OTHER_TEXTURE_WORD: u64 = TEXTURE_WORD + (1 << 20);
    /// ISETP.LT.U32 P0, R14, R2.
    const LANE_BEFORE_COUNT: u64 = 0x5b62_0380_0027_0e07;
    /// IADD32I R2, R2, 1.
    const COUNT_UP: u64 = (0x1c0 << 52) | (1 << 20) | (7 << 16) | (2 << 8) | 2;
    let guarded = |instruction: u64| instruction & !(0xf << 16);
    let instructions = [
        LANE,
        mov(1, 0),
        mov(2, 0),
        LANE_BEFORE_COUNT,
        guarded(FETCH),
        OBSERVE,
        TEXTURE_WORD,
        guarded(OTHER_TEXTURE_WORD),
        COUNT_UP,
        branch(9, 3, 0),
        EXIT,
    ];
    let textures = [4, 5].map(|handle| {
        let key = TextureKey {
            constant_buffer_slot: 0,
            handle,
        };
        (key, PLANE)
    });
    let compiled = |pool_handles| {
        let input = compute_with_handles(&instructions, 3, &textures, pool_handles);
        compile_compute(&input).unwrap()
    };
    let bound = compiled(None);
    let names_a_word = |key| textures.iter().any(|&(named, _)| named == key);
    let mut bound = bound.metadata().textures.iter();
    assert!(!bound.any(|descriptor| names_a_word(descriptor.key)));
    let indexed = compiled(Some(2));
    assert_eq!(indexed.metadata().pool_texture_reads[0].handles, None);
}

#[test]
fn indexed_b64_second_word_keeps_eight_byte_descriptor_entry() {
    let mut instructions = fetch((LDC & !(7 << 48)) | (5 << 48));
    instructions[5] = (FETCH & !(255 << 20)) | (7 << 20);
    let artifact = compile_compute(&compute(&instructions, 3, &[])).unwrap();
    let descriptor = &artifact.metadata().textures[0];
    assert_eq!(descriptor.array_length, 3);
    assert_eq!(
        descriptor.key,
        TextureKey {
            constant_buffer_slot: 2,
            handle: 0
        }
    );
    assert!(artifact.metadata().support_buffer.is_none());
}

/// A handle that is neither a constant-buffer word nor an element of a
/// constant-buffer handle array selects its texture and sampler from the pools.
#[test]
fn unresolved_handles_index_the_pools() {
    let pooled = |instructions: &[u64]| {
        let shader = compile_compute(&compute(instructions, 3, &[])).unwrap();
        assert_eq!(shader.metadata().textures.len(), 2);
        assert_eq!(shader.metadata().sampled_image_samplers.len(), 1);
        assert!(
            shader
                .metadata()
                .textures
                .iter()
                .all(|d| d.array_length == 2 && d.key.handle == 0x4000_0000)
        );
    };
    for ldc in [(LDC & !(7 << 48)) | (2 << 48), LDC | (2 << 44)] {
        pooled(&fetch(ldc));
    }
    for producer in [mov(6, 42), 0x5c40000000770606, 0x5c98078000e70006] {
        let mut instructions = fetch(LDC);
        instructions.insert(3, producer);
        pooled(&instructions);
    }
}

#[test]
fn constant_offset_handle_is_a_scalar_descriptor() {
    let mut constant = fetch(LDC);
    constant[1] = mov(16, 8);
    let key = TextureKey {
        constant_buffer_slot: 2,
        handle: 2,
    };
    assert_eq!(
        compile_compute(&compute(&constant, 3, &[])).unwrap_err(),
        ShaderError::Capture(CaptureError::MissingTexture(key))
    );
    let state = TextureState {
        dimension: spv::Dim::Dim2D,
        array: false,
        multisample: false,
        shadow: false,
        format: spv::ImageFormat::Rgba8,
        normalized_coordinates: true,
    };
    let artifact = compile_compute(&compute(&constant, 3, &[(key, state)])).unwrap();
    assert_eq!(artifact.metadata().textures.len(), 1);
    assert_eq!(artifact.metadata().textures[0].key, key);
    assert_eq!(artifact.metadata().textures[0].array_length, 1);
}

#[test]
fn direct_constant_buffer_handle_remains_a_single_descriptor() {
    let key = TextureKey {
        constant_buffer_slot: 2,
        handle: 0,
    };
    let state = TextureState {
        dimension: spv::Dim::Dim2D,
        array: false,
        multisample: false,
        shadow: false,
        format: spv::ImageFormat::Rgba8,
        normalized_coordinates: true,
    };
    let instructions = [
        0x4c98000000070006 | (2 << 34),
        mov(1, 1),
        mov(2, 1),
        FETCH,
        OBSERVE,
        EXIT,
    ];
    let artifact = compile_compute(&compute(&instructions, 3, &[(key, state)])).unwrap();
    assert_eq!(artifact.metadata().textures[0].key, key);
    assert_eq!(artifact.metadata().textures[0].array_length, 1);
    assert!(artifact.metadata().support_buffer.is_some());
}

#[test]
fn finite_indexed_arrays_keep_minimum_length_and_texel_fetches() {
    for length in [0, 1, 2, 3, 8192] {
        let artifact = compile_compute(&compute(&fetch(LDC), length, &[])).unwrap();
        assert_eq!(artifact.metadata().textures[0].array_length, length.max(2));
    }
    let mut buffer = fetch(LDC);
    buffer[5] = FETCH & !(7 << 28);
    let artifact = compile_compute(&compute(&buffer, 3, &[])).unwrap();
    let descriptor = &artifact.metadata().textures[0];
    assert_eq!(descriptor.shape.unwrap().dimension, spv::Dim::DimBuffer);
    assert_eq!(descriptor.array_length, 3);
    let module = load_words(artifact.words()).unwrap();
    assert!(module.capabilities.iter().any(|instruction| {
        instruction.operands == [Operand::Capability(spv::Capability::SampledBuffer)]
    }));
    assert!(module.functions.iter().flat_map(|f| &f.blocks).any(|block| {
        block.instructions.iter().any(|instruction| {
            instruction.class.opcode == spv::Op::ImageFetch
                && !instruction.operands.iter().any(|operand| {
                    matches!(operand, Operand::ImageOperands(mask) if mask.contains(spv::ImageOperands::LOD))
                })
        })
    }));
    let mut atomic = fetch(LDC);
    atomic[5] = (0x3a9cu64 << 50) | (3 << 33) | (6 << 39) | (3 << 20) | (1 << 8) | (7 << 16) | 4;
    assert_eq!(
        compile_compute(&compute(&atomic, 3, &[])).unwrap_err(),
        ShaderError::UnsupportedState("indexed image atomic source pointer")
    );
}

#[test]
fn mixed_single_and_indexed_fetches_keep_single_scale_order() {
    let state = TextureState {
        dimension: spv::Dim::Dim2D,
        array: false,
        multisample: false,
        shadow: false,
        format: spv::ImageFormat::Rgba8,
        normalized_coordinates: true,
    };
    let textures = [0, 1].map(|handle| {
        (
            TextureKey {
                constant_buffer_slot: -1,
                handle,
            },
            state,
        )
    });
    let single = |handle: u64| {
        (0x3700u64 << 50)
            | (handle << 36)
            | (2 << 28)
            | (1 << 31)
            | (1 << 8)
            | (255 << 20)
            | (7 << 16)
            | 4
    };
    let mut instructions = fetch(LDC);
    instructions.pop();
    instructions.extend([single(1), OBSERVE, single(0), OBSERVE, EXIT]);
    let artifact = compile_compute(&compute(&instructions, 3, &textures)).unwrap();
    let descriptors = &artifact.metadata().textures;
    assert_eq!(
        descriptors
            .iter()
            .map(|d| (d.key.handle, d.array_length))
            .collect::<Vec<_>>(),
        [(1, 1), (0, 1), (0, 3)]
    );
    assert!(artifact.metadata().support_buffer.is_some());
    assert!(!descriptors[0].usage.resolution_scale_unsupported);
    assert!(!descriptors[1].usage.resolution_scale_unsupported);
    assert!(descriptors[2].usage.resolution_scale_unsupported);
}

#[test]
fn runtime_arrays_reject_zero_length_and_keep_unused_bindings() {
    use crate::{
        cfg::{Block, ControlFlowGraph, Terminator},
        context::FunctionRegisters,
        ssa::SsaGraph,
    };

    let input = compute(&[EXIT], 3, &[]);
    for (array_length, separate) in [(0, false), (3, true)] {
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        registry
            .texture(
                input.stages()[0].resources(),
                &mut BindingAllocator::new(input.bindings()),
                TextureRequest {
                    key: TextureKey {
                        constant_buffer_slot: 2,
                        handle: 0,
                    },
                    operation: TextureOperation::Sample,
                    shape: Some(TextureShape {
                        dimension: spv::Dim::Dim2D,
                        array: false,
                        multisample: false,
                        shadow: false,
                    }),
                    format: spv::ImageFormat::Unknown,
                    array_length,
                    separate,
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
                    operations: vec![],
                    terminator: Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        let result = emission::compute(
            &[graph],
            &[FunctionRegisters {
                inputs: vec![],
                outputs: vec![],
            }],
            registry,
            &input,
        );
        if array_length == 0 {
            assert_eq!(
                result.unwrap_err(),
                ShaderError::UnsupportedState("texture descriptor dimensions or indexing")
            );
        } else {
            let shader = result.unwrap();
            assert_eq!(shader.metadata().textures.len(), 1);
            assert!(shader.metadata().textures[0].separate);
            assert_eq!(shader.metadata().textures[0].array_length, 3);
            assert!(shader.metadata().sampled_image_samplers.is_empty());
        }
    }
}

#[test]
fn indexed_captures_match_descriptors_and_reject_invalid_forms() {
    use rspirv::dr::Operand;

    for line in include_str!("../../../tests/fixtures/shader-texture-indexed-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = record["input"]["id"].as_str().unwrap();
        let instructions: Vec<_> = record["input"]["words"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .filter(|(index, _)| index % 4 != 0)
            .map(|(_, word)| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect();
        let result = compile_compute(&compute(&instructions, 3, &[]));
        if id == "indexed-cb-atomic" {
            assert_eq!(
                result.unwrap_err(),
                ShaderError::UnsupportedState("indexed image atomic source pointer")
            );
            assert_eq!(record["source_validation"]["valid"], false);
            continue;
        }
        let artifact = result.unwrap();
        let recorded = record["textures"]
            .as_array()
            .unwrap()
            .iter()
            .chain(record["images"].as_array().unwrap())
            .collect::<Vec<_>>();
        let descriptors = artifact
            .metadata()
            .textures
            .iter()
            .chain(&artifact.metadata().images)
            .collect::<Vec<_>>();
        assert_eq!(descriptors.len(), recorded.len(), "{id}");
        for (actual, recorded) in descriptors.iter().zip(recorded) {
            assert_eq!(
                actual.array_length,
                recorded["count"].as_u64().unwrap() as u32,
                "{id}"
            );
            assert_eq!(
                actual.key.constant_buffer_slot,
                recorded["slot"].as_i64().unwrap() as i32,
                "{id}"
            );
            assert_eq!(
                actual.key.handle,
                recorded["handle"].as_i64().unwrap() as i32,
                "{id}"
            );
            assert_eq!(
                actual.binding.set,
                recorded["set"].as_u64().unwrap() as u32,
                "{id}"
            );
            assert_eq!(
                actual.binding.binding,
                recorded["binding"].as_u64().unwrap() as u32,
                "{id}"
            );
            assert_eq!(
                format!("{:?}", actual.format),
                recorded["format"].as_str().unwrap(),
                "{id}"
            );
            let flags = recorded["flags"].as_u64().unwrap();
            assert_eq!(
                actual.usage.resolution_scale_unsupported,
                flags & 1 != 0,
                "{id}"
            );
            assert_eq!(actual.usage.needs_scale_value, flags & 2 != 0, "{id}");
            assert_eq!(actual.usage.image_store, flags & 4 != 0, "{id}");
        }
        assert!(artifact.metadata().support_buffer.is_none(), "{id}");
        if id == "indexed-cb-store-load" {
            // The emitted module keeps the static-image capability policy. The
            // recorded module is invalid and is never an execution input.
            assert_eq!(record["source_validation"]["valid"], false);
            let words: Vec<_> = record["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as u32)
                .collect();
            let recorded = load_words(&words).unwrap();
            let rust = load_words(artifact.words()).unwrap();
            let required = Operand::Capability(spv::Capability::StorageImageWriteWithoutFormat);
            assert!(
                !recorded
                    .capabilities
                    .iter()
                    .any(|i| i.operands == [required.clone()])
            );
            assert!(
                rust.capabilities
                    .iter()
                    .any(|i| i.operands == [required.clone()])
            );
            assert!(artifact.metadata().images[0].usage.image_load);
        } else {
            assert_eq!(record["source_validation"]["valid"], true, "{id}");
        }
    }
}

fn fragment(mode: u8, quad_divergent: bool) -> GraphicsProgram {
    let sample = (0x37a0u64 << 50)
        | (u64::from(mode) << 37)
        | (2 << 28)
        | (1 << 31)
        | (1 << 8)
        | (6 << 20)
        | (7 << 16)
        | 4;
    let operation = match mode {
        8 => (0x3790u64 << 50) | (2 << 28) | (1 << 31) | (6 << 8) | (10 << 20) | (7 << 16) | 4,
        9 => (0x37b0u64 << 50) | (2 << 28) | (1 << 31) | (1 << 8) | (6 << 20) | (7 << 16) | 4,
        _ => sample,
    };
    let instructions = [
        (LANE & !(255 << 20)) | (19 << 20),
        ADDRESS,
        LDC,
        // ALD FragCoord.xy in the sample's block keeps varying coordinates
        // out of cross-block derivative hoisting.
        0xefd8_0000_0707_ff01,
        0xefd8_0000_0747_ff02,
        mov(7, 0.5f32.to_bits()),
        mov(8, 0.375f32.to_bits()),
        mov(9, 0),
        mov(10, 0.125f32.to_bits()),
        mov(11, 0),
        mov(12, 0),
        mov(13, 0.125f32.to_bits()),
        operation,
        0x5c98078000470000,
        EXIT,
    ];
    let mut words = vec![0; 10];
    words[0] = 5 << 10;
    words[9] = 1;
    words.extend(code(&instructions));
    let fragment = StageCapture::graphics(
        crate::ShaderIsa::Maxwell,
        &words,
        &[],
        graphics_capture::state(),
        resources(3, &[]),
    )
    .unwrap();
    let vertex = graphics_capture::stage(Stage::Vertex, &[EXIT], graphics_capture::state(), 0, 0);
    let mut host = capture::host(32);
    host.quad_divergent_implicit_lod = quad_divergent;
    host.gather_bias_precision = 2;
    compile_graphics(
        &CompilationInput::graphics(
            vec![vertex, fragment],
            None,
            host,
            texture_capture::policy(),
            CompileOptions {
                analyze_vertex_inputs: false,
                pool_handles: None,
                buffers: crate::blocks::BufferForm::Descriptors,
                address_translation: crate::AddressTranslation::Tables,
                task_stage: crate::TaskStage::Native,
            },
        )
        .unwrap(),
    )
    .unwrap()
}

#[test]
fn indexed_fragment_coordinates_use_only_required_gradients() {
    for mode in [0, 2] {
        for quad_divergent in [false, true] {
            let artifact = fragment(mode, quad_divergent);
            let module = load_words(artifact.stages()[1].words()).unwrap();
            let ops: Vec<_> = module
                .functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.instructions)
                .collect();
            let count = |opcode| ops.iter().filter(|i| i.class.opcode == opcode).count();
            assert_eq!(count(spv::Op::DPdxCoarse), usize::from(!quad_divergent));
            assert_eq!(count(spv::Op::DPdyCoarse), usize::from(!quad_divergent));
            assert_eq!(
                count(spv::Op::ImageSampleImplicitLod),
                usize::from(quad_divergent)
            );
            assert_eq!(
                count(spv::Op::ImageSampleExplicitLod),
                usize::from(!quad_divergent)
            );
            assert_eq!(
                count(spv::Op::VectorTimesScalar),
                if mode == 2 && !quad_divergent { 2 } else { 0 }
            );
            if !quad_divergent {
                let sample = ops
                    .iter()
                    .find(|instruction| instruction.class.opcode == spv::Op::ImageSampleExplicitLod)
                    .unwrap();
                assert_eq!(
                    sample.operands[2],
                    Operand::ImageOperands(spv::ImageOperands::GRAD)
                );
            }
            // Fragment output conversion reads the per-target UNORM bits.
            assert_eq!(
                artifact.stages()[1].metadata().support_buffer,
                Some(Binding { set: 0, binding: 0 })
            );
        }
    }
    for mode in [8, 9] {
        let artifact = fragment(mode, false);
        let module = load_words(artifact.stages()[1].words()).unwrap();
        let ops: Vec<_> = module
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions)
            .map(|i| i.class.opcode)
            .collect();
        assert!(!ops.contains(&spv::Op::DPdxCoarse));
        assert!(!ops.contains(&spv::Op::DPdyCoarse));
        assert!(ops.contains(&if mode == 8 {
            spv::Op::ImageSampleExplicitLod
        } else {
            spv::Op::ImageGather
        }));
        if mode == 9 {
            assert!(ops.contains(&spv::Op::ImageQuerySizeLod));
        }
    }
}

#[test]
#[ignore = "requires SPIRV_VAL"]
fn indexed_fragment_and_offset_modules_validate_for_vulkan() {
    let validator = std::env::var_os("SPIRV_VAL").expect("SPIRV_VAL is required");
    let validate = |words: &[u32]| {
        let path = std::env::temp_dir().join(format!("indexed-witness-{}.spv", std::process::id()));
        std::fs::write(
            &path,
            words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let output = std::process::Command::new(&validator)
            .args(["--target-env", "vulkan1.1"])
            .arg(&path)
            .output()
            .unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    for mode in [0, 2, 8, 9] {
        for quad_divergent in [false, true] {
            let artifact = fragment(mode, quad_divergent);
            validate(artifact.stages()[1].words());
        }
    }
    for offset in [0, 4, 24] {
        let artifact = compile_compute(&compute(&fetch(LDC | (offset << 20)), 3, &[])).unwrap();
        validate(artifact.words());
    }
}

#[test]
fn split_texture_and_sampler_handles_preserve_packed_keys() {
    use rspirv::spirv::{Dim, ImageFormat};
    let state = TextureState {
        dimension: Dim::Dim2D,
        array: false,
        multisample: false,
        shadow: false,
        format: ImageFormat::Unknown,
        normalized_coordinates: true,
    };
    let (texture, sampler, or) = (TEXTURE_WORD, SAMPLER_WORD, COMBINE_WORDS);
    let shift = (0x0e12u64 << 50) | (1 << 39) | (20 << 20) | (7 << 8) | (7 << 16) | 7;
    let sample = FETCH;
    let swapped_or = (or & !((255 << 20) | (255 << 8))) | (6 << 20) | (7 << 8);
    let mask = |register: u64, constant: u64| {
        (0x1710u64 << 50) | (7 << 48) | (constant << 20) | (register << 8) | (7 << 16) | register
    };
    for (kind, sampler_word, instructions) in [
        (1, 12, vec![texture, sampler, or]),
        (2, 12, vec![texture, sampler, shift, or]),
        (2, 12, vec![texture, sampler, shift, swapped_or]),
        (
            1,
            12,
            vec![
                texture,
                sampler,
                mov(10, 0xfffff),
                mov(11, 0xfff00000),
                mask(6, 10),
                mask(7, 11),
                or,
            ],
        ),
        (
            1,
            12,
            vec![
                texture,
                sampler,
                mov(10, 0xfffff),
                mov(11, 0xfff00000),
                mask(6, 10),
                mask(7, 11),
                swapped_or,
            ],
        ),
        (3, 5, vec![texture, mov(7, 5 << 20), or]),
    ] {
        let key = TextureKey {
            constant_buffer_slot: if kind == 3 { 1 << 16 } else { 2 << 16 },
            handle: 4 | (sampler_word << 14) | (kind << 28),
        };
        let mut instructions = instructions;
        instructions.extend([mov(1, 0), mov(2, 0), sample, OBSERVE, EXIT]);
        let input =
            texture_capture::captured(capture::host(32), &code(&instructions), &[(key, state)], 16);
        let artifact = compile_compute(&input).unwrap_or_else(|error| panic!("{key:?}: {error}"));
        assert_eq!(artifact.metadata().textures.len(), 1);
        assert_eq!(artifact.metadata().textures[0].key, key);
        assert_eq!(artifact.metadata().textures[0].array_length, 1);
    }
}

#[test]
fn storage_handles_use_separate_texture_and_sampler_arrays() {
    let instructions = code(&[
        (0x1326u64 << 50) | (7 << 16) | 8,
        (0x3bb4u64 << 50) | (4 << 48) | (8 << 8) | (7 << 16) | 6,
        mov(1, 0),
        mov(2, 0),
        FETCH,
        OBSERVE,
        EXIT,
    ]);
    let input = CompilationInput::compute(
        StageCapture::compute(
            crate::ShaderIsa::Maxwell,
            &instructions,
            &[],
            ComputeState {
                local_size: [1; 3],
                local_memory_bytes: 0,
                shared_memory_bytes: 16,
            },
            ResourceCapture::capture(
                1,
                false,
                &[Some(65_536); 18],
                3,
                4,
                &[],
                TransformFeedback::Disabled,
            )
            .unwrap(),
        )
        .unwrap(),
        capture::host(32),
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
    let shader = compile_compute(&input).unwrap();
    let descriptors = &shader.metadata().textures;
    assert_eq!(descriptors.len(), 2);
    let image = descriptors
        .iter()
        .find(|descriptor| descriptor.shape.is_some())
        .unwrap();
    let sampler = descriptors
        .iter()
        .find(|descriptor| descriptor.shape.is_none())
        .unwrap();
    assert!(image.separate);
    assert!(!sampler.separate);
    assert_eq!((image.array_length, sampler.array_length), (3, 4));
    for descriptor in descriptors {
        assert_eq!(
            descriptor.key,
            TextureKey {
                constant_buffer_slot: 0,
                handle: 0x4000_0000
            }
        );
    }
    assert_eq!(
        shader.metadata().sampled_image_samplers,
        [SampledImageSampler {
            texture: image.binding,
            sampler: sampler.binding
        }]
    );
}

#[test]
#[ignore = "requires SPIRV_VAL"]
fn separate_pools_match_descriptors_and_validate() {
    for line in include_str!("../../../tests/fixtures/shader-pool-handle-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = texture_capture::recorded(&record["input"], capture::host(32));
        if record["input"]["id"] == "pool-handle-image-load-debug" {
            assert_eq!(
                compile_compute(&input).unwrap_err(),
                ShaderError::UnsupportedState("indexed unformatted image load source capability")
            );
            assert_eq!(
                record["validation_gap"],
                "Capability StorageImageReadWithoutFormat is required"
            );
            continue;
        }
        let shader = compile_compute(&input).unwrap();
        let descriptors = shader
            .metadata()
            .textures
            .iter()
            .chain(&shader.metadata().images)
            .collect::<Vec<_>>();
        let recorded = record["textures"]
            .as_array()
            .unwrap()
            .iter()
            .chain(record["images"].as_array().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(descriptors.len(), recorded.len());
        for (descriptor, recorded) in descriptors.iter().zip(recorded) {
            assert_eq!(
                (
                    descriptor.binding.set,
                    descriptor.binding.binding,
                    descriptor.array_length,
                    descriptor.separate,
                    descriptor.key.constant_buffer_slot,
                    descriptor.key.handle
                ),
                (
                    recorded["set"].as_u64().unwrap() as u32,
                    recorded["binding"].as_u64().unwrap() as u32,
                    recorded["count"].as_u64().unwrap() as u32,
                    recorded["separate"].as_bool().unwrap(),
                    recorded["slot"].as_i64().unwrap() as i32,
                    recorded["handle"].as_i64().unwrap() as i32
                )
            );
        }
        for (label, words) in [
            ("rust", shader.words().to_vec()),
            (
                "recorded",
                record["spirv"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect(),
            ),
        ] {
            let path =
                std::env::temp_dir().join(format!("pool-{label}-{}.spv", std::process::id()));
            std::fs::write(
                &path,
                words
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let output = std::process::Command::new(std::env::var_os("SPIRV_VAL").unwrap())
                .args(["--target-env", "vulkan1.1"])
                .arg(&path)
                .output()
                .unwrap();
            std::fs::remove_file(path).unwrap();
            assert!(
                output.status.success(),
                "{} {label}: {}",
                record["input"]["id"],
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}
