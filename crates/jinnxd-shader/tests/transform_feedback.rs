use crate::tests::common::constant_capture as constant;
use crate::tests::common::system_capture as capture;
use crate::{
    CompilationInput, CompileOptions, InputTopology, ResourceCapture, Stage, TransformFeedback,
    TransformFeedbackBuffer, spirv::compile_graphics,
};
use rspirv::{
    dr::{Operand, load_words},
    spirv as spv,
};

const EXIT: u64 = 0xe300_0000_0007_000f;
fn feedback(buffers: &[(&[u8], u32)]) -> TransformFeedback {
    TransformFeedback::Enabled(std::array::from_fn(|index| {
        let (locations, stride) = buffers.get(index).copied().unwrap_or((&[], 0));
        TransformFeedbackBuffer::capture(locations, stride)
    }))
}
fn group(feedback: TransformFeedback, instructions: &[u64], native: bool) -> CompilationInput {
    let resources = ResourceCapture::capture(0, false, &[None; 18], 0, 0, &[], feedback).unwrap();
    let mut host = capture::host(32);
    host.transform_feedback = native;
    CompilationInput::graphics(
        vec![
            capture::stage_with_resources(
                Stage::Vertex,
                InputTopology::Triangles,
                instructions,
                resources.clone(),
            ),
            capture::stage_with_resources(
                Stage::Fragment,
                InputTopology::Triangles,
                &[0, EXIT],
                resources,
            ),
        ],
        None,
        host,
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap()
}
fn decorations(words: &[u32]) -> Vec<(u32, spv::Decoration, u32)> {
    load_words(words)
        .unwrap()
        .annotations
        .into_iter()
        .filter_map(|instruction| match instruction.operands.as_slice() {
            [
                Operand::IdRef(id),
                Operand::Decoration(kind),
                Operand::LiteralBit32(value),
            ] => Some((*id, *kind, *value)),
            _ => None,
        })
        .collect()
}
#[test]
fn native_feedback_decorates_exports_unused_by_fragment() {
    // Store all four words at user location 0 without any fragment input.
    let input = group(
        feedback(&[(&[32, 33, 34, 35, 28, 29, 30, 31, 27], 48)]),
        &[0, 0xeff1_8000_0807_ff00, EXIT],
        true,
    );
    let program = compile_graphics(&input).unwrap();
    let vertex = &program.stages()[0];
    assert_eq!(
        vertex
            .metadata()
            .transform_feedback
            .as_ref()
            .unwrap()
            .iter()
            .map(|d| (d.buffer, d.stride, d.data_size))
            .collect::<Vec<_>>(),
        [(0, 48, 36)]
    );
    assert!(program.stages()[1].metadata().transform_feedback.is_none());
    let module = load_words(vertex.words()).unwrap();
    assert!(
        module
            .capabilities
            .iter()
            .any(|i| i.operands == [Operand::Capability(spv::Capability::TransformFeedback)])
    );
    assert!(
        module
            .execution_modes
            .iter()
            .any(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(spv::ExecutionMode::Xfb)))
    );
    let offsets: Vec<_> = decorations(vertex.words())
        .into_iter()
        .filter(|(_, kind, _)| *kind == spv::Decoration::Offset)
        .map(|(_, _, value)| value)
        .collect();
    assert_eq!(offsets.len(), 3);
    assert!(offsets.contains(&0) && offsets.contains(&16) && offsets.contains(&32));
    assert!(
        decorations(program.stages()[1].words())
            .iter()
            .all(|(_, kind, _)| !matches!(
                kind,
                spv::Decoration::XfbBuffer | spv::Decoration::XfbStride | spv::Decoration::Offset
            ))
    );
}
#[test]
fn invalid_native_feedback_layouts_are_explicit_errors() {
    for layout in [
        feedback(&[(&[32, 33, 34, 35], 12)]),
        feedback(&[(&[28, 29, 30, 31], 17)]),
        feedback(&[(&[24], 4)]),
    ] {
        assert!(compile_graphics(&group(layout, &[0, EXIT], true)).is_err());
    }
}

#[test]
fn component_feedback_keeps_group_extent_and_uncaptured_outputs() {
    let input = group(
        feedback(&[(&[32, 33, 35], 24)]),
        &[0, 0xeff1_8000_0807_ff00, EXIT],
        true,
    );
    let program = compile_graphics(&input).unwrap();
    let vertex = &program.stages()[0];
    let declarations = vertex.metadata().transform_feedback.as_ref().unwrap();
    assert_eq!(declarations.len(), 1);
    assert_eq!(
        (declarations[0].stride, declarations[0].data_size),
        (24, 12)
    );
    let components: Vec<_> = decorations(vertex.words())
        .into_iter()
        .filter(|(_, kind, _)| *kind == spv::Decoration::Component)
        .map(|(_, _, component)| component)
        .collect();
    assert_eq!(components, [2, 3]);
    let offsets: Vec<_> = decorations(vertex.words())
        .into_iter()
        .filter(|(_, kind, _)| *kind == spv::Decoration::Offset)
        .map(|(_, _, offset)| offset)
        .collect();
    assert_eq!(offsets, [0, 8]);
}

#[test]
fn unwritten_feedback_requests_do_not_create_exports() {
    let input = group(feedback(&[(&[32, 33, 34, 35], 24)]), &[0, EXIT], true);
    let program = compile_graphics(&input).unwrap();
    assert!(
        program.stages()[0]
            .metadata()
            .transform_feedback
            .as_ref()
            .unwrap()
            .is_empty()
    );
    assert!(
        decorations(program.stages()[0].words())
            .iter()
            .all(|(_, kind, _)| *kind != spv::Decoration::XfbBuffer)
    );
}
#[test]
fn reordered_vectors_and_multiple_buffers_report_extents() {
    let input = group(
        feedback(&[
            (&[36, 37, 38, 39, 32, 33, 34, 35], 40),
            (&[28, 29, 30, 31, 27], 32),
        ]),
        &[0, 0xeff1_8000_0807_ff00, 0xeff1_8000_0907_ff00, EXIT],
        true,
    );
    let program = compile_graphics(&input).unwrap();
    assert_eq!(
        program.stages()[0]
            .metadata()
            .transform_feedback
            .as_ref()
            .unwrap()
            .iter()
            .map(|d| (d.buffer, d.stride, d.data_size))
            .collect::<Vec<_>>(),
        [(0, 40, 32), (1, 32, 20)]
    );
}

use crate::tests::common::graphics_capture;
#[test]
fn recorded_feedback_declarations_match_emitted_metadata() {
    for line in include_str!("../../../tests/fixtures/shader-graphics-feedback-spirv.jsonl").lines()
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = &record["input"];
        let id = input["id"].as_str().unwrap();
        let program =
            compile_graphics(&graphics_capture::recorded(input, capture::host(32))).unwrap();
        for (rust, recorded) in program
            .stages()
            .iter()
            .zip(record["stages"].as_array().unwrap())
        {
            let words: Vec<_> = recorded["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| word.as_u64().unwrap() as u32)
                .collect();
            let recorded_declarations = graphics_capture::feedback_declarations(&words);
            for words in [&words[..], rust.words()] {
                let module = load_words(words).unwrap();
                let mode = module.execution_modes.iter().any(|instruction| {
                    instruction.operands.get(1)
                        == Some(&Operand::ExecutionMode(spv::ExecutionMode::Xfb))
                });
                assert_eq!(mode, rust.metadata().transform_feedback.is_some(), "{id}");
            }
            assert_eq!(
                rust.metadata().transform_feedback.as_ref(),
                (rust.stage() == Stage::Vertex).then_some(&recorded_declarations),
                "{id}"
            );
            assert_eq!(
                graphics_capture::feedback_declarations(rust.words()),
                recorded_declarations,
                "{id}"
            );
        }
    }
}

/// `AST.128` of R0 to R3 into user location `location`.
fn store_location(location: u64) -> u64 {
    0xeff1_8000_0007_ff00 | (0x80 + 16 * location) << 20
}
/// Maxwell code running `instructions`, each three after a scheduling word.
fn scheduled(instructions: &[u64]) -> Vec<u64> {
    instructions
        .chunks(3)
        .flat_map(|chunk| std::iter::once(0).chain(chunk.iter().copied()))
        .collect()
}
/// The location and component of each stream output copy in `words`: an
/// output that has both a `Location` and an `XfbBuffer`, and is not one of
/// the program's attribute outputs, which are floats.
fn copies(words: &[u32]) -> Vec<(u32, u32)> {
    let module = load_words(words).unwrap();
    let unsigned: Vec<_> = module
        .types_global_values
        .iter()
        .filter(|instruction| match instruction.class.opcode {
            spv::Op::TypeInt => true,
            spv::Op::TypeVector => module.types_global_values.iter().any(|int| {
                int.class.opcode == spv::Op::TypeInt
                    && Some(&Operand::IdRef(int.result_id.unwrap())) == instruction.operands.first()
            }),
            _ => false,
        })
        .filter_map(|instruction| instruction.result_id)
        .collect();
    let pointers: Vec<_> = module
        .types_global_values
        .iter()
        .filter(|instruction| {
            instruction.class.opcode == spv::Op::TypePointer
                && instruction.operands.first()
                    == Some(&Operand::StorageClass(spv::StorageClass::Output))
                && matches!(instruction.operands.get(1), Some(Operand::IdRef(ty)) if unsigned.contains(ty))
        })
        .filter_map(|instruction| instruction.result_id)
        .collect();
    let decorations = decorations(words);
    let decoration = |id, kind| {
        decorations
            .iter()
            .find(|&&(target, found, _)| target == id && found == kind)
            .map(|&(_, _, value)| value)
    };
    module
        .types_global_values
        .iter()
        .filter(|instruction| {
            instruction.class.opcode == spv::Op::Variable
                && pointers.contains(&instruction.result_type.unwrap())
        })
        .filter_map(|instruction| {
            let id = instruction.result_id.unwrap();
            decoration(id, spv::Decoration::XfbBuffer)?;
            Some((
                decoration(id, spv::Decoration::Location)?,
                decoration(id, spv::Decoration::Component)?,
            ))
        })
        .collect()
}

#[test]
fn feedback_copies_take_free_locations_or_fail_explicitly() {
    // Part of the position needs a three-component copy at an attribute
    // location the program leaves free.
    let partial_position = || feedback(&[(&[28, 29, 30], 12)]);
    let mut stores: Vec<_> = (0..31).map(store_location).collect();
    stores.push(EXIT);
    let program = compile_graphics(&group(partial_position(), &scheduled(&stores), true)).unwrap();
    let vertex = &program.stages()[0];
    assert_eq!(copies(vertex.words()), [(31, 0)]);
    assert_eq!(
        vertex
            .metadata()
            .transform_feedback
            .as_ref()
            .unwrap()
            .iter()
            .map(|d| (d.buffer, d.stride, d.data_size))
            .collect::<Vec<_>>(),
        [(0, 12, 12)]
    );
    let mut stores: Vec<_> = (0..32).map(store_location).collect();
    stores.push(EXIT);
    assert_eq!(
        compile_graphics(&group(partial_position(), &scheduled(&stores), true))
            .err()
            .map(|error| error.to_string()),
        Some(
            crate::spirv::ShaderError::UnsupportedState("transform feedback copy location")
                .to_string()
        )
    );
}

/// The stream output copies of a vertex A and B pair whose B stores the
/// position with `AST.128 a[0x70], R0` and whose position x, y and z are
/// captured, when the fragment stage runs `fragment`. A vertex A program
/// leaves the outputs the fragment stage reads uninitialized, so they are
/// not declared.
fn paired_copies(fragment: &[u64]) -> Vec<(u32, u32)> {
    let resources = ResourceCapture::capture(
        0,
        false,
        &[None; 18],
        0,
        0,
        &[],
        feedback(&[(&[28, 29, 30], 12)]),
    )
    .unwrap();
    let stage = |stage, code: &[u64]| {
        capture::stage_with_resources(stage, InputTopology::Triangles, code, resources.clone())
    };
    let mut host = capture::host(32);
    host.transform_feedback = true;
    let input = CompilationInput::graphics(
        vec![
            stage(Stage::Vertex, &[0, 0xeff1_8000_0707_ff00, EXIT]),
            stage(Stage::Fragment, fragment),
        ],
        Some(stage(Stage::Vertex, &[0, EXIT])),
        host,
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    copies(compile_graphics(&input).unwrap().stages()[0].words())
}

#[test]
fn feedback_copies_avoid_locations_the_next_stage_reads() {
    // `IPA R0, a[0x80]` reads location 0 component 0; the copy takes none of
    // location 0.
    assert_eq!(paired_copies(&[0, 0xe003_ff88_0ff7_ff00, EXIT]), [(1, 0)]);
}

#[test]
fn feedback_copies_avoid_fixed_function_locations() {
    // `IPA R0, a[0x280]` reads the front color, so the fixed-function
    // attributes take the 16 lowest free locations.
    assert_eq!(paired_copies(&[0, 0xe003_ffa8_0ff7_ff00, EXIT]), [(16, 0)]);
}

#[test]
fn feedback_copies_cover_only_what_declarations_cannot_capture() {
    let position_buffer = |words: &[u32]| {
        let position = load_words(words)
            .unwrap()
            .annotations
            .into_iter()
            .find_map(|instruction| match instruction.operands.as_slice() {
                [
                    Operand::IdRef(id),
                    Operand::Decoration(spv::Decoration::BuiltIn),
                    Operand::BuiltIn(spv::BuiltIn::Position),
                ] => Some(*id),
                _ => None,
            })
            .unwrap();
        decorations(words)
            .into_iter()
            .find(|&(id, kind, _)| id == position && kind == spv::Decoration::XfbBuffer)
            .map(|(_, _, buffer)| buffer)
    };
    for (layout, position, expected) in [
        // w, y and x in that order: one three-component copy.
        (feedback(&[(&[31, 29, 28], 16)]), None, vec![(0, 0)]),
        // The position takes buffer 1, where it is whole; x into buffer 0
        // is a copy.
        (
            feedback(&[(&[28], 4), (&[28, 29, 30, 31], 16)]),
            Some(1),
            vec![(0, 0)],
        ),
        // The position takes buffer 0; y into buffer 1 and the position
        // into buffer 2 are copies.
        (
            feedback(&[(&[28, 29, 30, 31], 16), (&[29], 4), (&[28, 29, 30, 31], 16)]),
            Some(0),
            vec![(0, 0), (1, 0)],
        ),
    ] {
        let program = compile_graphics(&group(layout, &[0, EXIT], true)).unwrap();
        let words = program.stages()[0].words();
        assert_eq!(position_buffer(words), position);
        assert_eq!(copies(words), expected);
    }
}

/// The stages of a program whose vertex stage stores the position with
/// `AST.128 a[0x70], R0` and `extra`, with position x, y and z captured,
/// followed by a passthrough geometry stage when `passthrough` is set and a
/// fragment stage.
fn program_with_geometry(
    extra: &[u64],
    passthrough: bool,
    layer_vertex_tessellation: bool,
) -> crate::spirv::GraphicsProgram {
    let resources = ResourceCapture::capture(
        0,
        false,
        &[None; 18],
        0,
        0,
        &[],
        feedback(&[(&[28, 29, 30], 12)]),
    )
    .unwrap();
    let mut host = capture::host(32);
    host.transform_feedback = true;
    host.layer_vertex_tessellation = layer_vertex_tessellation;
    // jinnxd runs a passthrough geometry stage as an ordinary one.
    host.geometry_shader_passthrough = false;
    let stage = |stage, code: &[u64]| {
        capture::stage_with_resources(stage, InputTopology::Triangles, code, resources.clone())
    };
    let mut vertex = vec![0, 0xeff1_8000_0707_ff00];
    vertex.extend(extra);
    vertex.push(EXIT);
    let mut stages = vec![stage(Stage::Vertex, &vertex)];
    if passthrough {
        stages.push(capture::geometry(&[0, EXIT], resources.clone(), true));
    }
    stages.push(stage(Stage::Fragment, &[0, EXIT]));
    let input = CompilationInput::graphics(
        stages,
        None,
        host,
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    compile_graphics(&input).unwrap()
}

#[test]
fn no_feedback_copies_before_a_layer_geometry() {
    // Without vertex layers, a generated geometry stage writes the layer
    // (`AST a[0x64], R0`). Copies on the vertex stage would go unread:
    // Vulkan captures only from the last stage before rasterization.
    let program = program_with_geometry(&[0xeff0_0000_0647_ff00], false, false);
    assert_eq!(
        program
            .stages()
            .iter()
            .map(|stage| stage.stage())
            .collect::<Vec<_>>(),
        [Stage::Vertex, Stage::Geometry, Stage::Fragment]
    );
    assert_eq!(copies(program.stages()[0].words()), []);
}

#[test]
fn no_feedback_copies_before_a_passthrough_geometry() {
    // The passthrough geometry stage is the last before rasterization, so
    // transform feedback captures from it, through its own copy.
    let program = program_with_geometry(&[], true, true);
    let [vertex, geometry, _] = program.stages() else {
        panic!("{:?}", program.stages().len());
    };
    assert_eq!(geometry.stage(), Stage::Geometry);
    assert_eq!(copies(vertex.words()), []);
    assert_eq!(copies(geometry.words()), [(0, 0)]);
    assert_eq!(
        geometry
            .metadata()
            .transform_feedback
            .as_ref()
            .map(|declarations| declarations
                .iter()
                .map(|d| (d.buffer, d.stride, d.data_size))
                .collect::<Vec<_>>()),
        Some(vec![(0, 12, 12)])
    );
}

#[test]
fn no_feedback_copies_on_a_compute_vertex_before_a_geometry() {
    // A vertex stage that stores to memory (`STG`) runs as compute on a
    // host without vertex stores, and a proxy vertex stage replaces it. The
    // guest geometry stage stays native and is the one transform feedback
    // captures from.
    let resources = ResourceCapture::capture(
        0,
        false,
        &[None; 18],
        0,
        0,
        &[],
        feedback(&[(&[28, 29, 30], 12)]),
    )
    .unwrap();
    let mut host = capture::host(32);
    host.transform_feedback = true;
    host.vertex_store_and_atomics = false;
    let input = CompilationInput::graphics(
        vec![
            capture::stage_with_resources(
                Stage::Vertex,
                InputTopology::Triangles,
                &[0, 0xeff1_8000_0707_ff00, 0xeed8_0000_0007_0000, EXIT],
                resources.clone(),
            ),
            capture::geometry(&[0, EXIT], resources.clone(), false),
            capture::stage_with_resources(
                Stage::Fragment,
                InputTopology::Triangles,
                &[0, EXIT],
                resources,
            ),
        ],
        None,
        host,
        constant::policy(),
        CompileOptions {
            analyze_vertex_inputs: false,
            pool_handles: None,
            buffers: crate::blocks::BufferForm::Descriptors,
            address_translation: crate::AddressTranslation::Tables,
            task_stage: crate::TaskStage::Native,
        },
    )
    .unwrap();
    let program = compile_graphics(&input).unwrap();
    assert!(program.vertex_as_compute().is_some());
    let [vertex, geometry, _] = program.stages() else {
        panic!("{:?}", program.stages().len());
    };
    assert_eq!(
        (vertex.stage(), geometry.stage()),
        (Stage::Vertex, Stage::Geometry)
    );
    assert_eq!(copies(vertex.words()), []);
}
