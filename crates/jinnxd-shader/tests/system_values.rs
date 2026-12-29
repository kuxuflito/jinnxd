use super::lower_instruction;
use crate::Stage;
use crate::tests::common::graphics_capture;
use crate::tests::common::recorded;
use crate::tests::common::scalar;
use crate::tests::common::spirv_val;
use crate::tests::common::system_capture as capture;

use crate::{
    HostCapabilities, InputTopology, ShaderIsa, StageCapture,
    ir::{Guard, InstructionBody, Opcode},
    maxwell::*,
};
use rspirv::spirv::BuiltIn;
use serde_json::Value as Json;
use std::collections::BTreeSet;

#[test]
fn system_values_match_the_recording_with_captured_inputs() {
    let recording = match std::env::var("SHADER_LOWERING_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-lowering.jsonl").to_owned(),
    };
    let mut registers = BTreeSet::new();
    let mut cases = 0;
    for line in recording.lines() {
        let expected: Json = serde_json::from_str(line).unwrap();
        let input = &expected["input"];
        if input["encoding"] != "S2r" {
            continue;
        }
        let id = input["id"].as_str().unwrap();
        let word = u64::from_str_radix(input["word"].as_str().unwrap(), 16).unwrap();
        let stage = capture::recorded_stage(input["stage"].as_str().unwrap());
        let topology = capture::recorded_topology(input["topology"].as_str().unwrap());
        let stage = capture::stage(stage, topology, &[]);
        let host = capture::host(input["subgroup_size"].as_u64().unwrap() as u32);
        let instruction = identify(8, word);
        assert_eq!(instruction.encoding, Encoding::S2r, "{id}");
        assert_eq!(expected["encoding"], "S2r", "{id}");
        let body = lower_instruction_with_context(
            instruction,
            &crate::tests::common::context::instruction_context(&stage, &host),
        )
        .unwrap();
        let raw = expected["operations"].as_array().unwrap();
        let stores: Vec<_> = raw.iter().filter(|op| op["opcode"] == "Store").collect();
        if stage.stage() == Stage::Vertex {
            assert_eq!(stores.len(), 1, "recorded vertex prelude: {id}");
            assert_eq!(stores[0]["storage"], "Output", "{id}");
            assert_eq!(stores[0]["io"], "PointSize", "{id}");
            assert!(stores[0]["destination"].is_null(), "{id}");
            assert_eq!(stores[0]["sources"].as_array().unwrap().len(), 2, "{id}");
            assert_eq!(stores[0]["sources"][1]["kind"], "constant", "{id}");
            assert_eq!(stores[0]["sources"][1]["value"], 1f32.to_bits(), "{id}");
        } else {
            assert!(stores.is_empty(), "{id}");
        }
        let branches: Vec<_> = raw
            .iter()
            .filter(|op| {
                matches!(
                    op["opcode"].as_str().unwrap(),
                    "BranchIfTrue" | "BranchIfFalse"
                )
            })
            .collect();
        if let Guard::Predicate { index, inverted } = body.guard {
            assert_eq!(branches.len(), 1, "{id}");
            assert_eq!(
                branches[0]["opcode"],
                if inverted {
                    "BranchIfTrue"
                } else {
                    "BranchIfFalse"
                },
                "{id}"
            );
            assert_eq!(branches[0]["sources"][0]["kind"], "Predicate", "{id}");
            assert_eq!(branches[0]["sources"][0]["index"], index, "{id}");
        } else {
            assert!(branches.is_empty(), "{id}");
        }
        let original = InstructionBody {
            address: 8,
            guard: body.guard,
            warnings: Vec::new(),
            operations: raw
                .iter()
                .filter(|op| {
                    !matches!(
                        op["opcode"].as_str().unwrap(),
                        "Store" | "MarkLabel" | "Return" | "BranchIfTrue" | "BranchIfFalse"
                    )
                })
                .map(recorded::operation)
                .collect(),
        };
        let inputs = |body: &InstructionBody| {
            body.operations
                .iter()
                .filter_map(|operation| {
                    if let Opcode::LoadInput { builtin, component } = operation.opcode {
                        Some((builtin, component))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(inputs(&body), inputs(&original), "typed inputs: {id}");
        assert!(expected["warnings"].as_array().unwrap().is_empty(), "{id}");
        assert!(body.warnings.is_empty(), "{id}");
        for lane in [0, 31, 32, 63, 64, 95, 96, 127, 128] {
            for predicate in [0, u32::MAX] {
                let mut native = [0xa5a5_5a5a; 266];
                native[255] = predicate;
                let mut reference = native;
                scalar::evaluate_with_inputs(
                    &body,
                    &mut native,
                    |_, _| unreachable!(),
                    |builtin, component| capture::read(lane, builtin, component),
                );
                scalar::evaluate_with_inputs(
                    &original,
                    &mut reference,
                    |_, _| unreachable!(),
                    |builtin, component| capture::read(lane, builtin, component),
                );
                assert_eq!(
                    native, reference,
                    "{id}, lane {lane}, predicate {predicate}"
                );
            }
        }
        registers.insert((format!("{:?}", stage.stage()), (word >> 20) as u8));
        cases += 1;
    }
    assert_eq!(registers.len(), 6 * 256);
    println!("Compared {cases} recorded S2R cases with typed inputs");
}

fn word(register: u8) -> u64 {
    0xf0c8_0000_0007_0006 | (u64::from(register) << 20)
}

fn output(
    register: u8,
    stage: Stage,
    topology: InputTopology,
    subgroup: u32,
    read: impl Fn(BuiltIn, u8) -> u32,
) -> u32 {
    let capture = capture::stage(stage, topology, &[]);
    let host = capture::host(subgroup);
    let context = crate::tests::common::context::instruction_context(&capture, &host);
    let body = lower_instruction_with_context(identify(8, word(register)), &context).unwrap();
    let mut state = [0; 266];
    scalar::evaluate_with_inputs(&body, &mut state, |_, _| panic!("no CB inputs"), read);
    state[6]
}

#[test]
fn system_values_require_stage_and_host_context() {
    assert_eq!(
        lower_instruction(identify(8, word(0))),
        Err(LoweringError {
            address: 8,
            encoding: Encoding::S2r
        })
    );
    assert!(
        lower_instruction(identify(8, word(0) | (1 << 19)))
            .unwrap()
            .operations
            .is_empty()
    );
    let capture = capture::stage(
        Stage::Compute,
        InputTopology::Points,
        &[0, word(0), 0xe30000000007000f],
    );
    let program = discover(capture.discovery()).unwrap();
    assert!(
        crate::maxwell::assemble_raw_program(&program, None)
            .and_then(crate::maxwell::finalize_program)
            .is_err()
    );
    let host = capture::host(32);
    assert!(
        assemble_program_with_context(
            &program,
            &crate::tests::common::context::instruction_context(&capture, &host)
        )
        .is_ok()
    );
}

#[test]
fn thread_and_workgroup_ids_keep_packed_and_raw_components() {
    let read = |builtin, component| match builtin {
        BuiltIn::LocalInvocationId => [3, 4, 5][usize::from(component)],
        BuiltIn::WorkgroupId => [0x8000_0000, u32::MAX, 7][usize::from(component)],
        other => panic!("unexpected {other:?}"),
    };
    for (register, expected) in [
        (32, 0x1404_0003),
        (33, 3),
        (34, 4),
        (35, 5),
        (37, 0x8000_0000),
        (38, u32::MAX),
        (39, 7),
    ] {
        assert_eq!(
            output(register, Stage::Compute, InputTopology::Points, 32, read),
            expected
        );
    }
    assert_eq!(
        output(
            32,
            Stage::Compute,
            InputTopology::Points,
            32,
            |builtin, component| {
                assert_eq!(builtin, BuiltIn::LocalInvocationId);
                [0x8001_ffff, 0xffff_ffff, 0xffff_ffe7][usize::from(component)]
            }
        ),
        0xffff_ffff
    );
}

#[test]
fn subgroup_masks_select_source_words_at_lane_boundaries() {
    for subgroup in [16, 32, 64, 128, 256] {
        for lane in [0, 31, 32, 63, 64, 95, 96, 127, 128] {
            assert_eq!(
                output(
                    0,
                    Stage::Compute,
                    InputTopology::Points,
                    subgroup,
                    |builtin, _| {
                        assert_eq!(builtin, BuiltIn::SubgroupLocalInvocationId);
                        lane
                    }
                ),
                if subgroup <= 32 { lane } else { lane & 31 }
            );
            for (register, mask) in [
                (56, BuiltIn::SubgroupEqMask),
                (57, BuiltIn::SubgroupLtMask),
                (58, BuiltIn::SubgroupLeMask),
                (59, BuiltIn::SubgroupGtMask),
                (60, BuiltIn::SubgroupGeMask),
            ] {
                let words = [0x1111_1111, 0x2222_2222, 0x4444_4444, 0x8888_8888];
                let expected = if subgroup <= 32 {
                    words[0]
                } else if subgroup == 64 {
                    words[usize::from(lane & 32 != 0)]
                } else {
                    words[if lane / 32 < 4 {
                        (lane / 32) as usize
                    } else {
                        0
                    }]
                };
                assert_eq!(
                    output(
                        register,
                        Stage::Compute,
                        InputTopology::Points,
                        subgroup,
                        |builtin, component| {
                            if builtin == BuiltIn::SubgroupLocalInvocationId {
                                lane
                            } else {
                                assert_eq!(builtin, mask);
                                words[usize::from(component)]
                            }
                        }
                    ),
                    expected
                );
            }
        }
    }
}

#[test]
fn invocation_and_helper_values_follow_stage_and_topology() {
    for stage in [
        Stage::Compute,
        Stage::Vertex,
        Stage::TessellationControl,
        Stage::TessellationEvaluation,
        Stage::Geometry,
        Stage::Fragment,
    ] {
        for topology in [
            InputTopology::Points,
            InputTopology::Lines,
            InputTopology::LinesAdjacency,
            InputTopology::Triangles,
            InputTopology::TrianglesAdjacency,
        ] {
            let read = |builtin, _| match builtin {
                BuiltIn::PatchVertices => 13,
                BuiltIn::HelperInvocation => u32::MAX,
                BuiltIn::InvocationId => 0x8000_0001,
                other => panic!("unexpected {other:?}"),
            };
            let invocation = match stage {
                Stage::Compute | Stage::Fragment => 0,
                Stage::TessellationControl | Stage::TessellationEvaluation => 13 << 16,
                _ => topology.vertex_count() << 16,
            };
            assert_eq!(output(29, stage, topology, 32, read), invocation);
            assert_eq!(
                output(19, stage, topology, 32, read),
                if stage == Stage::Fragment {
                    u32::MAX
                } else {
                    0
                }
            );
            assert_eq!(output(17, stage, topology, 32, read), 0x8000_0001);
            assert_eq!(output(18, stage, topology, 32, read), 1f32.to_bits());
            for register in [1, 20, 255] {
                assert_eq!(
                    output(register, stage, topology, 32, |_, _| unreachable!()),
                    0
                );
            }
        }
    }
}

fn ampere_system_stage(header: u64, color_outputs: u64, code: &[[u64; 2]]) -> StageCapture {
    const EXIT: [u64; 2] = [0x794d, 0x000f_c800_0380_0000];
    let mut words = vec![0; 16];
    words[0] = header;
    words[9] = color_outputs;
    words.extend(code.iter().flatten().copied());
    words.extend(EXIT);
    StageCapture::graphics(
        ShaderIsa::Ampere,
        &words,
        &[],
        graphics_capture::state(),
        crate::tests::common::constant_capture::resources(1),
    )
    .unwrap()
}

fn ampere_fragment_system_value(
    fragment: &StageCapture,
    destination: usize,
    host: &HostCapabilities,
    input: impl Fn(BuiltIn, u8) -> u32,
) -> u32 {
    use crate::ampere::{Context, Program, StageContext};
    use crate::stage_program::ConcurrentWrites;
    use crate::tests::common::context;

    let instruction_context = context::instruction_context(fragment, host);
    let discovery = Context {
        host,
        resources: fragment,
        stage: StageContext::Discovery,
    };
    let program = Program::discover(fragment, discovery, Stage::Fragment, 0)
        .unwrap()
        .assemble(Context {
            stage: StageContext::Graphics {
                context: &instruction_context,
                writes: ConcurrentWrites::Absent,
            },
            ..discovery
        })
        .unwrap();
    let body = InstructionBody {
        address: 0,
        guard: Guard::Always,
        operations: program.functions[0]
            .graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter().cloned())
            .collect(),
        warnings: Vec::new(),
    };
    let mut registers = [u32::MAX; 266];
    scalar::evaluate_with_inputs(&body, &mut registers, |_, _| unreachable!(), input);
    registers[destination]
}

#[test]
fn ampere_fragment_shading_rate_follows_the_rasterizer() {
    const READ: [u64; 2] = [0x7919, 0x000e_2200_0000_8400];
    let vertex = ampere_system_stage(0x481, 0, &[]);
    let fragment = ampere_system_stage(0x1482, 1, &[READ]);
    for (capable, expected) in [(false, 0x0001_0100), (true, 0x0002_0400)] {
        let host = HostCapabilities {
            fragment_shading_rate: capable,
            ..capture::host(32)
        };
        let rate = ampere_fragment_system_value(&fragment, 0, &host, |builtin, component| {
            assert!(capable);
            assert_eq!((builtin, component), (BuiltIn::ShadingRateKHR, 0));
            0b1001
        });
        assert_eq!(rate, expected);

        let input = graphics_capture::group(host, vertex.clone(), fragment.clone());
        let program = crate::spirv::compile_graphics(&input).unwrap();
        for stage in program.stages() {
            spirv_val::validate("fragment-shading-rate", stage.words());
        }
    }
}
