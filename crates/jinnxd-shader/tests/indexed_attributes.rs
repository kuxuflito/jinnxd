use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;

use rspirv::{dr::Operand, spirv as spv};
use std::collections::BTreeMap;

fn banks(words: &[u32]) -> Vec<spv::StorageClass> {
    let module = rspirv::dr::load_words(words).unwrap();
    let types: BTreeMap<_, _> = module
        .types_global_values
        .iter()
        .filter_map(|instruction| instruction.result_id.map(|id| (id, instruction)))
        .collect();
    let mut banks: Vec<_> = module
        .types_global_values
        .iter()
        .filter(|instruction| instruction.class.opcode == spv::Op::Variable)
        .filter_map(|variable| {
            let pointer = types[&variable.result_type.unwrap()];
            let [Operand::StorageClass(storage), Operand::IdRef(array)] =
                pointer.operands.as_slice()
            else {
                return None;
            };
            let array = types[array];
            if array.class.opcode != spv::Op::TypeArray {
                return None;
            }
            let [Operand::IdRef(element), Operand::IdRef(length)] = array.operands.as_slice()
            else {
                return None;
            };
            let vector = types[element];
            let float_vector = match vector.operands.as_slice() {
                [Operand::IdRef(scalar), Operand::LiteralBit32(4)] => {
                    types[scalar].class.opcode == spv::Op::TypeFloat
                        && types[scalar].operands == [Operand::LiteralBit32(32)]
                }
                _ => false,
            };
            (types[length].operands == [Operand::LiteralBit32(16)] && float_vector)
                .then_some(*storage)
        })
        .collect();
    banks.sort_by_key(|storage| *storage as u32);
    banks
}

#[test]
fn physical_and_static_accesses_share_the_indexed_banks() {
    for line in include_str!("../../../tests/fixtures/shader-attribute-indexed-spirv.jsonl").lines()
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = capture::recorded(&record["input"], system::host(32));
        let preserved = input.clone();
        let compiled = crate::spirv::compile_graphics(&input).unwrap();
        assert_eq!(input, preserved);
        for (rust, recorded) in compiled
            .stages()
            .iter()
            .zip(record["stages"].as_array().unwrap())
        {
            assert!(rust.metadata().warnings.is_empty());
            let words: Vec<_> = recorded["spirv"]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| word.as_u64().unwrap() as u32)
                .collect();
            let actual = banks(rust.words());
            assert_eq!(actual, banks(&words));
            let output_bank = record["input"]["id"] == "attribute-indexed-output-bank";
            let expected = if rust.stage() == crate::Stage::Vertex {
                1
            } else {
                usize::from(!output_bank)
            };
            assert_eq!(actual.len(), expected);
        }
    }
}

#[test]
fn indexed_output_initialization_rejects_invalid_spirv() {
    use crate::{
        CompilationInput,
        spirv::{ShaderError, compile_graphics},
    };
    let records: Vec<serde_json::Value> =
        include_str!("../../../tests/fixtures/shader-attribute-indexed-spirv.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    let captures: Vec<_> = records
        .iter()
        .map(|record| capture::recorded(&record["input"], system::host(32)))
        .collect();
    let input = CompilationInput::graphics(
        vec![
            captures[1].stages()[0].clone(),
            captures[0].stages()[1].clone(),
        ],
        None,
        *captures[0].host(),
        captures[0].bindings(),
        captures[0].options(),
    )
    .unwrap();
    assert!(matches!(
        compile_graphics(&input),
        Err(ShaderError::UnsupportedState(
            "indexed output initialization (invalid SPIR-V)"
        ))
    ));
}

#[test]
fn dead_physical_load_discovers_bank_for_live_static_inputs() {
    let mut record: serde_json::Value = serde_json::from_str(
        include_str!("../../../tests/fixtures/shader-attribute-indexed-spirv.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    let words = record["input"]["vertex_words"].as_array_mut().unwrap();
    let store = words
        .iter_mut()
        .find(|word| word.as_str() == Some("eff0000008c7ff13"))
        .unwrap();
    *store = serde_json::Value::String("eff0000008c7ffff".into());
    record["input"]["attribute_types"] = serde_json::json!([2]);
    let compiled =
        crate::spirv::compile_graphics(&capture::recorded(&record["input"], system::host(32)))
            .unwrap();
    assert_eq!(
        banks(compiled.stages()[0].words()),
        [spv::StorageClass::Input]
    );
}

#[test]
fn ampere_uniform_and_plain_ipa_agree() {
    use crate::ampere::{Context, Program, StageContext};
    use crate::ir::{Attribute, Guard, InstructionBody, Opcode, Register, Value};
    use crate::stage_program::ConcurrentWrites;
    use crate::tests::common::{constant_capture, context, scalar};
    use crate::{ShaderIsa, Stage, StageCapture, StageParameters};

    const EXIT: [u64; 2] = [0x794d, 0x000f_c800_0380_0000];
    const CODE: [[u64; 2]; 5] = [
        [0x0000_0000_0004_7882, 0x000f_c800_0000_0000], // UMOV UR4, address
        [0x0000_00ff_0427_7526, 0x000e_6200_080e_0021], // IPA R39, a[UR4 + 0x84]
        [0x0000_00ff_0000_7326, 0x000e_6200_000e_0021], // IPA R0, a[address + 0x84]
        [0x0000_0027_0001_7202, 0x000f_c800_0000_0f00], // MOV R1, R39
        EXIT,
    ];
    const INPUT: u32 = 6.0f32.to_bits();
    const RECIPROCAL_W: u32 = 0.5f32.to_bits();
    let stage = |header: [u64; 16], code: &[[u64; 2]]| {
        let words: Vec<_> = header
            .into_iter()
            .chain(code.iter().flatten().copied())
            .collect();
        StageCapture::graphics(
            ShaderIsa::Ampere,
            &words,
            &[],
            capture::state(),
            constant_capture::resources(1),
        )
        .unwrap()
    };
    let host = system::host(32);
    for (location, mode, expected) in [(1u8, 2u64, 3.0f32.to_bits()), (16, 3, INPUT)] {
        let mut code = CODE;
        let byte_address = u64::from(location) * 16;
        code[0][0] |= byte_address << 32;
        code[2][1] += byte_address / 4;
        let mut header = [0; 16];
        header[0] = 0x1482;
        header[3] = 0xaa;
        header[3 + usize::from(location / 8)] |= (mode * 0x55) << (8 * (location % 8));
        header[9] = 3;
        let fragment = stage(header, &code);
        let instruction_context = context::instruction_context(&fragment, &host);
        let StageParameters::Graphics { header: parsed, .. } = fragment.parameters() else {
            unreachable!()
        };
        let program = Program::discover(
            &fragment,
            Context {
                host: &host,
                resources: &fragment,
                stage: StageContext::Discovery,
            },
            Stage::Fragment,
            parsed.declared_input_components(),
        )
        .unwrap();
        let assembled = program
            .assemble(Context {
                host: &host,
                resources: &fragment,
                stage: StageContext::Graphics {
                    context: &instruction_context,
                    writes: ConcurrentWrites::Absent,
                },
            })
            .unwrap();
        let mut body = InstructionBody {
            address: 0,
            guard: Guard::Always,
            operations: assembled.functions[0]
                .graph
                .blocks
                .iter()
                .flat_map(|block| block.operations.iter().cloned())
                .collect(),
            warnings: Vec::new(),
        };
        // Give the scalar evaluator a slot for UR4 and supply the captured stage inputs.
        for operation in &mut body.operations {
            for value in operation
                .destinations
                .iter_mut()
                .chain(operation.sources.iter_mut())
            {
                if *value == Value::Register(Register::Uniform(4)) {
                    *value = Value::gpr(254);
                }
            }
            let input = match operation.opcode {
                Opcode::LoadAttribute {
                    attribute: Attribute::User(input_location),
                    component,
                    output: false,
                } => {
                    if input_location == location && component == 1 {
                        INPUT
                    } else {
                        0
                    }
                }
                Opcode::LoadAttribute {
                    attribute: Attribute::BuiltIn(spv::BuiltIn::FragCoord),
                    component: 3,
                    output: false,
                } => RECIPROCAL_W,
                _ => continue,
            };
            operation.opcode = Opcode::Copy;
            operation.sources = Box::new([Value::Constant(input)]);
        }
        let mut registers = [0; 266];
        scalar::evaluate(&body, &mut registers, |_, _| unreachable!());
        assert_eq!(registers[..2], [expected; 2]);

        let mut vertex = [0; 16];
        vertex[0] = 0x481;
        let input = capture::group(host, stage(vertex, &[EXIT]), fragment);
        let compiled = crate::spirv::compile_graphics(&input).unwrap();
        let words = compiled.stages()[1].words();
        assert!(banks(words).is_empty());
        let module = rspirv::dr::load_words(words).unwrap();
        let input = module
            .annotations
            .iter()
            .find_map(|annotation| {
                let [
                    Operand::IdRef(input),
                    Operand::Decoration(spv::Decoration::Location),
                    Operand::LiteralBit32(value),
                ] = annotation.operands.as_slice()
                else {
                    return None;
                };
                (*value == u32::from(location)).then_some(*input)
            })
            .unwrap();
        assert_eq!(
            module.annotations.iter().any(|annotation| {
                annotation.operands
                    == [
                        Operand::IdRef(input),
                        Operand::Decoration(spv::Decoration::NoPerspective),
                    ]
            }),
            mode == 3
        );
    }
}
