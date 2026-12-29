use crate::tests::common::constant_capture as constant;
use crate::tests::common::emission;
use crate::tests::common::float64_capture as capture;
use crate::tests::common::float64_select as selection;
use crate::tests::common::spirv_val;
use crate::tests::common::system_capture as system;
use crate::{
    BindingAllocator, Stage, context,
    spirv::{ShaderError, compile_compute},
};
use rspirv::dr::Operand;
use rspirv::spirv::{Capability, Op};

#[test]
fn supported_double_arithmetic_and_adaptation_compile() {
    let mut count = 0;
    for record in capture::records().filter(capture::valid) {
        let name = record["input"]["id"].as_str().unwrap();
        let shader = compile_compute(&capture::input(
            &record,
            system::host(32),
            constant::policy(),
        ))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let module = rspirv::dr::load_words(shader.words()).unwrap();
        let native = record["input"]["shader_float64"].as_bool().unwrap();
        assert_eq!(shader.metadata().uses_float64, native, "{name}");
        assert_eq!(
            module
                .capabilities
                .iter()
                .any(|op| op.operands == [Operand::Capability(Capability::Float64)]),
            native,
            "{name}"
        );
        assert_eq!(
            module
                .types_global_values
                .iter()
                .any(|op| op.class.opcode == Op::TypeFloat
                    && op.operands == [Operand::LiteralBit32(64)]),
            native,
            "{name}"
        );
        count += 1;
    }
    assert_eq!(count, 20);
}

#[test]
fn invalid_formats_and_call_gap_keep_checked_boundaries() {
    let mut count = 0;
    for record in
        capture::records().filter(|record| !capture::valid(record) && record.get("error").is_none())
    {
        let result = compile_compute(&capture::input(
            &record,
            system::host(32),
            constant::policy(),
        ));
        match record["input"]["id"].as_str().unwrap() {
            "fp64-native-compare-minmax" => assert!(matches!(
                result,
                Err(ShaderError::UnsupportedState("dynamic double select"))
            )),
            "fp64-native-call-debug" => {
                assert!(record["storage_buffers"].as_array().unwrap().is_empty());
                assert!(matches!(
                    result,
                    Err(ShaderError::Assembly(
                        crate::maxwell::AssemblyError::MissingFallthrough(8)
                    ))
                ));
            }
            _ => assert!(result.is_err()),
        }
        count += 1;
    }
    assert_eq!(count, 4);
}

#[test]
#[ignore = "requires SPIRV_VAL"]
fn double_modules_validate_for_both_host_policies() {
    for record in capture::records().filter(capture::valid) {
        let shader = compile_compute(&capture::input(
            &record,
            system::host(32),
            constant::policy(),
        ))
        .unwrap();
        let path = std::env::temp_dir().join(format!(
            "float64-{}-{}.spv",
            std::process::id(),
            record["input"]["id"].as_str().unwrap()
        ));
        std::fs::write(
            &path,
            shader
                .words()
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let result = std::process::Command::new(
            std::env::var_os("SPIRV_VAL").unwrap_or_else(|| "spirv-val".into()),
        )
        .args(["--target-env", "vulkan1.1"])
        .arg(&path)
        .output()
        .unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(
            result.status.success(),
            "{}: {}",
            record["input"]["id"],
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

#[test]
fn double_precision_policy_uses_only_needed_host_features() {
    use rspirv::spirv::Decoration;
    let record = capture::records()
        .find(|record| record["input"]["id"] == "fp64-native-arithmetic")
        .unwrap();
    for reduced in [false, true] {
        let mut host = system::host(32);
        host.reduced_precision = reduced;
        let shader = compile_compute(&capture::input(&record, host, constant::policy())).unwrap();
        let module = rspirv::dr::load_words(shader.words()).unwrap();
        let operations: Vec<_> = module
            .all_inst_iter()
            .filter(|op| {
                matches!(op.class.opcode, Op::FAdd | Op::FMul)
                    || (op.class.opcode == Op::ExtInst
                        && op.operands.get(1) == Some(&Operand::LiteralExtInstInteger(50)))
            })
            .collect();
        assert_eq!(operations.len(), 4);
        for operation in operations {
            assert_eq!(
                module.annotations.iter().any(|annotation| {
                    annotation.operands
                        == [
                            Operand::IdRef(operation.result_id.unwrap()),
                            Operand::Decoration(Decoration::NoContraction),
                        ]
                }),
                !reduced
            );
        }
        assert_eq!(
            module
                .annotations
                .iter()
                .any(|op| op.operands.get(1)
                    == Some(&Operand::Decoration(Decoration::NoContraction))),
            !reduced
        );
    }
    use crate::{CompilationInput, InputTopology};
    let recorded = capture::input(&record, system::host(32), constant::policy());
    let input = CompilationInput::compute(
        system::stage(
            Stage::Compute,
            InputTopology::Points,
            &[0, 0xe30000000007000f],
        ),
        system::host(32),
        recorded.bindings(),
        recorded.options(),
    )
    .unwrap();
    let shader = compile_compute(&input).unwrap();
    assert!(!shader.metadata().uses_float64);
    assert!(
        !rspirv::dr::load_words(shader.words())
            .unwrap()
            .capabilities
            .iter()
            .any(|op| op.operands == [Operand::Capability(Capability::Float64)])
    );
}

#[test]
fn contradictory_double_word_uses_are_rejected_before_emission() {
    use crate::{
        ResourceRegistry,
        cfg::{Block, ControlFlowGraph, Terminator},
        context::FunctionRegisters,
        ir::{Opcode, Operation, Value},
        ssa::SsaGraph,
    };
    let record = capture::records().find(capture::valid).unwrap();
    let input = capture::input(&record, system::host(32), constant::policy());
    let op = |opcode, destination, sources: &[Value]| Operation {
        opcode,
        destinations: Box::new([Value::Local(destination)]),
        sources: sources.into(),
    };
    for opcode in [Opcode::Add, Opcode::CompareEqual] {
        let graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations: vec![
                        op(
                            Opcode::PackF64,
                            0,
                            &[Value::Constant(0), Value::Constant(0x3ff00000)],
                        ),
                        op(opcode, 1, &[Value::Local(0), Value::Constant(1)]),
                    ],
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
            ResourceRegistry::new(Stage::Compute, false, false),
            &input,
        );
        assert!(matches!(
            result,
            Err(ShaderError::InvalidSsa {
                reason: "inconsistent word and double value types",
                ..
            })
        ));
    }
}

#[test]
fn static_double_selects_emit_typed_copy_and_complement_words() {
    use crate::{CompilationInput, ResourceRegistry};
    let record = capture::records().find(capture::valid).unwrap();
    for native in [true, false] {
        let mut host = system::host(32);
        host.shader_float64 = native;
        let captured = capture::input(&record, host, constant::policy());
        let input = CompilationInput::compute(
            captured.stages()[0].clone(),
            host,
            captured.bindings(),
            captured.options(),
        )
        .unwrap();
        for (name, graph, _) in selection::static_select_cases() {
            let mut allocator = BindingAllocator::new(constant::policy());
            let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
            registry.storage_buffer(&mut allocator, 0, 0, true).unwrap();
            let shader = emission::compute(
                &[graph],
                &[context::FunctionRegisters {
                    inputs: vec![],
                    outputs: vec![],
                }],
                registry,
                &input,
            )
            .unwrap_or_else(|error| panic!("{name}, native={native}: {error}"));
            spirv_val::validate("static-double-select", shader.words());
            let module = rspirv::dr::load_words(shader.words()).unwrap();
            let double = module
                .types_global_values
                .iter()
                .find(|op| {
                    op.class.opcode == Op::TypeFloat && op.operands == [Operand::LiteralBit32(64)]
                })
                .map(|op| op.result_id.unwrap());
            assert_eq!(double.is_some(), native);
            assert_eq!(
                module
                    .all_inst_iter()
                    .filter(|op| op.class.opcode == Op::Select
                        && native
                        && op.result_type == double)
                    .count(),
                usize::from(native)
            );
        }
    }
}

#[test]
fn native_double_select_rejects_phi_and_unproven_conditions() {
    use crate::{
        CompilationInput, HelperFunctionManager, ResourceRegistry,
        cfg::{Block, Terminator},
        ir::{Opcode, Operation, Value},
        ssa::Phi,
    };
    let record = capture::records().find(capture::valid).unwrap();
    let input = capture::input(&record, system::host(32), constant::policy());
    let registry = || {
        let mut allocator = BindingAllocator::new(constant::policy());
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        registry.storage_buffer(&mut allocator, 0, 0, true).unwrap();
        registry
    };
    let op = |opcode, sources: &[Value]| Operation {
        opcode,
        destinations: Box::new([Value::Local(100)]),
        sources: sources.into(),
    };
    let mut phi = selection::select_graph(Value::Local(100), vec![]);
    phi.graph.blocks.insert(
        0,
        Block {
            operations: vec![],
            terminator: Terminator::Jump(1),
        },
    );
    phi.phis = vec![
        vec![],
        vec![Phi {
            destination: 100,
            incoming: vec![(0, Value::Constant(1))],
        }],
    ];
    let graphs = [
        selection::select_graph(Value::Undefined, vec![]),
        selection::select_graph(
            Value::Local(100),
            vec![op(
                Opcode::LoadStorage {
                    binding: 0,
                    volatility: crate::ir::Volatility::Plain,
                },
                &[Value::Constant(0)],
            )],
        ),
        selection::select_graph(
            Value::Local(100),
            vec![op(Opcode::Add, &[Value::Constant(1), Value::Constant(2)])],
        ),
        phi,
    ];
    for graph in graphs {
        let program =
            HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle)
                .finish(
                    vec![graph.clone()],
                    vec![context::FunctionRegisters {
                        inputs: vec![],
                        outputs: vec![],
                    }],
                    input.host(),
                )
                .unwrap();
        let prepared = crate::spirv::prepare_compute_program(
            program,
            registry(),
            &input,
            crate::ampere::SubgroupWidth::Reported,
            crate::stage_program::FloatModel::Host,
        )
        .unwrap();
        assert!(prepared.metadata().uses_float64);
        let result = std::thread::spawn(move || prepared.generate())
            .join()
            .unwrap();
        assert!(matches!(
            result,
            Err(ShaderError::UnsupportedState("dynamic double select"))
        ));
        let mut host = *input.host();
        host.shader_float64 = false;
        let adapted = CompilationInput::compute(
            input.stages()[0].clone(),
            host,
            input.bindings(),
            input.options(),
        )
        .unwrap();
        let shader = emission::compute(
            &[graph],
            &[context::FunctionRegisters {
                inputs: vec![],
                outputs: vec![],
            }],
            registry(),
            &adapted,
        )
        .unwrap();
        assert!(!shader.metadata().uses_float64);
    }
    for operations in [vec![], vec![op(Opcode::Copy, &[Value::Local(100)])]] {
        let graph = selection::select_graph(Value::Local(100), operations);
        assert!(matches!(
            emission::compute(
                &[graph],
                &[context::FunctionRegisters {
                    inputs: vec![],
                    outputs: vec![],
                }],
                registry(),
                &input
            ),
            Err(ShaderError::InvalidSsa { .. })
        ));
    }
}
