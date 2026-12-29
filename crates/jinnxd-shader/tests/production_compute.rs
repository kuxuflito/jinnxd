use crate::spirv;
use crate::tests::common::constant_capture as constant;
use crate::tests::common::emission;
use crate::tests::common::system_capture as capture;
use crate::{
    BindingAllocator, CompilationInput, CompileOptions, ComputeState, HelperFunctionManager,
    InputTopology, IrFunction, ResourceRegistry, ShaderIrProgram, Stage, StageCapture,
    cfg::{Block, ControlFlowGraph, Terminator},
    context,
    ir::{self, Opcode, Operation, Value},
    legalize_global_memory,
    spirv::{compile_compute, prepare_compute_program},
    ssa::{Phi, SsaGraph},
};

fn input(words: &[u64]) -> CompilationInput {
    CompilationInput::compute(
        capture::stage(Stage::Compute, InputTopology::Points, words),
        capture::host(32),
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

#[test]
fn expanded_compute_owns_production_artifact() {
    // MOV32I followed by register FMUL.
    let code = [
        0,
        0x0100_0000_0007_f001 | (u64::from(2f32.to_bits()) << 20),
        0x5c68_0000_0017_0104,
        0xe300_0000_0007_000f,
    ];
    let artifact = compile_compute(&input(&code)).unwrap();
    assert_eq!(artifact.local_size(), [1; 3]);
    assert!(artifact.metadata().constant_buffers.is_empty());
    rspirv::dr::load_words(artifact.words()).unwrap();
}

#[test]
fn module_declares_each_constant_once() {
    let five = Value::Constant(5);
    let graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![
                    operation(Opcode::Add, 0, &[five, five]),
                    operation(Opcode::Add, 1, &[Value::Local(0), five]),
                ],
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    };
    let registry = || ResourceRegistry::new(Stage::Compute, false, false);
    let artifact = emit(graph, registry()).unwrap();
    let module = rspirv::dr::load_words(artifact.words()).unwrap();
    let constants: Vec<_> = module
        .types_global_values
        .iter()
        .filter(|i| {
            use rspirv::spirv::Op;
            matches!(
                i.class.opcode,
                Op::Constant | Op::ConstantTrue | Op::ConstantFalse | Op::ConstantComposite
            )
        })
        .map(|i| (i.class.opcode, i.result_type, i.operands.clone()))
        .collect();
    assert!(constants.len() > 1);
    for (index, constant) in constants.iter().enumerate() {
        assert!(!constants[..index].contains(constant), "{constant:?}");
    }
}

#[test]
fn float_results_stay_float_through_locals() {
    let float = |value: f32| Value::Constant(value.to_bits());
    let graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![
                    operation(Opcode::MultiplyF32, 0, &[float(2.0), float(3.0)]),
                    operation(Opcode::AddF32, 1, &[Value::Local(0), float(1.0)]),
                    operation(Opcode::MultiplyF32, 2, &[Value::Local(1), Value::Local(0)]),
                ],
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    };
    let registry = || ResourceRegistry::new(Stage::Compute, false, false);
    let artifact = emit(graph, registry()).unwrap();
    let module = rspirv::dr::load_words(artifact.words()).unwrap();
    // Float constants are declared as floats and float locals store floats,
    // so no value is reinterpreted.
    assert!(
        !module
            .all_inst_iter()
            .any(|i| i.class.opcode == rspirv::spirv::Op::Bitcast)
    );
}

fn operation(opcode: Opcode, destination: u32, sources: &[Value]) -> Operation {
    Operation {
        opcode,
        destinations: Box::new([Value::Local(destination)]),
        sources: sources.into(),
    }
}

#[test]
fn malformed_ssa_is_rejected_before_emission() {
    let graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![operation(
                    Opcode::Add,
                    0,
                    &[Value::Local(77), Value::Constant(1)],
                )],
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    };
    let registry = || ResourceRegistry::new(Stage::Compute, false, false);
    assert!(
        emission::compute(
            &[graph],
            &[crate::context::FunctionRegisters {
                inputs: vec![],
                outputs: vec![],
            }],
            registry(),
            &input(&[0, 0xe300_0000_0007_000f])
        )
        .is_err()
    );
    let scalar_return = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![],
                terminator: Terminator::ReturnValue(Value::Constant(0)),
            }],
        },
        phis: vec![vec![]],
    };
    assert!(matches!(
        emit(scalar_return, registry()),
        Err(crate::spirv::ShaderError::UnsupportedControl(_))
    ));
    for terminator in [
        Terminator::Return,
        Terminator::ReturnValue(Value::Local(77)),
    ] {
        let graph = |operations, terminator| SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations,
                    terminator,
                }],
            },
            phis: vec![vec![]],
        };
        let registers = || context::FunctionRegisters {
            inputs: vec![],
            outputs: vec![],
        };
        let program = ShaderIrProgram {
            functions: vec![
                IrFunction {
                    graph: graph(vec![operation(Opcode::Call(1), 0, &[])], Terminator::Return),
                    registers: registers(),
                    returns_value: false,
                },
                IrFunction {
                    graph: graph(vec![], terminator),
                    registers: registers(),
                    returns_value: true,
                },
            ],
        };
        assert!(
            prepare_compute_program(
                program,
                registry(),
                &input(&[0, 0xe300_0000_0007_000f]),
                crate::ampere::SubgroupWidth::Reported,
                crate::stage_program::FloatModel::Host,
            )
            .and_then(|p| p.generate())
            .is_err()
        );
    }
}

#[test]
fn phi_inputs_must_match_real_predecessor_edges() {
    let graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Jump(1),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Return,
                },
            ],
        },
        phis: vec![
            vec![],
            vec![Phi {
                destination: 0,
                incoming: vec![(1, Value::Constant(9))],
            }],
        ],
    };
    let registry = || ResourceRegistry::new(Stage::Compute, false, false);
    assert!(
        emission::compute(
            &[graph],
            &[crate::context::FunctionRegisters {
                inputs: vec![],
                outputs: vec![],
            }],
            registry(),
            &input(&[0, 0xe300_0000_0007_000f])
        )
        .is_err()
    );
}

fn emit(
    graph: SsaGraph,
    registry: ResourceRegistry,
) -> Result<crate::spirv::ComputeShader, crate::spirv::ShaderError> {
    emission::compute(
        &[graph],
        &[crate::context::FunctionRegisters {
            inputs: vec![],
            outputs: vec![],
        }],
        registry,
        &input(&[0, 0xe300_0000_0007_000f]),
    )
}
#[test]
fn non_dominating_definitions_and_duplicate_ids_are_rejected() {
    let registry = || ResourceRegistry::new(Stage::Compute, false, false);
    let graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: Value::Constant(1),
                        when_true: 1,
                        when_false: 2,
                    },
                },
                Block {
                    operations: vec![operation(Opcode::Copy, 0, &[Value::Constant(9)])],
                    terminator: Terminator::Jump(2),
                },
                Block {
                    operations: vec![operation(
                        Opcode::Add,
                        1,
                        &[Value::Local(0), Value::Constant(1)],
                    )],
                    terminator: Terminator::Return,
                },
            ],
        },
        phis: vec![vec![], vec![], vec![]],
    };
    assert!(matches!(
        emit(graph, registry()),
        Err(crate::spirv::ShaderError::InvalidSsa {
            reason: "local definition does not dominate use",
            ..
        })
    ));
    let graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![
                    operation(Opcode::Copy, 0, &[Value::Constant(1)]),
                    operation(Opcode::Copy, 0, &[Value::Constant(2)]),
                ],
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    };
    assert!(matches!(
        emit(graph, registry()),
        Err(crate::spirv::ShaderError::InvalidSsa {
            reason: "duplicate local definition",
            ..
        })
    ));
}
#[test]
fn unsupported_operations_and_reconvergence_are_rejected() {
    let registry = || ResourceRegistry::new(Stage::Compute, false, false);
    {
        let opcode = Opcode::LoadGlobal {
            data_type: ir::MemoryLoadType::Word,
            volatility: crate::ir::Volatility::Plain,
            words: 1,
        };
        let graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations: vec![operation(opcode, 0, &[])],
                    terminator: Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        assert!(
            matches!(emit(graph, registry()),Err(crate::spirv::ShaderError::Unsupported{opcode:rejected,..}) if rejected==opcode)
        );
    }
    let barrier = Operation {
        opcode: Opcode::Synchronize {
            execution_scope: Some(rspirv::spirv::Scope::Workgroup),
            memory_scope: rspirv::spirv::Scope::Workgroup,
            semantics: rspirv::spirv::MemorySemantics::ACQUIRE_RELEASE
                | rspirv::spirv::MemorySemantics::WORKGROUP_MEMORY,
        },
        destinations: Box::new([]),
        sources: Box::new([]),
    };
    let graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: Value::Constant(1),
                        when_true: 1,
                        when_false: 2,
                    },
                },
                Block {
                    operations: vec![barrier],
                    terminator: Terminator::Jump(2),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Return,
                },
            ],
        },
        phis: vec![vec![], vec![], vec![]],
    };
    // A barrier in a selection arm keeps its place.
    assert_eq!(control_barriers(&emit(graph, registry()).unwrap()), 1);
}
#[test]
fn writable_storage_must_be_present_in_the_owned_metadata() {
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut allocator = BindingAllocator::new(constant::policy());
    registry
        .storage_buffer(&mut allocator, 0, 0, false)
        .unwrap();
    let store = Operation {
        opcode: Opcode::StoreStorage {
            binding: 0,
            volatility: ir::Volatility::Plain,
        },
        destinations: Box::new([]),
        sources: Box::new([Value::Constant(0), Value::Constant(9)]),
    };
    let graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![store],
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    };
    assert!(matches!(
        emit(graph, registry),
        Err(crate::spirv::ShaderError::InvalidSsa { .. })
    ));
}

#[test]
fn unsupported_memory_forms_fail_before_emission() {
    use rspirv::spirv::{MemorySemantics as M, Scope};
    let registry = || {
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        let mut allocator = BindingAllocator::new(constant::policy());
        registry.storage_buffer(&mut allocator, 0, 0, true).unwrap();
        registry
    };
    let input = CompilationInput::compute(
        capture::stage_with_memory(
            Stage::Compute,
            InputTopology::Points,
            &[0, 0xe300_0000_0007_000f],
            4,
            4,
        ),
        capture::host(32),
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
    let atom = |scope, semantics| Opcode::AtomicMemory {
        space: ir::MemorySpace::Shared,
        operation: ir::AtomicOperation::Add,
        scope,
        semantics,
    };
    let cas = |scope, semantics| Opcode::CompareExchangeStorage {
        binding: 0,
        scope,
        semantics,
    };
    let barrier = |execution_scope, memory_scope, semantics| Opcode::Synchronize {
        execution_scope,
        memory_scope,
        semantics,
    };
    for opcode in [
        Opcode::StoreMemory {
            space: ir::MemorySpace::Shared,
            width: ir::MemoryWidth::Half,
        },
        barrier(None, Scope::Device, M::empty()),
        barrier(
            Some(Scope::Device),
            Scope::Workgroup,
            M::ACQUIRE_RELEASE | M::WORKGROUP_MEMORY,
        ),
        barrier(
            None,
            Scope::QueueFamily,
            M::ACQUIRE_RELEASE | M::UNIFORM_MEMORY,
        ),
        barrier(
            None,
            Scope::Device,
            M::SEQUENTIALLY_CONSISTENT | M::UNIFORM_MEMORY,
        ),
        barrier(
            None,
            Scope::Device,
            M::ACQUIRE | M::RELEASE | M::UNIFORM_MEMORY,
        ),
        atom(Scope::QueueFamily, M::empty()),
        atom(Scope::Device, M::SEQUENTIALLY_CONSISTENT),
        cas(Scope::CrossDevice, M::empty()),
        cas(Scope::Device, M::ACQUIRE_RELEASE | M::UNIFORM_MEMORY),
    ] {
        let operation = match opcode {
            Opcode::StoreMemory { .. } => Operation {
                opcode,
                destinations: Box::new([]),
                sources: Box::new([Value::Constant(0), Value::Constant(1)]),
            },
            Opcode::Synchronize { .. } => Operation {
                opcode,
                destinations: Box::new([]),
                sources: Box::new([]),
            },
            Opcode::AtomicMemory { .. } => {
                operation(opcode, 0, &[Value::Constant(0), Value::Constant(1)])
            }
            _ => operation(
                opcode,
                0,
                &[Value::Constant(0), Value::Constant(1), Value::Constant(2)],
            ),
        };
        let graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations: vec![operation],
                    terminator: Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        let result = prepare_compute_program(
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
            registry(),
            &input,
            crate::ampere::SubgroupWidth::Reported,
            crate::stage_program::FloatModel::Host,
        )
        .and_then(|p| p.generate());
        assert!(
            matches!(result, Err(spirv::ShaderError::Unsupported { opcode: rejected, .. }) if rejected == opcode),
            "{opcode:?}"
        );
    }
}

fn control_barriers(shader: &crate::spirv::ComputeShader) -> usize {
    rspirv::dr::load_words(shader.words())
        .unwrap()
        .all_inst_iter()
        .filter(|i| i.class.opcode == rspirv::spirv::Op::ControlBarrier)
        .count()
}

fn workgroup_barrier() -> Operation {
    Operation {
        opcode: Opcode::Synchronize {
            execution_scope: Some(rspirv::spirv::Scope::Workgroup),
            memory_scope: rspirv::spirv::Scope::Workgroup,
            semantics: rspirv::spirv::MemorySemantics::ACQUIRE_RELEASE
                | rspirv::spirv::MemorySemantics::WORKGROUP_MEMORY,
        },
        destinations: Box::new([]),
        sources: Box::new([]),
    }
}

#[test]
fn structured_control_barrier_after_selection_is_admitted() {
    let graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: Value::Constant(1),
                        when_true: 1,
                        when_false: 2,
                    },
                },
                Block {
                    operations: vec![operation(Opcode::Copy, 0, &[Value::Constant(11)])],
                    terminator: Terminator::Jump(3),
                },
                Block {
                    operations: vec![operation(Opcode::Copy, 1, &[Value::Constant(22)])],
                    terminator: Terminator::Jump(3),
                },
                Block {
                    operations: vec![workgroup_barrier()],
                    terminator: Terminator::Return,
                },
            ],
        },
        phis: vec![
            vec![],
            vec![],
            vec![],
            vec![Phi {
                destination: 2,
                incoming: vec![(1, Value::Local(0)), (2, Value::Local(1))],
            }],
        ],
    };
    emit(graph, ResourceRegistry::new(Stage::Compute, false, false)).unwrap();
}

#[test]
fn main_barrier_after_all_return_helper_is_admitted() {
    let main = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![
                    Operation {
                        opcode: Opcode::Call(1),
                        destinations: Box::new([]),
                        sources: Box::new([]),
                    },
                    workgroup_barrier(),
                ],
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    };
    // Multiple guest returns share the callee's function exit, which
    // rejoins every invocation before the caller's workgroup barrier.
    let helper = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: Value::Constant(1),
                        when_true: 1,
                        when_false: 2,
                    },
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Return,
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Return,
                },
            ],
        },
        phis: vec![vec![], vec![], vec![]],
    };
    let registers = context::FunctionRegisters {
        inputs: vec![],
        outputs: vec![],
    };
    emission::compute(
        &[main, helper],
        &[registers.clone(), registers],
        ResourceRegistry::new(Stage::Compute, false, false),
        &input(&[0, 0xe300_0000_0007_000f]),
    )
    .unwrap();
}

#[test]
fn barriers_follow_zero_trip_and_latch_exit_loops() {
    for latch_exit in [false, true] {
        let (header, latch) = if latch_exit {
            (
                Block {
                    operations: vec![operation(
                        Opcode::Add,
                        1,
                        &[Value::Local(0), Value::Constant(1)],
                    )],
                    terminator: Terminator::Jump(2),
                },
                Block {
                    operations: vec![operation(
                        Opcode::CompareLessU32,
                        2,
                        &[Value::Local(1), Value::Constant(3)],
                    )],
                    terminator: Terminator::Branch {
                        condition: Value::Local(2),
                        when_true: 1,
                        when_false: 3,
                    },
                },
            )
        } else {
            (
                Block {
                    operations: vec![operation(
                        Opcode::CompareLessU32,
                        2,
                        &[Value::Local(0), Value::Constant(0)],
                    )],
                    terminator: Terminator::Branch {
                        condition: Value::Local(2),
                        when_true: 2,
                        when_false: 3,
                    },
                },
                Block {
                    operations: vec![operation(
                        Opcode::Add,
                        1,
                        &[Value::Local(0), Value::Constant(1)],
                    )],
                    terminator: Terminator::Jump(1),
                },
            )
        };
        let graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![
                    Block {
                        operations: vec![],
                        terminator: Terminator::Jump(1),
                    },
                    header,
                    latch,
                    Block {
                        operations: vec![workgroup_barrier()],
                        terminator: Terminator::Return,
                    },
                ],
            },
            phis: vec![
                vec![],
                vec![Phi {
                    destination: 0,
                    incoming: vec![(0, Value::Constant(0)), (2, Value::Local(1))],
                }],
                vec![],
                vec![],
            ],
        };
        emit(graph, ResourceRegistry::new(Stage::Compute, false, false)).unwrap();
    }
}

#[test]
fn compute_captures_preserve_workgroup_and_storage_contracts() {
    for line in include_str!("../../../tests/fixtures/shader-control-compute-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let state = &record["input"];
        let id = state["id"].as_str().unwrap();
        let words: Vec<_> = state["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| u64::from_str_radix(word.as_str().unwrap(), 16).unwrap())
            .collect();
        let local_size =
            std::array::from_fn(|axis| state["local_size"][axis].as_u64().unwrap() as u32);
        let capture = CompilationInput::compute(
            StageCapture::compute(
                crate::ShaderIsa::Maxwell,
                &words,
                &[],
                ComputeState {
                    local_size,
                    local_memory_bytes: 0,
                    shared_memory_bytes: state["shared_memory_bytes"].as_u64().unwrap_or(0) as u32,
                },
                constant::resources(1),
            )
            .unwrap(),
            capture::host(32),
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
        let artifact = compile_compute(&capture).unwrap_or_else(|error| panic!("{id}: {error}"));
        assert_eq!(artifact.local_size(), local_size, "{id}");
        let descriptor = artifact.metadata().storage_buffers.first().unwrap();
        assert_eq!(
            (
                descriptor.constant_buffer_slot,
                descriptor.constant_buffer_offset,
                descriptor.write
            ),
            (0, 0, true),
            "{id}"
        );
    }
}

#[test]
fn source_warp_operations_have_executable_spirv() {
    for opcode in [
        Opcode::Shuffle,
        Opcode::ShuffleXor { subgroup_size: 32 },
        Opcode::SwizzleAdd,
        Opcode::Ballot { component: 0 },
        Opcode::VoteAll,
        Opcode::VoteAny,
        Opcode::VoteAllEqual,
    ] {
        let sources = if matches!(opcode, Opcode::ShuffleXor { .. }) {
            vec![Value::Constant(7), Value::Constant(1), Value::Constant(3)]
        } else if opcode == Opcode::SwizzleAdd {
            vec![
                Value::Constant(2f32.to_bits()),
                Value::Constant(5f32.to_bits()),
                Value::Constant(0xe4),
            ]
        } else if opcode == Opcode::Shuffle {
            vec![Value::Constant(7), Value::Constant(0)]
        } else {
            vec![Value::Constant(u32::MAX)]
        };
        let graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations: vec![operation(opcode, 0, &sources)],
                    terminator: Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        let registry = || ResourceRegistry::new(Stage::Compute, false, false);
        let shader = emit(graph, registry()).unwrap();
        rspirv::dr::load_words(shader.words()).unwrap();
    }
}

#[test]
fn raw_shuffle_emits_word_and_validity_together() {
    use crate::ir::ShuffleMode;
    for mode in [
        ShuffleMode::Index,
        ShuffleMode::Up,
        ShuffleMode::Down,
        ShuffleMode::Xor,
    ] {
        let graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations: vec![Operation {
                        opcode: Opcode::WarpShuffle {
                            mode,
                            subgroup_size: 32,
                        },
                        sources: vec![Value::Constant(7), Value::Constant(1), Value::Constant(3)]
                            .into(),
                        destinations: vec![Value::Local(0), Value::Local(1)].into(),
                    }],
                    terminator: Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        let registry = || ResourceRegistry::new(Stage::Compute, false, false);
        let shader = emit(graph, registry()).unwrap();
        rspirv::dr::load_words(shader.words()).unwrap();
    }
}

#[test]
fn compute_interlock_is_rejected_only_when_emitted() {
    use crate::{context::FunctionRegisters, spirv::ShaderError};

    let graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: [Opcode::InterlockBegin, Opcode::InterlockEnd]
                    .into_iter()
                    .map(|opcode| Operation {
                        opcode,
                        destinations: Box::new([]),
                        sources: Box::new([]),
                    })
                    .collect(),
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    };
    for enabled in [false, true] {
        let mut host = capture::host(32);
        host.fragment_shader_interlock = enabled;
        let input = CompilationInput::compute(
            capture::stage(
                Stage::Compute,
                InputTopology::Points,
                &[0, 0xe300_0000_0007_000f],
            ),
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
        let result = emission::compute(
            std::slice::from_ref(&graph),
            &[FunctionRegisters {
                inputs: vec![],
                outputs: vec![],
            }],
            ResourceRegistry::new(Stage::Compute, false, false),
            &input,
        );
        if enabled {
            assert_eq!(
                result.unwrap_err(),
                ShaderError::UnsupportedControl(
                    "fragment interlock requires the fragment entry function"
                )
            );
        } else {
            let artifact = result.unwrap();
            assert!(!artifact.metadata().fragment_interlock);
            let module = rspirv::dr::load_words(artifact.words()).unwrap();
            assert!(!module.all_inst_iter().any(|instruction| matches!(
                instruction.class.opcode,
                rspirv::spirv::Op::BeginInvocationInterlockEXT
                    | rspirv::spirv::Op::EndInvocationInterlockEXT
            )));
        }
    }
}

use crate::tests::common::spirv_depth;
use crate::tests::common::spirv_val;

/// A compute graph whose global address is a phi of CB0 words 8 and 10:
/// `loads` word loads at nonzero constant offsets (the optimizer has already
/// folded a zero offset before legalization), then one store of their sum.
fn carried_global_accesses(loads: u32) -> SsaGraph {
    use crate::ir::{MemoryLoadType, MemoryWidth};
    let copy = |local, word| Block {
        operations: vec![operation(
            Opcode::Copy,
            local,
            &[Value::ConstantBuffer { slot: 0, word }],
        )],
        terminator: Terminator::Jump(3),
    };
    let mut operations = Vec::new();
    let mut sum = Value::Constant(0);
    for index in 0..loads {
        operations.push(operation(
            Opcode::Add,
            10 + index,
            &[Value::Local(2), Value::Constant(4 * index + 4)],
        ));
        operations.push(operation(
            Opcode::LoadGlobal {
                data_type: MemoryLoadType::Word,
                volatility: crate::ir::Volatility::Plain,
                words: 1,
            },
            100 + index,
            &[Value::Local(10 + index), Value::Constant(0)],
        ));
        operations.push(operation(
            Opcode::Add,
            200 + index,
            &[sum, Value::Local(100 + index)],
        ));
        sum = Value::Local(200 + index);
    }
    operations.push(Operation {
        opcode: Opcode::StoreGlobal {
            width: MemoryWidth::Half,
            volatility: ir::Volatility::Plain,
            words: 1,
        },
        destinations: Box::new([]),
        sources: Box::new([Value::Local(2), Value::Constant(0), sum]),
    });
    SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: Value::ConstantBuffer { slot: 0, word: 20 },
                        when_true: 1,
                        when_false: 2,
                    },
                },
                copy(0, 8),
                copy(1, 10),
                Block {
                    operations,
                    terminator: Terminator::Return,
                },
            ],
        },
        phis: vec![
            vec![],
            vec![],
            vec![],
            vec![Phi {
                destination: 2,
                incoming: vec![(1, Value::Local(0)), (2, Value::Local(1))],
            }],
        ],
    }
}

/// Global accesses get one multi-target helper per access kind and ordered
/// target list, shared by every access, which returns as soon as a guest range
/// matches.
/// The range checks are not repeated per access or evaluated after a match.
#[test]
fn multi_target_global_accesses_share_first_match_helpers() {
    use rspirv::spirv::Op;
    let emit_module = |loads| {
        let mut graph = carried_global_accesses(loads);
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        let mut allocator = BindingAllocator::new(constant::policy());
        let mut helpers =
            HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
        legalize_global_memory(
            &mut graph,
            &mut registry,
            &mut allocator,
            &constant::resources(1),
            &capture::host(32),
            crate::AddressTranslation::Tables,
            &mut helpers,
            crate::ShaderIsa::Maxwell,
        )
        .unwrap();

        registry
            .register_constant_buffers(
                &mut allocator,
                graph
                    .graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.operations),
            )
            .unwrap();
        let program = helpers
            .finish(
                vec![graph],
                vec![crate::context::FunctionRegisters {
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                }],
                &capture::host(32),
            )
            .unwrap();
        let shader = crate::spirv::prepare_compute_program(
            program,
            registry,
            &input(&[0, 0xe300_0000_0007_000f]),
            crate::ampere::SubgroupWidth::Reported,
            crate::stage_program::FloatModel::Host,
        )
        .and_then(|p| p.generate())
        .unwrap();
        spirv_val::validate("multi-target-global-helpers", shader.words());
        rspirv::dr::load_words(shader.words()).unwrap()
    };
    let count = |function: &rspirv::dr::Function, op| {
        function
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|instruction| instruction.class.opcode == op)
            .count()
    };
    let one = emit_module(1);
    let four = emit_module(4);
    // The entry point, one load helper and one store helper.
    assert_eq!(four.functions.len(), 3);
    assert_eq!(count(&four.functions[0], Op::FunctionCall), 5);
    for (helper, single) in four.functions[1..].iter().zip(&one.functions[1..]) {
        // Two targets: each returns from its matched branch, then the
        // unmatched fallthrough returns.
        let returns = count(helper, Op::Return) + count(helper, Op::ReturnValue);
        assert_eq!(returns, 3);
        let labels: std::collections::BTreeMap<_, _> = helper
            .blocks
            .iter()
            .map(|block| (block.label.as_ref().unwrap().result_id.unwrap(), block))
            .collect();
        let id = |operand: &rspirv::dr::Operand| match operand {
            rspirv::dr::Operand::IdRef(id) => *id,
            _ => panic!("expected a block id"),
        };
        let successors = |block: &rspirv::dr::Block| {
            let last = block.instructions.last().unwrap();
            match last.class.opcode {
                Op::Branch => vec![id(&last.operands[0])],
                Op::BranchConditional => vec![id(&last.operands[1]), id(&last.operands[2])],
                _ => vec![],
            }
        };
        // A matched target is a selection that merges at its unmatched (false)
        // edge, where the next range starts, and whose matched edge returns on
        // every path without reaching that merge. Guards around constant-buffer
        // reads and the storage access itself rejoin their merge instead.
        let mut matched = 0;
        for block in &helper.blocks {
            let [.., merge, branch] = &block.instructions[..] else {
                continue;
            };
            if branch.class.opcode != Op::BranchConditional
                || merge.class.opcode != Op::SelectionMerge
                || id(&merge.operands[0]) != id(&branch.operands[2])
            {
                continue;
            }
            let next = id(&branch.operands[2]);
            let mut pending = vec![id(&branch.operands[1])];
            let mut seen = std::collections::BTreeSet::new();
            let mut rejoins = false;
            while let Some(label) = pending.pop() {
                if label == next {
                    rejoins = true;
                    continue;
                }
                if seen.insert(label) {
                    pending.extend(successors(labels[&label]));
                }
            }
            if !rejoins {
                assert!(seen.iter().any(|label| {
                    let last = labels[label].instructions.last().unwrap().class.opcode;
                    matches!(last, Op::Return | Op::ReturnValue)
                }));
                matched += 1;
            }
        }
        assert_eq!(matched, 2);
        // The helper body does not grow with the number of accesses.
        let size = |function: &rspirv::dr::Function| {
            function
                .blocks
                .iter()
                .map(|block| block.instructions.len())
                .sum::<usize>()
        };
        assert_eq!(size(helper), size(single));
    }
}

fn plain(terminator: Terminator) -> Block {
    Block {
        operations: vec![],
        terminator,
    }
}

fn branch(when_true: usize, when_false: usize) -> Terminator {
    Terminator::Branch {
        condition: Value::Constant(1),
        when_true,
        when_false,
    }
}

#[test]
fn early_return_before_the_last_return_is_nested() {
    // `if (c) return; barrier; return;` in guest address order, as lowering
    // numbers it. The early return becomes the done flag, so every invocation
    // reaches the barrier and the final return at the top level.
    let blocks = vec![
        plain(branch(1, 2)),
        plain(Terminator::Return),
        Block {
            operations: vec![workgroup_barrier()],
            terminator: Terminator::Return,
        },
    ];
    let phis = vec![vec![]; blocks.len()];
    let graph = SsaGraph {
        graph: ControlFlowGraph { blocks },
        phis,
    };
    let shader = emit(graph, ResourceRegistry::new(Stage::Compute, false, false)).unwrap();
    spirv_val::validate("early-return-nesting", shader.words());
    use rspirv::spirv::Op;
    assert_eq!(
        spirv_depth::depths_of(shader.words(), &[Op::ControlBarrier, Op::Return]),
        [(Op::ControlBarrier, 0), (Op::Return, 0)]
    );
}

#[test]
fn early_return_inside_a_loop_is_structured() {
    // do { @P0 EXIT } while (p); barrier; EXIT, in guest address order. The
    // exit sets the done flag and leaves the loop for the barrier; the loop
    // holds no barrier, so it runs under the flag's check.
    let blocks = vec![
        plain(Terminator::Jump(1)),
        plain(Terminator::Jump(2)),
        plain(branch(3, 4)),
        plain(Terminator::Return),
        plain(branch(1, 5)),
        Block {
            operations: vec![workgroup_barrier()],
            terminator: Terminator::Return,
        },
    ];
    let phis = vec![vec![]; blocks.len()];
    let shader = emit(
        SsaGraph {
            graph: ControlFlowGraph { blocks },
            phis,
        },
        ResourceRegistry::new(Stage::Compute, false, false),
    )
    .unwrap();
    spirv_val::validate("loop-return", shader.words());
    use rspirv::spirv::Op;
    assert_eq!(
        spirv_depth::depths_of(
            shader.words(),
            &[Op::LoopMerge, Op::Return, Op::ControlBarrier]
        ),
        [(Op::LoopMerge, 1), (Op::ControlBarrier, 0), (Op::Return, 0)]
    );
}

/// `do { if (!c) { inner } } while (c); outer; return` with `inner` and
/// `outer` as the loop's arm and the block after the loop. The loop header's
/// branch stays in the loop.
fn header_selection_loop(inner: Block, outer: Block) -> SsaGraph {
    let blocks = vec![
        plain(Terminator::Jump(1)),
        plain(branch(3, 2)),
        inner,
        plain(branch(1, 4)),
        outer,
    ];
    let phis = vec![vec![]; blocks.len()];
    SsaGraph {
        graph: ControlFlowGraph { blocks },
        phis,
    }
}

#[test]
fn barrier_after_a_header_branching_loop_stays_at_top_level() {
    use rspirv::spirv::Op;
    let after = header_selection_loop(
        plain(Terminator::Jump(3)),
        Block {
            operations: vec![workgroup_barrier()],
            terminator: Terminator::Return,
        },
    );
    let shader = emit(after, ResourceRegistry::new(Stage::Compute, false, false)).unwrap();
    spirv_val::validate("goto-barrier-after-loop", shader.words());
    assert_eq!(
        spirv_depth::depths_of(shader.words(), &[Op::LoopMerge, Op::ControlBarrier]),
        [(Op::LoopMerge, 0), (Op::ControlBarrier, 0)]
    );
}

#[test]
fn loop_after_an_exit_and_barrier_is_skipped_when_done() {
    // `if (c) return; barrier; do {} while (c); return;`: the loop holds no
    // barrier, so an exited invocation skips it instead of running it with
    // the results of the work it skipped.
    let blocks = vec![
        plain(branch(1, 2)),
        plain(Terminator::Return),
        Block {
            operations: vec![workgroup_barrier()],
            terminator: Terminator::Jump(3),
        },
        plain(branch(3, 4)),
        plain(Terminator::Return),
    ];
    let phis = vec![vec![]; blocks.len()];
    let graph = SsaGraph {
        graph: ControlFlowGraph { blocks },
        phis,
    };
    let shader = emit(graph, ResourceRegistry::new(Stage::Compute, false, false)).unwrap();
    spirv_val::validate("loop-after-exit", shader.words());
    use rspirv::spirv::Op;
    let depths = spirv_depth::depths_of(
        shader.words(),
        &[Op::ControlBarrier, Op::LoopMerge, Op::Return],
    );
    assert_eq!(depths[0], (Op::ControlBarrier, 0));
    assert!(
        matches!(depths[1], (Op::LoopMerge, depth) if depth > 0),
        "{depths:?}"
    );
    assert_eq!(depths[2..], [(Op::Return, 0)]);
}

#[test]
fn skeleton_loop_keeps_its_break_when_done() {
    // `if (c) return; barrier; do { n = x; if (c) break; } while (true);
    // if (n != 0) barrier; return;`: the loop holds no barrier but writes
    // the barrier selection's condition, so an exited invocation runs it and
    // must keep its break.
    let copy = Operation {
        opcode: Opcode::Copy,
        destinations: Box::new([Value::Local(0)]),
        sources: Box::new([Value::ConstantBuffer { slot: 0, word: 8 }]),
    };
    let compare = Operation {
        opcode: Opcode::CompareNotEqual,
        destinations: Box::new([Value::Local(1)]),
        sources: Box::new([Value::Local(0), Value::Constant(0)]),
    };
    let blocks = vec![
        plain(branch(1, 2)),
        plain(Terminator::Return),
        Block {
            operations: vec![workgroup_barrier()],
            terminator: Terminator::Jump(3),
        },
        Block {
            operations: vec![copy],
            terminator: branch(5, 4),
        },
        plain(Terminator::Jump(3)),
        Block {
            operations: vec![compare],
            terminator: Terminator::Branch {
                condition: Value::Local(1),
                when_true: 6,
                when_false: 7,
            },
        },
        Block {
            operations: vec![workgroup_barrier()],
            terminator: Terminator::Jump(7),
        },
        plain(Terminator::Return),
    ];
    let phis = vec![vec![]; blocks.len()];
    let graph = SsaGraph {
        graph: ControlFlowGraph { blocks },
        phis,
    };
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut allocator = BindingAllocator::new(constant::policy());
    registry
        .register_graph_constant_buffers(&mut allocator, std::slice::from_ref(&graph))
        .unwrap();
    let shader = emit(graph, registry).unwrap();
    spirv_val::validate("skeleton-loop-break", shader.words());
    // The loop's break sits one selection deeper than the loop body, not
    // under a further check of the flag.
    let module = rspirv::dr::load_words(shader.words()).unwrap();
    use rspirv::spirv::Op;
    let mut open: Vec<u32> = Vec::new();
    let mut loop_merge = None;
    let mut break_depth = None;
    for block in &module.functions[0].blocks {
        let label = block.label.as_ref().unwrap().result_id.unwrap();
        if let Some(position) = open.iter().position(|&merge| merge == label) {
            open.truncate(position);
        }
        for instruction in &block.instructions {
            match instruction.class.opcode {
                Op::LoopMerge => {
                    let merge = instruction.operands[0].unwrap_id_ref();
                    loop_merge = Some((merge, open.len()));
                }
                Op::Branch
                    if loop_merge.is_some_and(|(merge, _)| {
                        instruction.operands[0].unwrap_id_ref() == merge
                    }) =>
                {
                    break_depth = Some(open.len());
                }
                _ => {}
            }
            if matches!(instruction.class.opcode, Op::SelectionMerge | Op::LoopMerge) {
                open.push(instruction.operands[0].unwrap_id_ref());
            }
        }
    }
    let (_, loop_depth) = loop_merge.unwrap();
    assert_eq!(break_depth, Some(loop_depth + 2));
}

#[test]
fn divergent_exit_in_barrier_loop_waits_for_the_vote() {
    // `do { barrier; if (x == 0) return; } while (true); barrier; return;`
    // with `x` the invocation's id: invocation 0 exits while the others go
    // on to the loop's next barrier, so it must stay in the loop, counted as
    // exited, until every invocation has exited.
    let id = Operation {
        opcode: Opcode::LoadInput {
            builtin: rspirv::spirv::BuiltIn::LocalInvocationId,
            component: 0,
        },
        destinations: Box::new([Value::Local(0)]),
        sources: Box::new([]),
    };
    let first = Operation {
        opcode: Opcode::CompareEqual,
        destinations: Box::new([Value::Local(1)]),
        sources: Box::new([Value::Local(0), Value::Constant(0)]),
    };
    let blocks = vec![
        Block {
            operations: vec![id],
            terminator: Terminator::Jump(1),
        },
        Block {
            operations: vec![workgroup_barrier(), first],
            terminator: Terminator::Branch {
                condition: Value::Local(1),
                when_true: 2,
                when_false: 3,
            },
        },
        plain(Terminator::Return),
        plain(branch(1, 4)),
        Block {
            operations: vec![workgroup_barrier()],
            terminator: Terminator::Return,
        },
    ];
    let phis = vec![vec![]; blocks.len()];
    let shader = emit(
        SsaGraph {
            graph: ControlFlowGraph { blocks },
            phis,
        },
        ResourceRegistry::new(Stage::Compute, false, false),
    )
    .unwrap();
    spirv_val::validate("divergent-exit-vote", shader.words());
    use rspirv::spirv::Op;
    let depths = spirv_depth::depths_of(
        shader.words(),
        &[
            Op::LoopMerge,
            Op::ControlBarrier,
            Op::AtomicLoad,
            Op::AtomicIIncrement,
            Op::Return,
        ],
    );
    // The count is cleared before anything runs; each iteration starts with
    // the vote, a count read between two barriers, and the exit counts the
    // invocation instead of leaving the loop.
    assert_eq!(
        depths,
        [
            (Op::ControlBarrier, 0),
            (Op::LoopMerge, 0),
            (Op::ControlBarrier, 1),
            (Op::AtomicLoad, 1),
            (Op::ControlBarrier, 1),
            (Op::ControlBarrier, 1),
            (Op::AtomicIIncrement, 4),
            (Op::ControlBarrier, 0),
            (Op::Return, 0),
        ]
    );
}
