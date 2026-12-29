use crate::tests::common::constant_capture as constant;
use crate::tests::common::emission;
use crate::tests::common::float64_select as float64;
use crate::tests::common::native_compute as execution;
use crate::{
    BindingAllocator, Stage,
    cfg::{Block, ControlFlowGraph, Terminator},
    context::FunctionRegisters,
    ir::{self, AtomicOperation, MemorySpace, MemoryWidth, Opcode, Operation, Value},
    ssa::{Phi, SsaGraph},
};
use crate::{
    HelperFunctionManager, HostCapabilities, ResourceRegistry, legalize_global_memory, spirv,
};
use execution::*;
use jinnxd_vulkan::{Device, Instance, compute::*};
use std::sync::Arc;
const EXIT: u64 = 0xe300_0000_0007_000f;

// Vulkan links the ordinary shader library; this unit-test crate has a distinct
// Rust type identity. The capture format transfers the same host capabilities.
fn shader_host(device: &Device) -> HostCapabilities {
    serde_json::from_value(serde_json::to_value(device.capabilities().shader_host()).unwrap())
        .unwrap()
}

fn op(opcode: Opcode, destination: u32, sources: &[Value]) -> Operation {
    Operation {
        opcode,
        destinations: Box::new([Value::Local(destination)]),
        sources: sources.into(),
    }
}

fn effect(opcode: Opcode, sources: &[Value]) -> Operation {
    Operation {
        opcode,
        destinations: Box::new([]),
        sources: sources.into(),
    }
}

fn store(offset: u32, value: Value) -> Operation {
    effect(
        Opcode::StoreStorage {
            binding: 0,
            volatility: ir::Volatility::Plain,
        },
        &[Value::Constant(offset), value],
    )
}

fn graph(blocks: Vec<Block>, phis: Vec<Vec<Phi>>) -> SsaGraph {
    SsaGraph {
        graph: ControlFlowGraph { blocks },
        phis,
    }
}

fn main_registers() -> FunctionRegisters {
    FunctionRegisters {
        inputs: vec![],
        outputs: vec![],
    }
}

fn execute_ssa(
    device: Arc<Device>,
    queue: &mut jinnxd_vulkan::Queue,
    graphs: &[SsaGraph],
    registers: &[FunctionRegisters],
    initial: &[u32],
    memory: u32,
) -> Vec<u32> {
    let host = shader_host(&device);
    execute_ssa_for_host(host, device, queue, graphs, registers, initial, memory)
}

/// Translates `graphs` for `host`, which may lack capabilities `device` has.
fn execute_ssa_for_host(
    host: HostCapabilities,
    device: Arc<Device>,
    queue: &mut jinnxd_vulkan::Queue,
    graphs: &[SsaGraph],
    registers: &[FunctionRegisters],
    initial: &[u32],
    memory: u32,
) -> Vec<u32> {
    let mut allocator = BindingAllocator::new(constant::policy());
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    registry.storage_buffer(&mut allocator, 0, 0, true).unwrap();
    let capture = input(host, &[EXIT], [1; 3], memory);
    let emitted = emission::compute(graphs, registers, registry, &capture).unwrap();
    validate(emitted.words());
    assert!(host.shader_float64 || !declares_float64(emitted.words()));
    let layout = ComputeLayout::new(vec![BufferDeclaration {
        set: 1,
        binding: 0,
        kind: BufferKind::Storage,
        access: BufferAccess::ReadWrite,
        min_size: 4,
    }])
    .unwrap();
    // SAFETY: the validator accepts this SPIR-V and its only buffer matches
    // the declared layout. Emitted accesses are bounded by the bound array.
    let source = unsafe { HostComputeSource::new(emitted.words().into(), [1; 3], layout) }.unwrap();
    let mut consumer = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let bytes: Vec<_> = initial.iter().flat_map(|w| w.to_le_bytes()).collect();
    let output = consumer.create_buffer(&bytes).unwrap();
    consumer
        .try_push(dispatch(
            source,
            vec![BufferBinding {
                set: 1,
                binding: 0,
                buffer: output.clone(),
                offset: 0,
                size: output.size(),
            }],
            output,
        ))
        .unwrap();
    let result = drain(&mut consumer, queue, 1).pop().unwrap();
    consumer.shutdown(queue).unwrap();
    result
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn float_locals_keep_bits_through_select_phi_and_integer_uses() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let load = |destination, word| {
        op(
            Opcode::LoadStorage {
                binding: 0,
                volatility: crate::ir::Volatility::Plain,
            },
            destination,
            &[Value::Constant(word)],
        )
    };
    let float = |value: f32| Value::Constant(value.to_bits());
    // Words 0 and 1 are the branch and select conditions, word 2 the pattern.
    // Locals 2, 3, 4 and 5 form one class with more float uses than integer
    // ones, so it is stored as float; the pattern reaches word 3 through a
    // float select, a phi and an integer use.
    let main = graph(
        vec![
            Block {
                operations: vec![
                    load(0, 0),
                    load(1, 1),
                    load(2, 2),
                    op(Opcode::MultiplyF32, 3, &[float(2.0), float(3.0)]),
                ],
                terminator: Terminator::Branch {
                    condition: Value::Local(0),
                    when_true: 1,
                    when_false: 2,
                },
            },
            Block {
                operations: vec![op(
                    Opcode::ConditionalSelect,
                    4,
                    &[Value::Local(1), Value::Local(2), Value::Local(3)],
                )],
                terminator: Terminator::Jump(3),
            },
            Block {
                operations: vec![],
                terminator: Terminator::Jump(3),
            },
            Block {
                operations: vec![
                    op(Opcode::AddF32, 6, &[Value::Local(5), Value::Local(5)]),
                    op(
                        Opcode::BitwiseAnd,
                        7,
                        &[Value::Local(5), Value::Constant(u32::MAX)],
                    ),
                    store(3, Value::Local(7)),
                ],
                terminator: Terminator::Return,
            },
        ],
        vec![
            vec![],
            vec![],
            vec![],
            vec![Phi {
                destination: 5,
                incoming: vec![(1, Value::Local(4)), (2, Value::Local(2))],
            }],
        ],
    );
    // The class must take the float path: a float Function variable and a
    // float OpSelect.
    let mut allocator = BindingAllocator::new(constant::policy());
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    registry.storage_buffer(&mut allocator, 0, 0, true).unwrap();
    let capture = input(shader_host(&device), &[EXIT], [1; 3], 0);
    let emitted = emission::compute(
        std::slice::from_ref(&main),
        &[main_registers()],
        registry,
        &capture,
    )
    .unwrap();
    let module = rspirv::dr::load_words(emitted.words()).unwrap();
    let float_type = module
        .types_global_values
        .iter()
        .find(|i| i.class.opcode == rspirv::spirv::Op::TypeFloat)
        .and_then(|i| i.result_id)
        .unwrap();
    let float_pointers: Vec<_> = module
        .types_global_values
        .iter()
        .filter(|i| {
            i.class.opcode == rspirv::spirv::Op::TypePointer
                && i.operands[0]
                    == rspirv::dr::Operand::StorageClass(rspirv::spirv::StorageClass::Function)
                && i.operands[1] == rspirv::dr::Operand::IdRef(float_type)
        })
        .filter_map(|i| i.result_id)
        .collect();
    assert!(module.all_inst_iter().any(|i| {
        i.class.opcode == rspirv::spirv::Op::Variable
            && float_pointers.contains(&i.result_type.unwrap())
    }));
    assert!(module.all_inst_iter().any(|i| {
        i.class.opcode == rspirv::spirv::Op::Select && i.result_type == Some(float_type)
    }));
    let six = 6f32.to_bits();
    for pattern in [
        0x7f80_0001, // signaling NaN
        0xffc0_0001, // negative quiet NaN with a payload
        0x7fc0_1234, // quiet NaN with a payload
        0x0000_0001, // smallest denormal
        0x8000_0000, // negative zero
        0x0000_0003, // small integer
    ] {
        for (branch, pick, expected) in [
            (0, 0, pattern),
            (u32::MAX, u32::MAX, pattern),
            (u32::MAX, 0, six),
        ] {
            assert_eq!(
                execute_ssa(
                    device.clone(),
                    &mut queue,
                    std::slice::from_ref(&main),
                    &[main_registers()],
                    &[branch, pick, pattern, 0],
                    0
                )[3],
                expected,
                "pattern {pattern:#x}, branch {branch:#x}, select {pick:#x}"
            );
        }
    }
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn mixed_word_double_phis_keep_parallel_copy_select_values() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    assert!(device.enabled_features().shader_float64);
    let value = graph(
        vec![
            Block {
                operations: vec![
                    op(
                        Opcode::PackF64,
                        0,
                        &[Value::Constant(0), Value::Constant(0x3ff00000)],
                    ),
                    op(
                        Opcode::PackF64,
                        1,
                        &[Value::Constant(0), Value::Constant(0x40000000)],
                    ),
                ],
                terminator: Terminator::Jump(1),
            },
            Block {
                operations: vec![op(
                    Opcode::Subtract,
                    6,
                    &[Value::Local(5), Value::Constant(1)],
                )],
                terminator: Terminator::Branch {
                    condition: Value::Local(6),
                    when_true: 1,
                    when_false: 2,
                },
            },
            Block {
                operations: vec![
                    op(Opcode::Copy, 7, &[Value::Local(3)]),
                    op(
                        Opcode::ConditionalSelect,
                        8,
                        &[Value::Constant(1), Value::Local(7), Value::Local(4)],
                    ),
                    op(Opcode::UnpackF64Low, 9, &[Value::Local(8)]),
                    op(Opcode::UnpackF64High, 10, &[Value::Local(8)]),
                    op(Opcode::UnpackF64Low, 11, &[Value::Local(4)]),
                    op(Opcode::UnpackF64High, 12, &[Value::Local(4)]),
                    store(0, Value::Local(9)),
                    store(1, Value::Local(10)),
                    store(2, Value::Local(11)),
                    store(3, Value::Local(12)),
                    store(4, Value::Local(6)),
                ],
                terminator: Terminator::Return,
            },
        ],
        vec![
            vec![],
            vec![
                Phi {
                    destination: 3,
                    incoming: vec![(0, Value::Local(0)), (1, Value::Local(4))],
                },
                Phi {
                    destination: 4,
                    incoming: vec![(0, Value::Local(1)), (1, Value::Local(3))],
                },
                Phi {
                    destination: 5,
                    incoming: vec![(0, Value::Constant(2)), (1, Value::Local(6))],
                },
            ],
            vec![],
        ],
    );
    assert_eq!(
        execute_ssa(
            device,
            &mut queue,
            &[value],
            &[main_registers()],
            &[99; 5],
            0
        ),
        [0, 0x40000000, 0, 0x3ff00000, 0]
    );
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn static_double_and_word_selects_use_full_word_truth() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    assert!(device.enabled_features().shader_float64);
    for native in [true, false] {
        let host = HostCapabilities {
            shader_float64: native,
            ..shader_host(&device)
        };
        for (name, graph, expected) in float64::static_select_cases() {
            assert_eq!(
                execute_ssa_for_host(
                    host,
                    device.clone(),
                    &mut queue,
                    &[graph],
                    &[main_registers()],
                    &[99; 4],
                    0
                ),
                [expected[0], expected[1], expected[2], 99],
                "{name}, native={native}"
            );
        }
    }
    drop((queue, device));
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn diamond_and_parallel_loop_phis_preserve_edge_values() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    for branch in [0, u32::MAX] {
        let witness = graph(
            vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: Value::Constant(branch),
                        when_true: 1,
                        when_false: 2,
                    },
                },
                Block {
                    operations: vec![op(Opcode::Copy, 0, &[Value::Constant(11)])],
                    terminator: Terminator::Jump(3),
                },
                Block {
                    operations: vec![op(Opcode::Copy, 1, &[Value::Constant(22)])],
                    terminator: Terminator::Jump(3),
                },
                Block {
                    operations: vec![store(0, Value::Local(2))],
                    terminator: Terminator::Return,
                },
            ],
            vec![
                vec![],
                vec![],
                vec![],
                vec![Phi {
                    destination: 2,
                    incoming: vec![(1, Value::Local(0)), (2, Value::Local(1))],
                }],
            ],
        );
        assert_eq!(
            execute_ssa(
                device.clone(),
                &mut queue,
                &[witness],
                &[main_registers()],
                &[99],
                0
            ),
            [if branch == 0 { 22 } else { 11 }]
        );
    }
    let witness = graph(
        vec![
            Block {
                operations: vec![],
                terminator: Terminator::Jump(1),
            },
            Block {
                operations: vec![op(
                    Opcode::CompareLessU32,
                    3,
                    &[Value::Local(2), Value::Constant(3)],
                )],
                terminator: Terminator::Branch {
                    condition: Value::Local(3),
                    when_true: 2,
                    when_false: 3,
                },
            },
            Block {
                operations: vec![op(Opcode::Add, 4, &[Value::Local(2), Value::Constant(1)])],
                terminator: Terminator::Jump(1),
            },
            Block {
                operations: vec![
                    store(0, Value::Local(0)),
                    store(1, Value::Local(1)),
                    store(2, Value::Local(2)),
                ],
                terminator: Terminator::Return,
            },
        ],
        vec![
            vec![],
            vec![
                Phi {
                    destination: 0,
                    incoming: vec![(0, Value::Constant(10)), (2, Value::Local(1))],
                },
                Phi {
                    destination: 1,
                    incoming: vec![(0, Value::Constant(20)), (2, Value::Local(0))],
                },
                Phi {
                    destination: 2,
                    incoming: vec![(0, Value::Constant(0)), (2, Value::Local(4))],
                },
            ],
            vec![],
            vec![],
        ],
    );
    for (trip, expected) in [(0, [10, 20, 0]), (1, [20, 10, 1]), (3, [20, 10, 3])] {
        let mut witness = witness.clone();
        witness.graph.blocks[1].operations[0].sources[1] = Value::Constant(trip);
        assert_eq!(
            execute_ssa(
                device.clone(),
                &mut queue,
                &[witness],
                &[main_registers()],
                &[99; 3],
                0
            ),
            expected
        );
    }
    // A one-block do-while executes once even when its limit is zero. The
    // selected self-edge swaps phis; one helper call counts each iteration.
    for (trip, expected) in [
        (0, [10, 20, 1]),
        (1, [10, 20, 1]),
        (2, [20, 10, 2]),
        (3, [10, 20, 3]),
    ] {
        for reversed in [false, true] {
            let mut self_loop = witness.clone();
            self_loop.graph.blocks[0].operations.push(effect(
                Opcode::StoreMemory {
                    space: MemorySpace::Shared,
                    width: MemoryWidth::Word,
                },
                &[Value::Constant(0), Value::Constant(0)],
            ));
            self_loop.graph.blocks[1].operations.insert(
                0,
                op(Opcode::Add, 4, &[Value::Local(2), Value::Constant(1)]),
            );
            self_loop.graph.blocks[1].operations[1].sources =
                Box::new([Value::Local(4), Value::Constant(trip)]);
            if reversed {
                self_loop.graph.blocks[1].operations.push(op(
                    Opcode::BitwiseNot,
                    5,
                    &[Value::Local(3)],
                ));
            }
            self_loop.graph.blocks[1]
                .operations
                .push(op(Opcode::Call(1), 7, &[]));
            self_loop.graph.blocks[1].terminator = Terminator::Branch {
                condition: Value::Local(if reversed { 5 } else { 3 }),
                when_true: if reversed { 2 } else { 1 },
                when_false: if reversed { 1 } else { 2 },
            };
            self_loop.graph.blocks[2] = self_loop.graph.blocks[3].clone();
            self_loop.graph.blocks[2].operations[2] = store(2, Value::Local(6));
            self_loop.graph.blocks[2].operations.extend([
                op(
                    Opcode::LoadMemory {
                        space: MemorySpace::Shared,
                    },
                    8,
                    &[Value::Constant(0)],
                ),
                store(3, Value::Local(7)),
                store(4, Value::Local(8)),
            ]);
            self_loop.graph.blocks.pop();
            self_loop.phis.pop();
            self_loop.phis[2].push(Phi {
                destination: 6,
                incoming: vec![(1, Value::Local(4))],
            });
            for phi in &mut self_loop.phis[1] {
                phi.incoming[1].0 = 1;
            }
            let helper = graph(
                vec![Block {
                    operations: vec![
                        op(
                            Opcode::AtomicMemory {
                                space: MemorySpace::Shared,
                                operation: AtomicOperation::Add,
                                scope: rspirv::spirv::Scope::Workgroup,
                                semantics: rspirv::spirv::MemorySemantics::empty(),
                            },
                            0,
                            &[Value::Constant(0), Value::Constant(1)],
                        ),
                        Operation {
                            opcode: Opcode::Copy,
                            destinations: Box::new([Value::Argument(0)]),
                            sources: Box::new([Value::Local(0)]),
                        },
                    ],
                    terminator: Terminator::Return,
                }],
                vec![vec![]],
            );
            let expected = [
                expected[0],
                expected[1],
                expected[2],
                expected[2] - 1,
                expected[2],
            ];
            assert_eq!(
                execute_ssa(
                    device.clone(),
                    &mut queue,
                    &[self_loop, helper],
                    &[
                        main_registers(),
                        FunctionRegisters {
                            inputs: vec![],
                            outputs: vec![ir::Register::Gpr(0)]
                        }
                    ],
                    &[99; 5],
                    4
                ),
                expected,
                "self-loop trip{trip} reversed{reversed}"
            );
        }
    }
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn goto_eliminated_joins_and_loops_preserve_phi_values() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let branch = |condition, when_true, when_false| Terminator::Branch {
        condition,
        when_true,
        when_false,
    };
    // if (c0) goto join; if (!c1) { if (c2) goto join; } x = 30; join:
    // the third branch leaves the if the second one opens.
    for conditions in 0..8u32 {
        let flag = |bit: u32| {
            Value::Constant(if conditions & (1 << bit) != 0 {
                u32::MAX
            } else {
                0
            })
        };
        let join = graph(
            vec![
                Block {
                    operations: vec![],
                    terminator: branch(flag(0), 4, 1),
                },
                Block {
                    operations: vec![],
                    terminator: branch(flag(1), 3, 2),
                },
                Block {
                    operations: vec![],
                    terminator: branch(flag(2), 4, 3),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Jump(4),
                },
                Block {
                    operations: vec![store(0, Value::Local(0))],
                    terminator: Terminator::Return,
                },
            ],
            vec![
                vec![],
                vec![],
                vec![],
                vec![],
                vec![Phi {
                    destination: 0,
                    incoming: vec![
                        (0, Value::Constant(10)),
                        (2, Value::Constant(20)),
                        (3, Value::Constant(30)),
                    ],
                }],
            ],
        );

        let expected = match conditions {
            c if c & 1 != 0 => 10,
            c if c & 2 == 0 && c & 4 != 0 => 20,
            _ => 30,
        };
        assert_eq!(
            execute_ssa(
                device.clone(),
                &mut queue,
                &[join],
                &[main_registers()],
                &[99],
                0
            ),
            [expected],
            "conditions {conditions:03b}"
        );
    }
    // if (!c0) { if (c1) goto inner; } if (!c3) { v = 200; inner: r = v; }
    // The goto enters an if that opens after it; structuring must preserve
    // the incoming condition.
    for conditions in 0..8u32 {
        let flag = |bit: u32| {
            Value::Constant(if conditions & (1 << bit) != 0 {
                u32::MAX
            } else {
                0
            })
        };
        let inward = graph(
            vec![
                Block {
                    operations: vec![],
                    terminator: branch(flag(0), 3, 1),
                },
                Block {
                    operations: vec![],
                    terminator: branch(flag(1), 5, 2),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Jump(3),
                },
                Block {
                    operations: vec![],
                    terminator: branch(flag(2), 6, 4),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Jump(5),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Jump(6),
                },
                Block {
                    operations: vec![store(0, Value::Local(1))],
                    terminator: Terminator::Return,
                },
            ],
            vec![
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![Phi {
                    destination: 0,
                    incoming: vec![(1, Value::Constant(100)), (4, Value::Constant(200))],
                }],
                vec![Phi {
                    destination: 1,
                    incoming: vec![(3, Value::Constant(1)), (5, Value::Local(0))],
                }],
            ],
        );

        let expected = match conditions {
            c if c & 1 == 0 && c & 2 != 0 => 100,
            c if c & 4 != 0 => 1,
            _ => 200,
        };
        assert_eq!(
            execute_ssa(
                device.clone(),
                &mut queue,
                &[inward],
                &[main_registers()],
                &[99],
                0
            ),
            [expected],
            "inward conditions {conditions:03b}"
        );
    }
    // do { i += 1; if (i is even) s += 100; if (i >= limit) break; swap(a, b); }
    // The header's branch stays in the loop, and the loop is left from its
    // middle; a and b swap through parallel phis on the back edge.
    let looped = |limit| {
        graph(
            vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Jump(1),
                },
                Block {
                    operations: vec![
                        op(Opcode::Add, 4, &[Value::Local(0), Value::Constant(1)]),
                        op(
                            Opcode::BitwiseAnd,
                            5,
                            &[Value::Local(4), Value::Constant(1)],
                        ),
                    ],
                    terminator: branch(Value::Local(5), 3, 2),
                },
                Block {
                    operations: vec![op(Opcode::Add, 6, &[Value::Local(3), Value::Constant(100)])],
                    terminator: Terminator::Jump(3),
                },
                Block {
                    operations: vec![op(
                        Opcode::CompareLessU32,
                        8,
                        &[Value::Local(4), Value::Constant(limit)],
                    )],
                    terminator: branch(Value::Local(8), 4, 5),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Jump(1),
                },
                Block {
                    operations: vec![
                        store(0, Value::Local(4)),
                        store(1, Value::Local(1)),
                        store(2, Value::Local(2)),
                        store(3, Value::Local(7)),
                    ],
                    terminator: Terminator::Return,
                },
            ],
            vec![
                vec![],
                vec![
                    Phi {
                        destination: 0,
                        incoming: vec![(0, Value::Constant(0)), (4, Value::Local(4))],
                    },
                    Phi {
                        destination: 1,
                        incoming: vec![(0, Value::Constant(10)), (4, Value::Local(2))],
                    },
                    Phi {
                        destination: 2,
                        incoming: vec![(0, Value::Constant(20)), (4, Value::Local(1))],
                    },
                    Phi {
                        destination: 3,
                        incoming: vec![(0, Value::Constant(0)), (4, Value::Local(7))],
                    },
                ],
                vec![],
                vec![Phi {
                    destination: 7,
                    incoming: vec![(1, Value::Local(3)), (2, Value::Local(6))],
                }],
                vec![],
                vec![],
            ],
        )
    };
    for (limit, expected) in [
        (0, [1, 10, 20, 0]),
        (1, [1, 10, 20, 0]),
        (2, [2, 20, 10, 100]),
        (5, [5, 10, 20, 200]),
    ] {
        assert_eq!(
            execute_ssa(
                device.clone(),
                &mut queue,
                &[looped(limit)],
                &[main_registers()],
                &[99; 4],
                0
            ),
            expected,
            "limit {limit}"
        );
    }
    // do { i += 1; if (i is even) { s += 100; if (i < limit) continue; break; }
    // if (i < limit) { swap(a, b); continue; } break; } — two back edges into
    // one header: the later one closes the do-while, the other is a continue.
    // A conditional branch falls through to the next block, so the even
    // path's break is a block of its own.
    let two_back_edges = |limit| {
        graph(
            vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Jump(1),
                },
                Block {
                    operations: vec![
                        op(Opcode::Add, 4, &[Value::Local(0), Value::Constant(1)]),
                        op(
                            Opcode::BitwiseAnd,
                            5,
                            &[Value::Local(4), Value::Constant(1)],
                        ),
                    ],
                    terminator: branch(Value::Local(5), 4, 2),
                },
                Block {
                    operations: vec![
                        op(Opcode::Add, 6, &[Value::Local(3), Value::Constant(100)]),
                        op(
                            Opcode::CompareLessU32,
                            7,
                            &[Value::Local(4), Value::Constant(limit)],
                        ),
                    ],
                    terminator: branch(Value::Local(7), 1, 3),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Jump(5),
                },
                Block {
                    operations: vec![op(
                        Opcode::CompareLessU32,
                        8,
                        &[Value::Local(4), Value::Constant(limit)],
                    )],
                    terminator: branch(Value::Local(8), 1, 5),
                },
                Block {
                    operations: vec![
                        store(0, Value::Local(4)),
                        store(1, Value::Local(1)),
                        store(2, Value::Local(2)),
                        store(3, Value::Local(3)),
                    ],
                    terminator: Terminator::Return,
                },
            ],
            vec![
                vec![],
                vec![
                    Phi {
                        destination: 0,
                        incoming: vec![
                            (0, Value::Constant(0)),
                            (2, Value::Local(4)),
                            (4, Value::Local(4)),
                        ],
                    },
                    Phi {
                        destination: 1,
                        incoming: vec![
                            (0, Value::Constant(10)),
                            (2, Value::Local(1)),
                            (4, Value::Local(2)),
                        ],
                    },
                    Phi {
                        destination: 2,
                        incoming: vec![
                            (0, Value::Constant(20)),
                            (2, Value::Local(2)),
                            (4, Value::Local(1)),
                        ],
                    },
                    Phi {
                        destination: 3,
                        incoming: vec![
                            (0, Value::Constant(0)),
                            (2, Value::Local(6)),
                            (4, Value::Local(3)),
                        ],
                    },
                ],
                vec![],
                vec![],
                vec![],
                vec![],
            ],
        )
    };
    for (limit, expected) in [
        (0, [1, 10, 20, 0]),
        (1, [1, 10, 20, 0]),
        (2, [2, 20, 10, 0]),
        (3, [3, 20, 10, 100]),
        (5, [5, 10, 20, 200]),
    ] {
        assert_eq!(
            execute_ssa(
                device.clone(),
                &mut queue,
                &[two_back_edges(limit)],
                &[main_registers()],
                &[99; 4],
                0
            ),
            expected,
            "two back edges, limit {limit}"
        );
    }
    // A loop entered at either block: c0 jumps to the second block (n2 = 0),
    // otherwise the first runs (m = n1 + 1). The second branches back to the
    // first while n2 < limit; the backward goto reaches into the if that
    // skips the first block.
    for c0 in [false, true] {
        for limit in [0, 1, 3] {
            let lifted = graph(
                vec![
                    Block {
                        operations: vec![],
                        terminator: branch(Value::Constant(if c0 { u32::MAX } else { 0 }), 2, 1),
                    },
                    Block {
                        operations: vec![op(
                            Opcode::Add,
                            1,
                            &[Value::Local(0), Value::Constant(1)],
                        )],
                        terminator: Terminator::Jump(2),
                    },
                    Block {
                        operations: vec![op(
                            Opcode::CompareLessU32,
                            3,
                            &[Value::Local(2), Value::Constant(limit)],
                        )],
                        terminator: branch(Value::Local(3), 1, 3),
                    },
                    Block {
                        operations: vec![store(0, Value::Local(2))],
                        terminator: Terminator::Return,
                    },
                ],
                vec![
                    vec![],
                    vec![Phi {
                        destination: 0,
                        incoming: vec![(0, Value::Constant(0)), (2, Value::Local(2))],
                    }],
                    vec![Phi {
                        destination: 2,
                        incoming: vec![(0, Value::Constant(0)), (1, Value::Local(1))],
                    }],
                    vec![],
                ],
            );

            let expected = if c0 { limit } else { limit.max(1) };
            assert_eq!(
                execute_ssa(
                    device.clone(),
                    &mut queue,
                    &[lifted],
                    &[main_registers()],
                    &[99],
                    0
                ),
                [expected],
                "lifted loop, c0 {c0}, limit {limit}"
            );
        }
    }
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn parallel_subword_writes_keep_storage_and_shared_neighbours() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let barrier = || {
        effect(
            Opcode::Synchronize {
                execution_scope: Some(rspirv::spirv::Scope::Workgroup),
                memory_scope: rspirv::spirv::Scope::Workgroup,
                semantics: rspirv::spirv::MemorySemantics::ACQUIRE_RELEASE
                    | rspirv::spirv::MemorySemantics::WORKGROUP_MEMORY,
            },
            &[],
        )
    };
    let mut witness = graph(
        vec![
            Block {
                operations: vec![
                    op(
                        Opcode::LoadInput {
                            builtin: rspirv::spirv::BuiltIn::LocalInvocationId,
                            component: 0,
                        },
                        0,
                        &[],
                    ),
                    op(
                        Opcode::CompareEqual,
                        1,
                        &[Value::Local(0), Value::Constant(0)],
                    ),
                ],
                terminator: Terminator::Branch {
                    condition: Value::Local(1),
                    when_true: 1,
                    when_false: 2,
                },
            },
            Block {
                operations: (0..4)
                    .map(|word| {
                        effect(
                            Opcode::StoreMemory {
                                space: MemorySpace::Shared,
                                width: MemoryWidth::Word,
                            },
                            &[Value::Constant(word), Value::Constant(0xa5a5a5a5)],
                        )
                    })
                    .collect(),
                terminator: Terminator::Jump(2),
            },
            Block {
                operations: vec![
                    barrier(),
                    op(Opcode::Add, 2, &[Value::Local(0), Value::Constant(1)]),
                    op(
                        Opcode::Multiply,
                        3,
                        &[Value::Local(2), Value::Constant(0x11)],
                    ),
                    op(
                        Opcode::Multiply,
                        4,
                        &[Value::Local(2), Value::Constant(0x1111)],
                    ),
                    op(Opcode::Multiply, 5, &[Value::Local(0), Value::Constant(2)]),
                    op(Opcode::Add, 6, &[Value::Local(5), Value::Constant(4)]),
                    op(
                        Opcode::Add,
                        7,
                        &[Value::ConstantBuffer { slot: 0, word: 0 }, Value::Local(0)],
                    ),
                    op(
                        Opcode::Add,
                        8,
                        &[Value::ConstantBuffer { slot: 0, word: 0 }, Value::Local(6)],
                    ),
                    effect(
                        Opcode::StoreGlobal {
                            width: MemoryWidth::Byte,
                            volatility: ir::Volatility::Plain,
                            words: 1,
                        },
                        &[
                            Value::Local(7),
                            Value::ConstantBuffer { slot: 0, word: 1 },
                            Value::Local(3),
                        ],
                    ),
                    effect(
                        Opcode::StoreGlobal {
                            width: MemoryWidth::Half,
                            volatility: ir::Volatility::Plain,
                            words: 1,
                        },
                        &[
                            Value::Local(8),
                            Value::ConstantBuffer { slot: 0, word: 1 },
                            Value::Local(4),
                        ],
                    ),
                    effect(
                        Opcode::StoreMemory {
                            space: MemorySpace::Shared,
                            width: MemoryWidth::Byte,
                        },
                        &[Value::Local(0), Value::Local(3)],
                    ),
                    effect(
                        Opcode::StoreMemory {
                            space: MemorySpace::Shared,
                            width: MemoryWidth::Half,
                        },
                        &[Value::Local(6), Value::Local(4)],
                    ),
                    barrier(),
                ],
                terminator: Terminator::Branch {
                    condition: Value::Local(1),
                    when_true: 3,
                    when_false: 4,
                },
            },
            Block {
                operations: (0..4)
                    .flat_map(|word| {
                        [
                            op(
                                Opcode::LoadMemory {
                                    space: MemorySpace::Shared,
                                },
                                9 + word,
                                &[Value::Constant(word)],
                            ),
                            effect(
                                Opcode::StoreStorage {
                                    binding: 0,
                                    volatility: ir::Volatility::Plain,
                                },
                                &[Value::Constant(4 + word), Value::Local(9 + word)],
                            ),
                        ]
                    })
                    .collect(),
                terminator: Terminator::Return,
            },
            Block {
                operations: Vec::new(),
                terminator: Terminator::Return,
            },
        ],
        vec![vec![]; 5],
    );
    let capture = input(shader_host(&device), &[EXIT], [4, 1, 1], 16);
    let mut allocator = BindingAllocator::new(constant::policy());
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut helpers =
        HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
    legalize_global_memory(
        &mut witness,
        &mut registry,
        &mut allocator,
        &constant::resources(1),
        capture.host(),
        crate::AddressTranslation::Tables,
        &mut helpers,
        crate::ShaderIsa::Maxwell,
    )
    .unwrap();
    registry
        .register_graph_constant_buffers(&mut allocator, std::slice::from_ref(&witness))
        .unwrap();
    let program = helpers
        .finish(vec![witness], vec![main_registers()], capture.host())
        .unwrap();
    let emitted = spirv::prepare_compute_program(
        program,
        registry,
        &capture,
        crate::ampere::SubgroupWidth::Reported,
        crate::stage_program::FloatModel::Host,
    )
    .and_then(|p| p.generate())
    .unwrap();
    validate(emitted.words());
    let layout = ComputeLayout::new(vec![
        BufferDeclaration {
            set: 0,
            binding: 0,
            kind: BufferKind::Uniform,
            access: BufferAccess::Read,
            min_size: 65_536,
        },
        BufferDeclaration {
            set: 1,
            binding: 0,
            kind: BufferKind::Storage,
            access: BufferAccess::ReadWrite,
            min_size: 32,
        },
    ])
    .unwrap();
    // SAFETY: validated maintained SPIR-V uses exactly the declared uniform and
    // storage buffers, with bounded byte/halfword writes and word reads/stores.
    let source =
        unsafe { HostComputeSource::new(emitted.words().into(), [4, 1, 1], layout) }.unwrap();
    let mut consumer = ComputeConsumer::new(device, CompileLimits::default()).unwrap();
    let mut cb = vec![0u8; 65_536];
    cb[..4].copy_from_slice(&0x1000u32.to_le_bytes());
    cb[8..12].copy_from_slice(&32u32.to_le_bytes());
    let cb = consumer.create_buffer(&cb).unwrap();
    for _ in 0..32 {
        let mut initial = vec![0u8; 32];
        initial[12..16].copy_from_slice(&0x5a5a5a5au32.to_le_bytes());
        let output = consumer.create_buffer(&initial).unwrap();
        consumer
            .try_push(dispatch(
                source.clone(),
                vec![
                    BufferBinding {
                        set: 0,
                        binding: 0,
                        buffer: cb.clone(),
                        offset: 0,
                        size: 65_536,
                    },
                    BufferBinding {
                        set: 1,
                        binding: 0,
                        buffer: output.clone(),
                        offset: 0,
                        size: 32,
                    },
                ],
                output,
            ))
            .unwrap();
    }
    for output in drain(&mut consumer, &mut queue, 32) {
        assert_eq!(
            output,
            [
                0x44332211, 0x22221111, 0x44443333, 0x5a5a5a5a, 0x44332211, 0x22221111, 0x44443333,
                0xa5a5a5a5,
            ]
        );
    }
    consumer.shutdown(&mut queue).unwrap();
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn nested_merges_and_loop_latch_exits_preserve_values() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    for (outer, inner, expected) in [(0, 0, 33), (1, 0, 22), (1, 1, 11)] {
        let witness = graph(
            vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: Value::Constant(outer),
                        when_true: 1,
                        when_false: 4,
                    },
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: Value::Constant(inner),
                        when_true: 2,
                        when_false: 3,
                    },
                },
                Block {
                    operations: vec![op(Opcode::Copy, 0, &[Value::Constant(11)])],
                    terminator: Terminator::Jump(5),
                },
                Block {
                    operations: vec![op(Opcode::Copy, 1, &[Value::Constant(22)])],
                    terminator: Terminator::Jump(5),
                },
                Block {
                    operations: vec![op(Opcode::Copy, 2, &[Value::Constant(33)])],
                    terminator: Terminator::Jump(5),
                },
                Block {
                    operations: vec![store(0, Value::Local(3))],
                    terminator: Terminator::Return,
                },
            ],
            vec![
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![Phi {
                    destination: 3,
                    incoming: vec![
                        (2, Value::Local(0)),
                        (3, Value::Local(1)),
                        (4, Value::Local(2)),
                    ],
                }],
            ],
        );
        assert_eq!(
            execute_ssa(
                device.clone(),
                &mut queue,
                &[witness],
                &[main_registers()],
                &[99],
                0
            ),
            [expected]
        );
    }
    for (trip, expected) in [(0, [1, 0]), (3, [3, 2])] {
        let witness = graph(
            vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Jump(1),
                },
                Block {
                    operations: vec![op(Opcode::Add, 1, &[Value::Local(0), Value::Constant(1)])],
                    terminator: Terminator::Jump(2),
                },
                Block {
                    operations: vec![op(
                        Opcode::CompareLessU32,
                        2,
                        &[Value::Local(1), Value::Constant(trip)],
                    )],
                    terminator: Terminator::Branch {
                        condition: Value::Local(2),
                        when_true: 1,
                        when_false: 3,
                    },
                },
                Block {
                    operations: vec![store(0, Value::Local(1)), store(1, Value::Local(0))],
                    terminator: Terminator::Return,
                },
            ],
            vec![
                vec![],
                vec![Phi {
                    destination: 0,
                    incoming: vec![(0, Value::Constant(0)), (2, Value::Local(1))],
                }],
                vec![],
                vec![],
            ],
        );
        assert_eq!(
            execute_ssa(
                device.clone(),
                &mut queue,
                &[witness],
                &[main_registers()],
                &[99; 2],
                0
            ),
            expected
        );
    }
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn else_holding_only_an_if_runs_its_branch() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    // if (c0) { r = 10; } else if (c1) { r = 20; }
    // The jump out of the first branch becomes an else holding only the second if.
    // Catches an else whose if is never evaluated, which skips c1's branch.
    for (first, second, expected) in [(true, false, 10), (false, true, 20), (false, false, 99)] {
        let truth = |taken: bool| Value::Constant(if taken { u32::MAX } else { 0 });
        let chain = graph(
            vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: truth(first),
                        when_true: 1,
                        when_false: 2,
                    },
                },
                Block {
                    operations: vec![store(0, Value::Constant(10))],
                    terminator: Terminator::Jump(4),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: truth(second),
                        when_true: 3,
                        when_false: 4,
                    },
                },
                Block {
                    operations: vec![store(0, Value::Constant(20))],
                    terminator: Terminator::Jump(4),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Return,
                },
            ],
            vec![vec![]; 5],
        );
        assert_eq!(
            execute_ssa(
                device.clone(),
                &mut queue,
                &[chain],
                &[main_registers()],
                &[99],
                0
            ),
            [expected],
            "c0 {first}, c1 {second}"
        );
    }
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}

#[test]
#[ignore = "requires native shader objects, Vulkan validation and SPIRV_VAL"]
fn trailing_goto_to_nested_label_runs_without_fake_loop() {
    let instance = Instance::new(&[], true).unwrap();
    let log = instance.validation_log();
    let (device, mut queue) = Device::headless(&instance).unwrap();
    let truth = |taken: bool| Value::Constant(if taken { u32::MAX } else { 0 });
    for (c0, c1, c2, c3, expected) in [
        (false, false, false, false, [10, 30]),
        (false, true, true, true, [20, 99]),
        (false, true, false, false, [20, 30]),
        (true, false, true, false, [99, 99]),
        (true, false, false, false, [20, 30]),
        (true, false, false, true, [20, 99]),
    ] {
        let cfg = graph(
            vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: truth(c0),
                        when_true: 3,
                        when_false: 1,
                    },
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: truth(c1),
                        when_true: 4,
                        when_false: 2,
                    },
                },
                Block {
                    operations: vec![store(0, Value::Constant(10))],
                    terminator: Terminator::Jump(5),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: truth(c2),
                        when_true: 6,
                        when_false: 4,
                    },
                },
                Block {
                    operations: vec![store(0, Value::Constant(20))],
                    terminator: Terminator::Branch {
                        condition: truth(c3),
                        when_true: 6,
                        when_false: 5,
                    },
                },
                Block {
                    operations: vec![store(1, Value::Constant(30))],
                    terminator: Terminator::Jump(6),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Return,
                },
            ],
            vec![vec![]; 7],
        );
        let mut allocator = BindingAllocator::new(constant::policy());
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        registry.storage_buffer(&mut allocator, 0, 0, true).unwrap();
        let capture = input(shader_host(&device), &[EXIT], [1; 3], 0);
        let emitted = emission::compute(
            std::slice::from_ref(&cfg),
            &[main_registers()],
            registry,
            &capture,
        )
        .unwrap();
        let module = rspirv::dr::load_words(emitted.words()).unwrap();
        let loops = module
            .all_inst_iter()
            .filter(|inst| inst.class.opcode == rspirv::spirv::Op::LoopMerge)
            .count();
        assert_eq!(loops, 0, "acyclic forward gotos produced loop merges");
        assert_eq!(
            execute_ssa(
                device.clone(),
                &mut queue,
                &[cfg],
                &[main_registers()],
                &[99, 99],
                0
            ),
            expected,
            "c0={c0} c1={c1} c2={c2} c3={c3}"
        );
    }
    assert!(log.messages().is_empty(), "{:?}", log.messages());
}
