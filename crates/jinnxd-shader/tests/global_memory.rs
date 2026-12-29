use super::lower_instruction;
use crate::tests::common::constant_capture as constant;
use crate::tests::common::emission;
use crate::tests::common::program;
use crate::tests::common::recorded;
use crate::tests::common::scalar;
use crate::tests::common::system_capture as capture;

use crate::{
    BindingAllocator, CompilationInput, CompileOptions, GlobalMemoryError, HelperFunctionManager,
    InputTopology, ResourceCapture, ResourceRegistry, Stage, TransformFeedback,
    cfg::{Block, ControlFlowGraph, Terminator},
    ir::{
        Guard, InstructionBody, MemoryLoadType, MemoryWidth, Opcode, Operation, Value, Volatility,
    },
    legalize_global_memory,
    maxwell::*,
    ssa::{Phi, SsaGraph},
};
use serde_json::Value as Json;
use std::collections::BTreeSet;

fn word(
    encoding: Encoding,
    size: u64,
    destination: u64,
    address: u64,
    offset: u32,
    extended: bool,
) -> u64 {
    let generic = matches!(encoding, Encoding::Ld | Encoding::St);
    let prefix = match encoding {
        Encoding::Ld => 0x2000,
        Encoding::St => 0x2800,
        Encoding::Ldg => 0x3bb4,
        Encoding::Stg => 0x3bb6,
        _ => unreachable!(),
    };
    (prefix << 50)
        | (size << if generic { 53 } else { 48 })
        | destination
        | (address << 8)
        | (7 << 16)
        | ((u64::from(offset) & if generic { 0xffff_ffff } else { 0xff_ffff }) << 20)
        | (u64::from(extended) << if generic { 52 } else { 45 })
}

#[test]
fn global_and_generic_memory_admit_all_access_sizes() {
    for encoding in [Encoding::Ld, Encoding::St, Encoding::Ldg, Encoding::Stg] {
        for size in 0..8 {
            let instruction = identify(8, word(encoding, size, 6, 2, u32::MAX, true));
            assert_eq!(instruction.encoding, encoding);
            assert!(
                lower_instruction(instruction).is_ok(),
                "{encoding:?}, size {size}"
            );
        }
    }
}

#[test]
fn global_vector_loads_snapshot_addresses_and_wrap_low_words() {
    for encoding in [Encoding::Ld, Encoding::Ldg] {
        let body = lower_instruction(identify(8, word(encoding, 7, 2, 2, 0, true))).unwrap();
        let mut state = [0x5555_aaaa; 266];
        state[2] = 0xffff_fffc;
        state[3] = 2;
        let mut expected = state;
        expected[2..6].copy_from_slice(&[41, 42, 43, 44]);
        let mut addresses = Vec::new();
        scalar::evaluate_with_memory(&body, &mut state, |opcode, inputs| {
            assert_eq!(
                opcode,
                Opcode::LoadGlobal {
                    data_type: MemoryLoadType::Word,
                    volatility: Volatility::Plain,
                    words: 1,
                }
            );
            addresses.push(inputs.to_vec());
            40 + addresses.len() as u32
        });
        assert_eq!(
            addresses,
            [vec![0xffff_fffc, 2], vec![0, 2], vec![4, 2], vec![8, 2]]
        );
        assert_eq!(state, expected);
    }
}

#[test]
fn global_offsets_sign_extend_into_high_address_words() {
    for (base, high, offset, expected) in [
        (7, 5, u32::MAX, [6, 5]),
        (0, 5, u32::MAX, [u32::MAX, 4]),
        (u32::MAX, 5, 1, [0, 6]),
        (7, 5, 0x8000_0000, [0x8000_0007, 4]),
    ] {
        let body =
            lower_instruction(identify(8, word(Encoding::Ld, 4, 6, 2, offset, true))).unwrap();
        let mut state = [0x5555_aaaa; 266];
        state[2] = base;
        state[3] = high;
        scalar::evaluate_with_memory(&body, &mut state, |_, inputs| {
            assert_eq!(inputs, expected);
            19
        });
        assert_eq!(state[6], 19);
    }
}

#[test]
fn raw_gpr255_global_bases_are_rejected() {
    for encoding in [Encoding::Ld, Encoding::Ldg, Encoding::St, Encoding::Stg] {
        let instruction = identify(8, word(encoding, 4, 6, 255, 0, true));
        assert!(lower_instruction(instruction).is_err());
        assert!(
            lower_instruction(identify(8, instruction.word | (1 << 19)))
                .unwrap()
                .operations
                .is_empty()
        );
    }
    let body = lower_instruction(identify(8, word(Encoding::Stg, 7, 6, 255, 0, true))).unwrap();
    assert_eq!(body.warnings, ["Invalid store size: 7."]);
}

#[test]
fn global_stores_repeat_rz_data_and_admit_generic_ub128() {
    for encoding in [Encoding::St, Encoding::Stg] {
        let size = if encoding == Encoding::St { 7 } else { 6 };
        let body = lower_instruction(identify(8, word(encoding, size, 253, 2, 0, false))).unwrap();
        let mut state = [0x5555_aaaa; 266];
        state[2] = 8;
        state[253] = 61;
        state[254] = 62;
        let expected = state;
        let mut writes = Vec::new();
        scalar::evaluate_with_memory(&body, &mut state, |opcode, inputs| {
            assert_eq!(
                opcode,
                Opcode::StoreGlobal {
                    width: MemoryWidth::Word,
                    volatility: Volatility::Plain,
                    words: 1,
                }
            );
            writes.push(inputs.to_vec());
            0
        });
        assert_eq!(
            writes,
            [
                vec![8, 0, 61],
                vec![12, 0, 62],
                vec![16, 0, 61],
                vec![20, 0, 61]
            ]
        );
        assert_eq!(state, expected);
    }
    let body = lower_instruction(identify(8, word(Encoding::Stg, 7, 6, 2, 0, true))).unwrap();
    assert_eq!(body.warnings, ["Invalid store size: 7."]);
    let mut state = [0x5555_aaaa; 266];
    let expected = state;
    scalar::evaluate_with_memory(&body, &mut state, |_, _| {
        panic!("invalid size accessed memory")
    });
    assert_eq!(state, expected);
}

#[test]
fn global_loads_stop_at_rz_and_inverted_pt_omits_all_effects() {
    let body = lower_instruction(identify(8, word(Encoding::Ldg, 6, 254, 2, 0, false))).unwrap();
    let mut state = [0x5555_aaaa; 266];
    let mut reads = 0;
    scalar::evaluate_with_memory(&body, &mut state, |_, _| {
        reads += 1;
        29
    });
    assert_eq!(reads, 1);
    assert_eq!(state[254], 29);
    for encoding in [Encoding::Ld, Encoding::Ldg, Encoding::St, Encoding::Stg] {
        let body =
            lower_instruction(identify(8, word(encoding, 7, 6, 2, 0, true) | (1 << 19))).unwrap();
        assert!(body.warnings.is_empty());
        let expected = state;
        scalar::evaluate_with_memory(&body, &mut state, |_, _| {
            panic!("skipped instruction accessed memory")
        });
        assert_eq!(state, expected);
    }
}

fn graph(base: Value, data_type: MemoryLoadType) -> SsaGraph {
    SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![
                    Operation {
                        opcode: Opcode::Add,
                        destinations: Box::new([Value::Local(0)]),
                        sources: Box::new([base, Value::Constant(3)]),
                    },
                    Operation {
                        opcode: Opcode::LoadGlobal {
                            data_type,
                            volatility: crate::ir::Volatility::Plain,
                            words: 1,
                        },
                        destinations: Box::new([Value::Argument(0)]),
                        sources: Box::new([Value::Local(0), Value::Constant(2)]),
                    },
                ],
                terminator: Terminator::Return,
            }],
        },
        phis: vec![Vec::new()],
    }
}

#[test]
fn global_legalization_reuses_registry_and_aligns_bases() {
    for unaligned in [false, true] {
        let resources = ResourceCapture::capture(
            0,
            unaligned,
            &[None; 18],
            0,
            0,
            &[],
            TransformFeedback::Disabled,
        )
        .unwrap();
        let mut host = capture::host(32);
        host.storage_buffer_offset_alignment = 256;
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        let mut allocator = BindingAllocator::new(constant::policy());
        let mut graph = graph(
            Value::ConstantBuffer { slot: 0, word: 8 },
            MemoryLoadType::Word,
        );
        let mut helpers =
            HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
        legalize_global_memory(
            &mut graph,
            &mut registry,
            &mut allocator,
            &resources,
            &host,
            crate::AddressTranslation::Tables,
            &mut helpers,
            crate::ShaderIsa::Maxwell,
        )
        .unwrap();

        let mut reads = Vec::new();
        let result = {
            let (graphs, counts) =
                program::complete_functions(vec![graph], &[(0, 1)], helpers, &capture::host(32));
            program::execute_functions_with_memory_and_constant_buffers(
                &graphs,
                &counts,
                |slot, word| {
                    assert_eq!((slot, word), (0, 8));
                    0x123
                },
                |opcode, operands| {
                    assert_eq!(
                        opcode,
                        Opcode::LoadStorage {
                            binding: 0,
                            volatility: crate::ir::Volatility::Plain,
                        }
                    );
                    reads.push(operands.to_vec());
                    71
                },
            )
        };
        assert_eq!(result, [71]);
        assert_eq!(reads, [vec![if unaligned { 9 } else { 0 }]]);
        assert_eq!(registry.storage_buffer_descriptors().len(), 1);
        assert_eq!(
            registry.storage_buffer_descriptors()[0].constant_buffer_offset,
            8
        );
        assert!(!registry.storage_buffer_descriptors()[0].write);
    }
}

#[test]
fn unused_global_reads_do_not_reserve_storage_buffers() {
    let mut graph = graph(
        Value::ConstantBuffer { slot: 0, word: 8 },
        MemoryLoadType::Word,
    );
    graph.graph.blocks[0].operations.extend([
        Operation {
            opcode: Opcode::LoadGlobal {
                data_type: MemoryLoadType::Word,
                volatility: crate::ir::Volatility::Plain,
                words: 1,
            },
            destinations: Box::new([Value::Local(1)]),
            sources: Box::new([Value::Constant(8), Value::Constant(0)]),
        },
        Operation {
            opcode: Opcode::LoadGlobal {
                data_type: MemoryLoadType::Word,
                volatility: crate::ir::Volatility::Plain,
                words: 1,
            },
            destinations: Box::new([Value::Local(2)]),
            sources: Box::new([
                Value::ConstantBuffer { slot: 0, word: 10 },
                Value::Constant(0),
            ]),
        },
    ]);
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut helpers =
        HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
    legalize_global_memory(
        &mut graph,
        &mut registry,
        &mut BindingAllocator::new(constant::policy()),
        &constant::resources(0),
        &capture::host(32),
        crate::AddressTranslation::Tables,
        &mut helpers,
        crate::ShaderIsa::Maxwell,
    )
    .unwrap();

    let descriptors = registry.storage_buffer_descriptors();
    assert_eq!(descriptors.len(), 1);
    assert_eq!(descriptors[0].constant_buffer_offset, 8);
    let outputs = {
        let (graphs, counts) =
            program::complete_functions(vec![graph], &[(0, 1)], helpers, &capture::host(32));
        program::execute_functions_with_memory(&graphs, &counts, |opcode, operands| {
            assert_eq!(
                opcode,
                Opcode::LoadStorage {
                    binding: 0,
                    volatility: crate::ir::Volatility::Plain,
                }
            );
            assert_eq!(operands, [0]);
            73
        })
    };
    assert_eq!(outputs, [73]);
}

#[test]
fn no_global_access_legalization_only_drops_unused_definitions() {
    let add = Operation {
        opcode: Opcode::Add,
        destinations: Box::new([Value::Local(0)]),
        sources: Box::new([
            Value::ConstantBuffer { slot: 0, word: 4 },
            Value::Constant(1),
        ]),
    };
    let output = Operation {
        opcode: Opcode::Copy,
        destinations: Box::new([Value::Argument(0)]),
        sources: Box::new([Value::Local(0)]),
    };
    let mut graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![
                Block {
                    operations: vec![
                        add.clone(),
                        Operation {
                            opcode: Opcode::Multiply,
                            destinations: Box::new([Value::Local(1)]),
                            sources: Box::new([Value::Local(0), Value::Constant(2)]),
                        },
                        output.clone(),
                    ],
                    terminator: Terminator::Jump(1),
                },
                Block {
                    operations: Vec::new(),
                    terminator: Terminator::Return,
                },
            ],
        },
        phis: vec![
            Vec::new(),
            vec![Phi {
                destination: 2,
                incoming: vec![(0, Value::Local(1))],
            }],
        ],
    };
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    legalize_global_memory(
        &mut graph,
        &mut registry,
        &mut BindingAllocator::new(constant::policy()),
        &constant::resources(0),
        &capture::host(32),
        crate::AddressTranslation::Tables,
        &mut HelperFunctionManager::new(
            1,
            Stage::Compute,
            crate::ampere::FragmentMovement::Shuffle,
        ),
        crate::ShaderIsa::Maxwell,
    )
    .unwrap();

    assert!(registry.storage_buffer_descriptors().is_empty());
    assert_eq!(graph.graph.blocks[0].operations, [add, output]);
    assert!(graph.graph.blocks[1].operations.is_empty());
    assert!(graph.phis.iter().all(Vec::is_empty));
}

#[test]
fn storage_subword_loads_sign_extend_each_byte_lane() {
    for (data_type, expected) in [
        (MemoryLoadType::U8, [0x81, 0xff, 0, 0x80]),
        (MemoryLoadType::S8, [0xffff_ff81, u32::MAX, 0, 0xffff_ff80]),
        (MemoryLoadType::U16, [0xff81, 0xff, 0x8000, 0x80]),
        (
            MemoryLoadType::S16,
            [0xffff_ff81, 0xff, 0xffff_8000, 0xffff_ff80],
        ),
    ] {
        for (byte, expected) in expected.into_iter().enumerate() {
            let mut graph = graph(Value::ConstantBuffer { slot: 0, word: 8 }, data_type);
            graph.graph.blocks[0].operations[0].sources[1] = Value::Constant(byte as u32);
            let mut helpers = HelperFunctionManager::new(
                1,
                Stage::Compute,
                crate::ampere::FragmentMovement::Shuffle,
            );
            legalize_global_memory(
                &mut graph,
                &mut ResourceRegistry::new(Stage::Compute, false, false),
                &mut BindingAllocator::new(constant::policy()),
                &constant::resources(0),
                &capture::host(32),
                crate::AddressTranslation::Tables,
                &mut helpers,
                crate::ShaderIsa::Maxwell,
            )
            .unwrap();
            let result = {
                let (graphs, counts) = program::complete_functions(
                    vec![graph],
                    &[(0, 1)],
                    helpers,
                    &capture::host(32),
                );
                program::execute_functions_with_memory_and_constant_buffers(
                    &graphs,
                    &counts,
                    |_, _| 0,
                    |opcode, operands| {
                        assert_eq!(
                            opcode,
                            Opcode::LoadStorage {
                                binding: 0,
                                volatility: crate::ir::Volatility::Plain,
                            }
                        );
                        assert_eq!(operands, [0]);
                        0x8000_ff81
                    },
                )
            };
            assert_eq!(result, [expected], "{data_type:?}, byte {byte}");
        }
    }
}

#[test]
fn phi_global_addresses_register_sorted_conditional_targets() {
    let mut graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: Value::Argument(0),
                        when_true: 1,
                        when_false: 2,
                    },
                },
                Block {
                    operations: vec![Operation {
                        opcode: Opcode::Copy,
                        destinations: Box::new([Value::Local(0)]),
                        sources: Box::new([Value::ConstantBuffer { slot: 0, word: 8 }]),
                    }],
                    terminator: Terminator::Jump(3),
                },
                Block {
                    operations: vec![Operation {
                        opcode: Opcode::Copy,
                        destinations: Box::new([Value::Local(1)]),
                        sources: Box::new([Value::ConstantBuffer { slot: 0, word: 10 }]),
                    }],
                    terminator: Terminator::Jump(3),
                },
                Block {
                    operations: vec![Operation {
                        opcode: Opcode::LoadGlobal {
                            data_type: MemoryLoadType::Word,
                            volatility: crate::ir::Volatility::Plain,
                            words: 1,
                        },
                        destinations: Box::new([Value::Argument(0)]),
                        sources: Box::new([Value::Local(2), Value::Constant(0)]),
                    }],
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
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut allocator = BindingAllocator::new(constant::policy());
    let mut helpers =
        HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
    legalize_global_memory(
        &mut graph,
        &mut registry,
        &mut allocator,
        &constant::resources(0),
        &capture::host(32),
        crate::AddressTranslation::Tables,
        &mut helpers,
        crate::ShaderIsa::Maxwell,
    )
    .unwrap();

    assert_eq!(
        registry
            .storage_buffer_descriptors()
            .iter()
            .map(|d| d.constant_buffer_offset)
            .collect::<Vec<_>>(),
        [8, 10]
    );
    assert!(
        registry
            .storage_buffer_descriptors()
            .iter()
            .all(|d| !d.write)
    );
    assert!(allocator.warnings().is_empty());
}

/// A word load from the merge of the values `paths` define, `Local(0)` on
/// the taken branch and `Local(1)` on the other.
fn merged_load(paths: [Operation; 2]) -> SsaGraph {
    let [taken, other] = paths.map(|path| Block {
        operations: vec![path],
        terminator: Terminator::Jump(3),
    });
    SsaGraph {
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
                taken,
                other,
                Block {
                    operations: vec![Operation {
                        opcode: Opcode::LoadGlobal {
                            data_type: MemoryLoadType::Word,
                            volatility: crate::ir::Volatility::Plain,
                            words: 1,
                        },
                        destinations: Box::new([Value::Argument(0)]),
                        sources: Box::new([Value::Local(2), Value::Constant(0)]),
                    }],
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

/// A predicated pointer load merges a constant-bank base with a pointer
/// read from an indexed constant bank. The read pointer may lie outside the
/// base's buffer, so binding only the base read zero there.
#[test]
fn ampere_phi_with_unresolved_path_stays_address_access() {
    let mut graph = merged_load([
        Operation {
            opcode: Opcode::Copy,
            destinations: Box::new([Value::Local(0)]),
            sources: Box::new([Value::ConstantBuffer { slot: 0, word: 8 }]),
        },
        Operation {
            opcode: Opcode::LoadConstantBuffer { slot: 4 },
            destinations: Box::new([Value::Local(1)]),
            sources: Box::new([Value::Argument(1)]),
        },
    ]);
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut helpers =
        HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
    let mut host = capture::host(32);
    host.device_addresses = true;
    legalize_global_memory(
        &mut graph,
        &mut registry,
        &mut BindingAllocator::new(constant::policy()),
        &constant::resources(0),
        &host,
        crate::AddressTranslation::Tables,
        &mut helpers,
        crate::ShaderIsa::Ampere,
    )
    .unwrap();

    assert!(registry.storage_buffer_descriptors().is_empty());
    assert!(opcodes(&graph).contains(&Opcode::LoadAddress {
        volatility: Volatility::Plain,
        words: 1,
    }));
}

/// An Ampere access bound to two buffers reads an address neither holds.
/// The helper read zero there instead of the guest's memory.
#[test]
fn ampere_multi_target_miss_reads_the_guest_address() {
    let mut graph = merged_load([(0, 8), (1, 12)].map(|(local, word)| Operation {
        opcode: Opcode::Copy,
        destinations: Box::new([Value::Local(local)]),
        sources: Box::new([Value::ConstantBuffer { slot: 0, word }]),
    }));
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut helpers =
        HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
    let mut host = capture::host(32);
    host.device_addresses = true;
    legalize_global_memory(
        &mut graph,
        &mut registry,
        &mut BindingAllocator::new(constant::policy()),
        &constant::resources(0),
        &host,
        crate::AddressTranslation::Tables,
        &mut helpers,
        crate::ShaderIsa::Ampere,
    )
    .unwrap();
    assert_eq!(registry.storage_buffer_descriptors().len(), 2);

    // Buffer one starts at the address in another 4 GiB range; buffer two
    // is elsewhere in the address's range.
    let constants = |slot: u8, word: u32| {
        assert_eq!(slot, 0);
        match word {
            8 => 0x1000,
            9 => 1,
            12 => 0x5000,
            13 => 0,
            10 | 14 => 0x100,
            _ => panic!("unexpected constant word {word}"),
        }
    };
    let (graphs, counts) = program::complete_functions(vec![graph], &[(0, 1)], helpers, &host);
    let values = program::execute_functions_with_memory_and_constant_buffers(
        &graphs,
        &counts,
        constants,
        |opcode, operands| {
            assert_eq!(
                opcode,
                Opcode::LoadAddress {
                    volatility: Volatility::Plain,
                    words: 1,
                }
            );
            assert_eq!(operands, [0x1000, 0]);
            0xabcd
        },
    );
    assert_eq!(values, [0xabcd]);
}

#[test]
fn local_carried_base_registers_stored_constant_buffer() {
    use crate::ir::MemorySpace;
    let mut graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![
                    Operation {
                        opcode: Opcode::StoreMemory {
                            space: MemorySpace::Local(0),
                            width: MemoryWidth::Word,
                        },
                        destinations: vec![].into(),
                        sources: vec![
                            Value::Constant(0),
                            Value::ConstantBuffer { slot: 0, word: 8 },
                        ]
                        .into(),
                    },
                    Operation {
                        opcode: Opcode::LoadMemory {
                            space: MemorySpace::Local(0),
                        },
                        destinations: vec![Value::Local(0)].into(),
                        sources: vec![Value::Constant(0)].into(),
                    },
                    Operation {
                        opcode: Opcode::StoreGlobal {
                            width: MemoryWidth::Word,
                            volatility: Volatility::Plain,
                            words: 1,
                        },
                        destinations: vec![].into(),
                        sources: vec![Value::Local(0), Value::Constant(0), Value::Constant(71)]
                            .into(),
                    },
                ],
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    };
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut helpers =
        HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
    legalize_global_memory(
        &mut graph,
        &mut registry,
        &mut BindingAllocator::new(constant::policy()),
        &constant::resources(0),
        &capture::host(32),
        crate::AddressTranslation::Tables,
        &mut helpers,
        crate::ShaderIsa::Maxwell,
    )
    .unwrap();
    assert_eq!(registry.storage_buffer_descriptors().len(), 1);
    assert_eq!(
        registry.storage_buffer_descriptors()[0].constant_buffer_offset,
        8
    );
    assert!(registry.storage_buffer_descriptors()[0].write);
    assert!(
        !graph
            .graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .any(|op| matches!(op.opcode, Opcode::StoreGlobal { .. }))
    );
}

#[test]
fn global_atomics_admit_recorded_modes_and_warn_on_invalid_ones() {
    for encoding in [Encoding::Atom, Encoding::Red] {
        for operation in 0..=8 {
            if encoding == Encoding::Red && operation == 8 {
                continue;
            }
            for size in 0..=5 {
                let prefix = if encoding == Encoding::Atom {
                    0x3b40u64
                } else {
                    0x3afeu64
                };
                let modifiers = if encoding == Encoding::Atom {
                    (operation << 52) | (size << 49) | (3 << 20)
                } else {
                    (operation << 23) | (size << 20)
                };
                let instruction =
                    identify(8, (prefix << 50) | modifiers | (2 << 8) | 6 | (7 << 16));
                assert_eq!(instruction.encoding, encoding);
                let body = lower_instruction(instruction).unwrap();
                assert_eq!(
                    body.warnings.is_empty(),
                    size <= 1 && !matches!(operation, 3 | 4),
                    "{encoding:?} operation={operation} size={size}"
                );
            }
        }
    }
}

#[test]
fn exhausted_local_ids_preserve_graph_and_resources() {
    let mut graph = graph(
        Value::ConstantBuffer { slot: 0, word: 8 },
        MemoryLoadType::Word,
    );
    graph.graph.blocks[0].operations[0].destinations[0] = Value::Local(u32::MAX);
    graph.graph.blocks[0].operations[1].sources[0] = Value::Local(u32::MAX);
    let original = graph.clone();
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut helpers =
        HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
    assert_eq!(
        legalize_global_memory(
            &mut graph,
            &mut registry,
            &mut BindingAllocator::new(constant::policy()),
            &constant::resources(0),
            &capture::host(32),
            crate::AddressTranslation::Tables,
            &mut helpers,
            crate::ShaderIsa::Maxwell,
        ),
        Err(GlobalMemoryError::ValueLimit)
    );
    assert_eq!(graph, original);
    assert!(registry.storage_buffer_descriptors().is_empty());
}

#[test]
fn global_memory_matches_recorded_addresses_and_effects() {
    let recording = match std::env::var("SHADER_LOWERING_REFERENCE") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../../../tests/fixtures/shader-global-lowering.jsonl").to_owned(),
    };
    let mut cases = 0;
    let mut rejected = 0;
    let mut size_guards = BTreeSet::new();
    let mut size_extended = BTreeSet::new();
    let mut registers = BTreeSet::new();
    let mut stages = BTreeSet::new();
    let mut caches = BTreeSet::new();
    let mut offsets = BTreeSet::new();
    for line in recording.lines() {
        let record: Json = serde_json::from_str(line).unwrap();
        let encoding = record["input"]["encoding"].as_str().unwrap();
        if !matches!(encoding, "Ld" | "Ldg" | "St" | "Stg") {
            continue;
        }
        let id = record["input"]["id"].as_str().unwrap();
        let word = u64::from_str_radix(record["input"]["word"].as_str().unwrap(), 16).unwrap();
        let instruction = identify(8, word);
        assert_eq!(format!("{:?}", instruction.encoding), encoding, "{id}");
        let fields = &record["fields"];
        let generic = matches!(encoding, "Ld" | "St");
        let size = ((word >> if generic { 53 } else { 48 }) & 7) as u8;
        let predicate = fields["Pred"].as_u64().unwrap() as u8;
        let inverted = fields["PredInv"].as_bool().unwrap();
        size_guards.insert((encoding.to_owned(), size, predicate, inverted));
        size_extended.insert((encoding.to_owned(), size, fields["E"].as_bool().unwrap()));
        registers.insert((
            encoding.to_owned(),
            fields["Dest"].as_u64().unwrap(),
            fields["SrcA"].as_u64().unwrap(),
        ));
        stages.insert((
            encoding.to_owned(),
            record["input"]["stage"].as_str().unwrap().to_owned(),
        ));
        caches.insert((
            encoding.to_owned(),
            fields["CacheOp"].as_str().unwrap().to_owned(),
        ));
        let offset = if generic {
            fields["Imm32"].as_i64().unwrap() as i32
        } else {
            (fields["Imm24"].as_u64().unwrap() as i32) << 8 >> 8
        };
        offsets.insert((encoding.to_owned(), offset));
        let body = match lower_instruction(instruction) {
            Ok(body) => body,
            Err(error) => {
                assert_eq!(record["fields"]["SrcA"], 255);
                assert_eq!(error.encoding, instruction.encoding);
                assert!(
                    record["operations"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|op| op["opcode"] == "Copy"
                            && op["sources"][0]["kind"] == "Gpr"
                            && op["sources"][0]["index"] == 255)
                );
                rejected += 1;
                cases += 1;
                continue;
            }
        };
        assert_eq!(
            serde_json::to_value(&body.warnings).unwrap(),
            record["warnings"],
            "{id}"
        );
        let guard = match (predicate, inverted) {
            (7, false) => Guard::Always,
            (7, true) => Guard::Never,
            (index, inverted) => Guard::Predicate { index, inverted },
        };
        assert_eq!(body.guard, guard, "{id}");
        let raw = record["operations"].as_array().unwrap();
        let outputs: Vec<_> = raw.iter().filter(|op| op["storage"] == "Output").collect();
        if record["input"]["stage"] == "Vertex" {
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0]["io"], "PointSize");
            assert_eq!(outputs[0]["sources"][1]["value"], 1f32.to_bits());
        } else {
            assert!(outputs.is_empty());
        }
        if let Guard::Predicate { index, inverted } = guard {
            let branch = raw
                .iter()
                .find(|op| {
                    op["opcode"]
                        == if inverted {
                            "BranchIfTrue"
                        } else {
                            "BranchIfFalse"
                        }
                })
                .unwrap();
            assert_eq!(branch["sources"][0]["index"], index);
        }
        let mut next_local = recorded::next_local(raw.iter().cloned());
        let original = InstructionBody {
            address: 8,
            guard,
            warnings: Vec::new(),
            operations: raw
                .iter()
                .filter(|op| {
                    op["storage"] != "Output"
                        && !matches!(
                            op["opcode"].as_str().unwrap(),
                            "MarkLabel" | "BranchIfTrue" | "BranchIfFalse" | "Return" | "Branch"
                        )
                })
                .flat_map(|op| recorded::operations(op, &mut next_local))
                .collect(),
        };
        for (low, high) in [
            (0, 0),
            (7, 3),
            (u32::MAX, 1),
            (0x8000_0000, u32::MAX),
            (0xffff_fffc, 7),
        ] {
            for predicate in [0, u32::MAX] {
                let mut native = std::array::from_fn(|index| {
                    0x5555_aaaau32 ^ (index as u32).wrapping_mul(0x1020_4081)
                });
                native[2] = low;
                native[3] = high;
                native[255] = predicate;
                let mut recorded_state = native;
                let mut native_events = Vec::new();
                let mut recorded_events = Vec::new();
                let evaluate =
                    |opcode: Opcode, operands: &[u32], events: &mut Vec<(Opcode, Vec<u32>)>| {
                        events.push((opcode, operands.to_vec()));
                        match opcode {
                            Opcode::LoadGlobal { .. } => {
                                operands[0].wrapping_mul(0x1020_4081) ^ operands[1] ^ 0x80ff_7f01
                            }
                            Opcode::StoreGlobal { .. } => 0,
                            other => panic!("unexpected raw memory operation {other:?}"),
                        }
                    };
                scalar::evaluate_with_memory(&body, &mut native, |opcode, operands| {
                    evaluate(opcode, operands, &mut native_events)
                });
                scalar::evaluate_with_memory(&original, &mut recorded_state, |opcode, operands| {
                    evaluate(opcode, operands, &mut recorded_events)
                });
                assert_eq!(
                    native, recorded_state,
                    "{id}, {low:x}/{high:x}, predicate {predicate:x}"
                );
                assert_eq!(native_events, recorded_events, "{id}");
            }
        }
        cases += 1;
    }
    for encoding in ["Ld", "Ldg", "St", "Stg"] {
        for size in 0..8 {
            for (predicate, inverted) in [(0, false), (0, true), (7, false), (7, true)] {
                assert!(
                    size_guards.contains(&(encoding.to_owned(), size, predicate, inverted)),
                    "missing {encoding} size {size} guard {predicate}/{inverted}"
                );
            }
            for extended in [false, true] {
                assert!(
                    size_extended.contains(&(encoding.to_owned(), size, extended)),
                    "missing {encoding} size {size} extended={extended}"
                );
            }
        }
        for (destination, address) in [(2, 2), (6, 2), (254, 2), (255, 2), (6, 254), (6, 255)] {
            assert!(
                registers.contains(&(encoding.to_owned(), destination, address)),
                "missing {encoding} destination {destination} address {address}"
            );
        }
        for stage in [
            "Compute",
            "Vertex",
            "TessellationControl",
            "TessellationEvaluation",
            "Geometry",
            "Fragment",
        ] {
            assert!(
                stages.contains(&(encoding.to_owned(), stage.to_owned())),
                "missing {encoding} stage {stage}"
            );
        }
        for cache in if matches!(encoding, "Ld" | "Ldg") {
            ["Ca", "Cg", "Ci", "Cv"]
        } else {
            ["Wb", "Cg", "Ci", "Wt"]
        } {
            assert!(
                caches.contains(&(encoding.to_owned(), cache.to_owned())),
                "missing {encoding} cache {cache}"
            );
        }
        let (min, max) = if matches!(encoding, "Ld" | "St") {
            (i32::MIN, i32::MAX)
        } else {
            (-0x800000, 0x7fffff)
        };
        for offset in [-1, 0, 3, min, max] {
            assert!(
                offsets.contains(&(encoding.to_owned(), offset)),
                "missing {encoding} offset {offset}"
            );
        }
    }
    eprintln!(
        "Compared {cases} recorded global/generic records, with {rejected} raw GPR255 admissions rejected"
    );
}

#[test]
fn global_atomics_snapshot_aliases_and_sign_extend_offsets() {
    for (base, high, immediate, expected_low, expected_high) in [
        (0, 9, 0xfffff, u32::MAX, 8),
        (u32::MAX, 9, 1, 0, 10),
        (7, 9, 0xfffff, 6, 9),
    ] {
        let instruction = identify(
            8,
            (0x3b40u64 << 50)
                | (1 << 48)
                | (immediate << 28)
                | (3 << 20)
                | (2 << 8)
                | 2
                | (7 << 16),
        );
        let body = lower_instruction(instruction).unwrap();
        let mut state = [0x5555aaaa; 266];
        state[2] = base;
        state[3] = high;
        let mut expected = state;
        expected[2] = 123;
        let mut accesses = vec![];
        scalar::evaluate_with_memory(&body, &mut state, |opcode, sources| {
            accesses.push((opcode, sources.to_vec()));
            123
        });
        assert_eq!(state, expected);
        assert_eq!(
            accesses,
            [(
                Opcode::AtomicGlobal {
                    operation: crate::ir::AtomicOperation::Add,
                },
                vec![expected_low, expected_high, high]
            )]
        );
    }
}

#[test]
fn unused_atomic_result_keeps_resource_update_and_write_access() {
    let mut graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![Operation {
                    opcode: Opcode::AtomicGlobal {
                        operation: crate::ir::AtomicOperation::Add,
                    },
                    destinations: Box::new([Value::Local(0)]),
                    sources: Box::new([
                        Value::ConstantBuffer { slot: 0, word: 0 },
                        Value::Constant(0),
                        Value::Constant(7),
                    ]),
                }],
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    };
    let host = capture::host(32);
    let resources = constant::resources(1);
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut allocator = BindingAllocator::new(constant::policy());
    let mut helpers =
        HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
    legalize_global_memory(
        &mut graph,
        &mut registry,
        &mut allocator,
        &resources,
        &host,
        crate::AddressTranslation::Tables,
        &mut helpers,
        crate::ShaderIsa::Maxwell,
    )
    .unwrap();

    assert_eq!(registry.storage_buffer_descriptors().len(), 1);
    assert!(registry.storage_buffer_descriptors()[0].write);
    let (graphs, counts) =
        program::complete_functions(vec![graph], &[(0, 0)], helpers, &capture::host(32));
    let mut writes = Vec::new();
    program::execute_functions_with_memory(&graphs, &counts, |opcode, operands| {
        writes.push((opcode, operands.to_vec()));
        11
    });
    assert_eq!(writes.len(), 1);
    assert!(matches!(
        writes[0].0,
        Opcode::AtomicStorage {
            operation: crate::ir::AtomicOperation::Add,
            ..
        }
    ));
    assert_eq!(writes[0].1, [0, 7]);
}

/// Global-memory address analysis resolves each copy chain once per
/// legalization. An 80,000-link chain from the CB base feeding 1,500 loads (near
/// the legalization value bound) legalizes in bounded time; walking the chain
/// again for each access is quadratic.
#[test]
fn copy_chained_global_bases_legalize_in_bounded_time() {
    const CHAIN: u32 = 80_000;
    const LOADS: u32 = 1_500;
    let mut operations = Vec::new();
    for local in 0..CHAIN {
        operations.push(Operation {
            opcode: Opcode::Copy,
            destinations: Box::new([Value::Local(local)]),
            sources: Box::new([if local == 0 {
                Value::ConstantBuffer { slot: 0, word: 8 }
            } else {
                Value::Local(local - 1)
            }]),
        });
    }
    for index in 0..LOADS {
        let address = CHAIN + index;
        operations.push(Operation {
            opcode: Opcode::Add,
            destinations: Box::new([Value::Local(address)]),
            sources: Box::new([Value::Local(CHAIN - 1), Value::Constant(4 * index + 4)]),
        });
        operations.push(Operation {
            opcode: Opcode::LoadGlobal {
                data_type: MemoryLoadType::Word,
                volatility: crate::ir::Volatility::Plain,
                words: 1,
            },
            destinations: Box::new([Value::Argument(index as u16)]),
            sources: Box::new([Value::Local(address), Value::Constant(0)]),
        });
    }
    let mut graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations,
                terminator: Terminator::Return,
            }],
        },
        phis: vec![Vec::new()],
    };
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        let mut allocator = BindingAllocator::new(constant::policy());
        let mut helpers =
            HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
        legalize_global_memory(
            &mut graph,
            &mut registry,
            &mut allocator,
            &constant::resources(0),
            &capture::host(32),
            crate::AddressTranslation::Tables,
            &mut helpers,
            crate::ShaderIsa::Maxwell,
        )
        .unwrap();
        sender.send((graph, registry, start.elapsed())).unwrap();
    });
    let (graph, registry, elapsed) = receiver
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect("legalization did not finish within 30 s");
    eprintln!("global-memory witness legalized in {elapsed:?}");

    let descriptors = registry.storage_buffer_descriptors();
    assert_eq!(descriptors.len(), 1);
    assert_eq!(descriptors[0].constant_buffer_offset, 8);
    let operations = &graph.graph.blocks[0].operations;
    assert!(
        operations
            .iter()
            .all(|op| !matches!(op.opcode, Opcode::LoadGlobal { .. }))
    );
}

/// Predicated guest instructions become a chain of branches on one condition.
/// The address phi has an undefined input on the skipped path, so the base
/// search follows it to the branch that computed the address, which does not
/// dominate the guarded store.
#[test]
fn guarded_global_access_keeps_its_offset_dominated() {
    let condition = Value::Local(0);
    let block = |operations, terminator| Block {
        operations,
        terminator,
    };
    let operation = |opcode, destination: u32, sources: &[Value]| Operation {
        opcode,
        destinations: Box::new([Value::Local(destination)]),
        sources: sources.into(),
    };
    let guarded = |next| Terminator::Branch {
        condition,
        when_true: next,
        when_false: next + 1,
    };
    let mut graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![
                block(
                    vec![operation(
                        Opcode::CompareEqual,
                        0,
                        &[
                            Value::ConstantBuffer { slot: 1, word: 0 },
                            Value::Constant(1),
                        ],
                    )],
                    guarded(1),
                ),
                block(
                    vec![
                        operation(
                            Opcode::ShiftLeft,
                            1,
                            &[
                                Value::ConstantBuffer { slot: 1, word: 1 },
                                Value::Constant(4),
                            ],
                        ),
                        operation(
                            Opcode::Add,
                            2,
                            &[Value::Local(1), Value::ConstantBuffer { slot: 0, word: 8 }],
                        ),
                    ],
                    Terminator::Jump(2),
                ),
                block(vec![], guarded(3)),
                block(
                    vec![Operation {
                        opcode: Opcode::StoreGlobal {
                            width: MemoryWidth::Word,
                            volatility: Volatility::Plain,
                            words: 1,
                        },
                        destinations: Box::new([]),
                        sources: Box::new([
                            Value::Local(3),
                            Value::Constant(0),
                            Value::ConstantBuffer { slot: 1, word: 2 },
                        ]),
                    }],
                    Terminator::Jump(4),
                ),
                block(vec![], Terminator::Return),
            ],
        },
        phis: vec![
            vec![],
            vec![],
            vec![Phi {
                destination: 3,
                incoming: vec![(0, Value::Undefined), (1, Value::Local(2))],
            }],
            vec![],
            vec![],
        ],
    };
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut allocator = BindingAllocator::new(constant::policy());
    let mut helpers =
        HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
    legalize_global_memory(
        &mut graph,
        &mut registry,
        &mut allocator,
        &constant::resources(0),
        &capture::host(32),
        crate::AddressTranslation::Tables,
        &mut helpers,
        crate::ShaderIsa::Maxwell,
    )
    .unwrap();

    assert_eq!(registry.storage_buffer_descriptors().len(), 1);
    for (enabled, expected) in [(1, vec![vec![12, 99]]), (0, vec![])] {
        let mut writes = Vec::new();
        let (graphs, counts) = program::complete_functions(
            vec![graph.clone()],
            &[(0, 0)],
            HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle),
            &capture::host(32),
        );
        program::execute_functions_with_memory_and_constant_buffers(
            &graphs,
            &counts,
            |slot, word| match (slot, word) {
                (1, 0) => enabled,
                (1, 1) => 3,
                (1, 2) => 99,
                (0, 8) => 0x1000,
                other => panic!("unexpected constant buffer read {other:?}"),
            },
            |opcode, operands| {
                assert_eq!(
                    opcode,
                    Opcode::StoreStorage {
                        binding: 0,
                        volatility: Volatility::Plain
                    }
                );
                writes.push(operands.to_vec());
                0
            },
        );
        assert_eq!(writes, expected);
    }
    let graphs = [graph];
    registry
        .register_graph_constant_buffers(&mut allocator, &graphs)
        .unwrap();
    let input = CompilationInput::compute(
        capture::stage(
            Stage::Compute,
            InputTopology::Points,
            &[0, 0xe300_0000_0007_000f],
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
    emission::compute(
        &graphs,
        &[crate::context::FunctionRegisters {
            inputs: vec![],
            outputs: vec![],
        }],
        registry,
        &input,
    )
    .unwrap();
}

/// Opcodes of the operations of a graph, in order.
fn opcodes(graph: &SsaGraph) -> Vec<Opcode> {
    graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .map(|operation| operation.opcode)
        .collect()
}

#[test]
fn untraced_global_access_zeroes_fails_or_translates() {
    for (isa, device_addresses) in [
        (crate::ShaderIsa::Maxwell, true),
        (crate::ShaderIsa::Ampere, false),
        (crate::ShaderIsa::Ampere, true),
    ] {
        let mut graph = graph(Value::Constant(8), MemoryLoadType::Word);
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        let mut helpers =
            HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
        let mut host = capture::host(32);
        host.device_addresses = device_addresses;
        let result = legalize_global_memory(
            &mut graph,
            &mut registry,
            &mut BindingAllocator::new(constant::policy()),
            &constant::resources(0),
            &host,
            crate::AddressTranslation::Tables,
            &mut helpers,
            isa,
        );
        assert!(registry.storage_buffer_descriptors().is_empty());
        if isa == crate::ShaderIsa::Ampere {
            if device_addresses {
                assert_eq!(result.unwrap(), Vec::<String>::new());
                assert!(opcodes(&graph).contains(&Opcode::LoadAddress {
                    volatility: Volatility::Plain,
                    words: 1,
                }));
            } else {
                assert!(matches!(
                    result,
                    Err(GlobalMemoryError::UnresolvedAddress { .. })
                ));
            }
            continue;
        }
        assert_eq!(result.unwrap().len(), 1);
        let values = {
            let (graphs, counts) =
                program::complete_functions(vec![graph], &[(0, 1)], helpers, &capture::host(32));
            program::execute_functions_with_memory(&graphs, &counts, |_, _| {
                panic!("missing base accessed memory")
            })
        };
        assert_eq!(values, [0]);
    }
}

#[test]
fn exhausted_storage_bindings_zero_fail_or_translate() {
    let program = || {
        let mut operations: Vec<_> = (0..17)
            .map(|index| Operation {
                opcode: Opcode::StoreGlobal {
                    width: MemoryWidth::Word,
                    volatility: Volatility::Plain,
                    words: 1,
                },
                destinations: Box::new([]),
                sources: Box::new([
                    Value::ConstantBuffer {
                        slot: 0,
                        word: index * 2,
                    },
                    Value::Constant(0),
                    Value::Constant(index + 1),
                ]),
            })
            .collect();
        operations.push(Operation {
            opcode: Opcode::LoadGlobal {
                data_type: MemoryLoadType::Word,
                volatility: crate::ir::Volatility::Plain,
                words: 1,
            },
            destinations: Box::new([Value::Argument(0)]),
            sources: Box::new([
                Value::ConstantBuffer { slot: 0, word: 32 },
                Value::Constant(0),
            ]),
        });
        SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations,
                    terminator: Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        }
    };
    for (isa, device_addresses) in [
        (crate::ShaderIsa::Maxwell, true),
        (crate::ShaderIsa::Ampere, false),
        (crate::ShaderIsa::Ampere, true),
    ] {
        let mut graph = program();
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        let mut helpers =
            HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
        let mut host = capture::host(32);
        host.device_addresses = device_addresses;
        let result = legalize_global_memory(
            &mut graph,
            &mut registry,
            &mut BindingAllocator::new(constant::policy()),
            &constant::resources(0),
            &host,
            crate::AddressTranslation::Tables,
            &mut helpers,
            isa,
        );
        if isa == crate::ShaderIsa::Ampere {
            if device_addresses {
                // The seventeenth store and the load go through addresses.
                assert_eq!(result.unwrap(), Vec::<String>::new());
                assert_eq!(registry.storage_buffer_descriptors().len(), 16);
                let opcodes = opcodes(&graph);
                assert!(opcodes.contains(&Opcode::StoreAddress {
                    volatility: Volatility::Plain,
                    words: 1,
                }));
                assert!(opcodes.contains(&Opcode::LoadAddress {
                    volatility: Volatility::Plain,
                    words: 1,
                }));
            } else {
                assert!(matches!(result, Err(GlobalMemoryError::StorageBufferLimit)));
            }
            continue;
        }
        // The seventeenth store and the load find no binding.
        assert_eq!(result.unwrap().len(), 2);
        assert_eq!(registry.storage_buffer_descriptors().len(), 16);
        let mut writes = Vec::new();
        let outputs = {
            let (graphs, counts) =
                program::complete_functions(vec![graph], &[(0, 1)], helpers, &capture::host(32));
            program::execute_functions_with_memory(&graphs, &counts, |opcode, operands| {
                writes.push((opcode, operands.to_vec()));
                0
            })
        };
        assert_eq!(outputs, [0]);
        let expected: Vec<_> = (0..16)
            .map(|index| {
                (
                    Opcode::StoreStorage {
                        binding: index,
                        volatility: Volatility::Plain,
                    },
                    vec![0, index + 1],
                )
            })
            .collect();
        assert_eq!(writes, expected);
    }
}

/// An Ampere loop pointer whose first value is a summed base, `R + (R +
/// c[0][0x10])`, and which the loop advances by 16. The merged address took
/// candidates only from bases a two-term search finds, so the access failed
/// with `UnresolvedAddress`. A loop advancing it by a register, `p + r`,
/// failed the same way: the advanced value was a path with no base.
#[test]
fn ampere_loop_pointer_from_summed_base_binds_its_bank_word() {
    for stride in [Value::Constant(16), Value::Local(1)] {
        let operation = |opcode, destination: u32, sources: &[Value]| Operation {
            opcode,
            destinations: Box::new([Value::Local(destination)]),
            sources: sources.into(),
        };
        let base = Value::ConstantBuffer { slot: 0, word: 4 };
        let mut graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![
                    Block {
                        operations: vec![
                            operation(Opcode::ConvertF32ToU32, 0, &[Value::Constant(5)]),
                            operation(Opcode::ConvertF32ToU32, 1, &[Value::Constant(7)]),
                            operation(Opcode::Add, 2, &[Value::Local(1), base]),
                            operation(Opcode::Add, 3, &[Value::Local(0), Value::Local(2)]),
                        ],
                        terminator: Terminator::Jump(1),
                    },
                    Block {
                        operations: vec![
                            Operation {
                                opcode: Opcode::StoreGlobal {
                                    width: MemoryWidth::Word,
                                    volatility: Volatility::Plain,
                                    words: 1,
                                },
                                destinations: Box::new([]),
                                sources: Box::new([
                                    Value::Local(10),
                                    Value::Constant(0),
                                    Value::Constant(1),
                                ]),
                            },
                            operation(Opcode::Add, 11, &[Value::Local(10), stride]),
                            operation(
                                Opcode::CompareLessU32,
                                12,
                                &[Value::Local(11), Value::Constant(1000)],
                            ),
                        ],
                        terminator: Terminator::Branch {
                            condition: Value::Local(12),
                            when_true: 1,
                            when_false: 2,
                        },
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
                    destination: 10,
                    incoming: vec![(0, Value::Local(3)), (1, Value::Local(11))],
                }],
                vec![],
            ],
        };
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        let mut helpers =
            HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
        legalize_global_memory(
            &mut graph,
            &mut registry,
            &mut BindingAllocator::new(constant::policy()),
            &constant::resources(0),
            &capture::host(32),
            crate::AddressTranslation::Tables,
            &mut helpers,
            crate::ShaderIsa::Ampere,
        )
        .unwrap();
        let descriptors = registry.storage_buffer_descriptors();
        assert_eq!(descriptors.len(), 1);
        assert_eq!(
            (
                descriptors[0].constant_buffer_slot,
                descriptors[0].constant_buffer_offset
            ),
            (0, 4)
        );
        assert!(descriptors[0].write);
    }
}

/// A compiler constant bank word is an offset, never a base, whether or not
/// the capture holds the bank, so a program binds the same buffers with and
/// without the bank's bytes.
#[test]
fn ampere_mesh_storage_uses_compiler_constant_offset() {
    use crate::device_address::GlobalAddressUse;
    use crate::tests::common::{graphics_capture, mesh_graphics};
    use crate::{MeshStage, ShaderIsa, StageCapture};

    const BINDING_WORD: u32 = 0x7a0 / 4;
    const CB1: [u64; 2] = [0x18, 0x1c];
    const ADDRESS: [[u64; 2]; 6] = [
        [0x0000_0001_0006_7882, 0x000f_e400_0000_0000], // UMOV UR6, 1
        [0x0040_0000_0004_7ab9, 0x000f_e400_0000_0a00], // ULDC.64 UR4, c[1][0]
        [0x0001_e800_0008_7ab9, 0x000f_e400_0000_0a00], // ULDC.64 UR8, c[0][0x7a0]
        [0x0000_0008_0604_72a5, 0x000f_e400_0f8e_0004], // UIMAD.WIDE.U32 UR4, UR6, UR8, UR4
        [0x0000_0009_0606_72a4, 0x000f_c800_0f8e_023f], // UIMAD UR6, UR6, UR9, URZ
        [0x0000_0006_0506_7290, 0x000f_e200_0fff_e03f], // UIADD3 UR6, UR5, UR6, URZ
    ];
    let cb1: Vec<u8> = CB1.into_iter().flat_map(u64::to_le_bytes).collect();
    let mut host = capture::host(32);
    host.device_addresses = true;
    for (address, high_register, constants, storage) in [
        (&ADDRESS[..], 6, &cb1[..], Some(BINDING_WORD)),
        (&ADDRESS[1..2], 5, &cb1[..], None),
        (&ADDRESS[1..2], 5, &[][..], None),
    ] {
        let mut words = vec![0; 16];
        words[0] = mesh_graphics::ALONE_MESH_HEADER;
        words.extend(address.iter().flatten().copied());
        words.extend(
            [
                [0x0000_0004_0012_7c02, 0x000f_c800_0800_0f00], // MOV R18, UR4
                [0x0013_7c02 | (high_register << 32), 0x000f_c800_0800_0f00], // MOV R19, URhi
                mesh_graphics::mov(13, 7),
                [0x0000_000d_1200_798e, 0x0011_e200_0010_e100], // RED.E.ADD [R18], R13
                mesh_graphics::EXIT,
            ]
            .into_iter()
            .flatten(),
        );
        let stage = StageCapture::mesh(
            ShaderIsa::Ampere,
            &words,
            constants,
            mesh_graphics::mesh_state(graphics_capture::state(), 3, 1),
            MeshStage::Mesh {
                primitive_header: None,
            },
            constant::resources(0b11),
        )
        .unwrap();
        let input = mesh_graphics::group(vec![stage], host, constant::policy());
        let compiled = crate::spirv::compile_graphics(&input).unwrap();
        let metadata = compiled.stages()[0].metadata();
        let Some(word) = storage else {
            assert!(metadata.storage_buffers.is_empty());
            assert_eq!(metadata.global_addresses, GlobalAddressUse::Write);
            continue;
        };
        let [descriptor] = metadata.storage_buffers.as_slice() else {
            panic!("the mesh atomic writes one storage buffer");
        };
        assert_eq!(descriptor.constant_buffer_slot, 0);
        assert_eq!(u32::from(descriptor.constant_buffer_offset), word);
        assert!(descriptor.write);
    }
}

/// A compute program whose strong loads take a 64-bit pointer from a table
/// in a constant bank at an index it computes, as Ocarina of Time's does.
/// No constant-bank word the capture names holds the pointer, so the
/// translation failed with `UnresolvedAddress`.
#[test]
fn indexed_bank_pointer_strong_loads_translate_addresses() {
    let operation = |opcode, destination: u32, sources: &[Value]| Operation {
        opcode,
        destinations: Box::new([Value::Local(destination)]),
        sources: sources.into(),
    };
    let strong_load = Opcode::LoadGlobal {
        data_type: MemoryLoadType::Word,
        volatility: Volatility::Volatile,
        words: 1,
    };
    let table = Opcode::LoadConstantBuffer { slot: 4 };
    let mut graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![
                    operation(
                        Opcode::LoadInput {
                            builtin: rspirv::spirv::BuiltIn::LocalInvocationId,
                            component: 0,
                        },
                        0,
                        &[],
                    ),
                    operation(Opcode::ShiftLeft, 1, &[Value::Local(0), Value::Constant(2)]),
                    operation(Opcode::Add, 2, &[Value::Local(1), Value::Constant(0x20)]),
                    operation(table, 3, &[Value::Local(2)]),
                    operation(Opcode::Add, 4, &[Value::Local(2), Value::Constant(1)]),
                    operation(table, 5, &[Value::Local(4)]),
                    operation(strong_load, 6, &[Value::Local(3), Value::Local(5)]),
                    operation(Opcode::Add, 7, &[Value::Local(3), Value::Constant(4)]),
                    operation(
                        Opcode::CompareLessU32,
                        8,
                        &[Value::Local(7), Value::Local(3)],
                    ),
                    operation(
                        Opcode::BitwiseAnd,
                        9,
                        &[Value::Local(8), Value::Constant(1)],
                    ),
                    operation(Opcode::Add, 10, &[Value::Local(5), Value::Local(9)]),
                    operation(strong_load, 11, &[Value::Local(7), Value::Local(10)]),
                    operation(Opcode::Add, 12, &[Value::Local(6), Value::Local(11)]),
                    Operation {
                        opcode: Opcode::StoreGlobal {
                            width: MemoryWidth::Word,
                            volatility: Volatility::Plain,
                            words: 1,
                        },
                        destinations: Box::new([]),
                        sources: Box::new([
                            Value::ConstantBuffer { slot: 0, word: 8 },
                            Value::ConstantBuffer { slot: 0, word: 9 },
                            Value::Local(12),
                        ]),
                    },
                ],
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    };
    let mut host = capture::host(32);
    host.device_addresses = true;
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut allocator = BindingAllocator::new(constant::policy());
    let mut helpers =
        HelperFunctionManager::new(1, Stage::Compute, crate::ampere::FragmentMovement::Shuffle);
    legalize_global_memory(
        &mut graph,
        &mut registry,
        &mut allocator,
        &constant::resources(0),
        &host,
        crate::AddressTranslation::Tables,
        &mut helpers,
        crate::ShaderIsa::Ampere,
    )
    .unwrap();

    let address_load = Opcode::LoadAddress {
        volatility: Volatility::Volatile,
        words: 1,
    };
    let loads: Vec<_> = graph.graph.blocks[0]
        .operations
        .iter()
        .filter(|operation| operation.opcode == address_load)
        .map(|operation| operation.sources.to_vec())
        .collect();
    assert_eq!(
        loads,
        [
            vec![Value::Local(3), Value::Local(5)],
            vec![Value::Local(7), Value::Local(10)]
        ]
    );
    // The output store still binds its storage buffer.
    assert_eq!(registry.storage_buffer_descriptors().len(), 1);
    let graphs = [graph];
    registry
        .register_graph_constant_buffers(&mut allocator, &graphs)
        .unwrap();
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
    let shader = emission::compute(
        &graphs,
        &[crate::context::FunctionRegisters {
            inputs: vec![],
            outputs: vec![],
        }],
        registry,
        &input,
    )
    .unwrap();
    assert_eq!(
        shader.metadata().global_addresses,
        crate::device_address::GlobalAddressUse::Read
    );
    assert!(shader.metadata().support_buffer.is_some());
    if std::env::var_os("SPIRV_VAL").is_some() {
        crate::tests::common::spirv_val::validate("indexed-bank-pointer", shader.words());
    }
}

/// A load, a store and an atomic through an address reach memory in both translation forms;
/// the segment form calls no translation function.
#[test]
fn address_accesses_emit_in_each_translation_form() {
    let operation = |opcode, destinations: &[u32], sources: &[Value]| Operation {
        opcode,
        destinations: destinations
            .iter()
            .map(|&local| Value::Local(local))
            .collect(),
        sources: sources.into(),
    };
    let [low, high] = [8, 9].map(|word| Value::ConstantBuffer { slot: 0, word });
    let store = Opcode::StoreAddress {
        volatility: Volatility::Plain,
        words: 1,
    };
    let graphs = [SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![Block {
                operations: vec![
                    operation(
                        Opcode::LoadAddress {
                            volatility: Volatility::Plain,
                            words: 1,
                        },
                        &[0],
                        &[low, high],
                    ),
                    operation(store, &[], &[low, high, Value::Local(0)]),
                    operation(
                        Opcode::AtomicAddress {
                            operation: crate::ir::AtomicOperation::Add,
                        },
                        &[1],
                        &[low, high, Value::Constant(1)],
                    ),
                    operation(store, &[], &[low, high, Value::Local(1)]),
                ],
                terminator: Terminator::Return,
            }],
        },
        phis: vec![vec![]],
    }];
    let mut host = capture::host(32);
    host.device_addresses = true;
    for (translation, translation_calls) in [
        (crate::AddressTranslation::Tables, 4),
        (crate::AddressTranslation::Segments, 0),
    ] {
        let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
        let mut allocator = BindingAllocator::new(constant::policy());
        registry
            .register_graph_constant_buffers(&mut allocator, &graphs)
            .unwrap();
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
                address_translation: translation,
                task_stage: crate::TaskStage::Native,
            },
        )
        .unwrap();
        let shader = emission::compute(
            &graphs,
            &[crate::context::FunctionRegisters {
                inputs: vec![],
                outputs: vec![],
            }],
            registry,
            &input,
        )
        .unwrap();
        assert_eq!(
            shader.metadata().global_addresses,
            crate::device_address::GlobalAddressUse::Write
        );
        assert_eq!(
            crate::device_address::address_accesses(shader.words()),
            translation_calls
        );
        if std::env::var_os("SPIRV_VAL").is_some() {
            crate::tests::common::spirv_val::validate(
                &format!("address-accesses-{translation:?}"),
                shader.words(),
            );
        }
    }
}

/// `if (c) exit; n = load(address); do { barrier; } while (n != 0)`: an
/// exited invocation runs the barrier loop, so it reads the trip count
/// through a translation that records no fault, while a live invocation
/// keeps the faulting one.
#[test]
fn exited_invocation_reads_loop_count_without_faulting() {
    use rspirv::dr::Operand;
    use rspirv::spirv::{Op, Scope};
    let [low, high] = [8, 9].map(|word| Value::ConstantBuffer { slot: 0, word });
    let barrier = Operation {
        opcode: Opcode::Synchronize {
            execution_scope: Some(Scope::Workgroup),
            memory_scope: Scope::Workgroup,
            semantics: rspirv::spirv::MemorySemantics::ACQUIRE_RELEASE
                | rspirv::spirv::MemorySemantics::WORKGROUP_MEMORY,
        },
        destinations: Box::new([]),
        sources: Box::new([]),
    };
    let plain = |operations, terminator| Block {
        operations,
        terminator,
    };
    let graphs = [SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![
                plain(
                    vec![],
                    Terminator::Branch {
                        condition: Value::Constant(1),
                        when_true: 1,
                        when_false: 2,
                    },
                ),
                plain(vec![], Terminator::Return),
                plain(
                    vec![
                        Operation {
                            opcode: Opcode::LoadAddress {
                                volatility: Volatility::Plain,
                                words: 1,
                            },
                            destinations: Box::new([Value::Local(0)]),
                            sources: Box::new([low, high]),
                        },
                        Operation {
                            opcode: Opcode::CompareNotEqual,
                            destinations: Box::new([Value::Local(1)]),
                            sources: Box::new([Value::Local(0), Value::Constant(0)]),
                        },
                    ],
                    Terminator::Jump(3),
                ),
                plain(
                    vec![barrier],
                    Terminator::Branch {
                        condition: Value::Local(1),
                        when_true: 3,
                        when_false: 4,
                    },
                ),
                plain(vec![], Terminator::Return),
            ],
        },
        phis: vec![vec![]; 5],
    }];
    let mut host = capture::host(32);
    host.device_addresses = true;
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut allocator = BindingAllocator::new(constant::policy());
    registry
        .register_graph_constant_buffers(&mut allocator, &graphs)
        .unwrap();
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
    let shader = emission::compute(
        &graphs,
        &[crate::context::FunctionRegisters {
            inputs: vec![],
            outputs: vec![],
        }],
        registry,
        &input,
    )
    .unwrap();
    crate::tests::common::spirv_val::validate("exited-address-count", shader.words());
    let module = rspirv::dr::load_words(shader.words()).unwrap();
    let ulong = module
        .types_global_values
        .iter()
        .find(|i| {
            i.class.opcode == Op::TypeInt
                && i.operands == [Operand::LiteralBit32(64), Operand::LiteralBit32(0)]
        })
        .and_then(|i| i.result_id)
        .unwrap();
    let calls = |function: &rspirv::dr::Function| -> Vec<(u32, u32)> {
        function
            .all_inst_iter()
            .filter(|i| i.class.opcode == Op::FunctionCall)
            .map(|i| (i.result_type.unwrap(), i.operands[0].unwrap_id_ref()))
            .collect()
    };
    // The entry calls two translations: the live read and the exited one.
    let entry = &module.functions[0];
    let translations: BTreeSet<u32> = calls(entry)
        .into_iter()
        .filter(|&(ty, _)| ty == ulong)
        .map(|(_, callee)| callee)
        .collect();
    assert_eq!(translations.len(), 2);
    // Exactly one of them records faults through a call of its own.
    let recording = module
        .functions
        .iter()
        .filter(|f| translations.contains(&f.def_id().unwrap()))
        .filter(|f| calls(f).iter().any(|&(ty, _)| ty != ulong))
        .count();
    assert_eq!(recording, 1);
}
