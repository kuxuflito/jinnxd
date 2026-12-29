use super::assemble_function;
use crate::{
    DiscoveryInput, Stage,
    cfg::Terminator,
    ir::{Opcode, Value},
    maxwell::{AssemblyError, discover},
};

fn mov(register: u8, value: u32) -> u64 {
    0x0100_0000_0007_f000 | (u64::from(value) << 20) | u64::from(register)
}
fn branch(address: u64, target: u64, predicate: u8) -> u64 {
    0xe240_0000_0000_000f
        | ((target.wrapping_sub(address + 8) & 0xff_ffff) << 20)
        | (u64::from(predicate) << 16)
}

fn call(address: u64, target: u64) -> u64 {
    0xe260_0000_0000_0040 | ((target.wrapping_sub(address + 8) & 0xff_ffff) << 20)
}

#[test]
fn ordinary_calls_require_an_unambiguous_captured_function() {
    let words = [
        0,
        call(8, 32),
        call(16, 40),
        0xe300_0000_0007_000f,
        0,
        mov(1, 9),
        0xe320_0000_0007_000f,
    ];
    let program = discover(&DiscoveryInput::capture(&words, &[], Stage::Compute)).unwrap();
    assert_eq!(
        crate::maxwell::assemble_raw_program(&program, None)
            .and_then(crate::maxwell::finalize_program),
        Err(AssemblyError::AmbiguousFunction(40))
    );

    let words = [
        0,
        call(8, 40),
        0xe300_0000_0007_000f,
        0,
        0,
        mov(1, 9),
        0xe320_0000_0007_000f,
    ];
    let mut program = discover(&DiscoveryInput::capture(&words, &[], Stage::Compute)).unwrap();
    program.functions.retain(|function| function.address != 40);
    assert_eq!(
        crate::maxwell::assemble_raw_program(&program, None)
            .and_then(crate::maxwell::finalize_program),
        Err(AssemblyError::MissingFunction(40))
    );
}

#[test]
fn multiple_reconvergence_targets_form_a_closed_graph() {
    let push = |address: u64, target: u64| {
        0xe290_0000_0007_0000 | ((target.wrapping_sub(address + 8) & 0xff_ffff) << 20)
    };
    let words = [
        0,
        mov(1, 1),
        0x38f0_0000_0017_0100,
        branch(24, 72, 0),
        0,
        push(40, 136),
        branch(48, 104, 7),
        u64::MAX,
        0,
        push(72, 168),
        branch(80, 104, 7),
        u64::MAX,
        0,
        0xf0f8_0000_0007_000f,
        u64::MAX,
        u64::MAX,
        0,
        mov(4, 11),
        0xe300_0000_0007_000f,
        u64::MAX,
        0,
        mov(4, 22),
        0xe300_0000_0007_000f,
    ];
    let program = discover(&DiscoveryInput::capture(&words, &[], Stage::Compute)).unwrap();
    let assembled = assemble_function(&program.functions[0], true).unwrap();
    let order = assembled.graph.order().unwrap();
    assert_eq!(order.postorder.len(), assembled.graph.blocks.len());
}

#[test]
fn push_predicate_bits_do_not_become_ordinary_function_inputs() {
    use crate::{context::register_context, ir::Register};
    for (push, pop) in [
        (0xe290_0000_0000_0000, 0xf0f8_0000_0007_000f),
        (0xe2a0_0000_0000_0000, 0xe340_0000_0007_000f),
        (0xe2b0_0000_0000_0000, 0xe350_0000_0007_000f),
    ] {
        for inverted in [false, true] {
            let words = [
                0,
                push | (24 << 20) | (6 << 16) | (u64::from(inverted) << 19),
                pop,
                0xe320_0000_0007_000f,
                0,
                mov(4, 1),
                0xe320_0000_0007_000f,
            ];
            let program = discover(&DiscoveryInput::capture(&words, &[], Stage::Compute)).unwrap();
            let function = assemble_function(&program.functions[0], false).unwrap();
            let context = register_context(&function.graph).unwrap();
            assert!(
                !context.inputs.contains(&Register::Predicate(6)),
                "NoPred push read P6"
            );
        }
    }
}

#[test]
fn predication_splits_control_flow_before_mutating_the_guard() {
    let words = [
        0,
        mov(1, 0),
        mov(2, 127),
        0x5cf0_0000_0020_0100,
        0,
        0xe300_0000_0007_000f,
    ];
    let program = discover(&DiscoveryInput::capture(&words, &[], Stage::Compute)).unwrap();
    let graph = assemble_function(&program.functions[0], true)
        .unwrap()
        .graph;
    graph.order().unwrap();
    let branch = graph
        .blocks
        .iter()
        .find(|block| matches!(block.terminator, Terminator::Branch { .. }))
        .unwrap();
    assert!(
        branch
            .operations
            .iter()
            .all(|op| op.opcode != Opcode::ConditionalSelect)
    );
    assert!(matches!(
        branch.terminator,
        Terminator::Branch {
            condition: Value::Register(_),
            ..
        }
    ));
}

#[test]
fn loop_and_dead_predicate_targets_form_a_closed_graph() {
    let words = [
        0,
        mov(1, 0),
        mov(2, 3),
        0x3810_0000_0017_0101,
        0,
        0x5b62_0380_0027_0107,
        branch(48, 24, 0),
        0x5c98_0780_0017_0004,
        0,
        0xe300_0000_0007_000f,
    ];
    let program = discover(&DiscoveryInput::capture(&words, &[], Stage::Compute)).unwrap();
    let graph = assemble_function(&program.functions[0], true)
        .unwrap()
        .graph;
    let order = graph.order().unwrap();
    assert_eq!(order.postorder.len(), graph.blocks.len());
    assert!(
        order
            .predecessors
            .iter()
            .any(|incoming| incoming.len() == 2)
    );

    let dead = [
        0,
        branch(8, 40, 7) | (1 << 19),
        mov(0, 7),
        0xe300_0000_0007_000f,
        0,
        mov(0, 9),
        0xe300_0000_0007_000f,
    ];
    let program = discover(&DiscoveryInput::capture(&dead, &[], Stage::Compute)).unwrap();
    let graph = assemble_function(&program.functions[0], true)
        .unwrap()
        .graph;
    assert!(
        !graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .flat_map(|op| op.sources.iter())
            .any(|value| *value == Value::Constant(9))
    );
}
