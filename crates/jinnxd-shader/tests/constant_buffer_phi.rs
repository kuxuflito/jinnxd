//! A constant-buffer operand that reaches the program only through a phi or a branch
//! condition still declares its buffer. Phi removal copies each phi source in its
//! predecessor, and the copy loads the buffer like any operand. Conditions are scanned to keep
//! registration consistent with the validator, although guest code cannot produce a
//! constant-buffer condition.
use crate::tests::common::constant_capture as constant;
use crate::tests::common::emission;
use crate::tests::common::graphics_capture;
use crate::tests::common::spirv_val;
use crate::tests::common::system_capture as capture;
use crate::{BindingAllocator, Stage};

use crate::{
    BufferDescriptor, CompilationInput, CompileOptions, ComputeState, ResourceRegistry,
    StageCapture,
    cfg::{Block, ControlFlowGraph, Terminator},
    context::FunctionRegisters,
    ir::Value,
    spirv::{compile_compute, compile_graphics},
    ssa::SsaGraph,
};

const EXIT: u64 = 0xe300_0000_0007_000f;
/// S2R R14, SR_TID.X.
const LANE: u64 = (0x3c32u64 << 50) | (33 << 20) | (7 << 16) | 14;
/// ISETP P0 from R14 and R2.
const COMPARE_LANE: u64 = 0x5b62_0380_0027_0e07;
/// ISETP P0 from R0 and R2.
const COMPARE_INPUT: u64 = 0x5b62_0380_0027_0007;
/// STS.32 [RZ], R16.
const STORE_SHARED: u64 = (0x3bd6u64 << 50) | (4 << 48) | (255 << 8) | (7 << 16) | 16;
/// ALD.128 R0, a[0x80].
const LOAD_INPUT: u64 = 0xefd9_8000_0807_ff00;
/// AST.128 a[0x70] (position), R0.
const STORE_POSITION: u64 = 0xeff1_8000_0707_ff00;
const SLOT: u8 = 11;
const WORD: u64 = 0x5d;

fn mov(register: u8, value: u32) -> u64 {
    0x0100_0000_0007_f000 | (u64::from(value) << 20) | u64::from(register)
}

/// MOV Rd, c[SLOT][WORD * 4].
fn mov_constant(register: u8) -> u64 {
    0x4c98_0780_0007_0000 | (u64::from(SLOT) << 34) | (WORD << 20) | u64::from(register)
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

/// The two arms write `register` with a constant-buffer word or an immediate; the join
/// is a phi whose only reference to the buffer is its incoming value.
fn select(compare: u64, register: u8) -> [u64; 6] {
    [
        mov(2, 1),
        compare,
        branch(3, 6, 0),
        mov_constant(register),
        branch(5, 7, 7),
        mov(register, 16),
    ]
}

fn declared(descriptors: &[BufferDescriptor]) -> Vec<u8> {
    descriptors.iter().map(|d| d.slot).collect()
}

fn check_module(name: &str, words: &[u32]) {
    rspirv::dr::load_words(words).unwrap();
    if std::env::var_os("SPIRV_VAL").is_some() {
        spirv_val::validate(name, words);
    }
}

fn compute_input(instructions: &[u64]) -> CompilationInput {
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
            constant::resources(1 << SLOT),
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
    .unwrap()
}

#[test]
fn compute_phi_constant_buffer_source_declares_the_buffer() {
    let mut instructions = vec![LANE];
    instructions.extend(select(COMPARE_LANE, 16));
    instructions.extend([STORE_SHARED, EXIT]);
    let artifact = compile_compute(&compute_input(&instructions)).unwrap();
    assert_eq!(declared(&artifact.metadata().constant_buffers), [SLOT]);
    check_module("constant-buffer-phi-compute", artifact.words());
}

#[test]
fn loop_back_edge_constant_buffer_source_declares_the_buffer() {
    // R16 enters the loop as 16 and returns along the back edge as the constant-buffer word.
    let instructions = [
        LANE,
        mov(2, 1),
        mov(16, 16),
        STORE_SHARED,
        mov_constant(16),
        COMPARE_LANE,
        branch(6, 3, 0),
        EXIT,
    ];
    let artifact = compile_compute(&compute_input(&instructions)).unwrap();
    assert_eq!(declared(&artifact.metadata().constant_buffers), [SLOT]);
    check_module("constant-buffer-phi-loop", artifact.words());
}

#[test]
fn branch_condition_constant_buffer_declares_the_buffer() {
    // Guest code cannot produce a constant-buffer condition, so the SSA graph is built
    // directly to check that registration stays consistent with the validator.
    let graph = SsaGraph {
        graph: ControlFlowGraph {
            blocks: vec![
                Block {
                    operations: vec![],
                    terminator: Terminator::Branch {
                        condition: Value::ConstantBuffer {
                            slot: SLOT,
                            word: WORD as u32,
                        },
                        when_true: 1,
                        when_false: 2,
                    },
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Jump(2),
                },
                Block {
                    operations: vec![],
                    terminator: Terminator::Return,
                },
            ],
        },
        phis: vec![vec![]; 3],
    };
    let mut registry = ResourceRegistry::new(Stage::Compute, false, false);
    let mut allocator = BindingAllocator::new(constant::policy());
    let graphs = [graph];
    registry
        .register_graph_constant_buffers(&mut allocator, &graphs)
        .unwrap();
    let shader = emission::compute(
        &graphs,
        &[FunctionRegisters {
            inputs: vec![],
            outputs: vec![],
        }],
        registry,
        &compute_input(&[EXIT]),
    )
    .unwrap();
    assert_eq!(declared(&shader.metadata().constant_buffers), [SLOT]);
    check_module("constant-buffer-condition", shader.words());
}

#[test]
fn vertex_phi_constant_buffer_source_declares_the_buffer() {
    let mut instructions = vec![LOAD_INPUT];
    instructions.extend(select(COMPARE_INPUT, 0));
    instructions.extend([STORE_POSITION, EXIT]);
    let state = graphics_capture::state();
    let input = graphics_capture::group(
        capture::host(32),
        graphics_capture::stage(Stage::Vertex, &instructions, state.clone(), 0, 0),
        graphics_capture::stage(Stage::Fragment, &[EXIT], state, 0, 0),
    );
    let program = compile_graphics(&input).unwrap();
    let vertex = &program.stages()[0];
    assert_eq!(vertex.stage(), Stage::Vertex);
    assert_eq!(declared(&vertex.metadata().constant_buffers), [SLOT]);
    check_module("constant-buffer-phi-vertex", vertex.words());
}
