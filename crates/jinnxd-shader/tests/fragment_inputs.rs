use crate::tests::common::graphics_capture as capture;
use crate::tests::common::spirv_val;
use crate::tests::common::system_capture as system;

use crate::{Stage, spirv::compile_graphics};
use rspirv::dr::Operand;
use rspirv::spirv::{BuiltIn, Decoration, Op};

/// SHFL.BFLY R0, R2, 1, 0x1f, which reads the lane index.
const SHUFFLE: u64 = (0x3bc4 << 50)
    | (2 << 8)
    | (7 << 16)
    | (1 << 20)
    | (1 << 28)
    | (1 << 29)
    | (3 << 30)
    | (0x1f << 34);
/// S2R R0, SR_EQMASK.
const EQUAL_MASK: u64 = 0xf0c8_0000_0007_0000 | (56 << 20);

/// AST of R0-R3 to the position, so a vertex result is used.
const STORE_POSITION: u64 = 0xeff1_8000_0707_ff00;

/// Vertex and fragment modules, with `code` writing R0 in the given stage.
fn compile(stage: Stage, code: u64) -> [Box<[u32]>; 2] {
    let setup = capture::mov(2, 1f32.to_bits());
    let plain = [capture::EXIT];
    let vertex = [setup, code, STORE_POSITION, capture::EXIT];
    let fragment = [setup, code, capture::EXIT];
    let (vertex, fragment) = if stage == Stage::Vertex {
        (&vertex[..], &plain[..])
    } else {
        (&plain[..], &fragment[..])
    };
    let input = capture::group(
        system::host(32),
        capture::stage(Stage::Vertex, vertex, capture::state(), 0, 0),
        capture::stage(Stage::Fragment, fragment, capture::state(), 1, 0),
    );
    let program = compile_graphics(&input).unwrap();
    [Stage::Vertex, Stage::Fragment].map(|stage| {
        program
            .stages()
            .iter()
            .find(|shader| shader.stage() == stage)
            .unwrap()
            .words()
            .into()
    })
}

/// Decorations of the variable that carries `builtin`.
fn decorations(words: &[u32], builtin: BuiltIn) -> Vec<Decoration> {
    let module = rspirv::dr::load_words(words).unwrap();
    let decorates = |op: &&rspirv::dr::Instruction| op.class.opcode == Op::Decorate;
    let variable = module
        .annotations
        .iter()
        .filter(decorates)
        .find(|op| {
            op.operands[1..]
                == [
                    Operand::Decoration(Decoration::BuiltIn),
                    Operand::BuiltIn(builtin),
                ]
        })
        .map(|op| op.operands[0].clone())
        .unwrap();
    module
        .annotations
        .iter()
        .filter(decorates)
        .filter(|op| op.operands[0] == variable)
        .map(|op| match op.operands[1] {
            Operand::Decoration(decoration) => decoration,
            _ => unreachable!(),
        })
        .collect()
}

#[test]
fn integer_built_in_inputs_are_flat_in_fragment_shaders_only() {
    for (code, builtin) in [
        (SHUFFLE, BuiltIn::SubgroupLocalInvocationId),
        (EQUAL_MASK, BuiltIn::SubgroupEqMask),
    ] {
        let [_, fragment] = compile(Stage::Fragment, code);
        assert!(
            decorations(&fragment, builtin).contains(&Decoration::Flat),
            "{builtin:?}"
        );
        let [vertex, _] = compile(Stage::Vertex, code);
        assert!(
            !decorations(&vertex, builtin).contains(&Decoration::Flat),
            "{builtin:?}"
        );
    }
}

#[test]
#[ignore = "requires spirv-val"]
fn integer_built_in_fragment_inputs_validate() {
    for (name, code) in [("lane", SHUFFLE), ("mask", EQUAL_MASK)] {
        let [_, fragment] = compile(Stage::Fragment, code);
        spirv_val::validate(&format!("fragment-{name}"), &fragment);
        let [vertex, _] = compile(Stage::Vertex, code);
        spirv_val::validate(&format!("vertex-{name}"), &vertex);
    }
}
