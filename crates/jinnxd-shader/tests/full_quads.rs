use crate::tests::common::graphics_capture as capture;
use crate::tests::common::spirv_val;
use crate::tests::common::system_capture as system;

use crate::{Stage, spirv::compile_graphics};
use rspirv::dr::Operand;
use rspirv::spirv::{Capability, ExecutionMode};

/// SHFL.BFLY R0, R2, 1, 0x1f.
const SHUFFLE: u64 = (0x3bc4 << 50)
    | (2 << 8)
    | (7 << 16)
    | (1 << 20)
    | (1 << 28)
    | (1 << 29)
    | (3 << 30)
    | (0x1f << 34);
/// VOTE.ALL R0, P0, P0.
const VOTE: u64 = 0x50d8_0000_0007_0000;

fn host(quad_control: bool) -> crate::HostCapabilities {
    let mut host = system::host(32);
    host.quad_control = quad_control;
    host
}

fn compile(quad_control: bool, vertex: &[u64], fragment: &[u64]) -> [Box<[u32]>; 2] {
    let input = capture::group(
        host(quad_control),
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

fn fragment(quad_control: bool, code: &[u64]) -> Box<[u32]> {
    let [_, fragment] = compile(quad_control, &[capture::EXIT], code);
    fragment
}

/// Whether the module declares the quad-control capability, its extension and
/// the full-quads execution mode on its entry point.
fn full_quads(words: &[u32]) -> [bool; 3] {
    let module = rspirv::dr::load_words(words).unwrap();
    let entry = module.entry_points[0].operands[1].clone();
    [
        module
            .capabilities
            .iter()
            .any(|op| op.operands[0] == Operand::Capability(Capability::QuadControlKHR)),
        module
            .extensions
            .iter()
            .any(|op| op.operands[0] == Operand::LiteralString("SPV_KHR_quad_control".into())),
        module.execution_modes.iter().any(|op| {
            op.operands[0] == entry
                && op.operands[1] == Operand::ExecutionMode(ExecutionMode::RequireFullQuadsKHR)
        }),
    ]
}

fn derivative_fragment(quad_control: bool) -> Box<[u32]> {
    let record: serde_json::Value = serde_json::from_str(
        include_str!("../../../tests/fixtures/shader-derivative-pattern-spirv.jsonl").trim(),
    )
    .unwrap();
    let program =
        compile_graphics(&capture::recorded(&record["input"], host(quad_control))).unwrap();
    let fragment = &program.stages()[1];
    assert_eq!(fragment.stage(), Stage::Fragment);
    assert!(fragment.metadata().subgroup.is_none());
    fragment.words().into()
}

#[test]
fn fragment_shuffle_and_vote_use_supported_full_quads() {
    for code in [
        [capture::mov(2, 1f32.to_bits()), SHUFFLE, capture::EXIT],
        [capture::mov(2, 1f32.to_bits()), VOTE, capture::EXIT],
    ] {
        assert_eq!(full_quads(&fragment(true, &code)), [true; 3]);
        assert_eq!(full_quads(&fragment(false, &code)), [false; 3]);
    }
}

#[test]
fn unaffected_stages_and_programs_keep_partial_quads() {
    let plain = [capture::mov(0, 1f32.to_bits()), capture::EXIT];
    assert_eq!(full_quads(&fragment(true, &plain)), [false; 3]);
    for code in [
        [capture::mov(2, 1f32.to_bits()), SHUFFLE, capture::EXIT],
        [capture::mov(2, 1f32.to_bits()), VOTE, capture::EXIT],
    ] {
        let [vertex, fragment] = compile(true, &code, &plain);
        assert_eq!(full_quads(&vertex), [false; 3]);
        assert_eq!(full_quads(&fragment), [false; 3]);
    }
}

#[test]
fn shuffles_folded_into_derivatives_still_require_full_quads() {
    // The decision follows the decoded instructions, so a SHFL that optimization turns into a
    // derivative still counts.
    assert_eq!(full_quads(&derivative_fragment(true)), [true; 3]);
    assert_eq!(full_quads(&derivative_fragment(false)), [false; 3]);
}

#[test]
#[ignore = "requires spirv-val"]
fn full_quad_fragments_validate() {
    for (name, code) in [("shuffle", SHUFFLE), ("vote", VOTE)] {
        spirv_val::validate(
            &format!("full-quads-{name}"),
            &fragment(
                true,
                &[capture::mov(2, 1f32.to_bits()), code, capture::EXIT],
            ),
        );
    }
    spirv_val::validate("full-quads-derivative", &derivative_fragment(true));
}
