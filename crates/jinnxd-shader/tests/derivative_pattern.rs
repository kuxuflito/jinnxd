use crate::tests::common::graphics_capture as capture;
use crate::tests::common::spirv_val;
use crate::tests::common::system_capture as system;

use rspirv::spirv::{Capability, Op};

fn derivative_fragment() -> Box<[u32]> {
    let record: serde_json::Value = serde_json::from_str(
        include_str!("../../../tests/fixtures/shader-derivative-pattern-spirv.jsonl").trim(),
    )
    .unwrap();
    let input = capture::recorded(&record["input"], system::host(32));
    let compiled = crate::spirv::compile_graphics(&input).unwrap();
    let fragment = &compiled.stages()[1];
    assert!(fragment.metadata().subgroup.is_none());
    fragment.words().into()
}

#[test]
fn xor_swizzle_callers_become_fine_fragment_derivatives() {
    let module = rspirv::dr::load_words(derivative_fragment()).unwrap();
    let opcodes: Vec<_> = module
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.instructions)
        .map(|instruction| instruction.class.opcode)
        .collect();
    // FSWZADD derivatives are per quad row and column, so the host must not
    // choose coarse derivatives for them.
    assert!(opcodes.contains(&Op::DPdxFine));
    assert!(opcodes.contains(&Op::DPdyFine));
    assert!(!opcodes.contains(&Op::DPdx));
    assert!(!opcodes.contains(&Op::DPdy));
    assert!(module.capabilities.iter().any(|instruction| {
        instruction.operands[0] == rspirv::dr::Operand::Capability(Capability::DerivativeControl)
    }));
    assert!(!opcodes.contains(&Op::GroupNonUniformShuffle));
}

#[test]
#[ignore = "requires spirv-val"]
fn fine_derivative_fragment_validates() {
    spirv_val::validate("fine-derivative", &derivative_fragment());
}
