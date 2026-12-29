use crate::guest::{DecodedInstruction, ExecutionMode};

#[test]
fn a32_flag_destinations_continue_and_pc_ends_native_flow() {
    use crate::guest::NativeBoundary;
    for word in [0xee1dff70, 0xeef1fa10] {
        let instruction = DecodedInstruction::decode(ExecutionMode::Arm, word).unwrap();
        assert_eq!(instruction.native_boundary(), NativeBoundary::Continue);
        assert!(
            instruction.ends_block(),
            "legacy system policy remains terminal"
        );
    }
    for word in [0xe10ff000, 0xec50ff0e, 0xec5f0f0e] {
        assert_eq!(
            DecodedInstruction::decode(ExecutionMode::Arm, word)
                .unwrap()
                .native_boundary(),
            NativeBoundary::Flow
        );
    }
}
