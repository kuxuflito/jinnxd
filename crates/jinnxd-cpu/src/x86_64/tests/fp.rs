#[test]
fn memory_fast_path_excludes_arithmetic_and_system_encodings() {
    for word in [
        0x1e222820, 0x1e22c020, 0x1ee04020, 0x1ea01000, 0x1ee01000, 0xd53b4200, 0xd51b4200, 0,
    ] {
        assert!(
            crate::guest::DecodedInstruction::decode(crate::guest::ExecutionMode::A64, word)
                .ok()
                .filter(|decoded| matches!(decoded.semantics(), crate::guest::Semantics::Memory(_)))
                .is_none(),
            "{word:08x}"
        );
    }
}
