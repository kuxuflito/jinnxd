use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;

#[test]
fn compiler_calls_are_replaced_before_contexts_and_resources() {
    for line in
        include_str!("../../../tests/fixtures/shader-graphics-interlock-spirv.jsonl").lines()
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let input = capture::recorded(&record["input"], system::host(32));
        let preserved = input.clone();
        let result = crate::spirv::compile_graphics(&input).unwrap();
        assert_eq!(input, preserved);
        let fragment = &result.stages()[1];
        assert!(fragment.metadata().constant_buffers.is_empty());
        assert!(fragment.metadata().storage_buffers.is_empty());
        assert!(fragment.metadata().warnings.is_empty());
        let enabled = record["input"]["fragment_interlock"].as_bool().unwrap();
        assert_eq!(fragment.metadata().fragment_interlock, enabled);
        let module = rspirv::dr::load_words(fragment.words()).unwrap();
        assert_eq!(module.functions.len(), 1);
        let operations: Vec<_> = module
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.instructions)
            .map(|instruction| instruction.class.opcode)
            .collect();
        for opcode in [
            rspirv::spirv::Op::BeginInvocationInterlockEXT,
            rspirv::spirv::Op::EndInvocationInterlockEXT,
        ] {
            assert_eq!(
                operations
                    .iter()
                    .filter(|&&actual| actual == opcode)
                    .count(),
                usize::from(enabled)
            );
        }
        assert!(!operations.contains(&rspirv::spirv::Op::FunctionCall));
    }
}
