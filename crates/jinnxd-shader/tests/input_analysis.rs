use crate::tests::common::graphics_capture as capture;
use crate::tests::common::system_capture as system;

use crate::spirv::compile_graphics;

#[test]
fn normalized_vertex_inputs_match_the_recorded_consumers() {
    for line in include_str!("../../../tests/fixtures/shader-input-analysis-spirv.jsonl").lines() {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = record["input"]["id"].as_str().unwrap();
        let captured = capture::recorded(&record["input"], system::host(32));
        let unchanged = captured.clone();
        let program = compile_graphics(&captured).unwrap_or_else(|error| panic!("{id}: {error}"));
        let recorded = &record["stages"][0];
        let usage = program.stages()[0].metadata().vertex_inputs.unwrap();
        assert_eq!(
            (usage.integer, usage.float),
            (
                recorded["integer_used_input_attributes"].as_u64().unwrap() as u32,
                recorded["float_used_input_attributes"].as_u64().unwrap() as u32,
            ),
            "{id}"
        );
        assert_eq!((usage.signed | usage.unsigned) & !usage.integer, 0, "{id}");
        assert!(
            program.stages()[1].metadata().vertex_inputs.is_none(),
            "{id}: fragment"
        );
        assert_eq!(captured, unchanged, "{id}: immutable capture");
    }
}

#[test]
fn raw_warp_helpers_keep_input_value_index_and_mask_opaque() {
    let mut mismatches = Vec::new();
    for line in include_str!("../../../tests/fixtures/shader-compiler-boundary-spirv.jsonl").lines()
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        if record["input"]["analyze_vertex_inputs"].as_bool() != Some(true) {
            continue;
        }
        let id = record["input"]["id"].as_str().unwrap();
        let captured = capture::recorded(&record["input"], system::host(32));
        let program = compile_graphics(&captured).unwrap_or_else(|error| panic!("{id}: {error}"));
        let recorded = &record["stages"][0];
        let expected = (
            recorded["integer_used_input_attributes"].as_u64().unwrap() as u32,
            recorded["float_used_input_attributes"].as_u64().unwrap() as u32,
        );
        let actual = program.stages()[0]
            .metadata()
            .vertex_inputs
            .map(|usage| (usage.integer, usage.float));
        if actual != Some(expected) {
            mismatches.push((id.to_owned(), actual, Some(expected)));
        }
    }
    assert!(
        mismatches.is_empty(),
        "raw shuffle input use: {mismatches:?}"
    );
}
