use jinnxd_audio::renderer::{RendererConfiguration, RendererState};
use serde_json::Value;

fn bytes(record: &Value, field: &str) -> Vec<u8> {
    record[field]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_u64().unwrap() as u8)
        .collect()
}

fn configuration(revision: i32) -> RendererConfiguration {
    let mut bytes = [0; RendererConfiguration::WIRE_SIZE];
    for (offset, value) in [(0, 48000u32), (4, 240), (8, 2), (16, 1), (20, 1)] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes[48..].copy_from_slice(
        &RendererConfiguration::BASE_REVISION
            .wrapping_add(revision << 24)
            .to_le_bytes(),
    );
    RendererConfiguration::parse(&bytes).unwrap()
}

#[test]
fn empty_graph_updates_and_partial_errors_match_recording() {
    let records: Vec<Value> = include_str!("../../../tests/fixtures/audio-renderer.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let mut cases = 0;
    for revision in [1, 5, 7, 15] {
        let config = configuration(revision);
        let mut state = RendererState::new(
            config,
            jinnxd_audio::renderer::RendererPlatform::Switch,
            20480,
        )
        .unwrap();
        for record in records
            .iter()
            .filter(|record| record["kind"] == "update" && record["revision"] == revision)
        {
            let input = bytes(record, "input");
            let expected = bytes(record, "output");
            let mut output = vec![0x5a; expected.len()];
            let result = state.update(&input, &mut output, &mut []).unwrap();
            assert_eq!(
                result,
                record["result"].as_u64().unwrap() as u32,
                "REV{revision} {}",
                record["test"]
            );
            assert_eq!(output, expected, "REV{revision} {}", record["test"]);
            cases += 1;
        }
    }
    assert_eq!(cases, 32);
}

#[test]
fn initialization_checks_and_session_controls() {
    let config = configuration(5);
    let mut invalid = config;
    invalid.revision = RendererConfiguration::BASE_REVISION.wrapping_add(16 << 24);
    assert_eq!(
        RendererState::new(invalid, jinnxd_audio::renderer::RendererPlatform::Switch, 0)
            .unwrap_err()
            .result_code(),
        Some(1177)
    );
    assert_eq!(
        RendererState::new(
            config,
            jinnxd_audio::renderer::RendererPlatform::Switch,
            20479
        )
        .unwrap_err()
        .result_code(),
        Some(2201)
    );
    let mut state = RendererState::new(
        config,
        jinnxd_audio::renderer::RendererPlatform::Switch,
        20480,
    )
    .unwrap();
    assert!(!state.active());
    assert_eq!(state.rendering_time_limit(), 100);
    assert_eq!(state.voice_drop_parameter(), 1.0);
    state.set_rendering_time_limit(u32::MAX);
    assert_eq!(state.rendering_time_limit(), u32::MAX);
    state.set_voice_drop_parameter(f32::NAN);
    assert!(state.voice_drop_parameter().is_nan());
    state.set_voice_drop_parameter(-1.0);
    assert_eq!(state.voice_drop_parameter(), 0.0);
    state.set_voice_drop_parameter(5.0);
    assert_eq!(state.voice_drop_parameter(), 4.0);
    state.start();
    assert!(state.active());
    state.stop();
    assert!(!state.active());
}
