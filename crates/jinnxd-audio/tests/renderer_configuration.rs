use jinnxd_audio::renderer::{RendererConfiguration, RendererState};
use serde_json::Value;

#[test]
fn work_buffer_sizes_and_revisions_match_the_recording() {
    let mut cases = 0;
    for line in include_str!("../../../tests/fixtures/audio-renderer.jsonl").lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        if record["kind"] != "size" {
            continue;
        }
        let bytes: Vec<u8> = record["configuration"]
            .as_array()
            .unwrap()
            .iter()
            .map(|byte| byte.as_u64().unwrap() as u8)
            .collect();
        let config = RendererConfiguration::parse(&bytes).unwrap();
        assert_eq!(config.valid_revision(), record["valid"].as_bool().unwrap());
        assert_eq!(
            config.work_buffer_size(),
            record["size"].as_u64().unwrap(),
            "{config:?}"
        );
        cases += 1;
    }
    assert_eq!(cases, 144);
}

#[test]
fn packed_configuration_and_revision_bounds() {
    let mut bytes = [0; RendererConfiguration::WIRE_SIZE];
    for offset in (0..32).step_by(4).chain((36..52).step_by(4)) {
        bytes[offset..offset + 4].copy_from_slice(&(offset as u32 + 1).to_le_bytes());
    }
    bytes[32] = 0xff;
    bytes[33] = 0xa5;
    bytes[34] = 1;
    bytes[35] = 2;
    let mut config = RendererConfiguration::parse(&bytes).unwrap();
    assert_eq!(config.sample_rate, 1);
    assert_eq!(config.performance_frame_count, 29);
    assert!(config.voice_drop_enabled);
    assert_eq!(config.rendering_device, 1);
    assert_eq!(config.execution_mode, 2);
    assert_eq!(config.splitter_count, 37);
    assert_eq!(config.external_context_size, 45);
    assert!(RendererConfiguration::parse(&bytes[..51]).is_none());
    for revision in [-1i32, 0, 1, 2, 15, 16, 127] {
        config.revision = RendererConfiguration::BASE_REVISION.wrapping_add(revision << 24);
        assert_eq!(config.revision_number(), revision);
        assert_eq!(config.valid_revision(), revision <= 15);
        assert_eq!(config.supports_revision(2), revision >= 2);
    }
    // A revision without the magic gives a negative revision number by signed
    // subtraction, which counts as valid.
    config.revision = 0;
    assert!(config.valid_revision());
}

#[test]
fn initialization_with_truncated_backing_matches_the_recording() {
    let mut cases = 0;
    for line in include_str!("../../../tests/fixtures/audio-renderer.jsonl").lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        if record["kind"] != "capacity" {
            continue;
        }
        let declared = record["declared"].as_u64().unwrap();
        let backing = record["backing"].as_u64().unwrap();
        // `RendererState::new` takes only the declared length. Records whose
        // backing differs from it sign-extended from 32 bits check a separate
        // backing length and are skipped.
        if declared as i32 as u64 != backing {
            continue;
        }
        let bytes: Vec<u8> = record["configuration"]
            .as_array()
            .unwrap()
            .iter()
            .map(|byte| byte.as_u64().unwrap() as u8)
            .collect();
        let config = RendererConfiguration::parse(&bytes).unwrap();
        assert_eq!(config.work_buffer_size(), record["query"].as_u64().unwrap());
        let result = RendererState::new(
            config,
            jinnxd_audio::renderer::RendererPlatform::Switch,
            declared,
        )
        .map(|_| 0)
        .unwrap_or_else(|fault| fault.result_code().unwrap());
        assert_eq!(
            result,
            record["result"].as_u64().unwrap() as u32,
            "{}",
            record["test"]
        );
        cases += 1;
    }
    assert_eq!(cases, 16);
}
