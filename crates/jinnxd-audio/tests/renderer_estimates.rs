//! Compares the five estimator versions' command processing time estimates
//! and the estimator selection with the recording, which estimated fully
//! built commands.
use jinnxd_audio::renderer::{
    EstimateError, EstimatedCommand, EstimatorVersion, ProcessingTimeEstimator,
    RendererConfiguration,
};
use serde_json::Value;
use std::collections::BTreeMap;

const VERSIONS: [EstimatorVersion; 5] = [
    EstimatorVersion::V1,
    EstimatorVersion::V2,
    EstimatorVersion::V3,
    EstimatorVersion::V4,
    EstimatorVersion::V5,
];

/// One captured command with owned inputs.
struct Case {
    samples: u32,
    buffers: u32,
    command: String,
    inputs: Value,
    volumes: [[f32; 24]; 2],
    forced: bool,
    expected: Vec<Value>,
}

impl Case {
    fn parse(record: &Value) -> Self {
        let inputs = record["inputs"].clone();
        let mut volumes = [[0.0; 24]; 2];
        if let Some(list) = inputs["volumes"].as_array() {
            for (i, pair) in list.iter().enumerate() {
                volumes[0][i] = f32::from_bits(pair[0].as_u64().unwrap() as u32);
                volumes[1][i] = f32::from_bits(pair[1].as_u64().unwrap() as u32);
            }
        }
        Self {
            samples: record["samples"].as_u64().unwrap() as u32,
            buffers: record["buffers"].as_u64().unwrap() as u32,
            command: record["command"].as_str().unwrap().to_owned(),
            inputs,
            volumes,
            forced: record["forced"].as_bool().unwrap_or(false),
            expected: record["results"].as_array().unwrap().clone(),
        }
    }

    fn input(&self, key: &str) -> u64 {
        self.inputs[key]
            .as_u64()
            .unwrap_or_else(|| panic!("{} lacks {key}", self.command))
    }

    fn flag(&self, key: &str) -> bool {
        self.inputs[key].as_bool().unwrap()
    }

    fn command(&self) -> EstimatedCommand<'_> {
        use EstimatedCommand as C;
        let channel_count = || self.input("channel_count") as u16;
        let count = |key| self.input(key) as u32;
        // Version 1 data source commands are per format and carry no quality.
        let source = |format, quality| C::DataSource {
            format,
            quality,
            sample_rate: count("sample_rate"),
            pitch: f32::from_bits(count("pitch")),
        };
        match self.command.as_str() {
            "ClearMixBuffer" => C::ClearMixBuffer,
            "DepopPrepare" => C::DepopPrepare,
            "Performance" => C::Performance,
            "VolumeRamp" => C::VolumeRamp,
            "PcmInt16DataSource" => source(2, 0),
            "PcmFloatDataSource" => source(5, 0),
            "AdpcmDataSource" => source(6, 0),
            "DataSourceVersion2" => source(self.input("format") as u8, self.input("quality") as u8),
            "BiquadFilter" => C::BiquadFilter,
            "MultiTapBiquadFilter" => C::MultiTapBiquadFilter,
            "BiquadFilterAndMix" => C::BiquadFilterAndMix {
                volume_ramp: self.flag("volume_ramp"),
            },
            "MultiTapBiquadFilterAndMix" => C::MultiTapBiquadFilterAndMix {
                volume_ramp: self.flag("volume_ramp"),
            },
            "Mix" => C::Mix,
            "MixRamp" => C::MixRamp,
            "MixRampGrouped" => C::MixRampGrouped {
                buffer_count: count("buffer_count"),
                volumes: &self.volumes,
            },
            "DepopForMixBuffers" => C::DepopForMixBuffers {
                buffer_count: count("buffer_count"),
            },
            "CopyMixBuffer" => C::CopyMixBuffer,
            "Volume" => C::Volume,
            "Delay" => C::Delay {
                channel_count: channel_count(),
            },
            "Reverb" => C::Reverb {
                channel_count: channel_count(),
            },
            "Reverb3d" => C::Reverb3d {
                channel_count: channel_count(),
            },
            "AuxiliaryBuffer" => C::AuxiliaryBuffer,
            "CaptureBuffer" => C::CaptureBuffer,
            "LimiterVersion1" => C::LimiterVersion1 {
                channel_count: channel_count(),
                effect_enabled: self.flag("effect_enabled"),
            },
            "LimiterVersion2" => C::LimiterVersion2 {
                channel_count: channel_count(),
                effect_enabled: self.flag("effect_enabled"),
                statistics_enabled: self.flag("statistics_enabled"),
            },
            "Compressor" => C::Compressor {
                channel_count: channel_count(),
                statistics_enabled: self.flag("statistics_enabled"),
            },
            "DownMixSurroundToStereo" => C::DownMixSurroundToStereo,
            "Upsample" => C::Upsample,
            "DeviceSink" => C::DeviceSink {
                input_count: count("input_count"),
            },
            "CircularBufferSink" => C::CircularBufferSink {
                input_count: count("input_count"),
            },
            "FillBuffer" => C::FillBuffer,
            other => panic!("unknown command {other}"),
        }
    }
}

/// The recorded exception name, without the `Exception` suffix, of an
/// estimate error.
fn exception(error: EstimateError) -> &'static str {
    match error {
        EstimateError::ChannelCount(_) | EstimateError::SampleFormat { .. } => "NotImplemented",
        EstimateError::GroupedBufferCount(_) => "IndexOutOfRange",
    }
}

#[derive(Debug, Default)]
struct Summary {
    estimates: usize,
    exceptions: BTreeMap<&'static str, usize>,
    commands: BTreeMap<String, usize>,
    forced: usize,
    revisions: usize,
    selected: [usize; 5],
}

fn replay(text: &str) -> Summary {
    let mut summary = Summary::default();
    for line in text.lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        let kind = record["kind"].as_str().unwrap();
        if kind.starts_with("estimator-version-") {
            let revision = record["revision"].as_i64().unwrap() as i32;
            let configuration = configuration(revision);
            let expected = record["version"].as_u64().unwrap() as usize;
            assert_eq!(
                EstimatorVersion::for_configuration(&configuration),
                VERSIONS[expected - 1],
                "revision {revision:#x}"
            );
            summary.revisions += 1;
            summary.selected[expected - 1] += 1;
            continue;
        }
        let case = Case::parse(&record);
        for (version, expected) in VERSIONS.iter().zip(&case.expected) {
            // REV8 selects both estimator version 3 and the version 2 data source
            // command, so each data source command meets only its own estimator
            // versions.
            let later = *version >= EstimatorVersion::V3;
            if case.command.ends_with("DataSource") && later
                || case.command == "DataSourceVersion2" && !later
            {
                continue;
            }
            let estimator = ProcessingTimeEstimator::new(*version, case.samples, case.buffers);
            let actual = estimator.estimate(case.command());
            let context = format!("{version:?} {line}");
            match actual {
                Ok(cost) => {
                    assert_eq!(Some(u64::from(cost)), expected.as_u64(), "{context}");
                    summary.estimates += 1;
                }
                Err(error) => {
                    assert_eq!(Some(exception(error)), expected.as_str(), "{context}");
                    *summary.exceptions.entry(exception(error)).or_default() += 1;
                }
            }
        }
        *summary.commands.entry(case.command.clone()).or_default() += 1;
        summary.forced += usize::from(case.forced);
    }
    summary
}

fn configuration(revision: i32) -> RendererConfiguration {
    let mut bytes = [0u8; RendererConfiguration::WIRE_SIZE];
    bytes[48..52].copy_from_slice(&revision.to_le_bytes());
    RendererConfiguration::parse(&bytes).unwrap()
}

fn assert_coverage(summary: &Summary, minimum_per_command: usize) {
    println!("{summary:?}");
    // Every estimated command kind and outcome must occur so a replay cannot pass by skipping one.
    assert_eq!(summary.commands.len(), 31, "{summary:?}");
    assert!(
        summary
            .commands
            .values()
            .all(|&count| count >= minimum_per_command),
        "{summary:?}"
    );
    assert!(summary.exceptions["NotImplemented"] > 0, "{summary:?}");
    assert!(summary.exceptions["IndexOutOfRange"] > 0, "{summary:?}");
    assert!(summary.forced > 0, "{summary:?}");
    assert!(
        summary.selected.iter().all(|&count| count > 0),
        "{summary:?}"
    );
}

#[test]
fn estimates_and_versions_match_the_recording() {
    let summary = replay(include_str!(
        "../../../tests/fixtures/audio-renderer-estimates.jsonl"
    ));
    assert_coverage(&summary, 4);
    assert!(summary.estimates > 5000, "{summary:?}");
}

/// The full corpus, recorded from a reference implementation into
/// `target/renderer-reference`.
#[test]
#[ignore = "requires the regenerated full corpus under target/renderer-reference"]
fn full_estimate_corpus_matches_the_recording() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/renderer-reference/audio-renderer-estimates-full.jsonl"
    );
    let summary = replay(&std::fs::read_to_string(path).unwrap());
    assert_coverage(&summary, 1000);
    assert!(summary.revisions > 4000, "{summary:?}");
}

#[test]
fn configuration_selects_the_estimator_and_its_counts() {
    let mut configuration = configuration(RendererConfiguration::BASE_REVISION + (10 << 24));
    configuration.sample_count = 160;
    configuration.mix_buffer_count = 10;
    let estimator = ProcessingTimeEstimator::for_configuration(&configuration);
    assert_eq!(estimator.version(), EstimatorVersion::V4);
    // Version 3 and later cost a clear by the configured mix buffer count.
    assert_eq!(
        estimator.estimate(EstimatedCommand::ClearMixBuffer),
        Ok((266.65f32 * 10.0) as u32)
    );
}

#[test]
fn unknown_formats_fault_in_every_version() {
    // Below REV8 command generation faults for a format without a version 1
    // command; from REV8 the version 2 data source command faults for it.
    for version in VERSIONS {
        let estimator = ProcessingTimeEstimator::new(version, 240, 24);
        for format in [0, 1, 3, 4, 7, 255] {
            let command = EstimatedCommand::DataSource {
                format,
                quality: 0,
                sample_rate: 48000,
                pitch: 1.0,
            };
            assert_eq!(
                estimator.estimate(command),
                Err(EstimateError::SampleFormat { format, quality: 0 }),
                "{version:?}"
            );
        }
    }
}
