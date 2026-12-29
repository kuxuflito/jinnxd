use jinnxd_audio::opus::*;
use jinnxd_audio::result::{INVALID_LENGTH, OPUS_BAD_ARG, OPUS_INVALID_PACKET};
use serde_json::Value;
use std::collections::BTreeMap;

fn parameters(record: &Value) -> DecoderParameters {
    DecoderParameters {
        sample_rate: record["rate"].as_i64().unwrap() as i32,
        channels: record["channels"].as_i64().unwrap() as i32,
        streams: record["streams"].as_i64().map(|streams| StreamLayout {
            streams: streams as i32,
            coupled: record["coupled"].as_i64().unwrap() as i32,
            mapping: if record["mapping"].is_string() {
                bytes(&record["mapping"]).try_into().unwrap()
            } else {
                [0; 256]
            },
        }),
        large_frame: record["flags"].as_u64().is_some_and(|flags| flags & 1 != 0),
    }
}
fn bytes(value: &Value) -> Vec<u8> {
    let text = value.as_str().unwrap();
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}
fn result(record: &Value) -> u32 {
    u32::try_from(record["result"].as_u64().unwrap()).unwrap()
}

#[derive(Default)]
struct PcmDifference {
    packets: usize,
    samples: usize,
    maximum: i32,
    squared: f64,
}

/// Decodes one recorded request and checks everything outside codec arithmetic:
/// result, consumed bytes, sample count and the unwritten tail.
fn check_decode(decoder: &mut Decoder, record: &Value, channels: usize) -> PcmDifference {
    let id = &record["id"];
    let input = bytes(&record["input"]);
    let expected = bytes(&record["output"]);
    let mut output = vec![i16::from_le_bytes([0x5a, 0x5a]); expected.len() / 2];
    let outcome = decoder.decode(&input, &mut output, record["reset"].as_bool() == Some(true));
    if record["host_fault"].is_string() {
        assert!(outcome.is_err(), "{id}: the recording faults the host");
        return PcmDifference::default();
    }
    let outcome = outcome.unwrap();
    assert_eq!(
        outcome,
        DecodeOutcome {
            result: result(record),
            consumed: record["consumed"].as_i64().unwrap() as i32,
            samples: record["samples"].as_i64().unwrap() as i32,
        },
        "{id}"
    );
    let written = outcome.samples as usize * channels;
    let mut difference = PcmDifference::default();
    for (index, (actual, expected)) in output.iter().zip(expected.chunks_exact(2)).enumerate() {
        let expected = i16::from_le_bytes(expected.try_into().unwrap());
        if index >= written {
            assert_eq!(*actual, expected, "{id}: unwritten sample {index}");
            continue;
        }
        let delta = i32::from(*actual) - i32::from(expected);
        difference.samples += 1;
        difference.maximum = difference.maximum.max(delta.abs());
        difference.squared += f64::from(delta).powi(2);
    }
    difference.packets = usize::from(difference.maximum != 0);
    difference
}

/// The recording rejects these packets with `OPUS_BAD_ARG`; jinnxd decodes them
/// with libopus as RFC 6716 requires, a deliberate departure.
fn check_rfc_decode(decoder: &mut Decoder, record: &Value, channels: usize) {
    let id = &record["id"];
    assert_eq!(result(record), OPUS_BAD_ARG, "{id}: recorded result");
    assert_eq!(record["consumed"], 0, "{id}");
    let input = bytes(&record["input"]);
    let expected = bytes(&record["output"]);
    let mut output = vec![i16::from_le_bytes([0x5a, 0x5a]); expected.len() / 2];
    let outcome = decoder.decode(&input, &mut output, false).unwrap();
    let length = u32::from_be_bytes(input[..4].try_into().unwrap()) as i32;
    assert_eq!(outcome.result, 0, "{id}: decoded result");
    assert_eq!(outcome.consumed, length + 8, "{id}");
    assert!(outcome.samples > 0, "{id}");
    let written = outcome.samples as usize * channels;
    assert!(
        output[written..]
            .iter()
            .all(|&sample| sample == i16::from_le_bytes([0x5a, 0x5a])),
        "{id}: unwritten output"
    );
}

/// Replays the recorded requests in order and returns the decode and work-size
/// counts.
fn compare(records: &str) -> (usize, usize) {
    let mut decoders = BTreeMap::new();
    let mut differences: BTreeMap<String, PcmDifference> = BTreeMap::new();
    let mut lifetime: Option<Decoder> = None;
    let mut counts = (0, 0);
    for line in records.lines() {
        let record: Value = serde_json::from_str(line).unwrap();
        match record["kind"].as_str().unwrap() {
            "size" => {
                counts.1 += 1;
                let p = parameters(&record);
                let (code, size) = match p.work_buffer_size(record["dsp"].as_bool().unwrap()) {
                    Ok(size) => (0, size),
                    Err(code) => (code, 0),
                };
                assert_eq!(code, result(&record), "{record}");
                assert_eq!(size, record["size"].as_i64().unwrap() as i32, "{record}");
            }
            "open" => {
                // Validation accepts these layouts; the decoder fails to open
                // exactly where the recording faults.
                let p = parameters(&record);
                assert_eq!(p.validate(Check::Open), Ok(()));
                assert_eq!(result(&record), 0);
                assert_eq!(
                    Decoder::new(&p).is_err(),
                    record["host_fault"].is_string(),
                    "{record}"
                );
            }
            "deviation" => {
                let p = parameters(&record);
                let decoder = decoders
                    .entry(record["group"].as_str().unwrap().to_owned())
                    .or_insert_with(|| Decoder::new(&p).unwrap());
                if record["step"] == "prime" {
                    check_decode(decoder, &record, p.channels as usize);
                } else {
                    check_rfc_decode(decoder, &record, p.channels as usize);
                }
            }
            "lifetime" => {
                // Disposal only closes the work handle; decoding continues with history.
                if record["step"] == "decode" {
                    let p = parameters(&record);
                    let decoder = lifetime.get_or_insert_with(|| Decoder::new(&p).unwrap());
                    check_decode(decoder, &record, p.channels as usize);
                } else {
                    assert!(record["host_fault"].is_null());
                }
            }
            _ => {
                counts.0 += 1;
                let p = parameters(&record);
                let decoder = decoders
                    .entry(record["group"].as_str().unwrap().to_owned())
                    .or_insert_with(|| Decoder::new(&p).unwrap());
                let mode = format!(
                    "{}-{}-{}",
                    p.sample_rate,
                    p.channels,
                    record["codec_mode"].as_str().unwrap()
                );
                let measured = check_decode(decoder, &record, p.channels as usize);
                let total = differences.entry(mode).or_default();
                total.packets += measured.packets;
                total.samples += measured.samples;
                total.maximum = total.maximum.max(measured.maximum);
                total.squared += measured.squared;
            }
        }
    }
    // PCM differences are codec arithmetic, measured rather than asserted.
    for (mode, d) in differences.iter().filter(|(_, d)| d.samples > 0) {
        println!(
            "{mode}: {} changed packets, {} samples, max {}, RMS {:.4}",
            d.packets,
            d.samples,
            d.maximum,
            (d.squared / d.samples as f64).sqrt()
        );
    }
    counts
}

#[test]
fn fixture_requests_match_the_recording() {
    let counts = compare(include_str!("../../../tests/fixtures/audio-opus.jsonl"));
    assert!(counts.0 > 0 && counts.1 > 0);
}

/// The full recording from a reference implementation, read from
/// `JINNXD_OPUS_RECORDING` or `target/opus-reference`.
#[test]
#[ignore = "requires a full recording from a reference implementation"]
fn full_recording_requests_match() {
    let path = std::env::var("JINNXD_OPUS_RECORDING").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/opus-reference/recording.jsonl"
        )
        .into()
    });
    let records = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (decodes, sizes) = compare(&records);
    println!("{decodes} decode and {sizes} work-size requests match");
}

fn fixture_packets(group: &str) -> Vec<Vec<u8>> {
    include_str!("../../../tests/fixtures/audio-opus.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|record| record["group"] == group && record["codec_mode"] != "framing")
        .map(|record| bytes(&record["input"]))
        .collect()
}
fn framed(payload: &[u8]) -> Vec<u8> {
    let mut packet = (payload.len() as u32).to_be_bytes().to_vec();
    packet.extend([0; 4]);
    packet.extend(payload);
    packet
}
fn decoded(decoder: &mut Decoder, packet: &[u8], reset: bool, samples: usize) -> Vec<i16> {
    let mut output = vec![0; samples];
    assert_eq!(
        decoder.decode(packet, &mut output, reset).unwrap().result,
        0
    );
    output
}

#[test]
fn rejected_requests_keep_output_and_decoder_history() {
    let stereo = DecoderParameters {
        sample_rate: 48000,
        channels: 2,
        streams: None,
        large_frame: false,
    };
    let packets = fixture_packets("48000-2-MODE_CELT_ONLY");
    let mut decoder = Decoder::new(&stereo).unwrap();
    let mut continuing = Decoder::new(&stereo).unwrap();
    decoded(&mut decoder, &packets[0], false, 1920);
    decoded(&mut continuing, &packets[0], false, 1920);

    // None of these requests reaches the reset.
    let mut output = [12345; 1920];
    assert_eq!(
        decoder.decode(&[0; 7], &mut output, true).unwrap().result,
        INVALID_LENGTH
    );
    // An invalid duration is ignored: success, nothing consumed, no reset applied.
    assert_eq!(
        decoder
            .decode(&framed(&[0xff, 0x3f]), &mut output, true)
            .unwrap(),
        DecodeOutcome::default()
    );
    // Capacity is checked before the reset.
    assert_eq!(
        decoder
            .decode(&packets[1], &mut output[..1919], true)
            .unwrap()
            .result,
        INVALID_LENGTH
    );
    assert!(output.iter().all(|x| *x == 12345));
    // The length check wraps; slicing the packet then faults the host.
    let mut wrapped = [0; 8];
    wrapped[..4].copy_from_slice(&u32::MAX.to_be_bytes());
    assert!(decoder.decode(&wrapped, &mut output, true).is_err());

    let expected = decoded(&mut continuing, &packets[1], false, 1920);
    let fresh = decoded(
        &mut Decoder::new(&stereo).unwrap(),
        &packets[1],
        false,
        1920,
    );
    assert_ne!(expected, fresh, "history must be observable");
    assert_eq!(decoded(&mut decoder, &packets[1], false, 1920), expected);
    // A successful request resets before decoding.
    assert_eq!(
        decoded(&mut decoder, &packets[2], true, 1920),
        decoded(
            &mut Decoder::new(&stereo).unwrap(),
            &packets[2],
            false,
            1920
        )
    );
}

#[test]
fn zero_duration_packets_reset_then_fail_by_stream_kind() {
    let record: Value = include_str!("../../../tests/fixtures/audio-opus.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .find(|record: &Value| record["group"] == "multi-6")
        .unwrap();
    let multi = parameters(&record);
    let packets = fixture_packets("multi-6");
    let samples = 960 * 6;
    let mut decoder = Decoder::new(&multi).unwrap();
    let mut continuing = Decoder::new(&multi).unwrap();
    decoded(&mut decoder, &packets[0], false, samples);
    decoded(&mut continuing, &packets[0], false, samples);
    let fresh = decoded(
        &mut Decoder::new(&multi).unwrap(),
        &packets[1],
        false,
        samples,
    );
    assert_ne!(
        decoded(&mut continuing, &packets[1], false, samples),
        fresh,
        "history must be observable"
    );
    // A multistream decoder applies the reset, then reports an invalid packet.
    let mut output = vec![7; samples];
    assert_eq!(
        decoder
            .decode(&framed(&[0x07, 0xc0]), &mut output, true)
            .unwrap(),
        DecodeOutcome {
            result: OPUS_INVALID_PACKET,
            consumed: 0,
            samples: 0
        }
    );
    assert!(output.iter().all(|x| *x == 7));
    assert_eq!(decoded(&mut decoder, &packets[1], false, samples), fresh);
    // A single-stream decoder faults the host for the same packet.
    let mut single = Decoder::new(&DecoderParameters {
        sample_rate: 48000,
        channels: 2,
        streams: None,
        large_frame: false,
    })
    .unwrap();
    assert!(
        single
            .decode(&framed(&[0x07, 0xc0]), &mut output, false)
            .is_err()
    );
}
