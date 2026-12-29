//! Decoding of captured mix graph records, shared by the audio and service tests.
use base64ct::{Base64, Encoding};
use serde_json::Value;

/// Guest address of the PCM16 wave and its memory pool in every capture.
pub const WAVE_ADDRESS: u64 = 0x200000;

pub fn decode(value: &Value) -> Vec<u8> {
    Base64::decode_vec(value.as_str().unwrap()).unwrap()
}

/// Requests, replies and samples are recorded as nonzero runs over zeros.
pub fn sparse(value: &Value) -> Vec<u8> {
    let mut bytes = vec![0; value["length"].as_u64().unwrap() as usize];
    for run in value["runs"].as_array().unwrap() {
        let offset = run[0].as_u64().unwrap() as usize;
        let data = decode(&run[1]);
        bytes[offset..offset + data.len()].copy_from_slice(&data);
    }
    bytes
}

/// The recording's 4 KiB PCM16 wave, generated from the record's `wave` seed.
pub fn wave(record: &Value) -> Vec<u8> {
    let seed = record["wave"].as_i64().unwrap();
    (0..2048i64)
        .flat_map(|i| ((((i + seed) * 997) % 50000 - 25000) as i16).to_le_bytes())
        .collect()
}
