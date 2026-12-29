//! Records of `tests/fixtures/ffmpeg-headers.jsonl`, recorded from a
//! reference implementation.

use serde_json::Value;
use std::sync::OnceLock;

/// Every record in recording order; the first holds the guest structure sizes.
pub(crate) fn records() -> impl Iterator<Item = &'static Value> {
    static RECORDS: OnceLock<Vec<Value>> = OnceLock::new();
    RECORDS
        .get_or_init(|| {
            include_str!("../../../tests/fixtures/ffmpeg-headers.jsonl")
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        })
        .iter()
}

/// SplitMix64 words, little-endian, the last word truncated: the recording's
/// fill pattern.
pub(crate) fn seeded(seed: u64, length: usize) -> Vec<u8> {
    let mut state = seed;
    let mut data = Vec::with_capacity(length + 8);
    while data.len() < length {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        data.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
    }
    data.truncate(length);
    data
}

/// A step's guest structure: seeded bytes with the `[offset, count, value]` overrides.
pub(crate) fn guest_bytes<const N: usize>(step: &Value) -> [u8; N] {
    let mut bytes: [u8; N] = seeded(step["seed"].as_u64().unwrap(), N)
        .try_into()
        .unwrap();
    for field in step["set"].as_array().unwrap() {
        let offset = field[0].as_u64().unwrap() as usize;
        let count = field[1].as_u64().unwrap() as usize;
        let value = field[2].as_u64().unwrap();
        bytes[offset..offset + count].copy_from_slice(&value.to_le_bytes()[..count]);
    }
    bytes
}

/// The recording's packet summary: leading 16 bytes, length and FNV-1a 64.
pub(crate) fn packet_summary(packet: &[u8]) -> String {
    let head: String = packet.iter().take(16).map(|b| format!("{b:02x}")).collect();
    let hash = packet.iter().fold(0xcbf29ce484222325u64, |hash, &b| {
        (hash ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    format!("{head}:{}:{hash:016x}", packet.len())
}
