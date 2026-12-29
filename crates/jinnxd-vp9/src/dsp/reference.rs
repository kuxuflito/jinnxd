//! Access to `tests/fixtures/vp9-pred.jsonl`, recorded from a reference
//! implementation's kernels. Inputs are regenerated here with the recording's
//! SplitMix64 sequence and fill rules; the fixture stores parameters and
//! outputs. The recording also holds high bit depth kernels, which the decoder
//! never runs; the tests read only the 8-bit records.

use serde_json::Value;

const FIXTURE: &str = include_str!("../../../../tests/fixtures/vp9-pred.jsonl");

/// 8-bit fixture records of one kernel family (`intra`, `convolve` or `lpf`).
pub(crate) fn cases(family: &str) -> Vec<Value> {
    let cases: Vec<Value> = FIXTURE
        .lines()
        .map(|line| serde_json::from_str(line).expect("fixture line"))
        .filter(|case: &Value| case["t"] == family && !high_bit_depth(case))
        .collect();
    assert!(!cases.is_empty(), "no {family} cases");
    cases
}

pub(crate) fn int(case: &Value, key: &str) -> usize {
    case[key]
        .as_u64()
        .unwrap_or_else(|| panic!("{key} in {case}")) as usize
}

fn high_bit_depth(case: &Value) -> bool {
    case["hbd"].as_bool().expect("hbd")
}

pub(crate) struct SplitMix(u64);

impl SplitMix {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform value in `[0, max]`.
    pub(crate) fn uniform(&mut self, max: i32) -> i32 {
        (self.next() % (max as u64 + 1)) as i32
    }

    pub(crate) fn fill_uniform(&mut self, buffer: &mut [u8]) {
        for value in buffer {
            *value = self.uniform(i32::from(u8::MAX)) as u8;
        }
    }
}

/// The recorded output samples (`out`, or another key).
pub(crate) fn samples(case: &Value, key: &str) -> Vec<u8> {
    base64(case[key].as_str().expect("base64 output"))
}

fn base64(text: &str) -> Vec<u8> {
    let digit = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => panic!("invalid base64 digit {c}"),
    };
    let mut bytes = Vec::with_capacity(text.len() / 4 * 3);
    for chunk in text.as_bytes().chunks_exact(4) {
        let padding = chunk.iter().filter(|&&c| c == b'=').count();
        let mut word = 0u32;
        for &c in chunk {
            word = word << 6 | if c == b'=' { 0 } else { u32::from(digit(c)) };
        }
        bytes.extend_from_slice(&word.to_be_bytes()[1..4 - padding]);
    }
    bytes
}
