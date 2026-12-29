//! Executable patch formats applied by the mod loader.
//!
//! [`IpsPatcher`] reads IPS and IPS32 binary patches, [`IpSwitchPatcher`] reads
//! IPSwitch text patches (`.pchtxt`), and [`MemPatch`] collects the patches for one
//! executable and writes them into its code. Patch files are user content:
//! malformed input is skipped with a log message, or fails the load with a
//! [`PatchError`] where the file cannot be applied.
//!
//! Log records use the `log` facade with the mod loader's target, `"ModLoader"`.

mod ips;
mod ipswitch;
mod mem_patch;
mod text;

#[cfg(test)]
mod test_support;

pub use ips::IpsPatcher;
pub use ipswitch::IpSwitchPatcher;
pub use mem_patch::MemPatch;

/// Decodes a text file and splits it into lines: UTF-8 unless a byte order
/// mark selects UTF-16 or UTF-32, U+FFFD for invalid input, lines ending at
/// `\r`, `\n` or `\r\n`.
/// The mod loader reads cheat files and `enabled.txt` with it.
pub fn text_lines(data: &[u8]) -> Vec<String> {
    text::Lines::new(text::decode(data))
        .map(|line| String::from_utf16_lossy(&line))
        .collect()
}

use std::fmt;

/// The log target of every record, shared with the mod loader.
const LOG_TARGET: &str = "ModLoader";

/// A patch file input that fails the load instead of being skipped.
///
/// The caller decides how a failed load is reported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatchError {
    /// An IPSwitch `@flag offset_shift 0` line: a value that is a single `0`
    /// is rejected. No patches of the file are added.
    MalformedOffsetShift {
        /// The IPSwitch line number, counted as parse warnings count it.
        line: usize,
    },
    /// An IPSwitch value with an odd number of hex digits. Applying the set
    /// stops at this offset; patches at lower offsets have already been written.
    OddHexDigitCount {
        /// The offset of the malformed patch.
        offset: u32,
    },
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedOffsetShift { line } => {
                write!(
                    f,
                    "IPSwitch offset_shift value at line {line} is a single '0'"
                )
            }
            Self::OddHexDigitCount { offset } => {
                write!(
                    f,
                    "patch at offset {offset:x} has an odd number of hex digits"
                )
            }
        }
    }
}

impl std::error::Error for PatchError {}

#[cfg(test)]
mod reference_tests {
    //! Replays `tests/fixtures/patches.jsonl`, recorded from a reference implementation.

    use super::*;
    use serde_json::{Value, json};

    fn bytes(value: &Value) -> Vec<u8> {
        let hex = value.as_str().unwrap();
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02X}")).collect()
    }

    #[test]
    fn patch_sets_and_memory_match_the_recording() {
        for line in include_str!("../../../tests/fixtures/patches.jsonl").lines() {
            let case: Value = serde_json::from_str(line).unwrap();
            let name = case["name"].as_str().unwrap();
            let mut set = MemPatch::new();

            for file in case["files"].as_array().unwrap() {
                let data = bytes(&file["hex"]);
                let (build_id, result) = if file["kind"] == "ips" {
                    IpsPatcher::new(&data).add_patches(&mut set);
                    (None, Ok(()))
                } else {
                    let patcher = IpSwitchPatcher::new(&data);
                    let build_id = patcher.build_id().map(str::to_owned);
                    (build_id, patcher.add_patches(&mut set))
                };
                if file["kind"] == "pchtxt" {
                    assert_eq!(
                        build_id.as_deref(),
                        file["build_id"].as_str(),
                        "{name}: build id"
                    );
                }
                assert_eq!(result.is_err(), !file["fault"].is_null(), "{name}: fault");
            }

            let entries: Value = set
                .entries()
                .map(|(offset, patch)| json!([offset, patch.map(hex)]))
                .collect();
            assert_eq!(entries, case["set"], "{name}: patch set");

            let mut memory = bytes(&case["memory"]);
            let protected = u32::try_from(case["protected"].as_u64().unwrap()).unwrap();
            let result = set.patch(&mut memory, protected);
            let expected = &case["patch"];
            match result {
                Ok(count) => assert_eq!(json!(count), expected["count"], "{name}: count"),
                Err(_) => assert!(!expected["fault"].is_null(), "{name}: patch fault"),
            }
            assert_eq!(hex(&memory), expected["memory"], "{name}: memory");
        }
    }
}
