//! The patch set of one executable.

use crate::{LOG_TARGET, PatchError};
use std::collections::BTreeMap;

/// Patches keyed by code offset; adding at an existing offset replaces the patch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemPatch {
    /// `None` is a null patch from an odd-length IPSwitch hex value.
    patches: BTreeMap<u32, Option<Vec<u8>>>,
}

impl MemPatch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `patch` at `offset`, replacing any patch already there.
    pub fn add(&mut self, offset: u32, patch: Vec<u8>) {
        self.patches.insert(offset, Some(patch));
    }

    pub(crate) fn add_null(&mut self, offset: u32) {
        self.patches.insert(offset, None);
    }

    /// Adds `length` copies of `filler` at `offset` (an IPS run-length record).
    pub fn add_fill(&mut self, offset: u32, length: usize, filler: u8) {
        self.add(offset, vec![filler; length]);
    }

    /// Adds every patch of `other`, replacing patches at the same offsets.
    pub fn add_from(&mut self, other: &MemPatch) {
        self.patches.extend(
            other
                .patches
                .iter()
                .map(|(&offset, patch)| (offset, patch.clone())),
        );
    }

    /// The patches in ascending offset order; `None` marks a null patch, which
    /// makes [`MemPatch::patch`] fail.
    pub fn entries(&self) -> impl Iterator<Item = (u32, Option<&[u8]>)> {
        self.patches
            .iter()
            .map(|(&offset, patch)| (offset, patch.as_deref()))
    }

    pub fn is_empty(&self) -> bool {
        self.patches.is_empty()
    }

    /// Writes the patches into `memory` in ascending offset order and returns how
    /// many were written.
    ///
    /// `protected_offset` is the size of the executable header the offsets count
    /// (0x100 for NSO, 0 for NRO): patches below it are skipped, and the rest are
    /// written at `offset - protected_offset`. The out-of-bounds check uses the
    /// offset before that subtraction, and a patch crossing the end of `memory`
    /// is truncated. Offsets are signed 32-bit values, so offsets from
    /// 0x8000_0000 are negative and fall below the protected offset.
    pub fn patch(&self, memory: &mut [u8], protected_offset: u32) -> Result<usize, PatchError> {
        let length = memory.len() as i64;
        let protected = i64::from(protected_offset);
        let mut count = 0;
        for (&offset, patch) in &self.patches {
            let Some(patch) = patch else {
                return Err(PatchError::OddHexDigitCount { offset });
            };
            let mut patch_offset = i64::from(offset as i32);
            let mut patch_size = patch.len() as i64;

            if patch_offset < protected {
                log::warn!(
                    target: LOG_TARGET,
                    "Patch: Attempted to patch protected memory ({:x} is within protected boundary of {:x}).",
                    patch_offset as i32,
                    protected_offset
                );
                continue;
            }

            if patch_offset > length {
                log::warn!(
                    target: LOG_TARGET,
                    "Patch: Attempted to patch out of bounds memory (offset {patch_offset} ({patch_offset:x}) exceeds memory buffer length {length})."
                );
                continue;
            }

            patch_offset -= protected;

            if patch_offset + patch_size > length {
                log::warn!(
                    target: LOG_TARGET,
                    "Patch: Patch offset ({patch_offset:x}) + size ({patch_size}) is greater than the size of the memory buffer ({length}). Attempting to fix this..."
                );
                patch_size = length - patch_offset;
            }

            log::info!(
                target: LOG_TARGET,
                "Patch: Patching address offset {patch_offset:x} <= {} len={patch_size}",
                spaced_hex(patch)
            );

            let (start, size) = (patch_offset as usize, patch_size as usize);
            memory[start..start + size].copy_from_slice(&patch[..size]);
            count += 1;
        }
        Ok(count)
    }
}

/// Upper-case hex bytes separated by spaces, as patch logs print them.
fn spaced_hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| format!("{byte:02X}"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::capture_logs;

    #[test]
    fn offsets_count_the_protected_header() {
        let mut set = MemPatch::new();
        set.add(0x08, vec![1]);
        set.add(0x12, vec![2, 3]);
        set.add(0x21, vec![4]);
        set.add(0x8000_0000, vec![5]);
        let mut memory = [0u8; 0x20];
        let (result, logs) = capture_logs(|| set.patch(&mut memory, 0x10));
        assert_eq!(result, Ok(1));
        assert_eq!(memory[..4], [0, 0, 2, 3]);
        let messages: Vec<_> = logs.iter().map(|(_, message)| message.as_str()).collect();
        assert_eq!(
            messages,
            [
                "Patch: Attempted to patch protected memory (8 is within protected boundary of 10).",
                "Patch: Patching address offset 2 <= 02 03 len=2",
                // Checked before subtracting the protected offset.
                "Patch: Attempted to patch out of bounds memory (offset 33 (21) exceeds memory buffer length 32).",
                "Patch: Attempted to patch protected memory (80000000 is within protected boundary of 10).",
            ]
        );
    }

    #[test]
    fn patch_crossing_the_end_is_truncated() {
        let mut set = MemPatch::new();
        set.add(6, vec![1, 2, 3, 4]);
        let mut memory = [0u8; 8];
        assert_eq!(set.patch(&mut memory, 0), Ok(1));
        assert_eq!(memory, [0, 0, 0, 0, 0, 0, 1, 2]);
    }

    #[test]
    fn null_patch_fails_after_lower_offsets_are_written() {
        let mut set = MemPatch::new();
        set.add(0, vec![9]);
        set.add_null(4);
        set.add(6, vec![9]);
        let mut memory = [0u8; 8];
        assert_eq!(
            set.patch(&mut memory, 0),
            Err(PatchError::OddHexDigitCount { offset: 4 })
        );
        assert_eq!(memory, [9, 0, 0, 0, 0, 0, 0, 0]);
    }
}
