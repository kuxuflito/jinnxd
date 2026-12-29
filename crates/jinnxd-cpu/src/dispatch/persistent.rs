//! Persistent translation index, independently compressed units and profile snapshots.
use super::provider::*;
use crate::guest::ExecutionMode;
use std::io;

/// The extension of a game's translation cache file.
pub const NATIVE_EXTENSION: &str = ".ptc2";
pub(super) const COMPACTION_SUFFIX: &str = ".compact";

mod codec;
mod format;
mod preparation;
mod profile;
mod sampling;
mod store;
pub(super) use format::{Identity, Record};
pub(super) use preparation::PreparationStore;
pub(super) use profile::ProfileSnapshot;
pub use profile::{PROFILE_FORMAT, merge_profiles};
pub use store::{
    NativeCacheMerge, merge_native_cache, native_cache_targets, validate_native_cache,
};
pub(super) use store::{Store, matching_percentage};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProfileEntry {
    pub(super) address: u64,
    pub(super) mode: ExecutionMode,
    pub tier: CompilationTier,
    pub(super) blacklisted: bool,
}

pub(super) fn mode_code(mode: ExecutionMode) -> u8 {
    match mode {
        ExecutionMode::Arm => 0,
        ExecutionMode::Thumb => 1,
        ExecutionMode::A64 => 2,
    }
}
pub(super) fn mode(code: u8) -> Option<ExecutionMode> {
    Some(match code {
        0 => ExecutionMode::Arm,
        1 => ExecutionMode::Thumb,
        2 => ExecutionMode::A64,
        _ => return None,
    })
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
pub(super) fn number<const N: usize>(bytes: &[u8], at: usize) -> [u8; N] {
    bytes[at..at + N].try_into().unwrap()
}
pub(super) fn hash(bytes: &[u8]) -> [u8; 16] {
    xxhash_rust::xxh3::xxh3_128(bytes).to_le_bytes()
}

pub(super) fn unit_record(
    request: &TranslationRequest,
    tier: CompilationTier,
    artifact: &[u8],
) -> Record {
    let mut payload = Vec::with_capacity(5 + artifact.len());
    payload.push(mode_code(request.mode));
    payload.extend_from_slice(&request.instruction_count.to_le_bytes());
    payload.extend_from_slice(artifact);
    Record {
        address: request.entry,
        guest_start: request.coverage_start,
        guest_size: request.bytes.len() as u64,
        hash: hash(&request.bytes),
        high_quality: tier == CompilationTier::Optimized,
        code_length: payload.len(),
        relocation_count: 0,
        payload,
    }
}
