use super::graph::decode::{self, DecodeFailure};
use crate::{
    dispatch::provider::{CaptureError, CapturedRequest, Compatibility, TranslationRequest},
    guest::{ExecutionMode, SemanticOptions},
};
use jinnxd_memory::{GuestMemory, GuestMemoryError};
use std::collections::BTreeMap;

/// The blocks and exits of a capture's decode. Compilation consumes them instead of decoding the
/// captured bytes again, so each translation decodes once.
#[derive(Clone)]
pub(crate) struct DecodedGraph {
    pub(super) blocks: Vec<decode::GuestBlock>,
    pub(super) exits: Vec<u64>,
}
impl std::fmt::Debug for DecodedGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodedGraph")
            .field("blocks", &self.blocks.len())
            .field("exits", &self.exits)
            .finish()
    }
}

/// Decodes the function at `entry` with `maximum` as the instruction limit, and captures the bytes
/// from its first to its last decoded instruction, which persistence hashes and compares.
pub(super) fn capture(
    memory: &dyn GuestMemory,
    entry: u64,
    mode: ExecutionMode,
    maximum: u32,
    options: SemanticOptions,
    compatibility: Compatibility,
) -> Result<CapturedRequest, CaptureError> {
    let width = if mode == ExecutionMode::Thumb { 2 } else { 4 };
    if !entry.is_multiple_of(width) {
        return Err(CaptureError::MisalignedPc(entry));
    }
    let mut words = BTreeMap::new();
    let (blocks, exits) = decode::discover_from_linked(
        entry,
        mode,
        options,
        maximum,
        |pc| {
            if let Some(word) = words.get(&pc) {
                return Ok(*word);
            }
            let word = memory.fetch_word(pc)?;
            words.insert(pc, word);
            Ok(word)
        },
        |pc| memory.mapped_size(pc, 1) == Some(1),
    )
    .map_err(|failure| match failure {
        DecodeFailure::Fetch { address, error } => CaptureError::Fetch { address, error },
        DecodeFailure::Graph(error) => CaptureError::Decode(error),
    })?;
    let start = blocks.first().unwrap().pc;
    // Cover the four-byte read the decoder makes at each instruction, including a narrow final
    // Thumb opcode, but do not extend the captured identity through detached tail instructions.
    let end = blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .try_fold(0, |end, (pc, _)| {
            pc.checked_add(4).map(|next| end.max(next))
        })
        .ok_or(CaptureError::Fetch {
            address: entry,
            error: GuestMemoryError::OutOfRange,
        })?;
    words.retain(|pc, _| start <= *pc && pc.checked_add(4).is_some_and(|value| value <= end));
    let mut bytes = Vec::with_capacity((end - start) as usize);
    for pc in (start..end).step_by(width as usize) {
        let retained = words.range(..=pc).next_back().and_then(|(address, word)| {
            let offset = usize::try_from(pc - address).ok()?;
            (offset + width as usize <= 4).then_some((word.to_le_bytes(), offset))
        });
        if let Some((value, offset)) = retained {
            bytes.extend_from_slice(&value[offset..offset + width as usize]);
            continue;
        }
        // A word between decoded blocks. The whole range is hashed, so an unreadable word fails the
        // translation.
        let value = if width == 2 {
            memory
                .fetch_halfword(pc)
                .map(|word| u32::from(word).to_le_bytes())
        } else {
            memory.fetch_word(pc).map(u32::to_le_bytes)
        }
        .map_err(|error| CaptureError::Fetch { address: pc, error })?;
        bytes.extend_from_slice(&value[..width as usize]);
    }
    for (pc, word) in words {
        let offset = (pc - start) as usize;
        if bytes[offset..offset + 4] != word.to_le_bytes() {
            return Err(CaptureError::Changed);
        }
    }
    Ok(CapturedRequest {
        request: TranslationRequest {
            native_memory: memory.native_view(),
            entry,
            coverage_start: start,
            mode,
            bytes: bytes.into(),
            instruction_count: maximum,
            compatibility,
        },
        decoded: DecodedGraph { blocks, exits },
    })
}

/// Decodes captured bytes for a unit that was not captured in this session.
pub(super) fn decode_bytes(
    request: &TranslationRequest,
    options: SemanticOptions,
) -> Result<DecodedGraph, CaptureError> {
    let (blocks, exits) = decode::discover_linked(
        request.coverage_start,
        request.entry,
        request.mode,
        &request.bytes,
        options,
        request.instruction_count,
    )
    .map_err(CaptureError::Decode)?;
    Ok(DecodedGraph { blocks, exits })
}
