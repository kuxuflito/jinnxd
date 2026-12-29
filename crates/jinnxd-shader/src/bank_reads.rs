//! Which words of a constant bank a program reads.
use super::{
    cfg::Terminator,
    ir::{Opcode, Value},
    ssa::SsaGraph,
};
use std::ops::Range;

/// The words of a packed compute bank 0 that hold the dispatch's group counts, after the bank's
/// size word; the bindings and push blocks follow them.
pub const PACKED_GROUP_COUNT_WORDS: Range<u32> = 1..4;
/// The words of a fixed-layout compute bank 0 that hold the group counts, at byte 0x200.
const FIXED_GROUP_COUNT_WORDS: Range<u32> = 128..131;

/// Whether `graph` reads a word of constant bank `slot` that `words` selects: at a fixed word,
/// or through a load at a computed word, which can reach any.
pub(crate) fn reads_words(graph: &SsaGraph, slot: u8, words: impl Fn(u32) -> bool) -> bool {
    let fixed = |source: Value| match source {
        Value::ConstantBuffer { slot: read, word } => read == slot && words(word),
        _ => false,
    };
    graph.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|operation| {
            let loaded = matches!(
                operation.opcode,
                Opcode::LoadConstantBuffer { slot: read } if read == slot
            ) && match operation.sources.first() {
                Some(&Value::Constant(word)) => words(word),
                _ => true,
            };
            loaded || operation.sources.iter().any(|&source| fixed(source))
        }) || matches!(block.terminator, Terminator::Branch { condition, .. } if fixed(condition))
    }) || graph
        .phis
        .iter()
        .flatten()
        .any(|phi| phi.incoming.iter().any(|&(_, value)| fixed(value)))
}

/// Whether a compute program's `graph` reads its dispatch's group counts in either bank 0
/// layout.
pub(crate) fn reads_compute_group_counts(graph: &SsaGraph) -> bool {
    reads_words(graph, 0, |word| {
        PACKED_GROUP_COUNT_WORDS.contains(&word) || FIXED_GROUP_COUNT_WORDS.contains(&word)
    })
}
