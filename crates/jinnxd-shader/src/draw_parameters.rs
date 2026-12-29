use super::{cfg::ControlFlowGraph, ir::Value};
use rspirv::spirv::BuiltIn;

pub(crate) const BASE_VERTEX_WORD: u32 = 400;
pub(crate) const BASE_INSTANCE_WORD: u32 = 401;
const DRAW_INDEX_WORD: u32 = 402;

pub(crate) fn builtin(value: Value) -> Option<BuiltIn> {
    match value {
        Value::ConstantBuffer {
            slot: 0,
            word: BASE_VERTEX_WORD,
        } => Some(BuiltIn::BaseVertex),
        Value::ConstantBuffer {
            slot: 0,
            word: BASE_INSTANCE_WORD,
        } => Some(BuiltIn::BaseInstance),
        Value::ConstantBuffer {
            slot: 0,
            word: DRAW_INDEX_WORD,
        } => Some(BuiltIn::DrawIndex),
        _ => None,
    }
}

pub(crate) fn uses(graph: &ControlFlowGraph) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .flat_map(|operation| &operation.sources)
        .any(|&source| builtin(source).is_some())
}

/// Whether the graph reads CB0 words 400 or 401, immediately or through a dynamic CB0 load.
pub(crate) fn uses_buffer(graph: &super::ssa::SsaGraph) -> bool {
    super::bank_reads::reads_words(graph, 0, |word| {
        matches!(word, BASE_VERTEX_WORD | BASE_INSTANCE_WORD)
    })
}
