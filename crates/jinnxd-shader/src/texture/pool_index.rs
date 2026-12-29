//! The constant words a program takes a texture pool index from.
//!
//! A program can load the handles of a texture and of a separate sampler from two words and
//! combine them itself. The index field of the result is then the OR of the fields of both
//! words, unless a mask or a shift clears one of them.
use super::{SAMPLER_ID_SHIFT, TEXTURE_ID_MASK};
use crate::global_memory::Definitions;
use crate::ir::{Opcode, Value};
use crate::resources::{HandleWord, PoolTextureHandle};

/// How many operations combine a handle at most. A handle of more is computed.
const COMBINE_DEPTH: u32 = 4;

/// The parts whose OR holds a handle's index field.
#[derive(Default)]
struct IndexParts {
    constant: u32,
    words: [Option<HandleWord>; 2],
}

impl IndexParts {
    /// Adds the parts of `value` in `block`; none where it has others than constant words.
    fn add(
        &mut self,
        value: Value,
        (definitions, block): (&Definitions<'_>, usize),
        depth: u32,
    ) -> Option<()> {
        let value = definitions.value_in(value, block);
        match value {
            Value::Constant(constant) => self.constant |= constant & TEXTURE_ID_MASK,
            Value::ConstantBuffer { slot, word } => {
                let word = HandleWord { slot, word };
                if !self.words.contains(&Some(word)) {
                    *self.words.iter_mut().find(|free| free.is_none())? = Some(word);
                }
            }
            _ => {
                let operation = definitions.operation(value)?;
                let depth = depth.checked_sub(1)?;
                let &[first, second] = &operation.sources[..] else {
                    return None;
                };
                let sources = [first, second].map(|source| definitions.value_in(source, block));
                match (operation.opcode, sources) {
                    (Opcode::BitwiseOr, [first, second]) => {
                        self.add(first, (definitions, block), depth)?;
                        self.add(second, (definitions, block), depth)?;
                    }
                    (
                        Opcode::BitwiseAnd,
                        [kept, Value::Constant(mask)] | [Value::Constant(mask), kept],
                    ) => match mask & TEXTURE_ID_MASK {
                        0 => {}
                        TEXTURE_ID_MASK => self.add(kept, (definitions, block), depth)?,
                        _ => return None,
                    },
                    (Opcode::ShiftLeft, [_, Value::Constant(SAMPLER_ID_SHIFT)]) => {}
                    _ => return None,
                }
            }
        }
        Some(())
    }
}

/// Where the texture pool index of handle `value` comes from in `block`; none for an index the
/// program computes.
pub(super) fn index_source(
    value: Value,
    definitions: &Definitions<'_>,
    block: usize,
) -> Option<PoolTextureHandle> {
    let mut parts = IndexParts::default();
    parts.add(value, (definitions, block), COMBINE_DEPTH)?;
    match (parts.constant, parts.words) {
        (index, [None, _]) => Some(PoolTextureHandle::Immediate(index)),
        (0, [Some(word), None]) => Some(PoolTextureHandle::Word(word)),
        (0, [Some(first), Some(second)]) => Some(PoolTextureHandle::Combined([first, second])),
        _ => None,
    }
}
