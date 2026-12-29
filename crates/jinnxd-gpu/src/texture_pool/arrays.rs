use crate::{SamplerIndex, TextureCacheError, TextureHandle};

/// An array binding either indexes a pool directly or decodes handles
/// from captured words or a bounded live reader owned by the binding caller.
pub enum TextureArraySource<'a> {
    Direct,
    /// Reads one word from the texture (false) or sampler (true) CB. The
    /// caller retains mappings and returns zero outside the selected bounds.
    /// A confirmed array can reuse its entries without invoking the reader.
    Live {
        handle: TextureHandle,
        read: &'a dyn Fn(bool, usize) -> Result<u32, TextureCacheError>,
        sampler_index: SamplerIndex,
    },
    Cached {
        handle: TextureHandle,
        texture_words: &'a [u32],
        sampler_words: &'a [u32],
        sampler_index: SamplerIndex,
    },
}

impl TextureArraySource<'_> {
    pub(crate) fn resolve(&self, index: u32) -> Result<crate::TextureHandleIds, TextureCacheError> {
        match self {
            Self::Direct => Ok(crate::TextureHandleIds {
                texture: index,
                sampler: index,
            }),
            Self::Cached {
                handle,
                texture_words,
                sampler_words,
                sampler_index,
            } => handle.resolve_array_cached(texture_words, sampler_words, index, *sampler_index),
            Self::Live {
                handle,
                read,
                sampler_index,
            } => TextureHandle {
                handle: handle.handle.wrapping_add(index.wrapping_mul(2)),
                ..*handle
            }
            .resolve_words(*sampler_index, read),
        }
    }
}
