use crate::TextureCacheError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerIndex {
    Independent,
    ViaHeaderIndex,
}

/// Shader metadata's encoded constant-buffer slots and handle word offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureHandle {
    pub constant_buffer_slot: i32,
    pub handle: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureHandleIds {
    pub texture: u32,
    pub sampler: u32,
}

impl TextureHandle {
    pub fn slots(self, default: u16) -> (u16, u16) {
        if self.constant_buffer_slot < 0 {
            return (default, default);
        }
        let slots = self.constant_buffer_slot as u32;
        let texture = slots as u16;
        let high = (slots >> 16) as u16;
        (texture, if high == 0 { texture } else { high - 1 })
    }

    /// Scalar/constant-buffer array binding uses captured bounded words. A word
    /// beyond a captured buffer is zero.
    pub fn resolve_cached(
        self,
        texture_words: &[u32],
        sampler_words: &[u32],
        sampler_index: SamplerIndex,
    ) -> Result<TextureHandleIds, TextureCacheError> {
        self.resolve_words(sampler_index, |sampler, offset| {
            Ok(if sampler {
                sampler_words
            } else {
                texture_words
            }
            .get(offset)
            .copied()
            .unwrap_or(0))
        })
    }

    /// Resolves scalar metadata against the selected constant-buffer words.
    ///
    /// # Errors
    /// Returns the reader's error if a required word cannot be read, or an unsupported-mode
    /// error converted from `TextureCacheError` if the metadata is not a scalar handle.
    pub fn resolve_words<E: From<TextureCacheError>>(
        self,
        sampler_index: SamplerIndex,
        read: impl FnMut(bool, usize) -> Result<u32, E>,
    ) -> Result<TextureHandleIds, E> {
        let kind = self.handle >> 28;
        if kind > 3 {
            return Err(TextureCacheError::Unsupported("non-cached texture handle binding").into());
        }
        self.resolve_scalar_words(sampler_index, read)
    }

    /// Resolves a scalar handle whose kind the caller has checked is 0 to 3.
    pub(crate) fn resolve_scalar_words<E>(
        self,
        sampler_index: SamplerIndex,
        mut read: impl FnMut(bool, usize) -> Result<u32, E>,
    ) -> Result<TextureHandleIds, E> {
        let kind = self.handle >> 28;
        let texture_offset = (self.handle & 0x3fff) as usize;
        let sampler_offset = ((self.handle >> 14) & 0x3fff) as usize;
        let mut packed = read(false, texture_offset)?;
        if kind != 0 {
            let sampler = if kind == 3 {
                sampler_offset as u32
            } else {
                read(true, sampler_offset)?
            };
            packed |= if kind >= 2 {
                sampler.wrapping_shl(20)
            } else {
                sampler
            };
        }
        let texture = packed & 0xfffff;
        Ok(TextureHandleIds {
            texture,
            sampler: match sampler_index {
                SamplerIndex::Independent => packed >> 20,
                SamplerIndex::ViaHeaderIndex => texture,
            },
        })
    }

    /// Guest array handles are eight bytes apart in the captured word buffer.
    pub fn resolve_array_cached(
        self,
        texture_words: &[u32],
        sampler_words: &[u32],
        index: u32,
        sampler_index: SamplerIndex,
    ) -> Result<TextureHandleIds, TextureCacheError> {
        Self {
            handle: self.handle.wrapping_add(index.wrapping_mul(2)),
            ..self
        }
        .resolve_cached(texture_words, sampler_words, sampler_index)
    }
}
