//! Stream-position translation reads the CPU mirror without tracking or waiting.
//! Snapshot workers retain their tracked captures.
use crate::{
    GpuAddressSpace, TextureDescriptor,
    shader_capture::{ProgramLayout, ResourceCaptureRequest, ShaderCaptureError, texture_state},
};
use jinnxd_kernel::DeviceMemoryView;
use jinnxd_shader::{
    CaptureError, DiscoveryError, DiscoveryInput, QueryError, QueryResult, ShaderIsa, Stage,
    StageInputQueries, TextureComparison, TextureKey, TextureState, TransformFeedback,
    resolve_texture_index,
};
use std::sync::Arc;

/// Borrows the issuing channel's current maps, binding state and retained memory.
/// No mapping guard or guest slice survives an individual copy.
pub struct LiveStageQueries<'a, 'm> {
    code: GuestCode<'a, 'm>,
    memory: &'a DeviceMemoryView<'m>,
    resources: &'a ResourceCaptureRequest,
    lengths: [u32; 18],
}
/// One stage's guest code at its program address, read untracked: the
/// graphics header, then the code that discovery offsets count from.
pub(crate) struct GuestCode<'a, 'm> {
    maps: &'a GpuAddressSpace,
    memory: &'a DeviceMemoryView<'m>,
    address: u64,
    layout: ProgramLayout,
}
impl<'a, 'm> GuestCode<'a, 'm> {
    pub(crate) fn new(
        maps: &'a GpuAddressSpace,
        memory: &'a DeviceMemoryView<'m>,
        address: u64,
        stage: Stage,
        isa: ShaderIsa,
    ) -> Self {
        Self {
            maps,
            memory,
            address,
            layout: ProgramLayout::of(stage, isa),
        }
    }
    fn read(&self, offset: u64, output: &mut [u8]) -> Result<(), ShaderCaptureError> {
        let address = self
            .address
            .checked_add(self.layout.code_offset())
            .and_then(|base| base.checked_add(offset))
            .ok_or(ShaderCaptureError::Invalid("shader code address overflow"))?;
        self.maps
            .read_untracked(self.memory, address, output)
            .map_err(Into::into)
    }
    fn word(&self, offset: u64) -> Result<u64, ShaderCaptureError> {
        let mut bytes = [0; 8];
        self.read(offset, &mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }
    pub(crate) fn graphics_header(
        &self,
    ) -> Result<Option<[u64; jinnxd_shader::GRAPHICS_HEADER_WORDS]>, ShaderCaptureError> {
        if self.layout == ProgramLayout::Compute {
            return Ok(None);
        }
        let mut bytes = [0u8; 80];
        self.maps
            .read_untracked(self.memory, self.address, &mut bytes)?;
        Ok(Some(std::array::from_fn(|index| {
            u64::from_le_bytes(bytes[index * 8..index * 8 + 8].try_into().unwrap())
        })))
    }
    /// The captured contiguous and sparse code words equal the guest code.
    pub(crate) fn matches(&self, captured: &DiscoveryInput) -> Result<bool, ShaderCaptureError> {
        let mut bytes = [0u8; 4096];
        for (chunk, words) in captured.code_words().chunks(512).enumerate() {
            let data = &mut bytes[..words.len() * 8];
            self.read(chunk as u64 * 4096, data)?;
            if data
                .chunks_exact(8)
                .zip(words)
                .any(|(bytes, word)| u64::from_le_bytes(bytes.try_into().unwrap()) != *word)
            {
                return Ok(false);
            }
        }
        for (offset, word) in captured.extra_code_words() {
            if self.word(offset)? != word {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
impl<'a, 'm> LiveStageQueries<'a, 'm> {
    pub fn new(
        maps: &'a GpuAddressSpace,
        memory: &'a DeviceMemoryView<'m>,
        resources: &'a ResourceCaptureRequest,
        code_address: u64,
        stage: Stage,
        isa: ShaderIsa,
    ) -> Result<Self, ShaderCaptureError> {
        if resources.texture_buffer_slot >= 18 {
            return Err(ShaderCaptureError::Capture(
                CaptureError::MissingConstantBufferLength(resources.texture_buffer_slot.into()),
            ));
        }
        let lengths = crate::shader_capture::declared_lengths(resources)?
            .map(|value| value.expect("every slot has a declared length"));
        Ok(Self {
            code: GuestCode::new(maps, memory, code_address, stage, isa),
            memory,
            resources,
            lengths,
        })
    }
    fn word(&self, slot: u16, offset: u32) -> Result<Option<u32>, ShaderCaptureError> {
        if offset >= crate::shader_capture::MAX_CONSTANT_BUFFER_BYTES as u32 / 4 {
            return Err(ShaderCaptureError::Invalid(
                "texture handle offset exceeds capture limit",
            ));
        }
        let Some(buffer) = self
            .resources
            .constant_buffers
            .get(usize::from(slot))
            .and_then(Option::as_ref)
        else {
            return Ok(None);
        };
        let offset = u64::from(offset)
            .checked_mul(4)
            .ok_or(ShaderCaptureError::Invalid(
                "constant buffer offset overflow",
            ))?;
        let address = buffer
            .address
            .checked_add(offset)
            .ok_or(ShaderCaptureError::Invalid(
                "constant buffer address overflow",
            ))?;
        let mut bytes = [0; 4];
        self.memory
            .read_untracked(address, &mut bytes)
            .map_err(crate::MapError::Backing)?;
        Ok(Some(u32::from_le_bytes(bytes)))
    }
    /// The texture pool descriptor `key` selects, or `None` for a handle outside the pool.
    fn pool_descriptor(
        &self,
        key: TextureKey,
    ) -> QueryResult<Option<TextureDescriptor>, ShaderCaptureError> {
        let index =
            resolve_texture_index(key, self.resources.texture_buffer_slot, |slot, offset| {
                // An unbound texture handle resolves to zero; constant buffer 1
                // reads instead report absent CPU storage.
                Ok(self
                    .word(slot, offset)
                    .map_err(QueryError::Access)?
                    .unwrap_or(0))
            })?;
        if index as usize >= self.resources.texture_pool_length {
            return Ok(None);
        }
        let address = self
            .resources
            .texture_pool_address
            .checked_add(u64::from(index) * 32)
            .ok_or(QueryError::Access(ShaderCaptureError::Invalid(
                "texture pool address overflow",
            )))?;
        let mut bytes = [0; 32];
        self.code
            .maps
            .read_untracked(self.memory, address, &mut bytes)
            .map_err(|e| QueryError::Access(ShaderCaptureError::Memory(e)))?;
        TextureDescriptor::from_bytes(&bytes)
            .map(Some)
            .map_err(|_| {
                QueryError::Access(ShaderCaptureError::Invalid("invalid texture descriptor"))
            })
    }
}
impl StageInputQueries for LiveStageQueries<'_, '_> {
    type AccessError = ShaderCaptureError;
    fn code_word(&self, offset: u64) -> QueryResult<u64, Self::AccessError> {
        if !offset.is_multiple_of(8) {
            return Err(QueryError::Discovery(DiscoveryError::UnalignedTarget(
                offset,
            )));
        }
        self.code.word(offset).map_err(QueryError::Access)
    }
    fn graphics_header(
        &self,
    ) -> QueryResult<Option<[u64; jinnxd_shader::GRAPHICS_HEADER_WORDS]>, Self::AccessError> {
        self.code.graphics_header().map_err(QueryError::Access)
    }
    fn code_matches(&self, captured: &DiscoveryInput) -> QueryResult<bool, Self::AccessError> {
        self.code.matches(captured).map_err(QueryError::Access)
    }
    fn cb1_word(&self, offset: u32) -> QueryResult<u32, Self::AccessError> {
        // CB1 offsets are bytes and need not be aligned.
        let bank = jinnxd_shader::COMPILER_CONSTANT_BANK as usize;
        let buffer = self.resources.constant_buffers[bank].ok_or(QueryError::Access(
            ShaderCaptureError::Invalid("shader CB1 is unbound"),
        ))?;
        let address = buffer
            .address
            .checked_add(u64::from(offset))
            .ok_or(QueryError::Access(ShaderCaptureError::Invalid(
                "shader CB1 address overflow",
            )))?;
        let mut bytes = [0; 4];
        self.memory
            .read_untracked(address, &mut bytes)
            .map_err(|e| {
                QueryError::Access(ShaderCaptureError::Memory(crate::MapError::Backing(e)))
            })?;
        Ok(u32::from_le_bytes(bytes))
    }
    fn complete_code(&self, extent: u64) -> QueryResult<Arc<[u64]>, Self::AccessError> {
        let size = usize::try_from(extent).map_err(|_| {
            QueryError::Access(ShaderCaptureError::Invalid("shader code extent overflow"))
        })?;
        if extent == 0 || !extent.is_multiple_of(8) {
            return Err(QueryError::Access(ShaderCaptureError::Invalid(
                "unaligned shader code extent",
            )));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(|error| {
            QueryError::Access(ShaderCaptureError::Memory(crate::MapError::Allocation(
                error,
            )))
        })?;
        bytes.resize(size, 0);
        self.code.read(0, &mut bytes).map_err(QueryError::Access)?;
        Ok(bytes
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>()
            .into())
    }
    fn constant_buffer_word(
        &self,
        slot: u16,
        offset: u32,
    ) -> QueryResult<Option<u32>, Self::AccessError> {
        self.word(slot, offset).map_err(QueryError::Access)
    }
    fn texture(&self, key: TextureKey) -> QueryResult<TextureState, Self::AccessError> {
        match self.pool_descriptor(key)? {
            Some(descriptor) => texture_state(&descriptor).map_err(QueryError::Access),
            // Out-of-pool handles use a one-dimensional, unformatted descriptor.
            None => Ok(TextureState {
                dimension: rspirv::spirv::Dim::Dim1D,
                array: false,
                multisample: false,
                shadow: false,
                format: rspirv::spirv::ImageFormat::Unknown,
                normalized_coordinates: false,
            }),
        }
    }
    fn texture_comparison(
        &self,
        key: TextureKey,
    ) -> QueryResult<Option<TextureComparison>, Self::AccessError> {
        if key.is_pool_indexed() {
            return Ok(Some(TextureComparison::Native));
        }
        let Some(descriptor) = self.pool_descriptor(key)? else {
            return Ok(Some(TextureComparison::Native));
        };
        crate::shader_capture::texture_comparison(&descriptor, || {
            let handle = crate::TextureHandle {
                constant_buffer_slot: key.constant_buffer_slot,
                handle: key.handle as u32,
            };
            let (texture_slot, sampler_slot) = handle.slots(self.resources.texture_buffer_slot);
            let ids =
                handle.resolve_scalar_words(self.resources.sampler_index, |sampler, offset| {
                    let slot = if sampler { sampler_slot } else { texture_slot };
                    self.word(slot, offset as u32)
                        .map(Option::unwrap_or_default)
                })?;
            crate::shader_capture::read_sampler_comparison(
                self.code.maps,
                self.memory,
                self.resources.sampler_pool_address,
                self.resources.sampler_pool_length,
                ids.sampler,
            )
            .map_err(ShaderCaptureError::Memory)
        })
        .map(Some)
        .map_err(QueryError::Access)
    }
    fn constant_buffer_array_length(&self, slot: u32) -> QueryResult<u32, Self::AccessError> {
        self.lengths
            .get(slot as usize)
            .copied()
            .ok_or(QueryError::Capture(
                CaptureError::MissingConstantBufferLength(slot),
            ))
    }
    fn texture_pool_length(&self) -> u32 {
        self.resources.texture_pool_length as u32
    }
    fn sampler_pool_length(&self) -> u32 {
        self.resources.sampler_pool_length
    }
    fn constant_buffer_use(&self) -> u32 {
        self.resources
            .constant_buffers
            .iter()
            .enumerate()
            .fold(0, |mask, (slot, b)| mask | (u32::from(b.is_some()) << slot))
    }
    fn unaligned_storage_buffers(&self) -> bool {
        self.resources.unaligned_storage_buffers
    }
    fn transform_feedback(&self) -> &TransformFeedback {
        &self.resources.transform_feedback
    }
}

#[cfg(test)]
#[path = "../tests/unit/shader_live.rs"]
mod tests;
