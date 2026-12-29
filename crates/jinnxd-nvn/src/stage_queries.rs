//! The translator's reads of one stage of a bound program, answered from retained program
//! contents, the ordered pool view and the command buffer's bindings in the console's layout.
//! The code's process and GPU addresses match.
use crate::{pools::HostPools, release::family::HandleBuffer};
use jinnxd_gpu::{SamplerIndex, TextureCacheError, TextureHandle, TextureHandleIds};
use jinnxd_shader::{
    CaptureError, QueryError, QueryResult, StageInputQueries, TextureComparison, TextureKey,
    TextureState, TransformFeedback,
};
use std::sync::Arc;

/// Hardware constant buffer slots.
const SLOTS: usize = 18;
/// The compiler's constant data bank.
const COMPILER_CONSTANTS: usize = jinnxd_shader::COMPILER_CONSTANT_BANK as usize;

/// A failed read of what a stage reads.
#[derive(Debug)]
pub(crate) enum AccessError {
    /// Process memory at the address cannot be read.
    Memory {
        address: u64,
        error: jinnxd_memory::GuestMemoryError,
    },
    /// The stage reads the compiler's constants, which its program does not bind.
    UnboundConstants,
    Texture(TextureCacheError),
    UnboundBuffer(u16),
    /// The stage reads code or constants past its program content.
    OutsideContent {
        address: u64,
    },
    /// GPU writes to the read bytes cannot be copied back to process memory.
    Readback(jinnxd_gpu::HostDriverError),
}
impl std::fmt::Display for AccessError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Memory { address, error } => write!(formatter, "{address:#x}: {error}"),
            Self::Texture(error) => error.fmt(formatter),
            Self::UnboundBuffer(slot) => write!(
                formatter,
                "a texture handle in unbound constant buffer {slot}"
            ),
            Self::UnboundConstants => formatter.write_str("the compiler's constants are not bound"),
            Self::OutsideContent { address } => {
                write!(formatter, "{address:#x} is past the program's content")
            }
            Self::Readback(error) => write!(formatter, "reading back GPU writes: {error}"),
        }
    }
}
impl std::error::Error for AccessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Memory { error, .. } => Some(error),
            Self::Texture(error) => Some(error),
            Self::Readback(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl From<TextureCacheError> for AccessError {
    fn from(error: TextureCacheError) -> Self {
        Self::Texture(error)
    }
}

/// A stage's code and constant data as its program content holds them: the bytes from the code
/// address `address`. Translation reads code and headers here; the ordered pool view overlays
/// buffer writes onto the compiler's constants.
#[derive(Clone, Copy)]
pub(crate) struct StageBytes<'a> {
    pub(crate) address: u64,
    pub(crate) bytes: &'a [u8],
}
impl<'a> StageBytes<'a> {
    /// The bytes from `address` to the end.
    pub(crate) fn from(&self, address: u64) -> Option<&'a [u8]> {
        let start = usize::try_from(address.checked_sub(self.address)?).ok()?;
        self.bytes.get(start..)
    }
    /// `length` bytes at `address`.
    pub(crate) fn get(&self, address: u64, length: usize) -> Option<&'a [u8]> {
        self.from(address)?.get(..length)
    }
}

/// What one stage reads besides its code.
#[derive(Clone, Copy)]
pub(crate) struct StageResources<'a> {
    /// Each hardware constant buffer slot's GPU address and size.
    pub(crate) constant_buffers: [Option<(u64, u64)>; SLOTS],
    /// The handle buffer's layout and words for this stage.
    pub(crate) handle_buffer: HandleBuffer,
    pub(crate) handles: &'a [u32],
    pub(crate) compute_bank: Option<&'a [u8]>,
    pub(crate) root_tables: &'a crate::draw::RootTables,
    /// Whether host storage buffer offset alignment exceeds guest 4-byte alignment.
    pub(crate) unaligned_storage_buffers: bool,
    /// The state of the texture a pool index names.
    pub(crate) texture: &'a dyn Fn(TextureHandleIds) -> TextureState,
}

pub(crate) struct StageQueries<'a> {
    pools: &'a HostPools,
    stage: StageBytes<'a>,
    /// The program header, which the code follows.
    header: u64,
    code: u64,
    resources: StageResources<'a>,
    feedback: TransformFeedback,
}
impl<'a> StageQueries<'a> {
    pub(crate) fn new(
        pools: &'a HostPools,
        stage: StageBytes<'a>,
        header: u64,
        code: u64,
        resources: StageResources<'a>,
        feedback: TransformFeedback,
    ) -> Self {
        Self {
            pools,
            stage,
            header,
            code,
            resources,
            feedback,
        }
    }
    /// Bytes of the stage's content: translation reads the code, header and compiler constants
    /// only here.
    fn read_stage(&self, address: u64, bytes: &mut [u8]) -> Result<(), AccessError> {
        let found = self
            .stage
            .get(address, bytes.len())
            .ok_or(AccessError::OutsideContent { address })?;
        bytes.copy_from_slice(found);
        Ok(())
    }
    /// Word `offset` of the buffer at `slot`; the texture buffer holds the bound handles.
    fn buffer_word(&self, slot: u16, offset: u32) -> Result<Option<u32>, AccessError> {
        if usize::from(slot) == COMPILER_CONSTANTS && !self.stage.bytes.is_empty() {
            let Some((address, size)) = self.resources.constant_buffers[COMPILER_CONSTANTS] else {
                return Ok(None);
            };
            let byte = u64::from(offset) * 4;
            if byte + 4 > size {
                return Ok(Some(0));
            }
            let mut bytes = [0; 4];
            self.read_stage(address + byte, &mut bytes)?;
            return Ok(Some(u32::from_le_bytes(bytes)));
        }
        if slot == 0
            && let Some(value) = self
                .resources
                .compute_bank
                .and_then(|bank| packed_word(bank, offset))
        {
            return Ok(Some(value));
        }
        if let Some(value) = self.resources.root_tables.word(slot, offset) {
            return Ok(Some(value));
        }
        buffer_word(
            self.pools,
            &self.resources.constant_buffers,
            self.resources.handle_buffer,
            self.resources.handles,
            slot,
            offset,
        )
    }
}
impl StageInputQueries for StageQueries<'_> {
    type AccessError = AccessError;
    fn code_word(&self, offset: u64) -> QueryResult<u64, AccessError> {
        let mut bytes = [0; 8];
        self.read_stage(self.code + offset, &mut bytes)
            .map_err(QueryError::Access)?;
        Ok(u64::from_le_bytes(bytes))
    }
    fn graphics_header(
        &self,
    ) -> QueryResult<Option<[u64; jinnxd_shader::GRAPHICS_HEADER_WORDS]>, AccessError> {
        if self.header == self.code {
            return Ok(None);
        }
        let mut bytes = [0u8; jinnxd_shader::GRAPHICS_HEADER_WORDS * 8];
        self.read_stage(self.header, &mut bytes)
            .map_err(QueryError::Access)?;
        Ok(Some(std::array::from_fn(|index| {
            u64::from_le_bytes(bytes[index * 8..index * 8 + 8].try_into().unwrap())
        })))
    }
    fn cb1_word(&self, offset: u32) -> QueryResult<u32, AccessError> {
        let (address, size) = self.resources.constant_buffers[COMPILER_CONSTANTS]
            .ok_or(QueryError::Access(AccessError::UnboundConstants))?;
        if u64::from(offset) + 4 > size {
            return Ok(0);
        }
        let mut bytes = [0; 4];
        self.read_stage(address + u64::from(offset), &mut bytes)
            .map_err(QueryError::Access)?;
        Ok(u32::from_le_bytes(bytes))
    }
    fn complete_code(&self, extent: u64) -> QueryResult<Arc<[u64]>, AccessError> {
        let mut bytes = vec![0u8; extent as usize];
        self.read_stage(self.code, &mut bytes)
            .map_err(QueryError::Access)?;
        Ok(bytes
            .chunks_exact(8)
            .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
            .collect())
    }
    fn constant_buffer_word(
        &self,
        slot: u16,
        offset: u32,
    ) -> QueryResult<Option<u32>, AccessError> {
        self.buffer_word(slot, offset).map_err(QueryError::Access)
    }
    fn texture(&self, key: TextureKey) -> QueryResult<TextureState, AccessError> {
        let ids = texture_ids(key, self.resources.handle_buffer, |slot, offset| {
            Ok(self.buffer_word(slot, offset)?.unwrap_or(0))
        })
        .map_err(QueryError::Access)?;
        Ok((self.resources.texture)(ids))
    }
    /// This driver keeps the native comparison, so its translations record no comparison.
    fn texture_comparison(
        &self,
        _: TextureKey,
    ) -> QueryResult<Option<TextureComparison>, AccessError> {
        Ok(None)
    }
    fn constant_buffer_array_length(&self, slot: u32) -> QueryResult<u32, AccessError> {
        if slot == 0
            && let Some(bytes) = self.resources.compute_bank
        {
            return Ok((bytes.len() / 8) as u32);
        }
        let buffer =
            self.resources
                .constant_buffers
                .get(slot as usize)
                .ok_or(QueryError::Capture(
                    CaptureError::MissingConstantBufferLength(slot),
                ))?;
        Ok(buffer.map_or(0, |(_, size)| (size / 8) as u32))
    }
    // The block form sizes its heaps within the device's limits and reads no pool's.
    fn texture_pool_length(&self) -> u32 {
        0
    }
    fn sampler_pool_length(&self) -> u32 {
        0
    }
    fn constant_buffer_use(&self) -> u32 {
        let bound = self.resources.constant_buffers.iter().enumerate();
        let packed = self.resources.compute_bank.is_some();
        bound.fold(u32::from(packed), |mask, (slot, buffer)| {
            mask | (u32::from(buffer.is_some()) << slot)
        }) | 1 << self.resources.handle_buffer.slot
    }
    fn unaligned_storage_buffers(&self) -> bool {
        self.resources.unaligned_storage_buffers
    }
    fn transform_feedback(&self) -> &TransformFeedback {
        &self.feedback
    }
}

/// Resolves shader metadata with the handle buffer's slot and the GPU's scalar handle codec.
pub(crate) fn texture_ids(
    key: TextureKey,
    handle_buffer: HandleBuffer,
    mut read: impl FnMut(u16, u32) -> Result<u32, AccessError>,
) -> Result<TextureHandleIds, AccessError> {
    let handle = TextureHandle {
        constant_buffer_slot: key.constant_buffer_slot,
        handle: key.handle as u32,
    };
    let (texture, sampler) = handle.slots(handle_buffer.slot);
    handle.resolve_words(SamplerIndex::Independent, |is_sampler, word| {
        read(if is_sampler { sampler } else { texture }, word as u32)
    })
}

/// One word of a packed compute bank used to resolve a resource. The three counts
/// following the aligned bank size can come from a GPU-written indirect command.
pub(crate) fn packed_word(bank: &[u8], word: u32) -> Option<u32> {
    let at = word as usize * 4;
    (at == 0 || at >= crate::program::compute_bank::GROUP_HEADER_BYTES).then(|| {
        bank.get(at..at + 4)
            .map_or(0, |bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
    })
}

/// One metadata word from the bound handle buffer or a guest constant buffer.
/// Unbound buffers have no word. Offsets beyond a bound buffer read as zero, as does unreadable
/// memory no pool holds: a bind can outlive its buffer, and a stage can name a handle there that
/// it does not reach. The compiler's constants are part of the program and have no such bind.
pub(crate) fn buffer_word(
    pools: &HostPools,
    slots: &[Option<(u64, u64)>; SLOTS],
    handle_buffer: HandleBuffer,
    handles: &[u32],
    slot: u16,
    offset: u32,
) -> Result<Option<u32>, AccessError> {
    let byte = u64::from(offset) * 4;
    if slot == handle_buffer.slot {
        return Ok(Some(handles.get(offset as usize).copied().unwrap_or(0)));
    }
    let Some((address, size)) = slots.get(usize::from(slot)).copied().flatten() else {
        return Ok(None);
    };
    if byte + 4 > size {
        return Ok(Some(0));
    }
    let address = address + byte;
    match pools.read_metadata(address) {
        Ok(bytes) => Ok(Some(u32::from_le_bytes(bytes))),
        Err(AccessError::Memory { .. })
            if usize::from(slot) != COMPILER_CONSTANTS && !pools.holds(address) =>
        {
            Ok(Some(0))
        }
        Err(error) => Err(error),
    }
}
