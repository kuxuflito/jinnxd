//! Resource identities, shapes and errors shared by shader translation.
use crate::{BindingError, Stage};
use rspirv::spirv::Dim;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CaptureError {
    InputAccess,
    MissingGraphicsHeader,
    InvalidStage(u8),
    UnsupportedHeaderVersion(u8),
    MissingConstantBufferLength(u32),
    MissingTexture(TextureKey),
    RequiredTextureWord {
        stage: Stage,
        key: TextureKey,
        slot: u16,
        offset: u32,
    },
    RequiredTextureWords(Vec<(Stage, TextureKey, u16, u32)>),
    RequiredTextureDescriptor {
        stage: Stage,
        index: u32,
    },
    ConflictingTexture(TextureKey),
    InvalidStageGroup,
    ConflictingVertexState(&'static str),
}
impl std::fmt::Display for CaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "incomplete shader capture: {self:?}")
    }
}
impl std::error::Error for CaptureError {}

/// These are translator lookup keys, not resolved guest descriptor addresses.
/// The slot may be -1 or contain packed texture/sampler CB slots.
#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash,
)]
pub struct TextureKey {
    pub constant_buffer_slot: i32,
    pub handle: i32,
}

impl TextureKey {
    /// The handle kind, in the top four bits, of textures a shader selects from the pools.
    const POOL_INDEXED_KIND: u32 = 4;
    /// The key shared by every texture a shader selects from the pools by a run-time index.
    pub const POOL_INDEXED: Self = Self {
        constant_buffer_slot: 0,
        handle: (Self::POOL_INDEXED_KIND << 28) as i32,
    };

    /// Whether this key names textures the shader selects from the pools by index.
    #[must_use]
    pub fn is_pool_indexed(self) -> bool {
        self.handle as u32 >> 28 == Self::POOL_INDEXED_KIND
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResourceError {
    InvalidConstantBuffer(u32),
    InvalidTextureDimension(Dim),
    Binding(BindingError),
    Capture(CaptureError),
}
impl std::fmt::Display for ResourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "shader resource error: {self:?}")
    }
}
impl std::error::Error for ResourceError {}
impl From<BindingError> for ResourceError {
    fn from(error: BindingError) -> Self {
        Self::Binding(error)
    }
}
impl From<CaptureError> for ResourceError {
    fn from(error: CaptureError) -> Self {
        Self::Capture(error)
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureShape {
    pub dimension: Dim,
    pub array: bool,
    pub multisample: bool,
    pub shadow: bool,
}
impl TextureShape {
    pub(crate) fn dimensions(self) -> Result<u32, ResourceError> {
        match self.dimension {
            Dim::Dim1D | Dim::DimBuffer => Ok(1),
            Dim::Dim2D => Ok(2),
            Dim::Dim3D | Dim::DimCube => Ok(3),
            other => Err(ResourceError::InvalidTextureDimension(other)),
        }
    }

    pub(crate) fn coordinate_count(self) -> Result<usize, ResourceError> {
        Ok(self.dimensions()? as usize + usize::from(self.array))
    }

    pub(crate) fn size_count(self) -> Result<usize, ResourceError> {
        Ok(if self.dimension == Dim::DimCube {
            2
        } else {
            self.dimensions()? as usize
        } + usize::from(self.array))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextureScalarType {
    Float,
    UnsignedInteger,
    SignedInteger,
}

pub(crate) fn texture_scalar_type(format: rspirv::spirv::ImageFormat) -> TextureScalarType {
    use rspirv::spirv::ImageFormat::*;
    match format {
        Rgba32ui | Rgba16ui | Rgba8ui | R32ui | Rgb10a2ui | Rg32ui | Rg16ui | Rg8ui | R16ui
        | R8ui => TextureScalarType::UnsignedInteger,
        Rgba32i | Rgba16i | Rgba8i | R32i | Rg32i | Rg16i | Rg8i | R16i | R8i => {
            TextureScalarType::SignedInteger
        }
        _ => TextureScalarType::Float,
    }
}
