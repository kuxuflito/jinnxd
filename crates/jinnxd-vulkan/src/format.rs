//! Renderer formats, their Vulkan equivalents and device support.
//!
//! `Format` names the texture, render-target and vertex formats the GPU layer
//! requests. A format without a Vulkan equivalent maps to `UNDEFINED`; vertex
//! conversion substitutes one where the host has a wider replacement.
use ash::vk;

/// Numeric interpretation of a renderer format's components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatNumericClass {
    UnsignedNormalized,
    SignedNormalized,
    Float,
    Integer,
    Scaled,
    DepthStencil,
}

macro_rules! formats {
    ($($name:ident => $vulkan:ident, $numeric:ident;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Format {
            $($name,)*
        }
        impl Format {
            pub const ALL: &[Self] = &[$(Self::$name,)*];
            /// A renderer format for an already selected native storage format.
            pub fn from_vulkan(format: vk::Format) -> Option<Self> {
                Self::ALL.iter().copied().find(|candidate| candidate.vulkan() == format)
            }

            /// The numeric interpretation of this format.
            pub fn numeric_class(self) -> FormatNumericClass {
                match self {
                    $(Self::$name => FormatNumericClass::$numeric,)*
                }
            }

            /// The Vulkan format with the same memory layout and interpretation.
            pub fn vulkan(self) -> vk::Format {
                match self {
                    $(Self::$name => vk::Format::$vulkan,)*
                }
            }
        }
    };
}

formats! {
    R8Unorm => R8_UNORM, UnsignedNormalized;
    R8Snorm => R8_SNORM, SignedNormalized;
    R8Uint => R8_UINT, Integer;
    R8Sint => R8_SINT, Integer;
    R16Float => R16_SFLOAT, Float;
    R16Unorm => R16_UNORM, UnsignedNormalized;
    R16Snorm => R16_SNORM, SignedNormalized;
    R16Uint => R16_UINT, Integer;
    R16Sint => R16_SINT, Integer;
    R32Float => R32_SFLOAT, Float;
    R32Uint => R32_UINT, Integer;
    R32Sint => R32_SINT, Integer;
    R8G8Unorm => R8G8_UNORM, UnsignedNormalized;
    R8G8Snorm => R8G8_SNORM, SignedNormalized;
    R8G8Uint => R8G8_UINT, Integer;
    R8G8Sint => R8G8_SINT, Integer;
    R16G16Float => R16G16_SFLOAT, Float;
    R16G16Unorm => R16G16_UNORM, UnsignedNormalized;
    R16G16Snorm => R16G16_SNORM, SignedNormalized;
    R16G16Uint => R16G16_UINT, Integer;
    R16G16Sint => R16G16_SINT, Integer;
    R32G32Float => R32G32_SFLOAT, Float;
    R32G32Uint => R32G32_UINT, Integer;
    R32G32Sint => R32G32_SINT, Integer;
    R8G8B8Unorm => R8G8B8_UNORM, UnsignedNormalized;
    R8G8B8Snorm => R8G8B8_SNORM, SignedNormalized;
    R8G8B8Uint => R8G8B8_UINT, Integer;
    R8G8B8Sint => R8G8B8_SINT, Integer;
    R16G16B16Float => R16G16B16_SFLOAT, Float;
    R16G16B16Unorm => R16G16B16_UNORM, UnsignedNormalized;
    R16G16B16Snorm => R16G16B16_SNORM, SignedNormalized;
    R16G16B16Uint => R16G16B16_UINT, Integer;
    R16G16B16Sint => R16G16B16_SINT, Integer;
    R32G32B32Float => R32G32B32_SFLOAT, Float;
    R32G32B32Uint => R32G32B32_UINT, Integer;
    R32G32B32Sint => R32G32B32_SINT, Integer;
    R8G8B8A8Unorm => R8G8B8A8_UNORM, UnsignedNormalized;
    R8G8B8A8Snorm => R8G8B8A8_SNORM, SignedNormalized;
    R8G8B8A8Uint => R8G8B8A8_UINT, Integer;
    R8G8B8A8Sint => R8G8B8A8_SINT, Integer;
    R16G16B16A16Float => R16G16B16A16_SFLOAT, Float;
    R16G16B16A16Unorm => R16G16B16A16_UNORM, UnsignedNormalized;
    R16G16B16A16Snorm => R16G16B16A16_SNORM, SignedNormalized;
    R16G16B16A16Uint => R16G16B16A16_UINT, Integer;
    R16G16B16A16Sint => R16G16B16A16_SINT, Integer;
    R32G32B32A32Float => R32G32B32A32_SFLOAT, Float;
    R32G32B32A32Uint => R32G32B32A32_UINT, Integer;
    R32G32B32A32Sint => R32G32B32A32_SINT, Integer;
    S8Uint => S8_UINT, DepthStencil;
    D16Unorm => D16_UNORM, DepthStencil;
    S8UintD24Unorm => D24_UNORM_S8_UINT, DepthStencil;
    D32Float => D32_SFLOAT, DepthStencil;
    D24UnormS8Uint => D24_UNORM_S8_UINT, DepthStencil;
    D32FloatS8Uint => D32_SFLOAT_S8_UINT, DepthStencil;
    R8G8B8A8Srgb => R8G8B8A8_SRGB, UnsignedNormalized;
    R4G4Unorm => R4G4_UNORM_PACK8, UnsignedNormalized;
    R4G4B4A4Unorm => A4B4G4R4_UNORM_PACK16, UnsignedNormalized;
    R5G5B5X1Unorm => A1R5G5B5_UNORM_PACK16, UnsignedNormalized;
    R5G5B5A1Unorm => A1R5G5B5_UNORM_PACK16, UnsignedNormalized;
    R5G6B5Unorm => R5G6B5_UNORM_PACK16, UnsignedNormalized;
    R10G10B10A2Unorm => A2B10G10R10_UNORM_PACK32, UnsignedNormalized;
    R10G10B10A2Uint => A2B10G10R10_UINT_PACK32, Integer;
    R11G11B10Float => B10G11R11_UFLOAT_PACK32, Float;
    R9G9B9E5Float => E5B9G9R9_UFLOAT_PACK32, Float;
    Bc1RgbaUnorm => BC1_RGBA_UNORM_BLOCK, UnsignedNormalized;
    Bc2Unorm => BC2_UNORM_BLOCK, UnsignedNormalized;
    Bc3Unorm => BC3_UNORM_BLOCK, UnsignedNormalized;
    Bc1RgbaSrgb => BC1_RGBA_SRGB_BLOCK, UnsignedNormalized;
    Bc2Srgb => BC2_SRGB_BLOCK, UnsignedNormalized;
    Bc3Srgb => BC3_SRGB_BLOCK, UnsignedNormalized;
    Bc4Unorm => BC4_UNORM_BLOCK, UnsignedNormalized;
    Bc4Snorm => BC4_SNORM_BLOCK, SignedNormalized;
    Bc5Unorm => BC5_UNORM_BLOCK, UnsignedNormalized;
    Bc5Snorm => BC5_SNORM_BLOCK, SignedNormalized;
    Bc7Unorm => BC7_UNORM_BLOCK, UnsignedNormalized;
    Bc7Srgb => BC7_SRGB_BLOCK, UnsignedNormalized;
    Bc6HSfloat => BC6H_SFLOAT_BLOCK, Float;
    Bc6HUfloat => BC6H_UFLOAT_BLOCK, Float;
    Etc2RgbUnorm => ETC2_R8G8B8_UNORM_BLOCK, UnsignedNormalized;
    Etc2RgbaUnorm => ETC2_R8G8B8A8_UNORM_BLOCK, UnsignedNormalized;
    Etc2RgbPtaUnorm => ETC2_R8G8B8A1_UNORM_BLOCK, UnsignedNormalized;
    Etc2RgbSrgb => ETC2_R8G8B8_SRGB_BLOCK, UnsignedNormalized;
    Etc2RgbaSrgb => ETC2_R8G8B8A8_SRGB_BLOCK, UnsignedNormalized;
    Etc2RgbPtaSrgb => ETC2_R8G8B8A1_SRGB_BLOCK, UnsignedNormalized;
    R8Uscaled => R8_USCALED, Scaled;
    R8Sscaled => R8_SSCALED, Scaled;
    R16Uscaled => R16_USCALED, Scaled;
    R16Sscaled => R16_SSCALED, Scaled;
    R32Uscaled => UNDEFINED, Scaled;
    R32Sscaled => UNDEFINED, Scaled;
    R8G8Uscaled => R8G8_USCALED, Scaled;
    R8G8Sscaled => R8G8_SSCALED, Scaled;
    R16G16Uscaled => R16G16_USCALED, Scaled;
    R16G16Sscaled => R16G16_SSCALED, Scaled;
    R32G32Uscaled => UNDEFINED, Scaled;
    R32G32Sscaled => UNDEFINED, Scaled;
    R8G8B8Uscaled => R8G8B8_USCALED, Scaled;
    R8G8B8Sscaled => R8G8B8_SSCALED, Scaled;
    R16G16B16Uscaled => R16G16B16_USCALED, Scaled;
    R16G16B16Sscaled => R16G16B16_SSCALED, Scaled;
    R32G32B32Uscaled => UNDEFINED, Scaled;
    R32G32B32Sscaled => UNDEFINED, Scaled;
    R8G8B8A8Uscaled => R8G8B8A8_USCALED, Scaled;
    R8G8B8A8Sscaled => R8G8B8A8_SSCALED, Scaled;
    R16G16B16A16Uscaled => R16G16B16A16_USCALED, Scaled;
    R16G16B16A16Sscaled => R16G16B16A16_SSCALED, Scaled;
    R32G32B32A32Uscaled => UNDEFINED, Scaled;
    R32G32B32A32Sscaled => UNDEFINED, Scaled;
    R10G10B10A2Snorm => A2B10G10R10_SNORM_PACK32, SignedNormalized;
    R10G10B10A2Sint => A2B10G10R10_SINT_PACK32, Integer;
    R10G10B10A2Uscaled => A2B10G10R10_USCALED_PACK32, Scaled;
    R10G10B10A2Sscaled => A2B10G10R10_SSCALED_PACK32, Scaled;
    Astc4x4Unorm => ASTC_4X4_UNORM_BLOCK, UnsignedNormalized;
    Astc5x4Unorm => ASTC_5X4_UNORM_BLOCK, UnsignedNormalized;
    Astc5x5Unorm => ASTC_5X5_UNORM_BLOCK, UnsignedNormalized;
    Astc6x5Unorm => ASTC_6X5_UNORM_BLOCK, UnsignedNormalized;
    Astc6x6Unorm => ASTC_6X6_UNORM_BLOCK, UnsignedNormalized;
    Astc8x5Unorm => ASTC_8X5_UNORM_BLOCK, UnsignedNormalized;
    Astc8x6Unorm => ASTC_8X6_UNORM_BLOCK, UnsignedNormalized;
    Astc8x8Unorm => ASTC_8X8_UNORM_BLOCK, UnsignedNormalized;
    Astc10x5Unorm => ASTC_10X5_UNORM_BLOCK, UnsignedNormalized;
    Astc10x6Unorm => ASTC_10X6_UNORM_BLOCK, UnsignedNormalized;
    Astc10x8Unorm => ASTC_10X8_UNORM_BLOCK, UnsignedNormalized;
    Astc10x10Unorm => ASTC_10X10_UNORM_BLOCK, UnsignedNormalized;
    Astc12x10Unorm => ASTC_12X10_UNORM_BLOCK, UnsignedNormalized;
    Astc12x12Unorm => ASTC_12X12_UNORM_BLOCK, UnsignedNormalized;
    Astc4x4Srgb => ASTC_4X4_SRGB_BLOCK, UnsignedNormalized;
    Astc5x4Srgb => ASTC_5X4_SRGB_BLOCK, UnsignedNormalized;
    Astc5x5Srgb => ASTC_5X5_SRGB_BLOCK, UnsignedNormalized;
    Astc6x5Srgb => ASTC_6X5_SRGB_BLOCK, UnsignedNormalized;
    Astc6x6Srgb => ASTC_6X6_SRGB_BLOCK, UnsignedNormalized;
    Astc8x5Srgb => ASTC_8X5_SRGB_BLOCK, UnsignedNormalized;
    Astc8x6Srgb => ASTC_8X6_SRGB_BLOCK, UnsignedNormalized;
    Astc8x8Srgb => ASTC_8X8_SRGB_BLOCK, UnsignedNormalized;
    Astc10x5Srgb => ASTC_10X5_SRGB_BLOCK, UnsignedNormalized;
    Astc10x6Srgb => ASTC_10X6_SRGB_BLOCK, UnsignedNormalized;
    Astc10x8Srgb => ASTC_10X8_SRGB_BLOCK, UnsignedNormalized;
    Astc10x10Srgb => ASTC_10X10_SRGB_BLOCK, UnsignedNormalized;
    Astc12x10Srgb => ASTC_12X10_SRGB_BLOCK, UnsignedNormalized;
    Astc12x12Srgb => ASTC_12X12_SRGB_BLOCK, UnsignedNormalized;
    B5G6R5Unorm => R5G6B5_UNORM_PACK16, UnsignedNormalized;
    B5G5R5A1Unorm => A1R5G5B5_UNORM_PACK16, UnsignedNormalized;
    A1B5G5R5Unorm => R5G5B5A1_UNORM_PACK16, UnsignedNormalized;
    B8G8R8A8Unorm => B8G8R8A8_UNORM, UnsignedNormalized;
    B8G8R8A8Srgb => B8G8R8A8_SRGB, UnsignedNormalized;
    B10G10R10A2Unorm => A2R10G10B10_UNORM_PACK32, UnsignedNormalized;
    X8UintD24Unorm => X8_D24_UNORM_PACK32, DepthStencil;
    A8B8G8R8Uint => UNDEFINED, Integer;
}

impl Format {
    pub fn is_depth_or_stencil(self) -> bool {
        self.numeric_class() == FormatNumericClass::DepthStencil
    }

    /// Whether the guest can bind this format as a color render target.
    pub fn is_color_target(self) -> bool {
        use Format::*;
        matches!(
            self,
            R32G32B32A32Float
                | R32G32B32A32Sint
                | R32G32B32A32Uint
                | R16G16B16A16Unorm
                | R16G16B16A16Snorm
                | R16G16B16A16Sint
                | R16G16B16A16Uint
                | R16G16B16A16Float
                | R32G32Float
                | R32G32Sint
                | R32G32Uint
                | B8G8R8A8Unorm
                | B8G8R8A8Srgb
                | B10G10R10A2Unorm
                | R10G10B10A2Unorm
                | R10G10B10A2Uint
                | R8G8B8A8Unorm
                | R8G8B8A8Srgb
                | R8G8B8A8Snorm
                | R8G8B8A8Sint
                | R8G8B8A8Uint
                | R16G16Unorm
                | R16G16Snorm
                | R16G16Sint
                | R16G16Uint
                | R16G16Float
                | R11G11B10Float
                | R32Sint
                | R32Uint
                | R32Float
                | B5G6R5Unorm
                | B5G5R5A1Unorm
                | R8G8Unorm
                | R8G8Snorm
                | R8G8Sint
                | R8G8Uint
                | R16Unorm
                | R16Snorm
                | R16Sint
                | R16Uint
                | R16Float
                | R8Unorm
                | R8Snorm
                | R8Sint
                | R8Uint
        )
    }

    /// Format-specific alignment used by vertex attribute admission.
    /// `A8B8G8R8Uint` uses 1.
    pub fn scalar_size(self) -> u32 {
        use Format::*;
        match self {
            R8Unorm | R8Snorm | R8Uint | R8Sint | R8G8Unorm | R8G8Snorm | R8G8Uint | R8G8Sint
            | R8G8B8Unorm | R8G8B8Snorm | R8G8B8Uint | R8G8B8Sint | R8G8B8A8Unorm
            | R8G8B8A8Snorm | R8G8B8A8Uint | R8G8B8A8Sint | R8G8B8A8Srgb | R4G4Unorm
            | R8Uscaled | R8Sscaled | R8G8Uscaled | R8G8Sscaled | R8G8B8Uscaled | R8G8B8Sscaled
            | R8G8B8A8Uscaled | R8G8B8A8Sscaled | B8G8R8A8Unorm | B8G8R8A8Srgb | S8Uint => 1,
            R16Float | R16Unorm | R16Snorm | R16Uint | R16Sint | R16G16Float | R16G16Unorm
            | R16G16Snorm | R16G16Uint | R16G16Sint | R16G16B16Float | R16G16B16Unorm
            | R16G16B16Snorm | R16G16B16Uint | R16G16B16Sint | R16G16B16A16Float
            | R16G16B16A16Unorm | R16G16B16A16Snorm | R16G16B16A16Uint | R16G16B16A16Sint
            | R4G4B4A4Unorm | R5G5B5X1Unorm | R5G5B5A1Unorm | R5G6B5Unorm | R16Uscaled
            | R16Sscaled | R16G16Uscaled | R16G16Sscaled | R16G16B16Uscaled | R16G16B16Sscaled
            | R16G16B16A16Uscaled | R16G16B16A16Sscaled | B5G6R5Unorm | B5G5R5A1Unorm
            | A1B5G5R5Unorm | D16Unorm => 2,
            R32Float | R32Uint | R32Sint | R32G32Float | R32G32Uint | R32G32Sint
            | R32G32B32Float | R32G32B32Uint | R32G32B32Sint | R32G32B32A32Float
            | R32G32B32A32Uint | R32G32B32A32Sint | R10G10B10A2Unorm | R10G10B10A2Uint
            | R11G11B10Float | R9G9B9E5Float | R32Uscaled | R32Sscaled | R32G32Uscaled
            | R32G32Sscaled | R32G32B32Uscaled | R32G32B32Sscaled | R32G32B32A32Uscaled
            | R32G32B32A32Sscaled | R10G10B10A2Snorm | R10G10B10A2Sint | R10G10B10A2Uscaled
            | R10G10B10A2Sscaled | B10G10R10A2Unorm | S8UintD24Unorm | X8UintD24Unorm
            | D32Float | D24UnormS8Uint => 4,
            D32FloatS8Uint | Bc1RgbaUnorm | Bc1RgbaSrgb | Etc2RgbUnorm | Etc2RgbPtaUnorm
            | Etc2RgbSrgb | Etc2RgbPtaSrgb => 8,
            Bc2Unorm | Bc3Unorm | Bc2Srgb | Bc3Srgb | Bc4Unorm | Bc4Snorm | Bc5Unorm | Bc5Snorm
            | Bc7Unorm | Bc7Srgb | Bc6HSfloat | Bc6HUfloat | Etc2RgbaUnorm | Etc2RgbaSrgb
            | Astc4x4Unorm | Astc5x4Unorm | Astc5x5Unorm | Astc6x5Unorm | Astc6x6Unorm
            | Astc8x5Unorm | Astc8x6Unorm | Astc8x8Unorm | Astc10x5Unorm | Astc10x6Unorm
            | Astc10x8Unorm | Astc10x10Unorm | Astc12x10Unorm | Astc12x12Unorm | Astc4x4Srgb
            | Astc5x4Srgb | Astc5x5Srgb | Astc6x5Srgb | Astc6x6Srgb | Astc8x5Srgb | Astc8x6Srgb
            | Astc8x8Srgb | Astc10x5Srgb | Astc10x6Srgb | Astc10x8Srgb | Astc10x10Srgb
            | Astc12x10Srgb | Astc12x12Srgb => 16,
            A8B8G8R8Uint => 1,
        }
    }

    /// Whether the guest can bind this format as a storage image.
    pub fn is_image(self) -> bool {
        use Format::*;
        matches!(
            self,
            R8Unorm
                | R8Snorm
                | R8Uint
                | R8Sint
                | R16Float
                | R16Unorm
                | R16Snorm
                | R16Uint
                | R16Sint
                | R32Float
                | R32Uint
                | R32Sint
                | R8G8Unorm
                | R8G8Snorm
                | R8G8Uint
                | R8G8Sint
                | R16G16Float
                | R16G16Unorm
                | R16G16Snorm
                | R16G16Uint
                | R16G16Sint
                | R32G32Float
                | R32G32Uint
                | R32G32Sint
                | R8G8B8A8Unorm
                | R8G8B8A8Snorm
                | R8G8B8A8Uint
                | R8G8B8A8Sint
                | R16G16B16A16Float
                | R16G16B16A16Unorm
                | R16G16B16A16Snorm
                | R16G16B16A16Uint
                | R16G16B16A16Sint
                | R32G32B32A32Float
                | R32G32B32A32Uint
                | R32G32B32A32Sint
                | R10G10B10A2Unorm
                | R10G10B10A2Uint
                | R11G11B10Float
                | B8G8R8A8Unorm
        )
    }

    fn is_d24s8(self) -> bool {
        matches!(
            self,
            Self::D24UnormS8Uint | Self::S8UintD24Unorm | Self::X8UintD24Unorm
        )
    }
}

/// Format features the selected device reports for every renderer format.
#[derive(Clone, Debug)]
pub struct FormatSupport {
    properties: Vec<vk::FormatProperties>,
}

impl FormatSupport {
    pub(crate) fn new(mut query: impl FnMut(vk::Format) -> vk::FormatProperties) -> Self {
        Self {
            properties: Format::ALL
                .iter()
                .map(|f| match f.vulkan() {
                    vk::Format::UNDEFINED => vk::FormatProperties::default(),
                    format => query(format),
                })
                .collect(),
        }
    }

    /// Whether optimally tiled images of every format support `features`.
    pub fn optimal(&self, features: vk::FormatFeatureFlags, formats: &[Format]) -> bool {
        formats.iter().all(|f| {
            self.properties[*f as usize]
                .optimal_tiling_features
                .contains(features)
        })
    }

    /// Whether buffers of every format support `features`.
    pub fn buffer(&self, features: vk::FormatFeatureFlags, formats: &[Format]) -> bool {
        formats.iter().all(|f| {
            self.properties[*f as usize]
                .buffer_features
                .contains(features)
        })
    }

    /// Whether scaled vertex formats are usable. A scaled format whose integer
    /// counterpart is unsupported as well is ignored.
    pub fn scaled_vertex_formats(&self) -> bool {
        use Format::*;
        const PAIRS: [(Format, Format); 18] = [
            (R8Uscaled, R8Uint),
            (R8Sscaled, R8Sint),
            (R16Uscaled, R16Uint),
            (R16Sscaled, R16Sint),
            (R8G8Uscaled, R8G8Uint),
            (R8G8Sscaled, R8G8Sint),
            (R16G16Uscaled, R16G16Uint),
            (R16G16Sscaled, R16G16Sint),
            (R8G8B8Uscaled, R8G8B8Uint),
            (R8G8B8Sscaled, R8G8B8Sint),
            (R16G16B16Uscaled, R16G16B16Uint),
            (R16G16B16Sscaled, R16G16B16Sint),
            (R8G8B8A8Uscaled, R8G8B8A8Uint),
            (R8G8B8A8Sscaled, R8G8B8A8Sint),
            (R16G16B16A16Uscaled, R16G16B16A16Uint),
            (R16G16B16A16Sscaled, R16G16B16A16Sint),
            (R10G10B10A2Uscaled, R10G10B10A2Uint),
            (R10G10B10A2Sscaled, R10G10B10A2Sint),
        ];
        let vertex = vk::FormatFeatureFlags::VERTEX_BUFFER;
        PAIRS
            .iter()
            .all(|(scaled, int)| self.buffer(vertex, &[*scaled]) || !self.buffer(vertex, &[*int]))
    }

    /// The Vulkan format for an image of `format`, or `None` when neither it
    /// nor a wider substitute supports sampling, transfers, its attachment use
    /// and, with `storage`, storage access. D24S8 formats fall back to D32S8.
    pub fn texture(&self, format: Format, storage: bool) -> Option<vk::Format> {
        let mut features = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::TRANSFER_SRC
            | vk::FormatFeatureFlags::TRANSFER_DST;
        if format.is_depth_or_stencil() {
            features |= vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
        } else if format.is_color_target() {
            features |= vk::FormatFeatureFlags::COLOR_ATTACHMENT;
        }
        if format.is_image() && storage {
            features |= vk::FormatFeatureFlags::STORAGE_IMAGE;
        }
        if self.optimal(features, &[format]) {
            Some(format.vulkan())
        } else if format.is_d24s8() {
            Some(vk::Format::D32_SFLOAT_S8_UINT)
        } else if format == Format::R4G4B4A4Unorm {
            Some(vk::Format::R4G4B4A4_UNORM_PACK16)
        } else {
            None
        }
    }

    /// The Vulkan format for a vertex attribute of `format`, or `None` when
    /// neither it nor a wider substitute supports vertex buffers.
    pub fn vertex(&self, format: Format) -> Option<vk::Format> {
        if self.buffer(vk::FormatFeatureFlags::VERTEX_BUFFER, &[format]) {
            return Some(format.vulkan());
        }
        match format {
            Format::R16G16B16Float => Some(vk::Format::R16G16B16A16_SFLOAT),
            Format::R16G16B16Sint => Some(vk::Format::R16G16B16A16_SINT),
            Format::R16G16B16Uint => Some(vk::Format::R16G16B16A16_UINT),
            Format::A8B8G8R8Uint => Some(vk::Format::A8B8G8R8_UINT_PACK32),
            _ => None,
        }
    }
}
