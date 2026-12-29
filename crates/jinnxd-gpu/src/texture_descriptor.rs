//! Texture header (TIC) decoding into texture storage metadata. Maxwell and
//! Ampere headers share their format, swizzle, mip and sampling fields; the
//! address, extent and storage fields differ (see the `ampere` module).
mod ampere;
pub(crate) use ampere::sample_grid as ampere_sample_grid;

use crate::{
    DepthStencilMode, GpuArchitecture, SwizzleComponent, TextureFormatInfo, TextureInfo,
    TextureTarget, lookup_texture_format,
};
use jinnxd_texture::{LayoutError, TextureLayout, mip_gob_blocks};
use jinnxd_vulkan::Format;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureDescriptorError {
    DescriptorSize {
        actual: usize,
    },
    Layout(LayoutError),
    /// An Ampere header field holds a value jinnxd does not implement.
    Unsupported {
        field: &'static str,
        value: u32,
    },
    /// An Ampere header names a format jinnxd does not know.
    UnknownFormat {
        encoding: u32,
        srgb: bool,
    },
}

impl From<LayoutError> for TextureDescriptorError {
    fn from(error: LayoutError) -> Self {
        Self::Layout(error)
    }
}

impl fmt::Display for TextureDescriptorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DescriptorSize { actual } => {
                write!(f, "texture descriptor needs 32 bytes, has {actual}")
            }
            Self::Layout(error) => write!(f, "{error}"),
            Self::Unsupported { field, value } => {
                write!(f, "texture header {field} {value:#x} is not supported")
            }
            Self::UnknownFormat { encoding, srgb } => {
                write!(
                    f,
                    "texture format {encoding:#x} (sRGB: {srgb}) is not known"
                )
            }
        }
    }
}

impl std::error::Error for TextureDescriptorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::DescriptorSize { .. } | Self::Unsupported { .. } | Self::UnknownFormat { .. } => {
                None
            }
            Self::Layout(error) => Some(error),
        }
    }
}

/// The eight guest words retain all bits for descriptor identity comparisons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureDescriptor {
    words: [u32; 8],
}

impl TextureDescriptor {
    pub fn from_words(words: [u32; 8]) -> Self {
        Self { words }
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TextureDescriptorError> {
        if bytes.len() != 32 {
            return Err(TextureDescriptorError::DescriptorSize {
                actual: bytes.len(),
            });
        }
        Ok(Self::from_words(std::array::from_fn(|index| {
            u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
        })))
    }

    /// The texture's first byte. Ampere headers carry 17 high address bits and
    /// keep other fields below the alignment of their storage.
    pub fn gpu_address(&self, architecture: GpuArchitecture) -> u64 {
        match architecture {
            GpuArchitecture::Maxwell => {
                u64::from(self.words[1]) | (u64::from(self.words[2] & 0xffff) << 32)
            }
            GpuArchitecture::Ampere => ampere::gpu_address(&self.words),
        }
    }

    pub fn format_encoding(&self) -> u32 {
        self.words[0] & 0x8007_ffff
    }

    pub fn target_encoding(&self) -> u8 {
        ((self.words[4] >> 23) & 15) as u8
    }

    pub fn is_srgb(&self) -> bool {
        self.words[4] & (1 << 22) != 0
    }

    pub fn coordinates_normalized(&self) -> bool {
        self.words[5] & (1 << 31) != 0
    }

    /// The storage fields of a Maxwell header. Unknown targets and sample
    /// modes decode to the nearest supported ones.
    fn maxwell_storage(&self) -> Storage {
        let w = self.words;
        let (samples_in_x, samples_in_y) = samples((w[7] >> 8) & 15);
        let multisample = (samples_in_x | samples_in_y) != 1;
        let (target, one_dimensional) = target(self.target_encoding(), multisample);
        let width = if target == TextureTarget::TextureBuffer {
            // Buffer width uses wrapping signed arithmetic.
            (((w[4] & 0xffff) | (w[3] << 16)) as i32).wrapping_add(1)
        } else {
            (w[4] & 0xffff) as i32 + 1
        };
        Storage {
            gpu_address: self.gpu_address(GpuArchitecture::Maxwell),
            width,
            height: if one_dimensional {
                1
            } else {
                (w[5] & 0xffff) as i32 + 1
            },
            depth_or_layers: ((w[5] >> 16) & 0x3fff) as i32 + 1,
            stride: (w[3] & 0xffff) << 5,
            is_linear: ((w[2] >> 21) & 7) == 2,
            samples: (samples_in_x, samples_in_y),
            target,
        }
    }

    /// Interpret descriptor storage, then select the requested mip range.
    /// Mip-range selection validates the layout; decoding otherwise retains
    /// raw GOB counts and signed metadata. A Maxwell header with an unknown
    /// format decodes as RGBA8 and reports the format in `invalid_format`;
    /// an Ampere header fails with a typed error for an unknown format,
    /// storage or sample mode.
    pub fn info(
        &self,
        architecture: GpuArchitecture,
    ) -> Result<TextureInfo, TextureDescriptorError> {
        let w = self.words;
        let storage = match architecture {
            GpuArchitecture::Maxwell => self.maxwell_storage(),
            GpuArchitecture::Ampere => ampere::storage(&w)?,
        };
        let format_encoding = self.format_encoding();
        let srgb = self.is_srgb();
        let found_format = lookup_texture_format(format_encoding, srgb);
        if architecture == GpuArchitecture::Ampere && found_format.is_none() {
            return Err(TextureDescriptorError::UnknownFormat {
                encoding: format_encoding,
                srgb,
            });
        }
        let format = found_format.unwrap_or(TextureFormatInfo::DEFAULT);
        let swizzle = std::array::from_fn(|index| swizzle((w[0] >> (19 + index * 3)) & 7));
        let depth_stencil_mode = depth_stencil_mode(format.format, &swizzle);
        let (samples_in_x, samples_in_y) = storage.samples;
        let target = storage.target;
        let mut info = TextureInfo {
            gpu_address: storage.gpu_address,
            width: storage.width,
            height: storage.height,
            depth_or_layers: storage.depth_or_layers,
            levels: (w[3] >> 28) as i32 + 1,
            samples_in_x,
            samples_in_y,
            stride: storage.stride,
            is_linear: storage.is_linear,
            gob_blocks_y: 1 << ((w[3] >> 3) & 7),
            gob_blocks_z: 1 << ((w[3] >> 6) & 7),
            gob_blocks_tile_x: 1 << ((w[3] >> 10) & 7),
            gob: architecture.gob_arrangement(),
            target,
            format,
            depth_stencil_mode,
            swizzle,
            layer_stride: 0,
            invalid_format: (found_format.is_none()
                && storage.gpu_address != 0
                && format_encoding != 0)
                .then_some((format_encoding, srgb)),
        };
        if matches!(
            target,
            TextureTarget::Texture2DMultisample | TextureTarget::Texture2DMultisampleArray
        ) {
            info.width *= samples_in_x as i32;
            info.height *= samples_in_y as i32;
        }

        let min_lod = (w[7] & 15) as i32;
        let max_lod = ((w[7] >> 4) & 15) as i32;
        if (min_lod != 0 || max_lod + 1 != info.levels)
            && target != TextureTarget::TextureBuffer
            && !info.is_linear
        {
            let original_depth = info.depth();
            let layout = TextureLayout::new(info.layout_descriptor()?)?;
            info.layer_stride = layout.layer_stride() as u64;
            if min_lod != 0 && min_lod < info.levels {
                info.gpu_address = info
                    .gpu_address
                    .checked_add(layout.mips()[min_lod as usize].guest_offset as u64)
                    .ok_or(LayoutError::SizeOverflow)?;
                info.width = (info.width >> min_lod).max(1);
                info.height = (info.height >> min_lod).max(1);
                if target == TextureTarget::Texture3D {
                    info.depth_or_layers = (info.depth_or_layers >> min_lod).max(1);
                }
                // GOB block sizes use the full texture's depth and the selected
                // mip's height.
                (info.gob_blocks_y, info.gob_blocks_z) = mip_gob_blocks(
                    info.height as u32,
                    original_depth as u32,
                    u32::from(format.block_height),
                    info.gob_blocks_y,
                    info.gob_blocks_z,
                    min_lod as u32,
                );
            }
            info.levels = max_lod - min_lod + 1;
        }
        info.limit_mip_levels();

        if format.format.is_depth_or_stencil() {
            info.swizzle = [
                SwizzleComponent::Red,
                SwizzleComponent::Red,
                SwizzleComponent::Red,
                if depth_stencil_mode == DepthStencilMode::Depth {
                    SwizzleComponent::One
                } else {
                    SwizzleComponent::Red
                },
            ];
        }
        Ok(info)
    }
}

/// The fields whose encoding differs between architectures.
struct Storage {
    gpu_address: u64,
    width: i32,
    height: i32,
    depth_or_layers: i32,
    stride: u32,
    is_linear: bool,
    samples: (u32, u32),
    target: TextureTarget,
}

fn samples(mode: u32) -> (u32, u32) {
    match mode {
        2 => (2, 2),
        4 => (4, 2),
        5 => (2, 1),
        6 => (4, 4),
        _ => (1, 1),
    }
}

/// Unsupported multisample targets become 2D textures with height one.
fn target(encoded: u8, multisample: bool) -> (TextureTarget, bool) {
    use TextureTarget::*;
    if multisample {
        return match encoded {
            1 => (Texture2DMultisample, false),
            5 => (Texture2DMultisampleArray, false),
            _ => (Texture2D, true),
        };
    }
    match encoded {
        1 | 7 => (Texture2D, false),
        2 => (Texture3D, false),
        3 => (Cubemap, false),
        4 => (Texture2DArray, true),
        5 => (Texture2DArray, false),
        6 => (TextureBuffer, false),
        8 => (CubemapArray, false),
        _ => (Texture2D, true),
    }
}

fn swizzle(encoded: u32) -> SwizzleComponent {
    match encoded {
        2 => SwizzleComponent::Red,
        3 => SwizzleComponent::Green,
        4 => SwizzleComponent::Blue,
        5 => SwizzleComponent::Alpha,
        6 | 7 => SwizzleComponent::One,
        _ => SwizzleComponent::Zero,
    }
}

fn depth_stencil_mode(format: Format, components: &[SwizzleComponent; 4]) -> DepthStencilMode {
    let selected = components
        .iter()
        .find(|&&component| matches!(component, SwizzleComponent::Red | SwizzleComponent::Green));
    let Some(&selected) = selected else {
        return DepthStencilMode::Depth;
    };
    if (selected == SwizzleComponent::Red) == (format == Format::D24UnormS8Uint) {
        DepthStencilMode::Stencil
    } else {
        DepthStencilMode::Depth
    }
}
