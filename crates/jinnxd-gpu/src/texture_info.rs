use crate::{TextureDescriptorError, TextureFormatInfo};
use jinnxd_texture::{
    GobArrangement, LayoutError, MemoryLayout, TextureDescriptor as StorageDescriptor,
};

/// Cache and native resource targets, with 1D textures represented as 2D.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureTarget {
    Texture2D,
    Texture3D,
    Texture2DArray,
    Texture2DMultisample,
    Texture2DMultisampleArray,
    Cubemap,
    CubemapArray,
    TextureBuffer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwizzleComponent {
    Zero,
    Red,
    Green,
    Blue,
    Alpha,
    One,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthStencilMode {
    Depth,
    Stencil,
}

/// Guest storage and sampling metadata consumed by the texture cache.
/// Width and height include the sample grid. Signed fields retain descriptor
/// buffer-width wrapping and inverted mip spans; storage admission checks them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureInfo {
    pub gpu_address: u64,
    pub width: i32,
    pub height: i32,
    pub depth_or_layers: i32,
    pub levels: i32,
    pub samples_in_x: u32,
    pub samples_in_y: u32,
    pub stride: u32,
    pub is_linear: bool,
    pub gob_blocks_y: u32,
    pub gob_blocks_z: u32,
    pub gob_blocks_tile_x: u32,
    /// The segment order inside a block-linear GOB.
    pub gob: GobArrangement,
    pub target: TextureTarget,
    pub format: TextureFormatInfo,
    pub depth_stencil_mode: DepthStencilMode,
    pub swizzle: [SwizzleComponent; 4],
    /// Full-storage layer stride when a restricted mip range was selected.
    /// Zero leaves layer alignment to the storage layout.
    pub layer_stride: u64,
    /// Invalid nonzero format at a nonzero address, retained for the caller
    /// to log while the texture uses RGBA8.
    pub invalid_format: Option<(u32, bool)>,
}

impl TextureInfo {
    pub fn depth(&self) -> i32 {
        if self.target == TextureTarget::Texture3D {
            self.depth_or_layers
        } else {
            1
        }
    }

    pub fn layers(&self) -> i32 {
        match self.target {
            TextureTarget::Texture2DArray | TextureTarget::Texture2DMultisampleArray => {
                self.depth_or_layers
            }
            TextureTarget::Cubemap => 6,
            TextureTarget::CubemapArray => self.depth_or_layers * 6,
            _ => 1,
        }
    }

    pub fn slices(&self) -> i32 {
        if self.target == TextureTarget::Texture3D {
            self.depth_or_layers
        } else {
            self.layers()
        }
    }

    /// Limits the mip range to the levels representable by its texel extent.
    pub fn limit_mip_levels(&mut self) {
        let mut max_size = self.width.max(self.height);
        if self.target == TextureTarget::Texture3D {
            max_size = max_size.max(self.depth_or_layers);
        }
        self.levels = self
            .levels
            .min((u32::BITS - (max_size as u32).leading_zeros()) as i32);
    }

    /// Storage geometry for checked texture transfers. Invalid signed
    /// metadata is retained by decoding but cannot become a storage extent.
    pub fn layout_descriptor(&self) -> Result<StorageDescriptor, TextureDescriptorError> {
        let positive = |value: i32| {
            u32::try_from(value)
                .ok()
                .filter(|&value| value != 0)
                .ok_or(TextureDescriptorError::Layout(LayoutError::InvalidGeometry))
        };
        if self.target == TextureTarget::TextureBuffer {
            // A buffer texture is one row of width * bytes-per-block bytes.
            let width = positive(self.width)?;
            let bytes = u32::from(self.format.bytes_per_block);
            return Ok(StorageDescriptor {
                width,
                height: 1,
                depth: 1,
                levels: 1,
                layers: 1,
                block_width: 1,
                block_height: 1,
                bytes_per_block: bytes,
                memory_layout: MemoryLayout::Pitch {
                    stride: width
                        .checked_mul(bytes)
                        .ok_or(TextureDescriptorError::Layout(LayoutError::SizeOverflow))?,
                },
            });
        }
        Ok(StorageDescriptor {
            width: positive(self.width)?,
            height: positive(self.height)?,
            depth: positive(self.depth())?,
            levels: positive(self.levels)?,
            layers: positive(self.layers())?,
            block_width: u32::from(self.format.block_width),
            block_height: u32::from(self.format.block_height),
            bytes_per_block: u32::from(self.format.bytes_per_block),
            memory_layout: if self.is_linear {
                MemoryLayout::Pitch {
                    stride: self.stride,
                }
            } else {
                MemoryLayout::BlockLinear {
                    gob_blocks_y: self.gob_blocks_y,
                    gob_blocks_z: self.gob_blocks_z,
                    gob_blocks_x: self.gob_blocks_tile_x,
                    layer_stride: self.layer_stride,
                    gob: self.gob,
                }
            },
        })
    }
}
