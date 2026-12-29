use crate::gob::{GOB_BYTES, GOB_ROWS, GuestRow, SEGMENT_BYTES};
use crate::{GobArrangement, LayoutError};

/// Positive texel dimensions and format block geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDescriptor {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub levels: u32,
    pub layers: u32,
    pub block_width: u32,
    pub block_height: u32,
    pub bytes_per_block: u32,
    pub memory_layout: MemoryLayout,
}

/// GOB dimensions are counts, not logarithms. A GOB contains 64 by 8 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryLayout {
    Pitch {
        stride: u32,
    },
    BlockLinear {
        gob_blocks_y: u32,
        gob_blocks_z: u32,
        gob_blocks_x: u32,
        /// Zero selects computed alignment. Larger values separate array layers.
        layer_stride: u64,
        gob: GobArrangement,
    },
}

/// Byte offsets are relative to texture storage; guest_offset is within a layer.
#[derive(Debug, Clone)]
pub struct MipLayout {
    pub width_blocks: u32,
    pub height_blocks: u32,
    pub depth: u32,
    pub guest_offset: usize,
    /// Trimmed after a partial final depth block of the last mip.
    pub guest_size: usize,
    /// Extent of one block of GOBs in Z, clamped to the trimmed guest_size.
    pub slice_size: usize,
    /// First byte of the mip in the whole-texture host layout.
    pub host_offset: usize,
    pub host_row_stride: usize,
    pub host_slice_stride: usize,
    pub gob_blocks_y: u32,
    pub gob_blocks_z: u32,
    /// The bytes of one row of GOB blocks and of one slice of GOB blocks; zero for pitch.
    pub row_of_gobs: usize,
    pub slice_of_gobs: usize,
}

/// Immutable validated geometry. Construction allocates at most 32 mip records.
#[derive(Debug)]
pub struct TextureLayout {
    pub(crate) desc: TextureDescriptor,
    pub(crate) mips: Vec<MipLayout>,
    guest_size: usize,
    host_size: usize,
    layer_stride: usize,
    is_3d: bool,
}

fn add(a: usize, b: usize) -> Result<usize, LayoutError> {
    a.checked_add(b)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(LayoutError::SizeOverflow)
}
fn mul(a: usize, b: usize) -> Result<usize, LayoutError> {
    a.checked_mul(b)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(LayoutError::SizeOverflow)
}
fn align(n: usize, alignment: usize) -> Result<usize, LayoutError> {
    Ok(add(n, alignment - 1)? & !(alignment - 1))
}
fn shrink_y(height: usize, mut y: usize) -> usize {
    while y > 1 && height <= (y / 2) * 8 {
        y /= 2;
    }
    y
}

/// GOB block counts and the requested layer stride of validated storage.
struct Storage {
    gob_blocks_y: usize,
    gob_blocks_z: usize,
    gob_blocks_x: usize,
    layer_stride: usize,
}

/// Rejects zero dimensions and unsupported storage, and reduces a pitch
/// descriptor to one 2D image.
fn validate_and_normalize_storage(desc: &mut TextureDescriptor) -> Result<Storage, LayoutError> {
    if [
        desc.width,
        desc.height,
        desc.depth,
        desc.levels,
        desc.layers,
        desc.block_width,
        desc.block_height,
        desc.bytes_per_block,
    ]
    .contains(&0)
        || desc.levels > 32
    {
        return Err(LayoutError::InvalidGeometry);
    }
    let bpp = desc.bytes_per_block as usize;
    match desc.memory_layout {
        MemoryLayout::Pitch { stride } => {
            if ![1, 2, 4, 8, 12, 16].contains(&bpp) {
                return Err(LayoutError::UnsupportedGeometry);
            }
            desc.levels = 1;
            desc.layers = 1;
            desc.depth = 1;
            let width_blocks = desc.width.div_ceil(desc.block_width) as usize;
            if (stride as usize) < mul(width_blocks, bpp)? {
                return Err(LayoutError::InvalidGeometry);
            }
            Ok(Storage {
                gob_blocks_y: 1,
                gob_blocks_z: 1,
                gob_blocks_x: 1,
                layer_stride: 0,
            })
        }
        MemoryLayout::BlockLinear {
            gob_blocks_y,
            gob_blocks_z,
            gob_blocks_x,
            layer_stride,
            ..
        } => {
            if ![gob_blocks_y, gob_blocks_z, gob_blocks_x]
                .iter()
                .all(|&n| n.is_power_of_two() && n <= 32)
            {
                return Err(LayoutError::InvalidGeometry);
            }
            if ![1, 2, 4, 8, 12, 16].contains(&bpp)
                || (bpp == 12
                    && (desc.depth != 1
                        || desc.levels != 1
                        || desc.layers != 1
                        || desc.block_width != 1
                        || desc.block_height != 1
                        || gob_blocks_x != 1
                        || gob_blocks_y != 1
                        || gob_blocks_z != 1))
            {
                return Err(LayoutError::UnsupportedGeometry);
            }
            Ok(Storage {
                gob_blocks_y: gob_blocks_y as usize,
                gob_blocks_z: gob_blocks_z as usize,
                gob_blocks_x: gob_blocks_x as usize,
                layer_stride: usize::try_from(layer_stride)
                    .map_err(|_| LayoutError::SizeOverflow)?,
            })
        }
    }
}

/// One layer's size rounded up to its block of GOBs, or to the sparse tile.
fn align_layer_size(
    size: usize,
    desc: &TextureDescriptor,
    storage: &Storage,
) -> Result<usize, LayoutError> {
    let alignment = if storage.gob_blocks_x < 2 {
        let y = shrink_y(
            desc.height.div_ceil(desc.block_height) as usize,
            storage.gob_blocks_y,
        );
        let mut z = storage.gob_blocks_z;
        while z > 1 && desc.depth as usize <= z / 2 {
            z /= 2;
        }
        512 * y * z
    } else {
        storage.gob_blocks_x * 512 * storage.gob_blocks_y * storage.gob_blocks_z
    };
    align(size, alignment)
}

impl TextureLayout {
    /// Rejects zero dimensions and overflowing extents. GOB counts above 32
    /// return InvalidGeometry; descriptors can encode them, so the texture cache
    /// treats this as an unusable texture rather than a fault.
    ///
    /// Pitch textures are sized as one 2D image: mip, layer and depth counts
    /// are ignored and the stored descriptor has one of each. This is kept so
    /// sizes match the recorded layouts; how the console lays out pitch
    /// textures with mips, layers or depth is open.
    ///
    /// Twelve-byte block-linear storage supports one uncompressed 2D mip/layer
    /// with one GOB in X/Y/Z; other RGB geometry returns UnsupportedGeometry.
    pub fn new(mut desc: TextureDescriptor) -> Result<Self, LayoutError> {
        let storage = validate_and_normalize_storage(&mut desc)?;
        let bpp = desc.bytes_per_block as usize;
        let (base_y, base_z, tile_x) = (
            storage.gob_blocks_y,
            storage.gob_blocks_z,
            storage.gob_blocks_x,
        );
        let mut mips = Vec::new();
        mips.try_reserve_exact(desc.levels as usize)
            .map_err(|_| LayoutError::AllocationFailed)?;
        let mut guest_offset = 0;
        let mut aligned_layer_size = 0;
        let mut host_offset = 0;
        let mut gy = base_y;
        let mut gz = base_z;
        for level in 0..desc.levels {
            let w = (desc.width >> level).max(1).div_ceil(desc.block_width);
            let h = (desc.height >> level).max(1).div_ceil(desc.block_height);
            let d = (desc.depth >> level).max(1);
            let row_bytes = mul(w as usize, bpp)?;
            let host_row_stride = align(row_bytes, 4)?;
            let host_slice_stride = mul(host_row_stride, h as usize)?;
            let (guest_size, row_of_gobs, slice_of_gobs, untrimmed) = match desc.memory_layout {
                MemoryLayout::Pitch { stride } => {
                    let size = mul(stride as usize, h as usize)?;
                    (size, 0, 0, size)
                }
                MemoryLayout::BlockLinear { .. } => {
                    gy = shrink_y(h as usize, gy);
                    // The Z GOB count halves at most once per mip after level
                    // zero.
                    if level > 0 && gz > 1 && d as usize <= gz / 2 {
                        gz /= 2;
                    }
                    let x_alignment = if (d as usize) < base_z
                        || row_bytes <= 64 * tile_x
                        || h as usize <= base_y * 8
                    {
                        1
                    } else {
                        tile_x
                    };
                    let width_gobs = align(row_bytes.div_ceil(64), x_alignment)?;
                    let rob = mul(mul(mul(width_gobs, gy)?, gz)?, 512)?;
                    let slice = mul((h as usize).div_ceil(8 * gy), rob)?;
                    let untrimmed = mul((d as usize).div_ceil(gz), slice)?;
                    let remainder = d as usize % gz;
                    let size = if remainder != 0 && level + 1 == desc.levels {
                        untrimmed - (512 * gy * (gz - remainder))
                    } else {
                        untrimmed
                    };
                    (size, rob, slice, untrimmed)
                }
            };
            let slice_size = match slice_of_gobs {
                0 => guest_size,
                slice => slice.min(guest_size),
            };
            mips.push(MipLayout {
                width_blocks: w,
                height_blocks: h,
                depth: d,
                guest_offset,
                guest_size,
                slice_size,
                host_offset,
                host_row_stride,
                host_slice_stride,
                gob_blocks_y: gy as u32,
                gob_blocks_z: gz as u32,
                row_of_gobs,
                slice_of_gobs,
            });
            guest_offset = add(guest_offset, guest_size)?;
            aligned_layer_size = add(aligned_layer_size, untrimmed)?;
            host_offset = add(
                host_offset,
                mul(mul(host_slice_stride, d as usize)?, desc.layers as usize)?,
            )?;
        }
        let guest_size;
        let layer_stride;
        if desc.layers > 1 {
            aligned_layer_size = align_layer_size(aligned_layer_size, &desc, &storage)?;
            layer_stride = aligned_layer_size.max(storage.layer_stride);
            guest_size = add(
                mul(layer_stride, desc.layers as usize - 1)?,
                aligned_layer_size,
            )?;
        } else {
            layer_stride = aligned_layer_size;
            guest_size = guest_offset;
        }
        let result = Self {
            desc,
            mips,
            guest_size,
            host_size: host_offset,
            layer_stride,
            is_3d: matches!(desc.memory_layout, MemoryLayout::BlockLinear { gob_blocks_z, .. }
                if desc.depth > 1 || gob_blocks_z > 1),
        };
        result.check_extent()?;
        Ok(result)
    }

    /// Rejects storage whose last byte lies past the guest size. The last byte
    /// is the greatest address of an active mip: a twelve-byte block can cross
    /// a segment, so start + bytes per block is insufficient.
    fn check_extent(&self) -> Result<(), LayoutError> {
        let bpp = self.desc.bytes_per_block as usize;
        for mip in &self.mips {
            let end = add(
                self.byte_offset_unchecked(
                    mip,
                    self.desc.layers - 1,
                    mul(mip.width_blocks as usize, bpp)? - 1,
                    mip.height_blocks - 1,
                    mip.depth - 1,
                ),
                1,
            )?;
            if end > self.guest_size {
                return Err(LayoutError::InvalidGeometry);
            }
        }
        Ok(())
    }

    pub fn descriptor(&self) -> &TextureDescriptor {
        &self.desc
    }
    pub fn mips(&self) -> &[MipLayout] {
        &self.mips
    }
    pub fn guest_size(&self) -> usize {
        self.guest_size
    }
    pub fn host_size(&self) -> usize {
        self.host_size
    }
    pub fn layer_stride(&self) -> usize {
        self.layer_stride
    }
    /// True for block-linear storage with depth or GOB blocks in Z above one,
    /// including layered textures; this selects the 3D subresource order.
    pub fn is_3d(&self) -> bool {
        self.is_3d
    }

    pub(crate) fn select(&self, level: u32, layer: u32, z: u32) -> Result<&MipLayout, LayoutError> {
        let mip = self
            .mips
            .get(level as usize)
            .ok_or(LayoutError::CoordinateOutOfRange)?;
        if layer >= self.desc.layers || z >= mip.depth {
            return Err(LayoutError::CoordinateOutOfRange);
        }
        Ok(mip)
    }

    /// Visits the contiguous guest spans that cover `bytes` of one row of format blocks,
    /// in row order. Each span gives its offset in the texture, offset in `bytes`, and length.
    ///
    /// # Errors
    /// Returns a coordinate error if the row or byte range falls outside this subresource.
    pub fn row_spans(
        &self,
        level: u32,
        (layer, y, z): (u32, u32, u32),
        bytes: std::ops::Range<usize>,
        mut visit: impl FnMut(usize, usize, usize),
    ) -> Result<(), LayoutError> {
        let mip = self.select(level, layer, z)?;
        if y >= mip.height_blocks
            || bytes.end > mip.width_blocks as usize * self.desc.bytes_per_block as usize
            || bytes.start > bytes.end
        {
            return Err(LayoutError::CoordinateOutOfRange);
        }
        let length = bytes.end - bytes.start;
        match self.desc.memory_layout {
            MemoryLayout::Pitch { .. } => visit(
                self.byte_offset_unchecked(mip, layer, bytes.start, y, z),
                0,
                length,
            ),
            MemoryLayout::BlockLinear { gob, .. } => self
                .guest_row(mip, gob, (layer, z, y))
                .for_each_span(bytes.start, length, visit),
        }
        Ok(())
    }

    /// Where row `y` of the slice at `layer` and `z` of `mip` lies in
    /// block-linear guest memory of GOB arrangement `gob`.
    pub(crate) fn guest_row(
        &self,
        mip: &MipLayout,
        gob: GobArrangement,
        (layer, z, y): (u32, u32, u32),
    ) -> GuestRow {
        let (y, z) = (y as usize, z as usize);
        let (gy, gz) = (mip.gob_blocks_y as usize, mip.gob_blocks_z as usize);
        GuestRow {
            base: layer as usize * self.layer_stride
                + mip.guest_offset
                + (z / gz) * mip.slice_of_gobs
                + (y / (GOB_ROWS * gy)) * mip.row_of_gobs
                + ((y / GOB_ROWS) % gy) * GOB_BYTES
                + (z % gz) * (GOB_BYTES * gy)
                + gob.row(y as u64) as usize,
            column_stride: GOB_BYTES * gy * gz,
            segments: std::array::from_fn(|segment| {
                gob.column((segment * SEGMENT_BYTES) as u64) as usize
            }),
        }
    }

    pub(crate) fn byte_offset_unchecked(
        &self,
        mip: &MipLayout,
        layer: u32,
        x: usize,
        y: u32,
        z: u32,
    ) -> usize {
        match self.desc.memory_layout {
            MemoryLayout::Pitch { stride } => {
                layer as usize * self.layer_stride
                    + mip.guest_offset
                    + y as usize * stride as usize
                    + x
            }
            MemoryLayout::BlockLinear { gob, .. } => {
                self.guest_row(mip, gob, (layer, z, y)).offset(x)
            }
        }
    }
}
