//! The CPU path's upload bytes of each level: converted from the guest
//! bytes and written once, straight into the upload bytes the upload plane
//! and the conversion cache share.
use super::{Conversion, TextureUpload};
use crate::TextureCacheError;
use jinnxd_texture::{AstcFormat, BcFormat, PackedConversion, TextureExtent};
use jinnxd_vulkan::gal::UploadBytes;
use std::ops::ControlFlow;

fn allocated(size: usize) -> Result<Vec<u8>, TextureCacheError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size)?;
    bytes.resize(size, 0);
    Ok(bytes)
}

/// `len` zero bytes from a zeroed allocation, which lets the allocator skip
/// clearing memory it knows is zero, such as the freshly mapped pages it
/// uses for large sizes. Whoever fills a large buffer is then the first
/// writer of its pages, and the bytes it leaves alone take no memory.
pub(crate) fn zeroed_bytes(len: usize) -> Result<Box<[u8]>, TextureCacheError> {
    bytemuck::allocation::try_zeroed_slice_box::<u8>(len)
        .map_err(|()| TextureCacheError::HostMemory)
}

/// New upload bytes of `len` bytes, written by `fill` before they are
/// shared. Bytes `fill` leaves alone read as zero.
pub(crate) fn upload_bytes(
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<(), TextureCacheError>,
) -> Result<UploadBytes, TextureCacheError> {
    let mut bytes = zeroed_bytes(len)?;
    fill(&mut bytes)?;
    Ok(bytes.into())
}

/// Bytes per row, stride per row and row count of converted slices of a mip.
#[derive(Clone, Copy)]
pub(super) struct Rows {
    bytes: usize,
    stride: usize,
    count: usize,
}

impl Rows {
    /// The rows of mip `level`, `mip`, of `descriptor` converted with
    /// `conversion`, for `slices` slices of the mip.
    pub(super) fn new(
        conversion: Conversion,
        descriptor: &jinnxd_texture::TextureDescriptor,
        (mip, level): (&jinnxd_texture::MipLayout, u32),
        slices: usize,
    ) -> Result<Self, TextureCacheError> {
        let (bytes, stride, rows) = plane_rows(conversion, descriptor, mip, level);
        let count = rows
            .checked_mul(slices)
            .ok_or(TextureCacheError::HostLimit)?;
        stride
            .checked_mul(count)
            .ok_or(TextureCacheError::HostLimit)?;
        Ok(Self {
            bytes,
            stride,
            count,
        })
    }

    /// Bytes of the rows at the conversion's stride.
    pub(super) fn converted_len(self) -> usize {
        self.stride * self.count
    }
}

/// The bytes of host data every level and layer of `layout` takes once
/// converted with `conversion`.
pub(crate) fn converted_size(
    layout: &jinnxd_texture::TextureLayout,
    conversion: Conversion,
) -> u64 {
    let d = layout.descriptor();
    layout
        .mips()
        .iter()
        .zip(0..)
        .map(|(mip, level)| {
            let (bytes, _, rows) = plane_rows(conversion, d, mip, level);
            (bytes * rows) as u64 * u64::from(mip.depth) * u64::from(d.layers)
        })
        .sum()
}

/// Bytes per row, host stride per row and rows of one depth slice of a
/// converted mip.
fn plane_rows(
    conversion: Conversion,
    descriptor: &jinnxd_texture::TextureDescriptor,
    mip: &jinnxd_texture::MipLayout,
    level: u32,
) -> (usize, usize, usize) {
    let d = descriptor;
    match conversion {
        Conversion::Direct | Conversion::DepthStencil(_) => (
            mip.width_blocks as usize * d.bytes_per_block as usize,
            mip.host_row_stride,
            mip.height_blocks as usize,
        ),
        Conversion::R4G4Word => {
            let bytes = (d.width >> level).max(1) as usize * 2;
            (
                bytes,
                bytes.next_multiple_of(4),
                (d.height >> level).max(1) as usize,
            )
        }
        Conversion::Bc(f) => {
            let width = (d.width >> level).max(1) as usize;
            let bytes = width * f.texel_bytes();
            (
                bytes,
                if matches!(f, BcFormat::Bc4 { .. } | BcFormat::Bc5 { .. }) {
                    bytes.next_multiple_of(4)
                } else {
                    bytes
                },
                (d.height >> level).max(1) as usize,
            )
        }
        Conversion::AstcBc7(_) => {
            let width = (d.width >> level).max(1) as usize;
            let height = (d.height >> level).max(1) as usize;
            let bytes = width.div_ceil(4) * 16;
            (bytes, bytes, height.div_ceil(4))
        }
        Conversion::Packed(_) | Conversion::R4G4 | Conversion::Astc(_) | Conversion::Etc(_) => {
            let bytes = (d.width >> level).max(1) as usize * 4;
            (bytes, bytes, (d.height >> level).max(1) as usize)
        }
    }
}

/// The upload bytes of `rows`: their leading `rows.bytes` bytes, copied out
/// of `data`, which holds them `rows.stride` apart.
fn pack_rows(data: &[u8], rows: Rows) -> Result<UploadBytes, TextureCacheError> {
    let len = rows
        .bytes
        .checked_mul(rows.count)
        .ok_or(TextureCacheError::HostLimit)?;
    let data = data
        .get(..rows.converted_len())
        .ok_or(TextureCacheError::Unsupported("converted mip storage"))?;
    upload_bytes(len, |bytes| {
        for (source, destination) in data
            .chunks_exact(rows.stride)
            .zip(bytes.chunks_exact_mut(rows.bytes))
        {
            destination.copy_from_slice(&source[..rows.bytes]);
        }
        Ok(())
    })
}

/// The upload bytes of `rows`, which `fill` writes at the conversion's
/// stride: written in place when that stride is the row length, otherwise
/// into scratch storage and packed.
fn level_bytes(
    rows: Rows,
    fill: impl FnOnce(&mut [u8]) -> Result<(), TextureCacheError>,
) -> Result<UploadBytes, TextureCacheError> {
    if rows.bytes == rows.stride {
        return upload_bytes(rows.converted_len(), fill);
    }
    let mut converted = allocated(rows.converted_len())?;
    fill(&mut converted)?;
    pack_rows(&converted, rows)
}

/// Where the CPU path takes the converted bytes of each level from.
pub(super) enum LevelSource {
    /// Direct and depth-stencil levels: guest bytes linearized straight into
    /// each level's bytes.
    Guest,
    /// CPU ASTC to RGBA8: the linear blocks of every level, decoded level by
    /// level into each level's bytes.
    Astc(AstcFormat, UploadBytes),
    /// The other conversions: one buffer converted at once by the
    /// whole-texture decoders and converters, with the levels one after
    /// another at the conversion's stride. Packed formats convert every
    /// level at the base width, so their levels cannot convert apart.
    Whole(Vec<u8>),
}

impl LevelSource {
    /// The source of `conversion`'s levels, `e` texels. Direct and
    /// depth-stencil levels read the guest bytes; the other conversions read
    /// the linear blocks `linear` returns, which may instead finish the
    /// upload another way (the GPU conversion), ending it with that upload.
    pub(super) fn new(
        conversion: Conversion,
        e: TextureExtent,
        linear: impl FnOnce() -> Result<ControlFlow<TextureUpload, UploadBytes>, TextureCacheError>,
    ) -> Result<ControlFlow<TextureUpload, Self>, TextureCacheError> {
        macro_rules! linear_blocks {
            () => {
                match linear()? {
                    ControlFlow::Continue(linear) => linear,
                    ControlFlow::Break(upload) => return Ok(ControlFlow::Break(upload)),
                }
            };
        }
        Ok(ControlFlow::Continue(match conversion {
            Conversion::Direct | Conversion::DepthStencil(_) => Self::Guest,
            Conversion::Astc(format) => Self::Astc(format, linear_blocks!()),
            Conversion::AstcBc7(f) => {
                let decoded = f.decode(e, &linear_blocks!())?.0;
                Self::Whole(jinnxd_texture::encode_bc7(e, &decoded)?)
            }
            Conversion::Bc(f) => Self::Whole(f.decode(e, &linear_blocks!())?),
            Conversion::Etc(f) => Self::Whole(f.decode(e, &linear_blocks!())?),
            Conversion::Packed(f) => Self::Whole(f.convert(&linear_blocks!(), e.width)?),
            Conversion::R4G4Word => {
                Self::Whole(PackedConversion::R4G4ToR4G4B4A4.convert(&linear_blocks!(), e.width)?)
            }
            Conversion::R4G4 => Self::Whole(PackedConversion::R4G4B4A4ToRgba8.convert(
                &PackedConversion::R4G4ToR4G4B4A4.convert(&linear_blocks!(), e.width)?,
                e.width,
            )?),
        }))
    }

    /// The upload bytes of one level, `rows` of `extent` texels (a single
    /// level), whose linear blocks start at byte `input` and converted bytes
    /// at byte `output`. `linearize` writes a guest-sourced level.
    pub(super) fn level(
        &self,
        rows: Rows,
        extent: TextureExtent,
        (input, output): (usize, usize),
        linearize: impl FnOnce(&mut [u8]) -> Result<(), jinnxd_texture::LayoutError>,
    ) -> Result<UploadBytes, TextureCacheError> {
        match self {
            Self::Guest => level_bytes(rows, |host| Ok(linearize(host)?)),
            Self::Astc(format, linear) => {
                let blocks = linear
                    .get(input..)
                    .ok_or(TextureCacheError::Unsupported("linear mip storage"))?;
                level_bytes(rows, |texels| {
                    format.decode_into(extent, blocks, texels)?;
                    Ok(())
                })
            }
            Self::Whole(converted) => pack_rows(
                converted
                    .get(output..)
                    .ok_or(TextureCacheError::Unsupported("converted mip storage"))?,
                rows,
            ),
        }
    }
}
