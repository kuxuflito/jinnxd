//! Decoder image pools: runs of consecutive native images in one native
//! memory that video decoder sessions write their output pictures to.
//!
//! An image stays writable until its pool is finalized. A decoder writes an
//! image only while holding its write lock and seeing it live, and
//! finalizing takes every lock of the pool, so no write reaches the
//! application's memory after `FinalizeDecoderImagePool` replies.
use super::{GsvError, protocol::Fields};
use jinnxd_gpu::GobArrangement;
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_texture::{GOB_ROW_BYTES, GOB_ROWS, MemoryLayout, TextureDescriptor, TextureLayout};
use std::sync::{Arc, Mutex, MutexGuard};

/// The preference kinds laid out as pitch-linear NV12: 0xa is
/// `MakeDecodeImagePreference`'s output format 4 in codec mode 1, and 1 and 4
/// are output format 3 in modes 1 and 2. The server picks the layout and
/// reports it through command 961, and `ReadDecoderOutputImageNv12`, which
/// Mario Kart World's movie player reads format 3 images with, accepts
/// descriptor kind 0xa.
const NV12_PITCH_KINDS: [u32; 3] = [1, 4, 0xa];
/// The preference kind laid out as CPU pitch-linear RGBA8888: output format 2
/// in codec mode 1 (`kind = 2`), read via command 961 descriptor kind 8.
const RGBA_PITCH_KIND: u32 = 2;
/// The preference kind laid out as GPU block-linear RGBA8888: output format 2
/// in codec mode 2 (`kind = 5`), imported into NVN via `nvnNativeImageInitialize`
/// (command 428 `QueryNativeImage`, `GpuOunceUserImageDescriptor` kind 1).
const RGBA_BLOCK_KIND: u32 = 5;
/// The CPU descriptor kind `ReadUserImageNv12` reads as pitch-linear NV12.
const NV12_PITCH_DESCRIPTOR: u8 = 0xa;
/// The CPU descriptor kind `ReadUserImageRgba` reads as pitch-linear RGBA8888.
const RGBA_PITCH_DESCRIPTOR: u8 = 8;
/// Bytes per pixel of an RGBA8888 decoder pool image.
const RGBA_BYTES_PER_PIXEL: u32 = 4;
/// Rows of every plane start on this boundary.
const PITCH_ALIGNMENT: u32 = 0x100;
/// Images start on whole pages of the pool memory, the alignment command 991
/// reports.
pub(super) const IMAGE_ALIGNMENT: u64 = 0x1000;
/// Bytes of a user image descriptor.
pub(super) const DESCRIPTOR_SIZE: usize = 0x80;

/// The pixel layout of a decoder image pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PixelFormat {
    /// Pitch-linear 4:2:0 NV12 (luma plane followed by interleaved UV plane).
    Nv12,
    /// Pitch-linear 8-bit-per-channel RGBA for CPU reads (`kind = 2`).
    Rgba8,
    /// Turing block-linear 8-bit-per-channel RGBA for NVN native-image import
    /// (`kind = 5`).
    Rgba8Block,
}

/// A decoder image preference: `{u32 0, u32 kind, u32 (width - 1) |
/// (height - 1) << 16, ...}` with zeros after it. The width and height bound
/// the pictures an image holds.
pub(super) struct DecodePreference {
    format: PixelFormat,
    width: u32,
    height: u32,
}

impl DecodePreference {
    /// Bytes of a preference.
    pub(super) const SIZE: usize = 0x40;

    /// The preference at the start of `fields`; only the kinds laid out as
    /// pitch-linear NV12, pitch-linear RGBA8888, or block-linear RGBA8888 are
    /// accepted.
    pub(super) fn decode(fields: Fields<'_>) -> Result<Self, GsvError> {
        let kind = fields.u32(4);
        let format = if NV12_PITCH_KINDS.contains(&kind) {
            PixelFormat::Nv12
        } else if kind == RGBA_PITCH_KIND {
            PixelFormat::Rgba8
        } else if kind == RGBA_BLOCK_KIND {
            PixelFormat::Rgba8Block
        } else {
            return Err(GsvError::UnsupportedDecodePreference(kind));
        };
        let size = fields.u32(8);
        Ok(Self {
            format,
            width: (size & 0xffff) + 1,
            height: (size >> 16) + 1,
        })
    }

    /// The layout of every image of the preference.
    pub(super) fn layout(&self) -> Result<ImageLayout, GsvError> {
        match self.format {
            PixelFormat::Nv12 => {
                let pitch = self.width.next_multiple_of(PITCH_ALIGNMENT);
                let luma_size = u64::from(pitch) * u64::from(self.height);
                let chroma_size = u64::from(pitch) * u64::from(self.height.div_ceil(2));
                Ok(ImageLayout {
                    format: PixelFormat::Nv12,
                    width: self.width,
                    height: self.height,
                    pitch,
                    luma_size,
                    gob_blocks_y: 0,
                    guest_size: 0,
                    image_size: (luma_size + chroma_size).next_multiple_of(IMAGE_ALIGNMENT),
                })
            }
            PixelFormat::Rgba8 => {
                let pitch = (self.width * RGBA_BYTES_PER_PIXEL).next_multiple_of(PITCH_ALIGNMENT);
                let plane_size = u64::from(pitch) * u64::from(self.height);
                Ok(ImageLayout {
                    format: PixelFormat::Rgba8,
                    width: self.width,
                    height: self.height,
                    pitch,
                    luma_size: 0,
                    gob_blocks_y: 0,
                    guest_size: 0,
                    image_size: plane_size.next_multiple_of(IMAGE_ALIGNMENT),
                })
            }
            PixelFormat::Rgba8Block => {
                // The guest imports the image as an NVN 2D texture, which
                // takes the driver's block height for its height.
                let gob_blocks_y = 1u32 << jinnxd_texture::block_height_log2(self.height);
                let layout = rgba_block_layout(self.width, self.height, gob_blocks_y)?;
                let guest_size = layout.guest_size() as u64;
                Ok(ImageLayout {
                    format: PixelFormat::Rgba8Block,
                    width: self.width,
                    height: self.height,
                    pitch: self.width * RGBA_BYTES_PER_PIXEL,
                    luma_size: 0,
                    gob_blocks_y: layout.mips()[0].gob_blocks_y,
                    guest_size,
                    image_size: guest_size.next_multiple_of(IMAGE_ALIGNMENT),
                })
            }
        }
    }
}

/// Builds the Turing block-linear [`TextureLayout`] for an RGBA8888 GPU
/// decoder pool image.
fn rgba_block_layout(
    width: u32,
    height: u32,
    gob_blocks_y: u32,
) -> Result<TextureLayout, GsvError> {
    TextureLayout::new(TextureDescriptor {
        width,
        height,
        depth: 1,
        levels: 1,
        layers: 1,
        block_width: 1,
        block_height: 1,
        bytes_per_block: RGBA_BYTES_PER_PIXEL,
        memory_layout: MemoryLayout::BlockLinear {
            gob_blocks_y,
            gob_blocks_z: 1,
            gob_blocks_x: 1,
            layer_stride: 0,
            gob: GobArrangement::Turing,
        },
    })
    .map_err(GsvError::ImageLayout)
}

/// A decoder pool image layout: pitch-linear NV12, pitch-linear RGBA8888, or
/// Turing block-linear RGBA8888.
#[derive(Clone, Copy)]
pub(super) struct ImageLayout {
    pub(super) format: PixelFormat,
    /// The largest picture the image holds.
    pub(super) width: u32,
    pub(super) height: u32,
    /// Bytes between rows of a plane (tight row bytes for `Rgba8Block`).
    pub(super) pitch: u32,
    /// Bytes of the luma plane for NV12 (the chroma plane follows it); 0 for
    /// single-plane RGBA8888.
    pub(super) luma_size: u64,
    /// GOB blocks in Y for `Rgba8Block`; 0 for pitch-linear formats.
    pub(super) gob_blocks_y: u32,
    /// Unaligned block-linear byte size for `Rgba8Block`; 0 for pitch-linear.
    pub(super) guest_size: u64,
    /// Bytes from one image of a pool to the next (4 KiB aligned).
    pub(super) image_size: u64,
}

impl ImageLayout {
    /// Bytes of `count` images, or `None` past 64 bits.
    pub(super) fn pool_size(&self, count: u32) -> Option<u64> {
        self.image_size.checked_mul(u64::from(count))
    }

    /// The block-linear texture layout for `PixelFormat::Rgba8Block`.
    pub(super) fn block_layout(&self) -> Result<TextureLayout, GsvError> {
        rgba_block_layout(self.width, self.height, self.gob_blocks_y)
    }

    /// The 128-byte `GpuOunceUserImageDescriptor` returned by `QueryNativeImage`
    /// (command 428) for a block-linear RGBA8888 decoder pool image, laid out
    /// from byte 0 of the image's own slice.
    pub(super) fn gpu_descriptor(&self, image: u32) -> Result<[u8; DESCRIPTOR_SIZE], GsvError> {
        if self.format != PixelFormat::Rgba8Block {
            return Err(GsvError::PitchLinearPoolImage(image));
        }
        let size = u32::try_from(self.guest_size)
            .map_err(|_| GsvError::DescriptorImageTooLarge(self.guest_size))?;
        let block_rows_log2 = GOB_ROWS.trailing_zeros() + self.gob_blocks_y.trailing_zeros();
        let pitch_gobs = (self.width * RGBA_BYTES_PER_PIXEL).div_ceil(GOB_ROW_BYTES as u32);
        let mut descriptor = [0; DESCRIPTOR_SIZE];
        for (offset, value) in [
            (0, 1),
            (4, 1),
            (8, (self.width - 1) | ((self.height - 1) << 16)),
            (0x10, block_rows_log2),
            (0x14, pitch_gobs),
            (0x20, 1),
            (0x24, 1),
            (0x2c, size),
        ] {
            descriptor[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        Ok(descriptor)
    }
}

/// One image of a pool, shared by the pool and the decoders it is bound to.
pub(super) struct PoolImage {
    pub(super) handle: u32,
    /// The application address of the image's first plane.
    pub(super) address: u64,
    /// The image's offset in the pool memory.
    offset: u64,
    pub(super) layout: ImageLayout,
    pub(super) memory: RetainedProcessMemory,
    /// Whether the image may be written; false once its pool is finalized.
    /// Held for the whole of a write.
    live: Mutex<bool>,
}

impl PoolImage {
    /// The image's write lock, `None` once its pool is finalized.
    pub(super) fn lock_live(&self) -> Option<MutexGuard<'_, bool>> {
        let live = self.live.lock().unwrap();
        live.then_some(live)
    }

    /// The CPU user image descriptor command 961 returns:
    /// - NV12: kind 0xa, `{u8 kind, ..., u32 luma offset at 8, u64 luma pitch
    ///   at 0x10, u32 chroma offset at 0x18, u64 chroma pitch at 0x20}`
    /// - RGBA8888: kind 8, `{u8 kind, ..., u32 offset at 8, u64 pitch at 0x10}`
    pub(super) fn descriptor(&self) -> Result<[u8; DESCRIPTOR_SIZE], GsvError> {
        let offset = |bytes: u64| u32::try_from(bytes).map_err(|_| GsvError::ImageTooLarge);
        let pitch = u64::from(self.layout.pitch);
        let mut descriptor = [0; DESCRIPTOR_SIZE];
        descriptor[8..0xc].copy_from_slice(&offset(self.offset)?.to_le_bytes());
        descriptor[0x10..0x18].copy_from_slice(&pitch.to_le_bytes());
        match self.layout.format {
            PixelFormat::Nv12 => {
                descriptor[0] = NV12_PITCH_DESCRIPTOR;
                let chroma = offset(self.offset + self.layout.luma_size)?;
                descriptor[0x18..0x1c].copy_from_slice(&chroma.to_le_bytes());
                descriptor[0x20..0x28].copy_from_slice(&pitch.to_le_bytes());
            }
            PixelFormat::Rgba8 => {
                descriptor[0] = RGBA_PITCH_DESCRIPTOR;
            }
            PixelFormat::Rgba8Block => return Err(GsvError::BlockLinearPoolImage(self.handle)),
        }
        Ok(descriptor)
    }
}

/// A pool: the images whose handles run from `base`, in native memory
/// `memory`.
pub(super) struct Pool {
    pub(super) base: u32,
    pub(super) memory: u32,
    pub(super) images: Vec<Arc<PoolImage>>,
}

impl Pool {
    /// Lays out `count` images of `layout` from `address`, the first byte of
    /// native memory `memory`, with handles from `base`.
    pub(super) fn new(
        base: u32,
        memory: u32,
        address: u64,
        layout: ImageLayout,
        count: u32,
        process: &RetainedProcessMemory,
    ) -> Self {
        let images = (0..count)
            .map(|index| {
                let offset = layout.image_size * u64::from(index);
                Arc::new(PoolImage {
                    handle: base + index,
                    address: address + offset,
                    offset,
                    layout,
                    memory: process.clone(),
                    live: Mutex::new(true),
                })
            })
            .collect();
        Self {
            base,
            memory,
            images,
        }
    }

    /// Stops every write to the pool, waiting for writes in progress.
    pub(super) fn retire(&self) {
        for image in &self.images {
            *image.live.lock().unwrap() = false;
        }
    }

    /// The image with `handle`, if the pool holds it.
    pub(super) fn image(&self, handle: u32) -> Option<&Arc<PoolImage>> {
        self.images
            .get(usize::try_from(handle.checked_sub(self.base)?).ok()?)
    }
}
