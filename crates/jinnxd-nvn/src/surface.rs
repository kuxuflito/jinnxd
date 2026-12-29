//! `nvnTextureGetNvRmSurfaceNVX`: a texture's storage described to the video engines as an
//! `NvRmSurface`, which a game's movie player hands to the video decoder and compositor. The
//! fields are those the 8.2.0 and 20.5.22 drivers write; the color formats are a build-linked
//! fact (`release::family::BuildFacts`).
use super::{
    entries::{Driver, Entry},
    guest::{self, Result},
    image_table::Storage,
    objects,
    release::{
        console::GENERIC_STORAGE_CLASS,
        surface::{SurfaceSize, SurfaceSizeOverflow},
    },
    texture,
};
use jinnxd_cpu::guest::HostCall;
use jinnxd_texture::MemoryLayout;

const ENTRY: &str = "nvnTextureGetNvRmSurfaceNVX";
pub(crate) const ENTRIES: &[(&str, Entry)] = &[(ENTRY, Entry::Call(surface))];

/// `NvRmSurface`: the bytes the driver clears, and its fields.
const SIZE: usize = 0x58;
const WIDTH: usize = 0x00;
const HEIGHT: usize = 0x04;
const COLOR_FORMAT: usize = 0x08;
const LAYOUT: usize = 0x10;
const PITCH: usize = 0x14;
const MEMORY_HANDLE: usize = 0x18;
const OFFSET: usize = 0x1c;
const KIND: usize = 0x20;
const BLOCK_HEIGHT_LOG2: usize = 0x24;
const STORAGE_SIZE: usize = 0x38;
/// `NvRmSurfaceLayout` pitch and block linear. Block-linear surfaces carry the generic kind.
const PITCH_LAYOUT: u32 = 1;
const BLOCK_LINEAR_LAYOUT: u32 = 3;

use jinnxd_services::display::COLOR_FORMAT_A8B8G8R8 as A8B8G8R8;
/// The `NvColorFormat` of each `NVNformat` a driver maps; a format in no entry has no mapping.
pub(crate) type ColorFormats = &'static [(u32, u64)];
/// The 7.3.2 and 8.2.0 drivers' second lookup table.
pub(crate) const COLORS_53: ColorFormats = &[
    (0x01, 0xe_0920_0408),
    (0x0d, 0xe_0844_0710),
    (0x25, A8B8G8R8),
    (0x38, A8B8G8R8),
    (0x37, 0x1_0a53_2120),
    (0x6d, 0x1_0a53_2120),
    (0x3c, 0x1_0a88_1210),
    (0x9a, A8B8G8R8 + 0x7e_0000),
    (0x9c, A8B8G8R8 + 0x7e_0000),
];
/// The 20.5.22 driver's switch over the format index in `nvnTextureGetNvRmSurfaceNVX`.
pub(crate) const COLORS_20_5_22: ColorFormats = &[
    (0x01, 0xf_1240_0408),
    (0x0d, 0xf_1018_0e10),
    (0x25, 0x2_00a6_2120),
    (0x38, 0x2_00a6_2120),
    (0x37, 0x2_14a6_2120),
    (0x6d, 0x2_14a6_2120),
    (0x3c, 0x2_1510_1210),
    (0x9a, 0x2_01a2_2120),
    (0x9c, 0x2_01a2_2120),
];

/// The nvmap handle of the pool holding `storage`, made on first use, and the storage's offset in
/// the pool.
fn pool_handle(driver: &Driver, storage: Storage) -> Option<(u32, u32)> {
    let mut objects = driver.objects();
    let pool = objects.pools.get_mut(storage.pool)?;
    let offset = u32::try_from(storage.address - pool.storage).ok()?;
    if pool.nvmap.is_none() {
        pool.nvmap = driver.nvmap_handle(pool.storage, u32::try_from(pool.size).ok()?);
    }
    Some((pool.nvmap?, offset))
}

/// `nvnTextureGetNvRmSurfaceNVX(texture, view, surface)`: the first level of the texture.
fn surface(call: &mut HostCall<'_>) -> Result {
    // Read in 3.5.1 and 8.2.0: byte pitch rounded to 64 and masked to 30 bits.
    const BITS_PER_BYTE: u32 = u8::BITS;
    const PITCH_ALIGNMENT: u32 = 0x40;
    const PITCH_MASK: u32 = 0x3fff_ffc0;

    let driver = Driver::enter(call);
    let facts = driver.release().build;
    let unsupported = |call: &mut HostCall<'_>, what: &str| {
        call.fail(crate::unsupported::unsupported(ENTRY, what))
    };
    let [texture, _, out] = guest::arguments(call);
    let name = texture::current_name(call, driver, texture)?;
    let (texture, storage) = {
        let objects = driver.objects();
        let texture = objects::found(driver.recording_objects.texture(name), "texture")?;
        (texture, objects.images.storage(&texture)?)
    };
    let description = &texture.description;
    let no_layout = |call: &mut HostCall<'_>| {
        unsupported(
            call,
            &format!("a texture without a storage layout ({description:?})"),
        )
    };
    let layout = texture::layout(description).ok_or_else(|| no_layout(call))?;
    let mip = layout.mips().first().ok_or_else(|| no_layout(call))?;
    let color_format = facts
        .colors
        .iter()
        .find(|&&(format, _)| format == description.format)
        .map(|&(_, value)| value)
        .ok_or_else(|| unsupported(call, "the texture's NvRmSurface colour format"))?;
    let mut bytes = [0u8; SIZE];
    let mut put = |offset: usize, value: &[u8]| {
        bytes[offset..offset + value.len()].copy_from_slice(value);
    };
    put(WIDTH, &description.width.to_le_bytes());
    put(HEIGHT, &description.height.to_le_bytes());
    put(COLOR_FORMAT, &color_format.to_le_bytes());
    let storage_size = match layout.descriptor().memory_layout {
        MemoryLayout::Pitch { stride } => {
            put(LAYOUT, &PITCH_LAYOUT.to_le_bytes());
            put(PITCH, &stride.to_le_bytes());
            texture::storage_size(description).ok_or_else(|| no_layout(call))?
        }
        MemoryLayout::BlockLinear { .. } => {
            let row_bytes = description
                .width
                .wrapping_mul(u32::from(color_format as u8))
                .wrapping_add(BITS_PER_BYTE - 1)
                / BITS_PER_BYTE;
            let pitch = row_bytes.wrapping_add(PITCH_ALIGNMENT - 1) & PITCH_MASK;
            let block_height = mip.gob_blocks_y.trailing_zeros();
            put(LAYOUT, &BLOCK_LINEAR_LAYOUT.to_le_bytes());
            put(PITCH, &pitch.to_le_bytes());
            put(KIND, &u32::from(GENERIC_STORAGE_CLASS).to_le_bytes());
            put(BLOCK_HEIGHT_LOG2, &block_height.to_le_bytes());
            block_linear_size(
                &facts.surface_size,
                description,
                color_format,
                pitch,
                block_height,
            )
            .ok_or_else(|| unsupported(call, &format!("the NvRmSurface size of {description:?}")))?
        }
    };
    let (handle, offset) = pool_handle(driver, storage)
        .ok_or_else(|| unsupported(call, "an NvMap handle for the texture's pool"))?;
    put(MEMORY_HANDLE, &handle.to_le_bytes());
    put(OFFSET, &offset.to_le_bytes());
    put(STORAGE_SIZE, &storage_size.to_le_bytes());
    guest::write(call, out, &bytes)
}

/// The surface size uses the block height of the host's texture layout.
fn block_linear_size(
    rules: &SurfaceSize,
    description: &texture::Description,
    color_format: u64,
    pitch: u32,
    block_height: u32,
) -> Option<u64> {
    const GOB_ROWS: u32 = 8;
    const COLOR_CLASS_SHIFT: u32 = u32::BITS;
    const COLOR_CLASS_MASK: u64 = 0x3f;
    match rules {
        SurfaceSize::TextureStorage => texture::storage_size(description),
        SurfaceSize::PitchTimesHeight {
            color_alignment,
            overflow,
        } => {
            let mut height = description.height;
            let color_class = ((color_format >> COLOR_CLASS_SHIFT) & COLOR_CLASS_MASK) as u8;
            if let Some(alignment) = color_alignment
                && alignment.classes.contains(&color_class)
            {
                height = height.wrapping_add(alignment.height - 1) & !(alignment.height - 1);
            }
            let alignment = GOB_ROWS << block_height;
            height = height.wrapping_add(alignment - 1) & !(alignment - 1);
            let size = match overflow {
                SurfaceSizeOverflow::Wrap => pitch.wrapping_mul(height),
                SurfaceSizeOverflow::Zero => pitch.checked_mul(height).unwrap_or(0),
            };
            Some(u64::from(size))
        }
    }
}
