//! Textures, texture views and texture pools. The builder, view, object and pool layouts are the
//! host's (`fields`); a texture's host object holds the builder's description and its storage's
//! GPU address. The enum and flag values, defaults and storage alignments here are API facts of
//! 53.311 and 53.312 (`release::family`).
pub(crate) mod ids;
mod sparse;
pub(crate) use sparse::has_sparse_tiles;
pub(crate) mod storage;

use super::{
    descriptor_tables::DescriptorChange,
    entries::{Driver, Entry},
    executor::{Work, WorkClaim},
    fields::{u8_at, u32_at, u64_at},
    formats,
    guest::{self, Result},
    memory, objects,
    sampler::{self, PoolField, PoolKind},
    virtual_pools,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};
use jinnxd_texture::{
    GobArrangement, MAX_BLOCK_HEIGHT_LOG2, MemoryLayout, TextureDescriptor, TextureLayout,
};

const DEVICE: u32 = 0x00;
const POOL: u32 = 0x08;
const OFFSET: u32 = 0x10;
const FLAGS: u32 = 0x18;
const TARGET: u32 = 0x1c;
const WIDTH: u32 = 0x20;
const HEIGHT: u32 = 0x24;
const DEPTH: u32 = 0x28;
const LEVELS: u32 = 0x2c;
const FORMAT: u32 = 0x30;
const SAMPLES: u32 = 0x34;
/// One byte per component, which holds every `NVNtextureSwizzle`.
const SWIZZLE: [u32; 4] = [0x38, 0x39, 0x3a, 0x3b];
const DEPTH_STENCIL_MODE: u32 = 0x3c;
const PACKAGED_DATA: u32 = 0x40;
/// The packaged texture layout as the driver packs it: bit 0 set, then the block height and
/// depth logarithms and the next nibble of the layout.
const PACKAGED_LAYOUT: u32 = 0x48;
const STRIDE: u32 = 0x4c;
const GL_NAME: u32 = 0x50;
pub(crate) const BUILDER_END: u32 = 0x54;

/// `NVN_TEXTURE_TARGET_*`.
pub(crate) const TARGET_1D: u32 = 0;
pub(crate) const TARGET_2D: u32 = 1;
pub(crate) const TARGET_3D: u32 = 2;
pub(crate) const TARGET_1D_ARRAY: u32 = 3;
pub(crate) const TARGET_2D_ARRAY: u32 = 4;
pub(crate) const TARGET_2D_MULTISAMPLE: u32 = 5;
pub(crate) const TARGET_2D_MULTISAMPLE_ARRAY: u32 = 6;
pub(crate) const TARGET_CUBEMAP: u32 = 8;
pub(crate) const TARGET_CUBEMAP_ARRAY: u32 = 9;
pub(crate) const TARGET_BUFFER: u32 = 10;
/// `NVN_TEXTURE_FLAGS_IMAGE`: the texture is used for image load and store.
pub(crate) const IMAGE: u32 = 0x4;
/// `NVN_TEXTURE_FLAGS_LINEAR`.
pub(crate) const LINEAR: u32 = 0x10;
/// `NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET`: pitch storage for a render target, as the CPU
/// fills or reads it row by row.
pub(crate) const LINEAR_RENDER_TARGET: u32 = 0x40;
/// The flags that select pitch storage over block-linear, either one alone.
pub(crate) const PITCH_FLAGS: u32 = LINEAR | LINEAR_RENDER_TARGET;
/// `NVN_TEXTURE_SWIZZLE_R` .. `_A`, the default swizzle.
const SWIZZLE_IDENTITY: [u32; 4] = [2, 3, 4, 5];
/// Storage alignments, as the driver answers for ordinary textures.
pub(crate) const LINEAR_ALIGNMENT: u64 = 32;
pub(crate) const LINEAR_RENDER_TARGET_ALIGNMENT: u64 = 128;
const BLOCK_LINEAR_ALIGNMENT: u64 = 512;
/// The most GOBs a block holds in depth (32), as a logarithm; the height's is
/// `jinnxd_texture::MAX_BLOCK_HEIGHT_LOG2`.
const MAX_BLOCK_DEPTH_LOG2: u32 = 5;

/// What the host keeps for a texture: the builder's description, the storage's GPU address and
/// its host image (`image_table`), zero for a texture whose storage the host cannot lay out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Texture {
    pub(crate) description: Description,
    pub(crate) address: u64,
    pub(crate) image: u32,
}

/// A texture's state under its id, with the number of the initialization that gave the id
/// (`ids::TextureName`).
pub(crate) struct NumberedTexture {
    pub(crate) number: u32,
    pub(crate) texture: Texture,
}

/// Canonical compared contents occupy +0x08..+0x60. The last four bytes are zero padding.
const CONTENTS_OFFSET: u64 = 8;
const CONTENTS_SIZE: usize = 0x58;
const CONTENTS_POOL: usize = 8;
const CONTENTS_STORAGE_OFFSET: usize = CONTENTS_POOL + 8;
const CONTENTS_DESCRIPTION: usize = CONTENTS_STORAGE_OFFSET + 8;
pub(crate) const CONTENTS_END: u64 = CONTENTS_OFFSET + CONTENTS_SIZE as u64;

/// What `nvnTextureCompare` compares of a texture's object: the storage's GPU address, the pool
/// object it lies in, its offset there and the description.
struct Contents {
    address: u64,
    pool: u64,
    offset: u64,
    description: Description,
}
impl Contents {
    fn write(&self, call: &HostCall<'_>, object: u64) -> Result {
        let mut bytes = [0; CONTENTS_SIZE];
        bytes[0..8].copy_from_slice(&self.address.to_le_bytes());
        bytes[CONTENTS_POOL..CONTENTS_STORAGE_OFFSET].copy_from_slice(&self.pool.to_le_bytes());
        bytes[CONTENTS_STORAGE_OFFSET..CONTENTS_DESCRIPTION]
            .copy_from_slice(&self.offset.to_le_bytes());
        for (word, destination) in self
            .description
            .words()
            .into_iter()
            .zip(bytes[CONTENTS_DESCRIPTION..].chunks_exact_mut(4))
        {
            destination.copy_from_slice(&word.to_le_bytes());
        }
        guest::write(call, object + CONTENTS_OFFSET, &bytes)
    }
    fn read(call: &HostCall<'_>, driver: &Driver, object: u64) -> Result<Self> {
        let bytes = guest::read_array::<CONTENTS_SIZE>(call, object + CONTENTS_OFFSET)?;
        let quad = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let words = std::array::from_fn(|index| {
            let at = CONTENTS_DESCRIPTION + index * 4;
            u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
        });
        Ok(Self {
            address: quad(0),
            pool: quad(CONTENTS_POOL),
            offset: quad(CONTENTS_STORAGE_OFFSET),
            description: Description::from_words(words, driver.release().family.gob),
        })
    }
}

/// A texture as its builder describes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Description {
    pub(crate) gob: GobArrangement,
    pub(crate) flags: u32,
    pub(crate) target: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) levels: u32,
    pub(crate) format: u32,
    pub(crate) samples: u32,
    pub(crate) swizzle: [u32; 4],
    pub(crate) depth_stencil_mode: u32,
    pub(crate) stride: u32,
    pub(crate) packaged_layout: u16,
}

/// A texture pool slot: the texture and the view it was registered with, as they were then. On
/// the console registering writes a descriptor that stays in the pool whatever happens to the
/// texture object later, including its finalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Registration {
    pub(crate) texture: Texture,
    pub(crate) view: View,
}

/// An `NVNtextureView` in the layout the host keeps in the game's storage: which fields are set,
/// then the fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct View {
    pub(crate) set: u32,
    pub(crate) base_level: u16,
    pub(crate) level_count: u16,
    pub(crate) first_layer: u16,
    pub(crate) layer_count: u16,
    pub(crate) format: u32,
    pub(crate) swizzle: [u8; 4],
    pub(crate) depth_stencil_mode: u32,
    pub(crate) target: u32,
}
/// The bytes of a view: which fields are set, the base level, level count and format, a byte
/// each, the first layer and layer count, two bytes each, then a word of the four swizzle
/// components in three bits each, the target in four bits from bit 12 and the depth-stencil
/// mode in bit 16, and four bytes no field uses.
pub(crate) const VIEW_SIZE: usize = 0x10;
const VIEW_SWIZZLE_BITS: u32 = 3;
const VIEW_TARGET_SHIFT: u32 = 12;
const VIEW_TARGET_BITS: u32 = 4;
const VIEW_DEPTH_STENCIL_SHIFT: u32 = 16;
/// The bits of `View::set`.
pub(crate) const VIEW_LEVELS: u32 = 1;
pub(crate) const VIEW_LAYERS: u32 = 2;
pub(crate) const VIEW_FORMAT: u32 = 4;
pub(crate) const VIEW_SWIZZLE: u32 = 8;
pub(crate) const VIEW_DEPTH_STENCIL: u32 = 16;
pub(crate) const VIEW_TARGET: u32 = 32;
/// Host attachment views use identity components and one mip level.
pub(crate) const VIEW_ATTACHMENT: u32 = 1 << 31;

/// The bytes of a texture's record in command data: whether there is a texture, its address,
/// its description, then its image.
pub(crate) const RECORD_SIZE: usize = 0x50;
const RECORD_IMAGE: usize = 0x4c;
impl Description {
    fn words(&self) -> [u32; 15] {
        [
            self.flags,
            self.target,
            self.width,
            self.height,
            self.depth,
            self.levels,
            self.format,
            self.samples,
            self.swizzle[0],
            self.swizzle[1],
            self.swizzle[2],
            self.swizzle[3],
            self.depth_stencil_mode,
            self.stride,
            self.packaged_layout.into(),
        ]
    }
    fn from_words(words: [u32; 15], gob: GobArrangement) -> Self {
        Self {
            gob,
            flags: words[0],
            target: words[1],
            width: words[2],
            height: words[3],
            depth: words[4],
            levels: words[5],
            format: words[6],
            samples: words[7],
            swizzle: [words[8], words[9], words[10], words[11]],
            depth_stencil_mode: words[12],
            stride: words[13],
            packaged_layout: words[14] as u16,
        }
    }
}
/// Appends the record of `texture`, or of none.
pub(crate) fn write_record(texture: Option<&Texture>, data: &mut Vec<u8>) {
    let start = data.len();
    data.resize(start + RECORD_SIZE, 0);
    let Some(texture) = texture else {
        return;
    };
    let record = &mut data[start..];
    record[0] = 1;
    record[1] = u8::from(texture.description.gob == GobArrangement::Turing);
    record[8..16].copy_from_slice(&texture.address.to_le_bytes());
    for (index, word) in texture.description.words().into_iter().enumerate() {
        record[16 + index * 4..20 + index * 4].copy_from_slice(&word.to_le_bytes());
    }
    record[RECORD_IMAGE..RECORD_SIZE].copy_from_slice(&texture.image.to_le_bytes());
}
/// The texture of a record; none for the record of none.
pub(crate) fn read_record(record: &[u8; RECORD_SIZE]) -> Option<Texture> {
    if record[0] == 0 {
        return None;
    }
    let word = |index: usize| {
        u32::from_le_bytes(record[16 + index * 4..20 + index * 4].try_into().unwrap())
    };
    Some(Texture {
        address: u64::from_le_bytes(record[8..16].try_into().unwrap()),
        description: Description::from_words(
            std::array::from_fn(word),
            if record[1] == 0 {
                GobArrangement::Tegra
            } else {
                GobArrangement::Turing
            },
        ),
        image: u32::from_le_bytes(record[RECORD_IMAGE..RECORD_SIZE].try_into().unwrap()),
    })
}

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    (
        "nvnTextureBuilderSetDefaults",
        Entry::Call(builder_defaults),
    ),
    ("nvnTextureBuilderSetDevice", Entry::set(&[u64_at(DEVICE)])),
    ("nvnTextureBuilderGetDevice", Entry::get(u64_at(DEVICE))),
    ("nvnTextureBuilderSetFlags", Entry::set(&[u32_at(FLAGS)])),
    ("nvnTextureBuilderGetFlags", Entry::get(u32_at(FLAGS))),
    ("nvnTextureBuilderSetTarget", Entry::set(&[u32_at(TARGET)])),
    ("nvnTextureBuilderGetTarget", Entry::get(u32_at(TARGET))),
    ("nvnTextureBuilderSetWidth", Entry::set(&[u32_at(WIDTH)])),
    ("nvnTextureBuilderGetWidth", Entry::get(u32_at(WIDTH))),
    ("nvnTextureBuilderSetHeight", Entry::set(&[u32_at(HEIGHT)])),
    ("nvnTextureBuilderGetHeight", Entry::get(u32_at(HEIGHT))),
    ("nvnTextureBuilderSetDepth", Entry::set(&[u32_at(DEPTH)])),
    ("nvnTextureBuilderGetDepth", Entry::get(u32_at(DEPTH))),
    ("nvnTextureBuilderSetSize1D", Entry::Call(set_size_1d)),
    ("nvnTextureBuilderSetSize2D", Entry::Call(set_size_2d)),
    (
        "nvnTextureBuilderSetSize3D",
        Entry::set(&[u32_at(WIDTH), u32_at(HEIGHT), u32_at(DEPTH)]),
    ),
    ("nvnTextureBuilderSetLevels", Entry::set(&[u32_at(LEVELS)])),
    ("nvnTextureBuilderGetLevels", Entry::get(u32_at(LEVELS))),
    ("nvnTextureBuilderSetFormat", Entry::set(&[u32_at(FORMAT)])),
    ("nvnTextureBuilderGetFormat", Entry::get(u32_at(FORMAT))),
    (
        "nvnTextureBuilderSetSamples",
        Entry::set(&[u32_at(SAMPLES)]),
    ),
    ("nvnTextureBuilderGetSamples", Entry::get(u32_at(SAMPLES))),
    (
        "nvnTextureBuilderSetSwizzle",
        Entry::set(&[
            u8_at(SWIZZLE[0]),
            u8_at(SWIZZLE[1]),
            u8_at(SWIZZLE[2]),
            u8_at(SWIZZLE[3]),
        ]),
    ),
    (
        "nvnTextureBuilderGetSwizzle",
        Entry::get_through(&[
            u8_at(SWIZZLE[0]),
            u8_at(SWIZZLE[1]),
            u8_at(SWIZZLE[2]),
            u8_at(SWIZZLE[3]),
        ]),
    ),
    (
        "nvnTextureBuilderSetDepthStencilMode",
        Entry::set(&[u32_at(DEPTH_STENCIL_MODE)]),
    ),
    (
        "nvnTextureBuilderGetDepthStencilMode",
        Entry::get(u32_at(DEPTH_STENCIL_MODE)),
    ),
    ("nvnTextureBuilderSetStride", Entry::set(&[u32_at(STRIDE)])),
    ("nvnTextureBuilderGetStride", Entry::get(u32_at(STRIDE))),
    (
        "nvnTextureBuilderSetStorage",
        Entry::set(&[u64_at(POOL), u64_at(OFFSET)]),
    ),
    ("nvnTextureBuilderGetMemoryPool", Entry::get(u64_at(POOL))),
    (
        "nvnTextureBuilderGetMemoryOffset",
        Entry::get(u64_at(OFFSET)),
    ),
    (
        "nvnTextureBuilderSetPackagedTextureData",
        Entry::set(&[u64_at(PACKAGED_DATA)]),
    ),
    (
        "nvnTextureBuilderGetPackagedTextureData",
        Entry::get(u64_at(PACKAGED_DATA)),
    ),
    (
        "nvnTextureBuilderSetPackagedTextureLayout",
        Entry::Call(set_packaged_layout),
    ),
    (
        "nvnTextureBuilderGetPackagedTextureLayout",
        Entry::Call(packaged_layout),
    ),
    (
        "nvnTextureBuilderSetGLTextureName",
        Entry::set(&[u32_at(GL_NAME)]),
    ),
    (
        "nvnTextureBuilderGetGLTextureName",
        Entry::get(u32_at(GL_NAME)),
    ),
    (
        "nvnTextureBuilderGetStorageSize",
        Entry::Call(builder_storage_size),
    ),
    (
        "nvnTextureBuilderGetStorageAlignment",
        Entry::Call(builder_storage_alignment),
    ),
    (
        "nvnTextureBuilderGetStorageClass",
        Entry::Call(storage::builder_class),
    ),
    (
        "nvnTextureBuilderGetRawStorageClass",
        Entry::Call(builder_raw_storage_class),
    ),
    (
        "nvnTextureBuilderGetViewOffset",
        Entry::Call(builder_view_offset),
    ),
    ("nvnTextureInitialize", Entry::Call(initialize)),
    ("nvnTextureFinalize", Entry::Call(finalize)),
    ("nvnTextureSetDebugLabel", Entry::NOTHING),
    (
        "nvnTextureGetFlags",
        Entry::Call(|call| get(call, |t| t.description.flags.into())),
    ),
    (
        "nvnTextureGetTarget",
        Entry::Call(|call| get(call, |t| t.description.target.into())),
    ),
    (
        "nvnTextureGetWidth",
        Entry::Call(|call| get(call, |t| t.description.width.into())),
    ),
    (
        "nvnTextureGetHeight",
        Entry::Call(|call| get(call, |t| t.description.height.into())),
    ),
    (
        "nvnTextureGetDepth",
        Entry::Call(|call| get(call, |t| t.description.depth.into())),
    ),
    (
        "nvnTextureGetLevels",
        Entry::Call(|call| get(call, |t| t.description.levels.into())),
    ),
    (
        "nvnTextureGetFormat",
        Entry::Call(|call| get(call, |t| t.description.format.into())),
    ),
    (
        "nvnTextureGetRawStorageClass",
        Entry::Call(raw_storage_class_of),
    ),
    (
        "nvnTextureGetSamples",
        Entry::Call(|call| get(call, |t| t.description.samples.into())),
    ),
    (
        "nvnTextureGetDepthStencilMode",
        Entry::Call(|call| get(call, |t| t.description.depth_stencil_mode.into())),
    ),
    (
        "nvnTextureGetStride",
        Entry::Call(|call| get(call, |t| t.description.stride.into())),
    ),
    ("nvnTextureGetTextureAddress", Entry::Call(texture_address)),
    (
        "nvnTextureGetMemoryPool",
        Entry::get(u64_at(CONTENTS_OFFSET as u32 + CONTENTS_POOL as u32)),
    ),
    (
        "nvnTextureGetMemoryOffset",
        Entry::get(u64_at(
            CONTENTS_OFFSET as u32 + CONTENTS_STORAGE_OFFSET as u32,
        )),
    ),
    (
        "nvnTextureGetSparseTileLayout",
        Entry::Call(sparse::texture_layout),
    ),
    (
        "nvnTextureBuilderGetSparseTileLayout",
        Entry::Call(sparse::builder_layout),
    ),
    ("nvnTextureGetStorageSize", Entry::Call(storage_size_of)),
    (
        "nvnTextureGetStorageClass",
        Entry::Call(storage::texture_class),
    ),
    ("nvnTextureCompare", Entry::Call(compare)),
    (
        "nvnTextureBuilderGetZCullStorageSize",
        Entry::Call(builder_zcull_storage_size),
    ),
    (
        "nvnTextureGetZCullStorageSize",
        Entry::Call(zcull_storage_size_of),
    ),
    ("nvnTextureGetSwizzle", Entry::Call(texture_swizzle)),
    ("nvnTextureGetViewOffset", Entry::Call(view_offset)),
    ("nvnTextureGetDebugID", Entry::constant(0)),
    // A CPU read waits for a fence first, and every fence copies the linear images the GPU
    // wrote into their storage; other layouts keep their texels in the driver's images.
    ("nvnTextureInvalidateTexels", Entry::NOTHING),
    (
        "nvnTextureViewSetDefaults",
        Entry::defaults(0..VIEW_SIZE as u32, &[]),
    ),
    ("nvnTextureViewSetLevels", Entry::Call(view_set_levels)),
    ("nvnTextureViewSetLayers", Entry::Call(view_set_layers)),
    ("nvnTextureViewSetFormat", Entry::Call(view_set_format)),
    ("nvnTextureViewSetSwizzle", Entry::Call(view_set_swizzle)),
    (
        "nvnTextureViewSetDepthStencilMode",
        Entry::Call(view_set_depth_stencil_mode),
    ),
    ("nvnTextureViewSetTarget", Entry::Call(view_set_target)),
    ("nvnTextureViewCompare", Entry::Call(view_compare)),
    (
        "nvnTextureViewGetLevels",
        Entry::Call(|call| {
            view_get(call, VIEW_LEVELS, |view| {
                vec![view.base_level.into(), view.level_count.into()]
            })
        }),
    ),
    (
        "nvnTextureViewGetLayers",
        Entry::Call(|call| {
            view_get(call, VIEW_LAYERS, |view| {
                vec![view.first_layer.into(), view.layer_count.into()]
            })
        }),
    ),
    (
        "nvnTextureViewGetFormat",
        Entry::Call(|call| view_get(call, VIEW_FORMAT, |view| vec![view.format])),
    ),
    (
        "nvnTextureViewGetSwizzle",
        Entry::Call(|call| {
            view_get(call, VIEW_SWIZZLE, |view| {
                view.swizzle.map(u32::from).to_vec()
            })
        }),
    ),
    (
        "nvnTextureViewGetDepthStencilMode",
        Entry::Call(|call| {
            view_get(call, VIEW_DEPTH_STENCIL, |view| {
                vec![view.depth_stencil_mode]
            })
        }),
    ),
    (
        "nvnTextureViewGetTarget",
        Entry::Call(|call| view_get(call, VIEW_TARGET, |view| vec![view.target])),
    ),
    ("nvnTexturePoolInitialize", Entry::Call(pool_initialize)),
    ("nvnTexturePoolFinalize", Entry::Call(pool_finalize)),
    ("nvnTexturePoolSetDebugLabel", Entry::NOTHING),
    (
        "nvnTexturePoolGetMemoryPool",
        Entry::Call(|call| sampler::pool_get(call, PoolKind::Texture, PoolField::MemoryPool)),
    ),
    (
        "nvnTexturePoolGetMemoryOffset",
        Entry::Call(|call| sampler::pool_get(call, PoolKind::Texture, PoolField::MemoryOffset)),
    ),
    (
        "nvnTexturePoolGetSize",
        Entry::Call(|call| sampler::pool_get(call, PoolKind::Texture, PoolField::Size)),
    ),
    ("nvnTexturePoolRegisterTexture", Entry::Call(register)),
    ("nvnTexturePoolRegisterImage", Entry::Call(register)),
];

/// The raw storage class the 20.5.22 driver's `nvnTextureGetRawStorageClass` answers: 1 for
/// pitch storage, otherwise by format: 3 for `S8` and `D16`, 4 for the 24-bit depth formats, 5
/// for `D32F_S8` and 2 for every other format, `D32F` included.
fn raw_storage_class(description: &Description) -> u64 {
    if description.flags & PITCH_FLAGS != 0 {
        return 1;
    }
    match description.format {
        0x31 | 0x32 => 3,
        0x33 | 0x35 => 4,
        0x34 => 2,
        0x36 => 5,
        _ => 2,
    }
}
/// `nvnTextureBuilderGetRawStorageClass(builder)`. The Switch 2 family classes storage by another
/// model, and its rule is not established.
fn builder_raw_storage_class(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    if driver.release().family.switch2 {
        return Err(storage::missing(call, "the Switch 2 raw storage class"));
    }
    let builder = guest::argument(call, 0);
    let description = read_description(call, builder, driver.release().family.gob)?;
    guest::set_result(call, raw_storage_class(&description));
    Ok(())
}
/// `NVN_TEXTURE_FLAGS_ZCULL_SUPPORT_STENCIL`.
const ZCULL_SUPPORT_STENCIL: u32 = 1 << 10;

/// The non-adaptive GM20B depth-cull storage size in bytes for `description`, or zero when the
/// format uses no depth or enabled stencil storage.
fn zcull_storage_size(description: &Description) -> u64 {
    const WIDTH_ALIGN: u64 = 0x20;
    const HEIGHT_ALIGN: u64 = 0x20;
    const PIXEL_SQUARES_PER_ALIQUOT: u64 = 0x400;
    const REGION_BYTE_MULTIPLIER: u64 = 0x20;
    const REGION_HEADER_SIZE: u64 = 0x20;
    const SUBREGION_HEADER_SIZE: u64 = 0xc0;

    let has_depth = matches!(description.format, 0x32..=0x36);
    let has_stencil = matches!(description.format, 0x31 | 0x35 | 0x36);
    let supported = has_depth || (has_stencil && description.flags & ZCULL_SUPPORT_STENCIL != 0);
    if !supported {
        return 0;
    }
    let width = u64::from(description.width).div_ceil(WIDTH_ALIGN) * WIDTH_ALIGN;
    let height = u64::from(description.height).div_ceil(HEIGHT_ALIGN) * HEIGHT_ALIGN;
    let aliquots = (width * height).div_ceil(PIXEL_SQUARES_PER_ALIQUOT);
    let layers = u64::from(description.depth).max(1);
    aliquots * layers * REGION_BYTE_MULTIPLIER + REGION_HEADER_SIZE + SUBREGION_HEADER_SIZE
}
fn builder_zcull_storage_size(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let builder = guest::argument(call, 0);
    let description = read_description(call, builder, driver.release().family.gob)?;
    guest::set_result(call, zcull_storage_size(&description));
    Ok(())
}
fn zcull_storage_size_of(call: &mut HostCall<'_>) -> Result {
    get(call, |texture| zcull_storage_size(&texture.description))
}

/// `nvnTextureGetRawStorageClass(texture)`. The Switch 2 family classes storage by another
/// model, and its rule is not established.
fn raw_storage_class_of(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    if driver.release().family.switch2 {
        return Err(storage::missing(call, "the Switch 2 raw storage class"));
    }
    get(call, |texture| raw_storage_class(&texture.description))
}

fn set_size_1d(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [builder, width] = guest::arguments(call);
    guest::write_u32(call, builder + u64::from(WIDTH), width as u32)?;
    guest::write_u32(call, builder + u64::from(HEIGHT), 1)?;
    guest::write_u32(call, builder + u64::from(DEPTH), 1)
}
fn set_size_2d(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [builder, width, height] = guest::arguments(call);
    guest::write_u32(call, builder + u64::from(WIDTH), width as u32)?;
    guest::write_u32(call, builder + u64::from(HEIGHT), height as u32)?;
    guest::write_u32(call, builder + u64::from(DEPTH), 1)
}

fn builder_defaults(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let builder = guest::argument(call, 0);
    let mut bytes = [0; (BUILDER_END - POOL) as usize];
    for (field, value) in [(TARGET, TARGET_2D), (LEVELS, 1)] {
        let at = (field - POOL) as usize;
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    for (field, value) in SWIZZLE.into_iter().zip(SWIZZLE_IDENTITY) {
        bytes[(field - POOL) as usize] = value as u8;
    }
    guest::write(call, builder + u64::from(POOL), &bytes)
}

/// `nvnTextureBuilderSetPackagedTextureLayout(builder, layout)`, packed as the driver packs it.
fn set_packaged_layout(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [builder, layout] = guest::arguments(call);
    // Each source read sees the preceding store when layout overlaps the packed field.
    let field = builder + u64::from(PACKAGED_LAYOUT);
    let mut packed = (u16::from_le_bytes(guest::read_array(call, field)?) & 0xfff0) | 1;
    guest::write(call, field, &packed.to_le_bytes())?;
    let source = u16::from_le_bytes(guest::read_array(call, layout)?);
    packed = (packed & 0xff01) | ((source & 0xf) << 4);
    guest::write(call, field, &packed.to_le_bytes())?;
    let source = u16::from_le_bytes(guest::read_array(call, layout)?);
    packed = (packed & 0xf0ff) | ((source << 4) & 0xf00);
    guest::write(call, field, &packed.to_le_bytes())?;
    let source = guest::read_u32(call, layout)?;
    packed = (packed & 0xfff) | ((source << 4) & 0xf000) as u16;
    guest::write(call, field, &packed.to_le_bytes())
}
fn packaged_layout(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [builder, layout] = guest::arguments(call);
    // The output can overlap the builder; each packed-field read follows the native stores.
    guest::write_u32(call, layout, 0)?;
    let field = builder + u64::from(PACKAGED_LAYOUT);
    let packed = u16::from_le_bytes(guest::read_array(call, field)?);
    let mut present = packed & 0xf;
    if present != 0 {
        let mut unpacked = u32::from((packed >> 4) & 0xf);
        guest::write_u32(call, layout, unpacked)?;
        let next = u16::from_le_bytes(guest::read_array(call, field)?);
        unpacked |= u32::from((next >> 4) & 0xf0);
        guest::write_u32(call, layout, unpacked)?;
        let next = u16::from_le_bytes(guest::read_array(call, field)?);
        unpacked |= u32::from((next >> 4) & 0xf00);
        guest::write_u32(call, layout, unpacked)?;
        present = u16::from(guest::read_array::<1>(call, field)?[0] & 0xf);
    }
    guest::set_result(call, u64::from(present));
    Ok(())
}

fn read_description(call: &HostCall<'_>, builder: u64, gob: GobArrangement) -> Result<Description> {
    let word = |offset: u32| guest::read_u32(call, builder + u64::from(offset));
    let swizzle = guest::read_array::<4>(call, builder + u64::from(SWIZZLE[0]))?;
    Ok(Description {
        gob,
        flags: word(FLAGS)?,
        target: word(TARGET)?,
        width: word(WIDTH)?,
        height: word(HEIGHT)?,
        depth: word(DEPTH)?,
        levels: word(LEVELS)?.max(1),
        format: word(FORMAT)?,
        samples: word(SAMPLES)?,
        swizzle: swizzle.map(u32::from),
        depth_stencil_mode: word(DEPTH_STENCIL_MODE)?,
        stride: word(STRIDE)?,
        packaged_layout: u16::from_le_bytes(guest::read_array(
            call,
            builder + u64::from(PACKAGED_LAYOUT),
        )?),
    })
}

/// The array layers of a texture.
pub(crate) fn layers(description: &Description) -> u32 {
    match description.target {
        TARGET_1D_ARRAY => description.height,
        TARGET_2D_ARRAY | TARGET_2D_MULTISAMPLE_ARRAY | TARGET_CUBEMAP_ARRAY => description.depth,
        TARGET_CUBEMAP => 6,
        _ => 1,
    }
    .max(1)
}
/// The texture flag that gives video decoder storage a block height of two GOBs.
const VIDEO_DECODE: u32 = 1 << 1;
/// The texture has sparse tiles and a packed mip tail.
const SPARSE: u32 = 1 << 5;
/// The texture flag that keeps a computed block height only where it adds no storage.
const MINIMAL_LAYOUT: u32 = 1 << 9;

/// The block width, height and depth of a block-linear texture, as logarithms of GOB counts,
/// as `nvnTextureInitialize` chooses them in the 3.5.1, 8.2.0, 11.4.3 and 20.5.22 drivers:
/// 1. the packaged layout's when its presence nibble is nonzero;
/// 2. a height of two GOBs for video decoder storage;
/// 3. for a sparse texture with at least one level as large as its 64 KiB tile, the tile's
///    GOB counts; textures that are 1D, 1D arrays, buffers, linear or of 12-byte elements
///    have no tile;
/// 4. otherwise from the rows of level 0 in format blocks, with the sample rows: a height of
///    0 below 16 for `rows + rows / 2`, then one more for each doubling up to 128 and over;
///    a 3D texture instead has a height of one GOB and a depth by its depth `d`: 0 where
///    `d + d / 2` is at most 1, then one more for each doubling up to 16 and over;
/// 5. with the minimal-layout flag, none where the height and depth of step 4 make the
///    storage larger.
pub(crate) fn block_logarithms(description: &Description, block: formats::Block) -> [u32; 3] {
    const PRESENCE: u16 = 0xf;
    if description.packaged_layout & PRESENCE != 0 {
        let height = u32::from(description.packaged_layout >> 4) & 0xf;
        let depth = u32::from(description.packaged_layout >> 8) & 0xf;
        let width = u32::from(description.packaged_layout >> 12);
        return [
            width,
            height.min(MAX_BLOCK_HEIGHT_LOG2),
            depth.min(MAX_BLOCK_DEPTH_LOG2),
        ];
    }
    if description.flags & VIDEO_DECODE != 0 {
        return [0, 1, 0];
    }
    if let Some(tile) = sparse::tile(description, block) {
        return tile.gob_logarithms;
    }
    let chosen = if description.target == TARGET_3D {
        let depth = description.depth;
        let depth = match depth + depth / 2 {
            0..2 => 0,
            2..4 => 1,
            4..8 => 2,
            8..16 => 3,
            _ => 4,
        };
        [0, 0, depth]
    } else {
        let rows = rows_in_blocks(description, block);
        [0, jinnxd_texture::block_height_log2(rows), 0]
    };
    if description.flags & MINIMAL_LAYOUT != 0
        && chosen != [0; 3]
        && storage_bytes(description, block, chosen) != storage_bytes(description, block, [0; 3])
    {
        return [0; 3];
    }
    chosen
}
/// The rows of level 0 in format blocks, with the rows of samples a pixel stores.
fn rows_in_blocks(description: &Description, block: formats::Block) -> u32 {
    let height = match description.target {
        TARGET_1D_ARRAY => 1,
        _ => description.height,
    };
    let (_, down) = sample_extent(description.samples);
    height.max(1).div_ceil(block.height) * down
}
/// The storage bytes of `description` with the block height and depth `blocks`, none when it
/// has no layout with them.
fn storage_bytes(
    description: &Description,
    block: formats::Block,
    blocks: [u32; 3],
) -> Option<usize> {
    layout_with(description, block, blocks).map(|layout| layout.guest_size())
}
/// The texels a sample count stores per pixel, across and down.
pub(crate) fn sample_extent(samples: u32) -> (u32, u32) {
    match samples {
        2 => (2, 1),
        4 => (2, 2),
        8 => (4, 2),
        16 => (4, 4),
        _ => (1, 1),
    }
}
/// Whether a texture's storage is pitch-linear rather than block-linear.
pub(crate) fn is_pitch(description: &Description) -> bool {
    description.flags & PITCH_FLAGS != 0
}
/// The layout of a texture's storage, none for a description it cannot have.
pub(crate) fn layout(description: &Description) -> Option<TextureLayout> {
    let block = formats::block(description.format)?;
    let blocks = match is_pitch(description) {
        false => block_logarithms(description, block),
        true => [0; 3],
    };
    layout_with(description, block, blocks)
}
/// The layout of a texture's storage with the block height and depth `blocks`, as logarithms of
/// GOB counts, which a pitch-linear texture has none of.
fn layout_with(
    description: &Description,
    block: formats::Block,
    [width_log2, height_log2, depth_log2]: [u32; 3],
) -> Option<TextureLayout> {
    let (across, down) = sample_extent(description.samples);
    let height = if description.target == TARGET_1D_ARRAY {
        1
    } else {
        description.height
    };
    let memory_layout = if is_pitch(description) {
        MemoryLayout::Pitch {
            stride: description.stride,
        }
    } else {
        MemoryLayout::BlockLinear {
            gob_blocks_y: 1 << height_log2,
            gob_blocks_z: 1 << depth_log2,
            gob_blocks_x: 1 << width_log2,
            layer_stride: 0,
            gob: description.gob,
        }
    };
    TextureLayout::new(TextureDescriptor {
        width: description.width.max(1) * across,
        height: height.max(1) * down,
        depth: if description.target == TARGET_3D {
            description.depth.max(1)
        } else {
            1
        },
        levels: description.levels,
        layers: layers(description),
        block_width: block.width,
        block_height: block.height,
        bytes_per_block: block.bytes,
        memory_layout,
    })
    .ok()
}
pub(crate) fn storage_size(description: &Description) -> Option<u64> {
    if description.target == TARGET_BUFFER {
        let block = formats::block(description.format)?;
        return Some(u64::from(description.width) * u64::from(block.bytes));
    }
    if is_pitch(description) {
        return Some(u64::from(description.stride) * u64::from(description.height.max(1)));
    }
    Some(layout(description)?.guest_size() as u64)
}

fn builder_storage_size(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let builder = guest::argument(call, 0);
    let description = read_description(call, builder, driver.release().family.gob)?;
    let size = storage::class_and_size(call, storage::rules(driver.release()), &description)?.1;
    guest::set_result(call, size);
    Ok(())
}
fn builder_storage_alignment(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let builder = guest::argument(call, 0);
    let description = read_description(call, builder, driver.release().family.gob)?;
    let alignment = storage::alignment(call, storage::rules(driver.release()), &description)?;
    guest::set_result(call, alignment);
    Ok(())
}

/// `nvnTextureInitialize(texture, builder)`.
fn initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let [texture, builder] = guest::arguments(call);
    let release = driver.release();
    let description = read_description(call, builder, release.family.gob)?;
    let rules = storage::rules(release);
    let (class, size) = storage::class_and_size(call, rules, &description)?;
    storage::write_class(
        call,
        driver,
        (builder, texture),
        rules.layout,
        &description,
        class,
    )?;
    guest::write_u64(call, texture + rules.layout.size_offset, size)?;
    let pool = guest::read_u64(call, builder + u64::from(POOL))?;
    let offset = guest::read_u64(call, builder + u64::from(OFFSET))?;
    let address = memory::pool_address(call, pool)? + offset;
    let pool_id = objects::load_id(call, pool, "memory pool")?;
    Contents {
        address,
        pool,
        offset,
        description,
    }
    .write(call, texture)?;
    let key = ids::TextureKey {
        pool: pool_id,
        offset,
        description,
    };
    let mut objects = driver.objects();
    if let Some(name) = objects.textures.find(&key) {
        let made = objects::found(driver.recording_objects.texture(name), "texture")?;
        let wake =
            place_image_again(driver, &mut claim, made.image).map_err(|error| call.fail(error))?;
        drop(objects);
        if wake {
            driver.wake_executor();
        }
        guest::write_u64(call, texture, name.to_object())?;
        guest::set_result(call, 1);
        return Ok(());
    }
    // A buffer texture has no host image: shaders read its pool bytes through texel views.
    let image_size = storage_size(&description).filter(|_| description.target != TARGET_BUFFER);
    let (image, new) = match image_size {
        Some(size) => {
            let paged = matches!(description.target, TARGET_2D | TARGET_2D_ARRAY | TARGET_3D)
                && !is_pitch(&description)
                && description.samples <= 1;
            let backing = virtual_pools::backing(&objects.pools, pool_id, offset, size, paged)?;
            objects
                .images
                .place(pool_id, address, size, &description, backing)
        }
        None => (0, None),
    };
    // Queued under the lock, before any mapping change that re-resolves the image.
    let wake = match new {
        Some(new) => driver
            .submit(&mut claim, Work::AddImage(new))
            .map(|()| false),
        None => place_image_again(driver, &mut claim, image),
    }
    .map_err(|error| call.fail(error))?;
    let value = Texture {
        description,
        address,
        image,
    };
    let name = objects.textures.insert(key);
    driver.recording_objects.textures.publish(
        name.id,
        Some(NumberedTexture {
            number: name.number,
            texture: value,
        }),
    );
    if let Err(error) = guest::write_u64(call, texture, name.to_object()) {
        driver.recording_objects.textures.publish(name.id, None);
        objects.textures.remove(name.id);
        return Err(error);
    }
    drop(objects);
    if wake {
        driver.wake_executor();
    }
    guest::set_result(call, 1);
    Ok(())
}
/// Queues the new texture over image `image`, which an earlier texture has; a buffer texture has
/// none. Returns whether the caller should wake the executor after dropping the objects' lock.
fn place_image_again(
    driver: &Driver,
    claim: &mut WorkClaim<'_>,
    image: u32,
) -> std::result::Result<bool, jinnxd_gpu::HostDriverError> {
    if image == 0 {
        return Ok(false);
    }
    driver.enqueue_passive(claim, Work::PlaceImageAgain(image))
}
/// Compared contents travel with a guest byte copy, including after finalization or reuse.
/// Equal objects compare as 1, differing ones as 0.
fn compare(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [first, second] = guest::arguments(call);
    let first = guest::read_array::<CONTENTS_SIZE>(call, first + CONTENTS_OFFSET)?;
    let second = guest::read_array::<CONTENTS_SIZE>(call, second + CONTENTS_OFFSET)?;
    guest::set_result(call, u64::from(first == second));
    Ok(())
}
/// `nvnTextureFinalize(texture)` clears the object's id. The texture's state stays for the other
/// objects that share it (`ids`), including uninitialized and finalized objects' former textures.
fn finalize(call: &mut HostCall<'_>) -> Result {
    let texture = guest::argument(call, 0);
    guest::write_u64(call, texture, 0)
}
fn get(call: &mut HostCall<'_>, read: impl FnOnce(&Contents) -> u64) -> Result {
    let value = with_texture(call, read)?;
    guest::set_result(call, value);
    Ok(())
}
fn texture_address(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let address = with_texture(call, |texture| texture.address)?;
    virtual_pools::return_address(call, driver, address)
}
/// `nvnTextureGetStorageSize(texture)`; a texture whose layout the host cannot compute faults.
fn storage_size_of(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let texture = guest::argument(call, 0);
    with_texture(call, |_| ())?;
    let size = guest::read_u64(
        call,
        texture + driver.release().build.texture_storage.size_offset,
    )?;
    guest::set_result(call, size);
    Ok(())
}
fn builder_view_offset(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let builder = guest::argument(call, 0);
    let description = read_description(call, builder, driver.release().family.gob)?;
    answer_view_offset(
        call,
        Texture {
            description,
            address: 0,
            image: 0,
        },
    )
}

/// The bytes from the texture's storage to the view's first level and layer.
fn view_offset(call: &mut HostCall<'_>) -> Result {
    let texture = with_texture(call, |texture| Texture {
        description: texture.description,
        address: texture.address,
        image: 0,
    })?;
    answer_view_offset(call, texture)
}
fn answer_view_offset(call: &mut HostCall<'_>, texture: Texture) -> Result {
    let offset = match guest::argument(call, 1) {
        0 => 0,
        view => {
            let view = read_view(call, view)?;
            let Some((_, address, _)) = crate::guest_texture::view_info(&texture, &view) else {
                return Err(storage::missing(call, "texture view storage layout"));
            };
            address - texture.address
        }
    };
    guest::set_result(call, offset);
    Ok(())
}
/// Runs `read` on the texture in `x0`, which the object describes by value: it answers for itself
/// also after its memory pool ended.
fn with_texture<R>(call: &mut HostCall<'_>, read: impl FnOnce(&Contents) -> R) -> Result<R> {
    let driver = Driver::enter(call);
    let object = guest::argument(call, 0);
    initialized_name(call, object)?;
    Ok(read(&Contents::read(call, driver, object)?))
}
/// The name in the game's object at `object`, which fails when the object holds none.
fn initialized_name(call: &HostCall<'_>, object: u64) -> Result<ids::TextureName> {
    ids::TextureName::from_object(guest::read_u64(call, object)?).ok_or_else(|| {
        log::error!(target: "Nvn", "texture at {object:#x} is not initialized");
        HostCallFailed
    })
}
/// Runs `read` once, on the name and the state of the texture in the game's object at `object`.
/// Takes the objects lock when the object's texture ended with its memory pool.
pub(crate) fn with_object<R>(
    call: &HostCall<'_>,
    driver: &Driver,
    object: u64,
    mut read: impl FnMut(ids::TextureName, &Texture) -> Result<R>,
) -> Result<R> {
    let mut read_named = |name: ids::TextureName| {
        driver
            .recording_objects
            .with_texture(name, |texture| texture.map(|texture| read(name, texture)))
    };
    if let Some(result) = read_named(initialized_name(call, object)?) {
        return result;
    }
    let name = name_again(call, driver, object)?;
    objects::found(read_named(name), "texture")?
}
/// The name of the texture in the game's object at `object`. The caller must not hold the objects
/// lock (`with_object`).
pub(crate) fn current_name(
    call: &HostCall<'_>,
    driver: &Driver,
    object: u64,
) -> Result<ids::TextureName> {
    with_object(call, driver, object, |name, _| Ok(name))
}
/// Gives the object at `object`, whose texture ended with its memory pool, the name of the texture
/// initialized with the same contents since: a game that keeps an object `nvnTextureCompare` found
/// equal to a new one never initializes it again. Fails when there is none. The console, where the
/// object needs only its pool's storage, would serve it then too.
#[cold]
fn name_again(call: &HostCall<'_>, driver: &Driver, object: u64) -> Result<ids::TextureName> {
    let contents = Contents::read(call, driver, object)?;
    let key = ids::TextureKey {
        pool: objects::load_id(call, contents.pool, "memory pool")?,
        offset: contents.offset,
        description: contents.description,
    };
    let start = memory::pool_address(call, contents.pool)?;
    let same_storage = start.checked_add(contents.offset) == Some(contents.address);
    let name = driver.objects().textures.find(&key);
    let Some(name) = name.filter(|_| same_storage) else {
        log::error!(
            target: "Nvn",
            "texture at {object:#x} ended with its memory pool, and none with its contents was initialized since"
        );
        return Err(HostCallFailed);
    };
    guest::write_u64(call, object, name.to_object())?;
    Ok(name)
}
fn texture_swizzle(call: &mut HostCall<'_>) -> Result {
    let [_, r, g, b, a] = guest::arguments(call);
    let swizzle = with_texture(call, |texture| texture.description.swizzle)?;
    for (target, value) in [r, g, b, a].into_iter().zip(swizzle) {
        guest::write_u32(call, target, value)?;
    }
    Ok(())
}

pub(crate) fn read_view(call: &HostCall<'_>, address: u64) -> Result<View> {
    Ok(View::from_bytes(&guest::read_array::<VIEW_SIZE>(
        call, address,
    )?))
}
impl View {
    /// A view in the layout the host keeps; a command's copy of a null view is zeros, the whole
    /// texture.
    pub(crate) fn from_bytes(bytes: &[u8; VIEW_SIZE]) -> Self {
        let half = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let modes = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let bits = |shift: u32, width: u32| (modes >> shift) & ((1 << width) - 1);
        View {
            set: u32::from(bytes[0]),
            base_level: u16::from(bytes[1]),
            level_count: u16::from(bytes[2]),
            format: u32::from(bytes[3]),
            first_layer: half(4),
            layer_count: half(6),
            swizzle: std::array::from_fn(|component| {
                bits(component as u32 * VIEW_SWIZZLE_BITS, VIEW_SWIZZLE_BITS) as u8
            }),
            target: bits(VIEW_TARGET_SHIFT, VIEW_TARGET_BITS),
            depth_stencil_mode: bits(VIEW_DEPTH_STENCIL_SHIFT, 1),
        }
    }
    /// The format the view selects, or `texture`'s own.
    pub(crate) fn format_of(&self, texture: &Texture) -> u32 {
        if self.set & VIEW_FORMAT == 0 {
            texture.description.format
        } else {
            self.format
        }
    }
    /// The target the view selects, or `texture`'s own.
    pub(crate) fn target_of(&self, texture: &Texture) -> u32 {
        if self.set & VIEW_TARGET == 0 {
            texture.description.target
        } else {
            self.target
        }
    }
    /// This view of `texture` narrowed to its base level and first layer, the view an image
    /// operation reads or writes, with that level's width and height; none for a base level
    /// outside the texture.
    pub(crate) fn single_level(mut self, texture: &Texture) -> Option<(Self, [u32; 2])> {
        let description = &texture.description;
        if self.set & VIEW_LEVELS == 0 {
            self.base_level = 0;
        }
        if self.set & VIEW_LAYERS == 0 {
            self.first_layer = 0;
        }
        if self.set & VIEW_TARGET == 0 {
            self.target = description.target;
        }
        self.level_count = 1;
        self.layer_count = 1;
        self.set |= VIEW_LEVELS | VIEW_LAYERS | VIEW_TARGET;
        if u32::from(self.base_level) >= description.levels.max(1) {
            return None;
        }
        match self.target {
            TARGET_CUBEMAP | TARGET_CUBEMAP_ARRAY => self.target = TARGET_2D_ARRAY,
            TARGET_3D => self.set |= VIEW_ATTACHMENT,
            _ => {}
        }
        let extent = [description.width, description.height].map(|extent| {
            extent
                .checked_shr(self.base_level.into())
                .unwrap_or(0)
                .max(1)
        });
        Some((self, extent))
    }
}
fn write_view(call: &HostCall<'_>, address: u64, view: &View) -> Result {
    let mut bytes = [0u8; VIEW_SIZE];
    bytes[0] = view.set as u8;
    bytes[1] = view.base_level as u8;
    bytes[2] = view.level_count as u8;
    bytes[3] = view.format as u8;
    bytes[4..6].copy_from_slice(&view.first_layer.to_le_bytes());
    bytes[6..8].copy_from_slice(&view.layer_count.to_le_bytes());
    let field = |value: u32, shift: u32, width: u32| (value & ((1 << width) - 1)) << shift;
    let modes = view
        .swizzle
        .iter()
        .enumerate()
        .fold(0, |modes, (component, &value)| {
            modes
                | field(
                    u32::from(value),
                    component as u32 * VIEW_SWIZZLE_BITS,
                    VIEW_SWIZZLE_BITS,
                )
        })
        | field(view.target, VIEW_TARGET_SHIFT, VIEW_TARGET_BITS)
        | field(view.depth_stencil_mode, VIEW_DEPTH_STENCIL_SHIFT, 1);
    bytes[8..12].copy_from_slice(&modes.to_le_bytes());
    guest::write(call, address, &bytes)
}
fn change_view(call: &mut HostCall<'_>, change: impl FnOnce(&mut View, [u64; 4])) -> Result {
    Driver::enter(call);
    let [view, first, second, third, fourth] = guest::arguments(call);
    let mut stored = read_view(call, view)?;
    change(&mut stored, [first, second, third, fourth]);
    write_view(call, view, &stored)
}
fn view_set_levels(call: &mut HostCall<'_>) -> Result {
    change_view(call, |view, [base, count, ..]| {
        view.set |= VIEW_LEVELS;
        view.base_level = base as u16;
        view.level_count = count as u16;
    })
}
fn view_set_layers(call: &mut HostCall<'_>) -> Result {
    change_view(call, |view, [first, count, ..]| {
        view.set |= VIEW_LAYERS;
        view.first_layer = first as u16;
        view.layer_count = count as u16;
    })
}
fn view_set_format(call: &mut HostCall<'_>) -> Result {
    change_view(call, |view, [format, ..]| {
        view.set |= VIEW_FORMAT;
        view.format = format as u32;
    })
}
fn view_set_swizzle(call: &mut HostCall<'_>) -> Result {
    change_view(call, |view, swizzle| {
        view.set |= VIEW_SWIZZLE;
        view.swizzle = swizzle.map(|value| value as u8);
    })
}
fn view_set_depth_stencil_mode(call: &mut HostCall<'_>) -> Result {
    change_view(call, |view, [mode, ..]| {
        view.set |= VIEW_DEPTH_STENCIL;
        view.depth_stencil_mode = mode as u32;
    })
}
fn view_set_target(call: &mut HostCall<'_>) -> Result {
    change_view(call, |view, [target, ..]| {
        view.set |= VIEW_TARGET;
        view.target = target as u32;
    })
}
/// The getters of a view: each value stored through the pointer arguments, and whether the view
/// sets the values.
fn view_get(call: &mut HostCall<'_>, bit: u32, values: impl FnOnce(&View) -> Vec<u32>) -> Result {
    Driver::enter(call);
    let all: [u64; 5] = guest::arguments(call);
    let view = read_view(call, all[0])?;
    let set = view.set & bit != 0;
    if set {
        for (target, value) in all[1..].iter().zip(values(&view)) {
            guest::write_u32(call, *target, value)?;
        }
    }
    guest::set_result(call, u64::from(set));
    Ok(())
}
fn view_compare(call: &mut HostCall<'_>) -> Result {
    Driver::enter(call);
    let [first, second] = guest::arguments(call);
    let same = read_view(call, first)? == read_view(call, second)?;
    guest::set_result(call, u64::from(same));
    Ok(())
}

/// `nvnTexturePoolInitialize(pool, memoryPool, offset, numDescriptors)`.
fn pool_initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let object = guest::argument(call, 0);
    let pool = sampler::pool_storage(call)?;
    let slots = pool.slots;
    let mut objects = driver.objects();
    let id = objects.texture_pools.insert(pool);
    driver
        .submit(
            &mut claim,
            Work::Descriptors(DescriptorChange::AddTexturePool { id, slots }),
        )
        .map_err(|error| call.fail(error))?;
    drop(objects);
    objects::store_id(call, object, id)?;
    guest::set_result(call, 1);
    Ok(())
}
fn pool_finalize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let object = guest::argument(call, 0);
    let id = objects::load_id(call, object, "texture pool")?;
    let mut objects = driver.objects();
    objects.texture_pools.remove(id);
    driver
        .submit(
            &mut claim,
            Work::Descriptors(DescriptorChange::ReleaseTexturePool(id)),
        )
        .map_err(|error| call.fail(error))?;
    drop(objects);
    objects::clear_id(call, object)
}
/// `nvnTexturePoolRegisterTexture(pool, id, texture, view)` and `RegisterImage`.
fn register(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let Some(mut claim) = driver.claim_work(call, 1)? else {
        return Ok(());
    };
    let [object, slot, texture, view] = guest::arguments(call);
    let pool = objects::load_id(call, object, "texture pool")?;
    let texture = current_name(call, driver, texture)?;
    let view = match view {
        0 => View::default(),
        view => read_view(call, view)?,
    };
    let mut objects = driver.objects();
    let texture = objects::found(driver.recording_objects.texture(texture), "texture")?;
    let slots = objects::entry(&mut objects.texture_pools, pool, "texture pool")?.slots;
    if slot >= slots as u64 {
        log::error!(target: "Nvn", "texture slot {slot} is outside its pool");
        return Err(HostCallFailed);
    }
    let wake = driver
        .enqueue_passive(
            &mut claim,
            Work::Descriptors(DescriptorChange::RegisterTexture {
                pool,
                slot: slot as u32,
                registration: Registration { texture, view },
            }),
        )
        .map_err(|error| call.fail(error))?;
    drop(objects);
    if wake {
        driver.wake_executor();
    }
    Ok(())
}
