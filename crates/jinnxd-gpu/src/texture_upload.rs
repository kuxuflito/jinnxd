use crate::{TextureCacheError, TextureInfo};
use ash::vk;
use jinnxd_texture::{
    AstcFormat, BcFormat, Etc2Format, PackedConversion, TextureExtent, TextureLayout,
};
use jinnxd_vulkan::{
    Device, Format,
    gal::{BufferRange, Texture, TextureView, ThreadedRenderer, UploadBytes},
    graphics::{ImageInfo, ImageResidency, ViewInfo},
};
use std::ops::ControlFlow;

mod conversion_cache;
mod gpu_astc;
mod levels;

pub(crate) use conversion_cache::ConversionCache;
use conversion_cache::{ConversionKey, Converted, DeviceLevel};
use levels::{LevelSource, Rows};
pub(crate) use levels::{converted_size, upload_bytes, zeroed_bytes};

pub(crate) struct UploadPlane {
    /// The subresources of the image the plane writes.
    pub target: ViewInfo,
    pub data: PlaneData,
}

/// The image an upload writes and the subresources of it that hold the texture.
#[derive(Clone, Copy)]
pub(crate) struct UploadTarget<'a> {
    pub image: &'a ImageInfo,
    pub base: &'a ViewInfo,
}
impl<'a> UploadTarget<'a> {
    /// The image and subresources of `view`.
    pub(crate) fn of(view: &'a TextureView) -> Self {
        Self {
            image: &view.texture_info().image,
            base: view.info(),
        }
    }
}

/// A region of a view: texel offset, extent and row length.
type Region = ([u32; 3], [u32; 3], u32);

/// What an upload plane writes into its view.
pub(crate) enum PlaneData {
    /// Host-layout bytes for the whole view, or for a region of it.
    Host {
        bytes: UploadBytes,
        region: Option<Region>,
    },
    /// ASTC blocks converted on the GPU, with the converted bytes kept in
    /// `output` when given.
    Astc {
        source: jinnxd_vulkan::graphics::AstcSource,
        output: Option<jinnxd_vulkan::graphics::AstcOutput>,
    },
    /// Host-layout bytes for the whole view, kept in device memory, with the
    /// blocks they convert from while the result is unwritten.
    Device {
        source: BufferRange,
        fallback: Option<jinnxd_vulkan::graphics::AstcFallback>,
    },
}

#[derive(Default)]
pub(crate) struct TextureUpload {
    pub planes: Vec<UploadPlane>,
}
impl TextureUpload {
    /// Sends the planes to the renderer, each into a new view of `texture`.
    pub(crate) fn publish(
        self,
        renderer: &ThreadedRenderer,
        texture: &Texture,
    ) -> Result<(), TextureCacheError> {
        for plane in self.planes {
            // The view lives until its command is sent: dropping its last clone queues its
            // release.
            let held = renderer.create_texture_view(texture.clone(), plane.target)?;
            let view = held.id();
            match plane.data {
                PlaneData::Host {
                    bytes,
                    region: Some((offset, extent, stride)),
                } => renderer.set_texture_data_region(view, bytes, offset, extent, stride)?,
                PlaneData::Host {
                    bytes,
                    region: None,
                } => renderer.set_texture_data(view, bytes)?,
                PlaneData::Astc { source, output } => {
                    renderer.convert_astc_texture(view, source, output)?
                }
                PlaneData::Device { source, fallback } => {
                    renderer.set_texture_data_from_buffer(view, source, fallback)?
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Conversion {
    Direct,
    DepthStencil(jinnxd_vulkan::graphics::PlanarGuestMode),
    Astc(AstcFormat),
    AstcBc7(AstcFormat),
    Bc(BcFormat),
    Etc(Etc2Format),
    Packed(PackedConversion),
    R4G4,
    R4G4Word,
}
impl Conversion {
    /// Guest ASTC converted because the host lacks ASTC support.
    pub(crate) fn is_astc(self) -> bool {
        matches!(self, Self::Astc(_) | Self::AstcBc7(_))
    }
}

/// Where ASTC textures convert to their host format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AstcConverter {
    Cpu,
    /// In compute passes on the render thread, where the texture allows.
    Gpu,
}
fn rgba(srgb: bool) -> vk::Format {
    if srgb {
        vk::Format::R8G8B8A8_SRGB
    } else {
        vk::Format::R8G8B8A8_UNORM
    }
}
/// What a texture's host format must support: sampling and copies.
const HOST_FEATURES: vk::FormatFeatureFlags = vk::FormatFeatureFlags::from_raw(
    vk::FormatFeatureFlags::SAMPLED_IMAGE.as_raw()
        | vk::FormatFeatureFlags::TRANSFER_SRC.as_raw()
        | vk::FormatFeatureFlags::TRANSFER_DST.as_raw(),
);
/// Where an ASTC texture converts to BC7 instead of RGBA8 on a device that does not sample
/// ASTC. The host format follows from the policy, the texture, its residency and the device
/// alone, so every derivation of one texture's format agrees with its creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AstcRecompression {
    /// The emulated renderer with recompression off: RGBA8, except for a huge sparse-resident
    /// array where the device samples BC7.
    Off,
    /// The emulated renderer with recompression on: BC7, refused where the device does not
    /// sample BC7.
    Required,
    /// The host driver: BC7 wherever the device samples it, whatever the recompression
    /// setting. The host driver keeps a game's whole texture pool resident on the GPU, and
    /// RGBA8 takes four times the memory of BC7 for the same ASTC texture; the emulated
    /// renderer holds only the textures in use and follows the user's setting.
    WhereSupported,
}
impl AstcRecompression {
    /// The emulated renderer's policy for the user's recompression setting.
    pub(crate) fn from_setting(recompression: bool) -> Self {
        if recompression {
            Self::Required
        } else {
            Self::Off
        }
    }
}
/// The host format of `info` with recompression off. Whether it is the guest's own format,
/// which its callers ask, does not depend on the recompression policy.
pub(crate) fn select_format(
    device: &Device,
    info: &TextureInfo,
) -> Result<(vk::Format, Conversion), TextureCacheError> {
    select_format_with_recompression(device, info, AstcRecompression::Off, ImageResidency::Full)
}
/// The host format of `info` whose host image has `residency`, with ASTC converting as
/// `recompression` sets.
pub(crate) fn select_format_with_recompression(
    device: &Device,
    info: &TextureInfo,
    recompression: AstcRecompression,
    residency: ImageResidency,
) -> Result<(vk::Format, Conversion), TextureCacheError> {
    use Format::*;
    let format = info.format.format;
    if format.is_depth_or_stencil() {
        return depth_stencil_host_format(device, info);
    }
    let supported = device.formats().optimal(HOST_FEATURES, &[format]);
    let caps = device.capabilities();
    let bc = match format {
        Bc1RgbaUnorm | Bc1RgbaSrgb => Some(BcFormat::Bc1),
        Bc2Unorm | Bc2Srgb => Some(BcFormat::Bc2),
        Bc3Unorm | Bc3Srgb => Some(BcFormat::Bc3),
        Bc4Unorm => Some(BcFormat::Bc4 { signed: false }),
        Bc4Snorm => Some(BcFormat::Bc4 { signed: true }),
        Bc5Unorm => Some(BcFormat::Bc5 { signed: false }),
        Bc5Snorm => Some(BcFormat::Bc5 { signed: true }),
        Bc6HUfloat => Some(BcFormat::Bc6h { signed: false }),
        Bc6HSfloat => Some(BcFormat::Bc6h { signed: true }),
        Bc7Unorm | Bc7Srgb => Some(BcFormat::Bc7),
        _ => None,
    };
    let srgb = matches!(
        format,
        Bc1RgbaSrgb | Bc2Srgb | Bc3Srgb | Bc7Srgb | Etc2RgbSrgb | Etc2RgbPtaSrgb | Etc2RgbaSrgb
    ) || (format.vulkan().as_raw() >= vk::Format::ASTC_4X4_UNORM_BLOCK.as_raw()
        && format.vulkan().as_raw() <= vk::Format::ASTC_12X12_SRGB_BLOCK.as_raw()
        && (format.vulkan().as_raw() - vk::Format::ASTC_4X4_UNORM_BLOCK.as_raw()) % 2 == 1);
    let bc_supported = match bc {
        Some(BcFormat::Bc1 | BcFormat::Bc2 | BcFormat::Bc3) => caps.bc123,
        Some(BcFormat::Bc4 { .. } | BcFormat::Bc5 { .. }) => caps.bc45,
        Some(BcFormat::Bc6h { .. } | BcFormat::Bc7) => caps.bc67,
        None => true,
    };
    if let Some(bc) = bc
        && !bc_supported
    {
        let native = match bc {
            BcFormat::Bc4 { signed: false } => vk::Format::R8_UNORM,
            BcFormat::Bc4 { signed: true } => vk::Format::R8_SNORM,
            BcFormat::Bc5 { signed: false } => vk::Format::R8G8_UNORM,
            BcFormat::Bc5 { signed: true } => vk::Format::R8G8_SNORM,
            BcFormat::Bc6h { .. } => vk::Format::R16G16B16A16_SFLOAT,
            _ => rgba(srgb),
        };
        return Ok((native, Conversion::Bc(bc)));
    }
    let raw = format.vulkan().as_raw();
    if (vk::Format::ASTC_4X4_UNORM_BLOCK.as_raw()..=vk::Format::ASTC_12X12_SRGB_BLOCK.as_raw())
        .contains(&raw)
        && !caps.astc
    {
        return astc_host_format(device, (info, srgb), recompression, residency);
    }
    let etc = match format {
        Etc2RgbUnorm | Etc2RgbSrgb => Some(Etc2Format::Rgb),
        Etc2RgbPtaUnorm | Etc2RgbPtaSrgb => Some(Etc2Format::PunchThrough),
        Etc2RgbaUnorm | Etc2RgbaSrgb => Some(Etc2Format::Rgba),
        _ => None,
    };
    if let Some(etc) = etc
        && !caps.etc2
    {
        return Ok((rgba(srgb), Conversion::Etc(etc)));
    }
    let packed_fallback = match format {
        R4G4Unorm => true,
        R4G4B4A4Unorm => !caps.r4g4b4a4,
        R5G6B5Unorm | B5G6R5Unorm | A1B5G5R5Unorm | R5G5B5A1Unorm | B5G5R5A1Unorm
        | R5G5B5X1Unorm => !caps.five_bit_formats,
        _ => false,
    };
    if packed_fallback {
        let packed = match format {
            R4G4Unorm => {
                if caps.r4g4b4a4 {
                    return Ok((
                        device.formats().texture(R4G4B4A4Unorm, false).ok_or(
                            TextureCacheError::Unsupported("R4G4 native expansion format"),
                        )?,
                        Conversion::R4G4Word,
                    ));
                }
                return Ok((vk::Format::R8G8B8A8_UNORM, Conversion::R4G4));
            }
            R4G4B4A4Unorm => Some(PackedConversion::R4G4B4A4ToRgba8),
            R5G6B5Unorm | B5G6R5Unorm => Some(PackedConversion::R5G6B5ToRgba8),
            A1B5G5R5Unorm => Some(PackedConversion::A1B5G5R5ToRgba8),
            R5G5B5A1Unorm | B5G5R5A1Unorm => {
                Some(PackedConversion::R5G5B5ToRgba8 { force_alpha: false })
            }
            R5G5B5X1Unorm => Some(PackedConversion::R5G5B5ToRgba8 { force_alpha: true }),
            _ => None,
        };
        if let Some(packed) = packed {
            let native = if matches!(format, B5G6R5Unorm | B5G5R5A1Unorm) {
                vk::Format::B8G8R8A8_UNORM
            } else {
                vk::Format::R8G8B8A8_UNORM
            };
            return Ok((native, Conversion::Packed(packed)));
        }
        return Err(TextureCacheError::Unsupported("native sampled format"));
    }
    if !supported {
        return Err(TextureCacheError::Unsupported("native sampled format"));
    }
    Ok((format.vulkan(), Conversion::Direct))
}
/// The host format of the depth or stencil texture `info`.
fn depth_stencil_host_format(
    device: &Device,
    info: &TextureInfo,
) -> Result<(vk::Format, Conversion), TextureCacheError> {
    let format = info.format.format;
    if !matches!(
        info.target,
        crate::TextureTarget::Texture2D
            | crate::TextureTarget::Texture2DArray
            | crate::TextureTarget::Cubemap
            | crate::TextureTarget::CubemapArray
            | crate::TextureTarget::Texture2DMultisample
            | crate::TextureTarget::Texture2DMultisampleArray
    ) {
        return Err(TextureCacheError::Unsupported(
            "depth/stencil requires 2D or cube guest storage",
        ));
    }
    let native = device
        .formats()
        .texture(format, false)
        .ok_or(TextureCacheError::Unsupported(
            "native depth/stencil format",
        ))?;
    let conversion = crate::texture_depth_stencil::encoding(format, native)?
        .map_or(Conversion::Direct, Conversion::DepthStencil);
    Ok((native, conversion))
}
/// The host format of an ASTC texture `info`, sRGB when `srgb`, on a device
/// that does not sample ASTC: BC7 where `recompression` asks it, or for a huge
/// sparse-resident array, and the device samples BC7; otherwise RGBA8.
fn astc_host_format(
    device: &Device,
    (info, srgb): (&TextureInfo, bool),
    recompression: AstcRecompression,
    residency: ImageResidency,
) -> Result<(vk::Format, Conversion), TextureCacheError> {
    let astc = AstcFormat::new(
        u32::from(info.format.block_width),
        u32::from(info.format.block_height),
    )
    .ok_or(TextureCacheError::Unsupported("ASTC block dimensions"))?;
    if recompression != AstcRecompression::Off
        || (residency == ImageResidency::Sparse && is_huge_astc_array(info))
    {
        let bc7 = if srgb {
            Format::Bc7Srgb
        } else {
            Format::Bc7Unorm
        };
        if device.capabilities().bc67 && device.formats().optimal(HOST_FEATURES, &[bc7]) {
            return Ok((bc7.vulkan(), Conversion::AstcBc7(astc)));
        }
        if recompression == AstcRecompression::Required {
            return Err(TextureCacheError::Unsupported(
                "native BC7 recompression format",
            ));
        }
    }
    Ok((rgba(srgb), Conversion::Astc(astc)))
}
/// A sparse-resident ASTC 2D array whose RGBA8 host image would be larger
/// than this converts to BC7 whatever the recompression setting, which
/// takes a quarter of the memory: Mario Kart World's 8192x8192 arrays of 68
/// layers take 18 GiB as RGBA8.
const HUGE_ASTC_RGBA8_BYTES: u64 = 1 << 30;

/// Whether `info` is an ASTC 2D array whose RGBA8 host image would exceed
/// [`HUGE_ASTC_RGBA8_BYTES`].
fn is_huge_astc_array(info: &TextureInfo) -> bool {
    if info.target != crate::TextureTarget::Texture2DArray {
        return false;
    }
    let [width, height] = [info.width, info.height].map(|n| n.max(1) as u64);
    let level_texels = (0..info.levels.clamp(1, 32) as u32)
        .map(|level| (width >> level).max(1) * (height >> level).max(1))
        .sum::<u64>();
    level_texels * info.layers().max(1) as u64 * 4 > HUGE_ASTC_RGBA8_BYTES
}
fn extent(layout: &TextureLayout) -> TextureExtent {
    let d = layout.descriptor();
    TextureExtent {
        width: d.width,
        height: d.height,
        depth: d.depth,
        levels: d.levels,
        layers: d.layers,
    }
}
/// Adds the planes of `bytes` written to `target`: one, or one per aspect for a depth-stencil
/// conversion.
fn push_plane(
    upload: &mut TextureUpload,
    target: ViewInfo,
    bytes: UploadBytes,
    region: Option<Region>,
    conversion: Conversion,
) -> Result<(), TextureCacheError> {
    if let Conversion::DepthStencil(mode) = conversion {
        for (aspect, bytes) in crate::texture_depth_stencil::upload_planes(&bytes, mode)?
            .into_iter()
            .flatten()
        {
            let mut target = target.clone();
            target.aspect = aspect;
            upload.planes.push(UploadPlane {
                target,
                data: PlaneData::Host { bytes, region },
            });
        }
    } else {
        upload.planes.push(UploadPlane {
            target,
            data: PlaneData::Host { bytes, region },
        });
    }
    Ok(())
}

/// The view of mip `level` of a whole-texture upload into `target`: all
/// `layers`, or the volume of a 3D texture.
fn level_view(target: UploadTarget<'_>, layers: u32, level: u32) -> ViewInfo {
    let UploadTarget { image, base } = target;
    let volume = image.kind == vk::ImageType::TYPE_3D;
    let mip_level = base.mips.start + level;
    ViewInfo {
        kind: if volume {
            vk::ImageViewType::TYPE_3D
        } else if layers > 1 {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        },
        mips: mip_level..mip_level + 1,
        layers: if volume {
            0..1
        } else {
            base.layers.start..base.layers.start + layers
        },
        aspect: image.aspect(),
        components: vk::ComponentMapping::default(),
    }
}

/// The view and region of a slice upload into `target`: layer `layer` of mip
/// `level`, or depth slice `layer` of a 3D texture's mip, whose region is
/// that slice.
pub(crate) fn slice_target(
    target: UploadTarget<'_>,
    layer: u32,
    level: u32,
) -> (ViewInfo, Option<Region>) {
    let UploadTarget { image, base } = target;
    let mip_level = base.mips.start + level;
    if image.kind == vk::ImageType::TYPE_3D {
        let extent = image.extent.map(|n| (n >> mip_level).max(1));
        (
            ViewInfo {
                kind: vk::ImageViewType::TYPE_3D,
                mips: mip_level..mip_level + 1,
                layers: 0..1,
                aspect: image.aspect(),
                components: vk::ComponentMapping::default(),
            },
            Some(([0, 0, layer], [extent[0], extent[1], 1], 0)),
        )
    } else {
        let layer = base.layers.start + layer;
        (
            ViewInfo {
                kind: vk::ImageViewType::TYPE_2D,
                mips: mip_level..mip_level + 1,
                layers: layer..layer + 1,
                aspect: image.aspect(),
                components: vk::ComponentMapping::default(),
            },
            None,
        )
    }
}

/// Prepares upload planes for every level and layer of `guest` into `target`. ASTC
/// conversion follows `converter`. With `store`, a result the conversion cache holds for the
/// same input is used, and cacheable results are stored there.
pub(crate) fn upload(
    device: &Device,
    target: UploadTarget<'_>,
    (layout, conversion, converter): (&TextureLayout, Conversion, AstcConverter),
    guest: &[u8],
    multisample: bool,
    mut store: Option<(&ThreadedRenderer, &mut ConversionCache)>,
) -> Result<TextureUpload, TextureCacheError> {
    let key = if multisample || store.is_none() {
        None
    } else {
        ConversionKey::new(layout, conversion, target.image.format, guest)
    };
    if let Some(key) = key
        && let Some((_, conversions)) = &mut store
        && let Some(converted) = conversions.get(key)
    {
        return stored_upload(target, layout, converted);
    }
    let e = extent(layout);
    let source = LevelSource::new(conversion, e, || {
        let linear = upload_bytes(layout.host_size(), |linear| {
            Ok(layout.linearize(guest, linear)?)
        })?;
        if let Some(gpu) = gpu_astc::GpuAstc::select(conversion, converter, multisample) {
            let output = key
                .zip(store.as_mut())
                .map(|(key, (renderer, conversions))| (key, *renderer, &mut **conversions));
            if let Some(upload) = gpu.upload(device, target, layout, &linear, output)? {
                return Ok(ControlFlow::Break(upload));
            }
        }
        Ok(ControlFlow::Continue(linear))
    })?;
    let source = match source {
        ControlFlow::Continue(source) => source,
        ControlFlow::Break(upload) => return Ok(upload),
    };
    let d = layout.descriptor();
    let mut upload = TextureUpload::default();
    upload.planes.try_reserve_exact(
        d.levels as usize
            * if matches!(conversion, Conversion::DepthStencil(_)) {
                2
            } else {
                1
            },
    )?;
    let mut converted_offset = 0usize;
    for (level, mip) in (0u32..).zip(layout.mips()) {
        let slices = (mip.depth as usize)
            .checked_mul(d.layers as usize)
            .ok_or(TextureCacheError::HostLimit)?;
        let rows = Rows::new(conversion, d, (mip, level), slices)?;
        let extent = TextureExtent {
            width: (e.width >> level).max(1),
            height: (e.height >> level).max(1),
            depth: mip.depth,
            levels: 1,
            layers: e.layers,
        };
        let bytes = source.level(rows, extent, (mip.host_offset, converted_offset), |host| {
            layout.linearize_level(level, guest, host)
        })?;
        let plane = level_view(target, d.layers, level);
        push_plane(&mut upload, plane, bytes, None, conversion)?;
        converted_offset += rows.converted_len();
    }
    if multisample {
        crate::texture_multisample::adapt_1x_upload(
            &mut upload,
            target.image,
            layout,
            d.layers,
            conversion,
        )?;
    }
    if let Some(key) = key
        && let Some((_, conversions)) = store
    {
        store_host(conversions, key, &upload)?;
    }
    Ok(upload)
}

/// Keeps the host bytes of `upload`'s planes, one per level, under `key`.
fn store_host(
    conversions: &mut ConversionCache,
    key: ConversionKey,
    upload: &TextureUpload,
) -> Result<(), TextureCacheError> {
    let mut levels = Vec::new();
    levels.try_reserve_exact(upload.planes.len())?;
    for plane in &upload.planes {
        match &plane.data {
            PlaneData::Host {
                bytes,
                region: None,
            } => levels.push(bytes.clone()),
            _ => return Ok(()),
        }
    }
    conversions.insert(key, Converted::Host(levels));
    Ok(())
}

/// The upload of `converted`, a stored result of the same input, into the
/// levels of `target`.
fn stored_upload(
    target: UploadTarget<'_>,
    layout: &TextureLayout,
    converted: &Converted,
) -> Result<TextureUpload, TextureCacheError> {
    let layers = layout.descriptor().layers;
    let mut upload = TextureUpload::default();
    upload.planes.try_reserve_exact(converted.level_count())?;
    for level in 0..converted.level_count() {
        upload.planes.push(UploadPlane {
            target: level_view(target, layers, level as u32),
            data: converted.level(level),
        });
    }
    Ok(upload)
}

/// Prepares an upload for one layer of one level of `view`, or one depth
/// slice of a 3D texture, at `(layer, level)`. The guest data starts at
/// texture byte `guest_offset`; `converter` selects the ASTC conversion path.
pub(crate) fn upload_slice(
    device: &Device,
    target: UploadTarget<'_>,
    (layout, conversion, converter): (&TextureLayout, Conversion, AstcConverter),
    (layer, level): (u32, u32),
    (guest_offset, guest): (usize, &[u8]),
    multisample: bool,
) -> Result<TextureUpload, TextureCacheError> {
    let d = layout.descriptor();
    let mip = layout
        .mips()
        .get(level as usize)
        .ok_or(TextureCacheError::Unsupported("texture slice level"))?;
    let volume = target.image.kind == vk::ImageType::TYPE_3D;
    let (layer_index, z) = if volume { (0, layer) } else { (layer, 0) };
    let (plane, region) = slice_target(target, layer, level);
    let e = TextureExtent {
        width: (d.width >> level).max(1),
        height: (d.height >> level).max(1),
        depth: 1,
        levels: 1,
        layers: 1,
    };
    let linearize =
        |host: &mut [u8]| layout.linearize_slice(level, layer_index, z, guest_offset, guest, host);
    let source = LevelSource::new(conversion, e, || {
        let linear = upload_bytes(mip.host_slice_stride, |linear| Ok(linearize(linear)?))?;
        if let Some(gpu) = gpu_astc::GpuAstc::select(conversion, converter, multisample) {
            let offset = region.map_or([0; 3], |(offset, _, _)| offset);
            let slice = (plane.clone(), offset);
            if let Some(upload) = gpu.upload_slice(device, target, layout, level, slice, &linear)? {
                return Ok(ControlFlow::Break(upload));
            }
        }
        Ok(ControlFlow::Continue(linear))
    })?;
    let source = match source {
        ControlFlow::Continue(source) => source,
        ControlFlow::Break(upload) => return Ok(upload),
    };
    let rows = Rows::new(conversion, d, (mip, level), 1)?;
    let bytes = source.level(rows, e, (0, 0), linearize)?;
    let mut upload = TextureUpload::default();
    upload.planes.try_reserve_exact(2)?;
    push_plane(&mut upload, plane, bytes, region, conversion)?;
    if multisample {
        crate::texture_multisample::adapt_1x_upload(
            &mut upload,
            target.image,
            layout,
            1,
            conversion,
        )?;
    }
    Ok(upload)
}

/// Prepares the upload of `region` of `image`, whose blocks `blocks` holds
/// row by row with no padding, slice after slice, as `conversion` asks: as they are,
/// split into depth and stencil, or from ASTC on the GPU when `converter`
/// selects it, in strips within the device's limits, otherwise on the CPU.
/// ASTC converts slice by slice. Regions start at blocks of the host format,
/// which GOB columns and rows align to for every ASTC footprint and BC7, and
/// end at them or at the level's edge.
pub(crate) fn upload_region(
    device: &Device,
    image: &ImageInfo,
    (conversion, converter): (Conversion, AstcConverter),
    region: jinnxd_texture::TexelRegion,
    blocks: UploadBytes,
) -> Result<TextureUpload, TextureCacheError> {
    let mut upload = TextureUpload::default();
    let (format, recompress) = match conversion {
        Conversion::Direct | Conversion::DepthStencil(_) => {
            let (info, offset, extent) = region_target(image, region);
            upload.planes.try_reserve_exact(2)?;
            let region = Some((offset, extent, 0));
            push_plane(&mut upload, info, blocks, region, conversion)?;
            return Ok(upload);
        }
        Conversion::Astc(format) => (format, false),
        Conversion::AstcBc7(format) => (format, true),
        _ => {
            return Err(TextureCacheError::Unsupported(
                "conversion of a texture region",
            ));
        }
    };
    // Each slice converts on its own.
    let count = region.extent[2];
    let slice_bytes = blocks.len() / count.max(1) as usize;
    let rectangle = [region.extent[0], region.extent[1]];
    let single = |index: u32| jinnxd_texture::TexelRegion {
        offset: [region.offset[0], region.offset[1], region.offset[2] + index],
        extent: [rectangle[0], rectangle[1], 1],
        ..region
    };
    if let Some(gpu) = gpu_astc::GpuAstc::select(conversion, converter, false) {
        let mut converted = true;
        for index in 0..count {
            let (info, offset, _) = region_target(image, single(index));
            let blocks = (&blocks, index as usize * slice_bytes);
            converted &= gpu
                .upload_region(device, &mut upload, info, (offset, rectangle), blocks)?
                .is_some();
            if !converted {
                upload.planes.clear();
                break;
            }
        }
        if converted {
            return Ok(upload);
        }
    }
    let e = TextureExtent {
        width: region.extent[0],
        height: region.extent[1],
        depth: 1,
        levels: 1,
        layers: 1,
    };
    for (index, image_blocks) in (0..count).zip(blocks.chunks_exact(slice_bytes)) {
        let texels = format.decode(e, image_blocks)?.0;
        let bytes: UploadBytes = match recompress {
            true => jinnxd_texture::encode_bc7(e, &texels)?.into(),
            false => texels.into(),
        };
        let (info, offset, extent) = region_target(image, single(index));
        push_plane(
            &mut upload,
            info,
            bytes,
            Some((offset, extent, 0)),
            conversion,
        )?;
    }
    Ok(upload)
}

/// Conversion passes for the tightly packed ASTC blocks of one GPU-to-GPU rectangle.
pub(crate) fn aligned_block_strips(
    device: &Device,
    conversion: Conversion,
    offset: [u32; 3],
    extent: [u32; 2],
) -> Option<Vec<(jinnxd_vulkan::graphics::AstcPlane, u32)>> {
    gpu_astc::GpuAstc::select(conversion, AstcConverter::Gpu, false)
        .and_then(|gpu| gpu.strips(device, offset, extent))
}

/// Writes into `region` of `image`, of depth 1, the `blocks` (columns, rows)
/// of guest blocks a GPU command wrote into the view `source`, one block per texel of
/// the block's size from `source_offset`, as `conversion` asks, on the
/// device: a size-compatible copy, or a conversion from ASTC in compute
/// passes. False when the region does not split into strips of whole block
/// rows within the device's limits, or when its blocks may start or end
/// inside a BC7 block, for a footprint that is not a multiple of four.
pub(crate) fn write_blocks(
    renderer: &ThreadedRenderer,
    (image, conversion): (&Texture, Conversion),
    (region, blocks): (jinnxd_texture::TexelRegion, [u32; 2]),
    (source, source_offset): (jinnxd_vulkan::gal::TextureViewId, [u32; 2]),
) -> Result<bool, TextureCacheError> {
    let gpu = match conversion {
        Conversion::Direct => None,
        // The blocks exist only on the device, so they convert there
        // whatever the converter setting; while conversions cannot run, the
        // render thread reads them back and converts them on the CPU.
        Conversion::Astc(_) | Conversion::AstcBc7(_) => {
            let (_, offset, _) = region_target(&image.info().image, region);
            match gpu_astc::GpuAstc::select(conversion, AstcConverter::Gpu, false)
                .filter(|gpu| gpu.aligns_every_block())
                .and_then(|gpu| {
                    let rectangle = [region.extent[0], region.extent[1]];
                    gpu.strips(renderer.device(), offset, rectangle)
                }) {
                Some(strips) => Some(strips),
                None => return Ok(false),
            }
        }
        _ => return Ok(false),
    };
    let (view, z) = region_view(renderer, image, region)?;
    let [x, y] = source_offset;
    match gpu {
        None => renderer.pipeline().copy_texture_region(
            source,
            view.id(),
            [x, y, 0],
            [region.offset[0], region.offset[1], z],
            [blocks[0], blocks[1], 1],
        )?,
        Some(strips) => {
            for (plane, first_row) in strips {
                renderer.convert_astc_texture_from(
                    view.id(),
                    (source, [x, y + first_row, 0]),
                    plane,
                )?;
            }
        }
    }
    Ok(true)
}

/// Prepares an upload of zeros into `region` of `image`, whose host format
/// `conversion` gives: zero texels, or zero BC7 blocks, which read as zero.
pub(crate) fn clear_region(
    image: &ImageInfo,
    conversion: Conversion,
    region: jinnxd_texture::TexelRegion,
) -> Result<TextureUpload, TextureCacheError> {
    let [width, height, depth] = region.extent.map(|n| n as usize);
    let slice_bytes = match conversion {
        Conversion::Direct => {
            let [block_width, block_height, bytes] = image.transfer_block(image.aspect())?;
            width.div_ceil(block_width as usize)
                * height.div_ceil(block_height as usize)
                * bytes as usize
        }
        Conversion::DepthStencil(mode) => {
            width
                * height
                * if mode == jinnxd_vulkan::graphics::PlanarGuestMode::Z32S8 {
                    8
                } else {
                    4
                }
        }
        Conversion::Astc(_) => width * height * 4,
        Conversion::AstcBc7(_) => width.div_ceil(4) * height.div_ceil(4) * 16,
        _ => {
            return Err(TextureCacheError::Unsupported(
                "conversion of a texture region",
            ));
        }
    };
    let (target, offset, extent) = region_target(image, region);
    let mut upload = TextureUpload::default();
    push_plane(
        &mut upload,
        target,
        upload_bytes(slice_bytes * depth, |_| Ok(()))?,
        Some((offset, extent, 0)),
        conversion,
    )?;
    Ok(upload)
}

/// A view of the layer and level of `region` of `image`, and the region's Z
/// offset in it: the level's volume for a 3D image, the layer otherwise.
fn region_view(
    renderer: &ThreadedRenderer,
    image: &Texture,
    region: jinnxd_texture::TexelRegion,
) -> Result<(TextureView, u32), TextureCacheError> {
    let (info, offset, _) = region_target(&image.info().image, region);
    Ok((
        renderer.create_texture_view(image.clone(), info)?,
        offset[2],
    ))
}
/// The view an upload of `region` of `image` writes, and the upload's offset
/// and extent in it: the level's volume for a 3D image, which has one layer,
/// and the region's layer otherwise.
pub(crate) fn region_target(
    image: &ImageInfo,
    region: jinnxd_texture::TexelRegion,
) -> (ViewInfo, [u32; 3], [u32; 3]) {
    let (kind, layers) = if image.kind == vk::ImageType::TYPE_3D {
        (vk::ImageViewType::TYPE_3D, 0..1)
    } else {
        (vk::ImageViewType::TYPE_2D, region.layer..region.layer + 1)
    };
    let info = ViewInfo {
        kind,
        mips: region.level..region.level + 1,
        layers,
        aspect: image.aspect(),
        components: vk::ComponentMapping::default(),
    };
    (info, region.offset, region.extent)
}

#[cfg(test)]
mod tests;
