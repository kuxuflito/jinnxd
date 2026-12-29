//! Texture copies and blits selected from the formats, regions and sample counts.
use super::{
    HelperCommands, HelperSubmissions, ImageHelper, ImageHelperKind, ImageView, RenderCommand,
    ViewInfo, image_ops::record_aspect_blits,
};
use crate::Result;
use ash::vk;
use std::sync::Arc;

/// Copy regions and filter, with guest sample counts and formats for the
/// input and destination textures.
#[derive(Clone, Copy)]
pub(crate) struct CopyToRegions {
    pub(crate) source: [[i32; 2]; 2],
    pub(crate) destination: [[i32; 2]; 2],
    pub(crate) linear: bool,
    pub(crate) samples: [u32; 2],
    pub(crate) formats: [crate::Format; 2],
}

/// The corners of the rectangle `[x, y, width, height]`, when they are in the coordinate
/// range of a copy region.
pub fn rect_corners([x, y, width, height]: [u32; 4]) -> Option<[[i32; 2]; 2]> {
    let corner = |start: u32, extent: u32| {
        Some([
            i32::try_from(start).ok()?,
            i32::try_from(start.checked_add(extent)?).ok()?,
        ])
    };
    let [x0, x1] = corner(x, width)?;
    let [y0, y1] = corner(y, height)?;
    Some([[x0, y0], [x1, y1]])
}

pub(crate) enum NativeCopy {
    AliasedBlit {
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        regions: CopyToRegions,
    },
    Copy {
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
    },
    ResolveDepthStencil {
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
    },
    Blit {
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        regions: CopyToRegions,
    },
}
impl NativeCopy {
    pub(crate) fn record(self, commands: &mut impl NativeCopyCommands) -> Result<()> {
        let command = match self {
            Self::AliasedBlit {
                source,
                destination,
                regions,
            } => {
                return commands.aliased_blit(source, destination, regions);
            }
            Self::Copy {
                source,
                destination,
            } => RenderCommand::CopyImage {
                source,
                destination,
            },
            Self::ResolveDepthStencil {
                source,
                destination,
            } => RenderCommand::ResolveDepthStencil {
                source,
                destination,
            },
            Self::Blit {
                source,
                destination,
                regions,
            } => RenderCommand::BlitImage {
                source,
                destination,
                source_region: regions.source,
                destination_region: regions.destination,
                linear: regions.linear,
            },
        };
        commands.record(command)
    }
}

/// Native copies keep the caller's main or background creation owner.
pub(crate) trait NativeCopyCommands: HelperCommands {
    fn aliased_blit(
        &mut self,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        regions: CopyToRegions,
    ) -> Result<()>;
}

/// A selected shader blit owns exactly the views the copy consumes.
pub(crate) struct ShaderBlit {
    source: Arc<ImageView>,
    destination: Arc<ImageView>,
    regions: CopyToRegions,
}
impl ShaderBlit {
    pub(crate) fn new(
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        regions: CopyToRegions,
    ) -> Self {
        Self {
            source,
            destination,
            regions,
        }
    }
    pub(crate) fn record<'a>(
        self,
        commands: &mut impl HelperSubmissions,
        helper: impl Fn(ImageHelperKind) -> Result<&'a ImageHelper>,
    ) -> Result<()> {
        helper_blit(
            commands,
            self.source,
            self.destination,
            self.regions,
            helper,
        )
    }
}

/// The native or shader-blit operation selected without a command list or a
/// second selection pass on a different owner.
pub(crate) trait CopyToTarget {
    fn native(&mut self, command: NativeCopy) -> Result<()>;
    fn shader(&mut self, operation: ShaderBlit) -> Result<()>;
}
trait ResolveCopyTarget: CopyToTarget {
    fn resolve_console(
        &mut self,
        source: Arc<ImageView>,
        destination: Arc<ImageView>,
        samples: vk::SampleCountFlags,
    ) -> Result<()>;
}

pub(crate) fn copy_to<'a>(
    commands: &mut (impl HelperSubmissions + NativeCopyCommands),
    source: Arc<ImageView>,
    destination: Arc<ImageView>,
    regions: CopyToRegions,
    helper: impl Fn(ImageHelperKind) -> Result<&'a ImageHelper>,
) -> Result<()> {
    struct Target<'a, C, H> {
        commands: &'a mut C,
        helper: H,
    }
    impl<
        'a,
        C: HelperSubmissions + NativeCopyCommands,
        H: Fn(ImageHelperKind) -> Result<&'a ImageHelper>,
    > CopyToTarget for Target<'_, C, H>
    {
        fn native(&mut self, command: NativeCopy) -> Result<()> {
            command.record(self.commands)
        }
        fn shader(&mut self, operation: ShaderBlit) -> Result<()> {
            operation.record(self.commands, &self.helper)
        }
    }
    impl<
        'a,
        C: HelperSubmissions + NativeCopyCommands,
        H: Fn(ImageHelperKind) -> Result<&'a ImageHelper>,
    > ResolveCopyTarget for Target<'_, C, H>
    {
        fn resolve_console(
            &mut self,
            source: Arc<ImageView>,
            destination: Arc<ImageView>,
            samples: vk::SampleCountFlags,
        ) -> Result<()> {
            (self.helper)(ImageHelperKind::ColorResolveConsole)?.resolve_console(
                self.commands,
                source,
                destination,
                samples,
            )
        }
    }
    select_copy(
        &mut Target { commands, helper },
        source,
        destination,
        regions,
        whole_copy,
    )
}

/// Selects a native copy, resolve or blit, or a shader operation.
pub(crate) fn copy_flush_to(
    target: &mut impl CopyToTarget,
    source: Arc<ImageView>,
    destination: Arc<ImageView>,
    regions: CopyToRegions,
) -> Result<()> {
    select_copy(
        target,
        source,
        destination,
        regions,
        |target, source, destination, _| {
            target.native(NativeCopy::Copy {
                source,
                destination,
            })
        },
    )
}
fn select_copy<T: CopyToTarget>(
    target: &mut T,
    source: Arc<ImageView>,
    destination: Arc<ImageView>,
    regions: CopyToRegions,
    whole_copy: impl FnOnce(&mut T, Arc<ImageView>, Arc<ImageView>, [u32; 2]) -> Result<()>,
) -> Result<()> {
    let storage = source.format() == source.image.info.format
        && destination.format() == destination.image.info.format;
    if storage {
        let [width, height, _] = source.extent();
        let [other_width, other_height, _] = destination.extent();
        let whole = [[0, 0], [width as i32, height as i32]];
        if regions.source == whole
            && regions.destination == whole
            && [width, height] == [other_width, other_height]
            && source.format() == destination.format()
        {
            return whole_copy(target, source, destination, regions.samples);
        }
        let formats = source.image.device().formats();
        if formats.optimal(vk::FormatFeatureFlags::BLIT_SRC, &regions.formats[..1])
            && formats.optimal(vk::FormatFeatureFlags::BLIT_DST, &regions.formats[1..])
        {
            return target.native(NativeCopy::Blit {
                source,
                destination,
                regions,
            });
        }
    }
    if matches!(
        source.image.device().capabilities().vendor,
        crate::Vendor::Nvidia | crate::Vendor::Intel
    ) {
        let mut regions = regions;
        if destination.range.aspect_mask != vk::ImageAspectFlags::COLOR {
            regions.formats = [
                alias_color_format(regions.formats[0])?,
                alias_color_format(regions.formats[1])?,
            ];
            regions.linear = false;
        }
        return target.native(NativeCopy::AliasedBlit {
            source,
            destination,
            regions,
        });
    }
    target.shader(ShaderBlit::new(source, destination, regions))
}

fn alias_color_format(format: crate::Format) -> Result<crate::Format> {
    use crate::Format::*;
    Ok(match format {
        S8Uint => R8Unorm,
        D16Unorm => R16Unorm,
        D24UnormS8Uint | S8UintD24Unorm | X8UintD24Unorm => R8G8B8A8Unorm,
        D32Float => R32Float,
        D32FloatS8Uint => R32G32Float,
        _ => {
            return Err(crate::Error::Unsupported(
                "depth/stencil alias color format",
            ));
        }
    })
}

fn whole_copy(
    target: &mut impl ResolveCopyTarget,
    source: Arc<ImageView>,
    destination: Arc<ImageView>,
    [source_samples, destination_samples]: [u32; 2],
) -> Result<()> {
    let host_samples = source.image.info.samples;
    if source_samples > 1
        && destination_samples == 1
        && console_rounded(source.format())
        && host_samples.as_raw() == source_samples
    {
        return target.resolve_console(source, destination, host_samples);
    }
    let depth = source.range.aspect_mask != vk::ImageAspectFlags::COLOR;
    if depth
        && host_samples != vk::SampleCountFlags::TYPE_1
        && host_samples != destination.image.info.samples
    {
        return target.native(NativeCopy::ResolveDepthStencil {
            source,
            destination,
        });
    }
    target.native(NativeCopy::Copy {
        source,
        destination,
    })
}

/// Whether resolves of `format` round as the console does, through the resolve that writes
/// its destination through an unsigned storage view.
pub(crate) fn console_rounded(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8_UNORM
            | vk::Format::R8G8_UNORM
            | vk::Format::R8G8B8A8_UNORM
            | vk::Format::B8G8R8A8_UNORM
    )
}

/// Whether a whole copy of multisample `source` into a single-sample image resolves through a
/// storage view of the destination, which then needs storage usage.
pub fn resolves_through_storage(source: &ImageView) -> bool {
    source.image.info.samples != vk::SampleCountFlags::TYPE_1 && console_rounded(source.format())
}

/// Blits every selected mip and layer with color or depth/stencil shaders,
/// flushing the current command buffer before and after the helper commands.
fn helper_blit<'a>(
    commands: &mut impl HelperSubmissions,
    source: Arc<ImageView>,
    destination: Arc<ImageView>,
    regions: CopyToRegions,
    helper: impl Fn(ImageHelperKind) -> Result<&'a ImageHelper>,
) -> Result<()> {
    // Copies texel components without applying the views' swizzles.
    let identity = |view: Arc<ImageView>| -> Result<Arc<ImageView>> {
        if view.identity_components() {
            return Ok(view);
        }
        view.image.view_with_format(
            ViewInfo {
                kind: view.kind,
                aspect: view.range.aspect_mask,
                mips: view.range.base_mip_level..view.range.base_mip_level + view.range.level_count,
                layers: view.range.base_array_layer
                    ..view.range.base_array_layer + view.range.layer_count,
                components: vk::ComponentMapping::default(),
            },
            view.format(),
        )
    };
    let source = identity(source)?;
    let destination = identity(destination)?;
    let blit = |commands: &mut dyn HelperCommands, aspect| {
        helper(kind(aspect, source.image.info.samples))?.blit(
            commands,
            source.clone(),
            destination.clone(),
            regions.source,
            regions.destination,
            regions.linear && aspect == vk::ImageAspectFlags::COLOR,
        )
    };
    commands.with_helper(|commands| {
        // The destination selects color versus depth/stencil draws. Depth/stencil
        // draws use the input's available aspects; stencil requires shader export.
        let mask = source.range.aspect_mask;
        if destination.range.aspect_mask == vk::ImageAspectFlags::COLOR {
            blit(commands, vk::ImageAspectFlags::COLOR)?;
        } else if mask.contains(vk::ImageAspectFlags::STENCIL)
            && source.image.device().capabilities().shader_stencil_export
        {
            record_aspect_blits(
                commands,
                |depth| {
                    if mask.contains(vk::ImageAspectFlags::DEPTH) {
                        blit(depth, vk::ImageAspectFlags::DEPTH)?;
                    }
                    Ok(())
                },
                |stencil| blit(stencil, vk::ImageAspectFlags::STENCIL),
            )?;
        } else if mask.contains(vk::ImageAspectFlags::DEPTH) {
            blit(commands, vk::ImageAspectFlags::DEPTH)?;
        }
        Ok(())
    })
}

fn kind(aspect: vk::ImageAspectFlags, samples: vk::SampleCountFlags) -> ImageHelperKind {
    let multisampled = samples != vk::SampleCountFlags::TYPE_1;
    match (aspect, multisampled) {
        (vk::ImageAspectFlags::DEPTH, false) => ImageHelperKind::DepthBlit,
        (vk::ImageAspectFlags::DEPTH, true) => ImageHelperKind::DepthBlitMs,
        (vk::ImageAspectFlags::STENCIL, false) => ImageHelperKind::StencilBlit,
        (vk::ImageAspectFlags::STENCIL, true) => ImageHelperKind::StencilBlitMs,
        (_, false) => ImageHelperKind::ColorBlit,
        (_, true) => ImageHelperKind::ColorBlitMs,
    }
}
