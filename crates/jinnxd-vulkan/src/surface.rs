use crate::{Error, Result};
use ash::vk;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Selection {
    pub(crate) extent: vk::Extent2D,
    pub(crate) format: vk::SurfaceFormatKHR,
    pub(crate) present_mode: vk::PresentModeKHR,
    pub(crate) count: u32,
    pub(crate) alpha: vk::CompositeAlphaFlagsKHR,
    pub(crate) transform: vk::SurfaceTransformFlagsKHR,
    pub(crate) usage: vk::ImageUsageFlags,
}

/// Select only advertised format/colorspace pairs and usable composition paths.
/// `vsync` selects bounded versus unbounded presentation modes.
pub(crate) fn select_with_color_space(
    caps: &vk::SurfaceCapabilitiesKHR,
    formats: &[vk::SurfaceFormatKHR],
    modes: &[vk::PresentModeKHR],
    size: [u32; 2],
    vsync: bool,
    color_space_passthrough: bool,
) -> Result<Option<Selection>> {
    if size.contains(&0) {
        return Ok(None);
    }
    let extent = if caps.current_extent.width == u32::MAX {
        vk::Extent2D {
            width: size[0].clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: size[1].clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    } else {
        caps.current_extent
    };
    if extent.width == 0 || extent.height == 0 {
        return Ok(None);
    }
    let unrestricted = formats.len() == 1
        && formats[0].format == vk::Format::UNDEFINED
        && formats[0].color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR;
    let advertised = |format, color_space| {
        formats
            .iter()
            .find(|v| v.format == format && v.color_space == color_space)
            .copied()
    };
    let preferred = if unrestricted {
        Some(vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        })
    } else {
        if color_space_passthrough {
            advertised(
                vk::Format::B8G8R8A8_UNORM,
                vk::ColorSpaceKHR::PASS_THROUGH_EXT,
            )
        } else {
            None
        }
        .or_else(|| {
            advertised(
                vk::Format::B8G8R8A8_UNORM,
                vk::ColorSpaceKHR::SRGB_NONLINEAR,
            )
        })
    };
    let format = preferred
        .or_else(|| {
            [
                vk::Format::B8G8R8A8_SRGB,
                vk::Format::R8G8B8A8_SRGB,
                vk::Format::B8G8R8A8_UNORM,
                vk::Format::R8G8B8A8_UNORM,
            ]
            .into_iter()
            .find_map(|format| advertised(format, vk::ColorSpaceKHR::SRGB_NONLINEAR))
        })
        .ok_or(Error::Unsupported("8-bit sRGB or UNORM surface format"))?;
    if !caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
    {
        return Err(Error::Unsupported("surface color attachment"));
    }
    let alpha = [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
    ]
    .into_iter()
    .find(|f| caps.supported_composite_alpha.contains(*f))
    .ok_or(Error::Unsupported("surface composite alpha"))?;
    let present_mode = if !vsync && modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
        vk::PresentModeKHR::IMMEDIATE
    } else if modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else if modes.contains(&vk::PresentModeKHR::FIFO) {
        vk::PresentModeKHR::FIFO
    } else {
        return Err(Error::Unsupported("surface present mode"));
    };
    let mut count = caps.min_image_count.saturating_add(1);
    if caps.max_image_count != 0 {
        count = count.min(caps.max_image_count);
    }
    Ok(Some(Selection {
        extent,
        format,
        present_mode,
        count,
        alpha,
        transform: caps.current_transform,
        usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
            | (caps.supported_usage_flags & vk::ImageUsageFlags::TRANSFER_SRC),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn caps() -> vk::SurfaceCapabilitiesKHR {
        vk::SurfaceCapabilitiesKHR::default()
            .min_image_count(3)
            .max_image_count(3)
            .current_extent(vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            })
            .min_image_extent(vk::Extent2D {
                width: 64,
                height: 64,
            })
            .max_image_extent(vk::Extent2D {
                width: 1920,
                height: 1080,
            })
            .supported_usage_flags(
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .supported_composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .current_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
    }
    fn formats() -> [vk::SurfaceFormatKHR; 1] {
        [vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }]
    }
    #[test]
    fn respects_image_limits_extent_and_present_mode_fallback() {
        let s = select_with_color_space(
            &caps(),
            &formats(),
            &[vk::PresentModeKHR::FIFO],
            [4000, 10],
            false,
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            s.extent,
            vk::Extent2D {
                width: 1920,
                height: 64
            }
        );
        assert_eq!(s.count, 3);
        assert_eq!(s.present_mode, vk::PresentModeKHR::FIFO);
        assert!(s.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC));
        let mut c = caps();
        c.current_extent = vk::Extent2D {
            width: 256,
            height: 256,
        };
        assert_eq!(
            select_with_color_space(
                &c,
                &formats(),
                &[vk::PresentModeKHR::FIFO],
                [100, 100],
                true,
                false
            )
            .unwrap()
            .unwrap()
            .extent,
            c.current_extent
        );
    }
    #[test]
    fn present_modes_follow_bounded_and_unbounded_priorities() {
        for (modes, bounded, unbounded) in [
            (
                vec![vk::PresentModeKHR::FIFO],
                vk::PresentModeKHR::FIFO,
                vk::PresentModeKHR::FIFO,
            ),
            (
                vec![vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX],
                vk::PresentModeKHR::MAILBOX,
                vk::PresentModeKHR::MAILBOX,
            ),
            (
                vec![vk::PresentModeKHR::FIFO, vk::PresentModeKHR::IMMEDIATE],
                vk::PresentModeKHR::FIFO,
                vk::PresentModeKHR::IMMEDIATE,
            ),
            (
                vec![
                    vk::PresentModeKHR::FIFO,
                    vk::PresentModeKHR::MAILBOX,
                    vk::PresentModeKHR::IMMEDIATE,
                ],
                vk::PresentModeKHR::MAILBOX,
                vk::PresentModeKHR::IMMEDIATE,
            ),
        ] {
            for (vsync, expected) in [(true, bounded), (false, unbounded)] {
                let selection =
                    select_with_color_space(&caps(), &formats(), &modes, [640, 480], vsync, false)
                        .unwrap()
                        .unwrap();
                assert_eq!(
                    selection.present_mode, expected,
                    "vsync={vsync}, modes={modes:?}"
                );
            }
        }
    }
    #[test]
    fn passthrough_selection_requires_advertised_pair() {
        let srgb = vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let pass = vk::SurfaceFormatKHR {
            color_space: vk::ColorSpaceKHR::PASS_THROUGH_EXT,
            ..srgb
        };
        let c = caps();
        let offers = [formats()[0], pass, srgb];
        for (enabled, expected) in [(true, pass), (false, srgb)] {
            let selected = select_with_color_space(
                &c,
                &offers,
                &[vk::PresentModeKHR::FIFO],
                [640, 480],
                true,
                enabled,
            )
            .unwrap()
            .unwrap();
            assert_eq!(selected.format, expected);
        }
        let fallback = select_with_color_space(
            &c,
            &[srgb],
            &[vk::PresentModeKHR::FIFO],
            [640, 480],
            true,
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(fallback.format, srgb);
        // A different format/colorspace pair does not grant B8 passthrough.
        let other = vk::SurfaceFormatKHR {
            format: vk::Format::R8G8B8A8_UNORM,
            ..pass
        };
        assert_eq!(
            select_with_color_space(
                &c,
                &[other, srgb],
                &[vk::PresentModeKHR::FIFO],
                [640, 480],
                true,
                true
            )
            .unwrap()
            .unwrap()
            .format,
            srgb
        );
        assert!(
            select_with_color_space(
                &caps(),
                &[pass],
                &[vk::PresentModeKHR::FIFO],
                [640, 480],
                true,
                false
            )
            .is_err()
        );
    }
    #[test]
    fn composite_alpha_prefers_premultiplication_before_inherit() {
        let mut c = caps();
        c.supported_composite_alpha =
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED | vk::CompositeAlphaFlagsKHR::INHERIT;
        assert_eq!(
            select_with_color_space(
                &c,
                &formats(),
                &[vk::PresentModeKHR::FIFO],
                [640, 480],
                true,
                false
            )
            .unwrap()
            .unwrap()
            .alpha,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
        );
    }
    #[test]
    fn minimized_window_never_creates_zero_size_swapchain() {
        assert!(
            select_with_color_space(
                &caps(),
                &formats(),
                &[vk::PresentModeKHR::FIFO],
                [0, 600],
                true,
                false
            )
            .unwrap()
            .is_none()
        );
    }
    #[test]
    fn unrestricted_surface_format_uses_bgra_unorm_format() {
        let formats = [vk::SurfaceFormatKHR {
            format: vk::Format::UNDEFINED,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }];
        let selection = select_with_color_space(
            &caps(),
            &formats,
            &[vk::PresentModeKHR::FIFO],
            [640, 480],
            true,
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(selection.format.format, vk::Format::B8G8R8A8_UNORM);
        let c = caps();
        let selected = select_with_color_space(
            &c,
            &formats,
            &[vk::PresentModeKHR::FIFO],
            [640, 480],
            true,
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(selected.format.format, vk::Format::B8G8R8A8_UNORM);
        assert_eq!(
            selected.format.color_space,
            vk::ColorSpaceKHR::SRGB_NONLINEAR
        );
    }
    #[test]
    fn refuses_surfaces_that_cannot_render_the_compositor() {
        let mut c = caps();
        c.supported_usage_flags = vk::ImageUsageFlags::TRANSFER_DST;
        assert!(
            select_with_color_space(
                &c,
                &formats(),
                &[vk::PresentModeKHR::FIFO],
                [800, 600],
                true,
                false
            )
            .is_err()
        );
        assert!(
            select_with_color_space(
                &caps(),
                &[],
                &[vk::PresentModeKHR::FIFO],
                [800, 600],
                true,
                false
            )
            .is_err()
        );
    }
}
