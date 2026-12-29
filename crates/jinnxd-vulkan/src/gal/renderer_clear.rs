//! Render-target clears on the rendering consumer.
use super::{RenderRecorder, Renderer};
use crate::{
    gal::DepthStencilClear,
    graphics::{self, ImageHelperKind},
};
use ash::vk;
use std::sync::Arc;

/// Default clear scissor before a scissor update arrives.
pub(super) const INITIAL_CLEAR_SCISSOR: vk::Rect2D = vk::Rect2D {
    offset: vk::Offset2D { x: 0, y: 0 },
    extent: vk::Extent2D {
        width: 0xffff,
        height: 0xffff,
    },
};

impl Renderer {
    /// A full component mask clears inside the rendering; a partial mask, or a
    /// Qualcomm proprietary driver, uses the clear helper on the bound view.
    pub(super) fn clear_render_target_color(
        &mut self,
        index: u32,
        layer: u32,
        layer_count: u32,
        mask: vk::ColorComponentFlags,
        color: vk::ClearColorValue,
    ) -> crate::Result<()> {
        let Some(view) = self
            .original_color_targets()
            .iter()
            .find(|target| target.slot == index)
            .map(|target| target.view.clone())
        else {
            return Ok(());
        };
        if mask != vk::ColorComponentFlags::RGBA || self.qualcomm_proprietary() {
            let helper = self.helper(ImageHelperKind::color_clear(&view))?;
            let scissor = self.clear_rect(0, 1).rect;
            return graphics::HelperSubmissions::with_helper(self, |commands| {
                helper.clear_color(commands, view, color, mask, scissor)
            });
        }
        let attachment = vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment: index,
            clear_value: vk::ClearValue { color },
        };
        self.clear_attachment(attachment, layer, layer_count)
    }
    /// A stencil mask other than none or all, or a Qualcomm proprietary
    /// driver, uses the clear helper; otherwise the selected aspects clear
    /// inside the rendering.
    pub(super) fn clear_render_target_depth_stencil(
        &mut self,
        clear: DepthStencilClear,
    ) -> crate::Result<()> {
        let Some(view) = self.state.depth.clone() else {
            return Ok(());
        };
        let values = clear.values;
        let partial_stencil = values.stencil_mask != 0 && values.stencil_mask != 0xff;
        if partial_stencil || self.qualcomm_proprietary() {
            let helper = self.helper(ImageHelperKind::ClearDepthStencil)?;
            let scissor = self.clear_rect(0, 1).rect;
            return graphics::HelperSubmissions::with_helper(self, |commands| {
                helper.clear_depth_stencil(commands, view, values, scissor)
            });
        }
        let mut aspects = vk::ImageAspectFlags::empty();
        if values.depth_mask {
            aspects |= vk::ImageAspectFlags::DEPTH;
        }
        if values.stencil_mask != 0 {
            aspects |= vk::ImageAspectFlags::STENCIL;
        }
        aspects &= view.range.aspect_mask;
        if aspects.is_empty() {
            return Ok(());
        }
        let attachment = vk::ClearAttachment {
            aspect_mask: aspects,
            color_attachment: 0,
            clear_value: vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: values.depth,
                    stencil: values.stencil,
                },
            },
        };
        self.clear_attachment(attachment, clear.layer, clear.layer_count)
    }
    fn qualcomm_proprietary(&self) -> bool {
        self.queue
            .device()
            .capabilities()
            .quirks
            .qualcomm_proprietary
    }
    /// Clips the rectangle and layers to the render area as Vulkan requires.
    fn clear_rect(&self, layer: u32, layer_count: u32) -> vk::ClearRect {
        let scissor = self.state.clear_scissor;
        let [width, height] = self.state.extent;
        let x = scissor.offset.x.clamp(0, width as i32);
        let y = scissor.offset.y.clamp(0, height as i32);
        let end = layer.saturating_add(layer_count).min(self.state.layers);
        vk::ClearRect {
            rect: vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D {
                    width: scissor.extent.width.min(width - x as u32),
                    height: scissor.extent.height.min(height - y as u32),
                },
            },
            base_array_layer: layer.min(end),
            layer_count: end - layer.min(end),
        }
    }
    fn clear_attachment(
        &mut self,
        attachment: vk::ClearAttachment,
        layer: u32,
        layer_count: u32,
    ) -> crate::Result<()> {
        let rect = self.clear_rect(layer, layer_count);
        if rect.rect.extent.width == 0 || rect.rect.extent.height == 0 || rect.layer_count == 0 {
            return Ok(());
        }
        // A clear writes its selected attachment independently of draw masks.
        // Binding other aliases here would give them conflicting load/store uses.
        let color = (attachment.aspect_mask == vk::ImageAspectFlags::COLOR)
            .then(|| {
                self.original_color_targets()
                    .iter()
                    .find(|color| color.slot == attachment.color_attachment)
            })
            .flatten()
            .cloned();
        let colors = color.as_slice();
        let pass = graphics::RenderPassRef {
            extent: self.state.extent,
            layers: self.state.layers,
            colors,
            color_slots: color.as_ref().map_or(0, |color| color.slot as usize + 1),
            depth_stencil: (attachment.aspect_mask != vk::ImageAspectFlags::COLOR)
                .then_some(
                    self.state
                        .depth
                        .as_ref()
                        .map(|view| graphics::DepthAttachmentRef {
                            view,
                            clear_depth: None,
                            clear_stencil: None,
                        }),
                )
                .flatten(),
            draws: graphics::DrawsRef::Borrowed(&[]),
            transform_feedback: &[],
        };
        let recorder =
            RenderRecorder::open_main(&mut self.recorder, &mut self.main_queries, &mut self.queue)?;
        recorder.clear_attachments(pass, attachment, rect, &self.allocations.buffers)
    }
    fn helper(&self, kind: ImageHelperKind) -> crate::Result<Arc<graphics::ImageHelper>> {
        self.helpers.owner(kind).cloned()
    }
}
