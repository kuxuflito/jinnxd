//! Clears of the bound targets inside the rendering instance, within the first scissor and
//! under the current render condition. The instance covers the layers that every bound view has;
//! a target with more layers clears through the helpers, one layer at a time, since a clear
//! reaches each layer of its own target.
use super::{Recorder, TargetSet};
use crate::{Result, gal::DepthStencilValues};
use ash::vk;

impl Recorder {
    /// Clears every component of color target `slot` to `value`, whose bits the target's
    /// format interprets. A slot without a target clears nothing.
    pub(super) fn clear_color(&mut self, slot: u32, value: vk::ClearColorValue) -> Result<()> {
        let Some(Some(view)) = self.targets.colors.get(slot as usize) else {
            return Ok(());
        };
        if view.range.layer_count > self.targets.layers {
            return self.clear_target_color_masked(slot, value, vk::ColorComponentFlags::RGBA);
        }
        self.clear(vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment: slot,
            clear_value: vk::ClearValue { color: value },
        })
    }
    /// Clears the depth target's depth to `depth` and its whole stencil to `stencil`, each when
    /// given and the target has the aspect.
    pub(super) fn clear_depth_stencil(
        &mut self,
        depth: Option<f32>,
        stencil: Option<u32>,
    ) -> Result<()> {
        let Some(view) = &self.targets.depth else {
            return Ok(());
        };
        let mut aspects = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            aspects |= vk::ImageAspectFlags::DEPTH;
        }
        if stencil.is_some() {
            aspects |= vk::ImageAspectFlags::STENCIL;
        }
        aspects &= view.range.aspect_mask;
        if aspects.is_empty() {
            return Ok(());
        }
        if view.range.layer_count > self.targets.layers {
            return self.clear_target_depth_stencil_masked(DepthStencilValues {
                depth: depth.unwrap_or(0.0),
                depth_mask: depth.is_some(),
                stencil: stencil.unwrap_or(0),
                stencil_mask: if stencil.is_some() { 0xff } else { 0 },
            });
        }
        self.clear(vk::ClearAttachment {
            aspect_mask: aspects,
            color_attachment: 0,
            clear_value: vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: depth.unwrap_or(0.0),
                    stencil: stencil.unwrap_or(0),
                },
            },
        })
    }
    fn clear(&mut self, attachment: vk::ClearAttachment) -> Result<()> {
        if self
            .reports
            .as_ref()
            .is_some_and(super::reports::Reports::skips)
        {
            return Ok(());
        }
        let Some(rect) = self.clear_rect() else {
            return Ok(());
        };
        if !self.targets.rendering
            && self
                .reports
                .as_ref()
                .is_none_or(|reports| reports.predicate().is_none())
            && rect.rect.offset.x == 0
            && rect.rect.offset.y == 0
            && rect.rect.extent.width == self.targets.extent[0]
            && rect.rect.extent.height == self.targets.extent[1]
        {
            if attachment.aspect_mask.contains(vk::ImageAspectFlags::COLOR) {
                let slot = attachment.color_attachment as usize;
                if slot < super::draw::MAX_TARGETS {
                    // SAFETY: `attachment` was constructed with `ClearValue::color` for `COLOR`.
                    self.targets.clear_colors[slot] = Some(unsafe { attachment.clear_value.color });
                    return Ok(());
                }
            } else {
                // SAFETY: `attachment` was constructed with `ClearValue::depth_stencil`.
                let ds = unsafe { attachment.clear_value.depth_stencil };
                if attachment.aspect_mask.contains(vk::ImageAspectFlags::DEPTH) {
                    self.targets.clear_depth = Some(ds.depth);
                }
                if attachment
                    .aspect_mask
                    .contains(vk::ImageAspectFlags::STENCIL)
                {
                    self.targets.clear_stencil = Some(ds.stencil);
                }
                return Ok(());
            }
        }
        if !self.targets.rendering {
            self.make_segment_room()?;
        }
        let command = self.command()?;
        if !self.targets.rendering {
            self.end_writes_for_graphics(command);
            self.keep_targets();
            self.begin_rendering(command)?;
        }
        self.run.targets_written(
            if attachment.aspect_mask.contains(vk::ImageAspectFlags::COLOR) {
                TargetSet::color(attachment.color_attachment as usize)
            } else {
                TargetSet::DEPTH
            },
        );
        // SAFETY: Inside the part's rendering instance, whose attachments include the
        // cleared one; the rectangle lies in the render area.
        unsafe {
            if let Some(reports) = &mut self.reports {
                reports.select(&self.device, command);
            }
            self.device
                .raw
                .cmd_clear_attachments(command, &[attachment], &[rect]);
        }
        Ok(())
    }
    /// The first scissor clipped to the render area, or none when that is empty.
    pub(super) fn clear_rect(&self) -> Option<vk::ClearRect> {
        let rect = clear_area(self.targets.extent, self.state.scissors.first().copied())?;
        Some(vk::ClearRect {
            rect,
            base_array_layer: 0,
            layer_count: self.targets.layers,
        })
    }
}

/// The texels a bound-target clear reaches within the first scissor and render area.
pub fn clear_area([width, height]: [u32; 2], scissor: Option<vk::Rect2D>) -> Option<vk::Rect2D> {
    let scissor = scissor.unwrap_or(vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D { width, height },
    });
    let x = scissor.offset.x.clamp(0, width as i32);
    let y = scissor.offset.y.clamp(0, height as i32);
    let rect = vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D {
            width: scissor.extent.width.min(width - x as u32),
            height: scissor.extent.height.min(height - y as u32),
        },
    };
    (rect.extent.width != 0 && rect.extent.height != 0).then_some(rect)
}
