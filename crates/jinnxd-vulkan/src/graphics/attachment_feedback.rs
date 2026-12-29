use super::{DescriptorElement, ImageView};
use crate::Device;
use ash::vk;
use std::sync::Arc;

/// `VkStructureType` of `VkAttachmentFeedbackLoopInfoEXT`, extension 528.
const ATTACHMENT_FEEDBACK_LOOP_INFO: vk::StructureType = vk::StructureType::from_raw(1_000_527_001);

/// `VkAttachmentFeedbackLoopInfoEXT` (`VK_KHR_unified_image_layouts`), which ash's headers
/// predate: chained to a `VkRenderingAttachmentInfo`, it declares that draws of the rendering
/// instance read the attachment as a texture while the image keeps the general layout.
#[repr(C)]
pub(crate) struct AttachmentFeedbackLoopInfo {
    s_type: vk::StructureType,
    p_next: *const std::ffi::c_void,
    feedback_loop_enable: vk::Bool32,
}
impl AttachmentFeedbackLoopInfo {
    pub(crate) const ENABLED: Self = Self {
        s_type: ATTACHMENT_FEEDBACK_LOOP_INFO,
        p_next: std::ptr::null(),
        feedback_loop_enable: vk::TRUE,
    };
    /// Chains the declaration to `attachment`, which must not outlive `self`.
    pub(crate) fn declare<'a>(
        &'a self,
        mut attachment: vk::RenderingAttachmentInfo<'a>,
    ) -> vk::RenderingAttachmentInfo<'a> {
        attachment.p_next = std::ptr::from_ref(self).cast();
        attachment
    }
}

/// Feedback loop aspects enabled for one draw on AMD RDNA 3.
/// Images remain in GENERAL; aspect selection does not split rendering.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AttachmentFeedback {
    color: bool,
    depth: bool,
}
impl AttachmentFeedback {
    /// Derives feedback aspects from bound-image hazards. Depth/stencil hazards
    /// only enable the depth aspect when the rendering instance's accumulated
    /// depth/stencil write state is set; color hazards enable the color aspect.
    pub fn prepare(
        device: &Device,
        draw: super::draw::DrawRef<'_>,
        hazards: super::descriptor::FeedbackHazards,
        writes_depth_stencil: bool,
    ) -> Self {
        if !device.capabilities().quirks.amd_rdna3 || draw.command.skips_recording() {
            return Self::default();
        }
        Self {
            color: hazards.color,
            depth: hazards.depth && writes_depth_stencil,
        }
    }
    /// Whether the draw arms the feedback barrier.
    pub fn active(&self) -> bool {
        self.color || self.depth
    }
    /// Aspects for vkCmdSetAttachmentFeedbackLoopEnableEXT: color, and depth
    /// with stencil. Without dynamic feedback state, the device records no
    /// enable command; shader objects provide no static feedback flags.
    pub fn enabled_aspects(&self, device: &Device) -> vk::ImageAspectFlags {
        // Nonempty aspects need the layout feature
        // (VUID-vkCmdSetAttachmentFeedbackLoopEnableEXT-attachmentFeedbackLoopLayout-08864).
        if !device.enabled_features().attachment_feedback_loop_layout {
            return vk::ImageAspectFlags::NONE;
        }
        let mut aspects = vk::ImageAspectFlags::NONE;
        if self.color {
            aspects |= vk::ImageAspectFlags::COLOR;
        }
        if self.depth {
            aspects |= vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        }
        aspects
    }
}
/// Whether both views share an image and first mip level, with overlapping
/// array layers. For 3D images, the first mip level alone selects the overlap.
pub(super) fn bound(read: &ImageView, attachment: &ImageView) -> bool {
    Arc::ptr_eq(&read.image, &attachment.image)
        && read.range.base_mip_level == attachment.range.base_mip_level
        && (read.image.info.kind == vk::ImageType::TYPE_3D
            || (read.range.base_array_layer
                < attachment.range.base_array_layer + attachment.range.layer_count
                && attachment.range.base_array_layer
                    < read.range.base_array_layer + read.range.layer_count))
}
fn overlaps(read: &ImageView, attachment: &ImageView, layers: u32) -> bool {
    Arc::ptr_eq(&read.image, &attachment.image)
        && read
            .range
            .aspect_mask
            .intersects(attachment.range.aspect_mask)
        && read.range.base_mip_level < attachment.range.base_mip_level + 1
        && attachment.range.base_mip_level < read.range.base_mip_level + read.range.level_count
        && (read.kind == vk::ImageViewType::TYPE_3D
            || (read.range.base_array_layer < attachment.range.base_array_layer + layers
                && attachment.range.base_array_layer
                    < read.range.base_array_layer + read.range.layer_count))
}
pub(super) fn has_attachment_reads(
    pass: &super::draw::RenderPassRef<'_>,
    draw: super::draw::DrawRef<'_>,
    graphics: &super::descriptor::DescriptorSetUpdater,
) -> bool {
    let bindings = draw.descriptors.view(graphics);
    !draw.command.skips_recording()
        && draw
            .program
            .info
            .declaration
            .descriptors
            .iter()
            .flat_map(|declaration| bindings.elements(declaration.set, declaration.binding))
            .any(|element| {
                if let DescriptorElement::Image { view, .. } = element {
                    pass.colors
                        .iter()
                        .any(|c| overlaps(view, &c.view, pass.layers))
                        || pass
                            .depth_stencil
                            .as_ref()
                            .is_some_and(|d| overlaps(view, d.view, pass.layers))
                } else {
                    false
                }
            })
}
pub(super) fn noncoherent_blend(device: &Device, draw: super::draw::DrawRef<'_>) -> bool {
    !device.enabled_features().advanced_blend_coherent_operations
        && draw.state.source.advanced_blend.is_some()
}

pub(super) unsafe fn barrier(device: &Device, command: vk::CommandBuffer, noncoherent: bool) {
    let noncoherent_read = if noncoherent {
        vk::AccessFlags::COLOR_ATTACHMENT_READ_NONCOHERENT_EXT
    } else {
        vk::AccessFlags::empty()
    };
    unsafe {
        device.raw.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE | noncoherent_read,
                )],
            &[],
            &[],
        );
    }
}
