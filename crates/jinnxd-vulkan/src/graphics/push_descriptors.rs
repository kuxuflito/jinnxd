use super::{LayoutKind, ShaderLayout};
use crate::{
    Device,
    descriptor_pool::{LayoutBinding, UNIFORM_SET, UniformPushMask, UniformSet},
};

use jinnxd_shader::blocks::BufferForm;

/// The binding numbers covered by a uniform push mask.
pub(super) const MAX_PUSH_DESCRIPTOR_BINDING: u32 = UniformPushMask::BINDINGS;
const RESERVED_BINDINGS_NVN: [u32; 5] = [3, 18, 21, 36, 30];
const RESERVED_BINDINGS_OPENGL: [u32; 5] = [17, 18, 34, 35, 36];

/// Whether a guest block-form program with `layout` uses `VK_EXT_descriptor_buffer` on `device`.
/// NVIDIA's driver loses the shader reads and writes of `UNIFORM_TEXEL_BUFFER` and
/// `STORAGE_TEXEL_BUFFER` descriptors written with `vkGetDescriptorEXT`; the validation layer
/// accepts the same descriptors and AMD's drivers read and write through them. Games bind
/// buffer textures, so programs declaring texel buffers use descriptor sets with
/// `VkBufferView` on that driver.
pub(crate) fn uses_descriptor_buffer(device: &Device, layout: &ShaderLayout) -> bool {
    device.supports_descriptor_buffer()
        && (device.capabilities().vendor != crate::Vendor::Nvidia
            || !layout.descriptors.iter().any(|descriptor| {
                matches!(
                    descriptor.kind,
                    ash::vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                        | ash::vk::DescriptorType::STORAGE_TEXEL_BUFFER
                )
            }))
}

/// How a program updates its uniform set: guest programs in the block form have none and use
/// descriptor buffers for their other sets where the device has them; other guest graphics
/// programs push it when the device and their layout allow; all other programs allocate it.
pub(super) fn uniform_set(
    device: &Device,
    layout: &ShaderLayout,
    kind: &LayoutKind,
    compute: bool,
) -> UniformSet {
    let pushed = match kind {
        LayoutKind::Guest {
            buffers: BufferForm::Blocks(_),
            ..
        } => {
            return if uses_descriptor_buffer(device, layout) {
                UniformSet::DescriptorBuffer
            } else {
                UniformSet::Allocated
            };
        }
        LayoutKind::Guest { declared, .. } if !compute => device
            .capabilities()
            .max_push_descriptors
            .is_some_and(|max_push_descriptors| {
                !has_push_descriptors_bug(device)
                    && can_use_push_descriptors(device, layout, declared, max_push_descriptors)
            }),
        _ => false,
    };
    if pushed {
        UniformSet::Pushed
    } else {
        UniformSet::Allocated
    }
}

/// A descriptor-buffer layout keeps persistent pool-array sets (`>= EXTRA_SET_BASE`) intact
/// and narrows per-draw sets (`0..EXTRA_SET_BASE`) to the bindings the program actually uses,
/// minimizing the byte footprint written per draw into the descriptor ring buffer.
pub(super) fn descriptor_buffer_sets(layout: &ShaderLayout, declared: &mut Vec<LayoutBinding>) {
    declared.retain(|binding| binding.set >= crate::descriptor_pool::EXTRA_SET_BASE);
    declared.extend(
        layout
            .descriptors
            .iter()
            .filter(|declaration| declaration.set < crate::descriptor_pool::EXTRA_SET_BASE)
            .map(super::DescriptorDeclaration::layout_binding),
    );
}

/// Reserved uniform bindings keep their place in a pushed layout with no descriptors.
pub(super) fn push_descriptor_sets(device: &Device, declared: &mut [LayoutBinding]) {
    let reserved = device
        .push_descriptor_reserved_bindings
        .get()
        .expect("eligibility fixes the reserved bindings");
    for binding in declared
        .iter_mut()
        .filter(|binding| binding.set == UNIFORM_SET && reserved.contains(&binding.binding))
    {
        binding.count = 0;
    }
}

/// Devices whose guest programs allocate their uniform set instead of pushing it.
///
/// On a discrete Arc, Mesa's driver keeps push sets in device memory that the
/// CPU maps write-combined. A push with the previous push's layout, after that
/// set was used by a draw, first copies the set's descriptors (when it has more
/// than one) back out of this memory with uncached reads: Super Mario Odyssey
/// on an Arc A310 with Mesa 26.2.4 runs at 5 FPS with pushed uniforms and at
/// 38 FPS with allocated ones. The name match also covers integrated Arc,
/// which has no device memory; it has not been measured. The rule also covers
/// Arc on Windows and pre-Turing NVIDIA GPUs.
fn has_push_descriptors_bug(device: &Device) -> bool {
    let quirks = device.capabilities().quirks;
    quirks.nvidia_pre_turing || (quirks.intel_arc && (quirks.intel_windows || quirks.intel_linux))
}

fn can_use_push_descriptors(
    device: &Device,
    layout: &ShaderLayout,
    declared: &[LayoutBinding],
    max_push_descriptors: u32,
) -> bool {
    // Push templates use a pipeline layout without push constants.
    // Vulkan requires the layout given to vkCmdPushDescriptorSetWithTemplateKHR
    // to be compatible with the template's, which includes identical push
    // constant ranges.
    if !layout.push_constants.is_empty() {
        return false;
    }
    let uniforms = || {
        layout
            .descriptors
            .iter()
            .filter(|declaration| declaration.set == UNIFORM_SET)
    };
    let reserved = reserved_bindings(
        device,
        max_push_descriptors,
        uniforms().any(|declaration| declaration.binding == 3),
    );
    for declaration in uniforms() {
        let binding = declaration.binding;
        let reserved_below = reserved.iter().filter(|&&id| id < binding).count() as u32;
        if reserved.contains(&binding)
            || binding >= MAX_PUSH_DESCRIPTOR_BINDING
            || binding >= max_push_descriptors.saturating_add(reserved_below)
        {
            return false;
        }
    }
    // Declared bindings count whether or not the program uses them.
    let total: u32 = declared
        .iter()
        .filter(|binding| binding.set == UNIFORM_SET && !reserved.contains(&binding.binding))
        .map(|binding| binding.count)
        .sum();
    total <= max_push_descriptors
}

/// The first call fixes the reserved bindings for every program on the device.
/// They are chosen to minimize programs whose uniforms do not fit the device's
/// push descriptor limit; a first program using binding 3 selects the OpenGL set.
fn reserved_bindings(
    device: &Device,
    max_push_descriptors: u32,
    binding_3_used: bool,
) -> &'static [u32] {
    device.push_descriptor_reserved_bindings.get_or_init(|| {
        // Reserve bindings when the descriptor limit is at most twice
        // the per-stage uniform buffer count.
        if max_push_descriptors > device.binding_policy().constant_buffers.per_stage * 2 {
            &[]
        } else if binding_3_used {
            &RESERVED_BINDINGS_OPENGL
        } else {
            &RESERVED_BINDINGS_NVN
        }
    })
}
