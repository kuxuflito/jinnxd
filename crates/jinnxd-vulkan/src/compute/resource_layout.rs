//! Guest layouts declare full per-stage binding ranges, used or not, so
//! programs share layout entries.
use crate::{
    Device,
    descriptor_pool::{LayoutBinding, persistent_array_set},
    graphics::{DescriptorDeclaration, ShaderLayout},
};
use ash::vk;
use jinnxd_shader::{
    BindingLimits, BindingPolicy, CompilationInput, ReservedBindings, Stage, TransformFeedback,
    blocks::BufferForm, stage_index,
};
use std::collections::BTreeMap;

/// Stages allowed to access the reserved support-buffer binding.
pub(super) const SUPPORT_BUFFER_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::COMPUTE.as_raw()
        | vk::ShaderStageFlags::VERTEX.as_raw()
        | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);
/// Graphics stages allowed to access reserved vertex-pipeline bindings.
const VERTEX_PIPELINE_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw()
        | vk::ShaderStageFlags::TESSELLATION_CONTROL.as_raw()
        | vk::ShaderStageFlags::TESSELLATION_EVALUATION.as_raw()
        | vk::ShaderStageFlags::GEOMETRY.as_raw(),
);

/// The push constant range of a program in the block form: the pushed block, for every stage a
/// program at its bind point can hold on `device`. Every graphics program declares the same
/// range, and so does every compute program, so bound sets stay compatible across program
/// changes at one bind point.
pub(crate) fn pushed_block_range(device: &Device, compute: bool) -> vk::PushConstantRange {
    let stage_flags = if compute {
        vk::ShaderStageFlags::COMPUTE
    } else if device.mesh_shader.is_some() {
        vk::ShaderStageFlags::ALL_GRAPHICS
            | vk::ShaderStageFlags::TASK_EXT
            | vk::ShaderStageFlags::MESH_EXT
    } else {
        vk::ShaderStageFlags::ALL_GRAPHICS
    };
    vk::PushConstantRange {
        stage_flags,
        offset: 0,
        size: jinnxd_shader::blocks::PUSHED_BLOCK_BYTES,
    }
}

/// The layout of a program in `buffers`: in the block form, the pushed block in place of the
/// uniform and storage sets, whose buffers the program reaches through addresses, and the
/// shared pool heaps in their place, declared whether the program reads them or not. A block
/// form layout is checked against the device's limits as its sets expose it: every pool heap and
/// persistent array to each stage the program can hold.
pub(super) fn block_form_layout(
    device: &Device,
    (buffers, compute): (BufferForm, bool),
    layout: &mut ShaderLayout,
) -> crate::Result<()> {
    let BufferForm::Blocks(heaps) = buffers else {
        return Ok(());
    };
    let pushed = pushed_block_range(device, compute);
    for (set, kind, count) in [
        (
            jinnxd_shader::blocks::TEXTURE_HEAP_SET,
            vk::DescriptorType::SAMPLED_IMAGE,
            heaps.shared_textures,
        ),
        (
            jinnxd_shader::blocks::SAMPLER_HEAP_SET,
            vk::DescriptorType::SAMPLER,
            heaps.shared_samplers,
        ),
    ] {
        if !layout
            .descriptors
            .iter()
            .any(|declaration| declaration.set == set)
        {
            layout.descriptors.push(DescriptorDeclaration {
                set,
                binding: 0,
                kind,
                count,
                stages: pushed.stage_flags,
                min_size: 0,
            });
        }
    }
    layout
        .descriptors
        .sort_unstable_by_key(|declaration| (declaration.set, declaration.binding));
    let persistent: Vec<bool> = layout
        .descriptors
        .iter()
        .map(|declaration| {
            let set: Vec<LayoutBinding> = layout
                .descriptors
                .iter()
                .filter(|other| other.set == declaration.set)
                .map(DescriptorDeclaration::layout_binding)
                .collect();
            persistent_array_set(device, (declaration.set, true), set.iter())
        })
        .collect();
    for (declaration, persistent) in layout.descriptors.iter_mut().zip(persistent) {
        if persistent {
            declaration.stages = pushed.stage_flags;
        }
    }
    layout.push_constants = vec![pushed];
    layout.validate(&device.limits())
}

/// Whether any stage requests transform feedback without host support.
pub(super) fn transform_feedback_emulated(input: &CompilationInput) -> bool {
    !input.host().transform_feedback
        && input.stages().iter().any(|stage| {
            matches!(
                stage.resources().transform_feedback(),
                TransformFeedback::Enabled(_)
            )
        })
}

/// One stage whose resources the layout declares: the stage that selects its
/// binding ranges, and the shader stages that access them.
pub(super) struct StageInfo {
    pub(super) stage: Stage,
    pub(super) access: vk::ShaderStageFlags,
}

/// The declared bindings of a guest program. `vertex_as_compute` reserves
/// bindings for compute and vertex access when vertex shading runs as
/// compute. Arrays and used bindings outside those ranges keep their declarations.
pub(super) fn declared_bindings(
    policy: BindingPolicy,
    reserved: ReservedBindings,
    vertex_as_compute: bool,
    stages: &[StageInfo],
    used: &ShaderLayout,
) -> Vec<LayoutBinding> {
    let mut declared = Declared::default();
    let reserved_access = if vertex_as_compute {
        vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::VERTEX
    } else {
        VERTEX_PIPELINE_STAGES
    };
    let uniform = policy.constant_buffers.set;
    declared.add(
        uniform,
        0,
        1,
        vk::DescriptorType::UNIFORM_BUFFER,
        SUPPORT_BUFFER_STAGES,
    );
    declared.add(
        uniform,
        1,
        reserved.constant_buffers - 1,
        vk::DescriptorType::UNIFORM_BUFFER,
        reserved_access,
    );
    for (limits, first, kind) in [
        (
            policy.storage_buffers,
            reserved.storage_buffers,
            vk::DescriptorType::STORAGE_BUFFER,
        ),
        (
            policy.textures,
            reserved.textures,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        ),
        (
            policy.images,
            reserved.images,
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        ),
    ] {
        declared.add(limits.set, 0, first, kind, reserved_access);
    }
    for stage in stages {
        declared.add_stage(policy, reserved, stage);
    }
    for usage in &used.descriptors {
        let key = (usage.set, usage.binding);
        if usage.count > 1 || !declared.0.contains_key(&key) {
            declared.0.insert(key, usage.layout_binding());
        }
    }
    declared.0.into_values().collect()
}

#[derive(Default)]
struct Declared(BTreeMap<(u32, u32), LayoutBinding>);
impl Declared {
    fn add(
        &mut self,
        set: u32,
        first: u32,
        count: u32,
        kind: vk::DescriptorType,
        stages: vk::ShaderStageFlags,
    ) {
        for binding in first..first + count {
            self.0.insert(
                (set, binding),
                LayoutBinding {
                    set,
                    binding,
                    kind,
                    count: 1,
                    stages,
                },
            );
        }
    }
    /// Two consecutive ranges of `per_stage` bindings each, one per kind.
    fn add_dual(
        &mut self,
        limits: BindingLimits,
        first: u32,
        kinds: [vk::DescriptorType; 2],
        stages: vk::ShaderStageFlags,
    ) {
        self.add(limits.set, first, limits.per_stage, kinds[0], stages);
        self.add(
            limits.set,
            first + limits.per_stage,
            limits.per_stage,
            kinds[1],
            stages,
        );
    }
    /// The ranges of one stage.
    fn add_stage(&mut self, policy: BindingPolicy, reserved: ReservedBindings, stage: &StageInfo) {
        let index = stage_index(stage.stage);
        let BindingPolicy {
            constant_buffers,
            storage_buffers,
            textures,
            images,
            ..
        } = policy;
        self.add(
            constant_buffers.set,
            reserved.constant_buffers + index * constant_buffers.per_stage,
            constant_buffers.per_stage,
            vk::DescriptorType::UNIFORM_BUFFER,
            stage.access,
        );
        self.add(
            storage_buffers.set,
            reserved.storage_buffers + index * storage_buffers.per_stage,
            storage_buffers.per_stage,
            vk::DescriptorType::STORAGE_BUFFER,
            stage.access,
        );
        self.add_dual(
            textures,
            reserved.textures + index * textures.per_stage * 2,
            [
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            ],
            stage.access,
        );
        self.add_dual(
            images,
            reserved.images + index * images.per_stage * 2,
            [
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            ],
            stage.access,
        );
    }
}
