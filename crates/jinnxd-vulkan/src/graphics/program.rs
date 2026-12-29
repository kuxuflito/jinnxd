use super::PushConstants;
use crate::{
    Device, Error, Result,
    capabilities::RequiredSubgroupSize,
    compute::ComputeShader,
    descriptor_pool::{DescriptorLayoutKey, LayoutBinding, UniformSet},
};
use ash::vk;
use jinnxd_shader::{Stage, blocks::BufferForm, spirv::ShaderMetadata};
use std::{collections::BTreeSet, sync::Arc};

/// The stages of a graphics program: the vertex pipeline's, or the task and
/// mesh stages of a mesh pipeline, and the fragment stage.
const GRAPHICS_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::ALL_GRAPHICS.as_raw()
        | vk::ShaderStageFlags::TASK_EXT.as_raw()
        | vk::ShaderStageFlags::MESH_EXT.as_raw(),
);
/// The stages any program may hold.
const PROGRAM_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    GRAPHICS_STAGES.as_raw() | vk::ShaderStageFlags::COMPUTE.as_raw(),
);
/// Each stage a program may hold, for checks made one stage at a time.
const EACH_STAGE: [vk::ShaderStageFlags; 8] = [
    vk::ShaderStageFlags::VERTEX,
    vk::ShaderStageFlags::TESSELLATION_CONTROL,
    vk::ShaderStageFlags::TESSELLATION_EVALUATION,
    vk::ShaderStageFlags::GEOMETRY,
    vk::ShaderStageFlags::FRAGMENT,
    vk::ShaderStageFlags::COMPUTE,
    vk::ShaderStageFlags::TASK_EXT,
    vk::ShaderStageFlags::MESH_EXT,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorDeclaration {
    pub set: u32,
    pub binding: u32,
    pub kind: vk::DescriptorType,
    pub count: u32,
    pub stages: vk::ShaderStageFlags,
    pub min_size: u64,
}
impl DescriptorDeclaration {
    /// The native set layout binding of this declaration.
    pub(crate) fn layout_binding(&self) -> LayoutBinding {
        LayoutBinding {
            set: self.set,
            binding: self.binding,
            kind: self.kind,
            count: self.count,
            stages: self.stages,
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct ShaderLayout {
    pub descriptors: Vec<DescriptorDeclaration>,
    pub push_constants: Vec<vk::PushConstantRange>,
}
impl ShaderLayout {
    /// Check declaration counts and stages before a caller captures resources.
    pub fn validate(&self, limits: &vk::PhysicalDeviceLimits) -> Result<()> {
        let mut keys = BTreeSet::new();
        for d in &self.descriptors {
            if d.set >= limits.max_bound_descriptor_sets
                || d.count == 0
                || d.stages.is_empty()
                || !PROGRAM_STAGES.contains(d.stages)
                || !keys.insert((d.set, d.binding))
                || !matches!(
                    d.kind,
                    vk::DescriptorType::UNIFORM_BUFFER
                        | vk::DescriptorType::STORAGE_BUFFER
                        | vk::DescriptorType::SAMPLER
                        | vk::DescriptorType::SAMPLED_IMAGE
                        | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                        | vk::DescriptorType::STORAGE_IMAGE
                        | vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                        | vk::DescriptorType::STORAGE_TEXEL_BUFFER
                )
            {
                return Err(Error::Message(
                    "invalid shader descriptor declaration".into(),
                ));
            }
        }
        for p in &self.push_constants {
            if p.size == 0
                || p.size % 4 != 0
                || p.offset % 4 != 0
                || p.stage_flags.is_empty()
                || !PROGRAM_STAGES.contains(p.stage_flags)
                || p.offset
                    .checked_add(p.size)
                    .is_none_or(|n| n > limits.max_push_constants_size)
            {
                return Err(Error::Message("invalid shader push constant range".into()));
            }
        }
        for (i, a) in self.push_constants.iter().enumerate() {
            for b in &self.push_constants[i + 1..] {
                if a.stage_flags.intersects(b.stage_flags) {
                    return Err(Error::Message(
                        "shader push ranges repeat shader stages".into(),
                    ));
                }
            }
        }
        // Check each shader stage separately and the full layout independently.
        for stage in std::iter::once(vk::ShaderStageFlags::empty()).chain(EACH_STAGE) {
            let mut counts = [0u64; 5];
            for d in self
                .descriptors
                .iter()
                .filter(|d| stage.is_empty() || d.stages.intersects(stage))
            {
                let count = u64::from(d.count);
                match d.kind {
                    vk::DescriptorType::UNIFORM_BUFFER => counts[0] += count,
                    vk::DescriptorType::STORAGE_BUFFER => counts[1] += count,
                    vk::DescriptorType::SAMPLER => counts[2] += count,
                    vk::DescriptorType::SAMPLED_IMAGE
                    | vk::DescriptorType::UNIFORM_TEXEL_BUFFER => counts[3] += count,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
                        counts[2] += count;
                        counts[3] += count;
                    }
                    vk::DescriptorType::STORAGE_IMAGE
                    | vk::DescriptorType::STORAGE_TEXEL_BUFFER => counts[4] += count,
                    _ => unreachable!(),
                }
            }
            let bounds = if stage.is_empty() {
                [
                    limits.max_descriptor_set_uniform_buffers,
                    limits.max_descriptor_set_storage_buffers,
                    limits.max_descriptor_set_samplers,
                    limits.max_descriptor_set_sampled_images,
                    limits.max_descriptor_set_storage_images,
                ]
            } else {
                [
                    limits.max_per_stage_descriptor_uniform_buffers,
                    limits.max_per_stage_descriptor_storage_buffers,
                    limits.max_per_stage_descriptor_samplers,
                    limits.max_per_stage_descriptor_sampled_images,
                    limits.max_per_stage_descriptor_storage_images,
                ]
            };
            if counts
                .into_iter()
                .zip(bounds)
                .any(|(a, b)| a > u64::from(b))
                || (!stage.is_empty()
                    && counts[0] + counts[1] + counts[3] + counts[4]
                        > u64::from(limits.max_per_stage_resources))
            {
                return Err(Error::Unsupported("shader descriptor limits"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageSource {
    pub(crate) stage: vk::ShaderStageFlags,
    pub(crate) words: Arc<[u32]>,
    pub(crate) specialization: Arc<[(u32, u32)]>,
    pub(crate) transform_feedback: Option<Vec<super::TransformFeedbackBufferDeclaration>>,
    pub(crate) required_subgroup_size: Option<RequiredSubgroupSize>,
}
impl StageSource {
    fn stage_mask(sources: &[Self]) -> vk::ShaderStageFlags {
        sources
            .iter()
            .fold(vk::ShaderStageFlags::empty(), |mask, source| {
                mask | source.stage
            })
    }
    /// # Safety
    /// SPIR-V must be valid for the stage, enabled device features and declared
    /// descriptors/push constants. The caller must validate translated modules
    /// before constructing this capture, including resource access bounds.
    pub unsafe fn new(stage: vk::ShaderStageFlags, words: Arc<[u32]>) -> Result<Self> {
        if words.len() < 5
            || words[0] != 0x0723_0203
            || stage.as_raw().count_ones() != 1
            || !PROGRAM_STAGES.contains(stage)
        {
            return Err(Error::Message("invalid shader SPIR-V capture".into()));
        }
        Ok(Self {
            stage,
            words,
            specialization: Arc::from([]),
            transform_feedback: None,
            required_subgroup_size: None,
        })
    }
    /// The stage with the module `words` in place of its own, keeping its specialization,
    /// transform feedback and required subgroup size.
    ///
    /// # Safety
    /// As for [`Self::new`]: `words` must be valid SPIR-V for the stage, the enabled device
    /// features and the declared descriptors and push constants, including resource access
    /// bounds, and must suit this stage's specialization, transform feedback and required
    /// subgroup size.
    pub(crate) unsafe fn with_words(&self, words: Arc<[u32]>) -> Self {
        Self {
            words,
            ..self.clone()
        }
    }
    /// Creates the stage with `required`, which the device must allow for the
    /// stage.
    pub(crate) fn with_required_subgroup_size(mut self, required: RequiredSubgroupSize) -> Self {
        self.required_subgroup_size = Some(required);
        self
    }
    /// Capture scalar 32-bit specialization values as (SpecId, raw value bits).
    ///
    /// # Safety
    /// Values must match the module's scalar 32-bit specialization types. The
    /// specialized module must retain the declared effective local size, valid
    /// resource accesses and enabled-feature requirements of the trusted capture.
    pub unsafe fn with_specialization(mut self, mut values: Vec<(u32, u32)>) -> Result<Self> {
        values.sort_unstable_by_key(|&(id, _)| id);
        if values.windows(2).any(|pair| pair[0].0 == pair[1].0)
            || values
                .len()
                .checked_mul(size_of::<u32>())
                .is_none_or(|size| u32::try_from(size).is_err())
        {
            return Err(Error::Message(
                "invalid shader specialization capture".into(),
            ));
        }
        self.specialization = values.into();
        Ok(self)
    }
    /// # Safety
    /// The entry point must use Xfb mode and stream zero. These declarations
    /// must match its actual XfbBuffer/XfbStride decorations and captured bytes.
    /// Each data size is the maximum emitted Offset plus type size for that buffer,
    /// including padding within that byte extent.
    pub(crate) unsafe fn with_transform_feedback(
        mut self,
        mut buffers: Vec<super::TransformFeedbackBufferDeclaration>,
    ) -> Result<Self> {
        if !(vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::TESSELLATION_EVALUATION
            | vk::ShaderStageFlags::GEOMETRY)
            .contains(self.stage)
        {
            return Err(Error::Unsupported("transform feedback shader stage"));
        }
        buffers.sort_by_key(|b| b.buffer);
        self.transform_feedback = Some(buffers.into_iter().collect());
        Ok(self)
    }
}

/// Program-invariant declarations and access policy for one texture or image.
#[derive(Debug)]
pub struct PreparedTextureBinding {
    pub declaration: DescriptorDeclaration,
    pub image_store: bool,
    pub write: bool,
    format: std::result::Result<Option<crate::Format>, rspirv::spirv::ImageFormat>,
}
impl PreparedTextureBinding {
    /// Failed conversions are reported when the binding is used, after its
    /// target is checked and the preceding bindings have committed.
    pub fn image_format(&self) -> Result<Option<crate::Format>> {
        match self.format {
            Ok(format) => Ok(format),
            Err(format) => crate::compute::guest_image_format(format),
        }
    }
}
#[derive(Debug)]
struct StageTextureBindings {
    bindings: Option<Box<[PreparedTextureBinding]>>,
    requires_scale: bool,
}

/// Guest outputs that select or modify the fragment shading rate attachment.
#[derive(Debug)]
pub(crate) struct ShadingRateOutputs {
    pub(crate) fixed_index: Option<u8>,
    pub(crate) viewport: bool,
    pub(crate) image_writes: bool,
}
impl ShadingRateOutputs {
    fn from_stages(stages: &[(Stage, ShaderMetadata)]) -> Self {
        let mut fixed_index = Some(0);
        // A later vertex-producing stage can replace the palette of its input.
        for stage in [
            Stage::Vertex,
            Stage::TessellationControl,
            Stage::TessellationEvaluation,
            Stage::Geometry,
            Stage::Mesh,
        ] {
            if let Some((_, shader)) = stages.iter().find(|(kind, _)| *kind == stage) {
                if shader.writes_shading_rate_index {
                    fixed_index = shader.constant_shading_rate_index;
                } else if matches!(stage, Stage::TessellationEvaluation | Stage::Geometry)
                    && fixed_index != Some(0)
                {
                    fixed_index = None;
                }
            }
        }
        Self {
            fixed_index,
            viewport: stages
                .iter()
                .any(|(_, shader)| shader.writes_viewport_index),
            image_writes: stages.iter().any(|(_, shader)| {
                shader
                    .images
                    .iter()
                    .any(|image| image.usage.image_store || image.usage.image_atomic)
            }),
        }
    }
}

/// The slot of `stage` in `ProgramMetadata`'s per-stage tables: its place in `Stage::ALL`.
const fn metadata_slot(stage: Stage) -> usize {
    stage as usize
}
const _: () = {
    let mut slot = 0;
    while slot < Stage::ALL.len() {
        assert!(metadata_slot(Stage::ALL[slot]) == slot);
        slot += 1;
    }
};

const STAGE_ABSENT: u8 = u8::MAX;

/// The index in `entries` of each stage's first entry, by [`metadata_slot`]; `STAGE_ABSENT` for a
/// stage without one within `u8` range.
fn first_index_by_stage<T>(entries: &[(Stage, T)]) -> [u8; Stage::ALL.len()] {
    let mut indices = [STAGE_ABSENT; Stage::ALL.len()];
    for (index, (stage, _)) in entries.iter().enumerate() {
        let slot = &mut indices[metadata_slot(*stage)];
        if *slot == STAGE_ABSENT
            && let Ok(byte) = u8::try_from(index)
            && byte != STAGE_ABSENT
        {
            *slot = byte;
        }
    }
    indices
}

/// Shader declarations and guest resource usage shared without native ownership.
#[derive(Debug)]
pub struct ProgramMetadata {
    pub(crate) declaration: ShaderLayout,
    stages: Vec<(Stage, ShaderMetadata)>,
    /// Index in `stages` of each `Stage` (or `STAGE_ABSENT`), for O(1) `guest_metadata` lookup
    /// without scanning large `ShaderMetadata` elements.
    stage_indices: [u8; Stage::ALL.len()],
    compute_stage: Option<ShaderMetadata>,
    generated_feedback_emulated: bool,
    local_size: Option<[u32; 3]>,
    vertex_as_compute: Option<Arc<Self>>,
    geometry_as_compute: Option<Arc<Self>>,
    /// The program that runs the task stage as compute; the task stage's metadata stays in
    /// `stages`, as its bindings are the program's.
    task_as_compute: Option<Arc<Self>>,
    /// The prepared bindings of each stage's textures followed by its
    /// images, built once per program.
    /// `None` for a stage with an undeclared texture or image.
    texture_bindings: Vec<(Stage, StageTextureBindings)>,
    /// Index in `texture_bindings` of each `Stage` (or `STAGE_ABSENT`).
    texture_binding_indices: [u8; Stage::ALL.len()],
    has_transform_feedback_outputs: bool,
    pub(crate) shading_rate: ShadingRateOutputs,
    /// How the program's stages, and the programs that run its vertex and
    /// geometry stages as compute, use global memory through device
    /// addresses; read at every draw and dispatch.
    global_addresses: jinnxd_shader::device_address::GlobalAddressUse,
}
impl ProgramMetadata {
    /// Reserved generated-resource binding, independent of shader liveness.
    pub fn generated_binding(
        &self,
        role: jinnxd_shader::GeneratedResourceRole,
    ) -> jinnxd_shader::Binding {
        role.binding(self.generated_feedback_emulated)
    }
    /// Metadata of a program with stage sources; a guest program's is
    /// complete before its native objects exist.
    pub(crate) fn new(
        declaration: ShaderLayout,
        stages: Vec<(Stage, ShaderMetadata)>,
        local_size: Option<[u32; 3]>,
        vertex_as_compute: Option<Arc<Self>>,
        geometry_as_compute: Option<Arc<Self>>,
    ) -> Self {
        Self::with_stages(
            declaration,
            stages,
            None,
            local_size,
            vertex_as_compute,
            geometry_as_compute,
        )
    }
    fn with_stages(
        declaration: ShaderLayout,
        stages: Vec<(Stage, ShaderMetadata)>,
        compute_stage: Option<ShaderMetadata>,
        local_size: Option<[u32; 3]>,
        vertex_as_compute: Option<Arc<Self>>,
        geometry_as_compute: Option<Arc<Self>>,
    ) -> Self {
        let generated_feedback_emulated = stages
            .iter()
            .map(|(_, metadata)| metadata)
            .chain(compute_stage.iter())
            .flat_map(|metadata| &metadata.generated_resources)
            .any(|resource| {
                resource.role == jinnxd_shader::GeneratedResourceRole::VertexOutput
                    && resource.binding == resource.role.binding(true)
            });
        let global_addresses = stages
            .iter()
            .map(|(_, metadata)| metadata)
            .chain(&compute_stage)
            .map(|metadata| metadata.global_addresses)
            .chain(
                [&vertex_as_compute, &geometry_as_compute]
                    .into_iter()
                    .flatten()
                    .map(|program| program.global_addresses),
            )
            .max()
            .unwrap_or(jinnxd_shader::device_address::GlobalAddressUse::None);
        let stage_indices = first_index_by_stage(&stages);
        let mut metadata = Self {
            shading_rate: ShadingRateOutputs::from_stages(&stages),
            declaration,
            stages,
            stage_indices,
            compute_stage,
            generated_feedback_emulated,
            local_size,
            vertex_as_compute,
            geometry_as_compute,
            task_as_compute: None,
            texture_bindings: Vec::new(),
            texture_binding_indices: [STAGE_ABSENT; Stage::ALL.len()],
            has_transform_feedback_outputs: false,
            global_addresses,
        };
        metadata.texture_bindings = metadata.prepare_texture_bindings();
        metadata.texture_binding_indices = first_index_by_stage(&metadata.texture_bindings);
        metadata.has_transform_feedback_outputs = std::iter::once(&metadata)
            .chain(metadata.vertex_as_compute().map(AsRef::as_ref))
            .chain(metadata.geometry_as_compute().map(AsRef::as_ref))
            .any(|program| {
                [Stage::Vertex, Stage::Geometry, Stage::Compute]
                    .into_iter()
                    .any(|stage| {
                        program.guest_metadata(stage).is_some_and(|resources| {
                            resources.generated_resources.iter().any(|resource| {
                                matches!(
                                    resource.role,
                                    jinnxd_shader::GeneratedResourceRole::TransformFeedback(_)
                                )
                            })
                        })
                    })
            });
        metadata
    }
    /// This program with `task`, the program that runs its task stage as compute.
    pub(crate) fn with_task_as_compute(mut self, task: Arc<Self>) -> Self {
        self.global_addresses = self.global_addresses.max(task.global_addresses);
        self.task_as_compute = Some(task);
        self
    }
    fn prepare_texture_bindings(&self) -> Vec<(Stage, StageTextureBindings)> {
        Stage::ALL
            .into_iter()
            .filter_map(|stage| {
                let resources = self.guest_metadata(stage)?;
                let bindings = resources
                    .textures
                    .iter()
                    .chain(&resources.images)
                    .map(|resource| {
                        Some(PreparedTextureBinding {
                            declaration: self
                                .declaration_of(resource.binding.set, resource.binding.binding)?,
                            image_store: resource.usage.image_store,
                            write: resource.usage.image_store || resource.usage.image_atomic,
                            format: crate::compute::guest_image_format(resource.format)
                                .map_err(|_| resource.format),
                        })
                    })
                    .collect::<Option<Box<[_]>>>();
                let requires_scale = resources
                    .textures
                    .iter()
                    .chain(&resources.images)
                    .any(|resource| resource.usage.needs_scale_value);
                Some((
                    stage,
                    StageTextureBindings {
                        bindings,
                        requires_scale,
                    },
                ))
            })
            .collect()
    }
    fn declaration_of(&self, set: u32, binding: u32) -> Option<DescriptorDeclaration> {
        self.declaration
            .descriptors
            .iter()
            .find(|declaration| declaration.set == set && declaration.binding == binding)
            .copied()
    }
    pub fn layout(&self) -> &ShaderLayout {
        &self.declaration
    }
    /// Prepared bindings for `stage`'s textures followed by its images;
    /// `None` without the stage or when one of them is not declared.
    pub fn texture_bindings(&self, stage: Stage) -> Option<&[PreparedTextureBinding]> {
        let index = self.texture_binding_indices[metadata_slot(stage)];
        if index != STAGE_ABSENT {
            return self.texture_bindings[index as usize].1.bindings.as_deref();
        }
        None
    }
    pub fn requires_render_scale(&self, stage: Stage) -> bool {
        let index = self.texture_binding_indices[metadata_slot(stage)];
        index != STAGE_ABSENT && self.texture_bindings[index as usize].1.requires_scale
    }
    /// Whether the parent or either generated compute child declares feedback
    /// writes in the vertex, geometry or compute stage.
    pub fn has_transform_feedback_outputs(&self) -> bool {
        self.has_transform_feedback_outputs
    }
    pub fn local_size(&self) -> Option<[u32; 3]> {
        self.local_size
    }
    pub(crate) fn stages(&self) -> &[(Stage, ShaderMetadata)] {
        &self.stages
    }
    /// How the program's stages, and the programs that run its vertex and
    /// geometry stages as compute, use global memory through device
    /// addresses.
    pub fn global_addresses(&self) -> jinnxd_shader::device_address::GlobalAddressUse {
        self.global_addresses
    }
    /// The comparison mode the samplers of the separate sampler binding at `binding` take:
    /// `Some(shadow)` when every texture sampled with it agrees, `None` when none or several
    /// uses are, which leaves each sampler as given. Textures indexed from pools keep native
    /// comparison, so their samplers never take the texel-tap use.
    pub fn sampler_comparison(&self, binding: jinnxd_shader::Binding) -> Option<bool> {
        use super::resource::SamplerUse;
        match super::descriptor::maxwell::separate_sampler_use(self, binding.set, binding.binding)?
        {
            SamplerUse::Comparison => Some(true),
            SamplerUse::Plain => Some(false),
            SamplerUse::TexelTaps => None,
        }
    }
    pub fn guest_metadata(&self, stage: Stage) -> Option<&ShaderMetadata> {
        let index = self.stage_indices[metadata_slot(stage)];
        if index != STAGE_ABSENT {
            return Some(&self.stages[index as usize].1);
        }
        (stage == Stage::Compute)
            .then_some(self.compute_stage.as_ref())
            .flatten()
    }
    pub fn vertex_as_compute(&self) -> Option<&Arc<Self>> {
        self.vertex_as_compute.as_ref()
    }
    pub fn geometry_as_compute(&self) -> Option<&Arc<Self>> {
        self.geometry_as_compute.as_ref()
    }
    pub(crate) fn task_as_compute(&self) -> Option<&Arc<Self>> {
        self.task_as_compute.as_ref()
    }
}
impl jinnxd_shader::spirv::CompiledShaderMetadata for ProgramMetadata {
    fn stage_metadata(&self, stage: Stage) -> Option<&ShaderMetadata> {
        match stage {
            Stage::Vertex => self
                .vertex_as_compute()
                .and_then(|program| program.guest_metadata(Stage::Compute))
                .or_else(|| self.guest_metadata(stage)),
            Stage::Geometry => self
                .geometry_as_compute()
                .and_then(|program| program.guest_metadata(Stage::Compute))
                .or_else(|| self.guest_metadata(stage)),
            _ => self.guest_metadata(stage),
        }
    }
}

/// Who a program's resource layout serves. Helper programs keep the minimal
/// layout: it declares the bindings they use, every set is allocated, without
/// push descriptors.
#[derive(Clone)]
pub(crate) enum LayoutKind {
    /// A guest program with full binding ranges so programs share layout entries.
    Guest {
        declared: Vec<LayoutBinding>,
        /// How the program reaches its constant banks and storage buffers: a program in the
        /// block form declares no uniform or storage set.
        buffers: BufferForm,
    },
    Minimal,
}

/// The layout-cache key: programs with equal keys share one descriptor
/// allocator.
fn descriptor_layout_key(
    device: &Device,
    layout: &ShaderLayout,
    kind: LayoutKind,
    compute: bool,
) -> DescriptorLayoutKey {
    let uniform_set = super::push_descriptors::uniform_set(device, layout, &kind, compute);
    let pool_heaps = matches!(
        kind,
        LayoutKind::Guest {
            buffers: BufferForm::Blocks(_),
            ..
        }
    );
    let mut declared = match kind {
        LayoutKind::Guest {
            mut declared,
            buffers: BufferForm::Blocks(_),
        } => {
            // The sets below the texture set hold the shared pool heaps, as the layout declares.
            declared.retain(|binding| binding.set >= crate::descriptor_pool::TEXTURE_SET);
            declared.extend(
                layout
                    .descriptors
                    .iter()
                    .filter(|declaration| declaration.set < crate::descriptor_pool::TEXTURE_SET)
                    .map(DescriptorDeclaration::layout_binding),
            );
            declared
        }
        LayoutKind::Guest { declared, .. } => declared,
        LayoutKind::Minimal => layout
            .descriptors
            .iter()
            .map(DescriptorDeclaration::layout_binding)
            .collect(),
    };
    match uniform_set {
        UniformSet::Pushed => super::push_descriptors::push_descriptor_sets(device, &mut declared),
        UniformSet::DescriptorBuffer => {
            super::push_descriptors::descriptor_buffer_sets(layout, &mut declared)
        }
        UniformSet::Allocated => {}
    }
    let key = DescriptorLayoutKey::new(declared, uniform_set);
    if pool_heaps {
        key.with_pool_heaps()
    } else {
        key
    }
}

/// A compiled graphics stage group or compute shader, prepared without render
/// state. Create on compilation workers; submission only binds retained objects.
pub(crate) struct PreparedShaderProgram {
    owner: ShaderProgram,
    sources: Vec<StageSource>,
}

/// Precomputed summary of a program's descriptor sets, which lets the recorder bind a program
/// whose sets are all persistent pool heaps without writing descriptors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DescriptorSetSummary {
    /// Number of descriptor sets (`templates.set_count()`).
    pub(crate) set_count: u8,
    /// Bitmask of sets with non-empty bindings (bit `set` is set when `set` has bindings).
    pub(crate) active_sets: u16,
    /// True when `set_count <= ShaderProgram::MAX_MASKED_DESCRIPTOR_SETS` and every active set is
    /// a persistent pool array set.
    pub(crate) all_persistent: bool,
}

fn collect_push_ranges(layout: &ShaderLayout) -> smallvec::SmallVec<[(u32, u32, u32); 1]> {
    layout
        .push_constants
        .iter()
        .map(|range| (range.stage_flags.as_raw(), range.offset, range.size))
        .collect()
}

fn summarize_descriptor_sets(
    templates: &super::descriptor::DescriptorTemplates,
    descriptors: &crate::descriptor_pool::DescriptorAllocator,
) -> DescriptorSetSummary {
    let set_count = templates.set_count();
    if set_count as usize > ShaderProgram::MAX_MASKED_DESCRIPTOR_SETS {
        return DescriptorSetSummary {
            set_count: 0,
            active_sets: 0,
            all_persistent: false,
        };
    }
    let mut active_sets = 0u16;
    let mut all_persistent = true;
    for set in 0..set_count {
        if !templates.set_bindings(set).is_empty() {
            active_sets |= 1u16 << set;
            if !descriptors.persistent_array(set) {
                all_persistent = false;
            }
        }
    }
    DescriptorSetSummary {
        set_count: set_count as u8,
        active_sets,
        all_persistent,
    }
}

pub struct ShaderProgram {
    #[cfg(feature = "fault-injection")]
    translation_sources: Vec<StageSource>,
    pub(crate) descriptors: Arc<crate::descriptor_pool::DescriptorAllocator>,
    pub(crate) device: Arc<Device>,
    pub(crate) shaders: Vec<(vk::ShaderStageFlags, vk::ShaderEXT)>,
    stages: vk::ShaderStageFlags,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) templates: Arc<super::descriptor::DescriptorTemplates>,
    /// Precomputed push constant ranges as `(stages, offset, size)` for layout-compatibility
    /// checks during recording.
    pub(crate) push_ranges: smallvec::SmallVec<[(u32, u32, u32); 1]>,
    /// Precomputed descriptor set summary for descriptor-buffer binding.
    pub(crate) descriptor_summary: DescriptorSetSummary,
    /// The guest locations the vertex stage's input variables occupy, one
    /// bit each. A draw describes only the vertex attributes at these
    /// locations, each at the packed host location `host_location` gives.
    pub(crate) vertex_inputs: u32,
    pub(crate) uses_provoking_vertex: bool,
    /// The layout declares only bindings used by this helper program.
    minimal_layout: bool,
    pub(crate) info: Arc<ProgramMetadata>,
    compute_shader: Option<Arc<ComputeShader>>,
    pub(super) guest_barriers: bool,
    pub(super) buffer_write_stages: vk::PipelineStageFlags,
    pub(super) image_write_stages: vk::PipelineStageFlags,
    transform_feedback: Option<Vec<super::TransformFeedbackBufferDeclaration>>,
    vertex_as_compute: Option<Arc<ShaderProgram>>,
    geometry_as_compute: Option<Arc<ShaderProgram>>,
    task_as_compute: Option<Arc<ShaderProgram>>,
    pub(super) retention: super::submission::RetentionMark,
}
impl ShaderProgram {
    /// The most descriptor sets [`DescriptorSetSummary`] describes: one bit each in its masks.
    pub(crate) const MAX_MASKED_DESCRIPTOR_SETS: usize = u16::BITS as usize;
    #[cfg(feature = "fault-injection")]
    pub fn translation_words_for_test(&self) -> Vec<(vk::ShaderStageFlags, &[u32])> {
        self.translation_sources
            .iter()
            .map(|s| (s.stage, s.words.as_ref()))
            .collect()
    }
    pub fn new(
        device: Arc<Device>,
        mut sources: Vec<StageSource>,
        layout: ShaderLayout,
    ) -> Result<Arc<Self>> {
        sources.sort_by_key(|s| s.stage.as_raw());
        Self::validate_sources(&device, &sources, &layout)?;
        Self::create(
            device,
            sources,
            Arc::new(ProgramMetadata::new(layout, vec![], None, None, None)),
            LayoutKind::Minimal,
            None,
        )
    }
    /// Guest programs use the explicit Maxwell barrier commands. Trusted native
    /// helpers retain automatic dependencies between their captured operations.
    pub(crate) fn with_guest_barriers(mut program: Arc<Self>) -> Arc<Self> {
        Arc::get_mut(&mut program)
            .expect("unpublished guest program")
            .guest_barriers = true;
        program
    }
    pub fn vertex_as_compute(&self) -> Option<&Arc<ShaderProgram>> {
        self.vertex_as_compute.as_ref()
    }
    pub fn geometry_as_compute(&self) -> Option<&Arc<ShaderProgram>> {
        self.geometry_as_compute.as_ref()
    }
    pub(crate) fn task_as_compute(&self) -> Option<&Arc<ShaderProgram>> {
        self.task_as_compute.as_ref()
    }
    pub(crate) fn attach_compute_companions(
        mut program: Arc<Self>,
        [vertex, geometry, task]: [Option<Arc<Self>>; 3],
    ) -> Arc<Self> {
        let owner = Arc::get_mut(&mut program).expect("unpublished graphics program");
        owner.vertex_as_compute = vertex;
        owner.geometry_as_compute = geometry;
        owner.task_as_compute = task;
        program
    }
    pub(crate) fn validate_sources(
        device: &Device,
        sources: &[StageSource],
        layout: &ShaderLayout,
    ) -> Result<()> {
        layout.validate(&device.limits())?;
        let stages = StageSource::stage_mask(sources);
        let compute = stages == vk::ShaderStageFlags::COMPUTE;
        let permitted = if compute {
            vk::ShaderStageFlags::COMPUTE
        } else {
            GRAPHICS_STAGES
        };
        let mesh_stages = vk::ShaderStageFlags::TASK_EXT | vk::ShaderStageFlags::MESH_EXT;
        // A mesh pipeline replaces every vertex pipeline stage, and its task
        // stage needs a mesh stage.
        let mesh = stages.intersects(mesh_stages);
        let first = if mesh {
            vk::ShaderStageFlags::MESH_EXT
        } else {
            vk::ShaderStageFlags::VERTEX
        };
        if (!compute && !stages.contains(first))
            || (mesh
                && (device.mesh_shader.is_none()
                    || stages.intersects(
                        GRAPHICS_STAGES & !mesh_stages & !vk::ShaderStageFlags::FRAGMENT,
                    )))
            || !permitted.contains(stages)
            || stages.as_raw().count_ones() as usize != sources.len()
            || stages.contains(vk::ShaderStageFlags::TESSELLATION_CONTROL)
                != stages.contains(vk::ShaderStageFlags::TESSELLATION_EVALUATION)
            || (stages.intersects(
                vk::ShaderStageFlags::TESSELLATION_CONTROL
                    | vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            ) && device.features().tessellation_shader == 0)
            || (stages.contains(vk::ShaderStageFlags::GEOMETRY)
                && device.features().geometry_shader == 0)
            || layout
                .descriptors
                .iter()
                .any(|d| !permitted.contains(d.stages))
            || layout
                .push_constants
                .iter()
                .any(|p| !permitted.contains(p.stage_flags))
        {
            return Err(Error::Message(
                "invalid or unsupported shader stage group".into(),
            ));
        }
        for source in sources {
            if let Some(declaration) = &source.transform_feedback {
                if !(vk::ShaderStageFlags::VERTEX
                    | vk::ShaderStageFlags::TESSELLATION_EVALUATION
                    | vk::ShaderStageFlags::GEOMETRY)
                    .contains(source.stage)
                {
                    return Err(Error::Unsupported("transform feedback shader stage"));
                }
                let Some((_, limits)) = &device.feedback else {
                    return Err(Error::Unsupported("transform feedback feature"));
                };
                limits.validate(declaration)?;
            }
        }
        Ok(())
    }
    pub(crate) fn create(
        device: Arc<Device>,
        sources: Vec<StageSource>,
        info: Arc<ProgramMetadata>,
        kind: LayoutKind,
        cache: Option<&crate::compute::cache::ShaderDiskCache>,
    ) -> Result<Arc<Self>> {
        Self::prepare(device, sources, info, kind)?.compile(cache)
    }
    /// Prepare layouts and templates on the backend owner before native compilation.
    pub(crate) fn prepare(
        device: Arc<Device>,
        mut sources: Vec<StageSource>,
        info: Arc<ProgramMetadata>,
        kind: LayoutKind,
    ) -> Result<PreparedShaderProgram> {
        let stages = StageSource::stage_mask(&sources);
        let compute = stages == vk::ShaderStageFlags::COMPUTE;
        let layout = &info.declaration;
        let minimal_layout = matches!(kind, LayoutKind::Minimal);
        let key = descriptor_layout_key(&device, layout, kind, compute);
        let transform_feedback = [
            vk::ShaderStageFlags::GEOMETRY,
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            vk::ShaderStageFlags::VERTEX,
        ]
        .into_iter()
        .find_map(|stage| sources.iter().find(|source| source.stage == stage))
        .and_then(|source| source.transform_feedback.clone());
        let vertex_inputs = match sources
            .iter_mut()
            .find(|source| source.stage == vk::ShaderStageFlags::VERTEX)
        {
            Some(vertex) => super::vertex_inputs::pack_vertex_inputs(
                vertex,
                device.limits().max_vertex_input_attributes,
            )?,
            None => 0,
        };
        let flat_vertex_input = super::fragment_inputs::pack_fragment_inputs(
            &mut sources,
            device.limits().max_fragment_input_components,
        )?;
        let descriptors = device.descriptor_allocator(key)?;
        let set_layouts: Vec<_> = (0..descriptors.key().set_count())
            .map(|set| descriptors.set_layout(set))
            .collect();
        let templates = Arc::new(super::descriptor::DescriptorTemplates::new(
            &device,
            &descriptors,
            layout,
            Some(&info),
        )?);
        let push_ranges = collect_push_ranges(layout);
        let descriptor_summary = summarize_descriptor_sets(&templates, &descriptors);
        let mut owner = Self {
            #[cfg(feature = "fault-injection")]
            translation_sources: sources.clone(),
            device,
            shaders: vec![],
            stages,
            descriptors,
            layout: vk::PipelineLayout::null(),
            templates,
            push_ranges,
            descriptor_summary,
            vertex_inputs,
            uses_provoking_vertex: flat_vertex_input
                || info.stages.iter().any(|(stage, metadata)| {
                    !matches!(stage, Stage::Mesh | Stage::Fragment)
                        && (metadata.uses_rt_layer || metadata.writes_viewport_index)
                }),
            minimal_layout,
            info,
            compute_shader: None,
            guest_barriers: false,
            buffer_write_stages: vk::PipelineStageFlags::empty(),
            image_write_stages: vk::PipelineStageFlags::empty(),
            transform_feedback,
            vertex_as_compute: None,
            geometry_as_compute: None,
            task_as_compute: None,
            retention: Default::default(),
        };
        owner.prepare_barrier_stages();
        // SAFETY: validated layouts and push ranges remain alive and are retained by owner.
        unsafe {
            owner.layout = owner.device.raw.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&owner.info.declaration.push_constants),
                None,
            )?;
        }
        Ok(PreparedShaderProgram { owner, sources })
    }
    /// Adapt a completed compiler result without creating native objects. The
    /// program retains its shader/layout owner through use.
    pub fn from_compute_shader(shader: Arc<ComputeShader>) -> Arc<Self> {
        let (handle, layout, _) = shader.handles();
        let local_size = Some(shader.local_size());
        let info = Arc::new(ProgramMetadata::with_stages(
            crate::compute::native::compute_declaration(shader.layout()),
            vec![],
            None,
            local_size,
            None,
            None,
        ));
        let push_ranges = collect_push_ranges(&info.declaration);
        let descriptor_summary = summarize_descriptor_sets(&shader.templates, &shader.descriptors);
        let mut owner = Self {
            #[cfg(feature = "fault-injection")]
            translation_sources: vec![],
            device: shader.device().clone(),
            shaders: vec![(vk::ShaderStageFlags::COMPUTE, handle)],
            stages: vk::ShaderStageFlags::COMPUTE,
            descriptors: shader.descriptors.clone(),
            layout,
            templates: shader.templates.clone(),
            push_ranges,
            descriptor_summary,
            vertex_inputs: 0,
            uses_provoking_vertex: false,
            minimal_layout: true,
            info,
            guest_barriers: false,
            buffer_write_stages: vk::PipelineStageFlags::empty(),
            image_write_stages: vk::PipelineStageFlags::empty(),
            compute_shader: Some(shader),
            transform_feedback: None,
            vertex_as_compute: None,
            geometry_as_compute: None,
            task_as_compute: None,
            retention: Default::default(),
        };
        owner.prepare_barrier_stages();
        Arc::new(owner)
    }
    pub(super) fn minimal_layout(&self) -> bool {
        self.minimal_layout
    }
    pub(crate) fn compute(&self) -> bool {
        self.stages == vk::ShaderStageFlags::COMPUTE
    }
    /// Whether the program may write buffer memory: it stores through device addresses, declares
    /// a storage or texel buffer it may store to, or captures transform feedback.
    pub(crate) fn writes_buffers(&self) -> bool {
        !self.buffer_write_stages.is_empty() || self.transform_feedback.is_some()
    }
    /// The color slots the program has a fragment output for, one bit per slot. A program
    /// without guest fragment metadata counts as writing every slot.
    pub(crate) fn fragment_output_slots(&self) -> u32 {
        self.guest_metadata(Stage::Fragment)
            .map_or(u32::MAX, ShaderMetadata::written_color_targets)
    }
    /// Whether the program may write images: it declares a storage image it may store to.
    pub(crate) fn writes_images(&self) -> bool {
        !self.image_write_stages.is_empty()
    }
    pub(crate) fn transform_feedback(
        &self,
    ) -> Option<&[super::TransformFeedbackBufferDeclaration]> {
        self.transform_feedback.as_deref()
    }
    fn prepare_barrier_stages(&mut self) {
        // Stores through device addresses write buffers no binding names.
        for (stage, metadata) in &self.info.stages {
            if metadata.global_addresses == jinnxd_shader::device_address::GlobalAddressUse::Write
                && let Ok(flags) = crate::compute::native::shader_stage(*stage)
            {
                self.buffer_write_stages |= super::hazards::shader_stages(flags);
            }
        }
        for declaration in &self.info.declaration.descriptors {
            let stages = super::hazards::shader_stages(declaration.stages);
            match declaration.kind {
                vk::DescriptorType::STORAGE_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER
                    if self.buffer_writable(declaration.set, declaration.binding) =>
                {
                    self.buffer_write_stages |= stages
                }
                vk::DescriptorType::STORAGE_IMAGE
                    if self.image_writable(declaration.set, declaration.binding) =>
                {
                    self.image_write_stages |= stages
                }
                _ => {}
            }
        }
    }
    /// Whether the program may write the buffer at `set`/`binding`: true
    /// unless its metadata or compute layout says it only reads it.
    pub(super) fn buffer_writable(&self, set: u32, binding: u32) -> bool {
        if !self.info.stages.is_empty() {
            return self.info.stages.iter().any(|(_, stage)| {
                stage.storage_buffers.iter().any(|descriptor| {
                    descriptor.binding.set == set
                        && descriptor.binding.binding == binding
                        && descriptor.write
                }) || stage.generated_resources.iter().any(|descriptor| {
                    descriptor.binding.set == set
                        && descriptor.binding.binding == binding
                        && descriptor.write
                }) || stage.images.iter().any(|descriptor| {
                    descriptor.binding.set == set
                        && descriptor.binding.binding == binding
                        && descriptor
                            .shape
                            .is_some_and(|shape| shape.dimension == rspirv::spirv::Dim::DimBuffer)
                        && (descriptor.usage.image_store || descriptor.usage.image_atomic)
                })
            });
        }
        self.compute_shader.as_ref().is_none_or(|shader| {
            shader
                .layout()
                .bindings()
                .iter()
                .find(|declaration| declaration.set == set && declaration.binding == binding)
                .is_none_or(|declaration| declaration.access != crate::compute::BufferAccess::Read)
        })
    }
    fn image_writable(&self, set: u32, binding: u32) -> bool {
        let mut metadata = self.info.stages.iter().map(|(_, stage)| stage).peekable();
        if metadata.peek().is_none() {
            return true;
        }
        metadata.any(|stage| {
            stage.images.iter().any(|descriptor| {
                descriptor.binding.set == set
                    && descriptor.binding.binding == binding
                    && (descriptor.usage.image_store || descriptor.usage.image_atomic)
            })
        })
    }
    pub(crate) fn validate_push_constants(&self, updates: &[PushConstants]) -> Result<()> {
        let permitted = if self.compute() {
            vk::ShaderStageFlags::COMPUTE
        } else {
            GRAPHICS_STAGES
        };
        for p in updates {
            let size = u32::try_from(p.bytes.len())
                .map_err(|_| Error::Message("shader push constant size overflows".into()))?;
            let end = p
                .offset
                .checked_add(size)
                .ok_or_else(|| Error::Message("shader push constant range overflows".into()))?;
            if p.bytes.is_empty()
                || p.bytes.len() % 4 != 0
                || p.offset % 4 != 0
                || p.stages.is_empty()
                || !permitted.contains(p.stages)
                || !EACH_STAGE
                    .into_iter()
                    .filter(|s| p.stages.contains(*s))
                    .all(|stage| {
                        self.info.declaration.push_constants.iter().any(|r| {
                            r.stage_flags.contains(stage)
                                && p.offset >= r.offset
                                && end <= r.offset + r.size
                        })
                    })
                || self.info.declaration.push_constants.iter().any(|r| {
                    p.offset < r.offset + r.size
                        && r.offset < end
                        && !p.stages.contains(r.stage_flags)
                })
            {
                return Err(Error::Message(
                    "shader push constants exceed declared ranges or omit overlapping stages"
                        .into(),
                ));
            }
        }
        Ok(())
    }
    pub(crate) fn tessellation(&self) -> bool {
        self.stages
            .contains(vk::ShaderStageFlags::TESSELLATION_CONTROL)
    }
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }
    pub fn metadata(&self) -> &Arc<ProgramMetadata> {
        &self.info
    }
    /// Final worker-discovered declarations used to validate every native binding.
    pub fn layout(&self) -> &ShaderLayout {
        &self.info.declaration
    }
    /// Workgroup dimensions retained from an asynchronous compute capture.
    pub fn local_size(&self) -> Option<[u32; 3]> {
        self.info.local_size
    }
    /// Guest resource coordinates, usage and warnings retained with the native owner.
    pub fn guest_metadata(&self, stage: Stage) -> Option<&ShaderMetadata> {
        self.info.guest_metadata(stage)
    }
    pub(crate) unsafe fn bind(&self, command: vk::CommandBuffer) {
        if self.compute() {
            unsafe {
                self.device.shaders.cmd_bind_shaders(
                    command,
                    &[vk::ShaderStageFlags::COMPUTE],
                    &[self.shaders[0].1],
                );
            }
            return;
        }
        // SAFETY: the caller's contract; the shaders are this device's.
        unsafe {
            self.device.bind_graphics_shaders(command, &self.shaders);
        }
    }
}
impl Drop for ShaderProgram {
    fn drop(&mut self) {
        if self.compute_shader.is_some() {
            return;
        }
        unsafe {
            for (_, shader) in &self.shaders {
                self.device.shaders.destroy_shader(*shader, None);
            }
            self.device.raw.destroy_pipeline_layout(self.layout, None);
        }
    }
}

impl std::fmt::Debug for ShaderProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShaderProgram")
            .field("stages", &self.shaders.len())
            .finish_non_exhaustive()
    }
}

impl jinnxd_shader::spirv::CompiledShaderMetadata for ShaderProgram {
    fn stage_metadata(&self, stage: Stage) -> Option<&ShaderMetadata> {
        match stage {
            Stage::Vertex => self
                .vertex_as_compute()
                .and_then(|p| p.guest_metadata(Stage::Compute))
                .or_else(|| self.guest_metadata(stage)),
            Stage::Geometry => self
                .geometry_as_compute()
                .and_then(|p| p.guest_metadata(Stage::Compute))
                .or_else(|| self.guest_metadata(stage)),
            _ => self.guest_metadata(stage),
        }
    }
}

/// Creation flags every fragment shader of `device` takes. A fragment shader bound while a
/// render pass instance has a shading-rate attachment must be created with the attachment flag,
/// and the flag is valid whenever the device enables attachment rates, so every fragment shader
/// takes it there.
fn fragment_flags(device: &Device) -> vk::ShaderCreateFlagsEXT {
    if device.enabled_features().attachment_fragment_shading_rate {
        vk::ShaderCreateFlagsEXT::FRAGMENT_SHADING_RATE_ATTACHMENT
    } else {
        vk::ShaderCreateFlagsEXT::empty()
    }
}

/// Empty SPIR-V 1.3 fragment shader (`OriginUpperLeft`, no inputs or outputs).
/// An NVN program may have no fragment stage, as depth-only passes do, and a draw binds every
/// stage as its own shader object, so such a program would bind `VK_NULL_HANDLE` for the
/// fragment stage. On NVIDIA `VK_EXT_shader_object`, that bind after a fragment shader that
/// writes `FragDepth` can leave the previous depth-replace state active, so a graphics program
/// without a fragment stage takes this one there, which writes no depth.
#[rustfmt::skip]
const EMPTY_FRAGMENT_SPIRV: &[u32] = &[
    0x0723_0203, // Magic
    0x0001_0300, // SPIR-V 1.3
    0,           // Generator
    5,           // Bound
    0,           // Schema
    (2 << 16) | 17, 1, // OpCapability Shader
    (3 << 16) | 14, 0, 1, // OpMemoryModel Logical GLSL450
    (5 << 16) | 15, 4, 4, 0x6e69_616d, 0, // OpEntryPoint Fragment %4 "main"
    (3 << 16) | 16, 4, 7, // OpExecutionMode %4 OriginUpperLeft
    (2 << 16) | 19, 1, // OpTypeVoid %1
    (3 << 16) | 33, 2, 1, // OpTypeFunction %2 %1
    (5 << 16) | 54, 1, 4, 0, 2, // OpFunction %1 %4 None %2
    (2 << 16) | 248, 3, // OpLabel %3
    (1 << 16) | 253, // OpReturn
    (1 << 16) | 56, // OpFunctionEnd
];

impl PreparedShaderProgram {
    /// The address accesses of the program's stages.
    pub(crate) fn address_accesses(&self) -> usize {
        self.sources
            .iter()
            .map(|source| jinnxd_shader::device_address::address_accesses(&source.words))
            .sum()
    }
    pub(crate) fn compile(
        self,
        cache: Option<&crate::compute::cache::ShaderDiskCache>,
    ) -> Result<Arc<ShaderProgram>> {
        let Self {
            mut owner,
            mut sources,
        } = self;
        let stages = StageSource::stage_mask(&sources);
        let compute = stages == vk::ShaderStageFlags::COMPUTE;
        if !compute
            && owner.device.capabilities().vendor == crate::Vendor::Nvidia
            && !stages.contains(vk::ShaderStageFlags::FRAGMENT)
        {
            // SAFETY: `EMPTY_FRAGMENT_SPIRV` is a valid SPIR-V 1.3 fragment module with no
            // descriptor or push-constant accesses.
            sources.push(unsafe {
                StageSource::new(vk::ShaderStageFlags::FRAGMENT, EMPTY_FRAGMENT_SPIRV.into())?
            });
        }
        let key = owner.descriptors.key();
        let layout = &owner.info.declaration;
        let fragment_flags = fragment_flags(&owner.device);
        let cache_key = cache.map(|_| {
            crate::compute::cache::ShaderDiskCache::binary_key(
                &sources,
                key,
                &layout.push_constants,
                fragment_flags,
            )
        });
        let binaries = cache
            .zip(cache_key.as_deref())
            .and_then(|(cache, key)| cache.binaries(key, sources.len()));

        let set_layouts: Vec<_> = (0..owner.descriptors.key().set_count())
            .map(|set| owner.descriptors.set_layout(set))
            .collect();
        // SAFETY: prepared layouts and validated source allocations outlive every native pointer in this call.
        unsafe {
            // Finish all owning allocations before borrowing native pointers.
            let specialization_storage: Vec<_> =
                sources.iter().map(StageSpecialization::new).collect();
            let specializations: Vec<_> = specialization_storage
                .iter()
                .map(StageSpecialization::info)
                .collect();
            let mut subgroup_sizes: Vec<_> = sources
                .iter()
                .map(|s| {
                    s.required_subgroup_size.map(|required| {
                        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                            .required_subgroup_size(required.size)
                    })
                })
                .collect();
            let mut infos: Vec<_> = sources
                .iter()
                .zip(&mut subgroup_sizes)
                .enumerate()
                .map(|(i, (s, subgroup_size))| {
                    let code = binaries.as_ref().map_or_else(
                        || std::slice::from_raw_parts(s.words.as_ptr().cast(), s.words.len() * 4),
                        |values| values[i].as_slice(),
                    );
                    let mut flags = if compute || sources.len() <= 1 {
                        vk::ShaderCreateFlagsEXT::empty()
                    } else {
                        vk::ShaderCreateFlagsEXT::LINK_STAGE
                    };
                    // A mesh shader runs without a task shader only when
                    // created for that.
                    if s.stage == vk::ShaderStageFlags::MESH_EXT
                        && sources
                            .iter()
                            .all(|source| source.stage != vk::ShaderStageFlags::TASK_EXT)
                    {
                        flags |= vk::ShaderCreateFlagsEXT::NO_TASK_SHADER;
                    }
                    if s.required_subgroup_size
                        .is_some_and(|required| required.full_subgroups)
                    {
                        flags |= vk::ShaderCreateFlagsEXT::REQUIRE_FULL_SUBGROUPS;
                    }
                    if s.stage == vk::ShaderStageFlags::FRAGMENT {
                        flags |= fragment_flags;
                    }
                    let info = vk::ShaderCreateInfoEXT::default()
                        .flags(flags)
                        .stage(s.stage)
                        .next_stage(
                            sources
                                .get(i + 1)
                                .map_or(vk::ShaderStageFlags::empty(), |n| n.stage),
                        )
                        .code_type(if binaries.is_some() {
                            vk::ShaderCodeTypeEXT::BINARY
                        } else {
                            vk::ShaderCodeTypeEXT::SPIRV
                        })
                        .code(code)
                        .name(c"main")
                        .set_layouts(&set_layouts)
                        .push_constant_ranges(&owner.info.declaration.push_constants);
                    let info = match subgroup_size {
                        Some(subgroup_size) => info.push_next(subgroup_size),
                        None => info,
                    };
                    if s.specialization.is_empty() {
                        info
                    } else {
                        info.specialization_info(&specializations[i])
                    }
                })
                .collect();
            let started = std::time::Instant::now();
            let mut from_binary = binaries.is_some();
            let mut result = owner.device.shaders.create_shaders(&infos, None);
            if binaries.is_some()
                && let Err((handles, vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT)) = &result
            {
                if let Some(cache) = cache {
                    cache.reject_binaries();
                }
                for &shader in handles.iter().filter(|s| **s != vk::ShaderEXT::null()) {
                    owner.device.shaders.destroy_shader(shader, None);
                }
                for (info, source) in infos.iter_mut().zip(&sources) {
                    *info = info.code_type(vk::ShaderCodeTypeEXT::SPIRV).code(
                        std::slice::from_raw_parts(
                            source.words.as_ptr().cast(),
                            source.words.len() * 4,
                        ),
                    );
                }
                from_binary = false;
                result = owner.device.shaders.create_shaders(&infos, None);
            }
            match result {
                Ok(shaders) => {
                    owner.shaders = sources.iter().map(|s| s.stage).zip(shaders).collect();
                    crate::shader_statistics::record(from_binary, started.elapsed());
                }
                Err((shaders, error)) => {
                    for shader in shaders.into_iter().filter(|s| *s != vk::ShaderEXT::null()) {
                        owner.device.shaders.destroy_shader(shader, None);
                    }
                    return Err(error.into());
                }
            }
            // Binaries the driver accepted are already saved.
            if !from_binary && let Some((cache, key)) = cache.zip(cache_key.as_deref()) {
                let binaries = owner
                    .shaders
                    .iter()
                    .map(|(_, handle)| owner.device.shaders.get_shader_binary_data(*handle))
                    .collect::<std::result::Result<Vec<_>, _>>();
                if let Ok(binaries) = binaries {
                    cache.store_binaries(key, &binaries);
                }
            }
        }
        Ok(Arc::new(owner))
    }
}

struct StageSpecialization {
    entries: Vec<vk::SpecializationMapEntry>,
    words: Vec<u32>,
}
impl StageSpecialization {
    fn new(source: &StageSource) -> Self {
        let (entries, words) = source
            .specialization
            .iter()
            .enumerate()
            .map(|(index, &(id, bits))| {
                (
                    vk::SpecializationMapEntry::default()
                        .constant_id(id)
                        .offset((index * size_of::<u32>()) as u32)
                        .size(size_of::<u32>()),
                    bits,
                )
            })
            .unzip();
        Self { entries, words }
    }
    fn info(&self) -> vk::SpecializationInfo<'_> {
        // SAFETY: words owns initialized u32 storage and this borrow retains it through native creation.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.words.as_ptr().cast(),
                self.words.len() * size_of::<u32>(),
            )
        };
        vk::SpecializationInfo::default()
            .map_entries(&self.entries)
            .data(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_duplicate_bindings_and_counts_before_native_creation() {
        let limits = vk::PhysicalDeviceLimits {
            max_bound_descriptor_sets: 4,
            max_push_constants_size: 128,
            max_descriptor_set_uniform_buffers: 8,
            max_per_stage_descriptor_uniform_buffers: 8,
            max_per_stage_resources: 8,
            ..Default::default()
        };
        let d = DescriptorDeclaration {
            set: 2,
            binding: 7,
            kind: vk::DescriptorType::UNIFORM_BUFFER,
            count: 1,
            stages: vk::ShaderStageFlags::VERTEX,
            min_size: 16,
        };
        assert!(
            ShaderLayout {
                descriptors: vec![d],
                push_constants: vec![]
            }
            .validate(&limits)
            .is_ok()
        );
        assert!(
            ShaderLayout {
                descriptors: vec![d, d],
                push_constants: vec![]
            }
            .validate(&limits)
            .is_err()
        );
        assert!(
            ShaderLayout {
                descriptors: vec![DescriptorDeclaration { count: 9, ..d }],
                push_constants: vec![]
            }
            .validate(&limits)
            .is_err()
        );
    }
}
