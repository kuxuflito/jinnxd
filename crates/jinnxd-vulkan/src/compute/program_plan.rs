//! Program planning: validated stage sources and complete metadata before
//! any Vulkan object exists.
use super::native::{
    guest_layout, program_layout, shader_stage, validate_graphics_execution,
    validate_guest_capabilities, validate_guest_enabled_features, validate_guest_subgroup,
    validate_program_workgroup,
};
use super::resource_layout::{
    StageInfo, block_form_layout, declared_bindings, transform_feedback_emulated,
};
use super::{CompileLimits, ProgramSource, program_source::ProgramCapture, replacement::Target};
use crate::capabilities::SubgroupSupport;
use crate::graphics::{
    LayoutKind, ProgramMetadata, ShaderLayout, ShaderProgram, StageSource,
    TransformFeedbackBufferDeclaration,
};
use crate::{Device, Error, Result};
use ash::vk;
use jinnxd_shader::{ReservedBindings, Stage, blocks::BufferForm, spirv::ShaderMetadata};
use std::sync::Arc;

/// A program ready for native creation: validated stage sources and complete
/// metadata. Planning creates no Vulkan objects.
pub(super) struct ProgramPlan {
    pub(super) stages: Vec<StageSource>,
    pub(super) kind: LayoutKind,
    pub(super) metadata: Arc<ProgramMetadata>,
    pub(super) companions: Vec<PlannedCompanion>,
    pub(super) guest: bool,
    preparation: super::ProgramPreparationInfo,
    /// The record of a translation this worker made, saved once the program
    /// is created.
    pub(super) translation_record: Option<super::cache::PreparedTranslation>,
    /// A static prewarm translation's record, for the prewarm store once the
    /// program is created.
    pub(super) prewarm_record: Option<super::cache::PrewarmRecord>,
    /// The guest stages and the modules mods replace them with, until `replace_stages`.
    replacements: Option<super::StageReplacements>,
    /// The translated stages of the parts `replace_stages` changed.
    translated: TranslatedParts,
}
/// The translated stages of a program or companion whose stages mods' modules replace, created
/// in its place when the device refuses the modules, and the modules' records, which take the
/// refusal.
pub(super) struct TranslatedPart {
    pub(super) stages: Vec<StageSource>,
    pub(super) metadata: Arc<ProgramMetadata>,
    pub(super) kind: LayoutKind,
    pub(super) replaced: Vec<super::replacement::Replaced>,
}
/// The translated parts of a program whose stages mods' modules replace: the program's own
/// stages, and each companion by its role.
#[derive(Default)]
pub(super) struct TranslatedParts {
    pub(super) program: Option<TranslatedPart>,
    pub(super) companions: Vec<(Stage, TranslatedPart)>,
}
pub(super) struct ProgramPartSources {
    pub stages: Vec<StageSource>,
    pub kind: LayoutKind,
    pub metadata: Arc<ProgramMetadata>,
    /// The part's translated stages when mods' modules replace some of them.
    pub translation: Option<TranslatedPart>,
    pub guest: bool,
    pub record: Option<super::cache::PreparedTranslation>,
    pub prewarm: Option<super::cache::PrewarmRecord>,
}
/// One planned program's own stages, before its companions are attached.
struct PlannedStages {
    sources: Vec<StageSource>,
    layout: ShaderLayout,
    kind: LayoutKind,
    metadata: Vec<(Stage, ShaderMetadata)>,
    local_size: Option<[u32; 3]>,
}
/// A vertex-, geometry- or task-as-compute program planned with its graphics
/// program.
pub(super) struct PlannedCompanion {
    /// The graphics stage the companion runs.
    pub(super) role: Stage,
    pub(super) source: Option<StageSource>,
    pub(super) kind: LayoutKind,
    pub(super) metadata: Arc<ProgramMetadata>,
}
impl ProgramPlan {
    /// Plan a trusted program, or a guest program from its translation.
    pub(super) fn new(
        device: &Device,
        source: &ProgramSource,
        translated: Option<&super::TranslatedProgram>,
        limits: CompileLimits,
    ) -> Result<Self> {
        let mut plan = Self::from_metadata(
            device,
            source,
            translated.map(ProgramInfo::translated),
            limits,
        )?;
        if let Some(translated) = translated {
            plan.set_sources(device, translated, limits)?;
        } else {
            plan.validate_sources(device, limits)?;
        }
        Ok(plan)
    }
    pub(super) fn prepared(
        device: &Device,
        source: &ProgramSource,
        prepared: &super::PreparedGeneration,
        limits: CompileLimits,
    ) -> Result<Self> {
        Self::from_metadata(
            device,
            source,
            Some(ProgramInfo::prepared(prepared)),
            limits,
        )
    }
    fn from_metadata(
        device: &Device,
        source: &ProgramSource,
        translated: Option<ProgramInfo<'_>>,
        limits: CompileLimits,
    ) -> Result<Self> {
        let mut companions = Vec::new();
        let planned = match (&source.capture, translated) {
            (
                ProgramCapture::Trusted {
                    stages,
                    layout,
                    local_size,
                },
                None,
            ) => {
                crate::fault_hooks::trusted_program()?;
                PlannedStages {
                    sources: stages.clone(),
                    layout: layout.clone(),
                    kind: LayoutKind::Minimal,
                    metadata: vec![],
                    local_size: *local_size,
                }
            }
            (
                ProgramCapture::Guest { input, .. },
                Some(ProgramInfo::Compute { metadata, local }),
            ) if input.stages()[0].stage() == Stage::Compute => {
                plan_compute(device, input, metadata, local)?
            }
            (
                ProgramCapture::Guest { input, .. },
                Some(ProgramInfo::Graphics {
                    mut stages,
                    vertex,
                    geometry,
                    task,
                }),
            ) if input.stages()[0].stage() != Stage::Compute => {
                for (role, shader) in [(Stage::Vertex, vertex), (Stage::Geometry, geometry)] {
                    if let Some(shader) = shader {
                        companions.push(plan_companion(device, input, role, shader)?);
                    }
                }
                if let Some(task) = task {
                    companions.push(plan_task_companion(device, input, task)?);
                    // The draws bind the task stage's resources with the other stages', so the
                    // graphics program's layout keeps them.
                    stages.insert(0, (Stage::Task, task));
                }
                plan_graphics(device, input, &stages, vertex.is_some())?
            }
            _ => {
                return Err(Error::InvalidComputeInput(
                    "translation stage group mismatch",
                ));
            }
        };
        validate_plan(device, &planned, &companions, limits)?;
        let PlannedStages {
            sources,
            layout,
            kind,
            metadata,
            local_size,
        } = planned;
        let mut accesses = metadata.clone();
        for companion in &companions {
            for (_, metadata) in companion.metadata.stages() {
                accesses.retain(|(stage, _)| *stage != companion.role);
                accesses.push((companion.role, metadata.clone()));
            }
        }
        let companion = |role| {
            companions
                .iter()
                .find(|companion| companion.role == role)
                .map(|companion| companion.metadata.clone())
        };
        let mut program_metadata = ProgramMetadata::new(
            layout,
            metadata,
            local_size,
            companion(Stage::Vertex),
            companion(Stage::Geometry),
        );
        if let Some(task) = companion(Stage::Task) {
            program_metadata = program_metadata.with_task_as_compute(task);
        }
        let program_metadata = Arc::new(program_metadata);
        Ok(Self {
            stages: sources,
            kind,
            metadata: program_metadata,
            companions,
            guest: matches!(&source.capture, ProgramCapture::Guest { .. }),
            preparation: super::ProgramPreparationInfo::new(accesses, local_size),
            translation_record: None,
            prewarm_record: None,
            replacements: source.replacements().cloned(),
            translated: TranslatedParts::default(),
        })
    }
    /// Transfer one program's source/layout input. Companions and
    /// main have independent native creation and completion.
    pub(super) fn take_role(
        &mut self,
        role: super::linked_program::ProgramRole,
    ) -> ProgramPartSources {
        match role.companion_stage() {
            None => ProgramPartSources {
                stages: std::mem::take(&mut self.stages),
                kind: std::mem::replace(&mut self.kind, LayoutKind::Minimal),
                metadata: self.metadata.clone(),
                translation: self.translated.program.take(),
                guest: self.guest,
                record: self.translation_record.take(),
                prewarm: self.prewarm_record.take(),
            },
            Some(stage) => {
                let index = self
                    .companions
                    .iter()
                    .position(|part| part.role == stage)
                    .expect("planned role");
                self.take_companion(index)
            }
        }
    }
    /// Transfer the next companion with its role.
    pub(super) fn take_next_companion(&mut self) -> Option<(Stage, ProgramPartSources)> {
        let role = self.companions.first()?.role;
        Some((role, self.take_companion(0)))
    }
    /// Transfer the companion at `index`.
    fn take_companion(&mut self, index: usize) -> ProgramPartSources {
        let part = self.companions.remove(index);
        let translated = &mut self.translated.companions;
        ProgramPartSources {
            stages: vec![part.source.expect("generated companion")],
            kind: part.kind,
            metadata: part.metadata,
            translation: translated
                .iter()
                .position(|(role, _)| *role == part.role)
                .map(|index| translated.swap_remove(index).1),
            guest: self.guest,
            record: None,
            prewarm: None,
        }
    }
    /// Runs the modules that replace the program's named stages in place of their translated
    /// modules where their checks for `device` pass and the program stays within `limits`,
    /// writing the translated modules to the dump directory of `cache` (`super::replacement`).
    /// Each part with a replaced stage keeps its translated stages. Runs once the plan has its
    /// sources, before its parts are transferred; a later call changes nothing.
    pub(super) fn replace_stages(
        &mut self,
        device: &crate::Device,
        cache: Option<&super::cache::ShaderDiskCache>,
        limits: CompileLimits,
    ) {
        let Some(replacements) = self.replacements.take() else {
            return;
        };
        let companions: Vec<_> = self
            .companions
            .iter()
            .filter_map(|companion| {
                Some((
                    companion.role,
                    companion.source.as_ref()?,
                    &*companion.metadata,
                ))
            })
            .collect();
        let swaps = replacements.apply((&self.stages, &self.metadata), &companions, device, cache);
        let translated = &mut self.translated;
        for swap in swaps {
            let part = match swap.target {
                Target::Stage(index) => {
                    let part = translated.program.get_or_insert_with(|| TranslatedPart {
                        stages: self.stages.clone(),
                        metadata: self.metadata.clone(),
                        kind: self.kind.clone(),
                        replaced: Vec::new(),
                    });
                    self.stages[index] = swap.source;
                    part
                }
                Target::Companion(role) => {
                    // `apply` names the companions it was given, each with a source.
                    let companion = self
                        .companions
                        .iter_mut()
                        .find(|c| c.role == role)
                        .expect("a swap's companion");
                    let source = companion
                        .source
                        .replace(swap.source)
                        .expect("a swap's companion source");
                    translated.companions.push((
                        role,
                        TranslatedPart {
                            stages: vec![source],
                            metadata: companion.metadata.clone(),
                            kind: companion.kind.clone(),
                            replaced: Vec::new(),
                        },
                    ));
                    &mut translated.companions.last_mut().expect("pushed").1
                }
            };
            part.replaced.push(swap.replaced);
        }
        if let Err(error) = self.validate_sources(device, limits) {
            self.restore(&error);
        }
    }
    /// Puts the translated stages back, recording the refusal `error` against each replaced
    /// module.
    #[cold]
    fn restore(&mut self, error: &Error) {
        let translated = std::mem::take(&mut self.translated);
        let parts = translated
            .program
            .map(|part| (None, part))
            .into_iter()
            .chain(
                translated
                    .companions
                    .into_iter()
                    .map(|(role, part)| (Some(role), part)),
            );
        for (role, part) in parts {
            part.replaced
                .iter()
                .for_each(|replaced| replaced.refuse(error));
            match role {
                None => self.stages = part.stages,
                Some(role) => {
                    if let Some(companion) = self.companions.iter_mut().find(|c| c.role == role) {
                        companion.source = part.stages.into_iter().next();
                    }
                }
            }
        }
    }
    pub(super) fn is_consumed(&self) -> bool {
        self.stages.is_empty() && self.companions.is_empty()
    }
    pub(super) fn metadata(&self) -> &Arc<ProgramMetadata> {
        &self.metadata
    }
    pub(super) fn preparation(&self) -> &super::ProgramPreparationInfo {
        &self.preparation
    }
}
fn plan_compute(
    device: &Device,
    input: &jinnxd_shader::CompilationInput,
    info: &ShaderMetadata,
    local: [u32; 3],
) -> Result<PlannedStages> {
    let (layout, kind, metadata) = compute_layout(device, input, info, Stage::Compute)?;
    Ok(PlannedStages {
        sources: Vec::new(),
        layout,
        kind,
        metadata,
        local_size: Some(local),
    })
}
type ComputedLayout = (ShaderLayout, LayoutKind, Vec<(Stage, ShaderMetadata)>);

/// The layout of a compute program with `info` in `input`'s buffer form, whose bindings take the
/// ranges of guest stage `stage`.
fn compute_layout(
    device: &Device,
    input: &jinnxd_shader::CompilationInput,
    info: &ShaderMetadata,
    stage: Stage,
) -> Result<ComputedLayout> {
    let metadata = vec![(Stage::Compute, info.clone())];
    validate_guest_capabilities(&metadata, &device.features())?;
    validate_guest_enabled_features(&metadata, device.enabled_features())?;
    let mut layout = guest_layout(&metadata, &device.limits(), input.options().buffers)?;
    block_form_layout(device, (input.options().buffers, true), &mut layout)?;
    let declared = declared_bindings(
        input.bindings(),
        ReservedBindings::new(false, false),
        false,
        &[StageInfo {
            stage,
            access: vk::ShaderStageFlags::COMPUTE,
        }],
        &layout,
    );
    let kind = LayoutKind::Guest {
        declared,
        buffers: input.options().buffers,
    };
    Ok((layout, kind, metadata))
}
/// The compute program that runs a mesh pipeline's task stage: in the block form, as the host
/// driver's dispatches, with the task stage's binding ranges, so the stage's bindings bind it.
fn plan_task_companion(
    device: &Device,
    input: &jinnxd_shader::CompilationInput,
    info: &ShaderMetadata,
) -> Result<PlannedCompanion> {
    let (layout, kind, metadata) = compute_layout(device, input, info, Stage::Task)?;
    Ok(PlannedCompanion {
        role: Stage::Task,
        source: None,
        kind,
        metadata: Arc::new(ProgramMetadata::new(layout, metadata, None, None, None)),
    })
}
fn plan_graphics(
    device: &Device,
    input: &jinnxd_shader::CompilationInput,
    stages: &[(Stage, &ShaderMetadata)],
    vertex_as_compute: bool,
) -> Result<PlannedStages> {
    let metadata = stages
        .iter()
        .map(|(stage, metadata)| (*stage, (*metadata).clone()))
        .collect::<Vec<_>>();
    validate_guest_capabilities(&metadata, &device.features())?;
    validate_guest_enabled_features(&metadata, device.enabled_features())?;
    validate_graphics_execution(&metadata, &device.features(), &device.limits())?;
    let mut layout = program_layout(&metadata, &device.limits(), input.options().buffers)?;
    block_form_layout(device, (input.options().buffers, false), &mut layout)?;
    // A geometry stage generated for layer output has no guest binding ranges.
    let guest_geometry = input
        .stages()
        .iter()
        .any(|stage| stage.stage() == Stage::Geometry);
    let stages = metadata
        .iter()
        .map(|(stage, _)| *stage)
        .filter(|&stage| stage != Stage::Geometry || guest_geometry)
        .map(|stage| {
            Ok(StageInfo {
                stage,
                access: shader_stage(stage)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let declared = declared_bindings(
        input.bindings(),
        ReservedBindings::new(transform_feedback_emulated(input), vertex_as_compute),
        vertex_as_compute,
        &stages,
        &layout,
    );
    let kind = LayoutKind::Guest {
        declared,
        buffers: input.options().buffers,
    };
    Ok(PlannedStages {
        sources: Vec::new(),
        layout,
        kind,
        metadata,
        local_size: None,
    })
}
/// A vertex- or geometry-as-compute companion of a graphics program.
fn plan_companion(
    device: &Device,
    input: &jinnxd_shader::CompilationInput,
    role: Stage,
    info: &ShaderMetadata,
) -> Result<PlannedCompanion> {
    let metadata = vec![(Stage::Compute, info.clone())];
    validate_guest_capabilities(&metadata, &device.features())?;
    validate_guest_enabled_features(&metadata, device.enabled_features())?;
    let layout = program_layout(&metadata, &device.limits(), BufferForm::Descriptors)?;
    // The guest stage selects the binding ranges; the compute stage accesses them.
    let declared = declared_bindings(
        input.bindings(),
        ReservedBindings::new(transform_feedback_emulated(input), true),
        true,
        &[StageInfo {
            stage: role,
            access: vk::ShaderStageFlags::COMPUTE,
        }],
        &layout,
    );
    let metadata = Arc::new(ProgramMetadata::new(
        layout,
        metadata,
        Some(COMPANION_LOCAL_SIZE),
        None,
        None,
    ));
    Ok(PlannedCompanion {
        role,
        source: None,
        kind: LayoutKind::Guest {
            declared,
            buffers: input.options().buffers,
        },
        metadata,
    })
}
/// The device limits a planned program and its companions must meet.
fn validate_plan(
    device: &Device,
    planned: &PlannedStages,
    companions: &[PlannedCompanion],
    _limits: CompileLimits,
) -> Result<()> {
    let capabilities = device.capabilities();
    for (stage, metadata) in planned.metadata.iter().chain(
        companions
            .iter()
            .flat_map(|companion| companion.metadata.stages()),
    ) {
        validate_guest_subgroup(*stage, metadata.subgroup.as_ref(), &capabilities.subgroups)?;
    }
    validate_program_workgroup(planned.local_size, &device.limits())?;
    if companions
        .iter()
        .any(|companion| companion.role != Stage::Task)
    {
        validate_program_workgroup(Some(COMPANION_LOCAL_SIZE), &device.limits())?;
    }
    Ok(())
}
/// Local size of the compute programs that run a vertex or geometry stage; a task stage's keeps
/// the task program's.
const COMPANION_LOCAL_SIZE: [u32; 3] = [32, 32, 1];

impl ProgramPlan {
    pub(super) fn set_sources(
        &mut self,
        device: &Device,
        translated: &super::TranslatedProgram,
        limits: CompileLimits,
    ) -> Result<()> {
        let subgroups = &device.capabilities().subgroups;
        self.stages = match translated {
            super::TranslatedProgram::Compute(shader) => {
                vec![stage_source(
                    subgroups,
                    Stage::Compute,
                    shader.words(),
                    shader.metadata(),
                )?]
            }
            super::TranslatedProgram::Graphics(program) => {
                for companion in &mut self.companions {
                    let shader = match companion.role {
                        Stage::Vertex => program.vertex_as_compute(),
                        Stage::Geometry => program.geometry_as_compute(),
                        Stage::Task => program.task_as_compute(),
                        role => unreachable!("no {role:?} companion"),
                    }
                    .expect("prepared companion");
                    companion.source = Some(stage_source(
                        subgroups,
                        Stage::Compute,
                        shader.words(),
                        shader.metadata(),
                    )?);
                }
                program
                    .stages()
                    .iter()
                    .map(|s| stage_source(subgroups, s.stage(), s.words(), s.metadata()))
                    .collect::<Result<Vec<_>>>()?
            }
        };
        self.validate_sources(device, limits)
    }
    fn validate_sources(&self, device: &Device, limits: CompileLimits) -> Result<()> {
        if self
            .stages
            .iter()
            .chain(self.companions.iter().filter_map(|c| c.source.as_ref()))
            .try_fold(0usize, |bytes, stage| {
                bytes.checked_add(stage.words.len().checked_mul(4)?)
            })
            .is_none_or(|bytes| bytes > limits.max_spirv_bytes)
        {
            return Err(Error::InvalidComputeInput("emitted SPIR-V exceeds limit"));
        }
        ShaderProgram::validate_sources(device, &self.stages, &self.metadata.declaration)?;
        for companion in &self.companions {
            ShaderProgram::validate_sources(
                device,
                std::slice::from_ref(companion.source.as_ref().expect("generated companion")),
                &companion.metadata.declaration,
            )?;
        }
        Ok(())
    }
}
fn stage_source(
    subgroups: &SubgroupSupport,
    stage: Stage,
    words: &[u32],
    metadata: &ShaderMetadata,
) -> Result<StageSource> {
    let stage = shader_stage(stage)?;
    // SAFETY: production emission validates SSA, resource accesses and interface declarations.
    let mut source = unsafe { StageSource::new(stage, words.into())? };
    if let Some(required) = metadata
        .subgroup
        .and_then(|subgroup| subgroups.required_size(stage, &subgroup))
    {
        source = source.with_required_subgroup_size(required);
    }
    if let Some(declarations) = &metadata.transform_feedback {
        // SAFETY: the prepared interface plan supplies Xfb mode and its decorated active outputs.
        source = unsafe {
            source.with_transform_feedback(
                declarations
                    .iter()
                    .map(|d| TransformFeedbackBufferDeclaration {
                        buffer: d.buffer,
                        stride: d.stride,
                        data_size: d.data_size,
                    })
                    .collect(),
            )?
        };
    }
    Ok(source)
}

enum ProgramInfo<'a> {
    Compute {
        metadata: &'a ShaderMetadata,
        local: [u32; 3],
    },
    Graphics {
        stages: Vec<(Stage, &'a ShaderMetadata)>,
        vertex: Option<&'a ShaderMetadata>,
        geometry: Option<&'a ShaderMetadata>,
        task: Option<&'a ShaderMetadata>,
    },
}
impl<'a> ProgramInfo<'a> {
    fn translated(program: &'a super::TranslatedProgram) -> Self {
        match program {
            super::TranslatedProgram::Compute(s) => Self::Compute {
                metadata: s.metadata(),
                local: s.local_size(),
            },
            super::TranslatedProgram::Graphics(p) => Self::Graphics {
                stages: p
                    .stages()
                    .iter()
                    .map(|s| (s.stage(), s.metadata()))
                    .collect(),
                vertex: p.vertex_as_compute().map(|s| s.metadata()),
                geometry: p.geometry_as_compute().map(|s| s.metadata()),
                task: p.task_as_compute().map(|s| s.metadata()),
            },
        }
    }
    fn prepared(program: &'a super::PreparedGeneration) -> Self {
        match program {
            super::PreparedGeneration::Compute(s) => Self::Compute {
                metadata: s.metadata(),
                local: s.local_size(),
            },
            super::PreparedGeneration::Graphics(p) => Self::Graphics {
                stages: p
                    .stages()
                    .iter()
                    .map(|s| (s.stage(), s.metadata()))
                    .collect(),
                vertex: p.vertex_as_compute().map(|s| s.metadata()),
                geometry: p.geometry_as_compute().map(|s| s.metadata()),
                task: p.task_as_compute().map(|s| s.metadata()),
            },
        }
    }
}
