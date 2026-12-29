use crate::{
    Error, Result,
    graphics::{ShaderLayout, StageSource},
};
use ash::vk;

/// An immutable stage group captured for asynchronous translation and preparation.
#[derive(Clone, Debug)]
pub struct ProgramSource {
    pub(super) capture: ProgramCapture,
    pub(super) cache_scope: Option<Option<super::ShaderCacheHandle>>,
}
#[derive(Clone, Debug)]
pub(super) enum ProgramCapture {
    Trusted {
        stages: Vec<StageSource>,
        layout: ShaderLayout,
        local_size: Option<[u32; 3]>,
    },
    Guest {
        input: std::sync::Arc<jinnxd_shader::CompilationInput>,
        graphics_dependencies: Option<jinnxd_shader::GraphicsDependencies>,
        /// The guest stages by stage hash and the modules mods replace them with; none for a
        /// program the host driver did not translate.
        replacements: Option<super::StageReplacements>,
    },
}
impl ProgramSource {
    /// Select immutable process policy. Explicit None disables the compiler's
    /// default cache; captures and every typed extension retain this selection.
    pub fn with_cache_handle(mut self, cache: Option<super::ShaderCacheHandle>) -> Self {
        self.cache_scope = Some(cache);
        self
    }
    /// Names the program's guest stages, and the modules that replace them where their checks
    /// pass, when the workers create the program. A trusted program has no guest stage and
    /// keeps none.
    pub fn with_replacements(mut self, stages: super::StageReplacements) -> Self {
        if let ProgramCapture::Guest { replacements, .. } = &mut self.capture {
            *replacements = Some(stages);
        }
        self
    }
    /// The guest stages by stage hash and the modules that replace them.
    pub fn replacements(&self) -> Option<&super::StageReplacements> {
        match &self.capture {
            ProgramCapture::Guest { replacements, .. } => replacements.as_ref(),
            ProgramCapture::Trusted { .. } => None,
        }
    }
    /// Whether this and `other` replace the same stages with the same modules.
    pub(super) fn same_replacements(&self, other: &Self) -> bool {
        super::StageReplacements::same_modules(self.replacements(), other.replacements())
    }
    /// Code equality has already been established by the complete stage-ID tuple.
    /// Resolves uncaptured CB1 words and texture descriptors from `queries` (one per stage,
    /// followed by vertex A when present).
    pub(super) fn matches_prepared_specialization_with<E>(
        &self,
        other: &Self,
        program: &crate::graphics::ProgramMetadata,
        queries: &[&dyn jinnxd_shader::StageInputQueries<AccessError = E>],
    ) -> bool {
        use jinnxd_shader::{GraphicsDependencies, Stage};
        let (
            ProgramCapture::Guest {
                input: a,
                graphics_dependencies,
                ..
            },
            ProgramCapture::Guest { input: b, .. },
        ) = (&self.capture, &other.capture)
        else {
            return self == other;
        };
        if !self.same_replacements(other) {
            return false;
        }
        if a.host() != b.host()
            || a.bindings() != b.bindings()
            || a.options() != b.options()
            || a.stages().len() != b.stages().len()
        {
            return false;
        }
        let dependencies =
            graphics_dependencies.unwrap_or_else(|| GraphicsDependencies::from_compiled(program));
        for (index, (old, new)) in a.stages().iter().zip(b.stages()).enumerate() {
            if old.isa() != new.isa()
                || old.stage() != new.stage()
                || old.raw_graphics_header() != new.raw_graphics_header()
            {
                return false;
            }
            let metadata = match old.stage() {
                Stage::Vertex => program
                    .vertex_as_compute()
                    .and_then(|p| p.guest_metadata(Stage::Compute))
                    .or_else(|| program.guest_metadata(Stage::Vertex)),
                Stage::Geometry => program
                    .geometry_as_compute()
                    .and_then(|p| p.guest_metadata(Stage::Compute))
                    .or_else(|| program.guest_metadata(Stage::Geometry)),
                stage => program.guest_metadata(stage),
            };
            let Some(metadata) = metadata else {
                return false;
            };
            let query = queries.get(index).copied();
            // Successful retained inputs normalize static-prewarm parameters once
            // in CompilationInput::specialization_only before publication.
            if !dependencies.matches_parameters(old.parameters(), new.parameters())
                || !old.discovery().matches_cb1_with(
                    new.discovery(),
                    &metadata.source_cb1_words,
                    |offset| query.and_then(|q| q.cb1_word(offset).ok()),
                )
                || !old.resources().matches_specialization_with(
                    new.resources(),
                    &metadata.textures,
                    &metadata.images,
                    |key| query.and_then(|q| q.texture(key).ok()),
                    |key| query.and_then(|q| q.texture_comparison(key).ok().flatten()),
                )
            {
                return false;
            }
        }
        match (a.vertex_a(), b.vertex_a()) {
            (None, None) => true,
            (Some(a_va), Some(b_va)) => {
                program
                    .guest_metadata(Stage::Vertex)
                    .is_some_and(|metadata| {
                        let query = queries.get(a.stages().len()).copied();
                        a_va.isa() == b_va.isa()
                            && a_va.raw_graphics_header() == b_va.raw_graphics_header()
                            && dependencies.matches_parameters(a_va.parameters(), b_va.parameters())
                            && a_va.discovery().matches_cb1_with(
                                b_va.discovery(),
                                &metadata.source_cb1_words,
                                |offset| query.and_then(|q| q.cb1_word(offset).ok()),
                            )
                            && a_va.resources().matches_specialization_with(
                                b_va.resources(),
                                &metadata.textures,
                                &metadata.images,
                                |key| query.and_then(|q| q.texture(key).ok()),
                                |key| query.and_then(|q| q.texture_comparison(key).ok().flatten()),
                            )
                    })
            }
            _ => false,
        }
    }
    /// A request joins this pending program when this is a translation's
    /// canonical capture (only the values it read: no guest snapshot or
    /// static guess) and the request's capture matches it, as the disk cache
    /// matches its records (`CompilationInput::matches_canonical`).
    pub(super) fn joined_by(&self, request: &Self) -> bool {
        match (self.captured_input(), request.captured_input()) {
            (Some(pending), Some(captured)) => {
                self.same_replacements(request)
                    && !self.is_static_prewarm()
                    && pending
                        .stages()
                        .iter()
                        .chain(pending.vertex_a())
                        .all(|stage| !stage.resources().has_guest_snapshot())
                    && pending.matches_canonical(captured)
            }
            _ => false,
        }
    }
    /// Restore a tracked capture while retaining its process cache policy.
    pub fn with_captured_input(mut self, input: jinnxd_shader::CompilationInput) -> Result<Self> {
        let ProgramCapture::Guest {
            input: capture,
            graphics_dependencies,
            ..
        } = &mut self.capture
        else {
            return Err(Error::InvalidComputeInput(
                "trusted program has no guest captures",
            ));
        };
        *capture = std::sync::Arc::new(input);
        *graphics_dependencies = None;
        Ok(self)
    }
    pub fn canonical_translation(
        &self,
        translated: &impl jinnxd_shader::spirv::CompiledShaderMetadata,
    ) -> Self {
        let input = self.captured_input().expect("guest translation source");
        Self {
            cache_scope: self.cache_scope.clone(),
            capture: ProgramCapture::Guest {
                input: std::sync::Arc::new(input.specialization_only(translated)),
                graphics_dependencies: Some(jinnxd_shader::GraphicsDependencies::from_compiled(
                    translated,
                )),
                replacements: self.replacements().cloned(),
            },
        }
    }
    pub(super) fn specialization_only(&self, program: &crate::graphics::ProgramMetadata) -> Self {
        match &self.capture {
            ProgramCapture::Guest {
                input,
                replacements,
                ..
            } => Self {
                cache_scope: self.cache_scope.clone(),
                capture: ProgramCapture::Guest {
                    input: std::sync::Arc::new(input.specialization_only(program)),
                    graphics_dependencies: Some(
                        jinnxd_shader::GraphicsDependencies::from_compiled(program),
                    ),
                    replacements: replacements.clone(),
                },
            },
            _ => self.clone(),
        }
    }
    /// Records the final capture's discovery reads. An earlier capture can
    /// contain only a code prefix; it cannot identify the failed program.
    pub(super) fn failure_identities(&self) -> Vec<jinnxd_shader::CompilationInput> {
        self.captured_input()
            .and_then(|input| input.failure_identity(input))
            .into_iter()
            .collect()
    }
    pub fn with_resource_query_journals(mut self) -> Self {
        if let ProgramCapture::Guest {
            input,
            replacements,
            ..
        } = &self.capture
        {
            self.capture = ProgramCapture::Guest {
                input: std::sync::Arc::new(input.as_ref().clone().with_resource_query_journals()),
                graphics_dependencies: None,
                replacements: replacements.clone(),
            };
        }
        self
    }
    pub(super) fn is_static_prewarm(&self) -> bool {
        self.captured_input().is_some_and(|input| {
            input
                .stages()
                .iter()
                .any(|stage| stage.resources().is_static_prewarm())
        })
    }
    pub fn captured_input(&self) -> Option<&jinnxd_shader::CompilationInput> {
        match &self.capture {
            ProgramCapture::Guest { input, .. } => Some(input),
            _ => None,
        }
    }
    /// A different storage-buffer alignment specialization of the same capture.
    pub fn with_unaligned_storage_buffers(mut self, unaligned: bool) -> Result<Self> {
        let ProgramCapture::Guest {
            input,
            replacements,
            ..
        } = self.capture
        else {
            return Err(Error::InvalidComputeInput(
                "trusted program has no guest specialization",
            ));
        };
        self.capture = ProgramCapture::Guest {
            input: std::sync::Arc::new(
                input
                    .as_ref()
                    .clone()
                    .with_unaligned_storage_buffers(unaligned),
            ),
            graphics_dependencies: None,
            replacements,
        };
        Ok(self)
    }
    /// Capture a guest compute stage or linked graphics group without translating it.
    /// Descriptor discovery and specialization validation run on compiler workers.
    pub fn guest(input: jinnxd_shader::CompilationInput) -> Result<Self> {
        use jinnxd_shader::Stage;
        let supported = matches!(input.stages(), [compute] if compute.stage() == Stage::Compute)
            || input.is_graphics_group();
        if !supported {
            return Err(Error::InvalidComputeInput("unsupported guest stage group"));
        }
        Ok(Self {
            cache_scope: None,
            capture: ProgramCapture::Guest {
                input: std::sync::Arc::new(input),
                graphics_dependencies: None,
                replacements: None,
            },
        })
    }
    /// # Safety
    /// Modules must satisfy StageSource's trusted SPIR-V contract with this complete
    /// layout and enabled device features. Compute local size must match the module.
    pub unsafe fn new(
        mut stages: Vec<StageSource>,
        mut layout: ShaderLayout,
        local_size: Option<[u32; 3]>,
    ) -> Result<Self> {
        stages.sort_by_key(|s| s.stage.as_raw());
        layout.descriptors.sort_by_key(|d| (d.set, d.binding));
        layout
            .push_constants
            .sort_by_key(|p| (p.stage_flags.as_raw(), p.offset, p.size));
        let compute = stages.len() == 1 && stages[0].stage == vk::ShaderStageFlags::COMPUTE;
        if stages.is_empty()
            || compute != local_size.is_some()
            || local_size.is_some_and(|s| s.contains(&0))
        {
            return Err(Error::InvalidComputeInput("invalid program local size"));
        }
        // Own compact captures: accounting includes every retained word and declaration.
        let stages = stages
            .into_iter()
            .map(|s| StageSource {
                stage: s.stage,
                words: s.words.iter().copied().collect(),
                specialization: s.specialization,
                transform_feedback: s
                    .transform_feedback
                    .map(|buffers| buffers.into_iter().collect()),
                required_subgroup_size: s.required_subgroup_size,
            })
            .collect();
        Ok(Self {
            cache_scope: None,
            capture: ProgramCapture::Trusted {
                stages,
                layout: ShaderLayout {
                    descriptors: layout.descriptors.into_iter().collect(),
                    push_constants: layout.push_constants.into_iter().collect(),
                },
                local_size,
            },
        })
    }
    pub(super) fn stage_count(&self) -> usize {
        match &self.capture {
            ProgramCapture::Trusted { stages, .. } => stages.len(),
            ProgramCapture::Guest { input, .. } => {
                let stages = input.stages();
                if stages
                    .first()
                    .is_some_and(|stage| stage.stage() == jinnxd_shader::Stage::Compute)
                {
                    return stages.len();
                }
                // Discovery runs on the worker. Reserve its possible extra artifacts
                // from captured host policy without decoding guest instructions here.
                let geometry = stages
                    .iter()
                    .any(|stage| stage.stage() == jinnxd_shader::Stage::Geometry);
                let compute = !input.host().vertex_store_and_atomics
                    || (geometry && !input.host().geometry_shaders);
                let layer = !geometry && !input.host().layer_vertex_tessellation;
                stages.len() + usize::from(compute) + usize::from(layer)
            }
        }
    }
    pub fn input_bytes(&self) -> Option<usize> {
        let (stages, layout) = match &self.capture {
            ProgramCapture::Trusted { stages, layout, .. } => (stages, layout),
            ProgramCapture::Guest { input, .. } => {
                return input.input_bytes()?.checked_add(size_of::<Self>());
            }
        };
        let words = stages.iter().try_fold(0usize, |n, s| {
            n.checked_add(s.words.len().checked_mul(4)?)?
                .checked_add(
                    s.specialization
                        .len()
                        .checked_mul(size_of::<(u32, u32)>())?,
                )?
                .checked_add(s.transform_feedback.as_ref().map_or(Some(0), |buffers| {
                    buffers.capacity().checked_mul(size_of::<
                        crate::graphics::TransformFeedbackBufferDeclaration,
                    >())
                })?)
        })?;
        words
            .checked_add(size_of::<Self>())?
            .checked_add(
                stages
                    .capacity()
                    .checked_mul(std::mem::size_of::<StageSource>())?,
            )?
            .checked_add(
                layout
                    .descriptors
                    .capacity()
                    .checked_mul(std::mem::size_of::<crate::graphics::DescriptorDeclaration>())?,
            )?
            .checked_add(
                layout
                    .push_constants
                    .capacity()
                    .checked_mul(std::mem::size_of::<vk::PushConstantRange>())?,
            )
    }
}
impl PartialEq for ProgramSource {
    fn eq(&self, other: &Self) -> bool {
        if self.cache_scope != other.cache_scope || !self.same_replacements(other) {
            return false;
        }
        let (
            ProgramCapture::Trusted {
                stages,
                layout,
                local_size,
            },
            ProgramCapture::Trusted {
                stages: other_stages,
                layout: other_layout,
                local_size: other_local_size,
            },
        ) = (&self.capture, &other.capture)
        else {
            return matches!((&self.capture, &other.capture), (ProgramCapture::Guest { input: a, .. }, ProgramCapture::Guest { input: b, .. }) if std::sync::Arc::ptr_eq(a, b) || a == b);
        };
        stages == other_stages
            && local_size == other_local_size
            && layout.descriptors == other_layout.descriptors
            && layout.push_constants.len() == other_layout.push_constants.len()
            && layout
                .push_constants
                .iter()
                .zip(&other_layout.push_constants)
                .all(|(a, b)| {
                    (a.stage_flags, a.offset, a.size) == (b.stage_flags, b.offset, b.size)
                })
    }
}
impl Eq for ProgramSource {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specialization_capture_accounts_exact_retained_values() {
        let words = include_bytes!("../../tests/shaders/specialization.comp.spv")
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        let stage = unsafe { StageSource::new(vk::ShaderStageFlags::COMPUTE, words).unwrap() };
        let layout = ShaderLayout {
            descriptors: vec![crate::graphics::DescriptorDeclaration {
                set: 0,
                binding: 0,
                kind: vk::DescriptorType::STORAGE_BUFFER,
                count: 1,
                stages: vk::ShaderStageFlags::COMPUTE,
                min_size: 8,
            }],
            push_constants: vec![],
        };
        let plain = unsafe {
            ProgramSource::new(vec![stage.clone()], layout.clone(), Some([1; 3])).unwrap()
        };
        let specialized = unsafe {
            ProgramSource::new(
                vec![
                    stage
                        .with_specialization(vec![(0, 26), (1, 7.5f32.to_bits())])
                        .unwrap(),
                ],
                layout,
                Some([1; 3]),
            )
            .unwrap()
        };
        assert_eq!(
            specialized.input_bytes().unwrap() - plain.input_bytes().unwrap(),
            16
        );
    }
}
