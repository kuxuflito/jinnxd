//! Programs a host driver binds: the shared compiler looks a program up by its captured input
//! and, on a miss, translates it inline with the driver's answers to the translator's queries,
//! as the emulated GPU does at its draws (`shader_inline`). The compiler keys the translation by
//! what it read.
use crate::host_driver::HostDriverError;
use crate::{CreatedProgram, HostDriverContext};
use jinnxd_shader::{
    AddressTranslation, AlphaTest, BindingPolicy, CompilationInput, CompilationView,
    CompileOptions, GraphicsState, HostCapabilities, InputTopology, QueryError, RecordingQueries,
    Stage, StageInputQueries, TaskStage, Tessellation, TranslationError,
    blocks::BufferForm,
    spirv::{prepare_compute_view, prepare_graphics_view},
};
use jinnxd_vulkan::compute::{
    LinkedProgram, PreparedGeneration, Priority, ProgramCompileTicket, ProgramLookup,
    ProgramSelection, ProgramSource, StageReplacements,
};
use std::sync::Arc;

/// How the host driver translates guest programs on a device: every translation parameter
/// besides each program's code, state and resources. Preparing shaders for a game the host
/// driver runs translates with these parameters, so the driver can take the prepared programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostDriverTranslation {
    /// The device capabilities translations are made for.
    pub host: HostCapabilities,
    /// Where a translation's resources are bound.
    pub bindings: BindingPolicy,
    /// The constant buffer slot that bound texture handles are read from.
    pub handle_slot: u8,
    /// How a translation reads the game's buffers.
    pub buffers: BufferForm,
    /// How a translation turns a GPU address into a host address.
    pub address_translation: AddressTranslation,
    /// How a mesh pipeline's task program is translated.
    pub task_stage: TaskStage,
    /// The banks a constant load whose bank is chosen at run time selects among.
    pub selectable_banks: u32,
    /// Whether the device aligns storage buffers more coarsely than games place them.
    pub unaligned_storage_buffers: bool,
}

/// The graphics state the host driver translates with before the game binds any state. The
/// driver pushes the point size, the alpha test value and the primitive id halving
/// (`pushed_values`), and the stage that sets the point size starts by writing the pushed one,
/// so no translation takes those from the state; the driver never changes the fields it does not
/// set from bound state.
pub fn host_driver_initial_state() -> GraphicsState {
    GraphicsState {
        early_z_force: false,
        topology: InputTopology::Triangles,
        tessellation: Tessellation::default(),
        alpha_to_coverage: false,
        alpha_to_coverage_dither: false,
        viewport_transform_disabled: false,
        depth_mode: false,
        program_point_size: false,
        point_size_bits: 0,
        alpha_test: AlphaTest::Always,
        alpha_test_reference_bits: 0,
        attribute_types: [0; 32],
        constant_buffer_draw_parameters: false,
        indirect_draw_parameters: false,
        fragment_output_types: [0; 8],
        dual_source_blend: false,
        y_negate: false,
        origin_upper_left: true,
        halve_primitive_id: false,
        viewport_swizzle: 0,
        mesh: None,
    }
}
impl HostDriverTranslation {
    /// The compile options of a program whose first stage is `stage`.
    pub fn options(&self, stage: Stage) -> CompileOptions {
        CompileOptions {
            analyze_vertex_inputs: stage != Stage::Compute,
            pool_handles: Some(self.handle_slot),
            buffers: self.buffers,
            address_translation: self.address_translation,
            task_stage: self.task_stage,
        }
    }
    /// The host driver's capture `stored`, translated on this or another device, with these
    /// parameters.
    pub(crate) fn retarget(&self, stored: CompilationInput) -> Option<CompilationInput> {
        let options = self.options(stored.stages().first()?.stage());
        let input = stored.retarget(self.host, self.bindings, options)?;
        Some(input.with_read_storage_buffer_alignment(self.unaligned_storage_buffers))
    }
    /// The parameters as bytes that differ exactly when the parameters do, which key the
    /// programs prepared with them.
    pub(crate) fn key(&self) -> Vec<u8> {
        serde_json::to_vec(&(
            self.host,
            self.bindings,
            self.options(Stage::Vertex),
            self.selectable_banks,
            self.unaligned_storage_buffers,
        ))
        .expect("translation parameters serialize")
    }
}

impl HostDriverContext<'_> {
    /// The linked program of `input`, whose guest stages `replacements` names. `queries`
    /// answers the reads of each stage, followed by vertex A when present. `created` gives the
    /// program made ready before this draw, if any, once the compiler has none for it.
    pub fn program<E: std::error::Error + Send + Sync + 'static>(
        &mut self,
        input: CompilationInput,
        replacements: StageReplacements,
        queries: &[&dyn StageInputQueries<AccessError = E>],
        created: impl FnOnce() -> Option<Arc<CreatedProgram>>,
    ) -> Result<Arc<LinkedProgram>, HostDriverError> {
        let source = ProgramSource::guest(input)?
            .with_cache_handle(self.shader_cache.clone())
            .with_replacements(replacements);
        let ticket = match self
            .compiler
            .lookup_with_queries(source, queries, Priority::Demand)?
        {
            ProgramLookup::Ready(ticket)
            | ProgramLookup::Joined(ticket)
            | ProgramLookup::Failed(ticket) => ticket,
            ProgramLookup::Miss(source) => {
                match self.made_ready(&source, queries, created().as_deref())? {
                    Some(ticket) => ticket,
                    None => {
                        let _wait = jinnxd_vulkan::ShaderWait::start();
                        self.translate(source, queries)?
                    }
                }
            }
        };
        match self.gal.select_program(&ticket)? {
            ProgramSelection::Linked(program) => Ok(program),
            ProgramSelection::Failed(error) => Err(error.into()),
            ProgramSelection::Cancelled => Err(Box::new(HostProgramError::Cancelled)),
        }
    }
    /// The program `created`, or a prepared one, when it serves `source`.
    #[cold]
    #[inline(never)]
    fn made_ready<E: std::error::Error + Send + Sync + 'static>(
        &mut self,
        source: &ProgramSource,
        queries: &[&dyn StageInputQueries<AccessError = E>],
        created: Option<&CreatedProgram>,
    ) -> Result<Option<ProgramCompileTicket>, HostDriverError> {
        let input = source.captured_input().expect("guest source");
        let stage_count = input.stages().len();
        let view = CompilationView::new(
            input,
            queries[..stage_count].to_vec(),
            queries.get(stage_count).copied(),
        )?;
        if let Some(created) = created
            && let Some(ticket) = created.demand(self.compiler, &view).map_err(query_error)?
        {
            return Ok(Some(ticket));
        }
        self.prepared(source, &view, created)
    }
    /// Admits the prepared program that serves `source`, when preparing shaders stored one
    /// whose code matches and whose recorded state and resources the driver's current state
    /// answers. The program names its guest stages as `source` does, so the modules that replace
    /// them run in it. `refused` does not serve `source`.
    fn prepared<E: std::error::Error + Send + Sync + 'static>(
        &mut self,
        source: &ProgramSource,
        view: &CompilationView<'_, E>,
        refused: Option<&CreatedProgram>,
    ) -> Result<Option<ProgramCompileTicket>, HostDriverError> {
        let Some(prewarmer) = self.prewarmer else {
            return Ok(None);
        };
        let input = source.captured_input().expect("guest source");
        let Some(mut inline) = prewarmer
            .try_take(input, view, refused)
            .map_err(query_error)?
        else {
            return Ok(None);
        };
        if let Some(replacements) = source.replacements() {
            inline = inline.with_replacements(replacements.clone());
        }
        let admitted = self.compiler.admit_translated_on_workers(&inline)?;
        if admitted.saves {
            self.shader_saves.enqueue(admitted.ticket.clone());
        }
        Ok(Some(admitted.ticket))
    }
    /// Translates `source` inline and admits it for native creation; a translation the
    /// translator rejects is recorded as failed.
    #[cold]
    #[inline(never)]
    fn translate<E: std::error::Error + Send + Sync + 'static>(
        &mut self,
        source: ProgramSource,
        queries: &[&dyn StageInputQueries<AccessError = E>],
    ) -> Result<ProgramCompileTicket, HostDriverError> {
        let source = source.with_resource_query_journals();
        let input = source.captured_input().expect("guest source");
        let stage_count = input.stages().len();
        let recorders: Vec<_> = input
            .stages()
            .iter()
            .chain(input.vertex_a())
            .zip(queries)
            .map(|(stage, provider)| RecordingQueries::new(stage, *provider))
            .collect();
        let regular = recorders.iter().take(stage_count);
        let view = CompilationView::new(
            input,
            regular
                .map(|recorder| recorder as &dyn StageInputQueries<AccessError = E>)
                .collect(),
            recorders
                .get(stage_count)
                .map(|recorder| recorder as &dyn StageInputQueries<AccessError = E>),
        )?;
        let translated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if input.stages()[0].stage() == Stage::Compute {
                prepare_compute_view(&view).map(PreparedGeneration::Compute)
            } else {
                prepare_graphics_view(&view).map(PreparedGeneration::Graphics)
            }
        }));
        let error = match translated {
            Ok(Ok(translated)) => {
                let recorded = view.capture()?;
                match self
                    .compiler
                    .finish_preparation(source.clone(), recorded, translated)
                {
                    Ok(inline) => {
                        let admitted = self.compiler.admit_prepared_on_workers(inline)?;
                        if admitted.saves {
                            self.shader_saves.enqueue(admitted.ticket.clone());
                        }
                        return Ok(admitted.ticket);
                    }
                    Err(error) => error,
                }
            }
            Ok(Err(TranslationError::Access(error))) => return Err(error.into()),
            Ok(Err(TranslationError::Shader(error))) => jinnxd_vulkan::Error::GuestShader(error),
            Err(_) => jinnxd_vulkan::Error::CompilePanicked,
        };
        log::warn!(target: "Nvn", "a program failed to translate: {error}");
        Ok(self.compiler.fail_inline(&source, error, false))
    }
}

/// The error of a query that a prepared program's lookup made.
fn query_error<E: std::error::Error + Send + Sync + 'static>(
    error: QueryError<E>,
) -> HostDriverError {
    match error {
        QueryError::Access(error) => Box::new(error),
        QueryError::Capture(error) => Box::new(error),
        QueryError::Discovery(error) => Box::new(error),
    }
}

/// A program the host driver asked for that preparation did not produce.
#[derive(Debug)]
pub(crate) enum HostProgramError {
    /// The renderer cancelled the program's preparation, as it does when it shuts down.
    Cancelled,
}
impl std::fmt::Display for HostProgramError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => formatter.write_str("shader preparation cancelled"),
        }
    }
}
impl std::error::Error for HostProgramError {}
