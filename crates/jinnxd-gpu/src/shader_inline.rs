//! Inline guest translation, at the draw or dispatch that needs the
//! program. Native creation remains compiler work.
use crate::{
    GpuAddressSpace, GuestResources, ThreedError,
    shader_capture::{ResourceCaptureRequest, ShaderCaptureError},
    shader_live::LiveStageQueries,
};
use jinnxd_shader::{
    CompilationView, QueryError, RecordingQueries, Stage, StageInputQueries, TranslationError,
    spirv::*,
};
use jinnxd_vulkan::{
    compute::{
        ComputeCompiler, GeneratingProgram, InlineProgram, LinkedProgram, PreparedGeneration,
        Priority, ProgramCompileTicket, ProgramLookup, ProgramSelection, ProgramSource,
    },
    gal::ThreadedRenderer,
};
use std::sync::Arc;

type Requests = [(Stage, u64, ResourceCaptureRequest)];
// One value per selected program, consumed by the draw that selected it;
// boxing would add an allocation per selection.
#[expect(
    clippy::large_enum_variant,
    reason = "the selected translation is owned inline until admission consumes it"
)]
enum Prepared {
    /// A program the compiler holds: pending, created or failed.
    Ticket(ProgramCompileTicket),
    Translated(GeneratingProgram),
    /// A stored translation the draw admits for native creation.
    Stored(InlineProgram),
}
/// Selects the compiler's program for `source`, admits a matching stored
/// translation, or translates inline. A translated program's canonical
/// source replaces `source`.
pub(crate) fn select(
    compiler: &ComputeCompiler,
    source: &mut ProgramSource,
    maps: &GpuAddressSpace,
    resources: &mut GuestResources,
    requests: &Requests,
) -> Result<ProgramCompileTicket, ThreedError> {
    match prepare(compiler, source.clone(), maps, resources, requests)? {
        Prepared::Ticket(ticket) => Ok(ticket),
        Prepared::Translated(inline) => {
            let programs = &mut resources.programs;
            if let Some(prewarmer) = &programs.prewarmer
                && let Some(input) = inline.source().captured_input()
            {
                prewarmer.observe(input);
                programs.draw_translations += 1;
            }
            *source = inline.source().clone();
            let admitted = compiler
                .admit_prepared(inline)
                .map_err(ThreedError::backend)?;
            if admitted.saves {
                resources.programs.to_save.enqueue(admitted.ticket.clone());
            }
            Ok(admitted.ticket)
        }
        Prepared::Stored(inline) => {
            let ticket = admit(compiler, source, resources, &inline)?;
            log_served_prepared(resources.programs);
            Ok(ticket)
        }
    }
}
/// Admits a stored translation and queues its ticket for persistence when needed.
fn admit(
    compiler: &ComputeCompiler,
    source: &mut ProgramSource,
    resources: &mut GuestResources,
    inline: &InlineProgram,
) -> Result<ProgramCompileTicket, ThreedError> {
    *source = inline.source().clone();
    let admitted = compiler
        .admit_translated(inline)
        .map_err(ThreedError::backend)?;
    if admitted.saves {
        resources.programs.to_save.enqueue(admitted.ticket.clone());
    }
    Ok(admitted.ticket)
}
/// Logs served-program counts at each power of two and every 256 programs.
fn log_served_prepared(programs: &mut crate::physical_memory::ShaderPrograms) {
    programs.served_prepared += 1;
    let count = programs.served_prepared;
    if count.is_power_of_two() || count.is_multiple_of(256) {
        log::info!(
            target: "Gpu",
            "Shader prewarm: {count} draws served by prepared programs, {} programs translated at draw time",
            programs.draw_translations
        );
    }
}
/// The program a draw or dispatch binds; `None` when it failed, and the draw
/// or dispatch is skipped.
pub(crate) fn bind(
    renderer: &ThreadedRenderer,
    ticket: &ProgramCompileTicket,
) -> Result<Option<Arc<LinkedProgram>>, ThreedError> {
    match renderer
        .select_program(ticket)
        .map_err(ThreedError::backend)?
    {
        ProgramSelection::Linked(program) => Ok(Some(program)),
        ProgramSelection::Failed(_) => Ok(None),
        ProgramSelection::Cancelled => Err(ThreedError::Invalid("shader preparation cancelled")),
    }
}
fn access<E: std::error::Error + Send + Sync + 'static>(error: QueryError<E>) -> ThreedError {
    match error {
        QueryError::Access(error) => ThreedError::backend(error),
        QueryError::Capture(error) => ThreedError::backend(error),
        QueryError::Discovery(error) => ThreedError::backend(error),
    }
}
fn prepare(
    compiler: &ComputeCompiler,
    source: ProgramSource,
    maps: &GpuAddressSpace,
    resources: &GuestResources,
    requests: &Requests,
) -> Result<Prepared, ThreedError> {
    let source = match compiler
        .lookup(source, Priority::Demand)
        .map_err(ThreedError::backend)?
    {
        ProgramLookup::Ready(ticket)
        | ProgramLookup::Joined(ticket)
        | ProgramLookup::Failed(ticket) => return Ok(Prepared::Ticket(ticket)),
        ProgramLookup::Miss(source) => source,
    };
    let owner = resources.channel.memory.clone();
    let memory = owner.device_view();
    let captured = source.captured_input().expect("guest source");
    let isas = captured.stages().iter().chain(captured.vertex_a());
    let providers = requests
        .iter()
        .zip(isas)
        .map(|((stage, address, request), capture)| {
            LiveStageQueries::new(maps, &memory, request, *address, *stage, capture.isa())
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(ThreedError::backend)?;
    let source = source.with_resource_query_journals();
    let input = source.captured_input().expect("guest Maxwell source");
    let count = input.stages().len();
    let bare = CompilationView::new(
        input,
        providers[..count]
            .iter()
            .map(|p| p as &dyn StageInputQueries<AccessError = _>)
            .collect(),
        providers
            .get(count)
            .map(|p| p as &dyn StageInputQueries<AccessError = _>),
    )
    .map_err(ThreedError::backend)?;
    for candidate in compiler.live_failure_candidates(&source) {
        if let Some(ticket) = compiler
            .validate_live_failure(candidate, &bare)
            .map_err(access)?
        {
            return Ok(Prepared::Ticket(ticket));
        }
    }
    if let Some(prewarmer) = &resources.programs.prewarmer
        && let Some(inline) = prewarmer.try_take(input, &bare, None).map_err(access)?
    {
        return Ok(Prepared::Stored(inline));
    }
    let _wait = jinnxd_vulkan::ShaderWait::start();
    let recorders = input
        .stages()
        .iter()
        .chain(input.vertex_a())
        .zip(&providers)
        .map(|(stage, provider)| RecordingQueries::new(stage, provider))
        .collect::<Vec<_>>();
    let view = CompilationView::new(
        input,
        recorders[..count]
            .iter()
            .map(|r| r as &dyn StageInputQueries<AccessError = _>)
            .collect(),
        recorders
            .get(count)
            .map(|r| r as &dyn StageInputQueries<AccessError = _>),
    )
    .map_err(ThreedError::backend)?;
    let translated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if input.stages()[0].stage() == Stage::Compute {
            prepare_compute_view(&view).map(PreparedGeneration::Compute)
        } else {
            prepare_graphics_view(&view).map(PreparedGeneration::Graphics)
        }
    }));
    match translated {
        Ok(Err(TranslationError::Access(error))) => Err(ThreedError::backend(error)),
        Ok(Ok(translated)) => {
            let recorded = view.capture().map_err(ThreedError::backend)?;
            match compiler.finish_preparation(source.clone(), recorded, translated) {
                Ok(inline) => Ok(Prepared::Translated(inline)),
                Err(error) => Ok(rejection(compiler, &source, &view, error)),
            }
        }
        error => {
            let error = match error {
                Ok(Err(TranslationError::Shader(error))) => match compiler.native_device() {
                    Some(device) => device
                        .capabilities()
                        .device_addresses
                        .translation_error(error),
                    None => jinnxd_vulkan::Error::GuestShader(error),
                },
                Err(_) => jinnxd_vulkan::Error::CompilePanicked,
                _ => unreachable!(),
            };
            Ok(rejection(compiler, &source, &view, error))
        }
    }
}

fn rejection(
    compiler: &ComputeCompiler,
    source: &ProgramSource,
    view: &CompilationView<'_, ShaderCaptureError>,
    error: jinnxd_vulkan::Error,
) -> Prepared {
    let failure = view
        .failure_input()
        .and_then(|input| source.clone().with_captured_input(input).ok());
    Prepared::Ticket(compiler.fail_inline(
        failure.as_ref().unwrap_or(source),
        error,
        failure.is_some(),
    ))
}
