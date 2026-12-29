//! Shader selection: the channel's current program, kept while its shader
//! registers stay clean, and the process's programs by stage addresses and
//! by stage code.
use super::*;
use crate::code_watch::WatchedProgram;
use crate::program_reuse::StageCode;
use crate::shader_hash_table::{
    PartitionedHashTable, ShaderCodeAccessor, ShaderSpecializationList,
};
use jinnxd_kernel::DeviceMemoryView;
use jinnxd_shader::{GraphicsDependencies, StageParameters};
use std::collections::HashMap;

/// The code address of each program register bank, zero when disabled.
pub(super) type ShaderAddresses = [u64; 6];

/// A selected graphics program with the state used to check its reuse.
/// Native creation may fail, in which case its draws are skipped.
pub(crate) struct CachedGraphicsProgram {
    program: ProgramCompileTicket,
    source: ProgramSource,
    /// Each stage's code with its program register bank.
    code: Vec<(usize, StageCode)>,
    unaligned: Option<bool>,
    graphics_usage: GraphicsDependencies,
}
impl CachedGraphicsProgram {
    /// The program `program` translated from `source`, checked against the
    /// canonical translation capture. `None` for a rejected translation,
    /// which has no program metadata to check a later selection against;
    /// the compiler's failure records answer it.
    fn new(program: ProgramCompileTicket, source: &ProgramSource) -> Option<Self> {
        let linked = program.planned_program()?;
        let source = source.canonical_translation(linked.as_ref());
        let input = source.captured_input()?;
        let layout = preparation::BankLayout::of_input(input);
        let code = input
            .stages()
            .iter()
            .map(|stage| {
                Some((
                    layout.program_bank(stage.stage()).ok()?,
                    StageCode::new(stage),
                ))
            })
            .chain(
                input
                    .vertex_a()
                    .map(|stage| Some((preparation::VERTEX_A_BANK, StageCode::new(stage)))),
            )
            .chain(
                input
                    .stages()
                    .iter()
                    .find_map(pass_through_header)
                    .map(Some),
            )
            .collect::<Option<Vec<_>>>()?;
        let unaligned = input.unaligned_storage_buffers();
        Some(Self {
            program,
            code,
            unaligned,
            graphics_usage: GraphicsDependencies::from_compiled(linked.as_ref()),
            source,
        })
    }
    /// The storage buffer alignment the program binds on `channel`: the one it
    /// was translated with, or the channel's when it declares no storage
    /// buffers.
    fn unaligned_on(&self, channel: &crate::guest_resources::ChannelResources) -> bool {
        self.unaligned
            .unwrap_or_else(|| channel.has_unaligned_storage_buffers())
    }
}
/// The geometry bank's code of a mesh `stage` with a pass-through header,
/// so that both program tables compare the header with guest memory.
fn pass_through_header(stage: &jinnxd_shader::StageCapture) -> Option<(usize, StageCode)> {
    let StageParameters::Graphics { header, .. } = stage.parameters() else {
        return None;
    };
    let words = header.primitive_header.as_ref()?;
    Some((
        preparation::GEOMETRY_BANK,
        StageCode::pass_through_header(words, stage.isa()),
    ))
}
/// The last program selected for each set of stage addresses, shared by
/// the process's channels.
#[derive(Default)]
pub(crate) struct GraphicsPrograms(HashMap<ShaderAddresses, WatchedProgram<CachedGraphicsProgram>>);

/// Graphics programs indexed by the guest code of each stage, retained
/// until the process ends.
#[derive(Default)]
pub(crate) struct ShaderCacheHashTable {
    /// The code IDs of each program register bank.
    stages: [IdCache; 6],
    /// Programs indexed by the code ID of each register bank.
    programs: HashMap<[u32; 6], ShaderSpecializationList<CachedGraphicsProgram>>,
}
/// An ID for each distinct code sequence in one bank, counted from one;
/// zero stands for a disabled bank.
#[derive(Default)]
struct IdCache {
    codes: PartitionedHashTable<u32>,
    last: u32,
}
impl IdCache {
    fn add(&mut self, code: &Arc<[u8]>) -> u32 {
        let last = &mut self.last;
        self.codes
            .get_or_add(code, || {
                *last += 1;
                *last
            })
            .copied()
            .unwrap_or(0)
    }
}
impl ShaderCacheHashTable {
    /// Retain a translated program with capture metadata for later reuse.
    /// Return `None` when its translation cannot be retained.
    pub(crate) fn add(
        &mut self,
        program: ProgramCompileTicket,
        source: &ProgramSource,
    ) -> Option<Arc<CachedGraphicsProgram>> {
        let cached = Arc::new(CachedGraphicsProgram::new(program, source)?);
        let mut ids = [0; 6];
        for (bank, code) in &cached.code {
            ids[*bank] = self.stages[*bank].add(code.bytes());
        }
        self.programs.entry(ids).or_default().add(cached.clone());
        Some(cached)
    }
    /// Find programs translated from the guest code at the stage addresses.
    /// The caller checks the candidates' specialization state.
    fn try_find(
        &self,
        addresses: &ShaderAddresses,
        isa: jinnxd_shader::ShaderIsa,
        maps: &GpuAddressSpace,
        memory: &DeviceMemoryView,
    ) -> Option<&ShaderSpecializationList<CachedGraphicsProgram>> {
        let layout = crate::shader_capture::ProgramLayout::Graphics(isa);
        let mut ids = [0; 6];
        for ((id, stage), &address) in ids.iter_mut().zip(&self.stages).zip(addresses) {
            if address != 0 {
                *id = *stage
                    .codes
                    .try_find(&mut ShaderCodeAccessor::new(maps, memory, address, layout))?;
            }
        }
        self.programs.get(&ids)
    }
}

/// The channel's current program and the engine state it was last checked
/// against.
pub(super) struct ShaderSelection {
    stamp: crate::threed::ShaderStamp,
    primitive: u32,
    draw_parameters: bool,
    cached: Arc<CachedGraphicsProgram>,
    ready: PreparedProgram,
}
impl ShaderSelection {
    pub(super) fn source(&self) -> &ProgramSource {
        &self.cached.source
    }
}
pub(super) enum SelectionReuse {
    Miss,
    /// The current program; its shader registers are unchanged.
    Current(PreparedProgram),
    /// The program cached for the new stage addresses.
    Cached(PreparedProgram),
}
impl ThreedExecutor {
    /// Retain the translated program in the code table and address table,
    /// and select it for the channel.
    pub(super) fn retain_selection(
        &mut self,
        state: &ThreedSnapshot,
        ready: PreparedProgram,
        resources: &mut GuestResources,
    ) -> Result<(), ThreedError> {
        self.selection = None;
        let (Some(program), Some(source)) = (&self.program, &self.source) else {
            return Ok(());
        };
        let Some(cached) = resources
            .programs
            .graphics_shader_cache
            .add(program.clone(), source)
        else {
            return Ok(());
        };
        resources.programs.graphics.0.insert(
            preparation::shader_addresses(state)?,
            WatchedProgram::new(cached.clone()),
        );
        self.select(state, cached, ready, resources.channel);
        Ok(())
    }
    /// Drop the current selection after texture specialization or storage
    /// alignment fails to match, so the next selection searches the cache again.
    pub(super) fn discard_selection(&mut self) {
        self.selection = None;
        self.program = None;
        self.preparation.ready = None;
        self.source = None;
    }
    /// Reuse the current program while its shader code registers are clean.
    /// Otherwise search by stage addresses and stage code before translating.
    pub(super) fn reuse_selection(
        &mut self,
        state: &ThreedSnapshot,
        maps: &GpuAddressSpace,
        resources: &mut GuestResources,
    ) -> Result<SelectionReuse, ThreedError> {
        if self
            .selection
            .as_ref()
            .is_some_and(|selected| selected.stamp.code == state.shader_stamp.code)
            && let reuse @ SelectionReuse::Current(_) =
                self.reuse_current(state, maps, resources)?
        {
            return Ok(reuse);
        }
        self.reuse_cached(state, maps, resources)
    }
    /// Keep the current program if its graphics and pool dependencies match.
    /// Uniform buffer binds do not change these generations. Texture binding
    /// checks texture specialization; failed programs bind no textures, so
    /// check their textures here. Advance the checked state without replacing
    /// the selection.
    fn reuse_current(
        &mut self,
        state: &ThreedSnapshot,
        maps: &GpuAddressSpace,
        resources: &mut GuestResources,
    ) -> Result<SelectionReuse, ThreedError> {
        let selected = self.selection.as_mut().unwrap();
        let graphics_changed = selected.stamp.graphics != state.shader_stamp.graphics
            || selected.primitive != state.primitive
            || selected.draw_parameters != state.constant_buffer_draw_parameters;
        let changed = graphics_changed || selected.stamp.pool != state.shader_stamp.pool;
        if graphics_changed
            && !graphics_matches(&selected.cached, state, resources.renderer_resources)?
        {
            return Ok(SelectionReuse::Miss);
        }
        if changed && !bindings_match(&selected.cached, state)? {
            return Ok(SelectionReuse::Miss);
        }
        if matches!(selected.ready, PreparedProgram::Failed)
            && !textures_match(
                &selected.cached,
                state,
                maps,
                resources.channel,
                resources.textures,
            )?
        {
            return Ok(SelectionReuse::Miss);
        }
        selected.stamp = state.shader_stamp;
        selected.primitive = state.primitive;
        selected.draw_parameters = state.constant_buffer_draw_parameters;
        self.unaligned = selected.cached.unaligned_on(resources.channel);
        Ok(SelectionReuse::Current(selected.ready))
    }
    /// Select and bind a cached program that matches the draw.
    fn reuse_cached(
        &mut self,
        state: &ThreedSnapshot,
        maps: &GpuAddressSpace,
        resources: &mut GuestResources,
    ) -> Result<SelectionReuse, ThreedError> {
        let addresses = preparation::shader_addresses(state)?;
        let Some(cached) = cached_program(&addresses, state, maps, resources)? else {
            return Ok(SelectionReuse::Miss);
        };
        let ready =
            match crate::shader_inline::bind(&resources.renderer_resources.gal, &cached.program)? {
                Some(program) => {
                    self.last_program = Some(program);
                    PreparedProgram::Ready
                }
                None => PreparedProgram::Failed,
            };
        self.select(state, cached, ready, resources.channel);
        Ok(SelectionReuse::Cached(ready))
    }
    /// Makes `cached` the current program. Its source stays in the
    /// selection; `program` and `source` hold only a
    /// program being captured or compiled.
    fn select(
        &mut self,
        state: &ThreedSnapshot,
        cached: Arc<CachedGraphicsProgram>,
        ready: PreparedProgram,
        channel: &crate::guest_resources::ChannelResources,
    ) {
        self.unaligned = cached.unaligned_on(channel);
        self.selection = Some(ShaderSelection {
            stamp: state.shader_stamp,
            primitive: state.primitive,
            draw_parameters: state.constant_buffer_draw_parameters,
            cached,
            ready,
        });
    }
}
/// Try the last program selected for these addresses when its code is
/// unchanged (`code_watch`) and its specialization matches. Otherwise search
/// programs translated from the same code and retain a matching selection
/// for the addresses.
fn cached_program(
    addresses: &ShaderAddresses,
    state: &ThreedSnapshot,
    maps: &GpuAddressSpace,
    resources: &mut GuestResources,
) -> Result<Option<Arc<CachedGraphicsProgram>>, ThreedError> {
    let renderer = &*resources.renderer_resources;
    let programs = &mut *resources.programs;
    if let Some(cached) = programs.graphics.0.get_mut(addresses)
        && programs
            .code_watches
            .matches(
                &mut cached.check,
                cached
                    .program
                    .code
                    .iter()
                    .map(|(bank, code)| (addresses[*bank], code)),
                maps,
                &resources.channel.memory.device_view(),
            )
            .map_err(ThreedError::backend)?
        && specialization_matches(
            &cached.program,
            state,
            maps,
            resources.channel,
            resources.textures,
            renderer,
        )?
    {
        return Ok(Some(cached.program.clone()));
    }
    let Some(candidates) = programs.graphics_shader_cache.try_find(
        addresses,
        state.architecture.shader_isa(),
        maps,
        &resources.channel.memory.device_view(),
    ) else {
        return Ok(None);
    };
    let Some(found) = candidates.find(|cached| {
        specialization_matches(
            cached,
            state,
            maps,
            resources.channel,
            resources.textures,
            renderer,
        )
    })?
    else {
        return Ok(None);
    };
    programs
        .graphics
        .0
        .insert(*addresses, WatchedProgram::new(found.clone()));
    Ok(Some(found))
}
/// Check the storage alignment, graphics state, uniform buffer use and
/// textures against the state captured for translation.
fn specialization_matches(
    cached: &CachedGraphicsProgram,
    state: &ThreedSnapshot,
    maps: &GpuAddressSpace,
    channel: &mut ChannelResources,
    textures: &mut crate::TextureCache,
    renderer: &crate::support_buffer::RendererResources,
) -> Result<bool, ThreedError> {
    Ok(cached
        .unaligned
        .is_none_or(|unaligned| unaligned == channel.has_unaligned_storage_buffers())
        && graphics_matches(cached, state, renderer)?
        && bindings_match(cached, state)?
        && textures_match(cached, state, maps, channel, textures)?)
}
/// Check texture specialization using the draw's uniform buffers and pools.
fn textures_match(
    cached: &CachedGraphicsProgram,
    state: &ThreedSnapshot,
    maps: &GpuAddressSpace,
    channel: &mut ChannelResources,
    textures: &mut crate::TextureCache,
) -> Result<bool, ThreedError> {
    let layout = uniform_layout(cached);
    crate::program_reuse::textures_match(
        &cached.source,
        &cached.program,
        |stage| Ok(&state.captured_uniforms[layout.uniform_slot(stage)?][..]),
        pools(state.registers)?,
        maps,
        (channel, textures),
    )
}
/// Check each stage's captured graphics state and transform feedback layout.
fn graphics_matches(
    cached: &CachedGraphicsProgram,
    state: &ThreedSnapshot,
    renderer: &crate::support_buffer::RendererResources,
) -> Result<bool, ThreedError> {
    let Some(input) = cached.source.captured_input() else {
        return Ok(false);
    };
    let graphics = graphics_state(state, &renderer.gal.device().capabilities().shader_host())?;
    let feedback = feedback(state.registers)?;
    Ok(input.stages().iter().all(|stage| {
        matches!(stage.parameters(), StageParameters::Graphics { header, state } if cached.graphics_usage.matches(header, state, &graphics))
            && stage.resources().transform_feedback() == &feedback
    }))
}
/// Check captured uniform buffer dependencies. Texture specialization is
/// checked when textures are bound.
fn bindings_match(
    cached: &CachedGraphicsProgram,
    state: &ThreedSnapshot,
) -> Result<bool, ThreedError> {
    let layout = uniform_layout(cached);
    crate::program_reuse::bindings_match(&cached.source, &cached.program, |stage| {
        Ok(&state.captured_uniforms[layout.uniform_slot(stage)?][..])
    })
}
/// The bank layout the cached program was captured with.
fn uniform_layout(cached: &CachedGraphicsProgram) -> preparation::BankLayout {
    cached.source.captured_input().map_or(
        preparation::BankLayout::Vertex,
        preparation::BankLayout::of_input,
    )
}
