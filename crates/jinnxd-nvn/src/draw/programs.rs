//! Program translations indexed by the inputs they read. The checked inputs mirror the
//! shared compiler's hit check. Each content or combination retains up to 32 translations in
//! FIFO order.
//!
//! The commands that write an input mark it changed. A draw keeps the program the last lookup
//! found and checks again only the inputs marked since then, and the texture handles read from
//! guest memory, which no command marks.
mod translations;

use super::{
    BindPoint, CAPTURED_CODE_WORDS, CLASSIC_STAGES, COMPUTE, Draw, DrawState, FRAGMENT, GRAPHICS,
    GRAPHICS_STAGES, MESH, STAGES, TASK,
    blocks::{BlockShadows, Dirty, ProgramTables},
};
use crate::{
    program,
    stage_queries::{AccessError, StageBytes, StageQueries, StageResources},
    unsupported::unsupported,
};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_mods::{ProgramReplacements, Replacement};
use jinnxd_shader::{
    CompilationInput, ComputeState, GraphicsDependencies, GraphicsHeader, GraphicsState,
    InputTopology, MeshStage, MeshState, ResourceCapture, Stage, StageCapture, StageHash,
    StageInputQueries, StageParameters, Tessellation, TextureKey, TextureState, TransformFeedback,
};
use jinnxd_vulkan::compute::{GuestStage, LinkedProgram, StageReplacements};
use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};
use smallvec::SmallVec;
use std::sync::Arc;
use translations::{
    HandleSource, InputValue, MemoryHandleCache, Query, TextureInput, TextureRead, TranslationIndex,
};

/// The NVN vertex stage required by a graphics draw.
pub(super) const VERTEX: usize = program::Stage::Vertex as usize;
const TESSELLATION_CONTROL: usize = program::Stage::TessellationControl as usize;
const TESSELLATION_EVALUATION: usize = program::Stage::TessellationEvaluation as usize;
/// The NVN stages of a graphics program in the order the translator links them.
pub(super) const GRAPHICS_ORDER: [usize; CLASSIC_STAGES] = [
    VERTEX,
    TESSELLATION_CONTROL,
    TESSELLATION_EVALUATION,
    program::Stage::Geometry as usize,
    FRAGMENT,
];
pub(super) const MESH_ORDER: [usize; 3] = [TASK, MESH, FRAGMENT];
pub(super) const COMPUTE_ORDER: [usize; 1] = [COMPUTE];
/// The bit that selects a compute bind when present in both masks.
const COMPUTE_MASK: u32 = 1 << COMPUTE;
/// The texture and sampler pool lengths a capture holds: the block form sizes its heaps within
/// the device's limits and reads none.
const BLOCK_POOL_LENGTH: u32 = 0;
/// Texture handles whose top bits are this index the texture pool directly.
const POOL_INDEXED_HANDLE: u32 = 4;
const HANDLE_KIND_SHIFT: u32 = 28;

/// Whether a texture key selects from the pools by the handle's index fields.
pub(super) fn pool_indexed(key: TextureKey) -> bool {
    key.handle as u32 >> HANDLE_KIND_SHIFT == POOL_INDEXED_HANDLE
}

/// The most translations kept for one content or combination. A program translated for more states
/// drops its oldest translation, which the shared compiler's cache can serve again.
const TRANSLATIONS_PER_SET: usize = u32::BITS as usize;
/// Set count and associativity of the recent program lookup cache (64 slots total).
const RECENT_SETS: usize = 32;
const RECENT_WAYS: usize = 2;
const RECENT_FOUND: usize = RECENT_SETS * RECENT_WAYS;

fn recent_set(reference: ProgramReference, stage_mask: u32) -> usize {
    let id = match reference {
        ProgramReference::Unbound => 0,
        ProgramReference::Content(index) => index.wrapping_mul(2),
        ProgramReference::Combination(index) => index.wrapping_mul(2) | 1,
    };
    (id.wrapping_mul(0x9e37_79b9) ^ stage_mask as usize) & (RECENT_SETS - 1)
}

/// Monotonic change counters of program lookup inputs, compared against each cached lookup hit.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct InputEpochs {
    graphics: u64,
    buffer_sizes: u64,
    root_tables: u64,
    texture_stages: [u64; STAGES],
}

/// The pool and recording counters under which cached `HandleSource::Memory` handle words of
/// uniform buffers stand without reading guest memory again.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct MemoryStamp {
    epoch: u64,
    pools: u64,
    updates: u64,
    syncs: u64,
    attention: crate::pools::AttentionStamp,
    writes: u64,
}

/// The graphics state a recent lookup hit is checked against.
struct GraphicsCheck<'a> {
    /// Whether the graphics inputs changed since the hit was verified.
    changed: bool,
    /// The generation of the kept graphics state; zero when none was assigned.
    generation: u64,
    state: Option<&'a GraphicsState>,
}

/// How a cached `HandleSource::Memory` texture input of a recent lookup hit is checked.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HandleCheck {
    /// Nothing the handle words are read from changed: the input stands while its slots stay
    /// bound to the same ranges.
    Bindings,
    /// Memory or the root tables may have changed: the words are read again, and the input
    /// stands while they are equal.
    Words,
    /// The stage's textures changed: the input's texture state is computed again.
    State,
}

/// Program contents, combinations of stages, and recent lookup hits.
pub(super) struct Programs {
    contents: Vec<Content>,
    combinations: Option<Box<Combinations>>,
    recent: Box<[Option<Found>; RECENT_FOUND]>,
    /// Slot in `recent` whose `FoundProgram` is borrowed by an active draw or dispatch.
    active_found: Option<usize>,
    /// One bit per set choosing which way to evict when both ways in a set are occupied.
    recent_toggle: u32,
    /// Monotonic epochs of lookup inputs changed by commands.
    epochs: InputEpochs,
    /// Advances at submission syncs and buffer writes that may change uniform buffer words.
    memory_writes: u64,
    /// Monotonic generator for `IncrementalGraphics::generation`.
    next_graphics_generation: u64,
    /// The stage tables of the translations' programs.
    stage_tables: super::blocks::StageTables,
}
impl Default for Programs {
    fn default() -> Self {
        Self {
            contents: Vec::new(),
            combinations: None,
            recent: Box::new(std::array::from_fn(|_| None)),
            active_found: None,
            recent_toggle: 0,
            epochs: InputEpochs::default(),
            memory_writes: 0,
            next_graphics_generation: 0,
            stage_tables: super::blocks::StageTables::default(),
        }
    }
}
/// The queue's graphics stages and compute program.
#[derive(Default)]
pub(super) struct ProgramBindings {
    pub(super) shaders: [Option<program::Shader>; STAGES],
    /// Content identities in stage order, with zero for an unbound stage.
    stage_contents: [u32; STAGES],
    /// The content or combination that provides the bound graphics stages.
    graphics: ProgramReference,
    /// The bound graphics stages, which can be a subset of one content.
    graphics_mask: u32,
    pub(super) compute_bank: program::compute_bank::ComputeBank,
    pub(super) mesh: Option<MeshState>,
}
impl ProgramBindings {
    /// Binds `shader` of content `content` at NVN stage `stage`; returns `(changed,
    /// constants_changed)`. The stage's block resolves what depends on the shader beyond its
    /// stage table, which `BlockShadows::follow` compares: the compiler's constants, marked
    /// through `bank_changed` so `texture_changes` advances only when a stage reads texture
    /// handles from the compiler-constant bank. A compute stage resolves whole, as its packed
    /// bank layout follows the program.
    fn set_stage(
        &mut self,
        stage: usize,
        (shader, content): (Option<program::Shader>, u32),
        blocks: &mut BlockShadows,
    ) -> (bool, bool) {
        if (self.shaders[stage], self.stage_contents[stage]) == (shader, content) {
            return (false, false);
        }
        let constants = |shader: Option<program::Shader>| {
            shader.map(|shader| (shader.constants, shader.constants_size))
        };
        let constants_changed = constants(self.shaders[stage]) != constants(shader);
        self.shaders[stage] = shader;
        self.stage_contents[stage] = content;
        if stage == COMPUTE {
            blocks.stages[stage].mark(Dirty::ALL);
        } else if constants_changed {
            blocks.bank_changed(stage, jinnxd_shader::COMPILER_CONSTANT_BANK as usize);
        }
        (true, constants_changed)
    }
}

/// A bind point's program: none, one content, or a combination of stages from several contents.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum ProgramReference {
    #[default]
    Unbound,
    Content(usize),
    Combination(usize),
}

/// Translation sets for graphics stages drawn together from more than one content.
#[derive(Default)]
struct Combinations {
    indices: FxHashMap<[u32; GRAPHICS_STAGES], usize>,
    translations: Vec<Translations>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DrawKind {
    Direct,
    Indirect,
    Counted,
    Mesh,
}

impl From<Draw> for DrawKind {
    fn from(draw: Draw) -> Self {
        match draw {
            Draw::Direct { .. } | Draw::Indexed { .. } => Self::Direct,
            Draw::Indirect {
                gpu_count: Some(_), ..
            } => Self::Counted,
            Draw::Indirect { .. } => Self::Indirect,
            Draw::MeshTasks { .. } => Self::Mesh,
        }
    }
}

/// One recent program lookup hit, retained across alternating program binds.
struct Found {
    reference: ProgramReference,
    stage_mask: u32,
    geometry_mode: super::GeometryMode,
    translation: usize,
    /// The input topology and draw command, which the graphics state reads of a draw; none for a
    /// dispatch.
    draw: Option<(InputTopology, DrawKind)>,
    /// The input epochs when this entry was last verified to match.
    verified: InputEpochs,
    /// The pool and recording counters when `memory_handles` were last verified.
    memory_stamp: MemoryStamp,
    /// The uniform buffer handle words of this translation's `HandleSource::Memory` texture
    /// queries, as last read.
    memory_handles: SmallVec<[MemoryHandleCache; 4]>,
    /// The program, absent while a draw uses it.
    program: Option<FoundProgram>,
}
impl Found {
    fn bind_point(&self) -> BindPoint {
        if self.draw.is_some() {
            BindPoint::Graphics
        } else {
            BindPoint::Compute
        }
    }
}
/// Inputs of the program lookup that commands changed: kinds of state, and the NVN stages whose
/// texture inputs changed.
#[derive(Clone, Copy, Default)]
pub(super) struct Changed {
    inputs: u8,
    texture_stages: u8,
}
impl Changed {
    /// State the graphics state of a draw reads.
    pub(super) const GRAPHICS: Self = Self::input(1);
    /// Whether each uniform binding and the compiler's constants are bound, and their sizes,
    /// which buffer length queries read.
    pub(super) const BUFFER_SIZES: Self = Self::input(2);
    /// Root table words, which texture handles can come from.
    pub(super) const ROOT_TABLES: Self = Self::input(4);
    /// Texture and sampler registrations and the bound pools, which every stage's textures read.
    pub(super) const TEXTURES: Self = Self {
        inputs: 0,
        texture_stages: u8::MAX,
    };
    const fn input(bit: u8) -> Self {
        Self {
            inputs: bit,
            texture_stages: 0,
        }
    }
    /// The texture bindings of NVN stage `stage`.
    pub(super) fn stage_textures(stage: usize) -> Self {
        Self {
            inputs: 0,
            texture_stages: 1 << stage,
        }
    }
    fn contains(self, input: Self) -> bool {
        self.inputs & input.inputs != 0
    }
}
struct Content {
    bytes: Arc<[u8]>,
    parameters: program::Parameters,
    /// The NVN stage that captures with the program's transform feedback layout, and what
    /// translation captures or what the host cannot capture with; none for a program without
    /// a layout.
    capture_layout: Option<(
        usize,
        Result<TransformFeedback, program::transform_feedback::Fault>,
    )>,
    translations: Translations,
    /// The compute stage's rule (`replacements`), once a dispatch looked it up.
    rule: Option<super::replacements::ProgramRule>,
    /// Each stage's stage hash, once a translation or a dispatch needed it.
    stage_hashes: [Option<StageHash>; STAGES],
}
impl Content {
    /// The stage hash of NVN stage `nvn`: the SHA-256 of its code and constant data.
    fn stage_hash(&mut self, nvn: usize) -> StageHash {
        *self.stage_hashes[nvn].get_or_insert_with(|| {
            Sha256::digest(program::stage_bytes(&self.bytes)[nvn].unwrap_or_default()).into()
        })
    }
}

#[derive(Default)]
struct Translations {
    entries: Vec<Translation>,
    index: TranslationIndex,
    /// Index of the translation matched most recently in this set, tried before the hash index.
    last_matched: Option<usize>,
}
impl Translations {
    fn add_translation(&mut self, translation: Translation) {
        if self.entries.len() == TRANSLATIONS_PER_SET {
            self.entries.remove(0);
        }
        self.entries.push(translation);
        self.last_matched = Some(self.entries.len() - 1);
        self.index = if self.entries.len() > 1 {
            TranslationIndex::new(&self.entries)
        } else {
            TranslationIndex::default()
        };
    }
}
impl Programs {
    /// Records a memory, submission or buffer write that may change handle words in guest
    /// uniform buffers.
    pub(super) fn note_memory_change(&mut self) {
        self.memory_writes = self.memory_writes.wrapping_add(1);
    }
    fn mark_changed(&mut self, input: Changed) {
        let epochs = &mut self.epochs;
        if input.contains(Changed::GRAPHICS) {
            epochs.graphics = epochs.graphics.wrapping_add(1);
        }
        if input.contains(Changed::BUFFER_SIZES) {
            epochs.buffer_sizes = epochs.buffer_sizes.wrapping_add(1);
        }
        if input.contains(Changed::ROOT_TABLES) {
            epochs.root_tables = epochs.root_tables.wrapping_add(1);
        }
        let mut stages = input.texture_stages;
        while stages != 0 {
            let stage = stages.trailing_zeros() as usize;
            stages &= stages - 1;
            if stage < STAGES {
                epochs.texture_stages[stage] = epochs.texture_stages[stage].wrapping_add(1);
            }
        }
    }
    fn forget_compute_found(&mut self) {
        for (slot, entry) in self.recent.iter_mut().enumerate() {
            if entry
                .as_ref()
                .is_some_and(|found| found.bind_point() == BindPoint::Compute)
            {
                *entry = None;
                if self.active_found == Some(slot) {
                    self.active_found = None;
                }
            }
        }
    }
    fn store_found(&mut self, entry: Found, replace_slot: Option<usize>) {
        let slot = if let Some(slot) = replace_slot {
            slot
        } else {
            let set = recent_set(entry.reference, entry.stage_mask);
            let base = set * RECENT_WAYS;
            if let Some(way) = self.recent[base..base + RECENT_WAYS]
                .iter()
                .position(Option::is_none)
            {
                base + way
            } else {
                let way = ((self.recent_toggle >> set) & 1) as usize;
                self.recent_toggle ^= 1u32 << set;
                base + way
            }
        };
        self.recent[slot] = Some(entry);
        self.active_found = Some(slot);
    }
    /// Finds or creates the translation set for these content identities in graphics stage order.
    fn combination(&mut self, stage_contents: [u32; GRAPHICS_STAGES]) -> ProgramReference {
        let combinations = self.combinations.get_or_insert_default();
        let translations = &mut combinations.translations;
        let index = *combinations
            .indices
            .entry(stage_contents)
            .or_insert_with(|| {
                let index = translations.len();
                translations.push(Translations::default());
                index
            });
        ProgramReference::Combination(index)
    }
    /// The translation set for a bound program, if its content or combination exists.
    fn translations(&self, reference: ProgramReference) -> Option<&Translations> {
        match reference {
            ProgramReference::Unbound => None,
            ProgramReference::Content(index) => self
                .contents
                .get(index)
                .map(|content| &content.translations),
            ProgramReference::Combination(index) => {
                self.combinations.as_ref()?.translations.get(index)
            }
        }
    }
    /// The translation set of the bound program after a successful lookup of that set.
    fn translations_mut(&mut self, reference: ProgramReference) -> &mut Translations {
        match reference {
            ProgramReference::Unbound => unreachable!("a translation belongs to a bound program"),
            ProgramReference::Content(index) => &mut self.contents[index].translations,
            ProgramReference::Combination(index) => {
                let combinations = self
                    .combinations
                    .as_mut()
                    .expect("a combination reference requires its translation set");
                &mut combinations.translations[index]
            }
        }
    }
    fn stage_bytes(
        &self,
        reference: ProgramReference,
        stage_contents: &[u32; STAGES],
    ) -> [Option<&[u8]>; STAGES] {
        if let ProgramReference::Content(index) = reference {
            return program::stage_bytes(&self.contents[index].bytes);
        }
        let mut stages = [None; STAGES];
        for &(stage, _) in &GRAPHICS {
            let id = stage_contents[stage];
            if id != 0 {
                stages[stage] = program::stage_bytes(&self.contents[id as usize - 1].bytes)[stage];
            }
        }
        stages
    }
}

/// A linked program and the tables of its stages' bindings.
pub(super) struct FoundProgram {
    pub(super) linked: Arc<LinkedProgram>,
    pub(super) tables: Arc<ProgramTables>,
}
impl FoundProgram {
    fn new(
        linked: Arc<LinkedProgram>,
        replacements: &StageReplacements,
        family: &crate::release::family::Family,
        stage_tables: &mut super::blocks::StageTables,
    ) -> Self {
        let tables = ProgramTables::new((&linked, replacements), family, stage_tables);
        let tables = Arc::new(tables);
        Self { linked, tables }
    }
    fn share(&self) -> Self {
        Self {
            linked: Arc::clone(&self.linked),
            tables: Arc::clone(&self.tables),
        }
    }
}

/// One translation of a program and the inputs it read.
struct Translation {
    program: FoundProgram,
    inputs: Vec<(Query, InputValue)>,
    /// Whether any query in `inputs` reads a texture handle from guest memory.
    has_memory_handles: bool,
    /// The generation of the graphics state (`IncrementalGraphics`) that every graphics input of
    /// the translation matched; zero before any did.
    graphics_matched: u64,
}

impl DrawState {
    /// Binds compute when the mask and program share the compute stage, otherwise binds the
    /// program's graphics stages.
    /// The mask also disables absent graphics stages. Maxwell retains the vertex stage.
    pub(crate) fn bind_program(&mut self, requested: u32, data: &[u8]) {
        if requested == 0 {
            return;
        }
        let program = program::read_record(data);
        let content = program.content;
        let compute = program.stages[COMPUTE].filter(|_| requested & COMPUTE_MASK != 0);
        let bindings = &mut self.queue.programs;
        let blocks = &mut self.blocks;
        let (compute_changed, compute_constants_changed) = compute
            .map_or((false, false), |shader| {
                bindings.set_stage(COMPUTE, (Some(shader), content), blocks)
            });

        if compute_changed {
            let bank = self.programs.contents[content as usize - 1]
                .parameters
                .compute;
            if bindings.compute_bank != bank {
                bindings.compute_bank = bank;
                self.packed_compute.invalidate();
                self.programs.forget_compute_found();
                self.programs.note_memory_change();
            } else if compute_constants_changed {
                self.programs.note_memory_change();
                self.programs.mark_changed(Changed::BUFFER_SIZES);
            }
        }
        let retained = match self.family.control.isa() {
            jinnxd_shader::ShaderIsa::Maxwell => COMPUTE_MASK | 1 << VERTEX,
            jinnxd_shader::ShaderIsa::Ampere => COMPUTE_MASK,
        };
        let disable = requested & ((1 << self.family.control.stages) - 1) & !retained;
        let mut graphics_changed = false;
        let mut graphics_constants_changed = false;
        if compute.is_none() || disable != 0 {
            let mut mask = 0;
            for &(stage, _) in &GRAPHICS {
                let bit = 1 << stage;
                match program.stages[stage] {
                    Some(shader) if compute.is_none() => {
                        let (changed, constants) =
                            bindings.set_stage(stage, (Some(shader), content), blocks);
                        graphics_changed |= changed;
                        graphics_constants_changed |= constants;
                    }
                    None if disable & bit != 0 => {
                        let (changed, constants) = bindings.set_stage(stage, (None, 0), blocks);
                        graphics_changed |= changed;
                        graphics_constants_changed |= constants;
                    }
                    _ => {}
                }
                if bindings.stage_contents[stage] != 0 {
                    mask |= bit;
                }
            }
            if graphics_changed {
                let mesh = bindings.stage_contents[MESH];
                let mesh_state = if mesh == 0 {
                    None
                } else {
                    let task = bindings.stage_contents[TASK];
                    let parameters = &self.programs.contents[mesh as usize - 1].parameters;
                    Some(MeshState {
                        shader_a: parameters.mesh_a,
                        shader_b: parameters.mesh_b,
                        init_shader: task.checked_sub(1).map_or(0, |i| {
                            self.programs.contents[i as usize].parameters.task_init
                        }),
                    })
                };
                if bindings.mesh != mesh_state {
                    bindings.mesh = mesh_state;
                    self.queue.graphics.generation = 0;
                    self.program_input_changed(Changed::GRAPHICS);
                }
                let anchor = self.queue.programs.stage_contents[VERTEX].max(mesh);
                let bindings = &mut self.queue.programs;
                bindings.graphics = if anchor == 0 {
                    ProgramReference::Unbound
                } else if GRAPHICS.iter().any(|&(stage, _)| {
                    let id = bindings.stage_contents[stage];
                    id != 0 && id != anchor
                }) {
                    self.programs
                        .combination(GRAPHICS.map(|(stage, _)| bindings.stage_contents[stage]))
                } else {
                    ProgramReference::Content(anchor as usize - 1)
                };
                bindings.graphics_mask = mask;
            }
            if graphics_constants_changed {
                self.programs.note_memory_change();
                self.program_input_changed(Changed::BUFFER_SIZES);
            }
        }
        let tessellates = [TESSELLATION_CONTROL, TESSELLATION_EVALUATION]
            .iter()
            .any(|&stage| program.stages[stage].is_some());
        if tessellates && compute.is_none() {
            self.bind_tessellation(content);
        }
    }

    /// Applies the tessellation parameters a graphics bind of program `content` writes. They
    /// stay in effect through binds of programs that write none, and a bind writes them even
    /// where it changes no stage.
    fn bind_tessellation(&mut self, content: u32) {
        let parameters = &self.programs.contents[content as usize - 1].parameters;
        let Some(word) = parameters.tessellation else {
            return;
        };
        let tessellation = Tessellation::from_register(word);
        if self.queue.graphics.state.tessellation != tessellation {
            self.queue.graphics.state.tessellation = tessellation;
            self.queue.graphics.generation = 0;
            self.program_input_changed(Changed::GRAPHICS);
        }
    }

    /// Marks `input` of the program lookup changed by advancing the matching input epochs.
    pub(super) fn program_input_changed(&mut self, input: Changed) {
        self.programs.mark_changed(input);
    }
    /// A texture or sampler registration, a bound pool or an image backing changed: the program
    /// lookup and every stage's texture bindings read them.
    pub(super) fn textures_changed(&mut self) {
        self.program_input_changed(Changed::TEXTURES);
        self.blocks
            .mark_every(super::blocks::Dirty::part(super::blocks::Dirty::TEXTURES));
    }
    /// Forgets every cached program lookup hit: queue bindings were exchanged or a translation set
    /// shifted its indices.
    pub(super) fn forget_found_program(&mut self) {
        self.programs.recent.fill_with(|| None);
        self.programs.active_found = None;
        self.programs.recent_toggle = 0;
    }
    /// Takes back the program a draw or dispatch used, to be found again without a lookup.
    pub(super) fn return_program(&mut self, program: FoundProgram) {
        if let Some(slot) = self.programs.active_found.take()
            && let Some(found) = &mut self.programs.recent[slot]
        {
            found.program = Some(program);
        }
    }
    /// Keeps a new program content's bytes. Contents arrive in the order they were identified.
    pub(crate) fn add_program_content(&mut self, id: u32, bytes: Arc<[u8]>) {
        debug_assert_eq!(id as usize, self.programs.contents.len() + 1);
        self.programs.contents.push(Content {
            parameters: program::Parameters::of(&bytes),
            capture_layout: program::capture_layout(&bytes),
            bytes,
            translations: Translations::default(),
            rule: None,
            stage_hashes: [None; STAGES],
        });
    }
    /// What the bound graphics stages capture: the transform feedback layout of the capturing
    /// stage, where that stage's program has one and its NVN stage is that stage.
    pub(super) fn bound_capture_layout(
        &self,
    ) -> Option<&Result<TransformFeedback, program::transform_feedback::Fault>> {
        let bound = &self.queue.programs;
        let stage =
            program::capturing_stage(|stage| bound.shaders[stage as usize].is_some())? as usize;
        let id = bound.stage_contents[stage] as usize;
        match &self
            .programs
            .contents
            .get(id.checked_sub(1)?)?
            .capture_layout
        {
            Some((captures, layout)) if *captures == stage => Some(layout),
            _ => None,
        }
    }
    /// The bound compute program's rule, once a dispatch looked it up.
    pub(super) fn compute_program_rule(&mut self) -> Option<&mut super::replacements::ProgramRule> {
        let id = self.queue.programs.stage_contents[COMPUTE];
        let content = self
            .programs
            .contents
            .get_mut((id as usize).checked_sub(1)?)?;
        content.rule.as_mut()
    }
    /// Keeps `rule` as the bound compute program's rule.
    pub(super) fn set_compute_program_rule(&mut self, rule: super::replacements::ProgramRule) {
        let id = self.queue.programs.stage_contents[COMPUTE] as usize;
        self.programs.contents[id - 1].rule = Some(rule);
    }
    /// The bound compute program's stage hash.
    pub(super) fn compute_stage_hash(&mut self) -> StageHash {
        let id = self.queue.programs.stage_contents[COMPUTE] as usize;
        self.programs.contents[id - 1].stage_hash(COMPUTE)
    }
    /// The bound stages of `order` by stage hash, with the modules the game's mods replace them
    /// with.
    fn stage_replacements(&mut self, order: &[usize]) -> StageReplacements {
        let mut stages: SmallVec<[GuestStage; 3]> = SmallVec::new();
        for &nvn in order {
            let id = self.queue.programs.stage_contents[nvn] as usize;
            if self.queue.programs.shaders[nvn].is_none() || id == 0 {
                continue;
            }
            let hash = self.programs.contents[id - 1].stage_hash(nvn);
            stages.push(guest_stage(&self.program_replacements, nvn, hash));
        }
        StageReplacements::new(stages, self.replacement_outcomes.clone())
    }
    /// The bound compute program's code, from its first instruction through `size` bytes or the
    /// end of its content.
    pub(super) fn compute_code(&self, size: u64) -> &[u8] {
        let id = self.queue.programs.stage_contents[COMPUTE] as usize;
        let code = program::stage_bytes(&self.programs.contents[id - 1].bytes)[COMPUTE]
            .unwrap_or_default();
        &code[..code.len().min(usize::try_from(size).unwrap_or(usize::MAX))]
    }
    /// The counters under which cached `HandleSource::Memory` uniform buffer handle words
    /// stay valid without re-reading guest memory.
    fn memory_stamp(&self) -> MemoryStamp {
        MemoryStamp {
            epoch: self
                .recorder
                .as_ref()
                .map_or(0, jinnxd_vulkan::driver::DriverRecorder::epoch),
            pools: self.pools.generation(),
            updates: self.pools.updates(),
            syncs: self.pools.cpu_write_syncs(),
            attention: self.pools.attention_stamp(),
            writes: self.programs.memory_writes,
        }
    }
    /// The bound program reference, active stage mask and geometry mode key for `bind_point`.
    fn bound_program_key(
        &self,
        bind_point: BindPoint,
    ) -> (ProgramReference, u32, super::GeometryMode) {
        let bound = &self.queue.programs;
        match bind_point {
            BindPoint::Graphics => (
                bound.graphics,
                bound.graphics_mask,
                self.queue.geometry_mode,
            ),
            BindPoint::Compute => (
                match bound.stage_contents[COMPUTE] {
                    0 => ProgramReference::Unbound,
                    id => ProgramReference::Content(id as usize - 1),
                },
                COMPUTE_MASK,
                super::GeometryMode::Classic,
            ),
        }
    }
    /// Reads the uniform buffer handle words of a translation's `HandleSource::Memory` queries.
    fn capture_memory_handles(
        &self,
        translation: &Translation,
    ) -> Result<SmallVec<[MemoryHandleCache; 4]>, AccessError> {
        let mut cached = SmallVec::new();
        if !translation.has_memory_handles {
            return Ok(cached);
        }
        let mut buffers = [None; STAGES];
        for (index, (query, _)) in translation.inputs.iter().enumerate() {
            if let Query::Texture(texture) = query
                && texture.handle_source == HandleSource::Memory
                && let Some(slots) = self.translation_buffers(texture.stage, &mut buffers)
            {
                let (_, entry) =
                    self.read_memory_texture_ids(texture.stage, index as u16, slots, texture.key)?;
                cached.push(entry);
            }
        }
        Ok(cached)
    }
    /// The linked graphics stages for a draw, or the linked compute stage for a dispatch.
    /// Stops when the bind point has no program, the draw has one of the two tessellation stages
    /// without the other, or translation fails.
    pub(super) fn program(
        &mut self,
        bind_point: BindPoint,
        draw: Option<(u64, Draw)>,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<FoundProgram, HostDriverError> {
        let tessellation = self.queue.graphics.state.tessellation;
        let kind = draw.map(|(mode, draw)| {
            (
                super::pipeline::input_topology(mode, tessellation),
                DrawKind::from(draw),
            )
        });
        let (reference, stage_mask, geometry_mode) = self.bound_program_key(bind_point);
        let (unchanged, replace_slot) = self.unchanged_program(
            bind_point,
            (reference, stage_mask, geometry_mode),
            draw,
            kind,
        )?;
        if let Some(program) = unchanged {
            return Ok(program);
        }
        let bound = &self.queue.programs;
        if matches!(reference, ProgramReference::Unbound) {
            return Err(unsupported(
                entry,
                "a draw or dispatch with no program bound",
            ));
        }
        if let Some((_, draw)) = draw {
            if matches!(draw, Draw::MeshTasks { .. })
                == (self.queue.geometry_mode == super::GeometryMode::Classic)
            {
                return Err(unsupported(
                    entry,
                    "a draw incompatible with the geometry processing mode",
                ));
            }
            let required = if matches!(draw, Draw::MeshTasks { .. }) {
                MESH
            } else {
                VERTEX
            };
            if bound.shaders[required].is_none() {
                return Err(unsupported(
                    entry,
                    format!(
                        "a draw without a bound {:?} program",
                        translator_stage(required)
                    ),
                ));
            }
        }
        if kind.is_some_and(|(_, kind)| kind != DrawKind::Mesh) {
            let stages = [TESSELLATION_CONTROL, TESSELLATION_EVALUATION]
                .map(|stage| bound.shaders[stage].is_some());
            match stages {
                [true, false] => {
                    return Err(unsupported(
                        entry,
                        "a tessellation control stage without an evaluation stage",
                    ));
                }
                [false, true] => {
                    return Err(unsupported(
                        entry,
                        "a tessellation evaluation stage without a control stage",
                    ));
                }
                _ => {}
            }
        }
        let generation = match draw {
            Some((mode, draw)) => self.draw_graphics(mode, draw)?,
            None => 0,
        };
        let graphics = self.kept_graphics(generation);
        let translations = self
            .programs
            .translations(reference)
            .ok_or_else(|| unsupported(entry, "a program with no content"))?;
        let found = match translations.entries.as_slice() {
            [] => None,
            [translation] => self
                .translation_matches(translation, bind_point, (graphics, generation))?
                .then_some(0),
            entries => {
                if let Some(last) = translations.last_matched
                    && self.translation_matches(
                        &entries[last],
                        bind_point,
                        (graphics, generation),
                    )?
                {
                    Some(last)
                } else {
                    self.indexed_translation(translations, bind_point, graphics)?
                }
            }
        };
        if let Some(index) = found {
            let memory_stamp = self.memory_stamp();
            let memory_handles = {
                let translations = self
                    .programs
                    .translations(reference)
                    .expect("checked above");
                self.capture_memory_handles(&translations.entries[index])?
            };
            let epochs = self.programs.epochs;
            let translations = self.programs.translations_mut(reference);
            translations.last_matched = Some(index);
            let translation = &mut translations.entries[index];
            if generation != 0 {
                translation.graphics_matched = generation;
            }
            let linked = translation.program.share();
            self.programs.store_found(
                Found {
                    reference,
                    stage_mask,
                    geometry_mode,
                    translation: index,
                    draw: kind,
                    verified: epochs,
                    memory_stamp,
                    memory_handles,
                    program: None,
                },
                replace_slot,
            );
            return Ok(linked);
        }
        let graphics = graphics.cloned();
        self.translate(bind_point, reference, graphics, entry, context)
            .inspect_err(|error| {
                let bound = &self.queue.programs;
                for &stage in self.stage_order(bind_point) {
                    if let Some(shader) = bound.shaders[stage] {
                        log::error!(target: "Nvn", "{entry}: program content {} {:?} at {:#x}: {error}",
                            bound.stage_contents[stage], translator_stage(stage), shader.code);
                    }
                }
            })
    }

    /// Reuses a recent lookup hit for `(reference, stage_mask, geometry_mode)` when every input
    /// whose epoch advanced since its last verification still matches. For `HandleSource::Memory`
    /// texture queries, the cached handle words (`MemoryWord::bound` and `value`) stand without
    /// reading guest memory while the memory stamp and the bound uniform buffer ranges stand.
    fn unchanged_program(
        &mut self,
        bind_point: BindPoint,
        (reference, stage_mask, geometry_mode): (ProgramReference, u32, super::GeometryMode),
        draw: Option<(u64, Draw)>,
        kind: Option<(InputTopology, DrawKind)>,
    ) -> Result<(Option<FoundProgram>, Option<usize>), HostDriverError> {
        if matches!(reference, ProgramReference::Unbound) {
            return Ok((None, None));
        }
        let is_mesh = |kind: Option<(InputTopology, DrawKind)>| {
            kind.is_some_and(|(_, kind)| kind == DrawKind::Mesh)
        };
        let base = recent_set(reference, stage_mask) * RECENT_WAYS;
        let Some(way) = self.programs.recent[base..base + RECENT_WAYS]
            .iter()
            .position(|entry| {
                entry.as_ref().is_some_and(|found| {
                    found.bind_point() == bind_point
                        && found.reference == reference
                        && found.stage_mask == stage_mask
                        && found.geometry_mode == geometry_mode
                        && found.program.is_some()
                        && is_mesh(found.draw) == is_mesh(kind)
                })
            })
        else {
            return Ok((None, None));
        };
        let hit = base + way;
        let epochs = self.programs.epochs;
        let (index, verified, found_draw, prev_memory_stamp) = {
            let found = self.programs.recent[hit].as_ref().expect("matched above");
            (
                found.translation,
                found.verified,
                found.draw,
                found.memory_stamp,
            )
        };
        let graphics_changed = verified.graphics != epochs.graphics || found_draw != kind;
        let generation = match draw {
            Some((mode, draw)) if graphics_changed => self.draw_graphics(mode, draw)?,
            _ => 0,
        };
        let current_memory_stamp = self.memory_stamp();
        let memory_clean = prev_memory_stamp == current_memory_stamp;
        let mut memory_handles = std::mem::take(
            &mut self.programs.recent[hit]
                .as_mut()
                .expect("matched above")
                .memory_handles,
        );
        let graphics = self.kept_graphics(generation);
        let check_result = self.verify_recent_inputs(
            (bind_point, reference, index),
            (verified, epochs),
            GraphicsCheck {
                changed: graphics_changed,
                generation,
                state: graphics,
            },
            memory_clean,
            &mut memory_handles,
        );
        let matched = match check_result {
            Ok(matched) => matched,
            Err(error) => {
                if let Some(found) = &mut self.programs.recent[hit] {
                    found.memory_handles = memory_handles;
                }
                return Err(error.into());
            }
        };
        if !matched {
            if let Some(found) = &mut self.programs.recent[hit] {
                found.memory_handles = memory_handles;
            }
            return Ok((None, Some(hit)));
        }
        if generation != 0 {
            self.programs.translations_mut(reference).entries[index].graphics_matched = generation;
        }
        let found = self.programs.recent[hit].as_mut().expect("matched above");
        found.draw = kind;
        found.verified = epochs;
        found.memory_stamp = current_memory_stamp;
        found.memory_handles = memory_handles;
        let program = found.program.take();
        self.programs.active_found = Some(hit);
        Ok((program, None))
    }

    /// Verifies each recorded translation input of a recent program cache hit whose epoch moved.
    fn verify_recent_inputs(
        &self,
        (bind_point, reference, index): (BindPoint, ProgramReference, usize),
        (verified, epochs): (InputEpochs, InputEpochs),
        graphics: GraphicsCheck<'_>,
        memory_clean: bool,
        memory_handles: &mut [MemoryHandleCache],
    ) -> Result<bool, AccessError> {
        let buffer_sizes_changed = verified.buffer_sizes != epochs.buffer_sizes;
        let root_tables_changed = verified.root_tables != epochs.root_tables;
        let translations = self
            .programs
            .translations(reference)
            .expect("a found program retains its translation set");
        let translation = &translations.entries[index];
        let graphics_skip = !graphics.changed
            || (graphics.generation != 0 && translation.graphics_matched == graphics.generation);
        let mut buffers = [None; STAGES];
        let mut memory_cursor = 0usize;
        for (input_index, (query, captured)) in translation.inputs.iter().enumerate() {
            match query {
                Query::StageMask => continue,
                Query::Graphics(..) if graphics_skip => continue,
                Query::Graphics(..) => {}
                Query::BufferLength(..) if !buffer_sizes_changed => continue,
                Query::BufferLength(..) => {}
                Query::Texture(texture) => {
                    let textures_changed = verified.texture_stages[texture.stage]
                        != epochs.texture_stages[texture.stage];
                    match texture.handle_source {
                        HandleSource::Bindings if !textures_changed => continue,
                        HandleSource::RootTable if !textures_changed && !root_tables_changed => {
                            continue;
                        }
                        HandleSource::Bindings | HandleSource::RootTable => {}
                        HandleSource::Memory => {
                            let check = if textures_changed {
                                HandleCheck::State
                            } else if memory_clean && !root_tables_changed {
                                HandleCheck::Bindings
                            } else {
                                HandleCheck::Words
                            };
                            if let Some(matched) = self.verify_memory_texture_handle(
                                (texture, input_index as u16, captured),
                                check,
                                memory_handles,
                                &mut memory_cursor,
                                &mut buffers,
                            )? {
                                if !matched {
                                    return Ok(false);
                                }
                                continue;
                            }
                        }
                    }
                }
            }
            if self
                .translation_input(query, bind_point, graphics.state, &mut buffers)?
                .as_ref()
                != Some(captured)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Checks a cached `HandleSource::Memory` texture input against its last seen uniform binding
    /// and handle words as `check` says. Returns `Some(true)` when the input still matches,
    /// `Some(false)` when it diverged, and `None` when no cached entry exists at
    /// `memory_cursor`.
    fn verify_memory_texture_handle(
        &self,
        (texture, input_index, captured): (&TextureInput, u16, &InputValue),
        check: HandleCheck,
        memory_handles: &mut [MemoryHandleCache],
        memory_cursor: &mut usize,
        buffers: &mut [Option<translations::Buffers>; STAGES],
    ) -> Result<Option<bool>, AccessError> {
        let Some(cached) = memory_handles
            .get_mut(*memory_cursor)
            .filter(|entry| entry.input_index == input_index)
        else {
            return Ok(None);
        };
        *memory_cursor += 1;
        let driver_slot = self.family.constants.slot;
        let bound_unchanged = check == HandleCheck::Bindings
            && cached.slice().iter().all(|word| {
                (texture.stage != COMPUTE || word.slot != driver_slot)
                    && self.memory_slot_binding(texture.stage, word.slot) == word.bound
            });
        if bound_unchanged {
            return Ok(Some(true));
        }
        let Some(slots) = self.translation_buffers(texture.stage, buffers) else {
            return Ok(Some(false));
        };
        let (ids, fresh) =
            self.read_memory_texture_ids(texture.stage, input_index, slots, texture.key)?;
        let values_unchanged = check != HandleCheck::State
            && fresh.count == cached.count
            && fresh
                .slice()
                .iter()
                .zip(cached.slice())
                .all(|(a, b)| a.value == b.value);
        *cached = fresh;
        if values_unchanged {
            return Ok(Some(true));
        }
        let value = texture.read.value(self.texture_state(ids));
        Ok(Some(value == *captured))
    }

    /// Updates the incremental graphics state's per-draw fields for primitive `mode` and `draw`,
    /// assigning a fresh generation only when a field changed, and returns its generation.
    fn draw_graphics(&mut self, mode: u64, draw: Draw) -> Result<u64, HostDriverError> {
        let topology =
            super::pipeline::input_topology(mode, self.queue.graphics.state.tessellation);
        let mesh = match draw {
            Draw::MeshTasks { .. } => self.queue.programs.mesh.map(|mut mesh| {
                if self.queue.geometry_mode == super::GeometryMode::Mesh {
                    mesh.init_shader = 0;
                }
                mesh
            }),
            _ => None,
        };
        let host = self.shader_host();
        if self
            .queue
            .graphics
            .prepare_draw(&self.queue.attributes, &host, topology, draw, mesh)?
        {
            self.programs.next_graphics_generation += 1;
            self.queue.graphics.generation = self.programs.next_graphics_generation;
        }
        Ok(self.queue.graphics.generation)
    }
    /// The incremental graphics state of `generation`, as `draw_graphics` returned it; none for
    /// zero.
    fn kept_graphics(&self, generation: u64) -> Option<&GraphicsState> {
        (generation != 0).then_some(&self.queue.graphics.state)
    }

    /// The state translation reads for texture `key` of NVN stage `nvn`, as the stage capture
    /// and its queries answer it: a bound handle's texture and sampler, or the pool entry that a
    /// handle read from a buffer names.
    fn key_state(
        &self,
        nvn: usize,
        slots: &[Option<(u64, u64)>; 18],
        key: TextureKey,
    ) -> Result<TextureState, AccessError> {
        self.texture_ids(nvn, slots, key)
            .map(|ids| self.texture_state(ids))
    }

    fn stage_order(&self, bind_point: BindPoint) -> &'static [usize] {
        match bind_point {
            BindPoint::Graphics => match self.queue.geometry_mode {
                super::GeometryMode::Classic => &GRAPHICS_ORDER[..],
                super::GeometryMode::TaskMesh => &MESH_ORDER[..],
                super::GeometryMode::Mesh => &MESH_ORDER[1..],
            },
            BindPoint::Compute => &COMPUTE_ORDER[..],
        }
    }

    /// Translates the bound program for the current state through the shared compiler and
    /// keeps the translation with the inputs it read.
    #[cold]
    #[inline(never)]
    fn translate(
        &mut self,
        bind_point: BindPoint,
        reference: ProgramReference,
        graphics: Option<GraphicsState>,
        entry: &'static str,
        context: &mut HostDriverContext<'_>,
    ) -> Result<FoundProgram, HostDriverError> {
        let order = self.stage_order(bind_point);
        let replacements = self.stage_replacements(order);
        let bound = &self.queue.programs;
        let stage_bytes = self.programs.stage_bytes(reference, &bound.stage_contents);
        let isa = self.family.control.isa();
        let bound_states: Vec<Vec<(TextureKey, TextureState)>> = (0..STAGES)
            .map(|nvn| self.bound_texture_states(nvn))
            .collect();
        let state_of = |ids| self.texture_state(ids);
        // Translation captures natively; without the device's transform feedback, capture fails
        // where the game begins it (`DrawState::begin_transform_feedback`), and with a layout
        // the host cannot capture with, where a draw captures (`DrawState::draw_capture`).
        let feedback = match (bind_point, self.shader_host().transform_feedback) {
            (BindPoint::Graphics, true) => self
                .bound_capture_layout()
                .and_then(|layout| layout.as_ref().ok())
                .cloned(),
            _ => None,
        }
        .unwrap_or(TransformFeedback::Disabled);
        let mut vertex_a = None;
        let mut vertex_a_queries = None;
        let mut captures = Vec::new();
        let mut queries = Vec::new();
        for &nvn in order {
            let (Some(shader), Some(bytes)) = (bound.shaders[nvn], stage_bytes[nvn]) else {
                continue;
            };
            let stage = StageBytes {
                address: shader.code,
                bytes,
            };
            let content = &self.programs.contents[bound.stage_contents[nvn] as usize - 1];
            let parameters = &content.parameters;
            let header = if nvn == VERTEX {
                shader.code + u64::from(parameters.vertex_b)
            } else {
                shader.code
            };
            let header_words = match bind_point {
                BindPoint::Graphics => isa.graphics_header_words(),
                BindPoint::Compute => 0,
            };
            let code = header + (header_words * size_of::<u64>()) as u64;
            let unaligned_storage_buffers = self.translation_parameters().unaligned_storage_buffers;
            let resources = StageResources {
                constant_buffers: self.constant_buffers(nvn, &shader),
                handle_buffer: self.family.handles,
                handles: &self.queue.handles[nvn].words,
                root_tables: &self.queue.root_tables,
                compute_bank: self.packed_compute.bank(nvn),
                unaligned_storage_buffers,
                texture: &state_of,
            };
            let (words, constants) = read_stage(&stage, header, header_words, &shader)
                .ok_or_else(|| unsupported(entry, "a stage shorter than its captured code"))?;
            let packed_size = resources.compute_bank.map(<[u8]>::len);
            let mut lengths = resources
                .constant_buffers
                .map(|buffer| Some(buffer.map_or(0, |(_, size)| (size / 8) as u32)));
            if let Some(size) = packed_size {
                lengths[0] = Some((size / 8) as u32);
            }
            let capture = ResourceCapture::capture(
                self.translation_parameters().selectable_banks,
                unaligned_storage_buffers,
                &lengths,
                BLOCK_POOL_LENGTH,
                BLOCK_POOL_LENGTH,
                &bound_states[nvn],
                feedback.clone(),
            )?;
            let capture = match (bind_point, bound.compute_bank) {
                (BindPoint::Compute, crate::program::compute_bank::ComputeBank::Packed(layout)) => {
                    capture.with_packed_buffer_records(layout.uniforms..layout.textures)
                }
                _ => capture,
            };
            if nvn == VERTEX
                && let (Some(offset), Some(state)) = (parameters.vertex_a, &graphics)
            {
                let header_a = shader.code + u64::from(offset);
                let (words_a, _) =
                    read_stage(&stage, header_a, header_words, &shader).ok_or_else(|| {
                        unsupported(entry, "vertex A header outside the captured program")
                    })?;
                vertex_a = Some(StageCapture::graphics(
                    isa,
                    &words_a,
                    &constants,
                    state.clone(),
                    capture.clone(),
                )?);
                vertex_a_queries = Some(StageQueries::new(
                    &self.pools,
                    stage,
                    header_a,
                    header_a + (header_words * 8) as u64,
                    resources,
                    feedback.clone(),
                ));
            }
            captures.push(match &graphics {
                Some(graphics) if nvn == TASK || nvn == MESH => {
                    let mesh = if nvn == TASK {
                        MeshStage::Task
                    } else {
                        let primitive_header = program::primitive_header(&content.bytes);
                        MeshStage::Mesh { primitive_header }
                    };
                    StageCapture::mesh(isa, &words, &constants, graphics.clone(), mesh, capture)?
                }
                Some(graphics) => {
                    StageCapture::graphics(isa, &words, &constants, graphics.clone(), capture)?
                }
                None => StageCapture::compute(
                    isa,
                    &words,
                    &constants,
                    ComputeState {
                        local_size: shader.local_size,
                        local_memory_bytes: parameters.local_memory,
                        shared_memory_bytes: parameters.shared_memory,
                    },
                    capture,
                )?,
            });
            queries.push(StageQueries::new(
                &self.pools,
                stage,
                header,
                code,
                resources,
                feedback.clone(),
            ));
        }
        let headers: Vec<GraphicsHeader> = captures
            .iter()
            .chain(vertex_a.iter())
            .filter_map(|capture| match capture.parameters() {
                StageParameters::Graphics { header, .. } => Some((**header).clone()),
                StageParameters::Compute(_) => None,
            })
            .collect();
        let parameters = self.translation_parameters();
        let (host, bindings) = (parameters.host, parameters.bindings);
        let input = match bind_point {
            BindPoint::Graphics => CompilationInput::graphics(
                captures,
                vertex_a,
                host,
                bindings,
                parameters.options(Stage::Vertex),
            )?,
            BindPoint::Compute => {
                let stage = captures.pop().expect("a compute program has its stage");
                CompilationInput::compute(
                    stage,
                    host,
                    bindings,
                    parameters.options(Stage::Compute),
                )?
            }
        };
        let providers: Vec<&dyn StageInputQueries<AccessError = _>> = queries
            .iter()
            .chain(vertex_a_queries.iter())
            .map(|queries| queries as &dyn StageInputQueries<AccessError = _>)
            .collect();
        let workers = self.created_program_workers.as_ref();
        let linked = context.program(
            input,
            replacements.clone(),
            &providers,
            || match reference {
                ProgramReference::Content(index) => workers?.take(index as u32 + 1),
                ProgramReference::Combination(_) | ProgramReference::Unbound => None,
            },
        )?;
        drop(providers);
        drop(queries);
        if let Some(workers) = workers {
            // The program came from the program table, or links several contents.
            workers.drawn(
                order
                    .iter()
                    .map(|&nvn| bound.stage_contents[nvn])
                    .filter(|&id| id != 0),
            );
        }
        let linked = FoundProgram::new(
            linked,
            &replacements,
            self.family,
            &mut self.programs.stage_tables,
        );
        if let Some(translation) =
            self.translation(&linked, order, bind_point, graphics, headers)?
        {
            self.programs
                .translations_mut(reference)
                .add_translation(translation);
            self.forget_found_program();
        }
        Ok(linked)
    }

    /// The translation of the bound stages with the inputs it read from the current state.
    fn translation(
        &self,
        found: &FoundProgram,
        order: &[usize],
        bind_point: BindPoint,
        graphics: Option<GraphicsState>,
        headers: Vec<GraphicsHeader>,
    ) -> Result<Option<Translation>, HostDriverError> {
        let linked = &found.linked;
        let mut queries = vec![Query::StageMask];
        if graphics.is_some() {
            let dependencies = GraphicsDependencies::from_compiled(linked.as_ref());
            queries.extend(
                headers
                    .into_iter()
                    .map(|header| Query::Graphics(dependencies, Box::new(header))),
            );
        }
        let device = self
            .recorder
            .as_ref()
            .expect("the executor starts before translating")
            .device();
        for &nvn in order {
            let Some(shader) = self.queue.programs.shaders[nvn] else {
                continue;
            };
            let stage = translator_stage(nvn);
            let Some(metadata) = linked.guest_metadata(stage) else {
                continue;
            };
            super::resources::supported_metadata(linked, stage, metadata, device)?;
            let slots = self.constant_buffers(nvn, &shader);
            let reads = metadata
                .textures
                .iter()
                .map(|&descriptor| (descriptor, TextureRead::Texture(descriptor)))
                .chain(
                    metadata
                        .images
                        .iter()
                        .map(|&descriptor| (descriptor, TextureRead::Image(descriptor))),
                );
            for (descriptor, read) in reads {
                let key = descriptor.key;
                // A pool heap's length follows the device's limits, whatever the bound pool's.
                let length = (!pool_indexed(key))
                    .then(|| usize::try_from(key.constant_buffer_slot).ok())
                    .flatten()
                    .map(|slot| slot & 0xffff)
                    .filter(|&slot| slot < slots.len())
                    .map(|slot| Query::BufferLength(nvn, slot));
                if let Some(query) = length
                    && !queries.contains(&query)
                {
                    queries.push(query);
                }
                if descriptor.array_length == 1 {
                    let query = Query::Texture(TextureInput {
                        stage: nvn,
                        key,
                        read,
                        handle_source: self.handle_source(nvn, key)?,
                    });
                    if !queries.contains(&query) {
                        queries.push(query);
                    }
                }
            }
            for &key in &metadata.non_buffer_fetches {
                queries.push(Query::Texture(TextureInput {
                    stage: nvn,
                    key,
                    read: TextureRead::NoBuffer,
                    handle_source: self.handle_source(nvn, key)?,
                }));
            }
        }
        let mut buffers = [None; STAGES];
        let mut inputs = Vec::with_capacity(queries.len());
        for query in queries {
            let Some(value) =
                self.translation_input(&query, bind_point, graphics.as_ref(), &mut buffers)?
            else {
                return Ok(None);
            };
            inputs.push((query, value));
        }
        let has_memory_handles = inputs.iter().any(|(query, _)| {
            matches!(
                query,
                Query::Texture(texture) if texture.handle_source == HandleSource::Memory
            )
        });
        Ok(Some(Translation {
            program: found.share(),
            inputs,
            has_memory_handles,
            graphics_matched: 0,
        }))
    }

    /// Which writes can change the words a scalar handle reads. Split handles can take their
    /// texture and sampler from different banks; the source that changes most often decides.
    fn handle_source(&self, nvn: usize, key: TextureKey) -> Result<HandleSource, AccessError> {
        let mut source = HandleSource::Bindings;
        crate::stage_queries::texture_ids(key, self.family.handles, |slot, word| {
            let packed_handle = nvn == COMPUTE
                && slot == self.family.constants.slot
                && matches!(self.queue.programs.compute_bank,
                    program::compute_bank::ComputeBank::Packed(layout)
                    if (u32::from(layout.textures)..u32::from(layout.end)).contains(&(word * 4)));
            let word_source = if slot == self.family.handles.slot || packed_handle {
                HandleSource::Bindings
            } else if jinnxd_shader::ROOT_TABLE_BANKS.contains(&u32::from(slot)) {
                HandleSource::RootTable
            } else {
                HandleSource::Memory
            };
            source = source.max(word_source);
            Ok(0)
        })?;
        Ok(source)
    }

    /// The capture's state of each bound texture of NVN stage `nvn`, by its handle's key.
    fn bound_texture_states(&self, nvn: usize) -> Vec<(TextureKey, TextureState)> {
        self.queue.handles[nvn]
            .texture_words(self.family.handles)
            .filter(|&(_, handle)| handle != 0)
            .map(|(word, handle)| {
                let key = TextureKey {
                    constant_buffer_slot: -1,
                    handle: word as i32,
                };
                (key, self.handle_state(handle))
            })
            .collect()
    }
}

/// A stage's code words from `header`, with `header_words` of program header first, and its
/// compiler constants, from the stage's content; code words past the content's end are zero.
/// None when the header or the constants are outside the content.
fn read_stage(
    stage: &StageBytes<'_>,
    header: u64,
    header_words: usize,
    shader: &program::Shader,
) -> Option<(Vec<u64>, Vec<u8>)> {
    let available = stage.from(header)?;
    available.get(..header_words * size_of::<u64>())?;
    let mut words = vec![0u8; (header_words + CAPTURED_CODE_WORDS) * 8];
    let length = words.len().min(available.len());
    words[..length].copy_from_slice(&available[..length]);
    let words = words
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let constants = stage
        .get(shader.constants, shader.constants_size as usize)?
        .to_vec();
    Some((words, constants))
}
/// The guest stage with stage hash `hash` at NVN stage `nvn`, with the module that
/// `replacements` replaces it with.
pub(super) fn guest_stage(
    replacements: &ProgramReplacements,
    nvn: usize,
    hash: StageHash,
) -> GuestStage {
    GuestStage {
        stage: translator_stage(nvn),
        hash,
        module: match replacements.find(&hash) {
            Some(Replacement::Shader(module)) => Some(module.clone()),
            _ => None,
        },
    }
}
/// The translator's stage of NVN stage `nvn`.
pub(super) fn translator_stage(nvn: usize) -> Stage {
    GRAPHICS
        .iter()
        .find(|(graphics, _)| *graphics == nvn)
        .map_or(Stage::Compute, |(_, stage)| *stage)
}
