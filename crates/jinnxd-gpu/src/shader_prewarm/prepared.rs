//! Stored translations, indexed before the game starts and as background
//! preparation stores more. A program-table miss can admit a matching
//! translation for native creation.
use super::preparation::PrewarmObservations;
use crate::CreatedProgram;
use jinnxd_shader::{
    CompilationInput, CompilationView, GraphicsDependencies, GraphicsHeader, GraphicsState,
    QueryResult, Stage, StageCapture, StageParameters,
};
use jinnxd_vulkan::compute::{
    CodeDigest, CodeKey, InlineProgram, PreparedProgram, PrewarmRecord, PrewarmStore,
    ProgramLookupKey, ShaderCacheHandle, StageCodeKey, StageHead, StoredProgram,
    StoredProgramError,
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};

/// The shortest time between two lookup summaries in the log.
const LOOKUP_LOG_INTERVAL: Duration = Duration::from_secs(10);

/// Prepared translations and observed graphics states shared between the
/// GPU thread, the prewarm worker and the threads that prepare the programs a
/// game creates. Locks serialize indexing and lookup, and observation updates
/// and worker reads.
pub(crate) struct Prewarmer {
    cache: ShaderCacheHandle,
    index: Mutex<Index>,
    observed: Mutex<PrewarmObservations>,
    /// Takes the programs made when the game creates them, until a write fails.
    created: Mutex<Option<Arc<PrewarmStore>>>,
}

/// Prepared programs by their stage headers, and the outcomes of looking
/// them up.
#[derive(Default)]
struct Index {
    programs: HashMap<ProgramLookupKey, Vec<IndexedProgram>>,
    outcomes: LookupOutcomes,
}

struct IndexedProgram {
    /// A stored program with a code key.
    stored: StoredProgram,
    /// The program's capture, once a lookup with its code key read it.
    program: Option<PreparedProgram>,
    /// The stored translation, once a lookup with the same code read it.
    translation: Option<InlineProgram>,
}

/// The indexed program's capture, read from its record on first use.
fn read_program<'a>(
    program: &'a mut Option<PreparedProgram>,
    stored: &StoredProgram,
    cache: &ShaderCacheHandle,
) -> Result<&'a PreparedProgram, StoredProgramError> {
    match program {
        Some(program) => Ok(program),
        unread @ None => Ok(unread.insert(cache.stored_program(stored)?)),
    }
}

fn warn_unusable(name: &str, error: &dyn std::fmt::Display) {
    log::warn!(target: "Gpu", "Shader prewarm: prepared program {name} unusable ({error})");
}

impl Prewarmer {
    pub(crate) fn activity(&self) -> PrewarmLookupActivity {
        self.lock_index().outcomes.activity
    }
    /// Indexes the programs of `store`, and starts with the graphics states observed during
    /// cache loading.
    pub(crate) fn new(
        cache: ShaderCacheHandle,
        observed: PrewarmObservations,
        store: &PrewarmStore,
    ) -> Self {
        let prewarmer = Self {
            cache,
            index: Mutex::default(),
            observed: Mutex::new(observed),
            created: Mutex::default(),
        };
        prewarmer.index_prepared_programs(store);
        prewarmer
    }
    /// Keeps the programs made when the game creates them in `store`.
    pub(crate) fn storing_created(self, store: Arc<PrewarmStore>) -> Self {
        *self.lock_created() = Some(store);
        self
    }
    /// Records the graphics state of a program translated for a draw.
    pub(crate) fn observe(&self, input: &CompilationInput) {
        self.observed
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .observe_input(input);
    }
    pub(crate) fn learned(&self) -> Option<(GraphicsState, bool)> {
        self.observed
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .learned()
    }
    fn lock_index(&self) -> MutexGuard<'_, Index> {
        self.index.lock().unwrap_or_else(|error| error.into_inner())
    }
    fn lock_created(&self) -> MutexGuard<'_, Option<Arc<PrewarmStore>>> {
        self.created
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
    /// Indexes a program that background preparation stored, without
    /// creating a native program.
    pub(crate) fn index(&self, stored: StoredProgram, program: PreparedProgram) {
        Self::insert(&mut self.lock_index(), stored, Some(program));
    }
    /// Returns whether the program was added: it has a code key, without which it is never
    /// served, and is not indexed under another identifier.
    fn insert(index: &mut Index, stored: StoredProgram, program: Option<PreparedProgram>) -> bool {
        let Some(lookup) = stored.key().map(CodeKey::lookup_key) else {
            return false;
        };
        let programs = index.programs.entry(lookup).or_default();
        let added = programs
            .iter()
            .all(|indexed| indexed.stored.name() != stored.name());
        if added {
            programs.push(IndexedProgram {
                stored,
                program,
                translation: None,
            });
        }
        added
    }
    /// Indexes the prepared programs in `store` by the code keys the store
    /// holds, so the first draws can use them. The first lookup with a
    /// program's code key reads its capture and translation.
    fn index_prepared_programs(&self, store: &PrewarmStore) {
        let started = Instant::now();
        let mut index = self.lock_index();
        let count = store
            .stored()
            .into_iter()
            .map(|stored| Self::insert(&mut index, stored, None))
            .filter(|&indexed| indexed)
            .count();
        drop(index);
        log::info!(
            target: "Gpu",
            "Shader prewarm: {count} prepared programs available after {} ms",
            started.elapsed().as_millis()
        );
    }
    /// The stored program that a translation of `input`, whose stages are captured in full, would
    /// give again. Reads the records of the programs with its code, without the lock.
    pub(crate) fn translation_of(
        &self,
        input: &CompilationInput,
    ) -> Option<(StoredProgram, InlineProgram)> {
        self.with_code_of(input).into_iter().find_map(|stored| {
            let inline = self
                .cache
                .stored_translation(&stored)
                .inspect_err(|error| warn_unusable(stored.name(), error))
                .ok()?;
            let captured = inline.source().captured_input()?;
            let specialization = captured.successful_specialization(inline.translated())?;
            // The stored capture holds what the translation read, so `input` is reduced alike.
            captured
                .matches_successful(
                    &input.specialization_only(inline.translated()),
                    &specialization,
                )
                .then_some((stored, inline))
        })
    }
    /// The stored programs made from the code that `input` captures in full.
    fn with_code_of(&self, input: &CompilationInput) -> Vec<StoredProgram> {
        let Some(captured) = input
            .stages()
            .iter()
            .chain(input.vertex_a())
            .map(|stage| Some((stage.stage(), captured_head(stage)?)))
            .collect::<Option<Vec<_>>>()
        else {
            return Vec::new();
        };
        let holds = |code: &StageCodeKey, stage: &StageCapture| {
            let words = stage.discovery().code_words().get(..code.words());
            words.is_some_and(|words| CodeDigest::of(words) == code.digest())
        };
        let index = self.lock_index();
        let candidates = index.programs.get(captured.as_slice());
        candidates
            .into_iter()
            .flatten()
            .map(|candidate| &candidate.stored)
            .filter(|stored| {
                stored.key().is_some_and(|key| {
                    key.stages()
                        .iter()
                        .chain(key.vertex_a())
                        .zip(input.stages().iter().chain(input.vertex_a()))
                        .all(|(code, stage)| holds(code, stage))
                })
            })
            .cloned()
            .collect()
    }
    /// Stores and indexes a program made when the game created it. None when no store takes it,
    /// as after a failed write.
    pub(crate) fn store_created(&self, record: PrewarmRecord) -> Option<StoredProgram> {
        let mut created = self.lock_created();
        let store = created.clone()?;
        drop(created);
        match store.add_created(record) {
            Ok(stored) => {
                Self::insert(&mut self.lock_index(), stored.clone(), None);
                Some(stored)
            }
            Err(error) => {
                created = self.lock_created();
                if created.take().is_some() {
                    log::error!(target: "Gpu", "Programs created in play are not stored: {error}");
                }
                None
            }
        }
    }
    /// After a program-table miss, removes a prepared translation whose code,
    /// state and resources match the program. Reads the translation on the
    /// first lookup with matching code because its specialization is stored
    /// with it. Counts the outcome for the lookup summary. Skips `refused`, which
    /// does not match.
    pub(crate) fn try_take<E>(
        &self,
        input: &CompilationInput,
        view: &CompilationView<'_, E>,
        refused: Option<&CreatedProgram>,
    ) -> QueryResult<Option<InlineProgram>, E> {
        let headers = lookup_headers(input, view)?;
        let mut index = self.lock_index();
        let Index { programs, outcomes } = &mut *index;
        let lookup = match headers {
            Ok(headers) => match programs.get_mut(&headers) {
                Some(candidates) => self.find(candidates, input, view, refused)?,
                None => Lookup::Missed(Miss::NotPrepared),
            },
            Err(miss) => Lookup::Missed(miss),
        };
        let taken = outcomes.record(lookup);
        outcomes.log_if_due();
        Ok(taken)
    }
    /// Removes and returns the first candidate that matches, or the miss
    /// reason closest to a match. Skips `refused`.
    fn find<E>(
        &self,
        candidates: &mut Vec<IndexedProgram>,
        input: &CompilationInput,
        view: &CompilationView<'_, E>,
        refused: Option<&CreatedProgram>,
    ) -> QueryResult<Lookup, E> {
        let mut miss = Miss::NotPrepared;
        let mut live = LiveDigests::new(view);
        let refused = refused.and_then(|program| Some((program.stored()?, program)));
        let mut position = 0;
        while position < candidates.len() {
            let IndexedProgram {
                stored,
                program,
                translation: read_translation,
            } = &mut candidates[position];
            if let Some((held, refused)) = &refused
                && held.name() == stored.name()
            {
                miss = miss.closer(refused.miss(input));
                position += 1;
                continue;
            }
            if !stored.key().is_some_and(|key| live.matches(key)) {
                position += 1;
                continue;
            }
            // Reading the records holds up the draw as a translation would.
            let _wait = (program.is_none() || read_translation.is_none())
                .then(jinnxd_vulkan::ShaderWait::start);
            let program = match read_program(program, stored, &self.cache) {
                Ok(program) => program,
                Err(error) => {
                    warn_unusable(stored.name(), &error);
                    candidates.remove(position);
                    continue;
                }
            };
            if !view.code_matches(program.input())? {
                position += 1;
                continue;
            }
            let translation = match read_translation.take() {
                Some(translation) => translation,
                None => match self.cache.prepared_translation(program) {
                    Ok(translation) => translation,
                    Err(error) => {
                        warn_unusable(program.name(), &error);
                        candidates.remove(position);
                        continue;
                    }
                },
            };
            let matched = view.matches(program.input(), translation.translated());
            if matches!(matched, Ok(true)) {
                candidates.remove(position);
                return Ok(Lookup::Served(translation));
            }
            if matched.is_ok() {
                let dependencies = GraphicsDependencies::from_compiled(translation.translated());
                miss = miss.closer(state_miss(dependencies, program.input(), input));
            }
            *read_translation = Some(translation);
            matched?;
            position += 1;
        }
        Ok(Lookup::Missed(miss))
    }
}

impl Drop for Prewarmer {
    /// Logs the session's final lookup summary.
    fn drop(&mut self) {
        let outcomes = &mut self
            .index
            .get_mut()
            .unwrap_or_else(|error| error.into_inner())
            .outcomes;
        if outcomes.unlogged {
            outcomes.log();
        }
    }
}

/// The lookup header of a captured stage; none for a graphics stage without one.
fn captured_head(stage: &StageCapture) -> Option<StageHead> {
    match stage.parameters() {
        StageParameters::Compute(state) => Some(StageHead::Compute(*state)),
        StageParameters::Graphics { .. } => stage
            .raw_graphics_header()
            .copied()
            .map(StageHead::Graphics),
    }
}

/// The program's live stage headers, or the miss reason when the index cannot
/// serve it.
fn lookup_headers<E>(
    input: &CompilationInput,
    view: &CompilationView<'_, E>,
) -> QueryResult<Result<ProgramLookupKey, Miss>, E> {
    if let [stage] = input.stages()
        && let StageParameters::Compute(state) = stage.parameters()
    {
        return Ok(Ok(
            vec![(Stage::Compute, StageHead::Compute(*state))].into_boxed_slice()
        ));
    }
    if !input.is_graphics_group() {
        return Ok(Err(Miss::OtherStages));
    }
    let mut heads =
        Vec::with_capacity(input.stages().len() + usize::from(input.vertex_a().is_some()));
    for (index, stage) in input.stages().iter().enumerate() {
        let Some(header) = view.live_header(index)? else {
            return Ok(Err(Miss::NotPrepared));
        };
        heads.push((stage.stage(), StageHead::Graphics(header)));
    }
    if input.vertex_a().is_some() {
        let Some(header) = view.live_vertex_a_header()? else {
            return Ok(Err(Miss::NotPrepared));
        };
        heads.push((Stage::Vertex, StageHead::Graphics(header)));
    }
    Ok(Ok(heads.into_boxed_slice()))
}

/// Digests of the live program's leading code words, read once for each
/// stage and length that a candidate's code key covers.
struct LiveDigests<'v, 'a, E> {
    view: &'v CompilationView<'a, E>,
    digests: HashMap<(Option<usize>, usize), Option<CodeDigest>>,
}

impl<'v, 'a, E> LiveDigests<'v, 'a, E> {
    fn new(view: &'v CompilationView<'a, E>) -> Self {
        Self {
            view,
            digests: HashMap::new(),
        }
    }
    /// Whether the live code has the code key's digests. The headers already
    /// matched through the index.
    fn matches(&mut self, key: &CodeKey) -> bool {
        let stages_ok = key.stages().iter().enumerate().all(|(stage, code)| {
            let view = self.view;
            *self
                .digests
                .entry((Some(stage), code.words()))
                .or_insert_with(|| {
                    view.live_code(stage, code.words())
                        .map(|live| CodeDigest::of(&live))
                })
                == Some(code.digest())
        });
        if !stages_ok {
            return false;
        }
        key.vertex_a().is_none_or(|code| {
            let view = self.view;
            *self.digests.entry((None, code.words())).or_insert_with(|| {
                view.live_vertex_a_code(code.words())
                    .map(|live| CodeDigest::of(&live))
            }) == Some(code.digest())
        })
    }
}

/// The result of looking up a prepared program after a program-table miss.
enum Lookup {
    Served(InlineProgram),
    Missed(Miss),
}

enum Miss {
    NotPrepared,
    OtherStages,
    State(Vec<String>),
    Resources,
}

impl Miss {
    fn closer(self, other: Self) -> Self {
        match (self, other) {
            (Miss::Resources, _) | (_, Miss::Resources) => Miss::Resources,
            (Miss::State(fields), _) | (_, Miss::State(fields)) => Miss::State(fields),
            (miss, _) => miss,
        }
    }
}

impl CreatedProgram {
    /// Why the program does not serve a draw of `input` that it was refused for.
    fn miss(&self, input: &CompilationInput) -> Miss {
        let dependencies = GraphicsDependencies::from_compiled(self.metadata());
        state_miss(dependencies, self.input(), input)
    }
}

/// `Resources` when every stage's parameters match, otherwise `State` with
/// the fields of the program's state that alone prevent a match.
fn state_miss(
    dependencies: GraphicsDependencies,
    prepared: &CompilationInput,
    current: &CompilationInput,
) -> Miss {
    let mut fields = Vec::new();
    let mut state_differs = false;
    for (prepared_stage, current_stage) in prepared.stages().iter().zip(current.stages()) {
        let (prepared_parameters, current_parameters) =
            (prepared_stage.parameters(), current_stage.parameters());
        if dependencies.matches_parameters(prepared_parameters, current_parameters) {
            continue;
        }
        state_differs = true;
        if let (
            StageParameters::Graphics {
                header,
                state: prepared,
            },
            StageParameters::Graphics { state: current, .. },
        ) = (prepared_parameters, current_parameters)
        {
            for field in blocking_fields(dependencies, header, prepared, current) {
                if !fields.contains(&field) {
                    fields.push(field);
                }
            }
        }
    }
    if state_differs {
        Miss::State(fields)
    } else {
        Miss::Resources
    }
}

fn blocking_fields(
    dependencies: GraphicsDependencies,
    header: &GraphicsHeader,
    prepared: &GraphicsState,
    current: &GraphicsState,
) -> Vec<String> {
    let (Ok(Value::Object(prepared_fields)), Ok(Value::Object(current_fields))) = (
        serde_json::to_value(prepared),
        serde_json::to_value(current),
    ) else {
        return Vec::new();
    };
    current_fields
        .iter()
        .filter(|(name, value)| prepared_fields.get(*name) != Some(value))
        .filter(|(name, value)| {
            let mut changed = prepared_fields.clone();
            changed.insert((*name).clone(), (*value).clone());
            serde_json::from_value::<GraphicsState>(Value::Object(changed))
                .is_ok_and(|changed| !dependencies.matches(header, prepared, &changed))
        })
        .map(|(name, _)| name.clone())
        .collect()
}

/// Counts of prepared-program lookups since the session started.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PrewarmLookupActivity {
    pub served: u64,
    pub other_stages: u64,
    pub not_prepared: u64,
    pub state: u64,
    pub resources: u64,
}

#[derive(Default)]
struct LookupOutcomes {
    activity: PrewarmLookupActivity,
    state_fields: BTreeMap<String, usize>,
    logged_at: Option<Instant>,
    unlogged: bool,
}

impl LookupOutcomes {
    fn record(&mut self, lookup: Lookup) -> Option<InlineProgram> {
        self.unlogged = true;
        let miss = match lookup {
            Lookup::Served(program) => {
                self.activity.served += 1;
                return Some(program);
            }
            Lookup::Missed(miss) => miss,
        };
        match miss {
            Miss::OtherStages => self.activity.other_stages += 1,
            Miss::NotPrepared => self.activity.not_prepared += 1,
            Miss::State(fields) => {
                self.activity.state += 1;
                for field in fields {
                    *self.state_fields.entry(field).or_default() += 1;
                }
            }
            Miss::Resources => self.activity.resources += 1,
        }
        None
    }
    fn log_if_due(&mut self) {
        if self.unlogged
            && self
                .logged_at
                .is_none_or(|logged| logged.elapsed() >= LOOKUP_LOG_INTERVAL)
        {
            self.log();
        }
    }
    fn log(&mut self) {
        let activity = self.activity;
        let compiled =
            activity.other_stages + activity.not_prepared + activity.state + activity.resources;
        let mut counted: Vec<_> = self.state_fields.iter().collect();
        counted.sort_by(|a, b| b.1.cmp(a.1));
        let fields = if counted.is_empty() {
            String::new()
        } else {
            let counted: Vec<_> = counted
                .into_iter()
                .map(|(field, count)| format!("{field} {count}"))
                .collect();
            format!(" ({})", counted.join(", "))
        };
        log::info!(
            target: "Gpu",
            "Shader prewarm: {} program-table misses, {} used prepared programs, {compiled} compiled: {} not prepared, {} other stage groups, {} different graphics state{fields}, {} different resources",
            activity.served + compiled,
            activity.served,
            activity.not_prepared,
            activity.other_stages,
            activity.state,
            activity.resources,
        );
        self.logged_at = Some(Instant::now());
        self.unlogged = false;
    }
}
