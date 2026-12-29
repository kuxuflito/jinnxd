//! Borrowed translation queries; worker captures and persistent identities stay owned.
use super::*;
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    convert::Infallible,
    sync::Arc,
};

#[derive(Debug, PartialEq, Eq)]
pub enum QueryError<E> {
    Discovery(DiscoveryError),
    Capture(CaptureError),
    Access(E),
}
pub type QueryResult<T, E> = Result<T, QueryError<E>>;

/// One issuing stage, including its vertex-A role. Offsets are bytes except
/// constant_buffer_word, whose offset is in words, matching TextureKey.
pub trait StageInputQueries {
    type AccessError;
    fn code_word(&self, byte_offset: u64) -> QueryResult<u64, Self::AccessError>;
    fn cb1_word(&self, byte_offset: u32) -> QueryResult<u32, Self::AccessError>;
    fn complete_code(&self, byte_extent: u64) -> QueryResult<Arc<[u64]>, Self::AccessError>;
    fn graphics_header(
        &self,
    ) -> QueryResult<Option<[u64; GRAPHICS_HEADER_WORDS]>, Self::AccessError> {
        Ok(None)
    }
    fn code_matches(&self, captured: &DiscoveryInput) -> QueryResult<bool, Self::AccessError> {
        for (index, &word) in captured.code_words().iter().enumerate() {
            if self.code_word(index as u64 * 8)? != word {
                return Ok(false);
            }
        }
        for (offset, word) in captured.extra_code_words() {
            if self.code_word(offset)? != word {
                return Ok(false);
            }
        }
        Ok(true)
    }
    fn recorded_capture(&self) -> Option<Result<StageCapture, CaptureError>> {
        None
    }
    fn failure_capture(&self) -> Option<Result<StageCapture, CaptureError>> {
        None
    }

    fn constant_buffer_word(
        &self,
        slot: u16,
        word_offset: u32,
    ) -> QueryResult<Option<u32>, Self::AccessError>;
    fn texture(&self, key: TextureKey) -> QueryResult<TextureState, Self::AccessError>;
    /// How a comparison sample of `key` is translated, asked only for comparison samples:
    /// `None` when a recorded source holds none.
    fn texture_comparison(
        &self,
        key: TextureKey,
    ) -> QueryResult<Option<TextureComparison>, Self::AccessError>;
    fn constant_buffer_array_length(&self, slot: u32) -> QueryResult<u32, Self::AccessError>;
    fn texture_pool_length(&self) -> u32;
    fn sampler_pool_length(&self) -> u32;
    fn constant_buffer_use(&self) -> u32;
    fn unaligned_storage_buffers(&self) -> bool;
    fn transform_feedback(&self) -> &TransformFeedback;
}
impl StageInputQueries for StageCapture {
    type AccessError = Infallible;
    fn code_word(&self, offset: u64) -> QueryResult<u64, Infallible> {
        self.discovery()
            .read_word(offset)
            .map_err(QueryError::Discovery)
    }
    fn graphics_header(&self) -> QueryResult<Option<[u64; GRAPHICS_HEADER_WORDS]>, Infallible> {
        Ok(self.raw_graphics_header().copied())
    }
    fn cb1_word(&self, offset: u32) -> QueryResult<u32, Infallible> {
        self.discovery().cb1(offset).map_err(QueryError::Discovery)
    }
    fn complete_code(&self, extent: u64) -> QueryResult<Arc<[u64]>, Infallible> {
        if let Some(range) = self
            .discovery()
            .require_code_range(extent)
            .map_err(QueryError::Discovery)?
        {
            return Err(QueryError::Discovery(DiscoveryError::RequiredCodeRanges(
                vec![range],
            )));
        }
        Ok(self
            .discovery()
            .captured_code_words(0, (extent / 8) as usize)
            .map(|(_, word)| word)
            .collect::<Vec<_>>()
            .into())
    }
    fn constant_buffer_word(&self, slot: u16, offset: u32) -> QueryResult<Option<u32>, Infallible> {
        Ok(self.resources().constant_buffer_word(slot, offset))
    }
    fn texture(&self, key: TextureKey) -> QueryResult<TextureState, Infallible> {
        self.resources().texture(key).map_err(QueryError::Capture)
    }
    fn texture_comparison(
        &self,
        key: TextureKey,
    ) -> QueryResult<Option<TextureComparison>, Infallible> {
        Ok(self.resources().texture_comparison(key))
    }
    fn constant_buffer_array_length(&self, slot: u32) -> QueryResult<u32, Infallible> {
        self.resources()
            .constant_buffer_array_length(slot)
            .map_err(QueryError::Capture)
    }
    fn texture_pool_length(&self) -> u32 {
        self.resources().texture_pool_length()
    }
    fn sampler_pool_length(&self) -> u32 {
        self.resources().sampler_pool_length()
    }
    fn constant_buffer_use(&self) -> u32 {
        self.resources().constant_buffer_use()
    }
    fn unaligned_storage_buffers(&self) -> bool {
        self.resources().unaligned_storage_buffers()
    }
    fn transform_feedback(&self) -> &TransformFeedback {
        self.resources().transform_feedback()
    }
}

#[derive(Default)]
struct ReadLog {
    code: BTreeMap<u64, u64>,
    complete_code: Option<Arc<[u64]>>,
    cb1: BTreeMap<u32, u32>,
    textures: BTreeMap<TextureKey, TextureState>,
    comparisons: BTreeMap<TextureKey, TextureComparison>,
    lengths: BTreeMap<u32, u32>,
    failed_textures: BTreeMap<TextureKey, CaptureError>,
    failed_lengths: std::collections::BTreeSet<u32>,
}
/// Each provider call finishes before the recorder is borrowed. Guest read
/// callbacks therefore never run under a recorder borrow or a journal lock.
pub struct RecordingQueries<'a, Q: StageInputQueries + ?Sized> {
    stage: &'a StageCapture,
    provider: &'a Q,
    reads: RefCell<ReadLog>,
    fixed: FixedQueries,
    queried_pools: [Cell<bool>; 2],
    queried_constant_buffer_use: Cell<bool>,
}
impl<'a, Q: StageInputQueries + ?Sized> RecordingQueries<'a, Q> {
    pub fn new(stage: &'a StageCapture, provider: &'a Q) -> Self {
        Self {
            stage,
            provider,
            reads: RefCell::new(ReadLog::default()),
            queried_pools: [Cell::new(false), Cell::new(false)],
            queried_constant_buffer_use: Cell::new(false),
            fixed: FixedQueries {
                constant_buffer_use: provider.constant_buffer_use(),
                unaligned: provider.unaligned_storage_buffers(),
                texture_pool: provider.texture_pool_length(),
                sampler_pool: provider.sampler_pool_length(),
                feedback: provider.transform_feedback().clone(),
            },
        }
    }
    pub fn capture(&self) -> Result<StageCapture, CaptureError> {
        let reads = self.reads.borrow();
        let code = reads
            .complete_code
            .clone()
            .ok_or(CaptureError::InvalidStageGroup)?;
        Ok(self.stage.recorded_queries(
            code,
            &reads.cb1,
            &reads.textures,
            &reads.comparisons,
            &reads.lengths,
            &self.fixed,
        ))
    }
}
impl<Q: StageInputQueries + ?Sized> StageInputQueries for RecordingQueries<'_, Q> {
    type AccessError = Q::AccessError;
    fn code_word(&self, offset: u64) -> QueryResult<u64, Self::AccessError> {
        // The provider copies one stack word first, preserving a genuine access
        // error at an invalid target before recording/admission diagnostics.
        let value = self.provider.code_word(offset)?;
        self.reads.borrow_mut().code.insert(offset, value);
        Ok(value)
    }
    fn cb1_word(&self, offset: u32) -> QueryResult<u32, Self::AccessError> {
        let value = self.provider.cb1_word(offset)?;
        self.reads.borrow_mut().cb1.insert(offset, value);
        Ok(value)
    }
    fn complete_code(&self, extent: u64) -> QueryResult<Arc<[u64]>, Self::AccessError> {
        let mut value = self.provider.complete_code(extent)?;
        let mut reads = self.reads.borrow_mut();
        // Dense identity also includes skipped bytes. Preserve words already
        // consumed by discovery if guest code changed before this later copy.
        for (&offset, &word) in &reads.code {
            let index = (offset / 8) as usize;
            if value.get(index).is_some_and(|&old| old != word) {
                Arc::make_mut(&mut value)[index] = word;
            }
        }
        reads.complete_code = Some(value.clone());
        Ok(value)
    }
    fn recorded_capture(&self) -> Option<Result<StageCapture, CaptureError>> {
        Some(self.capture())
    }
    fn failure_capture(&self) -> Option<Result<StageCapture, CaptureError>> {
        let reads = self.reads.borrow();
        let discovery = self.stage.discovery().recorded_failure(
            reads.complete_code.clone(),
            &reads.code,
            &reads.cb1,
        );
        let stage = self.stage.recorded_queries(
            reads
                .complete_code
                .clone()
                .unwrap_or_else(|| self.stage.discovery().shared_code_words().clone()),
            &reads.cb1,
            &reads.textures,
            &reads.comparisons,
            &reads.lengths,
            &self.fixed,
        );
        Some(Ok(stage.recorded_failure(
            discovery,
            &reads.failed_textures,
            &reads.failed_lengths,
            [self.queried_pools[0].get(), self.queried_pools[1].get()],
            self.queried_constant_buffer_use.get(),
            self.stage.resources().failure_identity().is_none(),
        )))
    }

    fn constant_buffer_word(
        &self,
        slot: u16,
        offset: u32,
    ) -> QueryResult<Option<u32>, Self::AccessError> {
        self.provider.constant_buffer_word(slot, offset)
    }
    fn texture(&self, key: TextureKey) -> QueryResult<TextureState, Self::AccessError> {
        let value = match self.provider.texture(key) {
            Ok(value) => value,
            Err(error) => {
                if let QueryError::Capture(error) = &error {
                    self.reads
                        .borrow_mut()
                        .failed_textures
                        .insert(key, error.clone());
                }
                return Err(error);
            }
        };
        self.reads.borrow_mut().textures.insert(key, value);
        // Successful cache identity retains handle-buffer length even when
        // scalar texture emission did not need an array-length query.
        if !key.is_pool_indexed() {
            let slot = if key.constant_buffer_slot < 0 {
                u32::from(self.stage.resources().default_texture_slot())
            } else {
                key.constant_buffer_slot as u32 & 0xffff
            };
            match self.provider.constant_buffer_array_length(slot) {
                Ok(length) => {
                    self.reads.borrow_mut().lengths.insert(slot, length);
                }
                Err(QueryError::Capture(CaptureError::MissingConstantBufferLength(_))) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(value)
    }
    fn texture_comparison(
        &self,
        key: TextureKey,
    ) -> QueryResult<Option<TextureComparison>, Self::AccessError> {
        let value = self.provider.texture_comparison(key)?;
        if let Some(comparison) = value {
            self.reads.borrow_mut().comparisons.insert(key, comparison);
        }
        Ok(value)
    }
    fn constant_buffer_array_length(&self, slot: u32) -> QueryResult<u32, Self::AccessError> {
        let value = match self.provider.constant_buffer_array_length(slot) {
            Ok(value) => value,
            Err(error) => {
                if matches!(error, QueryError::Capture(_)) {
                    self.reads.borrow_mut().failed_lengths.insert(slot);
                }
                return Err(error);
            }
        };
        self.reads.borrow_mut().lengths.insert(slot, value);
        Ok(value)
    }
    fn texture_pool_length(&self) -> u32 {
        self.queried_pools[0].set(true);
        self.provider.texture_pool_length()
    }
    fn sampler_pool_length(&self) -> u32 {
        self.queried_pools[1].set(true);
        self.provider.sampler_pool_length()
    }
    fn constant_buffer_use(&self) -> u32 {
        self.queried_constant_buffer_use.set(true);
        self.provider.constant_buffer_use()
    }
    fn unaligned_storage_buffers(&self) -> bool {
        self.provider.unaligned_storage_buffers()
    }
    fn transform_feedback(&self) -> &TransformFeedback {
        self.provider.transform_feedback()
    }
}

/// Live access failures remain typed at the entry boundary. The scoped adapter
/// uses an internal marker through the existing Clone/Eq shader error types.
#[derive(Debug, PartialEq, Eq)]
pub enum TranslationError<E> {
    Shader(spirv::ShaderError),
    Access(E),
}
pub struct CompilationView<'a, E> {
    input: &'a CompilationInput,
    stages: Vec<&'a dyn StageInputQueries<AccessError = E>>,
    vertex_a: Option<&'a dyn StageInputQueries<AccessError = E>>,
}
impl<'a, E> CompilationView<'a, E> {
    pub fn new(
        input: &'a CompilationInput,
        stages: Vec<&'a dyn StageInputQueries<AccessError = E>>,
        vertex_a: Option<&'a dyn StageInputQueries<AccessError = E>>,
    ) -> Result<Self, CaptureError> {
        if stages.len() != input.stages().len() || vertex_a.is_some() != input.vertex_a().is_some()
        {
            return Err(CaptureError::InvalidStageGroup);
        }
        Ok(Self {
            input,
            stages,
            vertex_a,
        })
    }
    pub fn failure_input(&self) -> Option<CompilationInput> {
        let stages = self
            .stages
            .iter()
            .map(|q| q.failure_capture()?.ok())
            .collect::<Option<Vec<_>>>()?;
        let vertex_a = match self.vertex_a {
            Some(q) => Some(q.failure_capture()?.ok()?),
            None => None,
        };
        self.recorded_input(stages, vertex_a).ok()
    }

    pub fn capture(&self) -> Result<CompilationInput, CaptureError> {
        let stages = self
            .stages
            .iter()
            .map(|q| {
                q.recorded_capture()
                    .ok_or(CaptureError::InvalidStageGroup)?
            })
            .collect::<Result<Vec<_>, _>>()?;
        let vertex_a = self
            .vertex_a
            .map(|q| {
                q.recorded_capture()
                    .ok_or(CaptureError::InvalidStageGroup)?
            })
            .transpose()?;
        self.recorded_input(stages, vertex_a)
    }
    /// Whether the captured program's stage kinds, headers and code are this
    /// view's guest code; its state and resources are not compared.
    pub fn code_matches(&self, captured: &CompilationInput) -> QueryResult<bool, E> {
        if !self.same_group(captured) {
            return Ok(false);
        }
        for ((old, new), queries) in self.stage_pairs(captured) {
            if old.isa() != new.isa()
                || old.stage() != new.stage()
                || old.raw_graphics_header() != new.raw_graphics_header()
                || !stage_code_matches(old, queries)?
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
    /// The raw graphics header of stage `stage`, read from the live guest
    /// code; `None` when it cannot be read.
    pub fn live_header(
        &self,
        stage: usize,
    ) -> QueryResult<Option<[u64; GRAPHICS_HEADER_WORDS]>, E> {
        query_graphics_header(self.stages.get(stage).copied())
    }
    /// The raw graphics header of vertex A, when present.
    pub fn live_vertex_a_header(&self) -> QueryResult<Option<[u64; GRAPHICS_HEADER_WORDS]>, E> {
        query_graphics_header(self.vertex_a)
    }
    /// The first `words` instruction words of stage `stage`, read from the
    /// live guest code in one block; `None` when they cannot be read, for
    /// example because they extend past mapped memory.
    pub fn live_code(&self, stage: usize, words: usize) -> Option<Arc<[u64]>> {
        query_live_code(self.stages.get(stage).copied(), words)
    }
    /// The first `words` instruction words of vertex A, when present.
    pub fn live_vertex_a_code(&self, words: usize) -> Option<Arc<[u64]>> {
        query_live_code(self.vertex_a, words)
    }
    fn same_group(&self, captured: &CompilationInput) -> bool {
        captured.host() == self.input.host()
            && captured.bindings() == self.input.bindings()
            && captured.options() == self.input.options()
            && captured.stages().len() == self.input.stages().len()
            && captured.vertex_a().is_some() == self.input.vertex_a().is_some()
    }
    /// Each captured stage with this view's stage and its live queries.
    fn stage_pairs<'s, 'c>(
        &'s self,
        captured: &'c CompilationInput,
    ) -> impl Iterator<
        Item = (
            (&'c StageCapture, &'a StageCapture),
            &'a dyn StageInputQueries<AccessError = E>,
        ),
    > + use<'s, 'a, 'c, E> {
        captured
            .stages()
            .iter()
            .zip(self.input.stages())
            .zip(self.stages.iter().copied())
            .chain(
                captured
                    .vertex_a()
                    .zip(self.input.vertex_a())
                    .zip(self.vertex_a),
            )
    }
    /// Failure identities already contain the complete journal, including
    /// failed resource queries. Do not invent compiled metadata for a rejection.
    pub fn matches_failure(&self, captured: &CompilationInput) -> QueryResult<bool, E> {
        if !self.same_group(captured) {
            return Ok(false);
        }
        macro_rules! read {
            ($query:expr) => {
                match $query {
                    Ok(value) => value,
                    Err(QueryError::Access(error)) => return Err(QueryError::Access(error)),
                    Err(_) => return Ok(false),
                }
            };
        }
        for ((old, new), queries) in self.stage_pairs(captured) {
            if old.isa() != new.isa()
                || old.resources().packed_buffer_words != new.resources().packed_buffer_words
                || old.stage() != new.stage()
                || old.parameters() != new.parameters()
                || old.raw_graphics_header() != new.raw_graphics_header()
                || !stage_code_matches(old, queries)?
            {
                return Ok(false);
            }
            for (offset, value) in old.discovery().compared_cb1() {
                if read!(queries.cb1_word(offset)) != value {
                    return Ok(false);
                }
            }
            if !old.resources().matches_failure_queries(queries)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
    /// Validate only the selected program's recorded dependencies. Guest queries
    /// occur entirely in the caller's scope, outside compiler/cache locks.
    pub fn matches(
        &self,
        captured: &CompilationInput,
        compiled: &impl spirv::CompiledShaderMetadata,
    ) -> QueryResult<bool, E> {
        if !self.same_group(captured) {
            return Ok(false);
        }
        let dependencies = GraphicsDependencies::from_compiled(compiled);
        macro_rules! read {
            ($query:expr) => {
                match $query {
                    Ok(value) => value,
                    Err(QueryError::Access(error)) => return Err(QueryError::Access(error)),
                    Err(_) => return Ok(false),
                }
            };
        }
        for ((old, new), queries) in self.stage_pairs(captured) {
            if old.isa() != new.isa()
                || old.resources().packed_buffer_words != new.resources().packed_buffer_words
                || old.stage() != new.stage()
                || old.raw_graphics_header() != new.raw_graphics_header()
                || !dependencies.matches_parameters(old.parameters(), new.parameters())
            {
                return Ok(false);
            }
            let Some(metadata) = compiled.stage_metadata(old.stage()) else {
                return Ok(false);
            };
            if !stage_code_matches(old, queries)? {
                return Ok(false);
            }
            for (offset, value) in old
                .discovery()
                .specialization_cb1(&metadata.source_cb1_words)
            {
                // Linked metadata unions A/B offsets. An origin with no recorded
                // value did not consume that word; never invent a read for it.
                if let Some(value) = value
                    && read!(queries.cb1_word(offset)) != value
                {
                    return Ok(false);
                }
            }
            let mut lengths = [None; 18];
            for descriptor in metadata.textures.iter().chain(&metadata.images) {
                if !descriptor.key.is_pool_indexed() {
                    let slot = if descriptor.key.constant_buffer_slot < 0 {
                        u32::from(new.resources().default_texture_slot())
                    } else {
                        descriptor.key.constant_buffer_slot as u32 & 0xffff
                    };
                    if let Some(length) = lengths.get_mut(slot as usize) {
                        *length = match queries.constant_buffer_array_length(slot) {
                            Ok(value) => Some(value),
                            Err(QueryError::Capture(
                                CaptureError::MissingConstantBufferLength(_),
                            )) => None,
                            Err(QueryError::Access(error)) => {
                                return Err(QueryError::Access(error));
                            }
                            Err(_) => return Ok(false),
                        };
                    }
                }
            }
            if !old
                .resources()
                .matches_unaligned_storage_buffers(queries.unaligned_storage_buffers())
                || old.resources().transform_feedback() != queries.transform_feedback()
                || !old.resources().matches_binding_layout(
                    queries.constant_buffer_use(),
                    |slot| lengths.get(slot as usize).copied().flatten(),
                    [queries.texture_pool_length(), queries.sampler_pool_length()],
                    new.resources().default_texture_slot(),
                    metadata.textures.iter().chain(&metadata.images).copied(),
                )
            {
                return Ok(false);
            }
            for descriptor in metadata
                .textures
                .iter()
                .chain(&metadata.images)
                .filter(|d| d.array_length == 1)
            {
                let current = read!(queries.texture(descriptor.key));
                if !old.resources().matches_texture_specialization(
                    descriptor,
                    current,
                    metadata.images.contains(descriptor),
                ) {
                    return Ok(false);
                }
                if descriptor.usage.comparison {
                    let current = read!(queries.texture_comparison(descriptor.key));
                    if !old
                        .resources()
                        .matches_comparison_specialization(descriptor, current)
                    {
                        return Ok(false);
                    }
                }
            }
            let buffer = |&key: &TextureKey| {
                let current = queries.texture(key);
                current.is_ok_and(|state| state.dimension == rspirv::spirv::Dim::DimBuffer)
            };
            if metadata.non_buffer_fetches.iter().any(buffer) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn recorded_input(
        &self,
        stages: Vec<StageCapture>,
        vertex_a: Option<StageCapture>,
    ) -> Result<CompilationInput, CaptureError> {
        if stages.len() != self.input.stages().len()
            || stages
                .iter()
                .zip(self.input.stages())
                .any(|(a, b)| a.isa() != b.isa() || a.stage() != b.stage())
            || vertex_a.is_some() != self.input.vertex_a().is_some()
            || vertex_a
                .as_ref()
                .zip(self.input.vertex_a())
                .is_some_and(|(a, b)| a.isa() != b.isa() || a.stage() != b.stage())
        {
            return Err(CaptureError::InvalidStageGroup);
        }
        Ok(self.input.with_recorded_stages(stages, vertex_a))
    }
    pub(crate) fn translate<T>(
        &self,
        translate: impl FnOnce(&QueryInput<'_>) -> Result<T, spirv::ShaderError>,
    ) -> Result<T, TranslationError<E>> {
        let error = RefCell::new(None);
        let shader_error = RefCell::new(None);
        let stages: Vec<_> = self
            .stages
            .iter()
            .map(|provider| Erased {
                provider: *provider,
                error: &error,
                shader_error: &shader_error,
            })
            .collect();
        let vertex_a = self.vertex_a.map(|provider| Erased {
            provider,
            error: &error,
            shader_error: &shader_error,
        });
        let input = QueryInput {
            input: self.input,
            snapshot: false,
            stages: stages
                .iter()
                .map(|stage| stage as &dyn InputQueries)
                .collect(),
            vertex_a: vertex_a.as_ref().map(|stage| stage as &dyn InputQueries),
        };
        let result = translate(&input);
        if let Some(error) = error.into_inner() {
            Err(TranslationError::Access(error))
        } else if let Some(error) = shader_error.into_inner() {
            Err(TranslationError::Shader(error))
        } else {
            result.map_err(TranslationError::Shader)
        }
    }
}
pub(crate) trait CodeQueries {
    fn code_word(&self, offset: u64) -> Result<u64, DiscoveryError>;
    fn cb1_word(&self, offset: u32) -> Result<u32, DiscoveryError>;
    fn complete_code(&self, extent: u64) -> Result<(), DiscoveryError>;
}
pub trait ResourceQueries {
    fn texture(&self, key: TextureKey) -> Result<TextureState, CaptureError>;
    /// How a comparison sample of `key` is translated: `None` when the source records none.
    fn texture_comparison(
        &self,
        key: TextureKey,
    ) -> Result<Option<TextureComparison>, CaptureError>;
    fn constant_buffer_array_length(&self, slot: u32) -> Result<u32, CaptureError>;
    fn texture_pool_length(&self) -> u32;
    fn sampler_pool_length(&self) -> u32;
    fn constant_buffer_use(&self) -> u32;
    fn unaligned_storage_buffers(&self) -> bool;
    fn transform_feedback(&self) -> &TransformFeedback;
}
impl ResourceQueries for ResourceCapture {
    fn texture(&self, key: TextureKey) -> Result<TextureState, CaptureError> {
        self.texture(key)
    }
    fn texture_comparison(
        &self,
        key: TextureKey,
    ) -> Result<Option<TextureComparison>, CaptureError> {
        Ok(self.texture_comparison(key))
    }
    fn constant_buffer_array_length(&self, slot: u32) -> Result<u32, CaptureError> {
        self.constant_buffer_array_length(slot)
    }
    fn texture_pool_length(&self) -> u32 {
        self.texture_pool_length()
    }
    fn sampler_pool_length(&self) -> u32 {
        self.sampler_pool_length()
    }
    fn constant_buffer_use(&self) -> u32 {
        self.constant_buffer_use()
    }
    fn unaligned_storage_buffers(&self) -> bool {
        self.unaligned_storage_buffers()
    }
    fn transform_feedback(&self) -> &TransformFeedback {
        self.transform_feedback()
    }
}
pub(crate) trait InputQueries: CodeQueries + ResourceQueries {}
impl<T: CodeQueries + ResourceQueries> InputQueries for T {}
struct Erased<'a, E> {
    provider: &'a dyn StageInputQueries<AccessError = E>,
    error: &'a RefCell<Option<E>>,
    shader_error: &'a RefCell<Option<spirv::ShaderError>>,
}
impl<E> Erased<'_, E> {
    fn discovery<T>(&self, result: QueryResult<T, E>) -> Result<T, DiscoveryError> {
        result.map_err(|error| match error {
            QueryError::Discovery(error) => error,
            QueryError::Capture(error) => {
                let mut first = self.shader_error.borrow_mut();
                if first.is_none() {
                    *first = Some(spirv::ShaderError::Capture(error))
                }
                DiscoveryError::InputAccess
            }
            QueryError::Access(error) => {
                let mut first = self.error.borrow_mut();
                if first.is_none() {
                    *first = Some(error)
                }
                DiscoveryError::InputAccess
            }
        })
    }
    fn capture<T>(&self, result: QueryResult<T, E>) -> Result<T, CaptureError> {
        result.map_err(|error| match error {
            QueryError::Capture(error) => error,
            QueryError::Discovery(error) => {
                let mut first = self.shader_error.borrow_mut();
                if first.is_none() {
                    *first = Some(spirv::ShaderError::Discovery(error))
                }
                CaptureError::InputAccess
            }
            QueryError::Access(error) => {
                let mut first = self.error.borrow_mut();
                if first.is_none() {
                    *first = Some(error)
                }
                CaptureError::InputAccess
            }
        })
    }
}
impl<E> CodeQueries for Erased<'_, E> {
    fn code_word(&self, o: u64) -> Result<u64, DiscoveryError> {
        self.discovery(self.provider.code_word(o))
    }
    fn cb1_word(&self, o: u32) -> Result<u32, DiscoveryError> {
        self.discovery(self.provider.cb1_word(o))
    }
    fn complete_code(&self, n: u64) -> Result<(), DiscoveryError> {
        self.discovery(self.provider.complete_code(n)).map(|_| ())
    }
}
impl<E> ResourceQueries for Erased<'_, E> {
    fn texture(&self, key: TextureKey) -> Result<TextureState, CaptureError> {
        self.capture(self.provider.texture(key))
    }
    fn texture_comparison(
        &self,
        key: TextureKey,
    ) -> Result<Option<TextureComparison>, CaptureError> {
        self.capture(self.provider.texture_comparison(key))
    }
    fn constant_buffer_array_length(&self, s: u32) -> Result<u32, CaptureError> {
        self.capture(self.provider.constant_buffer_array_length(s))
    }
    fn texture_pool_length(&self) -> u32 {
        self.provider.texture_pool_length()
    }
    fn sampler_pool_length(&self) -> u32 {
        self.provider.sampler_pool_length()
    }
    fn constant_buffer_use(&self) -> u32 {
        self.provider.constant_buffer_use()
    }
    fn unaligned_storage_buffers(&self) -> bool {
        self.provider.unaligned_storage_buffers()
    }
    fn transform_feedback(&self) -> &TransformFeedback {
        self.provider.transform_feedback()
    }
}
impl CodeQueries for StageCapture {
    fn code_word(&self, o: u64) -> Result<u64, DiscoveryError> {
        self.discovery().read_word(o)
    }
    fn cb1_word(&self, o: u32) -> Result<u32, DiscoveryError> {
        self.discovery().cb1(o)
    }
    fn complete_code(&self, n: u64) -> Result<(), DiscoveryError> {
        CodeQueries::complete_code(self.discovery(), n)
    }
}
impl ResourceQueries for StageCapture {
    fn texture(&self, key: TextureKey) -> Result<TextureState, CaptureError> {
        self.resources().texture(key)
    }
    fn texture_comparison(
        &self,
        key: TextureKey,
    ) -> Result<Option<TextureComparison>, CaptureError> {
        Ok(self.resources().texture_comparison(key))
    }
    fn constant_buffer_array_length(&self, s: u32) -> Result<u32, CaptureError> {
        self.resources().constant_buffer_array_length(s)
    }
    fn texture_pool_length(&self) -> u32 {
        self.resources().texture_pool_length()
    }
    fn sampler_pool_length(&self) -> u32 {
        self.resources().sampler_pool_length()
    }
    fn constant_buffer_use(&self) -> u32 {
        self.resources().constant_buffer_use()
    }
    fn unaligned_storage_buffers(&self) -> bool {
        self.resources().unaligned_storage_buffers()
    }
    fn transform_feedback(&self) -> &TransformFeedback {
        self.resources().transform_feedback()
    }
}
pub(crate) struct QueryInput<'a> {
    pub input: &'a CompilationInput,
    pub snapshot: bool,
    pub stages: Vec<&'a dyn InputQueries>,
    pub vertex_a: Option<&'a dyn InputQueries>,
}
impl<'a> QueryInput<'a> {
    pub fn snapshot(input: &'a CompilationInput) -> Self {
        Self {
            input,
            snapshot: true,
            stages: input
                .stages()
                .iter()
                .map(|s| s as &dyn InputQueries)
                .collect(),
            vertex_a: input.vertex_a().map(|s| s as &dyn InputQueries),
        }
    }
}
impl std::ops::Deref for QueryInput<'_> {
    type Target = CompilationInput;
    fn deref(&self) -> &Self::Target {
        self.input
    }
}
impl CodeQueries for DiscoveryInput {
    fn code_word(&self, o: u64) -> Result<u64, DiscoveryError> {
        self.read_word(o)
    }
    fn cb1_word(&self, o: u32) -> Result<u32, DiscoveryError> {
        self.cb1(o)
    }
    fn complete_code(&self, n: u64) -> Result<(), DiscoveryError> {
        if let Some(range) = self.require_code_range(n)? {
            return Err(DiscoveryError::RequiredCodeRanges(vec![range]));
        }
        Ok(())
    }
}
pub(crate) struct LinkedResources<'a> {
    pub base: ResourceCapture,
    pub a: &'a dyn ResourceQueries,
    pub b: &'a dyn ResourceQueries,
}
impl ResourceQueries for LinkedResources<'_> {
    fn texture(&self, key: TextureKey) -> Result<TextureState, CaptureError> {
        match (self.b.texture(key), self.a.texture(key)) {
            (Ok(a), Ok(b)) if a != b => Err(CaptureError::ConflictingTexture(key)),
            (Ok(value), Ok(_)) => Ok(value),
            (Ok(value), Err(CaptureError::MissingTexture(_)))
            | (Err(CaptureError::MissingTexture(_)), Ok(value)) => Ok(value),
            (Err(error), _) | (_, Err(error)) => Err(error),
        }
    }
    fn texture_comparison(
        &self,
        key: TextureKey,
    ) -> Result<Option<TextureComparison>, CaptureError> {
        match (
            self.b.texture_comparison(key)?,
            self.a.texture_comparison(key)?,
        ) {
            (Some(a), Some(b)) if a != b => Err(CaptureError::ConflictingTexture(key)),
            (value, other) => Ok(value.or(other)),
        }
    }
    fn constant_buffer_array_length(&self, slot: u32) -> Result<u32, CaptureError> {
        match (
            self.b.constant_buffer_array_length(slot),
            self.a.constant_buffer_array_length(slot),
        ) {
            (Ok(a), Ok(b)) if a != b => Err(CaptureError::ConflictingVertexState(
                "constant buffer array length",
            )),
            (Ok(value), _) | (_, Ok(value)) => Ok(value),
            (Err(error), _) => Err(error),
        }
    }
    fn texture_pool_length(&self) -> u32 {
        self.b.texture_pool_length()
    }
    fn sampler_pool_length(&self) -> u32 {
        self.b.sampler_pool_length()
    }
    fn constant_buffer_use(&self) -> u32 {
        self.b.constant_buffer_use()
    }
    fn unaligned_storage_buffers(&self) -> bool {
        self.b.unaligned_storage_buffers()
    }
    fn transform_feedback(&self) -> &TransformFeedback {
        self.b.transform_feedback()
    }
}

/// Resolve the translator's logical handle using the same packing for live and
/// captured inputs. Missing split words remain one batched snapshot requirement.
pub fn resolve_texture_index<E>(
    key: TextureKey,
    default_slot: u16,
    mut read: impl FnMut(u16, u32) -> QueryResult<u32, E>,
) -> QueryResult<u32, E> {
    if key.is_pool_indexed() {
        return Ok(0);
    }
    let handle = key.handle as u32;
    let kind = handle >> 28;
    if kind > 3 {
        return Err(QueryError::Capture(CaptureError::MissingTexture(key)));
    }
    let slot = if key.constant_buffer_slot < 0 {
        default_slot
    } else {
        key.constant_buffer_slot as u16
    };
    let texture = read(slot, handle & 0x3fff);
    let packed = if kind == 1 {
        let high = (key.constant_buffer_slot as u32 >> 16) as u16;
        let sampler_slot = if key.constant_buffer_slot < 0 || high == 0 {
            slot
        } else {
            high - 1
        };
        let sampler = read(sampler_slot, (handle >> 14) & 0x3fff);
        match (texture, sampler) {
            (
                Err(QueryError::Capture(CaptureError::RequiredTextureWord {
                    stage,
                    key,
                    slot,
                    offset,
                })),
                Err(QueryError::Capture(CaptureError::RequiredTextureWord {
                    stage: b_stage,
                    key: b_key,
                    slot: b_slot,
                    offset: b_offset,
                })),
            ) => {
                let mut words = vec![(stage, key, slot, offset)];
                let other = (b_stage, b_key, b_slot, b_offset);
                if !words.contains(&other) {
                    words.push(other)
                }
                return Err(QueryError::Capture(CaptureError::RequiredTextureWords(
                    words,
                )));
            }
            (texture, sampler) => texture? | sampler?,
        }
    } else {
        texture?
    };
    Ok(packed & 0xfffff)
}

/// Whether a stage's live header and code are the captured ones.
fn stage_code_matches<E>(
    captured: &StageCapture,
    queries: &dyn StageInputQueries<AccessError = E>,
) -> QueryResult<bool, E> {
    macro_rules! read {
        ($query:expr) => {
            match $query {
                Ok(value) => value,
                Err(QueryError::Access(error)) => return Err(QueryError::Access(error)),
                Err(_) => return Ok(false),
            }
        };
    }
    if let Some(header) = read!(queries.graphics_header())
        && captured.raw_graphics_header() != Some(&header)
    {
        return Ok(false);
    }
    Ok(read!(queries.code_matches(captured.discovery())))
}

fn query_graphics_header<E>(
    queries: Option<&dyn StageInputQueries<AccessError = E>>,
) -> QueryResult<Option<[u64; GRAPHICS_HEADER_WORDS]>, E> {
    let Some(queries) = queries else {
        return Ok(None);
    };
    match queries.graphics_header() {
        Ok(header) => Ok(header),
        Err(QueryError::Access(error)) => Err(QueryError::Access(error)),
        Err(_) => Ok(None),
    }
}

fn query_live_code<E>(
    queries: Option<&dyn StageInputQueries<AccessError = E>>,
    words: usize,
) -> Option<Arc<[u64]>> {
    if words == 0 {
        return Some(Arc::from([]));
    }
    let extent = u64::try_from(words).ok()?.checked_mul(8)?;
    queries?.complete_code(extent).ok()
}
