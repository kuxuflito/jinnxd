use super::{CaptureError, ShaderIsa, Stage, TextureKey, TextureShape};
use rspirv::spirv::{Dim, ImageFormat};
use std::collections::BTreeMap;

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureState {
    pub dimension: Dim,
    pub array: bool,
    pub multisample: bool,
    pub shadow: bool,
    pub format: ImageFormat,
    pub normalized_coordinates: bool,
}
impl TextureState {
    /// The shape of an access that states none. A buffer texture has neither layers, samples nor
    /// a sampler, so the comparison mode of the sampler its handle names does not apply to it.
    pub(crate) fn shape(self) -> TextureShape {
        let buffer = self.dimension == Dim::DimBuffer;
        TextureShape {
            dimension: self.dimension,
            array: self.array && !buffer,
            multisample: self.multisample && !buffer,
            shadow: self.shadow && !buffer,
        }
    }
}

/// How a scalar comparison sample of a texture is translated: native depth comparison or
/// shader comparison.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureComparison {
    Native,
    Shader(ShaderComparison),
}
impl TextureComparison {
    /// The sampler state a translation reads: only a comparison the shader performs reads it.
    fn shader(self) -> Option<ShaderComparison> {
        match self {
            Self::Native => None,
            Self::Shader(comparison) => Some(comparison),
        }
    }
}

/// Comparison state consumed by the shader on an ordinary sampled view.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShaderComparison {
    pub sampler: SamplerComparison,
    pub clamp_reference: bool,
    pub one_dimensional: bool,
    pub texel: ComparisonTexel,
}

/// How the first channel of a tap becomes the value the shader compares or returns.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComparisonTexel {
    /// The sampled float value.
    Float,
    /// The low 16 bits of an integer texel, read as unsigned normalized. A border tap reads the
    /// host-defined value for a float border colour through an integer view, not the border
    /// colour's first channel.
    Unorm16,
    /// The integer texel's bits, returned unfiltered from the nearest tap.
    IntegerBits,
}

/// Sampler state used to select the comparison operation and filter footprint.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerComparison {
    pub function: ComparisonFunction,
    pub linear_magnification: bool,
    pub linear_minification: bool,
    pub mipmap: ComparisonMipmap,
    /// Bias in 1/256 mip levels.
    pub lod_bias_units: i16,
    /// Inclusive level-of-detail range in 1/256 mip levels.
    pub lod_range_units: [u16; 2],
}

impl SamplerComparison {
    /// The no-mipmap range [0, 0.25] in 1/256 mip levels.
    pub const NO_MIP_LOD_RANGE_UNITS: [u16; 2] = [0, 64];

    pub const UNBOUND: Self = Self {
        function: ComparisonFunction::Never,
        linear_magnification: false,
        linear_minification: false,
        mipmap: ComparisonMipmap::None,
        lod_bias_units: 0,
        lod_range_units: Self::NO_MIP_LOD_RANGE_UNITS,
    };

    pub fn lod_bias(self) -> f32 {
        f32::from(self.lod_bias_units) / 256.0
    }

    pub fn lod_range(self) -> [f32; 2] {
        self.lod_range_units.map(|level| f32::from(level) / 256.0)
    }
}

/// The guest sampler's selection of mip levels.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComparisonMipmap {
    None,
    Nearest,
    Linear,
}

/// The guest comparison of the reference against a texel.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComparisonFunction {
    /// No comparison: the read returns the filtered first channel.
    Disabled,
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

// Journals belong to one compiler worker. Clones used while linking stages
// share the journal; it is not part of immutable shader input identity.
#[derive(Clone, Debug, Default)]
struct ResourceQueryJournal(Vec<std::sync::Arc<std::sync::Mutex<ResourceQueries>>>);
impl PartialEq for ResourceQueryJournal {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl Eq for ResourceQueryJournal {}
impl std::hash::Hash for ResourceQueryJournal {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}
#[derive(Debug, Default)]
struct ResourceQueries {
    textures: BTreeMap<TextureKey, TextureState>,
    comparisons: BTreeMap<TextureKey, TextureComparison>,
    lengths: BTreeMap<u32, u32>,
    failed_textures: BTreeMap<TextureKey, CaptureError>,
    failed_lengths: std::collections::BTreeSet<u32>,
    texture_pool: bool,
    sampler_pool: bool,
    constant_buffer_use: bool,
    incomplete: bool,
}
impl ResourceQueryJournal {
    fn record(&self, mut record: impl FnMut(&mut ResourceQueries)) {
        for journal in &self.0 {
            record(&mut journal.lock().unwrap_or_else(|error| error.into_inner()));
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResourceCapture {
    constant_buffer_use: u32,
    unaligned_storage_buffers: bool,
    #[serde(default = "default_true")]
    queried_unaligned_storage_buffers: bool,
    constant_buffer_array_lengths: [Option<u32>; 18],
    texture_pool_length: u32,
    sampler_pool_length: u32,
    #[serde(with = "texture_entries")]
    textures: BTreeMap<TextureKey, TextureState>,
    /// How each key read by a comparison sample was translated; ordinary reads have no entry.
    #[serde(with = "texture_entries")]
    comparisons: BTreeMap<TextureKey, TextureComparison>,
    guest: Option<std::sync::Arc<GuestResources>>,
    static_texture_guess: Option<TextureState>,
    guest_stage: Option<Stage>,
    default_texture_slot: u16,
    formatted_images: std::collections::BTreeSet<TextureKey>,
    /// The bound textures a translation read as textures only because none was a buffer
    /// (`ShaderMetadata::non_buffer_fetches`).
    #[serde(default, skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    non_buffer_fetches: std::collections::BTreeSet<TextureKey>,
    transform_feedback: TransformFeedback,
    #[serde(default)]
    queried_texture_pool: bool,
    #[serde(default)]
    queried_sampler_pool: bool,
    /// The translation read `constant_buffer_use`, so matches compare it. A
    /// capture not yet narrowed to one translation's reads keeps it set.
    queried_constant_buffer_use: bool,
    #[serde(skip)]
    query_journal: ResourceQueryJournal,
    // These queries belong only to bounded in-memory failure records.
    #[serde(skip)]
    failed_textures: BTreeMap<TextureKey, CaptureError>,
    #[serde(skip)]
    failed_lengths: std::collections::BTreeSet<u32>,
    #[serde(default, skip_serializing_if = "std::ops::Range::is_empty")]
    pub(super) packed_buffer_words: std::ops::Range<u32>,
}
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
struct GuestResources {
    constant_buffers: [Option<std::sync::Arc<[u32]>>; 18],
    texture_buffer_slot: u16,
    extra_words: BTreeMap<u64, u32>,
}
mod texture_entries {
    use super::*;
    use serde::{Deserialize, Serialize};
    pub(super) fn serialize<S: serde::Serializer, T: Serialize>(
        value: &BTreeMap<TextureKey, T>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        value.iter().collect::<Vec<_>>().serialize(s)
    }
    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
        d: D,
    ) -> Result<BTreeMap<TextureKey, T>, D::Error> {
        Ok(Vec::<(TextureKey, T)>::deserialize(d)?
            .into_iter()
            .collect())
    }
}
/// Resource state a recording reads from its provider once, up front.
#[derive(Clone)]
pub(super) struct FixedQueries {
    pub constant_buffer_use: u32,
    pub unaligned: bool,
    pub texture_pool: u32,
    pub sampler_pool: u32,
    pub feedback: TransformFeedback,
}
impl ResourceCapture {
    pub(super) fn recorded_queries(
        &self,
        textures: &BTreeMap<TextureKey, TextureState>,
        comparisons: &BTreeMap<TextureKey, TextureComparison>,
        lengths: &BTreeMap<u32, u32>,
        fixed: &FixedQueries,
    ) -> Self {
        let mut constant_buffer_array_lengths = [None; 18];
        for (&slot, &length) in lengths {
            if let Some(value) = constant_buffer_array_lengths.get_mut(slot as usize) {
                *value = Some(length);
            }
        }
        Self {
            constant_buffer_use: fixed.constant_buffer_use,
            packed_buffer_words: self.packed_buffer_words.clone(),
            unaligned_storage_buffers: fixed.unaligned,
            queried_unaligned_storage_buffers: self.queried_unaligned_storage_buffers,
            constant_buffer_array_lengths,
            texture_pool_length: fixed.texture_pool,
            sampler_pool_length: fixed.sampler_pool,
            textures: textures.clone(),
            comparisons: comparisons.clone(),
            guest: None,
            static_texture_guess: self.static_texture_guess,
            guest_stage: self.guest_stage,
            default_texture_slot: self.default_texture_slot,
            formatted_images: Default::default(),
            non_buffer_fetches: Default::default(),
            transform_feedback: fixed.feedback.clone(),
            queried_texture_pool: self.queried_texture_pool,
            queried_sampler_pool: self.queried_sampler_pool,
            queried_constant_buffer_use: self.queried_constant_buffer_use,
            query_journal: ResourceQueryJournal::default(),
            failed_textures: Default::default(),
            failed_lengths: Default::default(),
        }
    }
    pub(super) fn recorded_failure_journal(
        mut self,
        failed_textures: &BTreeMap<TextureKey, CaptureError>,
        failed_lengths: &std::collections::BTreeSet<u32>,
        pools: [bool; 2],
        constant_buffer_use: bool,
        incomplete: bool,
    ) -> Self {
        self = self.with_query_journal();
        self.query_journal.record(|reads| {
            reads.textures = self.textures.clone();
            reads.comparisons = self.comparisons.clone();
            reads.lengths = self
                .constant_buffer_array_lengths
                .iter()
                .enumerate()
                .filter_map(|(slot, length)| length.map(|length| (slot as u32, length)))
                .collect();
            reads.failed_textures = failed_textures.clone();
            reads.failed_lengths = failed_lengths.clone();
            reads.texture_pool = pools[0];
            reads.sampler_pool = pools[1];
            reads.constant_buffer_use = constant_buffer_use;
            reads.incomplete = incomplete;
        });
        self
    }
    pub(super) fn specialization_only(&self, metadata: &super::spirv::ShaderMetadata) -> Self {
        let (textures, images) = (&metadata.textures, &metadata.images);
        let mut result = self.clone();
        result.queried_constant_buffer_use = metadata.queries_constant_buffer_use;
        if !result.queried_constant_buffer_use {
            result.constant_buffer_use = 0;
        }
        result.queried_unaligned_storage_buffers = !metadata.storage_buffers.is_empty();
        if !result.queried_unaligned_storage_buffers {
            result.unaligned_storage_buffers = false;
        }
        result.guest = None;
        result.query_journal = ResourceQueryJournal::default();
        result.textures.clear();
        result.comparisons.clear();
        result.constant_buffer_array_lengths = [None; 18];
        result.formatted_images = images
            .iter()
            .filter(|descriptor| {
                descriptor.format != ImageFormat::Unknown || descriptor.usage.image_atomic
            })
            .map(|descriptor| descriptor.key)
            .collect();
        result.non_buffer_fetches = metadata.non_buffer_fetches.iter().copied().collect();
        for descriptor in textures.iter().chain(images) {
            if descriptor.array_length == 1
                && let Ok(mut state) = self.resolve_texture(descriptor.key)
            {
                // Every view of a handle must agree before its instruction
                // shape can replace the guess. Queries depend on the guess.
                if self.is_static_prewarm()
                    && let Some(shape) = descriptor.shape
                    && textures.iter().chain(images).all(|other| {
                        other.key != descriptor.key
                            || other.array_length != 1
                            || (!other.usage.texture_query && other.shape == Some(shape))
                    })
                {
                    state.dimension = shape.dimension;
                    state.array = shape.array;
                }
                result.textures.insert(descriptor.key, state);
                if let Some(&comparison) = self.comparisons.get(&descriptor.key) {
                    result.comparisons.insert(descriptor.key, comparison);
                }
            }
            if !descriptor.key.is_pool_indexed() {
                let slot = if descriptor.key.constant_buffer_slot < 0 {
                    u32::from(self.default_texture_slot)
                } else {
                    descriptor.key.constant_buffer_slot as u32 & 0xffff
                };
                if let Some(length) = result.constant_buffer_array_lengths.get_mut(slot as usize) {
                    *length = self
                        .constant_buffer_array_lengths
                        .get(slot as usize)
                        .copied()
                        .flatten();
                }
            }
        }
        result
    }
    pub(super) fn with_query_journal(mut self) -> Self {
        self.query_journal = ResourceQueryJournal(vec![Default::default()]);
        self
    }
    pub(super) fn reset_query_journal(&self) {
        self.query_journal
            .record(|reads| *reads = ResourceQueries::default());
    }
    pub(super) fn record_specialization_queries(&self, metadata: &super::spirv::ShaderMetadata) {
        if metadata.queries_constant_buffer_use {
            self.query_journal
                .record(|reads| reads.constant_buffer_use = true);
        }
        for &key in &metadata.non_buffer_fetches {
            let _ = self.texture(key);
        }
        for descriptor in metadata.textures.iter().chain(&metadata.images) {
            if descriptor.array_length == 1 {
                let _ = self.texture(descriptor.key);
                if descriptor.usage.comparison {
                    self.texture_comparison(descriptor.key);
                }
            }
            if descriptor.key.is_pool_indexed() {
                self.query_journal.record(|reads| {
                    reads.texture_pool = true;
                    reads.sampler_pool = true;
                });
            } else {
                let slot = if descriptor.key.constant_buffer_slot < 0 {
                    u32::from(self.default_texture_slot)
                } else {
                    descriptor.key.constant_buffer_slot as u32 & 0xffff
                };
                if let Some(Some(length)) = self.constant_buffer_array_lengths.get(slot as usize) {
                    self.query_journal.record(|reads| {
                        reads.lengths.insert(slot, *length);
                    });
                }
            }
        }
    }

    /// Keep queried values and missing lookups from this worker. A repaired
    /// lookup invalidates the failure without retaining the whole guest capture.
    pub(super) fn failure_identity(&self) -> Option<Self> {
        let mut result = self.clone();
        result.guest = None;
        result.query_journal = ResourceQueryJournal::default();
        result.textures.clear();
        result.comparisons.clear();
        result.failed_textures.clear();
        result.failed_lengths.clear();
        result.formatted_images.clear();
        result.constant_buffer_array_lengths = [None; 18];
        result.queried_constant_buffer_use = false;
        for journal in &self.query_journal.0 {
            let reads = journal.lock().unwrap_or_else(|error| error.into_inner());
            if reads.incomplete {
                return None;
            }
            result.textures.extend(&reads.textures);
            result.comparisons.extend(&reads.comparisons);
            result.failed_textures.extend(reads.failed_textures.clone());
            result.failed_lengths.extend(&reads.failed_lengths);
            result.formatted_images.extend(reads.textures.keys());
            for (&slot, &length) in &reads.lengths {
                result.constant_buffer_array_lengths[slot as usize] = Some(length);
            }
            result.queried_texture_pool |= reads.texture_pool;
            result.queried_sampler_pool |= reads.sampler_pool;
            result.queried_constant_buffer_use |= reads.constant_buffer_use;
        }
        Some(result)
    }
    pub(super) fn matches_failure_queries<E>(
        &self,
        queries: &dyn super::StageInputQueries<AccessError = E>,
    ) -> super::QueryResult<bool, E> {
        use super::QueryError;
        if !self.matches_constant_buffer_use(queries.constant_buffer_use())
            || self.unaligned_storage_buffers != queries.unaligned_storage_buffers()
            || &self.transform_feedback != queries.transform_feedback()
        {
            return Ok(false);
        }
        for (slot, length) in self.constant_buffer_array_lengths.iter().enumerate() {
            if let Some(length) = length {
                match queries.constant_buffer_array_length(slot as u32) {
                    Ok(current) if current == *length => {}
                    Err(QueryError::Access(error)) => return Err(QueryError::Access(error)),
                    _ => return Ok(false),
                }
            }
        }
        let array = self.textures.keys().any(|key| key.is_pool_indexed());
        if ((self.queried_texture_pool || array)
            && self.texture_pool_length != queries.texture_pool_length())
            || ((self.queried_sampler_pool || array)
                && self.sampler_pool_length != queries.sampler_pool_length())
        {
            return Ok(false);
        }
        for (&key, expected) in &self.failed_textures {
            match queries.texture(key) {
                Err(QueryError::Capture(error)) if &error == expected => {}
                Err(QueryError::Access(error)) => return Err(QueryError::Access(error)),
                _ => return Ok(false),
            }
        }
        for &slot in &self.failed_lengths {
            match queries.constant_buffer_array_length(slot) {
                Err(QueryError::Access(error)) => return Err(QueryError::Access(error)),
                Err(_) => {}
                Ok(_) => return Ok(false),
            }
        }
        for (&key, old) in &self.textures {
            let current = match queries.texture(key) {
                Ok(value) => value,
                Err(QueryError::Access(error)) => return Err(QueryError::Access(error)),
                Err(_) => return Ok(false),
            };
            if old.dimension != current.dimension
                || old.array != current.array
                || old.multisample != current.multisample
                || old.shadow != current.shadow
                || old.normalized_coordinates != current.normalized_coordinates
                || (self.formatted_images.contains(&key) && old.format != current.format)
            {
                return Ok(false);
            }
        }
        for (&key, &old) in &self.comparisons {
            match queries.texture_comparison(key) {
                Ok(current) if current == Some(old) => {}
                Err(QueryError::Access(error)) => return Err(QueryError::Access(error)),
                _ => return Ok(false),
            }
        }
        Ok(true)
    }
    /// Whether no texture `resolve` answers for a one-coordinate fetch is a buffer, as the
    /// translation found. A bound texture without an answer is an empty slot; one whose handle
    /// a constant buffer holds is unknown.
    fn fetches_find_no_buffer(
        &self,
        mut resolve: impl FnMut(TextureKey) -> Option<TextureState>,
    ) -> bool {
        self.non_buffer_fetches.iter().all(|&key| {
            resolve(key).map_or(key.constant_buffer_slot < 0, |state| {
                state.dimension != Dim::DimBuffer
            })
        })
    }
    pub(super) fn matches_canonical(&self, other: &Self) -> bool {
        if self.packed_buffer_words != other.packed_buffer_words
            || !self.matches_constant_buffer_use(other.constant_buffer_use)
            || !self.matches_unaligned_storage_buffers(other.unaligned_storage_buffers)
            || self.transform_feedback != other.transform_feedback
            || !self.fetches_find_no_buffer(|key| other.texture(key).ok())
        {
            return false;
        }
        if !self.is_static_prewarm()
            && self
                .constant_buffer_array_lengths
                .iter()
                .enumerate()
                .any(|(slot, length)| {
                    length.is_some_and(|length| {
                        other.constant_buffer_array_length(slot as u32).ok() != Some(length)
                    })
                })
        {
            return false;
        }
        if self.queried_texture_pool && self.texture_pool_length != other.texture_pool_length
            || self.queried_sampler_pool && self.sampler_pool_length != other.sampler_pool_length
        {
            return false;
        }
        if self
            .failed_textures
            .iter()
            .any(|(&key, error)| other.resolve_texture(key).as_ref().err() != Some(error))
            || self
                .failed_lengths
                .iter()
                .any(|&slot| other.constant_buffer_array_length(slot).is_ok())
        {
            return false;
        }
        for (&key, &a) in &self.textures {
            let Ok(b) = other.texture(key) else {
                return false;
            };
            if a.dimension != b.dimension
                || a.array != b.array
                || a.multisample != b.multisample
                || a.shadow != b.shadow
                || a.normalized_coordinates != b.normalized_coordinates
                || self.comparisons.get(&key) != other.comparisons.get(&key)
                || self.formatted_images.contains(&key) && a.format != b.format
                || super::resource_types::texture_scalar_type(a.format)
                    != super::resource_types::texture_scalar_type(b.format)
            {
                return false;
            }
            if key.is_pool_indexed()
                && (self.texture_pool_length != other.texture_pool_length
                    || self.sampler_pool_length != other.sampler_pool_length)
            {
                return false;
            }
        }
        true
    }
    /// Match only values queried by the translated program. Uniform payloads
    /// used by GPU instructions remain draw data, rather than shader identity.
    pub(crate) fn matches_specialization(
        &self,
        other: &Self,
        textures: &[super::TextureDescriptor],
        images: &[super::TextureDescriptor],
    ) -> bool {
        self.matches_specialization_with(other, textures, images, |_| None, |_| None)
    }
    /// Like [`Self::matches_specialization`], resolving texture descriptors absent
    /// from `other`'s initial capture through `resolve_texture` and `resolve_comparison`.
    pub fn matches_specialization_with(
        &self,
        other: &Self,
        textures: &[super::TextureDescriptor],
        images: &[super::TextureDescriptor],
        mut resolve_texture: impl FnMut(TextureKey) -> Option<TextureState>,
        mut resolve_comparison: impl FnMut(TextureKey) -> Option<TextureComparison>,
    ) -> bool {
        if self.packed_buffer_words != other.packed_buffer_words
            || !self.matches_unaligned_storage_buffers(other.unaligned_storage_buffers)
            || self.transform_feedback != other.transform_feedback
            || !self.matches_binding_layout(
                other.constant_buffer_use,
                |slot| other.constant_buffer_array_length(slot).ok(),
                [other.texture_pool_length, other.sampler_pool_length],
                other.default_texture_slot,
                textures.iter().chain(images).cloned(),
            )
            || !self.fetches_find_no_buffer(|key| {
                other.texture(key).ok().or_else(|| resolve_texture(key))
            })
        {
            return false;
        }
        for descriptor in textures.iter().chain(images) {
            if descriptor.array_length > 1 {
                continue;
            }
            // The comparison comes from the same source as the state: `other`'s capture, or the
            // resolvers for a texture it did not capture.
            let (current, comparison) = match other.texture(descriptor.key) {
                Ok(state) => (Some(state), other.comparisons.get(&descriptor.key).copied()),
                Err(_) => (
                    resolve_texture(descriptor.key),
                    if descriptor.usage.comparison {
                        resolve_comparison(descriptor.key)
                    } else {
                        None
                    },
                ),
            };
            let matches = current.is_some_and(|current| {
                self.matches_texture_specialization(
                    descriptor,
                    current,
                    images.contains(descriptor),
                )
            }) && (!descriptor.usage.comparison
                || self.matches_comparison_specialization(descriptor, comparison));
            if !matches {
                return false;
            }
        }
        true
    }
    /// Validate the descriptor selected by live binding against the same
    /// specialization fields used for compiler-cache matching.
    pub fn matches_texture_specialization(
        &self,
        descriptor: &super::TextureDescriptor,
        current: TextureState,
        image: bool,
    ) -> bool {
        descriptor.array_length > 1
            || self
                .resolve_texture(descriptor.key)
                .ok()
                .is_some_and(|old| descriptor.specialization_matches(old, current, image))
    }
    /// Validates the comparison `current` of a descriptor read by a comparison sample against
    /// the translation's: a program translated for one shader comparison is never served for
    /// another, and a native comparison matches any sampler.
    pub fn matches_comparison_specialization(
        &self,
        descriptor: &super::TextureDescriptor,
        current: Option<TextureComparison>,
    ) -> bool {
        descriptor.array_length > 1
            || self
                .comparisons
                .get(&descriptor.key)
                .copied()
                .and_then(TextureComparison::shader)
                == current.and_then(TextureComparison::shader)
    }
    /// Binding metadata changes are independent of constant-buffer payloads.
    pub(crate) fn matches_binding_layout(
        &self,
        constant_buffer_use: u32,
        length: impl Fn(u32) -> Option<u32>,
        pool_lengths: [u32; 2],
        default_texture_slot: u16,
        descriptors: impl Iterator<Item = super::TextureDescriptor> + Clone,
    ) -> bool {
        if !self.matches_constant_buffer_use(constant_buffer_use)
            || !descriptors.clone().all(|descriptor| {
                !descriptor.key.is_pool_indexed()
                    || self.texture_pool_length == pool_lengths[0]
                        && self.sampler_pool_length == pool_lengths[1]
            })
        {
            return false;
        }
        if self.is_static_prewarm() {
            return true;
        }
        descriptors
            .filter(|descriptor| !descriptor.key.is_pool_indexed())
            .all(|descriptor| {
                let slot = if descriptor.key.constant_buffer_slot < 0 {
                    default_texture_slot as u32
                } else {
                    descriptor.key.constant_buffer_slot as u32 & 0xffff
                };
                let old_slot = if descriptor.key.constant_buffer_slot < 0 {
                    self.default_texture_slot as u32
                } else {
                    slot
                };
                self.constant_buffer_array_length(old_slot).ok() == length(slot)
            })
    }
    /// Checks the uniform buffer use mask the stage was translated for, compared
    /// only when the translation read it.
    pub fn matches_constant_buffer_use(&self, constant_buffer_use: u32) -> bool {
        self.is_static_prewarm()
            || !self.queried_constant_buffer_use
            || self.constant_buffer_use == constant_buffer_use
    }
    pub(super) fn with_stage(mut self, stage: Stage) -> Self {
        self.guest_stage = Some(stage);
        self
    }
    /// The capture holds guest constant buffers and texture descriptors, which
    /// it resolves on demand, rather than only the values a translation read.
    pub fn has_guest_snapshot(&self) -> bool {
        self.guest.is_some()
    }
    pub(super) fn with_texture_word(
        mut self,
        slot: u16,
        offset: u32,
        word: u32,
    ) -> Result<Self, CaptureError> {
        if !crate::readable_constant_word(slot.into(), offset) {
            return Err(CaptureError::MissingConstantBufferLength(slot.into()));
        }
        let Some(guest) = &mut self.guest else {
            return Err(CaptureError::MissingConstantBufferLength(slot.into()));
        };
        std::sync::Arc::make_mut(guest)
            .extra_words
            .insert((u64::from(slot) << 32) | u64::from(offset), word);
        Ok(self)
    }
    /// Add constant buffer words that texture handles read, as (slot, word
    /// offset, value). A sparse capture can hold only these: a handle in any
    /// other word asks for it with [`CaptureError::RequiredTextureWord`].
    pub fn with_texture_words(
        self,
        words: impl IntoIterator<Item = (u16, u32, u32)>,
    ) -> Result<Self, CaptureError> {
        words
            .into_iter()
            .try_fold(self, |capture, (slot, offset, word)| {
                capture.with_texture_word(slot, offset, word)
            })
    }
    /// The bytes occupied by the four-word uniform and storage records in packed compute CB0.
    pub fn with_packed_buffer_records(mut self, bytes: std::ops::Range<u16>) -> Self {
        self.packed_buffer_words = if bytes.is_empty() {
            0..0
        } else {
            u32::from(bytes.start / 4)..u32::from(bytes.end / 4)
        };
        self
    }
    /// Static prewarm guesses are speculative. Native binary keys still include
    /// their final modules, so gameplay can only reuse compatible output.
    pub fn static_prewarm(texture_array: bool) -> Self {
        let mut capture = Self::capture(
            0,
            false,
            &[None; 18],
            0,
            0,
            &[],
            TransformFeedback::Disabled,
        )
        .expect("empty resource capture");
        capture.static_texture_guess = Some(TextureState {
            dimension: Dim::Dim2D,
            array: texture_array,
            multisample: false,
            shadow: false,
            format: ImageFormat::Unknown,
            normalized_coordinates: true,
        });
        capture
    }
    pub fn is_static_prewarm(&self) -> bool {
        self.static_texture_guess.is_some()
    }
    pub fn with_unaligned_storage_buffers(mut self, unaligned: bool) -> Self {
        self.unaligned_storage_buffers = unaligned;
        self
    }
    pub fn with_transform_feedback(mut self, feedback: TransformFeedback) -> Self {
        self.transform_feedback = feedback;
        self
    }
    /// The constant banks a load whose bank is chosen at run time selects among, one bit each.
    pub fn with_constant_buffer_use(mut self, banks: u32) -> Self {
        self.constant_buffer_use = banks;
        self
    }
    /// Immutable CB words without the texture pool: a texture descriptor
    /// lookup reports `RequiredTextureDescriptor`.
    pub fn capture_guest_sparse(
        constant_buffers: [Option<std::sync::Arc<[u32]>>; 18],
        unaligned_storage_buffers: bool,
        texture_pool_length: u32,
        sampler_pool_length: u32,
        texture_buffer_slot: u16,
        transform_feedback: TransformFeedback,
    ) -> Result<Self, CaptureError> {
        if texture_buffer_slot >= 18 {
            return Err(CaptureError::MissingConstantBufferLength(
                texture_buffer_slot.into(),
            ));
        }
        let lengths = std::array::from_fn(|i| {
            constant_buffers[i]
                .as_ref()
                .map(|words| (words.len() / 2) as u32)
        });
        let mask = constant_buffers
            .iter()
            .enumerate()
            .fold(0, |mask, (i, cb)| mask | (u32::from(cb.is_some()) << i));
        let mut capture = Self::capture(
            mask,
            unaligned_storage_buffers,
            &lengths,
            texture_pool_length,
            sampler_pool_length,
            &[],
            transform_feedback,
        )?;
        capture.guest = Some(std::sync::Arc::new(GuestResources {
            constant_buffers,
            texture_buffer_slot,
            extra_words: BTreeMap::new(),
        }));
        capture.default_texture_slot = texture_buffer_slot;
        Ok(capture)
    }
    pub(super) fn combine_vertex(&self, other: &Self) -> Result<Self, CaptureError> {
        let result = self.combine_vertex_inner(other);
        if result.is_err() {
            // A merge can reject resource snapshots before translation queries
            // them. Neither stage then has a complete failure specialization.
            self.query_journal.record(|reads| reads.incomplete = true);
            other.query_journal.record(|reads| reads.incomplete = true);
        }
        result
    }
    fn combine_vertex_inner(&self, other: &Self) -> Result<Self, CaptureError> {
        if self.constant_buffer_use != other.constant_buffer_use
            || self.unaligned_storage_buffers != other.unaligned_storage_buffers
            || self.texture_pool_length != other.texture_pool_length
            || self.sampler_pool_length != other.sampler_pool_length
            || self.transform_feedback != other.transform_feedback
            || self.guest != other.guest
            || self.static_texture_guess != other.static_texture_guess
        {
            return Err(CaptureError::ConflictingVertexState("resource queries"));
        }
        let mut combined = self.clone();
        for (length, other) in combined
            .constant_buffer_array_lengths
            .iter_mut()
            .zip(other.constant_buffer_array_lengths)
        {
            match (*length, other) {
                (Some(a), Some(b)) if a != b => {
                    return Err(CaptureError::ConflictingVertexState(
                        "constant buffer array length",
                    ));
                }
                (None, Some(value)) => *length = Some(value),
                _ => {}
            }
        }
        for (&key, &state) in &other.textures {
            if combined
                .textures
                .insert(key, state)
                .is_some_and(|previous| previous != state)
            {
                return Err(CaptureError::ConflictingTexture(key));
            }
        }
        for (&key, &comparison) in &other.comparisons {
            if combined
                .comparisons
                .insert(key, comparison)
                .is_some_and(|previous| previous != comparison)
            {
                return Err(CaptureError::ConflictingTexture(key));
            }
        }
        combined
            .query_journal
            .0
            .extend(other.query_journal.0.iter().cloned());
        Ok(combined)
    }
    pub fn capture(
        constant_buffer_use: u32,
        unaligned_storage_buffers: bool,
        constant_buffer_array_lengths: &[Option<u32>; 18],
        texture_pool_length: u32,
        sampler_pool_length: u32,
        texture_states: &[(TextureKey, TextureState)],
        transform_feedback: TransformFeedback,
    ) -> Result<Self, CaptureError> {
        let mut textures = BTreeMap::new();
        for &(key, state) in texture_states {
            if let Some(previous) = textures.insert(key, state)
                && previous != state
            {
                return Err(CaptureError::ConflictingTexture(key));
            }
        }
        Ok(Self {
            constant_buffer_use,
            unaligned_storage_buffers,
            queried_unaligned_storage_buffers: true,
            packed_buffer_words: 0..0,
            constant_buffer_array_lengths: *constant_buffer_array_lengths,
            texture_pool_length,
            sampler_pool_length,
            textures,
            comparisons: BTreeMap::new(),
            guest: None,
            static_texture_guess: None,
            guest_stage: None,
            default_texture_slot: 0,
            formatted_images: Default::default(),
            transform_feedback,
            queried_texture_pool: false,
            queried_sampler_pool: false,
            queried_constant_buffer_use: true,
            non_buffer_fetches: Default::default(),
            query_journal: ResourceQueryJournal::default(),
            failed_textures: BTreeMap::new(),
            failed_lengths: Default::default(),
        })
    }
    /// Payload bytes; allocator bookkeeping is not part of captured shader data.
    pub fn input_bytes(&self) -> Option<usize> {
        let feedback = match &self.transform_feedback {
            TransformFeedback::Disabled => 0,
            TransformFeedback::Enabled(buffers) => buffers
                .iter()
                .try_fold(0usize, |sum, b| sum.checked_add(b.locations.len()))?,
        };
        self.textures
            .len()
            .checked_mul(size_of::<(TextureKey, TextureState)>())?
            .checked_add(
                self.failed_textures
                    .len()
                    .checked_mul(size_of::<(TextureKey, CaptureError)>())?,
            )?
            .checked_add(self.failed_lengths.len().checked_mul(size_of::<u32>())?)?
            .checked_add(feedback)?
            .checked_add(self.guest.as_ref().map_or(Some(0), |guest| {
                guest.constant_buffers.iter().flatten().try_fold(
                    guest
                        .extra_words
                        .len()
                        .checked_mul(size_of::<(u64, u32)>())?,
                    |sum, words| sum.checked_add(words.len().checked_mul(4)?),
                )
            })?)?
            .checked_add(size_of::<Self>())
    }
    /// Declared byte ranges determine array lengths independently of copied
    /// initial words. Exact missing words remain recoverable from retained owners.
    pub fn with_constant_buffer_array_lengths(mut self, lengths: [Option<u32>; 18]) -> Self {
        self.constant_buffer_array_lengths = lengths;
        self
    }
    /// Read only an already captured word, including exact recoverable
    /// extensions. No guest memory read, tracking callback or default is inferred.
    /// A missing descriptor word makes a preparation hazard summary unresolved.
    pub fn constant_buffer_word(&self, slot: u16, word_offset: u32) -> Option<u32> {
        let guest = self.guest.as_ref()?;
        guest
            .extra_words
            .get(&((u64::from(slot) << 32) | u64::from(word_offset)))
            .copied()
            .or_else(|| {
                guest
                    .constant_buffers
                    .get(usize::from(slot))
                    .and_then(Option::as_ref)
                    .and_then(|words| words.get(word_offset as usize))
                    .copied()
            })
    }
    pub(super) fn default_texture_slot(&self) -> u16 {
        self.default_texture_slot
    }
    pub fn constant_buffer_use(&self) -> u32 {
        self.query_journal
            .record(|reads| reads.constant_buffer_use = true);
        self.constant_buffer_use
    }
    pub fn unaligned_storage_buffers(&self) -> bool {
        self.unaligned_storage_buffers
    }
    /// The unaligned storage buffer flag, when the stage's translation reads it.
    pub(crate) fn read_unaligned_storage_buffers(&self) -> Option<bool> {
        self.queried_unaligned_storage_buffers
            .then_some(self.unaligned_storage_buffers)
    }
    pub(crate) fn matches_unaligned_storage_buffers(&self, other: bool) -> bool {
        !self.queried_unaligned_storage_buffers || self.unaligned_storage_buffers == other
    }
    pub fn texture_pool_length(&self) -> u32 {
        self.query_journal.record(|reads| reads.texture_pool = true);
        self.texture_pool_length
    }
    pub fn sampler_pool_length(&self) -> u32 {
        self.query_journal.record(|reads| reads.sampler_pool = true);
        self.sampler_pool_length
    }
    pub fn transform_feedback(&self) -> &TransformFeedback {
        &self.transform_feedback
    }
    pub fn texture(&self, key: TextureKey) -> Result<TextureState, CaptureError> {
        let value = self.resolve_texture(key);
        self.query_journal.record(|reads| match &value {
            Ok(state) => {
                reads.textures.insert(key, *state);
            }
            Err(error) => {
                reads.failed_textures.insert(key, error.clone());
            }
        });
        value
    }
    /// How a comparison sample of `key` was translated, when the capture read one.
    pub(super) fn texture_comparison(&self, key: TextureKey) -> Option<TextureComparison> {
        let value = self.comparisons.get(&key).copied();
        if let Some(comparison) = value {
            self.query_journal.record(|reads| {
                reads.comparisons.insert(key, comparison);
            });
        }
        value
    }
    fn resolve_texture(&self, key: TextureKey) -> Result<TextureState, CaptureError> {
        if let Some(state) = self.textures.get(&key) {
            return Ok(*state);
        }
        if let Some(state) = self.static_texture_guess {
            return Ok(state);
        }
        let guest = self
            .guest
            .as_ref()
            .ok_or(CaptureError::MissingTexture(key))?;
        let read = |slot: u16, offset: u32| {
            guest
                .extra_words
                .get(&((u64::from(slot) << 32) | u64::from(offset)))
                .copied()
                .or_else(|| {
                    guest
                        .constant_buffers
                        .get(usize::from(slot))
                        .and_then(Option::as_ref)
                        .and_then(|words| words.get(offset as usize))
                        .copied()
                })
                .ok_or_else(|| {
                    self.guest_stage
                        .map_or(CaptureError::MissingTexture(key), |stage| {
                            CaptureError::RequiredTextureWord {
                                stage,
                                key,
                                slot,
                                offset,
                            }
                        })
                })
        };
        let index = super::resolve_texture_index(key, guest.texture_buffer_slot, |slot, offset| {
            read(slot, offset).map_err(super::QueryError::<std::convert::Infallible>::Capture)
        })
        .map_err(|error| match error {
            super::QueryError::Capture(error) => error,
            _ => unreachable!("snapshot texture index has no live access errors"),
        })?;
        if index < self.texture_pool_length {
            return Err(CaptureError::RequiredTextureDescriptor {
                stage: self.guest_stage.unwrap_or(Stage::Compute),
                index,
            });
        }
        Ok(TextureState {
            dimension: Dim::Dim1D,
            array: false,
            multisample: false,
            shadow: false,
            format: ImageFormat::Unknown,
            normalized_coordinates: false,
        })
    }
    pub fn constant_buffer_array_length(&self, slot: u32) -> Result<u32, CaptureError> {
        let value = self
            .constant_buffer_array_lengths
            .get(slot as usize)
            .copied()
            .flatten()
            .ok_or(CaptureError::MissingConstantBufferLength(slot));
        self.query_journal.record(|reads| match value {
            Ok(length) => {
                reads.lengths.insert(slot, length);
            }
            Err(_) => {
                reads.failed_lengths.insert(slot);
            }
        });
        value
    }
}

/// Header fields consumed by translation. Unused SPH control fields remain
/// guest code and do not need a second Rust representation.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphicsHeader {
    pub stage: Stage,
    pub geometry_passthrough: bool,
    pub local_memory_bytes: u32,
    pub threads_per_input_primitive: u32,
    pub output_topology: u8,
    pub max_output_vertices: u32,
    pub interpolation: [[u8; 4]; 32],
    pub fragment_output_map: u32,
    pub fragment_sample_mask: bool,
    pub fragment_depth: bool,
    /// A mesh program's per-primitive outputs: the first 80 bytes of the
    /// pass-through header in the geometry bank; `None` for other programs
    /// and when that bank is disabled.
    pub primitive_header: Option<[u64; crate::GRAPHICS_HEADER_WORDS]>,
}
impl GraphicsHeader {
    /// Decodes the header that starts `words`: Maxwell's version 3 header, or
    /// Ampere's version 4 header, whose first 80 bytes keep version 3's
    /// layout except that the call-return stack size becomes reserved.
    pub fn parse(isa: ShaderIsa, words: &[u64]) -> Result<Self, CaptureError> {
        if words.len() < isa.graphics_header_words() {
            return Err(CaptureError::MissingGraphicsHeader);
        }
        let word = |index: usize| (words[index / 2] >> ((index & 1) * 32)) as u32;
        let version = ((word(0) >> 5) & 31) as u8;
        if isa == ShaderIsa::Ampere && version != AMPERE_HEADER_VERSION {
            return Err(CaptureError::UnsupportedHeaderVersion(version));
        }
        let call_stack_bytes = match isa {
            ShaderIsa::Maxwell => (word(3) & 0xffffff) / 32,
            ShaderIsa::Ampere => 0,
        };
        let stage = match (word(0) >> 10) & 15 {
            0 | 1 => Stage::Vertex,
            2 => Stage::TessellationControl,
            3 => Stage::TessellationEvaluation,
            4 => Stage::Geometry,
            5 => Stage::Fragment,
            other => return Err(CaptureError::InvalidStage(other as u8)),
        };
        let interpolation = std::array::from_fn(|location| {
            let packed = (word(6 + location / 4) >> ((location & 3) * 8)) as u8;
            std::array::from_fn(|component| (packed >> (component * 2)) & 3)
        });
        Ok(Self {
            stage,
            geometry_passthrough: stage == Stage::Geometry && word(0) & (1 << 24) != 0,
            local_memory_bytes: (word(1) & 0xffffff) + (word(2) & 0xffffff) + call_stack_bytes,
            threads_per_input_primitive: word(2) >> 24,
            output_topology: ((word(3) >> 24) & 15) as u8,
            max_output_vertices: word(4) & 0xfff,
            interpolation,
            fragment_output_map: word(18),
            fragment_sample_mask: word(19) & 1 != 0,
            fragment_depth: word(19) & 2 != 0,
            primitive_header: None,
        })
    }
    /// The components of color target `target` the fragment shader writes,
    /// one bit each from the output map's four bits per target.
    pub(crate) fn color_target_components(&self, target: usize) -> u32 {
        color_target_components(self.fragment_output_map, target)
    }
    /// Whether the fragment shader writes color target `target`.
    pub(crate) fn writes_color_target(&self, target: usize) -> bool {
        self.color_target_components(target) != 0
    }
    /// The user input components the header's input map declares, bit
    /// `4 * location + component` for each whose interpolation mode is not
    /// 0 (unused).
    pub(crate) fn declared_input_components(&self) -> u128 {
        self.interpolation
            .iter()
            .flatten()
            .enumerate()
            .filter(|&(_, &mode)| mode != 0)
            .fold(0, |mask, (component, _)| mask | 1 << component)
    }
}

/// The version field of an Ampere shader program header.
const AMPERE_HEADER_VERSION: u8 = 4;

/// Color targets in a fragment output map.
pub(crate) const COLOR_TARGETS: usize = 8;

/// The components of color target `target` in a fragment output map, one bit
/// each from the map's four bits per target.
pub(crate) fn color_target_components(output_map: u32, target: usize) -> u32 {
    (output_map >> (target * 4)) & 15
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TransformFeedbackBuffer {
    locations: Box<[u8]>,
    stride: u32,
}
impl TransformFeedbackBuffer {
    pub fn capture(locations: &[u8], stride: u32) -> Self {
        Self {
            locations: locations.into(),
            stride,
        }
    }
    pub fn locations(&self) -> &[u8] {
        &self.locations
    }
    pub fn stride(&self) -> u32 {
        self.stride
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TransformFeedback {
    Disabled,
    Enabled([TransformFeedbackBuffer; 4]),
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransformFeedbackOutput {
    pub buffer: u32,
    pub offset: u32,
    pub stride: u32,
}
/// Where stream output captures each output word. A word may be captured
/// into several buffers, and more than once into one buffer.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TransformFeedbackLayout {
    /// The captures of each output word, by buffer and then offset.
    pub outputs: [Vec<TransformFeedbackOutput>; 192],
}
impl TransformFeedback {
    pub fn native_layout(
        &self,
        host_supports_transform_feedback: bool,
    ) -> Option<TransformFeedbackLayout> {
        if !host_supports_transform_feedback {
            return None;
        }
        let Self::Enabled(buffers) = self else {
            return None;
        };
        let mut layout = TransformFeedbackLayout {
            outputs: std::array::from_fn(|_| Vec::new()),
        };
        for (buffer, capture) in buffers.iter().enumerate() {
            for (index, &location) in capture.locations.iter().enumerate() {
                if location >= 192 {
                    continue;
                }
                layout.outputs[usize::from(location)].push(TransformFeedbackOutput {
                    buffer: buffer as u32,
                    offset: index as u32 * 4,
                    stride: capture.stride,
                });
            }
        }
        Some(layout)
    }
}

impl super::TextureDescriptor {
    /// Whether a translation that read `captured` for this descriptor also serves `current`:
    /// the fields translation specializes on are equal.
    pub fn specialization_matches(
        &self,
        captured: TextureState,
        current: TextureState,
        image: bool,
    ) -> bool {
        self.variant_key(captured, image) == self.variant_key(current, image)
    }
    /// The texture properties read by specialization, with unread properties canonicalized.
    pub fn variant_key(&self, mut state: TextureState, image: bool) -> TextureState {
        if !self.usage.queries_coordinate_normalization {
            state.normalized_coordinates = false;
        }
        if !image || (self.format == ImageFormat::Unknown && !self.usage.image_atomic) {
            use super::resource_types::TextureScalarType;
            state.format = match super::resource_types::texture_scalar_type(state.format) {
                TextureScalarType::Float => ImageFormat::Unknown,
                TextureScalarType::UnsignedInteger => ImageFormat::R32ui,
                TextureScalarType::SignedInteger => ImageFormat::R32i,
            };
        }
        state
    }
}

#[cfg(test)]
mod failure_tests {
    use super::*;

    fn state() -> TextureState {
        TextureState {
            dimension: Dim::Dim2D,
            array: false,
            multisample: false,
            shadow: false,
            format: ImageFormat::R32f,
            normalized_coordinates: true,
        }
    }
    fn guest(payload: u32, descriptor: TextureState) -> ResourceCapture {
        let mut buffers = std::array::from_fn(|_| None);
        buffers[0] = Some(std::sync::Arc::<[u32]>::from([0, payload]));
        let mut capture = ResourceCapture::capture_guest_sparse(
            buffers,
            false,
            1,
            4,
            0,
            TransformFeedback::Disabled,
        )
        .unwrap();
        capture.textures.insert(KEY, descriptor);
        capture
    }
    const KEY: TextureKey = TextureKey {
        constant_buffer_slot: -1,
        handle: 0,
    };

    #[test]
    fn normalization_tracks_sampled_coordinate_dependencies() {
        let capture = guest(0, state());
        let mut descriptor = super::super::TextureDescriptor {
            binding: super::super::Binding { set: 2, binding: 0 },
            shape: None,
            format: ImageFormat::Unknown,
            key: KEY,
            array_length: 1,
            separate: false,
            usage: Default::default(),
        };
        let changed = TextureState {
            normalized_coordinates: false,
            ..state()
        };
        assert!(capture.matches_texture_specialization(&descriptor, changed, false));
        descriptor.usage.queries_coordinate_normalization = true;
        assert!(!capture.matches_texture_specialization(&descriptor, changed, false));
        let mut legacy = serde_json::to_value(descriptor.usage).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("queries_coordinate_normalization");
        let usage: super::super::TextureUsage = serde_json::from_value(legacy).unwrap();
        assert!(usage.queries_coordinate_normalization);
    }

    #[test]
    fn failure_captures_descriptors_without_uniforms() {
        let input = guest(10, state());
        let worker = input.clone().with_query_journal();
        assert_eq!(worker.texture(KEY).unwrap(), state());
        let identity = worker.failure_identity().unwrap();
        assert!(identity.matches_canonical(&guest(20, state())));
        for changed in [
            TextureState {
                dimension: Dim::Dim3D,
                ..state()
            },
            TextureState {
                array: true,
                ..state()
            },
            TextureState {
                multisample: true,
                ..state()
            },
            TextureState {
                shadow: true,
                ..state()
            },
            TextureState {
                format: ImageFormat::R32ui,
                ..state()
            },
            TextureState {
                normalized_coordinates: false,
                ..state()
            },
        ] {
            assert!(!identity.matches_canonical(&guest(20, changed)));
        }
        // Recording on a worker clone does not change the caller's capture.
        assert!(input.failure_identity().unwrap().textures.is_empty());
        assert_eq!(input, worker);
    }

    #[test]
    fn failure_tracks_only_queried_array_and_pool_lengths() {
        let mut lengths = [None; 18];
        lengths[2] = Some(8);
        let capture =
            ResourceCapture::capture(0, false, &lengths, 4, 7, &[], TransformFeedback::Disabled)
                .unwrap();
        let worker = capture.clone().with_query_journal();
        worker.constant_buffer_array_length(2).unwrap();
        worker.texture_pool_length();
        let identity = worker.failure_identity().unwrap();
        let mut other = capture.clone();
        other.sampler_pool_length = 9;
        other.constant_buffer_array_lengths[3] = Some(42);
        assert!(identity.matches_canonical(&other));
        other.constant_buffer_array_lengths[2] = Some(9);
        assert!(!identity.matches_canonical(&other));
        other.constant_buffer_array_lengths[2] = Some(8);
        other.texture_pool_length = 5;
        assert!(!identity.matches_canonical(&other));
        other.texture_pool_length = 4;
        worker.sampler_pool_length();
        assert!(!worker.failure_identity().unwrap().matches_canonical(&other));
    }

    #[test]
    fn resource_only_vertex_conflicts_leave_failures_unrecorded() {
        let a = guest(10, state()).with_query_journal();
        let b = guest(20, state()).with_query_journal();
        assert!(matches!(
            b.combine_vertex(&a),
            Err(CaptureError::ConflictingVertexState(_))
        ));
        assert!(a.failure_identity().is_none());
        assert!(b.failure_identity().is_none());
        let repaired = guest(10, state()).with_query_journal();
        let original = guest(10, state()).with_query_journal();
        assert!(repaired.combine_vertex(&original).is_ok());
        assert!(original.failure_identity().is_some());
        assert!(repaired.failure_identity().is_some());
    }

    #[test]
    fn linked_vertex_resource_queries_reach_both_stage_journals() {
        let a = guest(10, state()).with_query_journal();
        let b = a.clone().with_query_journal();
        let linked = b.combine_vertex(&a).unwrap();
        linked.texture(KEY).unwrap();
        let changed = guest(
            10,
            TextureState {
                array: true,
                ..state()
            },
        );
        assert!(!a.failure_identity().unwrap().matches_canonical(&changed));
        assert!(!b.failure_identity().unwrap().matches_canonical(&changed));
    }

    #[test]
    fn static_prewarm_resources_and_image_variant_key() {
        let mut metadata = super::super::spirv::ShaderMetadata {
            source_code_bytes: 0,
            source_cb1_bytes: 0,
            source_cb1_words: vec![],
            vertex_a_code_bytes: 0,
            generated_resources: vec![],
            graphics_transform: None,
            task_payload_words: 0,
            vertex_inputs: None,
            read_vertex_attributes: 0,
            subgroup: None,
            fragment_interlock: false,
            early_fragment_tests: false,
            sampled_image_samplers: vec![],
            uses_float64: false,
            uses_draw_parameters: false,
            reads_draw_parameter_words: false,
            reads_group_counts: false,
            uses_topology_constant: false,
            uses_instance_id: false,
            uses_primitive_id: false,
            uses_depth_clip_emulation: false,
            clip_distances_written: 0,
            writes_shading_rate_index: false,
            constant_shading_rate_index: None,
            writes_viewport_index: false,
            uses_rt_layer: false,
            uses_frag_coord: false,
            fragment_output_map: 0,
            geometry_vertices_per_primitive: 1,
            geometry_max_output_vertices: 0,
            threads_per_input_primitive: 0,
            dual_source_blend: false,
            graphics_execution: None,
            transform_feedback: None,
            support_buffer: None,
            global_addresses: super::super::device_address::GlobalAddressUse::None,
            queries_constant_buffer_use: false,
            constant_buffers: vec![],
            storage_buffers: vec![],
            storage_addresses: vec![],
            unbound_addresses: false,
            block: vec![],
            pool_texture_reads: vec![],
            non_buffer_fetches: vec![],
            textures: vec![],
            images: vec![],
            warnings: vec![],
            binding_warnings: vec![],
            local_memory_bytes: 0,
            shared_memory_bytes: 0,
        };
        let static_unaligned =
            ResourceCapture::static_prewarm(false).with_unaligned_storage_buffers(true);
        let narrowed = static_unaligned.specialization_only(&metadata);
        let live_aligned = ResourceCapture::capture(
            0,
            false,
            &[None; 18],
            0,
            0,
            &[],
            TransformFeedback::Disabled,
        )
        .unwrap();
        assert!(narrowed.matches_specialization(&live_aligned, &metadata.textures, &[]));

        metadata
            .storage_buffers
            .push(super::super::BufferDescriptor {
                binding: super::super::Binding { set: 0, binding: 2 },
                slot: 0,
                constant_buffer_slot: 0,
                constant_buffer_offset: 0,
                write: false,
                reads: Default::default(),
            });
        let strict = static_unaligned.specialization_only(&metadata);
        assert!(!strict.matches_specialization(&live_aligned, &metadata.textures, &[]));

        let image = super::super::TextureDescriptor {
            binding: super::super::Binding { set: 0, binding: 3 },
            shape: None,
            format: ImageFormat::Unknown,
            key: KEY,
            array_length: 1,
            separate: false,
            usage: Default::default(),
        };
        let float_img = TextureState {
            format: ImageFormat::Rgba8,
            ..state()
        };
        let uint_img = TextureState {
            format: ImageFormat::R32ui,
            ..state()
        };
        let uint_pair = TextureState {
            format: ImageFormat::Rg32ui,
            ..state()
        };
        let sint_img = TextureState {
            format: ImageFormat::R32i,
            ..state()
        };
        assert_eq!(
            image.variant_key(state(), true),
            image.variant_key(float_img, true)
        );
        assert_eq!(
            image.variant_key(uint_img, true),
            image.variant_key(uint_pair, true)
        );
        assert_ne!(
            image.variant_key(state(), true),
            image.variant_key(uint_img, true)
        );
        assert_ne!(
            image.variant_key(uint_img, true),
            image.variant_key(sint_img, true)
        );
        assert!(image.specialization_matches(state(), float_img, true));
        assert!(!image.specialization_matches(state(), uint_img, true));

        let atomic = super::super::TextureDescriptor {
            usage: super::super::TextureUsage {
                image_atomic: true,
                ..Default::default()
            },
            ..image
        };
        assert!(!atomic.specialization_matches(state(), float_img, true));
        assert_ne!(
            atomic.variant_key(state(), true),
            atomic.variant_key(float_img, true)
        );
    }
}
