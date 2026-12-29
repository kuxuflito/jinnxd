//! An index over the inputs translations read. Each queried value selects a mask
//! of translations; intersecting those masks preserves wildcard inputs and FIFO priority.
use super::{
    BindPoint, COMPUTE_MASK, GraphicsDependencies, GraphicsHeader, GraphicsState, STAGES,
    Translation, Translations,
};
use crate::{
    draw::{DrawState, resources::SlotRole},
    stage_queries::AccessError,
};
use jinnxd_gpu::TextureHandleIds;
use jinnxd_shader::{TextureDescriptor, TextureKey, TextureState};
use rspirv::spirv::Dim;
use rustc_hash::FxHashMap;

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) enum InputValue {
    Graphics(GraphicsState),
    Word(u64),
    Texture(TextureState),
}

#[derive(Default)]
pub(super) struct TranslationIndex(Vec<Input>);
struct Input {
    query: Query,
    required: u32,
    values: Values,
}
enum Values {
    One(InputValue, u32),
    Many(FxHashMap<InputValue, u32>),
}
impl Values {
    fn insert(&mut self, value: InputValue, mask: u32) {
        match self {
            Self::One(captured, matching) if *captured == value => *matching |= mask,
            Self::One(captured, matching) => {
                let mut values = FxHashMap::default();
                values.insert(captured.clone(), *matching);
                values.insert(value, mask);
                *self = Self::Many(values);
            }
            Self::Many(values) => *values.entry(value).or_default() |= mask,
        }
    }
    fn matching(&self, value: &InputValue) -> u32 {
        match self {
            Self::One(captured, matching) => {
                if captured == value {
                    *matching
                } else {
                    0
                }
            }
            Self::Many(values) => values.get(value).copied().unwrap_or(0),
        }
    }
}
/// One constant-buffer word read by a `HandleSource::Memory` texture query, cached with its
/// bound `(address, size)` and last read value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct MemoryWord {
    pub(super) slot: u16,
    pub(super) bound: Option<(u64, u64)>,
    pub(super) value: u32,
}

/// Cached handle words for one `HandleSource::Memory` texture query in a `Translation`.
#[derive(Clone, Copy)]
pub(super) struct MemoryHandleCache {
    pub(super) input_index: u16,
    /// Number of valid entries in `reads` (1 for combined, 2 for separate texture/sampler).
    pub(super) count: u8,
    pub(super) reads: [MemoryWord; 2],
}
impl MemoryHandleCache {
    pub(super) fn slice(&self) -> &[MemoryWord] {
        &self.reads[..usize::from(self.count)]
    }
}

/// Which writes can change the handle words a texture query reads, from least to most often
/// changed.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum HandleSource {
    /// The handle bindings or the packed compute bank, whose writers mark the stage's textures.
    Bindings,
    /// A root table, whose pushes mark `ROOT_TABLES`.
    RootTable,
    /// Guest memory, which no command marks, so every draw reads the handle again.
    Memory,
}

#[derive(Clone)]
pub(super) struct TextureInput {
    pub(super) stage: usize,
    pub(super) key: TextureKey,
    pub(super) read: TextureRead,
    pub(super) handle_source: HandleSource,
}

/// What a translation read of a bound texture.
#[derive(Clone)]
pub(super) enum TextureRead {
    Texture(TextureDescriptor),
    Image(TextureDescriptor),
    /// That a one-coordinate fetch finds no buffer.
    NoBuffer,
}
impl TextureRead {
    pub(super) fn value(&self, state: TextureState) -> InputValue {
        match self {
            Self::Texture(descriptor) => InputValue::Texture(descriptor.variant_key(state, false)),
            Self::Image(descriptor) => InputValue::Texture(descriptor.variant_key(state, true)),
            Self::NoBuffer => InputValue::Word(u64::from(state.dimension == Dim::DimBuffer)),
        }
    }
}
/// Equal reads take equal values from any one texture.
impl PartialEq for TextureRead {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Texture(a), Self::Texture(b)) | (Self::Image(a), Self::Image(b)) => {
                a.usage.queries_coordinate_normalization == b.usage.queries_coordinate_normalization
            }
            (Self::NoBuffer, Self::NoBuffer) => true,
            _ => false,
        }
    }
}

#[derive(Clone)]
pub(super) enum Query {
    /// The enabled subset within a content or combination.
    StageMask,
    Graphics(GraphicsDependencies, Box<GraphicsHeader>),
    BufferLength(usize, usize),
    Texture(TextureInput),
}
impl PartialEq for Query {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::StageMask, Self::StageMask) => true,
            (Self::Graphics(a, ah), Self::Graphics(b, bh)) => a == b && ah == bh,
            (Self::BufferLength(a, slot_a), Self::BufferLength(b, slot_b)) => {
                a == b && slot_a == slot_b
            }
            (Self::Texture(a), Self::Texture(b)) => {
                a.stage == b.stage && a.key == b.key && a.read == b.read
            }
            _ => false,
        }
    }
}
impl Eq for Query {}

impl TranslationIndex {
    /// Admission builds the masks; lookup never searches the translations.
    pub(super) fn new(translations: &[Translation]) -> Self {
        let mut index = Self::default();
        for (position, translation) in translations.iter().enumerate() {
            let mask = 1u32 << position;
            for (query, value) in &translation.inputs {
                index.add(query.clone(), value.clone(), mask);
            }
        }
        index
    }
    fn add(&mut self, query: Query, value: InputValue, mask: u32) {
        let Some(position) = self.0.iter().position(|input| input.query == query) else {
            self.0.push(Input {
                query,
                required: mask,
                values: Values::One(value, mask),
            });
            return;
        };
        let input = &mut self.0[position];
        input.required |= mask;
        input.values.insert(value, mask);
    }
}

pub(super) type Buffers = [Option<(u64, u64)>; 18];
impl DrawState {
    /// A single translation compares only its captured inputs, without hashing. Its graphics
    /// inputs matched already when it matched the kept graphics state of the same generation.
    pub(super) fn translation_matches(
        &self,
        translation: &Translation,
        bind_point: BindPoint,
        (graphics, generation): (Option<&GraphicsState>, u64),
    ) -> Result<bool, AccessError> {
        let graphics_matched = generation != 0 && translation.graphics_matched == generation;
        let mut buffers = [None; STAGES];
        for (query, captured) in &translation.inputs {
            if graphics_matched && matches!(query, Query::Graphics(..)) {
                continue;
            }
            if self
                .translation_input(query, bind_point, graphics, &mut buffers)?
                .as_ref()
                != Some(captured)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn indexed_translation(
        &self,
        translations: &Translations,
        bind_point: BindPoint,
        graphics: Option<&GraphicsState>,
    ) -> Result<Option<usize>, AccessError> {
        let mut candidates = u32::MAX >> (u32::BITS as usize - translations.entries.len());
        let mut buffers = [None; STAGES];
        for input in &translations.index.0 {
            if candidates & input.required == 0 {
                continue;
            }
            let matching = self
                .translation_input(&input.query, bind_point, graphics, &mut buffers)?
                .map_or(0, |value| input.values.matching(&value));
            // A translation that never reads this input is a wildcard for it.
            candidates &= !input.required | matching;
            if candidates == 0 {
                return Ok(None);
            }
        }
        Ok(Some(candidates.trailing_zeros() as usize))
    }
    pub(super) fn translation_input(
        &self,
        query: &Query,
        bind_point: BindPoint,
        graphics: Option<&GraphicsState>,
        buffers: &mut [Option<Buffers>; STAGES],
    ) -> Result<Option<InputValue>, AccessError> {
        Ok(Some(match query {
            Query::StageMask => InputValue::Word(u64::from(match bind_point {
                BindPoint::Graphics => {
                    let active = match self.queue.geometry_mode {
                        crate::draw::GeometryMode::Classic => (1 << super::CLASSIC_STAGES) - 1,
                        crate::draw::GeometryMode::TaskMesh => {
                            1 << super::TASK | 1 << super::MESH | 1 << super::FRAGMENT
                        }
                        crate::draw::GeometryMode::Mesh => 1 << super::MESH | 1 << super::FRAGMENT,
                    };
                    self.queue.programs.graphics_mask & active
                }
                BindPoint::Compute => COMPUTE_MASK,
            })),
            Query::Graphics(dependencies, header) => {
                let Some(graphics) = graphics else {
                    return Ok(None);
                };
                InputValue::Graphics(dependencies.variant_key(header, graphics))
            }
            Query::BufferLength(nvn, slot) => {
                let Some(slots) = self.translation_buffers(*nvn, buffers) else {
                    return Ok(None);
                };
                let packed = self.packed_compute.bank(*nvn).filter(|_| *slot == 0);
                InputValue::Word(packed.map_or_else(
                    || slots[*slot].map_or(0, |(_, size)| size / 8),
                    |bytes| (bytes.len() / 8) as u64,
                ))
            }
            Query::Texture(texture) => {
                let Some(slots) = self.translation_buffers(texture.stage, buffers) else {
                    return Ok(None);
                };
                texture
                    .read
                    .value(self.key_state(texture.stage, slots, texture.key)?)
            }
        }))
    }
    pub(super) fn translation_buffers<'a>(
        &self,
        nvn: usize,
        buffers: &'a mut [Option<Buffers>; STAGES],
    ) -> Option<&'a Buffers> {
        let shader = self.queue.programs.shaders[nvn]?;
        Some(buffers[nvn].get_or_insert_with(|| self.constant_buffers(nvn, &shader)))
    }
    /// The `(address, size)` bound at constant buffer slot `slot` of stage `nvn` where the slot
    /// reads process memory (a uniform binding, or the compiler's constants); none for an
    /// unbound or driver-managed slot.
    pub(super) fn memory_slot_binding(&self, nvn: usize, slot: u16) -> Option<(u64, u64)> {
        match self.constant_slots.role(u8::try_from(slot).ok()?) {
            SlotRole::Uniform(binding) => self.queue.uniforms[nvn].get(binding).copied().flatten(),
            SlotRole::Memory if u32::from(slot) == jinnxd_shader::COMPILER_CONSTANT_BANK => {
                self.queue.programs.shaders[nvn]
                    .filter(|shader| shader.constants_size != 0)
                    .map(|shader| (shader.constants, u64::from(shader.constants_size)))
            }
            _ => None,
        }
    }
    /// Captures the handle words and bound uniform buffer ranges for one `HandleSource::Memory` texture
    /// query, returning the decoded `TextureHandleIds` alongside the cache entry.
    pub(super) fn read_memory_texture_ids(
        &self,
        nvn: usize,
        input_index: u16,
        slots: &Buffers,
        key: jinnxd_shader::TextureKey,
    ) -> Result<(TextureHandleIds, MemoryHandleCache), AccessError> {
        let mut cache = MemoryHandleCache {
            input_index,
            count: 0,
            reads: [MemoryWord {
                slot: 0,
                bound: None,
                value: 0,
            }; 2],
        };
        let ids = crate::stage_queries::texture_ids(key, self.family.handles, |slot, word| {
            let value = if nvn == super::COMPUTE
                && slot == self.family.constants.slot
                && let Some(handle) = self
                    .packed_compute
                    .bank(nvn)
                    .and_then(|bank| crate::stage_queries::packed_word(bank, word))
            {
                handle
            } else if let Some(value) = self.queue.root_tables.word(slot, word) {
                value
            } else {
                crate::stage_queries::buffer_word(
                    &self.pools,
                    slots,
                    self.family.handles,
                    &self.queue.handles[nvn].words,
                    slot,
                    word,
                )?
                .ok_or(AccessError::UnboundBuffer(slot))?
            };
            let index = usize::from(cache.count);
            if index < cache.reads.len() {
                cache.reads[index] = MemoryWord {
                    slot,
                    bound: self.memory_slot_binding(nvn, slot),
                    value,
                };
                cache.count += 1;
            }
            Ok(value)
        })?;
        Ok((ids, cache))
    }
}
