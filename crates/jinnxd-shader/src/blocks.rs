//! The block form of a program's buffers. A stage reads its constant banks and storage buffers
//! through device addresses, and the handles of its handle bank as words, from a block of 8-byte
//! words per stage. Every program pushes one 64-byte block that names the support bytes, each
//! stage's block and the draw's pushed values, so a draw binds no buffer descriptor.
//!
//! Pool heaps take sets by their class: every program declares the plain 2D texture heap at
//! [`TEXTURE_HEAP_SET`] and the plain sampler heap at [`SAMPLER_HEAP_SET`], used or not, with one
//! layout each, so those heaps stay bound across program changes. The shared heaps declare the
//! device's [`PoolHeaps`] lengths; a program's other heaps share what its layout leaves of the
//! device's limits. No translation depends on a pool's length.

/// How a program reaches its constant banks, storage buffers and support bytes.
#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub enum BufferForm {
    /// Descriptors in the uniform and storage sets, bound for each draw by the renderer.
    #[default]
    Descriptors,
    /// Device addresses in a block per stage, which the pushed block names, and pool heaps
    /// within the device's limits.
    Blocks(PoolHeaps),
}

/// The device's descriptor limits that the pool heaps of a program in the block form fit in, and
/// the lengths of the shared heaps at [`TEXTURE_HEAP_SET`] and [`SAMPLER_HEAP_SET`]. A shared heap
/// takes as many elements as a handle's index field names, twice as many for sampler heaps that
/// hold each sampler twice ([`PoolHeaps::with_forced_anisotropy`]), where the limits allow that,
/// and half of what the limit leaves beside the texture set's scalar bindings where they do not,
/// so a program's one other heap of a kind is as long as the shared heap. A heap holds as many
/// elements as its pool has, or twice as many where it holds each sampler twice.
#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub struct PoolHeaps {
    pub shared_textures: u32,
    pub shared_samplers: u32,
    /// The sampled images a stage and a layout reach.
    sampled_images: u32,
    /// The samplers a stage and a layout reach.
    samplers: u32,
    /// The storage images a stage and a layout reach.
    storage_images: u32,
    /// The sampled and storage images and texel buffers a stage reaches together.
    resources: u32,
    /// Each sampler heap holds two elements per pool index: at twice the index the sampler as
    /// the game made it, after it the sampler with the Texture filtering level, which samples of
    /// textures that take it select ([`crate::anisotropy`]).
    #[serde(default)]
    forced_anisotropy: bool,
}
impl PoolHeaps {
    /// The limits and shared lengths of a device whose stages and layouts each reach
    /// `sampled_images` sampled images, `samplers` samplers and `storage_images` storage images,
    /// and whose stages reach `resources` of the images and texel buffers together.
    pub fn within(sampled_images: u32, samplers: u32, storage_images: u32, resources: u32) -> Self {
        Self {
            shared_textures: shared_length(
                sampled_images.min(resources),
                crate::texture::TEXTURE_POOL_INDICES,
            ),
            shared_samplers: shared_length(samplers, crate::texture::SAMPLER_POOL_INDICES),
            sampled_images,
            samplers,
            storage_images,
            resources,
            forced_anisotropy: false,
        }
    }
    /// These heaps with sampler heaps that hold each sampler twice
    /// ([`PoolHeaps::forced_anisotropy`]), where the sampler limit gives the shared sampler heap
    /// twice the elements a handle's sampler field names; none where it does not, since a pool
    /// that fits the shared sampler heap of these heaps could then exceed the doubled one. A
    /// program's other sampler heaps share what the doubled shared heap leaves, and can be
    /// shorter than twice their single length where its layout declares several of them or long
    /// texture arrays near the limit.
    pub fn with_forced_anisotropy(self) -> Option<Self> {
        let heaps = Self {
            forced_anisotropy: true,
            ..self
        };
        let indices = heaps.sampler_indices();
        let shared_samplers = shared_length(heaps.samplers, indices);
        (shared_samplers == indices).then_some(Self {
            shared_samplers,
            ..heaps
        })
    }
    /// [`PoolHeaps::forced_anisotropy`].
    pub(crate) fn forced_anisotropy(self) -> bool {
        self.forced_anisotropy
    }
    /// The elements a sampler heap takes where the limits allow every index a handle's sampler
    /// field names.
    fn sampler_indices(self) -> u32 {
        let elements_per_index = if self.forced_anisotropy { 2 } else { 1 };
        crate::texture::SAMPLER_POOL_INDICES * elements_per_index
    }
    /// Gives the pool heaps of a program whose stages registered their resources in
    /// `registries` their lengths, for what the program's whole layout declares.
    pub(crate) fn size_heaps(
        self,
        registries: &mut [&mut crate::resources::ResourceRegistry],
    ) -> Result<(), crate::spirv::ShaderError> {
        let declared = registries
            .iter()
            .map(|registry| registry.declared_heaps())
            .fold(DeclaredHeaps::default(), std::ops::Add::add);
        let lengths = self.lengths(declared)?;
        for registry in registries {
            registry.apply_heap_lengths(lengths);
        }
        Ok(())
    }
    /// The lengths of the pool heaps of a program whose layout declares `declared` beside its
    /// shared heaps and scalar bindings: its other heaps of each kind share equally what the
    /// kind's limit leaves, and its texture and storage image heaps together what the stage's
    /// resource limit leaves. Fails where a heap the layout declares has fewer than two
    /// elements.
    fn lengths(self, declared: DeclaredHeaps) -> Result<HeapLengths, crate::spirv::ShaderError> {
        use crate::BindingPolicy;
        if self.shared_textures < MIN_HEAP_LENGTH || self.shared_samplers < MIN_HEAP_LENGTH {
            return Err(HEAPS_OVER_LIMITS);
        }
        let texture_set =
            BindingPolicy::TEXTURE_SET_DESCRIPTORS.saturating_add(declared.texture_array_elements);
        let image_set =
            BindingPolicy::IMAGE_SET_DESCRIPTORS.saturating_add(declared.image_array_elements);
        // A fragment stage's color outputs count against the stage's resources too.
        let resources = share(
            self.resources,
            (texture_set.saturating_add(image_set))
                .saturating_add(self.shared_textures)
                .saturating_add(crate::capture::COLOR_TARGETS as u32),
            declared.texture_heaps + declared.storage_heaps,
            crate::texture::TEXTURE_POOL_INDICES,
        )?;
        Ok(HeapLengths {
            shared_textures: self.shared_textures,
            other_textures: share(
                self.sampled_images,
                texture_set.saturating_add(self.shared_textures),
                declared.texture_heaps,
                crate::texture::TEXTURE_POOL_INDICES,
            )?
            .min(resources),
            shared_samplers: self.shared_samplers,
            other_samplers: share(
                self.samplers,
                texture_set.saturating_add(self.shared_samplers),
                declared.sampler_heaps,
                self.sampler_indices(),
            )?,
            storage_images: share(
                self.storage_images,
                image_set,
                declared.storage_heaps,
                crate::texture::TEXTURE_POOL_INDICES,
            )?
            .min(resources),
        })
    }
}
/// The length of a shared heap within `limit`: as many elements as a handle's index field names
/// (`indices`) where the limit allows, and otherwise half of what the limit leaves beside the
/// texture set's scalar bindings.
fn shared_length(limit: u32, indices: u32) -> u32 {
    (limit.saturating_sub(crate::BindingPolicy::TEXTURE_SET_DESCRIPTORS) / 2).min(indices)
}
/// The fewest elements a pool heap declares: an array of one is a scalar binding.
const MIN_HEAP_LENGTH: u32 = 2;
const HEAPS_OVER_LIMITS: crate::spirv::ShaderError =
    crate::spirv::ShaderError::Limit("pool heaps within the device's descriptor limits");
/// The elements each of `heaps` heaps takes of what `limit` leaves beside `declared` other
/// descriptors, up to the `indices` a handle's index field names.
fn share(
    limit: u32,
    declared: u32,
    heaps: u32,
    indices: u32,
) -> Result<u32, crate::spirv::ShaderError> {
    let length = (limit.saturating_sub(declared) / heaps.max(1)).min(indices);
    if heaps > 0 && length < MIN_HEAP_LENGTH {
        return Err(HEAPS_OVER_LIMITS);
    }
    Ok(length)
}

/// The kind of descriptor a pool heap holds, each counted against its own limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeapKind {
    /// Sampled images and uniform texel buffers.
    Textures,
    Samplers,
    /// Storage images and storage texel buffers.
    StorageImages,
}

/// What a program in the block form declares in its layout beside its shared pool heaps and the
/// scalar bindings of its texture and image sets, over every stage.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DeclaredHeaps {
    /// Texture heaps other than the shared one.
    pub(crate) texture_heaps: u32,
    /// Sampler heaps other than the shared one.
    pub(crate) sampler_heaps: u32,
    pub(crate) storage_heaps: u32,
    /// The elements of the texture arrays that are no pool heap, which count against the
    /// sampled image and the sampler limits.
    pub(crate) texture_array_elements: u32,
    /// The elements of the storage image arrays that are no pool heap.
    pub(crate) image_array_elements: u32,
}
impl DeclaredHeaps {
    /// Counts a pool heap of `kind` in set `set`.
    pub(crate) fn add_heap(&mut self, kind: HeapKind, set: u32) {
        match kind {
            HeapKind::Textures | HeapKind::Samplers if is_shared_heap_set(set) => {}
            HeapKind::Textures => self.texture_heaps += 1,
            HeapKind::Samplers => self.sampler_heaps += 1,
            HeapKind::StorageImages => self.storage_heaps += 1,
        }
    }
}
impl std::ops::Add for DeclaredHeaps {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            texture_heaps: self.texture_heaps + other.texture_heaps,
            sampler_heaps: self.sampler_heaps + other.sampler_heaps,
            storage_heaps: self.storage_heaps + other.storage_heaps,
            texture_array_elements: self
                .texture_array_elements
                .saturating_add(other.texture_array_elements),
            image_array_elements: self
                .image_array_elements
                .saturating_add(other.image_array_elements),
        }
    }
}

/// The elements each pool heap of one program declares.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeapLengths {
    shared_textures: u32,
    other_textures: u32,
    shared_samplers: u32,
    other_samplers: u32,
    storage_images: u32,
}
impl HeapLengths {
    /// The elements of a pool heap of `kind` in set `set`.
    pub(crate) fn length(self, kind: HeapKind, set: u32) -> u32 {
        match (kind, is_shared_heap_set(set)) {
            (HeapKind::Textures, true) => self.shared_textures,
            (HeapKind::Textures, false) => self.other_textures,
            (HeapKind::Samplers, true) => self.shared_samplers,
            (HeapKind::Samplers, false) => self.other_samplers,
            (HeapKind::StorageImages, _) => self.storage_images,
        }
    }
}

/// The set of the heap of plain 2D textures: not arrayed, multisampled or compared.
pub const TEXTURE_HEAP_SET: u32 = 0;
/// The set of the heap of samplers that sample without a depth comparison.
pub const SAMPLER_HEAP_SET: u32 = 1;
/// The set every program in the block form declares for the pool heap of sampled textures of
/// `shape` (of samplers where it is none) that compare (`comparison`), when its class has one.
pub(crate) fn shared_heap_set(shape: Option<crate::TextureShape>, comparison: bool) -> Option<u32> {
    match shape {
        None => (!comparison).then_some(SAMPLER_HEAP_SET),
        Some(shape) => (shape
            == crate::TextureShape {
                dimension: rspirv::spirv::Dim::Dim2D,
                array: false,
                multisample: false,
                shadow: false,
            })
        .then_some(TEXTURE_HEAP_SET),
    }
}

/// Whether pool heap set `set` is one every program in the block form declares.
pub(crate) fn is_shared_heap_set(set: u32) -> bool {
    set == TEXTURE_HEAP_SET || set == SAMPLER_HEAP_SET
}

/// What one 8-byte word of a stage block holds.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockWord {
    /// The device address of constant bank `slot`'s bytes: a root table for slots in
    /// [`crate::ROOT_TABLE_BANKS`]. A bank with a [`BlockWord::ComputedBank`] word is read here
    /// only at fixed offsets.
    Bank(u8),
    /// The device address of the bytes of constant bank `slot` that loads at computed offsets
    /// read outside the bank's update window.
    ComputedBank(u8),
    /// The device address of the update window of bank `slot`: a copy of the bytes that uniform
    /// updates wrote and the bank's memory does not hold yet.
    UpdateWindow(u8),
    /// The 16-byte vectors of bank `slot` its update window holds: the first in the low half
    /// and their number in the high half, zero for no window.
    UpdateWindowRange(u8),
    /// The device address of the base of the storage buffer at index `n` of the stage's
    /// storage buffers.
    Storage(u8),
    /// The device address of the indirect draw's parameter words.
    DrawParameters,
    /// Word `word` of the stage's handle bank, in the low 32 bits.
    Handle(u32),
}

/// The bytes every program pushes at offset 0. A graphics program's stages and a compute program
/// read the same layout, so bound sets stay compatible across program changes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PushedBlock {
    /// The device address of the draw's or dispatch's support bytes.
    pub support: u64,
    /// The device address of each stage's block, by [`crate::stage_index`]; a compute program
    /// uses the first.
    pub stage: [u64; PUSHED_STAGES],
    pub point_size: u32,
    pub alpha_test_value: u32,
    pub flags: u32,
    /// For a task program run as compute, the task workgroups its draw's payloads and launch
    /// records have room for.
    pub task_groups: u32,
    /// The first [`PUSHED_WORDS`] words of the blocks of the stages [`pushed_words_entry`]
    /// names, which a stage reads here rather than from its block
    /// ([`crate::HostCapabilities::words_from_stage_blocks`] has the exception): an address in
    /// the pushed bytes is one a driver can follow when it builds the pipeline.
    pub words: [[u64; PUSHED_WORDS]; PUSHED_WORD_STAGES],
}
/// The words of a stage's block that [`PushedBlock::words`] also holds.
pub const PUSHED_WORDS: usize = 8;
/// The stages [`PushedBlock::words`] has an entry for.
pub(crate) const PUSHED_WORD_STAGES: usize = 3;
/// The entry of [`PushedBlock::words`] for the stage with index `stage`
/// ([`crate::stage_index`]): the vertex, task and compute stages, the fragment stage, and the
/// tessellation evaluation and mesh stages. The geometry and tessellation control stages have
/// none; the pushed bytes of a device have room for three.
pub const fn pushed_words_entry(stage: usize) -> Option<usize> {
    match stage {
        0 => Some(0),
        1 => Some(1),
        4 => Some(2),
        _ => None,
    }
}
/// The alignment of the address in a bank word. A stage states it on the loads of a bank's
/// constants, which lets a driver place them with the pushed bytes.
pub const BANK_ALIGNMENT: u32 = 64;
impl PushedBlock {
    /// The pushed bytes.
    pub fn bytes(&self) -> [u8; PUSHED_BLOCK_BYTES as usize] {
        let mut bytes = [0; PUSHED_BLOCK_BYTES as usize];
        bytes[..8].copy_from_slice(&self.support.to_le_bytes());
        for (stage, address) in self.stage.iter().enumerate() {
            let at = STAGE_OFFSET as usize + stage * 8;
            bytes[at..at + 8].copy_from_slice(&address.to_le_bytes());
        }
        for (at, word) in [
            (POINT_SIZE_OFFSET, self.point_size),
            (ALPHA_TEST_VALUE_OFFSET, self.alpha_test_value),
            (FLAGS_OFFSET, self.flags),
            (TASK_GROUPS_OFFSET, self.task_groups),
        ] {
            let at = at as usize;
            bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        for (word, value) in self.words.iter().flatten().enumerate() {
            let at = WORDS_OFFSET as usize + word * 8;
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}
/// A 32-bit value of [`PushedBlock`] that the block form reads where the descriptor form takes
/// a constant from the graphics state, so a change of the value needs no other translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushedValue {
    /// [`PushedBlock::point_size`]: the bits of the point size the stage that sets it starts
    /// with.
    PointSize,
    /// [`PushedBlock::alpha_test_value`]: the bits of the value the alpha test compares with.
    AlphaTestValue,
    /// [`PushedBlock::flags`].
    Flags,
    /// [`PushedBlock::task_groups`].
    TaskGroups,
}
impl PushedValue {
    /// The value's member of the pushed block.
    pub(crate) fn member(self) -> u32 {
        match self {
            Self::PointSize => 2,
            Self::AlphaTestValue => 3,
            Self::Flags => 4,
            Self::TaskGroups => 5,
        }
    }
}
/// The [`PushedBlock::flags`] bit that halves the primitive id a stage reads: the draw's quads
/// are drawn as pairs of triangles and no geometry stage sees them.
pub const HALVE_PRIMITIVE_ID: u32 = 1;

/// The stage addresses of [`PushedBlock`].
pub const PUSHED_STAGES: usize = 5;
/// The entry of [`PushedBlock::stage`] that holds the address of a task draw's payloads when
/// its task program runs as compute ([`crate::TaskStage::Compute`]), for that program and for
/// the mesh draw: the geometry stage's entry, which neither has.
pub const TASK_PAYLOADS_ENTRY: usize = 2;
/// The size of [`PushedBlock`].
pub const PUSHED_BLOCK_BYTES: u32 = 256;
pub(crate) const SUPPORT_OFFSET: u32 = std::mem::offset_of!(PushedBlock, support) as u32;
pub(crate) const STAGE_OFFSET: u32 = std::mem::offset_of!(PushedBlock, stage) as u32;
pub(crate) const POINT_SIZE_OFFSET: u32 = std::mem::offset_of!(PushedBlock, point_size) as u32;
pub(crate) const ALPHA_TEST_VALUE_OFFSET: u32 =
    std::mem::offset_of!(PushedBlock, alpha_test_value) as u32;
pub(crate) const FLAGS_OFFSET: u32 = std::mem::offset_of!(PushedBlock, flags) as u32;
pub(crate) const TASK_GROUPS_OFFSET: u32 = std::mem::offset_of!(PushedBlock, task_groups) as u32;
pub(crate) const WORDS_OFFSET: u32 = std::mem::offset_of!(PushedBlock, words) as u32;
const _: () = assert!(size_of::<PushedBlock>() == PUSHED_BLOCK_BYTES as usize);

/// The words of a bank read at computed offsets, in block order: [`BlockWord::ComputedBank`],
/// [`BlockWord::UpdateWindow`] and [`BlockWord::UpdateWindowRange`].
pub const COMPUTED_BANK_WORDS: usize = 3;
/// The bytes of a vector of [`BlockWord::UpdateWindowRange`].
pub const WINDOW_VECTOR_BYTES: u64 = 16;
/// The value of a [`BlockWord::UpdateWindowRange`] word.
pub fn window_range(first: u32, vectors: u32) -> u64 {
    u64::from(first) | u64::from(vectors) << 32
}

/// The bytes of one stage block word.
pub const BLOCK_WORD_BYTES: u32 = 8;

/// The buffer form of one stage's translation, with the constant bank its handles are in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum StageBuffers {
    #[default]
    Descriptors,
    Blocks {
        handle_bank: Option<u8>,
        /// [`PoolHeaps::forced_anisotropy`].
        forced_anisotropy: bool,
    },
}
impl StageBuffers {
    pub(crate) fn of(options: crate::CompileOptions) -> Self {
        match options.buffers {
            BufferForm::Descriptors => Self::Descriptors,
            BufferForm::Blocks(heaps) => Self::Blocks {
                handle_bank: options.pool_handles,
                forced_anisotropy: heaps.forced_anisotropy(),
            },
        }
    }
    /// Whether the stage selects its textures and samplers from pool heaps by its handles.
    pub(crate) fn uses_pool_heaps(self) -> bool {
        matches!(self, Self::Blocks { .. })
    }
}
