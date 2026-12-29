use super::{
    Binding, BindingAllocator, ROOT_TABLE_BANKS, ResourceError, Stage, TextureKey, TextureShape,
};
use rspirv::spirv::{Dim, ImageFormat};
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureOperation {
    Sample,
    /// Scalar sampling with a comparison reference.
    ComparisonSample,
    QuerySamples,
    QuerySize,
    ImageLoad,
    ImageStore,
    ImageAtomic,
}
impl TextureOperation {
    fn image(self) -> bool {
        matches!(self, Self::ImageLoad | Self::ImageStore | Self::ImageAtomic)
    }
    fn write(self) -> bool {
        matches!(self, Self::ImageStore | Self::ImageAtomic)
    }
    fn query(self) -> bool {
        matches!(self, Self::QuerySamples | Self::QuerySize)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureRequest {
    pub key: TextureKey,
    pub operation: TextureOperation,
    /// None represents a separate sampler, which has no texture dimensions.
    pub shape: Option<TextureShape>,
    pub format: ImageFormat,
    pub array_length: u32,
    pub separate: bool,
    pub integer_coordinates: bool,
    pub queries_coordinate_normalization: bool,
    pub coherent: bool,
    /// A sampler for instructions that compare with a depth reference. In the block form such
    /// samplers take a pool heap of their own, apart from the plain samplers' shared one.
    pub comparison: bool,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureUsage {
    /// Sample/gather lowering consumes the guest coordinate-normalization bit.
    /// Older serialized metadata lacked this provenance: validate conservatively.
    #[serde(default = "legacy_coordinate_normalization")]
    pub queries_coordinate_normalization: bool,
    pub resolution_scale_unsupported: bool,
    pub needs_scale_value: bool,
    pub image_store: bool,
    pub image_load: bool,
    pub image_atomic: bool,
    pub coherent: bool,
    /// A size, level or sample-count query uses the binding. Queries state no
    /// shape: they are translated with the texture state's shape.
    #[serde(default)]
    pub texture_query: bool,
    /// A sample or gather carries a comparison reference.
    pub comparison: bool,
}
fn legacy_coordinate_normalization() -> bool {
    true
}
impl TextureUsage {
    fn merge(&mut self, other: Self) {
        self.queries_coordinate_normalization |= other.queries_coordinate_normalization;
        self.resolution_scale_unsupported |= other.resolution_scale_unsupported;
        self.needs_scale_value |= other.needs_scale_value;
        self.image_store |= other.image_store;
        self.image_load |= other.image_load;
        self.image_atomic |= other.image_atomic;
        self.coherent |= other.coherent;
        self.texture_query |= other.texture_query;
    }
}

/// A constant buffer word that holds a texture or sampler handle.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandleWord {
    pub slot: u8,
    pub word: u32,
}

/// The handle whose low bits select an element of a texture pool heap: a sampled image, storage
/// image or texel buffer.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolTextureHandle {
    Immediate(u32),
    Word(HandleWord),
    /// The OR of two words: the handles of a texture and of a separate sampler.
    Combined([HandleWord; 2]),
}
impl PoolTextureHandle {
    /// The constant buffer words the handle is read from.
    pub fn words(&self) -> &[HandleWord] {
        match self {
            Self::Immediate(_) => &[],
            Self::Word(word) => std::slice::from_ref(word),
            Self::Combined(words) => words,
        }
    }
}

/// Every handle used with a texture pool heap by this stage. A computed handle can select any
/// slot.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct PoolTextureReads {
    pub binding: Binding,
    pub handles: Option<Vec<PoolTextureHandle>>,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureDescriptor {
    pub binding: Binding,
    pub shape: Option<TextureShape>,
    pub format: ImageFormat,
    pub key: TextureKey,
    pub array_length: u32,
    pub separate: bool,
    pub usage: TextureUsage,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferDescriptor {
    pub binding: Binding,
    pub slot: u8,
    pub constant_buffer_slot: u8,
    pub constant_buffer_offset: u16,
    pub write: bool,
    /// The reads of a constant buffer; none for a storage buffer.
    pub reads: BankReads,
}
/// The reads a stage makes of one constant bank.
#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash,
)]
pub struct BankReads {
    /// One past the last byte read at a fixed offset.
    pub known_extent: u32,
    /// A read computes its offset.
    pub computed: bool,
}
impl BankReads {
    /// One past the last byte read; none when a read computes its offset.
    pub fn extent(self) -> Option<u32> {
        (!self.computed).then_some(self.known_extent)
    }
}
/// A storage buffer a program only loads from, through the address it computes from the
/// buffer's address at `constant_buffer_offset` words of constant bank `constant_buffer_slot`.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageAddress {
    pub constant_buffer_slot: u8,
    pub constant_buffer_offset: u16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryAllocation {
    pub id: u32,
    pub words: u32,
}

/// Resources supplied by the graphics-to-compute caller rather than guest descriptors.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeneratedResourceRole {
    TransformFeedback(u8),
    VertexInfo,
    VertexOutput,
    GeometryVertexOutput,
    GeometryIndexOutput,
    Index,
    Topology,
    Attribute(u8),
}

impl GeneratedResourceRole {
    /// Generated slots precede every guest stage range.
    pub fn binding(self, feedback_emulated: bool) -> Binding {
        let storage_base = if feedback_emulated { 4 } else { 0 };
        match self {
            GeneratedResourceRole::TransformFeedback(buffer) => Binding {
                set: 1,
                binding: u32::from(buffer),
            },
            GeneratedResourceRole::VertexInfo => Binding { set: 0, binding: 1 },
            GeneratedResourceRole::VertexOutput => Binding {
                set: 1,
                binding: storage_base,
            },
            GeneratedResourceRole::GeometryVertexOutput => Binding {
                set: 1,
                binding: storage_base + 1,
            },
            GeneratedResourceRole::GeometryIndexOutput => Binding {
                set: 1,
                binding: storage_base + 2,
            },
            GeneratedResourceRole::Index => Binding { set: 2, binding: 0 },
            GeneratedResourceRole::Topology => Binding { set: 2, binding: 1 },
            GeneratedResourceRole::Attribute(location) => Binding {
                set: 2,
                binding: 2 + u32::from(location),
            },
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneratedResource {
    pub role: GeneratedResourceRole,
    pub binding: Binding,
    pub write: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TextureIdentity {
    key: TextureKey,
    array_length: u32,
    separate: bool,
    shape: Option<TextureShape>,
    format: ImageFormat,
    comparison: bool,
}
struct TextureRecord {
    descriptor: TextureDescriptor,
    numeric_format: ImageFormat,
}
#[derive(Default)]
struct TextureRecords {
    indices: HashMap<TextureIdentity, usize>,
    entries: Vec<TextureRecord>,
}
impl TextureRecords {
    fn descriptors(&self, arrays: bool) -> Vec<TextureDescriptor> {
        self.entries
            .iter()
            .filter(|entry| entry.descriptor.array_length <= 1)
            .chain(
                self.entries
                    .iter()
                    .filter(|entry| arrays && entry.descriptor.array_length > 1),
            )
            .map(|entry| entry.descriptor)
            .collect()
    }
}

/// Per-stage declarations and consumer metadata. The caller supplies the
/// complete group's allocator; registration never reaches a live GPU service.
pub(crate) struct ResourceRegistry {
    stage: Stage,
    feedback_emulated: bool,
    as_compute: bool,
    /// Bindings by constant bank, guest banks and root tables.
    constant_buffers: [Option<Binding>; ROOT_TABLE_BANKS.end as usize],
    used_constant_buffers: BTreeSet<u32>,
    bank_reads: [BankReads; ROOT_TABLE_BANKS.end as usize],
    pub(super) packed_buffer_words: std::ops::Range<u32>,
    storage_buffers: Vec<BufferDescriptor>,
    storage_addresses: Vec<StorageAddress>,
    /// An address access reaches memory through an address no storage buffer bounds.
    unbound_addresses: bool,
    pub(super) pool_texture_reads: Vec<PoolTextureReads>,
    pub(super) non_buffer_fetches: Vec<TextureKey>,
    textures: TextureRecords,
    images: TextureRecords,
    local_memories: Vec<MemoryAllocation>,
    generated: Vec<GeneratedResource>,
    generated_attribute_formats: [ImageFormat; 32],
    buffers: crate::blocks::StageBuffers,
    /// The words of the handle bank the stage reads at fixed offsets, in the block form.
    handle_words: BTreeSet<u32>,
}
impl ResourceRegistry {
    pub(crate) fn new(stage: Stage, feedback_emulated: bool, as_compute: bool) -> Self {
        Self {
            stage,
            feedback_emulated,
            as_compute,
            constant_buffers: [None; ROOT_TABLE_BANKS.end as usize],
            used_constant_buffers: BTreeSet::new(),
            bank_reads: [BankReads::default(); ROOT_TABLE_BANKS.end as usize],
            packed_buffer_words: 0..0,
            storage_buffers: Vec::new(),
            storage_addresses: Vec::new(),
            unbound_addresses: false,
            pool_texture_reads: Vec::new(),
            non_buffer_fetches: Vec::new(),
            textures: TextureRecords::default(),
            images: TextureRecords::default(),
            local_memories: Vec::new(),
            generated: Vec::new(),
            generated_attribute_formats: [ImageFormat::Unknown; 32],
            buffers: crate::blocks::StageBuffers::Descriptors,
            handle_words: BTreeSet::new(),
        }
    }
    /// The registry of a stage translated in `buffers`.
    pub(crate) fn with_buffers(mut self, buffers: crate::blocks::StageBuffers) -> Self {
        self.buffers = buffers;
        self
    }
    pub(crate) fn buffers(&self) -> crate::blocks::StageBuffers {
        self.buffers
    }
    /// Refuses resources the block form has no word for: the buffers a caller supplies for
    /// vertex shading as compute and emulated stream output.
    pub(crate) fn check_buffer_form(&self) -> Result<(), crate::spirv::ShaderError> {
        if self.buffers != crate::blocks::StageBuffers::Descriptors && !self.generated.is_empty() {
            return Err(crate::spirv::ShaderError::UnsupportedState(
                "generated resources in the block form",
            ));
        }
        Ok(())
    }
    /// The words of the stage's block in the block form, in the order the emitter loads them:
    /// each bank in slot order, each storage buffer, each handle word, then the three words of
    /// each bank read at computed offsets, except root tables and an indirect draw's parameters,
    /// which no uniform update writes. A handle bank the stage reads only at fixed offsets has a
    /// word per handle in place of its bank word.
    pub(crate) fn block_words(&self) -> Vec<crate::blocks::BlockWord> {
        use crate::blocks::{BlockWord, StageBuffers};
        let StageBuffers::Blocks { handle_bank, .. } = self.buffers else {
            return Vec::new();
        };
        let handles_as_words =
            handle_bank.is_some_and(|slot| !self.bank_reads[usize::from(slot)].computed);
        let mut words = Vec::new();
        for descriptor in self.constant_buffer_descriptors() {
            if handles_as_words && Some(descriptor.slot) == handle_bank {
                continue;
            }
            words.push(match descriptor.slot {
                crate::spirv::INDIRECT_DRAW_PARAMETERS_SLOT => BlockWord::DrawParameters,
                slot => BlockWord::Bank(slot),
            });
        }
        words.extend((0..self.storage_buffers.len() as u8).map(BlockWord::Storage));
        if handles_as_words {
            words.extend(self.handle_words.iter().copied().map(BlockWord::Handle));
        }
        for descriptor in self.constant_buffer_descriptors() {
            let slot = descriptor.slot;
            if descriptor.reads.computed
                && slot != crate::spirv::INDIRECT_DRAW_PARAMETERS_SLOT
                && !ROOT_TABLE_BANKS.contains(&u32::from(slot))
            {
                words.extend([
                    BlockWord::ComputedBank(slot),
                    BlockWord::UpdateWindow(slot),
                    BlockWord::UpdateWindowRange(slot),
                ]);
            }
        }
        words
    }
    pub(super) fn record_non_buffer_fetch(&mut self, key: TextureKey) {
        if !self.non_buffer_fetches.contains(&key) {
            self.non_buffer_fetches.push(key);
        }
    }
    pub(super) fn record_pool_read(&mut self, binding: Binding, handle: Option<PoolTextureHandle>) {
        if let Some(reads) = self
            .pool_texture_reads
            .iter_mut()
            .find(|r| r.binding == binding)
        {
            match (&mut reads.handles, handle) {
                (Some(handles), Some(handle)) if !handles.contains(&handle) => handles.push(handle),
                (_, None) => reads.handles = None,
                _ => {}
            }
        } else {
            self.pool_texture_reads.push(PoolTextureReads {
                binding,
                handles: handle.map(|h| vec![h]),
            });
        }
    }
    pub(crate) fn generated_resource(
        &mut self,
        role: GeneratedResourceRole,
        write: bool,
    ) -> Binding {
        if let Some(resource) = self
            .generated
            .iter_mut()
            .find(|resource| resource.role == role)
        {
            resource.write |= write;
            return resource.binding;
        }
        let binding = role.binding(self.feedback_emulated);
        self.generated.push(GeneratedResource {
            role,
            binding,
            write,
        });
        binding
    }
    pub(crate) fn generated_resources(&self) -> &[GeneratedResource] {
        &self.generated
    }
    pub(crate) fn set_generated_attribute_format(&mut self, location: u8, format: ImageFormat) {
        self.generated_attribute_formats[usize::from(location)] = format;
    }
    /// The sampled scalar matches the view even when the SPIR-V image format
    /// is unknown for a sampled texture or a formatless storage access.
    pub(crate) fn texture_numeric_format(&self, binding: Binding) -> Option<ImageFormat> {
        if let Some(record) = self
            .textures
            .entries
            .iter()
            .chain(&self.images.entries)
            .find(|record| record.descriptor.binding == binding)
        {
            return Some(record.numeric_format);
        }
        self.generated.iter().find_map(|resource| {
            (resource.binding == binding).then(|| match resource.role {
                GeneratedResourceRole::Index | GeneratedResourceRole::Topology => {
                    ImageFormat::R32ui
                }
                GeneratedResourceRole::Attribute(location) => {
                    self.generated_attribute_formats[usize::from(location)]
                }
                _ => ImageFormat::Unknown,
            })
        })
    }
    pub(crate) fn constant_buffer(
        &mut self,
        allocator: &mut BindingAllocator,
        slot: u32,
    ) -> Result<Binding, ResourceError> {
        self.readable_bank(slot)?;
        let entry = &mut self.constant_buffers[slot as usize];
        if let Some(binding) = entry {
            return Ok(*binding);
        }
        let binding = allocator.constant_buffer(self.stage, slot, self.as_compute)?;
        *entry = Some(binding);
        Ok(binding)
    }

    pub(crate) fn indirect_draw_parameters(
        &mut self,
        allocator: &BindingAllocator,
    ) -> Result<(), ResourceError> {
        let binding = allocator.indirect_draw_parameters(self.stage, self.as_compute)?;
        self.constant_buffers[crate::spirv::INDIRECT_DRAW_PARAMETERS_SLOT as usize] = Some(binding);
        self.use_constant_buffer(binding.binding);
        Ok(())
    }
    pub(crate) fn reads_indirect_draw_parameters(&self) -> bool {
        self.constant_buffers[crate::spirv::INDIRECT_DRAW_PARAMETERS_SLOT as usize].is_some()
    }
    /// Register constant buffers read by operation sources only, emitted loads before operands,
    /// in the order emission and legalization use them. Translation calls
    /// `register_graph_constant_buffers`, which also covers phi sources and branch conditions.
    pub(crate) fn register_constant_buffers<'a>(
        &mut self,
        allocator: &mut BindingAllocator,
        operations: impl IntoIterator<Item = &'a super::ir::Operation>,
    ) -> Result<(), ResourceError> {
        use super::ir::{Opcode, Value};
        let operations: Vec<_> = operations.into_iter().collect();
        for operation in &operations {
            if let Opcode::LoadConstantBuffer { slot } = operation.opcode {
                let word = match operation.sources.first() {
                    Some(&Value::Constant(word)) => Some(word),
                    _ => None,
                };
                self.read_constant(allocator, slot, word)?;
            }
        }
        for operation in operations {
            for source in &operation.sources {
                if let Value::ConstantBuffer { slot, word } = *source {
                    self.read_constant(allocator, slot, Some(word))?;
                }
            }
        }
        Ok(())
    }

    /// Register every constant buffer a translated program reads: operation sources, then
    /// phi incoming values and branch conditions. Copy propagation can leave a constant-buffer
    /// operand only in a phi or a condition. Each phi source becomes a copy in its predecessor,
    /// which declares the buffer. Conditions are scanned to keep registration consistent with the
    /// validator, which checks conditions as uses, although guest code cannot produce a
    /// constant-buffer condition.
    pub(crate) fn register_graph_constant_buffers(
        &mut self,
        allocator: &mut BindingAllocator,
        graphs: &[super::ssa::SsaGraph],
    ) -> Result<(), ResourceError> {
        use super::{cfg::Terminator, ir::Value};
        self.register_constant_buffers(
            allocator,
            graphs
                .iter()
                .flat_map(|graph| &graph.graph.blocks)
                .flat_map(|block| &block.operations),
        )?;
        let phi_sources = graphs
            .iter()
            .flat_map(|graph| graph.phis.iter().flatten())
            .flat_map(|phi| phi.incoming.iter().map(|&(_, value)| value));
        let conditions = graphs
            .iter()
            .flat_map(|graph| &graph.graph.blocks)
            .filter_map(|block| match block.terminator {
                Terminator::Branch { condition, .. } => Some(condition),
                _ => None,
            });
        for value in phi_sources.chain(conditions) {
            if let Value::ConstantBuffer { slot, word } = value {
                self.read_constant(allocator, slot, Some(word))?;
            }
        }
        Ok(())
    }
    /// Registers a read of bank `slot` at word `word`, none for a computed word.
    pub(crate) fn read_constant(
        &mut self,
        allocator: &mut BindingAllocator,
        slot: u8,
        word: Option<u32>,
    ) -> Result<(), ResourceError> {
        let binding = self.constant_buffer(allocator, u32::from(slot))?;
        self.use_constant_buffer(binding.binding);
        if let (crate::blocks::StageBuffers::Blocks { handle_bank, .. }, Some(word)) =
            (self.buffers, word)
            && handle_bank == Some(slot)
        {
            self.handle_words.insert(word);
        }
        let reads = &mut self.bank_reads[usize::from(slot)];
        match word {
            Some(word) => {
                let end = word.saturating_add(1).saturating_mul(4);
                reads.known_extent = reads.known_extent.max(end);
            }
            None => reads.computed = true,
        }
        Ok(())
    }
    /// Marks a bank used; its reads record their extent in `read_constant`.
    fn use_constant_buffer(&mut self, binding: u32) {
        self.used_constant_buffers.insert(binding);
    }
    pub(crate) fn constant_buffer_descriptors(&self) -> Vec<BufferDescriptor> {
        self.constant_buffers
            .iter()
            .enumerate()
            .filter_map(|(slot, binding)| {
                let binding = (*binding)?;
                let reads = self.bank_reads[slot];
                self.used_constant_buffers
                    .contains(&binding.binding)
                    .then_some(BufferDescriptor {
                        binding,
                        slot: slot as u8,
                        constant_buffer_slot: 0,
                        constant_buffer_offset: 0,
                        write: false,
                        reads,
                    })
            })
            .collect()
    }

    pub(crate) fn storage_buffer(
        &mut self,
        allocator: &mut BindingAllocator,
        slot: i32,
        offset: i32,
        write: bool,
    ) -> Result<Option<Binding>, ResourceError> {
        // Storage descriptors are keyed by the encoded 8-bit slot and 16-bit offset fields.
        let slot = slot as u8;
        let offset = offset as u16;
        if let Some(descriptor) = self.storage_buffers.iter_mut().find(|descriptor| {
            descriptor.constant_buffer_slot == slot && descriptor.constant_buffer_offset == offset
        }) {
            descriptor.write |= write;
            return Ok(Some(descriptor.binding));
        }
        if self.storage_buffers.len() == 16 {
            return Ok(None);
        }
        let index = self.storage_buffers.len() as u8;
        let binding = allocator.storage_buffer(
            self.stage,
            u32::from(index),
            self.feedback_emulated,
            self.as_compute,
        )?;
        self.storage_buffers.push(BufferDescriptor {
            binding,
            slot: index,
            constant_buffer_slot: slot,
            constant_buffer_offset: offset,
            write,
            reads: BankReads::default(),
        });
        Ok(Some(binding))
    }
    pub(crate) fn storage_buffer_descriptors(&self) -> &[BufferDescriptor] {
        &self.storage_buffers
    }
    /// Records that the program loads from the storage buffer whose address is at `offset`
    /// words of constant bank `slot` through the addresses it computes.
    pub(crate) fn storage_address(&mut self, slot: u8, offset: u32) {
        let address = StorageAddress {
            constant_buffer_slot: slot,
            constant_buffer_offset: offset as u16,
        };
        if !self.storage_addresses.contains(&address) {
            self.storage_addresses.push(address);
        }
    }
    pub(crate) fn storage_addresses(&self) -> &[StorageAddress] {
        &self.storage_addresses
    }
    /// Records that an address access reaches memory through an address no storage buffer
    /// bounds.
    pub(crate) fn unbound_address(&mut self) {
        self.unbound_addresses = true;
    }
    pub(crate) fn has_unbound_addresses(&self) -> bool {
        self.unbound_addresses
    }

    /// What the stage declares beside the shared pool heaps and the scalar bindings of its
    /// texture and image sets.
    pub(crate) fn declared_heaps(&self) -> crate::blocks::DeclaredHeaps {
        let mut declared = crate::blocks::DeclaredHeaps::default();
        let textures = self
            .textures
            .entries
            .iter()
            .map(|entry| (false, &entry.descriptor));
        let images = self
            .images
            .entries
            .iter()
            .map(|entry| (true, &entry.descriptor));
        for (image, descriptor) in textures.chain(images) {
            if descriptor.array_length < 2 {
                continue;
            }
            let elements = match pool_heap_kind(image, descriptor) {
                Some(kind) => {
                    declared.add_heap(kind, descriptor.binding.set);
                    continue;
                }
                None if image => &mut declared.image_array_elements,
                None => &mut declared.texture_array_elements,
            };
            *elements = elements.saturating_add(descriptor.array_length);
        }
        declared
    }
    /// Gives the stage's pool heaps `lengths`, once the stage registers no more resources.
    pub(crate) fn apply_heap_lengths(&mut self, lengths: crate::blocks::HeapLengths) {
        let textures = self
            .textures
            .entries
            .iter_mut()
            .map(|entry| (false, &mut entry.descriptor));
        let images = self
            .images
            .entries
            .iter_mut()
            .map(|entry| (true, &mut entry.descriptor));
        for (image, descriptor) in textures.chain(images) {
            if let Some(kind) = pool_heap_kind(image, descriptor) {
                descriptor.array_length = lengths.length(kind, descriptor.binding.set);
            }
        }
    }
    pub(crate) fn texture_descriptors(&self, arrays: bool) -> Vec<TextureDescriptor> {
        self.textures.descriptors(arrays)
    }
    pub(crate) fn texture_declarations(&self, arrays: bool) -> Vec<TextureDescriptor> {
        let mut descriptors = self.texture_descriptors(arrays);
        descriptors.extend(
            self.generated
                .iter()
                .filter(|resource| {
                    matches!(
                        resource.role,
                        GeneratedResourceRole::Index
                            | GeneratedResourceRole::Topology
                            | GeneratedResourceRole::Attribute(_)
                    )
                })
                .map(|resource| TextureDescriptor {
                    binding: resource.binding,
                    shape: Some(TextureShape {
                        dimension: Dim::DimBuffer,
                        array: false,
                        multisample: false,
                        shadow: false,
                    }),
                    format: ImageFormat::Unknown,
                    key: TextureKey {
                        constant_buffer_slot: 0,
                        handle: 0,
                    },
                    array_length: 1,
                    separate: false,
                    usage: TextureUsage::default(),
                }),
        );
        descriptors
    }
    pub(crate) fn image_descriptors(&self, arrays: bool) -> Vec<TextureDescriptor> {
        self.images.descriptors(arrays)
    }

    /// Rejects a bank the stage cannot read. Root tables are 3D class
    /// state, which compute dispatches lack.
    fn readable_bank(&self, slot: u32) -> Result<(), ResourceError> {
        let root_table = ROOT_TABLE_BANKS.contains(&slot);
        if !crate::readable_constant_bank(slot) || (root_table && self.stage == Stage::Compute) {
            return Err(ResourceError::InvalidConstantBuffer(slot));
        }
        Ok(())
    }

    pub(crate) fn texture(
        &mut self,
        capture: &dyn super::queries::ResourceQueries,
        allocator: &mut BindingAllocator,
        request: TextureRequest,
    ) -> Result<Binding, ResourceError> {
        // A handle in a root table reads 3D class state, as a constant
        // buffer read of the table does.
        if let Ok(slot) = u32::try_from(request.key.constant_buffer_slot)
            && ROOT_TABLE_BANKS.contains(&slot)
        {
            self.readable_bank(slot)?;
        }
        let numeric_format = if request.array_length == 1 {
            let state = capture.texture(request.key)?;
            if request.format == ImageFormat::Unknown {
                state.format
            } else {
                request.format
            }
        } else {
            request.format
        };
        let dimensions = request
            .shape
            .map(TextureShape::dimensions)
            .transpose()?
            .unwrap_or(0);
        let image = request.operation.image();
        let write = request.operation.write();
        let integer_coordinates = image
            || request.integer_coordinates
            || request.operation == TextureOperation::QuerySize;
        let usage = TextureUsage {
            queries_coordinate_normalization: request.queries_coordinate_normalization,
            resolution_scale_unsupported: integer_coordinates
                && !(matches!(self.stage, Stage::Compute | Stage::Vertex | Stage::Fragment)
                    && request.array_length == 1
                    && !write
                    && dimensions == 2),
            needs_scale_value: integer_coordinates,
            image_store: write,
            image_load: request.operation == TextureOperation::ImageLoad,
            image_atomic: request.operation == TextureOperation::ImageAtomic,
            coherent: request.coherent,
            texture_query: request.operation.query(),
            comparison: request.operation == TextureOperation::ComparisonSample,
        };
        let format = if image {
            request.format
        } else {
            ImageFormat::Unknown
        };
        let identity = TextureIdentity {
            key: request.key,
            array_length: request.array_length,
            separate: request.separate,
            shape: request.shape,
            format,
            // Comparison samples of bound depth and color textures and comparison samplers of a
            // pool heap each keep a binding of their own.
            comparison: request.comparison || usage.comparison,
        };
        let buffers = self.buffers;
        let records = if image {
            &mut self.images
        } else {
            &mut self.textures
        };
        let binding = if let Some(&index) = records.indices.get(&identity) {
            let existing = &mut records.entries[index];
            existing.descriptor.usage.merge(usage);
            existing.descriptor.binding
        } else {
            let binding = if request.array_length > 1
                && let Some(set) = array_set(buffers, &request, allocator)
            {
                Binding { set, binding: 0 }
            } else {
                let buffer = request
                    .shape
                    .is_some_and(|shape| shape.dimension == Dim::DimBuffer);
                if image {
                    allocator.image(self.stage, request.array_length, buffer)?
                } else {
                    allocator.texture(self.stage, request.array_length, buffer, self.as_compute)?
                }
            };
            records.indices.insert(identity, records.entries.len());
            records.entries.push(TextureRecord {
                numeric_format,
                descriptor: TextureDescriptor {
                    binding,
                    shape: request.shape,
                    format,
                    key: request.key,
                    array_length: request.array_length,
                    separate: request.separate,
                    usage,
                },
            });
            binding
        };
        Ok(binding)
    }

    /// Finds the texture by binding number alone, without its set, so a texture in another
    /// set at the same binding number (such as an extra-set array at binding 0) also matches.
    pub(crate) fn set_query_usage(
        &mut self,
        binding: u32,
        shape: TextureShape,
    ) -> Result<bool, ResourceError> {
        let Some(entry) = self
            .textures
            .entries
            .iter_mut()
            .find(|entry| entry.descriptor.binding.binding == binding)
        else {
            return Ok(false);
        };
        let dimensions = shape.dimensions()?;
        entry.descriptor.usage.needs_scale_value = true;
        entry.descriptor.usage.resolution_scale_unsupported |=
            !(matches!(self.stage, Stage::Compute | Stage::Vertex | Stage::Fragment)
                && entry.descriptor.array_length == 1
                && dimensions == 2);
        Ok(true)
    }

    pub(crate) fn local_memory(&mut self, bytes: u32, used: bool) -> Option<u32> {
        Self::memory(&mut self.local_memories, bytes, used, 128)
    }
    /// Allocates local memory from the stage's captured size and discovered usage.
    pub(crate) fn register_local_memory(
        &mut self,
        capture: &super::StageCapture,
        usage: &super::Usage,
    ) -> Option<u32> {
        let bytes = match capture.parameters() {
            super::StageParameters::Compute(state) => state.local_memory_bytes,
            super::StageParameters::Graphics { header, .. } => header.local_memory_bytes,
        };
        self.local_memory(bytes, usage.features & super::Usage::LOCAL_MEMORY != 0)
    }
    fn memory(
        memories: &mut Vec<MemoryAllocation>,
        bytes: u32,
        used: bool,
        fallback: u32,
    ) -> Option<u32> {
        if !used {
            return None;
        }
        let id = memories.len() as u32;
        memories.push(MemoryAllocation {
            id,
            words: if bytes == 0 { fallback } else { bytes }.div_ceil(4),
        });
        Some(id)
    }
    pub(crate) fn local_memories(&self) -> &[MemoryAllocation] {
        &self.local_memories
    }
}

/// The kind of pool heap texture (`image` false) or storage image `descriptor` is, if it is one.
fn pool_heap_kind(image: bool, descriptor: &TextureDescriptor) -> Option<crate::blocks::HeapKind> {
    use crate::blocks::HeapKind;
    (descriptor.key == TextureKey::POOL_INDEXED && descriptor.array_length > 1).then_some(
        match (image, descriptor.shape) {
            (true, _) => HeapKind::StorageImages,
            (false, Some(_)) => HeapKind::Textures,
            (false, None) => HeapKind::Samplers,
        },
    )
}

/// The set of array `request` of a stage in `buffers` when the array takes a set of its own: the
/// set its class shares in every program for a sampled pool heap in the block form, the next
/// extra set otherwise.
fn array_set(
    buffers: crate::blocks::StageBuffers,
    request: &TextureRequest,
    allocator: &mut BindingAllocator,
) -> Option<u32> {
    if buffers.uses_pool_heaps()
        && request.key == TextureKey::POOL_INDEXED
        && !request.operation.image()
        && let Some(set) = crate::blocks::shared_heap_set(request.shape, request.comparison)
    {
        return Some(set);
    }
    allocator.extra_set()
}
