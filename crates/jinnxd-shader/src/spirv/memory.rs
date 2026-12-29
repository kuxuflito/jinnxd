use super::super::ir::{AtomicOperation, MemorySpace};
use super::*;
use crate::draw_parameters::{BASE_INSTANCE_WORD, BASE_VERTEX_WORD};

/// The sizes of the memories a stage declares beside the registry's local
/// memories.
#[derive(Default)]
pub(super) struct MemorySizes {
    /// Local memory when the registry declares none.
    pub(super) local_bytes: u32,
    /// The guest's shared memory, of compute workgroups.
    pub(super) shared_bytes: u32,
    /// The fragment exchange of matrix multiply-adds, of compute workgroups.
    pub(super) fragment_exchange_words: u32,
}

impl Emitter {
    pub(super) fn declare_resources(&mut self, registry: &ResourceRegistry, sizes: MemorySizes) {
        if registry.buffers() != crate::blocks::StageBuffers::Descriptors {
            let support_bytes = if self.addresses.is_some() {
                device_address::ADDRESS_SUPPORT_BUFFER_BYTES
            } else {
                SUPPORT_BUFFER_BYTES
            };
            self.declare_blocks(support_bytes);
            self.block_words = registry.block_words();
            for descriptor in registry.constant_buffer_descriptors() {
                self.keep_known_extent(&descriptor);
            }
            self.storage_bindings = registry
                .storage_buffer_descriptors()
                .iter()
                .map(|descriptor| descriptor.binding.binding)
                .collect();
            self.declare_memories(registry, sizes);
            return;
        }
        let vector = self.b.type_vector(self.uint, 4);
        let length = self.constant(4096);
        let array = self.b.type_array(vector, length);
        self.b.decorate(
            array,
            spv::Decoration::ArrayStride,
            [Operand::LiteralBit32(16)],
        );
        let uniform = self.b.type_struct([array]);
        self.b.decorate(uniform, spv::Decoration::Block, []);
        self.b.member_decorate(
            uniform,
            0,
            spv::Decoration::Offset,
            [Operand::LiteralBit32(0)],
        );
        let uniform_ptr = self
            .b
            .type_pointer(None, spv::StorageClass::Uniform, uniform);
        let word_ptr = self
            .b
            .type_pointer(None, spv::StorageClass::Uniform, self.uint);
        for descriptor in registry.constant_buffer_descriptors() {
            let variable = self
                .b
                .variable(uniform_ptr, None, spv::StorageClass::Uniform, None);
            self.binding(variable, descriptor.binding);
            self.constant_buffers.insert(
                descriptor.slot,
                Resource {
                    variable,
                    pointer: word_ptr,
                    storage: spv::StorageClass::Uniform,
                },
            );
        }
        if let Some(descriptor) = registry
            .generated_resources()
            .iter()
            .find(|resource| resource.role == GeneratedResourceRole::VertexInfo)
        {
            let words = VERTEX_INFO_BUFFER_BYTES / 4;
            let length = self.constant(words / 4);
            let array = self.b.type_array(vector, length);
            self.b.decorate(
                array,
                spv::Decoration::ArrayStride,
                [Operand::LiteralBit32(16)],
            );
            let uniform = self.b.type_struct([array]);
            self.b.decorate(uniform, spv::Decoration::Block, []);
            self.b.member_decorate(
                uniform,
                0,
                spv::Decoration::Offset,
                [Operand::LiteralBit32(0)],
            );
            let pointer = self
                .b
                .type_pointer(None, spv::StorageClass::Uniform, uniform);
            let variable = self
                .b
                .variable(pointer, None, spv::StorageClass::Uniform, None);
            self.binding(variable, descriptor.binding);
            self.program_info = Some(Resource {
                variable,
                pointer: word_ptr,
                storage: spv::StorageClass::Uniform,
            });
        }
        let array = self.b.type_runtime_array(self.uint);
        self.b.decorate(
            array,
            spv::Decoration::ArrayStride,
            [Operand::LiteralBit32(4)],
        );
        let storage = self.b.type_struct([array]);
        self.b.decorate(storage, spv::Decoration::Block, []);
        self.b.member_decorate(
            storage,
            0,
            spv::Decoration::Offset,
            [Operand::LiteralBit32(0)],
        );
        let storage_ptr = self
            .b
            .type_pointer(None, spv::StorageClass::StorageBuffer, storage);
        let word_ptr = self
            .b
            .type_pointer(None, spv::StorageClass::StorageBuffer, self.uint);
        for descriptor in registry.storage_buffer_descriptors() {
            let variable =
                self.b
                    .variable(storage_ptr, None, spv::StorageClass::StorageBuffer, None);
            self.binding(variable, descriptor.binding);
            if !descriptor.write {
                self.b.decorate(variable, spv::Decoration::NonWritable, []);
            }
            self.storage_buffers.insert(
                descriptor.binding.binding,
                Resource {
                    variable,
                    pointer: word_ptr,
                    storage: spv::StorageClass::StorageBuffer,
                },
            );
        }
        for descriptor in registry.generated_resources().iter().filter(|resource| {
            matches!(
                resource.role,
                GeneratedResourceRole::TransformFeedback(_)
                    | GeneratedResourceRole::VertexOutput
                    | GeneratedResourceRole::GeometryVertexOutput
                    | GeneratedResourceRole::GeometryIndexOutput
            )
        }) {
            let variable =
                self.b
                    .variable(storage_ptr, None, spv::StorageClass::StorageBuffer, None);
            self.binding(variable, descriptor.binding);
            if !descriptor.write {
                self.b.decorate(variable, spv::Decoration::NonWritable, []);
            }
            self.storage_buffers.insert(
                descriptor.binding.binding,
                Resource {
                    variable,
                    pointer: word_ptr,
                    storage: spv::StorageClass::StorageBuffer,
                },
            );
        }
        self.declare_memories(registry, sizes);
    }
    fn declare_memories(&mut self, registry: &ResourceRegistry, sizes: MemorySizes) {
        let mut memories: Vec<_> = registry
            .local_memories()
            .iter()
            .map(|memory| {
                (
                    MemorySpace::Local(memory.id),
                    memory.words,
                    spv::StorageClass::Private,
                )
            })
            .collect();
        if memories.is_empty() && sizes.local_bytes != 0 {
            memories.push((
                MemorySpace::Local(0),
                sizes.local_bytes.div_ceil(4),
                spv::StorageClass::Private,
            ));
        }
        if sizes.shared_bytes != 0 {
            memories.push((
                MemorySpace::Shared,
                sizes.shared_bytes.div_ceil(4),
                spv::StorageClass::Workgroup,
            ));
        }
        if sizes.fragment_exchange_words != 0 {
            memories.push((
                MemorySpace::FragmentExchange,
                sizes.fragment_exchange_words,
                spv::StorageClass::Workgroup,
            ));
        }
        for (space, words, class) in memories {
            let length = self.constant(words);
            let array = self.b.type_array(self.uint, length);
            let pointer = self.b.type_pointer(None, class, array);
            let variable = self.b.variable(pointer, None, class, None);
            let pointer = self.b.type_pointer(None, class, self.uint);
            self.memories.insert(
                space,
                Resource {
                    variable,
                    pointer,
                    storage: class,
                },
            );
        }
    }
    pub(super) fn binding(&mut self, variable: u32, binding: Binding) {
        self.b.decorate(
            variable,
            spv::Decoration::DescriptorSet,
            [Operand::LiteralBit32(binding.set)],
        );
        self.b.decorate(
            variable,
            spv::Decoration::Binding,
            [Operand::LiteralBit32(binding.binding)],
        );
    }
    /// Folded operands keep their packed word offset unchanged, including out-of-range words.
    pub(super) fn load_constant_operand(&mut self, slot: u8, word: u32) -> u32 {
        let offset = self.constant(word);
        if slot == 0
            && matches!(word, BASE_VERTEX_WORD | BASE_INSTANCE_WORD)
            && self
                .constant_buffers
                .contains_key(&INDIRECT_DRAW_PARAMETERS_SLOT)
        {
            return self.load_constant(slot, offset);
        }
        if let Some(handle) = self.block_handle(slot, word) {
            return handle;
        }
        let resource = self.constant_buffers[&slot];
        self.load_uniform(resource, offset)
    }
    pub(super) fn load_constant(&mut self, slot: u8, offset: u32) -> u32 {
        if let Some(handle) = self
            .known_word(offset)
            .and_then(|word| self.block_handle(slot, word))
        {
            return handle;
        }
        let value = match self.load_computed_bank_word(slot, offset) {
            Some(value) => value,
            None => self.load_uniform(self.constant_buffers[&slot], offset),
        };
        if slot != 0 {
            return value;
        }
        let Some(&parameters) = self.constant_buffers.get(&INDIRECT_DRAW_PARAMETERS_SLOT) else {
            return value;
        };
        let base_vertex = self.constant(BASE_VERTEX_WORD);
        let base_instance = self.constant(BASE_INSTANCE_WORD);
        let vertex = self
            .b
            .i_equal(self.boolean, None, offset, base_vertex)
            .unwrap();
        let instance = self
            .b
            .i_equal(self.boolean, None, offset, base_instance)
            .unwrap();
        // Both loads stay inside the record even when the guest requests another CB0 word.
        let one = self.constant(1);
        let zero = self.constant(0);
        let parameter = self.b.select(self.uint, None, instance, one, zero).unwrap();
        let support_offset = self.constant(INDIRECT_DRAW_PARAMETER_OFFSET / 4);
        let encoded = self.support_word(support_offset);
        let flag = self.constant(super::INDIRECT_DRAW_PARAMETER_ZERO_VERTEX);
        let flags = self.b.bitwise_and(self.uint, None, encoded, flag).unwrap();
        let arrays = self.b.i_not_equal(self.boolean, None, flags, zero).unwrap();
        let mask = self.constant(!super::INDIRECT_DRAW_PARAMETER_ZERO_VERTEX);
        let start = self.b.bitwise_and(self.uint, None, encoded, mask).unwrap();
        let word = self.b.i_add(self.uint, None, start, parameter).unwrap();
        let parameter = self.load_uniform(parameters, word);
        let zero_vertex = self
            .b
            .logical_and(self.boolean, None, vertex, arrays)
            .unwrap();
        let parameter = self
            .b
            .select(self.uint, None, zero_vertex, zero, parameter)
            .unwrap();
        let selected = self
            .b
            .logical_or(self.boolean, None, vertex, instance)
            .unwrap();
        self.b
            .select(self.uint, None, selected, parameter, value)
            .unwrap()
    }
    pub(super) fn load_program_info(&mut self, offset: u32) -> u32 {
        self.load_uniform(
            self.program_info.expect("validated vertex information"),
            offset,
        )
    }
    fn load_uniform(&mut self, resource: Resource, offset: u32) -> u32 {
        if let Some(word) = self.known_word(offset)
            && let Some(value) = self.load_bank_word(resource.variable, word)
        {
            return value;
        }
        let pointer = self.uniform_word_pointer(resource, offset);
        self.load_resource_word(resource, pointer)
    }
    /// Pointer to word `offset` of a uniform block holding a uvec4 array.
    /// A constant offset indexes with constants, so folded operands need no runtime arithmetic.
    pub(super) fn uniform_word_pointer(&mut self, resource: Resource, offset: u32) -> u32 {
        let zero = self.constant(0);
        let (vector, component) = if let Some(word) = self.known_word(offset) {
            (self.constant(word >> 2), self.constant(word & 3))
        } else {
            let two = self.constant(2);
            let three = self.constant(3);
            (
                self.b
                    .shift_right_logical(self.uint, None, offset, two)
                    .unwrap(),
                self.b.bitwise_and(self.uint, None, offset, three).unwrap(),
            )
        };
        self.b
            .access_chain(
                resource.pointer,
                None,
                resource.variable,
                [zero, vector, component],
            )
            .unwrap()
    }
    pub(super) fn storage_operation(
        &mut self,
        binding: u32,
        opcode: Opcode,
        s: &[u32],
    ) -> Option<u32> {
        let resource = self.storage_buffers[&binding];
        self.resource_operation(resource, opcode, s[0], s)
    }
    pub(super) fn memory_operation(
        &mut self,
        space: MemorySpace,
        opcode: Opcode,
        s: &[u32],
    ) -> Option<u32> {
        let resource = self.memories[&space];
        let offset = self.stage_buffer_index(space, s[0]);
        self.resource_operation(resource, opcode, offset, s)
    }
    /// Operates on word `offset` of `resource`; `s` holds the operation's
    /// sources, the offset first.
    fn resource_operation(
        &mut self,
        resource: Resource,
        opcode: Opcode,
        offset: u32,
        s: &[u32],
    ) -> Option<u32> {
        let pointer = match resource.storage {
            spv::StorageClass::PhysicalStorageBuffer => {
                self.block_storage_pointer(resource.variable, offset)
            }
            spv::StorageClass::StorageBuffer => {
                let zero = self.constant(0);
                self.b
                    .access_chain(resource.pointer, None, resource.variable, [zero, offset])
                    .unwrap()
            }
            _ => self
                .b
                .access_chain(resource.pointer, None, resource.variable, [offset])
                .unwrap(),
        };
        let alignment = (resource.storage == spv::StorageClass::PhysicalStorageBuffer).then_some(4);
        match opcode {
            Opcode::LoadStorage { volatility, .. } => {
                Some(self.load_guest(self.uint, pointer, alignment, volatility))
            }
            Opcode::LoadMemory { .. } => Some(self.load_resource_word(resource, pointer)),
            Opcode::StoreStorage { volatility, .. } => {
                self.store_guest(pointer, s[1], alignment, volatility);
                None
            }
            Opcode::StoreMemory { .. } => {
                match resource.storage {
                    spv::StorageClass::PhysicalStorageBuffer => {
                        self.store_aligned(pointer, s[1], 4)
                    }
                    _ => self.store(pointer, s[1]),
                }
                None
            }
            Opcode::CompareExchangeStorage {
                scope, semantics, ..
            }
            | Opcode::CompareExchangeMemory {
                scope, semantics, ..
            } => Some(self.compare_exchange_word(pointer, scope, semantics, s[1], s[2])),
            Opcode::AtomicStorage {
                operation,
                scope,
                semantics,
                ..
            }
            | Opcode::AtomicMemory {
                operation,
                scope,
                semantics,
                ..
            } => Some(self.atomic_word(operation, pointer, scope, semantics, s[1])),
            _ => unreachable!(),
        }
    }
    /// Replaces the word at `pointer` with `value` if it equals `comparator`
    /// and returns the word it held.
    pub(super) fn compare_exchange_word(
        &mut self,
        pointer: u32,
        scope: spv::Scope,
        semantics: spv::MemorySemantics,
        comparator: u32,
        value: u32,
    ) -> u32 {
        let scope = self.constant(scope as u32);
        let equal = self.constant(semantics.bits());
        // Admission only permits the validated relaxed tuple;
        // successful and failed exchange therefore both use zero.
        let unequal = equal;
        self.b
            .atomic_compare_exchange(
                self.uint, None, pointer, scope, equal, unequal, value, comparator,
            )
            .unwrap()
    }
    /// Applies `operation` with `value` to the word at `pointer` and returns
    /// the word it held.
    pub(super) fn atomic_word(
        &mut self,
        operation: AtomicOperation,
        pointer: u32,
        scope: spv::Scope,
        semantics: spv::MemorySemantics,
        value: u32,
    ) -> u32 {
        let scope = self.constant(scope as u32);
        let semantics = self.constant(semantics.bits());
        let u = self.uint;
        match operation {
            AtomicOperation::Add => self
                .b
                .atomic_i_add(u, None, pointer, scope, semantics, value),
            AtomicOperation::MinS32 => self
                .b
                .atomic_s_min(u, None, pointer, scope, semantics, value),
            AtomicOperation::MinU32 => self
                .b
                .atomic_u_min(u, None, pointer, scope, semantics, value),
            AtomicOperation::MaxS32 => self
                .b
                .atomic_s_max(u, None, pointer, scope, semantics, value),
            AtomicOperation::MaxU32 => self
                .b
                .atomic_u_max(u, None, pointer, scope, semantics, value),
            AtomicOperation::And => self.b.atomic_and(u, None, pointer, scope, semantics, value),
            AtomicOperation::Or => self.b.atomic_or(u, None, pointer, scope, semantics, value),
            AtomicOperation::Xor => self.b.atomic_xor(u, None, pointer, scope, semantics, value),
            AtomicOperation::Exchange => self
                .b
                .atomic_exchange(u, None, pointer, scope, semantics, value),
        }
        .unwrap()
    }
}
