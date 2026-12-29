//! Emission of the block form ([`crate::blocks`]): one emitter per kind of block word. A bank
//! is a pointer to a constant bank layout made from its word, a storage buffer is its base
//! address plus the word offset of the access, and a handle is the word's low half. Each
//! function loads its stage's words at its start, so every use in the function shares them:
//! the first from the pushed block where it holds them and the host's stages read them there
//! ([`crate::HostCapabilities::words_from_stage_blocks`]), the others from the stage's block.
use super::*;
use crate::blocks::{
    BANK_ALIGNMENT, BLOCK_WORD_BYTES, BlockWord, PUSHED_WORD_STAGES, PUSHED_WORDS, STAGE_OFFSET,
    SUPPORT_OFFSET, pushed_words_entry,
};

/// The byte offsets of the pushed block's members, in member order.
const PUSHED_MEMBER_OFFSETS: [u32; 7] = [
    SUPPORT_OFFSET,
    STAGE_OFFSET,
    crate::blocks::POINT_SIZE_OFFSET,
    crate::blocks::ALPHA_TEST_VALUE_OFFSET,
    crate::blocks::FLAGS_OFFSET,
    crate::blocks::TASK_GROUPS_OFFSET,
    crate::blocks::WORDS_OFFSET,
];
/// The member of the pushed block that holds [`crate::blocks::PushedBlock::words`].
const PUSHED_WORDS_MEMBER: u32 = pushed_member(crate::blocks::WORDS_OFFSET);

/// The member of the pushed block at byte offset `offset`.
const fn pushed_member(offset: u32) -> u32 {
    let mut member = 0;
    while PUSHED_MEMBER_OFFSETS[member] != offset {
        member += 1;
    }
    member as u32
}

/// The types and the pushed block of a program in the block form.
#[derive(Clone, Copy)]
pub(super) struct BlockTypes {
    ulong: u32,
    /// A pointer to a stage block, an array of 8-byte words.
    stage_block: u32,
    /// A pointer to one word of a stage block.
    block_word: u32,
    /// A pointer to a constant bank's bytes, `{ uvec4[4096] }`.
    bank: u32,
    /// A pointer to the same bytes as lines, `{ { uvec4[4] }[1024] }`, a pointer to one line and
    /// the line's type.
    bank_lines: u32,
    line_pointer: u32,
    line: u32,
    uvec4: u32,
    /// A pointer to the support bytes.
    support: u32,
    /// A pointer to a 32-bit word through a device address.
    word: u32,
    /// The pushed block's variable and a pointer to one of its 8-byte members.
    pushed: u32,
    pushed_address: u32,
    /// A pointer to one of the pushed block's 32-bit members.
    pushed_word: u32,
}

/// Where the loads of a bank at computed offsets find its bytes: the values of its
/// [`BlockWord::ComputedBank`], [`BlockWord::UpdateWindow`] and [`BlockWord::UpdateWindowRange`]
/// words.
#[derive(Clone, Copy, Default)]
pub(super) struct ComputedBank {
    address: u32,
    window: u32,
    /// The first vector of the window and their number.
    first: u32,
    vectors: u32,
    /// One past the last byte the stage's registered reads take at a fixed offset: the bank's
    /// own word reaches no byte after it.
    known_extent: u32,
}

/// The 16-byte vectors a constant bank pointer covers, as a bound bank does.
const BANK_VECTORS: u32 = 4096;
/// The vectors of a bank line: [`BANK_ALIGNMENT`] bytes, which a load with a known offset
/// takes whole so that it can state the bank's alignment.
const LINE_VECTORS: u32 = BANK_ALIGNMENT / 16;

impl Emitter {
    /// Declares the pushed block and the pointer types of the block form for a program whose
    /// support bytes are `support_bytes` long. The module uses the `PhysicalStorageBuffer64`
    /// addressing model.
    pub(super) fn declare_blocks(&mut self, support_bytes: u32) {
        self.b.extension("SPV_KHR_physical_storage_buffer");
        self.b
            .capability(spv::Capability::PhysicalStorageBufferAddresses);
        self.b.capability(spv::Capability::Int64);
        let ulong = self.b.type_int(64, 0);
        let uvec4 = self.b.type_vector(self.uint, 4);
        let words = self.b.type_runtime_array(ulong);
        self.b.decorate(
            words,
            spv::Decoration::ArrayStride,
            [Operand::LiteralBit32(BLOCK_WORD_BYTES)],
        );
        let stage_block = self.read_only_block(words);
        let bank = self.vector_array(uvec4, BANK_VECTORS);
        let bank = self.read_only_block(bank);
        let line = self.vector_array(uvec4, LINE_VECTORS);
        let line = self.b.type_struct([line]);
        self.b
            .member_decorate(line, 0, spv::Decoration::Offset, [Operand::LiteralBit32(0)]);
        let lines = self.constant(BANK_VECTORS / LINE_VECTORS);
        let lines = self.b.type_array(line, lines);
        self.b.decorate(
            lines,
            spv::Decoration::ArrayStride,
            [Operand::LiteralBit32(BANK_ALIGNMENT)],
        );
        let bank_lines = self.read_only_block(lines);
        let support = self.vector_array(uvec4, support_bytes / 16);
        let support = self.read_only_block(support);
        let stages = self.constant(crate::blocks::PUSHED_STAGES as u32);
        let stages = self.b.type_array(ulong, stages);
        self.b.decorate(
            stages,
            spv::Decoration::ArrayStride,
            [Operand::LiteralBit32(BLOCK_WORD_BYTES)],
        );
        let uint = self.uint;
        let words = self.constant((PUSHED_WORDS * PUSHED_WORD_STAGES) as u32);
        let words = self.b.type_array(ulong, words);
        self.b.decorate(
            words,
            spv::Decoration::ArrayStride,
            [Operand::LiteralBit32(BLOCK_WORD_BYTES)],
        );
        let pushed_type = self
            .b
            .type_struct([ulong, stages, uint, uint, uint, uint, words]);
        self.b.decorate(pushed_type, spv::Decoration::Block, []);
        for (member, offset) in PUSHED_MEMBER_OFFSETS.into_iter().enumerate() {
            self.b.member_decorate(
                pushed_type,
                member as u32,
                spv::Decoration::Offset,
                [Operand::LiteralBit32(offset)],
            );
        }
        let push = spv::StorageClass::PushConstant;
        let psb = spv::StorageClass::PhysicalStorageBuffer;
        let pushed_pointer = self.b.type_pointer(None, push, pushed_type);
        let pushed = self.b.variable(pushed_pointer, None, push, None);
        self.blocks = Some(BlockTypes {
            ulong,
            stage_block: self.b.type_pointer(None, psb, stage_block),
            block_word: self.b.type_pointer(None, psb, ulong),
            bank: self.b.type_pointer(None, psb, bank),
            bank_lines: self.b.type_pointer(None, psb, bank_lines),
            line_pointer: self.b.type_pointer(None, psb, line),
            line,
            uvec4,
            support: self.b.type_pointer(None, psb, support),
            word: self.b.type_pointer(None, psb, self.uint),
            pushed,
            pushed_address: self.b.type_pointer(None, push, ulong),
            pushed_word: self.b.type_pointer(None, push, uint),
        });
    }

    /// `{ element[length] }` with a 16-byte stride.
    fn vector_array(&mut self, element: u32, length: u32) -> u32 {
        let length = self.constant(length);
        let array = self.b.type_array(element, length);
        self.b.decorate(
            array,
            spv::Decoration::ArrayStride,
            [Operand::LiteralBit32(16)],
        );
        array
    }

    /// A block of one read-only member at offset 0.
    fn read_only_block(&mut self, member: u32) -> u32 {
        let block = self.b.type_struct([member]);
        self.b.decorate(block, spv::Decoration::Block, []);
        self.b.member_decorate(
            block,
            0,
            spv::Decoration::Offset,
            [Operand::LiteralBit32(0)],
        );
        self.b
            .member_decorate(block, 0, spv::Decoration::NonWritable, []);
        block
    }

    fn block_types(&self) -> BlockTypes {
        self.blocks.expect("a program in the block form")
    }

    /// The 8-byte member `indices` of the pushed block.
    fn pushed_address(&mut self, indices: &[u32]) -> u32 {
        let types = self.block_types();
        let indices: Vec<u32> = indices.iter().map(|&index| self.constant(index)).collect();
        let pointer = self
            .b
            .access_chain(types.pushed_address, None, types.pushed, indices)
            .unwrap();
        self.b.load(types.ulong, None, pointer, None, []).unwrap()
    }

    /// The address of the task draw's payloads, in the pushed block's
    /// [`crate::blocks::TASK_PAYLOADS_ENTRY`].
    pub(super) fn task_payloads_address(&mut self) -> u32 {
        self.pushed_address(&[1, crate::blocks::TASK_PAYLOADS_ENTRY as u32])
    }

    /// The 32-bit pushed value `value`.
    pub(super) fn pushed_value(&mut self, value: crate::blocks::PushedValue) -> u32 {
        let types = self.block_types();
        let member = self.constant(value.member());
        let pointer = self
            .b
            .access_chain(types.pushed_word, None, types.pushed, [member])
            .unwrap();
        self.b.load(self.uint, None, pointer, None, []).unwrap()
    }

    /// Loads the words of the stage's block at the start of a function: each bank becomes a
    /// constant buffer resource, each storage buffer's base address a storage resource, each
    /// handle a word.
    pub(super) fn load_stage_block(&mut self) {
        let Some(types) = self.blocks else {
            return;
        };
        if self.block_words.is_empty() {
            return;
        }
        let stage = stage_index(self.stage);
        let pushed_words = pushed_words_entry(stage as usize)
            .filter(|_| !self.words_from_stage_blocks)
            .map(|entry| entry * PUSHED_WORDS);
        let mut block = None;
        for (index, word) in self.block_words.clone().into_iter().enumerate() {
            let value = match pushed_words {
                Some(first) if index < PUSHED_WORDS => {
                    self.pushed_address(&[PUSHED_WORDS_MEMBER, (first + index) as u32])
                }
                _ => {
                    let block = match block {
                        Some(block) => block,
                        None => {
                            let address = self.pushed_address(&[1, stage]);
                            *block.insert(
                                self.b
                                    .convert_u_to_ptr(types.stage_block, None, address)
                                    .unwrap(),
                            )
                        }
                    };
                    let zero = self.constant(0);
                    let index = self.constant(index as u32);
                    let pointer = self
                        .b
                        .access_chain(types.block_word, None, block, [zero, index])
                        .unwrap();
                    self.load_aligned(types.ulong, pointer, BLOCK_WORD_BYTES)
                }
            };
            match word {
                BlockWord::Bank(slot) => self.bank_word(slot, value),
                BlockWord::ComputedBank(slot) => self.computed_bank(slot).address = value,
                BlockWord::UpdateWindow(slot) => self.computed_bank(slot).window = value,
                BlockWord::UpdateWindowRange(slot) => {
                    let first = self.b.u_convert(self.uint, None, value).unwrap();
                    let half = self.constant(u32::BITS);
                    let high = self
                        .b
                        .shift_right_logical(types.ulong, None, value, half)
                        .unwrap();
                    let vectors = self.b.u_convert(self.uint, None, high).unwrap();
                    let bank = self.computed_bank(slot);
                    bank.first = first;
                    bank.vectors = vectors;
                }
                BlockWord::DrawParameters => self.bank_word(INDIRECT_DRAW_PARAMETERS_SLOT, value),
                BlockWord::Storage(index) => self.storage_word(index, value),
                BlockWord::Handle(word) => self.handle_word(word, value),
            }
        }
    }

    /// A bank word: the address of `{ uvec4[4096] }` the bank's loads index.
    fn bank_word(&mut self, slot: u8, address: u32) {
        let types = self.block_types();
        let variable = self.b.convert_u_to_ptr(types.bank, None, address).unwrap();
        let lines = self
            .b
            .convert_u_to_ptr(types.bank_lines, None, address)
            .unwrap();
        self.bank_lines.insert(variable, lines);
        self.constant_buffers.insert(
            slot,
            Resource {
                variable,
                pointer: types.word,
                storage: spv::StorageClass::PhysicalStorageBuffer,
            },
        );
    }

    fn computed_bank(&mut self, slot: u8) -> &mut ComputedBank {
        self.computed_banks.entry(slot).or_default()
    }

    /// Keeps the bytes that `descriptor`'s bank reads at fixed offsets, for a bank read at
    /// computed offsets too.
    pub(super) fn keep_known_extent(&mut self, descriptor: &crate::BufferDescriptor) {
        if descriptor.reads.computed {
            self.computed_bank(descriptor.slot).known_extent = descriptor.reads.known_extent;
        }
    }

    /// The word `offset` of bank `slot` for a load registered at a computed offset, from the
    /// bank's update window where that holds the word's vector. None for a bank without a window,
    /// and for a word the bank's own word reaches, which takes no decision. A computed offset can
    /// become a constant while the module is written; past the bytes read at fixed offsets it
    /// still takes the decision. The four words of a vector take one, so a driver can load them
    /// together.
    pub(super) fn load_computed_bank_word(&mut self, slot: u8, offset: u32) -> Option<u32> {
        let bank = *self.computed_banks.get(&slot)?;
        if bank.address == 0
            || self
                .known_word(offset)
                .is_some_and(|word| word < bank.known_extent / 4)
        {
            return None;
        }
        let types = self.block_types();
        let (zero, two, three) = (self.constant(0), self.constant(2), self.constant(3));
        let uint = self.uint;
        let vector = self.b.shift_right_logical(uint, None, offset, two).unwrap();
        let component = self.b.bitwise_and(uint, None, offset, three).unwrap();
        let inside = self.b.i_sub(uint, None, vector, bank.first).unwrap();
        let updated = self
            .b
            .u_less_than(self.boolean, None, inside, bank.vectors)
            .unwrap();
        let address = self
            .b
            .select(types.ulong, None, updated, bank.window, bank.address)
            .unwrap();
        let vector = self.b.select(uint, None, updated, inside, vector).unwrap();
        let bytes = self.b.convert_u_to_ptr(types.bank, None, address).unwrap();
        let pointer = self
            .b
            .access_chain(types.word, None, bytes, [zero, vector, component])
            .unwrap();
        Some(self.load_aligned(uint, pointer, 4))
    }

    /// A storage word: the base address, to which an access adds its byte offset.
    fn storage_word(&mut self, index: u8, address: u32) {
        let types = self.block_types();
        let binding = self.storage_bindings[usize::from(index)];
        self.storage_buffers.insert(
            binding,
            Resource {
                variable: address,
                pointer: types.word,
                storage: spv::StorageClass::PhysicalStorageBuffer,
            },
        );
    }

    /// A handle word: the handle in its low half.
    fn handle_word(&mut self, word: u32, value: u32) {
        let handle = self.b.u_convert(self.uint, None, value).unwrap();
        self.known_types.insert(handle, self.uint);
        self.handles.insert(word, handle);
    }

    /// The handle a constant read of word `word` of bank `slot` takes from the stage block.
    pub(super) fn block_handle(&self, slot: u8, word: u32) -> Option<u32> {
        (self.handle_bank == Some(slot))
            .then(|| self.handles.get(&word).copied())
            .flatten()
    }

    /// A pointer to word `offset` of the storage buffer whose base address is `base`.
    pub(super) fn block_storage_pointer(&mut self, base: u32, offset: u32) -> u32 {
        let types = self.block_types();
        let offset = self.b.u_convert(types.ulong, None, offset).unwrap();
        let four = self.constant_bits64(types.ulong, 4);
        let bytes = self.b.i_mul(types.ulong, None, offset, four).unwrap();
        let address = self.b.i_add(types.ulong, None, base, bytes).unwrap();
        self.b.convert_u_to_ptr(types.word, None, address).unwrap()
    }

    /// The support bytes, through the address the pushed block holds.
    pub(super) fn block_support(&mut self) -> Resource {
        let types = self.block_types();
        let address = self.pushed_address(&[0]);
        let variable = self
            .b
            .convert_u_to_ptr(types.support, None, address)
            .unwrap();
        Resource {
            variable,
            pointer: types.word,
            storage: spv::StorageClass::PhysicalStorageBuffer,
        }
    }

    /// Word `word` of the bank at `variable`, or `None` where `variable` is no bank or the word
    /// is past a bank's bytes. The load takes the word's line and states the bank's alignment,
    /// which a load of the word alone cannot.
    pub(super) fn load_bank_word(&mut self, variable: u32, word: u32) -> Option<u32> {
        let lines = *self.bank_lines.get(&variable)?;
        let vector = word / 4;
        if vector >= BANK_VECTORS {
            return None;
        }
        let types = self.block_types();
        let zero = self.constant(0);
        let line = self.constant(vector / LINE_VECTORS);
        let pointer = self
            .b
            .access_chain(types.line_pointer, None, lines, [zero, line])
            .unwrap();
        let line = self.load_aligned(types.line, pointer, BANK_ALIGNMENT);
        let vector = self
            .b
            .composite_extract(types.uvec4, None, line, [0, vector % LINE_VECTORS])
            .unwrap();
        Some(
            self.b
                .composite_extract(self.uint, None, vector, [word % 4])
                .unwrap(),
        )
    }

    /// Loads the word at `pointer` into `resource`, aligned where the resource is reached
    /// through a device address.
    pub(super) fn load_resource_word(&mut self, resource: Resource, pointer: u32) -> u32 {
        match resource.storage {
            spv::StorageClass::PhysicalStorageBuffer => self.load_aligned(self.uint, pointer, 4),
            _ => self.load(pointer),
        }
    }
}
