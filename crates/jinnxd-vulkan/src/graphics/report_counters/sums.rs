//! The summing dispatch for conditions whose operands span several counter segments: one
//! invocation per condition adds each operand's unread segment results to the part of its
//! total the CPU knows and writes a predicate word that is nonzero exactly when the totals
//! differ.
//!
//! The scratch buffer holds a header per condition, the 64-bit results of up to a ring of
//! segments per operand, and a ring of predicate words:
//!
//! - header: the first operand's value count, the value count of both, the known part of
//!   the first total minus that of the second, as two 32-bit words, the index of the
//!   predicate word the invocation writes, and per operand the index of its first value and
//!   the device address of a word the invocation reads in place, or zero;
//! - values: the results of the segments any operand needs, each run of adjacent segments
//!   copied once, then the words the invocations do not read in place. Each value takes
//!   [`VALUE_STRIDE`] bytes, of which it is the first 64 bits, because a segment's copy
//!   writes all of its query's values.
//!
//! A condition the open part's commands can change records its own dispatch in place, with
//! the first header and values. Conditions whose operands only earlier parts write wait in
//! the part's batch, which one dispatch in the part's upload command buffer evaluates before
//! the part's other commands (`CounterSums::batch`).
//!
//! Each condition of a part writes its own predicate word, so no part writes a word it read
//! before (`PREDICATE_READERS` in `segments` states why).
//!
//! A condition on 64-bit words in buffers takes the same dispatch: each such word is the one
//! value of its operand. The dispatch reads a word through its device address where the
//! stage copied it before, at the same point in command order, so it sees the same value.
use super::{
    ConditionPredicate, DriverSegments, RESULT_WORDS, SEGMENT_SLOTS, SegmentRange, SumOperand,
};
use crate::{
    Device, Error, Result,
    compute::{
        BufferAccess, BufferDeclaration, BufferKind, ComputeCompiler, ComputeLayout,
        HostComputeSource, Priority, ShaderStatus,
    },
    graphics::{
        BufferRange, DescriptorBinding, DescriptorElement, Dispatch, DispatchCommand, NativeBuffer,
        ShaderProgram,
    },
};
use ash::vk;
use rspirv::{
    binary::Assemble,
    dr::{Builder, Operand},
    spirv::{self, StorageClass},
};
use std::sync::Arc;

pub(super) const VALUE_BYTES: u64 = 8;
/// Bytes from one value to the next.
pub(super) const VALUE_STRIDE: u64 = VALUE_BYTES * RESULT_WORDS;
/// Input words from one value to the next.
const VALUE_STRIDE_WORDS: u32 = (VALUE_STRIDE / 4) as u32;
const HEADER_BYTES: u64 = 44;
/// Header words before the next header.
const HEADER_WORDS: u32 = (HEADER_BYTES / 4) as u32;
/// The header word that holds the index of the predicate word to write.
const PREDICATE_INDEX_WORD: u32 = 4;
/// The header word that holds the index of the first operand's first value; the second
/// operand's follows.
const VALUE_WORD: u32 = 5;
/// The header words that hold the first operand's word address, low word first; the second
/// operand's follows.
const ADDRESS_WORD: u32 = 7;
/// Predicate words: the conditions one part stages.
const PREDICATE_WORDS: u32 = 4096;
/// A header per condition of a part.
const VALUES_OFFSET: u64 = PREDICATE_WORDS as u64 * HEADER_BYTES;
const VALUES: u64 = 2 * SEGMENT_SLOTS;
/// The largest `minStorageBufferOffsetAlignment` a device may report.
const STORAGE_OFFSET_ALIGNMENT: u64 = 256;
/// The predicate words' offset, which the dispatch binds as a storage buffer of its own.
const PREDICATE_OFFSET: u64 =
    (VALUES_OFFSET + VALUES * VALUE_STRIDE).next_multiple_of(STORAGE_OFFSET_ALIGNMENT);
const PREDICATE_BYTES: u64 = 4;
const PREDICATES_BYTES: u64 = PREDICATE_WORDS as u64 * PREDICATE_BYTES;
/// The most bytes one buffer update writes.
pub(super) const UPDATE_BYTES: usize = 65536;

pub(super) fn value_offset(index: u64) -> u64 {
    VALUES_OFFSET + index * VALUE_STRIDE
}

/// The header a stage writes before its dispatch.
pub(super) struct Header {
    pub(super) first: u32,
    pub(super) count: u32,
    pub(super) initial: u64,
    /// The index of the predicate word the invocation writes.
    pub(super) predicate: u32,
    /// Per operand, the index of its first value.
    pub(super) values: [u32; 2],
    /// Per operand, the device address of the word read in place, or zero.
    pub(super) addresses: [u64; 2],
}
impl Header {
    pub(super) fn bytes(&self) -> [u8; HEADER_BYTES as usize] {
        let mut bytes = [0; HEADER_BYTES as usize];
        bytes[..4].copy_from_slice(&self.first.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.count.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.initial.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.predicate.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.values[0].to_le_bytes());
        bytes[24..28].copy_from_slice(&self.values[1].to_le_bytes());
        bytes[28..36].copy_from_slice(&self.addresses[0].to_le_bytes());
        bytes[36..44].copy_from_slice(&self.addresses[1].to_le_bytes());
        bytes
    }
}

/// A condition the summing dispatch decides: its operands and its predicate word.
pub(super) struct SummedCondition {
    pub(super) predicate: u32,
    pub(super) operands: [SumOperand; 2],
}

/// What a stage writes into the scratch buffer, kept between stages for its allocations.
#[derive(Default)]
pub(super) struct StagedInputs {
    /// The headers of the conditions.
    pub(super) headers: Vec<u8>,
    /// The copies of the segments' results.
    pub(super) copies: SegmentCopies,
}

/// The copies that put every segment the operands of a stage sum into the scratch values, one
/// per run of adjacent segments.
#[derive(Default)]
pub(super) struct SegmentCopies(Vec<SegmentCopy>);
#[derive(Clone, Copy)]
pub(super) struct SegmentCopy {
    pub(super) segments: SegmentRange,
    /// The index of the first segment's value.
    pub(super) value: u64,
}
impl SegmentCopies {
    /// Plans the copies for `conditions` and returns the number of values they write.
    pub(super) fn plan(&mut self, conditions: &[SummedCondition]) -> u64 {
        let copies = &mut self.0;
        copies.clear();
        copies.extend(
            conditions
                .iter()
                .flat_map(|condition| &condition.operands)
                .filter_map(SumOperand::unread)
                .map(|segments| SegmentCopy { segments, value: 0 }),
        );
        copies.sort_unstable_by_key(|copy| (copy.segments.counter, copy.segments.first));
        copies.dedup_by(|next, run| {
            let joins = next.segments.counter == run.segments.counter
                && next.segments.first <= run.segments.end;
            if joins {
                run.segments.end = run.segments.end.max(next.segments.end);
            }
            joins
        });
        let mut values = 0;
        for copy in copies {
            copy.value = values;
            values += copy.segments.len();
        }
        values
    }
    /// The index of the value of the first segment of `range`, which a planned condition sums.
    pub(super) fn value(&self, range: SegmentRange) -> u64 {
        let after = self.0.partition_point(|copy| {
            (copy.segments.counter, copy.segments.first) <= (range.counter, range.first)
        });
        let copy = &self.0[after - 1];
        copy.value + range.first - copy.segments.first
    }
    pub(super) fn iter(&self) -> impl Iterator<Item = SegmentCopy> {
        self.0.iter().copied()
    }
}

/// The summing dispatch and its scratch buffer, created at the first condition that needs it.
pub(crate) struct CounterSums {
    dispatch: Dispatch,
    scratch: Arc<NativeBuffer>,
    /// The word of the ring the next condition writes.
    next: u32,
    /// The conditions the open part staged, in place and in its batch.
    staged: u32,
    /// The open part's conditions whose operands only earlier parts write.
    batch: Vec<SummedCondition>,
    /// The values the batch stages.
    batch_values: u64,
    inputs: StagedInputs,
}
impl CounterSums {
    #[cold]
    pub(crate) fn new(device: &Arc<Device>, compiler: &ComputeCompiler) -> Result<Self> {
        let ticket = compiler
            .try_compile(source(), Priority::Demand)
            .map_err(|_| Error::Unsupported("counter sum helper admission"))?;
        let program = match ticket.wait_shader() {
            ShaderStatus::Ready(shader) => ShaderProgram::from_compute_shader(shader),
            ShaderStatus::Failed(error) => return Err(Error::from(error)),
            _ => return Err(Error::Unsupported("counter sum helper cancelled")),
        };
        let scratch =
            NativeBuffer::driver_predicate(device.clone(), PREDICATE_OFFSET + PREDICATES_BYTES)?;
        let ranges = [
            BufferRange::new(scratch.clone(), 0, PREDICATE_OFFSET)?,
            BufferRange::new(scratch.clone(), PREDICATE_OFFSET, PREDICATES_BYTES)?,
        ];
        let descriptors = ranges
            .into_iter()
            .zip(0..)
            .map(|(range, binding)| DescriptorBinding {
                set: 0,
                binding,
                elements: vec![DescriptorElement::Buffer(range)],
            })
            .collect::<Vec<_>>()
            .into();
        Ok(Self {
            dispatch: Dispatch {
                program,
                descriptors,
                push_constants: Vec::new(),
                command: DispatchCommand::Direct { groups: [1, 1, 1] },
            },
            scratch,
            next: 0,
            staged: 0,
            batch: Vec::new(),
            batch_values: 0,
            inputs: StagedInputs::default(),
        })
    }
    /// Whether the open part staged a condition for every word: its next one needs a new part.
    pub(crate) fn part_is_full(&self) -> bool {
        self.staged == PREDICATE_WORDS
    }
    /// The index of the predicate word the open part's next condition writes.
    ///
    /// # Panics
    ///
    /// When the part is full (`part_is_full`).
    fn take_predicate(&mut self) -> u32 {
        assert!(!self.part_is_full(), "a full part stages no condition");
        let index = self.next;
        self.next = (index + 1) % PREDICATE_WORDS;
        self.staged += 1;
        index
    }
    /// Adds a condition to the open part's batch when the parts before it wrote all of its
    /// operands, so their values at the part's start are those at the condition, and the batch
    /// has room for its values. Returns its predicate word, or the operands otherwise.
    ///
    /// # Panics
    ///
    /// When the part is full (`part_is_full`).
    pub(crate) fn batch(
        &mut self,
        segments: Option<&DriverSegments>,
        operands: [SumOperand; 2],
    ) -> std::result::Result<u32, [SumOperand; 2]> {
        let values = operands.iter().map(SumOperand::values).sum::<u64>();
        let before_part = operands
            .iter()
            .all(|operand| operand.written_before_part(segments));
        if !before_part || self.batch_values + values > VALUES {
            return Err(operands);
        }
        let predicate = self.take_predicate();
        self.batch_values += values;
        self.batch.push(SummedCondition {
            predicate,
            operands,
        });
        Ok(predicate)
    }
    /// Stages a condition the open part's commands may change, in place: its header, values
    /// and predicate word. Returns the predicate word; `dispatch(1)` evaluates it.
    ///
    /// # Safety
    ///
    /// As [`DriverSegments::stage_conditions`].
    pub(crate) unsafe fn stage_in_place(
        &mut self,
        segments: Option<&DriverSegments>,
        device: &Device,
        command: vk::CommandBuffer,
        operands: [SumOperand; 2],
    ) -> Result<u32> {
        let condition = SummedCondition {
            predicate: self.take_predicate(),
            operands,
        };
        let scratch = self.scratch();
        // SAFETY: Forwarded from this function's contract.
        unsafe {
            DriverSegments::stage_conditions(
                segments,
                device,
                command,
                scratch,
                &mut self.inputs,
                std::slice::from_ref(&condition),
                None,
            )?
        };
        Ok(condition.predicate)
    }
    /// Stages the open part's batch and returns its conditions; `dispatch` with that count
    /// evaluates them.
    ///
    /// # Safety
    ///
    /// As [`DriverSegments::stage_conditions`], in the part's upload command buffer.
    pub(crate) unsafe fn stage_batch(
        &mut self,
        segments: Option<&DriverSegments>,
        device: &Device,
        command: vk::CommandBuffer,
        stage_bytes: &mut impl FnMut(&[u8]) -> Result<(vk::Buffer, u64)>,
    ) -> Result<u32> {
        let scratch = self.scratch();
        // SAFETY: Forwarded from this function's contract.
        unsafe {
            DriverSegments::stage_conditions(
                segments,
                device,
                command,
                scratch,
                &mut self.inputs,
                &self.batch,
                Some(stage_bytes),
            )?
        };
        Ok(self.batch.len() as u32)
    }
    /// Whether the open part's batch holds a condition.
    pub(crate) fn has_batch(&self) -> bool {
        !self.batch.is_empty()
    }
    /// The open part ended: the next part may write every word, and its batch starts empty.
    pub(crate) fn part_ended(&mut self) {
        self.staged = 0;
        self.batch.clear();
        self.batch_values = 0;
    }
    /// The dispatch of `conditions` staged conditions.
    pub(crate) fn dispatch(&mut self, conditions: u32) -> &Dispatch {
        self.dispatch.command = DispatchCommand::Direct {
            groups: [conditions, 1, 1],
        };
        &self.dispatch
    }
    fn scratch(&self) -> vk::Buffer {
        self.scratch.staging_buffer().handle
    }
    /// Predicate word `index`, which its dispatch leaves nonzero exactly when the totals
    /// differ.
    pub(crate) fn predicate(&self, index: u32, draws_on_zero: bool) -> ConditionPredicate {
        ConditionPredicate {
            buffer: self.scratch(),
            offset: PREDICATE_OFFSET + u64::from(index) * PREDICATE_BYTES,
            draws_on_zero,
        }
    }
}

fn source() -> HostComputeSource {
    let mut b = module_builder();
    let void = b.type_void();
    let uint = b.type_int(32, 0);
    let boolean = b.type_bool();
    let Variables {
        word_pointer,
        input,
        output,
        invocation,
    } = Variables::declare(&mut b, uint);
    let local_pointer = b.type_pointer(None, StorageClass::Function, uint);
    let uvec3 = b.type_vector(uint, 3);
    let [zero, one, header_words, predicate_index] =
        [0, 1, HEADER_WORDS, PREDICATE_INDEX_WORD].map(|value| b.constant_bit32(uint, value));
    let function_type = b.type_function(void, []);
    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, function_type)
        .unwrap();
    b.begin_block(None).unwrap();
    let locals =
        [0; 3].map(|_| b.variable(local_pointer, None, StorageClass::Function, Some(zero)));
    let load_input = |b: &mut Builder, word| {
        let pointer = b
            .access_chain(word_pointer, None, input, [zero, word])
            .unwrap();
        b.load(uint, None, pointer, None, []).unwrap()
    };
    // Invocation `n` decides the condition of header `n`.
    let ids = b.load(uvec3, None, invocation, None, []).unwrap();
    let condition = b.composite_extract(uint, None, ids, [0]).unwrap();
    let header = b.i_mul(uint, None, condition, header_words).unwrap();
    let load_header = |b: &mut Builder, word| {
        let at = b.i_add(uint, None, header, word).unwrap();
        load_input(b, at)
    };
    let words = Words {
        uint,
        boolean,
        zero,
        one,
    };
    let fields = HeaderFields::load(&mut b, uint, &load_header);
    let [low, high] = words.sum(&mut b, &fields, locals, &load_input);
    let either = b.bitwise_or(uint, None, low, high).unwrap();
    let differs = b.i_not_equal(boolean, None, either, zero).unwrap();
    let predicate = b.select(uint, None, differs, one, zero).unwrap();
    let written = load_header(&mut b, predicate_index);
    let out = b
        .access_chain(word_pointer, None, output, [zero, written])
        .unwrap();
    b.store(out, predicate, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", [invocation]);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);
    let layout = layout();
    // SAFETY: The module uses 32-bit integer arithmetic, these two storage bindings and
    // 64-bit device addresses; summing stages exist only on devices that enable
    // `buffer_device_address` and `shader_int64`. Each invocation reads its header, one of
    // the admitted ring of headers that the dispatch's group count stays within, and `count`
    // values from each operand's first, which the stage keeps within the admitted value region
    // of two rings of segments; for an
    // operand whose header address is nonzero, it reads instead the 8 bytes at that address,
    // which the stage checks lie in the word's buffer and the part keeps alive. It writes the
    // output word the header names, which the stage keeps within the admitted ring of
    // predicate words.
    unsafe { HostComputeSource::new(b.module().assemble().into_boxed_slice(), [1, 1, 1], layout) }
        .expect("fixed counter sum module")
}

/// A builder for the summing module: SPIR-V 1.3 with 64-bit integers and device addresses.
fn module_builder() -> Builder {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::Int64);
    b.capability(spirv::Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(
        spirv::AddressingModel::PhysicalStorageBuffer64,
        spirv::MemoryModel::GLSL450,
    );
    b
}

/// The summing module's loads of an invocation's header ([`Header`]).
struct HeaderFields {
    /// The first operand's value count.
    first: u32,
    /// The value count of both operands.
    count: u32,
    /// The known difference, as (low, high) words.
    initial: [u32; 2],
    /// Per operand, the input word of its first value.
    values: [u32; 2],
    /// Per operand, the address of a word read in place, as (low, high) words.
    addresses: [[u32; 2]; 2],
}
impl HeaderFields {
    fn load(b: &mut Builder, uint: u32, load_header: &impl Fn(&mut Builder, u32) -> u32) -> Self {
        let [first, count, initial_low, initial_high] = [0, 1, 2, 3].map(|word| {
            let word = b.constant_bit32(uint, word);
            load_header(b, word)
        });
        let addresses = [ADDRESS_WORD, ADDRESS_WORD + 2].map(|word| {
            [word, word + 1].map(|word| {
                let word = b.constant_bit32(uint, word);
                load_header(b, word)
            })
        });
        let [stride, start] = [VALUE_STRIDE_WORDS, (VALUES_OFFSET / 4) as u32]
            .map(|value| b.constant_bit32(uint, value));
        let values = [VALUE_WORD, VALUE_WORD + 1].map(|word| {
            let word = b.constant_bit32(uint, word);
            let value = load_header(b, word);
            let value = b.i_mul(uint, None, value, stride).unwrap();
            b.i_add(uint, None, value, start).unwrap()
        });
        Self {
            first,
            count,
            initial: [initial_low, initial_high],
            values,
            addresses,
        }
    }
}

/// The summing module's interface: the input and output storage buffers of 32-bit words and
/// the invocation's ID.
struct Variables {
    word_pointer: u32,
    input: u32,
    output: u32,
    invocation: u32,
}
impl Variables {
    fn declare(b: &mut Builder, uint: u32) -> Self {
        let array = b.type_runtime_array(uint);
        b.decorate(
            array,
            spirv::Decoration::ArrayStride,
            [Operand::LiteralBit32(4)],
        );
        let block = b.type_struct([array]);
        b.decorate(block, spirv::Decoration::Block, []);
        b.member_decorate(
            block,
            0,
            spirv::Decoration::Offset,
            [Operand::LiteralBit32(0)],
        );
        let block_pointer = b.type_pointer(None, StorageClass::StorageBuffer, block);
        let word_pointer = b.type_pointer(None, StorageClass::StorageBuffer, uint);
        let input = b.variable(block_pointer, None, StorageClass::StorageBuffer, None);
        let output = b.variable(block_pointer, None, StorageClass::StorageBuffer, None);
        for (binding, buffer) in [(0, input), (1, output)] {
            b.decorate(
                buffer,
                spirv::Decoration::DescriptorSet,
                [Operand::LiteralBit32(0)],
            );
            b.decorate(
                buffer,
                spirv::Decoration::Binding,
                [Operand::LiteralBit32(binding)],
            );
        }
        let uvec3 = b.type_vector(uint, 3);
        let invocation_pointer = b.type_pointer(None, StorageClass::Input, uvec3);
        let invocation = b.variable(invocation_pointer, None, StorageClass::Input, None);
        b.decorate(
            invocation,
            spirv::Decoration::BuiltIn,
            [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
        );
        Self {
            word_pointer,
            input,
            output,
            invocation,
        }
    }
}

fn layout() -> ComputeLayout {
    ComputeLayout::new(vec![
        BufferDeclaration {
            set: 0,
            binding: 0,
            kind: BufferKind::Storage,
            access: BufferAccess::Read,
            min_size: PREDICATE_OFFSET,
        },
        BufferDeclaration {
            set: 0,
            binding: 1,
            kind: BufferKind::Storage,
            access: BufferAccess::ReadWrite,
            min_size: PREDICATES_BYTES,
        },
    ])
    .expect("fixed counter sum layout")
}

/// The 32-bit types and constants of the summing module's 64-bit arithmetic.
struct Words {
    uint: u32,
    boolean: u32,
    zero: u32,
    one: u32,
}
impl Words {
    /// The difference of the condition's operands: the known difference plus the first
    /// operand's values minus the second's, as (low, high) words. `locals` are the function
    /// variables of the value index and the running low and high words.
    fn sum(
        &self,
        b: &mut Builder,
        fields: &HeaderFields,
        locals: [u32; 3],
        load_input: &impl Fn(&mut Builder, u32) -> u32,
    ) -> [u32; 2] {
        let Self {
            uint, boolean, one, ..
        } = *self;
        let [index, low, high] = locals;
        b.store(low, fields.initial[0], None, []).unwrap();
        b.store(high, fields.initial[1], None, []).unwrap();
        let [loop_header, body, continuing, end] = [b.id(), b.id(), b.id(), b.id()];
        b.branch(loop_header).unwrap();
        b.begin_block(Some(loop_header)).unwrap();
        let i = b.load(uint, None, index, None, []).unwrap();
        let more = b.u_less_than(boolean, None, i, fields.count).unwrap();
        b.loop_merge(end, continuing, spirv::LoopControl::NONE, [])
            .unwrap();
        b.branch_conditional(more, body, end, []).unwrap();
        b.begin_block(Some(body)).unwrap();
        // The first operand's values add to the difference and the second's subtract from it.
        let adds = b.u_less_than(boolean, None, i, fields.first).unwrap();
        let address = [0, 1].map(|half| {
            b.select(
                uint,
                None,
                adds,
                fields.addresses[0][half],
                fields.addresses[1][half],
            )
            .unwrap()
        });
        let value = self.read_value(b, address, |b| {
            let stride = b.constant_bit32(uint, VALUE_STRIDE_WORDS);
            let in_second = b.i_sub(uint, None, i, fields.first).unwrap();
            let in_operand = b.select(uint, None, adds, i, in_second).unwrap();
            let start = b
                .select(uint, None, adds, fields.values[0], fields.values[1])
                .unwrap();
            let offset = b.i_mul(uint, None, in_operand, stride).unwrap();
            let word = b.i_add(uint, None, offset, start).unwrap();
            let next_word = b.i_add(uint, None, word, one).unwrap();
            [load_input(b, word), load_input(b, next_word)]
        });
        let old = [low, high].map(|word| b.load(uint, None, word, None, []).unwrap());
        let (new_low, new_high) = self.add_or_subtract(b, adds, old, value);
        b.store(low, new_low, None, []).unwrap();
        b.store(high, new_high, None, []).unwrap();
        b.branch(continuing).unwrap();
        b.begin_block(Some(continuing)).unwrap();
        let next = b.i_add(uint, None, i, one).unwrap();
        b.store(index, next, None, []).unwrap();
        b.branch(loop_header).unwrap();
        b.begin_block(Some(end)).unwrap();
        [low, high].map(|word| b.load(uint, None, word, None, []).unwrap())
    }
    /// The value at the 64-bit device `address`, as (low, high) words, where it is nonzero, and
    /// the value `copied` loads from the scratch values otherwise.
    fn read_value(
        &self,
        b: &mut Builder,
        address: [u32; 2],
        copied: impl FnOnce(&mut Builder) -> [u32; 2],
    ) -> [u32; 2] {
        let Self {
            uint,
            boolean,
            zero,
            ..
        } = *self;
        let pair_type = b.type_vector(uint, 2);
        let address_type = b.type_int(64, 0);
        let pointer_type = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, pair_type);
        let [low, high] = address;
        let either = b.bitwise_or(uint, None, low, high).unwrap();
        let in_place = b.i_not_equal(boolean, None, either, zero).unwrap();
        let [read, copy, merge] = [b.id(), b.id(), b.id()];
        b.selection_merge(merge, spirv::SelectionControl::NONE)
            .unwrap();
        b.branch_conditional(in_place, read, copy, []).unwrap();
        b.begin_block(Some(read)).unwrap();
        let pair = b.composite_construct(pair_type, None, [low, high]).unwrap();
        let address = b.bitcast(address_type, None, pair).unwrap();
        let pointer = b.convert_u_to_ptr(pointer_type, None, address).unwrap();
        let value = b
            .load(
                pair_type,
                None,
                pointer,
                Some(spirv::MemoryAccess::ALIGNED),
                [Operand::LiteralBit32(4)],
            )
            .unwrap();
        let read_value = [0, 1].map(|half| b.composite_extract(uint, None, value, [half]).unwrap());
        b.branch(merge).unwrap();
        b.begin_block(Some(copy)).unwrap();
        let copied_value = copied(b);
        b.branch(merge).unwrap();
        b.begin_block(Some(merge)).unwrap();
        [0, 1].map(|half| {
            b.phi(
                uint,
                None,
                [(read_value[half], read), (copied_value[half], copy)],
            )
            .unwrap()
        })
    }
    /// `old + value` where `adds` holds and `old - value` otherwise, on (low, high) pairs.
    fn add_or_subtract(
        &self,
        b: &mut Builder,
        adds: u32,
        old: [u32; 2],
        value: [u32; 2],
    ) -> (u32, u32) {
        let Self {
            uint,
            boolean,
            zero,
            one,
        } = *self;
        let [old_low, old_high] = old;
        let [value_low, value_high] = value;
        let sum_low = b.i_add(uint, None, old_low, value_low).unwrap();
        let carried = b.u_less_than(boolean, None, sum_low, old_low).unwrap();
        let carry = b.select(uint, None, carried, one, zero).unwrap();
        let sum_high = b.i_add(uint, None, old_high, value_high).unwrap();
        let sum_high = b.i_add(uint, None, sum_high, carry).unwrap();
        let difference_low = b.i_sub(uint, None, old_low, value_low).unwrap();
        let borrowed = b.u_less_than(boolean, None, old_low, value_low).unwrap();
        let borrow = b.select(uint, None, borrowed, one, zero).unwrap();
        let difference_high = b.i_sub(uint, None, old_high, value_high).unwrap();
        let difference_high = b.i_sub(uint, None, difference_high, borrow).unwrap();
        (
            b.select(uint, None, adds, sum_low, difference_low).unwrap(),
            b.select(uint, None, adds, sum_high, difference_high)
                .unwrap(),
        )
    }
}
