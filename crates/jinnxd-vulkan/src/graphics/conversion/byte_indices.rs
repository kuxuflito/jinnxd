//! Byte-index widening for devices without native 8-bit index support.
//!
//! The tail is the source buffer's incomplete final 32-bit word.
use super::*;
use rspirv::{
    binary::Assemble,
    dr::{Builder, Operand},
    spirv::{self, StorageClass},
};

const GROUP_SIZE: u32 = 64;
pub(super) const WORD_BYTES: u64 = 4;
const INDEX_BYTES: u64 = 2;
const INDICES_PER_WORD: u64 = WORD_BYTES / INDEX_BYTES;

/// Whether the source range reaches the buffer's tail.
pub(super) fn needs_tail(source: &BufferRange) -> bool {
    let size = source.buffer.size();
    !size.is_multiple_of(WORD_BYTES) && source.offset + source.size > size / WORD_BYTES * WORD_BYTES
}

/// Records chunked widening dispatches, copying a reached tail to a scratch word.
pub(super) fn record(
    commands: &mut dyn HelperCommands,
    program: &Arc<ShaderProgram>,
    source: &BufferRange,
    output: &Arc<NativeBuffer>,
    restart: IndexRestart,
) -> Result<()> {
    let limits = commands.device().limits();
    let alignment = limits.min_storage_buffer_offset_alignment.max(WORD_BYTES);
    let limit = u64::from(limits.max_storage_buffer_range);
    // Capacity leaves room for input alignment and the output scratch word.
    let capacity = limit
        .saturating_sub(alignment + WORD_BYTES)
        .min(limit.saturating_sub(WORD_BYTES) / INDEX_BYTES)
        / alignment
        * alignment;
    if capacity == 0 {
        return Err(Error::DeviceLimit("byte index storage descriptor range"));
    }
    let max_groups = limits.max_compute_work_group_count[0];
    if needs_tail(source) {
        let tail = source.buffer.size() / WORD_BYTES * WORD_BYTES;
        let scratch = BufferRange::new(output.clone(), output.size() - WORD_BYTES, WORD_BYTES)?;
        commands.record(RenderCommand::ClearBuffer {
            range: scratch.clone(),
            value: 0,
        })?;
        commands.record(RenderCommand::CopyBuffer {
            source: BufferRange::new(source.buffer.clone(), tail, source.buffer.size() - tail)?,
            destination: BufferRange::new(
                output.clone(),
                scratch.offset,
                source.buffer.size() - tail,
            )?,
        })?;
    }
    let mut converted = 0;
    while converted < source.size {
        let count = capacity.min(source.size - converted);
        let start = source.offset + converted;
        let base = start / alignment * alignment;
        let end = (start + count)
            .next_multiple_of(WORD_BYTES)
            .min(source.buffer.size());
        let input = BufferRange::new(source.buffer.clone(), base, end - base)?;
        let output_offset = converted * INDEX_BYTES;
        let output_size = if converted + count == source.size {
            output.size() - output_offset
        } else {
            count * INDEX_BYTES
        };
        let destination = BufferRange::new(output.clone(), output_offset, output_size)?;
        let groups = (count.div_ceil(INDICES_PER_WORD) as u32)
            .div_ceil(GROUP_SIZE)
            .min(max_groups);
        let parameters = commands.parameters(&[
            (start - base) as u32,
            count as u32,
            u32::from(restart == IndexRestart::Enabled),
            groups * GROUP_SIZE,
        ])?;
        let dispatch = super::buffer_dispatch(program, parameters, input, destination, groups);
        commands.record(RenderCommand::Dispatch(dispatch))?;
        converted += count;
    }
    Ok(())
}

struct ShaderDeclarations {
    void: u32,
    uint: u32,
    boolean: u32,
    vector: u32,
    invocation: u32,
    uniform_word: u32,
    storage_word: u32,
    parameters: u32,
    input: u32,
    output: u32,
}

/// Builds a widening shader using only 32-bit storage words.
pub(super) fn program() -> HostComputeSource {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let uint = b.type_int(32, 0);
    let boolean = b.type_bool();
    let vector = b.type_vector(uint, 3);
    let input_pointer = b.type_pointer(None, StorageClass::Input, vector);
    let invocation = b.variable(input_pointer, None, StorageClass::Input, None);
    b.decorate(
        invocation,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)],
    );
    let uniform = b.type_struct([uint; 4]);
    b.decorate(uniform, spirv::Decoration::Block, []);
    for member in 0..4 {
        b.member_decorate(
            uniform,
            member,
            spirv::Decoration::Offset,
            [Operand::LiteralBit32(member * 4)],
        );
    }
    let uniform_pointer = b.type_pointer(None, StorageClass::Uniform, uniform);
    let uniform_word = b.type_pointer(None, StorageClass::Uniform, uint);
    let parameters = b.variable(uniform_pointer, None, StorageClass::Uniform, None);
    let array = b.type_runtime_array(uint);
    b.decorate(
        array,
        spirv::Decoration::ArrayStride,
        [Operand::LiteralBit32(4)],
    );
    let storage = b.type_struct([array]);
    b.decorate(storage, spirv::Decoration::Block, []);
    b.member_decorate(
        storage,
        0,
        spirv::Decoration::Offset,
        [Operand::LiteralBit32(0)],
    );
    let storage_pointer = b.type_pointer(None, StorageClass::StorageBuffer, storage);
    let storage_word = b.type_pointer(None, StorageClass::StorageBuffer, uint);
    let input = b.variable(storage_pointer, None, StorageClass::StorageBuffer, None);
    let output = b.variable(storage_pointer, None, StorageClass::StorageBuffer, None);
    for (set, binding, buffer) in [(0, 0, parameters), (1, 1, input), (1, 2, output)] {
        b.decorate(
            buffer,
            spirv::Decoration::DescriptorSet,
            [Operand::LiteralBit32(set)],
        );
        b.decorate(
            buffer,
            spirv::Decoration::Binding,
            [Operand::LiteralBit32(binding)],
        );
    }
    let main = emit_main(
        &mut b,
        ShaderDeclarations {
            void,
            uint,
            boolean,
            vector,
            invocation,
            uniform_word,
            storage_word,
            parameters,
            input,
            output,
        },
    );
    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", [invocation]);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [GROUP_SIZE, 1, 1]);
    let layout = buffer_layout();
    // SAFETY: The module uses baseline 32-bit storage and these bindings.
    // Dispatch parameters bound input byte addresses to the source range.
    // Each invocation owns whole output words below ceil(count / 2).
    // Incomplete input words read only the separate, initialized scratch word;
    // the branch prevents a storage load outside the input's whole words.
    unsafe {
        HostComputeSource::new(
            b.module().assemble().into_boxed_slice(),
            [GROUP_SIZE, 1, 1],
            layout,
        )
    }
    .expect("fixed byte index module")
}

fn emit_main(b: &mut Builder, declarations: ShaderDeclarations) -> u32 {
    let ShaderDeclarations {
        void,
        uint,
        boolean,
        vector,
        invocation,
        uniform_word,
        storage_word,
        parameters,
        input,
        output,
    } = declarations;
    let [zero, one, two, three, eight, sixteen, byte_max, short_max] =
        [0, 1, 2, 3, 8, 16, u8::MAX as u32, u16::MAX as u32]
            .map(|value| b.constant_bit32(uint, value));
    let local_pointer = b.type_pointer(None, StorageClass::Function, uint);
    let function = b.type_function(void, []);
    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, function)
        .unwrap();
    b.begin_block(None).unwrap();
    let index = b.variable(local_pointer, None, StorageClass::Function, None);
    let global = b.load(vector, None, invocation, None, []).unwrap();
    let start = b.composite_extract(uint, None, global, [0]).unwrap();
    b.store(index, start, None, []).unwrap();
    let mut arguments = [0; 4];
    for (value, member) in arguments.iter_mut().zip([zero, one, two, three]) {
        let pointer = b
            .access_chain(uniform_word, None, parameters, [member])
            .unwrap();
        *value = b.load(uint, None, pointer, None, []).unwrap();
    }
    let [offset, count, restart, step] = arguments;
    let restart = b.i_not_equal(boolean, None, restart, zero).unwrap();
    let pairs = b.shift_right_logical(uint, None, count, one).unwrap();
    let odd = b.bitwise_and(uint, None, count, one).unwrap();
    let words = b.i_add(uint, None, pairs, odd).unwrap();
    let input_words = b.array_length(uint, None, input, 0).unwrap();
    let output_words = b.array_length(uint, None, output, 0).unwrap();
    let scratch = b.i_sub(uint, None, output_words, one).unwrap();
    let header = b.id();
    let body = b.id();
    let continuing = b.id();
    let end = b.id();
    b.branch(header).unwrap();
    b.begin_block(Some(header)).unwrap();
    let current = b.load(uint, None, index, None, []).unwrap();
    let more = b.u_less_than(boolean, None, current, words).unwrap();
    b.loop_merge(end, continuing, spirv::LoopControl::NONE, [])
        .unwrap();
    b.branch_conditional(more, body, end, []).unwrap();
    b.begin_block(Some(body)).unwrap();
    let first = b.i_mul(uint, None, current, two).unwrap();
    let second = b.i_add(uint, None, first, one).unwrap();
    let has_second = b.u_less_than(boolean, None, second, count).unwrap();
    let second = b.select(uint, None, has_second, second, first).unwrap();
    let mut packed = zero;
    for (half, relative) in [first, second].into_iter().enumerate() {
        let address = b.i_add(uint, None, offset, relative).unwrap();
        let source_word = b.shift_right_logical(uint, None, address, two).unwrap();
        let complete = b
            .u_less_than(boolean, None, source_word, input_words)
            .unwrap();
        let from_input = b.id();
        let from_scratch = b.id();
        let merge = b.id();
        b.selection_merge(merge, spirv::SelectionControl::NONE)
            .unwrap();
        b.branch_conditional(complete, from_input, from_scratch, [])
            .unwrap();
        b.begin_block(Some(from_input)).unwrap();
        let pointer = b
            .access_chain(storage_word, None, input, [zero, source_word])
            .unwrap();
        let source_value = b.load(uint, None, pointer, None, []).unwrap();
        b.branch(merge).unwrap();
        b.begin_block(Some(from_scratch)).unwrap();
        let pointer = b
            .access_chain(storage_word, None, output, [zero, scratch])
            .unwrap();
        let tail_value = b.load(uint, None, pointer, None, []).unwrap();
        b.branch(merge).unwrap();
        b.begin_block(Some(merge)).unwrap();
        let value = b
            .phi(
                uint,
                None,
                [(source_value, from_input), (tail_value, from_scratch)],
            )
            .unwrap();
        let byte = b.bitwise_and(uint, None, address, three).unwrap();
        let shift = b.i_mul(uint, None, byte, eight).unwrap();
        let value = b
            .bit_field_u_extract(uint, None, value, shift, eight)
            .unwrap();
        let marker = b.i_equal(boolean, None, value, byte_max).unwrap();
        let marker = b.logical_and(boolean, None, restart, marker).unwrap();
        let mut value = b.select(uint, None, marker, short_max, value).unwrap();
        if half == 1 {
            value = b.select(uint, None, has_second, value, zero).unwrap();
            value = b.shift_left_logical(uint, None, value, sixteen).unwrap();
        }
        packed = b.bitwise_or(uint, None, packed, value).unwrap();
    }
    let pointer = b
        .access_chain(storage_word, None, output, [zero, current])
        .unwrap();
    b.store(pointer, packed, None, []).unwrap();
    b.branch(continuing).unwrap();
    b.begin_block(Some(continuing)).unwrap();
    let next = b.i_add(uint, None, current, step).unwrap();
    b.store(index, next, None, []).unwrap();
    b.branch(header).unwrap();
    b.begin_block(Some(end)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    main
}

fn buffer_layout() -> ComputeLayout {
    ComputeLayout::new(vec![
        BufferDeclaration {
            set: 0,
            binding: 0,
            kind: BufferKind::Uniform,
            access: BufferAccess::Read,
            min_size: 16,
        },
        BufferDeclaration {
            set: 1,
            binding: 1,
            kind: BufferKind::Storage,
            access: BufferAccess::Read,
            min_size: 1,
        },
        BufferDeclaration {
            set: 1,
            binding: 2,
            kind: BufferKind::Storage,
            access: BufferAccess::ReadWrite,
            min_size: 4,
        },
    ])
    .expect("fixed byte index layout")
}
