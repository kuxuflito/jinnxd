//! Whole-program operations for recognized Turing macro instruction bytes.
//! Entries and hashes belong to the Turing ISA, independently of Maxwell HLE.
//!
//! Each operation does what its program does, in the program's order:
//! the same parameter loads, data RAM reads and writes and method writes,
//! failing where the program fails. A program whose bytes differ in any
//! way is not recognized and runs as compiled code or in the interpreter.
//! The Switch 2 graphics driver's bind and draw programs are recognized by the
//! bytes Mario Kart World uploads.
use super::{GROUP_LIMIT, Machine, MacroMemory};
use crate::macro_engine::{MacroArgument, MacroDevice};
use crate::threed_ampere::{BEGIN, END};
use crate::threed_registers::{
    BIND_CONSTANT_BUFFER, BIND_CONSTANT_BUFFER_STRIDE, FIRST_INDEX, FIRST_INSTANCE, INDEX_COUNT,
    UNIFORM_BUFFER_ADDRESS_HIGH, UNIFORM_BUFFER_ADDRESS_LOW, UNIFORM_BUFFER_DATA,
    UNIFORM_BUFFER_OFFSET, UNIFORM_BUFFER_SIZE, VERTEX_ID_BASE, VERTEX_OFFSET,
};
use crate::threed_state::{SHADER_STATE, SHADER_STATE_SIZE};
use std::collections::VecDeque;

#[derive(Clone, Copy)]
enum Kind {
    CopyDataRam,
    FillDataRam,
    InlineZeroFill,
    SelectStageConstantBuffer,
    SelectDriverConstantBuffer,
    BindConstantBuffer,
    UnbindConstantBuffer,
    DisableShaderStage,
    DrawElementsInstanced,
    DrawElementsInstancedWithBase,
}

/// The zero-fill program runs four setup groups, a LOOP, one group per
/// pair of words, and two tail groups, including the delayed end.
const ZERO_FILL_FIXED_GROUPS: u32 = 7;
const ZERO_WORDS: [u32; 256] = [0; 256];
/// Each recognized program with the hash and byte length of its code from
/// its entry group through the last group it can run.
const RECOGNIZED: [(Kind, u128, usize); 10] = [
    (Kind::CopyDataRam, 0x2318a8237d3757333ad108419cf4091b, 84),
    (Kind::FillDataRam, 0x2316f48a439e4a034170cf3366ecfe3a, 84),
    (Kind::InlineZeroFill, 0xd7c9b29e128b7c426494d3abf7441339, 96),
    (
        Kind::SelectStageConstantBuffer,
        0x591ca56250c4f1f59bddf8b87345a591,
        48,
    ),
    (
        Kind::SelectDriverConstantBuffer,
        0x747a4cae0bfb067a0d7fef7af3e78d96,
        36,
    ),
    (
        Kind::BindConstantBuffer,
        0x52ef453a3c8223750f5dc9a1697c9360,
        180,
    ),
    (
        Kind::UnbindConstantBuffer,
        0xbe3f855f97f0974f5bb007c4849d8e4c,
        120,
    ),
    (
        Kind::DisableShaderStage,
        0x451ed0c391189964181a06eecaa0ce8d,
        84,
    ),
    (
        Kind::DrawElementsInstanced,
        0x7eb776ac420feeff5161753c1b8306f6,
        120,
    ),
    (
        Kind::DrawElementsInstancedWithBase,
        0x1bd3ef333cfc2ab5bc3308e172479c6e,
        168,
    ),
];
/// The longest byte length in `RECOGNIZED`.
const LONGEST: usize = {
    let mut longest = 0;
    let mut index = 0;
    while index < RECOGNIZED.len() {
        if RECOGNIZED[index].2 > longest {
            longest = RECOGNIZED[index].2;
        }
        index += 1;
    }
    longest
};

/// Recognition for the current instruction and entry RAM of one channel.
pub(crate) struct Program {
    entries: [Option<Kind>; 128],
}

impl Program {
    pub(crate) fn recognize(code: &[u32], starts: &[u32; 128]) -> Self {
        Self {
            entries: std::array::from_fn(|index| {
                let start = (starts[index] as usize).checked_mul(3)?;
                let code = code.get(start..)?;
                let mut bytes = [0; LONGEST];
                let count = code.len().min(bytes.len() / 4);
                for (word, bytes) in code[..count].iter().zip(bytes.chunks_exact_mut(4)) {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }
                RECOGNIZED.into_iter().find_map(|(kind, hash, length)| {
                    (length <= count * 4 && xxhash_rust::xxh3::xxh3_128(&bytes[..length]) == hash)
                        .then_some(kind)
                })
            }),
        }
    }

    /// None leaves parameters untouched for the ordinary executor.
    pub(crate) fn execute<D: MacroDevice>(
        &self,
        index: u8,
        argument: u32,
        arguments: &mut VecDeque<MacroArgument>,
        memory: &mut MacroMemory,
        device: &mut D,
    ) -> Option<Result<(), D::Error>> {
        let kind = self.entries[usize::from(index)]?;
        if kind.is_driver_program() && !driver_program_runs(kind, arguments, memory) {
            return None;
        }
        if let Kind::InlineZeroFill = kind {
            let length = memory.first_fifo().unwrap_or(argument);
            if length < 16 || (length - 16) >> 3 > GROUP_LIMIT - ZERO_FILL_FIXED_GROUPS {
                return None;
            }
        }
        let mut machine = Machine::new(argument, arguments.make_contiguous(), memory);
        let result = kind.run(&mut machine, device);
        arguments.clear();
        memory.drop_loadable();
        Some(result)
    }
}

/// Whether a driver program's whole-program operation can run this call.
/// It cannot when a data RAM word is symbolic, because the operations read
/// data RAM values that are then on the GPU. It cannot when a FIFOed word
/// is loadable, because the draws' guard below reads the instance count
/// from the call's data words, which a FIFOed word would come before; the
/// other driver programs take the same fallback. An indexed draw's instance
/// loop must also end within the group limit.
fn driver_program_runs(
    kind: Kind,
    arguments: &VecDeque<MacroArgument>,
    memory: &MacroMemory,
) -> bool {
    if memory.first_fifo().is_some() || memory.has_symbolic() {
        return false;
    }
    let (fixed, instance) = match kind {
        Kind::DrawElementsInstanced => (DRAW_FIXED_GROUPS, 2),
        Kind::DrawElementsInstancedWithBase => (DRAW_WITH_BASE_FIXED_GROUPS, 2),
        _ => return true,
    };
    // The instance count is the third parameter: the call's second data word.
    arguments.get(instance - 1).is_none_or(|count| {
        u64::from(count.value) * u64::from(DRAW_INSTANCE_GROUPS) + u64::from(fixed)
            <= u64::from(GROUP_LIMIT)
    })
}

/// Groups an indexed draw program runs besides its instance loop, and the
/// groups of one loop pass.
const DRAW_FIXED_GROUPS: u32 = 6;
const DRAW_WITH_BASE_FIXED_GROUPS: u32 = 10;
const DRAW_INSTANCE_GROUPS: u32 = 4;

/// Data RAM words the driver programs read and write, by index.
mod data {
    /// The driver constant buffer of the draw parameters, as an address
    /// shifted right by 8 bits.
    pub(super) const DRIVER_BUFFER: u32 = 0x4b7;
    /// A table of the shader stages' binding buffers in the same form, by
    /// stage.
    pub(super) const STAGE_BUFFERS: u32 = 0x4bc;
    /// The size of a stage's binding buffer.
    pub(super) const STAGE_BUFFER_SIZE: u32 = 0x4c3;
    /// The stage a bind code from 8 on stands for, by code.
    pub(super) const BIND_STAGES: u32 = 0x4a0;
    /// The bound constant buffers' address and size words, two for each of
    /// four stages and 16 slots.
    pub(super) const BOUND_BUFFERS: u32 = 0x400;
    /// A word for each of 16 shader stages, each four words apart.
    pub(super) const STAGE_STATE: u32 = 0x480;
    /// A bit for each shader stage that is enabled.
    pub(super) const ENABLED_STAGES: u32 = 0x4ac;
}

/// The constant buffer size the driver buffer is selected with.
const DRIVER_BUFFER_SIZE: u32 = 0x900;
/// Bind codes below this are 3D stages; from it on they name a data RAM
/// word that holds the stage.
const FIRST_INDIRECT_BIND: i32 = 8;
/// A bound stage from this value on writes no binding.
const NO_STAGE: i32 = 15;
/// Constant buffer slots below this are the driver's; the guest's slot
/// `index` is `index + 3`.
const DRIVER_SLOTS: u32 = 3;
/// The driver constant buffer word that holds the base vertex, followed by
/// the base instance, as `UNIFORM_BUFFER_OFFSET` bytes.
const BASE_VERTEX_WORD: u32 = 0x640;
/// The instance bits of `BEGIN` after the first instance: a subsequent
/// instance.
const SUBSEQUENT_INSTANCE: u32 = 1 << 26;
const INSTANCE_FIELD: u32 = 3 << 26;

/// The `UNIFORM_BUFFER_ADDRESS_HIGH` and `_LOW` values of a buffer address
/// stored shifted right by 8 bits.
fn shifted_address(word: u32) -> (u32, u32) {
    ((word >> 24) & 0xff, (word & 0xff_ffff) << 8)
}

impl Kind {
    fn is_driver_program(self) -> bool {
        !matches!(
            self,
            Self::CopyDataRam | Self::FillDataRam | Self::InlineZeroFill
        )
    }
    fn run<D: MacroDevice>(
        self,
        machine: &mut Machine<'_>,
        device: &mut D,
    ) -> Result<(), D::Error> {
        match self {
            Self::CopyDataRam => {
                let count = machine.load()?;
                let start = machine.load()?;
                for index in 0..count {
                    let value = machine.load()?;
                    machine
                        .memory
                        .write_data(start.wrapping_add(index), value)?;
                }
            }
            Self::FillDataRam => {
                let count = machine.load()?;
                let start = machine.load()?;
                // LOOP's second ALU loads the value even for a zero count.
                let value = machine.load()?;
                machine.memory.fill_data(start, count, value)?;
            }
            Self::InlineZeroFill => {
                let length = machine.load()?;
                device.write(0x180, length)?;
                device.write(0x184, 1)?;
                // Both loads precede the address writes in their group.
                let upper = machine.load()?;
                let lower = machine.load()?;
                device.write(0x188, upper)?;
                device.write(0x18c, lower)?;
                device.write(0x1b0, 0x1011)?;
                let mut words = ((length - 16) >> 3) * 2 + 4;
                while words != 0 {
                    let count = (words as usize).min(ZERO_WORDS.len());
                    device.write_inline_data(&ZERO_WORDS[..count])?;
                    words -= count as u32;
                }
            }
            Self::SelectStageConstantBuffer => {
                let code = machine.load()?;
                let size = machine.memory.read_data(data::STAGE_BUFFER_SIZE)?;
                let buffer = machine
                    .memory
                    .read_data(data::STAGE_BUFFERS.wrapping_add(code))?;
                let (high, low) = shifted_address(buffer);
                device.write(UNIFORM_BUFFER_SIZE, size)?;
                device.write(UNIFORM_BUFFER_ADDRESS_HIGH, high)?;
                device.write(UNIFORM_BUFFER_ADDRESS_LOW, low)?;
            }
            Self::SelectDriverConstantBuffer => {
                let buffer = machine.memory.read_data(data::DRIVER_BUFFER)?;
                let (high, low) = shifted_address(buffer);
                device.write(UNIFORM_BUFFER_SIZE, DRIVER_BUFFER_SIZE)?;
                device.write(UNIFORM_BUFFER_ADDRESS_HIGH, high)?;
                let offset = machine.load()?;
                device.write(UNIFORM_BUFFER_ADDRESS_LOW, low)?;
                device.write(UNIFORM_BUFFER_OFFSET, (offset & 0x3fff_ffff) << 2)?;
            }
            Self::BindConstantBuffer => bind_constant_buffer(machine, device)?,
            Self::UnbindConstantBuffer => unbind_constant_buffer(machine, device)?,
            Self::DisableShaderStage => {
                let code = machine.load()?;
                let enabled = machine.memory.read_data(data::ENABLED_STAGES)?;
                let stage = code & 0xf;
                machine
                    .memory
                    .write_data(data::STAGE_STATE + stage * 4, 0)?;
                if enabled & 1 << stage != 0 {
                    let shader = (code >> 4) & 7;
                    device.write(SHADER_STATE + shader * SHADER_STATE_SIZE, shader << 4)?;
                }
            }
            Self::DrawElementsInstanced => {
                let topology = machine.load()?;
                let count = machine.load()?;
                let instances = machine.load()?;
                let first = machine.load()?;
                device.write(FIRST_INDEX, first)?;
                let base_vertex = machine.load()?;
                device.write(VERTEX_ID_BASE, base_vertex)?;
                device.write(VERTEX_OFFSET, base_vertex)?;
                let base_instance = machine.load()?;
                device.write(FIRST_INSTANCE, base_instance)?;
                draw_instances(topology, count, instances, device)?;
                device.write(VERTEX_ID_BASE, 0)?;
                device.write(VERTEX_OFFSET, 0)?;
                device.write(FIRST_INSTANCE, 0)?;
            }
            Self::DrawElementsInstancedWithBase => {
                let topology = machine.load()?;
                let count = machine.load()?;
                let instances = machine.load()?;
                let first = machine.load()?;
                device.write(FIRST_INDEX, first)?;
                let base_vertex = machine.load()?;
                let base_instance = machine.load()?;
                device.write(VERTEX_ID_BASE, base_vertex)?;
                device.write(VERTEX_OFFSET, base_vertex)?;
                device.write(FIRST_INSTANCE, base_instance)?;
                device.write(UNIFORM_BUFFER_OFFSET, BASE_VERTEX_WORD)?;
                device.write(UNIFORM_BUFFER_DATA, base_vertex)?;
                device.write(UNIFORM_BUFFER_DATA + 4, base_instance)?;
                draw_instances(topology, count, instances, device)?;
                device.write(VERTEX_ID_BASE, 0)?;
                device.write(VERTEX_OFFSET, 0)?;
                device.write(FIRST_INSTANCE, 0)?;
                device.write(UNIFORM_BUFFER_OFFSET, BASE_VERTEX_WORD)?;
                device.write(UNIFORM_BUFFER_DATA, 0)?;
                device.write(UNIFORM_BUFFER_DATA + 4, 0)?;
            }
        }
        Ok(())
    }
}

/// `BEGIN`, the index count and `END` for each instance, the instance bits
/// of `BEGIN` set to a subsequent instance from the second on.
fn draw_instances<D: MacroDevice>(
    topology: u32,
    count: u32,
    instances: u32,
    device: &mut D,
) -> Result<(), D::Error> {
    let mut begin = topology;
    for _ in 0..instances {
        device.write(BEGIN, begin)?;
        device.write(INDEX_COUNT, count)?;
        device.write(END, 0)?;
        begin = (begin & !INSTANCE_FIELD) | SUBSEQUENT_INSTANCE;
    }
    Ok(())
}

/// The stage a bind code names: the code itself below
/// `FIRST_INDIRECT_BIND`, else the data RAM word the code selects.
fn bound_stage(code: u32, machine: &mut Machine<'_>) -> Result<u32, crate::MacroError> {
    if !is_indirect(code) {
        return Ok(code);
    }
    machine
        .memory
        .read_data(data::BIND_STAGES.wrapping_add(code))
}

/// Whether a bind code names its stage through data RAM.
fn is_indirect(code: u32) -> bool {
    code as i32 >= FIRST_INDIRECT_BIND
}

/// The data RAM index of the address word of `index` of stage `code`'s
/// bound buffers; the size word follows it.
fn bound_buffer_word(code: u32, index: u32) -> u32 {
    data::BOUND_BUFFERS | (code & 3) << 5 | (index & 0xf) << 1
}

/// Selects the guest's constant buffer of slot `index` and binds it to the
/// stage of `code`. A code from `FIRST_INDIRECT_BIND` on also stores the
/// address and size words for the stage it names.
fn bind_constant_buffer<D: MacroDevice>(
    machine: &mut Machine<'_>,
    device: &mut D,
) -> Result<(), D::Error> {
    let code = machine.load()?;
    let index = machine.load()?;
    let address = machine.load()?;
    // The upper address byte in bits 0 to 7, the size from bit 12.
    let size_and_upper = machine.load()?;
    let stage = bound_stage(code, machine)?;
    if is_indirect(code) {
        let word = bound_buffer_word(code, index);
        machine.memory.write_data(word, address)?;
        machine.memory.write_data(word + 1, size_and_upper)?;
    }
    if stage as i32 >= NO_STAGE {
        return Ok(());
    }
    device.write(UNIFORM_BUFFER_SIZE, (size_and_upper >> 12) & 0xf_ffff)?;
    device.write(UNIFORM_BUFFER_ADDRESS_HIGH, size_and_upper & 0xff)?;
    device.write(UNIFORM_BUFFER_ADDRESS_LOW, address)?;
    device.write(
        BIND_CONSTANT_BUFFER + (stage & 7) * BIND_CONSTANT_BUFFER_STRIDE,
        1 | (index.wrapping_add(DRIVER_SLOTS) & 0xfff_ffff) << 4,
    )
}

/// Unbinds the constant buffer of slot `index` from the stage of `code`. A
/// code from `FIRST_INDIRECT_BIND` on also clears the size word stored for
/// the stage it names.
fn unbind_constant_buffer<D: MacroDevice>(
    machine: &mut Machine<'_>,
    device: &mut D,
) -> Result<(), D::Error> {
    let code = machine.load()?;
    let index = machine.load()?;
    let unbound = (index.wrapping_add(DRIVER_SLOTS) & 0xfff_ffff) << 4;
    let stage = bound_stage(code, machine)?;
    if (stage as i32) < NO_STAGE {
        device.write(
            BIND_CONSTANT_BUFFER + (stage & 7) * BIND_CONSTANT_BUFFER_STRIDE,
            unbound,
        )?;
    }
    if is_indirect(code) {
        machine
            .memory
            .write_data(bound_buffer_word(code, index) + 1, 0)?;
    }
    Ok(())
}
