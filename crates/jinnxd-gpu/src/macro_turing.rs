//! The Turing macro method expander (MME64), which Ampere's 3D and compute
//! classes run.
//!
//! An instruction group is three words, high bits first, holding two ALU
//! operations, two outputs, a predicate and an end flag. The encoding follows
//! NVIDIA's MME64 notes.
mod decode;
pub(crate) mod hle;
mod memory;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[expect(
    unsafe_code,
    reason = "native macro entries use per-call ABI bridges and shared executable publication"
)]
mod native;
mod symbols;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub(crate) use native::{Program, uses_data_ram};

use crate::macro_engine::{MacroArgument, MacroDevice, MacroError};
use decode::{Group, Operation, OutputValue, REGISTERS, Register};
pub(crate) use memory::{MacroMemory, MemoryMethod};
use std::collections::VecDeque;
use symbols::Symbols;

/// A taken branch with this offset ends the macro.
const BRANCH_EXIT: i32 = -0x1000;
/// `EXTENDED`'s only defined operands: the load barrier
/// `MME_DMA_READ_FIFOED` needs.
const EXTENDED_BARRIER: (u32, u32) = (0x1000, 1);
/// Groups one invocation may run, a bound of jinnxd's: the hardware has
/// none, and a program that never ends hangs its channel. The bound is far
/// above the longest documented loop and turns such a program into an
/// error.
const GROUP_LIMIT: u32 = 1 << 28;
/// An emitted method is 12 bits of method and four of increment; the
/// method advances within the 14-bit method space.
const METHOD_FIELD: u32 = 0xfff;
const INCREMENT_FIELD: u32 = 0xf;
const METHOD_SPACE: u32 = 0x3fff;
/// `Machine::method` before an output selects one: outside the method space.
const NO_METHOD: u32 = u32::MAX;

/// The state of one Turing macro invocation.
#[repr(C)]
struct Machine<'a> {
    registers: [u32; REGISTERS],
    /// The registers written in this invocation, a bit each.
    written: u32,
    loads: [u32; 2],
    results: [u32; 2],
    carry: u32,
    /// The current method, or `NO_METHOD` until an output selects one. A
    /// plain word, which native code reads and writes.
    method: u32,
    increment: u32,
    memory: &'a mut MacroMemory,
    /// The CALL_MME_MACRO value, the first parameter a load pops while
    /// `first_pending` is not zero; plain words, which native code reads.
    first: u32,
    first_pending: u32,
    /// The call's data words; loads take them from `next` on, in native
    /// code too. The caller drops them when the macro ends.
    arguments: &'a [MacroArgument],
    next: usize,
    /// The symbols of the invocation's symbolic values; none when every
    /// value is concrete, the only case native code and the whole-program
    /// operations run.
    symbols: Option<&'a mut Symbols>,
}

/// Where control goes after a group.
enum Flow {
    Next,
    /// A jump by a group offset; `cancels_end` clears the group's end flag.
    Jump {
        offset: i32,
        cancels_end: bool,
    },
    /// `LOOP`: run the next `body - 1` groups `count` times.
    Loop {
        count: u32,
        body: u16,
    },
    Exit,
}

/// An active `LOOP`: the group that started it, its last body group and the
/// repetitions left.
struct Repeat {
    start: usize,
    end: usize,
    remaining: u32,
}

impl<'a> Machine<'a> {
    fn new(argument: u32, arguments: &'a [MacroArgument], memory: &'a mut MacroMemory) -> Self {
        Self {
            registers: [0; REGISTERS],
            written: 0,
            loads: [0; 2],
            results: [0; 2],
            carry: 0,
            method: NO_METHOD,
            increment: 0,
            memory,
            first: argument,
            first_pending: 1,
            arguments,
            next: 0,
            symbols: None,
        }
    }
    /// The next parameter: the words the load barrier delivered, then the
    /// CALL_MME_MACRO value and the call's data words. An unread word fails:
    /// only the interpreter's symbolic runs take those.
    fn load(&mut self) -> Result<u32, MacroError> {
        match self.load_symbolic()? {
            (value, None) => Ok(value),
            (_, Some(_)) => Err(MacroError::UnreadValue),
        }
    }
    fn read(&self, group: &Group, alu: usize, register: Register) -> Result<u32, MacroError> {
        Ok(match register {
            Register::General(index) => {
                if self.written & 1 << index == 0 {
                    return Err(MacroError::UnwrittenRegister(index));
                }
                self.registers[index as usize]
            }
            Register::Zero => 0,
            Register::Immediate => group.immediates[alu] as i16 as u32,
            Register::ImmediatePair => group.immediates[1 - alu] as i16 as u32,
            Register::Immediate32 => immediate32(group),
            Register::Load0 => self.loads[0],
            Register::Load1 => self.loads[1],
        })
    }

    fn write(&mut self, register: Register, value: u32, group: &Group) -> Result<(), MacroError> {
        match register {
            Register::General(index) => {
                self.registers[index as usize] = value;
                self.written |= 1 << index;
                if let Some(symbols) = self.symbols.as_deref_mut() {
                    symbols.clear_register(index);
                }
            }
            Register::Zero => {}
            _ => return Err(MacroError::InvalidInstruction(group.word)),
        }
        Ok(())
    }

    /// The two source operands of ALU `index` of `group`.
    fn operands(&self, group: &Group, index: usize) -> Result<[u32; 2], MacroError> {
        let sources = group.alus[index].sources;
        Ok([
            self.read(group, index, sources[0])?,
            self.read(group, index, sources[1])?,
        ])
    }

    /// Runs ALU `index` of `group` on its operands `x` and `y`.
    fn alu<D: MacroDevice>(
        &mut self,
        group: &Group,
        index: usize,
        [x, y]: [u32; 2],
        device: &mut D,
    ) -> Result<Flow, D::Error> {
        let alu = group.alus[index];
        let immediate = group.immediates[index];
        let mut flow = Flow::Next;
        let result = match alu.operation {
            Operation::Add => {
                let (sum, carry) = x.overflowing_add(y);
                self.carry = u32::from(carry);
                sum
            }
            Operation::AddCarry => x.wrapping_add(y).wrapping_add(self.carry),
            Operation::Subtract => {
                let (difference, borrow) = x.overflowing_sub(y);
                self.carry = u32::from(borrow);
                difference
            }
            Operation::SubtractBorrow => x.wrapping_sub(y).wrapping_sub(self.carry),
            Operation::Multiply => {
                let product = i64::from(x as i32).wrapping_mul(i64::from(y as i32)) as u64;
                self.carry = (product >> 32) as u32;
                product as u32
            }
            Operation::MultiplyHigh => self.carry,
            Operation::MultiplyUnsigned => {
                let product = u64::from(x) * u64::from(y);
                self.carry = (product >> 32) as u32;
                product as u32
            }
            Operation::Extended => {
                if (x, y) != EXTENDED_BARRIER {
                    return Err(MacroError::InvalidInstruction(group.word).into());
                }
                self.memory.barrier();
                0
            }
            Operation::CountLeadingZeros => {
                if x == 0 {
                    return Err(MacroError::LeadingZerosOfZero(group.word).into());
                }
                x.leading_zeros()
            }
            Operation::ShiftLeft => x << (y & 31),
            Operation::ShiftRight => x >> (y & 31),
            Operation::ShiftRightArithmetic => ((x as i32) >> (y & 31)) as u32,
            Operation::And => x & y,
            Operation::Nand => !(x & y),
            Operation::Or => x | y,
            Operation::Xor => x ^ y,
            Operation::Merge => {
                let destination = u32::from(immediate >> 10);
                let bits = u32::from(immediate >> 5) & 0x1f;
                let source = u32::from(immediate) & 0x1f;
                let mask = (1u32 << bits) - 1;
                (x & !(mask << destination)) | ((y >> source) & mask) << destination
            }
            Operation::SetLess
            | Operation::SetLessUnsigned
            | Operation::SetLessEqual
            | Operation::SetLessEqualUnsigned
            | Operation::SetEqual => {
                if compare(alu.operation, x, y) {
                    u32::MAX
                } else {
                    0
                }
            }
            Operation::State => device.read(u32::from(x.wrapping_add(y) as u16) * 4)?,
            // The loop body is the `immediate - 1` groups after this one.
            Operation::Loop => {
                flow = Flow::Loop {
                    count: x,
                    body: immediate,
                };
                0
            }
            Operation::JumpAndLink => {
                flow = Flow::Jump {
                    offset: decode::jump(immediate),
                    cancels_end: false,
                };
                0
            }
            Operation::BranchLess
            | Operation::BranchLessUnsigned
            | Operation::BranchLessEqual
            | Operation::BranchLessEqualUnsigned
            | Operation::BranchEqual => {
                let branch = decode::branch(immediate);
                if compare(alu.operation, x, y) == branch.expected {
                    flow = if branch.offset == BRANCH_EXIT {
                        Flow::Exit
                    } else {
                        Flow::Jump {
                            offset: branch.offset,
                            cancels_end: branch.cancels_end,
                        }
                    };
                }
                0
            }
            Operation::DataRead => self.memory.read_data(x)?,
            Operation::DataWrite => {
                self.memory.write_data(x, y)?;
                0
            }
        };
        self.results[index] = result;
        self.write(alu.destination, result, group)?;
        if let Some(symbols) = self.symbols.as_deref_mut() {
            // A DREAD of a symbolic word reads its symbol.
            let symbol = (alu.operation == Operation::DataRead)
                .then(|| self.memory.symbol(x))
                .flatten();
            symbols.set_result(index, symbol, alu.destination);
        }
        Ok(flow)
    }

    fn output_value(&self, group: &Group, value: OutputValue) -> u32 {
        match value {
            OutputValue::None => 0,
            OutputValue::Alu(index) => self.results[index],
            OutputValue::Load(index) => self.loads[index],
            OutputValue::Immediate(index) => u32::from(group.immediates[index]),
            OutputValue::ImmediateHigh(index) => u32::from(group.immediates[index] >> 12),
            OutputValue::Immediate32 => immediate32(group),
        }
    }

    /// Runs output `index` of `group`: the method operand selects the method
    /// and increment, and the emit operand sends a value to it. A macro
    /// memory method also runs on the macro memory before the class stores
    /// it.
    fn output<D: MacroDevice>(
        &mut self,
        group: &Group,
        index: usize,
        device: &mut D,
    ) -> Result<(), D::Error> {
        let output = group.outputs[index];
        if output.method != OutputValue::None {
            let value = match self.output_symbol(output.method) {
                Some(symbol) => self.settle(symbol, device)?,
                None => self.output_value(group, output.method),
            };
            self.method = value & METHOD_FIELD;
            self.increment = (value >> 12) & INCREMENT_FIELD;
        }
        if output.emit != OutputValue::None {
            if self.method == NO_METHOD {
                return Err(MacroError::NoMethod(group.word).into());
            }
            match self.output_symbol(output.emit) {
                Some(symbol) => self.emit_symbol(self.method, symbol, device)?,
                None => self.emit(self.method, self.output_value(group, output.emit), device)?,
            }
            self.method = (self.method + self.increment) & METHOD_SPACE;
        }
        Ok(())
    }

    /// Sends `value` to `method`, a selected method: a macro memory method
    /// also runs on the macro memory before the class stores it. The caller
    /// advances the method after it.
    fn emit<D: MacroDevice>(
        &mut self,
        method: u32,
        value: u32,
        device: &mut D,
    ) -> Result<(), D::Error> {
        // The instruction RAM a macro runs from is borrowed while it runs,
        // and no source says what an upload from a macro does.
        if crate::macro_engine::is_upload_method(method * 4) {
            return Err(MacroError::UnsupportedMethod {
                offset: method * 4,
                value,
            }
            .into());
        }
        if let Some(memory_method) = MemoryMethod::decode(method * 4) {
            self.memory.method(memory_method, value, device)?;
        }
        device.write(method * 4, value)
    }
}

fn immediate32(group: &Group) -> u32 {
    u32::from(group.immediates[0]) << 16 | u32::from(group.immediates[1])
}

fn compare(operation: Operation, x: u32, y: u32) -> bool {
    match operation {
        Operation::SetLess | Operation::BranchLess => (x as i32) < (y as i32),
        Operation::SetLessUnsigned | Operation::BranchLessUnsigned => x < y,
        Operation::SetLessEqual | Operation::BranchLessEqual => (x as i32) <= (y as i32),
        Operation::SetLessEqualUnsigned | Operation::BranchLessEqualUnsigned => x <= y,
        _ => x == y,
    }
}

/// The first parameter of a call: the CALL_MME_MACRO value, or the GPU
/// address of its command word when the word was not read.
#[derive(Clone, Copy)]
pub(crate) enum First {
    Value(u32),
    Unread(u64),
}

/// Runs the macro at group `start` in instruction RAM, with `first` as its
/// first parameter and `arguments` as the rest. The parameters and
/// loadable FIFOed words the macro leaves unread are dropped when it ends,
/// so that the next call reads only its own; FIFOed words that wait for a
/// load barrier stay queued. A call with an unread parameter, or one that
/// finds a symbolic data RAM word, runs with symbolic values.
pub(crate) fn execute<D: MacroDevice>(
    code: &[u32],
    start: usize,
    first: First,
    arguments: &mut VecDeque<MacroArgument>,
    memory: &mut MacroMemory,
    device: &mut D,
) -> Result<(), D::Error> {
    let symbolic = matches!(first, First::Unread(_))
        || memory.has_symbolic()
        || arguments.iter().any(|argument| argument.unread);
    let (argument, mut symbols) = match first {
        First::Value(value) => (value, Symbols::default()),
        First::Unread(address) => (0, Symbols::with_unread_first(address)),
    };
    let mut machine = Machine::new(argument, arguments.make_contiguous(), memory);
    if symbolic {
        machine.symbols = Some(&mut symbols);
    }
    let result = run(code, start, &mut machine, device);
    arguments.clear();
    memory.drop_loadable();
    result
}

fn run<D: MacroDevice>(
    code: &[u32],
    start: usize,
    machine: &mut Machine<'_>,
    device: &mut D,
) -> Result<(), D::Error> {
    let mut ip = start;
    let mut end = false;
    let mut repeat: Option<Repeat> = None;
    for _ in 0..GROUP_LIMIT {
        let words: [u32; 3] = code
            .get(ip * 3..ip * 3 + 3)
            .and_then(|words| words.try_into().ok())
            .ok_or(MacroError::InvalidCodeAddress)?;
        let group = Group::decode(words)?;
        for index in 0..2 {
            if group.loads[index] {
                machine.load_into(index)?;
            }
        }
        let enabled =
            if !group.conditional || machine.concrete(&group, 0, group.predicate, device)? == 0 {
                group.when_zero
            } else {
                group.when_nonzero
            };
        // Both ALUs read their register operands before either writes its
        // destination, so ALU 1 reads the value ALU 0 overwrites. The carry,
        // borrow and high product pass from ALU 0 to ALU 1.
        let mut operands = [[0; 2]; 2];
        let mut sources = [[None; 2]; 2];
        for index in 0..2 {
            if enabled & 1 << index != 0 {
                operands[index] = machine.operands(&group, index)?;
                sources[index] = group.alus[index]
                    .sources
                    .map(|register| machine.symbol(register));
            }
        }
        let mut flow = Flow::Next;
        for index in 0..2 {
            if enabled & 1 << index != 0 {
                let taken = if machine.symbols.is_some() {
                    machine.symbolic_alu(&group, index, &mut operands, &mut sources, device)?
                } else {
                    machine.alu(&group, index, operands[index], device)?
                };
                if !matches!(taken, Flow::Next) {
                    flow = taken;
                }
            }
        }
        for index in 0..2 {
            if enabled & 1 << (index + 2) != 0 {
                machine.output(&group, index, device)?;
            }
        }
        if end || matches!(flow, Flow::Exit) {
            return Ok(());
        }
        end = group.end_next
            && !matches!(
                flow,
                Flow::Jump {
                    cancels_end: true,
                    ..
                }
            );
        let mut next = match flow {
            Flow::Jump { offset, .. } => ip
                .checked_add_signed(offset as isize)
                .ok_or(MacroError::InvalidCodeAddress)?,
            Flow::Loop { count, body } => {
                // Loops do not nest: the documented programs and the
                // simulator start one only when none is active.
                if repeat.is_some() {
                    return Err(MacroError::InvalidInstruction(group.word).into());
                }
                // A zero count skips the body: Mario Kart World calls a
                // macro with a zero count and no parameters for the body's
                // loads.
                if count == 0 {
                    ip + usize::from(body)
                } else {
                    repeat = Some(Repeat {
                        start: ip,
                        end: ip + usize::from(body) - 1,
                        remaining: count - 1,
                    });
                    ip + 1
                }
            }
            Flow::Next | Flow::Exit => ip + 1,
        };
        if let Some(active) = &mut repeat
            && ip == active.end
        {
            if active.remaining == 0 {
                repeat = None;
            } else {
                active.remaining -= 1;
                next = active.start + 1;
            }
        }
        ip = next;
    }
    Err(MacroError::GroupLimit.into())
}
