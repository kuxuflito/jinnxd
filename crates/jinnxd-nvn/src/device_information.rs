//! Readings of a game's own NVN driver's code at bind: its device-information table, and how
//! far an entry writes into the object it is given.
//!
//! The device-information table:
//! `nvnDeviceGetInteger` runs once per item, calls included, to its return, over a machine that
//! knows only constants, the module's code and read-only data, and the stack. Every store to the
//! output is recorded; an item is answered by the constant its last store writes when every
//! store to the output writes a constant of the output's full width. An item whose stored value,
//! or whose path to the return, depends on the device's state or the driver's data is computed
//! at run time; a store through an address the machine does not know forgets the stack, so no
//! stale stack value is read after it, and makes an output already written computed. A store
//! into the caller's stack frame can also reach the output.
//!
//! How far an entry writes: a builder's `SetDefaults` runs to its return, and an object's
//! `Initialize` to its first call, over the same machine, with the object in `x0`. The end of
//! the highest store through the object is recorded; a call whose first argument is in the object
//! and whose third is a constant, the shape of every surveyed driver's clear of a new object,
//! counts as a store of that many bytes there. At a branch whose direction depends on what the
//! machine does not know, both paths are run and the highest end over them is the extent.
//!
//! A getter's mask: `nvnMemoryPoolGetFlags` runs to its return over an object whose bytes all
//! read as ones, and the value it returns in `w0` is the mask it applies to the stored word.
//!
//! Instructions are decoded by `jinnxd-cpu`, and an integer instruction or branch whose inputs
//! are all constants runs through its execution there. The machine itself tracks only what that
//! execution cannot: addresses on the stack, in the object and of the output, and memory.
use super::module::ModuleImage;
use jinnxd_cpu::{
    a64::{
        A64State, Address as MemoryAddress, AluOperation, BitfieldOperation, Branch, Index,
        Instruction, IntegerAlu, LoadStore, MoveOperation, Nzcv, Operand, Operation, RegisterBank,
        ScalarInteger, ScalarOperation, Shift, Transfer, Width,
    },
    guest::{DecodedInstruction, ExecutionMode, GuestFeatures, SemanticOptions, Semantics},
};
use std::collections::HashMap;

/// The items read one by one. Every surveyed release bounds its items far below this; larger
/// items take the bound's path, which the item `u32::MAX` follows.
const MAX_ITEM: u32 = 0x400;
/// The instructions one item may run, calls included.
const MAX_STEPS: usize = 4096;
/// The bytes of the value `nvnDeviceGetInteger` writes.
const OUTPUT_BYTES: u8 = 4;
/// The return address of the top-level call, outside every module.
const RETURN: u64 = 0xffff_ffff_ffff_fffc;
/// Register 31, which an instruction reads as the stack pointer or the zero register.
const REGISTER_31: u8 = 31;
/// The link register.
const LINK: usize = 30;
/// What the reader decodes: every guest extension, since Switch 2 drivers return through
/// pointer-authenticated branches. Switch 1 drivers, built for ARMv8.0, run none of the
/// instructions this adds.
const DECODE: SemanticOptions = SemanticOptions {
    guest_features: GuestFeatures::nx2(),
    ..SemanticOptions::SSE2_FAST_FP
};
/// The Advanced SIMD modified-immediate class (MOVI, MVNI, ORR, BIC and FMOV with an
/// immediate), which writes only its vector register; the machine tracks no vector register.
const MODIFIED_IMMEDIATE_MASK: u32 = 0x9ff8_0400;
const MODIFIED_IMMEDIATE: u32 = 0x0f00_0400;
/// The longest clear of a new object a call is taken for; every surveyed object is smaller.
const MAX_CLEAR: u64 = 0x1_0000;
/// The paths one extent reading runs; past it the extent is unread.
const MAX_PATHS: usize = 64;

/// What the release's driver answers for one item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    Constant(u32),
    /// Computed at run time from the device's state or the driver's data.
    Computed,
    /// The code reached an instruction the reader does not run, or returned without writing
    /// the value: its module offset and its word.
    Unread {
        offset: u64,
        word: u32,
    },
}

/// The answers for every item.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Answers {
    items: Vec<Answer>,
    /// The answer for every item past `items`.
    beyond: Answer,
}

impl Answers {
    /// Runs `nvnDeviceGetInteger` at module offset `procedure` for each item.
    pub(crate) fn read(image: &ModuleImage, procedure: u64) -> Self {
        // Every item runs through the same few instructions; each is decoded once.
        let mut decoded = HashMap::new();
        let beyond = Machine::new(image, &mut decoded, procedure, u32::MAX).run();
        let mut items: Vec<Answer> = (0..=MAX_ITEM)
            .map(|item| Machine::new(image, &mut decoded, procedure, item).run())
            .collect();
        while items.last() == Some(&beyond) {
            items.pop();
        }
        Self { items, beyond }
    }
    pub(crate) fn answer(&self, item: u32) -> Answer {
        self.items
            .get(item as usize)
            .copied()
            .unwrap_or(self.beyond)
    }
    /// The items answered one by one; every later item is answered as `beyond`.
    pub(crate) fn items(&self) -> &[Answer] {
        &self.items
    }
    pub(crate) fn beyond(&self) -> Answer {
        self.beyond
    }
}

/// What the stores to the output wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Written {
    /// The last store wrote this constant, as every earlier store wrote one.
    Constant(u32),
    /// A store wrote a value the reader does not know, or only part of the output.
    Computed,
}

/// A register or stack value as far as the reader knows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Known(u64),
    /// An address on the stack, relative to the stack pointer at the call.
    Stack(u64),
    /// An address in the object in `x0`, relative to its start: never null. For
    /// `nvnDeviceGetInteger` the object is the device.
    Object(u64),
    /// The address the value is written to.
    Output,
    Unknown,
}

impl Value {
    /// The value `offset` bytes on, for a 64-bit offset; an address stays an address.
    fn moved(self, offset: u64) -> Self {
        match self {
            Self::Known(value) => Self::Known(value.wrapping_add(offset)),
            Self::Stack(base) => Self::Stack(base.wrapping_add(offset)),
            Self::Object(base) => Self::Object(base.wrapping_add(offset)),
            Self::Output if offset == 0 => Self::Output,
            Self::Output | Self::Unknown => Self::Unknown,
        }
    }
    fn is_address(self) -> bool {
        matches!(self, Self::Stack(_) | Self::Object(_) | Self::Output)
    }
}

/// A general register as an instruction names it: its number, and whether number 31 is the
/// stack pointer rather than the zero register.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Register {
    number: u8,
    stack: bool,
}
/// Where a register's value lives.
enum Slot {
    StackPointer,
    Zero,
    General(usize),
}
impl Register {
    fn slot(self) -> Slot {
        match (self.number, self.stack) {
            (REGISTER_31, true) => Slot::StackPointer,
            (REGISTER_31, false) => Slot::Zero,
            (number, _) => Slot::General(usize::from(number)),
        }
    }
    /// The register's value in `state`.
    fn get(self, state: &A64State) -> u64 {
        match self.slot() {
            Slot::StackPointer => state.sp,
            Slot::Zero => 0,
            Slot::General(index) => state.x[index],
        }
    }
    fn set(self, state: &mut A64State, value: u64) {
        match self.slot() {
            Slot::StackPointer => state.sp = value,
            Slot::Zero => {}
            Slot::General(index) => state.x[index] = value,
        }
    }
}
fn general(number: u8) -> Register {
    Register {
        number,
        stack: false,
    }
}
fn stack_or(number: u8, stack: bool) -> Register {
    Register { number, stack }
}

/// The registers an integer instruction reads and writes.
struct Operands {
    reads: [Option<Register>; 3],
    reads_flags: bool,
    destination: Option<Register>,
    sets_flags: bool,
    width: Width,
}

/// The operands of `instruction`, or None for an instruction family the machine does not run.
fn operands(instruction: Instruction) -> Option<Operands> {
    Some(match instruction {
        Instruction::AddSub(add) => Operands {
            reads: [Some(stack_or(add.source(), true)), None, None],
            reads_flags: false,
            destination: Some(stack_or(add.destination(), !add.sets_flags())),
            sets_flags: add.sets_flags(),
            width: add.width(),
        },
        Instruction::Move(wide) => Operands {
            reads: [
                (wide.operation() == MoveOperation::Keep).then(|| general(wide.destination())),
                None,
                None,
            ],
            reads_flags: false,
            destination: Some(general(wide.destination())),
            sets_flags: false,
            width: wide.width(),
        },
        Instruction::Integer(alu) => integer_operands(alu),
        Instruction::Scalar(scalar) => scalar_operands(scalar),
        // Floating-point, vector and thread-register instructions, and branches, which `step`
        // runs itself.
        _ => return None,
    })
}
fn integer_operands(alu: IntegerAlu) -> Operands {
    let (operand, reads_flags) = match alu.operand() {
        Operand::Shifted { register, .. } | Operand::Extended { register, .. } => {
            (Some(general(register)), false)
        }
        Operand::Carry { register } => (Some(general(register)), true),
        Operand::Immediate(_) => (None, false),
    };
    Operands {
        reads: [
            Some(stack_or(alu.source(), alu.source_is_sp())),
            operand,
            None,
        ],
        reads_flags,
        destination: Some(stack_or(alu.destination(), alu.destination_is_sp())),
        sets_flags: alu.sets_flags(),
        width: alu.width(),
    }
}
fn scalar_operands(scalar: ScalarInteger) -> Operands {
    let source = Some(general(scalar.source()));
    let second = Some(stack_or(scalar.second(), scalar.second_is_sp()));
    let destination = Some(general(scalar.destination()));
    let (reads, reads_flags, destination, sets_flags) = match scalar.operation() {
        ScalarOperation::Multiply { accumulator, .. } => (
            [source, second, Some(general(accumulator))],
            false,
            destination,
            false,
        ),
        ScalarOperation::Bitfield {
            kind: BitfieldOperation::Insert,
            ..
        } => ([source, destination, None], false, destination, false),
        ScalarOperation::Bitfield { .. }
        | ScalarOperation::Reverse(_)
        | ScalarOperation::Count { .. } => ([source, None, None], false, destination, false),
        ScalarOperation::Select { .. } => ([source, second, None], true, destination, false),
        ScalarOperation::Compare { immediate, .. } => (
            [source, (!immediate).then_some(second).flatten(), None],
            true,
            None,
            true,
        ),
        ScalarOperation::Address { .. } => ([None, None, None], false, destination, false),
        ScalarOperation::MultiplyHigh { .. }
        | ScalarOperation::Divide { .. }
        | ScalarOperation::Shift(_)
        | ScalarOperation::Extract(_)
        | ScalarOperation::Crc { .. }
        | ScalarOperation::GenericCode => ([source, second, None], false, destination, false),
    };
    Operands {
        reads,
        reads_flags,
        destination,
        sets_flags,
        width: scalar.width(),
    }
}

/// How a run ends early.
enum Stop {
    /// The top-level call returned.
    Returned,
    /// The path depends on something the reader does not know.
    Computed,
    Unread,
    /// The code calls a procedure, or jumps to a computed address, where the machine stops at
    /// calls.
    Called,
}

/// Whether the machine follows calls, or stops at the first one or at the first jump to a
/// computed address, such as a jump table's.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Calls {
    Follow,
    Stop,
}

/// How far an entry writes into the object in `x0`: the end of its highest store, and whether
/// the run reached its return or, where the machine stops at calls, its first call or computed
/// jump.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Extent {
    Read(u64),
    /// The code reached an instruction the reader does not run, or a path that depends on what
    /// it does not know: its module offset and its word.
    Unread {
        offset: u64,
        word: u32,
    },
}

/// The extent the entry at module offset `procedure` writes into the object in `x0`, over every
/// path through it.
pub(crate) fn written_extent(image: &ModuleImage, procedure: u64, calls: Calls) -> Extent {
    let mut decoded = HashMap::new();
    let mut machine = Machine::new(image, &mut decoded, procedure, 0);
    machine.registers[1] = Value::Unknown;
    machine.registers[2] = Value::Unknown;
    machine.calls = calls;
    machine.branches = Branches::BothPaths;
    loop {
        let (stop, offset, word) = machine.execute();
        if !matches!(stop, Some(Stop::Returned | Stop::Called)) {
            return Extent::Unread { offset, word };
        }
        let Some(path) = machine.pending.pop() else {
            return Extent::Read(machine.object_end);
        };
        machine.resume(path);
    }
}

/// The 32-bit value the getter at module offset `procedure` returns for an object in `x0` whose
/// bytes all read as ones; none when its path or its value depends on anything else.
pub(crate) fn returned_over_ones(image: &ModuleImage, procedure: u64) -> Option<u32> {
    let mut decoded = HashMap::new();
    let mut machine = Machine::new(image, &mut decoded, procedure, 0);
    machine.registers[1] = Value::Unknown;
    machine.registers[2] = Value::Unknown;
    machine.object_reads = ObjectReads::Ones;
    let (stop, ..) = machine.execute();
    match (stop, machine.registers[0]) {
        // The getter returns its value in `w0`, the low half of `x0`.
        (Some(Stop::Returned), Value::Known(value)) => Some(value as u32),
        _ => None,
    }
}

/// What a load through the object in `x0` reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ObjectReads {
    Unknown,
    /// Every byte reads as ones.
    Ones,
}

/// What the machine does at a branch whose direction depends on what it does not know.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Branches {
    /// The run stops as computed.
    Stop,
    /// The run goes on along the path not taken, and the taken path is run after it.
    BothPaths,
}

/// The machine's state at the start of a path still to run.
struct Path {
    registers: [Value; 31],
    stack_pointer: Value,
    flags: Option<Nzcv>,
    stack: Vec<(u64, u8, Value)>,
    pc: u64,
}

struct Machine<'a> {
    image: &'a ModuleImage,
    /// The decoded instruction at each module offset run so far; None for a word the decoder
    /// refuses.
    decoded: &'a mut HashMap<u64, Option<Semantics>>,
    registers: [Value; 31],
    stack_pointer: Value,
    flags: Option<Nzcv>,
    /// Stack contents: address, bytes, value.
    stack: Vec<(u64, u8, Value)>,
    /// What the stores to the output have written so far.
    written: Option<Written>,
    /// The end of the highest store through the object.
    object_end: u64,
    object_reads: ObjectReads,
    calls: Calls,
    branches: Branches,
    /// The paths still to run, and how many were started.
    pending: Vec<Path>,
    paths: usize,
    pc: u64,
}

fn sign_extend(value: u64, bits: u32) -> u64 {
    match bits {
        64 => value,
        _ => (((value << (64 - bits)) as i64) >> (64 - bits)) as u64,
    }
}
fn low_bytes(value: u64, bytes: u8) -> u64 {
    match bytes {
        8.. => value,
        _ => value & ((1u64 << (8 * u32::from(bytes))) - 1),
    }
}

impl<'a> Machine<'a> {
    fn new(
        image: &'a ModuleImage,
        decoded: &'a mut HashMap<u64, Option<Semantics>>,
        procedure: u64,
        item: u32,
    ) -> Self {
        let mut registers = [Value::Unknown; 31];
        registers[0] = Value::Object(0);
        registers[1] = Value::Known(u64::from(item));
        registers[2] = Value::Output;
        registers[LINK] = Value::Known(RETURN);
        Self {
            image,
            decoded,
            registers,
            stack_pointer: Value::Stack(0),
            flags: None,
            stack: Vec::new(),
            written: None,
            object_end: 0,
            object_reads: ObjectReads::Unknown,
            calls: Calls::Follow,
            branches: Branches::Stop,
            pending: Vec::new(),
            paths: 1,
            pc: procedure,
        }
    }

    /// Continues at the start of `path`.
    fn resume(&mut self, path: Path) {
        self.registers = path.registers;
        self.stack_pointer = path.stack_pointer;
        self.flags = path.flags;
        self.stack = path.stack;
        self.pc = path.pc;
    }

    /// At a branch to `taken` whose direction the machine does not know: under
    /// `Branches::BothPaths`, keeps the taken path to run later and goes on along the other.
    fn take_both(&mut self, taken: u64) -> Result<(), Stop> {
        if self.branches == Branches::Stop {
            return Err(Stop::Computed);
        }
        if self.paths == MAX_PATHS {
            return Err(Stop::Unread);
        }
        self.paths += 1;
        self.pending.push(Path {
            registers: self.registers,
            stack_pointer: self.stack_pointer,
            flags: self.flags,
            stack: self.stack.clone(),
            pc: taken,
        });
        self.pc += 4;
        Ok(())
    }

    fn run(mut self) -> Answer {
        let (stop, offset, word) = self.execute();
        match stop {
            Some(Stop::Returned) => match self.written {
                Some(Written::Constant(value)) => Answer::Constant(value),
                Some(Written::Computed) => Answer::Computed,
                None => Answer::Unread { offset, word },
            },
            Some(Stop::Computed) => Answer::Computed,
            Some(Stop::Unread | Stop::Called) | None => Answer::Unread { offset, word },
        }
    }

    /// Runs to a stop, or for at most `MAX_STEPS` instructions (None): how it stopped, and the
    /// module offset and word of the instruction it stopped at.
    fn execute(&mut self) -> (Option<Stop>, u64, u32) {
        for _ in 0..MAX_STEPS {
            let at = self.pc;
            let Some(word) = self
                .image
                .u32_at(at)
                .filter(|_| self.image.text().contains(&at))
            else {
                return (Some(Stop::Unread), at, 0);
            };
            if word & MODIFIED_IMMEDIATE_MASK == MODIFIED_IMMEDIATE {
                self.pc += 4;
                continue;
            }
            let semantics = *self.decoded.entry(at).or_insert_with(|| {
                DecodedInstruction::decode_with_options(ExecutionMode::A64, word, DECODE)
                    .ok()
                    .map(DecodedInstruction::semantics)
            });
            let stop = match semantics {
                Some(semantics) => self.step(semantics),
                None => Err(Stop::Unread),
            };
            if let Err(stop) = stop {
                return (Some(stop), at, word);
            }
        }
        (None, self.pc, self.image.u32_at(self.pc).unwrap_or(0))
    }

    /// Runs one instruction.
    fn step(&mut self, semantics: Semantics) -> Result<(), Stop> {
        match semantics {
            Semantics::A64(Instruction::Branch(branch)) => return self.branch(branch),
            Semantics::A64(instruction) => {
                let operands = operands(instruction).ok_or(Stop::Unread)?;
                self.compute(instruction, &operands);
            }
            Semantics::Memory(access) => self.access(access),
            Semantics::Noop | Semantics::Barrier => {}
            _ => return Err(Stop::Unread),
        }
        self.pc += 4;
        Ok(())
    }

    fn read(&self, register: Register, width: Width) -> Value {
        let value = match register.slot() {
            Slot::StackPointer => self.stack_pointer,
            Slot::Zero => Value::Known(0),
            Slot::General(index) => self.registers[index],
        };
        match (width, value) {
            (Width::W32, Value::Known(value)) => Value::Known(value & 0xffff_ffff),
            (Width::W32, _) => Value::Unknown,
            (Width::X64, value) => value,
        }
    }
    fn write(&mut self, register: Register, width: Width, value: Value) {
        let value = match (width, value) {
            (Width::W32, Value::Known(value)) => Value::Known(value & 0xffff_ffff),
            (Width::W32, _) => Value::Unknown,
            (Width::X64, value) => value,
        };
        match register.slot() {
            Slot::StackPointer => self.stack_pointer = value,
            Slot::Zero => {}
            Slot::General(index) => self.registers[index] = value,
        }
    }

    /// A state holding the constant registers `known` and the flags, or None when one of them
    /// or the flags the instruction reads is not a constant.
    fn state(&self, known: &[Option<Register>], reads_flags: bool) -> Option<A64State> {
        let mut state = A64State::default();
        for register in known.iter().flatten() {
            let Value::Known(value) = self.read(*register, Width::X64) else {
                return None;
            };
            register.set(&mut state, value);
        }
        if reads_flags {
            state.set_nzcv(self.flags?);
        }
        Some(state)
    }

    /// Runs an integer instruction: through `jinnxd-cpu` when its inputs are constants, and
    /// over addresses for the forms that move one.
    fn compute(&mut self, instruction: Instruction, operands: &Operands) {
        let (value, flags) = match self.state(&operands.reads, operands.reads_flags) {
            Some(mut state) => {
                instruction.execute(self.pc, &mut state);
                (
                    operands
                        .destination
                        .map(|destination| Value::Known(destination.get(&state))),
                    Some(state.nzcv()),
                )
            }
            None => self.compute_address(instruction, operands),
        };
        if operands.sets_flags {
            self.flags = flags;
        }
        if let (Some(destination), Some(value)) = (operands.destination, value) {
            self.write(destination, operands.width, value);
        } else if let Some(destination) = operands.destination {
            self.write(destination, operands.width, Value::Unknown);
        }
    }
    /// An add or subtract that moves an address by a constant, a move of an address, or
    /// nothing known: the destination's value and the flags.
    fn compute_address(
        &self,
        instruction: Instruction,
        operands: &Operands,
    ) -> (Option<Value>, Option<Nzcv>) {
        let [Some(source), rest @ ..] = operands.reads else {
            return (None, None);
        };
        let base = self.read(source, operands.width);
        let moves = match instruction {
            Instruction::AddSub(_) => true,
            Instruction::Integer(alu) => {
                matches!(alu.operation(), AluOperation::Add | AluOperation::Subtract)
            }
            _ => false,
        };
        if moves && base.is_address() && operands.width == Width::X64 {
            // The instruction run with the address taken as zero gives the offset it adds.
            let Some(mut state) = self.state(&[None, rest[0], rest[1]], operands.reads_flags)
            else {
                return (None, None);
            };
            source.set(&mut state, 0);
            instruction.execute(self.pc, &mut state);
            let offset = operands
                .destination
                .map_or(0, |destination| destination.get(&state));
            // A user-space address minus zero is positive and nonzero, with no borrow; any other
            // compare of an address depends on where the address is.
            let flags = self.subtracts_zero(instruction).then_some(Nzcv {
                carry: true,
                ..Nzcv::default()
            });
            return (Some(base.moved(offset)), flags);
        }
        if let Instruction::Integer(alu) = instruction
            && alu.operation() == AluOperation::Or
            && !alu.sets_flags()
            && matches!(source.slot(), Slot::Zero)
            && let Operand::Shifted {
                register,
                shift: Shift::Left,
                amount: 0,
                invert: false,
            } = alu.operand()
        {
            // `mov xd, xm`, which moves addresses too.
            return (Some(self.read(general(register), operands.width)), None);
        }
        (None, None)
    }
    /// Whether `instruction` subtracts a constant zero: an immediate 0, or a register that
    /// holds 0, shifted or extended.
    fn subtracts_zero(&self, instruction: Instruction) -> bool {
        match instruction {
            Instruction::AddSub(add) => {
                add.operation() == Operation::Subtract && add.immediate() == 0
            }
            Instruction::Integer(alu) => {
                alu.operation() == AluOperation::Subtract
                    && matches!(
                        alu.operand(),
                        Operand::Shifted { register, .. } | Operand::Extended { register, .. }
                            if self.read(general(register), Width::X64) == Value::Known(0)
                    )
            }
            _ => false,
        }
    }

    /// The address a load or store accesses, after writing back its base.
    fn address(&mut self, address: MemoryAddress) -> Value {
        match address {
            MemoryAddress::Immediate { base, offset, mode } => {
                let base = stack_or(base, true);
                let value = self.read(base, Width::X64);
                let moved = value.moved(offset as u64);
                match mode {
                    Index::Offset => moved,
                    Index::Pre => {
                        self.write(base, Width::X64, moved);
                        moved
                    }
                    Index::Post => {
                        self.write(base, Width::X64, moved);
                        value
                    }
                }
            }
            MemoryAddress::Register {
                base,
                index,
                extension,
                shift,
            } => {
                let base = self.read(stack_or(base, true), Width::X64);
                let Value::Known(index) = self.read(general(index), Width::X64) else {
                    return Value::Unknown;
                };
                // UXTW, LSL, SXTW and SXTX.
                let index = match extension {
                    2 => index & 0xffff_ffff,
                    6 => sign_extend(index, 32),
                    _ => index,
                };
                base.moved(index << shift)
            }
            MemoryAddress::Literal(offset) => Value::Known(self.pc.wrapping_add(offset as u64)),
        }
    }
    fn load(&self, address: Value, bytes: u8) -> Value {
        match address {
            Value::Known(at) => {
                let Some(end) = at.checked_add(u64::from(bytes)) else {
                    return Value::Unknown;
                };
                match (bytes, self.image.pointer_at(at)) {
                    (8, Some(target)) => Value::Known(target),
                    // Part of a pointer the module relocates holds what the loader left there.
                    _ if self.image.relocates_within(at..end) => Value::Unknown,
                    (..=8, _) if self.image.is_fixed(at, u64::from(bytes)) => {
                        let mut value = [0u8; 8];
                        match self.image.bytes(at..end) {
                            Some(read) => {
                                value[..read.len()].copy_from_slice(read);
                                Value::Known(u64::from_le_bytes(value))
                            }
                            None => Value::Unknown,
                        }
                    }
                    _ => Value::Unknown,
                }
            }
            Value::Stack(at) => self
                .stack
                .iter()
                .rev()
                .find(|&&(slot, width, _)| slot == at && width >= bytes)
                .map_or(Value::Unknown, |&(_, width, value)| match value {
                    Value::Known(value) if width > bytes => Value::Known(low_bytes(value, bytes)),
                    value if width == bytes => value,
                    _ => Value::Unknown,
                }),
            Value::Object(_) if self.object_reads == ObjectReads::Ones => {
                Value::Known(low_bytes(u64::MAX, bytes))
            }
            _ => Value::Unknown,
        }
    }
    /// Stores `value`. A store to the output is recorded. A store through an unknown address may
    /// land on the stack or on the output, so it forgets every stack value and makes an output
    /// already written computed; so does a store into the caller's frame, at or above the stack
    /// pointer at the call, which may hold the output. Before the output is written such a store
    /// changes nothing the answer rests on: a later store to the output overwrites all of it,
    /// and without one the item is unread. Stores to the object, whose highest end is recorded,
    /// and to known addresses reach neither the stack nor the output.
    fn store(&mut self, address: Value, bytes: u8, value: Value) {
        let value = match value {
            Value::Known(value) => Value::Known(low_bytes(value, bytes)),
            value if bytes >= 8 => value,
            _ => Value::Unknown,
        };
        match address {
            Value::Output => {
                self.written = match (self.written, value) {
                    (Some(Written::Computed), _) => Some(Written::Computed),
                    (_, Value::Known(value)) if bytes == OUTPUT_BYTES => {
                        Some(Written::Constant(value as u32))
                    }
                    _ => Some(Written::Computed),
                };
            }
            Value::Stack(at) => {
                let end = at.wrapping_add(u64::from(bytes));
                if (end as i64) > 0 {
                    self.forget_output();
                }
                self.stack.retain(|&(slot, width, _)| {
                    slot.wrapping_add(u64::from(width)) <= at || end <= slot
                });
                self.stack.push((at, bytes, value));
            }
            Value::Unknown => {
                self.stack.clear();
                self.forget_output();
            }
            Value::Object(at) => {
                self.object_end = self.object_end.max(at.saturating_add(u64::from(bytes)));
            }
            Value::Known(_) => {}
        }
    }
    /// Records a call that clears `x2` bytes at `x0` inside the object.
    fn record_clear(&mut self) {
        if let (Value::Object(at), Value::Known(length)) = (self.registers[0], self.registers[2])
            && length <= MAX_CLEAR
        {
            self.object_end = self.object_end.max(at + length);
        }
    }
    fn forget_output(&mut self) {
        self.written = self.written.map(|_| Written::Computed);
    }

    /// Runs a load or store of one register or a pair.
    fn access(&mut self, access: LoadStore) {
        let bytes = access.bytes();
        let address = self.address(access.address());
        for (index, register) in access.registers()[..usize::from(access.count())]
            .iter()
            .enumerate()
        {
            let at = address.moved(index as u64 * u64::from(bytes));
            let register = general(*register);
            match (access.transfer(), access.bank()) {
                (Transfer::Store, RegisterBank::Integer) => {
                    let value = self.read(register, Width::X64);
                    self.store(at, bytes, value);
                }
                (Transfer::Store, RegisterBank::Vector) => self.store(at, bytes, Value::Unknown),
                (_, RegisterBank::Vector) => {}
                (transfer, RegisterBank::Integer) => {
                    let value = match (self.load(at, bytes), transfer) {
                        (Value::Known(value), Transfer::LoadSigned64) => {
                            Value::Known(sign_extend(value, 8 * u32::from(bytes)))
                        }
                        (Value::Known(value), Transfer::LoadSigned32) => {
                            Value::Known(sign_extend(value, 8 * u32::from(bytes)) & 0xffff_ffff)
                        }
                        (value, _) => value,
                    };
                    self.write(register, Width::X64, value);
                }
            }
        }
    }

    /// Runs a branch, which sets the PC itself: through `jinnxd-cpu` when what it tests is a
    /// constant.
    fn branch(&mut self, branch: Branch) -> Result<(), Stop> {
        let calls = matches!(
            branch,
            Branch::Direct { link: true, .. } | Branch::Register { link: true, .. }
        );
        if calls && self.calls == Calls::Stop {
            self.record_clear();
            return Err(Stop::Called);
        }
        let (tested, reads_flags, offset) = match branch {
            Branch::Direct { link, offset } => {
                if link {
                    self.registers[LINK] = Value::Known(self.pc + 4);
                }
                (None, false, offset)
            }
            Branch::Conditional { offset, .. } => (None, true, offset),
            Branch::Compare {
                register,
                nonzero,
                offset,
                ..
            } => {
                // An address is never null.
                if self.read(general(register), Width::X64).is_address() {
                    self.pc = match nonzero {
                        true => self.pc.wrapping_add(offset as u64),
                        false => self.pc + 4,
                    };
                    return Ok(());
                }
                (Some(general(register)), false, offset)
            }
            Branch::Test {
                register, offset, ..
            } => (Some(general(register)), false, offset),
            Branch::Register { register, link } => {
                let target = self.read(general(register), Width::X64);
                if link {
                    self.registers[LINK] = Value::Known(self.pc + 4);
                }
                return match target {
                    Value::Known(RETURN) => Err(Stop::Returned),
                    Value::Known(target) => {
                        self.pc = target;
                        Ok(())
                    }
                    _ if self.calls == Calls::Stop => Err(Stop::Called),
                    _ => Err(Stop::Unread),
                };
            }
        };
        let Some(mut state) = self.state(&[tested], reads_flags) else {
            return self.take_both(self.pc.wrapping_add(offset as u64));
        };
        self.pc = Instruction::Branch(branch).execute(self.pc, &mut state);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Answer, Answers, ModuleImage};

    /// Where the routine starts, and the module's segments: code, read-only data, data.
    const PROCEDURE: usize = 0x40;
    const READ_ONLY: usize = 0x100;
    const DATA: usize = 0x200;
    const END: usize = 0x300;
    const MOD0: usize = 0x10;

    /// The answers of an `nvnDeviceGetInteger` whose code is `code`, in a module that holds
    /// nothing else.
    fn answers(code: &[u32]) -> Answers {
        let mut bytes = vec![0; END];
        bytes[4..8].copy_from_slice(&(MOD0 as u32).to_le_bytes());
        bytes[MOD0..MOD0 + 4].copy_from_slice(b"MOD0");
        // An empty dynamic section at the start of the data.
        bytes[MOD0 + 4..MOD0 + 8].copy_from_slice(&((DATA - MOD0) as u32).to_le_bytes());
        for (index, word) in code.iter().enumerate() {
            let at = PROCEDURE + 4 * index;
            bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        let image = ModuleImage::new(bytes, [0..READ_ONLY as u64, READ_ONLY as u64..DATA as u64])
            .expect("the module has a dynamic section");
        Answers::read(&image, PROCEDURE as u64)
    }

    // Arguments: x0 the device, w1 the item, x2 the output.
    const RET: u32 = 0xd65f_03c0;
    const STR_WZR_X2: u32 = 0xb900_005f;
    const MOV_W8_7: u32 = 0x5280_00e8;
    const STR_W8_X2: u32 = 0xb900_0048;

    #[test]
    fn an_authenticated_return_ends_the_procedure() {
        // RETAA and RETAB, which Switch 2 drivers return with.
        for retaa_or_retab in [0xd65f_0bff, 0xd65f_0fff] {
            let answers = answers(&[MOV_W8_7, STR_W8_X2, retaa_or_retab]);
            assert_eq!(
                answers.answer(0),
                Answer::Constant(7),
                "{retaa_or_retab:#010x}"
            );
        }
    }

    #[test]
    fn an_item_is_answered_by_its_last_store_to_the_output() {
        let answers = answers(&[STR_WZR_X2, MOV_W8_7, STR_W8_X2, RET]);
        assert_eq!(answers.answer(0), Answer::Constant(7));
    }

    #[test]
    fn a_store_through_an_unknown_pointer_may_rewrite_the_output() {
        let answers = answers(&[
            MOV_W8_7,
            STR_W8_X2,
            0xf940_0009, // ldr x9, [x0]: a pointer the device holds
            0xb900_013f, // str wzr, [x9]: which may point at the output
            RET,
        ]);
        assert_eq!(answers.answer(0), Answer::Computed);
    }

    #[test]
    fn an_address_compared_with_nonzero_has_unknown_flags() {
        let answers = answers(&[
            0xd280_00a9, // mov x9, #5
            0xeb09_001f, // cmp x0, x9
            0x5400_0082, // b.hs 4 instructions on
            0x5280_0028, // mov w8, #1
            STR_W8_X2,
            RET,
            0x5280_0048, // mov w8, #2
            STR_W8_X2,
            RET,
        ]);
        assert_eq!(answers.answer(0), Answer::Computed);
    }

    #[test]
    fn a_store_through_an_unknown_pointer_forgets_the_stack() {
        let answers = answers(&[
            0xd100_43ff, // sub sp, sp, #16
            0x5280_00a8, // mov w8, #5
            0xb900_03e8, // str w8, [sp]
            0xf940_0009, // ldr x9, [x0]: a pointer the device holds
            0xb900_013f, // str wzr, [x9]: which may point at the stack
            0xb940_03e8, // ldr w8, [sp]
            STR_W8_X2,
            0x9100_43ff, // add sp, sp, #16
            RET,
        ]);
        assert_eq!(answers.answer(0), Answer::Computed);
    }
}
