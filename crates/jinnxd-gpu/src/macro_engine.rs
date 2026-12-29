use crate::GpuArchitecture;
use crate::macro_hle::{KnownMacro, recognize_macro};
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
use crate::macro_native::NativeCode;
use crate::macro_turing::{MacroMemory, MemoryMethod};
#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
struct NativeCode;
#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
impl NativeCode {
    fn compile(_: &[u32]) -> Result<Self, MacroError> {
        Err(MacroError::NativeUnsupported)
    }
    fn run<D: MacroDevice>(
        &mut self,
        _: u32,
        _: &mut VecDeque<MacroArgument>,
        _: &mut D,
    ) -> Result<(), D::Error> {
        Err(MacroError::NativeUnsupported.into())
    }
}
use std::collections::VecDeque;

/// The registers a macro reads and writes.
pub trait MacroDevice {
    type Error: From<MacroError>;
    fn read(&mut self, byte_offset: u32) -> Result<u32, Self::Error>;
    fn write(&mut self, byte_offset: u32, value: u32) -> Result<(), Self::Error>;
    /// Emits consecutive inline upload data words to the selected engine.
    /// A device may batch them while preserving preceding method writes.
    fn write_inline_data(&mut self, words: &[u32]) -> Result<(), Self::Error> {
        for &word in words {
            self.write(0x1b4, word)?;
        }
        Ok(())
    }
    /// Whether the device runs the recognized macro `kind` itself; otherwise
    /// the macro's code runs.
    fn supports_hle(&self, _kind: KnownMacro) -> bool {
        false
    }
    /// Runs the recognized macro `kind`, called as macro `index`, with its
    /// first argument and the rest of its arguments, on a device whose
    /// `supports_hle` accepts it.
    fn execute_hle(
        &mut self,
        _kind: KnownMacro,
        _index: u8,
        _argument: u32,
        _arguments: &mut VecDeque<MacroArgument>,
    ) -> Result<(), Self::Error> {
        Err(MacroError::UnsupportedHle.into())
    }
    /// Fills `words` from guest memory at GPU address `address` for a
    /// macro DMA method, after the work before the method took effect.
    fn dma_read(&mut self, _address: u64, _words: &mut [u32]) -> Result<(), Self::Error> {
        Err(MacroError::DmaUnavailable.into())
    }
    /// Writes `words` to guest memory at GPU address `address` for a macro
    /// DMA method, after the work before the method took effect.
    fn dma_write(&mut self, _address: u64, _words: &[u32]) -> Result<(), Self::Error> {
        Err(MacroError::DmaUnavailable.into())
    }
    /// Reads command words a macro took unread, as their buffer's read
    /// would have.
    fn read_command(&mut self, address: u64, words: &mut [u32]) -> Result<(), Self::Error> {
        self.dma_read(address, words)
    }
    /// The value of symbolic data RAM word `word`, read from its home once
    /// the work before the macro wrote it.
    fn read_data_ram(&mut self, _word: u16) -> Result<u32, Self::Error> {
        Err(MacroError::UnreadValue.into())
    }
    /// Whether the method at `byte_offset` keeps a symbolic value; a macro
    /// reads the value for any other.
    fn keeps_symbol(&self, _byte_offset: u32) -> bool {
        false
    }
    /// Sends the value of `symbol` to the method at `byte_offset`, which
    /// `keeps_symbol` accepted.
    fn write_symbol(&mut self, _byte_offset: u32, _symbol: MacroSymbol) -> Result<(), Self::Error> {
        Err(MacroError::UnreadValue.into())
    }
    /// Copies the value of `symbol` into the home of data RAM word `word`.
    fn store_symbol(&mut self, _word: u16, _symbol: MacroSymbol) -> Result<(), Self::Error> {
        Err(MacroError::UnreadValue.into())
    }
}

/// A Turing macro value the front has not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacroSymbol {
    /// The command word at this GPU address, an unread parameter.
    Command(u64),
    /// The data RAM word at this index, whose home in the channel's macro
    /// value buffer holds it.
    DataRam(u16),
}

/// The engine operations that recognized macros run in place of their code.
pub(crate) trait HleDevice: MacroDevice {
    /// Selects the shader offset for a stage.
    fn set_shader_offset(&mut self, stage: u32, offset: u32) -> Result<(), Self::Error>;
    /// Selects the uniform buffer and optional write offset.
    fn set_uniform_buffer(
        &mut self,
        size: u32,
        address: u64,
        offset: Option<u32>,
    ) -> Result<(), Self::Error>;
    /// Selects the index buffer address and element type.
    fn set_index_buffer(&mut self, address: u64, index_type: u32) -> Result<(), Self::Error>;
    /// Sets blend enables for eight render targets.
    fn set_blend_enable(&mut self, values: [u32; 8]) -> Result<(), Self::Error>;
    /// Sets color masks for eight render targets.
    fn set_color_masks(&mut self, values: [u32; 8]) -> Result<(), Self::Error>;
    /// Clears the requested attachments and layers.
    fn clear(&mut self, argument: u32, layers: u32) -> Result<(), Self::Error>;
    /// Issues a direct or indirect draw with the selected primitive.
    fn draw(&mut self, draw: crate::GuestDraw, primitive: u32) -> Result<(), Self::Error>;
    /// Whether the GPU modified the guest memory at `address`.
    fn buffer_modified(&mut self, address: u64, size: u64) -> Result<bool, Self::Error>;
    /// Reads a word of guest memory through the GPU's view of it.
    fn read_memory(&mut self, address: u64) -> Result<u32, Self::Error>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacroError {
    InvalidIndex,
    InvalidCodeAddress,
    InvalidInstruction(u32),
    /// A Turing macro loaded a parameter when none was queued.
    MissingArgument,
    /// A Turing macro read a register it had not written.
    UnwrittenRegister(u8),
    /// A Turing macro emitted a value before selecting a method; the
    /// group's first word.
    NoMethod(u32),
    /// A Turing `CLZ` of zero, which the documents leave undefined; the
    /// group's first word.
    LeadingZerosOfZero(u32),
    /// A Turing macro ran more groups than one invocation may.
    GroupLimit,
    /// A data RAM access of `count` words from `word` passed its end.
    DataRamRange {
        word: u32,
        count: u32,
    },
    /// `SET_MME_DATA_FIFO_CONFIG` selected an undefined FIFO size.
    LoadFifoSize(u32),
    /// The load FIFO, holding `queued` of its `capacity` words, has no room
    /// for `requested` more.
    LoadFifoOverflow {
        queued: u32,
        requested: u32,
        capacity: u32,
    },
    /// A macro DMA method's guest address is not word aligned.
    DmaAlignment(u64),
    /// The device has no guest memory for macro DMA methods.
    DmaUnavailable,
    /// A macro memory method whose operation jinnxd does not know, or a
    /// macro upload method a running macro emitted.
    UnsupportedMethod {
        offset: u32,
        value: u32,
    },
    UnsupportedHle,
    /// A device that cannot read the front's symbolic values met one.
    UnreadValue,
    NativeUnsupported,
    NativeEncoding,
    NativeMapping,
    NativeProtection,
    NativeCacheFlush,
    NativeRegistration,
}
impl std::fmt::Display for MacroError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for MacroError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MacroArgument {
    pub address: u64,
    pub value: u32,
    /// The command word at `address` was not read: `value` is zero and the
    /// macro takes the word as a symbolic value.
    pub unread: bool,
}

#[derive(Clone, Copy)]
enum ExecutionStrategy {
    Hle {
        kind: KnownMacro,
        fallback_jit: bool,
    },
    Jit,
    Interpreter,
    /// Ampere's Turing macro interpreter.
    Turing,
}
impl ExecutionStrategy {
    fn hle(self) -> Option<KnownMacro> {
        match self {
            Self::Hle { kind, .. } => Some(kind),
            _ => None,
        }
    }
    fn jit(self) -> bool {
        match self {
            Self::Hle { fallback_jit, .. } => fallback_jit,
            Self::Jit => true,
            Self::Interpreter | Self::Turing => false,
        }
    }
}

#[derive(Default)]
struct Invocation {
    argument: u32,
    /// The GPU address of the start word when it was not read; `argument`
    /// is then zero.
    unread_argument: Option<u64>,
    initialized: bool,
    pending: bool,
    arguments: VecDeque<MacroArgument>,
    machine: Option<Machine>,
    native: Option<Box<NativeCode>>,
    strategy: Option<ExecutionStrategy>,
}

/// Words in a channel's macro instruction RAM.
pub(crate) const INSTRUCTION_RAM_WORDS: usize = 0x10000;

/// Channel-local instruction and entry point RAM. Maxwell executor selection
/// lasts until rebind. Turing native code follows uploads and entry bindings;
/// the optional interpreters fetch live instruction RAM.
pub struct MacroEngine {
    code: Box<[u32; INSTRUCTION_RAM_WORDS]>,
    starts: [u32; 128],
    code_pointer: u32,
    start_pointer: u32,
    invocations: [Invocation; 128],
    hle_enabled: bool,
    jit_enabled: bool,
    indirect_count: bool,
    /// The channel's next command buffers whose words are read without a
    /// tracking flush: an indirect draw macro does not consume its parameter
    /// buffer, which follows it in the channel's stream and may have been
    /// written by a shader.
    flush_skips: u32,
    /// The macro ISA: Maxwell's, or Turing's on Ampere.
    architecture: GpuArchitecture,
    /// The Turing data RAM, load FIFO and DMA addresses.
    memory: MacroMemory,
    turing_program: Option<Box<crate::macro_turing::Program>>,
    turing_hle: Option<Box<crate::macro_turing::hle::Program>>,
    /// For each Turing entry, whether its reachable code reads or writes
    /// data RAM; computed by the first execution that finds a symbolic data
    /// RAM word since the last code or start address upload.
    data_ram_users: Option<Box<[bool; 128]>>,
}
impl MacroEngine {
    pub fn new(architecture: GpuArchitecture) -> Self {
        Self {
            architecture,
            memory: MacroMemory::new(),
            turing_program: None,
            turing_hle: None,
            data_ram_users: None,
            code: Box::new([0; INSTRUCTION_RAM_WORDS]),
            starts: [0; 128],
            code_pointer: 0,
            start_pointer: 0,
            invocations: std::array::from_fn(|_| Invocation::default()),
            hle_enabled: true,
            jit_enabled: true,
            indirect_count: false,
            flush_skips: 0,
        }
    }
    pub fn set_hle_enabled(&mut self, enabled: bool, indirect_count: bool) {
        self.hle_enabled = enabled;
        self.indirect_count = indirect_count;
    }
    /// Maxwell entries keep their strategy until rebound; Turing calls use
    /// the selected execution mode immediately.
    pub fn set_jit_enabled(&mut self, enabled: bool) {
        self.jit_enabled = enabled;
    }
    /// Whether the channel's next command buffer is read with a tracking
    /// flush; each call accounts for one buffer.
    pub(crate) fn flushes_next_buffer(&mut self) -> bool {
        match self.flush_skips.checked_sub(1) {
            Some(remaining) => {
                self.flush_skips = remaining;
                false
            }
            None => true,
        }
    }
    pub fn write_upload(&mut self, byte_offset: u32, value: u32) -> Result<bool, MacroError> {
        match byte_offset {
            0x114 => {
                self.code_pointer = value.wrapping_mul(Self::instruction_words(self.architecture))
            }
            0x118 => {
                let slot = self
                    .code
                    .get_mut(self.code_pointer as usize)
                    .ok_or(MacroError::InvalidCodeAddress)?;
                *slot = value;
                self.turing_program = None;
                self.turing_hle = None;
                self.data_ram_users = None;
                self.code_pointer = self.code_pointer.wrapping_add(1);
            }
            0x11c => self.start_pointer = value,
            0x120 => {
                let slot = self
                    .starts
                    .get_mut(self.start_pointer as usize)
                    .ok_or(MacroError::InvalidIndex)?;
                *slot = value;
                self.invocations[self.start_pointer as usize] = Invocation::default();
                self.turing_program = None;
                self.turing_hle = None;
                self.data_ram_users = None;
                self.start_pointer = self.start_pointer.wrapping_add(1);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
    /// Words of one instruction, the unit of the instruction and start
    /// address RAM pointers: Turing's are three-word groups.
    fn instruction_words(architecture: GpuArchitecture) -> u32 {
        match architecture {
            GpuArchitecture::Maxwell => 1,
            GpuArchitecture::Ampere => 3,
        }
    }
    /// Takes a 3D or compute class write of a macro method, which only the
    /// Ampere classes carry: an upload, which the engine keeps (true), or
    /// a macro memory method, which runs here and which the class then
    /// stores (false). Other writes are left to the class.
    #[cold]
    #[inline(never)]
    pub(crate) fn write_class_method<D: MacroDevice>(
        &mut self,
        byte_offset: u32,
        value: u32,
        device: &mut D,
    ) -> Result<bool, D::Error> {
        if self.architecture != GpuArchitecture::Ampere {
            return Ok(false);
        }
        if let Some(method) = MemoryMethod::decode(byte_offset) {
            self.memory.method(method, value, device)?;
            return Ok(false);
        }
        Ok(self.write_upload(byte_offset, value)?)
    }
    pub fn start(&mut self, index: u8, value: u32) -> Result<(), MacroError> {
        self.start_with(index, value, None)
    }
    /// Starts macro `index` with the command word at `address`, which was
    /// not read, as its first parameter.
    pub(crate) fn start_unread(&mut self, index: u8, address: u64) -> Result<(), MacroError> {
        self.start_with(index, 0, Some(address))
    }
    fn start_with(&mut self, index: u8, value: u32, unread: Option<u64>) -> Result<(), MacroError> {
        let invocation = self
            .invocations
            .get_mut(index as usize)
            .ok_or(MacroError::InvalidIndex)?;
        if invocation.strategy.is_none() {
            let code = self
                .code
                .get(self.starts[index as usize] as usize..)
                .ok_or(MacroError::InvalidCodeAddress)?;
            let hle = (self.architecture == GpuArchitecture::Maxwell)
                .then_some(())
                .and(
                    self.hle_enabled
                        .then(|| recognize_macro(code))
                        .flatten()
                        .filter(|kind| {
                            *kind != KnownMacro::MultiDrawElementsIndirectCount
                                || self.indirect_count
                        }),
                );
            invocation.strategy = Some(if self.architecture == GpuArchitecture::Ampere {
                ExecutionStrategy::Turing
            } else if let Some(kind) = hle {
                ExecutionStrategy::Hle {
                    kind,
                    fallback_jit: self.jit_enabled,
                }
            } else if self.jit_enabled {
                ExecutionStrategy::Jit
            } else {
                ExecutionStrategy::Interpreter
            });
        }
        invocation.initialized = true;
        invocation.argument = value;
        invocation.unread_argument = unread;
        invocation.pending = true;
        self.flush_skips = invocation
            .strategy
            .and_then(ExecutionStrategy::hle)
            .map_or(0, KnownMacro::flush_skips);
        Ok(())
    }
    pub fn argument(&mut self, index: u8, address: u64, value: u32) -> Result<(), MacroError> {
        self.push_argument(
            index,
            MacroArgument {
                address,
                value,
                unread: false,
            },
        )
    }
    /// Queues the command word at `address`, which was not read, as a
    /// parameter of macro `index`.
    pub(crate) fn argument_unread(&mut self, index: u8, address: u64) -> Result<(), MacroError> {
        self.push_argument(
            index,
            MacroArgument {
                address,
                value: 0,
                unread: true,
            },
        )
    }
    fn push_argument(&mut self, index: u8, argument: MacroArgument) -> Result<(), MacroError> {
        let invocation = self
            .invocations
            .get_mut(index as usize)
            .ok_or(MacroError::InvalidIndex)?;
        if invocation.initialized {
            invocation.arguments.push_back(argument);
        }
        Ok(())
    }
    pub fn execute<D: MacroDevice>(&mut self, index: u8, device: &mut D) -> Result<(), D::Error> {
        self.execute_with_native(index, device, NativeCode::compile)
    }
    pub(super) fn execute_with_native<D: MacroDevice>(
        &mut self,
        index: u8,
        device: &mut D,
        compile: impl FnOnce(&[u32]) -> Result<NativeCode, MacroError>,
    ) -> Result<(), D::Error> {
        let invocation = self
            .invocations
            .get_mut(index as usize)
            .ok_or(MacroError::InvalidIndex)?;
        if !invocation.pending {
            return Ok(());
        }
        invocation.pending = false;
        if let Some(kind) = invocation.strategy.and_then(ExecutionStrategy::hle)
            && device.supports_hle(kind)
        {
            return device.execute_hle(kind, index, invocation.argument, &mut invocation.arguments);
        }
        let start = self.starts[index as usize] as usize
            * Self::instruction_words(self.architecture) as usize;
        let code = self
            .code
            .get(start..)
            .ok_or(MacroError::InvalidCodeAddress)?;
        if let Some(ExecutionStrategy::Turing) = invocation.strategy {
            let unread = invocation.unread_argument.is_some()
                || invocation.arguments.iter().any(|argument| argument.unread);
            if self.hle_enabled && !unread {
                let program = self.turing_hle.get_or_insert_with(|| {
                    Box::new(crate::macro_turing::hle::Program::recognize(
                        self.code.as_slice(),
                        &self.starts,
                    ))
                });
                if let Some(result) = program.execute(
                    index,
                    invocation.argument,
                    &mut invocation.arguments,
                    &mut self.memory,
                    device,
                ) {
                    return result;
                }
            }
            // Native code reads and writes data RAM words directly, so a
            // macro that uses data RAM while a word is symbolic runs in the
            // interpreter.
            let symbolic = unread
                || (self.memory.has_symbolic()
                    && self.data_ram_users.get_or_insert_with(|| {
                        Box::new(std::array::from_fn(|index| {
                            crate::macro_turing::uses_data_ram(
                                self.code.as_slice(),
                                self.starts[index],
                            )
                        }))
                    })[index as usize]);
            if self.jit_enabled && !symbolic {
                if self.turing_program.is_none() {
                    self.turing_program = Some(Box::new(crate::macro_turing::Program::compile(
                        self.code.as_slice(),
                        &self.starts,
                    )?));
                }
                return self.turing_program.as_ref().unwrap().run(
                    self.starts[index as usize],
                    invocation.argument,
                    &mut invocation.arguments,
                    &mut self.memory,
                    device,
                );
            }
            let first = match invocation.unread_argument {
                Some(address) => crate::macro_turing::First::Unread(address),
                None => crate::macro_turing::First::Value(invocation.argument),
            };
            return crate::macro_turing::execute(
                self.code.as_slice(),
                self.starts[index as usize] as usize,
                first,
                &mut invocation.arguments,
                &mut self.memory,
                device,
            );
        }
        if invocation.strategy.unwrap().jit() {
            if invocation.native.is_none() {
                invocation.native = Some(Box::new(compile(code)?));
            }
            invocation.native.as_mut().unwrap().run(
                invocation.argument,
                &mut invocation.arguments,
                device,
            )
        } else {
            let program = Program::Live(code);
            if let Some(machine) = &mut invocation.machine {
                machine.reset(program, invocation.argument);
            } else {
                invocation.machine = Some(Machine::new(program, invocation.argument));
            }
            invocation
                .machine
                .as_mut()
                .unwrap()
                .run(program, &mut invocation.arguments, device)
        }
    }
}

/// Whether `byte_offset` is a macro method of the Ampere 3D and compute
/// classes: the upload methods or a macro memory method.
#[inline(always)]
pub(crate) const fn is_class_method(byte_offset: u32) -> bool {
    is_upload_method(byte_offset) || matches!(byte_offset, 0x550..=0x574 | 0xdec)
}

/// Whether `byte_offset` is a macro upload method: the instruction and
/// start-address RAM pointers and loads.
#[inline(always)]
pub(crate) const fn is_upload_method(byte_offset: u32) -> bool {
    matches!(byte_offset, 0x114..=0x120)
}

pub(crate) fn fetch_argument(arguments: &mut VecDeque<MacroArgument>) -> u32 {
    arguments.pop_front().map_or_else(
        || {
            log::warn!(target: "Gpu", "Macro argument FIFO is empty; using zero");
            0
        },
        |argument| argument.value,
    )
}

#[derive(Clone, Copy, Default)]
struct Instruction {
    word: u32,
    immediate: i32,
    lhs: u8,
    rhs: u8,
    dst: u8,
    assignment: u8,
}
impl Instruction {
    fn decode(word: u32) -> Self {
        Self {
            word,
            immediate: (word as i32) >> 14,
            lhs: ((word >> 11) & 7) as u8,
            rhs: ((word >> 14) & 7) as u8,
            dst: ((word >> 8) & 7) as u8,
            assignment: ((word >> 4) & 7) as u8,
        }
    }
}
#[derive(Clone, Copy)]
enum Program<'a> {
    Live(&'a [u32]),
}
impl Program<'_> {
    fn get(self, index: usize) -> Option<Instruction> {
        match self {
            Self::Live(code) => code.get(index).copied().map(Instruction::decode),
        }
    }
}
struct Machine {
    regs: [u32; 8],
    method: u32,
    increment: u32,
    carry: bool,
    pc: i32,
    pipe: Instruction,
    ignore_exit: bool,
    delay_exit: bool,
    finished: bool,
}
impl Machine {
    fn new(program: Program<'_>, argument: u32) -> Self {
        let mut regs = [0; 8];
        regs[1] = argument;
        let pipe = program.get(0).unwrap_or_default();
        Self {
            regs,
            method: 0,
            increment: 0,
            carry: false,
            pc: 1,
            pipe,
            ignore_exit: false,
            delay_exit: false,
            finished: false,
        }
    }
    fn reset(&mut self, program: Program<'_>, argument: u32) {
        *self = Self::new(program, argument);
    }
    fn reg(&self, index: u32) -> u32 {
        if index == 0 {
            0
        } else {
            self.regs[index as usize]
        }
    }
    fn fetch(&mut self, program: Program<'_>) -> Result<Instruction, MacroError> {
        let next = program
            .get(self.pc as usize)
            .ok_or(MacroError::InvalidCodeAddress)?;
        let op = self.pipe;
        self.pipe = next;
        self.pc = self.pc.wrapping_add(1);
        Ok(op)
    }
    fn set_method(&mut self, value: u32) {
        self.method = value & 0xfff;
        self.increment = (value >> 12) & 0x3f;
    }
    fn complete_step(&mut self, continue_execution: bool) {
        if self.delay_exit {
            self.finished = true;
        } else if !continue_execution {
            self.delay_exit = true;
        }
    }
    fn run<D: MacroDevice>(
        &mut self,
        program: Program<'_>,
        arguments: &mut VecDeque<MacroArgument>,
        device: &mut D,
    ) -> Result<(), D::Error> {
        loop {
            if self.finished {
                return Ok(());
            }
            let base = self.pc - 1;
            let instruction = self.fetch(program)?;
            let op = instruction.word;
            let a = self.reg(u32::from(instruction.lhs));
            let b = self.reg(u32::from(instruction.rhs));
            let immediate = instruction.immediate;
            if op & 7 == 7 {
                let taken = if op & 0x10 != 0 { a != 0 } else { a == 0 };
                if taken {
                    self.pc = base.wrapping_add(immediate);
                    if op & 0x20 != 0 {
                        self.fetch(program)?;
                    } else {
                        self.ignore_exit = true;
                    }
                    self.complete_step(true);
                    continue;
                }
            } else {
                let result = self.alu(op, a, b, immediate, device)?;
                let dst = instruction.dst as usize;
                let assignment = instruction.assignment;
                let mut fetch = || fetch_argument(arguments);
                let value = match assignment {
                    0 => {
                        self.regs[dst] = fetch();
                        None
                    }
                    1 => {
                        self.regs[dst] = result;
                        None
                    }
                    2 => {
                        self.regs[dst] = result;
                        self.set_method(result);
                        None
                    }
                    3 => {
                        self.regs[dst] = fetch();
                        Some(result)
                    }
                    4 => {
                        self.regs[dst] = result;
                        Some(result)
                    }
                    5 => {
                        self.regs[dst] = fetch();
                        self.set_method(result);
                        None
                    }
                    6 => {
                        self.regs[dst] = result;
                        self.set_method(result);
                        Some(fetch())
                    }
                    7 => {
                        self.regs[dst] = result;
                        self.set_method(result);
                        Some((result >> 12) & 0x3f)
                    }
                    _ => unreachable!(),
                };
                if let Some(value) = value {
                    let continuation = op & 0x80 == 0 || self.ignore_exit;
                    self.ignore_exit = false;
                    device.write(self.method.wrapping_mul(4), value)?;
                    self.method = self.method.wrapping_add(self.increment);
                    self.complete_step(continuation);
                    continue;
                }
            }
            let continuation = op & 0x80 == 0 || self.ignore_exit;
            self.ignore_exit = false;
            self.complete_step(continuation);
        }
    }
    fn alu<D: MacroDevice>(
        &mut self,
        op: u32,
        a: u32,
        b: u32,
        immediate: i32,
        device: &mut D,
    ) -> Result<u32, D::Error> {
        let extend = |value: u32| (value as i32) as u64;
        let result = match op & 7 {
            0 => match (op >> 17) & 31 {
                // Interpreter carry calculations sign-extend operands to 64 bits;
                // native execution computes carry from unsigned 32-bit operands.
                0 | 1 => {
                    let result = extend(a)
                        .wrapping_add(extend(b))
                        .wrapping_add(u64::from((op >> 17) & 31 == 1 && self.carry));
                    self.carry = result > u32::MAX as u64;
                    result as u32
                }
                2 | 3 => {
                    let result = extend(a)
                        .wrapping_sub(extend(b))
                        .wrapping_sub(u64::from((op >> 17) & 31 == 3 && !self.carry));
                    self.carry = result < 0x100000000;
                    result as u32
                }
                8 => a ^ b,
                9 => a | b,
                10 => a & b,
                11 => a & !b,
                12 => !(a & b),
                _ => return Err(MacroError::InvalidInstruction(op).into()),
            },
            1 => a.wrapping_add(immediate as u32),
            2..=4 => {
                let source = (op >> 17) & 31;
                let size = (op >> 22) & 31;
                let destination = (op >> 27) & 31;
                let mask = 1u32.wrapping_shl(size).wrapping_sub(1);
                match op & 7 {
                    2 => {
                        (a & !mask.wrapping_shl(destination))
                            | ((b >> source) & mask).wrapping_shl(destination)
                    }
                    3 => (b.wrapping_shr(a) & mask).wrapping_shl(destination),
                    _ => ((b >> source) & mask).wrapping_shl(a),
                }
            }
            5 => device.read(a.wrapping_add(immediate as u32).wrapping_mul(4))?,
            _ => return Err(MacroError::InvalidInstruction(op).into()),
        };
        Ok(result)
    }
}

#[cfg(test)]
#[path = "../tests/unit/macro_symbols.rs"]
mod macro_symbols_tests;

#[cfg(test)]
mod native_selection_tests {
    use super::*;

    #[derive(Default)]
    struct Device(Vec<(u32, u32)>);
    impl MacroDevice for Device {
        type Error = MacroError;
        fn read(&mut self, offset: u32) -> Result<u32, Self::Error> {
            Ok(offset)
        }
        fn write(&mut self, offset: u32, value: u32) -> Result<(), Self::Error> {
            self.0.push((offset, value));
            Ok(())
        }
    }
    fn imm(assignment: u32, value: u32) -> u32 {
        1 | assignment << 4 | value << 14
    }

    #[test]
    fn selected_jit_executes_without_entering_the_interpreter() {
        for jit in [false, true] {
            let mut engine = MacroEngine::new(GpuArchitecture::Maxwell);
            engine.set_hle_enabled(false, false);
            engine.set_jit_enabled(jit);
            engine.write_upload(0x114, 0).unwrap();
            for word in [imm(2, 0x1060), imm(4, 42) | 0x80, 0, 0] {
                engine.write_upload(0x118, word).unwrap();
            }
            engine.write_upload(0x11c, 0).unwrap();
            engine.write_upload(0x120, 0).unwrap();
            engine.start(0, 0).unwrap();
            let mut device = Device::default();
            let invocation = &engine.invocations[0];
            assert!(if jit {
                matches!(invocation.strategy, Some(ExecutionStrategy::Jit))
            } else {
                matches!(invocation.strategy, Some(ExecutionStrategy::Interpreter))
            });
            assert!(invocation.pending);
            assert!(invocation.native.is_none());
            assert!(invocation.machine.is_none());
            assert_eq!(engine.execute(0, &mut device), Ok(()));
            assert_eq!(device.0, [(0x180, 42)]);
            let invocation = &engine.invocations[0];
            assert!(!invocation.pending);
            if jit {
                assert!(invocation.native.is_some());
                assert!(invocation.machine.is_none());
            } else {
                assert!(invocation.native.is_none());
                let machine = invocation.machine.as_ref().unwrap();
                assert!(machine.finished);
            }
        }
    }
}
