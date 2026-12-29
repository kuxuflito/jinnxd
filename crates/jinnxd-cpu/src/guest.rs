//! Shared decoded guest semantics. The runtime owns instruction fetch and scheduling.
pub(crate) mod a32;
pub(crate) mod atomic;
pub(crate) mod atomic_rmw;
pub(crate) mod crypto;
mod decode;
mod features;
pub use features::GuestFeatures;

/// Opcode-table classification without requiring an implemented emitter. Call-boundary probes need
/// the table's decode result, not lowering admission.
pub(crate) fn instruction_name(mode: ExecutionMode, word: u32) -> Option<&'static str> {
    decode::lookup(mode, word).map(|entry| entry.name)
}

/// The immediate of SVC, BRK and the A32/T32 trap forms.
fn trap_immediate(mode: ExecutionMode, word: u32) -> u32 {
    match mode {
        ExecutionMode::A64 => (word >> 5) & 65535,
        ExecutionMode::Arm => word & 0xff_ffff,
        ExecutionMode::Thumb => word & 255,
    }
}

/// The option of a DMB: which accesses it orders, in the low two bits, and for
/// which observers.
fn barrier_option(mode: ExecutionMode, raw: u32) -> u32 {
    match mode {
        ExecutionMode::A64 => (raw >> 8) & 15,
        ExecutionMode::Arm | ExecutionMode::Thumb => raw & 15,
    }
}

pub(crate) mod floating;
#[expect(
    unsafe_code,
    reason = "a host call admits the calling thread's raw architecture for the call's duration"
)]
mod host_function;
pub use host_function::{
    HostCall, HostCallFailed, HostFunction, HostFunctionCall, HostFunctionFacility, HostFunctions,
    HostFunctionsFull,
};
mod memory;
mod memory_tag;
mod native_callbacks;
pub use native_callbacks::{NativeCallbackResult, NativeEventHandler, NativeKernelCallbacks};
#[cfg(target_arch = "x86_64")]
#[expect(
    unsafe_code,
    reason = "generated counter callbacks cross a raw-pointer ABI with a retained system-register source"
)]
mod native_system;
#[cfg(target_arch = "x86_64")]
pub use native_system::{NativeSystemRegisterSource, NativeSystemRegisters};
pub(crate) mod system;
pub(crate) mod vector_integer;
pub(crate) mod vector_memory;
pub(crate) mod vector_move;
pub(crate) mod vector_permutation;

use crate::a64::{A64State, Instruction, LoadStore, Nzcv, ScalarInteger};
use jinnxd_memory::GuestMemory;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExecutionMode {
    #[default]
    A64,
    Arm,
    Thumb,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct A32Status {
    pub q: bool,
    pub ge: u8,
    pub big_endian: bool,
    pub it: u8,
    /// A32 FP condition flags share FPSCR, rather than integer NZCV.
    pub fp_nzcv: Nzcv,
}

/// A reservation records the loaded address masked to its reservation granule
/// and the loaded value. Store-exclusive, CLREX and LSE atomic operations empty
/// the address with `u64::MAX`, which is never granule-aligned, so no masked
/// address matches it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExclusiveMonitor {
    pub address: u64,
    pub value: u128,
}
/// Exclusive reservation granule size, as log2 of the word count.
const ERG_SIZE_LOG2: u32 = 4;
impl ExclusiveMonitor {
    /// Selects the reservation granule of an exclusive access address.
    pub(crate) const ADDRESS_MASK: u64 = !((4 << ERG_SIZE_LOG2) - 1);

    /// Recorded-address bits an exclusive access replaces and compares. A32
    /// exclusives pass a 32-bit address, which covers only the low word.
    pub(crate) const fn address_bits(a32: bool) -> u64 {
        if a32 { u32::MAX as u64 } else { u64::MAX }
    }
    fn reserve(&mut self, address: u64, a32: bool, value: u128) {
        let bits = Self::address_bits(a32);
        self.address = (self.address & !bits) | (address & Self::ADDRESS_MASK & bits);
        self.value = value;
    }
    fn consume(&mut self, address: u64, a32: bool) -> bool {
        let held = (self.address ^ (address & Self::ADDRESS_MASK)) & Self::address_bits(a32) == 0;
        self.address = u64::MAX;
        held
    }
}
impl Default for ExclusiveMonitor {
    fn default() -> Self {
        Self {
            address: u64::MAX,
            value: 0,
        }
    }
}

/// PC is the authoritative next instruction address. A64State retains its native ABI; A32 user
/// integer and S/D/Q views alias that same register storage. The state ends with the register file
/// and then the PC, so that the integer registers and the native fields after the state share the
/// one-byte displacement window of the code pointer (`x86_64::layout`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct GuestState {
    pub mode: ExecutionMode,
    pub a32: A32Status,
    pub exclusive: ExclusiveMonitor,
    pub tpidr2_el0: u64,
    pub registers: A64State,
    pub pc: u64,
    pub tpidr_el0: u64,
}
// The PC and TPIDR_EL0 directly follow the register file and end the state:
// the native fields after it stay within the window.
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(
        offset_of!(GuestState, pc) == offset_of!(GuestState, registers) + size_of::<A64State>()
    );
    assert!(offset_of!(GuestState, tpidr_el0) + 8 == size_of::<GuestState>());
};

impl GuestState {
    pub fn read_r(&self, index: u8) -> u32 {
        assert!(index < 16);
        if index == 15 {
            (self.pc as u32).wrapping_add(if self.mode == ExecutionMode::Thumb {
                4
            } else {
                8
            })
        } else {
            self.registers.x[usize::from(index)] as u32
        }
    }
    pub fn write_r(&mut self, index: u8, value: u32) {
        assert!(index < 16);
        if index == 15 {
            self.mode = if value & 1 != 0 {
                ExecutionMode::Thumb
            } else {
                ExecutionMode::Arm
            };
            self.pc = u64::from(value & if value & 1 != 0 { !1 } else { !3 });
        } else {
            // An A32 register is the low half of its 64-bit X slot; the high half is kept.
            let register = &mut self.registers.x[usize::from(index)];
            *register = (*register & 0xffff_ffff_0000_0000) | u64::from(value);
        }
    }
    pub fn read_s(&self, index: u8) -> u32 {
        assert!(index < 32);
        (self.registers.v[usize::from(index / 4)][usize::from(index % 4 / 2)] >> ((index % 2) * 32))
            as u32
    }
    pub fn write_s(&mut self, index: u8, value: u32) {
        assert!(index < 32);
        let lane = &mut self.registers.v[usize::from(index / 4)][usize::from(index % 4 / 2)];
        let shift = (index % 2) * 32;
        *lane = (*lane & !(u64::from(u32::MAX) << shift)) | (u64::from(value) << shift);
    }
    pub fn read_d(&self, index: u8) -> u64 {
        assert!(index < 32);
        self.registers.v[usize::from(index / 2)][usize::from(index % 2)]
    }
    pub fn write_d(&mut self, index: u8, value: u64) {
        assert!(index < 32);
        self.registers.v[usize::from(index / 2)][usize::from(index % 2)] = value;
    }
    pub fn pstate(&self) -> u32 {
        self.registers.nzcv().bits()
            | (u32::from(self.a32.q) << 27)
            | (u32::from(self.a32.ge & 15) << 16)
            | (u32::from(self.a32.big_endian) << 9)
            | (u32::from(self.mode == ExecutionMode::Thumb) << 5)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SystemRegisters {
    pub counter: u64,
    pub frequency: u64,
}

/// Counter inputs owned by the execution caller. Each executed dynamic register read samples only
/// its corresponding property; translations retain no borrow. Translated code calls `counter` and
/// `frequency` under the guest floating-point mode; they do no float work.
pub trait SystemRegisterSource {
    fn counter(&self) -> u64;
    fn frequency(&self) -> u64;
    /// Optional audited native capability. Ordinary providers keep caught,
    /// precise diagnostic calls, including during unlimited execution.
    #[cfg(target_arch = "x86_64")]
    fn native_source(&self) -> Option<NativeSystemRegisters<'_>> {
        None
    }
}
impl SystemRegisterSource for SystemRegisters {
    #[cfg(target_arch = "x86_64")]
    fn native_source(&self) -> Option<NativeSystemRegisters<'_>> {
        Some(NativeSystemRegisters::new(self))
    }
    fn counter(&self) -> u64 {
        self.counter
    }
    fn frequency(&self) -> u64 {
        self.frequency
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestEvent {
    SupervisorCall { address: u64, immediate: u32 },
    Breakpoint { address: u64, immediate: u32 },
    Undefined { address: u64, word: u32 },
    InvalidateCacheLine { address: u64 },
}

/// next_pc describes the value committed to GuestState.pc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstructionOutcome {
    pub next_pc: u64,
    pub mode: ExecutionMode,
    pub event: Option<GuestEvent>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// A registered form with no implementation: unknown system registers and integer
    /// VRECPE/VRSQRTE.
    NotImplemented { word: u32 },
}
impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for DecodeError {}

/// FP exception bit positions in FPSR and their FPCR enable bits (+8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FpException {
    InvalidOperation = 0,
    DivideByZero = 1,
    Overflow = 2,
    Underflow = 3,
    Inexact = 4,
    InputDenormal = 7,
}

#[derive(Debug)]
pub enum SemanticFault {
    /// A guest data access the memory owner rejects, or whose tracking
    /// readback fails, terminates this invocation; it cannot resume.
    MemoryAccess {
        address: u64,
        bytes: u8,
        write: bool,
        error: jinnxd_memory::GuestMemoryError,
    },
    /// A native dynamic register read has no caller-supplied inputs.
    MissingSystemRegisters {
        address: u64,
    },
    SystemInputPanicked {
        address: u64,
    },
    UnsupportedSystemRegisterSource {
        address: u64,
    },
    /// Execution stops before FPSR is updated; trap delivery is not modeled.
    UnsupportedFloatingPointTrap {
        address: u64,
        exception: FpException,
    },
    /// Execution stops before the atomic access; trap delivery is not modeled.
    UnsupportedAtomicAlignment {
        pc: u64,
        address: u64,
        bytes: u8,
    },
    /// A host function failed with an optional retained cause, or panicked. The panic hook
    /// reports a panic; a marker-only failure is logged by the function.
    HostFunction {
        address: u64,
        name: &'static str,
        facility: Option<HostFunctionFacility>,
        cause: Option<Box<dyn std::error::Error + Send + Sync>>,
    },
}

impl std::fmt::Display for SemanticFault {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HostFunction {
                address,
                name,
                cause,
                ..
            } => {
                write!(formatter, "host function {name} at {address:#x} failed")?;
                if let Some(cause) = cause {
                    write!(formatter, ": {cause}")?;
                }
                Ok(())
            }
            _ => write!(formatter, "{self:?}"),
        }
    }
}
impl std::error::Error for SemanticFault {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::HostFunction {
                cause: Some(cause), ..
            } => Some(cause.as_ref()),
            Self::MemoryAccess { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl SemanticFault {
    /// The fault for a failed guest data access. A guest failure first runs
    /// the memory owner's invalid-access diagnostics; a host failure stops the
    /// process.
    pub(crate) fn memory_access(
        memory: &dyn GuestMemory,
        address: u64,
        bytes: u8,
        write: bool,
        error: jinnxd_memory::GuestMemoryError,
    ) -> Self {
        match error.access_failure() {
            jinnxd_memory::AccessFailure::Guest => memory.report_invalid_access(address),
            jinnxd_memory::AccessFailure::Tracking => {}
            jinnxd_memory::AccessFailure::Host => host_access_failure(address, &error),
        }
        Self::MemoryAccess {
            address,
            bytes,
            write,
            error,
        }
    }
}

/// Stops the process for a host defect met during a guest data access, after
/// logging its cause.
#[cold]
pub(crate) fn host_access_failure(address: u64, cause: &dyn std::fmt::Display) -> ! {
    log::error!(target: "Cpu", "Host failure during the guest access at 0x{address:016X}: {cause}");
    log::logger().flush();
    std::process::abort();
}

/// What a decoded instruction does. The A64 integer, branch, memory and no-op forms are public
/// for jinnxd-nvn, which reads a game's NVN driver code with them; the other forms' contents
/// stay private to this crate.
#[derive(Clone, Copy, Debug)]
#[expect(
    private_interfaces,
    reason = "callers outside the crate match only the A64, memory and no-op forms"
)]
pub enum Semantics {
    Crypto(crypto::Crypto),
    VectorInteger(vector_integer::VectorInteger),
    VectorMove(vector_move::VectorMove),
    VectorPermutation(vector_permutation::VectorPermutation),
    A64(Instruction),
    A32(a32::A32Instruction),
    Floating(floating::Floating),
    FloatConvert(floating::convert::Conversion),
    IntegerConvert(floating::integer_convert::IntegerConversion),
    VectorMemory(vector_memory::VectorMemory),
    Memory(LoadStore),
    Atomic(atomic::AtomicInstruction),
    AtomicRmw(atomic_rmw::AtomicRmw),
    System(system::SystemInstruction),
    Trap(Trap),
    Noop,
    Barrier,
    ClearExclusive,
    /// A registered form with no implementation: unknown system registers and integer
    /// VRECPE/VRSQRTE. Translation fails when it emits one.
    NotImplemented,
}
/// Block boundaries for native capture; other callers use `ends_block`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeBoundary {
    Continue,
    Flow,
    Event,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Trap {
    Supervisor(u32),
    Break(u32),
    Undefined(u32),
}

/// Guest instruction admission and host semantic paths retained by decoded instructions
/// and native artifact compatibility. Host feature fields select result semantics,
/// not host instruction permission; native providers validate host requirements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SemanticOptions {
    pub guest_features: GuestFeatures,
    pub fast_fp: bool,
    pub avx: bool,
    pub fma: bool,
    pub sse41: bool,
    pub f16c: bool,
    pub ssse3: bool,
    pub sse3: bool,
}
impl SemanticOptions {
    pub const SSE2_FAST_FP: Self = Self {
        guest_features: GuestFeatures::nx1(),
        fast_fp: true,
        avx: false,
        fma: false,
        sse41: false,
        f16c: false,
        ssse3: false,
        sse3: false,
    };
    /// Fast FP with every feature path this host can execute, detected from CPUID. FMA and F16C use
    /// VEX encodings, so they also require AVX state support.
    pub fn host() -> Self {
        let avx = std::is_x86_feature_detected!("avx");
        Self {
            guest_features: GuestFeatures::nx1(),
            fast_fp: true,
            avx,
            fma: avx && std::is_x86_feature_detected!("fma"),
            sse41: std::is_x86_feature_detected!("sse4.1"),
            f16c: avx && std::is_x86_feature_detected!("f16c"),
            ssse3: std::is_x86_feature_detected!("ssse3"),
            sse3: std::is_x86_feature_detected!("sse3"),
        }
    }
}

/// A validated instruction shared by compiler and execution consumers. Thumb words store the first
/// fetched halfword in the low 16 bits.
#[derive(Clone, Copy, Debug)]
pub struct DecodedInstruction {
    mode: ExecutionMode,
    word: u32,
    size: u8,
    condition: u8,
    semantics: Semantics,
    options: SemanticOptions,
}
impl DecodedInstruction {
    /// Compatibility entry point using the explicit SSE2 fast-FP baseline.
    pub fn decode(mode: ExecutionMode, word: u32) -> Result<Self, DecodeError> {
        Self::decode_with_options(mode, word, SemanticOptions::SSE2_FAST_FP)
    }
    /// Rejects a registered form with no implementation; only translation decodes those
    /// (`decode_opcode`).
    pub fn decode_with_options(
        mode: ExecutionMode,
        word: u32,
        options: SemanticOptions,
    ) -> Result<Self, DecodeError> {
        let decoded = Self::decode_opcode(mode, word, options);
        if matches!(decoded.semantics, Semantics::NotImplemented) {
            return Err(DecodeError::NotImplemented {
                word: decoded.raw(),
            });
        }
        Ok(decoded)
    }
    /// Translation decoding: every word decodes. A registered form with no implementation decodes
    /// as `Semantics::NotImplemented`, so the decoder fills past it and only emitting it fails the
    /// translation.
    pub(crate) fn decode_opcode(mode: ExecutionMode, word: u32, options: SemanticOptions) -> Self {
        let Some(entry) = decode::lookup(mode, word) else {
            return Self {
                mode,
                word,
                size: if mode == ExecutionMode::Thumb { 2 } else { 4 },
                condition: 14,
                semantics: Semantics::Trap(Trap::Undefined(word)),
                options,
            };
        };
        let raw = if mode == ExecutionMode::Thumb && entry.size == 4 {
            word.rotate_right(16)
        } else {
            word
        };
        let semantics = if !options.guest_features.permits(entry)
            || decode::factory_undefined(entry, raw)
            || (mode != ExecutionMode::A64 && a32::system_undefined(entry, raw))
        {
            Semantics::Trap(Trap::Undefined(raw))
        } else {
            match entry.name {
                _ if floating::estimate::integer_form(entry, raw) => Semantics::NotImplemented,
                "Pacga" => Semantics::A64(Instruction::Scalar(ScalarInteger::generic_code(raw))),
                _ if entry.factory == "OpCodeMemoryTag" => memory_tag::semantics(entry.name, raw)
                    .unwrap_or_else(|| unreachable!("memory-tag form {:#010x}", raw)),
                "Svc" => Semantics::Trap(Trap::Supervisor(trap_immediate(mode, word))),
                "Brk" | "Trap" => Semantics::Trap(Trap::Break(trap_immediate(mode, word))),
                "Und" | "Udf" => Semantics::Trap(Trap::Undefined(raw)),
                // Every load and store of the host already has the order a
                // barrier for loads (option 0bxx01) or for stores (0bxx10)
                // asks for.
                "Dmb" if matches!(barrier_option(mode, raw) & 3, 1 | 2) => Semantics::Noop,
                "Dmb" | "Dsb" => Semantics::Barrier,
                "Mcr" if a32::is_data_memory_barrier(raw) => Semantics::Barrier,
                "Clrex" => Semantics::ClearExclusive,
                _ if entry.emitter == "Nop" || matches!(entry.name, "Isb" | "Csdb") => {
                    Semantics::Noop
                }
                _ if mode == ExecutionMode::A64
                    && (entry.emitter == "Prfm"
                        || (entry.factory == "OpCodeMemLit" && raw >> 30 == 3)) =>
                {
                    Semantics::Noop
                }
                "Mrs" | "Msr" | "Sys" if mode == ExecutionMode::A64 => {
                    if system::pmu_traps_at_el0(word) {
                        Semantics::Trap(Trap::Undefined(word))
                    } else {
                        system::SystemInstruction::decode(word)
                            .map_or(Semantics::NotImplemented, Semantics::System)
                    }
                }
                _ if atomic_rmw::AtomicRmw::decode(raw, entry).is_some() => {
                    Semantics::AtomicRmw(atomic_rmw::AtomicRmw::decode(raw, entry).unwrap())
                }
                _ if atomic::AtomicInstruction::decode(mode, raw, entry).is_some() => {
                    Semantics::Atomic(atomic::AtomicInstruction::decode(mode, raw, entry).unwrap())
                }
                _ if vector_memory::VectorMemory::decode(mode, raw, entry).is_some() => {
                    Semantics::VectorMemory(
                        vector_memory::VectorMemory::decode(mode, raw, entry).unwrap(),
                    )
                }
                _ if floating::integer_convert::IntegerConversion::decode(mode, raw, entry)
                    .is_some() =>
                {
                    Semantics::IntegerConvert(
                        floating::integer_convert::IntegerConversion::decode(mode, raw, entry)
                            .unwrap(),
                    )
                }
                _ if floating::convert::unallocated_conversion(entry, raw) => Semantics::Noop,
                _ if floating::convert::Conversion::decode(mode, raw, entry).is_some() => {
                    Semantics::FloatConvert(
                        floating::convert::Conversion::decode(mode, raw, entry).unwrap(),
                    )
                }
                _ if vector_integer::VectorInteger::decode(mode, raw, entry).is_some() => {
                    Semantics::VectorInteger(
                        vector_integer::VectorInteger::decode(mode, raw, entry).unwrap(),
                    )
                }
                _ if crypto::Crypto::decode(mode, raw, entry).is_some() => {
                    Semantics::Crypto(crypto::Crypto::decode(mode, raw, entry).unwrap())
                }
                _ if vector_permutation::VectorPermutation::decode(mode, raw, entry).is_some() => {
                    Semantics::VectorPermutation(
                        vector_permutation::VectorPermutation::decode(mode, raw, entry).unwrap(),
                    )
                }
                _ if vector_move::VectorMove::decode(mode, raw, entry).is_some() => {
                    Semantics::VectorMove(
                        vector_move::VectorMove::decode(mode, raw, entry).unwrap(),
                    )
                }
                _ if mode == ExecutionMode::A64 => {
                    if let Ok(value) = Instruction::decode_raw(raw) {
                        Semantics::A64(value)
                    } else if let Ok(value) = LoadStore::decode_raw(raw) {
                        Semantics::Memory(value)
                    } else if let Some(value) =
                        floating::Floating::decode(mode, raw, entry, options)
                    {
                        Semantics::Floating(value)
                    } else {
                        unreachable!("registered {} has no emitter", entry.name)
                    }
                }
                _ => {
                    if let Some(value) = floating::Floating::decode(mode, raw, entry, options) {
                        Semantics::Floating(value)
                    } else {
                        a32::A32Instruction::decode(raw, entry)
                            .map_or(Semantics::NotImplemented, Semantics::A32)
                    }
                }
            }
        };
        Self {
            mode,
            word,
            size: entry.size,
            condition: a32::condition(mode, raw, entry.factory),
            semantics,
            options,
        }
    }
    /// Decoder Und identity, rather than a recognized instruction whose emitter raises an undefined
    /// exception. Startup translation excludes only the former.
    pub(crate) fn is_undefined_opcode(self) -> bool {
        decode::lookup(self.mode, self.word).is_none_or(|entry| {
            !self.options.guest_features.permits(entry)
                || decode::factory_undefined(entry, self.raw())
        })
    }
    /// The opcode value the decode factories check: a wide Thumb instruction has its first halfword
    /// in the high bits.
    fn raw(self) -> u32 {
        if self.mode == ExecutionMode::Thumb && self.size == 4 {
            self.word.rotate_right(16)
        } else {
            self.word
        }
    }

    /// Compiler inspection after the sole mode/factory admission step.
    pub fn semantics(self) -> Semantics {
        self.semantics
    }
    /// A32 instruction predicate; Thumb IT predicates come from live state.
    pub(crate) fn condition(self) -> u8 {
        self.condition
    }
    pub fn options(self) -> SemanticOptions {
        self.options
    }
    pub fn size(self) -> u8 {
        self.size
    }
    pub fn mode(self) -> ExecutionMode {
        self.mode
    }
    pub fn word(self) -> u32 {
        self.word
    }
    pub fn ends_block(self) -> bool {
        if let Semantics::VectorMove(value) = self.semantics {
            return value.ends_block();
        }
        if let Semantics::A32(value) = self.semantics {
            return value.ends_block();
        }
        matches!(
            self.semantics,
            Semantics::A64(Instruction::Branch(_))
                | Semantics::Trap(_)
                | Semantics::Memory(_)
                | Semantics::VectorMemory(_)
                | Semantics::Atomic(_)
                | Semantics::AtomicRmw(_)
                | Semantics::System(_)
        )
    }
    pub(crate) fn native_boundary(self) -> NativeBoundary {
        match self.semantics {
            Semantics::A32(value) => value.native_boundary(),
            Semantics::A64(Instruction::Branch(_)) => NativeBoundary::Flow,
            Semantics::VectorMove(value) if value.ends_block() => NativeBoundary::Flow,
            Semantics::Trap(_) => NativeBoundary::Event,
            Semantics::VectorMemory(value) if value.writes_pc() => NativeBoundary::Flow,
            Semantics::Atomic(value)
                if self.mode != ExecutionMode::A64
                    && (value.load
                        && (value.registers[0] == 15
                            || value.pair && value.registers[1] == 15)
                        || !value.load && value.exclusive && value.status == 15) =>
            {
                NativeBoundary::Flow
            }
            Semantics::System(system::SystemInstruction::Cache { id: 0x5ba9, .. }) => {
                NativeBoundary::Event
            }
            _ => NativeBoundary::Continue,
        }
    }
    pub(crate) fn a64_fast(self) -> Option<Instruction> {
        if let Semantics::A64(value) = self.semantics() {
            Some(value)
        } else if self.mode == ExecutionMode::A64 && matches!(self.semantics, Semantics::System(_))
        {
            let mut instruction = Instruction::decode_raw(self.word).ok()?;
            if let Instruction::Fp(crate::a64::FpInstruction::System {
                status: false,
                ref mut mask,
                ..
            }) = instruction
            {
                *mask = self.options.guest_features.fpcr_mask();
            }
            Some(instruction)
        } else {
            None
        }
    }
    /// Callback operands for a validated trap. Predication and the resume PC
    /// remain part of execute, so callers should execute before delivering it.
    pub fn trap_event(self, address: u64) -> Option<GuestEvent> {
        if let Semantics::Trap(trap) = self.semantics {
            Some(match trap {
                Trap::Supervisor(immediate) => GuestEvent::SupervisorCall { address, immediate },
                Trap::Break(immediate) => GuestEvent::Breakpoint { address, immediate },
                Trap::Undefined(word) => GuestEvent::Undefined { address, word },
            })
        } else {
            None
        }
    }
    pub fn execute(
        self,
        state: &mut GuestState,
        memory: &dyn GuestMemory,
        system: SystemRegisters,
    ) -> Result<InstructionOutcome, SemanticFault> {
        assert_eq!(
            state.mode, self.mode,
            "decoded instruction mode differs from state"
        );
        let address = state.pc;
        let mut next_pc = address.wrapping_add(u64::from(self.size));
        if self.mode != ExecutionMode::A64 {
            next_pc = u64::from(next_pc as u32);
        }
        let in_it = self.mode == ExecutionMode::Thumb && state.a32.it != 0;
        let condition = if in_it {
            state.a32.it >> 4
        } else {
            self.condition()
        };
        if self.mode != ExecutionMode::A64
            && !crate::a64::condition_holds(condition, state.registers.nzcv())
        {
            if in_it {
                a32::advance_it(state);
            }
            state.pc = next_pc;
            return Ok(InstructionOutcome {
                next_pc,
                mode: state.mode,
                event: None,
            });
        }
        let event = match self.semantics {
            Semantics::VectorInteger(value) => {
                value.execute(state);
                None
            }
            Semantics::Crypto(value) => {
                value.execute(state);
                None
            }
            Semantics::VectorPermutation(value) => {
                value.execute(state, self.options);
                None
            }
            Semantics::VectorMove(value) => {
                if let Some(target) = value.execute(state) {
                    next_pc = target;
                }
                None
            }
            Semantics::A64(value) => {
                next_pc = value.execute(address, &mut state.registers);
                None
            }
            Semantics::IntegerConvert(value) => {
                value.execute(state, self.options)?;
                None
            }
            Semantics::FloatConvert(value) => {
                value.execute(state, self.options)?;
                None
            }
            Semantics::Floating(value) => {
                value.execute(state, self.options)?;
                None
            }
            Semantics::VectorMemory(value) => {
                if let Some(target) = value.execute(state, memory)? {
                    next_pc = target;
                }
                None
            }
            Semantics::A32(value) => {
                if let Some(target) = value.execute(state, memory, system)? {
                    next_pc = target;
                }
                None
            }
            Semantics::Memory(value) => {
                memory::execute(value, state, memory)?;
                None
            }
            Semantics::AtomicRmw(value) => {
                value.execute(state, memory)?;
                None
            }
            Semantics::Atomic(value) => {
                if let Some(target) = value.execute(state, memory)? {
                    next_pc = target;
                }
                None
            }
            Semantics::System(value) => {
                value.execute(state, memory, system, self.options.guest_features)?
            }
            Semantics::NotImplemented => {
                unreachable!("only translation decodes a not-implemented form")
            }
            Semantics::Noop => None,
            Semantics::ClearExclusive => {
                state.exclusive.address = u64::MAX;
                None
            }
            Semantics::Barrier => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                None
            }
            Semantics::Trap(trap) => Some(match trap {
                Trap::Supervisor(immediate) => GuestEvent::SupervisorCall { address, immediate },
                Trap::Break(immediate) => {
                    next_pc = address;
                    GuestEvent::Breakpoint { address, immediate }
                }
                Trap::Undefined(word) => {
                    next_pc = address;
                    GuestEvent::Undefined { address, word }
                }
            }),
        };
        if in_it && !matches!(self.semantics, Semantics::A32(value) if value.is_it()) {
            a32::advance_it(state);
        }
        state.pc = next_pc;
        Ok(InstructionOutcome {
            next_pc,
            mode: state.mode,
            event,
        })
    }
}

/// Width of the complete fetched encoding. An unallocated Thumb prefix has the decode table's
/// two-byte undefined width, even if it resembles T32.
pub fn instruction_size(mode: ExecutionMode, word: u32) -> u8 {
    decode::lookup(mode, word).map_or(if mode == ExecutionMode::Thumb { 2 } else { 4 }, |entry| {
        entry.size
    })
}

/// Bytes to fetch before admitting an instruction. A structural T32 prefix needs its second
/// halfword even when the complete encoding decodes as the table's two-byte undefined operation.
/// This does not admit any opcode.
pub fn instruction_fetch_size(mode: ExecutionMode, first_halfword: u16) -> u8 {
    if mode == ExecutionMode::Thumb && first_halfword & 0xf800 < 0xe800 {
        2
    } else {
        4
    }
}
