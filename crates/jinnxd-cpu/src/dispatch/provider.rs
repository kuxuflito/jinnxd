//! Immutable compiler inputs and retained executable translations.
use crate::guest::{
    ExecutionMode, GuestEvent, GuestState, SemanticFault, SystemRegisterSource, SystemRegisters,
};
use jinnxd_memory::{GuestMemory, GuestMemoryError};
use std::sync::Arc;

pub use super::function_table::NativeBindings;
pub use super::native_entry::NativeEntryCode;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompilationTier {
    Baseline,
    Optimized,
}

/// The instruction limit of an optimized unit.
pub(crate) const MAX_INSTRUCTIONS_PER_FUNCTION: u32 = 2500;
/// The instruction limit of a baseline unit.
const MAX_INSTRUCTIONS_PER_FUNCTION_LOW_CQ: u32 = 500;

/// The decoder instruction limit of a tier: a block created after more
/// instructions than this were decoded is an exit.
pub const fn capture_limit(tier: CompilationTier) -> u32 {
    match tier {
        CompilationTier::Baseline => MAX_INSTRUCTIONS_PER_FUNCTION_LOW_CQ,
        CompilationTier::Optimized => MAX_INSTRUCTIONS_PER_FUNCTION,
    }
}

pub const fn valid_capture_limit(count: u32, tier: CompilationTier) -> bool {
    count != 0 && count <= capture_limit(tier)
}

/// Compatibility covers generated-code schema, host ABI and required features.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Compatibility {
    pub schema: u32,
    pub host_features: u64,
    pub host_abi: String,
    pub compiler: String,
}

/// Compiler input. Engines identify translations by entry and mode; the
/// captured bytes are kept for persistence checks and are never a lookup key.
#[derive(Clone, Debug)]
pub struct TranslationRequest {
    pub native_memory: Option<jinnxd_memory::NativeMemoryView>,
    pub entry: u64,
    /// Captured coverage may begin before the function entry.
    pub coverage_start: u64,
    pub mode: ExecutionMode,
    pub bytes: Arc<[u8]>,
    /// The decoder's instruction limit: a block created after more instructions than this were
    /// decoded is an exit.
    pub instruction_count: u32,
    pub compatibility: Compatibility,
}

/// A capture and its decode, the input of compilation. Published
/// translations and imported units keep only the request.
#[derive(Clone, Debug)]
pub struct CapturedRequest {
    pub request: TranslationRequest,
    pub(crate) decoded: crate::x86_64::compiler::DecodedGraph,
}

#[derive(Debug)]
pub struct NativeRun {
    pub executed: u32,
    pub event: Option<GuestEvent>,
}

#[derive(Debug)]
pub struct NativeFault {
    pub executed: u32,
    pub fault: SemanticFault,
}
#[derive(Debug)]
pub enum CaptureError {
    MisalignedPc(u64),
    Fetch {
        address: u64,
        error: GuestMemoryError,
    },
    /// The decoded control flow is not a valid instruction layout.
    Decode(crate::x86_64::CompileError),
    /// A word read twice during the capture changed in between.
    Changed,
    /// The instruction limit is zero or above the tier's limit.
    InvalidLimit(u32),
}
impl std::fmt::Display for CaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MisalignedPc(address) => write!(f, "misaligned PC 0x{address:X}"),
            Self::Fetch { address, error } => write!(f, "fetch at 0x{address:X} failed: {error}"),
            Self::Decode(error) => write!(f, "{error}"),
            Self::Changed => f.write_str("code changed during capture"),
            Self::InvalidLimit(limit) => write!(f, "invalid instruction limit {limit}"),
        }
    }
}

/// Where a bound compilation comes from. Startup (PPTC) translation rejects decoder Und in the
/// first sorted block before mapping; demand translation keeps its Undefined event behavior.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CompileOrigin {
    Demand,
    Startup,
}

/// One relocatable static unit: its request, native artifact, call-boundary
/// proof and the decoder exits that seed further static units.
pub struct StaticUnit {
    pub request: TranslationRequest,
    pub artifact: Vec<u8>,
    pub call_flags: super::call_flags::Emission,
    pub exits: Vec<u64>,
}

/// Captures the one instruction a debugger step compiles.
pub(crate) fn capture_instruction(
    memory: &dyn GuestMemory,
    entry: u64,
    mode: ExecutionMode,
    compatibility: Compatibility,
) -> Result<TranslationRequest, CaptureError> {
    let alignment = if mode == ExecutionMode::Thumb { 2 } else { 4 };
    if !entry.is_multiple_of(alignment) {
        return Err(CaptureError::MisalignedPc(entry));
    }
    // Thumb also fetches a whole word, so the step fails when the following halfword cannot be
    // fetched. The fetched bytes belong to code identity even when the factory consumes only two of
    // them.
    let bytes = memory
        .fetch_word(entry)
        .map_err(|error| CaptureError::Fetch {
            address: entry,
            error,
        })?
        .to_le_bytes();
    Ok(TranslationRequest {
        native_memory: memory.native_view(),
        entry,
        coverage_start: entry,
        mode,
        bytes: bytes.into(),
        instruction_count: 1,
        compatibility,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranslationError(pub String);
impl std::fmt::Display for TranslationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for TranslationError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuccessorKind {
    Callee,
    Continuation,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Successor {
    pub address: u64,
    pub kind: SuccessorKind,
}

/// Retained executable code and optional standalone instruction execution.
/// Production entries return through their native ABI without dynamic instruction
/// counts. Host stepping calls execute on a separately compiled one-instruction
/// entry. Data-access failures are fatal; other semantic failures return through
/// SemanticFault. Providers own executable allocation, ABI, relocation and unwind safety.
pub trait ExecutableTranslation: Send + Sync {
    /// Proof identity retained by native owners, including owners imported from disk.
    fn call_flags(&self) -> super::call_flags::Emission {
        Default::default()
    }

    /// Current baseline invocation heat for compilation queue priority. The
    /// executable translation owns its aligned counter for the code's lifetime.
    fn native_call_count(&self) -> Option<u32> {
        None
    }
    /// Rearm a failed or cancelled baseline promotion on this executable owner.
    /// Returns false when the provider uses the engine's metadata heat instead.
    fn reset_native_call_count(&self) -> bool {
        false
    }
    /// A native entry using the engine chain ABI. The engine retains this
    /// translation after the view is dropped. Its code and unwind allocation
    /// must remain valid with the same ABI throughout that retained lifetime,
    /// including concurrent invocations. Constructing the opaque view is unsafe.
    fn native_entry(&self) -> Option<NativeEntryCode<'_>> {
        None
    }

    /// Compiler-discovered direct callees and graph continuations.
    fn successors(&self) -> &[Successor] {
        &[]
    }
    /// Exact length of a standalone entry. Production graphs return None.
    fn fixed_length(&self) -> Option<u32>;
    fn execute(
        &self,
        memory: &dyn GuestMemory,
        state: &mut GuestState,
        system: SystemRegisters,
        bound: u32,
    ) -> Result<NativeRun, NativeFault>;
    /// Synchronous live inputs. Providers must opt in rather than freezing a
    /// source into a snapshot. The caller retains the source until return.
    fn execute_with_system_source(
        &self,
        _memory: &dyn GuestMemory,
        state: &mut GuestState,
        _system: &dyn SystemRegisterSource,
        _bound: u32,
    ) -> Result<NativeRun, NativeFault> {
        Err(NativeFault {
            executed: 0,
            fault: SemanticFault::UnsupportedSystemRegisterSource { address: state.pc },
        })
    }
    /// Invokes an unpublished one-instruction entry through raw architectural
    /// admission. None means the provider does not implement raw stepping.
    ///
    /// # Safety
    /// The caller retains and exclusively admits the native storage of
    /// `control` through return. No Rust architectural reference may span
    /// generated execution or its memory/system callbacks; those callbacks may
    /// reenter the same storage.
    #[expect(
        unsafe_code,
        reason = "raw debugger stepping preserves architectural admission"
    )]
    unsafe fn execute_step_raw(
        &self,
        _memory: &dyn GuestMemory,
        _control: &super::control::ExecutionControl,
        _system: &dyn SystemRegisterSource,
    ) -> Option<Result<NativeRun, NativeFault>> {
        None
    }
    /// Relocatable provider artifact. None means native persistence unsupported.
    fn export(&self) -> Option<Vec<u8>> {
        None
    }
}

pub trait CompileProvider: Send + Sync {
    /// Runtime/compiler identity for stored prescans, before startup arming.
    fn call_flags_sweep_version(&self) -> Option<u32> {
        None
    }

    /// Prepares the call-boundary decision for a decoded unit before it compiles. Returns true when
    /// existing tagged owners must be retired.
    fn prepare_call_flags(&self, _memory: &dyn GuestMemory, _captured: &CapturedRequest) -> bool {
        false
    }
    /// The same decision for a unit imported from the cache.
    fn prepare_imported_call_flags(
        &self,
        _memory: &dyn GuestMemory,
        _request: &TranslationRequest,
    ) -> bool {
        false
    }

    fn compatibility(&self) -> Compatibility;
    /// Debugging mode: polls keep a precise context, so a debugger request may return to dispatch
    /// from a poll.
    fn debugging(&self) -> bool {
        false
    }
    /// Captures and decodes the function at `entry` for `tier`, with
    /// `max_instructions` as the decoder's instruction limit. The captured
    /// bytes define compilation independently of the execution allowance.
    fn capture_for_tier(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        max_instructions: u32,
        tier: CompilationTier,
    ) -> Result<CapturedRequest, CaptureError>;
    /// A baseline capture.
    fn capture(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        max_instructions: u32,
    ) -> Result<CapturedRequest, CaptureError> {
        self.capture_for_tier(
            memory,
            entry,
            mode,
            max_instructions,
            CompilationTier::Baseline,
        )
    }
    /// Emits one relocatable static unit without publishing an executable owner.
    /// `None` when the unit produces no code (decoder Und in its first block).
    fn compile_for_store(
        &self,
        _memory: &dyn GuestMemory,
        _entry: u64,
        _mode: ExecutionMode,
        _bindings: &NativeBindings,
        _retire_call_flags: &dyn Fn(),
    ) -> Result<Option<StaticUnit>, TranslationError> {
        Err(TranslationError("native static storage unsupported".into()))
    }
    fn compile(
        &self,
        captured: &CapturedRequest,
        tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError>;
    /// Binds address-table cells while keeping the portable request independent
    /// of this process's host addresses. Providers without native calls use the
    /// same compilation path and need no binding implementation. Native PPTC
    /// compilation rejects decoder Und in the first sorted block before mapping;
    /// ordinary demand compilation retains its Undefined event behavior.
    fn compile_bound(
        &self,
        captured: &CapturedRequest,
        tier: CompilationTier,
        _bindings: &NativeBindings,
        _origin: CompileOrigin,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.compile(captured, tier)
    }
    /// Compiles one instruction for standalone host stepping. The executable
    /// is not published in the production function table.
    fn compile_prefix(
        &self,
        _request: &TranslationRequest,
        _tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        Err(TranslationError(
            "single-instruction stepping unsupported".into(),
        ))
    }
    /// Compatibility is checked by the cache before import. The provider must
    /// validate lengths, machine code, relocations, ABI and unwind registration.
    fn import(
        &self,
        _request: &TranslationRequest,
        _tier: CompilationTier,
        _artifact: &[u8],
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        Err(TranslationError(
            "native artifact import unsupported".into(),
        ))
    }
    /// Reconstructs native cell addresses from portable guest-address symbols.
    fn import_bound(
        &self,
        request: &TranslationRequest,
        tier: CompilationTier,
        artifact: &[u8],
        _bindings: &NativeBindings,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.import(request, tier, artifact)
    }
}

/// Compares captured code bytes with memory without allocating another
/// snapshot: once at persistent import, and before publishing a compile when
/// the invalidation log no longer covers its capture. GuestMemory still
/// supplies Execute admission for every access.
pub fn capture_matches(
    memory: &dyn GuestMemory,
    request: &TranslationRequest,
) -> Result<bool, CaptureError> {
    let width = if request.mode == ExecutionMode::Thumb {
        2
    } else {
        4
    };
    if !request.bytes.len().is_multiple_of(width) {
        return Ok(false);
    }
    for (index, bytes) in request.bytes.chunks_exact(width).enumerate() {
        let address = request
            .coverage_start
            .checked_add((index * width) as u64)
            .ok_or(CaptureError::Fetch {
                address: request.coverage_start,
                error: GuestMemoryError::OutOfRange,
            })?;
        let equal = if width == 2 {
            memory
                .fetch_halfword(address)
                .map_err(|error| CaptureError::Fetch { address, error })?
                .to_le_bytes()
                .as_slice()
                == bytes
        } else {
            memory
                .fetch_word(address)
                .map_err(|error| CaptureError::Fetch { address, error })?
                .to_le_bytes()
                .as_slice()
                == bytes
        };
        if !equal {
            return Ok(false);
        }
    }
    Ok(true)
}
