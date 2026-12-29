//! Native entries for host functions. Translated code reaches one through the same code-pointer
//! call as any guest function; the entry calls the host function in place, with no event or
//! kernel exit.
//!
//! At a code-pointer call every guest register is in its context home, apart from the pinned
//! registers of the register-passing convention, which the entry's fast adapter stores before the
//! call and reloads after it, as for any ordinary target. The entry itself therefore stores and
//! reloads no guest register; it switches to the host floating-point environment around the call.
use super::{
    encoding::{self, R11, RSP},
    fp_mode,
    link::{self, CHAIN_SCHEMA, ChainContext, CodeContext, NativeReturnReason, Stub},
    native,
};
use crate::{
    dispatch::{
        lifecycle::ExecutionControl,
        native_entry::NativeEntryCode,
        provider::{ExecutableTranslation, NativeFault, NativeRun},
    },
    guest::{
        GuestState, HostCall, HostCallFailed, HostFunction, NativeCallbackResult, SemanticFault,
        SystemRegisterSource, SystemRegisters,
    },
    x86_64::{
        Abi, CodeStorage, CompileError, NativeAssembler, compiler::call_convention::CONVENTION,
    },
};
use dynasmrt::{DynasmApi, dynasm};
use jinnxd_memory::GuestMemory;
use std::sync::Arc;

/// What a call's native entry embeds: the function and the address it was called at.
struct Entry {
    address: u64,
    function: HostFunction,
    owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

/// The executable entry of one registered host function. The engine keeps it for its own life,
/// so code that embeds its pointer stays valid.
pub(crate) struct HostCallCode {
    entry: Box<Entry>,
    stub: Stub,
    abi: Abi,
}
impl HostCallCode {
    pub(crate) fn new(
        address: u64,
        function: HostFunction,
        owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
        storage: &Arc<CodeStorage>,
    ) -> Result<Self, CompileError> {
        let abi = if cfg!(target_os = "windows") {
            Abi::Windows
        } else {
            Abi::SystemV
        };
        let entry = Box::new(Entry {
            address,
            function,
            owner,
        });
        let (bytes, epilogues) = entry_bytes(abi, &entry)?;
        let stub = Stub::publish(
            bytes,
            native::FRAME_SIZE as u32,
            &epilogues,
            abi,
            storage,
            true,
        )?;
        Ok(Self { entry, stub, abi })
    }
}

/// Calls the host function with the context in the first argument register and the entry in the
/// second, and returns the next guest address, or 0 with a return reason.
fn entry_bytes(
    abi: Abi,
    entry: &Entry,
) -> Result<(Vec<u8>, Vec<super::unwind::Epilogue>), CompileError> {
    let mut asm = NativeAssembler::new(0);
    let frame = native::FRAME_SIZE;
    let context = native::CONTEXT_SLOT;
    super::frame::allocate(&mut asm, frame as u32);
    let chain = encoding::first_argument(abi);
    encoding::store(&mut asm, encoding::Size::Qword, RSP, context, chain);
    fp_mode::enter(&mut asm, fp_mode::Callee::HostFunction, chain);
    let entry = std::ptr::from_ref(entry) as i64;
    let (helper, second) = match abi {
        Abi::SystemV => (call_system_v as *const () as i64, encoding::RSI),
        Abi::Windows => (call_windows as *const () as i64, encoding::RDX),
    };
    super::backend::move_immediate(&mut asm, second, entry as u64);
    dynasm!(asm; .arch x64; mov rax, QWORD helper; call rax);
    fp_mode::resume_from(&mut asm, fp_mode::Callee::HostFunction, context, R11);
    dynasm!(asm; .arch x64; add rsp, DWORD frame);
    let restored = asm.offset().0;
    dynasm!(asm; .arch x64; ret);
    let end = asm.offset().0;
    Ok((
        asm.finalize().map_err(CompileError::Assembly)?,
        vec![super::unwind::Epilogue { restored, end }],
    ))
}

extern "sysv64" fn call_system_v(context: CodeContext, entry: *const Entry) -> u64 {
    // SAFETY: the entry's code embeds a pointer to the Box its owner keeps.
    call_native(context.chain(), unsafe { &*entry })
}
extern "win64" fn call_windows(context: CodeContext, entry: *const Entry) -> u64 {
    // SAFETY: as in `call_system_v`.
    call_native(context.chain(), unsafe { &*entry })
}

/// A completed call continues at the PC it leaves; then the interrupt and shutdown poll runs, as
/// at the end of a translated block.
fn call_native(context: *mut ChainContext, entry: &Entry) -> u64 {
    // SAFETY: the running invocation (`link::Installed`) retains this storage and its
    // capabilities; these reads borrow no architecture.
    let (state, memory) = unsafe {
        let capabilities = native::Context::capabilities(&raw const (*context).helper);
        (
            ChainContext::architecture(context),
            capabilities.memory.expect("native invocation memory"),
        )
    };
    // SAFETY: the invocation admits the architecture to this synchronous call, and no reference
    // to it is live.
    if let Err(fault) = unsafe { call(entry, state, memory) } {
        // SAFETY: the call has returned; no reference to the storage is live.
        unsafe {
            native::Context::fail(&raw mut (*context).helper, fault);
            (*context).reason = NativeReturnReason::Fault;
        }
        return 0;
    }
    // SAFETY: installed storage lives in its execution control (`ChainContext::install`).
    let control = unsafe { ExecutionControl::of_native(context) };
    if control.synchronization_pending() && link::synchronize(context) == NativeCallbackResult::Stop
    {
        // SAFETY: no reference to the storage is live.
        unsafe { (*context).reason = NativeReturnReason::Control };
        return 0;
    }
    // SAFETY: as above.
    unsafe { (*state).pc }
}

/// Runs the function at `entry` on `state`. The PC stays at the called address while the function
/// runs, which is where a debugger sees a thread blocked in it. The guest then continues at `x30`
/// unless the function set another PC or restarts the call; a failed or panicking function leaves
/// the PC at the called address.
///
/// # Safety
/// `state` is live architecture admitted to this call, and no reference to it is live.
unsafe fn call(
    entry: &Entry,
    state: *mut GuestState,
    memory: &dyn GuestMemory,
) -> Result<(), SemanticFault> {
    // SAFETY: the caller admits the architecture; this access ends before the call.
    unsafe { (*state).pc = entry.address };
    // SAFETY: as above.
    let mut call = unsafe {
        HostCall::new(
            state,
            memory,
            entry.address,
            entry.function.data,
            entry.owner.as_deref(),
        )
    };
    let function = entry.function.call;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| function(&mut call)));
    let cause = match result {
        Ok(Ok(())) => {
            let restart = call.restarting();
            // SAFETY: the call has returned and holds no reference.
            unsafe {
                if !restart && (*state).pc == entry.address {
                    (*state).pc = (*state).registers.x[30];
                }
            }
            return Ok(());
        }
        Ok(Err(HostCallFailed)) => call.take_failure(),
        Err(_) => None,
    };
    // SAFETY: the call has returned and holds no reference.
    unsafe { (*state).pc = entry.address };
    Err(SemanticFault::HostFunction {
        address: entry.address,
        name: entry.function.name,
        facility: entry.function.facility,
        cause,
    })
}

/// Runs the call outside translated code: stepping and the standalone tooling loop. It counts as
/// one instruction.
///
/// # Safety
/// As for `call`.
unsafe fn run_one(
    entry: &Entry,
    state: *mut GuestState,
    memory: &dyn GuestMemory,
) -> Result<NativeRun, NativeFault> {
    // SAFETY: the caller's guarantee.
    match unsafe { call(entry, state, memory) } {
        Ok(()) => Ok(NativeRun {
            executed: 1,
            event: None,
        }),
        Err(fault) => Err(NativeFault { executed: 0, fault }),
    }
}

impl ExecutableTranslation for HostCallCode {
    fn native_entry(&self) -> Option<NativeEntryCode<'_>> {
        let fast_offset = if CONVENTION.enabled(self.abi) {
            link::fast_offset()
        } else {
            0
        };
        // SAFETY: this owner retains the entry's code, unwind registration and embedded `Entry`
        // for its life. Offset zero takes the context and returns the next guest address; the fast
        // adapter preserves the context register and the pinned homes. Calls on independent
        // contexts share nothing mutable.
        Some(unsafe {
            NativeEntryCode::new_for_abi(
                self.stub.pointer(),
                self.abi,
                fast_offset as u32,
                CHAIN_SCHEMA,
                self.stub.len(),
            )
        })
    }
    fn fixed_length(&self) -> Option<u32> {
        Some(1)
    }
    fn execute(
        &self,
        memory: &dyn GuestMemory,
        state: &mut GuestState,
        _system: SystemRegisters,
        _bound: u32,
    ) -> Result<NativeRun, NativeFault> {
        // SAFETY: the pointer reborrows the caller's exclusive reference and nothing else uses
        // the reference until the call returns. The standalone loop installs no kernel callbacks,
        // so no kernel wait inside the call can admit another accessor.
        unsafe { run_one(&self.entry, std::ptr::from_mut(state), memory) }
    }
    fn execute_with_system_source(
        &self,
        memory: &dyn GuestMemory,
        state: &mut GuestState,
        _system: &dyn SystemRegisterSource,
        _bound: u32,
    ) -> Result<NativeRun, NativeFault> {
        // SAFETY: as in `execute`.
        unsafe { run_one(&self.entry, std::ptr::from_mut(state), memory) }
    }
    unsafe fn execute_step_raw(
        &self,
        memory: &dyn GuestMemory,
        control: &ExecutionControl,
        _system: &dyn SystemRegisterSource,
    ) -> Option<Result<NativeRun, NativeFault>> {
        // SAFETY: the caller admits the control's storage exclusively through return.
        let state = unsafe { ChainContext::architecture(control.native()) };
        // SAFETY: the admitted storage holds the architecture, and no reference to it is live.
        Some(unsafe { run_one(&self.entry, state, memory) })
    }
}
