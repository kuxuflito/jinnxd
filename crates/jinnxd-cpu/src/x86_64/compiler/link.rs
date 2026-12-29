//! Invocation inputs and cold resolution for native code-pointer calls.
use super::{call_convention::CONVENTION, encoding, fp_mode, native, unwind};
use crate::x86_64::compiler::encoding::{Arithmetic, R8, R9, R11, RAX, RCX, RSP, Size};
use crate::{
    dispatch::{
        function_table::{Layout, NativeBindings},
        lifecycle::ExecutionExit,
        native_entry::NativeEntryCode,
        provider::{ExecutableTranslation, TranslationError},
    },
    guest::{ExecutionMode, GuestEvent, GuestState, NativeCallbackResult, SystemRegisters},
    x86_64::{Abi, CodeStorage, CompileError, ExecutableCode, NativeAssembler},
};
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm};
use std::{
    mem::offset_of,
    sync::{Arc, atomic::AtomicBool},
};

pub(crate) use super::native::Capabilities;

pub(super) const CHAIN_SCHEMA: u32 = 19;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeReturnReason {
    UnitComplete = 0,
    Control = 1,
    Event = 2,
    Fault = 3,
    ResolutionFailed = 4,
}

/// Implemented by the invocation's CPU owner. Successful resolution publishes
/// the translation and retains it, including after replacement, until native
/// execution and compilation workers have drained.
pub(crate) trait NativeCodeResolver {
    fn resolve(
        &self,
        address: u64,
        mode: ExecutionMode,
    ) -> Result<Arc<dyn ExecutableTranslation>, ExecutionExit>;
    fn promote(&self, address: u64, mode: ExecutionMode);
    fn retire_call_flags(&self) {}
    /// The store at `pc` faulted on a write-notice page; its translations take the noticed
    /// store form from their next compile. False when the resolver keeps no noticed stores.
    fn notice_store(&self, _pc: u64) -> bool {
        false
    }
}

pub(crate) struct NativeInputs<'a> {
    pub bindings: &'a NativeBindings,
    pub shutdown: Option<&'a AtomicBool>,
    /// The code keeps a precise context at polls (CompileProvider::debugging).
    pub debugging: bool,
}

#[repr(C)]
pub(super) struct ChainContextInputs {
    pub table: *const u64,
    pub mask: u64,
    pub dispatcher: *const u8,
    pub resolver: *const u8,
    pub shutdown: *const AtomicBool,
    pub sparse: u8,
    pub last_shift: u8,
    pub fast_offset: u32,
    pub event: *const u8,
    pub synchronize: *const u8,
    pub poll: *const u8,
    pub promote: *const u8,
}
impl Default for ChainContextInputs {
    fn default() -> Self {
        Self {
            table: std::ptr::null(),
            mask: 0,
            dispatcher: std::ptr::null(),
            resolver: std::ptr::null(),
            shutdown: std::ptr::null(),
            sparse: 0,
            last_shift: 2,
            fast_offset: 0,
            event: std::ptr::null(),
            synchronize: std::ptr::null(),
            poll: std::ptr::null(),
            promote: std::ptr::null(),
        }
    }
}

/// One guest context's native storage, owned by its `ExecutionControl` for the context's whole
/// life. Translated code receives a pointer into it (`CodeContext`, `layout::CODE_BIAS`): the
/// dispatch inputs and the invocation's results, then the helper context ending with the
/// architecture, then the fields translated code touches most, which share the register file's
/// one-byte displacement window. Invocations install their inputs and borrowed capabilities through
/// `Installed`.
#[repr(C)]
pub(crate) struct ChainContext {
    pub(super) inputs: ChainContextInputs,
    pub(super) host_mxcsr: u32,
    debugging: bool,
    boundary_requested: bool,
    resolution_failure: Option<ExecutionExit>,
    pub(super) helper: native::Context,
    pub(super) stack_limit: u64,
    pub(super) reason: NativeReturnReason,
    /// Depth of nested translated calls, checked by the recursion guard.
    pub(super) call_depth: u32,
}
// The window's fields directly follow the architecture and end the storage,
// which the synchronization counter follows.
const _: () = assert!(
    offset_of!(ChainContext, stack_limit)
        == offset_of!(ChainContext, helper) + std::mem::size_of::<native::Context>()
        && offset_of!(ChainContext, call_depth) + 4 == std::mem::size_of::<ChainContext>()
);
impl ChainContext {
    /// The storage of a new `ExecutionControl`.
    pub(crate) fn new(_: crate::dispatch::lifecycle::StorageOwner) -> Self {
        Self {
            helper: native::Context::default(),
            inputs: ChainContextInputs::default(),
            reason: NativeReturnReason::UnitComplete,
            host_mxcsr: 0,
            stack_limit: 0,
            call_depth: 0,
            debugging: false,
            boundary_requested: false,
            resolution_failure: None,
        }
    }
}
/// The pointer translated code holds and passes to its helpers: its native
/// storage plus `layout::CODE_BIAS`.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub(crate) struct CodeContext(*mut u8);
impl CodeContext {
    /// # Safety
    /// `chain` is the native storage of a live `ExecutionControl`, whose
    /// allocation holds the whole displacement window.
    pub(crate) unsafe fn of(chain: *mut ChainContext) -> Self {
        Self(chain.cast::<u8>().wrapping_add(super::layout::CODE_BIAS))
    }
    pub(crate) fn chain(self) -> *mut ChainContext {
        self.0.wrapping_sub(super::layout::CODE_BIAS).cast()
    }
    pub(super) fn helper(self) -> *mut native::Context {
        // SAFETY: the projection stays inside the storage this pointer names.
        unsafe { &raw mut (*self.chain()).helper }
    }
}
impl ChainContext {
    /// The architecture of the storage at `this`, without borrowing the rest.
    ///
    /// # Safety
    /// `this` names live native storage.
    pub(crate) unsafe fn architecture(this: *mut Self) -> *mut GuestState {
        // SAFETY: the caller's storage contains the projected field.
        unsafe { &raw mut (*this).helper.state }
    }
    /// Installs one invocation's inputs and borrowed capabilities on the
    /// storage of `control`. The guard removes the capabilities when it drops;
    /// invocations do not nest.
    ///
    /// # Safety
    /// The storage is exclusively admitted for native execution through the
    /// guard's life; no Rust reference to it survives this call.
    pub(crate) unsafe fn install<'a>(
        control: &'a crate::dispatch::lifecycle::ExecutionControl,
        capabilities: &'a native::Capabilities<'a>,
        inputs: NativeInputs<'a>,
        system: Option<SystemRegisters>,
    ) -> std::io::Result<Installed<'a>> {
        let stack_limit = super::stack_guard::limit()?;
        let Layout { base, mask, levels } = inputs.bindings.layout();
        let dispatcher = inputs.bindings.dispatcher();
        let context = control.native();
        // SAFETY: the caller admits this exclusive short access.
        let frame = unsafe { &mut *context };
        let previous = frame.helper.swap_capabilities(capabilities);
        assert!(previous.is_null(), "native invocations do not nest");
        frame.helper.system = system;
        frame.helper.fault = None;
        frame.helper.failed = 0;
        frame.helper.event = None;
        frame.helper.native_system_data = std::ptr::null();
        frame.helper.native_system_calls = [0; 4];
        frame.stack_limit = stack_limit;
        frame.inputs = ChainContextInputs {
            table: base,
            mask,
            dispatcher: dispatcher.entry_pointer(),
            resolver: dispatcher.resolver_pointer(),
            shutdown: inputs.shutdown.map_or(std::ptr::null(), std::ptr::from_ref),
            sparse: u8::from(levels.len() == 1),
            last_shift: levels.last().expect("function table level").shift as u8,
            fast_offset: dispatcher.fast_offset() as u32,
            event: match dispatcher.abi {
                Abi::SystemV => event_system_v as *const u8,
                Abi::Windows => event_windows as *const u8,
            },
            synchronize: match dispatcher.abi {
                Abi::SystemV => synchronize_system_v as *const u8,
                Abi::Windows => synchronize_windows as *const u8,
            },
            poll: dispatcher.poll_pointer(),
            promote: match dispatcher.abi {
                Abi::SystemV => promote_system_v as *const u8,
                Abi::Windows => promote_windows as *const u8,
            },
        };
        frame.debugging = inputs.debugging;
        frame.boundary_requested = false;
        frame.resolution_failure = None;
        Ok(Installed {
            context,
            _capabilities: std::marker::PhantomData,
        })
    }
}

/// An installed invocation of one native context.
pub(crate) struct Installed<'a> {
    context: *mut ChainContext,
    _capabilities: std::marker::PhantomData<&'a native::Capabilities<'a>>,
}
impl Drop for Installed<'_> {
    fn drop(&mut self) {
        // SAFETY: generated code and every callback of this invocation returned.
        unsafe { (*self.context).helper.swap_capabilities(std::ptr::null()) };
    }
}
impl Installed<'_> {
    /// The context's architecture.
    pub(crate) fn state(&self) -> *mut GuestState {
        // SAFETY: the installation retains the live context.
        unsafe { ChainContext::architecture(self.context) }
    }
    /// A thread's recursion guard starts at zero on dispatch entry.
    pub(crate) fn reset_call_depth(&self) {
        // SAFETY: no generated code runs; only this short access is live.
        unsafe { (*self.context).call_depth = 0 };
    }
    pub(crate) fn admit_native_system(&self) -> bool {
        // SAFETY: the installation retains the storage and its capabilities.
        // No generated code runs, and no reference to the storage spans the
        // system source callback, which may reenter it.
        let helper = unsafe { &raw mut (*self.context).helper };
        // SAFETY: as above.
        let capabilities = unsafe { native::Context::capabilities(helper) };
        let native = capabilities.system_source.and_then(|source| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| source.native_source()))
                .ok()
                .flatten()
        });
        let native = native.or_else(|| {
            // SAFETY: as above; this access follows the callback, and the
            // registers' data stays in the storage for the installation.
            unsafe { (*helper).system.as_ref() }.map(crate::guest::NativeSystemRegisters::new)
        });
        let Some((data, calls)) = native.map(|native| (native.data, native.calls)) else {
            return false;
        };
        // SAFETY: as above; no reference to the storage is live.
        unsafe {
            (*helper).native_system_data = data;
            (*helper).native_system_calls = calls;
        }
        true
    }
    /// # Safety
    /// Retain the entry, every reachable published/replaced translation and its
    /// bindings through return. The execution protocol admits this raw state and
    /// controls any callback/debugger access; no other Rust state borrow is live.
    pub(crate) unsafe fn invoke(
        &self,
        entry: &NativeEntryCode<'_>,
        dispatcher: &NativeDispatchStub,
    ) -> u64 {
        assert_eq!(entry.abi(), dispatcher.abi);
        assert_eq!(entry.schema(), CHAIN_SCHEMA);
        assert_eq!(entry.fast_offset() as usize, dispatcher.fast_offset());
        assert!(
            self.admit_native_system(),
            "production counter source admitted at outer entry"
        );
        // SAFETY: the caller retains the complete native target set and admits
        // the raw architectural cell for this synchronous invocation.
        unsafe { self.invoke_code(entry.code(), entry.abi(), &dispatcher.host_entry) }
    }
    /// # Safety
    /// The pointer names retained one-context ordinary code for this ABI. The
    /// raw architectural cell is admitted under the same invocation protocol.
    pub(super) unsafe fn invoke_code(
        &self,
        pointer: *const u8,
        abi: Abi,
        host_entry: &fp_mode::chain::Entry,
    ) -> u64 {
        // SAFETY: the installation admits these short accesses; no reference
        // survives into generated code.
        unsafe { (*self.context).reason = NativeReturnReason::UnitComplete };
        // SAFETY: capabilities belong to this installation and the context has no
        // Rust architectural borrow across the generated invocation.
        let view =
            unsafe { native::Context::capabilities(std::ptr::addr_of!((*self.context).helper)) }
                .memory
                .and_then(|memory| memory.native_view());
        // SAFETY: this synchronous invocation retains the context and mapping;
        // the scope retires after generated code and its callbacks return.
        let _failure = unsafe {
            jinnxd_memory::NativeFailureScope::enter(
                view.as_ref().map_or(0, |view| view.base()),
                self.context.cast(),
                native_access_failure,
                native_access_notice,
            )
        };
        // SAFETY: the caller retains the target and host boundary and admits its state.
        let next =
            unsafe { fp_mode::chain::invoke(self.context, pointer, abi, host_entry.pointer()) };
        // Exceptional exits return the stop address 0 and leave their PC published in the state.
        // SAFETY: generated execution and every reentrant callback have returned.
        unsafe {
            if (*self.context).reason == NativeReturnReason::UnitComplete {
                (*self.context).helper.state.pc = next;
            }
        }
        next
    }
    pub(super) fn take_event(&self) -> Option<GuestEvent> {
        // SAFETY: no generated code runs; only this short access is live.
        unsafe { (*self.context).helper.event.take() }
    }
    pub(crate) fn return_reason(&self) -> NativeReturnReason {
        // SAFETY: no generated code runs; only this short access is live.
        unsafe { (*self.context).reason }
    }
    pub(crate) fn take_fault(&self) -> Option<crate::guest::SemanticFault> {
        // SAFETY: no generated code runs; only this short access is live.
        unsafe { (*self.context).helper.fault.take() }
    }
    pub(crate) fn take_boundary_request(&self) -> bool {
        // SAFETY: no generated code runs; only this short access is live.
        unsafe { std::mem::take(&mut (*self.context).boundary_requested) }
    }
    pub(crate) fn take_resolution_failure(&self) -> Option<ExecutionExit> {
        // SAFETY: no generated code runs; only this short access is live.
        unsafe { (*self.context).resolution_failure.take() }
    }
}

fn event(
    context: *const ChainContext,
    kind: u32,
    address: u64,
    value: u32,
) -> NativeCallbackResult {
    let event = match kind {
        0 => GuestEvent::SupervisorCall {
            address,
            immediate: value,
        },
        1 => GuestEvent::Breakpoint {
            address,
            immediate: value,
        },
        2 => GuestEvent::Undefined {
            address,
            word: value,
        },
        3 => GuestEvent::InvalidateCacheLine { address },
        _ => return NativeCallbackResult::Stop,
    };
    // SAFETY: the installation retains this context and its borrowed
    // capabilities until all generated calls return. This read creates no
    // architecture borrow.
    let callbacks =
        unsafe { native::Context::capabilities(&raw const (*context).helper).callbacks };
    let result = match callbacks {
        Some(callbacks) => callbacks.handle_guest_event(event),
        None => NativeCallbackResult::Stop,
    };
    // SAFETY: installed storage lives in its execution control (`install`).
    let control = unsafe { crate::dispatch::lifecycle::ExecutionControl::of_native(context) };
    // A returning supervisor call is followed by the synchronization poll before the next guest
    // instruction.
    if result == NativeCallbackResult::Continue
        && matches!(event, GuestEvent::SupervisorCall { .. })
        && control.synchronization_pending()
    {
        return synchronize(context);
    }
    result
}

/// The poll's slow path: rearm, deliver a claimed interrupt to the kernel, then leave the frame
/// when the context must return to dispatch. A callback Stop leaves the architecture as the
/// callback published it.
pub(super) fn synchronize(context: *const ChainContext) -> NativeCallbackResult {
    use std::sync::atomic::Ordering::Acquire;
    // SAFETY: the installation retains this context and its capabilities.
    // Only the copied capability reference survives a potentially blocking call.
    let (callbacks, shutdown) = unsafe {
        (
            native::Context::capabilities(&raw const (*context).helper).callbacks,
            (*context).inputs.shutdown.as_ref(),
        )
    };
    // SAFETY: installed storage lives in its execution control (`install`).
    let control = unsafe { crate::dispatch::lifecycle::ExecutionControl::of_native(context) };
    let Some(callbacks) = callbacks else {
        return NativeCallbackResult::Stop;
    };
    // Rearm precedes cause consumption; a request published after it zeroes
    // the counter again for the next poll.
    control.rearm_counter();
    if control.claim_native_interrupt() && callbacks.synchronize() == NativeCallbackResult::Stop {
        return NativeCallbackResult::Stop;
    }
    // Requests made while the callback ran (a debugger edit with its host return, a stop or engine
    // shutdown) are observed after it returns. Only debugging code publishes the context a host
    // return or step resumes from, so debugger steps are consumed only in that mode.
    // SAFETY: the invoking frame owns this flag; no reference to it is live.
    let debugging = unsafe { (*context).debugging };
    let boundary = shutdown.is_some_and(|flag| flag.load(Acquire))
        || control.is_stopped()
        || debugging && control.native_boundary_pending();
    if boundary {
        // SAFETY: only this synchronous native invocation accesses its helper
        // metadata; the callback has returned and holds no reference to it.
        unsafe { (*context.cast_mut()).boundary_requested = true };
        NativeCallbackResult::Stop
    } else {
        NativeCallbackResult::Continue
    }
}

extern "sysv64" fn event_system_v(
    context: CodeContext,
    kind: u32,
    address: u64,
    value: u32,
) -> NativeCallbackResult {
    event(context.chain(), kind, address, value)
}
extern "win64" fn event_windows(
    context: CodeContext,
    kind: u32,
    address: u64,
    value: u32,
) -> NativeCallbackResult {
    event(context.chain(), kind, address, value)
}
extern "sysv64" fn synchronize_system_v(context: CodeContext) -> NativeCallbackResult {
    synchronize(context.chain())
}
extern "win64" fn synchronize_windows(context: CodeContext) -> NativeCallbackResult {
    synchronize(context.chain())
}

fn promote(context: *const ChainContext, address: u64, mode: u32) {
    let mode = match mode {
        0 => ExecutionMode::A64,
        1 => ExecutionMode::Arm,
        2 => ExecutionMode::Thumb,
        _ => return,
    };
    // A failed promotion request leaves the entry at its current tier.
    drop(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || {
            // SAFETY: the invoking frame retains the resolver for this native call.
            // This field access does not borrow architectural state.
            let source = unsafe {
                native::Context::capabilities(&raw const (*context).helper)
                    .resolver
                    .expect("native promotion resolver")
            };
            source.promote(address, mode);
        },
    )));
}
extern "sysv64" fn promote_system_v(context: CodeContext, address: u64, mode: u32) {
    promote(context.chain(), address, mode);
}
extern "win64" fn promote_windows(context: CodeContext, address: u64, mode: u32) {
    promote(context.chain(), address, mode);
}

fn audit_call_flags(context: *const ChainContext, target: u64, site: u64, returns: u32) {
    // A failed audit leaves the call-boundary decisions unchanged.
    drop(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || {
            // SAFETY: the native invocation retains these helper inputs. Neither
            // copying the memory/source fields nor probing creates a state borrow.
            let capabilities =
                unsafe { *native::Context::capabilities(&raw const (*context).helper) };
            let (memory, source) = (capabilities.memory, capabilities.resolver);
            if let Some(memory) = memory
                && crate::dispatch::call_flags::session().check_transfer(
                    memory,
                    target,
                    site,
                    returns != 0,
                )
                && let Some(source) = source
            {
                source.retire_call_flags();
            }
        },
    )));
}
extern "sysv64" fn audit_system_v(context: CodeContext, target: u64, site: u64, returns: u32) {
    audit_call_flags(context.chain(), target, site, returns);
}
extern "win64" fn audit_windows(context: CodeContext, target: u64, site: u64, returns: u32) {
    audit_call_flags(context.chain(), target, site, returns);
}
pub(super) fn audit_symbol(abi: Abi) -> usize {
    match abi {
        Abi::SystemV => audit_system_v as *const () as usize,
        Abi::Windows => audit_windows as *const () as usize,
    }
}

fn resolve(context: *mut ChainContext) -> usize {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: native admission retains this frame and architectural cell.
        // These copied values outlive no architecture reference across resolution.
        let (source, address, mode) = unsafe {
            let helper = &raw const (*context).helper;
            (
                native::Context::capabilities(helper)
                    .resolver
                    .expect("native function resolver"),
                (*helper).state.pc,
                (*helper).state.mode,
            )
        };
        let translation = source.resolve(address, mode)?;
        let entry = translation.native_entry().ok_or_else(|| {
            ExecutionExit::Compile(TranslationError(
                "resolved translation has no native entry".into(),
            ))
        })?;
        // SAFETY: the live frame stores the convention of its retained dispatcher.
        let expected_fast = unsafe { (*context).inputs.fast_offset };
        if entry.schema() != CHAIN_SCHEMA || entry.fast_offset() != expected_fast {
            return Err(ExecutionExit::Compile(TranslationError(
                "incompatible native call convention".into(),
            )));
        }
        Ok(entry.code() as usize)
    }))
    .unwrap_or_else(|_| {
        Err(ExecutionExit::Compile(TranslationError(
            "native function resolution panicked".into(),
        )))
    });
    match result {
        Ok(pointer) => pointer,
        Err(error) => {
            // SAFETY: no frame or architectural borrow survives resolution.
            unsafe {
                (*context).resolution_failure = Some(error);
                (*context).reason = NativeReturnReason::ResolutionFailed;
            }
            0
        }
    }
}
extern "sysv64" fn resolve_sysv(context: CodeContext) -> usize {
    resolve(context.chain())
}
extern "win64" fn resolve_windows(context: CodeContext) -> usize {
    resolve(context.chain())
}

pub(super) fn fast_offset() -> usize {
    if CONVENTION.enabled(if cfg!(target_os = "windows") {
        Abi::Windows
    } else {
        Abi::SystemV
    }) {
        CONVENTION.entry_offset()
    } else {
        0
    }
}

pub(super) struct Stub {
    _unwind: Vec<unwind::Registration>,
    code: ExecutableCode,
}
impl Stub {
    pub(super) fn publish(
        bytes: Vec<u8>,
        frame: u32,
        epilogues: &[unwind::Epilogue],
        abi: Abi,
        storage: &Arc<CodeStorage>,
        adapt: bool,
    ) -> Result<Self, CompileError> {
        let prefix = (adapt && CONVENTION.enabled(abi))
            .then(|| CONVENTION.adapter())
            .transpose()?;
        let offset = prefix.as_ref().map_or(0, |prefix| prefix.body_offset);
        let mut image = prefix
            .as_ref()
            .map_or_else(Vec::new, |prefix| prefix.bytes.clone());
        image.extend_from_slice(&bytes);
        let code = storage
            .publish(&unwind::image(&image, frame))
            .map_err(CompileError::Memory)?;
        let mut registrations = Vec::new();
        #[cfg(target_os = "linux")]
        {
            if let Some(prefix) = prefix {
                registrations.push(
                    unwind::Registration::new_range_with_epilogues_and_saves(
                        &code,
                        0,
                        prefix.fast_offset,
                        0,
                        &[],
                        &[],
                    )
                    .map_err(CompileError::Memory)?,
                );
                registrations.push(
                    unwind::Registration::new_range_with_epilogues_and_saves(
                        &code,
                        prefix.offset,
                        prefix.length,
                        prefix.frame,
                        &[prefix.epilogue],
                        &prefix.saves,
                    )
                    .map_err(CompileError::Memory)?,
                );
            }
            registrations.push(
                unwind::Registration::new_range_with_epilogues_and_saves(
                    &code,
                    offset,
                    bytes.len(),
                    frame,
                    epilogues,
                    &[],
                )
                .map_err(CompileError::Memory)?,
            );
        }
        #[cfg(target_os = "windows")]
        {
            assert_eq!(offset, 0);
            registrations.push(
                unwind::Registration::new_with_epilogues_and_saves(
                    &code,
                    bytes.len(),
                    frame,
                    epilogues,
                    &[],
                )
                .map_err(CompileError::Memory)?,
            );
        }
        Ok(Self {
            _unwind: registrations,
            code,
        })
    }
    pub(super) fn pointer(&self) -> *const u8 {
        self.code.ptr(dynasmrt::AssemblyOffset(0))
    }
    pub(super) fn len(&self) -> usize {
        self.code.len()
    }
}

/// Immutable ordinary dispatch and resolving entries, each exposing the common
/// fast adapter. Neither entry carries a unit descriptor or a resume selector.
pub(crate) struct NativeDispatchStub {
    host_entry: fp_mode::chain::Entry,
    resolve: Stub,
    dispatch: Stub,
    poll: Option<Stub>,
    abi: Abi,
}
impl NativeDispatchStub {
    pub fn new() -> Result<Self, CompileError> {
        Self::new_in(&Arc::new(CodeStorage::new()))
    }
    pub(crate) fn new_in(storage: &Arc<CodeStorage>) -> Result<Self, CompileError> {
        Self::new_for_abi_in(
            if cfg!(target_os = "windows") {
                Abi::Windows
            } else {
                Abi::SystemV
            },
            storage,
        )
    }
    pub(super) fn new_for_abi(abi: Abi) -> Result<Self, CompileError> {
        Self::new_for_abi_in(abi, &Arc::new(CodeStorage::new()))
    }
    fn new_for_abi_in(abi: Abi, storage: &Arc<CodeStorage>) -> Result<Self, CompileError> {
        let host_entry = fp_mode::chain::Entry::new_in(abi, storage)?;
        let (bytes, frame, epilogues) = resolver_bytes(abi)?;
        let resolve = Stub::publish(bytes, frame, &epilogues, abi, storage, true)?;
        let (bytes, epilogues) = dispatch_bytes(abi, resolve.pointer())?;
        let dispatch = Stub::publish(bytes, 0, &epilogues, abi, storage, true)?;
        let poll = if CONVENTION.poll_stub(abi) {
            let (bytes, frame, epilogues) = poll_bytes()?;
            Some(Stub::publish(
                bytes, frame, &epilogues, abi, storage, false,
            )?)
        } else {
            None
        };
        Ok(Self {
            host_entry,
            resolve,
            dispatch,
            poll,
            abi,
        })
    }
    pub(crate) fn entry_pointer(&self) -> *const u8 {
        self.dispatch.pointer()
    }
    pub(crate) fn resolver_pointer(&self) -> *const u8 {
        self.resolve.pointer()
    }
    pub(crate) fn poll_pointer(&self) -> *const u8 {
        self.poll.as_ref().map_or(std::ptr::null(), Stub::pointer)
    }
    pub(crate) fn fast_offset(&self) -> usize {
        if CONVENTION.enabled(self.abi) {
            fast_offset()
        } else {
            0
        }
    }
}

fn poll_bytes() -> Result<(Vec<u8>, u32, Vec<unwind::Epilogue>), CompileError> {
    let mut asm = NativeAssembler::new(0);
    let frame = 328;
    let saved = [
        encoding::RCX,
        encoding::RDX,
        encoding::RSI,
        encoding::RDI,
        encoding::R8,
        encoding::R9,
        encoding::R10,
        encoding::R11,
    ];
    let chain_slot = saved
        .iter()
        .position(|&register| register == encoding::RDI)
        .expect("poll preserves the chain context") as i32
        * 8;
    super::frame::allocate(&mut asm, frame);
    for (index, register) in saved.into_iter().enumerate() {
        let offset = index as i32 * 8;
        encoding::store(&mut asm, Size::Qword, RSP, offset, register);
    }
    for register in 0..16u8 {
        let offset = 64 + i32::from(register) * 16;
        encoding::store_vector(&mut asm, RSP, offset, register);
    }
    let synchronize = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, inputs))
        + offset_of!(ChainContextInputs, synchronize) as i32;
    // Only the result register is clobbered; the cold caller publishes the
    // poll address and its homes.
    fp_mode::enter(&mut asm, fp_mode::Callee::Synchronize, encoding::RDI);
    encoding::call_memory(&mut asm, encoding::RDI, synchronize);
    fp_mode::resume_from(
        &mut asm,
        fp_mode::Callee::Synchronize,
        chain_slot,
        encoding::RDI,
    );
    for register in 0..16u8 {
        let offset = 64 + i32::from(register) * 16;
        encoding::load_vector(&mut asm, register, RSP, offset);
    }
    for (index, register) in saved.into_iter().enumerate().rev() {
        let offset = index as i32 * 8;
        encoding::load(&mut asm, Size::Qword, register, RSP, offset);
    }
    dynasm!(asm; .arch x64; add rsp, DWORD frame as i32);
    let restored = asm.offset().0;
    dynasm!(asm; .arch x64; ret);
    let end = asm.offset().0;
    Ok((
        asm.finalize().map_err(CompileError::Assembly)?,
        frame,
        vec![unwind::Epilogue { restored, end }],
    ))
}

fn resolver_bytes(abi: Abi) -> Result<(Vec<u8>, u32, Vec<unwind::Epilogue>), CompileError> {
    let mut asm = NativeAssembler::new(0);
    let frame = native::FRAME_SIZE as u32;
    let context = native::CONTEXT_SLOT;
    super::frame::allocate(&mut asm, frame);
    let chain = encoding::first_argument(abi);
    encoding::store(&mut asm, Size::Qword, RSP, context, chain);
    fp_mode::enter(&mut asm, fp_mode::Callee::Resolve, chain);
    let helper = match abi {
        Abi::SystemV => resolve_sysv as *const () as usize,
        Abi::Windows => resolve_windows as *const () as usize,
    };
    dynasm!(asm; .arch x64; mov rax, QWORD helper as i64; call rax);
    fp_mode::resume_from(&mut asm, fp_mode::Callee::Resolve, context, R11);
    let failed = asm.new_dynamic_label();
    dynasm!(asm; .arch x64; test rax, rax; jz =>failed);
    match abi {
        Abi::SystemV => encoding::load(&mut asm, Size::Qword, encoding::RDI, RSP, context),
        Abi::Windows => encoding::load(&mut asm, Size::Qword, RCX, RSP, context),
    }
    dynasm!(asm; .arch x64; add rsp, DWORD frame as i32);
    let restored = asm.offset().0;
    dynasm!(asm; .arch x64; jmp rax);
    let mut epilogues = vec![unwind::Epilogue {
        restored,
        end: asm.offset().0,
    }];
    dynasm!(asm; .arch x64; =>failed; add rsp, DWORD frame as i32);
    let restored = asm.offset().0;
    dynasm!(asm; .arch x64; ret);
    epilogues.push(unwind::Epilogue {
        restored,
        end: asm.offset().0,
    });
    Ok((
        asm.finalize().map_err(CompileError::Assembly)?,
        frame,
        epilogues,
    ))
}

fn dispatch_bytes(
    abi: Abi,
    resolver: *const u8,
) -> Result<(Vec<u8>, Vec<unwind::Epilogue>), CompileError> {
    let mut asm = NativeAssembler::new(0);
    let inputs = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, inputs));
    let table = inputs + offset_of!(ChainContextInputs, table) as i32;
    let mask = inputs + offset_of!(ChainContextInputs, mask) as i32;
    let sparse = inputs + offset_of!(ChainContextInputs, sparse) as i32;
    let last_shift = inputs + offset_of!(ChainContextInputs, last_shift) as i32;
    let address = super::layout::state(offset_of!(GuestState, pc));
    let fallback = asm.new_dynamic_label();
    let sparse_load = asm.new_dynamic_label();
    let load = asm.new_dynamic_label();
    match abi {
        Abi::SystemV => dynasm!(asm; .arch x64; mov r11, rdi),
        Abi::Windows => dynasm!(asm; .arch x64; mov r11, rcx),
    }
    encoding::load(&mut asm, Size::Qword, R8, R11, address);
    dynasm!(asm; .arch x64; mov r9, r8);
    encoding::arithmetic_load(
        &mut asm,
        Arithmetic::And,
        Size::Qword,
        R9,
        encoding::Address::based(R11, mask),
    );
    dynasm!(asm; .arch x64; cmp r9, r8; jne =>fallback);
    encoding::load(&mut asm, Size::Qword, RAX, R11, table);
    dynasm!(asm; .arch x64; test rax, rax; jz =>fallback);
    encoding::arithmetic_memory(
        &mut asm,
        Arithmetic::Compare,
        Size::Byte,
        encoding::Address::based(R11, sparse),
        0,
    );
    dynasm!(asm; .arch x64; jne =>sparse_load);
    for (shift, mask) in [(31, 0x1ffff), (23, 255), (15, 255), (7, 255)] {
        dynasm!(asm; .arch x64; mov r9, r8; shr r9, shift as i8; and r9d, mask
            ; mov rax, [rax + r9 * 8]; test rax, rax; jz =>fallback);
    }
    let halfword = asm.new_dynamic_label();
    encoding::arithmetic_memory(
        &mut asm,
        Arithmetic::Compare,
        Size::Byte,
        encoding::Address::based(R11, last_shift),
        1,
    );
    dynasm!(asm; .arch x64; je =>halfword; shr r8, 2; and r8d, 31; jmp =>load; =>halfword; shr r8, 1; and r8d, 63; jmp =>load; =>sparse_load);
    encoding::load(&mut asm, Size::Byte, RCX, R11, last_shift);
    dynasm!(asm; .arch x64; shr r8, cl; =>load; mov rax, [rax + r8 * 8]);
    match abi {
        Abi::SystemV => dynasm!(asm; .arch x64; mov rdi, r11),
        Abi::Windows => dynasm!(asm; .arch x64; mov rcx, r11),
    }
    dynasm!(asm; .arch x64; jmp rax; =>fallback; mov rax, QWORD resolver as i64; jmp rax);
    Ok((asm.finalize().map_err(CompileError::Assembly)?, vec![]))
}

/// Reports a store that faulted on a write-notice page to the invocation's resolver; true
/// when the resolver recorded it.
///
/// # Safety
/// `context` is the running invocation's chain context, whose installation retains its
/// capabilities until generated code returns.
unsafe fn native_access_notice(
    context: *mut (),
    access: jinnxd_memory::NativeMemoryAccess,
) -> bool {
    let context = context.cast::<ChainContext>();
    // SAFETY: the installation retains this context and its borrowed capabilities; this read
    // creates no architecture borrow.
    let capabilities = unsafe { native::Context::capabilities(&raw const (*context).helper) };
    capabilities
        .resolver
        .is_some_and(|resolver| resolver.notice_store(access.pc))
}
unsafe fn native_access_failure(
    context: *mut (),
    access: jinnxd_memory::NativeMemoryAccess,
    address: u64,
    error: jinnxd_memory::GuestMemoryError,
) {
    let context = context.cast::<ChainContext>();
    // SAFETY: native admission matched the generated instruction and exact mapping.
    // This terminal error cannot resume with the context's unpublished SSA homes.
    unsafe {
        (*context).helper.state.pc = access.pc;
        native::Context::fail(
            std::ptr::addr_of_mut!((*context).helper),
            crate::guest::SemanticFault::MemoryAccess {
                address,
                bytes: access.bytes,
                write: access.write,
                error,
            },
        );
    }
}
