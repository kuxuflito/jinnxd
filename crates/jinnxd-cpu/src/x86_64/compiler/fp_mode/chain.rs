//! The only host/guest MXCSR boundary for a native chain, including early exits.
use super::super::encoding::{self, R10, RCX, RDI, RDX, RSI, RSP, Size};
use super::super::{
    link::{ChainContext, CodeContext},
    native, unwind,
};
use crate::x86_64::{Abi, CodeStorage, CompileError, ExecutableCode, NativeAssembler};
use dynasmrt::{DynasmApi, dynasm};
use std::{
    mem::offset_of,
    sync::{Arc, Weak},
};

/// Host boundary owned by a dispatcher or shared by a provider and its graphs.
/// Unwind registration is dropped before the executable interval is returned.
pub(in crate::x86_64::compiler) struct Entry {
    _unwind: unwind::Registration,
    code: ExecutableCode,
    storage: Weak<CodeStorage>,
}
impl Entry {
    pub(in crate::x86_64::compiler) fn new(abi: Abi) -> Result<Self, CompileError> {
        Self::new_in(abi, &Arc::new(CodeStorage::new()))
    }
    pub(in crate::x86_64::compiler) fn new_in(
        abi: Abi,
        storage: &Arc<CodeStorage>,
    ) -> Result<Self, CompileError> {
        let mut asm = NativeAssembler::new(0);
        let used = 0;
        let end = super::super::frame::end(abi, native::FRAME_SIZE as u32, used);
        let frame = (((end + 8 + 15) & !15) - 8) as i32;
        let context = native::CONTEXT_SLOT;
        let target = 48;
        let host = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, host_mxcsr));
        dynasm!(asm; .arch x64; sub rsp, DWORD frame);
        let saves = super::super::frame::save(&mut asm, abi, native::FRAME_SIZE as u32, used);
        match abi {
            Abi::SystemV => {
                encoding::store(&mut asm, Size::Qword, RSP, context, RDI);
                encoding::store(&mut asm, Size::Qword, RSP, target, RSI);
                dynasm!(asm; .arch x64; mov r10, rdi)
            }
            Abi::Windows => {
                encoding::store(&mut asm, Size::Qword, RSP, context, RCX);
                encoding::store(&mut asm, Size::Qword, RSP, target, RDX);
                dynasm!(asm; .arch x64; mov r10, rcx)
            }
        }
        // Enter the guest FP mode: save the caller's MXCSR once for the whole chain and load the
        // guest value. No Rust runs under it but Guest callees.
        encoding::store_mxcsr(&mut asm, R10, host);
        encoding::load_mxcsr(&mut asm, R10, super::GUEST_MXCSR);
        match abi {
            Abi::SystemV => {
                dynasm!(asm; .arch x64; mov rdi, r10)
            }
            Abi::Windows => {
                dynasm!(asm; .arch x64; mov rcx, r10)
            }
        }
        // Leaving the guest FP mode restores the caller's MXCSR on every return.
        encoding::call_memory(&mut asm, RSP, target);
        encoding::load(&mut asm, Size::Qword, R10, RSP, context);
        encoding::load_mxcsr(&mut asm, R10, host);
        super::super::frame::restore(&mut asm, abi, native::FRAME_SIZE as u32, used);
        dynasm!(asm; .arch x64; add rsp, DWORD frame; ret);
        let bytes = asm.finalize().map_err(CompileError::Assembly)?;
        let code = storage
            .publish(&unwind::image_with_saves(&bytes, frame as u32, &saves))
            .map_err(CompileError::Memory)?;
        let registration =
            unwind::Registration::new_with_saves(&code, bytes.len(), frame as u32, &saves)
                .map_err(CompileError::Memory)?;
        Ok(Self {
            _unwind: registration,
            code,
            storage: Arc::downgrade(storage),
        })
    }
    pub(in crate::x86_64::compiler) fn publish(
        &self,
        bytes: &[u8],
    ) -> Result<ExecutableCode, CompileError> {
        match self.storage.upgrade() {
            Some(storage) => storage.publish(bytes),
            None => CodeStorage::from_region(&self.code).publish(bytes),
        }
        .map_err(CompileError::Memory)
    }
}

/// The caller retains the trampoline and target for the entire invocation.
/// Architectural access uses the thread's single raw context under its execution
/// protocol; neither the native call nor a callback carries a Rust state borrow.
///
/// # Safety
/// `context` is live and exclusively admitted for native execution, and `target`
/// implements the one-context ordinary entry ABI selected by `abi`. The execution
/// protocol also controls callback and paused debugger access to its raw state.
pub(in crate::x86_64::compiler) unsafe fn invoke(
    context: *mut ChainContext,
    target: *const u8,
    abi: Abi,
    pointer: *const u8,
) -> u64 {
    // SAFETY: The caller owns the non-null, aligned live architectural cell.
    // These short accesses end before native entry, whose callbacks may access
    // the same cell or pause for a foreign scheduler transaction.
    unsafe {
        let state = &mut *ChainContext::architecture(context);
        let a64 = state.mode == crate::guest::ExecutionMode::A64;
        state
            .registers
            .set_packed_mode(a64 && super::super::flags::enabled());
    }
    // SAFETY: the retained trampoline preserves the selected host ABI and owns
    // MXCSR until the entire native call stack returns. Only raw pointers cross it.
    // The context is the native storage of a live control (`Installed`).
    unsafe {
        let code = CodeContext::of(context);
        match abi {
            Abi::SystemV => {
                let function: unsafe extern "sysv64" fn(CodeContext, *const u8) -> u64 =
                    std::mem::transmute(pointer);
                function(code, target)
            }
            Abi::Windows => {
                let function: unsafe extern "win64" fn(CodeContext, *const u8) -> u64 =
                    std::mem::transmute(pointer);
                function(code, target)
            }
        }
    }
}

impl Entry {
    pub(in crate::x86_64::compiler) fn pointer(&self) -> *const u8 {
        self.code.ptr(dynasmrt::AssemblyOffset(0))
    }
}
