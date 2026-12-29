//! Per-invocation native stack bounds and translated entry admission.
use super::encoding::{self, Address, Arithmetic, RSP, Size};
use super::link::ChainContext;
use crate::x86_64::NativeAssembler;
use dynasmrt::{DynamicLabel, DynasmLabelApi, dynasm};
use std::{io, mem::offset_of, sync::LazyLock};

#[cfg(target_os = "linux")]
const MARGIN: usize = 512 * 1024;
#[cfg(target_os = "linux")]
const ENTRY_HEADROOM: usize = 128 * 1024;
const MAX_CALL_DEPTH: u32 = 200;
static ENABLED: LazyLock<bool> = LazyLock::new(|| {
    cfg!(target_os = "linux") && std::env::var("JINNXD_CPU_STACK_GUARD").as_deref() != Ok("0")
});

pub(super) fn enabled() -> bool {
    *ENABLED
}

pub(super) fn limit() -> io::Result<u64> {
    if !enabled() {
        return Ok(0);
    }
    #[cfg(target_os = "linux")]
    {
        let mut attributes = std::mem::MaybeUninit::<libc::pthread_attr_t>::uninit();
        // SAFETY: pthread initializes this caller-owned attribute object. Its
        // native lifetime ends after the stack query, including the error path.
        let error =
            unsafe { libc::pthread_getattr_np(libc::pthread_self(), attributes.as_mut_ptr()) };
        if error != 0 {
            return Err(io::Error::from_raw_os_error(error));
        }
        let mut low = std::ptr::null_mut();
        let mut size = 0;
        // SAFETY: successful getattr initialized the object; getstack initializes
        // these output values and destroy releases only its native resources.
        let error = unsafe {
            let error = libc::pthread_attr_getstack(attributes.as_ptr(), &mut low, &mut size);
            libc::pthread_attr_destroy(attributes.as_mut_ptr());
            error
        };
        if error != 0 {
            return Err(io::Error::from_raw_os_error(error));
        }
        let current = std::ptr::addr_of!(attributes) as usize;
        let low = low as usize;
        let high = low
            .checked_add(size)
            .ok_or_else(|| io::Error::other("thread stack bounds overflow"))?;
        if !(low..high).contains(&current) {
            return Err(io::Error::other(
                "current pointer is outside the thread stack",
            ));
        }
        let reserved = low
            .checked_add(MARGIN)
            .ok_or_else(|| io::Error::other("thread stack margin overflow"))?;
        let entry = current
            .checked_sub(ENTRY_HEADROOM)
            .ok_or_else(|| io::Error::other("thread stack entry headroom underflow"))?;
        Ok(reserved.min(entry) as u64)
    }
    #[cfg(target_os = "windows")]
    {
        Ok(0)
    }
}

/// Runs after the existing probes and SUB, before guest homes and entry counters.
/// RSP is the actual allocated frame pointer. A failed admission
/// returns the guest entry through the same frame's normal restore/RET epilogue.
pub(super) fn emit_entry(
    asm: &mut NativeAssembler,
    context: u8,
    address: u64,
    bailout: DynamicLabel,
) {
    let admitted = asm.new_dynamic_label();
    if enabled() {
        let limit = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, stack_limit));
        super::encoding::compare_load(asm, RSP, context, limit);
        dynasm!(asm; .arch x64; jae =>admitted);
    } else {
        let depth = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, call_depth));
        let field = Address::based(context, depth);
        encoding::arithmetic_memory(
            asm,
            Arithmetic::Compare,
            Size::Dword,
            field,
            MAX_CALL_DEPTH as i32,
        );
        dynasm!(asm; .arch x64; jb =>admitted);
        encoding::arithmetic_memory(asm, Arithmetic::Subtract, Size::Dword, field, 1);
    }
    super::backend::move_immediate(asm, 0, address);
    dynasm!(asm; .arch x64; jmp =>bailout; =>admitted);
    if !enabled() {
        let depth = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, call_depth));
        let field = Address::based(context, depth);
        encoding::arithmetic_memory(asm, Arithmetic::Add, Size::Dword, field, 1);
    }
}

pub(super) fn emit_return(asm: &mut NativeAssembler, context: u8) {
    if !enabled() {
        let depth = crate::x86_64::compiler::layout::chain(offset_of!(ChainContext, call_depth));
        let field = Address::based(context, depth);
        encoding::arithmetic_memory(asm, Arithmetic::Subtract, Size::Dword, field, 1);
    }
}
