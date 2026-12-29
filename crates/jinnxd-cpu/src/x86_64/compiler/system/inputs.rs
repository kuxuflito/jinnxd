//! Counter inputs borrowed from the synchronous execution caller.
#![deny(clippy::float_arithmetic)]
use super::super::artifact::symbols::{Address, Symbol};
use super::super::encoding::{self, R11, RCX, RDI, RSP, Size};
use super::super::{a32, fp_mode, native};
use super::{Abi, DynamicLabel, NativeAssembler, register_offset};
use crate::guest::SemanticFault;
use dynasmrt::{DynasmApi, DynasmLabelApi, dynasm, x64::Rq};

fn read<const FREQUENCY: bool>(context: *mut native::Context) -> u64 {
    // SAFETY: The existing whole-instruction caller has published its fault PC.
    let pc = unsafe { (*context).state.pc };
    read_at::<FREQUENCY>(context, pc)
}
fn read_at<const FREQUENCY: bool>(context: *mut native::Context, pc: u64) -> u64 {
    // SAFETY: The running invocation owns the storage and installed the
    // capabilities. No reference to the storage spans the system source
    // callback, which may reenter it.
    let capabilities = unsafe { native::Context::capabilities(context) };
    let fault = if let Some(source) = capabilities.system_source {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if FREQUENCY {
                source.frequency()
            } else {
                source.counter()
            }
        })) {
            Ok(value) => return value,
            Err(_) => SemanticFault::SystemInputPanicked { address: pc },
        }
    } else {
        // SAFETY: no callback runs; this copies one field.
        match unsafe { (*context).system } {
            Some(system) => {
                return if FREQUENCY {
                    system.frequency
                } else {
                    system.counter
                };
            }
            None => SemanticFault::MissingSystemRegisters { address: pc },
        }
    };
    // SAFETY: the storage is live and no reference to it is held.
    unsafe { native::Context::fail(context, fault) };
    0
}
unsafe extern "sysv64" fn sysv<const FREQUENCY: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
) -> u64 {
    read::<FREQUENCY>(context.helper())
}
unsafe extern "win64" fn windows<const FREQUENCY: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
) -> u64 {
    read::<FREQUENCY>(context.helper())
}
fn helper(frequency: bool, abi: Abi) -> usize {
    match (frequency, abi) {
        (false, Abi::SystemV) => sysv::<false> as *const () as usize,
        (true, Abi::SystemV) => sysv::<true> as *const () as usize,
        (false, Abi::Windows) => windows::<false> as *const () as usize,
        (true, Abi::Windows) => windows::<true> as *const () as usize,
    }
}
fn emit_read(
    asm: &mut NativeAssembler,
    frequency: bool,
    pc: u64,
    abi: Abi,
    failure: DynamicLabel,
    a32: bool,
    commit_next: bool,
) {
    let offset = a32::pc_offset();
    encoding::store_address(asm, 11, offset, pc, 0);
    native::helper_call(
        asm,
        Address::new(
            helper(frequency, abi),
            Symbol::System {
                frequency,
                allocated: false,
            },
        ),
        abi,
        failure,
    );
    let next = if a32 {
        u64::from((pc as u32).wrapping_add(4))
    } else {
        pc.wrapping_add(4)
    };
    if commit_next {
        encoding::store_address(asm, 11, offset, next, 10);
    }
}
pub(super) fn emit_a64(
    asm: &mut NativeAssembler,
    frequency: bool,
    rt: u8,
    pc: u64,
    abi: Abi,
    failure: DynamicLabel,
    commit_next: bool,
) {
    // XZR still performs the dynamic read and checks that inputs are present.
    emit_read(asm, frequency, pc, abi, failure, false, commit_next);
    if rt != 31 {
        let destination = register_offset(rt);
        encoding::store(asm, Size::Qword, R11, destination, encoding::RAX);
    }
}
pub(super) fn emit_a32(
    asm: &mut NativeAssembler,
    low: u8,
    high: u8,
    pc: u64,
    abi: Abi,
    failure: DynamicLabel,
    commit_next: bool,
) {
    emit_read(asm, false, pc, abi, failure, true, commit_next);
    // Snapshot the high word before the first destination can update PC or alias it.
    dynasm!(asm; .arch x64; mov r10, rax; shr r10, 32; mov eax, eax);
    a32::write(asm, low, Rq::RAX);
    if low != 15 {
        a32::write(asm, high, Rq::R10);
    }
}

unsafe extern "sysv64" fn allocated_sysv<const FREQUENCY: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    pc: u64,
) -> u64 {
    read_at::<FREQUENCY>(context.helper(), pc)
}
unsafe extern "win64" fn allocated_windows<const FREQUENCY: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    pc: u64,
) -> u64 {
    read_at::<FREQUENCY>(context.helper(), pc)
}
pub(in crate::x86_64::compiler) fn emit_allocated(
    asm: &mut NativeAssembler,
    pc: u64,
    frequency: bool,
    abi: Abi,
    failure: DynamicLabel,
) {
    let helper = symbol_address(frequency, true, abi);
    let symbol = Symbol::System {
        frequency,
        allocated: true,
    };
    let callee = fp_mode::Callee::Helper(symbol);
    let slot = native::CONTEXT_SLOT;
    let context = encoding::first_argument(abi);
    encoding::load(asm, Size::Qword, context, RSP, slot);
    match abi {
        Abi::SystemV => dynasm!(asm; .arch x64; mov rsi, QWORD pc as i64),
        Abi::Windows => dynasm!(asm; .arch x64; mov rdx, QWORD pc as i64),
    }
    fp_mode::enter(asm, callee, context);
    super::super::artifact::record_symbol(asm.offset().0 + 2, Address::new(helper, symbol));
    dynasm!(asm; .arch x64; mov rax, QWORD helper as i64; call rax);
    let failed =
        crate::x86_64::compiler::layout::helper(std::mem::offset_of!(native::Context, failed));
    encoding::load(asm, Size::Qword, encoding::R10, RSP, slot);
    encoding::compare_immediate(asm, Size::Dword, encoding::R10, failed, 0);
    // A failed read leaves the chain, whose entry restores the host MXCSR.
    dynasm!(asm; .arch x64; jne =>failure);
    fp_mode::resume_from(asm, callee, slot, encoding::R10);
}

/// The outer entry admitted these borrowed, non-unwinding concrete callbacks.
/// Successful production calls have only an ordinary pointer argument and result.
pub(in crate::x86_64::compiler) fn emit_native(
    asm: &mut NativeAssembler,
    frequency: bool,
    abi: Abi,
) {
    let slot = native::CONTEXT_SLOT;
    let data = crate::x86_64::compiler::layout::helper(std::mem::offset_of!(
        native::Context,
        native_system_data
    ));
    let call = crate::x86_64::compiler::layout::helper(std::mem::offset_of!(
        native::Context,
        native_system_calls
    )) + (usize::from(frequency) * 2 + usize::from(matches!(abi, Abi::Windows))) as i32
        * 8;
    encoding::load(asm, Size::Qword, encoding::R10, RSP, slot);
    match abi {
        Abi::SystemV => encoding::load(asm, Size::Qword, RDI, encoding::R10, data),
        Abi::Windows => encoding::load(asm, Size::Qword, RCX, encoding::R10, data),
    }
    fp_mode::guest_only(fp_mode::Callee::NativeCounter);
    encoding::call_memory(asm, encoding::R10, call);
}

pub(in crate::x86_64::compiler) fn symbol_address(
    frequency: bool,
    allocated: bool,
    abi: Abi,
) -> usize {
    if !allocated {
        return helper(frequency, abi);
    }
    match (abi, frequency) {
        (Abi::SystemV, false) => allocated_sysv::<false> as *const () as usize,
        (Abi::SystemV, true) => allocated_sysv::<true> as *const () as usize,
        (Abi::Windows, false) => allocated_windows::<false> as *const () as usize,
        (Abi::Windows, true) => allocated_windows::<true> as *const () as usize,
    }
}
