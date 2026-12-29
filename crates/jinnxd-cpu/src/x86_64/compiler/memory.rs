//! Native operands around width-specialized checked guest byte transfers.
#![deny(clippy::float_arithmetic)]
use super::super::{
    Abi, NativeAssembler,
    memory::{self as leaf, MemoryAccess},
};
use super::artifact::symbols::{Address as NativeAddress, Symbol};
use super::native::{self, Context, MEMORY_SLOT};
use crate::a64::{Address, Index, LoadStore, Transfer};
use crate::x86_64::compiler::encoding::{self, RDX, RSP, Size};
use dynasmrt::{DynamicLabel, DynasmApi, dynasm};
use jinnxd_memory::GuestMemoryError;
use std::{
    mem::offset_of,
    panic::{AssertUnwindSafe, catch_unwind},
};

/// The real Linux default uses GS. Windows calling-convention execution on
/// Linux exercises the separate allocated-base path; Windows never uses GS.
pub(super) fn uses_guest_segment(abi: Abi) -> bool {
    cfg!(target_os = "linux") && matches!(abi, Abi::SystemV)
}
pub(super) fn addressing_tag(native: bool, abi: Abi) -> u8 {
    if !native {
        0
    } else if uses_guest_segment(abi) {
        1
    } else {
        2
    }
}

pub(super) fn checked_access<T>(
    context: *mut Context,
    address: u64,
    bytes: u8,
    write: bool,
    access: impl FnOnce(&dyn jinnxd_memory::GuestMemory) -> Result<T, GuestMemoryError>,
) -> Option<T> {
    // SAFETY: the helper owns this admitted invocation; no state borrow spans access.
    let capabilities = unsafe { Context::capabilities(context) };
    // A missing capability or a panicking accessor is a host defect, not a
    // guest access result, so the process stops; so does a host error, in
    // `memory_access`.
    let Some(memory) = capabilities.memory else {
        crate::guest::host_access_failure(address, &"no guest memory capability");
    };
    let Ok(result) = catch_unwind(AssertUnwindSafe(|| access(memory))) else {
        crate::guest::host_access_failure(address, &"checked memory accessor panicked");
    };
    match result {
        Ok(value) => Some(value),
        Err(error) => {
            let fault =
                crate::guest::SemanticFault::memory_access(memory, address, bytes, write, error);
            // SAFETY: the callback has returned and no architectural borrow is live.
            unsafe { Context::fail(context, fault) };
            None
        }
    }
}

fn transfer<const BYTES: usize, const WRITE: bool, const PRECISE: bool>(
    context: *mut Context,
    address: u64,
    buffer: u64,
    _completed: u64,
) -> u64 {
    // SAFETY: The running invocation installed the capabilities. No reference
    // to the native storage spans the memory callback, which may reenter it.
    // The entry owns a complete 16-byte scratch slot. Store operands are
    // initialized before this call; loads copy an initialized result back
    // only after the checked access succeeds.
    if checked_access(context, address, BYTES as u8, WRITE, |memory| {
        if WRITE {
            // SAFETY: Native preparation initializes all bytes this selected
            // transfer width reads, and the scratch pointer is live here.
            let bytes = unsafe { std::slice::from_raw_parts(buffer as *const u8, BYTES) };
            memory.write(address, bytes)
        } else {
            let mut bytes = [0u8; 16];
            memory.read(address, &mut bytes[..BYTES])?;
            // SAFETY: The destination is the entry's separate 16-byte slot.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer as *mut u8, 16) };
            Ok(())
        }
    })
    .is_none()
    {
        return 0;
    }
    0
}

unsafe extern "sysv64" fn sysv<const BYTES: usize, const WRITE: bool, const PRECISE: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    address: u64,
    buffer: u64,
    completed: u64,
) -> u64 {
    transfer::<BYTES, WRITE, PRECISE>(context.helper(), address, buffer, completed)
}
unsafe extern "win64" fn windows<const BYTES: usize, const WRITE: bool, const PRECISE: bool>(
    context: crate::x86_64::compiler::link::CodeContext,
    address: u64,
    buffer: u64,
    completed: u64,
) -> u64 {
    transfer::<BYTES, WRITE, PRECISE>(context.helper(), address, buffer, completed)
}
fn helper<const WRITE: bool, const PRECISE: bool>(bytes: u8, abi: Abi) -> NativeAddress {
    macro_rules! width {
        ($bytes:literal) => {
            match abi {
                Abi::SystemV => sysv::<$bytes, WRITE, PRECISE> as *const () as usize,
                Abi::Windows => windows::<$bytes, WRITE, PRECISE> as *const () as usize,
            }
        };
    }
    let value = match bytes {
        1 => width!(1),
        2 => width!(2),
        4 => width!(4),
        8 => width!(8),
        16 => width!(16),
        _ => unreachable!("validated transfer width"),
    };
    NativeAddress::new(
        value,
        Symbol::Memory {
            bytes,
            write: WRITE,
            precise: PRECISE,
        },
    )
}

// RAX contains the address; R10 points at the entry's 16-byte scratch slot.
// Stores initialize every byte in the selected width before this call.
pub(super) fn transfer_with_precision<const PRECISE: bool>(
    asm: &mut NativeAssembler,
    bytes: u8,
    write: bool,
    completed: u8,
    abi: Abi,
    failure: DynamicLabel,
) {
    let helper = if write {
        helper::<true, PRECISE>(bytes, abi)
    } else {
        helper::<false, PRECISE>(bytes, abi)
    };
    dynasm!(asm; .arch x64; mov r9, QWORD completed as i64);
    native::helper_call(asm, helper, abi, failure);
}

pub(super) fn checked_transfer(
    asm: &mut NativeAssembler,
    bytes: u8,
    write: bool,
    completed: u8,
    abi: Abi,
    failure: DynamicLabel,
) {
    transfer_with_precision::<true>(asm, bytes, write, completed, abi, failure);
}

pub(super) fn emit_a64(
    asm: &mut NativeAssembler,
    instruction: LoadStore,
    pc: u64,
    abi: Abi,
    failure: DynamicLabel,
) {
    const { assert!(MEMORY_SLOT as usize + size_of::<MemoryAccess>() <= 112) };
    encoding::load_address(asm, true, RDX, encoding::Address::based(RSP, MEMORY_SLOT));
    leaf::prepare(asm, instruction, pc);
    let write = instruction.transfer() == Transfer::Store;
    for element in 0..usize::from(instruction.count()) {
        let address = MEMORY_SLOT + (offset_of!(MemoryAccess, addresses) + element * 8) as i32;
        let buffer = MEMORY_SLOT + (offset_of!(MemoryAccess, values) + element * 16) as i32;
        encoding::load(asm, Size::Qword, encoding::RAX, RSP, address);
        encoding::load_address(
            asm,
            true,
            encoding::R10,
            encoding::Address::based(RSP, buffer),
        );
        checked_transfer(asm, instruction.bytes(), write, element as u8, abi, failure);
        encoding::load_address(asm, true, RDX, encoding::Address::based(RSP, MEMORY_SLOT));
        let writeback = element + 1 == usize::from(instruction.count())
            && matches!(
                instruction.address(),
                Address::Immediate {
                    mode: Index::Pre | Index::Post,
                    ..
                }
            );
        leaf::complete(asm, instruction, element, writeback);
    }
    dynasm!(asm; .arch x64; mov edx, 0);
}

pub(super) fn monitor_offset(field: u8) -> i32 {
    let offset = match field {
        0 => offset_of!(crate::guest::ExclusiveMonitor, address),
        1 => offset_of!(crate::guest::ExclusiveMonitor, value),
        2 => offset_of!(crate::guest::ExclusiveMonitor, value) + 8,
        _ => unreachable!(),
    };
    super::a32::relative(offset_of!(crate::guest::GuestState, exclusive) + offset)
}

pub(super) fn symbol_address(bytes: u8, write: bool, precise: bool, abi: Abi) -> usize {
    match (write, precise) {
        (false, false) => helper::<false, false>(bytes, abi),
        (false, true) => helper::<false, true>(bytes, abi),
        (true, false) => helper::<true, false>(bytes, abi),
        (true, true) => helper::<true, true>(bytes, abi),
    }
    .value
}

static CHECKED_FALLBACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AccessStrategy {
    Direct,
    Checked,
}

impl AccessStrategy {
    pub(super) fn select() -> Self {
        if !CHECKED_FALLBACK.load(std::sync::atomic::Ordering::Acquire)
            && jinnxd_memory::native_landings_available()
        {
            Self::Direct
        } else {
            Self::Checked
        }
    }
}

pub(super) fn require_checked() {
    CHECKED_FALLBACK.store(true, std::sync::atomic::Ordering::Release);
}
