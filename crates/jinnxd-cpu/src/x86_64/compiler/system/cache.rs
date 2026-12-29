//! Checked cache stores over the current memory owner and event exit.
#![deny(clippy::float_arithmetic)]
use super::super::artifact::symbols::{Address, Symbol};
use super::super::encoding::{self, Arithmetic, R10, R11, RAX, RSP, Size};
use super::super::{a32, native};
use super::{Abi, DynamicLabel, NativeAssembler, register_offset};
use crate::guest::{GuestEvent, system::DCZ_SIZE_IN_BYTES};
use dynasmrt::dynasm;

fn invalidate(context: *mut native::Context, target: u64) -> u64 {
    // SAFETY: The entry owns event storage until it decodes the return marker.
    unsafe {
        (*context).event = Some(GuestEvent::InvalidateCacheLine { address: target });
    }
    0
}
unsafe extern "sysv64" fn invalidate_sysv(
    context: crate::x86_64::compiler::link::CodeContext,
    target: u64,
) -> u64 {
    invalidate(context.helper(), target)
}
unsafe extern "win64" fn invalidate_windows(
    context: crate::x86_64::compiler::link::CodeContext,
    target: u64,
) -> u64 {
    invalidate(context.helper(), target)
}

pub(super) fn emit(
    asm: &mut NativeAssembler,
    id: u16,
    rt: u8,
    pc: u64,
    abi: Abi,
    failure: DynamicLabel,
    trap: &native::TrapMarker,
) {
    if !matches!(id, 0x5ba1 | 0x5ba9) {
        return;
    }
    let offset = a32::pc_offset();
    super::super::encoding::store_address(asm, 11, offset, pc, 0);
    if rt == 31 && id == 0x5ba1 {
        dynasm!(asm; .arch x64; xor eax, eax);
    } else {
        let source = register_offset(rt);
        encoding::load(asm, Size::Qword, RAX, R11, source);
    }
    if id == 0x5ba1 {
        const TARGET: i32 = native::MEMORY_SLOT;
        const BUFFER: i32 = native::MEMORY_SLOT + 16;
        const {
            assert!(BUFFER + 16 <= 112);
        }
        // The target stays live across calls; all sixteen buffer bytes are
        // initialized.
        encoding::store(asm, Size::Qword, RSP, TARGET, RAX);
        encoding::store_immediate(asm, Size::Qword, RSP, BUFFER, 0);
        encoding::store_immediate(asm, Size::Qword, RSP, BUFFER + 8, 0);
        for completed in 0..(DCZ_SIZE_IN_BYTES / 8) as u8 {
            encoding::load(asm, Size::Qword, RAX, RSP, TARGET);
            encoding::arithmetic_immediate(
                asm,
                Arithmetic::Add,
                true,
                RAX,
                i32::from(completed) * 8,
            );
            encoding::load_address(asm, true, R10, encoding::Address::based(RSP, BUFFER));
            super::super::memory::checked_transfer(asm, 8, true, completed, abi, failure);
        }
    } else {
        let helper = Address::new(symbol_address(abi), Symbol::Invalidate);
        native::helper_call(asm, helper, abi, failure);
        let marker = native::DYNAMIC_EVENT as i32;
        let offset = trap.offset;
        encoding::store_immediate(asm, Size::Dword, RSP, offset, marker);
    }
    let next = pc.wrapping_add(4);
    super::super::encoding::store_address(asm, 11, offset, next, 0);
}

pub(in crate::x86_64::compiler) fn symbol_address(abi: Abi) -> usize {
    match abi {
        Abi::SystemV => invalidate_sysv as *const () as usize,
        Abi::Windows => invalidate_windows as *const () as usize,
    }
}
