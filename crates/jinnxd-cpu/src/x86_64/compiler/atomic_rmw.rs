//! Operand snapshots and checked native calls for LSE memory operations.
#![deny(clippy::float_arithmetic)]
use super::super::{Abi, NativeAssembler, register_offset};
use super::artifact::symbols::{Address, Symbol};
use super::encoding::{self, RAX, RSP, Size};
use super::{a32, memory, native};
use crate::guest::atomic_rmw::{AtomicRmw, Operation, check_alignment};
use dynasmrt::DynamicLabel;
use std::mem::{offset_of, size_of};

const TARGET: i32 = native::MEMORY_SLOT;
const BUFFER: i32 = native::MEMORY_SLOT + 16;

#[derive(Clone, Copy)]
#[repr(C)]
struct Operands {
    expected: u128,
    value: u128,
    operation: Operation,
    bytes: u8,
}
const _: () = assert!(BUFFER + size_of::<Operands>() as i32 <= 112);

fn access(context: *mut native::Context, address: u64, buffer: u64) -> u64 {
    // SAFETY: Generated code initializes each field in its live scratch area,
    // and `emit` stores `operation` from a valid `Operation`, so the byte is a
    // valid discriminant. Copy operands before the callback; no
    // architectural-state borrow spans it.
    let operands = unsafe { std::ptr::read_unaligned(buffer as *const Operands) };
    // SAFETY: The invocation owns this live context; generated code stored the faulting PC.
    let pc = unsafe { (*context).state.pc };
    if let Err(fault) = check_alignment(pc, address, operands.bytes) {
        // SAFETY: No architectural-state reference is live across this failure write.
        unsafe { native::Context::fail(context, fault) };
        return 0;
    }
    // SAFETY: This helper owns the invocation; no state borrow spans the memory callback.
    unsafe { (*context).state.exclusive.address = u64::MAX };
    let result = memory::checked_access(context, address, operands.bytes, true, |memory| {
        operands.operation.access(
            memory,
            address,
            operands.bytes,
            operands.expected,
            operands.value,
        )
    });
    if let Some(result) = result {
        // SAFETY: The first sixteen scratch bytes remain live through this call.
        unsafe { std::ptr::write_unaligned(buffer as *mut u128, result) };
    }
    0
}

// SAFETY: Generated callers supply a live invocation and initialized operand scratch.
unsafe extern "sysv64" fn sysv(
    context: super::link::CodeContext,
    address: u64,
    buffer: u64,
) -> u64 {
    access(context.helper(), address, buffer)
}

// SAFETY: Generated callers supply a live invocation and initialized operand scratch.
unsafe extern "win64" fn windows(
    context: super::link::CodeContext,
    address: u64,
    buffer: u64,
) -> u64 {
    access(context.helper(), address, buffer)
}

pub(super) fn helper(abi: Abi) -> Address {
    let address = match abi {
        Abi::SystemV => sysv as *const () as usize,
        Abi::Windows => windows as *const () as usize,
    };
    Address::new(address, Symbol::AtomicRmw)
}

/// Records the alignment fault of an inline LSE access that crosses its
/// 16-byte region (`graph::emit::atomic_rmw`), which then leaves the unit.
fn alignment_failure(context: *mut native::Context, pc: u64, address: u64, bytes: u64) -> u64 {
    let fault = crate::guest::SemanticFault::UnsupportedAtomicAlignment {
        pc,
        address,
        bytes: bytes as u8,
    };
    // SAFETY: The invocation owns this live context, and no architectural-state
    // borrow spans this terminal failure write.
    unsafe {
        (*context).state.pc = pc;
        native::Context::fail(context, fault);
    }
    0
}

// SAFETY: Generated callers supply a live invocation.
unsafe extern "sysv64" fn alignment_sysv(
    context: super::link::CodeContext,
    pc: u64,
    address: u64,
    bytes: u64,
) -> u64 {
    alignment_failure(context.helper(), pc, address, bytes)
}

// SAFETY: Generated callers supply a live invocation.
unsafe extern "win64" fn alignment_windows(
    context: super::link::CodeContext,
    pc: u64,
    address: u64,
    bytes: u64,
) -> u64 {
    alignment_failure(context.helper(), pc, address, bytes)
}

pub(super) fn alignment_helper(abi: Abi) -> Address {
    let address = match abi {
        Abi::SystemV => alignment_sysv as *const () as usize,
        Abi::Windows => alignment_windows as *const () as usize,
    };
    Address::new(address, Symbol::AtomicAlignment)
}

fn snapshot(asm: &mut NativeAssembler, register: u8, instruction: AtomicRmw, slot: i32) {
    let bytes = instruction.register_bytes();
    let size = Size::from_bytes(bytes);
    let count = instruction.registers();
    for index in 0..count {
        let register = register + index;
        if register == 31 {
            encoding::zero(asm, RAX);
        } else {
            encoding::load(asm, size, RAX, encoding::R11, register_offset(register));
        }
        encoding::store(asm, size, RSP, slot + i32::from(index * bytes), RAX);
    }
}

pub(super) fn emit(
    asm: &mut NativeAssembler,
    instruction: AtomicRmw,
    pc: u64,
    abi: Abi,
    failure: DynamicLabel,
) {
    encoding::store_address(asm, encoding::R11, a32::pc_offset(), pc, RAX);
    encoding::load(
        asm,
        Size::Qword,
        RAX,
        encoding::R11,
        register_offset(instruction.base),
    );
    encoding::store(asm, Size::Qword, RSP, TARGET, RAX);
    for offset in (0..size_of::<Operands>() as i32).step_by(8) {
        encoding::store_immediate(asm, Size::Qword, RSP, BUFFER + offset, 0);
    }
    encoding::store_immediate(
        asm,
        Size::Byte,
        RSP,
        BUFFER + offset_of!(Operands, operation) as i32,
        instruction.operation as i32,
    );
    encoding::store_immediate(
        asm,
        Size::Byte,
        RSP,
        BUFFER + offset_of!(Operands, bytes) as i32,
        i32::from(instruction.bytes),
    );
    let result_register = if instruction.operation.compares() {
        snapshot(asm, instruction.source, instruction, BUFFER);
        snapshot(
            asm,
            instruction.destination,
            instruction,
            BUFFER + offset_of!(Operands, value) as i32,
        );
        instruction.source
    } else {
        snapshot(
            asm,
            instruction.source,
            instruction,
            BUFFER + offset_of!(Operands, value) as i32,
        );
        instruction.destination
    };
    encoding::load(asm, Size::Qword, RAX, RSP, TARGET);
    encoding::load_address(
        asm,
        true,
        encoding::R10,
        encoding::Address::based(RSP, BUFFER),
    );
    native::helper_call(asm, helper(abi), abi, failure);
    let count = instruction.registers();
    let bytes = instruction.register_bytes();
    for index in 0..count {
        let register = result_register + index;
        if register != 31 {
            encoding::load(
                asm,
                Size::from_bytes(bytes),
                RAX,
                RSP,
                BUFFER + i32::from(index * bytes),
            );
            encoding::store(
                asm,
                Size::Qword,
                encoding::R11,
                register_offset(register),
                RAX,
            );
        }
    }
    encoding::store_address(
        asm,
        encoding::R11,
        a32::pc_offset(),
        pc.wrapping_add(4),
        RAX,
    );
}
