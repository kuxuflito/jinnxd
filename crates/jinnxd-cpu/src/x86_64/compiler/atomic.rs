//! Native reservation checks and register writes around checked atomic access.
#![deny(clippy::float_arithmetic)]
use super::super::{Abi, NativeAssembler, register_offset};
use super::artifact::symbols::{Address, Symbol};
use super::encoding::{self, Arithmetic, RSP, Size};
use super::{a32, memory, native};
use crate::guest::{ExclusiveMonitor, ExecutionMode, GuestState, atomic::AtomicInstruction};
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, dynasm, x64::Rq};
use std::mem::offset_of;

const TARGET: i32 = native::MEMORY_SLOT;
const BUFFER: i32 = native::MEMORY_SLOT + 16;
const _: () = assert!(BUFFER + 16 <= 112);

fn access<const BYTES: u8, const STORE: bool, const EXCLUSIVE: bool, const PRECISE: bool>(
    context: *mut native::Context,
    address: u64,
    buffer: u64,
) -> u64 {
    // SAFETY: The invocation owns this live context; generated code stored the faulting PC.
    let pc = unsafe { (*context).state.pc };
    if let Err(fault) = crate::guest::atomic::check_pair_alignment(pc, address, BYTES) {
        // SAFETY: No architectural-state reference is live across this failure write.
        unsafe { native::Context::fail(context, fault) };
        return 0;
    }
    // SAFETY: The running invocation owns the storage and installed the
    // capabilities. Only the monitor value is copied out and no reference to
    // the storage spans the memory callback, which may reenter it.
    let expected = unsafe { (*context).state.exclusive.value };
    let mask = u128::MAX >> (128 - u32::from(BYTES) * 8);
    // The entry owns a complete 16-byte scratch slot. Store preparation
    // initializes it; loads copy back only a checked result.
    let result = memory::checked_access(context, address, BYTES, STORE, |memory| {
        if STORE {
            // SAFETY: Store preparation initialized all sixteen bytes.
            let desired = unsafe { std::ptr::read_unaligned(buffer as *const u128) };
            if EXCLUSIVE {
                memory.compare_exchange(address, BYTES, expected & mask, desired & mask)
            } else {
                memory.write(address, &desired.to_le_bytes()[..usize::from(BYTES)])?;
                Ok(0)
            }
        } else {
            memory.atomic_read(address, BYTES)
        }
    });
    if let Some(result) = result {
        // SAFETY: This separate scratch slot remains live through the call.
        unsafe { std::ptr::write_unaligned(buffer as *mut u128, result & mask) };
    }
    0
}
unsafe extern "sysv64" fn sysv<
    const BYTES: u8,
    const STORE: bool,
    const EXCLUSIVE: bool,
    const PRECISE: bool,
>(
    context: crate::x86_64::compiler::link::CodeContext,
    address: u64,
    buffer: u64,
) -> u64 {
    access::<BYTES, STORE, EXCLUSIVE, PRECISE>(context.helper(), address, buffer)
}
unsafe extern "win64" fn windows<
    const BYTES: u8,
    const STORE: bool,
    const EXCLUSIVE: bool,
    const PRECISE: bool,
>(
    context: crate::x86_64::compiler::link::CodeContext,
    address: u64,
    buffer: u64,
) -> u64 {
    access::<BYTES, STORE, EXCLUSIVE, PRECISE>(context.helper(), address, buffer)
}
pub(super) fn helper<const STORE: bool, const EXCLUSIVE: bool, const PRECISE: bool>(
    bytes: u8,
    abi: Abi,
) -> Address {
    macro_rules! width {
        ($n:literal) => {
            match abi {
                Abi::SystemV => sysv::<$n, STORE, EXCLUSIVE, PRECISE> as *const () as usize,
                Abi::Windows => windows::<$n, STORE, EXCLUSIVE, PRECISE> as *const () as usize,
            }
        };
    }
    let value = match bytes {
        1 => width!(1),
        2 => width!(2),
        4 => width!(4),
        8 => width!(8),
        16 => width!(16),
        _ => unreachable!("validated atomic width"),
    };
    Address::new(
        value,
        Symbol::Atomic {
            bytes,
            store: STORE,
            exclusive: EXCLUSIVE,
            precise: PRECISE,
        },
    )
}
pub(super) fn supported(value: AtomicInstruction, mode: ExecutionMode) -> bool {
    matches!(value.bytes, 1 | 2 | 4 | 8 | 16)
        // A32 pair loads that write R15 are not compiled natively. Pair stores
        // read its pipeline value and are supported.
        && !(mode != ExecutionMode::A64 && value.load && value.pair && value.registers.contains(&15))
}
fn read(
    asm: &mut NativeAssembler,
    register: u8,
    destination: Rq,
    pc: u64,
    mode: ExecutionMode,
    sp: bool,
) {
    if mode != ExecutionMode::A64 {
        a32::read(asm, register, destination, pc, mode);
    } else if register == 31 && !sp {
        encoding::zero(asm, u8::from(destination));
    } else {
        let offset = register_offset(register);
        encoding::load(asm, Size::Qword, destination as u8, encoding::R11, offset);
    }
}
fn write(asm: &mut NativeAssembler, register: u8, source: Rq, mode: ExecutionMode) {
    if mode != ExecutionMode::A64 {
        a32::write(asm, register, source);
    } else if register != 31 {
        let offset = register_offset(register);
        encoding::store(asm, Size::Qword, encoding::R11, offset, source as u8);
    }
}
/// What an exclusive access does with the recorded reservation address.
#[derive(Clone, Copy)]
pub(super) enum Reservation {
    Record,
    Compare,
}

/// Masks the `address` register to its reservation granule in RAX, then
/// records it in or compares it with the monitor address at
/// `[context + offset]`, at the width `ExclusiveMonitor::address_bits` selects.
/// A compare leaves its flags set. Registers are x86 register numbers.
#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
pub(super) fn emit_reservation(
    asm: &mut NativeAssembler,
    access: Reservation,
    a32: bool,
    context: u8,
    offset: i32,
    address: u8,
) {
    // AND r64, imm32 sign-extends the mask.
    let granule = ExclusiveMonitor::ADDRESS_MASK as i32;
    let bits = ExclusiveMonitor::address_bits(a32);
    if bits == u64::MAX {
        if address != Rq::RAX as u8 {
            dynasm!(asm; .arch x64; mov rax, Rq(address));
        }
        encoding::arithmetic_immediate(asm, Arithmetic::And, true, encoding::RAX, granule);
        match access {
            Reservation::Record => encoding::store(asm, Size::Qword, context, offset, 0),
            Reservation::Compare => encoding::compare_store(asm, Size::Qword, context, offset, 0),
        }
    } else {
        debug_assert_eq!(bits, u64::from(u32::MAX));
        encoding::move_register(asm, false, encoding::RAX, address);
        encoding::arithmetic_immediate(asm, Arithmetic::And, false, encoding::RAX, granule);
        match access {
            Reservation::Record => encoding::store(asm, Size::Dword, context, offset, 0),
            Reservation::Compare => encoding::compare_store(asm, Size::Dword, context, offset, 0),
        }
    }
}

/// The reservation access for the address in the leaf's target slot.
fn target_reservation(asm: &mut NativeAssembler, access: Reservation, a32: bool) {
    let offset = monitor(offset_of!(ExclusiveMonitor, address));
    encoding::load(asm, Size::Qword, encoding::RAX, RSP, TARGET);
    emit_reservation(asm, access, a32, Rq::R11 as u8, offset, Rq::RAX as u8);
}

fn monitor(field: usize) -> i32 {
    a32::relative(offset_of!(GuestState, exclusive) + field)
}

pub(super) fn emit(
    asm: &mut NativeAssembler,
    value: AtomicInstruction,
    pc: u64,
    mode: ExecutionMode,
    abi: Abi,
    failure: DynamicLabel,
) {
    let a32_mode = mode != ExecutionMode::A64;
    let pc_offset = a32::pc_offset();
    let ex_value = monitor(offset_of!(ExclusiveMonitor, value));
    let done = asm.new_dynamic_label();
    super::encoding::store_address(asm, 11, pc_offset, pc, 0);
    read(asm, value.base, Rq::RAX, pc, mode, true);
    encoding::store(asm, Size::Qword, RSP, TARGET, encoding::RAX);
    if value.load {
        encoding::load_address(
            asm,
            true,
            encoding::R10,
            encoding::Address::based(RSP, BUFFER),
        );
        native::helper_call(
            asm,
            helper::<false, false, true>(value.bytes, abi),
            abi,
            failure,
        );
        if value.exclusive {
            target_reservation(asm, Reservation::Record, a32_mode);
            encoding::load(asm, Size::Qword, encoding::RAX, RSP, BUFFER);
            encoding::store(asm, Size::Qword, encoding::R11, ex_value, encoding::RAX);
            encoding::load(asm, Size::Qword, encoding::RAX, RSP, BUFFER + 8);
            encoding::store(asm, Size::Qword, encoding::R11, ex_value + 8, encoding::RAX);
        }
        if value.pair && a32_mode {
            let little = asm.new_dynamic_label();
            let endian_done = asm.new_dynamic_label();
            let endian = a32::relative(
                offset_of!(GuestState, a32) + offset_of!(crate::guest::A32Status, big_endian),
            );
            encoding::arithmetic_memory(
                asm,
                Arithmetic::Compare,
                Size::Byte,
                encoding::Address::based(encoding::R11, endian),
                0,
            );
            dynasm!(asm; .arch x64; je =>little);
            pair_load(asm, [value.registers[1], value.registers[0]], 4, mode);
            dynasm!(asm; .arch x64; jmp =>endian_done; =>little);
            pair_load(asm, value.registers, 4, mode);
            dynasm!(asm; .arch x64; =>endian_done);
        } else if value.pair {
            pair_load(asm, value.registers, value.bytes / 2, mode);
        } else {
            encoding::load(asm, Size::Qword, encoding::RAX, RSP, BUFFER);
            write(asm, value.registers[0], Rq::RAX, mode);
            if a32_mode && value.registers[0] == 15 {
                return;
            }
        }
    } else {
        // Snapshot the address and every source before a status home can alias them.
        encoding::store_immediate(asm, Size::Qword, RSP, BUFFER + 8, 0);
        read(asm, value.registers[0], Rq::RAX, pc, mode, false);
        if value.pair {
            read(asm, value.registers[1], Rq::R10, pc, mode, false);
            if value.bytes == 16 {
                encoding::store(asm, Size::Qword, RSP, BUFFER, encoding::RAX);
                encoding::store(asm, Size::Qword, RSP, BUFFER + 8, encoding::R10);
            } else {
                if a32_mode {
                    let endian = a32::relative(
                        offset_of!(GuestState, a32)
                            + offset_of!(crate::guest::A32Status, big_endian),
                    );
                    let little = asm.new_dynamic_label();
                    encoding::arithmetic_memory(
                        asm,
                        Arithmetic::Compare,
                        Size::Byte,
                        encoding::Address::based(encoding::R11, endian),
                        0,
                    );
                    dynasm!(asm; .arch x64; je =>little; xchg rax, r10; =>little);
                }
                // The second register's word is ORed over all 64 bits of the first.
                dynasm!(asm; .arch x64; shl r10, 32; or rax, r10);
                encoding::store(asm, Size::Qword, RSP, BUFFER, encoding::RAX);
            }
        } else {
            encoding::store(asm, Size::Qword, RSP, BUFFER, encoding::RAX);
        }
        if value.exclusive {
            if a32_mode && value.status == 15 {
                // An A32 store-exclusive with R15 as its status register is UNPREDICTABLE: it
                // writes 1 to R15 and exits without accessing memory, matching the recorded runs.
                encoding::store_immediate(
                    asm,
                    Size::Qword,
                    encoding::R11,
                    monitor(offset_of!(ExclusiveMonitor, address)),
                    -1,
                );
                dynasm!(asm; .arch x64; mov eax, 1);
                write(asm, value.status, Rq::RAX, mode);
                return;
            }
            let no_reservation = asm.new_dynamic_label();
            let status = asm.new_dynamic_label();
            if value.bytes == 16 {
                // A misaligned pair faults before its reservation is compared.
                // The helper's `check_pair_alignment` rejects every misaligned
                // 16-byte address and records the fault; this path never stores.
                let aligned = asm.new_dynamic_label();
                encoding::load(asm, Size::Qword, encoding::RAX, RSP, TARGET);
                dynasm!(asm; .arch x64; test al, 15; jz =>aligned);
                encoding::load_address(
                    asm,
                    true,
                    encoding::R10,
                    encoding::Address::based(RSP, BUFFER),
                );
                native::helper_call(
                    asm,
                    helper::<true, true, true>(value.bytes, abi),
                    abi,
                    failure,
                );
                dynasm!(asm; .arch x64; jmp =>failure; =>aligned);
            }
            target_reservation(asm, Reservation::Compare, a32_mode);
            encoding::store_immediate(
                asm,
                Size::Qword,
                encoding::R11,
                monitor(offset_of!(ExclusiveMonitor, address)),
                -1,
            );
            dynasm!(asm; .arch x64; jne =>no_reservation);
            encoding::load(asm, Size::Qword, encoding::RAX, RSP, TARGET);
            encoding::load_address(
                asm,
                true,
                encoding::R10,
                encoding::Address::based(RSP, BUFFER),
            );
            native::helper_call(
                asm,
                helper::<true, true, true>(value.bytes, abi),
                abi,
                failure,
            );
            encoding::load(asm, Size::Qword, encoding::RAX, RSP, BUFFER);
            encoding::load(asm, Size::Qword, encoding::R10, encoding::R11, ex_value);
            match value.bytes {
                1 => dynasm!(asm; .arch x64; movzx r10d, r10b),
                2 => dynasm!(asm; .arch x64; movzx r10d, r10w),
                4 => dynasm!(asm; .arch x64; mov r10d, r10d),
                _ => {}
            }
            dynasm!(asm; .arch x64; xor rax, r10);
            if value.bytes == 16 {
                encoding::load(asm, Size::Qword, encoding::R10, RSP, BUFFER + 8);
                encoding::arithmetic_load(
                    asm,
                    Arithmetic::Xor,
                    Size::Qword,
                    encoding::R10,
                    encoding::Address::based(encoding::R11, ex_value + 8),
                );
                dynasm!(asm; .arch x64; or rax, r10);
            }
            // Fault exits bypass the status write.
            dynasm!(asm; .arch x64; test rax, rax; setnz al; movzx eax, al; jmp =>status
                ; =>no_reservation; mov eax, 1; =>status);
            write(asm, value.status, Rq::RAX, mode);
        } else {
            encoding::load(asm, Size::Qword, encoding::RAX, RSP, TARGET);
            encoding::load_address(
                asm,
                true,
                encoding::R10,
                encoding::Address::based(RSP, BUFFER),
            );
            native::helper_call(
                asm,
                helper::<true, false, true>(value.bytes, abi),
                abi,
                failure,
            );
        }
    }
    dynasm!(asm; .arch x64; =>done);
    if value.release {
        dynasm!(asm; .arch x64; .bytes &[0xf0, 0x83, 0x0c, 0x24, 0x00]);
    }
    let next = if a32_mode {
        u64::from((pc as u32).wrapping_add(4))
    } else {
        pc.wrapping_add(4)
    };
    super::encoding::store_address(asm, 11, pc_offset, next, 0);
}
fn pair_load(asm: &mut NativeAssembler, registers: [u8; 2], bytes: u8, mode: ExecutionMode) {
    if bytes == 4 {
        encoding::load(asm, Size::Dword, encoding::RAX, RSP, BUFFER);
        write(asm, registers[0], Rq::RAX, mode);
        encoding::load(asm, Size::Dword, encoding::RAX, RSP, BUFFER + 4);
        write(asm, registers[1], Rq::RAX, mode);
    } else {
        encoding::load(asm, Size::Qword, encoding::RAX, RSP, BUFFER);
        write(asm, registers[0], Rq::RAX, mode);
        encoding::load(asm, Size::Qword, encoding::RAX, RSP, BUFFER + 8);
        write(asm, registers[1], Rq::RAX, mode);
    }
}

pub(super) fn symbol_address(
    bytes: u8,
    store: bool,
    exclusive: bool,
    precise: bool,
    abi: Abi,
) -> usize {
    match (store, exclusive, precise) {
        (false, false, false) => helper::<false, false, false>(bytes, abi),
        (false, false, true) => helper::<false, false, true>(bytes, abi),
        (true, false, false) => helper::<true, false, false>(bytes, abi),
        (true, false, true) => helper::<true, false, true>(bytes, abi),
        (true, true, false) => helper::<true, true, false>(bytes, abi),
        (true, true, true) => helper::<true, true, true>(bytes, abi),
        _ => unreachable!("validated atomic symbol"),
    }
    .value
}
