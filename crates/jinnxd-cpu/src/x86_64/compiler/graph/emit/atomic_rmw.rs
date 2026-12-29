//! Locked host instructions for LSE operations on directly mapped guest
//! memory. A locked x86 read-modify-write is a full barrier, which covers the
//! acquire and release forms. Each guest memory instruction is admitted for the
//! fault handler: a tracked page resolves and retries it, and an unmapped page
//! lands as a write fault at the guest PC, as the checked helper reports it.
use super::super::super::ir::Operation as Scalar;
use super::*;
use crate::guest::atomic_rmw::{ATOMIC_REGION_BYTES, Operation};
use encoding::{Arithmetic, Condition, Extension, Locked, R8, R9, RCX, RDX, RSI};

/// An access that crosses its 16-byte region: the cold path at `label` reports
/// the alignment fault.
pub(super) struct AlignmentFailure {
    pub(super) label: dynasmrt::DynamicLabel,
    pub(super) pc: u64,
    pub(super) address: u8,
    pub(super) bytes: u8,
}

/// Places: the guest address, the host pointer, the operand, the expected
/// value of a compare, then the prior value when the node has a result.
pub(super) fn emit(
    asm: &mut NativeAssembler,
    operation: Scalar,
    places: &[Place],
    abi: Abi,
    accesses: &mut Vec<jinnxd_memory::NativeMemoryAccess>,
    failures: &mut Vec<AlignmentFailure>,
) {
    let Scalar::GuestAtomicRmw {
        pc,
        operation,
        bytes,
        result,
    } = operation
    else {
        unreachable!()
    };
    let address = integer_register(places[0]);
    let access = Access {
        pc,
        bytes,
        segment: memory::segment(abi),
        pointer: integer_register(places[1]),
    };
    let operand = integer_register(places[2]);
    if bytes > 1 {
        let label = asm.new_dynamic_label();
        check_region(asm, address, bytes, label);
        failures.push(AlignmentFailure {
            label,
            pc,
            address,
            bytes,
        });
    }
    let size = Size::from_bytes(bytes);
    match (operation, result) {
        (Operation::CompareSwap | Operation::CompareSwapPair, _) => {
            encoding::move_register(asm, true, RAX, integer_register(places[3]));
            access.locked(asm, accesses, Locked::CompareExchange, operand);
        }
        (Operation::Add, true) => {
            encoding::move_register(asm, true, RAX, operand);
            access.locked(asm, accesses, Locked::ExchangeAdd, RAX);
        }
        (Operation::Swap, _) => {
            encoding::move_register(asm, true, RAX, operand);
            access.locked(asm, accesses, Locked::Exchange, RAX);
        }
        (Operation::Add, false) => {
            access.locked(asm, accesses, Locked::Arithmetic(Arithmetic::Add), operand);
        }
        (Operation::Set, false) => {
            access.locked(asm, accesses, Locked::Arithmetic(Arithmetic::Or), operand);
        }
        (Operation::Xor, false) => {
            access.locked(asm, accesses, Locked::Arithmetic(Arithmetic::Xor), operand);
        }
        (Operation::Clear, false) => {
            inverted(asm, operand);
            access.locked(asm, accesses, Locked::Arithmetic(Arithmetic::And), RCX);
        }
        (operation, _) => compare_exchange_loop(asm, accesses, &access, operation, operand),
    }
    if result {
        let prior = integer_register(*places.last().unwrap());
        match size {
            Size::Qword => encoding::move_register(asm, true, prior, RAX),
            _ => encoding::zero_extend(asm, Extension::of(bytes * 8), prior, RAX),
        }
    }
}

/// Branches to `failure` when `bytes` at the guest `address` cross a 16-byte
/// region, which faults even with LSE2 alignment relaxations.
fn check_region(
    asm: &mut NativeAssembler,
    address: u8,
    bytes: u8,
    failure: dynasmrt::DynamicLabel,
) {
    let last_start = ATOMIC_REGION_BYTES - u64::from(bytes);
    encoding::move_register(asm, false, RCX, address);
    encoding::arithmetic_immediate(
        asm,
        Arithmetic::And,
        false,
        RCX,
        (ATOMIC_REGION_BYTES - 1) as i32,
    );
    encoding::arithmetic_immediate(asm, Arithmetic::Compare, false, RCX, last_start as i32);
    dynasm!(asm; .arch x64; ja =>failure);
}

/// RCX = !operand.
fn inverted(asm: &mut NativeAssembler, operand: u8) {
    encoding::move_register(asm, true, RCX, operand);
    encoding::arithmetic_immediate(asm, Arithmetic::Xor, true, RCX, -1);
}

/// One guest access site: every host instruction on its memory is admitted
/// as a write of `bytes` at `pc`.
struct Access {
    pc: u64,
    bytes: u8,
    segment: encoding::Segment,
    pointer: u8,
}
impl Access {
    fn admitted(
        &self,
        asm: &mut NativeAssembler,
        accesses: &mut Vec<jinnxd_memory::NativeMemoryAccess>,
        instruction: impl FnOnce(&mut NativeAssembler),
    ) {
        let start = asm.offset().0;
        instruction(asm);
        memory::admit(asm, accesses, start, self.pc, self.bytes, true);
    }

    fn locked(
        &self,
        asm: &mut NativeAssembler,
        accesses: &mut Vec<jinnxd_memory::NativeMemoryAccess>,
        operation: Locked,
        register: u8,
    ) {
        self.admitted(asm, accesses, |asm| {
            encoding::locked(
                asm,
                operation,
                Size::from_bytes(self.bytes),
                self.segment,
                self.pointer,
                register,
            );
        });
    }
}

/// Loads the prior value into RAX, then retries `lock cmpxchg` with the
/// combined value in RCX until memory still holds the prior value. A failed
/// compare reloads RAX's low `bytes`.
fn compare_exchange_loop(
    asm: &mut NativeAssembler,
    accesses: &mut Vec<jinnxd_memory::NativeMemoryAccess>,
    access: &Access,
    operation: Operation,
    operand: u8,
) {
    access.admitted(asm, accesses, |asm| {
        encoding::guest_access(
            asm,
            (access.bytes, false, false),
            access.segment,
            RAX,
            encoding::Address::based(access.pointer, 0),
        );
    });
    let retry = asm.new_dynamic_label();
    dynasm!(asm; .arch x64; =>retry);
    combine(asm, operation, access.bytes, operand);
    access.locked(asm, accesses, Locked::CompareExchange, RCX);
    dynasm!(asm; .arch x64; jne =>retry);
}

/// RCX = the value `operation` stores over the prior value in RAX. Only the
/// low `bytes` of RCX are stored.
fn combine(asm: &mut NativeAssembler, operation: Operation, bytes: u8, operand: u8) {
    let ordered = |asm: &mut NativeAssembler, signed: bool| {
        if bytes == 8 {
            encoding::move_register(asm, true, RCX, operand);
        } else if signed {
            let extension = Extension::of(bytes * 8);
            encoding::sign_extend(asm, extension, true, RAX, RAX);
            encoding::sign_extend(asm, extension, true, RCX, operand);
        } else {
            encoding::zero_extend(asm, Extension::of(bytes * 8), RCX, operand);
        }
        encoding::arithmetic(asm, Arithmetic::Compare, true, RAX, RCX);
    };
    match operation {
        Operation::Set | Operation::Xor => {
            let operation = if operation == Operation::Set {
                Arithmetic::Or
            } else {
                Arithmetic::Xor
            };
            encoding::move_register(asm, true, RCX, operand);
            encoding::arithmetic(asm, operation, true, RCX, RAX);
        }
        Operation::Clear => {
            inverted(asm, operand);
            encoding::arithmetic(asm, Arithmetic::And, true, RCX, RAX);
        }
        Operation::UnsignedMax
        | Operation::UnsignedMin
        | Operation::SignedMax
        | Operation::SignedMin => {
            let (signed, prior_wins) = match operation {
                Operation::UnsignedMax => (false, Condition::Above),
                Operation::UnsignedMin => (false, Condition::Below),
                Operation::SignedMax => (true, Condition::Greater),
                _ => (true, Condition::Less),
            };
            ordered(asm, signed);
            encoding::conditional_move(asm, prior_wins, true, RCX, RAX);
        }
        Operation::Add | Operation::Swap | Operation::CompareSwap | Operation::CompareSwapPair => {
            unreachable!("single locked instruction")
        }
    }
}

/// Caller-saved general registers, which may hold pinned guest registers and,
/// in a compact frame, the chain pointer in RDI.
const SAVED: [u8; 9] = [RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11];
/// Below the saved registers: 32 bytes of win64 shadow space, and 8 more to
/// keep RSP 16-byte aligned at the call.
const CALL_AREA: i32 = 40;

/// Leaves the unit with the alignment fault of `failure`: the helper records
/// it in the chain context, then the unit exits as after a native memory
/// fault. The saved registers are restored first, so the exit sees the body's
/// registers, as it does after a native fault.
#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
pub(super) fn emit_alignment_failure(
    asm: &mut NativeAssembler,
    failure: &AlignmentFailure,
    layout: Frame,
    abi: Abi,
    exits: &Exits,
) {
    for register in SAVED {
        dynasm!(asm; .arch x64; push Rq(register));
    }
    encoding::arithmetic_immediate(asm, Arithmetic::Subtract, true, RSP, CALL_AREA);
    let [context, pc, address, bytes] = match abi {
        Abi::SystemV => [RDI, RSI, RDX, RCX],
        Abi::Windows => [RCX, RDX, R8, R9],
    };
    // The guest address is in no argument register but its own after this
    // move; the chain then comes from RDI or the frame, neither of which it
    // overwrites.
    if failure.address != address {
        encoding::move_register(asm, true, address, failure.address);
    }
    match layout {
        Frame::Helper => {
            let saved = (SAVED.len() * 8) as i32 + CALL_AREA;
            encoding::load(asm, Size::Qword, context, RSP, saved + native::CONTEXT_SLOT);
        }
        // Compact frames exist only under System V, whose context argument
        // is RDI.
        Frame::Compact => debug_assert_eq!(context, RDI),
    }
    dynasm!(asm; .arch x64; mov Rq(pc), QWORD failure.pc as i64);
    encoding::move_immediate32(asm, bytes, u32::from(failure.bytes));
    let helper = super::super::super::atomic_rmw::alignment_helper(abi);
    fp_mode::enter(asm, fp_mode::Callee::Helper(helper.symbol), context);
    super::super::super::artifact::record_symbol(asm.offset().0 + 2, helper);
    dynasm!(asm; .arch x64; mov rax, QWORD helper.value as i64; call rax);
    encoding::arithmetic_immediate(asm, Arithmetic::Add, true, RSP, CALL_AREA);
    for register in SAVED.into_iter().rev() {
        dynasm!(asm; .arch x64; pop Rq(register));
    }
    exit_with(asm, layout, NativeReturnReason::Fault, exits);
}
