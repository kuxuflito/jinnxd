//! Every form `guest_access` and `locked` emit, run at a guest address whose
//! host address is non-canonical: the memory crate's fault handler decodes
//! the general protection fault's operand from the instruction, so a form its
//! decoder misreads or rejects reports the wrong address or ends the test
//! process.
use super::*;
use crate::x86_64::compiler::tests_helpers::native_memory::{self, NativeMemory};
use dynasmrt::dynasm;
use jinnxd_memory::{
    GuestBacking, GuestMemoryError, GuestMemoryScope, MemoryTracker, NativeCodeRange,
    NativeFailureScope, NativeMemoryAccess,
};
use std::sync::{Arc, Mutex};

/// A guest address whose host address is non-canonical with any view base.
const WILD: u64 = 0xd65f_03c0_9101_4450;
const RBP: u8 = 5;
const CALLEE_SAVED: [u8; 6] = [3, RBP, 12, 13, 14, 15];

/// The guest address, width, direction and error class the failure scope
/// recorded.
type Reported = Option<(u64, u8, bool, bool)>;

unsafe fn record(
    context: *mut (),
    access: NativeMemoryAccess,
    address: u64,
    error: GuestMemoryError,
) {
    let out_of_range = matches!(error, GuestMemoryError::OutOfRange);
    // SAFETY: the context is the caller's live record for this invocation.
    unsafe {
        *context.cast::<Reported>() = Some((address, access.bytes, access.write, out_of_range))
    };
}

fn memory() -> NativeMemory {
    let backing = GuestBacking::new(0x1000).unwrap();
    let owner = native_memory::space(backing, 0x10000).unwrap();
    let tracker = MemoryTracker::new(0, 0x10000).unwrap();
    // SAFETY: this fixture retains the owner without replacing its storage.
    unsafe { NativeMemory::register(tracker, Arc::new(Mutex::new(owner))) }.unwrap()
}

/// Runs the access `emit` writes, admitted as one of `bytes` in direction
/// `write`, with every register but RSP loaded from `registers`, and returns
/// what its fault reported.
#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
fn run(
    memory: &NativeMemory,
    emit: impl FnOnce(&mut NativeAssembler),
    (bytes, write): (u8, bool),
    registers: &[u64; 16],
) -> Reported {
    let mut asm = NativeAssembler::new(0);
    for register in CALLEE_SAVED {
        dynasm!(asm; .arch x64; push Rq(register));
    }
    for register in (0..16).filter(|register| ![RSP, RDI].contains(register)) {
        load(
            &mut asm,
            Size::Qword,
            register,
            RDI,
            i32::from(register) * 8,
        );
    }
    load(&mut asm, Size::Qword, RDI, RDI, i32::from(RDI) * 8);
    let start = asm.offset().0 as u32;
    emit(&mut asm);
    let end = asm.offset().0 as u32;
    for register in CALLEE_SAVED.into_iter().rev() {
        dynasm!(asm; .arch x64; pop Rq(register));
    }
    dynasm!(asm; .arch x64; ret);
    let code = asm.finalize().unwrap();
    let mut buffer = dynasmrt::mmap::MutableBuffer::new(code.len()).unwrap();
    buffer.set_len(code.len());
    buffer.copy_from_slice(&code);
    let buffer = Arc::new(buffer.make_exec().unwrap());
    let access = NativeMemoryAccess {
        start,
        end,
        // The epilogue follows the access.
        landing: end,
        pc: 0x1000,
        bytes,
        write,
    };
    // SAFETY: the buffer retains the code, whose access lands on its own
    // epilogue in the same frame; the registration retires after the call.
    let _range =
        unsafe { NativeCodeRange::new(buffer.as_ptr(), buffer.len(), &[access], buffer.clone()) }
            .unwrap();
    let view = memory.native_view().unwrap();
    let _segment = GuestMemoryScope::enter(Some(view.clone())).unwrap();
    let mut reported: Reported = None;
    // SAFETY: the record outlives the scope, and only this thread uses it.
    let _failure = unsafe {
        NativeFailureScope::enter(
            view.base(),
            (&mut reported as *mut Reported).cast(),
            record,
            |_, _| false,
        )
    };
    // SAFETY: the code saves and restores the callee-saved registers, keeps
    // RSP, and only reads `registers`.
    let function: extern "sysv64" fn(*const u64) = unsafe { std::mem::transmute(buffer.as_ptr()) };
    function(registers.as_ptr());
    reported
}

#[test]
fn every_guest_access_form_reports_its_wild_address() {
    let memory = memory();
    let base_address = memory.native_view().unwrap().base() as u64;
    let forms = [
        (1, false, false),
        (2, false, false),
        (4, false, false),
        (8, false, false),
        (1, true, false),
        (2, true, false),
        (4, true, false),
        (8, true, false),
        (4, false, true),
        (8, false, true),
        (16, false, true),
        (4, true, true),
        (8, true, true),
        (16, true, true),
    ];
    for form @ (bytes, write, vector) in forms {
        for segment in [Segment::Guest, Segment::Default] {
            // Without the guest segment the operand holds the host pointer,
            // as under the Windows convention.
            let target = match segment {
                Segment::Guest => WILD,
                Segment::Default => WILD.wrapping_add(base_address),
            };
            // Without a segment override, an RBP base addresses the stack
            // segment, whose non-canonical fault is a stack fault (SIGBUS on
            // Linux), not a general protection fault; only the Windows
            // convention emits it.
            let bases = (0..16).filter(|base| {
                *base != RSP && !(*base == RBP && matches!(segment, Segment::Default))
            });
            for base in bases {
                for index in [None, Some((RCX, 1)), Some((R11, 8)), Some((13, 2))] {
                    if index.is_some_and(|(index, _)| index == base) {
                        continue;
                    }
                    for displacement in [0, 0x10, -8, 0x1000] {
                        // SIL and DIL need a REX prefix of their own.
                        let value = match (vector, bytes, write) {
                            (true, ..) => 1,
                            (false, 1, true) => 6 + (base & 1),
                            _ => RAX,
                        };
                        let mut registers = [0x40u64; 16];
                        let indexed = index.map_or(0, |(index, scale)| {
                            registers[usize::from(index)] * u64::from(scale)
                        });
                        registers[usize::from(base)] = target
                            .wrapping_sub(indexed)
                            .wrapping_sub_signed(i64::from(displacement));
                        let operand = Address {
                            base,
                            index,
                            displacement,
                        };
                        assert_eq!(
                            run(
                                &memory,
                                |asm| guest_access(asm, form, segment, value, operand),
                                (bytes, write),
                                &registers
                            ),
                            Some((WILD, bytes, write, true)),
                            "{form:?} guest segment {} base {base} index {index:?} {displacement:#x}",
                            matches!(segment, Segment::Guest)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn every_locked_form_reports_its_wild_address() {
    let memory = memory();
    let base_address = memory.native_view().unwrap().base() as u64;
    let operations = [
        Locked::ExchangeAdd,
        Locked::Exchange,
        Locked::CompareExchange,
        Locked::Arithmetic(Arithmetic::Add),
        Locked::Arithmetic(Arithmetic::Or),
        Locked::Arithmetic(Arithmetic::And),
        Locked::Arithmetic(Arithmetic::Xor),
    ];
    let sizes = [
        (Size::Byte, 1),
        (Size::Word, 2),
        (Size::Dword, 4),
        (Size::Qword, 8),
    ];
    for operation in operations {
        for (size, bytes) in sizes {
            for segment in [Segment::Guest, Segment::Default] {
                let target = match segment {
                    Segment::Guest => WILD,
                    Segment::Default => WILD.wrapping_add(base_address),
                };
                // As for `guest_access`, RBP without a segment override
                // addresses the stack segment.
                let pointers = (0..16).filter(|pointer| {
                    *pointer != RSP && !(*pointer == RBP && matches!(segment, Segment::Default))
                });
                for pointer in pointers {
                    // SIL and DIL in the byte forms need a REX prefix of their
                    // own; RAX is cmpxchg's accumulator.
                    let value = match bytes {
                        1 => 6 + (pointer & 1),
                        _ => RCX,
                    };
                    if value == pointer {
                        continue;
                    }
                    let mut registers = [0x40u64; 16];
                    registers[usize::from(pointer)] = target;
                    assert_eq!(
                        run(
                            &memory,
                            |asm| locked(asm, operation, size, segment, pointer, value),
                            (bytes, true),
                            &registers
                        ),
                        Some((WILD, bytes, true, true)),
                        "{bytes} bytes, pointer {pointer}, guest segment {}",
                        matches!(segment, Segment::Guest)
                    );
                }
            }
        }
    }
}
