use super::super::super::ir::Operation as Scalar;
use super::*;
use dynasmrt::DynamicLabel;

pub(super) fn emit(
    asm: &mut NativeAssembler,
    operation: Scalar,
    places: &[Place],
    abi: Abi,
    accesses: &mut Vec<jinnxd_memory::NativeMemoryAccess>,
    noticed_stores: &mut Vec<NoticedStore>,
    notices: Option<&jinnxd_memory::NoticeTables>,
) {
    if matches!(operation, Scalar::GuestExclusiveStore { .. }) {
        return emit_atomic(asm, operation, places, abi, accesses);
    }
    let Scalar::GuestAccess {
        pc,
        displacement,
        scale,
        bytes,
        write,
        vector,
        predicated,
        noticed,
    } = operation
    else {
        unreachable!()
    };
    // A noticed store leads with the guest address and ends with its two scratch registers.
    let (places, noticed) = if noticed {
        let count = places.len();
        let scratch = [places[count - 2], places[count - 1]].map(integer_register);
        (
            &places[1..count - 2],
            Some((integer_register(places[0]), scratch)),
        )
    } else {
        (places, None)
    };
    let pointer = integer_register(places[0]);
    let value = match places[1] {
        Place::Register(r) | Place::VectorRegister(r) => r,
        _ => unreachable!(),
    };
    let resume = asm.new_dynamic_label();
    if predicated {
        let predicate = integer_register(places[2]);
        if !write {
            if vector {
                encoding::sse(asm, encoding::sse::PXOR, value, value);
            } else {
                encoding::zero(asm, value);
            }
        }
        encoding::test(asm, Size::Dword, predicate, predicate);
        dynasm!(asm; .arch x64; jz =>resume);
    }
    let index = (scale != 0).then(|| (integer_register(*places.last().unwrap()), scale));
    let access = DirectAccess {
        pc,
        bytes,
        write,
        vector,
        value,
        address: encoding::Address {
            base: pointer,
            index,
            displacement,
        },
    };
    if let Some((address, scratch)) = noticed {
        let store = NoticedStore {
            label: asm.new_dynamic_label(),
            resume,
            address,
            scratch,
            access,
        };
        let notices = notices.expect("noticed stores address native memory");
        branch_if_write_tracked(asm, &store, notices);
        noticed_stores.push(store);
    }
    access.emit(asm, abi, accesses);
    dynasm!(asm; .arch x64; =>resume);
}

/// One guest access through the guest view, which the fault handler admits.
#[derive(Clone, Copy)]
pub(super) struct DirectAccess {
    pc: u64,
    bytes: u8,
    write: bool,
    vector: bool,
    value: u8,
    address: encoding::Address,
}
impl DirectAccess {
    fn emit(
        self,
        asm: &mut NativeAssembler,
        abi: Abi,
        accesses: &mut Vec<jinnxd_memory::NativeMemoryAccess>,
    ) {
        let start = asm.offset().0;
        encoding::guest_access(
            asm,
            (self.bytes, self.write, self.vector),
            segment(abi),
            self.value,
            self.address,
        );
        admit(asm, accesses, start, self.pc, self.bytes, self.write);
    }
}

/// The out-of-line half of a noticed store, entered when the store's first page is
/// write-tracked, and emitted after the body.
pub(super) struct NoticedStore {
    label: DynamicLabel,
    resume: DynamicLabel,
    /// The guest address, which indexes the tracker's tables.
    address: u8,
    scratch: [u8; 2],
    access: DirectAccess,
}

/// The guest page of an address.
const PAGE_BITS: u32 = jinnxd_memory::PAGE_BITS;
type Tables = jinnxd_memory::NoticeTables;

/// Branches to the noticed store's out-of-line half when its first page is write-tracked.
/// Addresses outside the space wrap onto some page, and the out-of-line half stores them
/// directly. The bit index is the address shifted so the page's pair is in its low bits, with
/// those bits set: `jinnxd_memory` keeps the write-tracked bit the pair's highest.
#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
fn branch_if_write_tracked(
    asm: &mut NativeAssembler,
    store: &NoticedStore,
    notices: &jinnxd_memory::NoticeTables,
) {
    let [word, flags] = store.scratch;
    let address = store.address;
    let word_mask =
        i32::try_from(notices.page_flag_word_mask).expect("page-flags words fit an immediate");
    dynasm!(asm; .arch x64
        ; mov Rq(word), Rq(address)
        ; shr Rq(word), (PAGE_BITS + Tables::PAGE_FLAG_WORD_PAGE_BITS) as i8
        ; and Rq(word), word_mask
        ; mov Rq(flags), QWORD notices.page_flags as i64
        ; mov Rq(flags), [Rq(flags) + Rq(word) * 8]
        ; mov Rq(word), Rq(address)
        ; shr Rq(word), (PAGE_BITS - Tables::PAGE_PAIR_BITS) as i8
        ; or Rq(word), Tables::WRITE_TRACKED_BIT as i32
        ; bt Rq(flags), Rq(word)
        ; jc =>store.label
    );
}

/// Emits the out-of-line halves of the body's noticed stores. Each performs the noticed store
/// of `jinnxd_memory`'s write notices on a notice page: it announces the store, checks that
/// the page is still a notice page, stores through the mirror, then marks the page written
/// and each level above a mark it is the first to set, and checks the notice bit again. A
/// store that crosses a page, falls outside the space or finds no notice takes the direct
/// access, which faults into the tracker. A store that finds the page announced does not
/// announce it again: it read the announcement before its notice check saw the notice bit set,
/// so the announcement is still set when the arm that clears the notice bit takes the
/// announcements. A store whose second check finds the notice ended makes a locked OR of zero
/// to a byte of its address through the guest view, a write that faults into the tracker once
/// the bytes are in memory.
#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
pub(super) fn emit_noticed_stores(
    asm: &mut NativeAssembler,
    tail: &mut Option<DynamicLabel>,
    stores: Vec<NoticedStore>,
    notices: Option<&jinnxd_memory::NoticeTables>,
    abi: Abi,
    accesses: &mut Vec<jinnxd_memory::NativeMemoryAccess>,
) {
    let Some(notices) = notices else {
        debug_assert!(stores.is_empty());
        return;
    };
    let pages = i32::try_from(notices.pages).expect("guest pages fit an immediate");
    let announced_bit = Tables::ANNOUNCED_BIT as i32;
    let notice_bit = Tables::NOTICE_BIT as i32;
    for store in stores {
        let [page, table] = store.scratch;
        let address = store.address;
        let access = store.access;
        let direct = asm.new_dynamic_label();
        let announced = asm.new_dynamic_label();
        let recheck = asm.new_dynamic_label();
        let last_offset = (1i32 << PAGE_BITS) - i32::from(access.bytes);
        bind(asm, tail, store.label);
        dynasm!(asm; .arch x64
            ; mov Rd(page), Rd(address)
            ; and Rd(page), (1i32 << PAGE_BITS) - 1
            ; cmp Rd(page), last_offset
            ; ja =>direct
            ; mov Rq(page), Rq(address)
            ; shr Rq(page), PAGE_BITS as i8
            ; cmp Rq(page), pages
            ; jae =>direct
            ; mov Rq(table), QWORD notices.notices as i64
            ; shl Rq(page), Tables::PAGE_PAIR_BITS as i8
            ; add Rq(page), announced_bit
            ; bt QWORD [Rq(table)], Rq(page)
            ; jc =>announced
            ; lock bts QWORD [Rq(table)], Rq(page)
            ; =>announced
            ; add Rq(page), notice_bit - announced_bit
            ; bt QWORD [Rq(table)], Rq(page)
            ; jnc =>direct
            ; mov Rq(table), QWORD notices.mirror as i64
        );
        encoding::guest_access(
            asm,
            (access.bytes, true, access.vector),
            encoding::Segment::Default,
            access.value,
            encoding::Address {
                base: table,
                index: Some((address, 1)),
                displacement: 0,
            },
        );
        dynasm!(asm; .arch x64
            ; mov Rq(page), Rq(address)
            ; shr Rq(page), PAGE_BITS as i8
            ; mov Rq(table), QWORD notices.written as i64
            ; lock bts QWORD [Rq(table)], Rq(page)
        );
        // Each level's bit is marked by the store that marked the level below it.
        for level in notices.levels {
            dynasm!(asm; .arch x64
                ; shr Rq(page), Tables::LEVEL_BITS as i8
                ; mov Rq(table), QWORD level as i64
                ; bt QWORD [Rq(table)], Rq(page)
                ; jc =>recheck
                ; lock bts QWORD [Rq(table)], Rq(page)
                ; jc =>recheck
            );
        }
        // The locked marks order the store before this load: a notice ended before it is seen.
        dynasm!(asm; .arch x64
            ; =>recheck
            ; mov Rq(page), Rq(address)
            ; shr Rq(page), PAGE_BITS as i8
            ; shl Rq(page), Tables::PAGE_PAIR_BITS as i8
            ; add Rq(page), notice_bit
            ; mov Rq(table), QWORD notices.notices as i64
            ; bt QWORD [Rq(table)], Rq(page)
            ; jc =>store.resume
        );
        encoding::load_address(asm, true, table, access.address);
        encoding::zero(asm, page);
        let start = asm.offset().0;
        encoding::locked(
            asm,
            encoding::Locked::Arithmetic(encoding::Arithmetic::Or),
            Size::Byte,
            segment(abi),
            table,
            page,
        );
        admit(asm, accesses, start, access.pc, 1, true);
        dynasm!(asm; .arch x64
            ; jmp =>store.resume
            ; =>direct
        );
        access.emit(asm, abi, accesses);
        dynasm!(asm; .arch x64; jmp =>store.resume);
    }
}

/// Admits the host instruction emitted since `start` for the fault handler,
/// as the guest access of `bytes` at `pc`; the landing is set at the end of
/// the unit.
pub(super) fn admit(
    asm: &NativeAssembler,
    accesses: &mut Vec<jinnxd_memory::NativeMemoryAccess>,
    start: usize,
    pc: u64,
    bytes: u8,
    write: bool,
) {
    accesses.push(jinnxd_memory::NativeMemoryAccess {
        start: start as u32,
        end: asm.offset().0 as u32,
        landing: 0,
        pc,
        bytes,
        write,
    });
}

/// The segment that addresses guest memory under `abi`.
pub(super) fn segment(abi: Abi) -> encoding::Segment {
    if super::super::super::memory::uses_guest_segment(abi) {
        encoding::Segment::Guest
    } else {
        encoding::Segment::Default
    }
}

fn emit_atomic(
    asm: &mut NativeAssembler,
    operation: Scalar,
    places: &[Place],
    abi: Abi,
    accesses: &mut Vec<jinnxd_memory::NativeMemoryAccess>,
) {
    let resume = asm.new_dynamic_label();
    match operation {
        Scalar::GuestExclusiveStore {
            pc,
            bytes,
            predicated,
            a32,
            ..
        } => {
            let context = integer_register(places[0]);
            let address = integer_register(places[1]);
            let pointer = integer_register(places[2]);
            let desired = integer_register(places[3]);
            let status = integer_register(places[places.len() - 1 - usize::from(predicated)]);
            let monitor = super::super::super::memory::monitor_offset(0);
            let low = super::super::super::memory::monitor_offset(1);
            let absent = asm.new_dynamic_label();
            let done = asm.new_dynamic_label();
            if predicated {
                let predicate = integer_register(*places.last().unwrap());
                let active = asm.new_dynamic_label();
                encoding::test(asm, Size::Dword, predicate, predicate);
                dynasm!(asm; .arch x64; jnz =>active);
                encoding::move_immediate32(asm, status, 1);
                dynasm!(asm; .arch x64; jmp =>resume; =>active);
            }
            super::super::super::atomic::emit_reservation(
                asm,
                super::super::super::atomic::Reservation::Compare,
                a32,
                context,
                monitor,
                address,
            );
            encoding::store_immediate(asm, Size::Qword, context, monitor, -1);
            dynasm!(asm; .arch x64; jne =>absent);
            encoding::load(asm, Size::Qword, encoding::RAX, context, low);
            let start = asm.offset().0;
            encoding::locked(
                asm,
                encoding::Locked::CompareExchange,
                Size::from_bytes(bytes),
                segment(abi),
                pointer,
                desired,
            );
            admit(asm, accesses, start, pc, bytes, true);
            encoding::set(asm, encoding::Condition::NotEqual, status);
            encoding::zero_extend(asm, encoding::Extension::Byte, status, status);
            dynasm!(asm; .arch x64; jmp =>done; =>absent);
            encoding::move_immediate32(asm, status, 1);
            dynasm!(asm; .arch x64; =>done);
        }
        _ => unreachable!(),
    }
    dynasm!(asm; .arch x64; =>resume);
}
