//! Displacements from the code pointer, the context pointer translated code holds.
//!
//! The pointer lies `CODE_BIAS` bytes into the native storage, so that a
//! one-byte displacement reaches from X7 through SP, TPIDRRO_EL0, the packed
//! NZCV, the PC, TPIDR_EL0, the stack limit, the return reason, the call
//! depth and the synchronization counter, which close the window. Every other
//! field takes a four-byte displacement.
use super::{link::ChainContext, native::Context};
use crate::{a64::A64State, guest::GuestState};
use std::mem::offset_of;

const STATE: usize = offset_of!(ChainContext, helper) + offset_of!(Context, state);
const REGISTERS: usize = STATE + offset_of!(GuestState, registers);
/// The synchronization counter's offset from the start of the native storage.
const COUNTER: usize = crate::dispatch::lifecycle::NATIVE_COUNTER;

/// Distance from the start of the native storage to the code pointer: the
/// window's last byte is the counter's.
pub(crate) const CODE_BIAS: usize = COUNTER + 4 - 128;

/// A field of the native storage (`ChainContext`).
pub(crate) const fn chain(offset: usize) -> i32 {
    offset as i32 - CODE_BIAS as i32
}
/// A field of the helper context (`native::Context`).
pub(crate) const fn helper(offset: usize) -> i32 {
    chain(offset_of!(ChainContext, helper) + offset)
}
/// A field of the guest state.
pub(crate) const fn state(offset: usize) -> i32 {
    chain(STATE + offset)
}
/// A field of the register file (`A64State`).
pub(crate) const fn registers(offset: usize) -> i32 {
    chain(REGISTERS + offset)
}
/// The synchronization counter.
pub(crate) const SYNCHRONIZATION_COUNTER: i32 = chain(COUNTER);

const fn short(displacement: i32) -> bool {
    -128 <= displacement && displacement <= 127
}
// The window leaves out V0, which the register file cannot reach while the cross-thread counter
// stays outside the state.
const _: () = {
    assert!(short(registers(offset_of!(A64State, x) + 7 * 8)));
    assert!(!short(registers(offset_of!(A64State, x) + 6 * 8)));
    assert!(short(registers(offset_of!(A64State, sp))));
    assert!(short(registers(offset_of!(A64State, tpidrro_el0))));
    assert!(short(registers(offset_of!(A64State, packed_nzcv))));
    assert!(short(state(offset_of!(GuestState, pc))));
    assert!(short(state(offset_of!(GuestState, tpidr_el0))));
    assert!(short(chain(offset_of!(ChainContext, stack_limit))));
    assert!(short(chain(offset_of!(ChainContext, reason))));
    assert!(short(chain(offset_of!(ChainContext, call_depth))));
    assert!(SYNCHRONIZATION_COUNTER == 124);
};
