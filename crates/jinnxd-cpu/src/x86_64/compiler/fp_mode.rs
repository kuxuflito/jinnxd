//! Guest floating-point mode for native execution: entering and leaving it, and FPCR writes.
//!
//! Translated code runs under the MXCSR that `A64State::set_fpcr` derives from
//! FPCR and stores beside it. The chain entry is the only boundary between Rust
//! and translated code: it saves the caller's MXCSR in the chain context once,
//! loads the guest value and restores the saved one on return. MSR FPCR and
//! VMSR store FPCR and its derived value and load it.
//!
//! Every Rust function translated code calls declares the environment it runs under
//! ([`Callee::environment`]). Guest callees are called with no switch and may rely on the guest
//! MXCSR being loaded: the mode changes only at the chain entry and exit and around Host calls, and
//! Guest callees are called only from translated code. Host callees may run arbitrary Rust, which
//! needs the default environment: the call loads the saved host MXCSR and afterwards reloads the
//! guest value from the context, so an FPCR write made during the call takes effect.
//!
//! Native SSE paths do not copy MXCSR exception bits into FPSR/FPSCR, so the cumulative exception
//! bits miss what native operations raise, matching the recorded runs. Software helpers update
//! stored guest status explicitly.

use super::super::NativeAssembler;
use super::artifact::symbols::Symbol;
use super::encoding::{self, Size};
use super::floating;
use crate::{
    a64::A64State,
    guest::{DecodedInstruction, Semantics},
};
use dynasmrt::{DynasmApi, dynasm};
use std::mem::offset_of;

const FPCR: i32 = super::layout::registers(A64State::FPCR_OFFSET);
const GUEST_MXCSR: i32 = super::layout::registers(A64State::GUEST_MXCSR_OFFSET);

/// Whether the instruction's native path executes SSE arithmetic whose rounding
/// or status depends on the guest controls; these paths use the helper frame's
/// scratch slots.
pub(super) fn required(decoded: DecodedInstruction) -> bool {
    match decoded.semantics() {
        Semantics::Floating(value) => {
            (matches!(value.operation, crate::guest::floating::Operation::Round(_))
                || floating::supported(value, decoded.options())
                || decoded.options().fast_fp
                    && matches!(
                        value.operation,
                        crate::guest::floating::Operation::MultiplyAdd { .. }
                    ))
                && floating::architectural_arithmetic(value)
        }
        Semantics::FloatConvert(value) => {
            use crate::guest::floating::format::Format;
            (value.source != Format::Half && value.destination != Format::Half)
                || decoded.options().f16c
        }
        Semantics::IntegerConvert(_) => true,
        _ => false,
    }
}

/// The floating-point environment a Rust callee of translated code runs under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Env {
    /// Called with the guest MXCSR loaded, which the callee may rely on: the
    /// mode changes only at the chain entry and exit and around Host calls,
    /// and Guest callees are called only from translated code. The callee's
    /// module denies float arithmetic, since Rust assumes the default
    /// environment for it; SSE operations in its asm may read the guest mode.
    Guest,
    /// The host MXCSR saved at chain entry, for callees that may run arbitrary
    /// Rust.
    Host,
}

/// Every Rust function translated code or a chain stub calls.
#[derive(Clone, Copy, Debug)]
pub(super) enum Callee {
    /// A portable helper; its environment is registered with its symbol.
    Helper(Symbol),
    /// A `NativeSystemRegisterSource` counter, valid under any guest mode by
    /// that trait's contract.
    NativeCounter,
    /// The kernel's synchronization and event callbacks.
    Synchronize,
    Event,
    /// Tier-up promotion of a hot unit.
    Promote,
    /// Resolution of an unlinked target, which may translate.
    Resolve,
    /// A host function called from guest code.
    HostFunction,
}
impl Callee {
    pub(super) fn environment(self) -> Env {
        match self {
            Self::Helper(symbol) => symbol
                .environment()
                .expect("translated code calls only function symbols"),
            Self::NativeCounter => Env::Guest,
            Self::Synchronize
            | Self::Event
            | Self::Promote
            | Self::Resolve
            | Self::HostFunction => Env::Host,
        }
    }
}

/// Before calling `callee`; `chain` holds the chain context pointer.
pub(super) fn enter(asm: &mut NativeAssembler, callee: Callee, chain: u8) {
    if callee.environment() == Env::Host {
        let host = crate::x86_64::compiler::layout::chain(offset_of!(
            super::link::ChainContext,
            host_mxcsr
        ));
        encoding::load_mxcsr(asm, chain, host);
    }
}

/// After `callee` returns; `state` holds the guest state pointer.
pub(super) fn resume(asm: &mut NativeAssembler, callee: Callee, state: u8) {
    if callee.environment() == Env::Host {
        encoding::load_mxcsr(asm, state, GUEST_MXCSR);
    }
}

/// After `callee` returns, with the native context pointer at `[rsp + chain]`;
/// a Host callee clobbers `scratch`, which then holds that pointer.
pub(super) fn resume_from(asm: &mut NativeAssembler, callee: Callee, chain: i32, scratch: u8) {
    if callee.environment() == Env::Host {
        encoding::load(asm, Size::Qword, scratch, encoding::RSP, chain);
        resume(asm, callee, scratch);
    }
}

/// A call site with no chain context at hand admits only Guest callees.
pub(super) fn guest_only(callee: Callee) {
    assert_eq!(
        callee.environment(),
        Env::Guest,
        "{callee:?} needs the host environment"
    );
}

/// The emitted FPCR writer, as `A64State::set_fpcr`:
/// stores the value in R10 as FPCR and its derived MXCSR, then loads it.
/// `state` holds the guest state pointer; R10 and R8 (RAX when `state` is R8)
/// are clobbered.
pub(in crate::x86_64) fn set_fpcr(asm: &mut NativeAssembler, state: u8) {
    debug_assert!(state != encoding::R10, "FPCR arrives in R10");
    encoding::store(asm, Size::Dword, state, FPCR, encoding::R10);
    // RMode (nearest, plus, minus, zero) maps to RC (nearest, minus, plus, zero)
    // by swapping its two bits: x * 5 / 2 & 3. FZ selects FTZ and DAZ.
    macro_rules! derive_mxcsr {
        ($temp:ident, $base:ident) => {
            dynasm!(asm; .arch x64
                ; shr r10d, 22
                ; mov $temp, r10d; and $temp, 3
                ; lea $temp, [$base + $base * 4]; shr $temp, 1; and $temp, 3
                ; shl $temp, 13; or $temp, 0x1f80
                ; and r10d, 4; imul r10d, r10d, 0x2010; or $temp, r10d)
        };
    }
    let temp = if state == encoding::R8 {
        derive_mxcsr!(eax, rax);
        encoding::RAX
    } else {
        derive_mxcsr!(r8d, r8);
        encoding::R8
    };
    encoding::store(asm, Size::Dword, state, GUEST_MXCSR, temp);
    encoding::load_mxcsr(asm, state, GUEST_MXCSR);
}

pub(super) mod chain;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tests_chain;
