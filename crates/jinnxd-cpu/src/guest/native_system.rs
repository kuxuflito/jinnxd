//! Borrowed, non-unwinding counter calls admitted at the outer native entry.
#![deny(clippy::float_arithmetic)]
use super::SystemRegisterSource;
use std::marker::PhantomData;

/// A counter whose concrete methods can be called directly from generated code.
///
/// # Safety
/// Both methods must never panic or unwind, must preserve host FP control bits,
/// and must remain valid under any guest rounding/flush mode. They must access
/// only data valid for the shared source borrow and must not retain that borrow.
/// This promise covers every value and concurrent state the source can expose.
pub unsafe trait NativeSystemRegisterSource: SystemRegisterSource {}

/// Native counter entry points tied to the borrowed source's lifetime.
/// Translations never retain or serialize this invocation-owned capability.
#[derive(Clone, Copy)]
pub struct NativeSystemRegisters<'a> {
    pub(crate) data: *const (),
    pub(crate) calls: [usize; 4],
    borrow: PhantomData<&'a ()>,
}
impl<'a> NativeSystemRegisters<'a> {
    pub fn new<T: NativeSystemRegisterSource>(source: &'a T) -> Self {
        Self {
            data: std::ptr::from_ref(source).cast(),
            calls: [
                sysv::<T, false> as *const () as usize,
                windows::<T, false> as *const () as usize,
                sysv::<T, true> as *const () as usize,
                windows::<T, true> as *const () as usize,
            ],
            borrow: PhantomData,
        }
    }
}
unsafe extern "sysv64" fn sysv<T: NativeSystemRegisterSource, const FREQUENCY: bool>(
    data: *const (),
) -> u64 {
    // SAFETY: Native entry retains the capability's shared source borrow.
    let source = unsafe { &*data.cast::<T>() };
    if FREQUENCY {
        source.frequency()
    } else {
        source.counter()
    }
}
unsafe extern "win64" fn windows<T: NativeSystemRegisterSource, const FREQUENCY: bool>(
    data: *const (),
) -> u64 {
    // SAFETY: Native entry retains the capability's shared source borrow.
    let source = unsafe { &*data.cast::<T>() };
    if FREQUENCY {
        source.frequency()
    } else {
        source.counter()
    }
}

// SAFETY: Reading the two immutable integer fields cannot panic or alter FP mode.
unsafe impl NativeSystemRegisterSource for super::SystemRegisters {}
