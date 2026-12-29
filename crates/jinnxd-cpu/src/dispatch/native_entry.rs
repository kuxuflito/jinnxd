//! Borrowed native code identities; ownership remains in the translation map.
use crate::x86_64::Abi;
use std::{
    marker::PhantomData,
    sync::atomic::{AtomicU8, AtomicU64, Ordering},
};

/// An immutable code view, without per-call descriptors, target lists or resumes.
/// Ordinary entry and fast entry share one translation owner and cache identity.
pub struct NativeEntryCode<'a> {
    code: *const u8,
    abi: Abi,
    fast_offset: u32,
    schema: u32,
    code_bytes: usize,
    owner: PhantomData<&'a ()>,
}
impl<'a> NativeEntryCode<'a> {
    /// # Safety
    /// Code implements this host's one-context entry ABI and the specified fast
    /// entry schema. Retain its immutable code, unwind data and bindings for `'a`.
    pub unsafe fn new(code: *const u8, fast_offset: u32, schema: u32, code_bytes: usize) -> Self {
        let abi = if cfg!(target_os = "windows") {
            Abi::Windows
        } else {
            Abi::SystemV
        };
        // SAFETY: this constructor's caller supplies the matching host ABI.
        unsafe { Self::new_for_abi(code, abi, fast_offset, schema, code_bytes) }
    }
    /// # Safety
    /// The owner must retain code, unwind registrations and embedded target
    /// bindings for this entire borrow. Offset zero implements the selected
    /// one-pointer host ABI and returns the next guest address. The fast offset
    /// implements the common native call convention for this schema. Calls use
    /// raw architectural pointers; no exclusive state borrow spans native code
    /// or a callback. Both entries support concurrent independent contexts.
    pub(crate) unsafe fn new_for_abi(
        code: *const u8,
        abi: Abi,
        fast_offset: u32,
        schema: u32,
        code_bytes: usize,
    ) -> Self {
        Self {
            code,
            abi,
            fast_offset,
            schema,
            code_bytes,
            owner: PhantomData,
        }
    }
    pub fn code(&self) -> *const u8 {
        self.code
    }
    pub(crate) fn abi(&self) -> Abi {
        self.abi
    }
    pub fn fast_offset(&self) -> u32 {
        self.fast_offset
    }
    pub fn schema(&self) -> u32 {
        self.schema
    }
    pub fn code_bytes(&self) -> usize {
        self.code_bytes
    }
}

pub(crate) struct EntryMetadata {
    pub hits: AtomicU64,
    flags: AtomicU8,
}
impl EntryMetadata {
    pub fn new(speculative: bool, unprofiled: bool) -> Self {
        Self {
            hits: AtomicU64::new(0),
            flags: AtomicU8::new(u8::from(speculative) | (u8::from(unprofiled) << 1)),
        }
    }
    pub fn speculative(&self) -> bool {
        self.flags.load(Ordering::Relaxed) & 1 != 0
    }
    pub fn unprofiled(&self) -> bool {
        self.flags.load(Ordering::Relaxed) & 2 != 0
    }
    pub fn take_speculative(&self) -> bool {
        self.flags.fetch_and(!1, Ordering::Relaxed) & 1 != 0
    }
    pub fn take_unprofiled(&self) -> bool {
        self.flags.fetch_and(!2, Ordering::Relaxed) & 2 != 0
    }
    pub fn set_speculative(&self, value: bool) {
        self.set_flag(1, value);
    }
    pub fn set_unprofiled(&self, value: bool) {
        self.set_flag(2, value);
    }
    fn set_flag(&self, bit: u8, value: bool) {
        if value {
            self.flags.fetch_or(bit, Ordering::Relaxed);
        } else {
            self.flags.fetch_and(!bit, Ordering::Relaxed);
        }
    }
}
