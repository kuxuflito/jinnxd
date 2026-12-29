#![allow(
    dead_code,
    reason = "guest_memory uses all controls; address_tables, allocations and physical_segments leave clear unused; library unit tests use only Allocator"
)]

//! Thread-local allocation failure for transactional metadata tests.

use std::alloc::{GlobalAlloc, Layout, System};

#[cfg(target_os = "linux")]
mod failure {
    use std::cell::Cell;
    thread_local! {
        static REMAINING: Cell<usize> = const { Cell::new(usize::MAX) };
    }
    pub(super) fn set(successes: usize) {
        REMAINING.with(|flag| flag.set(successes));
    }
    pub(super) fn clear() {
        REMAINING.with(|flag| flag.set(usize::MAX));
    }
    pub(super) fn denied() -> bool {
        REMAINING
            .try_with(|flag| match flag.get() {
                usize::MAX => false,
                0 => {
                    flag.set(usize::MAX);
                    true
                }
                remaining => {
                    flag.set(remaining - 1);
                    false
                }
            })
            .unwrap_or(false)
    }
}

#[cfg(target_os = "windows")]
mod failure {
    use std::sync::atomic::{AtomicU32, Ordering};
    use windows_sys::Win32::{
        Foundation::{GetLastError, SetLastError},
        System::Threading::{TLS_OUT_OF_INDEXES, TlsAlloc, TlsFree, TlsGetValue, TlsSetValue},
    };
    static KEY: AtomicU32 = AtomicU32::new(TLS_OUT_OF_INDEXES);
    pub(super) fn set(successes: usize) {
        let value = successes
            .checked_add(1)
            .expect("failure count fits native TLS");
        let mut key = KEY.load(Ordering::Acquire);
        if key == TLS_OUT_OF_INDEXES {
            // Rust TLS may allocate on Windows; allocator hooks must never
            // initialize it recursively. Native TLS is initialized only here,
            // before entering the operation whose allocation is being rejected.
            let candidate = unsafe { TlsAlloc() };
            assert_ne!(candidate, TLS_OUT_OF_INDEXES);
            key = match KEY.compare_exchange(
                TLS_OUT_OF_INDEXES,
                candidate,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => candidate,
                Err(existing) => {
                    assert_ne!(unsafe { TlsFree(candidate) }, 0);
                    existing
                }
            };
        }
        // SAFETY: live process-local TLS index; the integer is a counter and is
        // never dereferenced. Each thread has its own value at this index.
        assert_ne!(unsafe { TlsSetValue(key, value as *const _) }, 0);
    }
    pub(super) fn clear() {
        let key = KEY.load(Ordering::Acquire);
        if key != TLS_OUT_OF_INDEXES {
            // SAFETY: published live TLS index; zero means no pending failure.
            assert_ne!(unsafe { TlsSetValue(key, std::ptr::null()) }, 0);
        }
    }
    pub(super) fn denied() -> bool {
        let key = KEY.load(Ordering::Acquire);
        if key == TLS_OUT_OF_INDEXES {
            return false;
        }
        // SAFETY: published live TLS index. Preserve the native error register
        // so this allocator hook cannot alter an operation's error reporting.
        unsafe {
            let saved_error = GetLastError();
            let value = TlsGetValue(key) as usize;
            if value != 0 {
                TlsSetValue(key, (value - 1) as *const _);
            }
            SetLastError(saved_error);
            value == 1
        }
    }
}

pub struct Allocator;

/// Denies the next allocation on this thread. The tested operation must make
/// that allocation before returning; other test threads are unaffected.
pub fn fail_next() {
    fail_after(0);
}

pub fn fail_after(successes: usize) {
    failure::set(successes);
}

/// Cancels a failure that the tested operation did not consume.
pub fn clear() {
    failure::clear();
}

// SAFETY: successful operations are delegated unchanged to System. Returning
// null for allocation failure is part of GlobalAlloc's contract. Deallocations
// are never intercepted; reading the failure flag does not allocate.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if failure::denied() {
            std::ptr::null_mut()
        } else {
            unsafe { System.alloc(layout) }
        }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if failure::denied() {
            std::ptr::null_mut()
        } else {
            unsafe { System.alloc_zeroed(layout) }
        }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if failure::denied() {
            std::ptr::null_mut()
        } else {
            unsafe { System.realloc(ptr, layout, size) }
        }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
