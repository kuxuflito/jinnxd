//! Windows validates redirected exception instruction pointers independently of unwind tables
//! when user-mode shadow stack or context IP validation policies are enabled on the process.
use super::NativeMemoryAccess;
use std::sync::{Arc, OnceLock};
use windows_sys::Win32::{
    Foundation::HANDLE,
    System::{
        LibraryLoader::{GetModuleHandleW, GetProcAddress},
        Threading::{
            GetCurrentProcess, GetProcessMitigationPolicy, PROCESS_DYNAMIC_EH_CONTINUATION_TARGET,
            ProcessUserShadowStackPolicy,
        },
    },
};

type SetTargets =
    unsafe extern "system" fn(HANDLE, u16, *mut PROCESS_DYNAMIC_EH_CONTINUATION_TARGET) -> i32;
const ADD: usize = 1;
const PROCESSED: usize = 2;
const ENABLE_USER_SHADOW_STACK: u32 = 1 << 0;
const AUDIT_USER_SHADOW_STACK: u32 = 1 << 1;
const SET_CONTEXT_IP_VALIDATION: u32 = 1 << 2;
const AUDIT_SET_CONTEXT_IP_VALIDATION: u32 = 1 << 3;
const OUT_OF_PROCESS_ONLY: u32 = 1 << 8;
const REQUIRES_CONTINUATION_TARGETS: u32 = ENABLE_USER_SHADOW_STACK
    | AUDIT_USER_SHADOW_STACK
    | SET_CONTEXT_IP_VALIDATION
    | AUDIT_SET_CONTEXT_IP_VALIDATION;

fn procedure() -> Option<SetTargets> {
    static PROCEDURE: OnceLock<Option<SetTargets>> = OnceLock::new();
    *PROCEDURE.get_or_init(|| {
        let kernel: Vec<_> = "kernel32.dll\0".encode_utf16().collect();
        // SAFETY: kernel32 is already loaded for the process lifetime; the name is terminated.
        let module = unsafe { GetModuleHandleW(kernel.as_ptr()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: this symbol has the documented SetTargets signature.
        unsafe {
            GetProcAddress(
                module,
                c"SetProcessDynamicEHContinuationTargets".as_ptr().cast(),
            )
        }
        .map(|function| unsafe {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, SetTargets>(function)
        })
    })
}

fn shadow_stack_policy() -> Option<u32> {
    let mut flags = 0u32;
    // SAFETY: flags has the documented mitigation structure's DWORD layout.
    let queried = unsafe {
        GetProcessMitigationPolicy(
            GetCurrentProcess(),
            ProcessUserShadowStackPolicy,
            (&mut flags as *mut u32).cast(),
            size_of::<u32>(),
        )
    };
    (queried != 0).then_some(flags)
}

/// What the process's shadow stack policy asks of redirected exception targets.
enum ContinuationPolicy {
    /// Targets need no registration.
    Unchecked,
    /// Each target is registered through this procedure.
    Registered(SetTargets),
    /// Targets cannot be registered from this process.
    Unavailable,
}

fn continuation_policy() -> ContinuationPolicy {
    match shadow_stack_policy() {
        Some(flags) if flags & REQUIRES_CONTINUATION_TARGETS == 0 => ContinuationPolicy::Unchecked,
        Some(flags) if flags & OUT_OF_PROCESS_ONLY != 0 => ContinuationPolicy::Unavailable,
        Some(_) => procedure().map_or(
            ContinuationPolicy::Unavailable,
            ContinuationPolicy::Registered,
        ),
        None if procedure().is_none() => ContinuationPolicy::Unchecked,
        None => ContinuationPolicy::Unavailable,
    }
}

pub(super) fn available() -> bool {
    !matches!(continuation_policy(), ContinuationPolicy::Unavailable)
}

pub(super) struct Continuations {
    targets: Vec<PROCESS_DYNAMIC_EH_CONTINUATION_TARGET>,
    set: Option<SetTargets>,
}
impl Continuations {
    pub(super) fn register<T: Send + Sync + 'static>(
        base: usize,
        accesses: &[NativeMemoryAccess],
        owner: Arc<T>,
    ) -> Option<Self> {
        let set = match continuation_policy() {
            ContinuationPolicy::Unchecked => {
                return Some(Self {
                    targets: Vec::new(),
                    set: None,
                });
            }
            ContinuationPolicy::Unavailable => return None,
            ContinuationPolicy::Registered(set) => set,
        };
        let mut addresses: Vec<_> = accesses
            .iter()
            .map(|access| base + access.landing as usize)
            .collect();
        addresses.sort_unstable();
        addresses.dedup();
        let mut this = Self {
            targets: addresses
                .into_iter()
                .map(|address| PROCESS_DYNAMIC_EH_CONTINUATION_TARGET {
                    TargetAddress: address,
                    Flags: ADD,
                })
                .collect(),
            set: Some(set),
        };
        let mut complete = true;
        for targets in this.targets.chunks_mut(u16::MAX as usize) {
            // SAFETY: immutable retained code owns every target; this is a bounded writable array.
            let result = unsafe {
                (set)(
                    GetCurrentProcess(),
                    targets.len() as u16,
                    targets.as_mut_ptr(),
                )
            };
            complete &= result != 0 && targets.iter().all(|target| target.Flags & PROCESSED != 0);
            if !complete {
                break;
            }
        }
        if complete {
            return Some(this);
        }
        this.targets.retain(|target| target.Flags & PROCESSED != 0);
        if !this.retire() {
            // Partial registration can leave valid targets behind even when the API fails.
            std::mem::forget(owner);
        }
        None
    }
    pub(super) fn retire(&mut self) -> bool {
        if self.targets.is_empty() {
            return true;
        }
        let Some(set) = self.set else {
            return true;
        };
        let mut complete = true;
        for targets in self.targets.chunks_mut(u16::MAX as usize) {
            for target in targets.iter_mut() {
                target.Flags = 0;
            }
            // SAFETY: these are exactly the retained targets successfully added by register.
            let result = unsafe {
                (set)(
                    GetCurrentProcess(),
                    targets.len() as u16,
                    targets.as_mut_ptr(),
                )
            };
            complete &= result != 0 && targets.iter().all(|target| target.Flags & PROCESSED != 0);
        }
        if complete {
            self.targets.clear();
        }
        complete
    }
}
