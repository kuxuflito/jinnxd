//! Windows topology from the system CPU sets: the cache group is
//! `LastLevelCacheIndex`, the rank is `EfficiencyClass` and the preference is
//! `SchedulingClass`. The restriction is
//! the process default CPU set, which covers threads created later that set
//! no CPU set of their own.

use super::Processor;
use std::ptr::null_mut;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::SystemInformation::{
    CpuSetInformation, GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThreadId, GetProcessAffinityMask, GetProcessDefaultCpuSets,
    OpenThread, SetProcessDefaultCpuSets, SetThreadPriority, SetThreadSelectedCpuSets,
    THREAD_PRIORITY_NORMAL, THREAD_SET_INFORMATION,
};

const PROCESSORS_PER_GROUP: u32 = usize::BITS;

/// Every CPU set the system declares.
pub(super) fn processors() -> Option<Vec<Processor>> {
    let mut length = 0;
    // SAFETY: an empty buffer asks only for the required length, written to
    // the local; the null process asks for the system's CPU sets.
    unsafe { GetSystemCpuSetInformation(null_mut(), 0, &mut length, null_mut(), 0) };
    let mut buffer = vec![0u64; (length as usize).div_ceil(size_of::<u64>())];
    // SAFETY: the buffer is writable for at least `length` bytes.
    let filled = unsafe {
        GetSystemCpuSetInformation(
            buffer.as_mut_ptr().cast(),
            length,
            &mut length,
            null_mut(),
            0,
        )
    };
    if filled == 0 {
        return None;
    }
    let entries = buffer.as_ptr().cast::<u8>();
    let mut processors = Vec::new();
    let mut offset = 0;
    while offset + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= length as usize {
        // SAFETY: the system wrote whole entries into the first `length`
        // bytes of the buffer, and this entry lies within them.
        let entry = unsafe {
            entries
                .add(offset)
                .cast::<SYSTEM_CPU_SET_INFORMATION>()
                .read_unaligned()
        };
        if entry.Size == 0 {
            return None;
        }
        offset += entry.Size as usize;
        if entry.Type != CpuSetInformation {
            continue;
        }
        // SAFETY: an entry of type CpuSetInformation holds the CpuSet member.
        let set = unsafe { entry.Anonymous.CpuSet };
        let group = u32::from(set.Group);
        processors.push(Processor {
            id: set.Id,
            number: group * PROCESSORS_PER_GROUP + u32::from(set.LogicalProcessorIndex),
            cache: group << u8::BITS | u32::from(set.LastLevelCacheIndex),
            rank: u32::from(set.EfficiencyClass),
            core: group << u8::BITS | u32::from(set.CoreIndex),
            // SAFETY: both members of the union are plain bytes.
            preference: u32::from(unsafe { set.Anonymous2.SchedulingClass }),
        });
    }
    Some(processors)
}

/// The processors in the process default CPU set, if it has one, and in its
/// affinity mask.
pub(super) fn allowed(processors: &[Processor]) -> Option<Vec<Processor>> {
    // SAFETY: the pseudo handle names the current process and needs no closing.
    let process = unsafe { GetCurrentProcess() };
    let mut count = 0;
    // SAFETY: an empty buffer asks only for the required count, written to
    // the local.
    unsafe { GetProcessDefaultCpuSets(process, null_mut(), 0, &mut count) };
    let mut defaults = vec![0; count as usize];
    if count != 0 {
        // SAFETY: the buffer holds `count` IDs.
        let filled =
            unsafe { GetProcessDefaultCpuSets(process, defaults.as_mut_ptr(), count, &mut count) };
        if filled == 0 {
            return None;
        }
    }
    let (mut mask, mut system_mask) = (0, 0);
    // SAFETY: both outputs point to writable locals.
    if unsafe { GetProcessAffinityMask(process, &mut mask, &mut system_mask) } == 0 {
        return None;
    }
    // A process spanning several groups reports an empty mask.
    let single_group = processors
        .iter()
        .all(|processor| processor.number < PROCESSORS_PER_GROUP);
    let in_mask =
        |processor: &Processor| !single_group || mask == 0 || mask & (1 << processor.number) != 0;
    let in_defaults =
        |processor: &Processor| defaults.is_empty() || defaults.contains(&processor.id);
    Some(
        processors
            .iter()
            .filter(|processor| in_mask(processor) && in_defaults(processor))
            .copied()
            .collect(),
    )
}

/// Makes `processors` the process default CPU set.
pub(super) fn restrict_to(processors: &[Processor]) -> bool {
    let ids: Vec<u32> = processors.iter().map(|processor| processor.id).collect();
    // SAFETY: the pseudo handle names the current process; the call reads
    // `ids.len()` IDs from the vector.
    unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), ids.as_ptr(), ids.len() as u32) != 0 }
}

/// A thread of this process by its system ID.
pub(super) type ThreadId = u32;

pub(super) fn current_thread() -> ThreadId {
    // SAFETY: the call has no inputs.
    unsafe { GetCurrentThreadId() }
}

/// Runs `action` with a handle to `thread`; `false` where the system gives none.
fn with_thread(thread: ThreadId, action: impl FnOnce(HANDLE) -> bool) -> bool {
    // SAFETY: the call has no pointer inputs.
    let handle = unsafe { OpenThread(THREAD_SET_INFORMATION, 0, thread) };
    if handle.is_null() {
        return false;
    }
    let changed = action(handle);
    // SAFETY: `handle` was opened above and is closed once.
    unsafe { CloseHandle(handle) };
    changed
}

/// Makes `processors` the CPU sets of `thread`, in place of the process default.
pub(super) fn place_thread(thread: ThreadId, processors: &[Processor]) -> bool {
    let ids: Vec<u32> = processors.iter().map(|processor| processor.id).collect();
    with_thread(thread, |handle| {
        // SAFETY: the handle is open; the call reads `ids.len()` IDs from the vector.
        unsafe { SetThreadSelectedCpuSets(handle, ids.as_ptr(), ids.len() as u32) != 0 }
    })
}

/// A thread's priority within the process.
pub(super) type ThreadPriority = i32;

/// The normal priority, which every thread starts with and a process may always return its own
/// threads to.
pub(super) fn permit_priority_restore() -> Option<ThreadPriority> {
    Some(THREAD_PRIORITY_NORMAL)
}

/// Returns `thread` to `priority`.
pub(super) fn restore_priority(thread: ThreadId, priority: ThreadPriority) {
    with_thread(thread, |handle| {
        // SAFETY: the handle is open.
        unsafe { SetThreadPriority(handle, priority) != 0 }
    });
}
