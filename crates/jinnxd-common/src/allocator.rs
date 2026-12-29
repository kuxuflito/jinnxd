//! Settings and requests for the host's C allocator, which Rust code and the
//! graphics driver both use. Only glibc takes them.
//!
//! glibc keeps memory in arenas, each behind one lock. A thread allocates from
//! the arena it was given, and arenas keep freed memory for later allocations.

/// More arenas than the process has threads.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const MAXIMUM_ARENAS: std::ffi::c_int = 1024;

/// The free memory at the end of an arena above which glibc returns it.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod trim_threshold {
    use std::ffi::c_int;
    /// While a game stops: glibc's initial value.
    pub(super) const STOPPING: c_int = 128 << 10;
    /// At other times: the most glibc raises the value to by itself.
    pub(super) const PLAYING: c_int = 64 << 20;
}
/// The size from which an allocation is a mapping of its own: the most glibc
/// raises the value to by itself.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const MAPPING_THRESHOLD: std::ffi::c_int = 32 << 20;

/// Gives every thread that allocates an arena of its own. By default glibc
/// makes eight arenas per processor and lets further threads share them. A
/// game can run more threads than that, and a shader compile that shares the
/// arena of a thread with a frame deadline makes that thread wait.
///
/// The arena of a thread that ended goes to a later thread, with the freed
/// memory it keeps. A limit set in the environment is overridden. A refused
/// change keeps the default. Call it while the process has one thread.
#[cfg_attr(
    all(target_os = "linux", target_env = "gnu"),
    expect(unsafe_code, reason = "the allocator parameter call")
)]
pub fn give_every_thread_an_arena() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: mallopt takes plain integers. glibc reads the limit without a
    // lock when a thread gets its arena; the caller is the only thread.
    unsafe {
        libc::mallopt(libc::M_ARENA_MAX, MAXIMUM_ARENAS);
    }
}

/// Lets the arenas return the free memory at their end as a stopping game frees
/// its data, until [`keep_freed_memory`]. [`trim_allocator`] returns that memory
/// for the main arena only, so it would otherwise stay with every game played.
/// During play it stays with the arenas, because returning it makes later
/// allocations slower.
pub fn return_memory_as_it_is_freed() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    set_parameter(libc::M_TRIM_THRESHOLD, trim_threshold::STOPPING);
}

/// Ends [`return_memory_as_it_is_freed`].
pub fn keep_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // Setting a threshold ends its adaptation, so both get their final value.
        set_parameter(libc::M_TRIM_THRESHOLD, trim_threshold::PLAYING);
        set_parameter(libc::M_MMAP_THRESHOLD, MAPPING_THRESHOLD);
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[expect(unsafe_code, reason = "the allocator parameter call")]
fn set_parameter(parameter: std::ffi::c_int, value: std::ffi::c_int) {
    // SAFETY: mallopt takes plain integers and changes its aligned parameter
    // word under the main arena's lock. Other threads read the word without
    // it; either value is valid for them.
    unsafe {
        libc::mallopt(parameter, value);
    }
}

/// Drops `value`, which holds much memory, and returns that memory to the
/// system. The caller's thread is one that nothing waits for, as for
/// [`trim_allocator`].
pub fn drop_to_system<T>(value: T) {
    /// Restores the setting also when the drop panics.
    struct Returning;
    impl Drop for Returning {
        fn drop(&mut self) {
            keep_freed_memory();
        }
    }
    return_memory_as_it_is_freed();
    let returning = Returning;
    drop(value);
    drop(returning);
    trim_allocator();
}

/// Returns most of the freed memory in the arenas to the system. A thread that
/// allocates from an arena waits while that arena is trimmed, and the whole
/// walk takes long, so call it on a thread that nothing waits for, after
/// freeing much memory.
#[cfg_attr(
    all(target_os = "linux", target_env = "gnu"),
    expect(unsafe_code, reason = "the allocator trim call")
)]
pub fn trim_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: malloc_trim takes a plain integer, may run beside allocations of
    // other threads and changes only memory that is free.
    unsafe {
        libc::malloc_trim(0);
    }
}
