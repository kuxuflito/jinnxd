use jinnxd_memory as memory_api;
#[path = "support/native_bytes.rs"]
mod native_bytes;
#[path = "support/native_mapping.rs"]
mod native_mapping;
#[path = "support/native_memory.rs"]
mod native_memory;
use native_memory::NativeMemory;
#[path = "../../jinnxd-memory/tests/support/region_queries.rs"]
mod region_queries;
use region_queries::RegionQueries;
#[cfg(target_os = "linux")]
#[path = "support/reject_syscall.rs"]
mod reject_syscall;

use jinnxd_memory::{
    GuestMemory, GuestMemoryError, HostMemoryLayout, MemoryTracker, RegionHandle, ReservedMemory,
};
use std::{
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

/// A guest address space, its tracker and the native registration of both.
type Mapped = (
    Arc<Mutex<jinnxd_memory::GuestAddressSpace>>,
    MemoryTracker,
    NativeMemory,
);

fn mapped(pages: usize) -> Mapped {
    try_mapped(pages).unwrap()
}

/// Maps `pages` host pages and registers them for native access; the registration fails when
/// the native fault registry has no room for it.
fn try_mapped(pages: usize) -> Result<Mapped, GuestMemoryError> {
    let page = HostMemoryLayout::query().page_size;
    let backing = jinnxd_memory::GuestBacking::new(page * pages).unwrap();
    let mut space = native_memory::space(backing, page * pages).unwrap();
    space.map(0, 0, (page * pages) as u64).unwrap();
    let owner = Arc::new(Mutex::new(space));
    let tracker = MemoryTracker::new(0, (page * pages) as u64).unwrap();
    tracker.notify_map(0, tracker.size()).unwrap();
    // SAFETY: the fixture retains both production views until native accesses retire.
    let mapping = unsafe { NativeMemory::register(tracker.clone(), owner.clone()) }?;
    Ok((owner, tracker, mapping))
}

#[test]
fn controlled_faults_and_registry_lifetimes() {
    for mode in [
        "dirty",
        "readback",
        "concurrent",
        "capacity",
        "reuse",
        "unrelated",
        "replacement",
        #[cfg(target_os = "linux")]
        "chain-mask",
        #[cfg(target_os = "linux")]
        "chain-nodefer",
        #[cfg(target_os = "linux")]
        "ignored-async",
        "shared-split",
        "coarse",
        "readers",
        "resource-source",
    ] {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "fault_child", "--nocapture"])
            .env("JINNXD_TRACK_FAULT", mode)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{mode}: {:?}\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn fault_child() {
    let Ok(mode) = std::env::var("JINNXD_TRACK_FAULT") else {
        return;
    };
    match mode.as_str() {
        "dirty" => dirty(),
        "readback" => readback(),
        "callback-failure" => callback_failure(),
        "concurrent" => concurrent(),
        "capacity" => capacity(),
        "reuse" => reuse(),
        "unrelated" => unrelated(),
        "replacement" => replacement(),
        "coarse" => coarse(),
        "readers" => readers(),
        "resource-source" => resource_source(),
        #[cfg(target_os = "linux")]
        "protect-failure" => protect_failure(),
        #[cfg(target_os = "linux")]
        "chain-mask" => chain_mask(false),
        #[cfg(target_os = "linux")]
        "chain-nodefer" => chain_mask(true),
        #[cfg(target_os = "linux")]
        "ignored-async" => ignored_async(),
        "shared-split" => shared_split(),
        #[cfg(target_os = "linux")]
        "default" => default_fault(false),
        #[cfg(target_os = "linux")]
        "reset" => default_fault(true),
        _ => panic!("unknown child mode"),
    }
}

fn dirty() {
    let (_owner, tracker, mapping) = mapped(2);
    let first = tracker
        .begin_granular_tracking(
            0,
            tracker.size(),
            Vec::new(),
            tracker.size() / 2,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    let second = tracker
        .begin_granular_tracking(
            0,
            tracker.size(),
            Vec::new(),
            tracker.size() / 2,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    first.modified_ranges().unwrap();
    second.modified_ranges().unwrap();
    let notifications = Arc::new(AtomicUsize::new(0));
    let notification: jinnxd_memory::DirtySignal = std::sync::Arc::new({
        let notifications = notifications.clone();
        move || {
            notifications.fetch_add(1, Ordering::SeqCst);
        }
    });
    for handle in first.handles() {
        handle.register_dirty_event(notification.clone());
    }
    #[cfg(target_os = "linux")]
    unsafe {
        *libc::__errno_location() = 77;
    }
    #[cfg(target_os = "windows")]
    unsafe {
        windows_sys::Win32::Foundation::SetLastError(77);
    }
    // SAFETY: the retained registration resolves tracking on this thread without a byte borrow.
    unsafe {
        mapping.write_native_byte(19, 73).unwrap();
    }
    #[cfg(target_os = "linux")]
    assert_eq!(unsafe { *libc::__errno_location() }, 77);
    #[cfg(target_os = "windows")]
    assert_eq!(
        unsafe { windows_sys::Win32::Foundation::GetLastError() },
        77
    );
    assert_eq!(notifications.load(Ordering::SeqCst), 1);
    // SAFETY: the retained registered byte contains the completed store and has no competing
    // writer.
    assert_eq!(unsafe { mapping.read_native_byte(19).unwrap() }, 73);
    first.modified_ranges().unwrap();
    assert_eq!(second.modified_ranges().unwrap().len(), 1);
    assert!(first.modified_ranges().unwrap().is_empty());
    // SAFETY: the retained registration resolves this reprotected byte without a Rust byte borrow.
    unsafe {
        mapping.write_native_byte(19, 91).unwrap();
    }
    assert_eq!(notifications.load(Ordering::SeqCst), 2);
    assert_eq!(first.modified_ranges().unwrap().len(), 1);
}

fn readback() {
    let page = HostMemoryLayout::query().page_size;
    let (owner, tracker, mapping) = mapped(1);
    let backing = owner
        .lock()
        .unwrap()
        .resolve_contiguous(0, page as u64)
        .unwrap()
        .backing()
        .clone();
    let first = tracker
        .begin_tracking(0, page as u64, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let second = tracker
        .begin_tracking(0, page as u64, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    first
        .register_action(Some(Arc::new({
            let calls = calls.clone();
            move |_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
                // SAFETY: this callback retains the writable mirror alias;
                // the faulting primary view has no Rust guest-byte reference.
                backing.write(11, &[87]).unwrap();
            }
        })))
        .unwrap();
    second.reprotect(false).unwrap();
    // SAFETY: the faulting primary alias and writable callback alias are owned
    // for the complete access; tracking runs without a guest-byte borrow.
    assert_eq!(unsafe { mapping.read_native_byte(11).unwrap() }, 87);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    // SAFETY: same retained alias; the completed action must stay consumed.
    assert_eq!(unsafe { mapping.read_native_byte(11).unwrap() }, 87);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

fn callback_failure() {
    let (_owner, tracker, mapping) = mapped(1);
    let handle = tracker
        .begin_tracking(0, tracker.size(), 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle
        .register_action(Some(std::sync::Arc::new(|_, _| {
            panic!("deliberate native callback failure")
        })))
        .unwrap();
    eprintln!("native callback failure reaches the fatal chain");
    // SAFETY: the child retains this reservation and deliberately faults its armed page.
    unsafe { mapping.read_native_byte(0) }.unwrap();
    panic!("native callback failure returned");
}

fn concurrent() {
    let (_owner, tracker, mapping) = mapped(1);
    let mapping = Arc::new(mapping);
    let handle = tracker
        .begin_tracking(0, tracker.size(), 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    let start = Arc::new(std::sync::Barrier::new(9));
    std::thread::scope(|scope| {
        for byte in 0..8u64 {
            let mapping = mapping.clone();
            let start = start.clone();
            scope.spawn(move || {
                start.wait();
                // Each thread exclusively owns a distinct byte, including aliases.
                for value in 0..100u8 {
                    // SAFETY: each thread owns a distinct byte in the retained native registration.
                    unsafe {
                        mapping.write_native_byte(byte, value).unwrap();
                    }
                }
            });
        }
        start.wait();
        for _ in 0..80 {
            handle.modified_ranges().unwrap();
        }
    });
    for byte in 0..8 {
        // SAFETY: all byte writers are joined and the registration retains their shared backing.
        assert_eq!(unsafe { mapping.read_native_byte(byte).unwrap() }, 99);
    }
}

/// More native registrations than the fault registry holds; how many it holds depends on how
/// many fault ranges a registration takes on the host.
const REGISTRATIONS_BEYOND_CAPACITY: usize = 64;

fn capacity() {
    let mut mappings = Vec::new();
    while let Ok(mapping) = try_mapped(1) {
        mappings.push(mapping);
        assert!(
            mappings.len() < REGISTRATIONS_BEYOND_CAPACITY,
            "the native fault registry refuses no registration"
        );
    }
    assert!(!mappings.is_empty());
    let page = HostMemoryLayout::query().page_size;
    let mut space =
        native_memory::space(jinnxd_memory::GuestBacking::new(page).unwrap(), page).unwrap();
    space.map(0, 0, page as u64).unwrap();
    let owner = Arc::new(Mutex::new(space));
    let tracker = MemoryTracker::new(0, page as u64).unwrap();
    tracker.notify_map(0, page as u64).unwrap();
    // SAFETY: the supplied owner retains the full guarded views even when registration fails.
    assert!(unsafe { NativeMemory::register(tracker.clone(), owner.clone()) }.is_err());
    mappings.pop();
    // SAFETY: the retained owner covers both guarded views throughout this registration.
    let mapping = unsafe { NativeMemory::register(tracker.clone(), owner.clone()) }.unwrap();
    // SAFETY: the retained owner remains live; rejecting duplicate registration changes no view.
    assert!(unsafe { NativeMemory::register(tracker.clone(), owner.clone()) }.is_err());
    let weak = Arc::downgrade(&owner);
    drop(owner);
    assert!(weak.upgrade().is_some());
    drop(mapping);
    assert!(weak.upgrade().is_none());
}

fn reuse() {
    let (_other_owner, other_tracker, other) = mapped(1);
    let other = Arc::new(other);
    let handle = Arc::new(
        other_tracker
            .begin_tracking(0, other_tracker.size(), 0, jinnxd_memory::RegionFlags::NONE)
            .unwrap(),
    );
    std::thread::scope(|scope| {
        let other = other.clone();
        let handle = handle.clone();
        scope.spawn(move || {
            for _ in 0..300 {
                handle.modified_ranges().unwrap();
                // SAFETY: this worker owns the byte and the registration outlives its tracking
                // callbacks.
                unsafe {
                    other.write_native_byte(7, 81).unwrap();
                }
            }
        });
        let page = HostMemoryLayout::query().page_size;
        let mut space =
            native_memory::space(jinnxd_memory::GuestBacking::new(page).unwrap(), page).unwrap();
        space.map(0, 0, page as u64).unwrap();
        let owner = Arc::new(Mutex::new(space));
        let base = owner.lock().unwrap().base_view().unwrap();
        for _ in 0..200 {
            let tracker = MemoryTracker::new(0, page as u64).unwrap();
            tracker.notify_map(0, page as u64).unwrap();
            let handle: RegionHandle = tracker
                .begin_tracking(0, page as u64, 0, jinnxd_memory::RegionFlags::NONE)
                .unwrap();
            // SAFETY: the owner retains both views through each complete registration lifetime.
            let mapping = unsafe { NativeMemory::register(tracker, owner.clone()) }.unwrap();
            handle.modified_ranges().unwrap();
            // SAFETY: the registration resolves tracking while this worker exclusively owns the
            // byte.
            unsafe {
                mapping.write_native_byte(9, 52).unwrap();
            }
            handle
                .register_action(Some(std::sync::Arc::new(|_, _| {
                    panic!("deliberate native callback failure")
                })))
                .unwrap();
            drop(handle);
            drop(mapping);
            assert_eq!(unsafe { base.add(9).read() }, 52);
        }
    });
}

#[cfg(target_os = "linux")]
fn unrelated() {
    unsafe extern "C" fn previous(_: i32, _: *mut libc::siginfo_t, _: *mut libc::c_void) {
        unsafe { libc::_exit(0) };
    }
    let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
    action.sa_sigaction = previous as *const () as usize;
    action.sa_flags = libc::SA_SIGINFO;
    assert_eq!(
        unsafe { libc::sigaction(libc::SIGSEGV, &action, std::ptr::null_mut()) },
        0
    );
    let (_owner, _tracker, _mapping) = mapped(1);
    let mut hole = ReservedMemory::new(HostMemoryLayout::query().page_size).unwrap();
    let pointer = hole.as_ptr();
    // This Rust volatile load has an unrelated PC and must reach the old handler.
    unsafe {
        pointer.read_volatile();
    }
    hole.commit(0, HostMemoryLayout::query().page_size).unwrap();
    panic!("unrelated fault was swallowed");
}

#[cfg(target_os = "linux")]
fn replacement() {
    let (_owner, _tracker, mapping) = mapped(1);
    let mut replacement: libc::sigaction = unsafe { std::mem::zeroed() };
    replacement.sa_sigaction = libc::SIG_IGN;
    assert_eq!(
        unsafe { libc::sigaction(libc::SIGSEGV, &replacement, std::ptr::null_mut()) },
        0
    );
    drop(mapping);
    let mut current: libc::sigaction = unsafe { std::mem::zeroed() };
    assert_eq!(
        unsafe { libc::sigaction(libc::SIGSEGV, std::ptr::null(), &mut current) },
        0
    );
    assert_eq!(current.sa_sigaction, libc::SIG_IGN);
}

#[cfg(target_os = "windows")]
fn unrelated() {
    use windows_sys::Win32::System::{
        Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS},
        Threading::ExitProcess,
    };
    unsafe extern "system" fn previous(_: *mut EXCEPTION_POINTERS) -> i32 {
        unsafe { ExitProcess(0) };
    }
    assert!(!unsafe { AddVectoredExceptionHandler(0, Some(previous)) }.is_null());
    let (_owner, _tracker, _mapping) = mapped(1);
    let hole = ReservedMemory::new(HostMemoryLayout::query().page_size).unwrap();
    unsafe {
        hole.as_ptr().read_volatile();
    }
    panic!("unrelated fault was swallowed");
}
#[cfg(target_os = "windows")]
fn replacement() {
    use windows_sys::Win32::System::{
        Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS},
        Threading::ExitProcess,
    };
    unsafe extern "system" fn later(_: *mut EXCEPTION_POINTERS) -> i32 {
        unsafe { ExitProcess(0) };
    }
    let (_owner, _tracker, mapping) = mapped(1);
    assert!(!unsafe { AddVectoredExceptionHandler(0, Some(later)) }.is_null());
    drop(mapping);
    let hole = ReservedMemory::new(HostMemoryLayout::query().page_size).unwrap();
    unsafe {
        hole.as_ptr().read_volatile();
    }
    panic!("later VEH handler was removed");
}

#[cfg(target_os = "linux")]
fn protect_failure() {
    let (_owner, tracker, mapping) = mapped(1);
    let handle = tracker
        .begin_tracking(0, tracker.size(), 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    reject_syscall::install(libc::SYS_mprotect as u32, false);
    eprintln!("native protection failure reaches the fatal chain");
    // SAFETY: the child retains the reservation; the denied reprotection must fail fatally.
    unsafe { mapping.write_native_byte(7, 19) }.unwrap();
    panic!("native protection failure returned");
}

#[cfg(target_os = "linux")]
fn chain_mask(nodefer: bool) {
    unsafe extern "C" fn previous(_: i32) {
        let mut mask: libc::sigset_t = unsafe { std::mem::zeroed() };
        unsafe { libc::sigprocmask(libc::SIG_SETMASK, std::ptr::null(), &mut mask) };
        let blocked = unsafe { libc::sigismember(&mask, libc::SIGSEGV) } != 0;
        // SAFETY: this signal-probe child exits directly without unwinding the interrupted frame.
        unsafe { libc::_exit(if blocked { 0 } else { 91 }) };
    }
    let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
    action.sa_sigaction = previous as *const () as usize;
    if nodefer {
        action.sa_flags = libc::SA_NODEFER;
    }
    assert_eq!(
        unsafe { libc::sigaction(libc::SIGSEGV, &action, std::ptr::null_mut()) },
        0
    );
    let (_owner, _tracker, _mapping) = mapped(1);
    unsafe {
        libc::raise(libc::SIGSEGV);
    }
    panic!("prior legacy handler was not called");
}

#[cfg(target_os = "linux")]
fn default_fault(reset: bool) {
    unsafe extern "C" fn once(_: i32) {}
    if reset {
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_sigaction = once as *const () as usize;
        action.sa_flags = libc::SA_RESETHAND;
        assert_eq!(
            unsafe { libc::sigaction(libc::SIGSEGV, &action, std::ptr::null_mut()) },
            0
        );
    }
    let (_owner, _tracker, _mapping) = mapped(1);
    if reset {
        assert_eq!(unsafe { libc::raise(libc::SIGSEGV) }, 0);
    }
    let hole = ReservedMemory::new(HostMemoryLayout::query().page_size).unwrap();
    unsafe {
        hole.as_ptr().read_volatile();
    }
    panic!("default signal was swallowed");
}

#[cfg(target_os = "linux")]
#[test]
fn default_and_reset_handler_delivery_preserve_signal_status() {
    use std::os::unix::process::ExitStatusExt;
    for mode in ["default", "reset"] {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "fault_child", "--nocapture"])
            .env("JINNXD_TRACK_FAULT", mode)
            .output()
            .unwrap();
        assert_eq!(output.status.signal(), Some(libc::SIGSEGV), "{mode}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn native_callback_and_protection_failures_reach_fatal_chain() {
    use std::os::unix::process::ExitStatusExt;
    for (mode, marker) in [
        (
            "callback-failure",
            "native callback failure reaches the fatal chain",
        ),
        (
            "protect-failure",
            "native protection failure reaches the fatal chain",
        ),
    ] {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "fault_child", "--nocapture"])
            .env("JINNXD_TRACK_FAULT", mode)
            .output()
            .unwrap();
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(marker),
            "{mode}: missing trigger marker"
        );
        assert_eq!(
            output.status.signal(),
            Some(libc::SIGSEGV),
            "{mode}: {:?}",
            output.status
        );
    }
}

fn coarse() {
    let (_owner, tracker, mapping) = mapped(1);
    let handle = tracker
        .begin_tracking(100, 50, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    handle
        .register_action(Some(std::sync::Arc::new({
            let count = count.clone();
            move |event_address, event_size| {
                let event = jinnxd_memory::MemoryRange::new(event_address, event_size);
                assert_eq!((event.address, event.size), (100, 50));
                count.fetch_add(1, Ordering::SeqCst);
            }
        })))
        .unwrap();
    // SAFETY: the retained native mapping covers this byte and synchronously runs its action.
    assert_eq!(unsafe { mapping.read_native_byte(1).unwrap() }, 0);
    // SAFETY: the same retained coarse tracking region admits this second mapped byte.
    assert_eq!(unsafe { mapping.read_native_byte(149).unwrap() }, 0);
    assert_eq!(count.load(Ordering::SeqCst), 1);
}

fn readers() {
    let page = HostMemoryLayout::query().page_size;
    let (owner, tracker, mapping) = mapped(1);
    let backing = owner
        .lock()
        .unwrap()
        .resolve_contiguous(0, page as u64)
        .unwrap()
        .backing()
        .clone();
    let mapping = Arc::new(mapping);
    let handle = tracker
        .begin_tracking(0, page as u64, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    handle
        .register_action(Some(std::sync::Arc::new({
            let count = count.clone();
            move |_, _| {
                count.fetch_add(1, Ordering::SeqCst);
                (backing.write(0, &[91])).expect("fixture readback failed");
            }
        })))
        .unwrap();
    let start = Arc::new(std::sync::Barrier::new(9));
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let mapping = mapping.clone();
            let start = start.clone();
            scope.spawn(move || {
                start.wait();
                // SAFETY: the shared registration and backing outlive this read; callbacks write
                // through a separate alias.
                assert_eq!(unsafe { mapping.read_native_byte(0).unwrap() }, 91);
            });
        }
        start.wait();
    });
    assert_eq!(count.load(Ordering::SeqCst), 1);
}

fn resource_source() {
    let page = HostMemoryLayout::query().page_size as u64;
    let (owner, tracker, mapping) = mapped(3);
    let backing = owner
        .lock()
        .unwrap()
        .resolve_contiguous(0, 3 * page)
        .unwrap()
        .backing()
        .clone();
    let handles = tracker
        .begin_granular_tracking(
            0,
            3 * page,
            Vec::new(),
            page,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    handles.modified_ranges().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let registration = handles
        .resource_registration(
            Arc::new({
                let calls = calls.clone();
                move |address, size| {
                    let base = 0x30 + calls.fetch_add(1, Ordering::Relaxed) as u8;
                    for index in address / page..(address + size).div_ceil(page) {
                        backing.write(index * page, &[base + index as u8])?;
                    }
                    Ok(())
                }
            }),
            Arc::new(|_, _| false),
            None,
        )
        .unwrap();
    registration.mark_modified(0, 3 * page).unwrap();
    registration.publish().unwrap();
    // SAFETY: the retained native mapping resolves this source's page faults.
    assert_eq!(unsafe { mapping.read_native_byte(page).unwrap() }, 0x31);
    // SAFETY: the source flushed this neighbour and keeps its writes tracked.
    unsafe { mapping.write_native_byte(2 * page + 1, 9).unwrap() };
    assert_eq!(
        handles.modified_ranges().unwrap(),
        [jinnxd_memory::MemoryRange::new(2 * page, page)]
    );
    registration.mark_modified(page, 1).unwrap();
    registration.publish().unwrap();
    // SAFETY: publication rearms the consumed page in the same retained mapping.
    assert_eq!(unsafe { mapping.read_native_byte(page).unwrap() }, 0x32);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[cfg(target_os = "linux")]
fn ignored_async() {
    let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
    action.sa_sigaction = libc::SIG_IGN;
    assert_eq!(
        unsafe { libc::sigaction(libc::SIGSEGV, &action, std::ptr::null_mut()) },
        0
    );
    let (_owner, tracker, mapping) = mapped(1);
    assert_eq!(unsafe { libc::raise(libc::SIGSEGV) }, 0);
    let handle = tracker
        .begin_tracking(0, tracker.size(), 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    handle.modified_ranges().unwrap();
    // SAFETY: this retained registered byte resolves tracking on the child thread.
    unsafe {
        mapping.write_native_byte(3, 19).unwrap();
    }
    // SAFETY: the native writer has completed and the registration retains this byte.
    assert_eq!(unsafe { mapping.read_native_byte(3).unwrap() }, 19);
}

fn shared_split() {
    use jinnxd_memory::GuestBacking;
    let page = HostMemoryLayout::query().page_size;
    let backing = GuestBacking::new(3 * page).unwrap();
    backing.write(11, &[33]).unwrap();
    backing.write((2 * page + 11) as u64, &[71]).unwrap();
    let mut native = native_memory::space(backing.clone(), 3 * page).unwrap();
    // One shared view spans both survivors and the page that will be retired.
    native.map(0, 0, (3 * page) as u64).unwrap();
    let owner = Arc::new(Mutex::new(native));
    let retained_owner = Arc::downgrade(&owner);
    let tracker = MemoryTracker::new(0, (3 * page) as u64).unwrap();
    tracker.notify_map(0, (3 * page) as u64).unwrap();
    let mapping = Arc::new(
        // SAFETY: this fixture retains the owner without replacing its storage;
        // mapping transitions use the registration until all native views retire.
        unsafe { NativeMemory::register(tracker.clone(), owner.clone()) }.unwrap(),
    );
    let survivor = tracker
        .begin_tracking(
            (2 * page) as u64,
            page as u64,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    survivor.modified_ranges().unwrap();
    let notifications = Arc::new(AtomicUsize::new(0));
    survivor.register_dirty_event(std::sync::Arc::new({
        let notifications = notifications.clone();
        move || {
            notifications.fetch_add(1, Ordering::SeqCst);
        }
    }));
    mapping
        .change_mapping(page as u64, page as u64, false, |native| {
            native.unmap(page as u64, page as u64)
        })
        .unwrap();
    assert_eq!(mirror_byte(&mapping, 11).unwrap(), 33);
    assert!(matches!(
        mirror_byte(&mapping, page as u64),
        Err(GuestMemoryError::Unmapped { .. })
    ));
    assert!(matches!(
        mapping.write(page as u64, &[99]),
        Err(GuestMemoryError::Unmapped { .. })
    ));
    // Windows split/remap must reapply the still-armed survivor protection.
    // A native write must fault, notify, and become dirty after the split.
    // SAFETY: the retained mapping owns the survivor and this is its only writer.
    unsafe { mapping.write_native_byte((2 * page + 11) as u64, 79) }.unwrap();
    assert_eq!(notifications.load(Ordering::SeqCst), 1);
    assert_eq!(
        survivor.modified_ranges().unwrap()[0].address,
        (2 * page) as u64
    );
    // SAFETY: the same retained survivor remains mapped after rearming.
    unsafe { mapping.write_native_byte((2 * page + 11) as u64, 83) }.unwrap();
    assert_eq!(notifications.load(Ordering::SeqCst), 2);
    let mut byte = [0];
    backing.read((2 * page + 11) as u64, &mut byte).unwrap();
    assert_eq!(byte, [83]);
    drop(owner);
    assert!(retained_owner.upgrade().is_some());
    assert_eq!(mirror_byte(&mapping, (2 * page + 11) as u64).unwrap(), 83);
    drop(mapping);
    assert!(retained_owner.upgrade().is_none());
    backing.read((2 * page + 11) as u64, &mut byte).unwrap();
    assert_eq!(byte, [83]);
}

#[test]
fn tracking_and_restore_span_views_and_placeholder_holes() {
    let page = HostMemoryLayout::query().page_size;
    let backing = memory_api::GuestBacking::new(3 * page).unwrap();
    let mut native = native_memory::space(backing.clone(), 4 * page).unwrap();
    // Map two adjacent views (0..page, page..2*page), leave a placeholder hole
    // (2*page..3*page), and map a third view (3*page..4*page).
    native.map(0, 0, page as u64).unwrap();
    native.map(page as u64, page as u64, page as u64).unwrap();
    native
        .map((3 * page) as u64, (2 * page) as u64, page as u64)
        .unwrap();
    let owner = Arc::new(Mutex::new(native));
    let tracker = MemoryTracker::new(0, (4 * page) as u64).unwrap();
    tracker.notify_map(0, (2 * page) as u64).unwrap();
    tracker.notify_map((3 * page) as u64, page as u64).unwrap();
    let mapping = Arc::new(
        // SAFETY: this fixture retains the owner until the registration retires.
        unsafe { NativeMemory::register(tracker.clone(), owner.clone()) }.unwrap(),
    );
    let region = tracker
        .begin_granular_tracking(
            0,
            (4 * page) as u64,
            Vec::new(),
            page as u64,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    // Arming spans two adjacent views, a placeholder hole, and a third view.
    let _ = region.modified_ranges().unwrap();
    // SAFETY: each write targets a mapped page retained by `mapping`.
    unsafe {
        mapping.write_native_byte(7, 41).unwrap();
        mapping.write_native_byte((page + 7) as u64, 42).unwrap();
        mapping
            .write_native_byte((3 * page + 7) as u64, 43)
            .unwrap();
    }
    let modified = region.modified_ranges().unwrap();
    assert_eq!(
        modified,
        [
            jinnxd_memory::MemoryRange::new(0, (2 * page) as u64),
            jinnxd_memory::MemoryRange::new((3 * page) as u64, page as u64),
        ]
    );
    // Dropping restores protection over the two-view mapped run without panicking.
    drop(region);
    drop(mapping);
    let mut bytes = [0; 3];
    backing.read(7, &mut bytes[0..1]).unwrap();
    backing.read((page + 7) as u64, &mut bytes[1..2]).unwrap();
    backing
        .read((2 * page + 7) as u64, &mut bytes[2..3])
        .unwrap();
    assert_eq!(bytes, [41, 42, 43]);
}

fn mirror_byte(memory: &NativeMemory, address: u64) -> Result<u8, GuestMemoryError> {
    let mut output = [0];
    memory.read(address, &mut output)?;
    Ok(output[0])
}
