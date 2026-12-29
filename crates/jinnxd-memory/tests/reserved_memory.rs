#[cfg(target_arch = "x86_64")]
#[path = "support/fault_access.rs"]
mod fault_access;

use jinnxd_memory::{HostMemoryLayout, Protection, ReservedMemory};
use std::io::ErrorKind;

#[test]
fn sparse_commit_and_decommit_keep_address_and_neighbors() {
    let page = HostMemoryLayout::query().page_size;
    let mut memory = ReservedMemory::new(page * 5).unwrap();
    let base = memory.as_ptr();
    assert_eq!(memory.size(), page * 5);
    memory.commit(page, page * 3).unwrap();
    // Only committed bytes are accessed, sequentially, with no Rust references.
    unsafe {
        for offset in page..page * 4 {
            assert_eq!(base.add(offset).read(), 0);
            base.add(offset).write(73);
        }
    }
    memory.decommit(page * 2, page).unwrap();
    memory.decommit(page * 2, page).unwrap();
    memory.commit(page * 2, page).unwrap();
    memory.commit(0, page).unwrap();
    memory.commit(page * 4, page).unwrap();
    assert_eq!(memory.as_ptr(), base);
    unsafe {
        for offset in 0..page * 5 {
            let expected = if offset / page == 1 || offset / page == 3 {
                73
            } else {
                0
            };
            assert_eq!(base.add(offset).read(), expected, "offset {offset}");
        }
    }
    // Adjacent commits must form a wholly committed range for protection checks.
    memory.protect(0, page * 5, Protection::ReadOnly).unwrap();
    memory.protect(0, page * 5, Protection::ReadWrite).unwrap();
    memory.release().unwrap();
}

#[test]
fn protection_round_trip_preserves_data_and_commit_state() {
    let page = HostMemoryLayout::query().page_size;
    let mut memory = ReservedMemory::new(page * 3).unwrap();
    memory.commit(0, page * 3).unwrap();
    unsafe { memory.as_ptr().add(page).write(91) };
    memory.protect(page, page, Protection::None).unwrap();
    assert_eq!(
        memory.commit(page, page).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    memory.protect(page, page, Protection::ReadOnly).unwrap();
    assert_eq!(unsafe { memory.as_ptr().add(page).read() }, 91);
    memory.protect(page, page, Protection::ReadWrite).unwrap();
    unsafe { memory.as_ptr().add(page).write(17) };
    memory.decommit(0, page * 3).unwrap();
    assert_eq!(
        memory
            .protect(0, page, Protection::ReadOnly)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    memory.commit(0, page * 3).unwrap();
    assert_eq!(unsafe { memory.as_ptr().add(page).read() }, 0);
}

#[test]
fn invalid_transitions_do_not_change_live_pages() {
    let page = HostMemoryLayout::query().page_size;
    for size in [0, 1, usize::MAX, (isize::MAX as usize) + 1] {
        assert_eq!(
            ReservedMemory::new(size).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    let mut memory = ReservedMemory::new(page * 3).unwrap();
    memory.commit(page, page).unwrap();
    unsafe { memory.as_ptr().add(page).write(42) };
    for (offset, size) in [
        (0, 0),
        (1, page),
        (0, 1),
        (page * 3, page),
        (usize::MAX, page),
        (usize::MAX - (page - 1), page),
        (page, usize::MAX),
    ] {
        assert_eq!(
            memory.commit(offset, size).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            memory.decommit(offset, size).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            memory
                .protect(offset, size, Protection::None)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    for (offset, size) in [(page, page), (0, page * 2), (page, page * 2), (0, page * 3)] {
        assert_eq!(
            memory.commit(offset, size).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    for (offset, size) in [(0, page), (0, page * 2), (page, page * 2), (0, page * 3)] {
        assert_eq!(
            memory
                .protect(offset, size, Protection::None)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(unsafe { memory.as_ptr().add(page).read() }, 42);
    // Discard across holes as well as committed pages; neighbors stay usable.
    memory.decommit(0, page * 2).unwrap();
    memory.commit(0, page * 3).unwrap();
    assert_eq!(unsafe { memory.as_ptr().add(page).read() }, 0);
}

#[cfg(target_os = "linux")]
#[test]
fn decommitted_address_cannot_be_claimed_by_another_mapping() {
    use rustix::mm::{MapFlags, ProtFlags, mmap_anonymous, munmap};
    let page = HostMemoryLayout::query().page_size;
    let mut memory = ReservedMemory::new(page * 3).unwrap();
    memory.commit(0, page * 3).unwrap();
    memory.decommit(page, page).unwrap();
    for offset in [0, page, page * 2] {
        // FIXED_NOREPLACE cannot displace any existing mapping.
        let result = unsafe {
            mmap_anonymous(
                memory.as_ptr().add(offset).cast(),
                page,
                ProtFlags::empty(),
                MapFlags::PRIVATE | MapFlags::FIXED_NOREPLACE,
            )
        };
        if let Ok(ptr) = result {
            unsafe { munmap(ptr, page).unwrap() };
            panic!("reservation lost ownership at offset {offset}");
        }
        assert_eq!(result.unwrap_err(), rustix::io::Errno::EXIST);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn native_protections_and_release_are_enforced_in_subprocesses() {
    for case in [
        "reserved",
        "decommitted",
        "no-access",
        "read-only-write",
        "released",
        "dropped",
        "read-write",
        "read-only-read",
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "reservation_child", "--nocapture"])
            .env("JINNXD_RESERVATION_CHILD", case)
            .output()
            .unwrap();
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("reservation-ready"),
            "{case}: {output:?}"
        );
        if ["read-write", "read-only-read"].contains(&case) {
            assert!(output.status.success(), "{case}: {output:?}");
        } else {
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::process::ExitStatusExt;
                assert_eq!(output.status.signal(), Some(11), "{case}: {output:?}");
            }
            #[cfg(target_os = "windows")]
            assert_eq!(
                output.status.code().map(|code| code as u32),
                Some(0xc0000005),
                "{case}: {output:?}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn reservation_child() {
    use std::io::Write;
    let Ok(case) = std::env::var("JINNXD_RESERVATION_CHILD") else {
        return;
    };
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::{SEM_NOGPFAULTERRORBOX, SetErrorMode};
        // Keep deliberate access violations from opening a blocking OS dialog.
        unsafe { SetErrorMode(SEM_NOGPFAULTERRORBOX) };
    }
    let page = HostMemoryLayout::query().page_size;
    let mut memory = ReservedMemory::new(page).unwrap();
    let ptr = memory.as_ptr();
    if case != "reserved" {
        memory.commit(0, page).unwrap();
        unsafe { fault_access::write_byte(ptr as usize, 71) };
    }
    match case.as_str() {
        "decommitted" => memory.decommit(0, page).unwrap(),
        "no-access" => memory.protect(0, page, Protection::None).unwrap(),
        "read-only-write" | "read-only-read" => {
            memory.protect(0, page, Protection::ReadOnly).unwrap()
        }
        _ => {}
    }
    println!("reservation-ready");
    std::io::stdout().flush().unwrap();
    match case.as_str() {
        "released" => memory.release().unwrap(),
        "dropped" => drop(memory),
        _ => {}
    }
    // Deliberate faults use machine instructions in this disposable process.
    // Rust pointer reads/writes require valid memory even when volatile.
    unsafe {
        if case == "read-only-write" || case == "read-write" {
            fault_access::write_byte(ptr as usize, 93);
        }
        let value = fault_access::read_byte(ptr as usize);
        if case == "read-write" {
            assert_eq!(value, 93);
        } else if case == "read-only-read" {
            assert_eq!(value, 71);
        } else {
            panic!("inaccessible memory unexpectedly readable");
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires the host to permit locking one page; run explicitly for native failure recovery"]
fn failed_native_decommit_retains_ownership_and_can_be_retried() {
    use rustix::mm::{MapFlags, ProtFlags, mlock, mmap_anonymous, munlock};
    let page = HostMemoryLayout::query().page_size;
    let mut memory = ReservedMemory::new(page).unwrap();
    memory.commit(0, page).unwrap();
    let ptr = memory.as_ptr();
    // A locked private page makes MADV_DONTNEED fail after access is revoked.
    unsafe { mlock(ptr.cast(), page).unwrap() };
    let error = memory.decommit(0, page).unwrap_err();
    assert_eq!(error.raw_os_error(), Some(22));
    assert_eq!(memory.as_ptr(), ptr);
    assert_eq!(
        memory.commit(0, page).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let collision = unsafe {
        mmap_anonymous(
            ptr.cast(),
            page,
            ProtFlags::empty(),
            MapFlags::PRIVATE | MapFlags::FIXED_NOREPLACE,
        )
    };
    assert_eq!(collision.unwrap_err(), rustix::io::Errno::EXIST);
    unsafe { munlock(ptr.cast(), page).unwrap() };
    memory.decommit(0, page).unwrap();
    memory.commit(0, page).unwrap();
    assert_eq!(unsafe { ptr.read() }, 0);
    memory.release().unwrap();
}

#[test]
fn sparse_discard_at_boundaries_keeps_remaining_pages() {
    let page = HostMemoryLayout::query().page_size;
    let mut memory = ReservedMemory::new(page * 5).unwrap();
    for index in [0, 2, 4] {
        memory.commit(index * page, page).unwrap();
        unsafe { memory.as_ptr().add(index * page).write(64) };
    }
    memory.decommit(0, page * 4).unwrap();
    assert_eq!(unsafe { memory.as_ptr().add(page * 4).read() }, 64);
    memory.commit(0, page * 4).unwrap();
    unsafe { memory.as_ptr().add(page * 2).write(29) };
    // Trim both ends of the merged interval, leaving its middle committed.
    memory.decommit(0, page).unwrap();
    memory.decommit(page * 3, page * 2).unwrap();
    memory
        .protect(page, page * 2, Protection::ReadOnly)
        .unwrap();
    assert_eq!(unsafe { memory.as_ptr().add(page * 2).read() }, 29);
    memory.commit(0, page).unwrap();
    memory.commit(page * 3, page * 2).unwrap();
    memory.protect(0, page * 5, Protection::ReadWrite).unwrap();
    assert_eq!(unsafe { memory.as_ptr().add(page * 2).read() }, 29);
    assert_eq!(unsafe { memory.as_ptr().add(page * 4).read() }, 0);
}
