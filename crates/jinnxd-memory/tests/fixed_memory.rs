#[cfg(target_arch = "x86_64")]
#[path = "support/fault_access.rs"]
mod fault_access;

use jinnxd_memory::{Access, FixedMemory, HostMemoryLayout, Protection, SharedMemory};
use std::io::{ErrorKind, Write};

#[test]
fn aliases_survive_backing_owners_and_partial_replacement() {
    let p = HostMemoryLayout::query().page_size;
    let backing = SharedMemory::new(p * 6).unwrap();
    let other = SharedMemory::new(p * 2).unwrap();
    let alias = backing.map(0, p * 6, Access::ReadWrite).unwrap();
    let other_alias = other.map(0, p * 2, Access::ReadWrite).unwrap();
    let mut memory = FixedMemory::new(p * 5).unwrap();
    let base = memory.as_ptr();
    assert_eq!(memory.size(), p * 5);
    // Page offsets must work on Windows, including offsets below 64 KiB.
    memory
        .map(0, &backing, p, p * 5, Protection::ReadWrite)
        .unwrap();
    unsafe {
        for i in 0..6 {
            alias.write(i * p, &[i as u8 + 10]).unwrap();
        }
        other_alias.write(0, &[91]).unwrap();
        other_alias.write(p, &[92]).unwrap();
    }
    memory
        .map(p * 2, &other, 0, p * 2, Protection::ReadOnly)
        .unwrap();
    drop(backing);
    drop(other);
    assert_eq!(memory.as_ptr(), base);
    for (i, expected) in [11, 12, 91, 92, 15].into_iter().enumerate() {
        assert_eq!(unsafe { base.add(i * p).read() }, expected);
    }
    unsafe {
        base.write(71);
    }
    let mut byte = [0];
    unsafe {
        alias.read(p, &mut byte).unwrap();
    }
    assert_eq!(byte, [71]);
    memory.unmap(p, p * 3).unwrap();
    assert_eq!(unsafe { base.read() }, 71);
    assert_eq!(unsafe { base.add(p * 4).read() }, 15);
    assert_reserved(base, p * 5);
    drop(alias);
    drop(other_alias);
    // The remaining fixed views must retain their own backing owners.
    assert_eq!(unsafe { base.add(p * 4).read() }, 15);
    memory.release().unwrap();
}

#[test]
fn partial_unmaps_and_protection_round_trips_preserve_neighbors() {
    let p = HostMemoryLayout::query().page_size;
    let backing = SharedMemory::new(p * 7).unwrap();
    let mut memory = FixedMemory::new(p * 7).unwrap();
    let base = memory.as_ptr();
    for _ in 0..16 {
        memory.map(0, &backing, 0, p * 7, Protection::None).unwrap();
        memory.protect(0, p * 7, Protection::ReadOnly).unwrap();
        memory
            .map(0, &backing, 0, p * 7, Protection::ReadWrite)
            .unwrap();
        unsafe {
            for i in 0..7 {
                base.add(i * p).write(20 + i as u8);
            }
        }
        memory.protect(p, p * 2, Protection::ReadOnly).unwrap();
        memory.protect(p * 4, p * 2, Protection::None).unwrap();
        memory.unmap(p * 3, p).unwrap();
        memory.unmap(0, p).unwrap();
        memory.unmap(p * 6, p).unwrap();
        memory.protect(p * 4, p * 2, Protection::ReadWrite).unwrap();
        assert_eq!(unsafe { base.add(p).read() }, 21);
        assert_eq!(unsafe { base.add(p * 5).read() }, 25);
        memory.unmap(p * 2, p * 3).unwrap();
        assert_eq!(unsafe { base.add(p).read() }, 21);
        assert_eq!(unsafe { base.add(p * 5).read() }, 25);
        memory.reset().unwrap();
        assert!(!memory.is_poisoned());
        assert_eq!(base, memory.as_ptr());
        assert_reserved(base, p * 7);
    }
}

#[test]
fn invalid_ranges_and_holes_leave_live_mapping_unchanged() {
    let p = HostMemoryLayout::query().page_size;
    let backing = SharedMemory::new(p * 3).unwrap();
    for size in [0, 1, usize::MAX, (isize::MAX as usize) + 1] {
        assert_eq!(
            FixedMemory::new(size).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    let mut memory = FixedMemory::new(p * 3).unwrap();
    memory
        .map(p, &backing, p, p, Protection::ReadWrite)
        .unwrap();
    unsafe {
        memory.as_ptr().add(p).write(53);
    }
    for (offset, size) in [
        (0, 0),
        (1, p),
        (0, 1),
        (p * 3, p),
        (usize::MAX - (p - 1), p),
    ] {
        assert_eq!(
            memory
                .map(offset, &backing, 0, size, Protection::ReadWrite)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            memory.unmap(offset, size).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            memory
                .protect(offset, size, Protection::ReadOnly)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    for offset in [1, p * 3, usize::MAX - (p - 1)] {
        assert_eq!(
            memory
                .map(p, &backing, offset, p, Protection::ReadWrite)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        memory
            .protect(0, p * 3, Protection::ReadOnly)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert!(!memory.is_poisoned());
    assert_eq!(unsafe { memory.as_ptr().add(p).read() }, 53);
}

fn assert_reserved(ptr: *mut u8, size: usize) {
    #[cfg(target_os = "linux")]
    {
        use rustix::mm::{MapFlags, ProtFlags, mmap_anonymous};
        let p = HostMemoryLayout::query().page_size;
        for offset in (0..size).step_by(p) {
            assert_eq!(
                unsafe {
                    mmap_anonymous(
                        ptr.add(offset).cast(),
                        p,
                        ProtFlags::empty(),
                        MapFlags::PRIVATE | MapFlags::FIXED_NOREPLACE,
                    )
                }
                .unwrap_err(),
                rustix::io::Errno::EXIST
            );
        }
    }
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::Memory::{
            MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        let mut offset = 0;
        while offset < size {
            let mut info = std::mem::MaybeUninit::<MEMORY_BASIC_INFORMATION>::uninit();
            assert_ne!(
                unsafe {
                    VirtualQuery(
                        ptr.add(offset).cast(),
                        info.as_mut_ptr(),
                        std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                    )
                },
                0
            );
            let info = unsafe { info.assume_init() };
            assert_ne!(info.State, MEM_FREE);
            offset = info.BaseAddress as usize + info.RegionSize - ptr as usize;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn fixed_faults_and_success_controls() {
    for case in [
        "reserved",
        "unmapped",
        "no-access",
        "read-only-write",
        "neighbor-read-only",
        "neighbor-no-access",
        "mapped-no-access",
        "released",
        "dropped",
        "read-write",
        "read-only-read",
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "fixed_fault_child", "--nocapture"])
            .env("JINNXD_FIXED_FAULT", case)
            .output()
            .unwrap();
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("fixed-ready"),
            "{case}: {output:?}"
        );
        if matches!(case, "read-write" | "read-only-read") {
            assert!(output.status.success(), "{case}: {output:?}");
        } else {
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::process::ExitStatusExt;
                assert_eq!(output.status.signal(), Some(11), "{case}: {output:?}");
            }
            #[cfg(target_os = "windows")]
            assert_eq!(
                output.status.code(),
                Some(0xc0000005_u32 as i32),
                "{case}: {output:?}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn fixed_fault_child() {
    let Ok(case) = std::env::var("JINNXD_FIXED_FAULT") else {
        return;
    };
    #[cfg(target_os = "windows")]
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::SetErrorMode(
            windows_sys::Win32::System::Diagnostics::Debug::SEM_NOGPFAULTERRORBOX,
        );
    }
    let p = HostMemoryLayout::query().page_size;
    let backing = SharedMemory::new(p * 3).unwrap();
    let mut memory = FixedMemory::new(p * 3).unwrap();
    let ptr = memory.as_ptr();
    if case != "reserved" {
        memory
            .map(0, &backing, 0, p * 3, Protection::ReadWrite)
            .unwrap();
        unsafe {
            fault_access::write_byte(ptr as usize, 71);
        }
    }
    match case.as_str() {
        "unmapped" => memory.unmap(0, p).unwrap(),
        "no-access" => memory.protect(0, p, Protection::None).unwrap(),
        "read-only-read" | "read-only-write" => memory.protect(0, p, Protection::ReadOnly).unwrap(),
        "mapped-no-access" => memory.map(0, &backing, 0, p * 3, Protection::None).unwrap(),
        "neighbor-no-access" => {
            memory.protect(0, p * 3, Protection::None).unwrap();
            memory.unmap(p, p).unwrap();
        }
        "neighbor-read-only" => {
            memory.protect(0, p * 3, Protection::ReadOnly).unwrap();
            memory.unmap(p, p).unwrap();
        }
        _ => {}
    }
    println!("fixed-ready");
    std::io::stdout().flush().unwrap();
    match case.as_str() {
        "released" => memory.release().unwrap(),
        "dropped" => drop(memory),
        _ => {}
    }
    unsafe {
        if matches!(
            case.as_str(),
            "read-write" | "read-only-write" | "neighbor-read-only"
        ) {
            fault_access::write_byte(ptr as usize, 93);
        }
        let value = fault_access::read_byte(ptr as usize);
        match case.as_str() {
            "read-write" => assert_eq!(value, 93),
            "read-only-read" => assert_eq!(value, 71),
            _ => panic!("inaccessible memory unexpectedly accessible"),
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "support/reject_syscall.rs"]
mod reject_syscall;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn native_failure_policies_run_in_isolated_children() {
    use std::os::unix::process::ExitStatusExt;
    for case in ["map", "unmap", "protect", "release", "resources"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "native_failure_child", "--nocapture"])
            .env("JINNXD_FIXED_NATIVE", case)
            .output()
            .unwrap();
        if matches!(case, "map" | "unmap") {
            assert_eq!(output.status.signal(), Some(6), "{case}: {output:?}");
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("fatal MAP_FIXED"),
                "{case}: {output:?}"
            );
        } else {
            assert!(output.status.success(), "{case}: {output:?}");
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn native_failure_child() {
    let Ok(case) = std::env::var("JINNXD_FIXED_NATIVE") else {
        return;
    };
    let p = HostMemoryLayout::query().page_size;
    if case == "resources" {
        let count = || std::fs::read_dir("/proc/self/fd").unwrap().count();
        let before = count();
        for iteration in 0..32 {
            let backing = SharedMemory::new(p * 3).unwrap();
            let mut memory = FixedMemory::new(p * 3).unwrap();
            let address = memory.as_ptr() as usize;
            memory
                .map(0, &backing, 0, p * 3, Protection::ReadWrite)
                .unwrap();
            drop(backing);
            memory.unmap(p, p).unwrap();
            if iteration % 2 == 0 {
                memory.release().unwrap();
            } else {
                drop(memory);
            }
            // A competing mapping now succeeds: release left no reserved subset.
            use rustix::mm::{MapFlags, ProtFlags, mmap_anonymous, munmap};
            let ptr = unsafe {
                mmap_anonymous(
                    address as *mut _,
                    p * 3,
                    ProtFlags::empty(),
                    MapFlags::PRIVATE | MapFlags::FIXED_NOREPLACE,
                )
            }
            .unwrap();
            assert_eq!(ptr as usize, address);
            unsafe {
                munmap(ptr, p * 3).unwrap();
            }
        }
        assert_eq!(count(), before);
        return;
    }
    let backing = SharedMemory::new(p * 3).unwrap();
    let mut memory = FixedMemory::new(p * 3).unwrap();
    memory
        .map(0, &backing, 0, p * 3, Protection::ReadWrite)
        .unwrap();
    unsafe {
        memory.as_ptr().write(61);
    }
    if case == "release" {
        reject_syscall::install(11, false);
        let (mut returned, error) = memory.release().unwrap_err();
        assert_eq!(error.raw_os_error(), Some(12));
        assert!(returned.is_poisoned());
        assert_reserved(returned.as_ptr(), p * 3);
        returned.reset().unwrap();
        assert!(!returned.is_poisoned());
        let address = returned.as_ptr();
        drop(returned); // Cleanup is also rejected; the reservation must leak safely.
        assert_reserved(address, p * 3);
    } else if case == "protect" {
        reject_syscall::install(10, false);
        assert_eq!(
            memory
                .protect(p, p, Protection::ReadOnly)
                .unwrap_err()
                .raw_os_error(),
            Some(12)
        );
        assert!(memory.is_poisoned());
        assert_reserved(memory.as_ptr(), p * 3);
        assert!(memory.map(0, &backing, 0, p, Protection::ReadOnly).is_err());
        assert!(memory.unmap(p, p).is_err());
        assert!(memory.protect(0, p, Protection::ReadWrite).is_err());
        let base = memory.as_ptr();
        memory.reset().unwrap();
        assert!(!memory.is_poisoned());
        assert_eq!(base, memory.as_ptr());
        assert_reserved(base, p * 3);
        memory
            .map(0, &backing, 0, p * 3, Protection::ReadOnly)
            .unwrap();
        assert_eq!(unsafe { base.read() }, 61);
        memory.release().unwrap();
    } else {
        reject_syscall::install(9, true);
        if case == "map" {
            let _ = memory.map(p, &backing, 0, p, Protection::ReadOnly);
        } else {
            let _ = memory.unmap(p, p);
        }
        panic!("failed fixed replacement returned to caller");
    }
}
