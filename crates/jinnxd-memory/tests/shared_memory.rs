#[cfg(target_arch = "x86_64")]
#[path = "support/fault_access.rs"]
mod fault_access;

use jinnxd_memory::{Access, HostMemoryLayout, SharedMemory};
use std::io::ErrorKind;

#[test]
fn offset_views_share_zero_initialized_storage_after_owner_drop() {
    let unit = HostMemoryLayout::query().mapping_alignment;
    let memory = SharedMemory::new(unit * 3).unwrap();
    let whole = memory.map(0, unit * 3, Access::ReadWrite).unwrap();
    let middle = memory.map(unit, unit, Access::ReadWrite).unwrap();
    let reader = memory.map(unit, unit, Access::ReadOnly).unwrap();
    drop(memory);
    let mut bytes = [99; 4];
    // These aliases are accessed sequentially; stack buffers cannot overlap them.
    unsafe {
        reader.read(17, &mut bytes).unwrap();
        assert_eq!(bytes, [0; 4]);
        whole.write(unit + 17, &[1, 2, 3, 4]).unwrap();
        reader.read(17, &mut bytes).unwrap();
        assert_eq!(bytes, [1, 2, 3, 4]);
        middle.write(17, &[9, 8, 7, 6]).unwrap();
        whole.read(unit + 17, &mut bytes).unwrap();
        assert_eq!(bytes, [9, 8, 7, 6]);
    }
    drop(whole);
    middle.unmap().unwrap();
    // The last read-only view retains backing after both writable views disappear.
    unsafe { reader.read(17, &mut bytes).unwrap() };
    assert_eq!(bytes, [9, 8, 7, 6]);
}

#[test]
fn page_sized_views_use_mapping_alignment_only_for_offsets() {
    let layout = HostMemoryLayout::query();
    let page = SharedMemory::new(layout.page_size).unwrap();
    let page_view = page.map(0, layout.page_size, Access::ReadWrite).unwrap();
    let backing = SharedMemory::new(layout.mapping_alignment + layout.page_size).unwrap();
    let offset_view = backing
        .map(
            layout.mapping_alignment,
            layout.page_size,
            Access::ReadWrite,
        )
        .unwrap();
    let mut byte = [0];
    // Sequential access to independent allocations; stack buffers do not alias.
    unsafe {
        page_view.write(layout.page_size - 1, &[17]).unwrap();
        page_view.read(layout.page_size - 1, &mut byte).unwrap();
        assert_eq!(byte, [17]);
        offset_view.write(layout.page_size - 1, &[29]).unwrap();
        offset_view.read(layout.page_size - 1, &mut byte).unwrap();
        assert_eq!(byte, [29]);
    }
    if layout.mapping_alignment != layout.page_size {
        assert_eq!(
            backing
                .map(layout.page_size, layout.page_size, Access::ReadWrite)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
}

#[test]
fn invalid_ranges_and_permissions_leave_storage_unchanged() {
    let layout = HostMemoryLayout::query();
    let unit = layout.mapping_alignment;
    for size in [0, 1, usize::MAX, (isize::MAX as usize) + 1] {
        assert_eq!(
            SharedMemory::new(size).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    let memory = SharedMemory::new(unit * 2).unwrap();
    for (offset, size) in [
        (0, 0),
        (1, unit),
        (0, 1),
        (unit * 2, unit),
        (usize::MAX, unit),
        (unit, usize::MAX),
    ] {
        assert_eq!(
            memory
                .map(offset, size, Access::ReadWrite)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    let writer = memory.map(0, unit, Access::ReadWrite).unwrap();
    let reader = memory.map(0, unit, Access::ReadOnly).unwrap();
    assert_eq!(
        reader.as_mut_ptr().unwrap_err().kind(),
        ErrorKind::PermissionDenied
    );
    let mut bytes = [0; 2];
    unsafe {
        writer.write(unit - 2, &[5, 6]).unwrap();
        for offset in [unit - 1, unit + 1, usize::MAX] {
            assert_eq!(
                writer.write(offset, &[7, 8]).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
            assert_eq!(
                reader.read(offset, &mut bytes).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            reader.write(0, &[9]).unwrap_err().kind(),
            ErrorKind::PermissionDenied
        );
        writer.write(unit, &[]).unwrap();
        reader.read(unit, &mut []).unwrap();
        reader.read(unit - 2, &mut bytes).unwrap();
    }
    assert_eq!(bytes, [5, 6]);
}

#[test]
fn repeated_unmap_preserves_other_views_and_backing() {
    let unit = HostMemoryLayout::query().mapping_alignment;
    let memory = SharedMemory::new(unit).unwrap();
    let survivor = memory.map(0, unit, Access::ReadOnly).unwrap();
    for value in 0..128 {
        let view = memory.map(0, unit, Access::ReadWrite).unwrap();
        unsafe { view.write(0, &[value]).unwrap() };
        view.unmap().unwrap();
        let mut byte = [0];
        unsafe { survivor.read(0, &mut byte).unwrap() };
        assert_eq!(byte, [value]);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn protection_faults_are_enforced_in_subprocesses() {
    use std::process::Command;
    for case in [
        "read-only",
        "unmapped",
        "dropped",
        "read-write",
        "read-only-read",
    ] {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "fault_child", "--nocapture"])
            .env("JINNXD_MEMORY_FAULT", case)
            .output()
            .unwrap();
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("mapping-ready"),
            "child failed before fault: {output:?}"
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
                output.status.code(),
                Some(0xc0000005u32 as i32),
                "{case}: {output:?}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn fault_child() {
    use std::io::Write;
    let Ok(case) = std::env::var("JINNXD_MEMORY_FAULT") else {
        return;
    };
    #[cfg(target_os = "windows")]
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::SetErrorMode(
            windows_sys::Win32::System::Diagnostics::Debug::SEM_NOGPFAULTERRORBOX,
        );
    }
    let unit = HostMemoryLayout::query().mapping_alignment;
    let memory = if case == "uncommitted" {
        SharedMemory::reserve(unit).unwrap()
    } else {
        SharedMemory::new(unit).unwrap()
    };
    let access = if case == "read-write" {
        Access::ReadWrite
    } else {
        Access::ReadOnly
    };
    let view = memory.map(0, unit, access).unwrap();
    let ptr = view.as_ptr();
    println!("mapping-ready");
    std::io::stdout().flush().unwrap();
    match case.as_str() {
        "unmapped" => view.unmap().unwrap(),
        "dropped" => drop(view),
        "read-only" | "read-write" | "read-only-read" | "uncommitted" => {}
        _ => panic!("unknown fault case"),
    }
    // Isolate machine-level faults without performing invalid Rust accesses.
    unsafe {
        if case == "read-only" || case == "read-write" {
            fault_access::write_byte(ptr as usize, 42);
        }
        let value = fault_access::read_byte(ptr as usize);
        if case == "read-write" {
            assert_eq!(value, 42);
        } else if case == "read-only-read" {
            assert_eq!(value, 0);
        } else {
            panic!("protected access unexpectedly succeeded");
        }
    }
}

#[test]
fn reserved_shared_commitment_is_zeroed_shared_and_idempotent() {
    let p = HostMemoryLayout::query().page_size;
    let backing = SharedMemory::reserve(3 * p).unwrap();
    let first = backing.map(0, 3 * p, Access::ReadWrite).unwrap();
    let second = backing.map(0, 3 * p, Access::ReadWrite).unwrap();
    backing.commit(p, p).unwrap();
    let mut output = [0xff; 16];
    unsafe { first.read(p, &mut output).unwrap() };
    assert_eq!(output, [0; 16]);
    unsafe { first.write(p, &[47; 16]).unwrap() };
    backing.commit(p, p).unwrap();
    unsafe { second.read(p, &mut output).unwrap() };
    assert_eq!(output, [47; 16]);
    assert!(backing.commit(1, p).is_err());
    assert!(backing.commit(0, 0).is_err());
    assert!(backing.commit(3 * p, p).is_err());
    backing.commit(0, p).unwrap();
    unsafe { second.write(0, &[71]).unwrap() };
    drop(backing);
    unsafe { first.read(0, &mut output[..1]).unwrap() };
    assert_eq!(output[0], 71);
}

#[cfg(target_os = "windows")]
#[test]
fn reserved_shared_uncommitted_pages_fault_before_commitment() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "fault_child", "--nocapture"])
        .env("JINNXD_MEMORY_FAULT", "uncommitted")
        .output()
        .unwrap();
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("mapping-ready"),
        "{output:?}"
    );
    assert_eq!(
        output.status.code(),
        Some(0xc0000005u32 as i32),
        "{output:?}"
    );
}

#[test]
fn concurrent_shared_commitment_preserves_existing_alias_data() {
    let p = HostMemoryLayout::query().page_size;
    let backing = SharedMemory::reserve(4 * p).unwrap();
    let view = backing.map(0, 4 * p, Access::ReadWrite).unwrap();
    backing.commit(0, p).unwrap();
    unsafe { view.write(0, &[97]).unwrap() };
    std::thread::scope(|scope| {
        for page in 0..4 {
            let backing = backing.clone();
            scope.spawn(move || {
                for _ in 0..4 {
                    backing.commit(page * p, p).unwrap();
                }
            });
        }
    });
    let mut byte = [0];
    unsafe { view.read(0, &mut byte).unwrap() };
    assert_eq!(byte, [97]);
    for page in 1..4 {
        unsafe { view.read(page * p, &mut byte).unwrap() };
        assert_eq!(byte, [0]);
    }
}

#[test]
fn commitment_crosses_alignment_and_reaches_final_page() {
    let layout = HostMemoryLayout::query();
    let p = layout.page_size;
    let unit = layout.mapping_alignment;
    let size = 2 * unit + p;
    let backing = SharedMemory::reserve(size).unwrap();
    let view = backing.map(0, size, Access::ReadWrite).unwrap();
    let mut offsets = vec![0, unit - p, unit, unit + p, size - p];
    offsets.sort_unstable();
    offsets.dedup();
    for offset in offsets {
        backing.commit(offset, p).unwrap();
        let mut output = [255];
        unsafe { view.read(offset, &mut output).unwrap() };
        assert_eq!(output, [0]);
        unsafe { view.write(offset, &[73]).unwrap() };
        backing.commit(offset, p).unwrap();
        unsafe { view.read(offset, &mut output).unwrap() };
        assert_eq!(output, [73]);
    }
    // This two-page commit spans the allocation-granularity boundary and must
    // retain both pages' data. The final page needs no rounded-up section size.
    backing.commit(unit - p, 2 * p).unwrap();
    for offset in [unit - p, unit, size - p] {
        let mut output = [0];
        unsafe { view.read(offset, &mut output).unwrap() };
        assert_eq!(output, [73]);
    }
}
