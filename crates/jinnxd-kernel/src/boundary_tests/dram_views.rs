use super::common;
use crate::{MemoryPools, MemoryRegion, MemoryRegionConfig, Permission};
use common::loaded_in_pool;
use jinnxd_memory::GuestMemory;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

fn pools() -> Arc<MemoryPools> {
    MemoryPools::new(std::array::from_fn(|index| MemoryRegionConfig {
        address: 0x90000000 + index as u64 * 0x10000000,
        size: 0x4000000,
    }))
    .unwrap()
}

fn read(memory: &crate::RetainedProcessMemory, address: u64, size: usize) -> Vec<u8> {
    let mut bytes = vec![0; size];
    memory.read_mapped(address, &mut bytes).unwrap();
    bytes
}

/// Coverage of every kind of alias the kernel creates over one DRAM object,
/// written in one view and read in another. Separate pool backings passed it
/// too, so it guards the views rather than reproducing a defect.
#[test]
fn dram_aliases_are_coherent_across_process_and_physical_views() {
    let pools = pools();
    let first = loaded_in_pool(pools.clone());
    let second = loaded_in_pool(pools.clone());
    let (a, b) = (first.retained_owner(), second.retained_owner());
    a.set_heap_capacity(0x10000);
    let heap = a.set_heap_size(0x3000).unwrap();

    // MapMemory: a stack alias of the first heap page in the same process.
    let stack = first.layout().stack.start + 0x10000;
    a.map_memory(stack, heap, 0x1000).unwrap();
    a.write(stack + 8, b"alias").unwrap();
    assert_eq!(read(&a, heap + 8, 5), b"alias");

    // Transfer memory: the second heap page mapped into the other process.
    let transfer =
        crate::TransferMemory::new(a.clone(), heap + 0x1000, 0x1000, Permission::None).unwrap();
    let received = second.layout().stack.start + 0x10000;
    transfer
        .map(&b, received, 0x1000, Permission::None)
        .unwrap();
    b.write(received, b"transfer").unwrap();
    assert_eq!(read(&a, heap + 0x1000, 8), b"transfer");

    // Shared memory in both processes, written by one, by the other and
    // through the physical view, as HID writes its shared memory.
    let pages = pools.allocate(MemoryRegion::SystemNonSecure, 1).unwrap();
    let shared =
        crate::SharedMemory::new(pages.clone(), 1, Permission::ReadWrite, Permission::Read);
    let in_first = first.layout().stack.start + 0x20000;
    let in_second = second.layout().stack.start + 0x20000;
    shared
        .map(&a, in_first, 0x1000, 1, Permission::ReadWrite)
        .unwrap();
    shared
        .map(&b, in_second, 0x1000, 2, Permission::Read)
        .unwrap();
    a.write(in_first, b"shared").unwrap();
    assert_eq!(read(&b, in_second, 6), b"shared");
    pages.write(0x100, b"ring").unwrap();
    assert_eq!(read(&a, in_first + 0x100, 4), b"ring");
    assert_eq!(read(&b, in_second + 0x100, 4), b"ring");

    // Code memory: a writable alias and an executable mapping of the third
    // heap page, as a guest JIT writes code and then runs it.
    let code = Arc::new(crate::CodeMemory::new(a.clone(), heap + 0x2000, 0x1000).unwrap());
    let writable = first.layout().stack.start + 0x30000;
    let executable = writable + 0x10000;
    code.map(&a, writable, 0x1000, Permission::None).unwrap();
    code.map_to_owner(executable, 0x1000, Permission::ReadExecute)
        .unwrap();
    a.write(writable + 4, &0xd503201fu32.to_le_bytes()).unwrap();
    assert_eq!(a.fetch_word(executable + 4).unwrap(), 0xd503201f);

    code.unmap(&a, writable, 0x1000).unwrap();
    code.unmap_from_owner(executable, 0x1000).unwrap();
    crate::release_raw(code, &crate::RetirementContext::native()).unwrap();
    shared.unmap(&b, in_second, 0x1000).unwrap();
    shared.unmap(&a, in_first, 0x1000).unwrap();
    transfer.unmap(&b, received, 0x1000).unwrap();
    a.unmap_memory(stack, heap, 0x1000).unwrap();
}

#[test]
fn heap_growth_zero_fills_reused_pages() {
    const SIZE: u64 = 0x200000;
    let pools = pools();
    let process = loaded_in_pool(pools);
    let owner = process.retained_owner();
    owner.set_heap_capacity(SIZE);
    let frames = |heap| {
        let pages = owner.resolve_pages(heap, SIZE).unwrap();
        (0..SIZE)
            .step_by(0x1000)
            .map(|offset| pages.physical_address(offset))
            .collect::<Vec<_>>()
    };
    let heap = owner.set_heap_size(SIZE).unwrap();
    let dirtied = frames(heap);
    owner.write(heap, &vec![0xa5; SIZE as usize]).unwrap();
    owner.set_heap_size(0).unwrap();
    // The pool hands out its lowest free blocks, so a regrow of the same size
    // gets the same pages back; the grow fills each physical run once.
    owner.set_heap_size(SIZE).unwrap();
    assert_eq!(frames(heap), dirtied);
    assert!(
        read(&owner, heap, SIZE as usize)
            .iter()
            .all(|byte| *byte == 0)
    );
}

/// Coverage only: no lock exists for a bulk copy to wait on. It checks that
/// racing physical copies and CPU reads stay coherent.
#[test]
fn physical_bulk_copies_run_beside_checked_reads() {
    const SIZE: u64 = 0x400000;
    let pools = pools();
    let process = loaded_in_pool(pools);
    let owner = process.retained_owner();
    owner.set_heap_capacity(SIZE);
    let heap = owner.set_heap_size(SIZE).unwrap();
    let pages = owner.resolve_pages(heap, SIZE).unwrap();
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for value in 1..=8u8 {
                pages.write(0, &vec![value; SIZE as usize]).unwrap();
            }
            done.store(true, Ordering::Release);
        });
        // A CPU view holds the process memory guard, as a running lease does.
        let view = owner.cpu_view();
        let mut position = 0;
        while !done.load(Ordering::Acquire) {
            let mut bytes = [0; 64];
            view.read(heap + position, &mut bytes).unwrap();
            assert!(bytes.iter().all(|byte| *byte <= 8));
            position = (position + 0x1040) % (SIZE - 64);
        }
    });
    assert!(
        read(&owner, heap, SIZE as usize)
            .iter()
            .all(|byte| *byte == 8)
    );
}

/// Process creation reserves the base view and mirror; without the address
/// space for them it fails and leaves the pools as they were.
#[cfg(target_os = "linux")]
#[test]
fn process_creation_fails_cleanly_if_view_reservation_fails() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "boundary_tests::dram_views::reservation_failure_child",
            "--nocapture",
        ])
        .env("JINNXD_RESERVATION_FAILURE", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{:?}\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(target_os = "linux")]
#[test]
#[expect(
    unsafe_code,
    reason = "the child process bounds its address space through setrlimit"
)]
fn reservation_failure_child() {
    if std::env::var_os("JINNXD_RESERVATION_FAILURE").is_none() {
        return;
    }
    let pools = pools();
    let failing = common::input();
    let working = common::input();
    let free = pools.region_info(0).unwrap().free_pages;
    // These processes use 36 address bits: their two views need 128 GiB.
    let statm = std::fs::read_to_string("/proc/self/statm").unwrap();
    let pages: u64 = statm.split_whitespace().next().unwrap().parse().unwrap();
    let limit = pages * 0x1000 + (16 << 30);
    let set = |limit: u64| {
        let value = libc::rlimit {
            rlim_cur: limit,
            rlim_max: libc::RLIM_INFINITY,
        };
        // SAFETY: valid resource and initialized limit structure.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_AS, &value) }, 0);
    };
    set(limit);
    let result = failing.create_address_space(Some(pools.clone()));
    set(libc::RLIM_INFINITY);
    assert!(matches!(
        result,
        Err(crate::PreparationError::Memory(
            jinnxd_memory::GuestMemoryError::Host(_)
        ))
    ));
    assert_eq!(pools.region_info(0).unwrap().free_pages, free);
    working.create_address_space(Some(pools)).unwrap();
}
