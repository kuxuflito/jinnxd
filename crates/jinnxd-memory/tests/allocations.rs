#[path = "support/fail_allocation.rs"]
mod fail_allocation;
#[global_allocator]
static ALLOCATOR: fail_allocation::Allocator = fail_allocation::Allocator;
use jinnxd_memory::{BackingPool, FixedMemory, HostMemoryLayout, Protection};

#[test]
fn mapped_aliases_prevent_reuse_until_last_mapping_retires() {
    let p = HostMemoryLayout::query().page_size;
    let pool = BackingPool::new(4 * p).unwrap();
    let allocation = pool.allocate(p, p).unwrap();
    let offset = allocation.offset();
    let alias = allocation.clone();
    let mut memory = FixedMemory::new(2 * p).unwrap();
    memory
        .map_allocation(0, &allocation, 0, p, Protection::ReadWrite)
        .unwrap();
    memory
        .map_allocation(p, &allocation, 0, p, Protection::ReadWrite)
        .unwrap();
    unsafe {
        memory.as_ptr().write(43);
        assert_eq!(memory.as_ptr().add(p).read(), 43);
    }
    drop(allocation);
    drop(alias);
    let next = pool.allocate(p, p).unwrap();
    assert_ne!(next.offset(), offset);
    memory.unmap(0, p).unwrap();
    let third = pool.allocate(p, p).unwrap();
    assert_ne!(third.offset(), offset);
    memory.unmap(p, p).unwrap();
    let reused = pool.allocate(p, p).unwrap();
    assert_eq!(reused.offset(), offset);
    memory
        .map_allocation(0, &reused, 0, p, Protection::ReadWrite)
        .unwrap();
    unsafe { assert_eq!(memory.as_ptr().read(), 43) };
    drop(pool);
    drop(next);
    drop(third);
    drop(reused);
    unsafe { assert_eq!(memory.as_ptr().read(), 43) };
}

#[test]
fn split_ranges_keep_ownership_and_check_alignment() {
    let p = HostMemoryLayout::query().page_size;
    let pool = BackingPool::new(4 * p).unwrap();
    let allocation = pool.allocate(3 * p, p).unwrap();
    let (left, right) = allocation.split(p).unwrap();
    assert_eq!((left.offset(), left.size()), (0, p));
    assert_eq!((right.offset(), right.size()), (p, 2 * p));
    drop(left);
    let reused = pool.allocate(p, p).unwrap();
    assert_eq!(reused.offset(), 0);
    let alias = right.clone();
    let (right, _) = right.split(p).unwrap_err();
    drop(alias);
    let (first, second) = right.split(p).unwrap();
    assert_eq!((first.offset(), second.offset()), (p, 2 * p));
    let tail = pool.allocate(p, p).unwrap();
    assert_eq!(tail.offset(), 3 * p);
    assert!(pool.allocate(0, p).is_err());
    assert!(pool.allocate(p, 0).is_err());
    assert!(pool.allocate(p, 3).is_err());
    assert!(pool.allocate(usize::MAX, p).is_err());
}

#[test]
fn pool_allocations_are_distinct_under_concurrent_use_and_drop() {
    use std::sync::Barrier;
    let p = HostMemoryLayout::query().page_size;
    let pool = BackingPool::new(8 * p).unwrap();
    let barrier = Barrier::new(8);
    std::thread::scope(|scope| {
        let handles = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    let allocation = pool.allocate(p, p).unwrap();
                    barrier.wait();
                    allocation
                })
            })
            .collect::<Vec<_>>();
        let allocations = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect::<Vec<_>>();
        for (index, first) in allocations.iter().enumerate() {
            for second in &allocations[index + 1..] {
                assert!(!first.shares_storage_with(second) || first.offset() != second.offset());
            }
        }
    });
    assert_eq!(pool.retained_bytes(), 0);
}

#[test]
fn allocation_and_split_failures_preserve_leased_ranges() {
    let p = HostMemoryLayout::query().page_size;
    let pool = BackingPool::new(4 * p).unwrap();
    let allocation = pool.allocate(2 * p, p).unwrap();
    fail_allocation::fail_next();
    assert!(pool.allocate(p, p).is_err());
    assert_eq!(allocation.offset(), 0);
    assert_eq!(pool.retained_bytes(), 4 * p);
    fail_allocation::fail_next();
    let (allocation, _) = allocation.split(p).unwrap_err();
    assert_eq!(allocation.size(), 2 * p);
    let next = pool.allocate(p, p).unwrap();
    assert_eq!(next.offset(), 2 * p);
    drop(allocation);
    let reused = pool.allocate(2 * p, p).unwrap();
    assert_eq!(reused.offset(), 0);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "support/reject_syscall.rs"]
mod reject_syscall;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn failed_native_view_cleanup_keeps_allocation_lease_retained() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "allocation_cleanup_child", "--nocapture"])
        .env("JINNXD_ALLOCATION_CLEANUP", "1")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn allocation_cleanup_child() {
    if std::env::var_os("JINNXD_ALLOCATION_CLEANUP").is_none() {
        return;
    }
    let p = HostMemoryLayout::query().page_size;
    let pool = BackingPool::new(4 * p).unwrap();
    let allocation = pool.allocate(p, p).unwrap();
    let mut memory = FixedMemory::new(p).unwrap();
    memory
        .map_allocation(0, &allocation, 0, p, Protection::ReadWrite)
        .unwrap();
    let pointer = memory.as_ptr();
    unsafe { pointer.write(31) };
    drop(allocation);
    reject_syscall::install(11, false);
    drop(memory); // munmap fails: mapping and lease must leak together.
    let next = pool.allocate(p, p).unwrap();
    assert_eq!(next.offset(), p);
    unsafe { assert_eq!(pointer.read(), 31) };
}
