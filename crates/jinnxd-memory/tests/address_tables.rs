#[path = "support/fail_allocation.rs"]
mod fail_allocation;
#[global_allocator]
static ALLOCATOR: fail_allocation::Allocator = fail_allocation::Allocator;
use jinnxd_memory::{AddressTable, AddressTableLevel};
use std::sync::{Arc, atomic::Ordering};

#[test]
fn radix_tables_retain_stable_entries_and_lazy_fill() {
    let table = AddressTable::new(
        &[AddressTableLevel::new(12, 8), AddressTableLevel::new(2, 10)],
        17,
    )
    .unwrap();
    assert_eq!(table.get(0x1000).unwrap(), 17);
    let entry = table.entry(0x1000).unwrap();
    let pointer = entry as *const _;
    entry.store(31, Ordering::Release);
    for address in (0..(1 << 19)).step_by(4096) {
        table.entry(address).unwrap();
    }
    assert_eq!(pointer, table.entry(0x1000).unwrap() as *const _);
    assert_eq!(table.get(0x1000).unwrap(), 31);
    assert_eq!(table.get(0x1004).unwrap(), 17);
    table.set_fill(41);
    assert_eq!(table.get(0x1004).unwrap(), 17); // Existing leaves retain their initializer.
    assert_eq!(table.get((1 << 20) - 4).unwrap(), 41);
    assert_eq!(
        table.entry((1 << 20) - 4).unwrap().load(Ordering::Acquire),
        41
    );
    assert!(table.entry(3).is_err());
    assert!(table.entry(1 << 20).is_err());
    assert!(
        AddressTable::new(
            &[AddressTableLevel::new(1, 20), AddressTableLevel::new(2, 4)],
            0
        )
        .is_err()
    );
}

#[test]
fn arm_tables_keep_a64_word_and_a32_thumb_halfword_indexing() {
    let a64 = AddressTable::for_arm(true, 5).unwrap();
    let a32 = AddressTable::for_arm(false, 7).unwrap();
    assert!(a64.entry(2).is_err());
    a32.entry(2).unwrap().store(19, Ordering::Release);
    assert_eq!(a32.get(2).unwrap(), 19);
    assert_eq!(a32.get(0).unwrap(), 7);
    a64.entry((1 << 48) - 4)
        .unwrap()
        .store(23, Ordering::Release);
    assert_eq!(a64.get((1 << 48) - 4).unwrap(), 23);
    assert!(a64.get(1 << 48).is_err());
}

#[test]
fn atomic_native_entries_are_visible_between_threads() {
    let table = Arc::new(AddressTable::for_arm(true, 0).unwrap());
    let entry = table.entry(0x2000).unwrap();
    std::thread::scope(|scope| {
        let table = table.clone();
        scope.spawn(move || {
            for value in 1..=1000 {
                table.entry(0x2000).unwrap().store(value, Ordering::Release);
            }
        });
        for _ in 0..1000 {
            assert!(entry.load(Ordering::Acquire) <= 1000);
        }
    });
    assert_eq!(entry.load(Ordering::Acquire), 1000);
}

#[test]
fn failed_native_table_allocation_keeps_values_and_retries() {
    let table = AddressTable::for_arm(true, 11).unwrap();
    table.entry(0).unwrap().store(37, Ordering::Release);
    fail_allocation::fail_next();
    assert!(table.entry(1 << 31).is_err());
    assert_eq!(table.get(0).unwrap(), 37);
    assert_eq!(table.get(1 << 31).unwrap(), 11);
    table.entry(1 << 31).unwrap().store(59, Ordering::Release);
    assert_eq!(table.get(1 << 31).unwrap(), 59);
}

#[test]
fn native_radix_traversal_observes_the_published_leaf_value() {
    let table = AddressTable::for_arm(false, 7).unwrap();
    let address = 0x5_1234_567a;
    table
        .entry(address)
        .unwrap()
        .store(0xabcdef, Ordering::Release);
    let mut page = table.as_ptr();
    for (depth, level) in table.levels().iter().enumerate() {
        let index = ((address & level.mask()) >> level.shift) as usize;
        // SAFETY: table lives throughout traversal and publishes immutable pages
        // using atomic pointers; address was validated when storing the leaf.
        let value = unsafe { &*page.add(index) }.load(Ordering::Acquire);
        if depth + 1 == table.levels().len() {
            assert_eq!(value, 0xabcdef);
        } else {
            assert_ne!(value, 0);
            page = value as usize as *const _;
        }
    }
}
