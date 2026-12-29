use jinnxd_memory::{EMPTY, INVALID_ADDRESS, MemoryRange, PAGE_BITS, PAGE_MASK, PAGE_SIZE};

#[test]
fn adjacency_intersection_and_wrapped_ranges() {
    let first = MemoryRange::new(0x1000, 0x1000);
    let adjacent = MemoryRange::new(0x2000, 0x1000);
    let intersection = MemoryRange::new(0x1fff, 0x1000);
    assert!(!first.overlaps(adjacent));
    assert!(!adjacent.overlaps(first));
    assert!(first.overlaps(intersection));
    assert!(intersection.overlaps(first));
    let wrapped = MemoryRange::new(u64::MAX - 1, 4);
    assert_eq!(wrapped.end_address(), 2);
    for other in [first, wrapped, MemoryRange::new(0, u64::MAX)] {
        assert!(!wrapped.overlaps(other));
        assert!(!other.overlaps(wrapped));
    }
}

#[test]
fn zero_size_preserves_the_reference_predicate() {
    let containing = MemoryRange::new(10, 10);
    let interior = MemoryRange::new(15, 0);
    assert!(interior.overlaps(containing));
    assert!(containing.overlaps(interior));
    assert!(!interior.overlaps(interior));
    assert!(!containing.overlaps(MemoryRange::new(10, 0)));
    assert!(!containing.overlaps(MemoryRange::new(20, 0)));
    assert_eq!(EMPTY, MemoryRange::new(0, 0));
}

#[test]
fn display_and_unmapped_sentinel() {
    assert_eq!(
        MemoryRange::new(0x1000, 0x1000).to_string(),
        "[0x1000, 0x2000)"
    );
    assert_eq!(MemoryRange::new(0xab, 0xcd).to_string(), "[0xAB, 0x178)");
    let unmapped = MemoryRange::new(INVALID_ADDRESS, 0x1000);
    assert!(unmapped.is_unmapped());
    assert_eq!(unmapped.to_string(), "[Unmapped 0x1000]");
    assert!(!EMPTY.is_unmapped());
    assert_eq!((PAGE_BITS, PAGE_SIZE, PAGE_MASK), (12, 4096, 4095));
}
