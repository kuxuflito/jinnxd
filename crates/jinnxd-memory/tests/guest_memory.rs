use jinnxd_memory as memory_api;
#[path = "support/native_mapping.rs"]
mod native_mapping;
#[path = "support/native_memory.rs"]
mod native_memory;

#[path = "support/fail_allocation.rs"]
mod fail_allocation;

#[global_allocator]
static ALLOCATOR: fail_allocation::Allocator = fail_allocation::Allocator;

use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemoryError, PAGE_SIZE};

const P: u64 = PAGE_SIZE;

fn memory(pages: usize) -> (GuestBacking, GuestAddressSpace) {
    let backing = GuestBacking::new(pages * P as usize).unwrap();
    let space = GuestAddressSpace::new(backing.clone(), 39).unwrap();
    (backing, space)
}

fn bytes(space: &GuestAddressSpace, address: u64, size: usize) -> Vec<u8> {
    let mut output = vec![0; size];
    space.read(address, &mut output).unwrap();
    output
}

#[test]
fn loader_segments_and_fetch_across_discontiguous_pages() {
    let (backing, mut space) = memory(8);
    let base = (1 << 39) - 4 * P;
    space.map(base, 4 * P, P).unwrap();
    space.map(base + P, P, P).unwrap();
    space.map(base + 2 * P, 6 * P, P).unwrap();
    space.fill(base, 3 * P, 0xcc).unwrap();
    let text = [0x20, 0x04, 0x00, 0x91, 0x21, 0x08, 0x00, 0x91];
    space.write(base + P - 4, &text).unwrap();
    assert_eq!(bytes(&space, base + P - 4, 8), text);
    let mut opcode = [0; 4];
    space.read(base + P, &mut opcode).unwrap();
    assert_eq!(u32::from_le_bytes(opcode), 0x9100_0821);
    space.write(base + 2 * P - 2, &[9, 8, 7, 6]).unwrap();
    space.fill(base + 2 * P + 2, P - 3, 0).unwrap();
    assert_eq!(bytes(&space, base + 2 * P - 3, 7), [0xcc, 9, 8, 7, 6, 0, 0]);
    assert_eq!(bytes(&space, base + 3 * P - 2, 2), [0, 0xcc]);
    let mut physical = [0; 4];
    backing.read(P, &mut physical).unwrap();
    assert_eq!(physical, text[4..]);
}

#[test]
fn aliases_retain_backing_across_owner_and_space_lifetimes() {
    let (backing, mut first) = memory(4);
    let mut second = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    first.map(P, P, P).unwrap();
    first.map(3 * P, P, P).unwrap();
    second.map(8 * P, P, P).unwrap();
    drop(backing);
    first.write(P + 7, &[1, 2, 3]).unwrap();
    assert_eq!(bytes(&first, 3 * P + 7, 3), [1, 2, 3]);
    assert_eq!(bytes(&second, 8 * P + 7, 3), [1, 2, 3]);
    first.unmap(P, P).unwrap();
    second.write(8 * P + 7, &[4, 5, 6]).unwrap();
    assert_eq!(bytes(&first, 3 * P + 7, 3), [4, 5, 6]);
    drop(first);
    assert_eq!(bytes(&second, 8 * P + 7, 3), [4, 5, 6]);
}

#[test]
fn replacing_and_splitting_mappings_preserves_physical_bytes() {
    let (backing, mut space) = memory(8);
    for page in 0..8 {
        backing.write(page * P, &[page as u8 + 1]).unwrap();
    }
    space.map(P, 0, 5 * P).unwrap();
    space.map(2 * P, 6 * P, P).unwrap();
    for (guest_page, value) in [(1, 1), (2, 7), (3, 3), (4, 4), (5, 5)] {
        assert_eq!(bytes(&space, guest_page * P, 1), [value]);
    }
    space.unmap(3 * P, P).unwrap();
    assert!(!space.is_mapped(3 * P));
    assert!(space.is_mapped(4 * P));
    space.unmap(2 * P, 3 * P).unwrap();
    assert!(space.is_mapped(P));
    assert!(space.is_mapped(5 * P));
    space.map(2 * P, P, 3 * P).unwrap();
    for page in 0..5 {
        assert_eq!(bytes(&space, (page + 1) * P, 1), [page as u8 + 1]);
    }
    let mut old = [0];
    backing.read(6 * P, &mut old).unwrap();
    assert_eq!(old, [7]);
}

#[test]
fn clipped_reads_and_alias_writes_follow_guest_order() {
    let (backing, mut space) = memory(4);
    for page in 0..4 {
        backing
            .write(page * P, &vec![page as u8 + 1; P as usize])
            .unwrap();
    }
    space.map(P, P, P).unwrap();
    space.map(2 * P, 2 * P, P).unwrap();
    space.map(3 * P, 0, P).unwrap();
    let expected: Vec<u8> = std::iter::repeat_n(2, P as usize - 7)
        .chain(std::iter::repeat_n(3, P as usize))
        .chain(std::iter::repeat_n(1, 7))
        .collect();
    assert_eq!(bytes(&space, P + 7, 2 * P as usize), expected);
    space.map(3 * P, 2 * P, P).unwrap();
    let input: Vec<u8> = (0..2 * P).map(|index| (index / P + 1) as u8).collect();
    space.write(2 * P, &input).unwrap();
    assert_eq!(bytes(&space, 2 * P, P as usize), vec![2; P as usize]);
    assert_eq!(bytes(&space, 3 * P, P as usize), vec![2; P as usize]);
}

#[test]
fn hole_errors_keep_outputs_and_report_first_missing_byte() {
    let (backing, mut space) = memory(4);
    space.map(P, 0, P).unwrap();
    space.map(3 * P, 2 * P, P).unwrap();
    space.fill(P, P, 7).unwrap();
    let mut output = [99; 8];
    for result in [
        space.read(2 * P - 4, &mut output),
        space.write(2 * P - 4, &[1; 8]),
        space.fill(2 * P - 4, 8, 1),
    ] {
        assert!(matches!(result, Err(GuestMemoryError::Unmapped { address }) if address == 2 * P));
    }
    assert_eq!(output, [99; 8]);
    assert_eq!(bytes(&space, 2 * P - 4, 4), [7; 4]);
    let mut physical = [99; 8];
    backing.read(P - 4, &mut physical).unwrap();
    assert_eq!(physical, [7, 7, 7, 7, 0, 0, 0, 0]);
    assert!(
        matches!(space.read(2 * P + 17, &mut [0]), Err(GuestMemoryError::Unmapped { address }) if address == 2 * P + 17)
    );
}

#[test]
fn invalid_ranges_and_empty_endpoints_preserve_state() {
    let (backing, mut space) = memory(4);
    let limit = space.size();
    space.map(P, P, P).unwrap();
    space.write(P, &[71]).unwrap();
    for (address, offset, size) in [
        (P + 1, 0, P),
        (P, 1, P),
        (P, 0, P + 1),
        (P, 4 * P, P),
        (limit, 0, P),
        (u64::MAX - P + 1, 0, P),
    ] {
        assert!(space.map(address, offset, size).is_err());
    }
    for (address, size) in [(P + 1, P), (P, P + 1), (limit, P), (u64::MAX - P + 1, P)] {
        assert!(space.unmap(address, size).is_err());
    }
    assert_eq!(bytes(&space, P, 1), [71]);
    assert!(matches!(
        space.read(u64::MAX, &mut [0; 2]),
        Err(GuestMemoryError::OutOfRange)
    ));
    assert!(matches!(
        space.fill(P, u64::MAX, 1),
        Err(GuestMemoryError::OutOfRange)
    ));
    let mut output = [99; 2];
    for result in [
        space.read(limit - 1, &mut output),
        space.write(limit - 1, &[1; 2]),
        space.fill(limit - 1, 2, 1),
    ] {
        assert!(matches!(result, Err(GuestMemoryError::OutOfRange)));
    }
    assert_eq!(output, [99; 2]);
    assert!(backing.write(u64::MAX, &[1, 2]).is_err());
    assert!(!space.is_mapped(limit));
    assert!(!space.is_range_mapped(limit, 1));
    for endpoint in [0, P, 2 * P, limit] {
        space.read(endpoint, &mut []).unwrap();
        space.write(endpoint, &[]).unwrap();
        space.fill(endpoint, 0, 1).unwrap();
        space.map(endpoint, 4 * P, 0).unwrap();
        space.unmap(endpoint, 0).unwrap();
        assert!(space.is_range_mapped(endpoint, 0));
    }
    assert!(space.read(limit + 1, &mut []).is_err());
    assert!(space.write(limit + 1, &[]).is_err());
    assert!(space.fill(limit + 1, 0, 1).is_err());
    backing.read(4 * P, &mut []).unwrap();
    backing.write(4 * P, &[]).unwrap();
    assert!(backing.read(4 * P + 1, &mut []).is_err());
    for width in [0, 11, 40, 64, u32::MAX] {
        assert!(
            matches!(GuestAddressSpace::new(backing.clone(), width), Err(GuestMemoryError::InvalidAddressBits(bits)) if bits == width)
        );
    }
    for width in [12, 32, 36, 39] {
        assert_eq!(
            GuestAddressSpace::new(backing.clone(), width)
                .unwrap()
                .size(),
            1u64 << width
        );
    }
    assert!(GuestBacking::new(0).is_err());
    assert!(GuestBacking::new(P as usize - 1).is_err());
}

#[test]
fn fragmented_mapping_operations_match_a_page_model() {
    let (backing, mut space) = memory(16);
    let independent = GuestBacking::new(16 * P as usize).unwrap();
    for page in 0..16 {
        backing
            .write(page * P, &vec![page as u8 + 1; P as usize])
            .unwrap();
        independent
            .write(page * P, &vec![page as u8 + 17; P as usize])
            .unwrap();
    }
    let mut pages = [None; 32];
    let mut seed = 0x1234_5678u32;
    for step in 0..600 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let start = (seed as usize >> 16) % 32;
        let count = ((seed as usize >> 8) % 8 + 1).min(32 - start);
        if step % 3 == 0 {
            space.unmap(start as u64 * P, count as u64 * P).unwrap();
            pages[start..start + count].fill(None);
        } else {
            let physical = seed as usize % (17 - count);
            let owner = (seed >> 29 & 1) as usize;
            if owner == 0 {
                space
                    .map(start as u64 * P, physical as u64 * P, count as u64 * P)
                    .unwrap();
            } else {
                space
                    .map_backing(
                        start as u64 * P,
                        independent.clone(),
                        physical as u64 * P,
                        count as u64 * P,
                    )
                    .unwrap();
            }
            for (index, page) in pages[start..start + count].iter_mut().enumerate() {
                *page = Some((owner, physical + index));
            }
        }
        for (index, physical) in pages.iter().enumerate() {
            let address = index as u64 * P;
            assert_eq!(space.is_mapped(address), physical.is_some());
            if let Some((owner, physical)) = physical {
                let value = (owner * 16 + physical + 1) as u8;
                assert_eq!(bytes(&space, address, 1), [value]);
                assert!(space.is_range_mapped(address, P));
                if let Some(Some((next_owner, next_physical))) = pages.get(index + 1) {
                    let next = (next_owner * 16 + next_physical + 1) as u8;
                    assert_eq!(
                        bytes(&space, address + P - 2, 4),
                        [value, value, next, next]
                    );
                } else {
                    let mut output = [99; 4];
                    assert!(matches!(space.read(address + P - 2, &mut output),
                        Err(GuestMemoryError::Unmapped { address: missing }) if missing == address + P));
                    assert_eq!(output, [99; 4]);
                }
            }
        }
    }
}

#[test]
fn valid_operations_match_the_recording() {
    let recording: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/guest-memory.json")).unwrap();
    let backing = GuestBacking::new(16 * P as usize).unwrap();
    let mut space = GuestAddressSpace::new(backing, 20).unwrap();
    let operations = recording["operations"].as_array().unwrap();
    let expected = recording["results"].as_array().unwrap();
    assert_eq!(operations.len(), expected.len());
    for (index, (operation, expected)) in operations.iter().zip(expected).enumerate() {
        let address = operation["address"].as_u64().unwrap();
        let size = || operation["size"].as_u64().unwrap();
        let mut actual = serde_json::Value::Null;
        match operation["op"].as_str().unwrap() {
            "map" => space
                .map(address, operation["offset"].as_u64().unwrap(), size())
                .unwrap(),
            "unmap" => space.unmap(address, size()).unwrap(),
            "write" => {
                let hex = operation["data"].as_str().unwrap();
                let data: Vec<u8> = (0..hex.len())
                    .step_by(2)
                    .map(|offset| u8::from_str_radix(&hex[offset..offset + 2], 16).unwrap())
                    .collect();
                space.write(address, &data).unwrap();
            }
            "fill" => space
                .fill(address, size(), operation["value"].as_u64().unwrap() as u8)
                .unwrap(),
            "read" => {
                use std::fmt::Write;
                let mut encoded = String::new();
                for byte in bytes(&space, address, size() as usize) {
                    write!(encoded, "{byte:02X}").unwrap();
                }
                actual = serde_json::Value::String(encoded);
            }
            "mapped" => actual = serde_json::json!(space.is_mapped(address)),
            operation => panic!("unknown operation: {operation}"),
        }
        assert_eq!(
            &actual, expected,
            "reference operation {index}: {operation}"
        );
    }
}

#[test]
fn metadata_allocation_failures_preserve_mappings_and_bytes() {
    let (_, mut space) = memory(8);
    space.map(P, 0, 4 * P).unwrap();
    space.write(2 * P, &[81, 82]).unwrap();
    fail_allocation::fail_next();
    assert!(matches!(
        space.map(2 * P, 6 * P, P),
        Err(GuestMemoryError::Allocation(_))
    ));
    assert_eq!(bytes(&space, 2 * P, 2), [81, 82]);
    fail_allocation::fail_next();
    assert!(matches!(
        space.unmap(2 * P, P),
        Err(GuestMemoryError::Allocation(_))
    ));
    assert!(space.is_range_mapped(P, 4 * P));
    assert_eq!(bytes(&space, 2 * P, 2), [81, 82]);
    space.unmap(2 * P, P).unwrap();
    assert!(!space.is_mapped(2 * P));
    space.map(2 * P, 6 * P, P).unwrap();
    assert_eq!(bytes(&space, 2 * P, 2), [0, 0]);
}

#[test]
fn distinct_backings_keep_offsets_distinct_and_share_aliases() {
    let (first, mut space) = memory(2);
    let second = GuestBacking::new(2 * P as usize).unwrap();
    first.write(0, &[11]).unwrap();
    second.write(P, &[22]).unwrap();
    space.map(P, 0, P).unwrap();
    // Contiguous offsets still refer to different storage.
    space.map_backing(2 * P, second.clone(), P, P).unwrap();
    space.map_backing(4 * P, second.clone(), P, P).unwrap();
    space.map_backing(6 * P, second.clone(), 0, P).unwrap();
    space.map(8 * P, 0, P).unwrap();
    second.write(0, &[33]).unwrap();
    assert_eq!(bytes(&space, P, 1), [11]);
    assert_eq!(bytes(&space, 2 * P, 1), [22]);
    assert_eq!(bytes(&space, 6 * P, 1), [33]);
    space.write(6 * P, &[44]).unwrap();
    assert_eq!(bytes(&space, 8 * P, 1), [11]);
    drop(second);
    space.write(2 * P + 7, &[1, 2, 3]).unwrap();
    assert_eq!(bytes(&space, 4 * P + 7, 3), [1, 2, 3]);
    space.unmap(2 * P, P).unwrap();
    assert_eq!(bytes(&space, 4 * P + 7, 3), [1, 2, 3]);
}

#[test]
fn adjacent_backing_copies_and_trailing_holes_are_transactional() {
    let (_, mut space) = memory(1);
    let second = GuestBacking::new(P as usize).unwrap();
    space.map(P, 0, P).unwrap();
    space.map_backing(2 * P, second, 0, P).unwrap();
    space.fill(P, 2 * P, 7).unwrap();
    space.write(2 * P - 2, &[1, 2, 3, 4]).unwrap();
    assert_eq!(bytes(&space, 2 * P - 3, 6), [7, 1, 2, 3, 4, 7]);
    let start = 2 * P - 2;
    let before = bytes(&space, start, P as usize + 2);
    let mut output = vec![99; P as usize + 4];
    assert!(matches!(space.read(start, &mut output),
        Err(GuestMemoryError::Unmapped { address }) if address == 3 * P));
    assert_eq!(output, vec![99; P as usize + 4]);
    assert!(matches!(space.write(start, &vec![88; P as usize + 4]),
        Err(GuestMemoryError::Unmapped { address }) if address == 3 * P));
    assert!(matches!(space.fill(start, P + 4, 88),
        Err(GuestMemoryError::Unmapped { address }) if address == 3 * P));
    assert_eq!(bytes(&space, start, P as usize + 2), before);
}

#[test]
fn backing_replacement_and_splits_preserve_surviving_bytes() {
    let (_, mut space) = memory(1);
    let original = GuestBacking::new(5 * P as usize).unwrap();
    let replacement = GuestBacking::new(P as usize).unwrap();
    for page in 0..5 {
        original
            .write(page * P, &vec![page as u8 + 1; P as usize])
            .unwrap();
    }
    replacement.write(0, &vec![91; P as usize]).unwrap();
    for _ in 0..12 {
        space.map_backing(P, original.clone(), 0, 5 * P).unwrap();
        space.map_backing(3 * P, replacement.clone(), 0, P).unwrap();
        assert_eq!(bytes(&space, 3 * P - 2, 4), [2, 2, 91, 91]);
        assert_eq!(bytes(&space, 4 * P - 2, 4), [91, 91, 4, 4]);
        for (address, offset, size) in [
            (P + 1, 0, P),
            (P, 1, P),
            (P, 0, P + 1),
            (P, P, P),
            (space.size(), 0, P),
            (u64::MAX - P + 1, 0, P),
        ] {
            let result = space.map_backing(address, replacement.clone(), offset, size);
            if address % P != 0 || offset % P != 0 || size % P != 0 {
                assert!(matches!(result, Err(GuestMemoryError::Unaligned)));
            } else {
                assert!(matches!(result, Err(GuestMemoryError::OutOfRange)));
            }
            assert_eq!(bytes(&space, 3 * P - 2, 4), [2, 2, 91, 91]);
            assert_eq!(bytes(&space, 4 * P - 2, 4), [91, 91, 4, 4]);
        }
        space.unmap(3 * P, P).unwrap();
        assert!(!space.is_mapped(3 * P));
        assert_eq!(bytes(&space, P, 2), [1, 1]);
        assert_eq!(bytes(&space, 3 * P - 2, 2), [2, 2]);
        assert_eq!(bytes(&space, 4 * P, 2), [4, 4]);
        assert_eq!(bytes(&space, 6 * P - 2, 2), [5, 5]);
    }
}

#[test]
fn backing_metadata_failure_preserves_mapping() {
    let (_, mut space) = memory(4);
    let backing = GuestBacking::new(4 * P as usize).unwrap();
    space.map_backing(P, backing, 0, 4 * P).unwrap();
    space.fill(P, 4 * P, 13).unwrap();
    let replacement = GuestBacking::new(P as usize).unwrap();
    fail_allocation::fail_next();
    assert!(matches!(
        space.map_backing(2 * P, replacement, 0, P),
        Err(GuestMemoryError::Allocation(_))
    ));
    assert_eq!(bytes(&space, 2 * P - 2, 4), [13; 4]);
    assert_eq!(bytes(&space, 5 * P - 2, 2), [13; 2]);
}

#[test]
fn concurrent_alias_copies_survive_mapping_retirement() {
    use std::sync::{Arc, Barrier, RwLock};
    let backing = GuestBacking::new(P as usize).unwrap();
    let mut first = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    first.map(P, 0, P).unwrap();
    let mut second = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    second.map(2 * P, 0, P).unwrap();
    let first = Arc::new(RwLock::new(first));
    let second = Arc::new(second);
    let start = Arc::new(Barrier::new(3));
    let copied = Arc::new(Barrier::new(3));
    std::thread::scope(|scope| {
        let start_writer = start.clone();
        let copied_writer = copied.clone();
        let writer = second.clone();
        scope.spawn(move || {
            start_writer.wait();
            for value in 1..=100u8 {
                writer.write(2 * P, &[value; 512]).unwrap();
            }
            copied_writer.wait();
            writer.write(2 * P, &[101; 512]).unwrap();
        });
        let start_reader = start.clone();
        let copied_reader = copied.clone();
        let reader = first.clone();
        scope.spawn(move || {
            start_reader.wait();
            // Copies are not transactions: a read racing a write may mix
            // bytes of two writes, but never sees a value nobody wrote.
            let mut output = [0; 512];
            for _ in 0..100 {
                reader.read().unwrap().read(P, &mut output).unwrap();
                assert!(output.iter().all(|byte| *byte <= 100));
            }
            copied_reader.wait();
        });
        start.wait();
        copied.wait();
        first.write().unwrap().unmap(P, P).unwrap();
        let mut output = [0xff];
        assert!(matches!(
            first.read().unwrap().read(P, &mut output),
            Err(GuestMemoryError::Unmapped { address: P })
        ));
        assert_eq!(output, [0xff]);
    });
    drop(first);
    drop(backing);
    assert_eq!(bytes(&second, 2 * P, 512), [101; 512]);
}

#[test]
fn reserved_backing_rejects_uncommitted_copies_and_maps_aliases() {
    let backing = GuestBacking::reserve(4 * P as usize).unwrap();
    let mut output = [91; 4];
    assert!(matches!(
        backing.read(0, &mut output),
        Err(GuestMemoryError::Uncommitted { offset: 0 })
    ));
    assert_eq!(output, [91; 4]);
    assert!(matches!(
        backing.write(0, &[12]),
        Err(GuestMemoryError::Uncommitted { offset: 0 })
    ));
    let mut checked = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    assert!(matches!(
        checked.map(0, 0, P),
        Err(GuestMemoryError::Uncommitted { offset: 0 })
    ));
    backing.commit(P, P).unwrap();
    backing.write(P, &[37]).unwrap();
    backing.commit(P, P).unwrap();
    backing.read(P, &mut output).unwrap();
    assert_eq!(output, [37, 0, 0, 0]);
    let mut across = vec![91; P as usize + 1];
    assert!(
        matches!(backing.read(P, &mut across), Err(GuestMemoryError::Uncommitted { offset }) if offset == 2 * P)
    );
    assert!(across.iter().all(|byte| *byte == 91));
    assert!(backing.write(P, &vec![42; P as usize + 1]).is_err());
    backing.read(P, &mut output).unwrap();
    assert_eq!(output[0], 37);
    backing.commit(3 * P, P).unwrap();
    assert!(
        matches!(backing.validate_range(P, 3 * P), Err(GuestMemoryError::Uncommitted { offset }) if offset == 2 * P)
    );
    backing.commit(2 * P, P).unwrap();
    backing.validate_range(P, 3 * P).unwrap();
    checked.map(0, P, 3 * P).unwrap();
    drop(backing);
    assert_eq!(bytes(&checked, 0, 1), [37]);
    checked.write(2 * P, &[61]).unwrap();
    assert_eq!(bytes(&checked, 2 * P, 1), [61]);
}

/// Lazy pages map uncommitted and commit on their first copy or native
/// access, written values kept and zeroing leaving untouched pages alone;
/// pages outside the lazy range still need a commit.
#[test]
fn lazy_range_maps_uncommitted_pages_and_commits_on_access() {
    let backing = GuestBacking::reserve_with_lazy_range(4 * P as usize, 2 * P..4 * P).unwrap();
    backing.commit(0, 4 * P).unwrap();
    let mut space = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    space.map(0, 2 * P, 2 * P).unwrap();
    assert_eq!(bytes(&space, P, 4), [0; 4]);
    space.write(P + 8, &[71]).unwrap();
    let mut output = [0; 1];
    backing.read(3 * P + 8, &mut output).unwrap();
    assert_eq!(output, [71]);
    backing.write(2 * P, &[72]).unwrap();
    backing.zero(2 * P, 2 * P).unwrap();
    assert_eq!(bytes(&space, 0, 1), [0]);
    assert_eq!(bytes(&space, P + 8, 1), [0]);
    let outside = GuestBacking::reserve_with_lazy_range(2 * P as usize, P..2 * P).unwrap();
    assert!(matches!(
        outside.validate_range(0, 2 * P),
        Err(GuestMemoryError::Uncommitted { offset: 0 })
    ));
}

#[test]
fn concurrent_commit_and_checked_copies_retain_contents() {
    let backing = GuestBacking::reserve(2 * P as usize).unwrap();
    backing.commit(0, P).unwrap();
    std::thread::scope(|scope| {
        let alias = backing.clone();
        scope.spawn(move || {
            for _ in 0..100 {
                alias.commit(0, 2 * P).unwrap();
            }
        });
        for value in 0..100 {
            backing.write(0, &[value; 512]).unwrap();
            let mut output = [0; 512];
            backing.read(0, &mut output).unwrap();
            assert_eq!(output, [value; 512]);
        }
    });
    let mut byte = [1];
    backing.read(P, &mut byte).unwrap();
    assert_eq!(byte, [0]);
}

#[test]
fn rejected_commits_keep_storage_uncommitted_and_retry() {
    // Commitment metadata is allocated with the reservation, so commits
    // themselves never fail for metadata.
    fail_allocation::fail_next();
    assert!(matches!(
        GuestBacking::reserve(2 * P as usize),
        Err(GuestMemoryError::Allocation(_))
    ));
    let backing = GuestBacking::reserve(2 * P as usize).unwrap();
    assert!(backing.commit(0, 0).is_err());
    assert!(backing.commit(1, P).is_err());
    assert!(backing.commit(2 * P, P).is_err());
    assert!(matches!(
        backing.validate_range(0, 1),
        Err(GuestMemoryError::Uncommitted { offset: 0 })
    ));
    backing.commit(0, P).unwrap();
    backing.write(0, &[23]).unwrap();
    let mut output = [0];
    backing.read(0, &mut output).unwrap();
    assert_eq!(output, [23]);
}

#[test]
fn retained_backing_commits_without_redirecting_aliases() {
    let layout = jinnxd_memory::HostMemoryLayout::query();
    let p = layout.page_size as u64;
    let unit = layout.mapping_alignment as u64;
    let backing = GuestBacking::reserve((2 * unit + p) as usize).unwrap();
    let mut checked = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    backing.commit(unit - p, 2 * p).unwrap();
    backing.commit(2 * unit, p).unwrap();
    checked.map(0, unit - p, 2 * p).unwrap();
    checked.map(2 * p, 2 * unit, p).unwrap();
    checked.write(p - 1, &[31, 41]).unwrap();
    checked.write(2 * p, &[51]).unwrap();
    backing.commit(unit - p, 2 * p).unwrap();
    backing.commit(2 * unit, p).unwrap();
    assert_eq!(bytes(&checked, p - 1, 2), [31, 41]);
    assert_eq!(bytes(&checked, 2 * p, 1), [51]);
    assert!(backing.commit(2 * unit + p, p).is_err());
    assert_eq!(bytes(&checked, 2 * p, 1), [51]);
}

#[test]
fn span_batches_write_in_order_and_reject_atomically() {
    let backing = GuestBacking::reserve(4 * P as usize).unwrap();
    backing.commit(0, 2 * P).unwrap();
    backing
        .write_spans(&[(16, &[1, 2, 3, 4]), (P - 2, &[5, 6, 7, 8]), (18, &[9])])
        .unwrap();
    let mut first = [0; 4];
    backing.read(16, &mut first).unwrap();
    assert_eq!(first, [1, 2, 9, 4]);
    let mut across = [0; 4];
    backing.read(P - 2, &mut across).unwrap();
    assert_eq!(across, [5, 6, 7, 8]);
    // The third page is not committed: nothing in the batch is written.
    assert!(matches!(
        backing.write_spans(&[(16, &[42]), (2 * P, &[42])]),
        Err(GuestMemoryError::Uncommitted { .. })
    ));
    assert!(
        backing
            .write_spans(&[(16, &[42]), (4 * P - 1, &[1, 2])])
            .is_err()
    );
    backing.read(16, &mut first).unwrap();
    assert_eq!(first, [1, 2, 9, 4]);
}

#[test]
fn span_iterators_write_and_reject_atomically() {
    let backing = GuestBacking::reserve(4 * P as usize).unwrap();
    backing.commit(0, P).unwrap();
    let source = [7u8, 8, 9, 10, 11, 12];
    let descriptors = [(32u64, 0usize, 2usize), (40, 2, 3), (33, 5, 1)];
    let spans = descriptors
        .iter()
        .map(|&(offset, start, len)| (offset, &source[start..start + len]));
    backing.write_spans_iter(spans).unwrap();
    let mut output = [0; 11];
    backing.read(32, &mut output).unwrap();
    assert_eq!(output, [7, 12, 0, 0, 0, 0, 0, 0, 9, 10, 11]);
    let invalid = [(32u64, &source[..1]), (P, &source[..1])];
    assert!(backing.write_spans_iter(invalid.iter().copied()).is_err());
    backing.read(32, &mut output[..1]).unwrap();
    assert_eq!(output[0], 7);
}

#[test]
fn changing_span_iterator_never_writes_uncommitted_storage() {
    use std::cell::Cell;
    let backing = GuestBacking::reserve(4 * P as usize).unwrap();
    backing.commit(0, P).unwrap();
    // The validation pass sees an offset in the committed page; the copy pass
    // sees one in the uncommitted page.
    let passes = Cell::new(0);
    let source = [5u8; 4];
    let spans = std::iter::once(()).map(|()| {
        passes.set(passes.get() + 1);
        let offset = if passes.get() > 1 { 2 * P } else { 64 };
        (offset, &source[..])
    });
    assert!(matches!(
        backing.write_spans_iter(spans),
        Err(GuestMemoryError::Uncommitted { .. })
    ));
}

#[test]
fn mapping_changes_are_atomic_on_metadata_allocation_failure() {
    let pages = |space: &GuestAddressSpace| -> Vec<u8> {
        (0..8)
            .map(|page| {
                let mut byte = [0];
                match space.read(page * P, &mut byte) {
                    Ok(()) => byte[0],
                    Err(_) => 0xff,
                }
            })
            .collect()
    };
    for change in 0..3 {
        let mut applied = false;
        for successes in 0..32 {
            let (backing, mut space) = memory(8);
            for page in 0..8 {
                backing.write(page * P, &[page as u8 + 1]).unwrap();
            }
            space.map(P, 0, 4 * P).unwrap();
            space.map(6 * P, 5 * P, P).unwrap();
            let before = (space.mapped_ranges().collect::<Vec<_>>(), pages(&space));
            fail_allocation::fail_after(successes);
            let result = match change {
                // Splits the first mapping around a replacement.
                0 => space.map(2 * P, 6 * P, P),
                // Splits it around a hole.
                1 => space.unmap(2 * P, P),
                // Two runs as one change, the second splitting the first mapping.
                _ => space.map_runs(
                    [(5 * P, &backing, 7 * P, P), (3 * P, &backing, 7 * P, P)].into_iter(),
                ),
            };
            fail_allocation::clear();
            let after = (space.mapped_ranges().collect::<Vec<_>>(), pages(&space));
            match result {
                Err(GuestMemoryError::Allocation(_)) => assert_eq!(after, before),
                Ok(()) => {
                    let expected: [u8; 8] = match change {
                        0 => [0xff, 1, 7, 3, 4, 0xff, 6, 0xff],
                        1 => [0xff, 1, 0xff, 3, 4, 0xff, 6, 0xff],
                        _ => [0xff, 1, 2, 8, 4, 8, 6, 0xff],
                    };
                    assert_eq!(after.1, expected, "change {change}");
                    applied = true;
                    break;
                }
                Err(error) => panic!("change {change}: {error}"),
            }
        }
        assert!(applied, "change {change} never succeeded");
    }
}

#[test]
fn rejected_run_leaves_earlier_runs_unmapped() {
    let (backing, mut space) = memory(4);
    let other = GuestBacking::reserve(4 * P as usize).unwrap();
    assert!(matches!(
        space.map_runs([(P, &backing, 0, P), (2 * P, &other, 0, P)].into_iter()),
        Err(GuestMemoryError::Uncommitted { offset: 0 })
    ));
    assert!(!space.is_mapped(P));
    assert_eq!(space.mapped_ranges().count(), 0);
}

#[test]
fn the_base_view_maps_the_same_pages_as_the_mirror() {
    use std::sync::{Arc, Mutex};
    let backing = GuestBacking::new(4 * P as usize).unwrap();
    let mut space = native_memory::space(backing.clone(), 1 << 32).unwrap();
    let base = space.base_view().unwrap();
    space.map(P, 0, 2 * P).unwrap();
    let tracker = jinnxd_memory::MemoryTracker::new(0, space.size()).unwrap();
    tracker.notify_map(P, 2 * P).unwrap();
    let space = Arc::new(Mutex::new(space));
    // SAFETY: the fixture retains both production views and publishes transitions
    // through the tracker without lending a guest-byte reference to native code.
    let mapping = unsafe { native_memory::NativeMemory::register(tracker, space.clone()) }.unwrap();
    // SAFETY: the registered base admits pages 1 and 2; no other thread uses it.
    unsafe { base.add(P as usize + 5).write(42) };
    assert_eq!(bytes(&space.lock().unwrap(), P + 5, 1), [42]);
    let mut physical = [0];
    backing.read(5, &mut physical).unwrap();
    assert_eq!(physical, [42]);
    space.lock().unwrap().write(2 * P, &[7]).unwrap();
    // SAFETY: the retained registration admits this mapped page.
    assert_eq!(unsafe { base.add(2 * P as usize).read() }, 7);
    mapping
        .change_mapping(P, P, false, |space| space.unmap(P, P))
        .unwrap();
    mapping
        .change_mapping(3 * P, P, true, |space| space.map(3 * P, 0, P))
        .unwrap();
    // SAFETY: the published page 3 mapping aliases the first physical page.
    assert_eq!(unsafe { base.add(3 * P as usize + 5).read() }, 42);
    assert!(
        GuestAddressSpace::new(backing, 32)
            .unwrap()
            .base_view()
            .is_none()
    );
}

/// Mapping makes the base read-write, so a page without a tracking region
/// never reaches the fault handler. The kernel copies through the base here:
/// an inaccessible page fails with EFAULT instead of faulting.
#[cfg(target_os = "linux")]
#[test]
fn mapped_pages_are_read_write_in_the_base_view_until_unmapped() {
    let backing = GuestBacking::new(P as usize).unwrap();
    let mut space = native_memory::space(backing.clone(), 1 << 32).unwrap();
    let base = space.base_view().unwrap();
    space.map(P, 0, P).unwrap();
    backing.write(5, &[42]).unwrap();
    let mut pipe = [0; 2];
    // SAFETY: `pipe` has room for both descriptors.
    assert_eq!(unsafe { libc::pipe(pipe.as_mut_ptr()) }, 0);
    let [reader, writer] = pipe;
    // SAFETY: the space retains the base reservation; the kernel validates
    // access to each byte and reports EFAULT instead of raising a fault.
    let copied = |from: *const u8, to: *mut u8| unsafe {
        libc::write(writer, from.cast(), 1) == 1 && libc::read(reader, to.cast(), 1) == 1
    };
    let page = base.wrapping_add(P as usize);
    assert!(copied(page.wrapping_add(5), page.wrapping_add(6)));
    let mut byte = [0];
    backing.read(6, &mut byte).unwrap();
    assert_eq!(byte, [42]);
    space.unmap(P, P).unwrap();
    // SAFETY: as above; the unmapped page is still inside the reservation.
    assert_eq!(unsafe { libc::write(writer, page.cast(), 1) }, -1);
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::EFAULT)
    );
    // SAFETY: both descriptors are owned here and closed once.
    unsafe {
        libc::close(reader);
        libc::close(writer);
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "support/reject_syscall.rs"]
mod reject_syscall;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn failed_view_reservations_leave_no_partial_mapping() {
    let backing = GuestBacking::new(P as usize).unwrap();
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                // Every mmap on this thread fails from here on.
                reject_syscall::install(9, false);
                assert!(matches!(
                    GuestAddressSpace::with_base_view(backing.clone(), 39),
                    Err(GuestMemoryError::Host(_))
                ));
                let mut space = GuestAddressSpace::new(backing.clone(), 39).unwrap();
                assert!(matches!(space.map(P, 0, P), Err(GuestMemoryError::Host(_))));
                assert!(!space.is_mapped(P));
                space
            })
            .join()
            .unwrap()
    });
}
