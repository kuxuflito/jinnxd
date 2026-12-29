//! Observable contracts of the native guest-byte boundary. These tests cannot
//! diagnose Rust data races; source review must establish the compiler boundary.

use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
use std::sync::Barrier;

const P: usize = PAGE_SIZE as usize;

#[test]
fn physical_copies_keep_overlap_directions_and_bounds() {
    let backing = GuestBacking::new(P).unwrap();
    let original: Vec<_> = (0..P).map(|index| (index % 251) as u8).collect();
    for size in [0, 1, 3, 15, 17, 257] {
        for (source, destination) in [(32, 33), (33, 32), (32, 32), (32, 512)] {
            backing.write(0, &original).unwrap();
            let mut expected = original.clone();
            expected.copy_within(source..source + size, destination);
            backing
                .copy_from(
                    &backing.clone(),
                    source as u64,
                    destination as u64,
                    size as u64,
                )
                .unwrap();
            let mut observed = vec![0; P];
            backing.read(0, &mut observed).unwrap();
            assert_eq!(observed, expected, "{source} -> {destination}, {size}");
        }
    }
}

#[test]
fn copies_and_fills_reach_last_byte_and_preserve_neighbors() {
    let backing = GuestBacking::new(2 * P).unwrap();
    let mut space = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    space.map(PAGE_SIZE, 0, 2 * PAGE_SIZE).unwrap();
    let end = 3 * PAGE_SIZE;
    for size in [0, 1, 3, 15, 17, 257] {
        backing.fill(0, 2 * PAGE_SIZE, 0xa5).unwrap();
        let input: Vec<_> = (0..size).map(|index| (index % 251) as u8).collect();
        space.write(end - size as u64, &input).unwrap();
        let mut output = vec![0; size];
        space.read(end - size as u64, &mut output).unwrap();
        assert_eq!(output, input);
        space.fill(end - size as u64, size as u64, 0x3c).unwrap();
        let mut observed = vec![0; 2 * P];
        backing.read(0, &mut observed).unwrap();
        assert!(observed[..2 * P - size].iter().all(|byte| *byte == 0xa5));
        assert!(observed[2 * P - size..].iter().all(|byte| *byte == 0x3c));
    }
    space.fill_u32(end - 260, 260, 0x0123_abcd).unwrap();
    let mut observed = [0; 264];
    space.read(end - 264, &mut observed).unwrap();
    assert_eq!(&observed[..4], &[0xa5; 4]);
    for word in observed[4..].chunks_exact(4) {
        assert_eq!(word, 0x0123_abcdu32.to_le_bytes());
    }
}

#[test]
fn aligned_atomic_loads_keep_all_bits_at_the_end_of_a_mapping() {
    let backing = GuestBacking::new(P).unwrap();
    let mut space = GuestAddressSpace::new(backing, 32).unwrap();
    space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    let pattern = 0xfedc_ba98_7654_3210_89ab_cdef_0123_4567u128;
    for bytes in [1, 2, 4, 8, 16] {
        let address = 2 * PAGE_SIZE - u64::from(bytes);
        let input = &pattern.to_le_bytes()[..usize::from(bytes)];
        space.write(address, input).unwrap();
        let mut expected = [0; 16];
        expected[..usize::from(bytes)].copy_from_slice(input);
        assert_eq!(
            space.atomic_read(address, bytes).unwrap(),
            u128::from_le_bytes(expected)
        );
    }
}

#[test]
fn wide_compare_exchange_keeps_halves_and_adjacent_bytes() {
    let backing = GuestBacking::new(P).unwrap();
    backing.fill(0, PAGE_SIZE, 0xa5).unwrap();
    let mut space = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    let original = 0xfedc_ba98_7654_3210_89ab_cdef_0123_4567u128;
    let replacement = 0x2468_ace0_1357_9bdf_1020_3040_5060_7080u128;
    space
        .write(PAGE_SIZE + 32, &original.to_le_bytes())
        .unwrap();
    assert_eq!(
        space
            .compare_exchange(PAGE_SIZE + 32, 16, original ^ (1 << 96), replacement)
            .unwrap(),
        original
    );
    assert_eq!(space.atomic_read(PAGE_SIZE + 32, 16).unwrap(), original);
    assert_eq!(
        space
            .compare_exchange(PAGE_SIZE + 32, 16, original, replacement)
            .unwrap(),
        original
    );
    assert_eq!(space.atomic_read(PAGE_SIZE + 32, 16).unwrap(), replacement);
    let mut observed = [0; 18];
    backing.read(31, &mut observed).unwrap();
    assert_eq!((observed[0], observed[17]), (0xa5, 0xa5));
    assert_eq!(&observed[1..17], replacement.to_le_bytes());
}

#[test]
fn plain_copies_and_mixed_width_atomics_share_guest_bytes() {
    let backing = GuestBacking::new(P).unwrap();
    let mut space = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    let start = Barrier::new(3);
    std::thread::scope(|scope| {
        let start = &start;
        let backing = &backing;
        scope.spawn(move || {
            start.wait();
            for _ in 0..256 {
                backing.fill(0, 16, 0x11).unwrap();
                backing.write(0, &[0x22; 16]).unwrap();
            }
        });
        let space = &space;
        scope.spawn(move || {
            start.wait();
            for _ in 0..256 {
                for bytes in [1, 2, 4, 8, 16] {
                    let value = space.atomic_read(PAGE_SIZE, bytes).unwrap();
                    let observed = space
                        .compare_exchange(PAGE_SIZE, bytes, value, value)
                        .unwrap();
                    for byte in observed.to_le_bytes().iter().take(usize::from(bytes)) {
                        assert!([0, 0x11, 0x22].contains(byte));
                    }
                }
                let mut observed = [0; 16];
                space.read(PAGE_SIZE, &mut observed).unwrap();
                assert!(observed.iter().all(|byte| [0, 0x11, 0x22].contains(byte)));
            }
        });
        start.wait();
    });
    let mut observed = [0; 17];
    backing.read(0, &mut observed).unwrap();
    assert_eq!(&observed[..16], &[0x22; 16]);
    assert_eq!(observed[16], 0);
}

#[test]
fn ordinary_word_reads_preserve_alignment_and_bounds() {
    let backing = GuestBacking::new(2 * P).unwrap();
    for offset in [0, 1, 2, 3, PAGE_SIZE - 2, 2 * PAGE_SIZE - 4] {
        backing
            .write(offset, &0x89ab_cdefu32.to_le_bytes())
            .unwrap();
        assert_eq!(backing.read_u32(offset).unwrap(), 0x89ab_cdef);
        backing
            .write(offset, &0x1234_5678u32.to_le_bytes())
            .unwrap();
        assert_eq!(backing.read_u32(offset).unwrap(), 0x1234_5678);
    }
    assert!(backing.read_u32(2 * PAGE_SIZE - 3).is_err());
    assert!(backing.read_u32(u64::MAX).is_err());
    let reserved = GuestBacking::reserve(2 * P).unwrap();
    reserved.commit(0, PAGE_SIZE).unwrap();
    assert_eq!(reserved.read_u32(PAGE_SIZE - 4).unwrap(), 0);
    assert!(reserved.read_u32(PAGE_SIZE - 2).is_err());
}

#[test]
fn retained_segment_words_keep_storage_after_remapping() {
    let backing = GuestBacking::reserve(2 * P).unwrap();
    backing.commit(0, PAGE_SIZE).unwrap();
    let mut space = GuestAddressSpace::new(backing.clone(), 32).unwrap();
    assert!(space.map(PAGE_SIZE, PAGE_SIZE, PAGE_SIZE).is_err());
    space.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    let segment = space.resolve_contiguous(PAGE_SIZE + 1, 8).unwrap();
    backing.write(1, &0x89ab_cdefu32.to_le_bytes()).unwrap();
    assert_eq!(segment.read_u32(0).unwrap(), 0x89ab_cdef);
    assert!(segment.read_u32(5).is_err());
    assert!(segment.read_u32(u64::MAX).is_err());
    let word = segment.slice(0, 4).unwrap();
    assert!(word.read_u32(1).is_err());
    let replacement = GuestBacking::new(P).unwrap();
    space
        .map_backing(PAGE_SIZE, replacement, 0, PAGE_SIZE)
        .unwrap();
    backing.write(1, &0x1234_5678u32.to_le_bytes()).unwrap();
    assert_eq!(word.read_u32(0).unwrap(), 0x1234_5678);
    drop(space);
    drop(backing);
    assert_eq!(segment.read_u32(0).unwrap(), 0x1234_5678);
}
