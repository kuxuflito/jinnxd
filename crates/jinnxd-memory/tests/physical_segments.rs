#[path = "support/fail_allocation.rs"]
mod fail_allocation;
#[global_allocator]
static ALLOCATOR: fail_allocation::Allocator = fail_allocation::Allocator;

use jinnxd_memory::{
    GuestAddressSpace, GuestBacking, GuestMemoryError, GuestPhysicalSegment, PAGE_SIZE,
};
const P: u64 = PAGE_SIZE;

fn read_segments(segments: &[GuestPhysicalSegment]) -> Vec<u8> {
    let mut output = Vec::new();
    for segment in segments {
        let start = output.len();
        output.resize(start + segment.size() as usize, 0);
        segment
            .backing()
            .read(segment.offset(), &mut output[start..])
            .unwrap();
    }
    output
}

fn filled(pages: u64, value: u8) -> GuestBacking {
    let backing = GuestBacking::new((pages * P) as usize).unwrap();
    backing
        .write(0, &vec![value; (pages * P) as usize])
        .unwrap();
    backing
}

#[test]
fn mixed_backings_resolve_clipped_segments_and_backing_identity() {
    let first = filled(4, 11);
    let second = filled(2, 22);
    let mut source = GuestAddressSpace::new(first.clone(), 32).unwrap();
    source.map(P, 2 * P, 2 * P).unwrap();
    source.map_backing(3 * P, second.clone(), 0, P).unwrap();
    source.map(4 * P, 0, P).unwrap();
    source.map_backing(5 * P, second.clone(), 0, P).unwrap();
    let segments = source.resolve(P + 17, 4 * P + 9).unwrap();
    assert_eq!(segments.len(), 4);
    let metadata: Vec<_> = segments
        .iter()
        .map(|segment| (segment.offset(), segment.size()))
        .collect();
    assert_eq!(
        metadata,
        [(2 * P + 17, 2 * P - 17), (0, P), (0, P), (0, 26)]
    );
    assert!(segments[0].backing().shares_storage_with(&first));
    assert!(segments[1].backing().shares_storage_with(&second));
    assert!(segments[2].backing().shares_storage_with(&first));
    assert!(segments[3].backing().shares_storage_with(&second));
    assert!(
        !segments[1]
            .backing()
            .shares_storage_with(segments[2].backing())
    );
    let mut expected = vec![0; (4 * P + 9) as usize];
    source.read(P + 17, &mut expected).unwrap();
    assert_eq!(read_segments(&segments), expected);
    assert_eq!(expected[0], 11);
    assert_eq!(expected[(2 * P - 17) as usize], 22);
    assert_eq!(expected[(3 * P - 17) as usize], 11);
    assert_eq!(expected[(4 * P - 17) as usize], 22);
}

#[test]
fn resolved_aliases_retain_storage_after_remap_and_retirement() {
    let main = filled(3, 31);
    let private = filled(2, 41);
    let mut source = GuestAddressSpace::new(main.clone(), 32).unwrap();
    source.map(P, 2 * P, P).unwrap();
    source.map_backing(2 * P, private.clone(), 0, P).unwrap();
    source.map(3 * P, 0, P).unwrap();
    let segments = source.resolve(P, 3 * P).unwrap();
    let mut target = GuestAddressSpace::new(filled(1, 0), 32).unwrap();
    let mut address = 8 * P;
    for segment in &segments {
        target
            .map_backing(
                address,
                segment.backing().clone(),
                segment.offset(),
                segment.size(),
            )
            .unwrap();
        address += segment.size();
    }
    target.write(8 * P + 7, &[53]).unwrap();
    let mut byte = [0];
    source.read(P + 7, &mut byte).unwrap();
    assert_eq!(byte, [53]);
    source.write(2 * P + 9, &[61]).unwrap();
    target.read(9 * P + 9, &mut byte).unwrap();
    assert_eq!(byte, [61]);
    source.unmap(P, 3 * P).unwrap();
    source.map_backing(P, filled(3, 71), 0, 3 * P).unwrap();
    source.read(P + 7, &mut byte).unwrap();
    assert_eq!(byte, [71]);
    target.read(8 * P + 7, &mut byte).unwrap();
    assert_eq!(byte, [53]);
    drop(source);
    drop(main);
    drop(private);
    drop(segments);
    // The target alone retains both allocations after source/query retirement.
    target.write(10 * P, &[83]).unwrap();
    let retained = target.resolve(8 * P, 3 * P).unwrap();
    target.unmap(8 * P, 3 * P).unwrap();
    drop(target);
    let data = std::thread::spawn(move || {
        retained[1]
            .backing()
            .write(retained[1].offset() + 9, &[97])
            .unwrap();
        read_segments(&retained)
    })
    .join()
    .unwrap();
    assert_eq!(data[7], 53);
    assert_eq!(data[P as usize + 9], 97);
    assert_eq!(data[2 * P as usize], 83);
}

#[test]
fn resolution_errors_return_no_usable_partial_segments() {
    let mut source = GuestAddressSpace::new(filled(3, 19), 32).unwrap();
    source.map(P, 0, P).unwrap();
    source.map(3 * P, 2 * P, P).unwrap();
    assert!(
        matches!(source.resolve(P + 1, 3 * P - 1), Err(GuestMemoryError::Unmapped { address }) if address == 2 * P)
    );
    assert!(matches!(
        source.resolve(0, 2 * P),
        Err(GuestMemoryError::Unmapped { address: 0 })
    ));
    for (address, size) in [
        (u64::MAX, 1),
        (P, u64::MAX),
        (source.size(), 1),
        (source.size() + 1, 0),
    ] {
        assert!(matches!(
            source.resolve(address, size),
            Err(GuestMemoryError::OutOfRange)
        ));
    }
    assert!(source.resolve(source.size(), 0).unwrap().is_empty());
    assert!(source.resolve(2 * P, 0).unwrap().is_empty());
    fail_allocation::fail_next();
    assert!(matches!(
        source.resolve(P, P),
        Err(GuestMemoryError::Allocation(_))
    ));
    let segments = source.resolve(P, P).unwrap();
    assert_eq!(read_segments(&segments), vec![19; P as usize]);
    source.map(2 * P, P, P).unwrap();
    // Contiguous physical storage is normalized even after a fragmented map edit.
    let segments = source.resolve(P + 7, 3 * P - 14).unwrap();
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].offset(), 7);
    assert_eq!(segments[0].size(), 3 * P - 14);
}

#[test]
fn physical_copy_keeps_overlap_and_validates_before_mutation() {
    let backing = GuestBacking::new(3 * P as usize).unwrap();
    let original: Vec<_> = (0..3 * P).map(|index| (index % 251) as u8).collect();
    backing.write(0, &original).unwrap();
    let mut expected = original.clone();
    expected.copy_within(0..2 * P as usize, 1);
    backing.copy_from(&backing.clone(), 0, 1, 2 * P).unwrap();
    let mut observed = vec![0; original.len()];
    backing.read(0, &mut observed).unwrap();
    assert_eq!(observed, expected);
    assert!(matches!(
        backing.copy_from(&backing, 0, 3 * P - 1, 2),
        Err(GuestMemoryError::OutOfRange)
    ));
    backing.read(0, &mut observed).unwrap();
    assert_eq!(observed, expected);
}

#[test]
fn reverse_physical_copies_run_concurrently_with_exact_writes() {
    let first = GuestBacking::new(P as usize).unwrap();
    let second = GuestBacking::new(P as usize).unwrap();
    first.write(0, &vec![0x11; P as usize]).unwrap();
    second.write(0, &vec![0x22; P as usize]).unwrap();
    std::thread::scope(|scope| {
        let first = &first;
        let second = &second;
        scope.spawn(move || {
            for _ in 0..128 {
                first.copy_from(second, 0, 0, P).unwrap();
            }
        });
        scope.spawn(move || {
            for _ in 0..128 {
                second.copy_from(first, 0, 0, P).unwrap();
            }
        });
    });
    // No lock orders the two copies, so each page may mix both sources.
    let mut observed = vec![0; P as usize];
    for backing in [&first, &second] {
        backing.read(0, &mut observed).unwrap();
        assert!(observed.iter().all(|byte| [0x11, 0x22].contains(byte)));
    }
}

#[test]
fn physical_copy_checks_both_commitments_before_mutation() {
    let source = GuestBacking::reserve(2 * P as usize).unwrap();
    let destination = GuestBacking::reserve(2 * P as usize).unwrap();
    source.commit(0, P).unwrap();
    destination.commit(0, P).unwrap();
    source.write(0, &vec![0x11; P as usize]).unwrap();
    destination.write(0, &vec![0x22; P as usize]).unwrap();
    assert!(
        matches!(destination.copy_from(&source, P, 0, 1), Err(GuestMemoryError::Uncommitted { offset }) if offset == P)
    );
    assert!(
        matches!(destination.copy_from(&source, 0, P, 1), Err(GuestMemoryError::Uncommitted { offset }) if offset == P)
    );
    let mut observed = vec![0; P as usize];
    destination.read(0, &mut observed).unwrap();
    assert_eq!(observed, vec![0x22; P as usize]);
}

#[test]
fn native_file_read_preserves_suffix_cursor_and_errors() {
    use std::io::{Seek, SeekFrom};
    let path = std::env::temp_dir().join(format!("native-file-read-{}", std::process::id()));
    std::fs::write(&path, b"abcdef").unwrap();
    let mut file = std::fs::File::open(&path).unwrap();
    let backing = filled(2, 0xcc);
    assert_eq!(backing.read_file(P - 2, 8, &mut file).unwrap(), 6);
    assert_eq!(file.stream_position().unwrap(), 6);
    let mut bytes = [0; 8];
    backing.read(P - 2, &mut bytes).unwrap();
    assert_eq!(&bytes, b"abcdef\xcc\xcc");
    assert_eq!(backing.read_file(P, 4, &mut file).unwrap(), 0);
    file.seek(SeekFrom::Start(1)).unwrap();
    assert!(backing.read_file(2 * P - 1, 2, &mut file).is_err());
    assert_eq!(file.stream_position().unwrap(), 1);
    let mut write_only = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    assert!(backing.read_file(P, 4, &mut write_only).is_err());
    backing.read(P - 2, &mut bytes).unwrap();
    assert_eq!(&bytes, b"abcdef\xcc\xcc");
    drop((file, write_only));
    std::fs::remove_file(path).unwrap();
}
