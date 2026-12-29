use jinnxd_content::romfs::{RomFsArchive, RomFsEntryKind, RomFsError, RomFsLimits};
use std::{
    cell::Cell,
    fs::{File, OpenOptions},
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
};

const LIMITS: RomFsLimits = RomFsLimits {
    max_metadata_bytes: 4096,
    max_entries: 64,
};
const REFERENCE: &str = include_str!("data/romfs.tsv");

fn unhex(value: &str) -> Vec<u8> {
    if value == "-" {
        return Vec::new();
    }
    value
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}
fn hex(value: &[u8]) -> String {
    value.iter().map(|byte| format!("{byte:02X}")).collect()
}
fn fixture(name: &str) -> Vec<u8> {
    unhex(
        REFERENCE
            .lines()
            .find(|line| line.split('\t').next() == Some(name))
            .unwrap()
            .split('\t')
            .nth(1)
            .unwrap(),
    )
}
fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn wide(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn put32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn put64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}
fn archive(bytes: Vec<u8>) -> RomFsArchive<Cursor<Vec<u8>>> {
    RomFsArchive::open(Cursor::new(bytes), LIMITS).unwrap()
}
fn listing<R: Read + Seek>(archive: &RomFsArchive<R>) -> String {
    let mut stack = vec![(archive.root(), Vec::new())];
    let mut entries = vec![];
    while let Some((id, path)) = stack.pop() {
        if id != archive.root() {
            let entry = archive.entry(id).unwrap();
            entries.push(format!(
                "{}:{}:{}",
                hex(&path),
                if entry.kind == RomFsEntryKind::File {
                    "F"
                } else {
                    "D"
                },
                entry.size
            ));
        }
        if archive.entry(id).unwrap().kind == RomFsEntryKind::Directory {
            let children: Vec<_> = archive.children(id).unwrap().collect();
            for child in children.into_iter().rev() {
                let mut child_path = path.clone();
                child_path.push(b'/');
                child_path.extend_from_slice(child.name);
                stack.push((child.id, child_path));
            }
        }
    }
    entries.join(",")
}

#[test]
fn enumeration_hash_lookup_and_reads_match_the_recording() {
    for line in REFERENCE.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let mut archive = archive(unhex(fields[1]));
        assert_eq!(listing(&archive), fields[6], "{} listing", fields[0]);
        let path = unhex(fields[3]);
        let mut destination = vec![0xcc; fields[5].parse().unwrap()];
        let found = if fields[2] == "file" {
            archive.find_file(&path)
        } else {
            archive.find_directory(&path)
        }
        .unwrap();
        let (status, read) = match found {
            None => ("missing", -1),
            Some(id) if fields[2] == "directory" => {
                assert_eq!(archive.entry(id).unwrap().kind, RomFsEntryKind::Directory);
                ("ok", 0)
            }
            Some(id) => match archive.read(id, fields[4].parse().unwrap(), &mut destination) {
                Ok(read) => ("ok", read as i64),
                Err(RomFsError::OutOfRange) => ("range", -1),
                result => panic!("{}: {result:?}", fields[0]),
            },
        };
        assert_eq!(status, fields[7], "{} status", fields[0]);
        assert_eq!(
            read,
            fields[8].parse::<i64>().unwrap(),
            "{} count",
            fields[0]
        );
        assert_eq!(destination, unhex(fields[9]), "{} destination", fields[0]);
    }
}

#[test]
fn child_cursors_survive_moves_and_reject_other_archives() {
    let first = archive(fixture("duplicate"));
    let second = archive(fixture("duplicate"));
    let expected: Vec<_> = first.children(first.root()).unwrap().collect();
    for kind in [RomFsEntryKind::Directory, RomFsEntryKind::File] {
        let mut selected = first.children_cursor(first.root(), Some(kind)).unwrap();
        for &entry in expected.iter().filter(|entry| entry.kind == kind) {
            assert_eq!(first.next_child(&mut selected).unwrap(), Some(entry));
        }
        assert_eq!(first.next_child(&mut selected).unwrap(), None);
    }
    let mut cursor = first.children_cursor(first.root(), None).unwrap();
    let mut independent = first.children_cursor(first.root(), None).unwrap();
    assert_eq!(first.next_child(&mut cursor).unwrap(), Some(expected[0]));
    assert!(matches!(
        second.next_child(&mut cursor),
        Err(RomFsError::InvalidEntry)
    ));
    assert_eq!(first.next_child(&mut cursor).unwrap(), Some(expected[1]));
    assert_eq!(
        first.next_child(&mut independent).unwrap(),
        Some(expected[0])
    );
    let remaining: Vec<_> = expected[2..]
        .iter()
        .map(|entry| (entry.id, entry.name.to_vec(), entry.kind, entry.size))
        .collect();
    let moved = first;
    for (id, name, kind, size) in remaining {
        let entry = moved.next_child(&mut cursor).unwrap().unwrap();
        assert_eq!(
            (entry.id, entry.name, entry.kind, entry.size),
            (id, name.as_slice(), kind, size)
        );
    }
    for _ in 0..3 {
        assert_eq!(moved.next_child(&mut cursor).unwrap(), None);
    }
    let file = moved.find_file(b"/main").unwrap().unwrap();
    assert!(matches!(
        moved.children_cursor(file, None),
        Err(RomFsError::InvalidEntry)
    ));
    let mut expired = moved.children_cursor(moved.root(), None).unwrap();
    drop(moved);
    let replacement = archive(fixture("duplicate"));
    assert!(matches!(
        replacement.next_child(&mut expired),
        Err(RomFsError::InvalidEntry)
    ));
}

#[test]
fn canonical_byte_paths_preserve_raw_names_and_backslashes() {
    let mut bytes = fixture("duplicate");
    let files = wide(&bytes, 0x38) as usize;
    // The first enumerated file is now a raw byte name. Rebuild its bucket
    // membership by making every bucket head select it; no host path is used.
    bytes[files + 32..files + 36].copy_from_slice(b"a\\\xffx");
    put32(&mut bytes, files + 24, u32::MAX);
    let buckets = wide(&bytes, 0x28) as usize;
    for bucket in 0..3 {
        put32(&mut bytes, buckets + 4 * bucket, 0);
    }
    let archive = archive(bytes);
    let id = archive.find_file(b"/a\\\xffx").unwrap().unwrap();
    assert_eq!(archive.entry(id).unwrap().name, b"a\\\xffx");
    assert!(archive.find_file(b"/a/\xffx").unwrap().is_none());
    for path in [
        b"".as_slice(),
        b"main",
        b"//main",
        b"/main/",
        b"/./main",
        b"/zdir/../main",
        b"/zdir//empty",
        b"/main\0tail",
    ] {
        assert!(
            matches!(archive.find_file(path), Err(RomFsError::InvalidPath)),
            "{path:?}"
        );
    }
    assert!(matches!(
        archive.children(id),
        Err(RomFsError::InvalidEntry)
    ));
}

#[test]
fn container_ranges_borrowed_backing_and_file_reader_lifetimes() {
    let bytes = fixture("duplicate");
    let mut container = vec![0xaa; 17];
    container.extend_from_slice(&bytes);
    container.extend_from_slice(&[0xbb; 19]);
    let mut input = Cursor::new(container.as_slice());
    input.set_position(101);
    let mut first = RomFsArchive::open_range(input, 17..17 + bytes.len() as u64, LIMITS).unwrap();
    let mut second = RomFsArchive::open_range(
        Cursor::new(container.as_slice()),
        17..17 + bytes.len() as u64,
        LIMITS,
    )
    .unwrap();
    let id = first.find_file(b"/main").unwrap().unwrap();
    {
        let mut reader = first.reader(id).unwrap();
        assert_eq!(reader.seek(SeekFrom::End(-2)).unwrap(), 2);
        let mut data = [0xcc; 7];
        assert_eq!(reader.read(&mut data).unwrap(), 2);
        assert_eq!(&data, b"st\xcc\xcc\xcc\xcc\xcc");
        assert_eq!(reader.seek(SeekFrom::Current(10)).unwrap(), 14);
        assert_eq!(reader.read(&mut data).unwrap(), 0);
        assert!(reader.seek(SeekFrom::Current(-15)).is_err());
        assert_eq!(reader.stream_position().unwrap(), 14);
        assert!(reader.seek(SeekFrom::Start(u64::MAX)).is_err());
        assert_eq!(reader.stream_position().unwrap(), 14);
        reader.rewind().unwrap();
        reader.read_exact(&mut data[..4]).unwrap();
        assert_eq!(&data[..4], b"last");
    }
    assert_eq!(first.reader(id).unwrap().stream_position().unwrap(), 0);
    let mut data = [0; 4];
    second
        .reader(second.find_file(b"/main").unwrap().unwrap())
        .unwrap()
        .read_exact(&mut data)
        .unwrap();
    assert_eq!(&data, b"last");
    assert!(matches!(
        first.read(first.root(), 0, &mut []),
        Err(RomFsError::InvalidEntry)
    ));
    assert!(matches!(
        first.reader(first.root()),
        Err(RomFsError::InvalidEntry)
    ));
    assert_eq!(first.read(id, u64::MAX, &mut []).unwrap(), 0);
    assert!(matches!(
        first.read(id, u64::MAX, &mut data),
        Err(RomFsError::OutOfRange)
    ));
    for range in [
        std::ops::Range { start: 18, end: 17 },
        0..u64::MAX,
        17..17 + bytes.len() as u64 - 10,
    ] {
        assert!(
            RomFsArchive::open_range(Cursor::new(container.as_slice()), range, LIMITS).is_err()
        );
    }
}

#[test]
fn metadata_and_entry_limits_are_independent_of_payload() {
    let bytes = fixture("duplicate");
    let metadata_size = [0x10, 0x20, 0x30, 0x40]
        .iter()
        .map(|offset| wide(&bytes, *offset) as usize)
        .sum();
    for (max_metadata_bytes, max_entries, succeeds) in [
        (metadata_size, 13, true),
        (metadata_size - 1, 13, false),
        (metadata_size, 12, false),
        (0, 0, false),
    ] {
        let result = RomFsArchive::open(
            Cursor::new(&bytes),
            RomFsLimits {
                max_metadata_bytes,
                max_entries,
            },
        );
        if succeeds {
            assert!(result.is_ok());
        } else {
            assert!(matches!(result, Err(RomFsError::MetadataTooLarge)));
        }
    }
}

#[test]
fn malformed_extents_and_graphs_fail_before_exposing_an_archive() {
    let original = fixture("duplicate");
    let dirs = wide(&original, 0x18) as usize;
    let files = wide(&original, 0x38) as usize;
    let dir_hash = wide(&original, 0x08) as usize;
    let child = word(&original, dirs + 8) as usize;
    let mutations: &[(usize, u64, bool)] = &[
        (0x08, u64::MAX, true),
        (0x10, 0, true),
        (0x10, 7, true),
        (0x20, 23, true),
        (0x40, 31, true),
        (0x48, u64::MAX, true),
        (0x38, i64::MAX as u64, true),
        (0x40, i64::MAX as u64, true),
        (dirs, 4, false),
        (dirs + 4, 0, false),
        (dirs + 20, 1, false),
        (dirs + 8, 0, false),
        (dirs + 12, 0x7fffffff, false),
        (dirs + child, child as u64, false), // directory ancestry self-cycle
        (dirs + child + 4, child as u64, false), // sibling self-cycle
        (dirs + child + 8, child as u64, false), // child cycle
        (dirs + child + 20, i32::MAX as u64, false),
        (dirs + 16, 0, false), // root hash self-cycle
        (dir_hash, 0xfffffffe, false),
        (files, child as u64, false), // root child claims another parent
        (files + 4, 0, false),
        (files + 24, 0, false),
        (files + 28, u32::MAX as u64, false),
        (files + 8, u64::MAX, true),
        (files + 16, u64::MAX, true),
        (files + 8, i64::MAX as u64, true),
        (files + 16, original.len() as u64, true),
    ];
    for &(offset, value, is_wide) in mutations {
        let mut bytes = original.clone();
        if is_wide {
            put64(&mut bytes, offset, value);
        } else {
            put32(&mut bytes, offset, value as u32);
        }
        assert!(
            matches!(
                RomFsArchive::open(Cursor::new(bytes), LIMITS),
                Err(RomFsError::InvalidLayout | RomFsError::InvalidGraph)
            ),
            "offset {offset:x}, value {value:x}"
        );
    }
    // Every byte before the last declared metadata extent is needed; truncation
    // may first fail a header, table, record, name or payload extent.
    let required_end = wide(&original, 0x38) + wide(&original, 0x40);
    for length in 0..required_end as usize {
        assert!(
            RomFsArchive::open(Cursor::new(&original[..length]), LIMITS).is_err(),
            "length {length}"
        );
    }
}

struct Faults {
    bytes: Cursor<Vec<u8>>,
    remaining: Rc<Cell<Option<usize>>>,
    seek_failure: Rc<Cell<bool>>,
    interrupted: bool,
    dropped: Rc<Cell<bool>>,
}
impl Read for Faults {
    fn read(&mut self, destination: &mut [u8]) -> io::Result<usize> {
        if self.interrupted {
            self.interrupted = false;
            return Err(io::ErrorKind::Interrupted.into());
        }
        let length = destination.len().min(3);
        let length = if let Some(remaining) = self.remaining.get() {
            if remaining == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "injected read failure",
                ));
            }
            let length = length.min(remaining);
            self.remaining.set(Some(remaining - length));
            length
        } else {
            length
        };
        self.bytes.read(&mut destination[..length])
    }
}
impl Seek for Faults {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        if self.seek_failure.get() {
            Err(io::Error::other("injected seek failure"))
        } else {
            self.bytes.seek(position)
        }
    }
}
impl Drop for Faults {
    fn drop(&mut self) {
        self.dropped.set(true);
    }
}

#[test]
fn short_reads_interruptions_io_failures_and_owned_drop() {
    let remaining = Rc::new(Cell::new(None));
    let seek_failure = Rc::new(Cell::new(false));
    let dropped = Rc::new(Cell::new(false));
    let source = Faults {
        bytes: Cursor::new(fixture("duplicate")),
        remaining: remaining.clone(),
        seek_failure: seek_failure.clone(),
        interrupted: true,
        dropped: dropped.clone(),
    };
    let mut archive = RomFsArchive::open(source, LIMITS).unwrap();
    let id = archive.find_file(b"/main").unwrap().unwrap();
    let mut data = [0xcc; 6];
    assert_eq!(archive.read(id, 0, &mut data).unwrap(), 4);
    assert_eq!(&data, b"last\xcc\xcc");
    data.fill(0xcc);
    remaining.set(Some(2));
    assert!(
        matches!(archive.read(id, 0, &mut data), Err(RomFsError::Io(error)) if error.kind() == io::ErrorKind::PermissionDenied)
    );
    assert_eq!(&data, b"la\xcc\xcc\xcc\xcc");
    remaining.set(None);
    seek_failure.set(true);
    assert!(matches!(
        archive.read(id, 0, &mut data),
        Err(RomFsError::Io(_))
    ));
    seek_failure.set(false);
    assert_eq!(archive.reader(id).unwrap().stream_position().unwrap(), 0);
    assert!(!dropped.get());
    drop(archive);
    assert!(dropped.get());

    for fail_seek in [false, true] {
        let dropped = Rc::new(Cell::new(false));
        let source = Faults {
            bytes: Cursor::new(fixture("duplicate")),
            remaining: Rc::new(Cell::new(Some(4))),
            seek_failure: Rc::new(Cell::new(fail_seek)),
            interrupted: false,
            dropped: dropped.clone(),
        };
        assert!(matches!(
            RomFsArchive::open(source, LIMITS),
            Err(RomFsError::Io(_))
        ));
        assert!(dropped.get());
    }
}

static FILE_COUNTER: AtomicUsize = AtomicUsize::new(0);
struct TempFile(std::path::PathBuf);
impl TempFile {
    fn new() -> (Self, File) {
        let path = std::env::temp_dir().join(format!(
            "jinnxd-romfs-{}-{}",
            std::process::id(),
            FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        (Self(path), file)
    }
}
impl Drop for TempFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).unwrap();
    }
}

#[test]
fn sparse_payload_above_four_gib_and_post_open_truncation() {
    let mut bytes = fixture("duplicate");
    let data_offset = wide(&bytes, 0x48);
    let table = wide(&bytes, 0x38) as usize;
    let distant = (1u64 << 32) + 73;
    // Both duplicate records point to the same sparse payload.
    put64(&mut bytes, table + 8, distant - data_offset);
    put64(&mut bytes, table + 16, 4);
    let second = word(&bytes, table + 4) as usize;
    put64(&mut bytes, table + second + 8, distant - data_offset);
    let (_temporary, mut file) = TempFile::new();
    file.write_all(&bytes).unwrap();
    file.seek(SeekFrom::Start(distant)).unwrap();
    file.write_all(b"PAK!").unwrap();
    let truncate = file.try_clone().unwrap();
    let mut archive = RomFsArchive::open(file, LIMITS).unwrap();
    let id = archive.find_file(b"/main").unwrap().unwrap();
    let mut data = [0; 2];
    {
        let mut reader = archive.reader(id).unwrap();
        reader.seek(SeekFrom::Start(1)).unwrap();
        reader.read_exact(&mut data).unwrap();
        assert_eq!(&data, b"AK");
    }
    truncate.set_len(distant + 1).unwrap();
    assert!(
        matches!(archive.read(id, 0, &mut data), Err(RomFsError::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof)
    );
    drop(archive);
    drop(truncate);
}

#[test]
fn sparse_large_file_relative_seek_clipping_and_eof() {
    let mut bytes = fixture("duplicate");
    let data_offset = wide(&bytes, 0x48);
    let table = wide(&bytes, 0x38) as usize;
    let second = word(&bytes, table + 4) as usize;
    let file_start = bytes.len() as u64 + 17;
    let tail_offset = (1u64 << 32) + 42;
    let file_size = tail_offset + 4;
    put64(&mut bytes, table + second + 8, file_start - data_offset);
    put64(&mut bytes, table + second + 16, file_size);

    let (_temporary, mut file) = TempFile::new();
    file.write_all(&bytes).unwrap();
    file.seek(SeekFrom::Start(file_start + tail_offset))
        .unwrap();
    file.write_all(b"TAIL").unwrap();
    let mut archive = RomFsArchive::open(file, LIMITS).unwrap();
    let id = archive.find_file(b"/main").unwrap().unwrap();
    assert_eq!(archive.entry(id).unwrap().size, file_size);
    let mut reader = archive.reader(id).unwrap();
    assert_eq!(
        reader.seek(SeekFrom::Start(tail_offset)).unwrap(),
        tail_offset
    );
    let mut data = [0xcc; 7];
    assert_eq!(reader.read(&mut data).unwrap(), 4);
    assert_eq!(&data, b"TAIL\xcc\xcc\xcc");
    assert_eq!(reader.stream_position().unwrap(), file_size);
    data.fill(0xaa);
    assert_eq!(reader.read(&mut data).unwrap(), 0);
    assert_eq!(data, [0xaa; 7]);
    assert_eq!(reader.stream_position().unwrap(), file_size);
    assert_eq!(reader.seek(SeekFrom::End(-2)).unwrap(), file_size - 2);
    assert_eq!(reader.read(&mut data).unwrap(), 2);
    assert_eq!(&data, b"IL\xaa\xaa\xaa\xaa\xaa");
    assert_eq!(reader.stream_position().unwrap(), file_size);
}

#[test]
fn deep_directory_graphs_are_iterative_and_entry_limited() {
    let count = 10_000usize;
    let offsets: Vec<_> = (0..count)
        .map(|index| if index == 0 { 0 } else { 24 + (index - 1) * 28 })
        .collect();
    let table_size = offsets[count - 1] + 28;
    let mut bytes = vec![0; 84 + table_size + 4];
    put64(&mut bytes, 0, 0x50);
    for (field, value) in [
        (0x08, 80),
        (0x10, 4),
        (0x18, 84),
        (0x20, table_size),
        (0x28, 84 + table_size),
        (0x30, 4),
        (0x38, 88 + table_size),
        (0x40, 0),
        (0x48, 88 + table_size),
    ] {
        put64(&mut bytes, field, value as u64);
    }
    put32(&mut bytes, 80, offsets[count - 1] as u32);
    put32(&mut bytes, 84 + table_size, u32::MAX);
    for index in 0..count {
        let start = 84 + offsets[index];
        put32(&mut bytes, start, offsets[index.saturating_sub(1)] as u32);
        put32(&mut bytes, start + 4, u32::MAX);
        put32(
            &mut bytes,
            start + 8,
            offsets
                .get(index + 1)
                .map_or(u32::MAX, |offset| *offset as u32),
        );
        put32(&mut bytes, start + 12, u32::MAX);
        put32(
            &mut bytes,
            start + 16,
            if index == 0 {
                u32::MAX
            } else {
                offsets[index - 1] as u32
            },
        );
        put32(&mut bytes, start + 20, u32::from(index != 0));
        if index != 0 {
            bytes[start + 24] = b'x';
        }
    }
    let limits = RomFsLimits {
        max_metadata_bytes: bytes.len(),
        max_entries: count,
    };
    let archive = RomFsArchive::open(Cursor::new(bytes.as_slice()), limits).unwrap();
    let mut directory = archive.root();
    let mut observed = 1;
    while let Some(child) = archive.children(directory).unwrap().next() {
        directory = child.id;
        observed += 1;
    }
    assert_eq!(observed, count);
    assert!(matches!(
        RomFsArchive::open(
            Cursor::new(bytes.as_slice()),
            RomFsLimits {
                max_entries: count - 1,
                ..limits
            }
        ),
        Err(RomFsError::MetadataTooLarge)
    ));
    // A long cycle must also fail without recursion or repeated traversal.
    put32(&mut bytes, 84 + offsets[count - 1] + 8, offsets[1] as u32);
    assert!(matches!(
        RomFsArchive::open(Cursor::new(bytes), limits),
        Err(RomFsError::InvalidGraph)
    ));
}

#[test]
fn record_cycles_and_escaping_payloads_are_rejected() {
    let original = fixture("duplicate");
    let dirs = wide(&original, 0x18) as usize;
    let files = wide(&original, 0x38) as usize;
    let next_file = word(&original, files + 4) as usize;
    let child = word(&original, dirs + 8) as usize;
    let grandchild = word(&original, dirs + child + 8);
    for links in [
        vec![(files + next_file + 4, 0)],
        vec![(files + 24, next_file as u32), (files + next_file + 24, 0)],
        vec![(dirs + child, grandchild)],
    ] {
        let mut bytes = original.clone();
        for (offset, value) in links {
            put32(&mut bytes, offset, value);
        }
        assert!(matches!(
            RomFsArchive::open(Cursor::new(bytes), LIMITS),
            Err(RomFsError::InvalidGraph)
        ));
    }
    let mut bytes = original.clone();
    let data_offset = wide(&bytes, 0x48);
    put64(&mut bytes, files + 8, original.len() as u64 - data_offset);
    bytes.extend_from_slice(b"outside payload");
    assert!(RomFsArchive::open(Cursor::new(bytes.as_slice()), LIMITS).is_ok());
    assert!(matches!(
        RomFsArchive::open_range(
            Cursor::new(bytes.as_slice()),
            0..original.len() as u64,
            LIMITS
        ),
        Err(RomFsError::InvalidLayout)
    ));
}
