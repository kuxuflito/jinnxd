use jinnxd_content::partition::{
    PartitionArchive, PartitionError, PartitionFormat, PartitionLimits,
};
use sha2::{Digest, Sha256};
use std::{
    cell::Cell,
    fs::{File, OpenOptions},
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    path::PathBuf,
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
};

const LIMITS: PartitionLimits = PartitionLimits {
    max_metadata_bytes: 4096,
    max_entries: 32,
};

fn put32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn put64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}
fn fixture(entries: &[(&[u8], &[u8])], hashed: bool, target_size: usize) -> Vec<u8> {
    let entry_size = if hashed { 64 } else { 24 };
    let mut bytes = vec![0; 16 + entry_size * entries.len()];
    bytes[..4].copy_from_slice(if hashed { b"HFS0" } else { b"PFS0" });
    put32(&mut bytes, 4, entries.len() as u32);
    let mut names = vec![];
    let mut payload = vec![];
    for (index, (name, data)) in entries.iter().enumerate() {
        let start = 16 + index * entry_size;
        put64(&mut bytes, start, payload.len() as u64);
        put64(&mut bytes, start + 8, data.len() as u64);
        put32(&mut bytes, start + 16, names.len() as u32);
        names.extend_from_slice(name);
        names.push(0);
        if hashed {
            put32(&mut bytes, start + 20, target_size as u32);
            bytes[start + 32..start + 64].copy_from_slice(&Sha256::digest(&data[..target_size]));
        }
        payload.extend_from_slice(data);
    }
    names.extend_from_slice(b"padding");
    put32(&mut bytes, 8, names.len() as u32);
    bytes.extend_from_slice(&names);
    bytes.extend_from_slice(&payload);
    bytes
}

#[test]
fn borrowed_names_preserve_order_duplicates_case_and_raw_bytes() {
    let bytes = fixture(
        &[
            (b"main", b"first"),
            (b"Main", b"case"),
            (b"main", b"last"),
            (b"\xff", b"raw"),
            (b"", b""),
        ],
        false,
        0,
    );
    let mut cursor = Cursor::new(bytes.as_slice());
    cursor.set_position(99);
    let mut archive = PartitionArchive::open(cursor, LIMITS).unwrap();
    assert_eq!(archive.format(), PartitionFormat::Pfs0);
    assert_eq!(
        archive
            .entries()
            .map(|entry| (entry.index, entry.name, entry.size))
            .collect::<Vec<_>>(),
        vec![
            (0, b"main".as_slice(), 5),
            (1, b"Main", 4),
            (2, b"main", 4),
            (3, b"\xff", 3),
            (4, b"", 0)
        ]
    );
    assert_eq!(archive.find(b"main"), Some(0));
    assert_eq!(archive.find(b"Main"), Some(1));
    assert_eq!(archive.find(b"MAIN"), None);
    assert_eq!(archive.find(b"/main"), None);
    assert_eq!(archive.find(b"\xff"), Some(3));
    assert_eq!(archive.find(b""), Some(4));
    let mut data = [0xcc; 8];
    assert_eq!(archive.read(0, 2, &mut data).unwrap(), 3);
    assert_eq!(&data, b"rst\xcc\xcc\xcc\xcc\xcc");
    assert_eq!(archive.read(0, 5, &mut data).unwrap(), 0);
    assert_eq!(archive.read(4, 0, &mut data).unwrap(), 0);
    assert!(matches!(
        archive.read(0, 6, &mut [0]),
        Err(PartitionError::OutOfRange)
    ));
    assert!(matches!(
        archive.read(5, 0, &mut []),
        Err(PartitionError::InvalidEntry)
    ));
}

#[test]
fn empty_archives_and_overlapping_entries_are_usable() {
    let empty = fixture(&[], false, 0);
    let archive = PartitionArchive::open(Cursor::new(&empty), LIMITS).unwrap();
    assert_eq!(archive.entries().len(), 0);
    let mut bytes = fixture(&[(b"a", b"abcd"), (b"b", b"ef")], false, 0);
    put64(&mut bytes, 40, 2); // Entry b aliases the tail of a.
    let mut archive = PartitionArchive::open(Cursor::new(bytes), LIMITS).unwrap();
    let mut data = [0; 2];
    archive.read(1, 0, &mut data).unwrap();
    assert_eq!(&data, b"cd");
}

#[test]
fn malformed_metadata_and_ranges_precede_entry_exposure() {
    let original = fixture(&[(b"main", b"data")], false, 0);
    for length in 0..original.len() {
        assert!(
            PartitionArchive::open(Cursor::new(&original[..length]), LIMITS).is_err(),
            "length {length}"
        );
    }
    let mut bad_magic = original.clone();
    bad_magic[0] = 0;
    assert!(matches!(
        PartitionArchive::open(Cursor::new(bad_magic), LIMITS),
        Err(PartitionError::InvalidMagic)
    ));
    for (field, value) in [(4, u32::MAX), (8, u32::MAX), (32, u32::MAX)] {
        let mut bytes = original.clone();
        put32(&mut bytes, field, value);
        assert!(matches!(
            PartitionArchive::open(Cursor::new(bytes), LIMITS),
            Err(PartitionError::InvalidLayout)
        ));
    }
    for (field, value) in [
        (16, u64::MAX),
        (24, u64::MAX),
        (16, i64::MAX as u64),
        (24, 5),
    ] {
        let mut bytes = original.clone();
        put64(&mut bytes, field, value);
        assert!(matches!(
            PartitionArchive::open(Cursor::new(bytes), LIMITS),
            Err(PartitionError::InvalidLayout)
        ));
    }
    for offset in [12, 13] {
        let mut bytes = original.clone();
        put32(&mut bytes, 32, offset);
        assert!(matches!(
            PartitionArchive::open(Cursor::new(bytes), LIMITS),
            Err(PartitionError::InvalidName)
        ));
    }
    let mut unterminated = original.clone();
    unterminated[44] = b'x';
    assert!(matches!(
        PartitionArchive::open(Cursor::new(unterminated), LIMITS),
        Err(PartitionError::InvalidName)
    ));
    let hfs = fixture(&[(b"main", b"data")], true, 3);
    for field in [36, 40] {
        let mut bytes = hfs.clone();
        if field == 36 {
            put32(&mut bytes, field, u32::MAX);
        } else {
            put64(&mut bytes, field, u64::MAX);
        }
        assert!(matches!(
            PartitionArchive::open(Cursor::new(bytes), LIMITS),
            Err(PartitionError::InvalidLayout)
        ));
    }
}

#[test]
fn caller_limits_bound_metadata_independently_of_payload() {
    let bytes = fixture(&[(b"main", &[7; 8192])], false, 0);
    let metadata_len = bytes.len() - 8192;
    for limits in [
        PartitionLimits {
            max_metadata_bytes: metadata_len - 1,
            max_entries: 1,
        },
        PartitionLimits {
            max_metadata_bytes: metadata_len,
            max_entries: 0,
        },
    ] {
        assert!(matches!(
            PartitionArchive::open(Cursor::new(&bytes), limits),
            Err(PartitionError::MetadataTooLarge)
        ));
    }
    let archive = PartitionArchive::open(
        Cursor::new(bytes),
        PartitionLimits {
            max_metadata_bytes: metadata_len,
            max_entries: 1,
        },
    )
    .unwrap();
    assert_eq!(archive.entries().next().unwrap().size, 8192);
}

struct TemporaryFile(PathBuf);
impl TemporaryFile {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "jinnxd-partition-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        Self(path)
    }
}
impl Drop for TemporaryFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).unwrap();
    }
}

#[test]
fn file_readers_keep_cursors_and_report_later_truncation() {
    let temp = TemporaryFile::new();
    std::fs::write(&temp.0, fixture(&[(b"main", b"abcdef")], false, 0)).unwrap();
    let mut first = PartitionArchive::open(File::open(&temp.0).unwrap(), LIMITS).unwrap();
    let mut second = PartitionArchive::open(File::open(&temp.0).unwrap(), LIMITS).unwrap();
    let mut data = [0; 2];
    first.read(0, 3, &mut data).unwrap();
    assert_eq!(&data, b"de");
    second.read(0, 0, &mut data).unwrap();
    assert_eq!(&data, b"ab");
    first.read(0, 1, &mut data).unwrap();
    assert_eq!(&data, b"bc");
    OpenOptions::new()
        .write(true)
        .open(&temp.0)
        .unwrap()
        .set_len(0)
        .unwrap();
    assert!(
        matches!(first.read(0, 0, &mut data), Err(PartitionError::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof)
    );
}

#[cfg(target_os = "linux")]
#[test]
fn large_sparse_packages_read_only_requested_data() {
    let temp = TemporaryFile::new();
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&temp.0)
        .unwrap();
    let mut bytes = fixture(&[(b"large", b"tail")], false, 0);
    let metadata_len = bytes.len() - 4;
    let offset = (1_u64 << 32) + 17;
    put64(&mut bytes, 16, offset);
    file.write_all(&bytes[..metadata_len]).unwrap();
    file.seek(SeekFrom::Start(metadata_len as u64 + offset))
        .unwrap();
    file.write_all(b"tail").unwrap();
    let mut archive = PartitionArchive::open(
        file,
        PartitionLimits {
            max_metadata_bytes: metadata_len,
            max_entries: 1,
        },
    )
    .unwrap();
    let mut data = [0; 4];
    archive.read(0, 0, &mut data).unwrap();
    assert_eq!(&data, b"tail");
}

// Supplies a metadata prefix and zero-filled payload without allocating an
// archive whose length approaches the format's signed 64-bit limit.
struct VirtualSource {
    prefix: Cursor<Vec<u8>>,
    length: u64,
}

impl Read for VirtualSource {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let position = self.prefix.position();
        if position >= self.length {
            return Ok(0);
        }
        let count = (self.length - position).min(output.len() as u64) as usize;
        if position < self.prefix.get_ref().len() as u64 {
            return self.prefix.read(&mut output[..count]);
        }
        output[..count].fill(0);
        self.prefix.set_position(position + count as u64);
        Ok(count)
    }
}

impl Seek for VirtualSource {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let position = match from {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::Current(offset) => self.prefix.position().checked_add_signed(offset),
            SeekFrom::End(offset) => self.length.checked_add_signed(offset),
        }
        .ok_or(io::ErrorKind::InvalidInput)?;
        self.prefix.set_position(position);
        Ok(position)
    }
}

#[test]
fn entry_reads_reject_signed_overflow_before_clipping() {
    let mut prefix = fixture(&[(b"large", b"")], false, 0);
    let entry_size = i64::MAX as u64 - prefix.len() as u64;
    put64(&mut prefix, 24, entry_size);
    let mut data = vec![0xcc; prefix.len() + 2];
    let source = VirtualSource {
        prefix: Cursor::new(prefix),
        length: i64::MAX as u64,
    };
    let mut archive = PartitionArchive::open(source, LIMITS).unwrap();
    // This offset is inside the entry. The request ends at i64::MAX + 1,
    // so EOF clipping must not turn it into a successful one-byte read.
    let offset = entry_size - 1;
    assert!(matches!(
        archive.read(0, offset, &mut data),
        Err(PartitionError::OutOfRange)
    ));
    assert!(data.iter().all(|byte| *byte == 0xcc));
    assert_eq!(archive.read(0, offset, &mut data[..1]).unwrap(), 1);
    assert_eq!(data[0], 0);
}

#[test]
fn source_length_above_signed_limit_is_rejected() {
    let source = VirtualSource {
        prefix: Cursor::new(fixture(&[(b"main", b"data")], false, 0)),
        length: i64::MAX as u64 + 1,
    };
    assert!(matches!(
        PartitionArchive::open(source, LIMITS),
        Err(PartitionError::InvalidLayout)
    ));
}

struct ShortReader {
    bytes: Cursor<Vec<u8>>,
    interrupt: bool,
    fail: Rc<Cell<Option<usize>>>,
}
impl Read for ShortReader {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if self.fail.get() == Some(0) {
            return Err(io::Error::other("injected failure"));
        }
        self.interrupt = !self.interrupt;
        if self.interrupt {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let len = output.len().min(3);
        if let Some(remaining) = self.fail.get() {
            self.fail.set(Some(remaining - 1));
        }
        self.bytes.read(&mut output[..len])
    }
}
impl Seek for ShortReader {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.bytes.seek(position)
    }
}

#[test]
fn short_interrupted_reads_and_later_io_failures_are_propagated() {
    for hashed in [false, true] {
        let bytes = fixture(&[(b"main", b"abcdefghi")], hashed, 8);
        let fail = Rc::new(Cell::new(None));
        let source = ShortReader {
            bytes: Cursor::new(bytes),
            interrupt: false,
            fail: fail.clone(),
        };
        let mut archive = PartitionArchive::open(source, LIMITS).unwrap();
        let mut data = [0; 5];
        assert_eq!(archive.read(0, 1, &mut data).unwrap(), 5);
        assert_eq!(&data, b"bcdef");
        data.fill(0xcc);
        fail.set(Some(1));
        assert!(
            matches!(archive.read(0, 1, &mut data), Err(PartitionError::Io(error)) if error.kind() == io::ErrorKind::Other)
        );
        if !hashed {
            assert_eq!(&data, b"bcd\xcc\xcc");
        }
    }
}

#[test]
fn hfs_mismatch_clears_only_clipped_destination() {
    let temp = TemporaryFile::new();
    let bytes = fixture(&[(b"main", b"protected-tail")], true, 9);
    let payload_start = (bytes.len() - 14) as u64;
    std::fs::write(&temp.0, &bytes).unwrap();
    let mut archive = PartitionArchive::open(File::open(&temp.0).unwrap(), LIMITS).unwrap();
    let mut data = [0xcc; 16];
    assert_eq!(archive.read(0, 0, &mut data).unwrap(), 14);
    assert_eq!(&data[..14], b"protected-tail");
    let mut writer = OpenOptions::new().write(true).open(&temp.0).unwrap();
    writer.seek(SeekFrom::Start(payload_start)).unwrap();
    writer.write_all(b"X").unwrap();
    assert!(matches!(
        archive.read(0, 0, &mut data),
        Err(PartitionError::HashMismatch)
    ));
    assert_eq!(&data[..14], &[0; 14]);
    assert_eq!(&data[14..], &[0xcc; 2]);
    assert_eq!(archive.read(0, 9, &mut data).unwrap(), 5);
    assert_eq!(&data[..5], b"-tail");
    assert_eq!(archive.read(0, u64::MAX, &mut []).unwrap(), 0);
}

#[test]
fn borrowed_entry_stream_bounds_seeks_and_returns_parent() {
    let bytes = fixture(&[(b"first", b"abc"), (b"second", b"defgh")], false, 0);
    let mut archive = PartitionArchive::open(Cursor::new(bytes), LIMITS).unwrap();
    assert!(matches!(
        archive.reader(2),
        Err(PartitionError::InvalidEntry)
    ));
    {
        let mut reader = archive.reader(0).unwrap();
        let mut output = [0xcc; 7];
        assert_eq!(reader.read(&mut output).unwrap(), 3);
        assert_eq!(output, [b'a', b'b', b'c', 0xcc, 0xcc, 0xcc, 0xcc]);
        assert_eq!(reader.read(&mut output).unwrap(), 0);
        reader.seek(SeekFrom::End(50)).unwrap();
        assert_eq!(reader.read(&mut output).unwrap(), 0);
        assert_eq!(reader.read(&mut []).unwrap(), 0);
        reader.seek(SeekFrom::End(-2)).unwrap();
        for from in [
            SeekFrom::Current(-2),
            SeekFrom::End(-4),
            SeekFrom::Start(u64::MAX),
            SeekFrom::Current(i64::MAX),
        ] {
            assert_eq!(
                reader.seek(from).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(reader.stream_position().unwrap(), 1);
        }
        reader.read_exact(&mut output[..2]).unwrap();
        assert_eq!(&output[..2], b"bc");
        assert_eq!(
            reader.seek(SeekFrom::Start(i64::MAX as u64)).unwrap(),
            i64::MAX as u64
        );
    }
    let mut output = Vec::new();
    archive.reader(1).unwrap().read_to_end(&mut output).unwrap();
    assert_eq!(output, b"defgh");
}

#[test]
fn borrowed_hfs_stream_preserves_hash_rules_and_failure_cursor() {
    let bytes = fixture(&[(b"file", b"abcdefgh")], true, 4);
    let mut archive = PartitionArchive::open(Cursor::new(bytes.clone()), LIMITS).unwrap();
    let mut reader = archive.reader(0).unwrap();
    reader.seek(SeekFrom::Start(2)).unwrap();
    let mut output = [0xcc; 4];
    let error = reader.read(&mut output).unwrap_err();
    assert!(matches!(
        error.get_ref().unwrap().downcast_ref::<PartitionError>(),
        Some(PartitionError::InvalidHashTarget)
    ));
    assert_eq!(reader.stream_position().unwrap(), 2);
    assert_eq!(output, [0xcc; 4]);
    reader.read_exact(&mut output[..2]).unwrap();
    assert_eq!(&output[..2], b"cd");
    let mut corrupt = bytes;
    let payload = corrupt.len() - 8;
    corrupt[payload] ^= 1;
    let mut archive = PartitionArchive::open(Cursor::new(corrupt), LIMITS).unwrap();
    let mut reader = archive.reader(0).unwrap();
    let error = reader.read(&mut output).unwrap_err();
    assert!(matches!(
        error.get_ref().unwrap().downcast_ref::<PartitionError>(),
        Some(PartitionError::HashMismatch)
    ));
    assert_eq!(output, [0; 4]);
    assert_eq!(reader.stream_position().unwrap(), 0);
}
