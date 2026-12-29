use jinnxd_filesystem::{ContentStream, FsError, Storage, StreamStorage};
use std::io::{Cursor, Read, Seek, SeekFrom};

struct ShortReader(Cursor<Vec<u8>>);
impl Read for ShortReader {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        let n = b.len().min(2);
        self.0.read(&mut b[..n])
    }
}
impl Seek for ShortReader {
    fn seek(&mut self, p: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(p)
    }
}
#[test]
fn stream_storage_keeps_size_and_partial_reads_without_retry() {
    let s = StreamStorage::from_reader(ShortReader(Cursor::new(b"abcd".to_vec()))).unwrap();
    assert_eq!(s.size().unwrap(), 4);
    let mut b = [9; 4];
    assert_eq!(s.read(0, &mut b), Err(FsError::OUT_OF_RANGE));
    assert_eq!(b, [b'a', b'b', 9, 9]);
    assert_eq!(s.read(4, &mut []), Ok(()));
    assert_eq!(s.set_size(1), Err(FsError::NOT_IMPLEMENTED));
}

#[test]
fn content_stream_fills_reads_across_sections() {
    let s = StreamStorage::from_reader(ContentStream::new(ShortReader(Cursor::new(
        b"abcdefg".to_vec(),
    ))))
    .unwrap();
    let mut b = [9; 5];
    assert_eq!(s.read(1, &mut b), Ok(()));
    assert_eq!(&b, b"bcdef");
    let mut tail = [9; 4];
    assert_eq!(s.read(5, &mut tail), Err(FsError::OUT_OF_RANGE));
    assert_eq!(tail, [b'f', b'g', 9, 9]);
}

#[test]
fn reader_adapter_keeps_backing_and_typed_errors() {
    use jinnxd_filesystem::StorageReader;
    use std::sync::Arc;
    let storage: Arc<dyn Storage> =
        Arc::new(StreamStorage::new(Cursor::new(b"abcd".to_vec())).unwrap());
    let mut reader = StorageReader::new(storage.clone());
    drop(storage);
    assert_eq!(reader.seek(SeekFrom::End(-2)).unwrap(), 2);
    let mut b = [9; 4];
    assert_eq!(reader.read(&mut b).unwrap(), 2);
    assert_eq!(b, [b'c', b'd', 9, 9]);
    assert_eq!(
        reader
            .seek(SeekFrom::Current(-10))
            .unwrap_err()
            .get_ref()
            .unwrap()
            .downcast_ref::<FsError>(),
        Some(&FsError::OUT_OF_RANGE)
    );
}

#[test]
fn romfs_replacement_invalidates_reads_and_keeps_cached_size() {
    use jinnxd_filesystem::ProcessRomFs;
    let registry = ProcessRomFs::default();
    registry.set(7, Cursor::new(b"old".to_vec())).unwrap();
    let old = registry.get(7).unwrap();
    registry.set(7, Cursor::new(b"newer".to_vec())).unwrap();
    assert_eq!(old.size().unwrap(), 3);
    assert_eq!(old.read(0, &mut [0; 3]), Err(FsError::CLOSED_STREAM));
    let current = registry.get(7).unwrap();
    let mut b = [0; 5];
    current.read(0, &mut b).unwrap();
    assert_eq!(&b, b"newer");
    registry.remove(7);
    assert!(registry.get(7).is_none());
    assert_eq!(current.read(0, &mut b), Err(FsError::CLOSED_STREAM));
}

#[test]
fn romfs_replacement_unlocks_before_reader_drop() {
    use jinnxd_filesystem::ProcessRomFs;
    use std::sync::{Arc, Weak};
    struct ReentrantReader {
        reader: Cursor<Vec<u8>>,
        registry: Weak<ProcessRomFs>,
    }
    impl Read for ReentrantReader {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            self.reader.read(b)
        }
    }
    impl Seek for ReentrantReader {
        fn seek(&mut self, p: SeekFrom) -> std::io::Result<u64> {
            self.reader.seek(p)
        }
    }
    impl jinnxd_filesystem::ReadInto for ReentrantReader {}
    impl Drop for ReentrantReader {
        fn drop(&mut self) {
            self.registry
                .upgrade()
                .unwrap()
                .set(2, Cursor::new(b"drop".to_vec()))
                .unwrap();
        }
    }
    let registry = Arc::new(ProcessRomFs::default());
    registry
        .set(
            1,
            ReentrantReader {
                reader: Cursor::new(b"old".to_vec()),
                registry: Arc::downgrade(&registry),
            },
        )
        .unwrap();
    let retained = registry.get(1).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = registry.clone();
    let thread = std::thread::spawn(move || {
        worker.set(1, Cursor::new(b"new".to_vec())).unwrap();
        tx.send(()).unwrap();
    });
    rx.recv_timeout(std::time::Duration::from_secs(2))
        .expect("reader destructor reentered a locked registry");
    thread.join().unwrap();
    assert_eq!(registry.get(2).unwrap().size().unwrap(), 4);
    assert_eq!(retained.read(0, &mut [0; 3]), Err(FsError::CLOSED_STREAM));
}

#[test]
fn in_flight_process_read_can_replace_its_source_and_complete() {
    use jinnxd_filesystem::ProcessRomFs;
    use std::sync::{Arc, Weak};
    struct ReentrantRead {
        reader: Cursor<Vec<u8>>,
        registry: Weak<ProcessRomFs>,
    }
    impl Read for ReentrantRead {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            self.registry
                .upgrade()
                .unwrap()
                .set(1, Cursor::new(b"new".to_vec()))
                .unwrap();
            self.reader.read(b)
        }
    }
    impl Seek for ReentrantRead {
        fn seek(&mut self, p: SeekFrom) -> std::io::Result<u64> {
            self.reader.seek(p)
        }
    }
    impl jinnxd_filesystem::ReadInto for ReentrantRead {}
    let registry = Arc::new(ProcessRomFs::default());
    registry
        .set(
            1,
            ReentrantRead {
                reader: Cursor::new(b"old".to_vec()),
                registry: Arc::downgrade(&registry),
            },
        )
        .unwrap();
    let old = registry.get(1).unwrap();
    let retained = old.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let thread = std::thread::spawn(move || {
        let mut b = [0; 3];
        old.read(0, &mut b).unwrap();
        tx.send(b).unwrap();
    });
    assert_eq!(
        &rx.recv_timeout(std::time::Duration::from_secs(2))
            .expect("read retained the revocation lock"),
        b"old"
    );
    thread.join().unwrap();
    assert_eq!(retained.read(0, &mut [0; 3]), Err(FsError::CLOSED_STREAM));
    let mut b = [0; 3];
    registry.get(1).unwrap().read(0, &mut b).unwrap();
    assert_eq!(&b, b"new");
}

#[test]
fn stream_fallback_keeps_error_mutations_and_short_reads() {
    use jinnxd_filesystem::{ReadBuffer, ReadTarget};
    use std::{
        cell::Cell,
        io,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };
    struct Output {
        bytes: [u8; 8],
        snapshotted: Cell<usize>,
        written: usize,
    }
    impl ReadTarget for Output {
        fn len(&self) -> usize {
            self.bytes.len()
        }
        fn read(&self, offset: usize, bytes: &mut [u8]) -> io::Result<()> {
            self.snapshotted.set(self.snapshotted.get() + bytes.len());
            bytes.copy_from_slice(&self.bytes[offset..offset + bytes.len()]);
            Ok(())
        }
        fn write(&mut self, offset: usize, bytes: &[u8]) -> io::Result<()> {
            self.written += bytes.len();
            self.bytes[offset..offset + bytes.len()].copy_from_slice(bytes);
            Ok(())
        }
        fn fill(&mut self, _: usize, _: usize, _: u8) -> io::Result<()> {
            unreachable!()
        }
        fn read_file(&mut self, _: usize, _: usize, _: &mut std::fs::File) -> io::Result<usize> {
            unreachable!()
        }
    }
    struct MutatingReader {
        cursor: Cursor<Vec<u8>>,
        calls: Arc<AtomicUsize>,
        fail: bool,
    }
    impl Read for MutatingReader {
        fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            assert_eq!(bytes.len(), 4);
            bytes[0] = 1;
            bytes[3] = 4;
            if self.fail {
                Err(io::ErrorKind::PermissionDenied.into())
            } else {
                Ok(1)
            }
        }
    }
    impl Seek for MutatingReader {
        fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
            self.cursor.seek(from)
        }
    }
    for fail in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let storage = StreamStorage::from_reader(MutatingReader {
            cursor: Cursor::new(vec![0; 4]),
            calls: calls.clone(),
            fail,
        })
        .unwrap();
        let mut output = Output {
            bytes: [0xcc; 8],
            snapshotted: Cell::new(0),
            written: 0,
        };
        let result = storage.read_into(0, ReadBuffer::new(&mut output).slice(2..6));
        assert!(result.is_err());
        if !fail {
            assert_eq!(result, Err(FsError::OUT_OF_RANGE));
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(output.bytes, [0xcc, 0xcc, 1, 0xcc, 0xcc, 4, 0xcc, 0xcc]);
        assert_eq!(output.snapshotted.get(), 4);
        assert_eq!(output.written, 4);
    }
}
