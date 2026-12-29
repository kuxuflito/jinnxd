use super::*;
use jinnxd_filesystem::{OpenMode, Storage, StreamStorage};
use jinnxd_services::filesystem::{FileService, StorageService};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    io::{self, Cursor, Read, Seek, SeekFrom},
};

struct ReadAllocator;
thread_local! {
    static MEASURING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATED: Cell<usize> = const { Cell::new(0) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}
fn allocation(size: usize) {
    if MEASURING.try_with(Cell::get).unwrap_or(false) {
        ALLOCATED.with(|n| n.set(n.get() + size));
        LARGEST.with(|n| n.set(n.get().max(size)));
    }
}
// The test allocator records sizes without changing allocation behavior.
unsafe impl GlobalAlloc for ReadAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        allocation(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        allocation(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        allocation(size);
        unsafe { System.realloc(pointer, layout, size) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: ReadAllocator = ReadAllocator;
fn measure<T>(operation: impl FnOnce() -> T) -> (T, usize, usize) {
    ALLOCATED.with(|n| n.set(0));
    LARGEST.with(|n| n.set(0));
    MEASURING.with(|n| n.set(true));
    let result = operation();
    MEASURING.with(|n| n.set(false));
    (result, ALLOCATED.with(Cell::get), LARGEST.with(Cell::get))
}
fn read_request(address: u64, length: u32, data: &[u8]) -> Vec<u8> {
    let mut bytes = request(0, data, &[], &[], &[(address as u32, length)]);
    let high = ((address >> 4) & 0xf0000000) | ((address >> 34) & 0x1c);
    bytes[16..20].copy_from_slice(&(high as u32).to_le_bytes());
    bytes
}
#[test]
fn direct_file_and_storage_reads_avoid_payload_staging() {
    use jinnxd_memory::GuestMemory;
    let path = std::env::temp_dir().join(format!("sa5-host-output-{}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    let payload = vec![0x5a; 8192];
    std::fs::write(path.join("file"), &payload).unwrap();
    let filesystem = Arc::new(HostFileSystem::open(&path, false).unwrap());
    for staged in [false, true] {
        for storage in [false, true] {
            let mut receiver = NativeReceiver::new();
            if staged {
                receiver.fragment_memory();
            }
            let address = receiver.heap + 0xff0;
            receiver
                .memory
                .write(address, &vec![0xcc; payload.len() + 8])
                .unwrap();
            let mut args = vec![0; if storage { 16 } else { 24 }];
            let at = args.len() - 8;
            args[at..].copy_from_slice(&(payload.len() as u64).to_le_bytes());
            let mut object = if storage {
                session(Arc::new(StorageService::new(
                    Arc::new(
                        StreamStorage::new(std::fs::File::open(path.join("file")).unwrap())
                            .unwrap(),
                    ),
                    false,
                )))
            } else {
                session(Arc::new(FileService::new(
                    filesystem.open_file("/file", OpenMode::READ).unwrap(),
                    filesystem.clone(),
                )))
            };
            let bytes = read_request(address, payload.len() as u32, &args);
            let message = Message::decode(&bytes).unwrap();
            let (outcome, allocated, largest) =
                measure(|| object.dispatch(&message, CmifAlignment::MessageStart, &mut receiver));
            match outcome {
                DispatchOutcome::Reply(reply) => assert_eq!(reply.reply.result, 0),
                _ => panic!("read failed"),
            }
            if staged {
                assert_eq!(largest, payload.len());
            } else {
                assert!(largest < payload.len());
            }
            eprintln!(
                "storage={storage} staged={staged} payload={} allocated={allocated} largest={largest}",
                payload.len()
            );
            let mut actual = vec![0; payload.len() + 8];
            receiver.memory.read(address, &mut actual).unwrap();
            assert_eq!(&actual[..payload.len()], &payload);
            assert_eq!(&actual[payload.len()..], &[0xcc; 8]);
            object.close().unwrap();
        }
    }
    drop(filesystem);
    std::fs::remove_dir_all(path).unwrap();
}

struct ErrorAfterWrite(Cursor<Vec<u8>>);
impl Read for ErrorAfterWrite {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        output[0] = 0x11;
        output[output.len() - 1] = 0x22;
        Err(io::ErrorKind::PermissionDenied.into())
    }
}
impl Seek for ErrorAfterWrite {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.0.seek(from)
    }
}
#[test]
fn read_error_keeps_mutated_prefix_and_descriptor_suffix() {
    for staged in [false, true] {
        let storage: Arc<dyn Storage> = Arc::new(
            StreamStorage::from_reader(ErrorAfterWrite(Cursor::new(vec![0; 32]))).unwrap(),
        );
        let mut object = session(Arc::new(StorageService::new(storage, false)));
        let mut receiver = NativeReceiver::new();
        if staged {
            receiver.fragment_memory();
        }
        let mut guest = Guest::new();
        let mut args = [0; 16];
        args[8..].copy_from_slice(&32u64.to_le_bytes());
        let bytes = request(0, &args, &[], &[], &[(0xff0, 48)]);
        let outcome = receiver.dispatch(&mut object, &mut guest, &bytes);
        match outcome {
            DispatchOutcome::Reply(reply) => assert_ne!(reply.reply.result, 0),
            _ => panic!("expected mapped filesystem error"),
        }
        assert_eq!(guest.memory[0xff0], 0x11);
        assert_eq!(guest.memory[0x100f], 0x22);
        assert!(guest.memory[0xff1..0x100f].iter().all(|&b| b == 0xcc));
        assert!(guest.memory[0x1010..0x1020].iter().all(|&b| b == 0xcc));
        object.close().unwrap();
    }
}
