use super::*;
use jinnxd_filesystem::{EmulatedStorage, ExtraData};
use jinnxd_ipc::{BufferRange, Message};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_memory::GuestMemory;
use std::sync::atomic::AtomicU64;

// Reuse the native receiving-memory fixture; its BSD/TLS conveniences are unused here.
#[expect(
    dead_code,
    reason = "these unit tests use native receiving memory without the shared BSD request helpers"
)]
mod receiver_fixture {
    use crate as jinnxd_services;
    include!("../../../tests/support/network_receiver.rs");
}
use receiver_fixture::Receiver;

struct ReadFailure {
    inner: Arc<dyn File>,
    error: FsError,
    unmap: Option<(RetainedProcessMemory, u64, u64)>,
}
impl File for ReadFailure {
    fn read(&self, offset: i64, bytes: &mut [u8]) -> jinnxd_filesystem::Result<usize> {
        assert_eq!(self.inner.read(offset, &mut bytes[..4])?, 4);
        if let Some((memory, destination, source)) = &self.unmap {
            memory.unmap_memory(*destination, *source, 0x1000).unwrap();
        }
        Err(self.error)
    }
    fn write(&self, offset: i64, bytes: &[u8], flush: bool) -> jinnxd_filesystem::Result<()> {
        self.inner.write(offset, bytes, flush)
    }
    fn flush(&self) -> jinnxd_filesystem::Result<()> {
        self.inner.flush()
    }
    fn size(&self) -> jinnxd_filesystem::Result<u64> {
        self.inner.size()
    }
    fn set_size(&self, size: i64) -> jinnxd_filesystem::Result<()> {
        self.inner.set_size(size)
    }
}
struct Cache(std::path::PathBuf);
impl Drop for Cache {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}
fn dispatch(
    service: &dyn Service,
    receiver: &mut Receiver,
    command: u32,
    data: &[u8],
    output: Option<u64>,
) -> ServiceReply {
    let mut wire = vec![0; 32];
    wire[..4].copy_from_slice(&4u32.to_le_bytes());
    wire[4..8].copy_from_slice(&6u32.to_le_bytes());
    wire[16..20].copy_from_slice(b"SFCI");
    let message = Message::decode(&wire).unwrap();
    service.dispatch(&mut RequestContext {
        protocol: Protocol::Cmif,
        command_id: command,
        data,
        message: &message,
        objects: vec![],
        buffers: output
            .into_iter()
            .map(|address| BufferRange { address, size: 8 })
            .collect(),
        receive_buffers: vec![],
        publication: None,
        host: receiver,
    })
}
fn opened(receiver: &mut Receiver, label: &str) -> (Cache, Arc<StorageService>, Arc<dyn Service>) {
    let path =
        std::env::temp_dir().join(format!("jinnxd-bcat-read-{}-{label}", std::process::id()));
    let cache = Cache(path.clone());
    let repository = Arc::new(SaveRepository::new(Arc::new(
        EmulatedStorage::new(&path).unwrap(),
    )));
    let attribute = SaveAttribute::new(44, [0, 0], 0, 2, 0, 0);
    let mut extra = ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&PROGRAM_ID.to_le_bytes());
    extra.set_data_size(4096);
    extra.set_journal_size(0x200000);
    repository.create(1, attribute, extra).unwrap();
    let fs = repository.open_filesystem(1, &attribute, false).unwrap();
    for directory in [
        "/directories",
        "/directories/news",
        "/directories/news/files",
    ] {
        fs.create_directory(directory).unwrap();
    }
    let mut metadata = vec![0; 132];
    metadata[..4].copy_from_slice(&1i32.to_le_bytes());
    metadata[4..12].copy_from_slice(b"Data.bin");
    for (path, bytes) in [
        ("/directories/news/files.meta", metadata.as_slice()),
        (
            "/directories/news/files/Data.bin",
            b"prefix data".as_slice(),
        ),
    ] {
        fs.create_file(path, bytes.len() as i64).unwrap();
        let file = fs.open_file(path, OpenMode(3)).unwrap();
        file.write(0, bytes, true).unwrap();
    }
    fs.commit().unwrap();
    drop(fs);
    let owner = Arc::new(BcatServices::new(repository, Arc::new(AtomicU64::new(44))));
    let storage = owner
        .open(44)
        .unwrap_or_else(|_| panic!("fixture cache must mount"));
    let file = dispatch(&*storage, receiver, 0, &[], None)
        .objects
        .remove(0)
        .unwrap();
    let mut names = [0; 64];
    names[..4].copy_from_slice(b"news");
    names[32..40].copy_from_slice(b"Data.bin");
    assert_eq!(dispatch(&*file, receiver, 0, &names, None).result, 0);
    (cache, storage, file)
}
fn failing(
    file: &Arc<dyn Service>,
    error: FsError,
    unmap: Option<(RetainedProcessMemory, u64, u64)>,
) {
    let service = (file.as_ref() as &dyn std::any::Any)
        .downcast_ref::<FileService>()
        .unwrap();
    let mut owner = service.owner.lock().unwrap();
    let open = owner.as_mut().unwrap().open.as_mut().unwrap();
    open.file = Arc::new(ReadFailure {
        inner: open.file.clone(),
        error,
        unmap,
    });
}
#[test]
fn bcat_read_failure_publishes_prefix_and_keeps_tail() {
    for staged in [false, true] {
        for error in [FsError::fs(6005), FsError::CLOSED_STREAM] {
            let mut receiver = Receiver::new();
            let label = format!("{staged}-{error:?}");
            let (_cache, storage, file) = opened(&mut receiver, &label);
            let output = receiver.output(staged);
            receiver.memory.write(output, &[0xa5; 8]).unwrap();
            failing(&file, error, None);
            let reply = dispatch(&*file, &mut receiver, 1, &0i64.to_le_bytes(), Some(output));
            match error {
                FsError::Horizon(code) => {
                    assert_eq!(reply.result, code);
                    assert_eq!(reply.data, 0i64.to_le_bytes());
                }
                _ => {
                    let ServiceFault::Native(cause) = reply.fault.unwrap() else {
                        panic!("backend Native must remain Native")
                    };
                    assert_eq!(*cause.downcast::<FsError>().unwrap(), error);
                }
            }
            let mut bytes = [0; 8];
            receiver.memory.read(output, &mut bytes).unwrap();
            assert_eq!(&bytes[..4], b"pref");
            assert_eq!(&bytes[4..], &[0xa5; 4]);
            file.close().unwrap();
            storage.close().unwrap();
        }
    }
}
#[test]
fn bcat_disposal_fault_overrides_backend_after_prefix_copyback() {
    let mut receiver = Receiver::new();
    let (_cache, storage, file) = opened(&mut receiver, "disposal");
    let output = receiver.output(true);
    receiver.memory.write(output, &[0xa5; 8]).unwrap();
    failing(
        &file,
        FsError::CLOSED_STREAM,
        Some((receiver.memory.clone(), output + 4, receiver.heap + 0x6000)),
    );
    let reply = dispatch(&*file, &mut receiver, 1, &0i64.to_le_bytes(), Some(output));
    let ServiceFault::Host(code) = reply.fault.unwrap() else {
        panic!("writeback memory fault must override backend Native failure")
    };
    assert_eq!(
        code,
        jinnxd_kernel::KernelError::InvalidMemoryState.result_code()
    );
    let mut prefix = [0; 4];
    receiver.memory.read(output, &mut prefix).unwrap();
    assert_eq!(&prefix, b"pref");
    let mut tail = [0; 4];
    receiver
        .memory
        .read(receiver.heap + 0x6000, &mut tail)
        .unwrap();
    assert_eq!(tail, [0xa5; 4]);
    file.close().unwrap();
    storage.close().unwrap();
}
