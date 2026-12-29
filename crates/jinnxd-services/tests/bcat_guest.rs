#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;
use jinnxd_filesystem::{EmulatedStorage, ExtraData, SaveAttribute, SaveRepository};
use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
use jinnxd_kernel::{HostedThread, SvcCall, service_host::HostedRunError};
use jinnxd_services::{network::bcat::BcatServices, sdk::start_bcat};
use std::sync::{
    Arc,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};
use support::{GuestRuntime, request};
const BCAT_PROGRAM: u64 = 0x010000000000000c;
const PORTS: [ServiceName; 4] = [
    ServiceName(*b"bcat:a\0\0"),
    ServiceName(*b"bcat:m\0\0"),
    ServiceName(*b"bcat:u\0\0"),
    ServiceName(*b"bcat:s\0\0"),
];
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Cache {
    path: std::path::PathBuf,
    repository: Arc<SaveRepository>,
    application: Arc<AtomicU64>,
}
impl Cache {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "jinnxd-bcat-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let repository = Arc::new(SaveRepository::new(Arc::new(
            EmulatedStorage::new(&path).unwrap(),
        )));
        Self {
            path,
            repository,
            application: Arc::new(AtomicU64::new(0)),
        }
    }
    fn create(&self, app: u64, owner: u64) {
        let attribute = SaveAttribute::new(app, [0, 0], 0, 2, 0, 0);
        let mut extra = ExtraData::default();
        extra.0[0x40..0x48].copy_from_slice(&owner.to_le_bytes());
        extra.set_data_size(4096);
        extra.set_journal_size(0x200000);
        self.repository.create(1, attribute, extra).unwrap();
    }
    fn services(&self) -> Arc<BcatServices> {
        Arc::new(BcatServices::new(
            self.repository.clone(),
            self.application.clone(),
        ))
    }
}
impl Drop for Cache {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.path).unwrap();
    }
}
fn result(bytes: &[u8]) -> u32 {
    let message = Message::decode(bytes).unwrap();
    let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
    u32::from_le_bytes(raw[8..12].try_into().unwrap())
}
fn handle(bytes: &[u8]) -> u32 {
    Message::decode(bytes)
        .unwrap()
        .move_handles()
        .next()
        .unwrap()
}
fn close(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
    use jinnxd_memory::GuestMemory;
    let context = thread.ipc_context().clone();
    let mut bytes = [0; 0x100];
    bytes[..4].copy_from_slice(&2u32.to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    // CMIF Close disposes the service before closing the server endpoint.
    // CloseHandle alone only signals disconnection and can race resource reuse.
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        u64::from(jinnxd_kernel::KernelError::PortRemoteClosed.result_code())
    );
    close_handle(thread, handle)
}
fn close_handle(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
    assert_eq!(
        thread
            .call(SvcCall::CloseHandle {
                handle: handle as i32
            })?
            .result,
        0
    );
    Ok(())
}
#[test]
fn bcat_creator_uses_loader_pid_and_converts_missing_save() {
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let (client, thread) = runtime.client();
    let current = cache.application.clone();
    let repository = cache.repository.clone();
    runtime.execute(&client, thread, move |thread, sm| {
        let creator = sm.get_service(thread, PORTS[2])?;
        assert_eq!(
            result(&request(thread, creator, 1, &[], true)?),
            122 | (10 << 9)
        );
        let attr = SaveAttribute::new(44, [0, 0], 0, 2, 0, 0);
        let mut extra = ExtraData::default();
        extra.0[0x40..0x48].copy_from_slice(&BCAT_PROGRAM.to_le_bytes());
        extra.set_data_size(4096);
        extra.set_journal_size(0x200000);
        repository.create(1, attr, extra).unwrap();
        current.store(44, Ordering::Release);
        let response = request(thread, creator, 1, &[], true)?;
        assert_eq!(result(&response), 0);
        let storage = handle(&response);
        assert_eq!(
            result(&request(thread, creator, 1, &[], true)?),
            122 | (3 << 9)
        );
        close(thread, storage)?;
        let response = request(thread, creator, 1, &[], true)?;
        assert_eq!(result(&response), 0);
        close(thread, handle(&response))?;
        close(thread, creator)
    });
    owner.shutdown().unwrap();
}
#[test]
fn bcat_creator_checks_permission_before_mount_and_owner() {
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    cache.create(55, BCAT_PROGRAM);
    cache.create(56, 0x1234);
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        for (index, name) in PORTS.into_iter().enumerate() {
            let creator = sm.get_service(thread, name)?;
            assert_eq!(
                result(&request(thread, creator, 2, &999u64.to_le_bytes(), false)?),
                122 | ((if index == 2 { 90 } else { 10 }) << 9)
            );
            if index != 2 {
                let response = request(thread, creator, 2, &55u64.to_le_bytes(), false)?;
                assert_eq!(result(&response), 0);
                close(thread, handle(&response))?;
                assert_eq!(
                    result(&request(thread, creator, 2, &56u64.to_le_bytes(), false)?),
                    2 | (6400 << 9)
                );
            }
            close(thread, creator)?;
        }
        Ok(())
    });
    owner.shutdown().unwrap();
}

fn raw(bytes: &[u8]) -> Vec<u8> {
    Message::decode(bytes)
        .unwrap()
        .cmif_data(CmifAlignment::MessageStart)
        .unwrap()
        .to_vec()
}
fn value64(bytes: &[u8]) -> i64 {
    i64::from_le_bytes(raw(bytes)[16..24].try_into().unwrap())
}
fn value32(bytes: &[u8]) -> i32 {
    i32::from_le_bytes(raw(bytes)[16..20].try_into().unwrap())
}
fn name(value: &[u8]) -> [u8; 32] {
    let mut out = [0; 32];
    out[..value.len()].copy_from_slice(value);
    out
}
fn meta_file(value: &[u8], size: i64, digest: [u8; 16]) -> [u8; 128] {
    let mut entry = [0; 128];
    entry[..32].copy_from_slice(&name(value));
    entry[32..40].copy_from_slice(&7i64.to_le_bytes());
    entry[40..48].copy_from_slice(&size.to_le_bytes());
    entry[48..64].copy_from_slice(&digest);
    entry
}
fn write_file(filesystem: &dyn jinnxd_filesystem::FileSystem, path: &str, bytes: &[u8]) {
    use jinnxd_filesystem::{FsError, OpenMode};
    let file = match filesystem.open_file(path, OpenMode::READ_WRITE) {
        Ok(file) => file,
        Err(FsError::PATH_NOT_FOUND) => {
            filesystem.create_file(path, bytes.len() as i64).unwrap();
            filesystem.open_file(path, OpenMode::READ_WRITE).unwrap()
        }
        Err(error) => panic!("fixture open failed: {error:?}"),
    };
    file.set_size(bytes.len() as i64).unwrap();
    file.write(0, bytes, true).unwrap();
    drop(file);
}
impl Cache {
    fn filesystem(&self, application: u64) -> Arc<dyn jinnxd_filesystem::FileSystem> {
        self.repository
            .open_filesystem(
                1,
                &SaveAttribute::new(application, [0, 0], 0, 2, 0, 0),
                false,
            )
            .unwrap()
    }
    fn seed(&self, application: u64) {
        self.create(application, BCAT_PROGRAM);
        let filesystem = self.filesystem(application);
        for directory in [
            "/directories",
            "/directories/news",
            "/directories/news/files",
        ] {
            filesystem.create_directory(directory).unwrap();
        }
        write_file(
            &*filesystem,
            "/directories/news/files/Data.bin",
            b"delivery bytes",
        );
        let mut files = 1i32.to_le_bytes().to_vec();
        files.extend(meta_file(b"Data.bin", 0x1234, [0x61; 16]));
        write_file(&*filesystem, "/directories/news/files.meta", &files);
        let mut directories = 1i32.to_le_bytes().to_vec();
        let mut row = [0; 64];
        row[..32].copy_from_slice(&name(b"news"));
        directories.extend(row);
        write_file(&*filesystem, "/directories.meta", &directories);
        filesystem.commit().unwrap();
    }
}
fn output_request(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
    data: &[u8],
    address: u64,
    size: u16,
    pointer: bool,
) -> Result<Vec<u8>, HostedRunError> {
    use jinnxd_memory::GuestMemory;
    let context = thread.ipc_context().clone();
    let mut bytes = vec![0; 0x100];
    let raw_words = (32 + data.len()).div_ceil(4) as u32;
    bytes[..4].copy_from_slice(&(4u32 | if pointer { 0 } else { 1 << 24 }).to_le_bytes());
    bytes[4..8].copy_from_slice(&(raw_words | if pointer { 3 << 10 } else { 0 }).to_le_bytes());
    let cmif = if pointer { 16 } else { 32 };
    if pointer {
        let offset = 8 + raw_words as usize * 4;
        bytes[offset..offset + 4].copy_from_slice(&(address as u32).to_le_bytes());
        bytes[offset + 4..offset + 8].copy_from_slice(
            &(((address >> 32) as u32 & 0xffff) | ((size as u32) << 16)).to_le_bytes(),
        );
    } else {
        bytes[8..12].copy_from_slice(&(size as u32).to_le_bytes());
        bytes[12..16].copy_from_slice(&(address as u32).to_le_bytes());
        bytes[16..20].copy_from_slice(
            &((((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2))
                .to_le_bytes(),
        );
    }
    bytes[cmif..cmif + 4].copy_from_slice(b"SFCI");
    bytes[cmif + 8..cmif + 12].copy_from_slice(&command.to_le_bytes());
    bytes[cmif + 16..cmif + 16 + data.len()].copy_from_slice(data);
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        0
    );
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    Ok(bytes)
}
fn heap(thread: &mut HostedThread) -> Result<u64, HostedRunError> {
    let response = thread.call(SvcCall::SetHeapSize { size: 0x200000 })?;
    assert_eq!(response.result, 0);
    Ok(response.outputs[0] + 0x1000)
}
fn storage(
    thread: &mut HostedThread,
    creator: u32,
    application: u64,
) -> Result<u32, HostedRunError> {
    let response = request(thread, creator, 2, &application.to_le_bytes(), false)?;
    assert_eq!(result(&response), 0);
    Ok(handle(&response))
}
#[test]
fn bcat_files_keep_metadata_and_content_after_storage_close() {
    use jinnxd_memory::GuestMemory;
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    cache.seed(44);
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let creator = sm.get_service(thread, PORTS[0])?;
        let storage = storage(thread, creator, 44)?;
        let response = request(thread, storage, 0, &[], false)?;
        assert_eq!(result(&response), 0);
        let file = handle(&response);
        assert_eq!(
            result(&request(thread, file, 2, &[], false)?),
            122 | (7 << 9)
        );
        let mut names = name(b"bad.name").to_vec();
        names.extend(name(b"Data.bin"));
        assert_eq!(
            result(&request(thread, file, 0, &names, false)?),
            122 | (1 << 9)
        );
        names[..32].copy_from_slice(&name(b"news"));
        names[32..].copy_from_slice(&name(b"data.BIN"));
        // Metadata comparison is insensitive; the actual Unix file path is not.
        #[cfg(unix)]
        assert_eq!(
            result(&request(thread, file, 0, &names, false)?),
            2 | (1 << 9)
        );
        names[32..].copy_from_slice(&name(b"Data.bin"));
        assert_eq!(result(&request(thread, file, 0, &names, false)?), 0);
        assert_eq!(value64(&request(thread, file, 2, &[], false)?), 14);
        assert_eq!(
            &raw(&request(thread, file, 3, &[], false)?)[16..32],
            &[0x61; 16]
        );
        names[32..].copy_from_slice(&name(b"bad-name"));
        assert_eq!(
            result(&request(thread, file, 0, &names, false)?),
            122 | (1 << 9)
        );
        names[32..].copy_from_slice(&name(b"Data.bin"));
        assert_eq!(
            result(&request(thread, file, 0, &names, false)?),
            122 | (6 << 9)
        );
        let address = heap(thread)?;
        let context = thread.ipc_context().clone();
        context.process.memory.write(address, &[0xa5; 16]).unwrap();
        let response = output_request(thread, file, 1, &4i64.to_le_bytes(), address, 16, false)?;
        assert_eq!(result(&response), 0);
        assert_eq!(value64(&response), 10);
        let mut bytes = [0; 16];
        context.process.memory.read(address, &mut bytes).unwrap();
        assert_eq!(&bytes[..10], b"very bytes");
        // Receive-only partial pages start cleared by the kernel mapping.
        assert_eq!(&bytes[10..], &[0; 6]);
        context
            .process
            .memory
            .write(address, &[0xa5; 4096])
            .unwrap();
        let response = output_request(thread, file, 1, &4i64.to_le_bytes(), address, 4096, false)?;
        assert_eq!(value64(&response), 10);
        let mut full = [0; 4096];
        context.process.memory.read(address, &mut full).unwrap();
        assert_eq!(&full[..10], b"very bytes");
        assert!(full[10..].iter().all(|&byte| byte == 0xa5));
        close(thread, storage)?;
        assert_eq!(
            value64(&output_request(
                thread,
                file,
                1,
                &0i64.to_le_bytes(),
                address,
                5,
                false
            )?),
            5
        );
        context
            .process
            .memory
            .read(address, &mut bytes[..5])
            .unwrap();
        assert_eq!(&bytes[..5], b"deliv");
        assert_eq!(
            &raw(&request(thread, file, 3, &[], false)?)[16..32],
            &[0x61; 16]
        );
        let reopened = crate::storage(thread, creator, 44)?;
        close(thread, reopened)?;
        close(thread, file)?;
        close(thread, creator)
    });
    owner.shutdown().unwrap();
}
#[test]
fn bcat_directory_repeats_live_metadata_with_cached_count() {
    use jinnxd_memory::GuestMemory;
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    cache.seed(44);
    let fs = cache.filesystem(44);
    let mut metadata = 1i32.to_le_bytes().to_vec();
    metadata.extend(meta_file(b"Data.bin", 0x1234, [0x61; 16]));
    metadata.extend(meta_file(b"other.txt", 99, [0x22; 16]));
    metadata.extend([0xfa; 13]);
    write_file(&*fs, "/directories/news/files.meta", &metadata);
    fs.commit().unwrap();
    drop(fs);
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let repository = cache.repository.clone();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let creator = sm.get_service(thread, PORTS[0])?;
        let storage = storage(thread, creator, 44)?;
        let response = request(thread, storage, 1, &[], false)?;
        assert_eq!(result(&response), 0);
        let directory = handle(&response);
        assert_eq!(
            result(&request(thread, directory, 2, &[], false)?),
            122 | (7 << 9)
        );
        assert_eq!(
            result(&request(thread, directory, 0, &name(b"missing"), false)?),
            122 | (2 << 9)
        );
        assert_eq!(
            result(&request(thread, directory, 0, &name(b"news"), false)?),
            0
        );
        assert_eq!(value32(&request(thread, directory, 2, &[], false)?), 2);
        let address = heap(thread)?;
        let context = thread.ipc_context().clone();
        context.process.memory.write(address, &[0xa5; 128]).unwrap();
        for _ in 0..2 {
            let response = output_request(thread, directory, 1, &[], address, 128, false)?;
            assert_eq!(result(&response), 0);
            assert_eq!(value32(&response), 2);
            let mut entries = [0; 128];
            context.process.memory.read(address, &mut entries).unwrap();
            assert_eq!(&entries[..32], &name(b"Data.bin"));
            assert_eq!(
                i64::from_le_bytes(entries[32..40].try_into().unwrap()),
                0x1234
            );
            assert_eq!(&entries[40..56], &[0x61; 16]);
            assert_eq!(&entries[56..88], &name(b"other.txt"));
            assert_eq!(&entries[112..], &[0; 16]);
        }
        context
            .process
            .memory
            .write(address, &[0xa5; 4096])
            .unwrap();
        assert_eq!(
            value32(&output_request(
                thread,
                directory,
                1,
                &[],
                address,
                4096,
                false
            )?),
            2
        );
        let mut full = [0; 4096];
        context.process.memory.read(address, &mut full).unwrap();
        assert!(full[112..].iter().all(|&byte| byte == 0xa5));
        let fs = repository
            .open_filesystem(1, &SaveAttribute::new(44, [0, 0], 0, 2, 0, 0), false)
            .unwrap();
        let mut current = 1i32.to_le_bytes().to_vec();
        current.extend(meta_file(b"updated", 55, [0x33; 16]));
        write_file(&*fs, "/directories/news/files.meta", &current);
        fs.commit().unwrap();
        drop(fs);
        assert_eq!(value32(&request(thread, directory, 2, &[], false)?), 2);
        assert_eq!(
            value32(&output_request(
                thread,
                directory,
                1,
                &[],
                address,
                128,
                false
            )?),
            1
        );
        context
            .process
            .memory
            .write(address, &[0xa5; 4096])
            .unwrap();
        let response = output_request(thread, storage, 10, &[], address, 4096, false)?;
        assert_eq!(result(&response), 0);
        assert_eq!(value32(&response), 1);
        context.process.memory.read(address, &mut full).unwrap();
        assert_eq!(&full[..5], b"news\0");
        assert!(full[5..].iter().all(|&byte| byte == 0xa5));
        close(thread, storage)?;
        assert_eq!(value32(&request(thread, directory, 2, &[], false)?), 2);
        assert_eq!(
            result(&output_request(
                thread,
                directory,
                1,
                &[],
                address,
                128,
                false
            )?),
            2 | (6905 << 9)
        );
        close(thread, directory)?;
        close(thread, creator)
    });
    owner.shutdown().unwrap();
}
#[test]
fn bcat_sync_returns_done_without_signaling_or_task_storage() {
    use jinnxd_memory::GuestMemory;
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let creator = sm.get_service(thread, PORTS[2])?;
        let response = request(thread, creator, 0, &[], true)?;
        assert_eq!(result(&response), 0);
        let bcat = handle(&response);
        let response = request(thread, bcat, 10100, &[], false)?;
        assert_eq!(result(&response), 0);
        let progress = handle(&response);
        let address = heap(thread)?;
        let context = thread.ipc_context().clone();
        context
            .process
            .memory
            .write(address, &[0xa5; 0x200])
            .unwrap();
        let response = output_request(thread, progress, 1, &[], address, 0x200, true)?;
        assert_eq!(result(&response), 0);
        let mut bytes = [0; 0x200];
        context.process.memory.read(address, &mut bytes).unwrap();
        assert_eq!(u32::from_le_bytes(bytes[..4].try_into().unwrap()), 9);
        assert!(bytes[4..].iter().all(|&value| value == 0));
        let mut events = Vec::new();
        for _ in 0..2 {
            let response = request(thread, progress, 0, &[], false)?;
            assert_eq!(result(&response), 0);
            events.push(
                Message::decode(&response)
                    .unwrap()
                    .copy_handles()
                    .next()
                    .unwrap(),
            );
        }
        close(thread, progress)?;
        for event in events {
            let scratch = context.tls_address + 0x180;
            context
                .process
                .memory
                .write(scratch, &event.to_le_bytes())
                .unwrap();
            assert_eq!(
                thread
                    .call(SvcCall::WaitSynchronization {
                        handles_ptr: scratch,
                        handles_count: 1,
                        timeout: 0
                    })?
                    .result,
                u64::from(jinnxd_kernel::KernelError::TimedOut.result_code())
            );
            close_handle(thread, event)?;
        }
        close(thread, bcat)?;
        close(thread, creator)
    });
    owner.shutdown().unwrap();
    assert!(!cache.path.join("bis/user/save/8000000000000000").exists());
    assert!(!cache.path.join("bis/system/save").exists());
}

#[test]
fn bcat_retained_files_keep_mounts_while_storage_slots_reuse() {
    use jinnxd_memory::GuestMemory;
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    cache.seed(44);
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let creator = sm.get_service(thread, PORTS[0])?;
        let mut files = Vec::new();
        let mut names = name(b"news").to_vec();
        names.extend(name(b"Data.bin"));
        for _ in 0..10 {
            let storage = storage(thread, creator, 44)?;
            let file = handle(&request(thread, storage, 0, &[], false)?);
            assert_eq!(result(&request(thread, file, 0, &names, false)?), 0);
            close(thread, storage)?;
            files.push(file);
        }
        for app in [999u64, 44] {
            assert_eq!(
                result(&request(thread, creator, 2, &app.to_le_bytes(), false)?),
                2 | (6709 << 9)
            );
        }
        close(thread, files.remove(0))?;
        let reopened = storage(thread, creator, 44)?;
        close(thread, reopened)?;
        let address = heap(thread)?;
        let response =
            output_request(thread, files[0], 1, &0i64.to_le_bytes(), address, 14, false)?;
        assert_eq!(result(&response), 0);
        assert_eq!(value64(&response), 14);
        let mut bytes = [0; 14];
        thread
            .ipc_context()
            .process
            .memory
            .read(address, &mut bytes)
            .unwrap();
        assert_eq!(&bytes, b"delivery bytes");
        for file in files {
            close(thread, file)?;
        }
        close(thread, creator)
    });
    owner.shutdown().unwrap();
}

#[test]
fn bcat_storage_and_child_limits_release_independently() {
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    for app in 44..49 {
        cache.create(app, BCAT_PROGRAM);
    }
    cache.create(BCAT_PROGRAM, BCAT_PROGRAM);
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let creator = sm.get_service(thread, PORTS[0])?;
        let zero = storage(thread, creator, 0)?;
        assert_eq!(
            result(&request(thread, creator, 2, &44u64.to_le_bytes(), false)?),
            122 | (3 << 9)
        );
        close(thread, zero)?;
        let mut storages = Vec::new();
        for app in 44..48 {
            storages.push(storage(thread, creator, app)?);
        }
        assert_eq!(
            result(&request(thread, creator, 2, &48u64.to_le_bytes(), false)?),
            122 | (205 << 9)
        );
        assert_eq!(
            result(&request(thread, creator, 2, &44u64.to_le_bytes(), false)?),
            122 | (3 << 9)
        );
        let mut children = Vec::new();
        for command in 0..2 {
            let mut group = Vec::new();
            for _ in 0..8 {
                let response = request(thread, storages[0], command, &[], false)?;
                assert_eq!(result(&response), 0);
                group.push(handle(&response));
            }
            assert_eq!(
                result(&request(thread, storages[0], command, &[], false)?),
                122 | (9 << 9)
            );
            close(thread, group.remove(0))?;
            let response = request(thread, storages[0], command, &[], false)?;
            assert_eq!(result(&response), 0);
            group.push(handle(&response));
            children.extend(group);
        }
        close(thread, storages.remove(0))?;
        let reopened = storage(thread, creator, 44)?;
        close(thread, reopened)?;
        for child in children {
            close(thread, child)?;
        }
        for storage in storages {
            close(thread, storage)?;
        }
        close(thread, creator)
    });
    owner.shutdown().unwrap();
}

#[test]
fn bcat_metadata_errors_precede_data_open_and_skip_partial_rows() {
    use jinnxd_memory::GuestMemory;
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    cache.seed(44);
    let fs = cache.filesystem(44);
    write_file(&*fs, "/directories/news/files.meta", &[1, 0, 0]);
    fs.commit().unwrap();
    drop(fs);
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let repository = cache.repository.clone();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        let creator = sm.get_service(thread, PORTS[0])?;
        let storage = storage(thread, creator, 44)?;
        let file = handle(&request(thread, storage, 0, &[], false)?);
        let mut names = name(b"news").to_vec();
        names.extend(name(b"missing"));
        assert_eq!(
            result(&request(thread, file, 0, &names, false)?),
            122 | (204 << 9)
        );
        let fs = repository
            .open_filesystem(1, &SaveAttribute::new(44, [0, 0], 0, 2, 0, 0), false)
            .unwrap();
        write_file(&*fs, "/directories/news/files.meta", &2i32.to_le_bytes());
        fs.commit().unwrap();
        assert_eq!(
            result(&request(thread, file, 0, &names, false)?),
            122 | (204 << 9)
        );
        let mut bytes = 1i32.to_le_bytes().to_vec();
        bytes.extend(meta_file(b"missing", 17, [0x55; 16]));
        bytes.extend([0x7f; 127]);
        write_file(&*fs, "/directories/news/files.meta", &bytes);
        fs.commit().unwrap();
        assert_eq!(
            result(&request(thread, file, 0, &names, false)?),
            2 | (1 << 9)
        );
        fs.delete_file("/directories/news/files.meta").unwrap();
        fs.commit().unwrap();
        drop(fs);
        assert_eq!(
            result(&request(thread, file, 0, &names, false)?),
            122 | (2 << 9)
        );
        let address = heap(thread)?;
        thread
            .ipc_context()
            .process
            .memory
            .write(address, &[0xa5; 16])
            .unwrap();
        let response = output_request(thread, file, 1, &(-1i64).to_le_bytes(), address, 16, false)?;
        assert_eq!(result(&response), 122 | (7 << 9));
        assert_eq!(value64(&response), 0);
        close(thread, file)?;
        close(thread, storage)?;
        close(thread, creator)
    });
    owner.shutdown().unwrap();
}

#[test]
fn bcat_empty_reads_skip_offset_checks_and_names_end_at_nul() {
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    cache.seed(44);
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let creator = sm.get_service(thread, PORTS[0])?;
        let storage = storage(thread, creator, 44)?;
        let file = handle(&request(thread, storage, 0, &[], false)?);
        let mut names = name(b"news").to_vec();
        names[5..32].fill(0xff);
        let mut filename = name(b"Data.bin");
        filename[9..].fill(0xff);
        names.extend(filename);
        assert_eq!(result(&request(thread, file, 0, &names, false)?), 0);
        let address = heap(thread)?;
        for offset in [-1i64, i64::MAX] {
            let response = output_request(thread, file, 1, &offset.to_le_bytes(), 0, 0, false)?;
            assert_eq!(result(&response), 0);
            assert_eq!(value64(&response), 0);
            let response =
                output_request(thread, file, 1, &offset.to_le_bytes(), address, 1, false)?;
            assert_eq!(result(&response), 2 | (3005 << 9));
            assert_eq!(value64(&response), 0);
        }
        for invalid in [name(b"trailing."), name(b"bad-name"), [b'a'; 32], name(b"")] {
            names[32..].copy_from_slice(&invalid);
            assert_eq!(
                result(&request(thread, file, 0, &names, false)?),
                122 | (1 << 9)
            );
        }
        close(thread, file)?;
        close(thread, storage)?;
        close(thread, creator)
    });
    owner.shutdown().unwrap();
}

#[test]
fn bcat_metadata_caps_at_100_rows_and_preserves_names() {
    use jinnxd_memory::GuestMemory;
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    cache.seed(44);
    let fs = cache.filesystem(44);
    let mut files = 1i32.to_le_bytes().to_vec();
    let mut directories = 1i32.to_le_bytes().to_vec();
    for index in 0..101 {
        let mut entry = meta_file(
            format!("entry{index:03}").as_bytes(),
            100 + index,
            [index as u8; 16],
        );
        entry[9..32].fill(0x7e);
        files.extend(entry);
        let mut row = [0; 64];
        row[..32].copy_from_slice(&name(format!("dir{index:03}").as_bytes()));
        row[7..32].fill(0x7e);
        if index == 99 {
            row[..32].fill(b'a');
        }
        directories.extend(row);
    }
    write_file(&*fs, "/directories/news/files.meta", &files);
    write_file(&*fs, "/directories.meta", &directories);
    fs.commit().unwrap();
    drop(fs);
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let creator = sm.get_service(thread, PORTS[0])?;
        let storage = storage(thread, creator, 44)?;
        let directory = handle(&request(thread, storage, 1, &[], false)?);
        assert_eq!(
            result(&request(thread, directory, 0, &name(b"news"), false)?),
            0
        );
        assert_eq!(value32(&request(thread, directory, 2, &[], false)?), 100);
        let address = heap(thread)?;
        let memory = &thread.ipc_context().process.memory;
        memory.write(address, &[0xa5; 8192]).unwrap();
        let response = output_request(thread, directory, 1, &[], address, 8192, false)?;
        assert_eq!(result(&response), 0);
        assert_eq!(value32(&response), 100);
        let mut bytes = [0; 8192];
        thread
            .ipc_context()
            .process
            .memory
            .read(address, &mut bytes)
            .unwrap();
        assert_eq!(&bytes[99 * 56..99 * 56 + 9], b"entry099\0");
        assert_eq!(&bytes[99 * 56 + 9..99 * 56 + 32], &[0x7e; 23]);
        assert_eq!(
            i64::from_le_bytes(bytes[99 * 56 + 32..99 * 56 + 40].try_into().unwrap()),
            199
        );
        assert!(bytes[5600..].iter().all(|&byte| byte == 0xa5));
        thread
            .ipc_context()
            .process
            .memory
            .write(address, &[0xa5; 4096])
            .unwrap();
        let response = output_request(thread, storage, 10, &[], address, 4096, false)?;
        assert_eq!(result(&response), 0);
        assert_eq!(value32(&response), 100);
        thread
            .ipc_context()
            .process
            .memory
            .read(address, &mut bytes[..4096])
            .unwrap();
        assert_eq!(&bytes[..7], b"dir000\0");
        assert_eq!(&bytes[7..32], &[0xa5; 25]);
        assert_eq!(&bytes[99 * 32..100 * 32], &[b'a'; 32]);
        assert!(bytes[3200..4096].iter().all(|&byte| byte == 0xa5));
        close(thread, directory)?;
        close(thread, storage)?;
        close(thread, creator)
    });
    owner.shutdown().unwrap();
}

#[test]
fn bcat_directory_after_release_uses_slot_one_fallback_mount() {
    use jinnxd_memory::GuestMemory;
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    for app in 44..47 {
        cache.seed(app);
    }
    let fs = cache.filesystem(46);
    let mut metadata = 1i32.to_le_bytes().to_vec();
    metadata.extend(meta_file(b"replacement", 46, [0x46; 16]));
    write_file(&*fs, "/directories/news/files.meta", &metadata);
    fs.commit().unwrap();
    drop(fs);
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let creator = sm.get_service(thread, PORTS[0])?;
        let first = storage(thread, creator, 45)?;
        let original = storage(thread, creator, 44)?;
        let directory = handle(&request(thread, original, 1, &[], false)?);
        assert_eq!(
            result(&request(thread, directory, 0, &name(b"news"), false)?),
            0
        );
        close(thread, original)?;
        let replacement = storage(thread, creator, 46)?;
        let address = heap(thread)?;
        let response = output_request(thread, directory, 1, &[], address, 56, false)?;
        assert_eq!(result(&response), 0);
        assert_eq!(value32(&response), 1);
        let mut bytes = [0; 56];
        thread
            .ipc_context()
            .process
            .memory
            .read(address, &mut bytes)
            .unwrap();
        assert_eq!(&bytes[..32], &name(b"replacement"));
        assert_eq!(i64::from_le_bytes(bytes[32..40].try_into().unwrap()), 46);
        assert_eq!(&bytes[40..], &[0x46; 16]);
        assert_eq!(value32(&request(thread, directory, 2, &[], false)?), 1);
        close(thread, directory)?;
        close(thread, replacement)?;
        close(thread, first)?;
        close(thread, creator)
    });
    owner.shutdown().unwrap();
}

fn control(
    thread: &mut HostedThread,
    handle: u32,
    command: u32,
) -> Result<Vec<u8>, HostedRunError> {
    use jinnxd_memory::GuestMemory;
    let context = thread.ipc_context().clone();
    let mut bytes = vec![0; 0x100];
    bytes[..4].copy_from_slice(&5u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&8u32.to_le_bytes());
    bytes[16..20].copy_from_slice(b"SFCI");
    bytes[24..28].copy_from_slice(&command.to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &bytes)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        0
    );
    context
        .process
        .memory
        .read(context.tls_address, &mut bytes)
        .unwrap();
    Ok(bytes)
}
#[test]
fn bcat_sdk_owns_32_sessions_arenas_and_domains_until_stop() {
    let runtime = GuestRuntime::new();
    let cache = Cache::new();
    let owner = start_bcat(&runtime.processes, cache.services()).unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        let mut roots = Vec::new();
        for port in PORTS {
            for _ in 0..8 {
                let root = sm.get_service(thread, port)?;
                let response = control(thread, root, 3)?;
                assert_eq!(result(&response), 0);
                assert_eq!(
                    u16::from_le_bytes(raw(&response)[16..18].try_into().unwrap()),
                    0x400
                );
                roots.push(root);
            }
        }
        let response = control(thread, roots[0], 0)?;
        assert_eq!(result(&response), 0);
        assert_ne!(value32(&response), 0);
        for root in roots {
            close(thread, root)?;
        }
        Ok(())
    });
    owner.shutdown().unwrap();
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, |thread, sm| {
        for name in PORTS {
            let port = sm.register_service(thread, name, 1, false)?;
            sm.unregister_service(thread, name)?;
            close_handle(thread, port)?;
        }
        Ok(())
    });
}
