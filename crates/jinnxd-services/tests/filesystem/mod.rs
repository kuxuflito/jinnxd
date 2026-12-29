use jinnxd_filesystem::{FileSystem, HostFileSystem};
use jinnxd_ipc::*;
use jinnxd_services::filesystem::FileSystemService;
use std::sync::Arc;
mod content;
mod native_receiver;
mod programs;
use native_receiver::NativeReceiver;
mod object_review;
mod reads;

struct Guest {
    memory: Vec<u8>,
    sessions: Vec<ServiceSession>,
}
impl Guest {
    fn new() -> Self {
        Self {
            memory: vec![0xcc; 0x4000],
            sessions: Vec::new(),
        }
    }
}
impl ServiceHost for Guest {
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        let start = address as usize;
        output.copy_from_slice(self.memory.get(start..start + output.len()).ok_or(1u32)?);
        Ok(())
    }
    fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
        let start = address as usize;
        self.memory
            .get_mut(start..start + input.len())
            .ok_or(1u32)?
            .copy_from_slice(input);
        Ok(())
    }
    fn export_session(
        &mut self,
        session: ServiceSession,
        _: SessionExport,
    ) -> Result<u32, ServiceFault> {
        self.sessions.push(session);
        Ok(self.sessions.len() as u32)
    }
}

fn session(object: ServiceObject) -> ServiceSession {
    ServiceSession::new(
        object,
        ServiceProfile::Hle,
        BufferRange {
            address: 0,
            size: 0x8000,
        },
        DomainPool::new(128, 16),
    )
}

// Small guest descriptors keep the fixture's addresses and sizes in the low word.
fn request(
    id: u32,
    data: &[u8],
    pointers: &[(u32, u16)],
    send: &[(u32, u32)],
    receive: &[(u32, u32)],
) -> Vec<u8> {
    let descriptor_end = 8 + pointers.len() * 8 + (send.len() + receive.len()) * 12;
    let raw_start = descriptor_end.next_multiple_of(16);
    let end = (raw_start + 16 + data.len() + 16).next_multiple_of(4);
    let mut bytes = vec![0; end];
    let header = 4
        | ((pointers.len() as u32) << 16)
        | ((send.len() as u32) << 20)
        | ((receive.len() as u32) << 24);
    bytes[..4].copy_from_slice(&header.to_le_bytes());
    bytes[4..8].copy_from_slice(&(((end - descriptor_end) / 4) as u32).to_le_bytes());
    let mut pos = 8;
    for &(address, size) in pointers {
        bytes[pos..pos + 4].copy_from_slice(&(u32::from(size) << 16).to_le_bytes());
        bytes[pos + 4..pos + 8].copy_from_slice(&address.to_le_bytes());
        pos += 8;
    }
    for &(address, size) in send.iter().chain(receive) {
        bytes[pos..pos + 4].copy_from_slice(&size.to_le_bytes());
        bytes[pos + 4..pos + 8].copy_from_slice(&address.to_le_bytes());
        pos += 12;
    }
    bytes[raw_start..raw_start + 4].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[raw_start + 8..raw_start + 12].copy_from_slice(&id.to_le_bytes());
    bytes[raw_start + 16..raw_start + 16 + data.len()].copy_from_slice(data);
    bytes
}
fn call(session: &mut ServiceSession, guest: &mut Guest, bytes: &[u8]) -> ServiceReply {
    let message = Message::decode(bytes).unwrap();
    if message.buffers(BufferKind::Receive).next().is_some()
        && message.buffers(BufferKind::Send).next().is_none()
        && message.pointers().next().is_none()
    {
        return directory_call(session, guest, bytes);
    }
    match session.dispatch(&message, CmifAlignment::MessageStart, guest) {
        DispatchOutcome::Reply(response) => response.reply,
        DispatchOutcome::Fault(fault) => panic!("unexpected host failure: {fault:?}"),
        _ => panic!("expected guest reply"),
    }
}

fn directory_call(directory: &mut ServiceSession, guest: &mut Guest, bytes: &[u8]) -> ServiceReply {
    match NativeReceiver::new().dispatch(directory, guest, bytes) {
        DispatchOutcome::Reply(response) => response.reply,
        DispatchOutcome::Fault(fault) => panic!("unexpected directory failure: {fault:?}"),
        _ => panic!("expected directory reply"),
    }
}

#[test]
fn guest_file_io_preserves_tail_and_close_releases_writer() {
    let temp = std::env::temp_dir().join(format!("jinnxd-fs-{}", std::process::id()));
    std::fs::create_dir_all(&temp).unwrap();
    let fs = Arc::new(HostFileSystem::open(&temp, true).unwrap());
    fs.create_file("/file", 4).unwrap();
    let mut root = session(Arc::new(FileSystemService::new(fs.clone())));
    let mut guest = Guest::new();
    guest.memory[0x100..0x406].fill(0);
    guest.memory[0x100..0x105].copy_from_slice(b"/file");
    let reply = call(
        &mut root,
        &mut guest,
        &request(8, &3u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(guest.sessions.len(), 1);
    let mut file = guest.sessions.remove(0);
    guest.memory[0x500..0x505].copy_from_slice(b"xyBAD");
    let mut args = vec![0; 24];
    args[8..16].copy_from_slice(&1i64.to_le_bytes());
    args[16..24].copy_from_slice(&2i64.to_le_bytes());
    assert_eq!(
        call(
            &mut file,
            &mut guest,
            &request(1, &args, &[], &[(0x500, 5)], &[])
        )
        .result,
        0
    );
    args[8..16].copy_from_slice(&0i64.to_le_bytes());
    args[16..24].copy_from_slice(&8i64.to_le_bytes());
    let reply = call(
        &mut file,
        &mut guest,
        &request(0, &args, &[], &[], &[(0x600, 8)]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 4i64.to_le_bytes());
    assert_eq!(
        &guest.memory[0x600..0x608],
        &[0, b'x', b'y', 0, 0xcc, 0xcc, 0xcc, 0xcc]
    );
    file.close().unwrap();
    assert_eq!(
        std::fs::read(temp.join("file")).unwrap(),
        [0, b'x', b'y', 0]
    );
    drop(root);
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn guest_filesystem_mutations_directory_cursor_and_attributes() {
    let temp = std::env::temp_dir().join(format!("jinnxd-fs-dir-{}", std::process::id()));
    let fs = Arc::new(HostFileSystem::open(&temp, true).unwrap());
    let mut root = session(Arc::new(FileSystemService::new(fs.clone())));
    let mut guest = Guest::new();
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x104].copy_from_slice(b"/dir");
    let path = [(0x100, 0x301)];
    assert_eq!(
        call(&mut root, &mut guest, &request(2, &[], &path, &[], &[])).result,
        0
    );
    assert!(temp.join("dir").is_dir());
    guest.memory[0x100..0x107].copy_from_slice(b"/dir/a\0");
    let mut create = vec![0; 16];
    create[8..].copy_from_slice(&3i64.to_le_bytes());
    assert_eq!(
        call(&mut root, &mut guest, &request(0, &create, &path, &[], &[])).result,
        0
    );
    assert_eq!(std::fs::metadata(temp.join("dir/a")).unwrap().len(), 3);
    guest.memory[0x410..0x711].fill(0);
    guest.memory[0x410..0x416].copy_from_slice(b"/dir/b");
    assert_eq!(
        call(
            &mut root,
            &mut guest,
            &request(5, &[], &[(0x100, 0x301), (0x410, 0x301)], &[], &[])
        )
        .result,
        0
    );
    assert!(!temp.join("dir/a").exists());
    assert!(temp.join("dir/b").exists());
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x104].copy_from_slice(b"/dir");
    assert_eq!(
        call(
            &mut root,
            &mut guest,
            &request(9, &3u32.to_le_bytes(), &path, &[], &[])
        )
        .result,
        0
    );
    let mut directory = guest.sessions.remove(0);
    assert_eq!(
        call(&mut directory, &mut guest, &request(1, &[], &[], &[], &[])).data,
        1i64.to_le_bytes()
    );
    let read = request(0, &[], &[], &[], &[(0x800, 0x315)]);
    assert_eq!(
        directory_call(&mut directory, &mut guest, &read).data,
        1i64.to_le_bytes()
    );
    assert_eq!(guest.memory[0x800], b'b');
    assert_eq!(guest.memory[0x801], 0);
    assert_eq!(&guest.memory[0x802..0x800 + 0x300], &[0xcc; 0x2fe]);
    assert_eq!(guest.memory[0x800 + 0x300], 0);
    #[cfg(not(windows))]
    assert_eq!(guest.memory[0x800 + 0x301], 0);
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        let attr = std::fs::metadata(temp.join("dir/b"))
            .unwrap()
            .file_attributes();
        assert_eq!(guest.memory[0x800 + 0x301], ((attr >> 4) & 3) as u8);
    }
    assert_eq!(&guest.memory[0x800 + 0x302..0x800 + 0x304], &[0xcc; 2]);
    assert_eq!(guest.memory[0x800 + 0x304], 1);
    assert_eq!(&guest.memory[0x800 + 0x305..0x800 + 0x308], &[0xcc; 3]);
    assert_eq!(
        &guest.memory[0x800 + 0x308..0x800 + 0x310],
        &3i64.to_le_bytes()
    );
    assert_eq!(&guest.memory[0x800 + 0x310..0x800 + 0x315], &[0xcc; 5]);
    assert_eq!(
        directory_call(&mut directory, &mut guest, &read).data,
        0i64.to_le_bytes()
    );
    let attributes = call(&mut root, &mut guest, &request(16, &[], &[], &[], &[]));
    assert_eq!(attributes.result, 0);
    assert_eq!(attributes.data.len(), 192);
    assert_eq!(attributes.data, fs.attributes().unwrap().encode());
    assert_eq!(attributes.data[9], 1);
    directory.close().unwrap();
    root.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn file_range_checks_precede_permission_and_outlive_parent() {
    let temp = std::env::temp_dir().join(format!("jinnxd-fs-errors-{}", std::process::id()));
    let fs = Arc::new(HostFileSystem::open(&temp, true).unwrap());
    fs.create_file("/f", 4).unwrap();
    let mut root = session(Arc::new(FileSystemService::new(fs.clone())));
    let mut guest = Guest::new();
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x102].copy_from_slice(b"/f");
    call(
        &mut root,
        &mut guest,
        &request(8, &1u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[]),
    );
    let mut file = guest.sessions.remove(0);
    root.close().unwrap();
    assert_eq!(
        call(&mut file, &mut guest, &request(4, &[], &[], &[], &[])).data,
        4i64.to_le_bytes()
    );
    let mut args = vec![0; 24];
    args[8..16].copy_from_slice(&(-1i64).to_le_bytes());
    args[16..24].copy_from_slice(&8i64.to_le_bytes());
    assert_eq!(
        call(
            &mut file,
            &mut guest,
            &request(1, &args, &[], &[(0x500, 4)], &[])
        )
        .result,
        6061 * 512 + 2
    );
    args[8..16].fill(0);
    assert_eq!(
        call(
            &mut file,
            &mut guest,
            &request(1, &args, &[], &[(0x500, 4)], &[])
        )
        .result,
        6062 * 512 + 2
    );
    args[16..24].copy_from_slice(&1i64.to_le_bytes());
    assert_eq!(
        call(
            &mut file,
            &mut guest,
            &request(1, &args, &[], &[(0x500, 4)], &[])
        )
        .result,
        6203 * 512 + 2
    );
    assert_eq!(
        call(
            &mut file,
            &mut guest,
            &request(3, &(-1i64).to_le_bytes(), &[], &[], &[])
        )
        .result,
        6062 * 512 + 2
    );
    assert_eq!(std::fs::read(temp.join("f")).unwrap(), [0; 4]);
    file.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn storage_reads_clamp_size_and_keep_partial_errors() {
    let romfs = jinnxd_filesystem::ProcessRomFs::default();
    romfs
        .set(42, std::io::Cursor::new(b"abc".to_vec()))
        .unwrap();
    let mut storage = session(Arc::new(jinnxd_services::filesystem::StorageService::new(
        romfs.get(42).unwrap(),
        false,
    )));
    let mut guest = Guest::new();
    assert_eq!(
        call(&mut storage, &mut guest, &request(4, &[], &[], &[], &[])).data,
        3u64.to_le_bytes()
    );
    let mut args = vec![0; 16];
    args[8..16].copy_from_slice(&99u64.to_le_bytes());
    assert_eq!(
        call(
            &mut storage,
            &mut guest,
            &request(0, &args, &[], &[], &[(0x800, 2)])
        )
        .result,
        0
    );
    assert_eq!(&guest.memory[0x800..0x802], b"ab");
    args[8..16].copy_from_slice(&4u64.to_le_bytes());
    assert_eq!(
        call(
            &mut storage,
            &mut guest,
            &request(0, &args, &[], &[], &[(0x900, 6)])
        )
        .result,
        3005 * 512 + 2
    );
    assert_eq!(
        &guest.memory[0x900..0x906],
        &[b'a', b'b', b'c', 0xcc, 0xcc, 0xcc]
    );
    romfs
        .set(42, std::io::Cursor::new(b"replacement".to_vec()))
        .unwrap();
    assert_eq!(
        call(&mut storage, &mut guest, &request(4, &[], &[], &[], &[])).data,
        3u64.to_le_bytes()
    );
    // No receive descriptor is success even when backing is revoked.
    assert_eq!(
        call(&mut storage, &mut guest, &request(0, &args, &[], &[], &[])).result,
        0
    );
    let message_bytes = request(0, &args, &[], &[], &[(0xa00, 4)]);
    assert!(matches!(
        NativeReceiver::new().dispatch(&mut storage, &mut guest, &message_bytes),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    storage.close().unwrap();
}

fn host_root(
    label: &str,
) -> (
    std::path::PathBuf,
    Arc<HostFileSystem>,
    ServiceSession,
    Guest,
) {
    let temp = std::env::temp_dir().join(format!("jinnxd-{label}-{}", std::process::id()));
    let fs = Arc::new(HostFileSystem::open(&temp, true).unwrap());
    let root = session(Arc::new(FileSystemService::new(fs.clone())));
    let mut guest = Guest::new();
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x102].copy_from_slice(b"/f");
    (temp, fs, root, guest)
}
#[test]
fn negative_create_keeps_adapter_size_error() {
    let (temp, fs, mut root, mut guest) = host_root("negative-create");
    let mut args = vec![0; 16];
    args[8..].copy_from_slice(&(-1i64).to_le_bytes());
    let bytes = request(0, &args, &[(0x100, 0x301)], &[], &[]);
    assert_eq!(call(&mut root, &mut guest, &bytes).result, 6062 * 512 + 2);
    assert!(!temp.join("f").exists());
    let mut pfs = vec![0; 16];
    pfs[..4].copy_from_slice(b"PFS0");
    let archive = jinnxd_content::partition::PartitionArchive::open(
        std::io::Cursor::new(pfs),
        jinnxd_content::partition::PartitionLimits {
            max_metadata_bytes: 1024,
            max_entries: 8,
        },
    )
    .unwrap();
    let mut read_only = session(Arc::new(FileSystemService::new(Arc::new(
        jinnxd_filesystem::PartitionFileSystem::new(archive),
    ))));
    assert_eq!(
        call(&mut read_only, &mut guest, &bytes).result,
        6062 * 512 + 2
    );
    root.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}
#[test]
fn guest_path_reads_pointer_tail_before_first_path_struct() {
    let (temp, fs, mut root, mut guest) = host_root("path-tail");
    fs.create_file("/f", 1).unwrap();
    guest.memory[0x3cff..].fill(0);
    guest.memory[0x3cff..0x3d01].copy_from_slice(b"/f");
    let bytes = request(7, &[], &[(0x3cff, 0x302)], &[], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        root.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Host(_))
    ));
    root.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}
fn wrap_first_receive_size(mut bytes: Vec<u8>) -> Vec<u8> {
    // MapAlias size bits32..35 occupy high descriptor word bits24..27.
    bytes[16..20].copy_from_slice(&0x01000000u32.to_le_bytes());
    bytes
}
#[test]
fn guest_file_receive_size_uses_i32_narrowing() {
    let (temp, fs, mut root, mut guest) = host_root("file-wrap");
    fs.create_file("/f", 2).unwrap();
    fs.open_file("/f", jinnxd_filesystem::OpenMode::WRITE)
        .unwrap()
        .write(0, b"ok", false)
        .unwrap();
    call(
        &mut root,
        &mut guest,
        &request(8, &1u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[]),
    );
    let mut file = guest.sessions.remove(0);
    let mut args = vec![0; 24];
    args[16..].copy_from_slice(&2i64.to_le_bytes());
    assert_eq!(
        call(
            &mut file,
            &mut guest,
            &wrap_first_receive_size(request(0, &args, &[], &[], &[(0x800, 8)]))
        )
        .data,
        2i64.to_le_bytes()
    );
    assert_eq!(
        &guest.memory[0x800..0x808],
        &[b'o', b'k', 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc]
    );
    file.close().unwrap();
    root.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}
#[test]
fn guest_directory_receive_size_uses_i32_narrowing() {
    let (temp, fs, mut root, mut guest) = host_root("dir-wrap");
    fs.create_file("/f", 2).unwrap();
    guest.memory[0x101] = 0;
    call(
        &mut root,
        &mut guest,
        &request(9, &3u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[]),
    );
    let mut directory = guest.sessions.remove(0);
    assert_eq!(
        directory_call(
            &mut directory,
            &mut guest,
            &wrap_first_receive_size(request(0, &[], &[], &[], &[(0x800, 0x310)]))
        )
        .data,
        1i64.to_le_bytes()
    );
    assert_eq!(&guest.memory[0x800..0x802], b"f\0");
    directory.close().unwrap();
    root.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn archive_paths_normalize_before_lookup() {
    let mut pfs = vec![0; 48];
    pfs[..4].copy_from_slice(b"PFS0");
    pfs[4..8].copy_from_slice(&1u32.to_le_bytes());
    pfs[8..12].copy_from_slice(&8u32.to_le_bytes());
    pfs[24..32].copy_from_slice(&4u64.to_le_bytes());
    pfs[40..48].copy_from_slice(b"version\0");
    pfs.extend_from_slice(b"data");
    let archive = jinnxd_content::partition::PartitionArchive::open(
        std::io::Cursor::new(pfs),
        jinnxd_content::partition::PartitionLimits {
            max_metadata_bytes: 1024,
            max_entries: 8,
        },
    )
    .unwrap();
    let fs = Arc::new(jinnxd_filesystem::PartitionFileSystem::new(archive));
    assert!(
        fs.open_file("/x/../version", jinnxd_filesystem::OpenMode::READ)
            .is_err()
    );
    let mut root = session(Arc::new(FileSystemService::new(fs)));
    let mut guest = Guest::new();
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x114].copy_from_slice(b"//x/.././version////");
    assert_eq!(
        call(
            &mut root,
            &mut guest,
            &request(8, &1u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0
    );
    assert_eq!(guest.sessions.len(), 1);
    let mut file = guest.sessions.remove(0);
    let mut args = vec![0; 24];
    args[16..].copy_from_slice(&4i64.to_le_bytes());
    assert_eq!(
        call(
            &mut file,
            &mut guest,
            &request(0, &args, &[], &[], &[(0x800, 4)])
        )
        .data,
        4i64.to_le_bytes()
    );
    assert_eq!(&guest.memory[0x800..0x804], b"data");
    file.close().unwrap();
    root.close().unwrap();
}

struct TransientHashStream {
    cursor: std::io::Cursor<Vec<u8>>,
    corrupt_next_payload: bool,
}
impl jinnxd_filesystem::ReadInto for TransientHashStream {}
impl std::io::Read for TransientHashStream {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let start = self.cursor.position();
        let count = std::io::Read::read(&mut self.cursor, bytes)?;
        if self.corrupt_next_payload && start >= 82 && count != 0 {
            bytes[0] ^= 0xff;
            self.corrupt_next_payload = false;
        }
        Ok(count)
    }
}
impl std::io::Seek for TransientHashStream {
    fn seek(&mut self, seek: std::io::SeekFrom) -> std::io::Result<u64> {
        std::io::Seek::seek(&mut self.cursor, seek)
    }
}
#[test]
fn file_read_recovers_after_archive_integrity_failure() {
    use sha2::{Digest, Sha256};
    let mut hfs = vec![0; 82];
    hfs[..4].copy_from_slice(b"HFS0");
    hfs[4..8].copy_from_slice(&1u32.to_le_bytes());
    hfs[8..12].copy_from_slice(&2u32.to_le_bytes());
    hfs[24..32].copy_from_slice(&4u64.to_le_bytes());
    hfs[36..40].copy_from_slice(&4u32.to_le_bytes());
    hfs[48..80].copy_from_slice(&Sha256::digest(b"data"));
    hfs[80] = b'f';
    hfs.extend_from_slice(b"data");
    let archive = jinnxd_content::partition::PartitionArchive::open(
        TransientHashStream {
            cursor: std::io::Cursor::new(hfs),
            corrupt_next_payload: true,
        },
        jinnxd_content::partition::PartitionLimits {
            max_metadata_bytes: 1024,
            max_entries: 8,
        },
    )
    .unwrap();
    let fs = Arc::new(jinnxd_filesystem::PartitionFileSystem::new(archive));
    let mut root = session(Arc::new(FileSystemService::new(fs)));
    let mut guest = Guest::new();
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x102].copy_from_slice(b"/f");
    call(
        &mut root,
        &mut guest,
        &request(8, &1u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[]),
    );
    let mut file = guest.sessions.remove(0);
    let mut args = vec![0; 24];
    args[16..].copy_from_slice(&4u64.to_le_bytes());
    let reply = call(
        &mut file,
        &mut guest,
        &request(0, &args, &[], &[], &[(0x800, 8)]),
    );
    assert_eq!(reply.result, 0);
    assert_eq!(reply.data, 4u64.to_le_bytes());
    assert_eq!(
        &guest.memory[0x800..0x808],
        &[b'd', b'a', b't', b'a', 0xcc, 0xcc, 0xcc, 0xcc]
    );
    file.close().unwrap();
    root.close().unwrap();
}

#[test]
fn guest_short_path_reads_memory_before_struct_validation() {
    let (temp, fs, mut root, mut guest) = host_root("short-path");
    let bytes = request(7, &[], &[(0x4000, 1)], &[], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        root.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Host(_))
    ));
    root.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn guest_rename_reads_both_paths_before_normalization() {
    let (temp, fs, mut root, mut guest) = host_root("rename-path-order");
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x104].copy_from_slice(b"/bad");
    guest.memory[0x104] = b'?';
    for id in [5, 6] {
        let bytes = request(id, &[], &[(0x100, 0x301), (0x4000, 0x301)], &[], &[]);
        let message = Message::decode(&bytes).unwrap();
        assert!(matches!(
            root.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
            DispatchOutcome::Fault(ServiceFault::Host(_))
        ));
    }
    root.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn invalid_utf8_paths_keep_negative_create_error_priority() {
    let (temp, fs, mut root, mut guest) = host_root("invalid-utf8");
    fs.create_file("/\u{fffd}", 1).unwrap();
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x102].copy_from_slice(&[b'/', 0xff]);
    let path = [(0x100, 0x301)];
    assert_eq!(
        call(&mut root, &mut guest, &request(7, &[], &path, &[], &[])).result,
        6005 * 512 + 2
    );
    let mut args = vec![0; 16];
    args[8..].copy_from_slice(&(-1i64).to_le_bytes());
    assert_eq!(
        call(&mut root, &mut guest, &request(0, &args, &path, &[], &[])).result,
        6062 * 512 + 2
    );
    assert!(temp.join("\u{fffd}").is_file());
    root.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn directory_root_and_ancestor_checks_precede_mutation() {
    let (temp, fs, mut host, mut guest) = host_root("directory-guards");
    fs.create_directory("/dir").unwrap();
    fs.create_file("/dir/keep", 1).unwrap();
    let mut pfs = vec![0; 16];
    pfs[..4].copy_from_slice(b"PFS0");
    let archive = jinnxd_content::partition::PartitionArchive::open(
        std::io::Cursor::new(pfs),
        jinnxd_content::partition::PartitionLimits {
            max_metadata_bytes: 1024,
            max_entries: 8,
        },
    )
    .unwrap();
    let mut partition = session(Arc::new(FileSystemService::new(Arc::new(
        jinnxd_filesystem::PartitionFileSystem::new(archive),
    ))));
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x104].copy_from_slice(b"/x/.");
    // Normalize to root before testing either raw owner.
    guest.memory[0x100..0x10a].copy_from_slice(b"/x/.././\0\0");
    for root in [&mut partition, &mut host] {
        assert_eq!(
            call(
                root,
                &mut guest,
                &request(2, &[], &[(0x100, 0x301)], &[], &[])
            )
            .result,
            2 * 512 + 2
        );
        for id in [3, 4] {
            assert_eq!(
                call(
                    root,
                    &mut guest,
                    &request(id, &[], &[(0x100, 0x301)], &[], &[])
                )
                .result,
                6031 * 512 + 2
            );
        }
        for (old, new) in [
            ("/dir", "/dir/sub"),
            ("/dir/sub", "/dir"),
            ("/", "/dir"),
            ("/dir", "/"),
        ] {
            for (address, name) in [(0x100, old), (0x500, new)] {
                guest.memory[address..address + 0x301].fill(0);
                guest.memory[address..address + name.len()].copy_from_slice(name.as_bytes());
            }
            assert_eq!(
                call(
                    root,
                    &mut guest,
                    &request(6, &[], &[(0x100, 0x301), (0x500, 0x301)], &[], &[])
                )
                .result,
                6032 * 512 + 2
            );
        }
        // Restore root path for the next filesystem.
        guest.memory[0x100..0x401].fill(0);
        guest.memory[0x100] = b'/';
    }
    assert!(temp.join("dir/keep").is_file());
    partition.close().unwrap();
    host.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}

mod auxiliary;
mod proxy;

mod save_services;
