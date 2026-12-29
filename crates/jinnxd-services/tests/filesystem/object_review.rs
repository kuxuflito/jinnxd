use super::*;
use jinnxd_filesystem::{DirectoryMode, OpenMode};
use jinnxd_services::filesystem::{DirectoryService, FileService};

struct LaterDirectoryFailure {
    source: jinnxd_filesystem::Directory,
    consumed: usize,
}
impl jinnxd_filesystem::DirectorySource for LaterDirectoryFailure {
    fn count(&self) -> jinnxd_filesystem::Result<usize> {
        self.source.count()
    }
    fn read(
        &mut self,
        max: usize,
    ) -> jinnxd_filesystem::Result<Vec<jinnxd_filesystem::DirectoryEntry>> {
        let mut rows = Vec::new();
        self.read_with(max, &mut |row| {
            rows.push(row.clone());
            true
        })?;
        Ok(rows)
    }
    fn read_with(
        &mut self,
        max: usize,
        publish: &mut dyn FnMut(&jinnxd_filesystem::DirectoryEntry) -> bool,
    ) -> jinnxd_filesystem::Result<usize> {
        let mut count = 0;
        for _ in 0..max {
            let next = self.source.read(1)?;
            if next.is_empty() {
                break;
            }
            self.consumed += 1;
            // The iterator has consumed the later row when its native
            // failure escapes; a subsequent read resumes past that row.
            if self.consumed == 2 {
                return Err(jinnxd_filesystem::FsError::CLOSED_STREAM);
            }
            count += 1;
            if !publish(&next[0]) {
                break;
            }
        }
        Ok(count)
    }
}
fn later_directory_failure(staged: bool) {
    let label = if staged { "staged" } else { "direct" };
    let temp = std::env::temp_dir().join(format!(
        "jinnxd-directory-prefix-{label}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&temp).unwrap();
    for name in ["one", "two"] {
        std::fs::write(temp.join(name), b"payload").unwrap();
    }
    let names: Vec<_> = std::fs::read_dir(&temp)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    let fs = Arc::new(HostFileSystem::open(&temp, false).unwrap());
    let expected = fs
        .open_directory("/", DirectoryMode(3))
        .unwrap()
        .read(1)
        .unwrap()
        .remove(0);
    let source = fs.open_directory("/", DirectoryMode(3)).unwrap();
    let directory = jinnxd_filesystem::Directory::from_source(LaterDirectoryFailure {
        source,
        consumed: 0,
    });
    let mut directory = session(Arc::new(DirectoryService::new(directory)));
    let mut receiver = NativeReceiver::new();
    if staged {
        receiver.fragment_memory();
    }
    let mut guest = Guest::new();
    let offset = 0xff0;
    let bytes = request(0, &[], &[], &[], &[(offset, 0x620)]);
    let outcome = receiver.dispatch(&mut directory, &mut guest, &bytes);
    let row = &guest.memory[offset as usize..offset as usize + 0x310];
    let name = names[0].to_str().unwrap().as_bytes();
    assert_eq!(&row[..name.len()], name);
    assert_eq!(row[name.len()], 0);
    assert_eq!(row[0x300], 0);
    assert_eq!(row[0x301], expected.attributes.unwrap());
    assert_eq!(&row[0x302..0x304], &[0xcc; 2]);
    assert_eq!(row[0x304], 1);
    assert_eq!(&row[0x305..0x308], &[0xcc; 3]);
    assert_eq!(&row[0x308..], &7u64.to_le_bytes());
    assert!(
        guest.memory[offset as usize + 0x310..offset as usize + 0x620]
            .iter()
            .all(|&byte| byte == 0xcc)
    );
    assert!(matches!(
        outcome,
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let next = receiver.dispatch(&mut directory, &mut guest, &bytes);
    assert!(
        matches!(next, DispatchOutcome::Reply(ref response) if response.reply.result == 0 && response.reply.data == 0i64.to_le_bytes())
    );
    directory.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}
#[test]
fn later_directory_source_failure_preserves_direct_guest_prefix() {
    later_directory_failure(false);
}
#[test]
fn later_directory_source_failure_commits_staged_guest_prefix() {
    later_directory_failure(true);
}

#[test]
fn filesystem_child_reads_path_before_closed_owner_check() {
    let temp = std::env::temp_dir().join(format!("jinnxd-child-prepare-{}", std::process::id()));
    std::fs::create_dir_all(&temp).unwrap();
    let fs = Arc::new(HostFileSystem::open(&temp, true).unwrap());
    let object = Arc::new(FileSystemService::new(fs.clone()));
    let mut original = session(object);
    let mut retained = original.clone();
    original.close().unwrap();
    let mut guest = Guest::new();
    for id in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14] {
        let data = [0u8; 16];
        let pointers = if matches!(id, 5 | 6) {
            vec![(0x100, 0x301), (0x10000, 0x301)]
        } else {
            vec![(0x10000, 0x301)]
        };
        guest.memory[0x100..0x401].fill(0);
        guest.memory[0x100] = b'x'; // Bad normalization must wait for both reads.
        let bytes = request(id, &data, &pointers, &[], &[]);
        let outcome = retained.dispatch(
            &Message::decode(&bytes).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest,
        );
        assert!(
            matches!(outcome, DispatchOutcome::Fault(ServiceFault::Host(1))),
            "command {id} must read guest path before closed owner"
        );
        let mut data = [0u8; 16];
        data[8..].copy_from_slice(&(-1i64).to_le_bytes());
        let paths = if matches!(id, 5 | 6) {
            vec![(0x100, 0x301), (0x100, 0x301)]
        } else {
            vec![(0x100, 0x301)]
        };
        let bytes = request(id, &data, &paths, &[], &[]);
        let outcome = retained.dispatch(
            &Message::decode(&bytes).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest,
        );
        match outcome {
            DispatchOutcome::Fault(ServiceFault::Native(error)) => {
                assert_eq!(error.to_string(), "closed filesystem object")
            }
            _ => panic!("command {id} must check owner before adapter validation"),
        }
    }
    retained.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn directory_child_acquires_memory_before_closed_owner_check() {
    let temp = std::env::temp_dir().join(format!("jinnxd-dir-prepare-{}", std::process::id()));
    std::fs::create_dir_all(&temp).unwrap();
    let fs = Arc::new(HostFileSystem::open(&temp, false).unwrap());
    let object = Arc::new(DirectoryService::new(
        fs.open_directory("/", DirectoryMode(3)).unwrap(),
    ));
    let mut original = session(object);
    let mut retained = original.clone();
    original.close().unwrap();
    let mut receiver = NativeReceiver::new();
    let bytes = receiver.request(0, 0x310);
    let outcome = retained.dispatch(
        &Message::decode(&bytes).unwrap(),
        CmifAlignment::MessageStart,
        &mut receiver,
    );
    assert!(
        matches!(outcome, DispatchOutcome::Fault(ServiceFault::Host(_))),
        "unmapped receiver must fault before closed directory owner"
    );
    retained.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn retained_file_set_size_reads_scalar_before_closed_owner() {
    let temp = std::env::temp_dir().join(format!("jinnxd-file-prepare-{}", std::process::id()));
    std::fs::create_dir_all(&temp).unwrap();
    let fs = Arc::new(HostFileSystem::open(&temp, true).unwrap());
    fs.create_file("/file", 4).unwrap();
    let file = fs.open_file("/file", OpenMode(3)).unwrap();
    let object = Arc::new(FileService::new(file, fs.clone()));
    let mut original = session(object);
    let mut retained = original.clone();
    original.close().unwrap();
    let mut guest = Guest::new();
    let mut bytes = request(3, &[], &[], &[], &[]);
    bytes.truncate(32);
    bytes[4..8].copy_from_slice(&6u32.to_le_bytes());
    let outcome = retained.dispatch(
        &Message::decode(&bytes).unwrap(),
        CmifAlignment::MessageStart,
        &mut guest,
    );
    match outcome {
        DispatchOutcome::Fault(ServiceFault::Native(error)) => {
            assert_eq!(error.to_string(), "truncated filesystem request")
        }
        _ => panic!("expected truncated size preparation fault"),
    }
    retained.close().unwrap();
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[cfg(unix)]
#[test]
fn host_links_reach_directory_counts_and_receiver_rows() {
    use std::os::unix::fs::symlink;
    let temp = std::env::temp_dir().join(format!("jinnxd-directory-links-{}", std::process::id()));
    std::fs::create_dir_all(temp.join("listing")).unwrap();
    std::fs::create_dir(temp.join("target-dir")).unwrap();
    std::fs::write(temp.join("target-file"), [0; 50]).unwrap();
    for (name, target) in [
        ("live-file", "../target-file"),
        ("broken-file", "../missing-file"),
        ("live-dir", "../target-dir"),
        ("broken-dir", "../missing-dir"),
    ] {
        symlink(target, temp.join("listing").join(name)).unwrap();
    }
    let fs = Arc::new(HostFileSystem::open(&temp, false).unwrap());
    for staged in [false, true] {
        let mut object = session(Arc::new(DirectoryService::new(
            fs.open_directory("/listing", DirectoryMode::ALL).unwrap(),
        )));
        let mut guest = Guest::new();
        let count = object.dispatch(
            &Message::decode(&request(1, &[], &[], &[], &[])).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest,
        );
        assert!(
            matches!(count, DispatchOutcome::Reply(ref response) if response.reply.result == 0 && response.reply.data == 4i64.to_le_bytes())
        );
        let mut receiver = NativeReceiver::new();
        if staged {
            receiver.fragment_memory();
        }
        let offset = 0xff0;
        let outcome = receiver.dispatch(
            &mut object,
            &mut guest,
            &request(0, &[], &[], &[], &[(offset, 4 * 0x310)]),
        );
        assert!(
            matches!(outcome, DispatchOutcome::Reply(ref response) if response.reply.result == 0 && response.reply.data == 4i64.to_le_bytes())
        );
        let mut rows = std::collections::BTreeMap::new();
        for row in guest.memory[offset as usize..offset as usize + 4 * 0x310].chunks_exact(0x310) {
            let end = row.iter().position(|&byte| byte == 0).unwrap();
            let name = std::str::from_utf8(&row[..end]).unwrap().to_owned();
            assert_eq!(&row[0x302..0x304], &[0xcc; 2]);
            assert_eq!(&row[0x305..0x308], &[0xcc; 3]);
            rows.insert(
                name,
                (
                    row[0x301],
                    row[0x304],
                    u64::from_le_bytes(row[0x308..0x310].try_into().unwrap()),
                ),
            );
        }
        assert_eq!(rows["live-file"], (0, 1, b"../target-file".len() as u64));
        assert_eq!(rows["broken-file"], (0, 1, b"../missing-file".len() as u64));
        assert_eq!(rows["live-dir"], (1, 0, 0));
        assert_eq!(rows["broken-dir"], (0, 1, b"../missing-dir".len() as u64));
        object.close().unwrap();
    }
    drop(fs);
    std::fs::remove_dir_all(temp).unwrap();
}
