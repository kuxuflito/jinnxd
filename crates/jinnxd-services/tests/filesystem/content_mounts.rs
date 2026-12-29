use super::*;
use jinnxd_content::nca::{NcaContentType, NcaEncoding};

fn package(name: &str, data: &[u8]) -> Vec<u8> {
    let mut archive = vec![0; 40 + name.len() + 1];
    archive[..4].copy_from_slice(b"PFS0");
    archive[4..8].copy_from_slice(&1u32.to_le_bytes());
    archive[8..12].copy_from_slice(&((name.len() + 1) as u32).to_le_bytes());
    archive[24..32].copy_from_slice(&(data.len() as u64).to_le_bytes());
    archive[40..40 + name.len()].copy_from_slice(name.as_bytes());
    archive.extend_from_slice(data);
    archive
}
fn open_content(root: &mut ServiceSession, guest: &mut Guest, path: &[u8]) -> ServiceReply {
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x100 + path.len()].copy_from_slice(path);
    // Both fields are read and ignored before opening the supplied path.
    let mut data = u32::MAX.to_le_bytes().to_vec();
    data.extend(u64::MAX.to_le_bytes());
    call(root, guest, &request(8, &data, &[(0x100, 0x301)], &[], &[]))
}

#[test]
fn package_mount_keeps_nul_paths_and_file_after_parent_close() {
    let (temp, owners, storage, romfs) = owners("package-path");
    std::fs::create_dir_all(temp.join("sdcard")).unwrap();
    std::fs::write(temp.join("sdcard/base.nsp"), package("version", b"data")).unwrap();
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let object = owners.proxy().unwrap();
    let mut root = session(object.clone());
    object.close().unwrap();
    let mut guest = Guest::new();
    let path = b"@Sdcard:/base.nsp\0";
    let address = guest.memory.len() - path.len();
    guest.memory[address..].copy_from_slice(path);
    let mut data = u32::MAX.to_le_bytes().to_vec();
    data.extend(u64::MAX.to_le_bytes());
    assert_eq!(
        call(
            &mut root,
            &mut guest,
            &request(8, &data, &[(address as u32, 0x301)], &[], &[]),
        )
        .result,
        0,
    );
    let mut mount = guest.sessions.remove(0);
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x109].copy_from_slice(b"/version\0");
    assert_eq!(
        call(
            &mut mount,
            &mut guest,
            &request(8, &1u32.to_le_bytes(), &[(0x100, 0x301)], &[], &[])
        )
        .result,
        0,
    );
    let mut file = guest.sessions.remove(0);
    mount.close().unwrap();
    let mut read = vec![0; 24];
    read[16..24].copy_from_slice(&4i64.to_le_bytes());
    assert_eq!(
        call(
            &mut file,
            &mut guest,
            &request(0, &read, &[], &[], &[(0x800, 4)])
        )
        .data,
        4i64.to_le_bytes(),
    );
    assert_eq!(&guest.memory[0x800..0x804], b"data");
    file.close().unwrap();
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn content_path_keeps_extension_and_partition_guest_errors() {
    let (temp, owners, storage, romfs) = owners("package-errors");
    std::fs::create_dir_all(temp.join("sdcard")).unwrap();
    std::fs::write(temp.join("sdcard/base.NSP"), package("version", b"data")).unwrap();
    std::fs::write(temp.join("sdcard/bad.nsp"), [0; 16]).unwrap();
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let mut root = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    assert_eq!(
        open_content(&mut root, &mut guest, b"@Sdcard:/base.NSP").result,
        2 | (6001 << 9)
    );
    assert_eq!(
        open_content(&mut root, &mut guest, b"@Sdcard:/bad.nsp").result,
        2 | (4644 << 9)
    );
    assert_eq!(
        open_content(&mut root, &mut guest, b"@Sdcard:/absent").result,
        2 | (1 << 9)
    );
    assert_eq!(
        open_content(&mut root, &mut guest, b"@Sdcard:/base.NSP/absent.nca").result,
        2 | (1 << 9)
    );
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x104].copy_from_slice(b"none");
    let mut data = 0u32.to_le_bytes().to_vec();
    data.extend(0u64.to_le_bytes());
    let bytes = request(8, &data, &[(0x100, 0x301)], &[], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        root.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let bytes = request(8, &data, &[(0x4000, 0x301)], &[], &[]);
    let message = Message::decode(&bytes).unwrap();
    assert!(matches!(
        root.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn nca_mount_missing_data_returns_partition_error() {
    let (temp, owners, storage, romfs) = owners_with_options(
        "package-nca",
        LaunchOptions {
            encoding: NcaEncoding::Decrypted,
            ..Default::default()
        },
    );
    std::fs::create_dir_all(temp.join("sdcard")).unwrap();
    let mut nca = vec![0; 0xc00];
    nca[0x200..0x204].copy_from_slice(b"NCA3");
    nca[0x205] = 5;
    nca[0x208..0x210].copy_from_slice(&0xc00u64.to_le_bytes());
    std::fs::write(temp.join("sdcard/empty.nca"), &nca).unwrap();
    std::fs::write(temp.join("sdcard/base.nsp"), package("empty.nca", &nca)).unwrap();
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let mut root = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    for (path, description) in [
        (b"@Sdcard:/empty.nca".as_slice(), 1001),
        (
            b"@Sdcard:/base.nsp/empty.nca".as_slice(),
            if cfg!(windows) { 1 } else { 1001 },
        ),
    ] {
        assert_eq!(
            open_content(&mut root, &mut guest, path).result,
            2 | (description << 9)
        );
        assert!(guest.sessions.is_empty());
    }
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

fn data_nca(title: u64, kind: NcaContentType, payload: &[u8]) -> Vec<u8> {
    use sha2::{Digest, Sha256};
    let mut bytes = vec![0; 0x1000];
    bytes[0x200..0x204].copy_from_slice(b"NCA3");
    bytes[0x205] = kind as u8;
    bytes[0x208..0x210].copy_from_slice(&0x1000u64.to_le_bytes());
    bytes[0x210..0x218].copy_from_slice(&title.to_le_bytes());
    bytes[0x240..0x244].copy_from_slice(&6u32.to_le_bytes());
    bytes[0x244..0x248].copy_from_slice(&8u32.to_le_bytes());
    bytes[0x400..0x402].copy_from_slice(&2u16.to_le_bytes());
    bytes[0x402..0x405].copy_from_slice(&[1, 2, 1]);
    bytes[0x428..0x42c].copy_from_slice(&4096u32.to_le_bytes());
    bytes[0x42c..0x430].copy_from_slice(&2u32.to_le_bytes());
    bytes[0x438..0x440].copy_from_slice(&32u64.to_le_bytes());
    bytes[0x440..0x448].copy_from_slice(&0x200u64.to_le_bytes());
    bytes[0x448..0x450].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes[0xe00..0xe00 + payload.len()].copy_from_slice(payload);
    let digest = Sha256::digest(payload);
    bytes[0xc00..0xc20].copy_from_slice(&digest);
    let digest = Sha256::digest(&bytes[0xc00..0xc20]);
    bytes[0x408..0x428].copy_from_slice(&digest);
    let digest = Sha256::digest(&bytes[0x400..0x600]);
    bytes[0x280..0x2a0].copy_from_slice(&digest);
    bytes
}
fn data_request(storage: u8, title: u64) -> Vec<u8> {
    let mut data = vec![storage, 0, 0, 0, 0, 0, 0, 0];
    data.extend(title.to_le_bytes());
    request(202, &data, &[], &[], &[])
}
fn read_storage(storage: &mut ServiceSession, guest: &mut Guest, expected: &[u8]) {
    let mut data = vec![0; 16];
    data[8..16].copy_from_slice(&(expected.len() as u64).to_le_bytes());
    assert_eq!(
        call(
            storage,
            guest,
            &request(0, &data, &[], &[], &[(0x800, expected.len() as u32)])
        )
        .result,
        0
    );
    assert_eq!(&guest.memory[0x800..0x800 + expected.len()], expected);
}
fn programs() -> Arc<LoadedPrograms> {
    Arc::new(LoadedPrograms::new(
        crate::registry::create(0x1000000).unwrap().kernel.clone(),
    ))
}

#[test]
fn indexed_patch_storage_outlives_proxy_disposal() {
    let programs = programs();
    let mut content = loaded(42, 0, 0, 1);
    Arc::get_mut(&mut content).unwrap().program_index = 3;
    programs.register(99, content, false);
    let (temp, owners, storage, romfs) = owners_with_application_data(
        "program-storage",
        LaunchOptions::default(),
        programs,
        Arc::new(Mutex::new(jinnxd_catalog::AddOnContentCatalog::default())),
        Arc::new(|_, storage| Ok(storage)),
    );
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    romfs
        .set(99, std::io::Cursor::new(b"program".to_vec()))
        .unwrap();
    let object = owners.proxy().unwrap();
    let mut root = session(object.clone());
    object.close().unwrap();
    let mut guest = Guest::new();
    assert_eq!(call(&mut root, &mut guest, &set_process(99)).result, 0);
    for (id, data) in [(205, vec![3]), (203, vec![])] {
        assert_eq!(
            call(&mut root, &mut guest, &request(id, &data, &[], &[], &[])).result,
            0
        );
        let mut child = guest.sessions.remove(0);
        read_storage(&mut child, &mut guest, b"program");
        child.close().unwrap();
    }
    for (pid, index) in [(99, 2), (100, 3)] {
        assert_eq!(call(&mut root, &mut guest, &set_process(pid)).result, 0);
        let bytes = request(205, &[index], &[], &[], &[]);
        let message = Message::decode(&bytes).unwrap();
        assert!(matches!(
            root.dispatch(&message, CmifAlignment::MessageStart, &mut guest),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        assert!(guest.sessions.is_empty());
    }
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn aoc_patch_precedes_storage_check_and_retains_replacement() {
    use jinnxd_filesystem::{Storage, StreamStorage};
    let addons = Arc::new(Mutex::new(jinnxd_catalog::AddOnContentCatalog::default()));
    let calls = Arc::new(Mutex::new(Vec::new()));
    let observed = calls.clone();
    let (temp, owners, storage, romfs) = owners_with_application_data(
        "aoc-storage",
        LaunchOptions {
            encoding: NcaEncoding::Decrypted,
            ..Default::default()
        },
        programs(),
        addons.clone(),
        Arc::new(move |title, source| {
            let mut magic = [0; 4];
            source.read(0, &mut magic).unwrap();
            assert_eq!(&magic, b"PFS0");
            observed.lock().unwrap().push(title);
            Ok(
                Arc::new(StreamStorage::new(std::io::Cursor::new(b"replacement".to_vec())).unwrap())
                    as Arc<dyn Storage>,
            )
        }),
    );
    let title = 0x1234;
    let container = temp.join("dlc.nsp");
    std::fs::write(
        &container,
        package(
            "data.nca",
            &data_nca(
                title,
                NcaContentType::Data,
                &package("version", b"original"),
            ),
        ),
    )
    .unwrap();
    addons
        .lock()
        .unwrap()
        .add(
            title,
            container,
            Some("/data.nca".into()),
            true,
            &mut KeySet::default(),
        )
        .unwrap();
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let object = owners.proxy().unwrap();
    let mut root = session(object.clone());
    object.close().unwrap();
    let mut guest = Guest::new();
    assert_eq!(
        call(&mut root, &mut guest, &data_request(255, title)).result,
        0
    );
    assert_eq!(*calls.lock().unwrap(), vec![title]);
    let mut child = guest.sessions.remove(0);
    root.close().unwrap();
    drop(object);
    drop(owners);
    drop(storage);
    drop(romfs);
    drop(addons);
    read_storage(&mut child, &mut guest, b"replacement");
    child.close().unwrap();
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn aoc_patch_failure_precedes_fallback_without_export() {
    let addons = Arc::new(Mutex::new(jinnxd_catalog::AddOnContentCatalog::default()));
    let (temp, owners, storage, romfs) = owners_with_application_data(
        "aoc-fault",
        LaunchOptions {
            encoding: NcaEncoding::Decrypted,
            ..Default::default()
        },
        programs(),
        addons.clone(),
        Arc::new(|_, _| {
            Err(ServiceFault::Native(Box::new(std::io::Error::other(
                "runtime patch failed",
            ))))
        }),
    );
    let container = temp.join("dlc.nsp");
    std::fs::write(
        &container,
        package(
            "data.nca",
            &data_nca(0x1234, NcaContentType::Data, &package("version", b"data")),
        ),
    )
    .unwrap();
    addons
        .lock()
        .unwrap()
        .add(
            0x1234,
            container,
            Some("/data.nca".into()),
            true,
            &mut KeySet::default(),
        )
        .unwrap();
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let mut root = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    let bytes = data_request(255, 0x1234);
    assert!(matches!(
        root.dispatch(
            &Message::decode(&bytes).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Native(error)) if error.to_string() == "runtime patch failed"
    ));
    assert!(guest.sessions.is_empty());
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    drop(addons);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn installed_public_data_exports_raw_section_without_mods() {
    use jinnxd_catalog::StorageId;
    let temp = std::env::temp_dir().join(format!("jinnxd-data-storage-{}", std::process::id()));
    let storage = Arc::new(EmulatedStorage::new(&temp).unwrap());
    let mut catalog = InstalledCatalog::new(&temp).unwrap();
    let directory = catalog
        .storage_directory(StorageId::System)
        .unwrap()
        .unwrap();
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join("0123456789abcdef0123456789abcdef.nca"),
        data_nca(0x823, NcaContentType::PublicData, b"raw section"),
    )
    .unwrap();
    std::fs::write(
        directory.join("11111111111111111111111111111111.nca"),
        data_nca(0x826, NcaContentType::Meta, b"unparsed metadata"),
    )
    .unwrap();
    let mut no_data = data_nca(0x824, NcaContentType::Data, b"unused");
    no_data[0x240..0x248].fill(0);
    std::fs::write(
        directory.join("abcdef0123456789abcdef0123456789.nca"),
        no_data,
    )
    .unwrap();
    std::fs::write(
        directory.join("fedcba9876543210fedcba9876543210.nca"),
        data_nca(
            0x824,
            NcaContentType::PublicData,
            b"public fallback must not be selected",
        ),
    )
    .unwrap();
    let options = LaunchOptions {
        encoding: NcaEncoding::Decrypted,
        ..Default::default()
    };
    let keys = KeySet::default();
    catalog.refresh(&keys, options).unwrap();
    let content = Arc::new(ContentAccess::new(
        Arc::new(Mutex::new(catalog)),
        Arc::new(RwLock::new(keys)),
        options,
    ));
    let time = Arc::new(FsTime::new());
    let repository = Arc::new(SaveRepository::with_clock(
        storage.clone(),
        time.save_clock(),
    ));
    let owners = Arc::new(FsServices::new(
        time,
        repository,
        content,
        Arc::new(ProcessRomFs::default()),
        programs(),
        Arc::new(Mutex::new(jinnxd_catalog::AddOnContentCatalog::default())),
        Arc::new(|_, _| panic!("installed data must not apply AOC mods")),
    ));
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let mut root = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    assert_eq!(
        call(&mut root, &mut guest, &data_request(3, 0x823)).result,
        0
    );
    let mut child = guest.sessions.remove(0);
    read_storage(&mut child, &mut guest, b"raw section");
    assert!(matches!(
        root.dispatch(
            &Message::decode(&data_request(3, 0x0100000000000802)).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest,
        ),
        DispatchOutcome::Fault(ServiceFault::Native(error))
            if error.is::<jinnxd_services::filesystem::MissingMiiModel>()
    ));
    assert!(guest.sessions.is_empty());
    assert_eq!(
        call(&mut root, &mut guest, &data_request(3, 0x825)).result,
        0xe05
    );
    assert!(guest.sessions.is_empty());
    read_storage(&mut child, &mut guest, b"raw section");
    for bytes in [
        data_request(3, 0x824),
        data_request(255, 0x823),
        data_request(3, 0x826),
        data_request(0, 0x825),
    ] {
        assert!(matches!(
            root.dispatch(
                &Message::decode(&bytes).unwrap(),
                CmifAlignment::MessageStart,
                &mut guest
            ),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
        assert!(guest.sessions.is_empty());
    }
    child.close().unwrap();
    root.close().unwrap();
    drop(owners);
    drop(storage);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn switch2_absent_system_data_mounts_an_empty_romfs() {
    let (temp, owners, storage, romfs) = owners("switch2-system-data");
    let mut guest = Guest::new();
    for (program, result) in [(loaded(42, 0, 0, 1), 0xe05), (switch2_loaded(42), 0)] {
        owners.initialize_application(&program).unwrap();
        let mut root = session(owners.proxy().unwrap());
        let reply = call(&mut root, &mut guest, &data_request(3, 0x0400000000000849));
        assert_eq!(reply.result, result);
        root.close().unwrap();
    }
    // A RomFS header begins with its own size.
    let mut child = guest.sessions.remove(0);
    read_storage(&mut child, &mut guest, &0x50u64.to_le_bytes());
    child.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}
