use super::*;

fn outcome(root: &mut ServiceSession, guest: &mut Guest, bytes: &[u8]) -> DispatchOutcome {
    root.dispatch(
        &Message::decode(bytes).unwrap(),
        CmifAlignment::MessageStart,
        guest,
    )
}
fn path_request(guest: &mut Guest, id: u32, path: &[u8]) -> Vec<u8> {
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x100 + path.len()].copy_from_slice(path);
    request(id, &[], &[(0x100, 0x301)], &[], &[])
}
fn result(root: &mut ServiceSession, guest: &mut Guest, id: u32, path: &[u8]) -> u32 {
    let bytes = path_request(guest, id, path);
    call(root, guest, &bytes).result
}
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

#[test]
fn external_keys_keep_policy_and_seed_identity_checks() {
    let (temp, owners, storage, romfs) = owners("external-policy");
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let mut denied = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    for (id, size) in [(607, 32), (608, 0), (617, 16), (620, 16)] {
        assert_eq!(
            call(
                &mut denied,
                &mut guest,
                &request(id, &vec![0xab; size], &[], &[], &[])
            )
            .result,
            2 | (6400 << 9)
        );
    }
    let flags = (1 << 28) | (1 << 11);
    owners
        .initialize_application(&loaded(43, flags, flags, 1))
        .unwrap();
    let object = owners.proxy().unwrap();
    let mut allowed = session(object.clone());
    for (id, size) in [(607, 32), (608, 0), (617, 16)] {
        assert!(matches!(
            outcome(
                &mut allowed,
                &mut guest,
                &request(id, &vec![0xab; size], &[], &[], &[])
            ),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
    }
    let sd = storage
        .content(jinnxd_filesystem::ContentStorage::SdCard)
        .unwrap();
    sd.create_file("/existing", 4).unwrap();
    sd.open_file("/existing", jinnxd_filesystem::OpenMode::WRITE)
        .unwrap()
        .write(0, b"data", false)
        .unwrap();
    assert_eq!(
        call(
            &mut allowed,
            &mut guest,
            &request(620, &[0xff; 16], &[], &[], &[])
        )
        .result,
        0
    );
    let mut bytes = [0; 4];
    storage
        .content(jinnxd_filesystem::ContentStorage::SdCard)
        .unwrap()
        .open_file("/existing", jinnxd_filesystem::OpenMode::READ)
        .unwrap()
        .read(0, &mut bytes)
        .unwrap();
    assert_eq!(&bytes, b"data");
    object.close().unwrap();
    assert!(matches!(
        outcome(
            &mut allowed,
            &mut guest,
            &request(620, &[0; 16], &[], &[], &[])
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    allowed.close().unwrap();
    denied.close().unwrap();
    drop(sd);
    drop(object);
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn rights_paths_keep_policy_mount_and_file_failure_order() {
    let (temp, owners, storage, romfs) = owners("rights-mounts");
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let mut denied = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    assert_eq!(
        result(&mut denied, &mut guest, 609, b"@UserContent:/bad*name.nca"),
        2 | (6400 << 9)
    );
    assert!(matches!(
        outcome(
            &mut denied,
            &mut guest,
            &request(609, &[], &[(0x4000, 0x301)], &[], &[])
        ),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    owners
        .initialize_application(&loaded(43, 1 << 27, 1 << 27, 1))
        .unwrap();
    let object = owners.proxy().unwrap();
    let mut allowed = session(object.clone());
    for (path, description) in [
        (&b"@UserContent:/dir/"[..], 1002),
        (&b"@UserContent:/bad*name.nca"[..], 6004),
        (&b"@UserContent:/\xff.nca"[..], 6005),
        (&b"@Unknown:/file.nca"[..], 1),
        (&b"@User:/absent.nca"[..], 5320),
        (&b"@UserContent:/absent.nca"[..], 1),
        (&b"@UserContent:/file.txt"[..], 1),
        (&b"@GcN00000001:/file.nca"[..], 2520),
        (&b"@GcX00000001:/file.nca"[..], 6002),
        (&b"@Sdcard:/absent.nca"[..], 5320),
    ] {
        assert_eq!(
            result(&mut allowed, &mut guest, 610, path),
            2 | (description << 9),
            "{path:?}"
        );
    }
    let content = storage
        .content(jinnxd_filesystem::ContentStorage::User)
        .unwrap();
    content.create_file("/file.nca", 4).unwrap();
    for path in [
        b"@UserContent:/file.nca".as_slice(),
        b"@UserContent:/dir/../file.nca",
        b"@UserContent:/dir\\..\\file.nca",
    ] {
        let bytes = path_request(&mut guest, 609, path);
        assert!(
            matches!(
                outcome(&mut allowed, &mut guest, &bytes),
                DispatchOutcome::Fault(ServiceFault::Native(_))
            ),
            "{path:?}"
        );
    }
    object.close().unwrap();
    let bytes = path_request(&mut guest, 609, b"@UserContent:/file.nca");
    assert!(matches!(
        outcome(&mut allowed, &mut guest, &bytes),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert!(matches!(
        outcome(
            &mut allowed,
            &mut guest,
            &request(609, &[], &[(0x4000, 0x301)], &[], &[])
        ),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    allowed.close().unwrap();
    denied.close().unwrap();
    drop(content);
    drop(object);
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn rights_package_open_precedes_mount_permission() {
    let (temp, owners, storage, romfs) = owners("rights-package");
    let path = temp.join("bis/user/Contents");
    std::fs::create_dir_all(&path).unwrap();
    std::fs::write(path.join("base.NSP"), package("inside.nca", b"not an NCA")).unwrap();
    std::fs::write(path.join("bad.nsp"), [0; 16]).unwrap();
    owners
        .initialize_application(&loaded(42, 1 << 27, 1 << 27, 1))
        .unwrap();
    let mut root = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    assert_eq!(
        result(&mut root, &mut guest, 609, b"@User:/missing.nsp/file.nca"),
        2 | (1 << 9)
    );
    for path in [
        b"@UserContent:/base.NSP".as_slice(),
        b"@UserContent:/base.NSP/missing.nca",
        b"@UserContent:/bad.nsp/file.nca",
    ] {
        let bytes = path_request(&mut guest, 610, path);
        assert!(matches!(
            outcome(&mut root, &mut guest, &bytes),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
    }
    assert!(guest.sessions.is_empty());
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn rights_by_program_keeps_missing_resolver_error_priority() {
    let (temp, owners, storage, romfs) = owners("rights-program");
    owners.initialize_application(&loaded(42, 0, 0, 1)).unwrap();
    let mut denied = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    let query = |storage: u64, title: u64| {
        let mut data = storage.to_le_bytes().to_vec();
        data.extend(title.to_le_bytes());
        request(606, &data, &[], &[], &[])
    };
    assert_eq!(
        call(&mut denied, &mut guest, &query(4, 77)).result,
        2 | (6400 << 9)
    );
    owners
        .initialize_application(&loaded(43, 1 << 27, 1 << 27, 1))
        .unwrap();
    let mut root = session(owners.proxy().unwrap());
    for storage in [0, 1, 2, 3, 4, 5, 255, 0x104] {
        assert!(matches!(
            outcome(&mut root, &mut guest, &query(storage, 77)),
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
    }
    assert!(guest.sessions.is_empty());
    root.close().unwrap();
    denied.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn rights_windows_prefixes_keep_drive_and_unc_error_order() {
    let (temp, owners, storage, romfs) = owners("rights-windows");
    owners
        .initialize_application(&loaded(42, 1 << 27, 1 << 27, 1))
        .unwrap();
    let mut root = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    for (path, description) in [
        (&b"0:/file.nca"[..], 1),
        (&b"?:/file.nca"[..], 1),
        (&b"@Host:\\\\bad*\\\\share\\file.nca"[..], 6005),
        (&b"@Host:\\\\bad*\\share\\file.nca"[..], 6004),
        (&b"@Host:\\\\host\\\\share\\file.nca"[..], 6005),
        (&b"@Host:\\\\host\\..\\file.nca"[..], 6005),
    ] {
        assert_eq!(
            result(&mut root, &mut guest, 609, path),
            2 | (description << 9),
            "{path:?}"
        );
    }
    for path in [
        b"@Host:0:/file.nca".as_slice(),
        b"@Host:/?:/file.nca",
        b"@Host:\\\\host\\share\\file.nca",
    ] {
        let bytes = path_request(&mut guest, 610, path);
        assert!(
            matches!(
                outcome(&mut root, &mut guest, &bytes),
                DispatchOutcome::Fault(ServiceFault::Native(_))
            ),
            "{path:?}"
        );
    }
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}
