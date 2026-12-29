use super::*;
use jinnxd_filesystem::BisPartition;

fn mount_path(
    root: &mut ServiceSession,
    guest: &mut Guest,
    partition: i32,
    path: &[u8],
) -> ServiceReply {
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x100 + path.len()].copy_from_slice(path);
    call(
        root,
        guest,
        &request(11, &partition.to_le_bytes(), &[(0x100, 0x301)], &[], &[]),
    )
}
fn fs_path(
    root: &mut ServiceSession,
    guest: &mut Guest,
    id: u32,
    data: &[u8],
    path: &[u8],
) -> ServiceReply {
    guest.memory[0x100..0x401].fill(0);
    guest.memory[0x100..0x100 + path.len()].copy_from_slice(path);
    call(root, guest, &request(id, data, &[(0x100, 0x301)], &[], &[]))
}

#[test]
fn bis_mount_isolates_paths_and_retains_attributes_and_children() {
    let (temp, owners, storage, romfs) = owners("bis-root");
    let base = storage.bis(BisPartition::User).unwrap();
    base.create_directory("/selected😀").unwrap();
    base.create_file("/outside", 0).unwrap();
    owners
        .initialize_application(&loaded(42, 1 << 15, 1 << 15, 1))
        .unwrap();
    let mut root = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    assert_eq!(
        mount_path(
            &mut root,
            &mut guest,
            30,
            "/unused/../selected😀".as_bytes()
        )
        .result,
        0
    );
    let mut mount = guest.sessions.remove(0);
    assert_eq!(
        fs_path(&mut mount, &mut guest, 7, &[], b"/outside").result,
        2 | (1 << 9)
    );
    let mut create = vec![0; 16];
    create[8..16].copy_from_slice(&4i64.to_le_bytes());
    assert_eq!(
        fs_path(&mut mount, &mut guest, 0, &create, b"/inside").result,
        0
    );
    assert!(temp.join("bis/user/selected😀/inside").is_file());
    assert!(!temp.join("bis/user/inside").exists());
    assert_eq!(
        fs_path(&mut mount, &mut guest, 0, &create, b"/../outside").result,
        2 | (6006 << 9)
    );
    assert_eq!(
        std::fs::metadata(temp.join("bis/user/outside"))
            .unwrap()
            .len(),
        0
    );
    let attributes = call(&mut mount, &mut guest, &request(16, &[], &[], &[], &[])).data;
    let before = base.attributes().unwrap().encode();
    let root_utf16 = "/selected😀".encode_utf16().count() as i32;
    for index in [4, 5, 6, 7, 8, 11, 12] {
        assert_eq!(attributes[index], before[index]);
        assert_eq!(
            i32::from_le_bytes(
                attributes[40 + index * 4..44 + index * 4]
                    .try_into()
                    .unwrap()
            ),
            (i32::from_le_bytes(before[40 + index * 4..44 + index * 4].try_into().unwrap())
                - root_utf16)
                .max(0)
        );
    }
    assert_eq!(&attributes[76..84], &before[76..84]);
    assert_eq!(
        fs_path(&mut mount, &mut guest, 8, &3u32.to_le_bytes(), b"/inside").result,
        0
    );
    let mut child = guest.sessions.remove(0);
    mount.close().unwrap();
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    drop(base);
    let mut write = vec![0; 24];
    write[16..24].copy_from_slice(&4i64.to_le_bytes());
    guest.memory[0x800..0x804].copy_from_slice(b"kept");
    assert_eq!(
        call(
            &mut child,
            &mut guest,
            &request(1, &write, &[], &[(0x800, 4)], &[])
        )
        .result,
        0
    );
    child.close().unwrap();
    assert_eq!(
        std::fs::read(temp.join("bis/user/selected😀/inside")).unwrap(),
        b"kept"
    );
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn bis_creation_checks_paths_before_policy() {
    let (temp, owners, storage, romfs) = owners("bis-policy");
    owners
        .initialize_application(&loaded(42, 1 << 15, 1 << 15, 1))
        .unwrap();
    let object = owners.proxy().unwrap();
    let mut root = session(object.clone());
    let mut guest = Guest::new();
    for (partition, path, description) in [
        (32, b"/bad?".as_slice(), 6001),
        (33, b"/bad?", 6004),
        (33, b"", 6001),
        (28, b"/bad?", 6400),
        (29, b"/bad?", 6400),
        (30, b"/missing", 1),
    ] {
        assert_eq!(
            mount_path(&mut root, &mut guest, partition, path).result,
            2 | (description << 9)
        );
        assert!(guest.sessions.is_empty());
    }
    owners
        .initialize_application(&loaded(43, 1 << 2, 1 << 2, 1))
        .unwrap();
    let mut calibration = session(owners.proxy().unwrap());
    assert_eq!(mount_path(&mut calibration, &mut guest, 28, b"").result, 0);
    guest.sessions.remove(0).close().unwrap();
    object.close().unwrap();
    let valid = request(11, &32i32.to_le_bytes(), &[(0x100, 0x301)], &[], &[]);
    assert!(matches!(
        root.dispatch(
            &Message::decode(&valid).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    let unmapped = request(11, &32i32.to_le_bytes(), &[(0x4000, 0x301)], &[], &[]);
    assert!(matches!(
        root.dispatch(
            &Message::decode(&unmapped).unwrap(),
            CmifAlignment::MessageStart,
            &mut guest
        ),
        DispatchOutcome::Fault(ServiceFault::Host(1))
    ));
    calibration.close().unwrap();
    root.close().unwrap();
    drop(object);
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn content_mount_uses_roots_and_card_despite_sd_accessibility() {
    let (temp, owners, storage, romfs) = owners("content-root");
    owners
        .initialize_application(&loaded(42, (1 << 11) | (1 << 21), (1 << 11) | (1 << 21), 1))
        .unwrap();
    let mut root = session(owners.proxy().unwrap());
    let mut guest = Guest::new();
    assert_eq!(
        call(&mut root, &mut guest, &request(630, &[0], &[], &[], &[])).result,
        0
    );
    for (id, directory) in [
        (0u32, "bis/system/Contents"),
        (1, "bis/user/Contents"),
        (2, "sdcard/Nintendo/Contents"),
    ] {
        assert_eq!(
            call(
                &mut root,
                &mut guest,
                &request(110, &id.to_le_bytes(), &[], &[], &[])
            )
            .result,
            0
        );
        let mut mount = guest.sessions.remove(0);
        let create = vec![0; 16];
        assert_eq!(
            fs_path(&mut mount, &mut guest, 0, &create, b"/present").result,
            0
        );
        assert!(temp.join(directory).join("present").is_file());
        mount.close().unwrap();
    }
    assert_eq!(
        call(
            &mut root,
            &mut guest,
            &request(110, &3u32.to_le_bytes(), &[], &[], &[])
        )
        .result,
        2 | (6001 << 9)
    );
    owners.initialize_application(&loaded(43, 0, 0, 1)).unwrap();
    let mut denied = session(owners.proxy().unwrap());
    assert_eq!(
        call(
            &mut denied,
            &mut guest,
            &request(110, &255u32.to_le_bytes(), &[], &[], &[])
        )
        .result,
        2 | (6400 << 9)
    );
    denied.close().unwrap();
    root.close().unwrap();
    drop(owners);
    drop(storage);
    drop(romfs);
    std::fs::remove_dir_all(temp).unwrap();
}
