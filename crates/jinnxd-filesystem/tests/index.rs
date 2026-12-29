use jinnxd_filesystem::{
    EmulatedStorage, ExtraData, ExtraDataRepairEvent, FileSystem, FsError, OpenMode, SaveAttribute,
    SaveIndex, SaveRepository, SaveValue,
};
mod support;
use std::sync::Arc;
use support::Temp;
/// Runs the extra data repair sweep; true when every reported step succeeded.
fn repair_succeeds(repo: &SaveRepository) -> bool {
    let mut succeeded = true;
    repo.repair_extra_data_with_report(|event| {
        let (ExtraDataRepairEvent::SystemResult { result, .. }
        | ExtraDataRepairEvent::DirectoryResult { result, .. }
        | ExtraDataRepairEvent::EntryResult { result, .. }) = event;
        succeeded &= result.is_ok();
    })
    .unwrap();
    succeeded
}
#[test]
fn archive_decoder_preserves_public_layout_and_reserved_fields() {
    let mut b = b"IMKV\0\0\0\0\x01\0\0\0IMEN\x40\0\0\0\x40\0\0\0".to_vec();
    let mut k = [0u8; 64];
    k[..8].copy_from_slice(&0x101u64.to_le_bytes());
    k[32] = 1;
    k[8] = 9;
    let mut v = [0u8; 64];
    v[0] = 7;
    v[24] = 1;
    v[63] = 0x55;
    b.extend(k);
    b.extend(v);
    let index = SaveIndex::decode(&b, 8).unwrap();
    assert_eq!(index.entries()[0].0.program_id(), 0x101);
    assert_eq!(index.entries()[0].1.save_id(), 7);
    assert_eq!(index.entries()[0].1.0[63], 0x55);
    assert_eq!(index.encode(), b);
    assert!(SaveIndex::decode(&b[..b.len() - 1], 8).is_err());
    assert!(SaveIndex::decode(&b, 0).is_err());
}
#[test]
fn save_repository_creates_compatible_index_and_reopens_commits() {
    let t = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage.clone());
    let a = SaveAttribute::new(0x101, [3, 4], 0, 1, 0, 0);
    let mut e = ExtraData::default();
    e.set_data_size(100);
    let id = repo.create(1, a, e).unwrap();
    assert_eq!(id, 1);
    let fs = repo.open(1, &a, false).unwrap();
    fs.create_file("/f", 3).unwrap();
    fs.open_file("/f", OpenMode::WRITE)
        .unwrap()
        .write(0, b"yes", false)
        .unwrap();
    fs.commit().unwrap();
    drop(fs);
    drop(repo);
    let repo = SaveRepository::new(storage);
    let fs = repo.open(1, &a, false).unwrap();
    assert_eq!(fs.read_extra_data().unwrap().data_size(), 100);
    assert_eq!(
        fs.open_file("/f", OpenMode::READ).unwrap().size().unwrap(),
        3
    );
    drop(fs);
    assert_eq!(
        repo.create(1, a, ExtraData::default()),
        Err(FsError::PATH_EXISTS)
    );
    let bytes = std::fs::read(t.0.join("bis/system/save/8000000000000000/0/imkvdb.arc")).unwrap();
    let index = SaveIndex::decode(&bytes, 4224).unwrap();
    assert_eq!(index.entries()[0].1.size(), 0);
    repo.delete(1, id).unwrap();
    assert!(matches!(
        repo.open(1, &a, false),
        Err(FsError::TARGET_NOT_FOUND)
    ));
    assert!(!t.0.join("bis/user/save/0000000000000001").exists());
}
#[test]
fn live_save_repositories_publish_distinct_dynamic_ids() {
    let directory = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&directory.0).unwrap());
    let first = SaveRepository::new(storage.clone());
    let second = SaveRepository::new(storage);
    assert!(first.list(1).unwrap().is_empty());
    assert!(second.list(1).unwrap().is_empty());
    let save = |title| SaveAttribute::new(title, [0; 2], 0, 3, 0, 0);
    let first_id = first.create(1, save(1), ExtraData::default()).unwrap();
    let second_id = second.create(1, save(2), ExtraData::default()).unwrap();
    assert_ne!(first_id, second_id);
    let rows = first.list(1).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].1.save_id(), first_id);
    assert_eq!(rows[1].1.save_id(), second_id);
}

#[test]
fn index_orders_attributes_by_numeric_value() {
    let mut index = SaveIndex::default();
    let a = SaveAttribute::new(256, [0, 1], 0, 1, 0, 0);
    let b = SaveAttribute::new(1, [0, 1], 0, 1, 0, 0);
    index.insert(a, SaveValue::new(1, 1)).unwrap();
    index.insert(b, SaveValue::new(2, 1)).unwrap();
    assert_eq!(index.entries()[0].0.program_id(), 1);
}
#[test]
fn repair_recreates_indexed_and_known_system_save_directories() {
    let t = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage.clone());
    let a = SaveAttribute::new(0x201, [8, 9], 0, 1, 0, 0);
    let id = repo.create(1, a, ExtraData::default()).unwrap();
    std::fs::remove_dir_all(t.0.join(format!("bis/user/save/{id:016x}"))).unwrap();
    let legacy = t.0.join("bis/system/save/8000000000000030/0");
    std::fs::create_dir_all(&legacy).unwrap();
    std::fs::write(legacy.join("profile"), b"legacy").unwrap();
    assert!(repair_succeeds(&repo));
    let f = repo.open(1, &a, false).unwrap();
    assert_eq!(f.read_extra_data().unwrap().owner_id(), 0x201);
    drop(f);
    let system = repo.open_id(0, 0x8000000000000030, 0, false).unwrap();
    assert_eq!(
        system.read_extra_data().unwrap().owner_id(),
        0x010000000000001f
    );
    assert!(system.entry_type("/profile").is_ok());
}
#[test]
fn static_save_records_keep_locations_and_restart_policy() {
    let t = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage.clone());
    let system = SaveAttribute::new(0, [0, 0], 0x8000000000001234, 0, 0, 0);
    assert_eq!(
        repo.create(2, system, ExtraData::default()).unwrap(),
        0x8000000000001234
    );
    assert!(t.0.join("sdcard/Nintendo/save/8000000000001234/0").exists());
    let a = SaveAttribute::new(9, [0, 0], 0, 4, 0, 0);
    let id = repo.create(3, a, ExtraData::default()).unwrap();
    assert_eq!(id, 0x4000000000000000);
    assert!(t.0.join("bis/user/temp/4000000000000000/1").exists());
    drop(repo);
    assert!(matches!(
        SaveRepository::new(storage).open(3, &a, false),
        Err(FsError::TARGET_NOT_FOUND)
    ));
}
#[test]
fn save_meta_directory_and_masked_extra_data_persist() {
    let t = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage);
    let a = SaveAttribute::new(0x101, [1, 2], 0, 1, 0, 0);
    let id = repo
        .create_with_meta(1, a, ExtraData::default(), Some((1, 0x40060)), false)
        .unwrap();
    repo.open_meta(1, id, 1)
        .unwrap()
        .write(0, b"thumbnail", true)
        .unwrap();
    assert_eq!(
        std::fs::read(t.0.join("bis/user/saveMeta/0000000000000001/00000001.meta")).unwrap()[..9],
        *b"thumbnail"
    );
    let mut value = ExtraData::default();
    value.set_data_size(0x5678);
    let mut mask = ExtraData::default();
    mask.0[0x58..0x60].fill(0xff);
    repo.write_extra_data(1, id, 1, &value, &mask).unwrap();
    assert_eq!(repo.read_extra_data(1, id, 1).unwrap().data_size(), 0x5678);
}

#[test]
fn extra_data_accessor_obeys_active_save_commit_errors() {
    let t = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage);
    let a = SaveAttribute::new(0x101, [1, 2], 0, 1, 0, 0);
    let id = repo.create(1, a, ExtraData::default()).unwrap();
    let save = repo.open(1, &a, false).unwrap();
    save.create_file("/f", 0).unwrap();
    let writer = save.open_file("/f", OpenMode::WRITE).unwrap();
    assert_eq!(repo.read_extra_data(1, id, 1).unwrap().data_size(), 0);
    let mut value = ExtraData::default();
    value.set_data_size(321);
    let mut mask = ExtraData::default();
    mask.0[0x58..0x60].fill(255);
    assert_eq!(
        repo.write_extra_data(1, id, 1, &value, &mask),
        Err(FsError::WRITABLE_FILE_OPEN)
    );
    drop(writer);
    repo.write_extra_data(1, id, 1, &value, &mask).unwrap();
    assert_eq!(save.read_extra_data().unwrap().data_size(), 321);
}

#[test]
fn missing_save_open_and_meta_failure_roll_back_publication() {
    let t = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage);
    let a = SaveAttribute::new(0x101, [1, 2], 0, 1, 0, 0);
    let id = repo.create(1, a, ExtraData::default()).unwrap();
    std::fs::remove_dir_all(t.0.join(format!("bis/user/save/{id:016x}"))).unwrap();
    assert!(matches!(
        repo.open(1, &a, false),
        Err(FsError::TARGET_NOT_FOUND)
    ));
    assert!(repo.list(1).unwrap().is_empty());
    assert_eq!(
        repo.create_with_meta(1, a, ExtraData::default(), Some((1, 8)), false),
        Err(FsError::APPEND_REQUIRED)
    );
    assert!(repo.list(1).unwrap().is_empty());
    assert!(!t.0.join("bis/user/save/0000000000000002").exists());
    assert!(!t.0.join("bis/user/saveMeta/0000000000000002").exists());
    let id = repo
        .create_with_meta(1, a, ExtraData::default(), Some((1, 64)), false)
        .unwrap();
    assert_eq!(
        &std::fs::read(t.0.join(format!("bis/user/saveMeta/{id:016x}/00000001.meta"))).unwrap()
            [..32],
        &[0; 32]
    );
    repo.delete(1, id).unwrap();
    assert!(!t.0.join(format!("bis/user/saveMeta/{id:016x}")).exists());
}

#[test]
fn duplicate_thumbnail_retry_keeps_existing_metadata() {
    let t = Temp::new();
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    let attribute = SaveAttribute::new(0x101, [1, 2], 0, 1, 0, 0);
    let id = repo.create(1, attribute, ExtraData::default()).unwrap();
    assert_eq!(
        repo.create_with_meta(1, attribute, ExtraData::default(), Some((1, 64)), false),
        Err(FsError::PATH_EXISTS)
    );
    let meta = repo.open_meta(1, id, 1).unwrap();
    assert_eq!(meta.size().unwrap(), 262240);
    let mut hash = [9; 32];
    meta.read(0, &mut hash).unwrap();
    assert_eq!(hash, [0; 32]);
    meta.write(0, b"retained", true).unwrap();
    drop(meta);
    assert_eq!(
        repo.create_with_meta(1, attribute, ExtraData::default(), Some((1, 128)), false),
        Err(FsError::PATH_EXISTS)
    );
    let mut data = [0; 8];
    repo.open_meta(1, id, 1)
        .unwrap()
        .read(0, &mut data)
        .unwrap();
    assert_eq!(&data, b"retained");
}

#[test]
fn temporary_thumbnail_creation_and_failed_publication_cleanup() {
    let t = Temp::new();
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    let attribute = SaveAttribute::new(0x101, [0, 0], 0, 4, 0, 0);
    let id = repo
        .create_with_meta(3, attribute, ExtraData::default(), Some((1, 64)), false)
        .unwrap();
    assert_eq!(repo.open_meta(3, id, 1).unwrap().size().unwrap(), 64);
    repo.delete(3, id).unwrap();
    assert!(
        repo.create_with_meta(3, attribute, ExtraData::default(), Some((1, 1)), false)
            .is_err()
    );
    assert!(repo.list(3).unwrap().is_empty());
    assert!(!t.0.join("bis/user/temp/4000000000000001").exists());
    assert!(!t.0.join("bis/user/saveMeta/4000000000000001").exists());
}

#[test]
fn system_save_repair_restores_owner_flags_and_sizes() {
    let t = Temp::new();
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    for id in [0x8000000000000030, 0x8000000000001040] {
        repo.create(
            0,
            SaveAttribute::new(0, [0, 0], id, 0, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
        std::fs::remove_dir_all(t.0.join(format!("bis/system/save/{id:016x}"))).unwrap();
    }
    assert!(repair_succeeds(&repo));
    for (id, owner, flags, size) in [
        (0x8000000000000030, 0x010000000000001f, 4, 0x10000),
        (0x8000000000001040, 0x0100000000001009, 0, 0xc000),
    ] {
        let extra = repo.read_extra_data(0, id, 0).unwrap();
        assert_eq!(extra.owner_id(), owner);
        assert_eq!(
            u32::from_le_bytes(extra.0[0x50..0x54].try_into().unwrap()),
            flags
        );
        assert_eq!(extra.data_size(), size);
        assert_eq!(extra.journal_size(), size);
    }
}

#[test]
fn obstructed_space_rolls_back_and_retry_advances_id() {
    for (space, relative, first_id) in [
        (3, "bis/user/temp", 0x4000000000000000),
        (1, "bis/user/save", 1),
    ] {
        let t = Temp::new();
        let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
        let repo = SaveRepository::new(storage.clone());
        repo.list(space).unwrap();
        let root = storage.save_root(space).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        std::fs::write(&root, b"obstruction").unwrap();
        let attribute = SaveAttribute::new(
            0x101,
            if space == 3 { [0, 0] } else { [1, 2] },
            0,
            if space == 3 { 4 } else { 1 },
            0,
            0,
        );
        assert_eq!(
            repo.create(space, attribute, ExtraData::default()),
            Err(FsError::PATH_NOT_FOUND)
        );
        assert!(repo.list(space).unwrap().is_empty());
        assert_eq!(std::fs::read(t.0.join(relative)).unwrap(), b"obstruction");
        std::fs::remove_file(root).unwrap();
        assert_eq!(
            repo.create(space, attribute, ExtraData::default()).unwrap(),
            first_id + 1
        );
        drop(repo);
        let restarted = SaveRepository::new(storage);
        if space == 3 {
            restarted.clean_up_temporary_storage().unwrap();
            assert_eq!(
                restarted
                    .create(space, attribute, ExtraData::default())
                    .unwrap(),
                first_id
            );
        } else {
            assert_eq!(restarted.list(space).unwrap()[0].1.save_id(), first_id + 1);
        }
    }
}

#[test]
fn initial_index_failure_keeps_publication_counter() {
    let t = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage.clone());
    repo.list(1).unwrap();
    let root = t.0.join("bis/system/save/8000000000000000");
    for tree in ["0", "1"] {
        let path = root.join(tree).join("lastPublishedId");
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(path).unwrap();
    }
    let attribute = SaveAttribute::new(0x101, [1, 2], 0, 1, 0, 0);
    assert_eq!(
        repo.create(1, attribute, ExtraData::default()),
        Err(FsError::PATH_NOT_FOUND)
    );
    assert!(repo.list(1).unwrap().is_empty());
    assert!(!t.0.join("bis/user/save/0000000000000001").exists());
    for tree in ["0", "1"] {
        let path = root.join(tree).join("lastPublishedId");
        std::fs::remove_dir(&path).unwrap();
        std::fs::write(path, 0u64.to_le_bytes()).unwrap();
    }
    assert_eq!(repo.create(1, attribute, ExtraData::default()).unwrap(), 2);
    drop(repo);
    assert_eq!(
        SaveRepository::new(storage).list(1).unwrap()[0].1.save_id(),
        2
    );
}

#[test]
fn atomic_deletion_reloads_index_after_extension_failure() {
    let t = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage.clone());
    let first = SaveAttribute::new(0, [0, 0], 0x8000000000000031, 0, 0, 0);
    let second = SaveAttribute::new(0, [0, 0], 0x8000000000000032, 0, 0, 0);
    let a = repo.create(0, first, ExtraData::default()).unwrap();
    let b = repo.create(0, second, ExtraData::default()).unwrap();
    let root = t.0.join("bis/system/save/8000000000000000");
    std::fs::create_dir(root.join("_")).unwrap();
    assert_eq!(repo.set_state(0, a, 4), Err(FsError::PATH_EXISTS));
    assert_eq!(repo.list(0).unwrap()[0].1.state(), 4);
    assert_eq!(
        SaveRepository::new(storage.clone()).list(0).unwrap()[0]
            .1
            .state(),
        0
    );
    assert_eq!(
        repo.mark_for_deletion(&[a, u64::MAX]),
        Err(FsError::TARGET_NOT_FOUND)
    );
    assert!(
        repo.list(0)
            .unwrap()
            .iter()
            .all(|entry| entry.1.state() == 0)
    );
    assert_eq!(repo.set_state(0, a, 4), Err(FsError::PATH_EXISTS));
    assert_eq!(repo.mark_for_deletion(&[a, b]), Err(FsError::PATH_EXISTS));
    assert!(
        repo.list(0)
            .unwrap()
            .iter()
            .all(|entry| entry.1.state() == 0)
    );
    std::fs::remove_dir(root.join("_")).unwrap();
    repo.mark_for_deletion(&[a, b]).unwrap();
    assert!(
        repo.list(0)
            .unwrap()
            .iter()
            .all(|entry| entry.1.state() == 3)
    );
    assert!(t.0.join(format!("bis/system/save/{a:016x}")).is_dir());
    drop(repo);
    assert!(
        SaveRepository::new(storage)
            .list(0)
            .unwrap()
            .iter()
            .all(|entry| entry.1.state() == 3)
    );
}

#[cfg(unix)]
#[test]
fn deletion_rollback_exception_replaces_original_failure() {
    let t = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage);
    let id = repo
        .create(
            0,
            SaveAttribute::new(0, [0, 0], 0x8000000000000033, 0, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    let path =
        t.0.join("bis/system/save/8000000000000000/0/lastPublishedId");
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    assert_eq!(
        repo.mark_for_deletion(&[id, u64::MAX]),
        Err(FsError::HostFailure(
            jinnxd_filesystem::HostFailure::DirectoryCollision
        ))
    );
}
