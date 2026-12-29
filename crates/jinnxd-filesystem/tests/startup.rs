use jinnxd_filesystem::*;
use std::sync::Arc;
mod support;
use support::Temp;

fn set_state(root: &std::path::Path, id: u64, state: u8) {
    set_index_state(&root.join("bis/system/save/8000000000000000"), id, state);
}
fn set_index_state(root: &std::path::Path, id: u64, state: u8) {
    let save = DirectorySave::open(root, SaveOptions::default()).unwrap();
    let file = save.open_file("/imkvdb.arc", OpenMode::READ).unwrap();
    let mut bytes = vec![0; file.size().unwrap() as usize];
    file.read(0, &mut bytes).unwrap();
    drop(file);
    let mut index = SaveIndex::decode(&bytes, 0x1080).unwrap();
    index.value_mut(id).unwrap().0[25] = state;
    let bytes = index.encode();
    save.open_file("/imkvdb.arc", OpenMode::WRITE)
        .unwrap()
        .write(0, &bytes, false)
        .unwrap();
    save.commit().unwrap();
}

#[test]
fn temporary_cleanup_keeps_counter_and_metadata() {
    let t = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage.clone());
    let attribute = SaveAttribute::new(0x101, [0, 0], 0, 4, 0, 0);
    let id = repo
        .create_with_meta(3, attribute, ExtraData::default(), Some((1, 64)), false)
        .unwrap();
    repo.open(3, &attribute, false)
        .unwrap()
        .create_file("/stale", 1)
        .unwrap();
    repo.clean_up_temporary_storage().unwrap();
    assert!(repo.list(3).unwrap().is_empty());
    assert!(
        !storage
            .save_root(3)
            .unwrap()
            .join(format!("{id:016x}"))
            .exists()
    );
    assert_eq!(repo.open_meta(3, id, 1).unwrap().size().unwrap(), 64);
    assert_eq!(
        repo.create(3, attribute, ExtraData::default()).unwrap(),
        id + 1
    );
    drop(repo);
    let restarted = SaveRepository::new(storage);
    restarted.clean_up_temporary_storage().unwrap();
    assert_eq!(
        restarted
            .create(3, attribute, ExtraData::default())
            .unwrap(),
        id
    );
    assert_eq!(
        restarted
            .open(3, &attribute, false)
            .unwrap()
            .entry_type("/stale"),
        Err(FsError::PATH_NOT_FOUND)
    );
}

#[test]
fn startup_cleanup_removes_obsolete_saves_and_metadata() {
    let t = Temp::new();
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    let account = SaveAttribute::new(0x101, [1, 2], 0, 1, 0, 0);
    let processing = repo
        .create_with_meta(1, account, ExtraData::default(), Some((1, 64)), false)
        .unwrap();
    let marked = repo
        .create(
            1,
            SaveAttribute::new(0x102, [1, 2], 0, 1, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    let retained = repo
        .create(
            1,
            SaveAttribute::new(0x103, [1, 2], 0, 1, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    for id in [0x8000000000000060, 0x8000000000000075] {
        repo.create(
            0,
            SaveAttribute::new(0, [0, 0], id, 0, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    }
    drop(repo);
    set_state(&t.0, processing, 1);
    set_state(&t.0, marked, 3);
    set_state(&t.0, retained, 5);
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    assert!(
        repo.clean_up_save_data()
            .unwrap()
            .iter()
            .all(|r| r.result.is_ok())
    );
    assert_eq!(
        repo.list(1)
            .unwrap()
            .iter()
            .map(|e| e.1.save_id())
            .collect::<Vec<_>>(),
        [retained]
    );
    assert!(repo.list(0).unwrap().is_empty());
    assert!(
        !t.0.join(format!("bis/user/save/{processing:016x}"))
            .exists()
    );
    assert!(
        !t.0.join(format!("bis/user/saveMeta/{processing:016x}"))
            .exists()
    );
    assert_eq!(
        repo.create(1, account, ExtraData::default()).unwrap(),
        retained + 1
    );
}

#[test]
fn startup_fixes_extension_and_ncm_owner_without_losing_extra() {
    let t = Temp::new();
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    let attribute = SaveAttribute::new(0x101, [1, 2], 0, 1, 0, 0);
    let mut extra = ExtraData::default();
    extra.set_data_size(100);
    extra.set_journal_size(200);
    extra.0[511] = 77;
    let id = repo
        .create_with_meta(1, attribute, extra, Some((2, 64)), false)
        .unwrap();
    drop(repo);
    set_state(&t.0, id, 4);
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    repo.complete_save_data_extension().unwrap();
    let value = repo.list(1).unwrap()[0].1;
    assert_eq!(value.state(), 0);
    assert_eq!(value.size(), 0);
    let extra = repo.read_extra_data(1, id, 1).unwrap();
    assert_eq!(
        (extra.data_size(), extra.journal_size(), extra.0[511]),
        (0, 0, 77)
    );
    assert!(matches!(
        repo.open_meta(1, id, 2),
        Err(FsError::PATH_NOT_FOUND)
    ));
    for id in [0x8000000000000120, 0x8000000000000121] {
        let mut extra = ExtraData::default();
        extra.0[0x40..0x48].copy_from_slice(&123u64.to_le_bytes());
        extra.0[511] = 99;
        repo.create(0, SaveAttribute::new(0, [0, 0], id, 0, 0, 0), extra)
            .unwrap();
    }
    repo.fix_save_data().unwrap();
    for id in [0x8000000000000120, 0x8000000000000121] {
        let extra = repo.read_extra_data(0, id, 0).unwrap();
        assert_eq!((extra.owner_id(), extra.0[511]), (0, 99));
    }
}

#[test]
fn startup_multi_commit_recovery_removes_commitinfo() {
    let t = Temp::new();
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    repo.recover_multi_commit().unwrap();
    let attribute = SaveAttribute::new(0, [0, 0], 0x8000000000000001, 0, 0, 0);
    repo.create(0, attribute, ExtraData::default()).unwrap();
    let save = repo.open(0, &attribute, false).unwrap();
    save.create_file("/commitinfo", 512).unwrap();
    save.commit().unwrap();
    drop(save);
    repo.recover_multi_commit().unwrap();
    assert_eq!(
        repo.open(0, &attribute, false)
            .unwrap()
            .entry_type("/commitinfo"),
        Err(FsError::PATH_NOT_FOUND)
    );
}

#[test]
fn cleanup_preserves_unrelated_files_when_meta_is_missing() {
    let t = Temp::new();
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    let attribute = SaveAttribute::new(0x101, [1, 2], 0, 1, 0, 0);
    let id = repo
        .create_with_meta(1, attribute, ExtraData::default(), Some((1, 64)), false)
        .unwrap();
    let metadata = t.0.join(format!("bis/user/saveMeta/{id:016x}"));
    std::fs::remove_dir_all(&metadata).unwrap();
    std::fs::write(&metadata, b"unrelated").unwrap();
    drop(repo);
    set_state(&t.0, id, 1);
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    assert!(repo.clean_up_save_data().unwrap()[0].result.is_ok());
    assert!(repo.list(1).unwrap().is_empty());
    assert!(!t.0.join(format!("bis/user/save/{id:016x}")).exists());
    assert_eq!(std::fs::read(metadata).unwrap(), b"unrelated");
}

#[cfg(windows)]
#[test]
fn cleanup_keeps_index_until_save_writer_is_released() {
    let t = Temp::new();
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    let attribute = SaveAttribute::new(0x101, [1, 2], 0, 1, 0, 0);
    let id = repo
        .create_with_meta(1, attribute, ExtraData::default(), Some((1, 64)), false)
        .unwrap();
    let save = repo.open(1, &attribute, false).unwrap();
    save.create_file("/f", 1).unwrap();
    let writer = save.open_file("/f", OpenMode::WRITE).unwrap();
    drop(save);
    drop(repo);
    set_state(&t.0, id, 1);
    let repo = SaveRepository::new(Arc::new(EmulatedStorage::new(&t.0).unwrap()));
    assert_eq!(
        repo.clean_up_save_data().unwrap()[0].result,
        Err(FsError::TARGET_LOCKED)
    );
    assert_eq!(repo.list(1).unwrap()[0].1.state(), 1);
    assert!(!t.0.join(format!("bis/user/saveMeta/{id:016x}")).exists());
    drop(writer);
    assert!(repo.clean_up_save_data().unwrap()[0].result.is_ok());
    assert!(repo.list(1).unwrap().is_empty());
}

#[test]
fn initial_index_access_cleans_only_selected_index() {
    let t = Temp::new();
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage.clone());
    let bis = repo
        .create(
            1,
            SaveAttribute::new(0x101, [1, 2], 0, 1, 0, 0),
            ExtraData::default(),
        )
        .unwrap();
    set_state(&t.0, bis, 1);
    let sd_attribute = SaveAttribute::new(0x301, [1, 2], 0, 1, 0, 0);
    let sd = repo
        .create_with_meta(4, sd_attribute, ExtraData::default(), Some((1, 64)), false)
        .unwrap();
    set_index_state(
        &storage.save_root(2).unwrap().join("8000000000000000"),
        sd,
        1,
    );
    let safe_id = 0x8000000000001234;
    repo.create(
        101,
        SaveAttribute::new(0, [0, 0], safe_id, 0, 0, 0),
        ExtraData::default(),
    )
    .unwrap();
    set_index_state(
        &storage.save_root(101).unwrap().join("8000000000000000"),
        safe_id,
        3,
    );
    drop(repo);
    let repo = SaveRepository::new(storage.clone());
    assert!(
        repo.clean_up_save_data_in_space(4)
            .unwrap()
            .iter()
            .all(|r| r.result.is_ok())
    );
    assert!(repo.list(4).unwrap().is_empty());
    assert_eq!(repo.list(1).unwrap()[0].1.state(), 1);
    assert!(
        !t.0.join(format!("sdcard/Nintendo/saveMeta/{sd:016x}"))
            .exists()
    );
    assert_eq!(
        repo.create(4, sd_attribute, ExtraData::default()).unwrap(),
        sd + 1
    );
    assert!(
        repo.clean_up_save_data_in_space(101)
            .unwrap()
            .iter()
            .all(|r| r.result.is_ok())
    );
    assert!(repo.list(101).unwrap().is_empty());
}

fn extension_fixture(t: &Temp) -> (Arc<EmulatedStorage>, SaveAttribute, u64) {
    let storage = Arc::new(EmulatedStorage::new(&t.0).unwrap());
    let repo = SaveRepository::new(storage.clone());
    let attribute = SaveAttribute::new(0x203, [1, 2], 0, 1, 0, 0);
    let mut extra = ExtraData::default();
    extra.set_data_size(100);
    extra.set_journal_size(200);
    let id = repo
        .create_with_meta(1, attribute, extra, Some((2, 64)), false)
        .unwrap();
    drop(repo);
    set_state(&t.0, id, 4);
    (storage, attribute, id)
}

#[test]
fn failed_extension_resume_is_committed_by_later_cleanup() {
    let t = Temp::new();
    let (storage, attribute, id) = extension_fixture(&t);
    std::fs::remove_dir_all(t.0.join(format!("bis/user/save/{id:016x}"))).unwrap();
    let repo = SaveRepository::new(storage.clone());
    assert_eq!(
        repo.complete_save_data_extension(),
        Err(FsError::TARGET_NOT_FOUND)
    );
    assert_eq!(repo.list(1).unwrap()[0].1.state(), 0);
    assert!(matches!(
        repo.open_meta(1, id, 2),
        Err(FsError::PATH_NOT_FOUND)
    ));
    let committed =
        std::fs::read(t.0.join("bis/system/save/8000000000000000/0/imkvdb.arc")).unwrap();
    assert_eq!(
        SaveIndex::decode(&committed, 0x1080).unwrap().entries()[0]
            .1
            .state(),
        4
    );
    drop(repo);
    let repo = SaveRepository::new(storage.clone());
    assert_eq!(repo.list(1).unwrap()[0].1.state(), 4);
    assert_eq!(
        repo.complete_save_data_extension(),
        Err(FsError::TARGET_NOT_FOUND)
    );
    repo.clean_up_save_data().unwrap();
    drop(repo);
    let repo = SaveRepository::new(storage);
    assert_eq!(repo.list(1).unwrap()[0].1.state(), 0);
    assert!(matches!(
        repo.open(1, &attribute, false),
        Err(FsError::TARGET_NOT_FOUND)
    ));
    assert!(repo.list(1).unwrap().is_empty());
}

#[test]
fn failed_extension_commit_keeps_state_and_metadata() {
    let t = Temp::new();
    let (storage, _, id) = extension_fixture(&t);
    let repo = SaveRepository::new(storage.clone());
    repo.list(1).unwrap();
    let root = t.0.join("bis/system/save/8000000000000000");
    let original = std::fs::read(root.join("0/lastPublishedId")).unwrap();
    for tree in ["0", "1"] {
        let path = root.join(tree).join("lastPublishedId");
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(path).unwrap();
    }
    assert_eq!(
        repo.complete_save_data_extension(),
        Err(FsError::PATH_NOT_FOUND)
    );
    assert_eq!(repo.list(1).unwrap()[0].1.state(), 4);
    assert_eq!(repo.open_meta(1, id, 2).unwrap().size().unwrap(), 64);
    let extra = repo.read_extra_data(1, id, 1).unwrap();
    assert_eq!((extra.data_size(), extra.journal_size()), (0, 0));
    for tree in ["0", "1"] {
        let path = root.join(tree).join("lastPublishedId");
        std::fs::remove_dir(&path).unwrap();
        std::fs::write(path, &original).unwrap();
    }
    repo.complete_save_data_extension().unwrap();
    assert_eq!(repo.list(1).unwrap()[0].1.state(), 0);
    assert!(matches!(
        repo.open_meta(1, id, 2),
        Err(FsError::PATH_NOT_FOUND)
    ));
    drop(repo);
    assert_eq!(
        SaveRepository::new(storage).list(1).unwrap()[0].1.state(),
        0
    );
}

#[test]
fn sd_reset_reloads_index_and_keeps_live_bis_state() {
    let t = Temp::new();
    let (storage, _, bis_id) = extension_fixture(&t);
    let repo = SaveRepository::new(storage.clone());
    let attribute = SaveAttribute::new(0x301, [1, 2], 0, 1, 0, 0);
    let sd_id = repo.create(4, attribute, ExtraData::default()).unwrap();
    drop(repo);
    set_index_state(
        &storage.save_root(2).unwrap().join("8000000000000000"),
        sd_id,
        4,
    );
    std::fs::remove_dir_all(t.0.join(format!("bis/user/save/{bis_id:016x}"))).unwrap();
    std::fs::remove_dir_all(t.0.join(format!("sdcard/Nintendo/save/{sd_id:016x}"))).unwrap();
    let repo = SaveRepository::new(storage);
    assert_eq!(
        repo.complete_save_data_extension(),
        Err(FsError::TARGET_NOT_FOUND)
    );
    assert_eq!(
        repo.complete_save_data_extension_in_space(2),
        Err(FsError::TARGET_NOT_FOUND)
    );
    assert_eq!(repo.list(4).unwrap()[0].1.state(), 0);
    repo.reset_sd_index();
    assert_eq!(repo.list(4).unwrap()[0].1.state(), 4);
    assert_eq!(repo.list(1).unwrap()[0].1.state(), 0);
}
