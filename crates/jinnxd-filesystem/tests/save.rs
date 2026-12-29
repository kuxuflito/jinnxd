use jinnxd_filesystem::{DirectorySave, ExtraData, FileSystem, FsError, OpenMode, SaveOptions};
mod support;
use support::Temp;
#[test]
fn commit_and_reopen_discard_uncommitted_files_and_extra_data() {
    let t = Temp::new();
    let fs = DirectorySave::open(&t.0, SaveOptions::default()).unwrap();
    fs.create_file("/f", 3).unwrap();
    let f = fs.open_file("/f", OpenMode::WRITE).unwrap();
    f.write(0, b"old", false).unwrap();
    assert_eq!(fs.commit(), Err(FsError::WRITABLE_FILE_OPEN));
    drop(f);
    let mut extra = ExtraData::default();
    extra.set_data_size(123);
    fs.write_extra_data(&extra).unwrap();
    fs.commit().unwrap();
    fs.open_file("/f", OpenMode::WRITE)
        .unwrap()
        .write(0, b"new", false)
        .unwrap();
    extra.set_data_size(456);
    fs.write_extra_data(&extra).unwrap();
    drop(fs);
    let fs = DirectorySave::open(&t.0, SaveOptions::default()).unwrap();
    let mut data = [0; 3];
    fs.open_file("/f", OpenMode::READ)
        .unwrap()
        .read(0, &mut data)
        .unwrap();
    assert_eq!(&data, b"old");
    assert_eq!(fs.read_extra_data().unwrap().data_size(), 123);
}
#[test]
fn interrupted_commit_completes_from_working_tree() {
    let t = Temp::new();
    std::fs::create_dir(t.0.join("1")).unwrap();
    std::fs::create_dir(t.0.join("_")).unwrap();
    std::fs::write(t.0.join("1/new"), b"saved").unwrap();
    std::fs::write(t.0.join("_/old"), b"old").unwrap();
    let mut working = [0u8; 512];
    working[0x58..0x60].copy_from_slice(&99i64.to_le_bytes());
    std::fs::write(t.0.join("ExtraData1"), working).unwrap();
    std::fs::write(t.0.join("ExtraData_"), [0; 512]).unwrap();
    let fs = DirectorySave::open(&t.0, SaveOptions::default()).unwrap();
    assert!(fs.entry_type("/new").is_ok());
    assert_eq!(fs.entry_type("/old"), Err(FsError::PATH_NOT_FOUND));
    assert_eq!(fs.read_extra_data().unwrap().data_size(), 99);
    drop(fs);
    assert_eq!(std::fs::read(t.0.join("0/new")).unwrap(), b"saved");
    assert!(!t.0.join("_").exists());
}
#[test]
fn lock_and_writer_ownership_survive_filesystem_drop() {
    let t = Temp::new();
    let fs = DirectorySave::open(&t.0, SaveOptions::default()).unwrap();
    fs.create_file("/f", 0).unwrap();
    let f = fs.open_file("/f", OpenMode::WRITE).unwrap();
    drop(fs);
    #[cfg(windows)]
    assert!(matches!(
        DirectorySave::open(&t.0, SaveOptions::default()),
        Err(FsError::TARGET_LOCKED)
    ));
    #[cfg(unix)]
    assert!(DirectorySave::open(&t.0, SaveOptions::default()).is_ok());
    drop(f);
    assert!(DirectorySave::open(&t.0, SaveOptions::default()).is_ok());
}
#[test]
fn provisional_commit_is_noop_and_no_journal_retains_writes() {
    let t = Temp::new();
    let fs = DirectorySave::open(&t.0, SaveOptions::default()).unwrap();
    fs.create_file("/f", 0).unwrap();
    fs.commit_provisionally(1).unwrap();
    drop(fs);
    let fs = DirectorySave::open(&t.0, SaveOptions::default()).unwrap();
    assert_eq!(fs.entry_type("/f"), Err(FsError::PATH_NOT_FOUND));
    drop(fs);
    let opts = SaveOptions {
        journaling_supported: false,
        ..SaveOptions::default()
    };
    let fs = DirectorySave::open(&t.0, opts).unwrap();
    fs.create_file("/g", 0).unwrap();
    drop(fs);
    assert!(
        DirectorySave::open(&t.0, opts)
            .unwrap()
            .entry_type("/g")
            .is_ok()
    );
}

#[test]
fn configured_clock_updates_metadata_and_random_commit_id() {
    let t = Temp::new();
    let fs = DirectorySave::open_with_clock(
        &t.0,
        SaveOptions::default(),
        std::sync::Arc::new(|| Some(1234567)),
    )
    .unwrap();
    fs.commit().unwrap();
    let first = fs.read_extra_data().unwrap();
    assert_eq!(first.timestamp(), 1234567);
    assert_ne!(first.commit_id(), 0);
    fs.commit().unwrap();
    assert_ne!(fs.read_extra_data().unwrap().commit_id(), first.commit_id());
}

#[test]
fn directory_save_keeps_timestamp_stub_and_name_limits() {
    let t = Temp::new();
    let fs = DirectorySave::open(&t.0, SaveOptions::default()).unwrap();
    fs.create_file("/f", 0).unwrap();
    assert_eq!(fs.timestamp("/f"), Err(FsError::NOT_IMPLEMENTED));
    assert_eq!(fs.attributes().unwrap().utf16_file_name_max, Some(255));
}

#[test]
fn read_only_wrapper_keeps_result_codes_and_owner() {
    use jinnxd_filesystem::ReadOnlyFileSystem;
    let t = Temp::new();
    let save = DirectorySave::open(&t.0, SaveOptions::default()).unwrap();
    save.create_file("/f", 2).unwrap();
    save.commit().unwrap();
    let read_only = ReadOnlyFileSystem::new(std::sync::Arc::new(save));
    assert_eq!(read_only.create_file("/x", 0), Err(FsError::fs(6369)));
    assert!(
        matches!(read_only.open_file("/missing",OpenMode::WRITE),Err(e) if e==FsError::fs(6072))
    );
    assert_eq!(read_only.total_space("/"), Err(FsError::fs(6371)));
    let file = read_only.open_file("/f", OpenMode::READ).unwrap();
    drop(read_only);
    assert_eq!(file.size().unwrap(), 2);
    assert_eq!(file.write(0, b"x", false), Err(FsError::fs(6372)));
    assert_eq!(file.set_size(0), Err(FsError::fs(6372)));
}
