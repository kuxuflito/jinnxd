use super::*;
use jinnxd_content::nacp::Nacp;
use jinnxd_filesystem::{FileSystem, OpenMode};
use jinnxd_services::filesystem::ApplicationSaveData;
use std::{collections::BTreeMap, fs::File, io::Write as _};

const TITLE: u64 = 0x0100_a5a0_e000_0000;
/// Real user IDs have two different halves.
const USER: UserId = UserId([0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00]);
const GUEST: UserId = UserId([0x0fed_cba9_8765_4321, 0x0123_4567_89ab_cdef]);

type Files = BTreeMap<String, Vec<u8>>;

fn key(user: Option<UserId>) -> SaveKey {
    SaveKey { title: TITLE, user }
}

fn files(entries: &[(&str, &[u8])]) -> Files {
    entries
        .iter()
        .map(|(path, bytes)| ((*path).to_owned(), bytes.to_vec()))
        .collect()
}

fn run<T>(work: impl FnOnce(&mut Job<'_>) -> T) -> T {
    let cancel = AtomicBool::new(false);
    let mut report = |_| {};
    work(&mut Job::new(&cancel, &mut report))
}

/// Writes and commits a save's files as a game does, creating the save as a
/// first launch does.
fn put(manager: &SaveManager, user: Option<UserId>, content: &Files) {
    let nacp = Nacp::empty().with_save_sizes((0x4000, 0x4000), (0x4000, 0x4000));
    let owner = user.map_or([0; 16], UserId::to_bytes);
    let created = ApplicationSaveData::for_launch(
        manager.repository.clone(),
        jinnxd_content::GuestTarget::Nx1,
    )
    .ensure(TITLE, &nacp, owner);
    assert_eq!(created.unwrap().0, 0);
    let save = manager.find_save(key(user)).unwrap().unwrap();
    let mounted = manager
        .repository
        .open(USER_SPACE, &save.attribute, false)
        .unwrap();
    mounted.clean_directory("/").unwrap();
    for (path, bytes) in content {
        let segments = path.split('/').map(str::to_owned).collect::<Vec<_>>();
        mounted::ensure_folder(&mounted, &segments[..segments.len() - 1]).unwrap();
        mounted
            .create_file(&format!("/{path}"), bytes.len() as i64)
            .unwrap();
        let file = mounted
            .open_file(&format!("/{path}"), OpenMode::WRITE)
            .unwrap();
        file.write(0, bytes, true).unwrap();
    }
    mounted.commit().unwrap();
}

/// The committed files of a save.
fn contents(manager: &SaveManager, user: Option<UserId>) -> Files {
    let save = manager.find_save(key(user)).unwrap().unwrap();
    let mounted = manager
        .repository
        .open(USER_SPACE, &save.attribute, true)
        .unwrap();
    mounted::tree(&mounted)
        .unwrap()
        .into_iter()
        .filter(|entry| !entry.folder)
        .map(|entry| {
            let mut bytes = Vec::new();
            mounted::copy_out(&mounted, &entry.path, entry.size, &mut bytes, None).unwrap();
            (entry.path, bytes)
        })
        .collect()
}

fn manager() -> (tempfile::TempDir, SaveManager) {
    let root = tempfile::tempdir().unwrap();
    let manager = SaveManager::open(root.path()).unwrap();
    (root, manager)
}

/// An export zip: `manifest.json` with no emulator version beside a `save`
/// folder.
fn manifest_export(path: &Path, title: u64, content: &Files) {
    let mut zip = zip::ZipWriter::new(File::create(path).unwrap());
    let options = zip::write::SimpleFileOptions::default();
    zip.start_file("manifest.json", options).unwrap();
    let manifest = format!(
        "{{\n  \"titleId\": \"{title:016x}\",\n  \"kind\": \"User\",\n  \"userId\": \"{USER}\",\n  \"created\": \"2026-10-09T07:49:37Z\",\n  \"emulatorVersion\": null,\n  \"files\": []\n}}"
    );
    zip.write_all(manifest.as_bytes()).unwrap();
    zip.add_directory("save/", options).unwrap();
    for (path, bytes) in content {
        zip.start_file(format!("save/{path}"), options).unwrap();
        zip.write_all(bytes).unwrap();
    }
    zip.finish().unwrap();
}
#[test]
fn backup_then_restore_round_trips_through_an_automatic_backup() {
    let (_root, mut manager) = manager();
    let first = files(&[("progress.bin", &[1; 70_000]), ("slot/a.txt", b"first")]);
    let second = files(&[("progress.bin", b"later")]);
    put(&manager, Some(USER), &first);
    let backup = run(|job| manager.back_up(key(Some(USER)), job)).unwrap();
    put(&manager, Some(USER), &second);

    let backups = manager.backups(key(Some(USER)));
    assert_eq!(backups.len(), 1);
    assert_eq!(
        backup.file_name().unwrap().to_str(),
        Some(backups[0].name.as_str())
    );
    let restored =
        run(|job| manager.restore(key(Some(USER)), &backups[0].name, None, job)).unwrap();
    assert_eq!(contents(&manager, Some(USER)), first);

    // The automatic backup holds the save as it was, and restoring it undoes the restore.
    let automatic = restored.automatic.unwrap();
    let backups = manager.backups(key(Some(USER)));
    let listed = backups
        .iter()
        .find(|backup| backup.automatic)
        .expect("the automatic backup is listed");
    assert_eq!(
        automatic.file_name().unwrap().to_str(),
        Some(listed.name.as_str())
    );
    run(|job| manager.restore(key(Some(USER)), &listed.name, None, job)).unwrap();
    assert_eq!(contents(&manager, Some(USER)), second);
}

#[test]
fn save_tools_only_refuse_the_game_that_owns_its_saves() {
    let (root, mut manager) = manager();
    let running = key(Some(USER));
    let other = SaveKey {
        title: TITLE + 0x2000,
        ..running
    };
    let source = root.path().join("import");
    fs::create_dir(&source).unwrap();
    fs::write(source.join("data"), b"save").unwrap();
    put(&manager, running.user, &files(&[("data", b"running game")]));
    let _running = SaveAccess::acquire(root.path(), running.title).unwrap();

    assert_eq!(
        run(|job| manager.back_up(running, job)),
        Err(SaveError::StopTheGameFirst)
    );
    assert_eq!(
        run(|job| manager.import(running, &source, None, job)),
        Err(SaveError::StopTheGameFirst)
    );
    assert_eq!(
        run(|job| manager.restore(running, "unused.zip", None, job)),
        Err(SaveError::StopTheGameFirst)
    );
    assert_eq!(manager.delete(running), Err(SaveError::StopTheGameFirst));

    run(|job| manager.import(other, &source, None, job)).unwrap();
    run(|job| manager.back_up(other, job)).unwrap();
    let backup = manager.backups(other).pop().unwrap();
    run(|job| manager.restore(other, &backup.name, None, job)).unwrap();
    manager.delete(other).unwrap();
    assert_eq!(
        contents(&manager, running.user),
        files(&[("data", b"running game")])
    );
    assert!(
        manager
            .list_game(other.title, &[USER])
            .unwrap()
            .iter()
            .all(|save| !save.has_save),
    );
}

#[test]
fn game_listing_orders_users_and_retains_deleted_save_rows() {
    let (_root, mut manager) = manager();
    put(&manager, None, &files(&[("device.bin", b"d")]));
    put(&manager, Some(USER), &files(&[("a.bin", b"user")]));
    put(&manager, Some(GUEST), &files(&[("g.bin", b"guest")]));
    let owners = |rows: &[SaveRecord]| {
        rows.iter()
            .map(|row| (row.key.user, row.has_save))
            .collect::<Vec<_>>()
    };

    let rows = manager.list_game(TITLE, &[GUEST, USER]).unwrap();
    assert_eq!(
        owners(&rows),
        [(Some(GUEST), true), (Some(USER), true), (None, true)]
    );
    assert_eq!(rows[1].size, 4);

    run(|job| manager.back_up(key(Some(USER)), job)).unwrap();
    manager.delete(key(Some(USER))).unwrap();
    let rows = manager.list_game(TITLE, &[GUEST, USER]).unwrap();
    assert_eq!(
        owners(&rows),
        [(Some(GUEST), true), (Some(USER), false), (None, true)]
    );
    assert_eq!(rows[1].backups, 1);
    // A user who is gone gets no row for their backups.
    assert_eq!(
        owners(&manager.list_game(TITLE, &[GUEST]).unwrap()).len(),
        2
    );

    // Restoring the deleted save's backup creates it again.
    let name = manager.backups(key(Some(USER)))[0].name.clone();
    let restored = run(|job| manager.restore(key(Some(USER)), &name, None, job)).unwrap();
    assert_eq!(restored.automatic, None);
    assert_eq!(contents(&manager, Some(USER)), files(&[("a.bin", b"user")]));
}

#[test]
fn an_export_imports_and_another_games_export_is_refused() {
    let (root, mut manager) = manager();
    let exported = files(&[("counter.txt", b"2"), ("deep/nested/file.bin", &[7; 3000])]);
    let path = root.path().join("Save Probe - User - 2026-10-09 (2).zip");
    manifest_export(&path, TITLE, &exported);
    let other = root.path().join("Other.zip");
    manifest_export(&other, TITLE + 0x10000, &files(&[("counter.txt", b"9")]));

    // The game has no save for this user yet: the import creates it.
    let imported = run(|job| manager.import(key(Some(GUEST)), &path, None, job)).unwrap();
    assert_eq!(imported.automatic, None);
    assert_eq!(contents(&manager, Some(GUEST)), exported);

    let refused = run(|job| manager.import(key(Some(GUEST)), &other, None, job));
    assert_eq!(refused, Err(SaveError::AnotherGamesSave));
    assert_eq!(contents(&manager, Some(GUEST)), exported);
    assert!(manager.backups(key(Some(GUEST))).is_empty());
}

#[test]
fn export_uses_newest_backup_for_device_save_import() {
    let (root, mut manager) = manager();
    let content = files(&[("world.sav", &[3; 5000])]);
    put(&manager, Some(USER), &content);
    let backup = run(|job| manager.back_up(key(Some(USER)), job)).unwrap();
    let exports = root.path().join("exports");
    fs::create_dir(&exports).unwrap();

    // Path characters and invisible format characters leave the name.
    let game = "Save:\u{200b} Probe\u{202e}";
    let first = run(|job| manager.export(key(Some(USER)), &exports, game, job)).unwrap();
    let second = run(|job| manager.export(key(Some(USER)), &exports, game, job)).unwrap();
    assert_ne!(first, second);
    assert_eq!(fs::read(&first).unwrap(), fs::read(&backup).unwrap());
    assert!(
        first
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("Save Probe - User - ")
    );

    // A raw folder one level down, imported into a device save the game lacks.
    let raw = root.path().join("dump");
    fs::create_dir_all(raw.join("Probe save")).unwrap();
    fs::write(raw.join("Probe save/counter.txt"), b"41").unwrap();
    run(|job| manager.import(key(None), &raw, None, job)).unwrap();
    assert_eq!(contents(&manager, None), files(&[("counter.txt", b"41")]));
    assert!(manager.find_save(key(Some(GUEST))).unwrap().is_none());
}

#[test]
fn failed_import_preserves_save_and_automatic_backup() {
    let (root, mut manager) = manager();
    let content = files(&[("keep.bin", b"precious")]);
    put(&manager, Some(USER), &content);
    // A stored zip whose data does not match its declared CRC.
    let broken = root.path().join("broken.zip");
    let mut zip = zip::ZipWriter::new(File::create(&broken).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    zip.start_file("a.bin", stored).unwrap();
    zip.write_all(b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA").unwrap();
    zip.start_file("b.bin", stored).unwrap();
    zip.write_all(b"BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB").unwrap();
    zip.finish().unwrap();
    let mut bytes = fs::read(&broken).unwrap();
    let at = bytes
        .windows(4)
        .position(|window| window == b"BBBB")
        .unwrap();
    bytes[at] = b'X';
    fs::write(&broken, bytes).unwrap();

    let failed = run(|job| manager.import(key(Some(USER)), &broken, None, job));
    assert_eq!(failed, Err(SaveError::RestoreFailed));
    assert_eq!(contents(&manager, Some(USER)), content);
    let backups = manager.backups(key(Some(USER)));
    assert!(backups.len() == 1 && backups[0].automatic);
}

#[test]
fn cancellation_leaves_no_backup_and_no_change() {
    let (root, mut manager) = manager();
    let content = files(&[("big.bin", &[5; 600_000])]);
    put(&manager, Some(USER), &content);
    let cancel = AtomicBool::new(false);
    let mut report = |percent: u8| {
        if percent > 0 {
            cancel.store(true, Ordering::Release);
        }
    };
    let cancelled = manager.back_up(key(Some(USER)), &mut Job::new(&cancel, &mut report));
    assert_eq!(cancelled, Err(SaveError::Cancelled));
    let folder = root.path().join(format!("backups/saves/{TITLE:016x}"));
    assert_eq!(
        fs::read_dir(&folder).unwrap().count(),
        0,
        "no backup or temporary file"
    );

    let backup = run(|job| manager.back_up(key(Some(USER)), job)).unwrap();
    let name = backup.file_name().unwrap().to_string_lossy().into_owned();
    put(&manager, Some(USER), &files(&[("other.bin", b"changed")]));
    // Cancelled while the backup's files are written into the save.
    cancel.store(false, Ordering::Release);
    let mut report = |percent: u8| {
        if percent > 40 {
            cancel.store(true, Ordering::Release);
        }
    };
    let cancelled = manager.restore(
        key(Some(USER)),
        &name,
        None,
        &mut Job::new(&cancel, &mut report),
    );
    assert_eq!(cancelled, Err(SaveError::Cancelled));
    assert_eq!(
        contents(&manager, Some(USER)),
        files(&[("other.bin", b"changed")])
    );
}
