use super::xci::{XciOutcome, inspect_xci};
use crate::operations::{CacheKind, XciAction, export_file_system, purge_cache, xci_operation};
use crate::test_support as support;
use jinnxd_filesystem::HostFileSystem;
use std::{
    fs,
    io::{Seek, SeekFrom, Write},
    sync::atomic::{AtomicBool, Ordering},
};
#[test]
fn xci_trim_checks_padding_before_changing_length() {
    let dir = support::Directory::new();
    let path = dir.0.join("game.XCI");
    let mut bytes = vec![0xff; 0x8200];
    bytes[0x100..0x104].copy_from_slice(b"HEAD");
    bytes[0x10d] = 0xfa;
    bytes[0x118..0x11c].copy_from_slice(&63u32.to_le_bytes());
    bytes[0x8100] = 7;
    fs::write(&path, &bytes).unwrap();
    let cancel = AtomicBool::new(false);
    let mut progress = |_| {};
    let result = xci_operation(&path, XciAction::Trim, &cancel, &mut progress).unwrap();
    assert_eq!(result.outcome, Some(XciOutcome::FreeSpaceCheckFailed));
    assert_eq!(fs::metadata(&path).unwrap().len(), 0x8200);
    let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.seek(SeekFrom::Start(0x8100)).unwrap();
    file.write_all(&[0xff]).unwrap();
    drop(file);
    let result = xci_operation(&path, XciAction::Trim, &cancel, &mut progress).unwrap();
    assert_eq!(result.outcome, Some(XciOutcome::Successful));
    assert_eq!(fs::metadata(&path).unwrap().len(), 0x8000);
    assert_eq!(inspect_xci(&path).unwrap().trimmed_size(), 0x8000);
}
#[test]
fn xci_untrim_preserves_partial_progress_on_cancel() {
    let dir = support::Directory::new();
    let path = dir.0.join("game.xci");
    let mut bytes = vec![0; 0x9000];
    bytes[0x1100..0x1104].copy_from_slice(b"HEAD");
    bytes[0x110d] = 0xfa;
    bytes[0x1118..0x111c].copy_from_slice(&63u32.to_le_bytes());
    fs::write(&path, &bytes).unwrap();
    let info = inspect_xci(&path).unwrap();
    assert!(info.key_area);
    assert_eq!(info.trimmed_size(), 0x9000);
    let cancel = AtomicBool::new(false);
    let mut progress = |event: crate::operations::Progress| {
        if event.current > 0 {
            cancel.store(true, Ordering::Release);
        }
    };
    let result = xci_operation(&path, XciAction::Untrim, &cancel, &mut progress).unwrap();
    assert_eq!(result.outcome, Some(XciOutcome::Cancelled));
    assert_eq!(fs::metadata(&path).unwrap().len(), 0x9000 + (8 << 20));
}
#[test]
fn export_and_cache_purge_respect_source_selection() {
    let dir = support::Directory::new();
    let source = dir.0.join("source");
    fs::create_dir_all(source.join("sub")).unwrap();
    fs::write(source.join("sub/file"), [1, 2, 3, 4]).unwrap();
    let source = HostFileSystem::open(source, false).unwrap();
    let out = dir.0.join("out");
    let result = export_file_system(&source, &out, &AtomicBool::new(false), &mut |_| {}).unwrap();
    assert_eq!(result.files, 1);
    assert_eq!(result.bytes, 4);
    assert_eq!(fs::read(out.join("sub/file")).unwrap(), [1, 2, 3, 4]);
    let cache = dir.0.join("cache");
    fs::create_dir_all(cache.join("cpu/0")).unwrap();
    fs::create_dir_all(cache.join("cpu/1")).unwrap();
    for name in [
        "version-default.ptc2",
        "version-default.info",
        "unrelated.txt",
    ] {
        fs::write(cache.join("cpu/0").join(name), []).unwrap();
    }
    fs::write(cache.join("cpu/1/version-default.info"), []).unwrap();
    purge_cache(&cache, CacheKind::Cpu).unwrap();
    assert!(!cache.join("cpu/0/version-default.ptc2").exists());
    assert!(cache.join("cpu/0/version-default.info").exists());
    assert!(cache.join("cpu/1/version-default.info").exists());
    purge_cache(&cache, CacheKind::CpuAll).unwrap();
    assert!(!cache.join("cpu/0/version-default.info").exists());
    assert!(!cache.join("cpu/1/version-default.info").exists());
    assert!(cache.join("cpu/0/unrelated.txt").exists());
}
#[cfg(unix)]
#[test]
fn export_rejects_destination_symlinks() {
    let dir = support::Directory::new();
    let source = dir.0.join("source");
    fs::create_dir(&source).unwrap();
    fs::write(source.join("file"), b"new").unwrap();
    let outside = dir.0.join("outside");
    fs::write(&outside, b"original").unwrap();
    let destination = dir.0.join("out");
    fs::create_dir(&destination).unwrap();
    std::os::unix::fs::symlink(&outside, destination.join("file")).unwrap();
    let source = HostFileSystem::open(source, false).unwrap();
    assert!(
        export_file_system(&source, &destination, &AtomicBool::new(false), &mut |_| {}).is_err()
    );
    assert_eq!(fs::read(outside).unwrap(), b"original");
}

#[test]
fn library_scan_reads_metadata_without_decoding_executables() {
    use crate::operations::{Operation, OperationContext};
    let dir = support::Directory::new();
    let games = dir.0.join("games-to-scan");
    fs::create_dir(&games).unwrap();
    fs::write(games.join("Homebrew.nso"), b"metadata-only list entry").unwrap();
    let first_id = 0x0100_0000_1234_0001u64;
    let second_id = first_id + 1;
    for (name, id) in [("First", first_id), ("Second", second_id)] {
        let mut bytes = vec![0; 0xc8 + 0x4000];
        bytes[0x10..0x14].copy_from_slice(b"NRO0");
        bytes[0x18..0x1c].copy_from_slice(&0x90u32.to_le_bytes());
        bytes[0x90..0x94].copy_from_slice(b"ASET");
        bytes[0xa8..0xb0].copy_from_slice(&0x38u64.to_le_bytes());
        bytes[0xb0..0xb8].copy_from_slice(&0x4000u64.to_le_bytes());
        bytes[0xc8..0xc8 + name.len()].copy_from_slice(name.as_bytes());
        bytes[0xc8 + 0x3078..0xc8 + 0x3080].copy_from_slice(&id.to_le_bytes());
        let path = games.join(format!("{name}.nro"));
        fs::write(&path, bytes).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_len(64 << 20)
            .unwrap();
    }
    let mut context = OperationContext::new(dir.0.join("data"), Default::default());
    context.options.max_file_bytes = 0x1000;
    let result = context
        .execute(
            Operation::LibraryScan {
                directories: vec![games],
            },
            &AtomicBool::new(false),
            &mut |_| {},
        )
        .unwrap();
    let entries = result["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0]["name"], "Homebrew");
    assert_eq!(entries[0]["file_size"], 24);
    assert_eq!(entries[1]["application_id"], format!("{first_id:016x}"));
    assert_eq!(entries[2]["application_id"], format!("{second_id:016x}"));
    assert_eq!(entries[1]["name"], "First");
    assert_eq!(entries[2]["name"], "Second");
    assert_eq!(entries[1]["file_size"], 64 << 20);
    assert!(result["errors"].as_array().unwrap().is_empty());
}

fn listed_saves(context: &mut crate::operations::OperationContext, space: u8) -> Vec<String> {
    let listed = context
        .execute(
            crate::operations::Operation::SaveList { space },
            &AtomicBool::new(false),
            &mut |_| {},
        )
        .unwrap();
    let entries = listed.as_array().unwrap().iter();
    entries
        .map(|entry| entry["id"].as_str().unwrap().to_owned())
        .collect()
}

/// Host save operations use the process's FS server, the one initialized at
/// startup, so they see the save index it recovered.
#[test]
fn save_operations_use_recovered_process_fs_index() {
    use crate::operations::OperationContext;
    use jinnxd_filesystem::{EmulatedStorage, ExtraData, SaveAttribute, SaveRepository};
    let dir = support::Directory::new();
    let data = dir.0.join("data");
    // An earlier process marked a save for deletion and exited.
    let earlier = SaveRepository::new(std::sync::Arc::new(EmulatedStorage::new(&data).unwrap()));
    let marked = SaveAttribute::new(0, [0; 2], 0x8000000000004000, 0, 0, 0);
    let id = earlier.create(0, marked, ExtraData::default()).unwrap();
    earlier.set_state(0, id, 3).unwrap();
    drop(earlier);

    // The first save operation runs the startup recovery, which deletes it.
    let mut context = OperationContext::new(data.clone(), Default::default());
    assert_eq!(listed_saves(&mut context, 0), Vec::<String>::new());

    // A save a running session creates afterwards is in the same live index.
    let (_, live) =
        jinnxd_services::filesystem::open_save_repository(EmulatedStorage::new(&data).unwrap())
            .unwrap();
    let attribute = SaveAttribute::new(0, [0; 2], 0x8000000000004001, 0, 0, 0);
    let created = live.create(0, attribute, ExtraData::default()).unwrap();
    assert_eq!(listed_saves(&mut context, 0), [format!("{created:016x}")]);
}
