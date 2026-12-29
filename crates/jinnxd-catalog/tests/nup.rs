mod support;
use jinnxd_catalog::{
    ContentFormat, ContentLoader, DlcContainer, DlcNca, LaunchOptions, LaunchSelectionOverrides,
    SelectionStore, TitleUpdates, UpdateKind,
};
use jinnxd_content::{
    SegmentKind,
    keys::KeySet,
    nca::NcaSectionRole,
    romfs::{RomFsArchive, RomFsLimits},
};
use jinnxd_filesystem::{DirectoryMode, FileSystem, OpenMode, Storage, StorageReader};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, sync::Arc};

const APP: u64 = 0x0100000012340000;
const DLC: u64 = APP + 0x1001;
const BUNDLE: &[u8] = include_bytes!("../../jinnxd-content/tests/data/nup-bundle.nup");
const UPDATE: &[u8] = include_bytes!("../../jinnxd-content/tests/data/nup-update.nup");
fn loader(root: &Path) -> ContentLoader {
    ContentLoader::new(KeySet::default(), SelectionStore::new(root.join("games")))
}
fn save_no_update(loader: &ContentLoader) {
    let mut updates = TitleUpdates::default();
    updates.select_no_update(UpdateKind::Nup);
    loader.selections().save_updates(APP, &updates).unwrap();
}
fn file(fs: &dyn FileSystem, path: &str) -> Vec<u8> {
    let file = fs.open_file(path, OpenMode::READ).unwrap();
    let mut bytes = vec![0; file.size().unwrap() as usize];
    assert_eq!(file.read(0, &mut bytes).unwrap(), bytes.len());
    bytes
}
fn romfs(storage: Arc<dyn Storage>, path: &str) -> Vec<u8> {
    let mut archive = RomFsArchive::open(
        StorageReader::new(storage),
        RomFsLimits {
            max_metadata_bytes: 64 << 20,
            max_entries: 1 << 20,
        },
    )
    .unwrap();
    let node = archive.find_file(path.as_bytes()).unwrap().unwrap();
    let mut bytes = vec![0; archive.entry(node).unwrap().size as usize];
    archive.read(node, 0, &mut bytes).unwrap();
    bytes
}

#[test]
fn keyless_bundle_launch_retains_selected_content_and_dlc() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("bundle.NUP");
    fs::write(&path, BUNDLE).unwrap();
    assert_eq!(ContentFormat::of(&path), Some(ContentFormat::Nup));
    let mut loader = loader(root.path());
    let updates = loader
        .inspect_updates(&path, LaunchOptions::default())
        .unwrap();
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].metadata.version, 131072);
    let choices = loader
        .inspect_add_on_content(&path, LaunchOptions::default())
        .unwrap();
    assert_eq!(choices.len(), 2);
    assert_ne!(choices[0].nca_path, choices[1].nca_path);
    let mut second = jinnxd_catalog::AddOnContentCatalog::default();
    second
        .add(
            DLC,
            path.clone(),
            Some(choices[1].nca_path.clone()),
            false,
            &mut KeySet::default(),
        )
        .unwrap();
    assert_eq!(
        romfs(
            second
                .open_data(DLC, &KeySet::default(), LaunchOptions::default())
                .unwrap()
                .unwrap(),
            "/addon"
        ),
        b"second add-on"
    );
    assert_eq!(choices[0].title_id, DLC);
    loader.set_selection_overrides(LaunchSelectionOverrides {
        selected_update: Some(path.clone()),
        update_version: None,
        dlc: Some(vec![DlcContainer {
            path: Some(path.to_str().unwrap().to_owned()),
            dlc_nca_list: Some(vec![DlcNca {
                path: Some(choices[0].nca_path.clone()),
                title_id: DLC,
                is_enabled: true,
            }]),
        }]),
    });
    let launch = loader
        .prepare_with_registration(&path, LaunchOptions::default(), |_, _| {
            panic!("NUP must not enter NCA registration")
        })
        .unwrap();
    assert_eq!(launch.application_id, APP);
    assert_eq!(launch.program_id, APP);
    assert_eq!(launch.display_version, "131072");
    assert!(!launch.homebrew);
    assert_eq!(
        launch.modules[0].image.segment(SegmentKind::Text).data,
        [0x73; 4]
    );
    let data = launch
        .add_on_content
        .open_data(DLC, &KeySet::default(), LaunchOptions::default())
        .unwrap()
        .unwrap();
    drop(loader);
    assert_eq!(romfs(launch.romfs.unwrap(), "/nested/shared"), [0x73; 4096]);
    assert_eq!(romfs(data, "/addon"), b"DLC".repeat(2048));
}

#[test]
fn metadata_and_export_preserve_language_empty_dirs_and_reads() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("base.nup");
    fs::write(&path, BUNDLE).unwrap();
    let mut loader = loader(root.path());
    let options = LaunchOptions {
        language: 2,
        ..LaunchOptions::default()
    };
    let info = loader.inspect_library(&path, options).unwrap();
    assert_eq!(info[0].application_id, APP);
    let control = loader
        .application_control(&path, APP, options)
        .unwrap()
        .unwrap();
    let default_info = loader
        .inspect_library(&path, LaunchOptions::default())
        .unwrap();
    assert_ne!(info[0].name, default_info[0].name);
    assert!(!info[0].control_present);
    assert!(control.as_bytes().iter().all(|&byte| byte == 0));
    assert!(
        loader
            .inspect_artwork(&path, APP, options)
            .unwrap()
            .unwrap()
            .starts_with(b"\x89PNG")
    );
    let fs = loader
        .open_section_file_system(&path, NcaSectionRole::Data, options)
        .unwrap();
    assert_eq!(
        fs.open_directory("/empty", DirectoryMode::ALL)
            .unwrap()
            .count()
            .unwrap(),
        0
    );
    assert_eq!(file(fs.as_ref(), "/plain"), b"raw");
    assert_eq!(file(fs.as_ref(), "/zero"), b"");
    assert!(fs.open_file("/plain", OpenMode::WRITE).is_err());
    let compressed = fs.open_file("/duplicate", OpenMode::READ).unwrap();
    drop(fs);
    drop(loader);
    let mut tail = [0; 17];
    assert_eq!(compressed.read(4080, &mut tail).unwrap(), 16);
    assert_eq!(&tail[..16], [b'A'; 16]);
}

#[test]
fn standalone_updates_require_a_base_and_respect_selection() {
    let root = tempfile::tempdir().unwrap();
    let base = root.path().join("base.nup");
    let update = root.path().join("update.nup");
    fs::write(&base, BUNDLE).unwrap();
    fs::write(&update, UPDATE).unwrap();
    let mut loader = loader(root.path());
    assert!(
        loader
            .inspect_library(&update, LaunchOptions::default())
            .unwrap()
            .is_empty()
    );
    assert!(
        loader
            .prepare_with_registration(&update, LaunchOptions::default(), |_, _| Ok(()))
            .is_err()
    );
    loader.set_selection_overrides(LaunchSelectionOverrides {
        selected_update: Some(update.clone()),
        update_version: None,
        dlc: None,
    });
    let launch = loader
        .prepare_with_registration(&base, LaunchOptions::default(), |_, _| Ok(()))
        .unwrap();
    assert_eq!(
        launch.modules[0].image.segment(SegmentKind::Text).data,
        [0x94; 4]
    );
    assert_eq!(romfs(launch.romfs.unwrap(), "/nested/shared"), [b'Z'; 4096]);
    loader.set_selection_overrides(LaunchSelectionOverrides {
        selected_update: Some("".into()),
        update_version: None,
        dlc: None,
    });
    let launch = loader
        .prepare_with_registration(&base, LaunchOptions::default(), |_, _| Ok(()))
        .unwrap();
    assert_eq!(
        launch.modules[0].image.segment(SegmentKind::Text).data,
        [0x31; 4]
    );
    let options = LaunchOptions {
        application_id: APP + 0x2000,
        ..LaunchOptions::default()
    };
    assert!(
        loader
            .prepare_with_registration(&base, options, |_, _| Ok(()))
            .is_err()
    );
}

#[test]
fn launch_mounts_the_requested_bundled_update() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("bundle.nup");
    fs::write(&path, BUNDLE).unwrap();
    let mut loader = loader(root.path());
    let options = LaunchOptions::default();
    let select = |version| LaunchSelectionOverrides {
        selected_update: Some(path.clone()),
        update_version: Some(version),
        ..Default::default()
    };
    loader.set_selection_overrides(select(65_536));
    let launch = loader
        .prepare_with_registration(&path, options, |_, _| Ok(()))
        .unwrap();
    assert_eq!(
        launch.modules[0].image.segment(SegmentKind::Text).data,
        [0x52; 4]
    );
    loader.set_selection_overrides(select(1));
    assert!(matches!(
        loader.prepare_with_registration(&path, options, |_, _| Ok(())),
        Err(jinnxd_catalog::CatalogError::MissingUpdate {
            application: APP,
            version: 1
        })
    ));
}

#[test]
fn bundled_update_applies_until_a_selection_is_saved() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("bundle.nup");
    fs::write(&path, BUNDLE).unwrap();
    let mut loader = loader(root.path());
    let text = |loader: &mut ContentLoader| {
        loader
            .prepare_with_registration(&path, LaunchOptions::default(), |_, _| Ok(()))
            .unwrap()
            .modules[0]
            .image
            .segment(SegmentKind::Text)
            .data
            .to_vec()
    };
    assert_eq!(text(&mut loader), [0x73; 4]);
    // A saved selection of no update is honoured.
    save_no_update(&loader);
    assert_eq!(text(&mut loader), [0x31; 4]);
}

/// Launches the bundle with its bundled update, then with no update selected.
fn launch_with_and_without_update(root: &Path) -> [jinnxd_catalog::LaunchContent; 2] {
    let path = root.join("bundle.nup");
    fs::write(&path, BUNDLE).unwrap();
    let mut loader = loader(root);
    let launch = |loader: &mut ContentLoader| {
        loader
            .prepare_with_registration(&path, LaunchOptions::default(), |_, _| Ok(()))
            .unwrap()
    };
    let updated = launch(&mut loader);
    save_no_update(&loader);
    [updated, launch(&mut loader)]
}

#[test]
fn module_the_update_dropped_is_not_loaded() {
    let root = tempfile::tempdir().unwrap();
    let [updated, base] = launch_with_and_without_update(root.path());
    let names = |launch: &jinnxd_catalog::LaunchContent| {
        launch
            .modules
            .iter()
            .map(|m| m.name.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(names(&base), ["main", "subsdk0"]);
    assert_eq!(names(&updated), ["main"]);
}

#[test]
fn file_the_update_removed_is_not_visible() {
    let root = tempfile::tempdir().unwrap();
    let [updated, base] = launch_with_and_without_update(root.path());
    let present = |launch: jinnxd_catalog::LaunchContent| {
        let archive = RomFsArchive::open(
            StorageReader::new(launch.romfs.unwrap()),
            RomFsLimits {
                max_metadata_bytes: 64 << 20,
                max_entries: 1 << 20,
            },
        )
        .unwrap();
        archive.find_file(b"/removed").unwrap().is_some()
    };
    assert!(present(base));
    assert!(!present(updated));
}

#[test]
fn unavailable_saved_updates_resume_when_the_file_returns() {
    let root = tempfile::tempdir().unwrap();
    let base = root.path().join("base.nup");
    let update = root.path().join("update.nup");
    fs::write(&base, BUNDLE).unwrap();
    let mut loader = loader(root.path());
    loader
        .selections()
        .save_updates(APP, &support::selecting(&update))
        .unwrap();
    for (available, marker) in [(false, 0x31), (true, 0x94)] {
        if available {
            fs::write(&update, UPDATE).unwrap();
        }
        assert_eq!(
            loader
                .inspect_library(&base, LaunchOptions::default())
                .unwrap()
                .len(),
            1
        );
        let launch = loader
            .prepare_with_registration(&base, LaunchOptions::default(), |_, _| Ok(()))
            .unwrap();
        assert_eq!(
            launch.modules[0].image.segment(SegmentKind::Text).data,
            [marker; 4]
        );
    }
}

#[test]
fn update_and_npdm_program_indices_must_match_the_request() {
    let root = tempfile::tempdir().unwrap();
    let base = root.path().join("base.nup");
    let update = root.path().join("update.nup");
    fs::write(&base, BUNDLE).unwrap();
    let mut loader = loader(root.path());
    for (fixture, path, options) in [
        (UPDATE, &update, LaunchOptions::default()),
        (
            BUNDLE,
            &base,
            LaunchOptions {
                program_index: 1,
                ..LaunchOptions::default()
            },
        ),
    ] {
        let mut bytes = fixture.to_vec();
        let toc = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let size = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
        bytes[toc + 0x30] |= 1;
        let digest = Sha256::digest(&bytes[toc..toc + size]);
        bytes[0x18..0x38].copy_from_slice(&digest);
        let count = u32::from_le_bytes(bytes[toc + 4..toc + 8].try_into().unwrap()) as usize;
        let mut identity = Sha256::new();
        for package in bytes[toc + 0x30..toc + 0x30 + count * 0x40].chunks_exact(0x40) {
            identity.update(&package[..8]);
            identity.update(&package[0x14..0x19]);
        }
        bytes[0x50..0x60].copy_from_slice(&identity.finalize()[..16]);
        fs::write(path, bytes).unwrap();
        loader.set_selection_overrides(LaunchSelectionOverrides {
            selected_update: Some(if path == &update {
                update.clone()
            } else {
                "".into()
            }),
            update_version: None,
            dlc: None,
        });
        let result = loader.prepare_with_registration(&base, options, |_, _| Ok(()));
        assert!(
            matches!(result, Err(jinnxd_catalog::CatalogError::MissingProgram(_))),
            "{path:?}: {:?}",
            result.as_ref().err()
        );
    }
}

#[test]
fn nup_update_cannot_replace_the_base_guest_target() {
    use jinnxd_content::{GuestTarget, nup::NupArchive};
    let mut bytes = BUNDLE.to_vec();
    let archive = NupArchive::open(std::io::Cursor::new(&bytes)).unwrap();
    let root = archive.packages()[0].exefs.unwrap();
    let node = *archive
        .children(root)
        .unwrap()
        .iter()
        .find(|&&node| archive.entry(node).unwrap().name == "main.npdm")
        .unwrap();
    drop(archive);
    let read64 = |b: &[u8], at| u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) as usize;
    let toc = read64(&bytes, 8);
    let toc_size = read64(&bytes, 16);
    let directories = read64(&bytes, toc + 8);
    let packages = u32::from_le_bytes(bytes[toc + 4..toc + 8].try_into().unwrap()) as usize;
    let record =
        toc + 0x30 + packages * 0x40 + directories * 0x18 + (node as usize - directories) * 0x50;
    // The base's NPDM moves to a new extent; the updates keep the original NX NPDM.
    let payload = support::nx2_npdm(APP);
    let offset = bytes.len().next_multiple_of(16);
    bytes.resize(offset, 0);
    bytes.extend_from_slice(&payload);
    for (field, value) in [(8, payload.len()), (0x10, offset), (0x18, payload.len())] {
        bytes[record + field..record + field + 8].copy_from_slice(&(value as u64).to_le_bytes());
    }
    bytes[record + 0x20..record + 0x40].copy_from_slice(&Sha256::digest(&payload));
    bytes[record + 0x40] = 0;
    let length = bytes.len() as u64;
    bytes[0x40..0x48].copy_from_slice(&length.to_le_bytes());
    let digest = Sha256::digest(&bytes[toc..toc + toc_size]);
    bytes[0x18..0x38].copy_from_slice(&digest);
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("base.nup");
    fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        loader(temp.path())
            .prepare_with_registration(&path, LaunchOptions::default(), |_, _| Ok(())),
        Err(jinnxd_catalog::CatalogError::GuestTargetMismatch {
            expected: GuestTarget::Nx2,
            actual: GuestTarget::Nx1
        })
    ));
}

/// The bundle with the first byte of every `plain` file's extent changed; its records still
/// carry the digest of the original bytes.
fn corrupt_plain() -> Vec<u8> {
    use jinnxd_content::nup::NupArchive;
    let mut bytes = BUNDLE.to_vec();
    let read64 = |b: &[u8], at| u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) as usize;
    let toc = read64(&bytes, 8);
    let packages = u32::from_le_bytes(bytes[toc + 4..toc + 8].try_into().unwrap()) as usize;
    let directories = read64(&bytes, toc + 8);
    let files = read64(&bytes, toc + 0x10);
    let archive = NupArchive::open(std::io::Cursor::new(BUNDLE)).unwrap();
    let mut extents = std::collections::BTreeSet::new();
    for node in directories..directories + files {
        if archive.entry(node as u32).unwrap().name == "plain" {
            let record =
                toc + 0x30 + packages * 0x40 + directories * 0x18 + (node - directories) * 0x50;
            assert_eq!(bytes[record + 0x40], 0);
            extents.insert(read64(&bytes, record + 0x10));
        }
    }
    assert!(!extents.is_empty());
    for extent in extents {
        bytes[extent] ^= 1;
    }
    bytes
}

#[test]
fn raw_file_reads_from_an_offset() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("bundle.nup");
    fs::write(&path, BUNDLE).unwrap();
    let fs = loader(root.path())
        .open_section_file_system(&path, NcaSectionRole::Data, LaunchOptions::default())
        .unwrap();
    let plain = fs.open_file("/plain", OpenMode::READ).unwrap();
    let mut tail = [0; 4];
    assert_eq!(plain.read(1, &mut tail).unwrap(), 2);
    assert_eq!(&tail[..2], b"aw");
    assert_eq!(plain.read(3, &mut tail).unwrap(), 0);
}

#[test]
fn verify_reports_each_file_that_fails_its_hash() {
    use jinnxd_content::nup::NupError;
    use std::sync::atomic::AtomicBool;
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("bundle.nup");
    fs::write(&path, BUNDLE).unwrap();
    let cancel = AtomicBool::new(false);
    let intact = jinnxd_catalog::verify_nup(&path, &cancel, &mut |_| {}).unwrap();
    assert!(intact.failures.is_empty() && !intact.cancelled);
    fs::write(&path, corrupt_plain()).unwrap();
    let report = jinnxd_catalog::verify_nup(&path, &cancel, &mut |_| {}).unwrap();
    assert_eq!(report.files, intact.files);
    // Files with identical contents share the corrupted extent, so they fail too.
    assert!(
        report
            .failures
            .iter()
            .any(|f| f.path.ends_with("/romfs/plain"))
    );
    for failure in &report.failures {
        assert!(matches!(failure.error, NupError::HashMismatch));
    }
}

#[test]
fn disk_decode_refuses_a_tiny_frame_with_a_huge_size() {
    use jinnxd_content::nup::NupArchive;
    let mut bytes = BUNDLE.to_vec();
    let read64 = |b: &[u8], at| u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) as usize;
    let toc = read64(&bytes, 8);
    let toc_size = read64(&bytes, 16);
    let packages = u32::from_le_bytes(bytes[toc + 4..toc + 8].try_into().unwrap()) as usize;
    let directories = read64(&bytes, toc + 8);
    let files = read64(&bytes, toc + 0x10);
    let record = |node: usize| {
        toc + 0x30 + packages * 0x40 + directories * 0x18 + (node - directories) * 0x50
    };
    let archive = NupArchive::open(std::io::Cursor::new(BUNDLE)).unwrap();
    let extents: std::collections::BTreeSet<_> = (directories..directories + files)
        .filter(|&node| archive.entry(node as u32).unwrap().name == "duplicate")
        .map(|node| read64(&bytes, record(node) + 0x10))
        .collect();
    // Files that share these frames must keep one size, so every record of them grows.
    let claimed = 1u64 << 30;
    for node in directories..directories + files {
        let at = record(node);
        if extents.contains(&read64(&bytes, at + 0x10)) {
            assert_eq!(bytes[at + 0x40], 1);
            bytes[at + 8..at + 16].copy_from_slice(&claimed.to_le_bytes());
        }
    }
    let digest = Sha256::digest(&bytes[toc..toc + toc_size]);
    bytes[0x18..0x38].copy_from_slice(&digest);
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("bundle.nup");
    fs::write(&path, bytes).unwrap();
    let fs = loader(root.path())
        .open_section_file_system(&path, NcaSectionRole::Data, LaunchOptions::default())
        .unwrap();
    let file = fs.open_file("/duplicate", OpenMode::READ).unwrap();
    assert!(file.read(0, &mut [0; 16]).is_err());
    // Nothing reached the disk cache, not even its directory.
    let mut pending = vec![root.path().join("games")];
    while let Some(directory) = pending.pop() {
        for row in fs::read_dir(&directory).into_iter().flatten() {
            let row = row.unwrap();
            assert_ne!(row.file_name(), "nup", "{:?}", row.path());
            if row.file_type().unwrap().is_dir() {
                pending.push(row.path());
            }
        }
    }
}
