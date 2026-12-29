mod support;
use jinnxd_catalog::{CatalogError, ContentLoader, LaunchOptions, SelectionStore, TitleUpdates};
use jinnxd_content::SegmentKind;
use jinnxd_filesystem::OpenMode;
use std::fs;
use support::*;
#[test]
fn temporary_choices_preserve_saved_update_and_dlc_selection() {
    use jinnxd_catalog::{DlcContainer, LaunchSelectionOverrides};
    let t = Temp::new();
    let base = t.0.join("base.nsp");
    let update = t.0.join("override.nsp");
    fs::write(&base, app_package(APP, 0, 0x31, "1.0")).unwrap();
    fs::write(&update, patch_package(APP, 0, 0x72, "2.0", true)).unwrap();
    let store = SelectionStore::new(t.0.join("games"));
    let mut saved_updates = TitleUpdates::default();
    saved_updates.paths.push("saved.nsp".into());
    store.save_updates(APP, &saved_updates).unwrap();
    // This saved choice would fail when read during launch; the temporary empty
    // DLC choice supersedes it without deleting its durable metadata.
    let saved_dlc = vec![DlcContainer {
        path: Some("saved-dlc.nsp".into()),
        dlc_nca_list: None,
    }];
    store.save_dlc(APP, &saved_dlc).unwrap();
    let mut loader = ContentLoader::new(keys(), store);
    loader.set_selection_overrides(LaunchSelectionOverrides {
        selected_update: Some(update),
        update_version: None,
        dlc: Some(Vec::new()),
    });
    let launch = loader
        .prepare_with_registration(&base, LaunchOptions::default(), |_, _| Ok(()))
        .unwrap();
    assert_eq!(launch.application_id, APP);
    assert_eq!(launch.control.display_version(), "2.0");
    assert_eq!(
        launch.modules[0].image.segment(SegmentKind::Text).data,
        &[0x72; 4]
    );
    assert!(launch.add_on_content.is_empty());
    let restarted = SelectionStore::new(t.0.join("games"));
    assert_eq!(restarted.updates(APP).unwrap(), saved_updates);
    assert_eq!(restarted.dlc(APP).unwrap(), saved_dlc);
}
#[test]
fn saved_selection_updates_content_and_outlives_owners() {
    let t = Temp::new();
    let base = t.0.join("base.nsp");
    let update = t.0.join("update.nsp");
    fs::write(&base, app_package(APP, 2, 0x31, "1.0")).unwrap();
    fs::write(&update, patch_package(APP, 2, 0x72, "2.0", true)).unwrap();
    let store = SelectionStore::new(t.0.join("games"));
    store.save_updates(APP, &selecting(&update)).unwrap();
    drop(store);
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    let launch = loader
        .prepare_with_registration(
            &base,
            LaunchOptions {
                program_index: 2,
                ..Default::default()
            },
            |_, _| Ok(()),
        )
        .unwrap();
    assert_eq!(launch.program_index, 2);
    assert_eq!(launch.application_id, APP);
    assert_eq!(launch.control.display_version(), "2.0");
    assert_eq!(
        launch.modules[0].image.segment(SegmentKind::Text).data,
        &[0x72; 4]
    );
    let file = launch
        .exefs
        .as_ref()
        .unwrap()
        .open_file("/main", OpenMode::READ)
        .unwrap();
    let rom = launch.romfs.clone().unwrap();
    drop(launch);
    drop(loader);
    let mut b = [0; 4];
    assert_eq!(file.read(0, &mut b).unwrap(), 4);
    assert_eq!(&b, b"NSO0");
    let mut header = [0; 8];
    rom.read(0, &mut header).unwrap();
    assert_eq!(u64::from_le_bytes(header), 80);
}
#[test]
fn program_index_ignores_cnmt_id_offset() {
    let t = Temp::new();
    let base = t.0.join("base.nsp");
    fs::write(&base, app_package(APP, 2, 0x31, "1.0")).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    assert!(matches!(
        loader.prepare_with_registration(&base, LaunchOptions::default(), |_, _| Ok(())),
        Err(CatalogError::PackageLoadFailed(failure)) if matches!(*failure.cause,CatalogError::MissingProgram(0))
    ));
    let launch = loader
        .prepare_with_registration(
            &base,
            LaunchOptions {
                program_index: 2,
                ..Default::default()
            },
            |_, _| Ok(()),
        )
        .unwrap();
    assert_eq!(launch.application_id, APP);
    assert!(matches!(
        loader.prepare_with_registration(&base, LaunchOptions {
                application_id: APP + 1,
                program_index: 2,
                ..Default::default()
            }, |_, _| Ok(())),
        Err(CatalogError::PackageLoadFailed(failure)) if matches!(*failure.cause,CatalogError::MissingProgram(_))
    ));
}
#[test]
fn missing_update_falls_back_and_codeless_update_fails() {
    let t = Temp::new();
    let base = t.0.join("base.nsp");
    fs::write(&base, app_package(APP, 0, 0x31, "1.0")).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    loader
        .selections()
        .save_updates(APP, &selecting(&t.0.join("missing.nsp")))
        .unwrap();
    let launch = loader
        .prepare_with_registration(&base, Default::default(), |_, _| Ok(()))
        .unwrap();
    assert_eq!(
        launch.modules[0].image.segment(SegmentKind::Text).data,
        &[0x31; 4]
    );
    let update = t.0.join("update.nsp");
    fs::write(&update, patch_package(APP, 0, 0x72, "2.0", false)).unwrap();
    loader
        .selections()
        .save_updates(APP, &selecting(&update))
        .unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&base, Default::default(), |_, _| Ok(())),
        Err(CatalogError::PackageLoadFailed(failure)) if matches!(*failure.cause,CatalogError::MissingExeFs)
    ));
}
#[test]
fn malformed_base_selection_precedes_saved_update_json() {
    let t = Temp::new();
    let base = t.0.join("base.nsp");
    fs::write(&base, app_package(APP, 0, 0x31, "1.0")).unwrap();
    let games = t.0.join("games");
    fs::create_dir_all(games.join(format!("{APP:016x}"))).unwrap();
    fs::write(games.join(format!("{APP:016x}/updates.json")), "{broken").unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(games));
    assert!(matches!(
        loader.prepare_with_registration(&base, LaunchOptions {
                application_id: APP + 1,
                ..Default::default()
            }, |_, _| Ok(())),
        Err(CatalogError::PackageLoadFailed(failure)) if matches!(*failure.cause,CatalogError::MissingProgram(_))
    ));
    assert!(matches!(
        loader.prepare_with_registration(&base, Default::default(), |_, _| Ok(())),
        Err(CatalogError::Json(_))
    ));
}
#[test]
fn unpacked_exefs_and_nso_load_their_executable_modules() {
    let t = Temp::new();
    fs::write(t.0.join("main"), nso(0x53)).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    let unpacked = loader
        .open_unpacked(&t.0)
        .and_then(|exefs| exefs.prepare(None, Default::default()))
        .unwrap();
    assert_eq!(unpacked.modules[0].name, "main");
    assert!(unpacked.romfs.is_none());
    let nso_path = t.0.join("program.nso");
    fs::write(&nso_path, nso(0x54)).unwrap();
    let launch = loader
        .prepare_with_registration(&nso_path, Default::default(), |_, _| Ok(()))
        .unwrap();
    assert!(launch.homebrew);
    assert_eq!(launch.program_id, 0);
    assert_eq!(launch.modules[0].name, "program");
}

fn program_package(code: Vec<u8>, control: Vec<u8>) -> Vec<u8> {
    pfs(&[
        (
            format!("{}.cnmt.nca", hex(3)),
            meta_nca(
                APP,
                0x80,
                cnmt(
                    APP,
                    0x80,
                    APP,
                    1,
                    &[(1, 1, 0, [0; 32]), (2, 3, 0, [0; 32])],
                    &[],
                ),
            ),
        ),
        (format!("{}.nca", hex(1)), nca(APP, 0, &[(0, false, code)])),
        (format!("{}.nca", hex(2)), control),
    ])
}

#[test]
fn npdm_then_control_then_modules_define_launch_failure_order() {
    let t = Temp::new();
    let path = t.0.join("base.nsp");
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    let bad_control = || nca(APP, 2, &[(0, true, b"bad romfs".to_vec())]);
    fs::write(
        &path,
        program_package(
            pfs(&[
                ("main.npdm".into(), b"bad".to_vec()),
                ("main".into(), b"bad nso".to_vec()),
            ]),
            bad_control(),
        ),
    )
    .unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&path, Default::default(), |_, _| Ok(())),
        Err(CatalogError::Npdm(_))
    ));
    fs::write(
        &path,
        program_package(pfs(&[("main".into(), b"bad nso".to_vec())]), bad_control()),
    )
    .unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&path, Default::default(), |_, _| Ok(())),
        Err(CatalogError::RomFs(_))
    ));
    fs::write(
        &path,
        program_package(
            pfs(&[("main".into(), b"bad nso".to_vec())]),
            nca(APP, 2, &[(0, true, rom("control.nacp", &nacp("1.0")))]),
        ),
    )
    .unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&path, Default::default(), |_, _| Ok(())),
        Err(CatalogError::Executable(_))
    ));
}

#[test]
fn raw_nca_and_exefs_retry_preserve_files() {
    let t = Temp::new();
    let raw = t.0.join("raw.nca");
    fs::write(
        &raw,
        nca(APP, 0, &[(0, false, pfs(&[("main".into(), nso(0x36))]))]),
    )
    .unwrap();
    let store = SelectionStore::new(t.0.join("games"));
    let dir = t.0.join(format!("games/{APP:016x}"));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("updates.json"), "{broken").unwrap();
    let mut loader = ContentLoader::new(keys(), store);
    let launch = loader
        .prepare_with_registration(&raw, Default::default(), |_, _| Ok(()))
        .unwrap();
    assert_eq!(
        launch.modules[0].image.segment(SegmentKind::Text).data,
        &[0x36; 4]
    );
    let package = t.0.join("exefs.nsp");
    fs::write(&package, pfs(&[("main".into(), nso(0x37))])).unwrap();
    let retry = loader
        .open_package_exefs(&package)
        .and_then(|exefs| exefs.prepare(None, Default::default()))
        .unwrap();
    assert!(retry.homebrew);
    let file = retry
        .exefs
        .unwrap()
        .open_file("/main", OpenMode::READ)
        .unwrap();
    drop(loader);
    let mut magic = [0; 4];
    file.read(0, &mut magic).unwrap();
    assert_eq!(&magic, b"NSO0");
}

#[test]
fn launch_budgets_bound_executable_and_external_romfs_failures() {
    let t = Temp::new();
    fs::write(t.0.join("main"), nso(0x31)).unwrap();
    fs::write(t.0.join("sdk"), nso(0x32)).unwrap();
    let loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    assert!(matches!(
        loader.open_unpacked(&t.0).and_then(|exefs| exefs.prepare(
            Some(&t.0.join("missing.romfs")),
            LaunchOptions {
                max_total_image_bytes: 40,
                ..Default::default()
            }
        )),
        Err(CatalogError::Executable(_))
    ));
    let modules = loader
        .open_unpacked(&t.0)
        .and_then(|exefs| exefs.prepare(None, Default::default()))
        .unwrap()
        .modules;
    assert_eq!(
        modules.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(),
        vec!["main", "sdk"]
    );
    assert!(matches!(
        loader
            .open_unpacked(&t.0)
            .and_then(|exefs| exefs.prepare(Some(&t.0.join("missing.romfs")), Default::default())),
        Err(CatalogError::Io(_))
    ));
}

#[test]
fn missing_section_keys_are_absent_at_launch() {
    let t = Temp::new();
    let path = t.0.join("raw.nca");
    let program = || {
        nca(
            APP,
            0,
            &[
                (0, false, pfs(&[("main".into(), nso(0x31))])),
                (1, true, rom("payload", b"game")),
            ],
        )
    };
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    fs::write(&path, set_section_encryption(program(), 0, 3)).unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&path, Default::default(), |_, _| Ok(())),
        Err(CatalogError::MissingExeFs)
    ));
    fs::write(&path, set_section_encryption(program(), 1, 3)).unwrap();
    let launch = loader
        .prepare_with_registration(&path, Default::default(), |_, _| Ok(()))
        .unwrap();
    assert!(launch.romfs.is_none());
    assert_eq!(
        launch.modules[0].image.segment(SegmentKind::Text).data,
        &[0x31; 4]
    );
}

#[test]
fn nro_assets_set_homebrew_id_and_retain_romfs() {
    let t = Temp::new();
    let path = t.0.join("homebrew.nro");
    let mut control = nacp("homebrew");
    put64(&mut control, 0x3038, APP);
    put64(&mut control, 0x3078, APP + 1);
    put64(&mut control, 0x3070, APP + 0x1002);
    fs::write(&path, nro(&control, &rom("payload", b"NRO"))).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    let launch = loader
        .prepare_with_registration(&path, Default::default(), |_, _| Ok(()))
        .unwrap();
    assert!(launch.homebrew);
    assert_eq!(launch.program_id, APP);
    assert_eq!(launch.program_name, "Game");
    let romfs = launch.romfs.unwrap();
    drop(loader);
    let mut header = [0; 8];
    romfs.read(0, &mut header).unwrap();
    assert_eq!(u64::from_le_bytes(header), 80);
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    put64(&mut control, 0x3038, 0);
    fs::write(&path, nro(&control, &[])).unwrap();
    assert_eq!(
        loader
            .prepare_with_registration(&path, Default::default(), |_, _| Ok(()))
            .unwrap()
            .program_id,
        APP + 1
    );
    put64(&mut control, 0x3078, 0);
    fs::write(&path, nro(&control, &[])).unwrap();
    assert_eq!(
        loader
            .prepare_with_registration(&path, Default::default(), |_, _| Ok(()))
            .unwrap()
            .program_id,
        APP + 2
    );
    control[..32].fill(0);
    control[..19].copy_from_slice(b"Switch Verification");
    fs::write(&path, nro(&control, &[])).unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&path, Default::default(), |_, _| Ok(())),
        Err(CatalogError::VerificationHomebrew)
    ));
}

#[test]
fn sparse_nro_assets_ignore_whole_file_limit() {
    use std::io::{Seek, SeekFrom, Write};
    let t = Temp::new();
    let path = t.0.join("large.nro");
    let mut control = nacp("homebrew");
    put64(&mut control, 0x3038, APP);
    let mut prefix = nro(&control, &[]);
    let rom_size = (512u64 << 20) + 17;
    put64(&mut prefix, 0x90 + 0x30, rom_size);
    let rom_start = prefix.len() as u64;
    let mut file = fs::File::create(&path).unwrap();
    file.write_all(&prefix).unwrap();
    file.set_len(rom_start + rom_size).unwrap();
    file.seek(SeekFrom::End(-4)).unwrap();
    file.write_all(b"TAIL").unwrap();
    drop(file);
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    let launch = loader
        .prepare_with_registration(&path, Default::default(), |_, _| Ok(()))
        .unwrap();
    assert_eq!(launch.modules[0].image.program().len(), 0x90);
    drop(launch);
    let launch = loader
        .prepare_with_registration(
            &path,
            LaunchOptions {
                max_file_bytes: 1,
                ..Default::default()
            },
            |_, _| Ok(()),
        )
        .unwrap();
    assert_eq!(launch.program_id, APP);
    assert_eq!(launch.modules[0].image.program().len(), 0x90);
    let storage = launch.romfs.unwrap();
    assert_eq!(storage.size().unwrap(), rom_size);
    drop(loader);
    // An independent write must be visible through the retained open file.
    let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.seek(SeekFrom::End(-4)).unwrap();
    file.write_all(b"LIVE").unwrap();
    drop(file);
    let mut bytes = [0; 4];
    storage.read((rom_size - 4) as i64, &mut bytes).unwrap();
    assert_eq!(&bytes, b"LIVE");
    assert!(storage.read(rom_size as i64, &mut bytes).is_err());
}

#[test]
fn nro_launch_checks_executable_before_bounded_assets() {
    use jinnxd_content::{ContentError, metadata::MetadataError};
    let t = Temp::new();
    let path = t.0.join("invalid.nro");
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    let options = LaunchOptions {
        max_file_bytes: 1,
        max_image_bytes: 1,
        ..Default::default()
    };
    let mut bytes = nro(&[], &[]);
    // An overlapping segment wins over both the allocation limit and bad ASET.
    put32(&mut bytes, 0x28, 0x7f);
    bytes[0x90] = 0;
    fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&path, options, |_, _| Ok(())),
        Err(CatalogError::Executable(ContentError::InvalidLayout))
    ));
    let mut bytes = nro(&[], &[]);
    bytes[0x90] = 0;
    fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&path, options, |_, _| Ok(())),
        Err(CatalogError::Executable(ContentError::ImageTooLarge))
    ));
    for (at, start, size, expected) in [
        (0x08, 0x38, 1, ContentError::Truncated),
        (0x18, u32::MAX as u64, 1, ContentError::SizeOverflow),
        (0x28, 0x38, 1, ContentError::Truncated),
    ] {
        let mut bytes = nro(&[], &[]);
        put64(&mut bytes, 0x90 + at, start);
        put64(&mut bytes, 0x90 + at + 8, size);
        fs::write(&path, &bytes).unwrap();
        assert!(
            matches!(loader.prepare_with_registration(&path, Default::default(), |_, _| Ok(())), Err(CatalogError::Executable(found)) if std::mem::discriminant(&found) == std::mem::discriminant(&expected))
        );
    }
    fs::write(&path, nro(&[0], &[])).unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&path, Default::default(), |_, _| Ok(())),
        Err(CatalogError::Metadata(MetadataError::Truncated))
    ));
}

#[test]
fn library_nro_metadata_keeps_signed_range_semantics() {
    let t = Temp::new();
    let path = t.0.join("short.nro");
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    let mut bytes = nro(b"short title", &[]);
    // Requested NACP bytes can extend past EOF; the missing bytes read as zero.
    put64(&mut bytes, 0x90 + 0x20, 0x4000);
    fs::write(&path, &bytes).unwrap();
    assert_eq!(
        loader.inspect_library(&path, Default::default()).unwrap()[0].name,
        "short title"
    );
    // The NACP offset is narrowed to signed 32 bits before the file is seeked.
    put64(&mut bytes, 0x90 + 0x18, 0x8000_0000);
    fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        loader.inspect_library(&path, Default::default()),
        Err(CatalogError::Io(_))
    ));
    put32(&mut bytes, 0x18, u32::MAX);
    fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        loader.inspect_library(&path, Default::default()),
        Err(CatalogError::Io(_))
    ));
}

#[test]
fn package_failures_keep_base_update_and_retry_boundaries() {
    use jinnxd_catalog::PackageFailureStage;
    use jinnxd_content::nca::NcaError;
    let t = Temp::new();
    let base = t.0.join("base.nsp");
    let update = t.0.join("update.nsp");
    let malformed = pfs(&[
        ("bad.cnmt.nca".into(), vec![0; 0xc00]),
        ("main".into(), nso(0x31)),
    ]);
    fs::write(&base, &malformed).unwrap();
    fs::write(&update, &malformed).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    let error = loader
        .prepare_with_registration(&base, Default::default(), |_, _| Ok(()))
        .err()
        .unwrap();
    let failure = error.package_failure().unwrap();
    assert_eq!(failure.stage, PackageFailureStage::BaseSelection);
    assert!(matches!(
        failure.cause.as_ref(),
        CatalogError::Nca(NcaError::HeaderDecryption)
    ));
    assert_eq!(
        loader
            .open_package_exefs(&base)
            .and_then(|exefs| exefs.prepare(None, Default::default()))
            .unwrap()
            .modules
            .len(),
        1
    );
    fs::write(&base, app_package(APP, 0, 0x31, "1.0")).unwrap();
    loader
        .selections()
        .save_updates(APP, &selecting(&update))
        .unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&base, Default::default(), |_, _| Ok(())),
        Err(CatalogError::Nca(NcaError::HeaderDecryption))
    ));
    fs::write(&update, patch_package(APP, 0, 0x72, "2.0", false)).unwrap();
    let error = loader
        .prepare_with_registration(&base, Default::default(), |_, _| Ok(()))
        .err()
        .unwrap();
    assert_eq!(
        error.package_failure().unwrap().stage,
        PackageFailureStage::MissingExeFs
    );
    assert!(matches!(
        error.package_failure().unwrap().cause.as_ref(),
        CatalogError::MissingExeFs
    ));
    let unopened = t.0.join("not-a-package.nsp");
    fs::write(&unopened, b"bad").unwrap();
    assert!(
        loader
            .prepare_with_registration(&unopened, Default::default(), |_, _| Ok(()))
            .err()
            .unwrap()
            .package_failure()
            .is_none()
    );
    let root_exefs = t.0.join("exefs.nsp");
    fs::write(&root_exefs, pfs(&[("main".into(), nso(0x32))])).unwrap();
    assert_eq!(
        loader
            .prepare_with_registration(&root_exefs, Default::default(), |_, _| Ok(()))
            .err()
            .unwrap()
            .package_failure()
            .unwrap()
            .stage,
        PackageFailureStage::BaseSelection
    );
    assert!(
        loader
            .open_package_exefs(&root_exefs)
            .and_then(|exefs| exefs.prepare(None, Default::default()))
            .unwrap()
            .homebrew
    );
    let wrong_main = t.0.join("not-program.nsp");
    fs::write(
        &wrong_main,
        pfs(&[
            (
                "app.cnmt.nca".into(),
                meta_nca(
                    APP,
                    0x80,
                    cnmt(APP, 0x80, APP, 1, &[(1, 1, 0, [0; 32])], &[]),
                ),
            ),
            (format!("{}.nca", hex(1)), nca(APP, 2, &[])),
        ]),
    )
    .unwrap();
    assert_eq!(
        loader
            .prepare_with_registration(&wrong_main, Default::default(), |_, _| Ok(()))
            .err()
            .unwrap()
            .package_failure()
            .unwrap()
            .stage,
        PackageFailureStage::BaseSelection
    );
    let cart = t.0.join("bad-cart.xci");
    fs::write(
        &cart,
        xci(&[(
            "secure".into(),
            hfs(&[("bad.cnmt.nca".into(), vec![0; 0xc00])]),
        )]),
    )
    .unwrap();
    assert_eq!(
        loader
            .prepare_with_registration(&cart, Default::default(), |_, _| Ok(()))
            .err()
            .unwrap()
            .package_failure()
            .unwrap()
            .stage,
        PackageFailureStage::BaseSelection
    );
    assert!(matches!(
        loader
            .open_package_exefs(&cart)
            .and_then(|exefs| exefs.prepare(None, Default::default())),
        Err(CatalogError::UnsupportedInput)
    ));
}

#[test]
fn registration_precedes_update_and_addon_mutation() {
    use jinnxd_catalog::{DlcContainer, DlcNca, PackageFailureStage};
    let t = Temp::new();
    let base = t.0.join("base.nsp");
    let update = t.0.join("bad-update.nsp");
    let dlc = t.0.join("dlc.nsp");
    fs::write(&base, app_package(APP, 0, 0x31, "1.0")).unwrap();
    fs::write(&dlc, pfs(&[])).unwrap();
    fs::write(&update, b"invalid package").unwrap();
    let store = SelectionStore::new(t.0.join("games"));
    store
        .save_dlc(
            APP,
            &[DlcContainer {
                path: Some(dlc.to_string_lossy().into_owned()),
                dlc_nca_list: Some(vec![DlcNca {
                    path: None,
                    title_id: 3,
                    is_enabled: true,
                }]),
            }],
        )
        .unwrap();
    let mut loader = ContentLoader::new(keys(), store);
    loader
        .prepare_with_registration(&base, Default::default(), |_, _| Ok(()))
        .unwrap();
    loader
        .selections()
        .save_updates(APP, &selecting(&update))
        .unwrap();
    let failure = loader
        .prepare_with_registration(&base, Default::default(), |package, keys| {
            assert!(keys.key::<32>("header_key").is_some());
            assert!(
                package
                    .open_file(&format!("/{}.cnmt.nca", hex(3)), OpenMode::READ)
                    .is_ok()
            );
            Err(CatalogError::UnsupportedInput)
        })
        .err()
        .unwrap();
    assert_eq!(
        failure.package_failure().unwrap().stage,
        PackageFailureStage::BaseSelection
    );
    assert!(matches!(
        *failure.package_failure().unwrap().cause,
        CatalogError::UnsupportedInput
    ));
    assert_eq!(
        loader.add_on_content().title_ids().collect::<Vec<_>>(),
        vec![3]
    );
    // Registration also runs for absent and non-Program main selections, before
    // either returns the failed result. It does not run after CNMT failure.
    for (contents, expected_call) in [
        (pfs(&[]), true),
        (
            pfs(&[
                (
                    "app.cnmt.nca".into(),
                    meta_nca(
                        APP,
                        0x80,
                        cnmt(APP, 0x80, APP, 1, &[(1, 1, 0, [0; 32])], &[]),
                    ),
                ),
                (format!("{}.nca", hex(1)), nca(APP, 2, &[])),
            ]),
            true,
        ),
        (pfs(&[("bad.cnmt.nca".into(), vec![0; 0xc00])]), false),
    ] {
        fs::write(&base, contents).unwrap();
        let mut called = false;
        loader
            .prepare_with_registration(&base, Default::default(), |_, _| {
                called = true;
                Err(CatalogError::UnsupportedInput)
            })
            .err()
            .unwrap();
        assert_eq!(called, expected_call);
        assert_eq!(
            loader.add_on_content().title_ids().collect::<Vec<_>>(),
            vec![3]
        );
    }
}

#[test]
fn non_file_update_uses_base_without_selected_path() {
    let t = Temp::new();
    let base = t.0.join("base.nsp");
    let games = t.0.join("games");
    let metadata = games.join(format!("{APP:016x}/updates.json"));
    fs::write(&base, app_package(APP, 0, 0x31, "1.0")).unwrap();
    for directory in [false, true] {
        if directory {
            fs::create_dir_all(&metadata).unwrap();
            fs::write(metadata.join("selected"), b"not JSON").unwrap();
        }
        let mut loader = ContentLoader::new(keys(), SelectionStore::new(games.clone()));
        let launch = loader
            .prepare_with_registration(&base, Default::default(), |_, _| Ok(()))
            .unwrap();
        assert_eq!(launch.control.display_version(), "1.0");
        assert_eq!(
            launch.modules[0]
                .image
                .segment(jinnxd_content::SegmentKind::Text)
                .data,
            &[0x31; 4]
        );
    }
    fs::remove_dir_all(&metadata).unwrap();
    fs::write(&metadata, b"{ broken").unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(games));
    assert!(matches!(
        loader.prepare_with_registration(&base, Default::default(), |_, _| Ok(())),
        Err(CatalogError::Json(_))
    ));
}

#[test]
fn program_index_map_counts_leading_indices() {
    use jinnxd_catalog::{ProgramIndexMapEntry, open_package, program_index_map};
    let t = Temp::new();
    let path = t.0.join("programs.nsp");
    let map = |programs: &[u64]| {
        let mut files: Vec<_> = programs
            .iter()
            .enumerate()
            .map(|(i, id)| (format!("{}.nca", hex(0x10 + i as u8)), nca(*id, 0, &[])))
            .collect();
        // A control NCA does not fill the program index it carries.
        files.push((format!("{}.nca", hex(2)), nca(APP + 2, 2, &[])));
        fs::write(&path, pfs(&files)).unwrap();
        program_index_map(
            open_package(&path).unwrap().as_ref(),
            &keys(),
            LaunchOptions::default(),
        )
        .unwrap()
    };
    let entry = |index: u8| ProgramIndexMapEntry {
        program_id: APP + u64::from(index),
        main_program_id: APP,
        program_index: index,
    };
    assert_eq!(map(&[APP, APP + 1, APP + 3]), vec![entry(0), entry(1)]);
    assert_eq!(map(&[APP, APP + 0x2000]), vec![entry(0)]);
}

#[test]
fn exefs_replacements_cannot_change_guest_target() {
    use jinnxd_catalog::ProgramMetadata;
    use jinnxd_content::GuestTarget;
    use jinnxd_filesystem::HostFileSystem;
    use std::sync::Arc;
    let root = Temp::new();
    let base = root.0.join("base");
    let replacement = root.0.join("replacement");
    fs::create_dir_all(&base).unwrap();
    fs::create_dir_all(&replacement).unwrap();
    fs::write(base.join("main"), nso(1)).unwrap();
    fs::write(replacement.join("main.npdm"), nx2_npdm(APP)).unwrap();
    let loader = ContentLoader::new(keys(), SelectionStore::new(root.0.join("games")));
    let mut opened = loader.open_unpacked(&base).unwrap();
    let exefs = Arc::new(HostFileSystem::open(&replacement, false).unwrap());
    assert!(matches!(
        opened.replace_partition(exefs.clone()),
        Err(CatalogError::GuestTargetMismatch { .. })
    ));
    let mut launch = opened.prepare(None, LaunchOptions::default()).unwrap();
    assert!(matches!(
        launch.replace_exefs(exefs, LaunchOptions::default()),
        Err(CatalogError::GuestTargetMismatch { .. })
    ));
    assert!(matches!(
        launch.replace_metadata(ProgramMetadata::from_bytes(nx2_npdm(APP)).unwrap()),
        Err(CatalogError::GuestTargetMismatch { .. })
    ));
    assert_eq!(launch.target(), GuestTarget::Nx1);
    assert_eq!(
        launch.modules[0].image.segment(SegmentKind::Text).data,
        [1; 4]
    );
}
