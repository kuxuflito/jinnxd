mod support;

use jinnxd_catalog::{
    CatalogError, ContentLoader, DlcContainer, LaunchOptions, LaunchSelectionOverrides,
    PackageFailureStage, SelectionStore,
};
use std::fs;
use support::*;

#[test]
fn launch_inspection_selects_exact_apps_and_programs() {
    let temporary = Temp::new();
    let path = temporary.0.join("bundle.nsp");
    let second = APP + 0x2000;
    let mut files = application_files(APP, 0, 1, None);
    files.extend(application_files(second, 2, 4, Some("2.0")));
    fs::write(&path, pfs(&files)).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(temporary.0.join("games")));

    let first = loader
        .inspect_launch(&path, LaunchOptions::default())
        .unwrap();
    assert_eq!(
        first.application_id, APP,
        "the first application has no control data"
    );
    assert_eq!(first.name, "bundle");
    assert!(!first.control_present);
    let prepared = loader
        .prepare_with_registration(&path, LaunchOptions::default(), |_, _| Ok(()))
        .unwrap();
    assert_eq!(first.application_id, prepared.application_id);

    let selected = LaunchOptions {
        application_id: second,
        program_index: 2,
        ..Default::default()
    };
    let inspected = loader.inspect_launch(&path, selected).unwrap();
    let prepared = loader
        .prepare_with_registration(&path, selected, |_, _| Ok(()))
        .unwrap();
    assert_eq!(inspected.application_id, second);
    assert_eq!(inspected.application_id, prepared.application_id);
    assert_eq!(
        inspected.display_version,
        prepared.control.display_version()
    );
    assert_eq!(inspected.display_version, "2.0");
    for options in [
        LaunchOptions {
            application_id: second,
            ..Default::default()
        },
        LaunchOptions {
            application_id: second + 0x2000,
            ..selected
        },
    ] {
        assert!(
            matches!(loader.inspect_launch(&path, options), Err(CatalogError::PackageLoadFailed(failure)) if matches!(*failure.cause, CatalogError::MissingProgram(id) if id == options.application_id))
        );
    }
}

#[test]
fn launch_inspection_reads_updates_without_modules_or_dlc() {
    let temporary = Temp::new();
    let path = temporary.0.join("game.nsp");
    let update = temporary.0.join("update.nsp");
    fs::write(&path, app_package(APP, 2, 0x31, "1.0")).unwrap();
    fs::write(&update, patch_package(APP, 2, 0x72, "2.0", true)).unwrap();
    let store = SelectionStore::new(temporary.0.join("games"));
    store
        .save_dlc(
            APP,
            &[DlcContainer {
                path: Some("missing.nsp".into()),
                dlc_nca_list: None,
            }],
        )
        .unwrap();
    let mut loader = ContentLoader::new(keys(), store);
    loader.set_selection_overrides(LaunchSelectionOverrides {
        selected_update: Some(update),
        update_version: None,
        dlc: None,
    });
    let options = LaunchOptions {
        application_id: APP,
        program_index: 2,
        max_file_bytes: 0,
        max_image_bytes: 0,
        max_total_image_bytes: 0,
        ..Default::default()
    };
    let info = loader.inspect_launch(&path, options).unwrap();
    assert_eq!(info.application_id, APP);
    assert_eq!(info.display_version, "2.0");
    assert!(loader.add_on_content().is_empty());
}

#[test]
fn launch_inspection_keeps_homebrew_and_exefs_identity() {
    let temporary = Temp::new();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(temporary.0.join("games")));
    let path = temporary.0.join("homebrew.nro");
    let mut control = nacp("homebrew");
    put64(&mut control, 0x3038, APP);
    put64(&mut control, 0x3078, APP + 1);
    fs::write(&path, nro(&control, &[])).unwrap();
    let info = loader
        .inspect_launch(
            &path,
            LaunchOptions {
                max_total_image_bytes: 0,
                ..Default::default()
            },
        )
        .unwrap();
    let prepared = loader
        .prepare_with_registration(&path, LaunchOptions::default(), |_, _| Ok(()))
        .unwrap();
    assert_eq!(
        info.application_id, APP,
        "presence identity precedes save ownership"
    );
    assert_eq!(info.application_id, prepared.application_id);
    assert_eq!(info.name, prepared.program_name);

    let package = temporary.0.join("unpacked.nsp");
    fs::write(&package, pfs(&[("main".into(), nso(7))])).unwrap();
    let info = loader
        .inspect_launch(&package, LaunchOptions::default())
        .unwrap();
    let exefs = loader.open_package_exefs(&package).unwrap();
    assert_eq!(info.application_id, exefs.program_id());
    assert_eq!(info.name, "unpacked");
    assert!(!info.control_present);
    assert_eq!(
        exefs
            .prepare(None, LaunchOptions::default())
            .unwrap()
            .modules
            .len(),
        1
    );
    let options = LaunchOptions {
        application_id: APP,
        program_index: 2,
        ..Default::default()
    };
    let info = loader.inspect_launch(&package, options).unwrap();
    let prepared = loader
        .open_package_exefs(&package)
        .unwrap()
        .prepare(None, options)
        .unwrap();
    assert_eq!(
        info.application_id, prepared.application_id,
        "root ExeFS uses its NPDM identity"
    );
}

#[test]
fn launch_inspection_retries_classified_root_exefs_failures() {
    let temporary = Temp::new();
    let path = temporary.0.join("hybrid.nsp");
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(temporary.0.join("games")));
    for missing_code in [false, true] {
        let mut files = application_files(APP, 0, 1, None);
        files.push(("main".into(), nso(9)));
        if missing_code {
            files[0].1 = nca(APP, 0, &[(1, true, rom("payload", b"data"))]);
        }
        fs::write(&path, pfs(&files)).unwrap();
        let options = LaunchOptions {
            application_id: APP,
            program_index: if missing_code { 0 } else { 2 },
            ..Default::default()
        };
        let expected = if missing_code {
            PackageFailureStage::MissingExeFs
        } else {
            PackageFailureStage::BaseSelection
        };
        let failure = loader
            .prepare_with_registration(&path, options, |_, _| Ok(()))
            .err()
            .unwrap();
        assert_eq!(failure.package_failure().unwrap().stage, expected);
        let inspected = loader.inspect_launch(&path, options).unwrap();
        let prepared = loader
            .open_package_exefs(&path)
            .unwrap()
            .prepare(None, options)
            .unwrap();
        assert_eq!(
            inspected.application_id, prepared.application_id,
            "failure stage {expected:?}"
        );
        assert_eq!(inspected.name, "hybrid");
    }
}

#[test]
fn launch_inspection_propagates_update_and_control_errors() {
    let temporary = Temp::new();
    let path = temporary.0.join("hybrid.nsp");
    let update = temporary.0.join("bad-update.nsp");
    fs::write(&update, b"invalid package").unwrap();
    for bad_update in [false, true] {
        let mut files = application_files(APP, 0, 1, Some("1.0"));
        files.push(("main".into(), nso(9)));
        if !bad_update {
            files[1].1 = nca(APP, 2, &[(0, true, b"invalid control filesystem".to_vec())]);
        }
        fs::write(&path, pfs(&files)).unwrap();
        let mut loader = ContentLoader::new(keys(), SelectionStore::new(temporary.0.join("games")));
        if bad_update {
            loader.set_selection_overrides(LaunchSelectionOverrides {
                selected_update: Some(update.clone()),
                ..Default::default()
            });
        }
        let inspected = loader
            .inspect_launch(&path, LaunchOptions::default())
            .err()
            .unwrap();
        let prepared = loader
            .prepare_with_registration(&path, LaunchOptions::default(), |_, _| Ok(()))
            .err()
            .unwrap();
        assert!(
            inspected.package_failure().is_none(),
            "inspection error: {inspected}"
        );
        assert!(
            prepared.package_failure().is_none(),
            "runtime error: {prepared}"
        );
        assert_eq!(
            inspected.to_string(),
            prepared.to_string(),
            "bad update: {bad_update}"
        );
    }
}

#[test]
fn a_damaged_update_icon_leaves_the_game_its_own() {
    const UPDATE_ICON: &[u8] = b"update icon";
    let temporary = Temp::new();
    let path = temporary.0.join("game.nsp");
    let update = temporary.0.join("update.nsp");
    let control = |title, icon| {
        nca(
            title,
            2,
            &[(0, true, rom("icon_AmericanEnglish.dat", icon))],
        )
    };
    let mut files = application_files(APP, 0, 1, Some("1.0"));
    files[1].1 = control(APP, b"game icon");
    fs::write(&path, pfs(&files)).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(temporary.0.join("games")));
    loader.set_selection_overrides(LaunchSelectionOverrides {
        selected_update: Some(update.clone()),
        ..Default::default()
    });
    for (damaged, shown) in [(false, UPDATE_ICON), (true, b"game icon")] {
        let mut files = patch_entries(APP, 0, 2, (2, "2.0"), true, 4);
        let archive = &mut files[2].1;
        *archive = control(APP + 0x800, UPDATE_ICON);
        if damaged {
            let icon = archive
                .windows(UPDATE_ICON.len())
                .position(|bytes| bytes == UPDATE_ICON)
                .unwrap();
            archive[icon] ^= 1;
        }
        fs::write(&update, pfs(&files)).unwrap();
        let icon = loader
            .inspect_artwork(&path, APP, LaunchOptions::default())
            .unwrap();
        assert_eq!(icon.as_deref(), Some(shown), "damaged: {damaged}");
    }
}
