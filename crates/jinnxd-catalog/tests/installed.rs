mod support;
use jinnxd_catalog::{CatalogError, InstalledCatalog, LocationEntry, StorageId};
use jinnxd_content::nca::NcaContentType;
use std::fs;
use support::*;
#[test]
fn refresh_reopens_content_and_clears_redirects() {
    let t = Temp::new();
    let system = t.0.join("bis/system/Contents");
    let installed = system.join(format!("registered/{}.nca", hex(7)));
    fs::create_dir_all(&installed).unwrap();
    fs::write(installed.join("00"), nca(APP, 4, &[])).unwrap();
    fs::write(system.join(format!("{}.nca", hex(8))), nca(APP + 1, 0, &[])).unwrap();
    let mut c = InstalledCatalog::new(&t.0).unwrap();
    c.refresh(&keys(), Default::default()).unwrap();
    let original = c
        .content_path(
            APP,
            StorageId::System,
            NcaContentType::Data,
            &keys(),
            Default::default(),
        )
        .unwrap()
        .unwrap();
    assert!(original.ends_with("/00"));
    c.redirect(
        StorageId::System,
        LocationEntry {
            content_path: "@UserContent:/moved.nca".into(),
            flag: 1,
            title_id: APP,
            content_type: NcaContentType::Data,
        },
    );
    assert_eq!(
        c.installed_storage(APP, NcaContentType::Data, StorageId::System),
        StorageId::User
    );
    c.refresh(&keys(), Default::default()).unwrap();
    assert_eq!(
        c.installed_storage(APP, NcaContentType::Data, StorageId::System),
        StorageId::System
    );
    c.redirect(
        StorageId::System,
        LocationEntry {
            content_path: original,
            flag: 1,
            title_id: APP,
            content_type: NcaContentType::Data,
        },
    );
    c.remove_flag(StorageId::System, 1);
    assert!(
        c.location(APP, NcaContentType::Data, StorageId::System)
            .is_none()
    );
    drop(c);
    let mut c = InstalledCatalog::new(&t.0).unwrap();
    c.refresh(&keys(), Default::default()).unwrap();
    assert!(
        c.location(APP, NcaContentType::Data, StorageId::System)
            .is_some()
    );
}
#[test]
fn duplicate_title_types_fail_across_storages() {
    let t = Temp::new();
    for p in ["bis/system/Contents", "bis/user/Contents"] {
        fs::create_dir_all(t.0.join(p)).unwrap();
        fs::write(
            t.0.join(p).join(format!("{}.nca", hex(9))),
            nca(APP, 4, &[]),
        )
        .unwrap();
    }
    let mut c = InstalledCatalog::new(&t.0).unwrap();
    assert!(matches!(
        c.refresh(&keys(), Default::default()),
        Err(CatalogError::DuplicateInstalledContent { .. })
    ));
}
#[test]
fn content_path_rechecks_type_and_file_existence_after_refresh() {
    let t = Temp::new();
    let root = t.0.join("bis/system/Contents");
    fs::create_dir_all(&root).unwrap();
    let file = root.join(format!("{}.nca", hex(1)));
    fs::write(&file, nca(APP, 4, &[])).unwrap();
    let mut c = InstalledCatalog::new(&t.0).unwrap();
    c.refresh(&keys(), Default::default()).unwrap();
    fs::write(&file, nca(APP, 0, &[])).unwrap();
    assert!(
        c.content_path(
            APP,
            StorageId::System,
            NcaContentType::Data,
            &keys(),
            Default::default()
        )
        .unwrap()
        .is_none()
    );
    fs::remove_file(file).unwrap();
    assert!(
        c.content_path(
            APP,
            StorageId::System,
            NcaContentType::Data,
            &keys(),
            Default::default()
        )
        .unwrap()
        .is_none()
    );
}
