mod support;
use jinnxd_catalog::{
    AddOnContentCatalog, ContentLoader, DlcContainer, DlcNca, LaunchOptions,
    LaunchSelectionOverrides, SelectionStore,
};
use jinnxd_content::{
    SegmentKind,
    partition::{PartitionArchive, PartitionLimits},
    romfs::{RomFsArchive, RomFsLimits},
};
use jinnxd_filesystem::{OpenMode, StorageReader};
use sha2::{Digest, Sha256};
use std::{fs, io::Cursor};
use support::*;
fn unpack(bytes: Vec<u8>) -> Vec<(String, Vec<u8>)> {
    let mut p = PartitionArchive::open(
        Cursor::new(bytes),
        PartitionLimits {
            max_entries: 32,
            max_metadata_bytes: 4096,
        },
    )
    .unwrap();
    let entries: Vec<_> = p
        .entries()
        .map(|e| (e.index, String::from_utf8(e.name.to_vec()).unwrap(), e.size))
        .collect();
    entries
        .into_iter()
        .map(|(index, name, size)| {
            let mut b = vec![0; size as usize];
            p.read(index, 0, &mut b).unwrap();
            (name, b)
        })
        .collect()
}
#[test]
fn exact_nca_update_selects_its_own_program() {
    let root = Temp::new();
    let base = root.0.join("base.nsp");
    let updates = root.0.join("updates.nsp");
    let index = 2;
    fs::write(&base, app_package(APP, index, 0x31, "1.0")).unwrap();
    let patches = patch_entries(APP, index, 0x52, (2, "2.0"), true, 4)
        .into_iter()
        .chain(patch_entries(APP, index, 0x73, (3, ""), true, 7))
        .collect::<Vec<_>>();
    fs::write(&updates, pfs(&patches)).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(root.0.join("games")));
    let options = LaunchOptions {
        program_index: index,
        ..Default::default()
    };
    let choices = loader.inspect_update_versions(&updates, options).unwrap();
    assert_eq!(
        choices
            .iter()
            .map(|choice| choice.metadata.version)
            .collect::<Vec<_>>(),
        [2, 3]
    );
    assert_eq!(choices[1].display_version, "3");
    loader.set_selection_overrides(LaunchSelectionOverrides {
        selected_update: Some(updates),
        update_version: Some(3),
        ..Default::default()
    });
    let launch = loader
        .prepare_with_registration(&base, options, |_, _| Ok(()))
        .unwrap();
    assert_eq!(
        launch.modules[0].image.segment(SegmentKind::Text).data,
        [0x73; 4]
    );
}

#[test]
fn launch_opens_dlc_from_an_nsz_container() {
    let t = Temp::new();
    let base = t.0.join("base.nsp");
    let dlc = t.0.join("dlc.nsz");
    let title = APP + 0x1001;
    fs::write(&base, app_package(APP, 0, 0x31, "1.0")).unwrap();
    let mut payload = vec![0; 0x8000];
    payload[..3].copy_from_slice(b"DLC");
    let original = nca(title, 5, &[(0, true, rom("payload", &payload))]);
    let digest = Sha256::digest(&original);
    let id = format!(
        "{:032x}",
        u128::from_be_bytes(digest[..16].try_into().unwrap())
    );
    let header = jinnxd_content::ncz::NCA_HEADER_LENGTH;
    let (head, body) = original.split_at(header as usize);
    let mut ncz = head.to_vec();
    ncz.extend_from_slice(b"NCZSECTN");
    for value in [1, header, body.len() as u64, 1, 0] {
        ncz.extend_from_slice(&value.to_le_bytes());
    }
    ncz.extend_from_slice(&[0; 32]);
    ncz.extend_from_slice(b"NCZBLOCK");
    ncz.extend_from_slice(&[2, 1, 0, 16]);
    ncz.extend_from_slice(&1u32.to_le_bytes());
    ncz.extend_from_slice(&(body.len() as u64).to_le_bytes());
    ncz.extend_from_slice(&(body.len() as u32).to_le_bytes());
    ncz.extend_from_slice(body);
    fs::write(&dlc, pfs(&[(format!("{id}.ncz"), ncz)])).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    loader.set_selection_overrides(LaunchSelectionOverrides {
        dlc: Some(vec![DlcContainer {
            path: Some(dlc.to_string_lossy().into_owned()),
            dlc_nca_list: Some(vec![DlcNca {
                path: Some(format!("/{id}.nca")),
                title_id: title,
                is_enabled: true,
            }]),
        }]),
        ..Default::default()
    });
    let launch = loader
        .prepare_with_registration(&base, LaunchOptions::default(), |_, _| Ok(()))
        .unwrap();
    let storage = launch
        .add_on_content
        .open_data(title, loader.keys(), LaunchOptions::default())
        .unwrap()
        .unwrap();
    let mut romfs = RomFsArchive::open(
        StorageReader::new(storage),
        RomFsLimits {
            max_entries: 16,
            max_metadata_bytes: 4096,
        },
    )
    .unwrap();
    let node = romfs.find_file(b"/payload").unwrap().unwrap();
    let mut data = [0; 3];
    romfs.read(node, 0, &mut data).unwrap();
    assert_eq!(&data, b"DLC");
}

#[test]
fn update_and_dlc_inspection_preserves_saved_selection() {
    let t = Temp::new();
    let path = t.0.join("bundle.nsp");
    let mut entries = unpack(app_package(APP, 0, 0x31, "1.0"));
    entries.extend(unpack(patch_package(APP, 0, 0x72, "2.0", true)));
    entries.push((
        format!("{}.nca", hex(7)),
        nca(APP + 0x1001, 5, &[(0, true, rom("payload", b"DLC"))]),
    ));
    fs::write(&path, pfs(&entries)).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    let updates = loader.inspect_updates(&path, Default::default()).unwrap();
    assert_eq!(updates[0].metadata.version, 2);
    assert_eq!(updates[0].display_version, "2.0");
    let dlc = loader
        .inspect_add_on_content(&path, Default::default())
        .unwrap();
    assert_eq!(dlc[0].title_id, APP + 0x1001);
    assert_eq!(
        loader.selections().updates(APP).unwrap(),
        Default::default()
    );
    assert_eq!(
        loader
            .prepare_with_registration(&path, Default::default(), |_, _| Ok(()))
            .unwrap()
            .control
            .display_version(),
        "1.0"
    );
}
#[test]
fn dlc_order_and_storage_outlive_catalog() {
    let t = Temp::new();
    let base = t.0.join("base.nsp");
    let dlc = t.0.join("dlc.nsp");
    fs::write(&base, app_package(APP, 0, 0x31, "1.0")).unwrap();
    fs::write(
        &dlc,
        pfs(&[(
            format!("{}.nca", hex(7)),
            nca(APP + 0x1001, 5, &[(0, true, rom("payload", b"DLC"))]),
        )]),
    )
    .unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    loader
        .selections()
        .save_dlc(
            APP,
            &[DlcContainer {
                path: Some(dlc.to_string_lossy().into_owned()),
                dlc_nca_list: Some(vec![
                    DlcNca {
                        path: Some(format!("/{}.nca", hex(7))),
                        title_id: APP + 0x1001,
                        is_enabled: true,
                    },
                    DlcNca {
                        path: Some("/missing.nca".into()),
                        title_id: APP + 0x1001,
                        is_enabled: true,
                    },
                    DlcNca {
                        path: Some("/disabled.nca".into()),
                        title_id: APP + 0x1002,
                        is_enabled: false,
                    },
                ]),
            }],
        )
        .unwrap();
    let launch = loader
        .prepare_with_registration(&base, Default::default(), |_, _| Ok(()))
        .unwrap();
    assert_eq!(launch.add_on_content.len(), 1);
    let data = launch
        .add_on_content
        .open_data(APP + 0x1001, loader.keys(), Default::default())
        .unwrap()
        .unwrap();
    let selection_dir = t.0.join(format!("games/{APP:016x}"));
    fs::write(selection_dir.join("updates.json"), "{broken").unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&base, Default::default(), |_, _| Ok(())),
        Err(jinnxd_catalog::CatalogError::Json(_))
    ));
    assert_eq!(loader.add_on_content().len(), 1);
    loader
        .selections()
        .save_updates(APP, &Default::default())
        .unwrap();
    fs::write(selection_dir.join("dlc.json"), "{broken").unwrap();
    assert!(matches!(
        loader.prepare_with_registration(&base, Default::default(), |_, _| Ok(())),
        Err(jinnxd_catalog::CatalogError::Json(_))
    ));
    assert!(loader.add_on_content().is_empty());
    assert_eq!(launch.add_on_content.len(), 1);
    drop(launch);
    drop(loader);
    let mut rom = RomFsArchive::open(
        StorageReader::new(data),
        RomFsLimits {
            max_entries: 16,
            max_metadata_bytes: 4096,
        },
    )
    .unwrap();
    let id = rom.find_file(b"/payload").unwrap().unwrap();
    let mut bytes = [0; 3];
    assert_eq!(rom.read(id, 0, &mut bytes).unwrap(), 3);
    assert_eq!(&bytes, b"DLC");
}
#[test]
fn aoc_insertion_precedes_failure_and_duplicates_stay_closed() {
    let t = Temp::new();
    let mut catalog = AddOnContentCatalog::default();
    let mut keys = keys();
    assert!(
        catalog
            .add(
                APP + 0x1001,
                t.0.join("missing.nsp"),
                Some("/x.nca".into()),
                false,
                &mut keys
            )
            .is_err()
    );
    assert_eq!(catalog.len(), 1);
    assert!(
        !catalog
            .add(
                APP + 0x1001,
                t.0.join("still-missing.nsp"),
                Some("/x.nca".into()),
                false,
                &mut keys
            )
            .unwrap()
    );
    assert!(
        catalog
            .add(
                APP,
                t.0.join("missing.nsp"),
                Some("/second.nca".into()),
                false,
                &mut keys
            )
            .is_err()
    );
    assert_eq!(
        catalog.title_ids().collect::<Vec<_>>(),
        vec![APP, APP + 0x1001]
    );
    catalog.clear();
    assert!(catalog.title_ids().next().is_none());
}
#[test]
fn xci_imports_tickets_before_metadata_and_retains_handles() {
    let t = Temp::new();
    let path = t.0.join("cart.xci");
    let mut entries = unpack(app_package(APP, 0, 0x31, "1.0"));
    entries.insert(0, ("title.tik".into(), ticket([0x35; 16], [0x82; 16])));
    fs::write(&path, xci(&[("secure".into(), hfs(&entries))])).unwrap();
    let mut k = keys();
    k.insert("titlekek_00", &[0x73; 16]).unwrap();
    let mut loader = ContentLoader::new(k, SelectionStore::new(t.0.join("games")));
    let launch = loader
        .prepare_with_registration(&path, Default::default(), |_, _| Ok(()))
        .unwrap();
    let file = launch
        .exefs
        .as_ref()
        .unwrap()
        .open_file("/main", OpenMode::READ)
        .unwrap();
    let source = jinnxd_content::nca::NcaArchive::open(
        Cursor::new(nca(APP, 0, &[])),
        jinnxd_content::nca::NcaEncoding::Encrypted,
        Some(&HEADER),
        Default::default(),
    )
    .unwrap();
    let mut info = source.info().clone();
    info.rights_id = [0x35; 16];
    assert!(
        matches!(loader.keys().section_keys(&info),Ok(jinnxd_content::nca::NcaSectionKeys::EncryptedTitleKey{title_key,..})if *title_key==[0x82;16])
    );
    drop(launch);
    drop(loader);
    let mut b = [0; 4];
    assert_eq!(file.read(0, &mut b).unwrap(), 4);
    assert_eq!(&b, b"NSO0");
    let bad = t.0.join("conflict.nsp");
    fs::write(
        &bad,
        pfs(&[
            ("a.tik".into(), ticket([0x35; 16], [0x82; 16])),
            ("b.tik".into(), ticket([0x35; 16], [0x83; 16])),
        ]),
    )
    .unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    assert!(matches!(
        loader.prepare_with_registration(&bad, Default::default(), |_, _| Ok(())),
        Err(jinnxd_catalog::CatalogError::PackageLoadFailed(failure)) if matches!(*failure.cause,
            jinnxd_catalog::CatalogError::Key(jinnxd_content::keys::KeyError::Conflict))
    ));
}

#[test]
fn nullable_dlc_fields_and_null_lists_affect_launch_state() {
    let t = Temp::new();
    let base = t.0.join("base.nsp");
    let dlc = t.0.join("dlc.nsp");
    fs::write(&base, app_package(APP, 0, 0x31, "1.0")).unwrap();
    fs::write(&dlc, pfs(&[])).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(t.0.join("games")));
    let directory = t.0.join(format!("games/{APP:016x}"));
    fs::create_dir_all(&directory).unwrap();
    let container = serde_json::to_string(&dlc.to_string_lossy()).unwrap();
    for json in [
        format!(r#"[{{"path":{container},"dlc_nca_list":[{{"path":"/a.nca","title_id":1}}]}}]"#),
        r#"[{"dlc_nca_list":[]}]"#.to_owned(),
        r#"[{"path":null,"dlc_nca_list":[{"path":null,"title_id":1,"is_enabled":false}]}]"#
            .to_owned(),
        format!(
            r#"[{{"path":{container},"dlc_nca_list":[{{"is_enabled":true,"is_enabled":false}}]}}]"#
        ),
    ] {
        fs::write(directory.join("dlc.json"), json).unwrap();
        let launch = loader
            .prepare_with_registration(&base, Default::default(), |_, _| Ok(()))
            .unwrap();
        assert!(launch.add_on_content.is_empty());
    }
    for tail in [r#"{"dlc_nca_list":null}"#, r#"{}"#] {
        fs::write(directory.join("dlc.json"),format!(r#"[{{"path":{container},"dlc_nca_list":[{{"path":null,"title_id":3,"is_enabled":true}}]}},{tail}]"#)).unwrap();
        assert!(matches!(
            loader.prepare_with_registration(&base, Default::default(), |_, _| Ok(())),
            Err(jinnxd_catalog::CatalogError::NullDlcList)
        ));
        assert_eq!(
            loader.add_on_content().title_ids().collect::<Vec<_>>(),
            vec![3]
        );
        assert!(loader.add_on_content().get(3).unwrap().nca_path.is_none());
    }
    for field in [
        r#""title_id":null"#,
        r#""is_enabled":null"#,
        r#""is_enabled":"bad","is_enabled":false"#,
        r#""title_id":"bad","title_id":1"#,
    ] {
        fs::write(directory.join("dlc.json"),format!(r#"[{{"path":{container},"dlc_nca_list":[{{"is_enabled":true,"title_id":3}}]}},{{"dlc_nca_list":[{{{field}}}]}}]"#)).unwrap();
        assert!(matches!(
            loader.prepare_with_registration(&base, Default::default(), |_, _| Ok(())),
            Err(jinnxd_catalog::CatalogError::Json(_))
        ));
        assert!(loader.add_on_content().is_empty());
    }
}

#[test]
fn sorted_addon_titles_preserve_paginated_guest_order() {
    let mut catalog = AddOnContentCatalog::default();
    let mut key_set = keys();
    for id in [3, 1, 2] {
        catalog
            .add(
                id,
                "unused.nsp".into(),
                Some("/a.nca".into()),
                true,
                &mut key_set,
            )
            .unwrap();
    }
    assert_eq!(catalog.title_ids().collect::<Vec<_>>(), vec![1, 2, 3]);
    assert_eq!(
        catalog.title_ids().skip(1).take(1).collect::<Vec<_>>(),
        vec![2]
    );
    assert_eq!(
        catalog.title_ids().skip(2).take(4).collect::<Vec<_>>(),
        vec![3]
    );
    assert!(catalog.title_ids().skip(3).take(4).next().is_none());
}
