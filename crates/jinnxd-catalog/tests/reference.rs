mod support;
use jinnxd_catalog::{
    CatalogError, ContentLoader, FirmwareManager, InstalledCatalog, LaunchOptions, SelectionStore,
    TitleUpdates, verify_keys_file,
};
use jinnxd_content::SegmentKind;
use serde_json::{Value, json};
use std::{
    fs,
    io::{Cursor, Write},
    path::Path,
};
use support::*;
fn selection(root: &Path, file: &str, index: u8, update: &str) -> Value {
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(root.join("native-games")));
    loader
        .selections()
        .save_updates(
            APP,
            &if update.is_empty() {
                TitleUpdates::default()
            } else {
                selecting(&root.join(update))
            },
        )
        .unwrap();
    match loader.prepare_with_registration(
        &root.join(file),
        LaunchOptions {
            program_index: index,
            ..Default::default()
        },
        |_, _| Ok(()),
    ) {
        Ok(launch) => {
            let mut rh = [0; 8];
            launch.romfs.unwrap().read(0, &mut rh).unwrap();
            json!({"application":launch.application_id,"program_index":launch.program_index,"text":launch.modules[0].image.segment(SegmentKind::Text).data.iter().map(|n|format!("{n:02X}")).collect::<String>(),"version":launch.control.display_version(),"rom_header":u64::from_le_bytes(rh)})
        }
        Err(CatalogError::PackageLoadFailed(failure)) => match *failure.cause {
            CatalogError::MissingProgram(_) => json!({"application":APP,"missing_program":true}),
            CatalogError::MissingExeFs => json!({"application":APP,"missing_exefs":true}),
            e => panic!("{e}"),
        },
        Err(e) => panic!("{e}"),
    }
}
#[test]
fn catalog_observations_match_recording() {
    let temp = Temp::new();
    let root = std::env::var_os("JINNXD_CATALOG_FIXTURES")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| temp.0.clone());
    fs::create_dir_all(&root).unwrap();
    for (name, data) in [
        ("base2.nsp", app_package(APP, 2, 0x31, "1.0")),
        ("base0.nsp", app_package(APP, 0, 0x31, "1.0")),
        ("patch2.nsp", patch_package(APP, 2, 0x72, "2.0", true)),
        (
            "patch-no-code.nsp",
            patch_package(APP, 0, 0x72, "2.0", false),
        ),
    ] {
        fs::write(root.join(name), data).unwrap();
    }
    fs::create_dir_all(root.join("keys")).unwrap();
    fs::write(
        root.join("keys/prod.keys"),
        format!("header_key = {}\n", "41".repeat(32)),
    )
    .unwrap();
    let firmware = root.join("firmware");
    fs::create_dir_all(&firmware).unwrap();
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in firmware_entries() {
        fs::write(firmware.join(&name), &data).unwrap();
        zip.start_file(
            format!("dump/{name}/00"),
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated),
        )
        .unwrap();
        zip.write_all(&data).unwrap();
    }
    let archive = zip.finish().unwrap().into_inner();
    fs::write(root.join("firmware.zip"), &archive).unwrap();
    let metadata = zip::ZipArchive::new(Cursor::new(archive.clone())).unwrap();
    let mut invalid_crc = archive;
    for index in 0..metadata.len() {
        let entry = metadata.by_index_data(index).unwrap();
        invalid_crc[entry.central_header_start() as usize + 16] ^= 0xff;
        invalid_crc[entry.header_start() as usize + 14] ^= 0xff;
    }
    fs::write(root.join("firmware-crc.zip"), invalid_crc).unwrap();
    let mut values = Vec::new();
    for (name, file, index, update) in [
        ("base-index2", "base2.nsp", 2, ""),
        ("wrong-index", "base2.nsp", 0, ""),
        ("update-index2", "base2.nsp", 2, "patch2.nsp"),
        ("missing-selected", "base0.nsp", 0, "missing.nsp"),
        ("patch-no-code", "base0.nsp", 0, "patch-no-code.nsp"),
    ] {
        values.push(json!({"name":name,"result":selection(&root,file,index,update)}));
    }
    let mut manager = FirmwareManager::new(
        InstalledCatalog::new(&root.join("native-data")).unwrap(),
        root.join("scratch"),
    );
    for (name, path) in [
        ("firmware-directory", "firmware"),
        ("firmware-zip", "firmware.zip"),
        ("firmware-zip-crc", "firmware-crc.zip"),
    ] {
        let v = manager
            .verify_with_keys(&root.join(path), &keys(), Default::default())
            .unwrap()
            .unwrap();
        values.push(json!({"name":name,"result":{"Major":v.major,"Minor":v.minor,"RevisionMajor":v.data[4],"VersionString":v.version_string}}));
    }
    assert!(matches!(
        manager.verify_with_keys(
            &root.join("absent.zip"),
            &Default::default(),
            Default::default()
        ),
        Err(CatalogError::MissingHeaderKey)
    ));
    values.push(json!({"name":"missing-header-before-path","error":"MissingKeyException"}));
    manager
        .install(&firmware, &keys(), Default::default(), &mut |_, _| {})
        .unwrap();
    let v = manager
        .current_version(&keys(), Default::default())
        .unwrap()
        .unwrap();
    values.push(json!({"name":"install-restart","result":{"Major":v.major,"Minor":v.minor}}));
    let json_cases: [(&str, &[u8]); 13] = [
        ("empty-comma", b"{,}"),
        ("leading-comma", b"{,\"selected\":\"\"}"),
        ("repeated-comma", b"{\"selected\":\"\",,}"),
        ("valueless-comma", b"{\"selected\":,}"),
        ("array-leading-comma", b"{\"paths\":[,]}"),
        ("array-repeated-comma", b"{\"paths\":[\"one\",,]}"),
        (
            "comment-trailing",
            b"{\"paths\":[\"one\",/*tail*/],//tail\n}",
        ),
        ("utf8-bom", b"\xef\xbb\xbf{\"selected\":\"chosen\",}"),
        ("utf16-bom", b"\xff\xfe{\0}\0"),
        ("comment-cr", b"{//comment\r\"selected\":\"after-cr\",}"),
        (
            "duplicate-property",
            b"{\"selected\":\"first\",\"selected\":\"last\"}",
        ),
        (
            "duplicate-invalid-first",
            b"{\"selected\":123,\"selected\":\"last\"}",
        ),
        ("nullable-values", b"{\"selected\":null,\"paths\":null}"),
    ];
    fs::create_dir_all(root.join("json-cases")).unwrap();
    let store = SelectionStore::new(root.join("json-native"));
    fs::create_dir_all(root.join("json-native/0000000000000001")).unwrap();
    for (name, bytes) in json_cases {
        fs::write(root.join(format!("json-cases/{name}.json")), bytes).unwrap();
        fs::write(
            root.join("json-native/0000000000000001/updates.json"),
            bytes,
        )
        .unwrap();
        let value = match store.updates(1) {
            Ok(_) => json!({"name":format!("json-{name}"),"result":{"valid":true}}),
            Err(CatalogError::Json(_)) => {
                json!({"name":format!("json-{name}"),"error":"JsonException"})
            }
            Err(e) => panic!("{e}"),
        };
        values.push(value);
    }
    let text = "unknown_key = abc123\rnext_key = 123abc\r";
    let mut utf16 = vec![0xff, 0xfe];
    utf16.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
    let mut utf32 = vec![0, 0, 0xfe, 0xff];
    utf32.extend(text.chars().flat_map(|c| (c as u32).to_be_bytes()));
    let mut utf8 = vec![0xef, 0xbb, 0xbf];
    utf8.extend_from_slice(text.as_bytes());
    for (name, bytes) in [
        ("utf8-cr", utf8),
        ("utf16", utf16),
        ("utf32", utf32),
        ("blank-line", b"unknown_key = abc123\r\r".to_vec()),
    ] {
        let path = root.join(format!("key-cases/{name}/prod.keys"));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        values.push(match verify_keys_file(&path) {
            Ok(()) => json!({"name":format!("keys-{name}"),"result":{"valid":true}}),
            Err(CatalogError::InvalidKeyFile) => {
                json!({"name":format!("keys-{name}"),"error":"FormatException"})
            }
            Err(e) => panic!("{e}"),
        });
    }
    let nested = root.join("nested-firmware/deep/path");
    fs::create_dir_all(&nested).unwrap();
    for (index, (name, data)) in firmware_entries().into_iter().enumerate() {
        if index == 0 {
            fs::create_dir_all(nested.join(&name)).unwrap();
            fs::write(nested.join(name).join("00"), data).unwrap();
        } else {
            fs::write(nested.join(name), data).unwrap();
        }
    }
    let mut nested_manager = FirmwareManager::new(
        InstalledCatalog::new(&root.join("native-nested-data")).unwrap(),
        root.join("scratch"),
    );
    let v = nested_manager
        .verify_with_keys(&root.join("nested-firmware"), &keys(), Default::default())
        .unwrap()
        .unwrap();
    nested_manager
        .install(
            &root.join("nested-firmware"),
            &keys(),
            Default::default(),
            &mut |_, _| {},
        )
        .unwrap();
    drop(nested_manager);
    let mut reopened = FirmwareManager::new(
        InstalledCatalog::new(&root.join("native-nested-data")).unwrap(),
        root.join("scratch"),
    );
    values.push(json!({"name":"nested-firmware","result":{"version":v.version_string,"reopened_major":reopened.current_version(&keys(),Default::default()).unwrap().unwrap().major}}));
    let mut aoc = jinnxd_catalog::AddOnContentCatalog::default();
    let mut key_set = keys();
    for id in [3, 1, 2] {
        aoc.add(
            id,
            "unused.nsp".into(),
            Some("/a.nca".into()),
            true,
            &mut key_set,
        )
        .unwrap();
    }
    values.push(json!({"name":"sorted-aoc","result":{"ids":aoc.title_ids().collect::<Vec<_>>(),"page":aoc.title_ids().skip(1).take(1).collect::<Vec<_>>()}}));
    fs::write(root.join("dlc-empty.nsp"), pfs(&[])).unwrap();
    let container = serde_json::to_string(&root.join("dlc-empty.nsp").to_string_lossy()).unwrap();
    let dlc_cases = [
        (
            "missing-enabled",
            format!(
                r#"[{{"path":{container},"dlc_nca_list":[{{"path":"/a.nca","title_id":1}}]}}]"#
            ),
        ),
        ("missing-container", r#"[{"dlc_nca_list":[]}]"#.into()),
        (
            "null-paths",
            r#"[{"path":null,"dlc_nca_list":[{"path":null,"title_id":1,"is_enabled":false}]}]"#
                .into(),
        ),
        (
            "duplicate-enabled",
            format!(
                r#"[{{"path":{container},"dlc_nca_list":[{{"is_enabled":true,"is_enabled":false}}]}}]"#
            ),
        ),
        (
            "partial-null-list",
            format!(
                r#"[{{"path":{container},"dlc_nca_list":[{{"path":null,"title_id":3,"is_enabled":true}}]}},{{"dlc_nca_list":null}}]"#
            ),
        ),
        (
            "partial-absent-list",
            format!(
                r#"[{{"path":{container},"dlc_nca_list":[{{"title_id":3,"is_enabled":true}}]}},{{}}]"#
            ),
        ),
        (
            "invalid-duplicate",
            format!(
                r#"[{{"path":{container},"dlc_nca_list":[{{"title_id":3,"is_enabled":true}}]}},{{"dlc_nca_list":[{{"is_enabled":"bad","is_enabled":false}}]}}]"#
            ),
        ),
        (
            "null-value",
            r#"[{"dlc_nca_list":[{"title_id":null}]}]"#.into(),
        ),
        ("null-root", "null".into()),
        (
            "duplicate-path-list",
            format!(
                r#"[{{"path":null,"path":{container},"dlc_nca_list":null,"dlc_nca_list":[{{"path":"/old.nca","path":null,"title_id":7,"title_id":3,"is_enabled":true}}]}}]"#
            ),
        ),
        (
            "invalid-list-duplicate",
            r#"[{"dlc_nca_list":false,"dlc_nca_list":[]}]"#.into(),
        ),
    ];
    fs::create_dir_all(root.join("dlc-cases")).unwrap();
    fs::create_dir_all(root.join(format!("native-dlc/{APP:016x}"))).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(root.join("native-dlc")));
    for (name, json) in dlc_cases {
        fs::write(root.join(format!("dlc-cases/{name}.json")), &json).unwrap();
        fs::write(root.join(format!("native-dlc/{APP:016x}/dlc.json")), json).unwrap();
        let error = match loader.prepare_with_registration(
            &root.join("base0.nsp"),
            Default::default(),
            |_, _| Ok(()),
        ) {
            Ok(_) => Value::Null,
            Err(CatalogError::NullDlcList) => json!("NullReferenceException"),
            Err(CatalogError::Json(_)) => json!("JsonException"),
            Err(e) => panic!("{e}"),
        };
        values.push(json!({"name":format!("dlc-{name}"),"result":{"error":error,"ids":loader.add_on_content().title_ids().collect::<Vec<_>>()}}));
    }
    for name in ["file", "directory"] {
        for owner in ["native", "reference"] {
            let path = root.join(format!("key-self/{name}-{owner}"));
            fs::create_dir_all(&path).unwrap();
            fs::write(path.join("prod.keys"), "unknown_key = abc123\n").unwrap();
        }
        let directory = root.join(format!("key-self/{name}-native"));
        let source = if name == "file" {
            directory.join("prod.keys")
        } else {
            directory.clone()
        };
        let error = match jinnxd_catalog::install_keys(
            &source,
            &directory,
            jinnxd_catalog::KeyInstallPolicy::AvailableFiles,
        ) {
            Err(CatalogError::Io(_)) => "IOException",
            e => panic!("{e:?}"),
        };
        values.push(json!({"name":format!("key-self-{name}"),"result":{"error":error,"preserved":fs::read_to_string(directory.join("prod.keys")).unwrap()=="unknown_key = abc123\n"}}));
    }
    fs::write(
        root.join("phase-malformed.nsp"),
        pfs(&[
            ("bad.cnmt.nca".into(), vec![0; 0xc00]),
            ("main".into(), nso(0x31)),
        ]),
    )
    .unwrap();
    fs::write(root.join("phase-unopened.nsp"), b"not a package").unwrap();
    for (name, file, update, registration) in [
        ("base", "phase-malformed.nsp", "", false),
        ("update", "base0.nsp", "phase-malformed.nsp", false),
        ("missing-exefs", "base0.nsp", "patch-no-code.nsp", false),
        ("open", "phase-unopened.nsp", "", false),
        ("no-main", "dlc-empty.nsp", "", false),
        ("registration", "base0.nsp", "phase-malformed.nsp", true),
        ("registration-no-main", "dlc-empty.nsp", "", true),
    ] {
        let store = SelectionStore::new(root.join("native-phases"));
        store
            .save_updates(
                APP,
                &if update.is_empty() {
                    TitleUpdates::default()
                } else {
                    selecting(&root.join(update))
                },
            )
            .unwrap();
        let mut loader = ContentLoader::new(keys(), store);
        let result =
            loader.prepare_with_registration(&root.join(file), Default::default(), |_, _| {
                if registration {
                    Err(CatalogError::UnsupportedInput)
                } else {
                    Ok(())
                }
            });
        let classification = match result {
            Ok(_) => "prepared",
            Err(CatalogError::PackageLoadFailed(failure)) => match failure.stage {
                jinnxd_catalog::PackageFailureStage::BaseSelection => "base-selection",
                jinnxd_catalog::PackageFailureStage::MissingExeFs => "missing-exefs",
            },
            Err(_) => "propagated",
        };
        values.push(
            json!({"name":format!("phase-{name}"),"result":{"classification":classification}}),
        );
    }
    let games = root.join("non-file-updates/native");
    fs::create_dir_all(games.join(format!("{APP:016x}/updates.json"))).unwrap();
    let mut loader = ContentLoader::new(keys(), SelectionStore::new(games));
    let launch = loader
        .prepare_with_registration(&root.join("base0.nsp"), Default::default(), |_, _| Ok(()))
        .unwrap();
    let text = launch.modules[0]
        .image
        .segment(SegmentKind::Text)
        .data
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<String>();
    values.push(json!({"name":"updates-directory","result":{"text":text}}));
    let native = Value::Array(values);
    fs::write(
        root.join("native-observations.json"),
        serde_json::to_vec_pretty(&native).unwrap(),
    )
    .unwrap();
    if let Some(path) = std::env::var_os("JINNXD_CATALOG_REFERENCE") {
        let reference: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        assert_eq!(native, reference);
    }
}
