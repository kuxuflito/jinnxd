use jinnxd_catalog::{
    CatalogError, KeyDiscovery, KeyInstallPolicy, SelectionStore, TitleUpdates, UpdateKind,
    install_keys, verify_keys_file,
};
use jinnxd_content::keys::{KeyMode, KeySet};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp")
            .join(format!(
                "catalog-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

#[test]
fn key_discovery_overrides_files_and_keeps_missing_keys() {
    let t = Temp::new();
    let user = t.0.join("user");
    let local = t.0.join("local");
    fs::create_dir_all(&user).unwrap();
    fs::create_dir_all(&local).unwrap();
    fs::write(
        user.join("prod.keys"),
        format!("header_key = {}\n", "11".repeat(32)),
    )
    .unwrap();
    fs::write(
        local.join("prod.keys"),
        format!("header_key = {}\n", "22".repeat(32)),
    )
    .unwrap();
    fs::write(
        user.join("console.keys"),
        format!("bis_key_00 = {}\n", "33".repeat(32)),
    )
    .unwrap();
    let discovery = KeyDiscovery::new(Some(user), local.clone());
    let mut keys = KeySet::default();
    discovery.reload(&mut keys).unwrap();
    assert_eq!(keys.key::<32>("header_key"), Some(&[0x22; 32]));
    assert_eq!(keys.key::<32>("bis_key_00"), Some(&[0x33; 32]));
    fs::remove_file(local.join("prod.keys")).unwrap();
    keys.set_mode(KeyMode::Development);
    discovery.reload(&mut keys).unwrap();
    assert_eq!(keys.mode(), KeyMode::Development);
    keys.set_mode(KeyMode::Production);
    assert_eq!(keys.key::<32>("header_key"), Some(&[0x11; 32]));
    fs::remove_dir_all(t.0.join("user")).unwrap();
    discovery.reload(&mut keys).unwrap();
    assert_eq!(keys.key::<32>("header_key"), Some(&[0x11; 32]));
}

#[test]
fn selection_restart_accepts_legacy_json_without_paths() {
    let t = Temp::new();
    let store = SelectionStore::new(t.0.clone());
    let id = 0x0100000012340000;
    let dir = t.0.join(format!("{id:016x}"));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("updates.json"),
        r#"{/*note*/"selected":"C:\\a//update.nsp", "paths":[],}"#,
    )
    .unwrap();
    assert_eq!(
        store.updates(id).unwrap().selected(UpdateKind::Package),
        Some("C:\\a//update.nsp")
    );
    let mut updates = TitleUpdates::default();
    updates.select("chosen.nsp".into());
    updates.paths.push("other.nsp".into());
    store.save_updates(id, &updates).unwrap();
    drop(store);
    let reopened = SelectionStore::new(t.0.clone());
    assert_eq!(
        reopened.updates(id).unwrap().selected(UpdateKind::Package),
        Some("chosen.nsp")
    );
    assert_eq!(reopened.updates(id).unwrap().paths, vec!["other.nsp"]);
    fs::write(dir.join("updates.json"), "{ broken").unwrap();
    assert!(matches!(reopened.updates(id), Err(CatalogError::Json(_))));
}

/// An `updates.json` without a NUP selection has one selection for the title.
#[test]
fn single_selection_applies_to_the_files_of_its_kind() {
    let t = Temp::new();
    let store = SelectionStore::new(t.0.clone());
    let id = 0x0100000012340000;
    let path = store.updates_path(id);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    for (selected, package, nup) in [
        ("update.nup", "", Some("update.nup")),
        ("", "", Some("")),
        ("update.nsp", "update.nsp", None),
    ] {
        fs::write(
            &path,
            format!(r#"{{"selected":"{selected}","paths":["{selected}"]}}"#),
        )
        .unwrap();
        let updates = store.updates(id).unwrap();
        assert_eq!(updates.selected(UpdateKind::Package), Some(package));
        assert_eq!(updates.selected(UpdateKind::Nup), nup);
        store.save_updates(id, &updates).unwrap();
        assert_eq!(store.updates(id).unwrap(), updates);
    }
    // Nothing saved for NUPs stays apart from no update when no package update is selected.
    let mut updates = TitleUpdates::default();
    updates.select("update.nsp".into());
    updates.select_no_update(UpdateKind::Package);
    store.save_updates(id, &updates).unwrap();
    assert_eq!(store.updates(id).unwrap().selected(UpdateKind::Nup), None);
}

#[test]
fn selection_rejects_invalid_commas_and_encoding() {
    let t = Temp::new();
    let id = 1;
    let dir = t.0.join(format!("{id:016x}"));
    fs::create_dir_all(&dir).unwrap();
    let store = SelectionStore::new(t.0.clone());
    for data in [
        "{,}",
        "{ /*comment*/ , }",
        "{,\"selected\":\"\"}",
        "{\"selected\":,}",
        "{\"selected\":\"\",,}",
        "{\"paths\":[,]}",
        "{\"paths\":[\"one\",,]}",
        "{/*",
    ] {
        fs::write(dir.join("updates.json"), data).unwrap();
        assert!(
            matches!(store.updates(id), Err(CatalogError::Json(_))),
            "{data}"
        );
    }
    for data in ["[,]", "[/*comment*/,]", "[{},,]"] {
        fs::write(dir.join("dlc.json"), data).unwrap();
        assert!(
            matches!(store.dlc(id), Err(CatalogError::Json(_))),
            "{data}"
        );
    }
    fs::write(
        dir.join("updates.json"),
        b"\xef\xbb\xbf{\"selected\":\"chosen\",/*tail*/}",
    )
    .unwrap();
    assert_eq!(
        store.updates(id).unwrap().selected(UpdateKind::Package),
        Some("chosen")
    );
    fs::write(dir.join("updates.json"), b"\xff\xfe{\0}\0").unwrap();
    assert!(matches!(store.updates(id), Err(CatalogError::Json(_))));
    fs::write(
        dir.join("updates.json"),
        "{\"paths\":[\"one\",/*tail*/],//tail\n}",
    )
    .unwrap();
    assert_eq!(store.updates(id).unwrap().paths, vec!["one"]);
    fs::write(
        dir.join("updates.json"),
        "{//comment\r\"selected\":\"after-cr\",}",
    )
    .unwrap();
    assert_eq!(
        store.updates(id).unwrap().selected(UpdateKind::Package),
        Some("after-cr")
    );
    fs::write(
        dir.join("updates.json"),
        r#"{"selected":"first","selected":"last","paths":null}"#,
    )
    .unwrap();
    assert_eq!(
        store.updates(id).unwrap().selected(UpdateKind::Package),
        Some("last")
    );
    assert!(store.updates(id).unwrap().paths.is_empty());
}

#[test]
fn key_readers_accept_stream_encodings_and_cr_lines() {
    let t = Temp::new();
    let content = format!("header_key = {}\runknown_key = abc123\r", "41".repeat(32));
    let mut bytes = vec![0xff, 0xfe];
    bytes.extend(content.encode_utf16().flat_map(u16::to_le_bytes));
    fs::write(t.0.join("prod.keys"), bytes).unwrap();
    verify_keys_file(&t.0.join("prod.keys")).unwrap();
    let mut keys = KeySet::default();
    KeyDiscovery::new(None, t.0.clone())
        .reload(&mut keys)
        .unwrap();
    assert_eq!(keys.key::<32>("header_key"), Some(&[0x41; 32]));
}

#[test]
fn key_import_rejects_file_identity_before_truncation() {
    let t = Temp::new();
    let directory = t.0.join("keys");
    fs::create_dir_all(&directory).unwrap();
    let file = directory.join("prod.keys");
    let content = "unknown_key = abc123\n";
    fs::write(&file, content).unwrap();
    assert!(matches!(
        install_keys(&file, &directory, KeyInstallPolicy::AvailableFiles),
        Err(CatalogError::Io(_))
    ));
    assert_eq!(fs::read_to_string(&file).unwrap(), content);
    assert!(matches!(
        install_keys(&directory, &directory, KeyInstallPolicy::AvailableFiles),
        Err(CatalogError::Io(_))
    ));
    assert_eq!(fs::read_to_string(&file).unwrap(), content);
    let alias = t.0.join("alias");
    fs::create_dir_all(&alias).unwrap();
    fs::hard_link(&file, alias.join("prod.keys")).unwrap();
    assert!(matches!(
        install_keys(&file, &alias, KeyInstallPolicy::AvailableFiles),
        Err(CatalogError::Io(_))
    ));
    assert_eq!(fs::read_to_string(&file).unwrap(), content);
    assert!(matches!(
        install_keys(
            &file,
            &directory.join("../keys"),
            KeyInstallPolicy::AvailableFiles
        ),
        Err(CatalogError::Io(_))
    ));
    assert_eq!(fs::read_to_string(&file).unwrap(), content);
    #[cfg(unix)]
    {
        let symlink = t.0.join("symlink");
        std::os::unix::fs::symlink(&directory, &symlink).unwrap();
        assert!(matches!(
            install_keys(&file, &symlink, KeyInstallPolicy::AvailableFiles),
            Err(CatalogError::Io(_))
        ));
        assert_eq!(fs::read_to_string(&file).unwrap(), content);
    }
}

#[test]
fn key_install_policies_preserve_caller_acceptance() {
    let t = Temp::new();
    let source = t.0.join("source");
    let destination = t.0.join("destination");
    fs::create_dir_all(&source).unwrap();
    let title = format!("{} = {}\n", "11".repeat(16), "22".repeat(16));
    fs::write(source.join("title.keys"), &title).unwrap();
    fs::write(source.join("console.keys"), "invalid\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(
            source.join("console.keys"),
            fs::Permissions::from_mode(0o000),
        )
        .unwrap();
    }
    assert!(matches!(
        install_keys(&source, &destination, KeyInstallPolicy::AvailableFiles),
        Err(CatalogError::KeyInstallFailures(files)) if files == ["console.keys"]
    ));
    assert_eq!(
        fs::read(destination.join("title.keys")).unwrap(),
        title.as_bytes()
    );
    assert!(matches!(
        install_keys(&source, &destination, KeyInstallPolicy::ProductionKeys),
        Err(CatalogError::MissingProdKeys)
    ));
    assert!(matches!(
        install_keys(
            &source.join("console.keys"),
            &destination,
            KeyInstallPolicy::ProductionKeys
        ),
        Err(CatalogError::KeyRead(_))
    ));
    fs::write(
        source.join("prod.keys"),
        format!("header_key = {}\n", "11".repeat(32)),
    )
    .unwrap();
    let setup = t.0.join("setup");
    install_keys(&source, &setup, KeyInstallPolicy::ProductionKeys).unwrap();
    assert_eq!(
        fs::read(setup.join("title.keys")).unwrap(),
        title.as_bytes()
    );
    assert!(!setup.join("console.keys").exists());
    let explicit = t.0.join("explicit");
    install_keys(
        &source.join("title.keys"),
        &explicit,
        KeyInstallPolicy::ProductionKeys,
    )
    .unwrap();
    install_keys(
        &explicit.join("title.keys"),
        &explicit,
        KeyInstallPolicy::ProductionKeys,
    )
    .unwrap();
    assert_eq!(
        fs::read(explicit.join("title.keys")).unwrap(),
        title.as_bytes()
    );
}

#[test]
fn failed_key_publication_restores_installed_files() {
    let t = Temp::new();
    let source = t.0.join("source");
    let destination = t.0.join("destination");
    fs::create_dir_all(&source).unwrap();
    fs::create_dir_all(destination.join("prod.keys")).unwrap();
    fs::write(
        source.join("prod.keys"),
        format!("header_key = {}\n", "11".repeat(32)),
    )
    .unwrap();
    fs::write(source.join("console.keys"), "unknown_key = abc123\n").unwrap();
    fs::write(destination.join("console.keys"), b"installed bytes").unwrap();
    assert!(matches!(
        install_keys(&source, &destination, KeyInstallPolicy::ProductionKeys),
        Err(CatalogError::Io(_))
    ));
    assert_eq!(
        fs::read(destination.join("console.keys")).unwrap(),
        b"installed bytes"
    );
    assert!(destination.join("prod.keys").is_dir());
    fs::remove_dir(destination.join("prod.keys")).unwrap();
    fs::write(destination.join("prod.keys"), b"installed production keys").unwrap();
    fs::write(source.join("prod.keys"), "unknown_key = abc123\n").unwrap();
    assert!(matches!(
        install_keys(&source, &destination, KeyInstallPolicy::ProductionKeys),
        Err(CatalogError::MissingHeaderKey)
    ));
    assert_eq!(
        fs::read(destination.join("prod.keys")).unwrap(),
        b"installed production keys"
    );
    assert_eq!(
        fs::read(destination.join("console.keys")).unwrap(),
        b"installed bytes"
    );
}
