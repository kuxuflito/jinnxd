use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
static NEXT: AtomicU64 = AtomicU64::new(0);
fn root() -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "content-state-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}
fn entry(root: &Path) -> Entry {
    Entry {
        path: root.join("base.nro"),
        application_id: 0x10000,
        name: String::new(),
        publisher: String::new(),
        display_version: String::new(),
        file_size: 0,
        own_update: false,
        target: jinnxd_content::GuestTarget::Nx1,
        facts: Default::default(),
    }
}
#[test]
fn forged_changes_leave_selections_absent() {
    let root = root();
    let mut loader = ContentLoader::new(
        Default::default(),
        jinnxd_catalog::SelectionStore::new(root.clone()),
    );
    let mut state = Content::load(&mut loader, &entry(&root), Default::default()).unwrap();
    assert!(
        state
            .select(&mut loader, Some("forged.nsp"), Default::default())
            .is_err()
    );
    assert!(
        state
            .set_dlc(
                &mut loader,
                Some("forged\nregistered.nca"),
                true,
                Default::default()
            )
            .is_err()
    );
    assert!(!root.exists());
}
#[test]
fn unavailable_and_unreadable_content_preserves_durable_choices() {
    let root = root();
    std::fs::create_dir_all(&root).unwrap();
    let broken = root.join("broken.nsp");
    std::fs::write(&broken, b"invalid").unwrap();
    let selections = jinnxd_catalog::SelectionStore::new(root.join("games"));
    let mut loader = ContentLoader::new(Default::default(), selections);
    for (path, rows) in [(root.join("unmounted/update.nsp"), 0), (broken, 1)] {
        let path = path.to_string_lossy().into_owned();
        let mut updates = TitleUpdates::default();
        updates.select(path.clone());
        updates.paths.push(path.clone());
        let dlc = vec![DlcContainer {
            path: Some(path.clone()),
            dlc_nca_list: Some(vec![DlcNca {
                path: Some("registered.nca".into()),
                title_id: 0x11001,
                is_enabled: true,
            }]),
        }];
        loader.selections().save_updates(0x10000, &updates).unwrap();
        loader.selections().save_dlc(0x10000, &dlc).unwrap();
        let state = Content::load(&mut loader, &entry(&root), Default::default()).unwrap();
        assert_eq!(state.view().updates.len(), rows);
        assert_eq!(state.view().dlc.len(), rows);
        assert!(state.view().active.is_none());
        assert!(
            state
                .view()
                .dlc
                .iter()
                .all(|dlc| dlc.unreadable && !dlc.enabled)
        );
        assert_eq!(loader.selections().updates(0x10000).unwrap(), updates);
        assert_eq!(loader.selections().dlc(0x10000).unwrap(), dlc);
    }
    let metadata = root.join("games/0000000000010000/updates.json");
    std::fs::write(&metadata, b"{\"selected\":false}").unwrap();
    assert!(Content::load(&mut loader, &entry(&root), Default::default()).is_err());
    let persisted: serde_json::Value =
        serde_json::from_slice(&std::fs::read(metadata).unwrap()).unwrap();
    assert_eq!(persisted["selected"], false);
}

#[test]
fn package_add_scan_and_choices_share_saved_selection() {
    let root = root();
    std::fs::create_dir_all(&root).unwrap();
    let base = root.join("base.nsp");
    std::fs::write(&base, include_bytes!("fixtures/base.nsp")).unwrap();
    let bundle = root.join("bundle.nsp");
    std::fs::write(&bundle, include_bytes!("fixtures/bundle.nsp")).unwrap();
    let entry = Entry {
        path: base,
        application_id: 0x0100000012340000,
        ..entry(&root)
    };
    let mut loader = ContentLoader::new(
        {
            let mut keys = jinnxd_content::keys::KeySet::default();
            keys.insert("header_key", &[0x41; 32]).unwrap();
            keys
        },
        jinnxd_catalog::SelectionStore::new(root.join("games")),
    );
    let mut content = Content::load(&mut loader, &entry, Default::default()).unwrap();
    let count = content
        .add(&mut loader, &bundle, Default::default())
        .unwrap();
    assert_eq!((count.updates, count.dlc), (1, 1));
    let mut content = Content::load(&mut loader, &entry, Default::default()).unwrap();
    let view = content.view();
    assert_eq!(view.updates.len(), 1);
    assert_eq!(view.active, Some(bundle.to_string_lossy().into_owned()));
    assert_eq!(view.dlc.len(), 1);
    let count = content
        .add(&mut loader, &bundle, Default::default())
        .unwrap();
    assert_eq!((count.updates, count.dlc), (0, 0));
    content
        .select(&mut loader, None, Default::default())
        .unwrap();
    content
        .set_dlc(
            &mut loader,
            Some(&view.dlc[0].key),
            false,
            Default::default(),
        )
        .unwrap();
    let discovery = scan(
        &mut loader,
        Default::default(),
        std::slice::from_ref(&bundle),
        std::slice::from_ref(&entry),
        &std::collections::BTreeSet::new(),
        &Packages::default(),
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    assert!(
        discovery
            .recognized
            .contains(&bundle.to_string_lossy().into_owned())
    );
    let (count, _) = discovery.register(&loader).unwrap();
    assert_eq!((count.updates, count.dlc), (0, 0));
    let content = Content::load(&mut loader, &entry, Default::default()).unwrap();
    assert!(content.view().active.is_none());
    assert!(!content.view().dlc[0].enabled);
}
#[test]
fn nup_update_is_active_until_no_update_is_saved() {
    let root = root();
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("bundle.nup");
    std::fs::write(
        &path,
        include_bytes!("../../../../../crates/jinnxd-content/tests/data/nup-bundle.nup"),
    )
    .unwrap();
    let entry = Entry {
        path: path.clone(),
        application_id: 0x0100000012340000,
        own_update: true,
        ..entry(&root)
    };
    let mut loader = ContentLoader::new(
        Default::default(),
        jinnxd_catalog::SelectionStore::new(root.join("games")),
    );
    let mut content = Content::load(&mut loader, &entry, Default::default()).unwrap();
    assert_eq!(content.view().active, Some(canonical(&path)));
    content
        .select(&mut loader, None, Default::default())
        .unwrap();
    let content = Content::load(&mut loader, &entry, Default::default()).unwrap();
    assert!(content.view().active.is_none());
}
