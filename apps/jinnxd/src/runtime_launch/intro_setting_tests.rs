use super::opens_with_intro;
use crate::frontend_services::store::{ConfigStore, durable_json};
use serde_json::json;
use std::path::PathBuf;

/// A settings store in a fresh folder, as the frontend opens it at startup.
fn store(name: &str) -> (PathBuf, ConfigStore) {
    let root = std::env::temp_dir().join(format!(
        "jinnxd-intro-setting-{}-{name}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let store = ConfigStore::new(root.join("settings.json"), root.clone(), vec![]);
    (root, store)
}

fn frontend() -> crate::cli::LaunchCommand {
    crate::cli::launch(&[]).unwrap()
}

#[test]
fn the_intro_plays_by_default() {
    let (root, store) = store("default");
    assert!(opens_with_intro(&store.effective().unwrap(), &frontend()));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn saved_skip_intro_survives_reopening_and_disables_intro() {
    let (root, store) = store("saved");
    let mut draft = store.begin().unwrap();
    store
        .edit(&mut draft, "window.skip_intro", json!(true))
        .unwrap();
    store.commit(&draft).unwrap();
    let reopened = ConfigStore::new(store.global.clone(), root.clone(), vec![]);
    assert!(!opens_with_intro(
        &reopened.effective().unwrap(),
        &frontend()
    ));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn settings_saved_before_skip_intro_existed_play_the_intro() {
    let (root, store) = store("older");
    durable_json(
        &store.global,
        &json!({"version":2,"window":{"width":640,"fullscreen":true}}),
    )
    .unwrap();
    let effective = store.effective().unwrap();
    assert_eq!(
        effective.window.fullscreen,
        jinnxd_host::StartFullscreen::On
    );
    assert!(opens_with_intro(&effective, &frontend()));
    std::fs::remove_dir_all(root).unwrap();
}
