use super::*;
use crate::frontend_services::store::read_json;
use jinnxd_content::GuestTarget;
use jinnxd_diagnostics::logging::Level;
use jinnxd_host::frontend::services::{SettingEditor, SettingField};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static SERIAL: AtomicU64 = AtomicU64::new(0);
const NOW: i64 = 1_800_000_000;

struct Folder(PathBuf);
impl Drop for Folder {
    fn drop(&mut self) {
        drop(std::fs::remove_dir_all(&self.0));
    }
}
fn store() -> (Folder, ConfigStore) {
    let path = std::env::temp_dir().join(format!(
        "settings-session-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&path).unwrap();
    let store = ConfigStore::new(path.join("settings.json"), path.clone(), vec![]);
    (Folder(path), store)
}
fn sources() -> Sources {
    Sources {
        zones: Some(vec!["Europe/Paris".into(), "UTC".into()]),
        adapters: Some(vec![("Wired".into(), "eth0".into())]),
        running: RunningGame::default(),
    }
}
fn shown<'a>(document: &'a SettingsDocument, key: &str) -> &'a SettingField {
    document
        .fields
        .iter()
        .find(|field| field.key == key)
        .unwrap()
}
fn set(key: &'static str, value: &str) -> SettingsOperation {
    SettingsOperation::Set {
        key,
        value: SettingValue::Text(value.into()),
    }
}

/// Every option the screen offers is a value the settings accept, so the
/// field table and the settings cannot drift apart.
#[test]
fn every_offered_option_is_accepted_by_the_settings() {
    let (_folder, store) = store();
    let mut session = Session::open(&store, SettingsScope::AllGames, sources()).unwrap();
    for field in session.document(&store, NOW).fields {
        let SettingEditor::Choices { options, .. } = field.editor else {
            continue;
        };
        for option in options {
            let operation = set(field.key, &option.value);
            let result = session.handle(&store, operation, NOW);
            assert_eq!(result, Ok(()), "{} = {}", field.key, option.label);
        }
    }
}

#[test]
fn save_stores_edits_and_the_staged_clock_as_an_offset() {
    let (_folder, store) = store();
    let mut session = Session::open(&store, SettingsScope::AllGames, sources()).unwrap();
    session
        .handle(&store, set("AudioVolume", "35"), NOW)
        .unwrap();
    let parts = ClockParts([2030, 6, 15, 12, 0, 0]);
    session
        .handle(&store, SettingsOperation::SetClock(parts), NOW)
        .unwrap();
    let document = session.document(&store, NOW);
    assert_eq!(document.changes, 2);
    assert_eq!(shown(&document, "AudioVolume").value, "35");

    session
        .handle(&store, SettingsOperation::Save, NOW)
        .unwrap();
    let saved = read_json(&store.global).unwrap().unwrap();
    assert_eq!(saved["audio"]["volume"], 0.35);
    let offset = clock::target(parts).unwrap() - NOW;
    assert_eq!(saved["system"]["time_offset_seconds"], offset);
    assert_eq!(session.document(&store, NOW).changes, 0);
}

/// A game's Network and Diagnostics settings are its own and reach its
/// launch; the clock shows there but is set in all games.
#[test]
fn game_network_and_logging_are_local_and_clock_is_global() {
    let (_folder, store) = store();
    let mut session = Session::open(
        &store,
        SettingsScope::Game {
            title: 7,
            target: GuestTarget::Nx1,
        },
        sources(),
    )
    .unwrap();
    let document = session.document(&store, NOW);
    for key in [
        "MultiplayerLanInterfaceId",
        "LoggingEnableDebug",
        "EnableFileLog",
    ] {
        assert!(
            !matches!(shown(&document, key).editor, SettingEditor::Fixed),
            "{key}"
        );
    }
    assert!(document.fields.iter().all(|field| field.key != "SkipIntro"));
    assert!(matches!(
        shown(&document, "SystemTimeOffset").editor,
        SettingEditor::Fixed
    ));
    let parts = ClockParts([2030, 6, 15, 12, 0, 0]);
    let clock = session.handle(&store, SettingsOperation::SetClock(parts), NOW);
    assert!(clock.is_err());

    session
        .handle(&store, set("MultiplayerLanInterfaceId", "\"eth0\""), NOW)
        .unwrap();
    session
        .handle(&store, set("LoggingEnableDebug", "true"), NOW)
        .unwrap();
    session
        .handle(&store, SettingsOperation::Save, NOW)
        .unwrap();
    assert!(session.document(&store, NOW).has_override);
    let game = store
        .effective_scope(SettingsScope::Game {
            title: 7,
            target: GuestTarget::Nx1,
        })
        .unwrap();
    assert_eq!(game.network.lan_interface, "eth0");
    assert!(game.logging.enabled_levels.contains(&Level::Debug));
    let all = store.effective().unwrap();
    assert_eq!(all.network.lan_interface, "0");
    assert!(!all.logging.enabled_levels.contains(&Level::Debug));

    session
        .handle(&store, SettingsOperation::ResetDefaults, NOW)
        .unwrap();
    assert!(!session.document(&store, NOW).has_override);
    assert_eq!(
        store
            .effective_scope(SettingsScope::Game {
                title: 7,
                target: GuestTarget::Nx1
            })
            .unwrap()
            .network
            .lan_interface,
        "0"
    );
}

#[test]
fn online_multiplayer_needs_a_server_before_saving() {
    let (_folder, store) = store();
    let mut session = Session::open(&store, SettingsScope::AllGames, sources()).unwrap();
    session
        .handle(&store, set("MultiplayerMode", "\"ldn_ryu\""), NOW)
        .unwrap();
    session.handle(&store, set("LdnServer", ""), NOW).unwrap();
    assert!(
        session
            .handle(&store, SettingsOperation::Save, NOW)
            .is_err()
    );
    assert!(read_json(&store.global).unwrap().is_none(), "nothing saved");
    assert!(
        session
            .handle(&store, set("LdnServer", "bad server"), NOW)
            .is_err()
    );
    session
        .handle(&store, set("LdnServer", "ldn.example.org"), NOW)
        .unwrap();
    session
        .handle(&store, SettingsOperation::Save, NOW)
        .unwrap();
    let saved = read_json(&store.global).unwrap().unwrap();
    assert_eq!(saved["network"]["server"], "ldn.example.org");
}

#[test]
fn a_games_online_multiplayer_needs_a_server_before_saving() {
    let (_folder, store) = store();
    let mut session = Session::open(
        &store,
        SettingsScope::Game {
            title: 7,
            target: GuestTarget::Nx1,
        },
        sources(),
    )
    .unwrap();
    session
        .handle(&store, set("MultiplayerMode", "\"ldn_ryu\""), NOW)
        .unwrap();
    session.handle(&store, set("LdnServer", ""), NOW).unwrap();
    assert!(
        session
            .handle(&store, SettingsOperation::Save, NOW)
            .is_err()
    );
    assert!(
        !store.has_title_settings(7),
        "the game's file is not written"
    );
}

#[test]
fn console_defaults_apply_between_all_games_and_a_game() {
    let (_folder, store) = store();
    let game = |title| SettingsScope::Game {
        title,
        target: GuestTarget::Nx2,
    };
    let scale = |scope| {
        store
            .effective_scope(scope)
            .unwrap()
            .graphics
            .resolution_scale
    };
    let mut switch2 =
        Session::open(&store, SettingsScope::Console(GuestTarget::Nx2), sources()).unwrap();
    let document = switch2.document(&store, NOW);
    for key in ["Switch2Cpu", "Switch2Memory"] {
        assert!(matches!(shown(&document, key).editor, SettingEditor::Fixed));
    }
    for key in ["DramSize", "EnableFsIntegrityChecks", "EnableMacroHLE"] {
        assert!(
            document.fields.iter().all(|field| field.key != key),
            "{key}"
        );
    }
    switch2.handle(&store, set("ResScale", "2"), NOW).unwrap();
    switch2
        .handle(&store, SettingsOperation::Save, NOW)
        .unwrap();
    assert!(switch2.document(&store, NOW).has_override);
    let switch_game = SettingsScope::Game {
        title: 1,
        target: GuestTarget::Nx1,
    };
    assert_eq!(scale(switch_game), 1.0);
    assert_eq!(scale(game(2)), 2.0);

    let mut own = Session::open(&store, game(2), sources()).unwrap();
    own.handle(&store, set("ResScale", "3"), NOW).unwrap();
    own.handle(&store, SettingsOperation::Save, NOW).unwrap();
    assert_eq!(scale(game(2)), 3.0);
    own.handle(&store, SettingsOperation::ResetDefaults, NOW)
        .unwrap();
    assert_eq!(scale(game(2)), 2.0);
    switch2
        .handle(&store, SettingsOperation::ResetDefaults, NOW)
        .unwrap();
    assert!(!switch2.document(&store, NOW).has_override);
    assert_eq!(scale(game(2)), 1.0);

    // A commit to All games checks the console defaults it keeps.
    let mut all_games = store.begin().unwrap();
    store
        .edit(&mut all_games, "audio.volume", serde_json::json!(0.5))
        .unwrap();
    std::fs::write(
        &store.global,
        r#"{"version":4,"switch2":{"graphics":{"resolution_scale":0.0}}}"#,
    )
    .unwrap();
    assert!(store.commit(&all_games).is_err());
}

/// Start in full screen set back to Automatic leaves the file, so that an
/// older jinnxd, which reads the setting as a flag, still reads the file.
#[test]
fn automatic_start_fullscreen_leaves_file() {
    let (_folder, store) = store();
    let mut draft = store.begin().unwrap();
    store
        .edit(&mut draft, "window.fullscreen", serde_json::json!(true))
        .unwrap();
    let mut draft = store.commit(&draft).unwrap();
    store
        .edit(&mut draft, "window.fullscreen", serde_json::Value::Null)
        .unwrap();
    store.commit(&draft).unwrap();
    let saved = read_json(&store.global).unwrap().unwrap();
    assert_eq!(saved["window"].get("fullscreen"), None);
}
