//! The keyboard shortcuts the mapping sheet reads and writes: the
//! `window.hotkeys` settings, written as soon as they change.
use crate::frontend_services::store::{ConfigStore, Result};
use jinnxd_host::HotkeyBindings;
use serde_json::Value;

/// The shortcuts in effect, every one named.
pub(super) fn read(store: &ConfigStore) -> Result<Value> {
    let hotkeys = store.effective()?.window.hotkeys;
    serde_json::to_value(hotkeys).map_err(|error| error.to_string())
}

/// Writes `value` once it reads as shortcuts.
pub(super) fn write(store: &ConfigStore, value: Value) -> Result<()> {
    let hotkeys: HotkeyBindings =
        serde_json::from_value(value).map_err(|_| "Choose a valid shortcut.".to_owned())?;
    let value = serde_json::to_value(hotkeys).map_err(|error| error.to_string())?;
    let mut draft = store.begin()?;
    store.edit(&mut draft, "window.hotkeys", value)?;
    store.commit(&draft).map(drop).map_err(|error| {
        log::error!(target: "Configuration", "Couldn't save the keyboard shortcuts: {error}");
        "Couldn't save keyboard shortcuts.".to_owned()
    })
}
