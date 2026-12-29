//! Settings on the worker: opening the screen for all games or a game, and
//! answering its requests from the settings session.
use super::Backend;
use crate::frontend_services::{
    settings::{GPU_PATH, STATUS_BAR, STATUS_BAR_FULLSCREEN, Session, Sources},
    store::{Result, lookup},
    worker::Output,
};
use jinnxd_catalog::InstalledCatalog;
use jinnxd_host::{
    frontend::{
        StatusBarChoice,
        services::{Event, SettingsEvent, SettingsOperation, SettingsScope},
    },
    ui::Entry,
};
use jinnxd_services::{filesystem::ContentAccess, network, system::timezone_service};
use std::{
    sync::{Arc, Mutex, RwLock},
    time::{SystemTime, UNIX_EPOCH},
};

const LOG: &str = "Configuration";

impl Backend {
    /// Opens Settings in place of the open page; closing Settings returns to
    /// the library.
    pub(super) fn open_settings(&mut self, game: Option<Entry>, output: &Output) -> Result<()> {
        self.settings = None;
        output.deliver(Event::Settings(SettingsEvent::Open(game)));
        Ok(())
    }
    /// Saves the GPU path through the same draft and commit as Game settings.
    pub(super) fn use_emulated_gpu(&mut self, entry: Entry, output: &Output) -> Result<()> {
        let result = (|| {
            let mut draft = self.store.begin_scope(SettingsScope::of_game(&entry))?;
            let value = serde_json::to_value(crate::config::GpuPath::Emulated)
                .map_err(|error| error.to_string())?;
            self.store.edit(&mut draft, GPU_PATH, value)?;
            self.store.commit(&draft)?;
            self.precompile.invalidate();
            Ok(())
        })();
        output.deliver(Event::EmulatedGpuSet { entry, result });
        Ok(())
    }
    /// Saves the pause menu's status bar choice as the All games settings,
    /// so that the next game starts with it. A setting the choice leaves as
    /// it is stays unedited, also when the command line sets it.
    pub(super) fn save_status_bar(
        &mut self,
        choice: StatusBarChoice,
        output: &Output,
    ) -> Result<()> {
        let result = (|| {
            let mut draft = self.store.begin()?;
            for (key, shown) in [
                (STATUS_BAR, choice.window),
                (STATUS_BAR_FULLSCREEN, choice.fullscreen),
            ] {
                let shown = serde_json::Value::Bool(shown);
                if lookup(&draft.values, key) != Some(&shown) {
                    self.store.edit(&mut draft, key, shown)?;
                }
            }
            self.store.commit(&draft).map(drop)
        })();
        output.deliver(Event::StatusBarSaved(result));
        Ok(())
    }
    /// Answers every request with [`SettingsEvent::Done`]; Open begins a new
    /// session.
    pub(super) fn settings_command(
        &mut self,
        request: u64,
        operation: SettingsOperation,
        output: &Output,
    ) -> Result<()> {
        let now = now();
        let mut stored = false;
        let result = match operation {
            SettingsOperation::Open(scope) => {
                Session::open(&self.store, scope, self.settings_sources()).map(|session| {
                    self.settings = Some(session);
                })
            }
            operation => {
                // Saved or reset settings change what precompiling a game needs and what
                // the library shows about it.
                let stores = matches!(
                    operation,
                    SettingsOperation::Save | SettingsOperation::ResetDefaults
                );
                let handled = match &mut self.settings {
                    Some(session) => session.handle(&self.store, operation, now),
                    None => Err("Reopen Settings and try again.".into()),
                };
                stored = stores && handled.is_ok();
                handled
            }
        };
        let result = result.and_then(|()| {
            let session = self
                .settings
                .as_ref()
                .ok_or("Reopen Settings and try again.")?;
            Ok(session.document(&self.store, now))
        });
        output.deliver(Event::Settings(SettingsEvent::Done { request, result }));
        if stored {
            self.precompile.invalidate();
            self.publish_entries(output);
        }
        Ok(())
    }
    /// Available time zones and network adapters, and the running game.
    fn settings_sources(&self) -> Sources {
        let zones = InstalledCatalog::new(&self.store.data)
            .map_err(|error| error.to_string())
            .and_then(|mut catalog| {
                catalog
                    .refresh(self.loader.keys(), self.options)
                    .map_err(|error| error.to_string())?;
                let content = ContentAccess::new(
                    Arc::new(Mutex::new(catalog)),
                    Arc::new(RwLock::new(self.loader.keys().clone())),
                    self.options,
                );
                timezone_service::location_names(&content).map_err(|error| format!("{error:?}"))
            })
            .map_err(|error| log::warn!(target: LOG, "Couldn't list the time zones: {error}"))
            .ok();
        let adapters = network::adapters()
            .map(|adapters| {
                adapters
                    .into_iter()
                    .map(|adapter| (adapter.name, adapter.id))
                    .collect()
            })
            .map_err(
                |error| log::warn!(target: LOG, "Couldn't list the network adapters: {error:?}"),
            )
            .ok();
        Sources {
            zones,
            adapters,
            running: self.resources.running_game(),
        }
    }
}

/// This computer's clock, in Unix seconds.
fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |time| i64::try_from(time.as_secs()).unwrap_or(i64::MAX))
}
