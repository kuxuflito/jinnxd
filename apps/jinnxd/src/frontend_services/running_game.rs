//! The game a frontend runs, for the pages that change it while it runs:
//! cheats, mods and settings.
use jinnxd_host::frontend::services::SettingsScope;
use jinnxd_runtime::{SessionControl, SessionState};
use serde_json::Value as Json;
use std::{
    collections::BTreeSet,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

pub(crate) struct Game {
    title: u64,
    /// The settings the game runs with.
    pub(crate) scope: SettingsScope,
    pub(crate) control: SessionControl,
    /// The stored values of the settings the game started with.
    pub(crate) launch: Json,
    /// Saved settings reach the game when it restarts. Settings sets it from
    /// the services worker; the launch that holds the game never reads it.
    restart_pending: AtomicBool,
}
impl Game {
    /// Whether saved settings differ from those the game started with and
    /// wait for it to restart.
    pub(crate) fn set_restart_pending(&self, pending: bool) {
        self.restart_pending.store(pending, Ordering::Relaxed);
    }
    pub(crate) fn restart_pending(&self) -> bool {
        self.restart_pending.load(Ordering::Relaxed)
    }
}

/// A frontend's current launch, retained only by that launch's resource lease.
#[derive(Clone, Default)]
pub(crate) struct RunningGame {
    running: Arc<Mutex<Weak<Game>>>,
}

pub(super) struct RunningGameLease {
    _running: Arc<Game>,
}

impl RunningGame {
    pub(super) fn bind(
        &self,
        title: u64,
        scope: SettingsScope,
        control: SessionControl,
        launch: Json,
    ) -> RunningGameLease {
        let running = Arc::new(Game {
            title,
            scope,
            control,
            launch,
            restart_pending: AtomicBool::new(false),
        });
        *self.running.lock().unwrap() = Arc::downgrade(&running);
        RunningGameLease { _running: running }
    }

    /// The game while it runs or is paused.
    pub(crate) fn current(&self) -> Option<Arc<Game>> {
        let running = self.running.lock().unwrap().upgrade()?;
        matches!(
            running.control.state(),
            SessionState::Running | SessionState::Paused
        )
        .then_some(running)
    }

    pub(crate) fn running_title(&self) -> Option<u64> {
        self.current().map(|game| game.title)
    }

    fn game(&self, title: u64) -> Result<Arc<Game>, String> {
        self.running
            .lock()
            .unwrap()
            .upgrade()
            .filter(|running| running.title == title)
            .ok_or_else(|| "The game is no longer running.".into())
    }

    pub(crate) fn apply_cheats(&self, title: u64, enabled: &[String]) -> Result<(), String> {
        if self.game(title)?.control.set_enabled_cheats(enabled) {
            Ok(())
        } else {
            Err("The game is no longer running.".into())
        }
    }
    pub(crate) fn disabled_mod_paths(&self, title: u64) -> Result<BTreeSet<String>, String> {
        self.game(title)?
            .control
            .disabled_mod_paths()
            .ok_or_else(|| "The game is no longer running.".into())
    }
}
