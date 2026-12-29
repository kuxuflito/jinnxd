//! What stored settings do to the running game: the changes it takes at once
//! are applied to it, and the others wait for it or jinnxd to restart.
use super::schema::{Applies, FIELDS, Field, Live};
use crate::{
    config::Config,
    frontend_services::{
        running_game::{Game, RunningGame},
        store::{ConfigStore, Result, lookup},
    },
};
use jinnxd_host::frontend::services::SettingsScope;
use jinnxd_runtime::SettingChange;
use serde_json::Value as Json;
use std::sync::Arc;

const LOG: &str = "Configuration";

/// The running game, when settings of `scope` reach it.
pub(super) fn reached(running: &RunningGame, scope: SettingsScope) -> Option<Arc<Game>> {
    running.current().filter(|game| reaches(scope, game.scope))
}

/// Whether settings of `scope` lie under the settings of `game`.
fn reaches(scope: SettingsScope, game: SettingsScope) -> bool {
    match scope {
        SettingsScope::AllGames => true,
        SettingsScope::Console(target) => game.target() == Some(target),
        SettingsScope::Game { title, .. } => game.title() == Some(title),
    }
}

/// The running game with the stored values of its settings before a store;
/// none when they cannot be read.
pub(super) struct Before {
    game: Arc<Game>,
    values: Option<Json>,
}
impl Before {
    pub(super) fn read(store: &ConfigStore, game: Arc<Game>) -> Self {
        let values = read(store, game.scope).map(|(_, values)| values);
        Self { game, values }
    }
}

/// What a store needs for all its changes to apply, in increasing order.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Outcome {
    /// Nothing beyond the store.
    #[default]
    Saved,
    /// The next game that starts takes the changes.
    GameStart,
    /// The running game runs with the changes.
    Applied,
    /// The running game takes the changes when it restarts.
    GameRestart,
    JinnxdRestart,
}

/// What a store did to the fields it changed.
#[derive(Default)]
pub(super) struct Stored {
    pub outcome: Outcome,
    /// The labels of changed fields that the running game's own or console
    /// settings set.
    pub kept: Vec<&'static str>,
}

/// Gives the running game of `before` the `changed` fields it takes at once,
/// as `store` now holds them. The store has happened, so a failure here
/// leaves the changes to the game's restart.
pub(super) fn apply<'a>(
    store: &ConfigStore,
    before: Option<Before>,
    changed: impl Iterator<Item = &'a Field>,
) -> Stored {
    let changed: Vec<_> = changed
        .filter_map(|field| Some((field, field.applies?)))
        .collect();
    let Some(before) = before else {
        return without_values(&changed, Outcome::GameStart);
    };
    let after = read(store, before.game.scope);
    let (Some(values), Some((config, after))) = (&before.values, after) else {
        let stored = without_values(&changed, Outcome::GameRestart);
        if stored.outcome == Outcome::GameRestart {
            before.game.set_restart_pending(true);
        }
        return stored;
    };
    let (mut stored, live) = classify(&changed, values, &after, &before.game.launch);
    for change in live {
        if let Err(error) = change.apply(&config, &before.game) {
            log::warn!(target: LOG, "Couldn't apply a setting to the running game: {error}");
            stored.outcome = stored.outcome.max(Outcome::GameRestart);
        }
    }
    let pending =
        stored.outcome == Outcome::GameRestart || differs_from_launch(&after, &before.game);
    before.game.set_restart_pending(pending);
    stored
}

/// What `changed` needs when no running game's values tell more: the fields
/// a game takes as it starts need `game`.
fn without_values(changed: &[(&Field, Applies)], game: Outcome) -> Stored {
    let outcome = changed
        .iter()
        .map(|(_, applies)| match applies {
            Applies::Saved => Outcome::Saved,
            Applies::RunningGame(_) | Applies::GameStart => game,
            Applies::JinnxdStart => Outcome::JinnxdRestart,
        })
        .max()
        .unwrap_or(Outcome::Saved);
    Stored {
        outcome,
        kept: Vec::new(),
    }
}

/// Sorts `changed` by what the running game does with it, from its values
/// `before` and `after` the store and those it started with (`launch`), and
/// returns the changes it takes at once.
fn classify(
    changed: &[(&Field, Applies)],
    before: &Json,
    after: &Json,
    launch: &Json,
) -> (Stored, Vec<Live>) {
    let mut stored = Stored::default();
    let mut live = Vec::new();
    for &(field, applies) in changed {
        let path = field.kind.path();
        let same = |left: &Json, right: &Json| {
            path.map(|path| lookup(left, path)) == path.map(|path| lookup(right, path))
        };
        let outcome = match applies {
            Applies::Saved => Outcome::Saved,
            Applies::JinnxdStart => Outcome::JinnxdRestart,
            // A field without a value path cannot be compared.
            Applies::RunningGame(_) | Applies::GameStart if path.is_none() => Outcome::GameRestart,
            Applies::RunningGame(_) | Applies::GameStart if same(before, after) => {
                stored.kept.push(field.label);
                Outcome::Saved
            }
            Applies::RunningGame(change) => {
                if !live.contains(&change) {
                    live.push(change);
                }
                Outcome::Applied
            }
            // The game already runs with the value it started with.
            Applies::GameStart if same(launch, after) => Outcome::Applied,
            Applies::GameStart => Outcome::GameRestart,
        };
        stored.outcome = stored.outcome.max(outcome);
    }
    (stored, live)
}

/// Whether `after` holds a value other than the one the running `game`
/// started with for a setting it takes only when it restarts.
fn differs_from_launch(after: &Json, game: &Game) -> bool {
    FIELDS
        .iter()
        .filter(|field| matches!(field.applies, Some(Applies::GameStart)))
        .filter_map(|field| field.kind.path())
        .any(|path| lookup(&game.launch, path) != lookup(after, path))
}

impl Live {
    /// Gives the running `game` the value `config` holds.
    fn apply(self, config: &Config, game: &Game) -> Result<()> {
        let change = match self {
            Self::Volume => SettingChange::Volume(config.audio.volume),
            Self::ResolutionScale => {
                SettingChange::ResolutionScale(config.graphics.resolution_scale)
            }
            Self::Vsync => SettingChange::Vsync {
                mode: config.system.vsync.native(),
                host_vsync: config.host_options().vsync,
            },
            Self::CustomRefreshRate => {
                SettingChange::CustomRefreshRate(config.system.custom_refresh_rate)
            }
            Self::Presentation => {
                game.control
                    .guest_control()
                    .set_settings(config.presentation.native_settings());
                return Ok(());
            }
            Self::StatusBar => {
                game.control
                    .guest_control()
                    .set_status_bar(config.window.status_bar_choice());
                return Ok(());
            }
        };
        game.control.apply_setting(change)
    }
}

/// The settings a game of `scope` runs with, also as their stored values;
/// none, logged, when they cannot be read.
fn read(store: &ConfigStore, scope: SettingsScope) -> Option<(Config, Json)> {
    let read = || -> Result<(Config, Json)> {
        let config = store.effective_scope(scope)?;
        let values = serde_json::to_value(&config).map_err(|error| error.to_string())?;
        Ok((config, values))
    };
    read()
        .inspect_err(|error| {
            log::warn!(target: LOG, "Couldn't read the running game's settings: {error}");
        })
        .ok()
}
