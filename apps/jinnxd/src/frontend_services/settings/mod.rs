//! The Settings draft on the worker, behind the Settings screen: each
//! request edits the draft and is answered with the whole document. The clock
//! is staged as a date and stored when saved: as the fixed start when Fixed
//! start time is on, otherwise as an offset from this computer's clock.
use super::{
    running_game::RunningGame,
    store::{ConfigStore, Draft, Result, lookup},
};
use crate::config::{FIXED_START_TIME, TIME_OFFSET};
use jinnxd_host::frontend::services::{
    ClockParts, SettingValue, SettingsDocument, SettingsOperation, SettingsScope,
};
use running::Outcome;
pub(in crate::frontend_services) use schema::shown as shown_setting;
use schema::{Catalogs, Context, FIELDS, field};
use serde_json::Value as Json;

mod clock;
mod running;
mod schema;
#[cfg(test)]
mod tests;

pub(super) const GPU_PATH: &str = "graphics.gpu_path";
pub(super) const STATUS_BAR: &str = "window.status_bar";
pub(super) const STATUS_BAR_FULLSCREEN: &str = "window.status_bar_fullscreen";

const APPLIES: &str = "Each setting shows when a saved change applies.";
const DISCARDED: &str = "Changes discarded.";
const USING_ALL_GAMES: &str = "Using All games settings.";
const NOT_AVAILABLE: &str = "This setting is not available.";
const NO_ADAPTERS: &str = " Couldn't list network adapters.";
const NO_ZONES: &str = " Time zones are unavailable.";
const ONLINE: &str = "ldn_ryu";

/// Available time zones and network adapters for the settings session, and
/// the running game its stored changes reach.
pub(super) struct Sources {
    /// `None` when the time zones could not be listed.
    pub zones: Option<Vec<String>>,
    /// `None` when the adapters could not be listed.
    pub adapters: Option<Vec<(String, String)>>,
    pub running: RunningGame,
}

pub(super) struct Session {
    draft: Draft,
    /// The values the change count compares with: as opened, saved or discarded.
    original: Json,
    /// The date and time Set clock staged, as Unix seconds.
    clock_target: Option<i64>,
    catalogs: Catalogs,
    /// The line under the categories, besides the lists that could not be read.
    notice: String,
    missing: String,
    running: RunningGame,
}
impl Session {
    pub(super) fn open(
        store: &ConfigStore,
        scope: SettingsScope,
        sources: Sources,
    ) -> Result<Self> {
        let draft = store.begin_scope(scope)?;
        let mut missing = String::new();
        if sources.adapters.is_none() {
            missing.push_str(NO_ADAPTERS);
        }
        if sources.zones.is_none() {
            missing.push_str(NO_ZONES);
        }
        let mut zones = sources.zones.unwrap_or_else(|| vec!["UTC".into()]);
        zones.retain(|zone| !zone.trim().is_empty());
        zones.sort();
        zones.dedup();
        let mut adapters = sources.adapters.unwrap_or_default();
        adapters.retain(|(_, id)| !id.is_empty() && id != "0");
        adapters.sort_by(|left, right| left.1.cmp(&right.1));
        adapters.dedup_by(|later, earlier| later.1 == earlier.1);
        adapters.sort();
        // Adapters that share a name are told apart by their ID.
        let named: Vec<String> = adapters.iter().map(|(name, _)| name.clone()).collect();
        for (name, id) in &mut adapters {
            if named.iter().filter(|other| *other == name).count() > 1 {
                *name = format!("{name} · {id}");
            }
        }
        Ok(Self {
            original: draft.values.clone(),
            draft,
            clock_target: None,
            catalogs: Catalogs { zones, adapters },
            notice: APPLIES.into(),
            missing,
            running: sources.running,
        })
    }
    fn context(&self, now: i64) -> Context<'_> {
        Context {
            catalogs: &self.catalogs,
            scope: self.draft.scope,
            clock_target: self.clock_target,
            now,
        }
    }

    /// Applies `operation` at `now` (Unix seconds); a failed one changes
    /// nothing. Stored changes reach the running game.
    pub(super) fn handle(
        &mut self,
        store: &ConfigStore,
        operation: SettingsOperation,
        now: i64,
    ) -> Result<()> {
        self.notice = APPLIES.into();
        match operation {
            SettingsOperation::Open(_) => Ok(()),
            SettingsOperation::Set { key, value } => self.set(store, key, &value, now),
            SettingsOperation::Generate(key) => {
                let field = field(key).ok_or(NOT_AVAILABLE)?;
                let value = field.generate()?;
                self.store(store, field, value, now)
            }
            SettingsOperation::SetClock(parts) => self.set_clock(parts),
            SettingsOperation::Save => self.save(store, now),
            SettingsOperation::Discard => {
                self.draft = store.begin_scope(self.draft.scope)?;
                self.restart(DISCARDED.into());
                Ok(())
            }
            SettingsOperation::ResetDefaults => {
                let before = self.before(store);
                let reset = store.reset(&self.draft)?;
                let stored = self.apply_to_running_game(store, before, &reset.values, now);
                self.draft = reset;
                let using = match self.draft.scope {
                    SettingsScope::Game { target, .. } => format!("Using {target} defaults."),
                    SettingsScope::AllGames | SettingsScope::Console(_) => USING_ALL_GAMES.into(),
                };
                self.restart(format!("{using}{}", stored_notice(&stored)));
                Ok(())
            }
        }
    }
    fn set(
        &mut self,
        store: &ConfigStore,
        key: &str,
        value: &SettingValue,
        now: i64,
    ) -> Result<()> {
        let field = field(key).ok_or(NOT_AVAILABLE)?;
        match field.parse(value, &self.context(now))? {
            Some(value) => self.store(store, field, value, now),
            None => Ok(()),
        }
    }
    fn store(
        &mut self,
        store: &ConfigStore,
        field: &schema::Field,
        value: Json,
        now: i64,
    ) -> Result<()> {
        let path = field.kind.path().ok_or(NOT_AVAILABLE)?;
        let value = field.stored(value, &self.draft.values, &self.context(now));
        store.edit(&mut self.draft, path, value)
    }
    fn set_clock(&mut self, parts: ClockParts) -> Result<()> {
        if self.draft.scope != SettingsScope::AllGames {
            return Err("Change the clock in All games.".into());
        }
        if !clock::editable(&self.draft.values) {
            return Err("Turn off Use system time to edit.".into());
        }
        self.clock_target = Some(clock::target(parts)?);
        Ok(())
    }
    /// Stores the staged date as the fixed start or an offset from now, then
    /// the draft.
    fn save(&mut self, store: &ConfigStore, now: i64) -> Result<()> {
        let online =
            lookup(&self.draft.values, "network.multiplayer").is_some_and(|mode| mode == ONLINE);
        let server = lookup(&self.draft.values, "network.server").and_then(Json::as_str);
        // Only a change to the mode or the server is checked.
        let changed = ["network.multiplayer", "network.server"]
            .iter()
            .any(|key| self.draft.changes.contains_key(*key));
        if changed && online && server.is_none_or(str::is_empty) {
            return Err("Set a RyuLDN server first.".into());
        }
        let offset = lookup(&self.draft.values, TIME_OFFSET).cloned();
        let fixed = lookup(&self.draft.values, FIXED_START_TIME).cloned();
        if let Some(target) = self.clock_target {
            if clock::fixed_start(&self.draft.values) != clock::FixedStart::Off {
                store.edit(
                    &mut self.draft,
                    FIXED_START_TIME,
                    clock::fixed_value(target),
                )?;
            } else if !clock::follows_host(&self.draft.values) {
                let offset = target
                    .checked_sub(now)
                    .ok_or("Enter a valid date and time, with a year from 1 to 9999.")?;
                store.edit(&mut self.draft, TIME_OFFSET, offset.into())?;
            }
        }
        let before = self.before(store);
        match store.try_commit(&self.draft) {
            Ok(saved) => {
                let stored = self.apply_to_running_game(store, before, &saved.values, now);
                self.draft = saved;
                self.restart(format!("Saved.{}", stored_notice(&stored)));
                Ok(())
            }
            Err(error) => {
                // The staged date stays staged, not stored, for another try.
                if let Some(offset) = offset {
                    store.edit(&mut self.draft, TIME_OFFSET, offset)?;
                }
                if let Some(fixed) = fixed {
                    store.edit(&mut self.draft, FIXED_START_TIME, fixed)?;
                }
                Err(error.into())
            }
        }
    }
    /// The running game these settings reach, with the settings it runs with.
    fn before(&self, store: &ConfigStore) -> Option<running::Before> {
        running::reached(&self.running, self.draft.scope)
            .map(|game| running::Before::read(store, game))
    }
    /// Applies to the running game what changed from the values as opened
    /// to the `stored` ones.
    fn apply_to_running_game(
        &self,
        store: &ConfigStore,
        before: Option<running::Before>,
        stored: &Json,
        now: i64,
    ) -> running::Stored {
        let context = Context {
            clock_target: None,
            ..self.context(now)
        };
        let changed = self.listed().filter(|field| {
            field.describe(&self.original, &context).value != field.describe(stored, &context).value
        });
        running::apply(store, before, changed)
    }
    fn restart(&mut self, notice: String) {
        self.original = self.draft.values.clone();
        self.clock_target = None;
        self.notice = notice;
    }

    /// The fields the scope lists, in order.
    fn listed(&self) -> impl Iterator<Item = &'static schema::Field> + use<> {
        let scope = self.draft.scope;
        FIELDS.iter().filter(move |field| field.listed_for(scope))
    }
    /// The settings as the screen shows them at `now`.
    pub(super) fn document(&self, store: &ConfigStore, now: i64) -> SettingsDocument {
        let context = self.context(now);
        let fields: Vec<_> = self
            .listed()
            .map(|field| field.describe(&self.draft.values, &context))
            .collect();
        let before = Context {
            clock_target: None,
            ..self.context(now)
        };
        let changes = self
            .listed()
            .zip(&fields)
            .filter(|(field, shown)| field.describe(&self.original, &before).value != shown.value)
            .count();
        let game = running::reached(&self.running, self.draft.scope);
        SettingsDocument {
            has_override: store.has_own_settings(&self.draft),
            custom_consoles: match self.draft.scope {
                SettingsScope::AllGames => self.draft.custom_consoles.clone(),
                SettingsScope::Console(_) | SettingsScope::Game { .. } => Vec::new(),
            },
            changes,
            game_running: game.is_some(),
            restart_game: game.is_some_and(|game| game.restart_pending()),
            fields,
            notice: format!("{}{}", self.notice, self.missing),
        }
    }
}

/// What the stored changes need, after "Saved." or the reset's notice.
fn stored_notice(stored: &running::Stored) -> String {
    let mut notice = match stored.outcome {
        Outcome::Saved => "",
        Outcome::GameStart => " Changes apply when a game starts.",
        Outcome::Applied => " Applied to the running game.",
        Outcome::GameRestart => " Restart the game to apply all changes.",
        Outcome::JinnxdRestart => " Restart jinnxd to apply all changes.",
    }
    .to_owned();
    if !stored.kept.is_empty() {
        notice.push_str(" The running game keeps its own or its console's value of ");
        notice.push_str(&stored.kept.join(", "));
        notice.push('.');
    }
    notice
}
