//! What the library shows about a game besides its file, read when the catalog is published.
use super::base_title;
use crate::frontend_services::store::ConfigStore;
use crate::{
    config::Config,
    frontend_services::{
        game_mods::{EnabledMods, EnabledModsReader},
        store::Result,
    },
};
use jinnxd_catalog::{ApplicationMetadata, ApplicationStore, SelectionStore};
use jinnxd_content::GuestTarget;
use jinnxd_host::{
    frontend::services::SettingsScope,
    ui::{Entry, TitleFacts},
};
use std::{collections::BTreeSet, path::Path};

/// Metadata times count 100 ns ticks.
const TICKS_PER_SECOND: i64 = 10_000_000;

/// Reads the facts of the catalog's games.
pub(in crate::frontend_services) struct FactReader<'a> {
    applications: &'a ApplicationStore,
    selections: &'a SelectionStore,
    settings: &'a ConfigStore,
    /// None when the settings that name the mod folders cannot be read.
    mods: Option<EnabledModsReader<'a>>,
    /// Whether the games of each console without settings of their own run docked.
    docked: Vec<(GuestTarget, bool)>,
}
impl<'a> FactReader<'a> {
    pub(in crate::frontend_services) fn new(
        applications: &'a ApplicationStore,
        selections: &'a SelectionStore,
        settings: &'a ConfigStore,
    ) -> Self {
        let mods = EnabledModsReader::new(settings, applications)
            .inspect_err(|error| {
                log::warn!(target: "Application", "Couldn't list enabled mods for the library: {error}");
            })
            .ok();
        let docked = GuestTarget::ALL
            .into_iter()
            .map(|target| (target, docked(settings, SettingsScope::Console(target))))
            .collect();
        Self {
            applications,
            selections,
            settings,
            mods,
            docked,
        }
    }

    /// The games a scan found with their facts; fails when a game's metadata cannot be read.
    pub(in crate::frontend_services) fn with_facts(
        &self,
        entries: impl IntoIterator<Item = Entry>,
    ) -> Result<Vec<Entry>> {
        entries
            .into_iter()
            .map(|mut entry| {
                entry.facts = Box::new(self.read(&entry)?);
                Ok(entry)
            })
            .collect()
    }

    /// The games of a scanned library with their facts. A game whose metadata cannot be read
    /// has none, so that it does not hide the others.
    pub(in crate::frontend_services) fn with_readable_facts(
        &self,
        entries: impl IntoIterator<Item = Entry>,
    ) -> Vec<Entry> {
        entries
            .into_iter()
            .map(|mut entry| {
                entry.facts = Box::new(self.read(&entry).unwrap_or_else(|error| {
                    log::warn!(target: "Application", "Couldn't read what the library shows about a game: {error}");
                    TitleFacts::default()
                }));
                entry
            })
            .collect()
    }

    fn read(&self, entry: &Entry) -> Result<TitleFacts> {
        let metadata = self
            .applications
            .metadata(entry.application_id)
            .map_err(|error| format!("{}: {error}", entry.path.display()))?;
        Ok(self.facts(entry, &metadata))
    }

    fn facts(&self, entry: &Entry, metadata: &ApplicationMetadata) -> TitleFacts {
        let title = base_title(entry.application_id);
        let dlc = self.enabled_dlc(title);
        let EnabledMods { names, cheats } = self
            .mods
            .as_ref()
            .map(|mods| mods.read(entry.application_id, &dlc))
            .unwrap_or_default();
        let custom_settings = self.settings.has_title_settings(entry.application_id);
        TitleFacts {
            favorite: metadata.favorite,
            // Any time played counts as at least a second.
            played_seconds: match metadata.played_ticks {
                ..=0 => 0,
                ticks => (ticks / TICKS_PER_SECOND).max(1) as u64,
            },
            last_played: metadata.last_played_micros(),
            custom_settings,
            docked: if custom_settings {
                docked(self.settings, SettingsScope::of_game(entry))
            } else {
                self.docked
                    .iter()
                    .any(|&(target, docked)| target == entry.target && docked)
            },
            mods: names,
            dlc: dlc.len(),
            cheats,
        }
    }

    /// The enabled DLC of `title` whose files are there. The library scan saves a choice for
    /// every DLC it finds.
    fn enabled_dlc(&self, title: u64) -> Vec<u64> {
        self.selections
            .dlc(title)
            .unwrap_or_else(|error| {
                log::warn!(target: "Application", "Couldn't read the DLC choices of {title:016x}: {error}");
                Default::default()
            })
            .iter()
            .filter(|container| {
                container
                    .path
                    .as_deref()
                    .is_some_and(|path| Path::new(path).exists())
            })
            .filter_map(|container| container.dlc_nca_list.as_ref())
            .flatten()
            .filter(|item| item.is_enabled && base_title(item.title_id) == title)
            .map(|item| item.title_id)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }
}

/// Whether games run docked with the settings of `scope`; settings that cannot be read count
/// as the defaults.
fn docked(settings: &ConfigStore, scope: SettingsScope) -> bool {
    settings
        .effective_scope(scope)
        .unwrap_or_else(|error| {
            log::warn!(target: "Application", "Couldn't read whether games run docked: {error}");
            Config::default()
        })
        .system
        .docked
}
