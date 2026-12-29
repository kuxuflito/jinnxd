//! The repository's mods in the Mods menu: the view by category, and enabling a mod or variant
//! with the rules of its category, its variants and its conflicts.
use super::{
    GameMods, RepositoryIndex, RepositoryState, RepositoryView, SAVE_FAILED, find_title,
    installing::InstalledFolder,
    repository::{Listing, Mod},
};
use crate::frontend_services::{
    settings::shown_setting,
    store::{ConfigStore, Result, lookup},
};
use jinnxd_catalog::ModSelection;
use jinnxd_host::frontend::services::{
    ModOption, RepositoryCategory, RepositoryMod, SettingsOffer, SettingsScope, SuggestedSetting,
};
use serde_json::Value as Json;
use std::{
    collections::{BTreeSet, HashMap},
    path::PathBuf,
};

/// The settings an enabled mod suggests, as setting paths and values.
pub(super) struct Offer {
    mod_name: String,
    values: Vec<(String, Json)>,
    view: SettingsOffer,
}

impl GameMods {
    /// The index the menu shows.
    pub(super) fn listing(&self) -> Result<Listing> {
        match &self.index {
            RepositoryIndex::Read(listing) => Ok(listing.clone()),
            RepositoryIndex::Off => Err("The mod repository is off.".into()),
            RepositoryIndex::Unreadable(error) => Err(error.clone()),
        }
    }

    /// Whether the repository's `entry` is for this game and its installed build.
    pub(super) fn fits(&self, entry: &Mod) -> bool {
        entry.application() == Some(self.title)
            && self
                .build_id
                .as_deref()
                .is_some_and(|build| entry.fits(build))
    }

    /// The game's folder in the mods directory, where repository mods are installed.
    pub(super) fn repository_title(&self) -> PathBuf {
        find_title(&self.roots[1], self.title)
            .ok()
            .flatten()
            .unwrap_or_else(|| self.roots[1].join(format!("contents/{:016x}", self.title)))
    }

    /// The repository's mods that fit the game, in index order.
    fn fitting(&self) -> Vec<&Mod> {
        match &self.index {
            RepositoryIndex::Read(listing) => listing
                .index
                .mods
                .iter()
                .filter(|entry| self.fits(entry))
                .collect(),
            RepositoryIndex::Off | RepositoryIndex::Unreadable(_) => Vec::new(),
        }
    }

    /// The keys of the installed folders of mods the menu lists by category; the other
    /// installed repository folders are listed with the mods added by hand.
    pub(super) fn listed_keys(&self) -> BTreeSet<String> {
        let fitting = self.fitting();
        self.installed
            .iter()
            .filter(|folder| {
                fitting
                    .iter()
                    .any(|entry| entry.id == folder.installed.mod_id)
            })
            .map(InstalledFolder::key)
            .collect()
    }

    /// The repository's mods by category, with each folder's state from `enabled`, the
    /// `mods.json` choices; a folder without one is enabled.
    pub(super) fn repository_view(&self, enabled: &HashMap<String, bool>) -> RepositoryView {
        let state = match &self.index {
            RepositoryIndex::Off => RepositoryState::Off,
            RepositoryIndex::Read(listing) if listing.out_of_date => RepositoryState::OutOfDate,
            RepositoryIndex::Read(_) => RepositoryState::Current,
            RepositoryIndex::Unreadable(error) => RepositoryState::Unavailable(error.clone()),
        };
        let mut view = RepositoryView {
            state,
            settings_offer: self.offer.as_ref().map(|offer| offer.view.clone()),
            ..RepositoryView::default()
        };
        let RepositoryIndex::Read(listing) = &self.index else {
            return view;
        };
        let fitting = self.fitting();
        for category in &listing.index.categories {
            let mods: Vec<_> = fitting
                .iter()
                .filter(|entry| entry.category == category.id)
                .map(|entry| self.row(&fitting, entry, enabled))
                .collect();
            if !mods.is_empty() {
                view.categories.push(RepositoryCategory {
                    name: category.name.clone(),
                    exclusive: category.exclusive,
                    mods,
                });
            }
        }
        view.other_versions = self
            .game_mods(listing)
            .filter(|entry| !self.fits(entry))
            .map(|entry| {
                let versions: Vec<_> = entry
                    .games
                    .iter()
                    .map(|game| game.version.as_str())
                    .collect();
                format!("{} (for {})", entry.name, versions.join(", "))
            })
            .collect();
        view
    }

    /// The view of `entry`, one of the `fitting` mods.
    fn row(&self, fitting: &[&Mod], entry: &Mod, enabled: &HashMap<String, bool>) -> RepositoryMod {
        let folders: Vec<_> = self.folders_of(&entry.id).collect();
        let options = entry
            .folders()
            .into_iter()
            .map(|(variant, folder)| {
                let name = variant
                    .and_then(|id| entry.variants.iter().find(|known| known.id == id))
                    .map_or_else(|| entry.name.clone(), |known| known.name.clone());
                let enabled = folders
                    .iter()
                    .find(|installed| {
                        installed
                            .path
                            .file_name()
                            .is_some_and(|name| *name == *folder)
                    })
                    .is_some_and(|installed| {
                        enabled.get(&installed.key()).copied().unwrap_or(true)
                    });
                ModOption {
                    variant: variant.map(str::to_owned),
                    name,
                    enabled,
                }
            })
            .collect();
        RepositoryMod {
            id: entry.id.clone(),
            name: entry.name.clone(),
            summary: entry.summary.clone(),
            authors: entry.authors.join(", "),
            licence: entry.licence.clone(),
            version: entry.version.clone(),
            installed: folders
                .first()
                .map(|folder| folder.installed.version.clone()),
            host_driver_only: entry
                .files
                .iter()
                .any(|file| file.path.starts_with("shaders/")),
            conflicts: fitting
                .iter()
                .filter(|other| other.id != entry.id && entry.conflicts_with(other))
                .map(|other| other.name.clone())
                .collect(),
            options,
        }
    }

    fn folders_of<'a>(&'a self, id: &'a str) -> impl Iterator<Item = &'a InstalledFolder> {
        self.installed
            .iter()
            .filter(move |folder| folder.installed.mod_id == id)
    }

    /// Enables the repository mod `id`, or its `variant`, installing it first when it is not
    /// installed. The mod's other variants, the other mods of an exclusive category and the
    /// mods it conflicts with are disabled. A mod that suggests settings leaves an offer.
    pub(in crate::frontend_services) fn select(
        &mut self,
        id: &str,
        variant: Option<&str>,
        running: bool,
        store: &ConfigStore,
    ) -> Result<()> {
        let listing = self.listing()?;
        let entry = listing
            .index
            .mods
            .iter()
            .find(|entry| entry.id == id && self.fits(entry))
            .ok_or(SAVE_FAILED)?
            .clone();
        if variant.is_some_and(|variant| !entry.variants.iter().any(|known| known.id == variant))
            || (variant.is_none() && !entry.variants.is_empty())
        {
            return Err(SAVE_FAILED.into());
        }
        let folder = entry.folder(variant);
        let needs_install = !self
            .folders_of(id)
            .any(|installed| installed.path.ends_with(&folder))
            || self
                .folders_of(id)
                .any(|installed| installed.installed.version != entry.version);
        // A mod whose SD card files are missing is still enabled; the message follows.
        let installed = if needs_install {
            self.install_mod(id, running)?
        } else {
            Ok(())
        };
        let disabled = self.disabled_by(&listing, &entry);
        self.set_folders(|installed| {
            let mod_id = &installed.installed.mod_id;
            if *mod_id == entry.id {
                Some(installed.path.ends_with(&folder))
            } else {
                disabled.contains(mod_id).then_some(false)
            }
        })?;
        self.offer = self.offer_for(&entry, variant, store);
        self.refresh()?;
        installed.map_err(|missing| missing.0)
    }

    /// The ids of this game's repository mods that enabling `entry` disables: the other mods of
    /// its category when the category is exclusive, and the mods it conflicts with.
    fn disabled_by(&self, listing: &Listing, entry: &Mod) -> Vec<String> {
        let exclusive = listing
            .index
            .categories
            .iter()
            .any(|category| category.id == entry.category && category.exclusive);
        self.game_mods(listing)
            .filter(|other| {
                other.id != entry.id
                    && ((exclusive && other.category == entry.category)
                        || entry.conflicts_with(other))
            })
            .map(|other| other.id.clone())
            .collect()
    }

    /// The repository's mods for this game, whatever its version.
    fn game_mods<'a>(&self, listing: &'a Listing) -> impl Iterator<Item = &'a Mod> {
        let title = self.title;
        listing
            .index
            .mods
            .iter()
            .filter(move |entry| entry.application() == Some(title))
    }

    /// Disables every folder of the repository mod `id`.
    pub(in crate::frontend_services) fn deselect(&mut self, id: &str) -> Result<()> {
        self.set_folders(|installed| (installed.installed.mod_id == id).then_some(false))?;
        self.refresh()
    }

    /// Writes the `mods.json` choice `choose` gives each installed repository folder; a folder
    /// it gives none keeps its choice, and every folder gets an entry.
    fn set_folders(&mut self, choose: impl Fn(&InstalledFolder) -> Option<bool>) -> Result<()> {
        self.refresh()?;
        let mut entries = self.mod_selections()?;
        for folder in &self.installed {
            let key = folder.key();
            let position = entries.iter().position(|entry| entry.path == key);
            let current = position.is_none_or(|at| entries[at].enabled);
            let enabled = choose(folder).unwrap_or(current);
            match position {
                Some(at) => entries[at].enabled = enabled,
                None => entries.push(ModSelection {
                    name: folder
                        .path
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned()),
                    path: key,
                    enabled,
                }),
            }
        }
        self.save_selections(&entries)
    }

    /// The offer of the settings `entry` and its `variant` suggest that differ from the game's;
    /// the variant's value wins on a setting both suggest.
    fn offer_for(&self, entry: &Mod, variant: Option<&str>, store: &ConfigStore) -> Option<Offer> {
        let mut suggested = setting_paths(&entry.settings);
        if let Some(chosen) = entry
            .variants
            .iter()
            .find(|known| Some(known.id.as_str()) == variant)
        {
            for (path, value) in setting_paths(&chosen.settings) {
                suggested.retain(|(known, _)| *known != path);
                suggested.push((path, value));
            }
        }
        if suggested.is_empty() {
            return None;
        }
        suggested.sort_by(|a, b| a.0.cmp(&b.0));
        let scope = SettingsScope::Game {
            title: self.title,
            target: self.target,
        };
        let current = store
            .effective_scope(scope)
            .ok()
            .and_then(|config| serde_json::to_value(config).ok())?;
        let mut values = Vec::new();
        let mut changes = Vec::new();
        for (path, value) in suggested {
            let Some(now) = lookup(&current, &path) else {
                log::warn!(target: "Application", "Mod '{}' suggests setting {path}, which this version doesn't have", entry.id);
                continue;
            };
            if *now == value {
                continue;
            }
            let (label, suggested) = shown_setting(&path, &value).map_or_else(
                || (path.clone(), value.to_string()),
                |(label, text)| (label.to_owned(), text),
            );
            let current =
                shown_setting(&path, now).map_or_else(|| now.to_string(), |(_, text)| text);
            changes.push(SuggestedSetting {
                label,
                current,
                suggested,
            });
            values.push((path, value));
        }
        (!values.is_empty()).then(|| Offer {
            mod_name: entry.name.clone(),
            view: SettingsOffer {
                mod_name: entry.name.clone(),
                changes,
            },
            values,
        })
    }

    /// Writes the offered settings to the game's settings when `accept`; the offer ends either
    /// way.
    pub(in crate::frontend_services) fn answer_offer(
        &mut self,
        accept: bool,
        store: &ConfigStore,
    ) -> Result<()> {
        let offer = self.offer.take().ok_or(SAVE_FAILED)?;
        let result = if accept {
            (|| {
                let mut draft = store.begin_scope(SettingsScope::Game {
                    title: self.title,
                    target: self.target,
                })?;
                for (path, value) in &offer.values {
                    store.edit(&mut draft, path, value.clone())?;
                }
                store.commit(&draft).map(drop)
            })()
            .map_err(|error| {
                log::warn!(target: "Application", "Couldn't apply the settings of {}: {error}", offer.mod_name);
                format!("Couldn't apply the settings of {}.", offer.mod_name)
            })
        } else {
            Ok(())
        };
        self.refresh()?;
        result
    }
}

/// The dotted setting paths and values in `settings`, a settings file's layout.
fn setting_paths(settings: &serde_json::Map<String, Json>) -> Vec<(String, Json)> {
    let mut paths = Vec::new();
    let mut pending: Vec<(String, &serde_json::Map<String, Json>)> =
        vec![(String::new(), settings)];
    while let Some((prefix, map)) = pending.pop() {
        for (key, value) in map {
            let path = if prefix.is_empty() {
                key.clone()
            } else {
                format!("{prefix}.{key}")
            };
            match value {
                Json::Object(inner) => pending.push((path, inner)),
                other => paths.push((path, other.clone())),
            }
        }
    }
    paths.sort_by(|a, b| a.0.cmp(&b.0));
    paths
}
