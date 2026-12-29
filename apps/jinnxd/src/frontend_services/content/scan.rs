use super::{ContentFound, Result, base_title, canonical, contains_dlc, save_dlc_choice};
use jinnxd_catalog::{
    AddOnContentChoice, ContentLoader, DlcContainer, LaunchOptions, TitleUpdates, UpdateKind,
};
use jinnxd_host::ui::Entry;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

#[derive(Clone, serde::Deserialize, serde::Serialize)]
struct Package {
    updates: BTreeMap<u64, u32>,
    dlc: Vec<AddOnContentChoice>,
}

#[derive(Clone, Default, serde::Deserialize, serde::Serialize)]
#[serde(transparent)]
pub(in crate::frontend_services) struct Packages(BTreeMap<String, Package>);
struct Choices {
    updates: TitleUpdates,
    dlc: Vec<DlcContainer>,
}
struct Pending {
    title: u64,
    before: Choices,
    after: Choices,
    found: ContentFound,
}
/// An update file a scan adds to a title's known updates.
struct AddedUpdate {
    path: String,
    version: u32,
}

fn inspect(loader: &mut ContentLoader, path: &Path, options: LaunchOptions) -> Option<Package> {
    let updates = loader.inspect_updates(path, options).ok()?;
    let dlc = loader.inspect_add_on_content(path, options).ok()?;
    let mut versions: BTreeMap<u64, u32> = BTreeMap::new();
    for update in updates {
        versions
            .entry(base_title(update.metadata.application_id))
            .and_modify(|v| *v = (*v).max(update.metadata.version))
            .or_insert(update.metadata.version);
    }
    Some(Package {
        updates: versions,
        dlc,
    })
}
fn cancelled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        Err("Scan cancelled.".into())
    } else {
        Ok(())
    }
}
fn gone(path: &str) -> bool {
    let path = Path::new(path);
    !path.exists() && path.parent().is_some_and(Path::is_dir)
}

fn discover(
    loader: &mut ContentLoader,
    options: LaunchOptions,
    scanned: &BTreeSet<String>,
    unchanged: &BTreeSet<String>,
    retained: &Packages,
    cancel: &AtomicBool,
) -> Result<BTreeMap<String, Package>> {
    let mut packages = BTreeMap::new();
    for path in scanned {
        cancelled(cancel)?;
        let cached = unchanged
            .contains(path)
            .then_some(retained.0.get(path))
            .flatten()
            .cloned();
        if let Some(package) = cached.or_else(|| inspect(loader, Path::new(path), options)) {
            packages.insert(path.clone(), package);
        }
    }
    Ok(packages)
}

fn read_choices(loader: &ContentLoader, title: u64) -> Option<Choices> {
    match (
        loader.selections().updates(title),
        loader.selections().dlc(title),
    ) {
        (Ok(updates), Ok(dlc)) => Some(Choices { updates, dlc }),
        _ => {
            log::warn!(target: "Application", "Couldn't read saved updates and DLC for {title:016x}.");
            None
        }
    }
}

fn inspect_saved_updates(
    loader: &mut ContentLoader,
    options: LaunchOptions,
    updates: &TitleUpdates,
    scanned: &BTreeSet<String>,
    packages: &mut BTreeMap<String, Package>,
) {
    // Saved files outside the scanned folders contribute to the newest-known threshold.
    for path in &updates.paths {
        if !packages.contains_key(path)
            && !scanned.contains(path)
            && Path::new(path).is_file()
            && let Some(package) = inspect(loader, Path::new(path), options)
        {
            packages.insert(path.clone(), package);
        }
    }
}

fn prune(
    choices: &mut Choices,
    title: u64,
    scanned: &BTreeSet<String>,
    packages: &BTreeMap<String, Package>,
) {
    let outdated = |path: &str| {
        let retitled = scanned.contains(path)
            && packages
                .get(path)
                .is_some_and(|package| !package.updates.contains_key(&title));
        gone(path) || retitled
    };
    choices.updates.paths.retain(|path| !outdated(path));
    for kind in UpdateKind::ALL {
        if choices.updates.selected(kind).is_some_and(outdated) {
            choices.updates.select_no_update(kind);
        }
    }
    choices
        .dlc
        .retain(|container| container.path.as_deref().is_none_or(|path| !gone(path)));
    for container in &mut choices.dlc {
        if let Some(path) = &container.path
            && scanned.contains(path)
            && let Some(package) = packages.get(path)
            && let Some(items) = &mut container.dlc_nca_list
        {
            items.retain(|item| {
                package.dlc.iter().any(|dlc| {
                    dlc.title_id == item.title_id && Some(&dlc.nca_path) == item.path.as_ref()
                })
            });
        }
    }
    choices.dlc.retain(|container| {
        container
            .dlc_nca_list
            .as_ref()
            .is_none_or(|items| !items.is_empty())
    });
}

fn register_packages(
    choices: &mut Choices,
    title: u64,
    scanned: &BTreeSet<String>,
    packages: &BTreeMap<String, Package>,
) -> (Vec<AddedUpdate>, usize) {
    let mut added = Vec::new();
    let mut added_dlc = 0;
    for path in scanned {
        let Some(package) = packages.get(path) else {
            continue;
        };
        if let Some(&version) = package.updates.get(&title)
            && !choices.updates.paths.contains(path)
        {
            choices.updates.paths.push(path.clone());
            added.push(AddedUpdate {
                path: path.clone(),
                version,
            });
        }
        for item in package
            .dlc
            .iter()
            .filter(|item| base_title(item.title_id) == title)
        {
            if !contains_dlc(&choices.dlc, path, &item.nca_path, item.title_id) {
                save_dlc_choice(&mut choices.dlc, path, &item.nca_path, item.title_id, true);
                added_dlc += 1;
            }
        }
    }
    (added, added_dlc)
}

/// The newest added update of `kind`, when it is newer than every update of that kind known
/// before and the selected one is not on unmounted storage.
fn update_to_select<'a>(
    added: &'a [AddedUpdate],
    before: &TitleUpdates,
    title: u64,
    packages: &BTreeMap<String, Package>,
    kind: UpdateKind,
) -> Option<&'a AddedUpdate> {
    let selection_away = before
        .selected(kind)
        .is_some_and(|path| !path.is_empty() && !Path::new(path).exists() && !gone(path));
    if selection_away {
        return None;
    }
    let of_kind = |path: &str| UpdateKind::of(Path::new(path)) == kind;
    let newest_known = before
        .paths
        .iter()
        .filter(|path| of_kind(path))
        .filter_map(|path| packages.get(path)?.updates.get(&title))
        .max();
    added
        .iter()
        .filter(|update| of_kind(&update.path))
        // The first path of several with the same version is selected.
        .rev()
        .max_by_key(|update| update.version)
        .filter(|update| newest_known.is_none_or(|known| update.version > *known))
}

fn stage_title(
    loader: &mut ContentLoader,
    options: LaunchOptions,
    title: u64,
    scanned: &BTreeSet<String>,
    packages: &mut BTreeMap<String, Package>,
) -> Option<Pending> {
    let before = read_choices(loader, title)?;
    inspect_saved_updates(loader, options, &before.updates, scanned, packages);
    let mut after = Choices {
        updates: before.updates.clone(),
        dlc: before.dlc.clone(),
    };
    prune(&mut after, title, scanned, packages);
    let (added, added_dlc) = register_packages(&mut after, title, scanned, packages);
    for kind in UpdateKind::ALL {
        if let Some(update) = update_to_select(&added, &before.updates, title, packages, kind) {
            after.updates.select(update.path.clone());
        }
    }
    Some(Pending {
        title,
        before,
        after,
        found: ContentFound {
            updates: added.len(),
            dlc: added_dlc,
        },
    })
}

pub(in crate::frontend_services) struct Discovery {
    pending: Vec<Pending>,
    pub(in crate::frontend_services) recognized: BTreeSet<String>,
    pub(in crate::frontend_services) packages: Packages,
}

impl Discovery {
    pub(in crate::frontend_services) fn register(
        self,
        loader: &ContentLoader,
    ) -> Result<(ContentFound, BTreeSet<u64>)> {
        let mut found = ContentFound::default();
        let mut changed = BTreeSet::new();
        for change in self.pending {
            let Some(current) = read_choices(loader, change.title) else {
                continue;
            };
            if change.before.updates == current.updates && change.after.updates != current.updates {
                loader
                    .selections()
                    .save_updates(change.title, &change.after.updates)
                    .map_err(|error| {
                        format!(
                            "Couldn't save updates for {:016x} at {}: {error}",
                            change.title,
                            loader.selections().updates_path(change.title).display()
                        )
                    })?;
                found.updates += change.found.updates;
                if !change.after.updates.same_selection(&current.updates) {
                    changed.insert(change.title);
                }
            }
            if change.before.dlc == current.dlc && change.after.dlc != current.dlc {
                loader
                    .selections()
                    .save_dlc(change.title, &change.after.dlc)
                    .map_err(|error| {
                        format!(
                            "Couldn't save DLC for {:016x} at {}: {error}",
                            change.title,
                            loader.selections().dlc_path(change.title).display()
                        )
                    })?;
                found.dlc += change.found.dlc;
            }
        }
        Ok((found, changed))
    }
}

/// Discovers each package once across the library and stages its content.
/// Failed package reads preserve choices; missing files in mounted folders leave the lists.
pub(in crate::frontend_services) fn scan(
    loader: &mut ContentLoader,
    options: LaunchOptions,
    paths: &[PathBuf],
    entries: &[Entry],
    unchanged: &BTreeSet<PathBuf>,
    retained: &Packages,
    cancel: &AtomicBool,
) -> Result<Discovery> {
    let titles = entries
        .iter()
        .map(|entry| base_title(entry.application_id))
        .collect::<BTreeSet<_>>();
    let mut scanned = BTreeSet::new();
    let mut reusable = BTreeSet::new();
    for path in paths {
        let path_key = canonical(path);
        if unchanged.contains(path) {
            reusable.insert(path_key.clone());
        }
        scanned.insert(path_key);
    }
    let mut packages = discover(loader, options, &scanned, &reusable, retained, cancel)?;
    let recognized = packages
        .iter()
        .filter(|(_, package)| {
            package.updates.keys().any(|title| titles.contains(title))
                || package
                    .dlc
                    .iter()
                    .any(|dlc| titles.contains(&base_title(dlc.title_id)))
        })
        .map(|(path, _)| path.clone())
        .collect();
    let mut pending = Vec::new();
    for title in titles {
        cancelled(cancel)?;
        if let Some(change) = stage_title(loader, options, title, &scanned, &mut packages) {
            pending.push(change);
        }
    }
    // Cancellation is observed before any content selection is saved.
    cancelled(cancel)?;
    packages.retain(|path, _| scanned.contains(path));
    Ok(Discovery {
        pending,
        recognized,
        packages: Packages(packages),
    })
}
