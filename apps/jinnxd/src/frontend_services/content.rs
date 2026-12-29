use super::{lease::base_title, store::Result};
use jinnxd_catalog::{
    ContentLoader, DlcContainer, DlcNca, LaunchOptions, TitleUpdates, UpdateKind,
};
use jinnxd_host::{
    frontend::services::{ContentDlc, ContentDocument, ContentUpdate},
    ui::Entry,
};
use std::{collections::BTreeSet, path::Path};
mod names;
mod scan;
pub(super) use scan::{Discovery, Packages, scan};

const READ_FAILED: &str = "Couldn't read file.";
const SAVE_FAILED: &str = "Couldn't save changes.";
#[derive(Clone)]
struct Update {
    path: String,
    label: String,
    version: u32,
    pub readable: bool,
}
#[derive(Clone)]
pub(super) struct Dlc {
    container: String,
    nca: String,
    pub title: u64,
    name: String,
    enabled: bool,
    pub readable: bool,
}
impl Dlc {
    fn key(&self) -> String {
        format!("{}\n{}", self.container, self.nca)
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ContentFound {
    pub updates: usize,
    pub dlc: usize,
}
pub(super) struct Content {
    title: u64,
    /// The kind of the game file, whose updates alone are listed and selected.
    kind: UpdateKind,
    /// The saved update selection, or with none saved the one a launch applies.
    saved_updates: TitleUpdates,
    saved_dlc: Vec<DlcContainer>,
    updates: Vec<Update>,
    pub dlc: Vec<Dlc>,
}
fn canonical(path: &Path) -> String {
    path.canonicalize()
        .unwrap_or_else(|_| path.to_owned())
        .to_string_lossy()
        .into_owned()
}
fn basename(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
impl Content {
    pub(super) fn load(
        loader: &mut ContentLoader,
        entry: &Entry,
        options: LaunchOptions,
    ) -> Result<Self> {
        let title = base_title(entry.application_id);
        let saved_updates = loader
            .selections()
            .updates(title)
            .map_err(|_| SAVE_FAILED)?;
        let kind = UpdateKind::of(&entry.path);
        let nothing_saved = saved_updates.selected(kind).is_none();
        let saved_dlc = loader.selections().dlc(title).map_err(|_| SAVE_FAILED)?;
        let mut content = Self {
            title,
            kind,
            saved_updates,
            saved_dlc,
            updates: Vec::new(),
            dlc: Vec::new(),
        };
        let paths = content
            .saved_updates
            .paths
            .iter()
            .filter(|path| UpdateKind::of(Path::new(path)) == kind)
            .cloned()
            .chain(std::iter::once(canonical(&entry.path)))
            .collect::<BTreeSet<_>>();
        for path in paths {
            // Unmounted storage stays saved, but contributes no row until it returns.
            if !Path::new(&path).exists() {
                continue;
            }
            let found = loader
                .inspect_updates(Path::new(&path), options)
                .ok()
                .and_then(|items| {
                    items
                        .into_iter()
                        .filter(|u| base_title(u.metadata.application_id) == title)
                        .max_by_key(|u| u.metadata.version)
                });
            if let Some(update) = found {
                let display = update.display_version;
                content.updates.push(Update {
                    path,
                    label: if display.trim().is_empty() {
                        update.metadata.version.to_string()
                    } else {
                        display
                    },
                    version: update.metadata.version,
                    readable: true,
                });
            } else if content.saved_updates.paths.contains(&path) {
                content.updates.push(Update {
                    label: basename(&path),
                    path,
                    version: 0,
                    readable: false,
                });
            }
        }
        // With no saved selection, the game file's own update applies.
        let own = canonical(&entry.path);
        if nothing_saved
            && entry.own_update
            && content.updates.iter().any(|u| u.readable && u.path == own)
        {
            content.saved_updates.select(own);
        }
        let containers = content
            .saved_dlc
            .iter()
            .filter_map(|item| item.path.clone())
            .chain(std::iter::once(canonical(&entry.path)))
            .collect::<BTreeSet<_>>();
        for path in containers {
            if !Path::new(&path).exists() {
                continue;
            }
            let found = loader
                .inspect_add_on_content(Path::new(&path), options)
                .unwrap_or_default();
            let saved = content
                .saved_dlc
                .iter()
                .find(|c| c.path.as_deref() == Some(&path));
            for item in found
                .iter()
                .filter(|item| base_title(item.title_id) == title)
            {
                let enabled = saved
                    .and_then(|c| c.dlc_nca_list.as_ref())
                    .and_then(|items| {
                        items.iter().find(|n| {
                            n.path.as_deref() == Some(&item.nca_path) && n.title_id == item.title_id
                        })
                    })
                    .is_none_or(|n| n.is_enabled);
                content.dlc.push(Dlc {
                    container: path.clone(),
                    nca: item.nca_path.clone(),
                    title: item.title_id,
                    name: names::dlc_name(&path),
                    enabled,
                    readable: true,
                });
            }
            for item in saved
                .and_then(|c| c.dlc_nca_list.as_ref())
                .into_iter()
                .flatten()
            {
                if base_title(item.title_id) != title {
                    continue;
                }
                if !found
                    .iter()
                    .any(|n| n.title_id == item.title_id && Some(&n.nca_path) == item.path.as_ref())
                {
                    content.dlc.push(Dlc {
                        container: path.clone(),
                        nca: item.path.clone().unwrap_or_default(),
                        title: item.title_id,
                        name: names::dlc_name(&path),
                        enabled: item.is_enabled,
                        readable: false,
                    });
                }
            }
        }
        content
            .updates
            .sort_by(|a, b| b.version.cmp(&a.version).then_with(|| a.path.cmp(&b.path)));
        names::distinct_dlc_names(&mut content.dlc);
        // Inspection preserves saved choices through transient key and storage failures.
        Ok(content)
    }
    pub(super) fn view(&self) -> ContentDocument {
        ContentDocument {
            updates: self
                .updates
                .iter()
                .map(|u| ContentUpdate {
                    key: u.path.clone(),
                    version: u.label.clone(),
                    unreadable: !u.readable,
                })
                .collect(),
            active: self
                .updates
                .iter()
                .find(|u| {
                    u.readable && self.saved_updates.selected(self.kind) == Some(u.path.as_str())
                })
                .map(|u| u.path.clone()),
            dlc: self
                .dlc
                .iter()
                .map(|d| ContentDlc {
                    key: d.key(),
                    name: d.name.clone(),
                    enabled: d.enabled && d.readable,
                    unreadable: !d.readable,
                })
                .collect(),
        }
    }
    pub(super) fn select(
        &mut self,
        loader: &mut ContentLoader,
        path: Option<&str>,
        options: LaunchOptions,
    ) -> Result<()> {
        if let Some(path) = path {
            if !self.updates.iter().any(|u| u.path == path && u.readable) {
                return Err(READ_FAILED.into());
            }
            if !loader
                .inspect_updates(Path::new(path), options)
                .map_err(|_| READ_FAILED)?
                .iter()
                .any(|u| base_title(u.metadata.application_id) == self.title)
            {
                return Err(READ_FAILED.into());
            }
        }
        let mut next = self.saved_updates.clone();
        if let Some(path) = path {
            next.select(path.into());
            if !next.paths.iter().any(|p| p == path) {
                next.paths.push(path.into());
            }
        } else {
            next.select_no_update(self.kind);
        }
        if next != self.saved_updates {
            loader
                .selections()
                .save_updates(self.title, &next)
                .map_err(|_| SAVE_FAILED)?;
            self.saved_updates = next;
        }
        Ok(())
    }
    pub(super) fn set_dlc(
        &mut self,
        loader: &mut ContentLoader,
        key: Option<&str>,
        enabled: bool,
        options: LaunchOptions,
    ) -> Result<()> {
        let selected: Vec<_> = match key {
            Some(key) => vec![
                self.dlc
                    .iter()
                    .find(|d| d.key() == key && d.readable)
                    .ok_or(READ_FAILED)?
                    .clone(),
            ],
            None => self.dlc.iter().filter(|d| d.readable).cloned().collect(),
        };
        let mut next = self.saved_dlc.clone();
        for container in selected
            .iter()
            .map(|d| &d.container)
            .collect::<BTreeSet<_>>()
        {
            let inspected = loader
                .inspect_add_on_content(Path::new(container), options)
                .map_err(|_| READ_FAILED)?;
            for dlc in selected.iter().filter(|d| &d.container == container) {
                if !inspected
                    .iter()
                    .any(|n| n.title_id == dlc.title && n.nca_path == dlc.nca)
                {
                    return Err(READ_FAILED.into());
                }
                save_dlc_choice(&mut next, &dlc.container, &dlc.nca, dlc.title, enabled);
            }
        }
        if next != self.saved_dlc {
            loader
                .selections()
                .save_dlc(self.title, &next)
                .map_err(|_| SAVE_FAILED)?;
            self.saved_dlc = next;
        }
        for dlc in &mut self.dlc {
            if dlc.readable && key.is_none_or(|key| dlc.key() == key) {
                dlc.enabled = enabled;
            }
        }
        Ok(())
    }
    pub(super) fn add(
        &mut self,
        loader: &mut ContentLoader,
        path: &Path,
        options: LaunchOptions,
    ) -> Result<ContentFound> {
        let path = path.canonicalize().map_err(|_| READ_FAILED)?;
        let updates = loader
            .inspect_updates(&path, options)
            .map_err(|_| READ_FAILED)?;
        let dlc = loader
            .inspect_add_on_content(&path, options)
            .map_err(|_| READ_FAILED)?;
        let text = canonical(&path);
        let newest = updates
            .iter()
            .filter(|u| base_title(u.metadata.application_id) == self.title)
            .map(|u| u.metadata.version)
            .max();
        let best = newest.filter(|_| UpdateKind::of(&path) == self.kind);
        let dlc: Vec<_> = dlc
            .into_iter()
            .filter(|d| base_title(d.title_id) == self.title)
            .collect();
        if best.is_none() && dlc.is_empty() {
            return Err(match (newest, self.kind) {
                (None, _) => "Couldn't add file. It has no update or DLC for this game.",
                (Some(_), UpdateKind::Package) => {
                    "Couldn't add file. Its update is only for the NUP of this game."
                }
                (Some(_), UpdateKind::Nup) => {
                    "Couldn't add file. Its update is only for the NSP or XCI of this game."
                }
            }
            .into());
        }
        let mut count = ContentFound::default();
        let mut next = self.saved_updates.clone();
        if let Some(best) = best
            && !next.paths.contains(&text)
            && !self.updates.iter().any(|update| update.path == text)
        {
            let selected_away = next
                .selected(self.kind)
                .is_some_and(|path| !path.is_empty() && !Path::new(path).exists());
            if !selected_away
                && self
                    .updates
                    .iter()
                    .filter(|u| u.readable)
                    .map(|u| u.version)
                    .max()
                    .is_none_or(|known| best > known)
            {
                next.select(text.clone());
            }
            next.paths.push(text.clone());
            count.updates += 1;
        }
        let mut containers = self.saved_dlc.clone();
        for item in dlc {
            if !contains_dlc(&containers, &text, &item.nca_path, item.title_id)
                && !self.dlc.iter().any(|known| {
                    known.container == text
                        && known.nca == item.nca_path
                        && known.title == item.title_id
                })
            {
                save_dlc_choice(&mut containers, &text, &item.nca_path, item.title_id, true);
                count.dlc += 1;
            }
        }
        if next != self.saved_updates {
            loader
                .selections()
                .save_updates(self.title, &next)
                .map_err(|_| SAVE_FAILED)?;
            self.saved_updates = next;
        }
        if containers != self.saved_dlc {
            loader
                .selections()
                .save_dlc(self.title, &containers)
                .map_err(|_| SAVE_FAILED)?;
            self.saved_dlc = containers;
        }
        Ok(count)
    }
}
fn contains_dlc(containers: &[DlcContainer], path: &str, nca: &str, title: u64) -> bool {
    containers
        .iter()
        .filter(|c| c.path.as_deref() == Some(path))
        .filter_map(|c| c.dlc_nca_list.as_ref())
        .flatten()
        .any(|d| d.path.as_deref() == Some(nca) && d.title_id == title)
}
fn save_dlc_choice(
    containers: &mut Vec<DlcContainer>,
    path: &str,
    nca: &str,
    title: u64,
    enabled: bool,
) {
    let at = containers
        .iter()
        .position(|c| c.path.as_deref() == Some(path))
        .unwrap_or_else(|| {
            containers.push(DlcContainer {
                path: Some(path.into()),
                dlc_nca_list: Some(Vec::new()),
            });
            containers.len() - 1
        });
    let items = containers[at].dlc_nca_list.get_or_insert_with(Vec::new);
    if let Some(item) = items
        .iter_mut()
        .find(|d| d.path.as_deref() == Some(nca) && d.title_id == title)
    {
        item.is_enabled = enabled;
    } else {
        items.push(DlcNca {
            path: Some(nca.into()),
            title_id: title,
            is_enabled: enabled,
        });
    }
}
#[cfg(test)]
mod tests;
