use super::{OperationContext, Progress, Result, library::discover_files};
use jinnxd_catalog::{DlcContainer, DlcNca, TitleUpdates, UpdateKind};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

#[derive(Default)]
struct TitleContent {
    updates: TitleUpdates,
    versions: BTreeMap<String, u32>,
    dlc: Vec<DlcContainer>,
    updates_changed: bool,
    dlc_changed: bool,
}
impl TitleContent {
    fn add_update(&mut self, path: String, version: u32) -> bool {
        if self.versions.contains_key(&path) {
            return false;
        }
        let selected_version = self
            .updates
            .selected(UpdateKind::of(Path::new(&path)))
            .and_then(|selected| self.versions.get(selected))
            .copied();
        if selected_version.is_none_or(|current| current < version) {
            self.updates.select(path.clone());
        }
        if !self.updates.paths.contains(&path) {
            self.updates.paths.push(path.clone());
        }
        self.versions.insert(path, version);
        self.updates_changed = true;
        true
    }
    fn add_dlc(&mut self, path: String, nca_path: String, title_id: u64) -> bool {
        let container = if let Some(index) = self
            .dlc
            .iter()
            .position(|entry| entry.path.as_deref() == Some(&path))
        {
            &mut self.dlc[index]
        } else {
            self.dlc.push(DlcContainer {
                path: Some(path),
                dlc_nca_list: Some(Vec::new()),
            });
            self.dlc.last_mut().unwrap()
        };
        let entries = container.dlc_nca_list.get_or_insert_with(Vec::new);
        if entries
            .iter()
            .any(|entry| entry.title_id == title_id && entry.path.as_deref() == Some(&nca_path))
        {
            return false;
        }
        entries.push(DlcNca {
            path: Some(nca_path),
            title_id,
            is_enabled: true,
        });
        self.dlc_changed = true;
        true
    }
}
struct ApplicationContent {
    ids: BTreeSet<u64>,
    bundled: Vec<PathBuf>,
    errors: Vec<Value>,
}

impl OperationContext {
    fn discover_applications(
        &mut self,
        application_directories: &[PathBuf],
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> ApplicationContent {
        let (applications, mut errors) = discover_files(application_directories, cancel, progress);
        let mut ids = BTreeSet::new();
        let mut bundled = Vec::new();
        for path in applications {
            if cancel.load(Ordering::Acquire) {
                break;
            }
            if !super::library::application_file(&path) {
                continue;
            }
            match self.loader.inspect_library(&path, self.options) {
                Ok(entries) => {
                    ids.extend(
                        entries
                            .into_iter()
                            .filter(|entry| entry.application_id != 0)
                            .map(|entry| entry.application_id & !0x1fff),
                    );
                    bundled.push(path);
                }
                Err(error) => errors.push(json!({"path":path,"error":error.to_string()})),
            }
        }
        ApplicationContent {
            ids,
            bundled,
            errors,
        }
    }

    pub(super) fn auto_load_content(
        &mut self,
        application_directories: &[PathBuf],
        search_directories: &[PathBuf],
        updates: bool,
        dlc: bool,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Value> {
        let ApplicationContent {
            ids,
            mut bundled,
            mut errors,
        } = self.discover_applications(application_directories, cancel, progress);
        let mut titles = BTreeMap::new();
        let mut removed_updates = 0;
        let mut removed_dlc = 0;
        for id in ids {
            let mut title = TitleContent::default();
            if updates {
                title.updates = self.loader.selections().updates(id)?;
                let previous = title.updates.paths.len();
                title.updates.paths.retain(|path| Path::new(path).is_file());
                removed_updates += previous - title.updates.paths.len();
                title.updates_changed = previous != title.updates.paths.len();
                for kind in UpdateKind::ALL {
                    if title.updates.selected(kind).is_some_and(|selected| {
                        !selected.is_empty()
                            && !title.updates.paths.iter().any(|path| path == selected)
                    }) {
                        title.updates.select_no_update(kind);
                        title.updates_changed = true;
                    }
                }
                for path in &title.updates.paths {
                    match self.loader.inspect_updates(Path::new(path), self.options) {
                        Ok(found) => {
                            if let Some(update) = found
                                .into_iter()
                                .find(|entry| entry.metadata.application_id & !0x1fff == id)
                            {
                                title.versions.insert(path.clone(), update.metadata.version);
                            }
                        }
                        Err(error) => errors.push(json!({"path":path,"error":error.to_string()})),
                    }
                }
            }
            if dlc {
                title.dlc = self.loader.selections().dlc(id)?;
                title.dlc.retain(|container| {
                    let exists = container
                        .path
                        .as_ref()
                        .is_some_and(|path| Path::new(path).is_file());
                    if !exists {
                        removed_dlc += container.dlc_nca_list.as_ref().map_or(0, Vec::len);
                    }
                    exists
                });
            }
            titles.insert(id, title);
        }
        let (search_files, search_errors) = discover_files(search_directories, cancel, progress);
        errors.extend(search_errors);
        bundled.extend(search_files.into_iter().filter(|path| {
            matches!(
                jinnxd_catalog::PackageFormat::of(path),
                Some(jinnxd_catalog::PackageFormat::Nsp | jinnxd_catalog::PackageFormat::Nsz)
            )
        }));
        let mut seen = BTreeSet::new();
        let mut added_updates = 0;
        let mut added_dlc = 0;
        for path in bundled.into_iter().filter(|path| seen.insert(path.clone())) {
            if cancel.load(Ordering::Acquire) {
                break;
            }
            if updates {
                match self.loader.inspect_updates(&path, self.options) {
                    Ok(found) => {
                        for update in found {
                            if let Some(title) =
                                titles.get_mut(&(update.metadata.application_id & !0x1fff))
                            {
                                added_updates += usize::from(title.add_update(
                                    path.to_string_lossy().into_owned(),
                                    update.metadata.version,
                                ));
                            }
                        }
                    }
                    Err(error) => errors.push(json!({"path":path,"error":error.to_string()})),
                }
            }
            if dlc {
                match self.loader.inspect_add_on_content(&path, self.options) {
                    Ok(found) => {
                        for entry in found {
                            if let Some(title) = titles.get_mut(&(entry.title_id & !0x1fff))
                                && title.add_dlc(
                                    path.to_string_lossy().into_owned(),
                                    entry.nca_path,
                                    entry.title_id,
                                )
                            {
                                added_dlc += 1;
                                self.loader
                                    .selections()
                                    .save_dlc(entry.title_id & !0x1fff, &title.dlc)?;
                            }
                        }
                    }
                    Err(error) => errors.push(json!({"path":path,"error":error.to_string()})),
                }
            }
        }
        for (id, title) in titles {
            if title.updates_changed && !cancel.load(Ordering::Acquire) {
                self.loader.selections().save_updates(id, &title.updates)?;
            }
        }
        Ok(
            json!({"added_updates":added_updates,"removed_updates":removed_updates,"added_dlc":added_dlc,"removed_dlc":removed_dlc,"errors":errors,"cancelled":cancel.load(Ordering::Acquire)}),
        )
    }
    pub(super) fn register_bundled_content(
        &mut self,
        path: &Path,
        ids: &BTreeSet<u64>,
    ) -> Result<bool> {
        let updates = match self.loader.inspect_updates(path, self.options) {
            Ok(mut updates) => {
                updates.sort_by_key(|entry| std::cmp::Reverse(entry.metadata.version));
                updates
            }
            Err(error) => {
                log::warn!(target: "Application", "Bundled update discovery {}: {error}", path.display());
                Vec::new()
            }
        };
        let dlc = match self.loader.inspect_add_on_content(path, self.options) {
            Ok(dlc) => dlc,
            Err(error) => {
                log::warn!(target: "Application", "Bundled DLC discovery {}: {error}", path.display());
                Vec::new()
            }
        };
        let mut selected_changed = false;
        for &id in ids {
            let mut title = TitleContent {
                updates: self.loader.selections().updates(id)?,
                dlc: self.loader.selections().dlc(id)?,
                ..Default::default()
            };
            for saved in &title.updates.paths {
                if let Ok(found) = self.loader.inspect_updates(Path::new(saved), self.options)
                    && let Some(update) = found
                        .into_iter()
                        .find(|entry| entry.metadata.application_id & !0x1fff == id)
                {
                    title
                        .versions
                        .insert(saved.clone(), update.metadata.version);
                }
            }
            let updates_before = title.updates.clone();
            for update in updates
                .iter()
                .filter(|entry| entry.metadata.application_id & !0x1fff == id)
            {
                title.add_update(path.to_string_lossy().into_owned(), update.metadata.version);
            }
            for entry in dlc.iter().filter(|entry| entry.title_id & !0x1fff == id) {
                title.add_dlc(
                    path.to_string_lossy().into_owned(),
                    entry.nca_path.clone(),
                    entry.title_id,
                );
            }
            if title.updates_changed {
                self.loader.selections().save_updates(id, &title.updates)?;
            }
            if title.dlc_changed {
                self.loader.selections().save_dlc(id, &title.dlc)?;
            }
            selected_changed |= !title.updates.same_selection(&updates_before);
        }
        Ok(selected_changed)
    }
    pub(super) fn remove_update(&mut self, application_id: u64, path: &Path) -> Result<Value> {
        let id = application_id & !0x1fff;
        let mut value = self.loader.selections().updates(id)?;
        let path = path.to_string_lossy();
        value.paths.retain(|entry| entry != path.as_ref());
        let kind = UpdateKind::of(Path::new(path.as_ref()));
        if value.selected(kind) == Some(path.as_ref()) {
            value.select_no_update(kind);
        }
        self.loader.selections().save_updates(id, &value)?;
        Ok(serde_json::to_value(value)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn discovery_selects_newer_updates_and_keeps_dlc_state() {
        let mut updates = TitleUpdates::default();
        updates.select("old.nsp".into());
        updates.paths.push("old.nsp".into());
        let mut title = TitleContent {
            updates,
            versions: [("old.nsp".into(), 2)].into(),
            dlc: vec![DlcContainer {
                path: Some("dlc.nsp".into()),
                dlc_nca_list: Some(vec![DlcNca {
                    path: Some("/old.nca".into()),
                    title_id: 1,
                    is_enabled: false,
                }]),
            }],
            ..Default::default()
        };
        assert!(title.add_update("lower.nsp".into(), 1));
        assert_eq!(title.updates.selected(UpdateKind::Package), Some("old.nsp"));
        assert!(title.add_update("newer.nsp".into(), 3));
        assert_eq!(
            title.updates.selected(UpdateKind::Package),
            Some("newer.nsp")
        );
        assert!(!title.add_update("old.nsp".into(), 4));
        assert_eq!(
            title.updates.selected(UpdateKind::Package),
            Some("newer.nsp")
        );
        assert!(!title.add_dlc("dlc.nsp".into(), "/old.nca".into(), 1));
        assert!(!title.dlc[0].dlc_nca_list.as_ref().unwrap()[0].is_enabled);
        assert!(title.add_dlc("dlc.nsp".into(), "/new.nca".into(), 2));
        assert!(title.dlc[0].dlc_nca_list.as_ref().unwrap()[1].is_enabled);
    }
}
