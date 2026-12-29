//! Plaintext package selection and mounting; no NCA or ticket interpretation.
mod cache;
mod filesystem;
mod metadata;
mod verify;

use crate::{
    AddOnContentChoice, ApplicationInfo, CatalogError, ContentFormat, ContentLoader, LaunchContent,
    LaunchOptions, Result, UpdateChoice,
};
use filesystem::{NupFileSystem, Source};
use jinnxd_content::{nacp::Nacp, nca::NcaSectionRole, nup::NupKind};
use jinnxd_filesystem::{FileSystem, Storage};
use std::{path::Path, sync::Arc};
pub use verify::{NupFileFailure, NupProgress, NupVerification, verify_nup};

struct Selected {
    base: Arc<Source>,
    index: usize,
    update: Option<(Arc<Source>, usize)>,
}
impl Selected {
    /// The package the program runs from: the selected update, else the base.
    fn program(&self) -> (&Arc<Source>, usize) {
        self.update
            .as_ref()
            .map_or((&self.base, self.index), |(source, index)| (source, *index))
    }
    /// Mounts a section of the program package. An update's ExeFS and RomFS replace the
    /// base's whole, as a patch's code and data sections do on the console: a module or
    /// file the update dropped is not visible.
    fn section(&self, role: NcaSectionRole) -> Result<Option<NupFileSystem>> {
        let (source, index) = self.program();
        let Some(fs) = mount(source, index, role)? else {
            return Ok(None);
        };
        if role == NcaSectionRole::Code && self.update.is_some() {
            // A complete ExeFS carries its NPDM; a target is never inferred from its absence.
            let metadata = crate::launch::read_npdm(&fs)?;
            if metadata.bytes().is_none() {
                let archive = source.archive.lock().expect("NUP cursor poisoned");
                return Err(CatalogError::MissingProgram(
                    archive.packages()[index].title_id,
                ));
            }
            let base = mount(&self.base, self.index, role)?.ok_or(CatalogError::MissingExeFs)?;
            metadata.check_target(crate::launch::read_npdm(&base)?.view().target())?;
        }
        Ok(Some(fs))
    }
    fn info(&self, path: &Path, language: usize) -> Result<(ApplicationInfo, Nacp)> {
        let base = self.base.archive.lock().expect("NUP cursor poisoned");
        let (mut info, mut control) = metadata::info(path, &base.packages()[self.index], language)?;
        drop(base);
        if let Some((source, index)) = &self.update {
            let archive = source.archive.lock().expect("NUP cursor poisoned");
            let update = &archive.packages()[*index];
            if update.metadata.control.is_some() {
                control = metadata::control(update)?;
            }
            let version = control.display_version();
            info.display_version = update.metadata.display_version.clone().unwrap_or_else(|| {
                if update.metadata.control.is_some() && !version.is_empty() {
                    version
                } else {
                    update.version.to_string()
                }
            });
        }
        Ok((info, control))
    }
}
impl ContentLoader {
    fn nup_source(&self, path: &Path) -> Result<Arc<Source>> {
        Source::open(path, self.selections())
    }
    fn select_nup(&self, path: &Path, options: LaunchOptions) -> Result<Selected> {
        self.select_nup_source(path, self.nup_source(path)?, options)
    }
    fn select_nup_source(
        &self,
        path: &Path,
        base: Arc<Source>,
        options: LaunchOptions,
    ) -> Result<Selected> {
        let archive = base.archive.lock().expect("NUP cursor poisoned");
        let (index, package) = archive
            .packages()
            .iter()
            .enumerate()
            .find(|(_, p)| {
                p.kind == NupKind::Base
                    && (options.application_id == 0 || p.title_id & !0xf == options.application_id)
            })
            .ok_or(CatalogError::MissingProgram(options.application_id))?;
        let id = package.title_id & !0xf;
        if options.program_index != (package.title_id & 0xf) as u8 {
            return Err(CatalogError::MissingProgram(
                id | options.program_index as u64,
            ));
        }
        drop(archive);
        let overrides = self.selection_overrides();
        let selection = match &overrides.selected_update {
            Some(path) => Some(path.to_owned()),
            None => self
                .selections()
                .saved_update(crate::application_base(id), path)?,
        };
        let update = match selection {
            None => find_update(&base, id, options.program_index, overrides.update_version)
                .map(|index| (base.clone(), index)),
            Some(update_path) => update_path
                .is_file()
                .then(|| self.open_update(path, &base, &update_path, id, options))
                .transpose()?,
        };
        if update.is_none()
            && let Some(version) = overrides.update_version
        {
            return Err(CatalogError::MissingUpdate {
                application: id,
                version,
            });
        }
        Ok(Selected {
            base,
            index,
            update,
        })
    }
    fn open_update(
        &self,
        path: &Path,
        base: &Arc<Source>,
        update_path: &Path,
        id: u64,
        options: LaunchOptions,
    ) -> Result<(Arc<Source>, usize)> {
        if ContentFormat::of(update_path) != Some(ContentFormat::Nup) {
            return Err(CatalogError::UnsupportedInput);
        }
        let source = if jinnxd_filesystem::host_paths_equal(path, update_path)? {
            base.clone()
        } else {
            self.nup_source(update_path)?
        };
        let version = self.selection_overrides().update_version;
        let index = find_update(&source, id, options.program_index, version).ok_or_else(|| {
            version.map_or(CatalogError::MissingProgram(id), |version| {
                CatalogError::MissingUpdate {
                    application: id,
                    version,
                }
            })
        })?;
        Ok((source, index))
    }

    pub(crate) fn prepare_nup(
        &mut self,
        path: &Path,
        options: LaunchOptions,
    ) -> Result<LaunchContent> {
        let selected = self.select_nup(path, options)?;
        let (info, control) = selected.info(path, options.language)?;
        let exefs = selected
            .section(NcaSectionRole::Code)?
            .ok_or(CatalogError::MissingExeFs)?
            .mounted();
        let metadata = crate::launch::read_npdm(exefs.as_ref())?;
        let program_id = metadata.view().program_id();
        let expected_id = info.application_id | u64::from(options.program_index);
        if metadata.bytes().is_none() || program_id != expected_id {
            return Err(CatalogError::MissingProgram(expected_id));
        }
        let modules = crate::launch::read_modules(exefs.as_ref(), options)?;
        if !modules.iter().any(|m| m.name == "main") {
            return Err(CatalogError::MissingProgram(program_id));
        }
        let romfs = selected
            .section(NcaSectionRole::Data)?
            .map(NupFileSystem::storage)
            .transpose()?;
        self.load_selected_add_ons(crate::application_base(info.application_id))?;
        let content_metadata = {
            let archive = selected.base.archive.lock().expect("NUP cursor poisoned");
            Some(metadata::content(&archive.packages()[selected.index]))
        };
        Ok(LaunchContent {
            source: path.to_owned(),
            application_id: info.application_id,
            program_id,
            program_index: options.program_index,
            metadata,
            control,
            modules,
            exefs: Some(exefs),
            romfs,
            content_metadata,
            homebrew: false,
            program_name: info.name,
            display_version: info.display_version,
            add_on_content: self.add_on_content().clone(),
        })
    }

    pub(crate) fn inspect_nup(
        &self,
        path: &Path,
        options: LaunchOptions,
    ) -> Result<Vec<(ApplicationInfo, Option<Nacp>)>> {
        let source = self.nup_source(path)?;
        let has_base = source
            .archive
            .lock()
            .expect("NUP cursor poisoned")
            .packages()
            .iter()
            .any(|p| p.kind == NupKind::Base);
        if !has_base {
            return Ok(Vec::new());
        }
        let selected = self.select_nup_source(path, source, options)?;
        let (mut info, control) = selected.info(path, options.language)?;
        if let Some(exefs) = selected.section(NcaSectionRole::Code)? {
            info.target = crate::launch::read_npdm(&exefs)?.view().target();
        }
        info.own_update = find_update(
            &selected.base,
            info.application_id,
            options.program_index,
            None,
        )
        .is_some();
        Ok(vec![(info, Some(control))])
    }
    pub(crate) fn nup_icon(
        &self,
        path: &Path,
        application_id: u64,
        options: LaunchOptions,
    ) -> Result<Option<Vec<u8>>> {
        let source = self.nup_source(path)?;
        let archive = source.archive.lock().expect("NUP cursor poisoned");
        archive
            .packages()
            .iter()
            .find(|p| p.kind == NupKind::Base && p.title_id & !0xf == application_id)
            .map(|p| metadata::icon(p, options.language))
            .transpose()
            .map(Option::flatten)
    }
    pub(crate) fn nup_updates(&self, path: &Path) -> Result<Vec<UpdateChoice>> {
        let mut choices = std::collections::BTreeMap::new();
        for choice in self.nup_update_versions(path)? {
            let id = crate::application_base(choice.metadata.title_id);
            if choices.get(&id).is_some_and(|current: &UpdateChoice| {
                current.metadata.version >= choice.metadata.version
            }) {
                continue;
            }
            choices.insert(id, choice);
        }
        Ok(choices.into_values().collect())
    }

    pub(crate) fn nup_update_versions(&self, path: &Path) -> Result<Vec<UpdateChoice>> {
        let source = self.nup_source(path)?;
        let archive = source.archive.lock().expect("NUP cursor poisoned");
        let mut choices = Vec::new();
        for package in archive
            .packages()
            .iter()
            .filter(|p| p.kind == NupKind::Update)
        {
            let mut display_version = match &package.metadata.display_version {
                Some(version) => version.clone(),
                None => metadata::control(package)?.display_version(),
            };
            if display_version.trim().is_empty() {
                display_version = package.version.to_string();
            }
            choices.push(UpdateChoice {
                metadata: metadata::content(package),
                display_version,
                path: path.to_owned(),
            });
        }
        Ok(choices)
    }
    pub(crate) fn nup_add_ons(&self, path: &Path) -> Result<Vec<AddOnContentChoice>> {
        let source = self.nup_source(path)?;
        let archive = source.archive.lock().expect("NUP cursor poisoned");
        Ok(archive
            .packages()
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == NupKind::AddOn && p.romfs.is_some())
            .map(|(index, p)| AddOnContentChoice {
                title_id: p.title_id,
                container: path.to_owned(),
                nca_path: addon_token(p.title_id, p.version, index),
            })
            .collect())
    }
    pub(crate) fn nup_section(
        &self,
        path: &Path,
        role: NcaSectionRole,
        options: LaunchOptions,
    ) -> Result<Arc<dyn FileSystem>> {
        self.select_nup(path, options)?
            .section(role)?
            .map(NupFileSystem::mounted)
            .ok_or(CatalogError::UnsupportedInput)
    }
}
fn find_update(source: &Source, id: u64, program_index: u8, version: Option<u32>) -> Option<usize> {
    let archive = source.archive.lock().expect("NUP cursor poisoned");
    archive
        .packages()
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            p.kind == NupKind::Update
                && crate::application_base(p.title_id) == crate::application_base(id)
                && p.title_id & 0xf == u64::from(program_index)
                && version.is_none_or(|version| p.version == version)
        })
        .max_by_key(|(_, p)| p.version)
        .map(|(i, _)| i)
}
/// Mounts a package's ExeFS or RomFS tree, if the package has that section.
fn mount(
    source: &Arc<Source>,
    index: usize,
    role: NcaSectionRole,
) -> Result<Option<NupFileSystem>> {
    let root = {
        let archive = source.archive.lock().expect("NUP cursor poisoned");
        let package = &archive.packages()[index];
        match role {
            NcaSectionRole::Code => package.exefs,
            NcaSectionRole::Data => package.romfs,
            _ => None,
        }
    };
    root.map(|root| NupFileSystem::mount(source, root))
        .transpose()
}
fn addon_token(title: u64, version: u32, index: usize) -> String {
    format!("nup:{title:016x}:{version}:{index}")
}

pub(crate) fn addon_storage(
    path: &Path,
    title: u64,
    token: Option<&str>,
) -> Result<Arc<dyn Storage>> {
    // DLC reads have no SelectionStore; the writable temporary directory owns decoded extents.
    let source = Source::temporary(path)?;
    let root = {
        let archive = source.archive.lock().expect("NUP cursor poisoned");
        archive
            .packages()
            .iter()
            .enumerate()
            .find(|(index, p)| {
                p.kind == NupKind::AddOn
                    && p.title_id == title
                    && token == Some(addon_token(p.title_id, p.version, *index).as_str())
            })
            .and_then(|(_, p)| p.romfs)
            .ok_or(CatalogError::NullDlcPath)?
    };
    NupFileSystem::mount(&source, root)?.storage()
}
