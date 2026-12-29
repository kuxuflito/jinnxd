//! Non-UI application management, using the existing content and storage owners.
mod content;
mod copy;
mod library;
pub(crate) mod xci;
use copy::export_file_system;
use jinnxd_catalog::{
    ApplicationStore, ContentLoader, DlcContainer, FirmwareManager, InstalledCatalog,
    LaunchOptions, SelectionStore,
};
use jinnxd_content::{
    keys::KeySet,
    nca::NcaSectionRole,
    romfs::{RomFsArchive, RomFsLimits},
};
use jinnxd_filesystem::{
    EmulatedStorage, FsError, RomFileSystem, SaveAccess, SaveRepository, StorageReader,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};
pub use xci::XciAction;
use xci::xci_operation;
pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Clone, Debug, Serialize)]
pub struct Progress {
    pub current: u64,
    pub total: Option<u64>,
    pub path: PathBuf,
    pub complete: bool,
}
#[derive(Clone, Copy, Debug)]
pub enum ExtractSection {
    ExeFs,
    RomFs,
    Logo,
    AddOnContent(u64),
}
#[derive(Clone, Copy, Debug)]
pub enum CacheKind {
    Cpu,
    CpuAll,
    Shader,
    /// The NCAs decompressed from the game's NSZ and XCZ packages.
    Decompressed,
}
#[derive(Clone, Debug)]
pub enum Operation {
    Xci {
        path: PathBuf,
        action: XciAction,
    },
    Extract {
        source: PathBuf,
        destination: PathBuf,
        section: ExtractSection,
    },
    LibraryScan {
        directories: Vec<PathBuf>,
    },
    LibraryInfo {
        source: PathBuf,
    },
    /// Checks every file's SHA-256 in a NUP package. A file that fails, or a cancellation,
    /// returns `CheckFailed` with the report.
    ContentVerify {
        source: PathBuf,
    },
    AutoLoadContent {
        application_directories: Vec<PathBuf>,
        search_directories: Vec<PathBuf>,
        updates: bool,
        dlc: bool,
    },
    RemoveUpdate {
        application_id: u64,
        path: PathBuf,
    },
    DiscoverUpdates {
        source: PathBuf,
    },
    DiscoverDlc {
        source: PathBuf,
    },
    /// Selects an update for the title's game files of its kind, or no update for all of them.
    SelectUpdate {
        application_id: u64,
        path: Option<PathBuf>,
    },
    SelectDlc {
        application_id: u64,
        containers: Vec<DlcContainer>,
    },
    KeysVerify {
        source: PathBuf,
    },
    KeysInstall {
        source: PathBuf,
    },
    FirmwareVerify {
        source: PathBuf,
    },
    FirmwareInstall {
        source: PathBuf,
    },
    FirmwareCurrent,
    PurgeCache {
        application_id: u64,
        kind: CacheKind,
    },
    SaveList {
        space: u8,
    },
    SavePath {
        space: u8,
        id: u64,
    },
    SaveDelete {
        space: u8,
        id: u64,
    },
    SaveRepair {
        space: u8,
    },
}
pub struct OperationContext {
    data_root: PathBuf,
    pub loader: ContentLoader,
    pub options: LaunchOptions,
    applications: ApplicationStore,
}
impl OperationContext {
    /// Configures maintenance operations for one data directory.
    pub fn new(data_root: PathBuf, keys: KeySet) -> Self {
        Self {
            loader: ContentLoader::new(keys, SelectionStore::new(data_root.join("games"))),
            options: LaunchOptions::default(),
            applications: ApplicationStore::new(data_root.join("games")),
            data_root,
        }
    }
    pub fn execute(
        &mut self,
        operation: Operation,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Value> {
        match operation {
            Operation::Xci { path, action } => Ok(serde_json::to_value(xci_operation(
                &path, action, cancel, progress,
            )?)?),
            Operation::Extract {
                source,
                destination,
                section,
            } => self.extract(&source, &destination, section, cancel, progress),
            Operation::LibraryInfo { source } => self.inspect(&source),
            Operation::LibraryScan { directories } => self.scan(&directories, cancel, progress),
            Operation::ContentVerify { source } => verify_content(&source, cancel, progress),
            Operation::AutoLoadContent {
                application_directories,
                search_directories,
                updates,
                dlc,
            } => self.auto_load_content(
                &application_directories,
                &search_directories,
                updates,
                dlc,
                cancel,
                progress,
            ),
            Operation::RemoveUpdate {
                application_id,
                path,
            } => self.remove_update(application_id, &path),
            Operation::DiscoverUpdates { source } => self.discover_updates(&source),
            Operation::DiscoverDlc { source } => self.discover_dlc(&source),
            Operation::SelectUpdate {
                application_id,
                path,
            } => self.select_update(application_id, path.as_deref()),
            Operation::SelectDlc {
                application_id,
                containers,
            } => {
                self.loader
                    .selections()
                    .save_dlc(application_id & !0x1fff, &containers)?;
                Ok(serde_json::to_value(containers)?)
            }
            Operation::KeysVerify { source } => {
                jinnxd_catalog::verify_keys_file(&source)?;
                Ok(json!({ "valid": true }))
            }
            Operation::KeysInstall { source } => {
                jinnxd_catalog::install_keys(
                    &source,
                    &self.data_root.join("system"),
                    jinnxd_catalog::KeyInstallPolicy::AvailableFiles,
                )?;
                Ok(json!({ "installed": true }))
            }
            Operation::FirmwareVerify { source } => {
                let manager = self.firmware()?;
                Ok(version(manager.verify_with_keys(
                    &source,
                    self.loader.keys(),
                    self.options,
                )?))
            }
            Operation::FirmwareInstall { source } => {
                let mut manager = self.firmware()?;
                manager.install(&source, self.loader.keys(), self.options, &mut |_, _| {})?;
                Ok(version(
                    manager.current_version(self.loader.keys(), self.options)?,
                ))
            }
            Operation::FirmwareCurrent => {
                let mut manager = self.firmware()?;
                Ok(version(
                    manager.current_version(self.loader.keys(), self.options)?,
                ))
            }
            Operation::PurgeCache {
                application_id,
                kind,
            } => {
                let root = self
                    .applications
                    .application_directory(application_id)
                    .join("cache");
                Ok(purge_cache(&root, kind)?)
            }
            Operation::SaveList { space } => self.list_saves(space),
            Operation::SavePath { space, id } => {
                let (repository, _access) = self.claim_save(space, id)?;
                Ok(json!({ "path": repository.host_payload_path(space, id)? }))
            }
            Operation::SaveDelete { space, id } => {
                let (repository, _access) = self.claim_save(space, id)?;
                repository.delete(space, id)?;
                Ok(json!({ "deleted": true }))
            }
            Operation::SaveRepair { space } => self.repair_saves(space),
        }
    }
    fn extract(
        &mut self,
        source: &Path,
        destination: &Path,
        section: ExtractSection,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Value> {
        let filesystem: Arc<dyn jinnxd_filesystem::FileSystem> = match section {
            ExtractSection::ExeFs | ExtractSection::RomFs | ExtractSection::Logo => {
                let role = match section {
                    ExtractSection::ExeFs => NcaSectionRole::Code,
                    ExtractSection::RomFs => NcaSectionRole::Data,
                    _ => NcaSectionRole::Logo,
                };
                self.loader
                    .open_section_file_system(source, role, self.options)?
            }
            ExtractSection::AddOnContent(id) => {
                let choices = self.loader.inspect_add_on_content(source, self.options)?;
                let choice = choices
                    .into_iter()
                    .find(|choice| choice.title_id == id)
                    .ok_or(jinnxd_catalog::CatalogError::UnsupportedInput)?;
                let mut aoc = jinnxd_catalog::AddOnContentCatalog::with_selections(
                    self.loader.selections().clone(),
                );
                aoc.add(
                    id,
                    source.to_owned(),
                    Some(choice.nca_path),
                    false,
                    self.loader.keys_mut(),
                )?;
                let storage = aoc
                    .open_data(id, self.loader.keys(), self.options)?
                    .ok_or(jinnxd_catalog::CatalogError::UnsupportedInput)?;
                Arc::new(RomFileSystem::new(RomFsArchive::open(
                    StorageReader::new(storage),
                    RomFsLimits {
                        max_metadata_bytes: 64 << 20,
                        max_entries: 1 << 20,
                    },
                )?))
            }
        };
        Ok(serde_json::to_value(export_file_system(
            filesystem.as_ref(),
            destination,
            cancel,
            progress,
        )?)?)
    }
    fn discover_updates(&mut self, source: &Path) -> Result<Value> {
        let updates = self.loader.inspect_updates(source, self.options)?;
        Ok(Value::Array(updates.into_iter().map(|update| {
            json!({ "application_id": format!("{:016x}", update.metadata.application_id), "version": update.metadata.version, "path": update.path })
        }).collect()))
    }
    fn discover_dlc(&mut self, source: &Path) -> Result<Value> {
        let items = self.loader.inspect_add_on_content(source, self.options)?;
        Ok(Value::Array(items.into_iter().map(|item| {
            json!({ "title_id": format!("{:016x}", item.title_id), "container": item.container, "nca_path": item.nca_path })
        }).collect()))
    }
    fn select_update(&mut self, application_id: u64, path: Option<&Path>) -> Result<Value> {
        let base = application_id & !0x1fff;
        let mut updates = self.loader.selections().updates(base)?;
        if let Some(path) = path {
            let choices = self.loader.inspect_updates(path, self.options)?;
            if !choices
                .iter()
                .any(|choice| choice.metadata.application_id & !0x1fff == base)
            {
                return Err(jinnxd_catalog::CatalogError::UnsupportedInput.into());
            }
            let path = path.to_string_lossy().into_owned();
            if !updates.paths.contains(&path) {
                updates.paths.push(path.clone());
            }
            updates.select(path);
        } else {
            for kind in jinnxd_catalog::UpdateKind::ALL {
                updates.select_no_update(kind);
            }
        }
        self.loader.selections().save_updates(base, &updates)?;
        Ok(serde_json::to_value(updates)?)
    }
    /// Save operations share the FS server's recovered repository with guest sessions.
    fn save_repository(&self) -> Result<Arc<SaveRepository>> {
        let (_, repository) = jinnxd_services::filesystem::open_save_repository(
            EmulatedStorage::new(&self.data_root)?,
        )?;
        Ok(repository)
    }

    fn claim_save(&self, space: u8, id: u64) -> Result<(Arc<SaveRepository>, SaveAccess)> {
        let repository = self.save_repository()?;
        let (attribute, value) = repository.entry_by_id(space, id)?;
        if value.space() != space {
            return Err(FsError::TARGET_NOT_FOUND.into());
        }
        let access = SaveAccess::acquire(&self.data_root, SaveAccess::save_key(attribute, id))?;
        Ok((repository, access))
    }

    fn list_saves(&self, space: u8) -> Result<Value> {
        let entries = self.save_repository()?.list(space)?;
        Ok(Value::Array(entries.into_iter().map(|(attribute, value)| {
            let user = [u64::from_le_bytes(attribute.0[8..16].try_into().unwrap()), u64::from_le_bytes(attribute.0[16..24].try_into().unwrap())];
            json!({ "id": format!("{:016x}", value.save_id()), "program_id": format!("{:016x}", attribute.program_id()), "user_id": user, "kind": attribute.kind(), "space": value.space(), "state": value.state(), "size": value.size() })
        }).collect()))
    }
    fn repair_saves(&self, space: u8) -> Result<Value> {
        let repairs = self.save_repository()?.clean_up_save_data_in_space(space)?;
        Ok(Value::Array(repairs.into_iter().map(|repair| {
            json!({ "space": repair.space, "id": format!("{:016x}", repair.id), "error": repair.result.err().map(|error| error.to_string()) })
        }).collect()))
    }

    fn firmware(&self) -> Result<FirmwareManager> {
        Ok(FirmwareManager::new(
            InstalledCatalog::new(&self.data_root)?,
            self.data_root.join("tmp/firmware"),
        ))
    }
    fn inspect(&mut self, path: &Path) -> Result<Value> {
        let mut entries = Vec::new();
        for application in self.loader.inspect_library(path, self.options)? {
            let mut value = serde_json::to_value(&application)?;
            value["application_id"] = Value::String(format!("{:016x}", application.application_id));
            if application.application_id != 0 {
                let mut metadata = self.applications.metadata(application.application_id)?;
                metadata.title = Some(application.name.clone());
                self.applications
                    .save_metadata(application.application_id, &metadata)?;
                value["metadata"] = serde_json::to_value(metadata)?;
            }
            entries.push(value);
        }
        Ok(Value::Array(entries))
    }
}
fn verify_content(
    source: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<Value> {
    let report = jinnxd_catalog::verify_nup(source, cancel, &mut |file| {
        progress(Progress {
            current: file.current,
            total: Some(file.total),
            path: PathBuf::from(file.path),
            complete: file.current == file.total,
        });
    })?;
    let failures: Vec<_> = report
        .failures
        .iter()
        .map(|failure| json!({ "path": failure.path, "error": failure.error.to_string() }))
        .collect();
    let valid = failures.is_empty() && !report.cancelled;
    let report = json!({
        "valid": valid,
        "files": report.files,
        "failures": failures,
        "cancelled": report.cancelled,
    });
    if valid {
        Ok(report)
    } else {
        Err(Box::new(CheckFailed { report }))
    }
}
/// A check operation that found invalid content or was cancelled; the report says which.
#[derive(Debug)]
pub struct CheckFailed {
    pub report: Value,
}
impl std::fmt::Display for CheckFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the check did not pass; see its report")
    }
}
impl std::error::Error for CheckFailed {}
fn version(version: Option<jinnxd_catalog::SystemVersion>) -> Value {
    version.map_or(Value::Null,|v|json!({"major":v.major,"minor":v.minor,"micro":v.micro,"version":v.version_string,"title":v.version_title}))
}
fn purge_cache(root: &Path, kind: CacheKind) -> std::io::Result<Value> {
    let components = match kind {
        CacheKind::Cpu | CacheKind::CpuAll => &["cpu/0", "cpu/1"][..],
        CacheKind::Shader => &["shader"],
        CacheKind::Decompressed => &[jinnxd_catalog::NCA_CACHE_PART],
    };
    let mut roots = vec![root.to_owned()];
    if !matches!(kind, CacheKind::Decompressed) {
        match fs::read_dir(root.join(jinnxd_catalog::RELEASE_CACHE_PART)) {
            Ok(entries) => {
                for entry in entries {
                    let entry = entry?;
                    if entry.file_type()?.is_dir() {
                        roots.push(entry.path());
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    let mut removed = Vec::new();
    let mut errors = Vec::new();
    for directory in roots
        .iter()
        .flat_map(|root| components.iter().map(move |name| root.join(name)))
    {
        let rows = match fs::read_dir(directory) {
            Ok(rows) => rows,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        for row in rows {
            let row = row?;
            let path = row.path();
            let name = row.file_name().to_string_lossy().into_owned();
            let file_type = row.file_type()?;
            let selected = match kind {
                CacheKind::Shader => {
                    file_type.is_dir()
                        || name.ends_with(".toc")
                        || name.ends_with(".data")
                        || name == "static-programs.bin"
                }
                CacheKind::Decompressed => name.ends_with(".nca") || name.ends_with(".tmp"),
                CacheKind::Cpu | CacheKind::CpuAll => {
                    name.ends_with(".cache")
                        || name.ends_with(".ptc2")
                        || name.ends_with(".ptc2.remote")
                        || name.ends_with(".ptc2.compact")
                        || name.ends_with(".cbf2")
                        || (name.contains(".cbf2.") && name.ends_with(".tmp"))
                        || (matches!(kind, CacheKind::CpuAll)
                            && (name.ends_with(".info") || name.ends_with(".info.remote")))
                }
            };
            if !selected {
                continue;
            }
            let result = if file_type.is_dir() && !file_type.is_symlink() {
                fs::remove_dir_all(&path)
            } else {
                fs::remove_file(&path)
            };
            match result {
                Ok(()) => removed.push(path),
                Err(error) => errors.push(json!({"path":path,"error":error.to_string()})),
            }
        }
    }
    Ok(json!({"removed":removed,"errors":errors}))
}

#[cfg(test)]
mod tests;
