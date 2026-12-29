use crate::{CatalogError, LaunchOptions, Result, archive};
use jinnxd_content::{keys::KeySet, nca::NcaContentType};
use jinnxd_filesystem::ContentPaths;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StorageId {
    None,
    Host,
    GameCard,
    System,
    User,
    SdCard,
}
impl StorageId {
    pub fn from_content_path(path: &str) -> Self {
        match path.split(':').next().unwrap_or("") {
            "@SystemContent" | "@System" => Self::System,
            "@UserContent" | "@User" => Self::User,
            "@SdCardContent" => Self::SdCard,
            "@Host" => Self::Host,
            "@GcApp" | "@GcS00000001" | "@upp" => Self::GameCard,
            _ => Self::None,
        }
    }
    pub(crate) fn alias(self) -> Option<&'static str> {
        match self {
            Self::System => Some("@SystemContent"),
            Self::User => Some("@UserContent"),
            Self::SdCard => Some("@SdCardContent"),
            _ => None,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocationEntry {
    pub content_path: String,
    pub flag: i32,
    pub title_id: u64,
    pub content_type: NcaContentType,
}
pub struct InstalledCatalog {
    paths: ContentPaths,
    locations: BTreeMap<StorageId, Vec<LocationEntry>>,
    installed_content: BTreeSet<(u64, u8)>,
}
impl InstalledCatalog {
    pub fn new(base: &Path) -> Result<Self> {
        Ok(Self {
            paths: ContentPaths::new(base)?,
            locations: Default::default(),
            installed_content: Default::default(),
        })
    }
    pub fn storage_directory(&self, storage: StorageId) -> Result<Option<PathBuf>> {
        match storage.alias() {
            Some(alias) => Ok(self.paths.to_host(&format!("{alias}:/"))?),
            None => Ok(None),
        }
    }
    pub fn paths(&self) -> &ContentPaths {
        &self.paths
    }
    /// Rebuild from the content layout on disk. Redirects are transient. A
    /// duplicate title/type fails the scan, including duplicates across storages.
    pub fn refresh(&mut self, keys: &KeySet, options: LaunchOptions) -> Result<()> {
        self.installed_content.clear();
        self.locations.clear();
        for storage in [StorageId::System, StorageId::User, StorageId::SdCard] {
            let root = self.storage_directory(storage)?.unwrap();
            let registered = root.join("registered");
            fs::create_dir_all(&registered)?;
            let mut locations = Vec::new();
            for entry in fs::read_dir(&registered)? {
                let path = entry?.path();
                if !path.is_dir() {
                    continue;
                }
                let files = fs::read_dir(&path)?
                    .map(|e| e.map(|e| e.path()))
                    .collect::<std::io::Result<Vec<_>>>()?;
                let first = files.into_iter().find(|p| p.is_file());
                if let Some(first) = first {
                    locations.push(self.add_installed(storage, &root, first, keys, options)?);
                }
            }
            for entry in fs::read_dir(&root)? {
                let path = entry?.path();
                if path.is_file() && path.extension().is_some_and(|e| e == "nca") {
                    locations.push(self.add_installed(storage, &root, path, keys, options)?);
                }
            }
            self.locations.insert(storage, locations);
        }
        Ok(())
    }
    fn add_installed(
        &mut self,
        storage: StorageId,
        root: &Path,
        path: PathBuf,
        keys: &KeySet,
        options: LaunchOptions,
    ) -> Result<LocationEntry> {
        let nca = archive::open_nca_reader(
            Box::new(fs::File::open(&path)?),
            keys,
            options.encoding,
            options.nca_limits,
        )?;
        let info = nca.info();
        let key = (info.program_id, info.content_type as u8);
        let relative = path
            .strip_prefix(root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let entry = LocationEntry {
            content_path: format!("{}:/{relative}", storage.alias().unwrap()),
            flag: 0,
            title_id: info.program_id,
            content_type: info.content_type,
        };
        if !self.installed_content.insert(key) {
            return Err(CatalogError::DuplicateInstalledContent {
                title_id: key.0,
                content_type: key.1,
            });
        }
        Ok(entry)
    }
    pub fn location(
        &self,
        title_id: u64,
        content_type: NcaContentType,
        storage: StorageId,
    ) -> Option<&LocationEntry> {
        self.locations
            .get(&storage)?
            .iter()
            .find(|e| e.title_id == title_id && e.content_type == content_type)
    }
    pub fn locations(&self, storage: StorageId) -> impl Iterator<Item = &LocationEntry> {
        self.locations.get(&storage).into_iter().flatten()
    }
    pub fn installed_storage(
        &self,
        title_id: u64,
        content_type: NcaContentType,
        storage: StorageId,
    ) -> StorageId {
        self.location(title_id, content_type, storage)
            .map_or(StorageId::None, |e| {
                StorageId::from_content_path(&e.content_path)
            })
    }
    pub fn content_path(
        &self,
        title_id: u64,
        storage: StorageId,
        content_type: NcaContentType,
        keys: &KeySet,
        options: LaunchOptions,
    ) -> Result<Option<String>> {
        let Some(entry) = self.location(title_id, content_type, storage) else {
            return Ok(None);
        };
        let Some(path) = self.paths.to_host(&entry.content_path)? else {
            return Ok(None);
        };
        if !path.is_file() {
            return Ok(None);
        }
        let nca = archive::open_nca_reader(
            Box::new(fs::File::open(path)?),
            keys,
            options.encoding,
            options.nca_limits,
        )?;
        Ok((nca.info().content_type == content_type).then(|| entry.content_path.clone()))
    }
    pub fn clear(&mut self, title_id: u64, content_type: NcaContentType, storage: StorageId) {
        if let Some(list) = self.locations.get_mut(&storage)
            && let Some(index) = list
                .iter()
                .position(|e| e.title_id == title_id && e.content_type == content_type)
        {
            list.remove(index);
        }
    }
    pub fn redirect(&mut self, storage: StorageId, entry: LocationEntry) {
        self.clear(entry.title_id, entry.content_type, storage);
        if let Some(list) = self.locations.get_mut(&storage) {
            if let Some(index) = list.iter().position(|e| *e == entry) {
                list.remove(index);
            }
            list.push(entry);
        }
    }
    pub fn remove_flag(&mut self, storage: StorageId, flag: i32) {
        if let Some(list) = self.locations.get_mut(&storage) {
            list.retain(|e| e.flag != flag)
        }
    }
}
pub fn font_title(name: &str) -> Option<(u64, &'static str)> {
    Some(match name {
        "FontStandard" => (0x0100000000000811, "nintendo_udsg-r_std_003.bfttf"),
        "FontChineseSimplified" => (0x0100000000000814, "nintendo_udsg-r_org_zh-cn_003.bfttf"),
        "FontExtendedChineseSimplified" => {
            (0x0100000000000814, "nintendo_udsg-r_ext_zh-cn_003.bfttf")
        }
        "FontKorean" => (0x0100000000000812, "nintendo_udsg-r_ko_003.bfttf"),
        "FontChineseTraditional" => (0x0100000000000813, "nintendo_udjxh-db_zh-tw_003.bfttf"),
        "FontNintendoExtended" => (0x0100000000000810, "nintendo_ext_003.bfttf"),
        _ => return None,
    })
}
