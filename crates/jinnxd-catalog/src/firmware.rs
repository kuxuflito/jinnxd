use crate::{
    CatalogError, InstalledCatalog, KeyDiscovery, LaunchOptions, Result, StorageId, archive,
    firmware_package::{FirmwarePackage, copy_reader},
    metadata::ContentMetadata,
};
use jinnxd_content::{
    keys::KeySet,
    nca::{IntegrityPolicy, NcaContentType},
};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};
const SYSTEM_VERSION: u64 = 0x0100000000000809;
const SYSTEM_UPDATE: u64 = 0x0100000000000816;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SystemVersion {
    pub data: [u8; 0x100],
    pub major: u8,
    pub minor: u8,
    pub micro: u8,
    pub version_string: String,
    pub version_title: String,
}
impl SystemVersion {
    fn parse(bytes: [u8; 0x100]) -> Self {
        let text = |start: usize, size: usize| {
            bytes[start..start + size]
                .iter()
                .take_while(|&&b| b != 0)
                .map(|&b| if b.is_ascii() { b as char } else { '?' })
                .collect()
        };
        Self {
            data: bytes,
            major: bytes[0],
            minor: bytes[1],
            micro: bytes[2],
            version_string: text(0x68, 24),
            version_title: text(0x80, 128),
        }
    }

    fn baseline() -> Self {
        let mut data = [0; 0x100];
        data[0] = 3;
        data[4..8].copy_from_slice(&10u32.to_le_bytes());
        data[8..10].copy_from_slice(b"NX");
        data[0x28..0x50].copy_from_slice(b"7fbde2b0bba4d14107bf836e4643043d9f6c8e47");
        data[0x68..0x6d].copy_from_slice(b"3.0.0");
        data[0x80..0xa6].copy_from_slice(b"NintendoSDK Firmware for NX 3.0.0-10.0");
        Self::parse(data)
    }
}
/// The firmware version the runtime gives a game.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeVersion {
    pub version: SystemVersion,
    /// The version is the installed firmware's; false when the 3.0.0
    /// compatibility baseline stands in for missing firmware.
    pub installed: bool,
}
pub struct FirmwareManager {
    catalog: InstalledCatalog,
    scratch: PathBuf,
}
impl FirmwareManager {
    pub fn new(catalog: InstalledCatalog, scratch_directory: PathBuf) -> Self {
        Self {
            catalog,
            scratch: scratch_directory,
        }
    }
    pub fn verify(
        &self,
        source: &Path,
        keys: &mut KeySet,
        discovery: &KeyDiscovery,
        options: LaunchOptions,
    ) -> Result<Option<SystemVersion>> {
        discovery.reload(keys)?;
        self.verify_with_keys(source, keys, options)
    }
    /// The package checks are not completeness or authenticity validation: absent
    /// listed titles are allowed, meta-only titles are skipped, and present titles
    /// use their first non-meta archive and first CNMT content hash only.
    pub fn verify_with_keys(
        &self,
        source: &Path,
        keys: &KeySet,
        mut options: LaunchOptions,
    ) -> Result<Option<SystemVersion>> {
        if keys.key::<32>("header_key").is_none() {
            return Err(CatalogError::MissingHeaderKey);
        }
        options.integrity = IntegrityPolicy::Verify;
        if !source.is_dir() {
            let _ = fs::File::open(source)?;
            if source.extension().is_none_or(|e| e != "zip" && e != "xci") {
                return Ok(None);
            }
        }
        let mut package = FirmwarePackage::open(source)?;
        let zip = package.is_zip();
        let entries = package.entries()?;
        let mut groups: Vec<(u64, Vec<(NcaContentType, String)>)> = Vec::new();
        let mut update_meta = None;
        let mut version = None;
        for path in entries {
            let nca = archive::open_nca_reader(
                package.reader(&path, &self.scratch, options.max_file_bytes)?,
                keys,
                options.encoding,
                options.nca_limits,
            )?;
            if !zip
                && nca.info().program_id == SYSTEM_UPDATE
                && nca.info().content_type == NcaContentType::Meta
            {
                let meta = read_cnmt(&nca, keys, options)?;
                if meta.meta_type.0 == 3 {
                    update_meta = Some(meta)
                }
                continue;
            } else if !zip
                && nca.info().program_id == SYSTEM_VERSION
                && nca.info().content_type == NcaContentType::Data
            {
                version = Some(read_version(&nca, keys, options)?);
            }
            if let Some((_, list)) = groups
                .iter_mut()
                .find(|(title, _)| *title == nca.info().program_id)
            {
                list.push((nca.info().content_type, path));
            } else {
                groups.push((nca.info().program_id, vec![(nca.info().content_type, path)]));
            }
        }
        if zip {
            let Some((_, items)) = groups.iter().find(|(id, _)| *id == SYSTEM_UPDATE) else {
                return Err(CatalogError::MissingSystemUpdate);
            };
            let path = items
                .iter()
                .find(|(kind, _)| *kind == NcaContentType::Meta)
                .ok_or(CatalogError::MissingSystemUpdate)?
                .1
                .clone();
            let nca = archive::open_nca_reader(
                package.reader(&path, &self.scratch, options.max_file_bytes)?,
                keys,
                options.encoding,
                options.nca_limits,
            )?;
            let meta = read_cnmt(&nca, keys, options)?;
            if meta.meta_type.0 == 3 {
                update_meta = Some(meta);
                groups.retain(|(id, _)| *id != SYSTEM_UPDATE);
            }
        }
        let update_meta = update_meta.ok_or(CatalogError::MissingSystemUpdate)?;
        if zip && let Some((_, items)) = groups.iter().find(|(id, _)| *id == SYSTEM_VERSION) {
            let path = items
                .iter()
                .find(|(kind, _)| *kind != NcaContentType::Meta)
                .ok_or(CatalogError::InvalidFirmware(
                    "system version data not found",
                ))?
                .1
                .clone();
            let nca = archive::open_nca_reader(
                package.reader(&path, &self.scratch, options.max_file_bytes)?,
                keys,
                options.encoding,
                options.nca_limits,
            )?;
            version = Some(read_version(&nca, keys, options)?);
        }
        for entry in update_meta.meta {
            let Some((_, items)) = groups.iter().find(|(id, _)| *id == entry.title_id) else {
                continue;
            };
            if self.verify_title_content(&mut package, items, keys, options)? {
                groups.retain(|(id, _)| *id != entry.title_id);
            }
        }
        if !groups.is_empty() {
            return Err(CatalogError::UnrelatedFirmware(
                groups
                    .into_iter()
                    .flat_map(|(_, items)| items.into_iter().map(|(_, path)| path))
                    .collect(),
            ));
        }
        Ok(version)
    }
    fn verify_title_content(
        &self,
        package: &mut FirmwarePackage,
        items: &[(NcaContentType, String)],
        keys: &KeySet,
        options: LaunchOptions,
    ) -> Result<bool> {
        let Some(content) = items
            .iter()
            .find(|(kind, _)| *kind != NcaContentType::Meta)
            .map(|(_, path)| path)
        else {
            return Ok(true);
        };
        let meta_path = items
            .iter()
            .find(|(kind, _)| *kind == NcaContentType::Meta)
            .ok_or(CatalogError::InvalidFirmware(
                "content metadata archive not found",
            ))?
            .1
            .clone();
        let nca = archive::open_nca_reader(
            package.reader(&meta_path, &self.scratch, options.max_file_bytes)?,
            keys,
            options.encoding,
            options.nca_limits,
        )?;
        let meta = read_cnmt(&nca, keys, options)?;
        let expected = meta
            .content
            .first()
            .ok_or(CatalogError::InvalidFirmware(
                "content metadata has no content hash",
            ))?
            .hash;
        let mut reader = package.reader(content, &self.scratch, options.max_file_bytes)?;
        reader.seek(SeekFrom::Start(0))?;
        let mut hash = Sha256::new();
        let mut buffer = [0; 65536];
        loop {
            let n = reader.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            hash.update(&buffer[..n]);
        }
        Ok(hash.finalize().as_slice() == expected)
    }
    /// Installs without implicitly verifying. Runtime/CLI callers can present the
    /// verification result first. Staging failures retain registered content;
    /// finishing the installation deletes registered content before moving the
    /// staged content in.
    /// `progress` receives the archives copied and their total after each copy.
    pub fn install(
        &mut self,
        source: &Path,
        keys: &KeySet,
        options: LaunchOptions,
        progress: &mut dyn FnMut(u64, u64),
    ) -> Result<()> {
        let root = self.catalog.storage_directory(StorageId::System)?.unwrap();
        let temp = root.join("temp");
        let registered = root.join("registered");
        if temp.exists() {
            fs::remove_dir_all(&temp)?;
        }
        let mut package = FirmwarePackage::open(source)?;
        let zip = package.is_zip();
        let entries = package.entries()?;
        let total = entries.len() as u64;
        for (copied, path) in (1..).zip(entries) {
            let id = if zip {
                let cleaned = path.replace(".cnmt", "");
                let parts: Vec<_> = cleaned.split('/').collect();
                let name = if parts.last() == Some(&"00") {
                    parts.get(parts.len() - 2).copied().unwrap_or("")
                } else {
                    parts.last().copied().unwrap_or("")
                };
                if name.contains(['\\', ':']) || name == ".." || !name.ends_with(".nca") {
                    return Err(CatalogError::InvalidFirmware("invalid archive name"));
                }
                name.to_owned()
            } else {
                // Header parsing precedes creation of the staging entry for directory/XCI.
                let _ = archive::open_nca_reader(
                    package.reader(&path, &self.scratch, options.max_file_bytes)?,
                    keys,
                    options.encoding,
                    options.nca_limits,
                )?;
                format!(
                    "{}.nca",
                    Path::new(&path)
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .split('.')
                        .next()
                        .unwrap()
                )
            };
            copy_reader(
                package.reader(&path, &self.scratch, options.max_file_bytes)?,
                &temp.join(id).join("00"),
                !zip,
            )?;
            progress(copied, total);
        }
        if registered.exists() {
            fs::remove_dir_all(&registered)?;
        }
        fs::rename(&temp, &registered)?;
        self.catalog.refresh(keys, options)
    }
    pub fn current_version(
        &mut self,
        keys: &KeySet,
        options: LaunchOptions,
    ) -> Result<Option<SystemVersion>> {
        Self::current_version_in(&mut self.catalog, keys, options)
    }
    fn current_version_in(
        catalog: &mut InstalledCatalog,
        keys: &KeySet,
        mut options: LaunchOptions,
    ) -> Result<Option<SystemVersion>> {
        catalog.refresh(keys, options)?;
        options.integrity = IntegrityPolicy::Verify;
        for entry in catalog.locations(StorageId::System) {
            if entry.content_type != NcaContentType::Data {
                continue;
            }
            let path = catalog
                .paths()
                .to_host(&entry.content_path)?
                .ok_or(CatalogError::UnsupportedInput)?;
            let nca = archive::open_nca_reader(
                Box::new(fs::File::open(path)?),
                keys,
                options.encoding,
                options.nca_limits,
            )?;
            if nca.info().program_id == SYSTEM_VERSION
                && nca.info().content_type == NcaContentType::Data
            {
                return read_version(&nca, keys, options).map(Some);
            }
        }
        Ok(None)
    }

    /// Uses the 3.0.0 compatibility baseline only when no version title is installed.
    pub fn runtime_version_in(
        catalog: &mut InstalledCatalog,
        keys: &KeySet,
        options: LaunchOptions,
    ) -> Result<RuntimeVersion> {
        Ok(match Self::current_version_in(catalog, keys, options)? {
            Some(version) => RuntimeVersion {
                version,
                installed: true,
            },
            None => RuntimeVersion {
                version: SystemVersion::baseline(),
                installed: false,
            },
        })
    }
}
fn read_cnmt(nca: &archive::Nca, keys: &KeySet, options: LaunchOptions) -> Result<ContentMetadata> {
    let fs = archive::data_fs(nca, keys, options.encoding, IntegrityPolicy::Verify)?;
    let names: Vec<_> = archive::entries(fs.as_ref())?
        .into_iter()
        .filter(|n| n.ends_with(".cnmt"))
        .collect();
    if names.len() != 1 {
        return Err(CatalogError::InvalidFirmware(
            "expected exactly one CNMT file",
        ));
    }
    ContentMetadata::parse(&archive::read_file(
        fs.as_ref(),
        &format!("/{}", names[0]),
        16 << 20,
    )?)
}
fn read_version(
    nca: &archive::Nca,
    keys: &KeySet,
    options: LaunchOptions,
) -> Result<SystemVersion> {
    let fs = archive::data_fs(nca, keys, options.encoding, IntegrityPolicy::Verify)?;
    let file = fs.open_file("/file", jinnxd_filesystem::OpenMode::READ)?;
    let mut bytes = [0; 0x100];
    let mut reader = archive::FileReader::new(file);
    reader.read_exact(&mut bytes)?;
    Ok(SystemVersion::parse(bytes))
}
