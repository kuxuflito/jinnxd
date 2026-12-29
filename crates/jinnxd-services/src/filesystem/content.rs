use jinnxd_catalog::{InstalledCatalog, LaunchOptions, StorageId};
use jinnxd_content::{
    GuestTarget,
    keys::KeySet,
    nca::{
        NcaArchive, NcaContentType, NcaEncoding, NcaEncryptionType, NcaSectionFormat,
        NcaSectionKeys, NcaSectionReader, NcaSectionRole,
    },
    partition::{PartitionArchive, PartitionLimits},
    romfs::{RomFsArchive, RomFsLimits},
};
use jinnxd_filesystem::{
    FileSystem, FsError, PartitionFileSystem, RomFileSystem, RomFsBuilder, Storage, StreamStorage,
};
use jinnxd_ipc::ServiceFault;
use std::io::{self, Read, Seek};
use std::sync::{Arc, Mutex, RwLock};

// NCM returns module 5, description 7 when no content metadata matches the title.
const CONTENT_META_NOT_FOUND: u32 = (7 << 9) | 5;
const MII_MODEL_TITLE_ID: u64 = 0x0100000000000802;
/// The top byte of a Switch 2 system data ID.
const SWITCH2_SYSTEM_DATA: u64 = 0x04;

pub struct ContentAccess {
    pub(super) catalog: Arc<Mutex<InstalledCatalog>>,
    pub(super) keys: Arc<RwLock<KeySet>>,
    pub(super) options: LaunchOptions,
}
impl ContentAccess {
    pub fn new(
        catalog: Arc<Mutex<InstalledCatalog>>,
        keys: Arc<RwLock<KeySet>>,
        options: LaunchOptions,
    ) -> Self {
        Self {
            catalog,
            keys,
            options,
        }
    }

    fn installed_path(
        &self,
        title_id: u64,
        storage: StorageId,
        kind: NcaContentType,
    ) -> Result<Option<String>, ServiceFault> {
        let catalog = self.catalog.lock().unwrap();
        let keys = self.keys.read().unwrap();
        catalog
            .content_path(title_id, storage, kind, &keys, self.options)
            .map_err(|error| ServiceFault::Native(Box::new(error)))
    }
    /// Returns `None` for an absent title or file; installed content failures propagate.
    pub fn open_filesystem(
        &self,
        title_id: u64,
        storage: StorageId,
        kind: NcaContentType,
    ) -> Result<Option<Arc<dyn FileSystem>>, ServiceFault> {
        let path = {
            let catalog = self.catalog.lock().unwrap();
            let Some(entry) = catalog.location(title_id, kind, storage) else {
                return Ok(None);
            };
            catalog
                .paths()
                .to_host(&entry.content_path)
                .map_err(|error| ServiceFault::Native(Box::new(error)))?
        };
        let path = path.ok_or_else(|| {
            ServiceFault::Native(Box::new(io::Error::new(
                io::ErrorKind::InvalidData,
                "installed content path is invalid",
            )))
        })?;
        let file = match std::fs::File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(ServiceFault::Native(Box::new(error))),
        };
        let keys = self.keys.read().unwrap();
        let nca = NcaArchive::open(
            file,
            self.options.encoding,
            keys.key("header_key"),
            self.options.nca_limits,
        )
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        if nca.info().content_type != kind {
            return Err(ServiceFault::Native(Box::new(io::Error::new(
                io::ErrorKind::InvalidData,
                "installed content archive has an unexpected content type",
            ))));
        }
        self.data_filesystem(nca, &keys).map(Some)
    }
    pub(super) fn open_data_reader<R: Read + Seek + Send + 'static>(
        &self,
        reader: R,
    ) -> Result<Arc<dyn FileSystem>, ServiceFault> {
        let keys = self.keys.read().unwrap();
        let nca = NcaArchive::open(
            reader,
            self.options.encoding,
            keys.key("header_key"),
            self.options.nca_limits,
        )
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        self.data_filesystem(nca, &keys)
    }
    fn data_filesystem<R: Read + Seek + Send + 'static>(
        &self,
        nca: NcaArchive<R>,
        keys: &KeySet,
    ) -> Result<Arc<dyn FileSystem>, ServiceFault> {
        let section = self.data_section(nca, keys)?;
        let filesystem: Arc<dyn FileSystem> = match section.format() {
            NcaSectionFormat::Pfs0 => Arc::new(PartitionFileSystem::new(
                PartitionArchive::open(
                    section,
                    PartitionLimits {
                        max_metadata_bytes: 16 << 20,
                        max_entries: 65536,
                    },
                )
                .map_err(|error| ServiceFault::Native(Box::new(error)))?,
            )),
            NcaSectionFormat::RomFs => Arc::new(RomFileSystem::new(
                RomFsArchive::open(
                    section,
                    RomFsLimits {
                        max_metadata_bytes: 64 << 20,
                        max_entries: 1 << 20,
                    },
                )
                .map_err(|error| ServiceFault::Native(Box::new(error)))?,
            )),
        };
        Ok(filesystem)
    }
    fn data_section<R: Read + Seek + Send + 'static>(
        &self,
        nca: NcaArchive<R>,
        keys: &KeySet,
    ) -> Result<NcaSectionReader<R>, ServiceFault> {
        let index = nca
            .section_index(NcaSectionRole::Data)
            .ok_or_else(|| ServiceFault::Native(Box::new(MissingDataSection)))?;
        let section_keys = if self.options.encoding == NcaEncoding::Decrypted
            || nca
                .sections()
                .nth(index)
                .is_some_and(|section| section.encryption == NcaEncryptionType::None)
        {
            NcaSectionKeys::None
        } else {
            keys.section_keys(nca.info())
                .map_err(|error| ServiceFault::Native(Box::new(error)))?
        };
        nca.open_section(index, section_keys, self.options.integrity)
            .map_err(|error| ServiceFault::Native(Box::new(error)))
    }
    /// `target` is the requesting program's: a Switch 2 program gets an empty
    /// RomFS for Switch 2 system data that is not installed.
    pub(super) fn installed_data_storage(
        &self,
        title_id: u64,
        storage: StorageId,
        target: GuestTarget,
    ) -> Result<Arc<dyn Storage>, ServiceFault> {
        let kind = {
            let catalog = self.catalog.lock().unwrap();
            if catalog.installed_storage(title_id, NcaContentType::Data, storage) != StorageId::None
            {
                NcaContentType::Data
            } else if catalog.installed_storage(title_id, NcaContentType::PublicData, storage)
                != StorageId::None
            {
                NcaContentType::PublicData
            } else {
                // Switch 1 firmware installs no Switch 2 system data, and
                // Switch 2 titles abort when theirs cannot be mounted.
                if target == GuestTarget::Nx2 && title_id >> 56 == SWITCH2_SYSTEM_DATA {
                    return Ok(Arc::new(RomFsBuilder::default().build()));
                }
                if storage == StorageId::System && title_id == MII_MODEL_TITLE_ID {
                    return Err(ServiceFault::Native(Box::new(MissingMiiModel)));
                }
                // The catalog has NCA locations, not a CNMT database. An existing
                // title can fail for other reasons; only an absent system title
                // establishes ContentMetaNotFound here.
                if storage == StorageId::System
                    && !catalog
                        .locations(storage)
                        .any(|entry| entry.title_id == title_id)
                {
                    return Err(ServiceFault::Native(Box::new(FsError::Horizon(
                        CONTENT_META_NOT_FOUND,
                    ))));
                }
                return Err(super::wire::native(
                    "installed system archive was not found",
                ));
            }
        };
        let switch_path = self
            .installed_path(title_id, storage, kind)?
            .ok_or_else(|| super::wire::native("installed content path was not found"))?;
        let path = self
            .catalog
            .lock()
            .unwrap()
            .paths()
            .to_host(&switch_path)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?
            .ok_or_else(|| super::wire::native("installed content path has no host mapping"))?;
        let file =
            std::fs::File::open(path).map_err(|error| ServiceFault::Native(Box::new(error)))?;
        let keys = self.keys.read().unwrap();
        let nca = NcaArchive::open(
            file,
            self.options.encoding,
            keys.key("header_key"),
            self.options.nca_limits,
        )
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        let reader = self.data_section(nca, &keys)?;
        StreamStorage::new(jinnxd_filesystem::ContentStream::new(reader))
            .map(|storage| Arc::new(storage) as Arc<dyn Storage>)
            .map_err(|error| ServiceFault::Native(Box::new(error)))
    }
}

#[derive(Debug)]
pub(super) struct MissingDataSection;
impl std::fmt::Display for MissingDataSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("installed NCA has no Data section")
    }
}
impl std::error::Error for MissingDataSection {}

/// Mii rendering requires model assets from installed firmware.
#[derive(Debug)]
pub struct MissingMiiModel;
impl std::fmt::Display for MissingMiiModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("This game requires Mii model assets. Install firmware to use Mii features in this game.")
    }
}
impl std::error::Error for MissingMiiModel {}
