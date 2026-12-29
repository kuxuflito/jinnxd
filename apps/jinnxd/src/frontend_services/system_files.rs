//! Keys and firmware for the setup steps and the Keys and firmware page: the
//! installed status, the key install, and reading and installing firmware,
//! with typed results.
use jinnxd_catalog::{CatalogError, FirmwareManager, InstalledCatalog, LaunchOptions};
use jinnxd_content::keys::KeySet;
use jinnxd_host::frontend::services::{SystemFilesFailure, SystemFilesStatus};
use std::{
    io,
    path::{Path, PathBuf},
};

const PROD_KEYS: &str = "prod.keys";
const LOG: &str = "Application";

/// Where the data folder keeps its keys and firmware.
pub(super) struct SystemFiles<'a> {
    pub(super) data: &'a Path,
    /// The keys file the settings name, when there is one.
    pub(super) keys_file: Option<&'a Path>,
}
impl SystemFiles<'_> {
    fn keys_folder(&self) -> PathBuf {
        self.data.join("system")
    }
    fn firmware(&self) -> Result<FirmwareManager, CatalogError> {
        Ok(FirmwareManager::new(
            InstalledCatalog::new(self.data)?,
            self.data.join("tmp/firmware"),
        ))
    }
    /// Keys are installed when `prod.keys` is in the keys folder or the
    /// settings name a keys file that exists. The firmware version is read
    /// from the installed contents with `keys`; firmware they cannot read
    /// counts as none.
    pub(super) fn status(&self, keys: &KeySet, options: LaunchOptions) -> SystemFilesStatus {
        let installed = self.keys_folder().join(PROD_KEYS).is_file()
            || self.keys_file.is_some_and(Path::is_file);
        let firmware = self
            .firmware()
            .and_then(|mut manager| manager.current_version(keys, options))
            .map_err(
                |error| log::warn!(target: LOG, "Couldn't read the installed firmware: {error}"),
            )
            .ok()
            .flatten()
            .map(|version| version.version_string);
        SystemFilesStatus {
            keys: installed,
            firmware,
        }
    }
    /// Installs keys through the catalog's checked staging and publication path.
    pub(super) fn install_keys(&self, source: &Path) -> Result<(), SystemFilesFailure> {
        jinnxd_catalog::install_keys(source, &self.keys_folder(), jinnxd_catalog::KeyInstallPolicy::ProductionKeys).map_err(|failure| {
            log::error!(target: LOG, "Couldn't install keys from \"{}\": {failure}", source.display());
            match failure {
                CatalogError::MissingProdKeys => SystemFilesFailure::NoProdKeys,
                CatalogError::KeyRead(_) => SystemFilesFailure::CouldNotReadKeys,
                CatalogError::Io(error) if error.kind() != io::ErrorKind::NotFound => {
                    write_failure(&error, SystemFilesFailure::CouldNotInstallKeys)
                }
                CatalogError::KeyInstallRollback { .. } => SystemFilesFailure::CouldNotInstallKeys,
                _ => SystemFilesFailure::CouldNotReadKeys,
            }
        })?;
        log::info!(target: LOG, "Keys installed from \"{}\".", source.display());
        Ok(())
    }
    /// The version a firmware folder, ZIP or XCI installs.
    pub(super) fn read_firmware(
        &self,
        source: &Path,
        keys: &KeySet,
        options: LaunchOptions,
    ) -> Result<String, SystemFilesFailure> {
        let read = self
            .firmware()
            .and_then(|manager| manager.verify_with_keys(source, keys, options));
        match read {
            Ok(Some(version)) if !version.version_string.is_empty() => Ok(version.version_string),
            Ok(_) => Err(SystemFilesFailure::CouldNotReadFirmware),
            Err(error) => {
                log::error!(target: LOG, "Couldn't read firmware \"{}\": {error}", source.display());
                Err(match &error {
                    CatalogError::MissingHeaderKey => SystemFilesFailure::KeysNeeded,
                    CatalogError::Io(io) if io.kind() == io::ErrorKind::StorageFull => {
                        SystemFilesFailure::NotEnoughSpace
                    }
                    _ => SystemFilesFailure::CouldNotReadFirmware,
                })
            }
        }
    }
    /// Installs firmware `read_firmware` read. `progress` gets the whole
    /// percent done after each archive copied.
    pub(super) fn install_firmware(
        &self,
        source: &Path,
        keys: &KeySet,
        options: LaunchOptions,
        progress: &mut dyn FnMut(u8),
    ) -> Result<(), SystemFilesFailure> {
        let installed = self.firmware().and_then(|mut manager| {
            manager.install(source, keys, options, &mut |copied, total| {
                progress((copied * 100 / total.max(1)).min(100) as u8)
            })
        });
        installed.map_err(|error| {
            log::error!(target: LOG, "Couldn't install firmware \"{}\": {error}", source.display());
            match &error {
                CatalogError::MissingHeaderKey => SystemFilesFailure::KeysNeeded,
                // The package went missing or unreadable: not a write failure.
                CatalogError::Io(io) if io.kind() == io::ErrorKind::NotFound => {
                    SystemFilesFailure::CouldNotReadFirmware
                }
                CatalogError::Io(io) => {
                    write_failure(io, SystemFilesFailure::CouldNotInstallFirmware)
                }
                _ => SystemFilesFailure::CouldNotReadFirmware,
            }
        })?;
        log::info!(target: LOG, "Firmware installed from \"{}\".", source.display());
        Ok(())
    }
}

/// A full disk, or else the install's own failure.
fn write_failure(error: &io::Error, otherwise: SystemFilesFailure) -> SystemFilesFailure {
    if error.kind() == io::ErrorKind::StorageFull {
        SystemFilesFailure::NotEnoughSpace
    } else {
        otherwise
    }
}
