use super::{ContentAccess, MissingDataSection, wire::native};
use jinnxd_catalog::CatalogError;
use jinnxd_content::partition::PartitionError;
use jinnxd_filesystem::{FileStorage, FileSystem, FsError, OpenMode, StorageReader};
use jinnxd_ipc::{RequestContext, ServiceFault, ServiceReply};
use std::{path::Path, sync::Arc};

impl ContentAccess {
    pub(super) fn open_path(&self, switch_path: &str) -> Result<Arc<dyn FileSystem>, ServiceFault> {
        let path = self
            .catalog
            .lock()
            .unwrap()
            .paths()
            .to_host(switch_path)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?
            .ok_or_else(|| native("content path has no host mapping"))?;
        if path.is_file() {
            // The HLE caller opens the host file before checking its extension.
            let file = std::fs::File::open(&path)
                .map_err(|error| ServiceFault::Native(Box::new(error)))?;
            return match extension(&path).as_str() {
                ".nca" => self.open_data_reader(file),
                ".nsp" => self.package(&path),
                _ => Err(ServiceFault::Native(Box::new(FsError::fs(6001)))),
            };
        }
        let full_path = path.to_string_lossy();
        if !full_path.contains('.') {
            return Err(ServiceFault::Native(Box::new(FsError::PATH_NOT_FOUND)));
        }
        let mut archive = path
            .parent()
            .ok_or_else(|| native("content archive parent is absent"))?;
        while extension(archive).is_empty() {
            archive = archive
                .parent()
                .ok_or_else(|| native("content archive parent is absent"))?;
        }
        if extension(archive) != ".nsp" || !archive.is_file() {
            return Err(ServiceFault::Native(Box::new(FsError::PATH_NOT_FOUND)));
        }
        let package = self.package(archive)?;
        let filename = full_path
            .replace(archive.to_string_lossy().as_ref(), "")
            .trim_start_matches('\\')
            .to_owned();
        // Absolute filenames stay unchanged. Relative filenames gain a './'
        // prefix before the partition filesystem removes the leading byte.
        if filename.bytes().any(|byte| b":*?<>|".contains(&byte)) {
            return Err(ServiceFault::Native(Box::new(FsError::fs(6004))));
        }
        let filename = if filename.starts_with('/') {
            filename
        } else if filename.is_empty() {
            return Err(ServiceFault::Native(Box::new(FsError::PATH_NOT_FOUND)));
        } else {
            format!(
                ".{}",
                jinnxd_filesystem::normalize(&filename)
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?
            )
        };
        let file = package
            .open_file(&filename, OpenMode::READ)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        self.open_data_reader(StorageReader::new(Arc::new(FileStorage::new(file))))
    }
    fn package(&self, path: &Path) -> Result<Arc<dyn FileSystem>, ServiceFault> {
        let package = jinnxd_catalog::open_package(path)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        jinnxd_catalog::import_tickets(package.as_ref(), &mut self.keys.write().unwrap())
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        Ok(package)
    }
}

fn extension(path: &Path) -> String {
    let filename = path.file_name().unwrap_or_default().to_string_lossy();
    filename
        .rfind('.')
        .filter(|&index| index + 1 < filename.len())
        .map_or_else(String::new, |index| filename[index..].to_owned())
}

pub(super) fn read_path(context: &mut RequestContext<'_>) -> Result<String, ServiceFault> {
    let pointer = context
        .message
        .pointers()
        .next()
        .ok_or_else(|| native("missing content path pointer"))?;
    let mut bytes = Vec::new();
    for offset in 0..u64::from(pointer.size) {
        let mut byte = [0];
        context
            .host
            .read(pointer.address + offset, &mut byte)
            .map_err(ServiceFault::Host)?;
        if byte[0] == 0 {
            break;
        }
        bytes.push(byte[0]);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

pub(super) fn reply_fault(fault: ServiceFault) -> ServiceReply {
    if let ServiceFault::Native(error) = &fault {
        let result = if let Some(FsError::Horizon(result)) = error.downcast_ref::<FsError>() {
            Some(*result)
        } else if error.is::<MissingDataSection>() {
            Some(2 | (1001 << 9))
        } else if matches!(
            error.downcast_ref::<PartitionError>(),
            Some(PartitionError::InvalidMagic)
        ) || matches!(
            error.downcast_ref::<CatalogError>(),
            Some(CatalogError::Partition(PartitionError::InvalidMagic))
        ) {
            Some(2 | (4644 << 9))
        } else if let Some(CatalogError::Fs(FsError::Horizon(result))) =
            error.downcast_ref::<CatalogError>()
        {
            Some(*result)
        } else {
            None
        };
        if let Some(result) = result {
            return ServiceReply::error(result);
        }
    }
    ServiceReply {
        fault: Some(fault),
        ..ServiceReply::default()
    }
}
