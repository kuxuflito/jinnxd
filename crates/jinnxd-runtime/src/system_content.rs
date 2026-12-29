use jinnxd_catalog::StorageId;
use jinnxd_content::nca::NcaContentType;
use jinnxd_filesystem::{FsError, OpenMode};
use jinnxd_ipc::ServiceFault;
use jinnxd_services::{applet::seams::SystemContent, filesystem::ContentAccess};
use std::sync::Arc;

pub(crate) struct InstalledSystem {
    pub(crate) content: Arc<ContentAccess>,
    pub(crate) max_file_bytes: usize,
}
impl SystemContent for InstalledSystem {
    fn read_system_data(&self, title_id: u64, path: &str) -> Result<Option<Vec<u8>>, ServiceFault> {
        let Some(fs) =
            self.content
                .open_filesystem(title_id, StorageId::System, NcaContentType::Data)?
        else {
            return Ok(None);
        };
        let file = match fs.open_file(path, OpenMode::READ) {
            Ok(file) => file,
            Err(FsError::PATH_NOT_FOUND) => return Ok(None),
            Err(error) => return Err(native(error)),
        };
        let size = usize::try_from(file.size().map_err(native)?).map_err(native)?;
        if size > self.max_file_bytes {
            return Err(fault("system data file exceeds launch limit"));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(native)?;
        bytes.resize(size, 0);
        let mut offset = 0;
        while offset < size {
            let read = file
                .read(offset as i64, &mut bytes[offset..])
                .map_err(native)?;
            if read == 0 {
                return Err(fault("system data file ended before its reported size"));
            }
            offset += read;
        }
        Ok(Some(bytes))
    }
}
fn native(error: impl std::error::Error + Send + Sync + 'static) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}
fn fault(message: &'static str) -> ServiceFault {
    native(std::io::Error::other(message))
}
