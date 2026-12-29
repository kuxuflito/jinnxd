use super::{MountSystemDictionary, NgcError, NgcService, SYSTEM_DICTIONARY_ID};
use crate::filesystem::ContentAccess;
use jinnxd_catalog::StorageId;
use jinnxd_content::{nca::NcaContentType, partition::PartitionError};
use jinnxd_ipc::ServiceFault;
use std::sync::Arc;

/// A missing installed dictionary selects the bundled policy; errors retain their channels.
fn dictionary_source(content: Arc<ContentAccess>) -> MountSystemDictionary {
    Arc::new(move || {
        match content.open_filesystem(
            SYSTEM_DICTIONARY_ID,
            StorageId::System,
            NcaContentType::PublicData,
        ) {
            Ok(filesystem) => Ok(filesystem),
            // Invalid partition magic is reported as a filesystem result code.
            // Other native failures (keys, missing section, host IO) propagate.
            Err(ServiceFault::Native(error))
                if matches!(
                    error.downcast_ref::<PartitionError>(),
                    Some(PartitionError::InvalidMagic)
                ) =>
            {
                Err(NgcError::Result(2 | (4644 << 9)))
            }
            Err(error) => Err(NgcError::Host(error)),
        }
    })
}
impl NgcService {
    pub(crate) fn from_content(content: Arc<ContentAccess>) -> Result<Self, NgcError> {
        Self::new(dictionary_source(content))
    }
}

#[cfg(test)]
#[path = "content_tests.rs"]
mod tests;
