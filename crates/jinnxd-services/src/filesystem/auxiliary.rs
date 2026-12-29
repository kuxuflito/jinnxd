use super::{ContentAccess, wire::*};
use jinnxd_catalog::{LocationEntry, StorageId};
use jinnxd_content::nca::NcaContentType;
use jinnxd_ipc::{
    CommandSpec, Protocol, ReceivePlacement, RequestContext, Service, ServiceFault, ServiceReply,
};
use jinnxd_kernel::MemorySize;
use std::sync::Arc;

pub struct SplService {
    memory_size: MemorySize,
    memory_configuration: u64,
}
impl SplService {
    pub fn new(memory_size: MemorySize, memory_configuration: u64) -> Self {
        Self {
            memory_size,
            memory_configuration,
        }
    }
    fn handle(&self, context: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let item = u32_at(context, 0)?;
        if item == 17 {
            return Ok(ServiceReply::error((101 << 9) | 26));
        }
        let (result, value) = match item {
            1 | 7 | 11 => (0, 0),
            2 => (
                0,
                match self.memory_size {
                    MemorySize::GiB8 => 9,
                    MemorySize::GiB6 => 4,
                    _ => 0,
                },
            ),
            5 => (0, 0),
            6 => (0, 1),
            10 => (0, self.memory_configuration),
            3 | 4 | 8 | 12..=16 => ((1 << 9) | 26, 0),
            _ => ((2 << 9) | 26, 0),
        };
        Ok(ServiceReply {
            result,
            data: value.to_le_bytes().to_vec(),
            ..ServiceReply::default()
        })
    }
}
impl Service for SplService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(context))
    }
}

pub struct RandomService;
impl RandomService {
    pub fn new() -> Self {
        Self
    }
    fn handle(&self, context: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let range = output(context)?;
        let size = usize::try_from(range.size)
            .ok()
            .filter(|&size| size <= i32::MAX as usize)
            .ok_or_else(|| native("random buffer exceeds host array"))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| native("random buffer allocation failed"))?;
        bytes.resize(size, 0);
        getrandom::getrandom(&mut bytes).map_err(|error| {
            ServiceFault::Native(Box::new(std::io::Error::other(error.to_string())))
        })?;
        context
            .host
            .write(range.address, &bytes)
            .map_err(ServiceFault::Host)?;
        Ok(ServiceReply::default())
    }
}
impl Default for RandomService {
    fn default() -> Self {
        Self::new()
    }
}
impl Service for RandomService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(context))
    }
}

pub struct LocationResolverManager {
    content: Arc<ContentAccess>,
}
impl LocationResolverManager {
    pub fn new(content: Arc<ContentAccess>) -> Self {
        Self { content }
    }
}
impl Service for LocationResolverManager {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish((|| {
            let storage = *context
                .data
                .first()
                .ok_or_else(|| native("truncated location resolver storage"))?;
            Ok(ServiceReply {
                objects: vec![Some(Arc::new(LocationResolver {
                    content: self.content.clone(),
                    storage,
                }))],
                ..ServiceReply::default()
            })
        })())
    }
}
struct LocationResolver {
    content: Arc<ContentAccess>,
    storage: u8,
}
pub(super) fn storage_id(id: u8) -> Result<StorageId, ServiceFault> {
    // Location dictionaries exist only for the three installed storages.
    match id {
        3 => Ok(StorageId::System),
        4 => Ok(StorageId::User),
        5 => Ok(StorageId::SdCard),
        _ => Err(native("location storage dictionary key was not found")),
    }
}
fn utf8_pointer(context: &mut RequestContext<'_>) -> Result<String, ServiceFault> {
    let range = context
        .message
        .pointers()
        .next()
        .ok_or_else(|| native("missing content path pointer"))?;
    let mut bytes = Vec::new();
    for offset in 0..u64::from(range.size) {
        let mut byte = [0];
        context
            .host
            .read(range.address + offset, &mut byte)
            .map_err(ServiceFault::Host)?;
        if byte[0] == 0 {
            break;
        }
        bytes.push(byte[0]);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}
impl LocationResolver {
    fn content_path(
        &self,
        title: u64,
        kind: NcaContentType,
    ) -> Result<Option<String>, ServiceFault> {
        let catalog = self.content.catalog.lock().unwrap();
        let keys = self.content.keys.read().unwrap();
        catalog
            .content_path(
                title,
                storage_id(self.storage)?,
                kind,
                &keys,
                self.content.options,
            )
            .map_err(|error| ServiceFault::Native(Box::new(error)))
    }
    fn handle(&self, context: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let id = context.command_id;
        if matches!(id, 9 | 11) {
            self.content
                .catalog
                .lock()
                .unwrap()
                .remove_flag(storage_id(self.storage)?, 1);
        } else {
            let title = u64_at(context, 0)?;
            match id {
                0 | 2 | 3 | 4 | 7 => {
                    // Resolution ignores the requested kind, including both Data attempts.
                    for _ in 0..if id == 4 { 2 } else { 1 } {
                        if let Some(path) = self
                            .content_path(title, NcaContentType::Program)?
                            .filter(|path| !path.trim().is_empty())
                        {
                            let range = context
                                .message
                                .receive_list(ReceivePlacement::AfterRawData)
                                .map_err(|_| native("invalid content path receive list"))?
                                .next()
                                .ok_or_else(|| native("missing content path receive list"))?;
                            context
                                .host
                                .write(range.address, path.as_bytes())
                                .map_err(ServiceFault::Host)?;
                            return Ok(ServiceReply::default());
                        }
                    }
                    return Ok(ServiceReply::error((if id == 0 { 2 } else { 5 }) * 512 + 8));
                }
                1 | 5 | 6 | 8 | 10 => {
                    let content_path = utf8_pointer(context)?;
                    let content_type = match id {
                        1 | 10 => NcaContentType::Program,
                        5 => NcaContentType::Control,
                        _ => NcaContentType::Manual,
                    };
                    self.content.catalog.lock().unwrap().redirect(
                        storage_id(self.storage)?,
                        LocationEntry {
                            content_path,
                            flag: if id == 1 { 0 } else { 1 },
                            title_id: title,
                            content_type,
                        },
                    );
                }
                12..=15 => {
                    // Every deletion command checks and deletes Manual content.
                    self.content_path(title, NcaContentType::Manual)?;
                    self.content.catalog.lock().unwrap().clear(
                        title,
                        NcaContentType::Manual,
                        storage_id(self.storage)?,
                    );
                }
                _ => unreachable!(),
            }
        }
        Ok(ServiceReply::default())
    }
}
impl Service for LocationResolver {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id <= 15).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(context))
    }
}
