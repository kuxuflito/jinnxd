//! `ILibraryAppletCreator`: library applet sessions and input storages.
use super::{
    super::{context::AppletContext, result, storage::StorageService},
    AppletId, LibraryAppletAccessor,
};
use crate::application::wire;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::Arc;

pub struct LibraryAppletCreator {
    context: Arc<AppletContext>,
}
impl LibraryAppletCreator {
    pub fn new(context: Arc<AppletContext>) -> LibraryAppletCreator {
        Self { context }
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            // The library applet mode (and the 20.0.0 thread id) is read and ignored.
            0 | 3 => {
                let id = AppletId::requested(wire::input_i32(c, 0)?);
                wire::input_i32(c, 4)?;
                if c.command_id == 3 {
                    wire::input_u64(c, 8)?;
                }
                wire::object(Arc::new(LibraryAppletAccessor::new(
                    id,
                    self.context.clone(),
                )?))
            }
            10 => {
                let size = wire::input_u64(c, 0)? as i64;
                if size <= 0 {
                    return Ok(ServiceReply::error(result::OBJECT_INVALID));
                }
                wire::object(Arc::new(StorageService::new(zeroed(size as u64)?, false)))
            }
            11 | 12 => {
                let (read_only, size_offset) = if c.command_id == 11 {
                    (wire::input_u64(c, 0)? & 1 == 0, 8)
                } else {
                    (false, 0)
                };
                let size = wire::input_u64(c, size_offset)? as i64;
                let handle = c.message.copy_handles().next().ok_or_else(|| {
                    wire::native("transfer memory storage request has no copy handle")
                })?;
                let host = crate::receiving_host(c.host)?;
                let memory = host.transfer_memory_from_handle(handle);
                // The size is checked before the looked-up object is used, and
                // this result leaves the handle open.
                if size <= 0 {
                    return Ok(ServiceReply::error(result::OBJECT_INVALID));
                }
                let memory = memory
                    .filter(|memory| memory.creator().is_some())
                    .ok_or_else(|| {
                        wire::native("copy handle is not a transfer memory with a creator process")
                    })?;
                let mut data = zeroed(memory.size())?;
                memory
                    .pages()
                    .read(0, &mut data)
                    .map_err(|error| ServiceFault::Native(Box::new(error)))?;
                host.close_handle(handle)?;
                wire::object(Arc::new(StorageService::new(data, read_only)))
            }
            _ => unreachable!("command table admits only creator commands"),
        })
    }
}
fn zeroed(size: u64) -> Result<Vec<u8>, ServiceFault> {
    let size = usize::try_from(size).map_err(|error| ServiceFault::Native(Box::new(error)))?;
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|error| ServiceFault::Native(Box::new(error)))?;
    data.resize(size, 0);
    Ok(data)
}
impl Service for LibraryAppletCreator {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0 | 3 | 10 | 11 | 12))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
