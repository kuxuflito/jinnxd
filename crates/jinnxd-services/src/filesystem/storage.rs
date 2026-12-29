use super::wire::*;
use jinnxd_filesystem::{FsError, ReadBuffer, Storage};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::{Arc, Mutex};

pub struct StorageService {
    storage: Mutex<Option<Arc<dyn Storage>>>,
    xc2_menu_fix: bool,
}
impl StorageService {
    pub fn new(storage: Arc<dyn Storage>, xc2_menu_fix: bool) -> Self {
        Self {
            storage: Mutex::new(Some(storage)),
            xc2_menu_fix,
        }
    }
    fn handle(&self, context: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        if context.command_id == 4 {
            let owner = self.storage.lock().unwrap();
            let storage = owner
                .as_ref()
                .ok_or_else(|| native("closed storage object"))?;
            let (mut reply, size) = match storage.size() {
                Ok(size) => (ServiceReply::default(), size),
                Err(error) => (fs_error(error), 0),
            };
            reply.data = size.to_le_bytes().to_vec();
            return Ok(reply);
        }
        let offset = u64_at(context, 0)? as i64;
        let requested = u64_at(context, 8)?;
        let Some(buffer) = context
            .message
            .buffers(jinnxd_ipc::BufferKind::Receive)
            .next()
        else {
            return Ok(ServiceReply::default());
        };
        let range = jinnxd_ipc::BufferRange {
            address: buffer.address,
            size: buffer.size,
        };
        let size = requested.min(range.size) as i64;
        let mut output = ReadOutput::acquire(context, range)?;
        let operation = (|| {
            let result = if offset < 0 {
                Err(FsError::fs(6061))
            } else if size < 0 || size as u64 > output.size() as u64 {
                Err(FsError::fs(6062))
            } else {
                let owner = self.storage.lock().unwrap();
                let storage = owner
                    .as_ref()
                    .ok_or_else(|| native("closed storage object"))?;
                let mut destination = ReadBuffer::new(&mut output);
                retry_integrity(|| storage.read_into(offset, destination.slice(..size as usize)))
            };
            // Report data verification failure (2002-4604).
            if matches!(&result, Err(FsError::Horizon(code)) if *code == (4604 << 9) | 2) {
                log::error!(
                    target: "ServiceFs",
                    "Read: Encountered corrupted data in filesystem storage @ offset 0x{offset:08X}, size 0x{size:08X}. Please redump the current game and/or update from your console."
                );
            }
            if self.xc2_menu_fix && !matches!(&result, Err(FsError::HostFailure(_))) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Ok(match result {
                Ok(()) => ServiceReply::default(),
                Err(error) => fs_error(error),
            })
        })();
        output.commit()?;
        operation
    }
}
impl Service for StorageService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 0 | 4)).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(context))
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.storage.lock().unwrap().take();
        Ok(())
    }
}
