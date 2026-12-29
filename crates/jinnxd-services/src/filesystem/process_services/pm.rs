use super::{finish, native, u64_at};
use crate::receiving_host;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::KernelRegistry;
use std::sync::Arc;

pub(super) enum Interface {
    Information,
    DebugMonitor,
    Shell,
}
pub(super) struct ProcessManager {
    kernel: Arc<KernelRegistry>,
    interface: Interface,
}
impl ProcessManager {
    pub(super) fn new(kernel: Arc<KernelRegistry>, interface: Interface) -> Self {
        Self { kernel, interface }
    }
    fn handle(&self, context: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        match (&self.interface, context.command_id) {
            (Interface::Information, 0) => Ok(match self.kernel.process(u64_at(context, 0)?) {
                Some(process) => ServiceReply {
                    data: process.metadata.program_id.to_le_bytes().to_vec(),
                    ..ServiceReply::default()
                },
                None => ServiceReply::error(527),
            }),
            (Interface::DebugMonitor, 4) => Ok(
                match self
                    .kernel
                    .process_ids()
                    .into_iter()
                    .filter_map(|pid| self.kernel.process(pid))
                    .find(|process| process.metadata.creation_flags & 0x40 != 0)
                {
                    Some(process) => ServiceReply {
                        data: process.id.to_le_bytes().to_vec(),
                        ..ServiceReply::default()
                    },
                    None => ServiceReply::error(527),
                },
            ),
            (Interface::DebugMonitor, 65000) => {
                let process = self
                    .kernel
                    .process(u64_at(context, 0)?)
                    .ok_or_else(|| native("process query returned no kernel process"))?;
                let handle = receiving_host(context.host)?
                    .export_process(process)
                    .map_err(|error| {
                        ServiceFault::Native(Box::new(jinnxd_kernel::ProcessError::Kernel(error)))
                    })?;
                Ok(ServiceReply {
                    copy_handles: vec![handle],
                    ..ServiceReply::default()
                })
            }
            (Interface::Shell, 6) => Ok(ServiceReply {
                data: receiving_host(context.host)?
                    .process_id()
                    .to_le_bytes()
                    .to_vec(),
                ..ServiceReply::default()
            }),
            _ => unreachable!(),
        }
    }
}
impl Service for ProcessManager {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif
            && matches!(
                (&self.interface, id),
                (Interface::Information, 0)
                    | (Interface::DebugMonitor, 4 | 65000)
                    | (Interface::Shell, 6)
            ))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.handle(context))
    }
}
