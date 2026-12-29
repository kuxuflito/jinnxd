use super::*;
use jinnxd_ipc::{BufferArgument, BufferTransport};
use jinnxd_kernel::{event_pair, service_host::HostedServer};
use std::sync::Weak;

pub(super) struct BcatService;
impl Service for BcatService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 10100).then_some(CommandSpec {
            input_size: Some(0),
            output_objects: 1,
            ..CommandSpec::default()
        })
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            objects: vec![Some(Arc::new(ProgressService {
                event: Mutex::new(None),
            }))],
            ..ServiceReply::default()
        }
    }
}
struct SystemEvent {
    host: Weak<HostedServer>,
    read: u32,
    write: u32,
    closed: bool,
}
impl SystemEvent {
    fn new(host: &HostedServer) -> Result<Self, ServiceFault> {
        let (readable, writable) = event_pair(&host.scheduler_wake());
        let write = host
            .export_writable_event(&writable)
            .map_err(|_| native("BCAT event creation failed"))?;
        let read = match host.export_readable_event(&readable) {
            Ok(handle) => handle,
            Err(_) => {
                let _ = host.close_handle(write);
                return Err(native("BCAT event creation failed"));
            }
        };
        Ok(Self {
            host: host.downgrade(),
            read,
            write,
            closed: false,
        })
    }
    fn close(&mut self) -> Result<(), ServiceFault> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        if let Some(host) = self.host.upgrade() {
            host.close_handle(self.read)?;
            host.close_handle(self.write)?;
        }
        Ok(())
    }
}
struct ProgressService {
    event: Mutex<Option<SystemEvent>>,
}
impl ProgressService {
    fn invoke(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, Error> {
        if c.command_id == 0 {
            let mut event = self.event.lock().unwrap();
            if event.is_none() {
                *event = Some(SystemEvent::new(crate::receiving_host(c.host)?)?);
            }
            crate::stub!(class "ServiceBcat", "GetEvent");
            return Ok(ServiceReply {
                copy_handles: vec![event.as_ref().unwrap().read],
                ..ServiceReply::default()
            });
        }
        with_output(c, |region| {
            if region.size() < 0x200 {
                return Err(native("BCAT progress span is too short").into());
            }
            crate::stub!(class "ServiceBcat", "GetImpl");
            let mut bytes = [0; 0x200];
            bytes[..4].copy_from_slice(&9u32.to_le_bytes());
            region.write(0, &bytes)?;
            Ok(ServiceReply::default())
        })
    }
}
impl Service for ProgressService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        if p != Protocol::Cmif {
            return None;
        }
        Some(match id {
            0 => CommandSpec {
                input_size: Some(0),
                ..CommandSpec::default()
            },
            1 => CommandSpec {
                input_size: Some(0),
                buffers: vec![BufferArgument {
                    input: false,
                    transport: BufferTransport::Pointer {
                        fixed_size: Some(0x200),
                    },
                }],
                ..CommandSpec::default()
            },
            _ => return None,
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        publish(self.invoke(c))
    }
    fn close(&self) -> Result<(), ServiceFault> {
        if let Some(event) = self.event.lock().unwrap().as_mut() {
            event.close()?;
        }
        Ok(())
    }
}
impl Drop for ProgressService {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
