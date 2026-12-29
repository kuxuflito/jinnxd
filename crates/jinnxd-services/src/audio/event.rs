//! Receiving-process event handles shared by audio services.
use super::wire;
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::{ReadableEvent, WritableEvent, event_pair, service_host::HostedServer};
use std::sync::{Arc, Mutex, Weak};
struct Handles {
    host: Weak<HostedServer>,
    read: u32,
    write: u32,
}
pub(super) struct AudioEvent {
    pub readable: ReadableEvent,
    pub writable: WritableEvent,
    handles: Mutex<Option<Handles>>,
}
impl AudioEvent {
    pub(super) fn new(wake: &jinnxd_kernel::SchedulerWake) -> Arc<Self> {
        let (readable, writable) = event_pair(wake);
        Arc::new(Self {
            readable,
            writable,
            handles: Mutex::new(None),
        })
    }
    pub(super) fn attach(&self, host: &HostedServer) -> Result<u32, ServiceFault> {
        let mut handles = self.handles.lock().unwrap();
        if let Some(handles) = &*handles {
            return Ok(handles.read);
        }
        let write = host
            .export_writable_event(&self.writable)
            .map_err(|_| wire::native("audio event handle allocation failed"))?;
        let read = match host.export_readable_event(&self.readable) {
            Ok(read) => read,
            Err(_) => {
                let _ = host.close_handle(write);
                return Err(wire::native("audio event handle allocation failed"));
            }
        };
        *handles = Some(Handles {
            host: host.downgrade(),
            read,
            write,
        });
        Ok(read)
    }
    pub fn handle(&self) -> Option<u32> {
        self.handles
            .lock()
            .unwrap()
            .as_ref()
            .map(|handles| handles.read)
    }
    pub fn close(&self) {
        if let Some(handles) = self.handles.lock().unwrap().take()
            && let Some(host) = handles.host.upgrade()
        {
            let _ = host.close_handle(handles.read);
            let _ = host.close_handle(handles.write);
        }
    }
}
impl Drop for AudioEvent {
    fn drop(&mut self) {
        self.close();
    }
}
