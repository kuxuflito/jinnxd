//! Kernel events a session hands to the guest.
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::{
    ReadableEvent, SchedulerWake, WritableEvent, event_pair, service_host::HostedServer,
};
use std::{
    fmt::Display,
    sync::{Mutex, Weak},
};

/// A kernel event a session hands to the guest. Its one handle in the
/// receiving server's table is made at the first request for it, copied to
/// every later request, and closed with the session; the guest's copies stay
/// valid. An event that nothing signals leaves its writable side unused.
pub(crate) struct GuestEvent {
    readable: ReadableEvent,
    writable: WritableEvent,
    exported: Mutex<Option<ServerHandle>>,
}

/// The event's handle in the table of the server that made it.
struct ServerHandle {
    server: Weak<HostedServer>,
    handle: u32,
}

impl GuestEvent {
    /// An unsignalled event.
    pub(crate) fn new(wake: &SchedulerWake) -> Self {
        let (readable, writable) = event_pair(wake);
        Self {
            readable,
            writable,
            exported: Mutex::new(None),
        }
    }
    pub(crate) fn signal(&self) {
        self.writable.signal();
    }
    pub(crate) fn clear(&self) {
        self.writable.clear();
    }
    /// The writable side, for a waiter that signals the event later.
    pub(crate) fn writable(&self) -> WritableEvent {
        self.writable.clone()
    }
    /// The event's handle in `server`'s table, made at the first call.
    pub(crate) fn handle(&self, server: &HostedServer) -> Result<u32, ServiceFault> {
        let mut exported = self.exported.lock().unwrap();
        if let Some(exported) = &*exported {
            return Ok(exported.handle);
        }
        let handle = server
            .export_readable_event(&self.readable)
            .map_err(|error| ServiceFault::Host(error.result_code()))?;
        *exported = Some(ServerHandle {
            server: server.downgrade(),
            handle,
        });
        Ok(handle)
    }
    /// Closes the event's handle if it was made. A server that has shut down
    /// has closed its table already.
    pub(crate) fn close(&self) -> Result<(), ServiceFault> {
        let Some(exported) = self.exported.lock().unwrap().take() else {
            return Ok(());
        };
        match exported.server.upgrade() {
            Some(server) => server.close_handle(exported.handle),
            None => Ok(()),
        }
    }
}

/// Closes the handle of every named event and returns the first failure. A
/// later failure cannot be returned with it, so it is logged under `target`
/// with the event's name.
pub(crate) fn close_all<'a, Name: Display>(
    target: &str,
    events: impl IntoIterator<Item = (Name, &'a GuestEvent)>,
) -> Result<(), ServiceFault> {
    let mut first = Ok(());
    for (name, event) in events {
        let Err(error) = event.close() else {
            continue;
        };
        if first.is_ok() {
            first = Err(error);
        } else {
            log::error!(target: target, "closing the handle of event {name} failed: {error:?}");
        }
    }
    first
}
