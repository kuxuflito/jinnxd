//! Events an HLE service waits on besides its sessions: the server runs the
//! event's handler when the event is signalled.
use super::{HostedOutcome, HostedServer, kernel_fault};
use crate::{KernelError, ReadableEvent};
use jinnxd_ipc::{ServiceFault, ServiceProfile};
use std::sync::Arc;

/// Work an HLE service does when an event it registered is signalled, for
/// example by its client.
pub trait HostedEventHandler: Send + Sync {
    /// Runs on the server's worker, which has cleared the event, so a signal
    /// during the call runs the handler again.
    fn signalled(&self) -> Result<(), ServiceFault>;
}

/// A registered event and its handler.
pub(super) struct HostedEvent {
    event: ReadableEvent,
    handler: Arc<dyn HostedEventHandler>,
}

impl HostedEvent {
    pub(super) fn wait_source(&self) -> Arc<crate::SyncObject> {
        self.event.wait_source()
    }
}

impl HostedServer {
    /// Adds `event` to this HLE server's handle table and wait set and returns
    /// its handle; `handler` runs each time the event is signalled until
    /// `unregister_event` removes it.
    pub fn register_event(
        &self,
        event: &ReadableEvent,
        handler: Arc<dyn HostedEventHandler>,
    ) -> Result<u32, KernelError> {
        if self.profile() != ServiceProfile::Hle {
            return Err(KernelError::InvalidCombination);
        }
        let handle = self.export_readable_event(event)?;
        self.state.lock().unwrap().events.insert(
            handle,
            HostedEvent {
                event: event.clone(),
                handler,
            },
        );
        // The worker rebuilds its wait set after its current wait ends.
        self.wake.signal();
        Ok(handle)
    }

    /// Removes a registered event from the wait set and closes its handle. Its
    /// handler does not run again.
    ///
    /// Call it only on the server's worker, while it dispatches a request or
    /// closes a session: the worker rebuilds its wait set before its next
    /// wait, so it never selects the removed handle.
    pub fn unregister_event(&self, handle: u32) -> Result<(), ServiceFault> {
        let removed = self.state.lock().unwrap().events.remove(&handle);
        if removed.is_none() {
            return Err(kernel_fault(KernelError::InvalidHandle));
        }
        drop(removed);
        self.close_handle(handle)
    }

    /// Clears the selected registered event and runs its handler; `None` when
    /// `handle` is no registered event. The caller holds the worker lock.
    pub(super) fn process_event(&self, handle: u32) -> Option<Result<HostedOutcome, ServiceFault>> {
        let (event, handler) = {
            let state = self.state.lock().unwrap();
            let registered = state.events.get(&handle)?;
            (registered.event.clone(), registered.handler.clone())
        };
        event.clear();
        Some(
            handler
                .signalled()
                .and_then(|()| self.reset_receive(self.pointer(0)).map_err(kernel_fault))
                .map(|()| HostedOutcome::EventHandled),
        )
    }
}
