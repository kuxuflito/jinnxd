//! The asynchronous context `SendReportWithUser` returns
//! (`nn::prepo::detail::ipc::IAsyncContext`).
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{ReadableEvent, SchedulerWake, event_pair};

/// A send that has succeeded. Reports are not transmitted, so the send ends
/// within the request: the event is signaled before the client receives the
/// context.
pub(super) struct AsyncContext {
    event: ReadableEvent,
}
impl AsyncContext {
    pub(super) fn completed(wake: &SchedulerWake) -> Self {
        let (event, writable) = event_pair(wake);
        writable.signal();
        Self { event }
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            // GetSystemEvent
            0 => {
                let handle = crate::receiving_host(c.host)?
                    .export_readable_event(&self.event)
                    .map_err(|error| ServiceFault::Host(error.result_code()))?;
                ServiceReply {
                    copy_handles: vec![handle],
                    ..ServiceReply::default()
                }
            }
            // Cancel, which has nothing left to stop, and GetResult.
            1 | 2 => ServiceReply::default(),
            _ => unreachable!("the command table admits only 0 to 2"),
        })
    }
}
impl Service for AsyncContext {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id <= 2).then(|| CommandSpec {
            input_size: Some(0),
            ..CommandSpec::default()
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
