//! `stpl:u`, StreamPlay, for Switch 2 applications.
//!
//! jinnxd has no StreamPlay streaming. Applications open a user session at
//! boot, read its connection state, which is zero, and wait on readable events
//! that never signal. Other commands are unsupported.
use super::wire;
use crate::guest_event::GuestEvent;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::Arc;

const OPEN_USER_SERVICE: u32 = 0;
const GET_REQUIRED_MEMORY_SIZE: u32 = 1;
const INITIALIZE: u32 = 2;
const FINALIZE: u32 = 3;
const GET_CONNECTION_STATE_CHANGED_EVENT: u32 = 7;
const GET_CONNECTION_STATE: u32 = 8;
const GET_SYSTEM_EVENT: u32 = 300;
const SET_CONFIGURATION: u32 = 510;
/// The memory each requested buffer takes. The console's size is not known; the client divides
/// its memory size by the reply, requires a positive quotient, and requires its memory size to be
/// page-aligned, which one page per buffer satisfies.
const MEMORY_UNIT_SIZE: u32 = 0x1000;

/// The `stpl:u` root. Command 0 opens a user service session.
pub(crate) struct StreamPlayService;

impl Service for StreamPlayService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == OPEN_USER_SERVICE).then(|| CommandSpec {
            input_size: Some(4),
            output_objects: 1,
            ..CommandSpec::default()
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        crate::receiving_host(c.host)
            .map(|server| {
                let wake = server.scheduler_wake();
                wire::object(Arc::new(StreamPlayUserSession {
                    system: GuestEvent::new(&wake),
                    connection_state: GuestEvent::new(&wake),
                }))
            })
            .unwrap_or_else(crate::fault_reply)
    }
}

/// A StreamPlay user session and its events, which nothing signals.
struct StreamPlayUserSession {
    system: GuestEvent,
    connection_state: GuestEvent,
}

impl StreamPlayUserSession {
    fn handle(&self, c: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let id = c.command_id;
        let server = || crate::receiving_host(c.host);
        Ok(match id {
            GET_REQUIRED_MEMORY_SIZE => {
                let count = u32::from_le_bytes(wire::input(c, 4)?);
                let size = count.max(1).saturating_mul(MEMORY_UNIT_SIZE);
                wire::data(size.to_le_bytes())
            }
            INITIALIZE | FINALIZE | SET_CONFIGURATION => ServiceReply::default(),
            GET_CONNECTION_STATE => wire::data(0u64.to_le_bytes()),
            GET_CONNECTION_STATE_CHANGED_EVENT => {
                wire::copy_handle(self.connection_state.handle(server()?)?)
            }
            GET_SYSTEM_EVENT => ServiceReply {
                data: vec![0; 16],
                copy_handles: vec![self.system.handle(server()?)?],
                ..ServiceReply::default()
            },
            _ => unreachable!("streamplay command {id} is not admitted"),
        })
    }
}

impl Service for StreamPlayUserSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        Some(match id {
            GET_REQUIRED_MEMORY_SIZE => CommandSpec {
                input_size: Some(8),
                ..CommandSpec::default()
            },
            INITIALIZE => CommandSpec {
                input_size: Some(16),
                send_pid: true,
                ..CommandSpec::default()
            },
            FINALIZE
            | GET_CONNECTION_STATE_CHANGED_EVENT
            | GET_CONNECTION_STATE
            | GET_SYSTEM_EVENT => CommandSpec {
                input_size: Some(0),
                ..CommandSpec::default()
            },
            SET_CONFIGURATION => CommandSpec {
                input_size: Some(16),
                ..CommandSpec::default()
            },
            _ => return None,
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
    fn close(&self) -> Result<(), ServiceFault> {
        let system = self.system.close();
        let connection_state = self.connection_state.close();
        system.and(connection_state)
    }
}
