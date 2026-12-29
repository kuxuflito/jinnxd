//! `chat:u`, GameChat, for Switch 2 applications.
//!
//! jinnxd has no GameChat. Applications built with newer SDKs open chat and
//! virtual camera shim sessions and wait in sm until the service exists, so it
//! exists: its chat session hands out an event that never signals because no
//! chat becomes active, and its virtual camera shim accepts child commands 0
//! to 5 with empty replies. Other commands are unsupported.
use super::wire;
use crate::guest_event::GuestEvent;
use jinnxd_ipc::{
    BufferArgument, BufferTransport, CommandSpec, Protocol, RequestContext, Service, ServiceFault,
    ServiceReply,
};
use std::sync::Arc;

const OPEN_SESSION: u32 = 0;
const GET_EVENT: u32 = 1;
const OPEN_VIRTUAL_CAMERA: u32 = 3;
const VIRTUAL_CAMERA_MAX_COMMAND: u32 = 5;
const GET_ROOM_INFO: u32 = 11;
const GET_ROOM_INFO_FOR_TEST: u32 = 12;
const ROOM_INFO_SIZE: u16 = 240;

/// The `chat:u` root (`nn::chat::IUserService`). Command 0 opens a chat
/// session, command 3 opens a virtual camera shim object, and commands 11/12
/// return an empty `RoomInfo` (no active GameChat room).
pub(crate) struct ChatService;

impl ChatService {
    fn write_empty_room_info(c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let range = c.buffers[0];
        let mut region = crate::receiving_host(c.host)?
            .acquire_writable_region(range.address, usize::from(ROOM_INFO_SIZE))?;
        let zeros = [0u8; ROOM_INFO_SIZE as usize];
        region.write(0, &zeros)?;
        region.commit()?;
        Ok(ServiceReply::default())
    }
}

impl Service for ChatService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol != Protocol::Cmif {
            return None;
        }
        Some(match id {
            // The request layout for command 0 is unknown, and the root reads
            // none of it.
            OPEN_SESSION => CommandSpec {
                output_objects: 1,
                ..CommandSpec::default()
            },
            OPEN_VIRTUAL_CAMERA => CommandSpec {
                input_size: Some(8),
                send_pid: true,
                output_objects: 1,
                ..CommandSpec::default()
            },
            GET_ROOM_INFO | GET_ROOM_INFO_FOR_TEST => CommandSpec {
                input_size: Some(0),
                buffers: vec![BufferArgument {
                    input: false,
                    transport: BufferTransport::Pointer {
                        fixed_size: Some(ROOM_INFO_SIZE),
                    },
                }],
                ..CommandSpec::default()
            },
            _ => return None,
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        match c.command_id {
            OPEN_SESSION => crate::receiving_host(c.host)
                .map(|server| {
                    wire::object(Arc::new(ChatSession {
                        event: GuestEvent::new(&server.scheduler_wake()),
                    }))
                })
                .unwrap_or_else(crate::fault_reply),
            OPEN_VIRTUAL_CAMERA => wire::object(Arc::new(VirtualCameraSession)),
            GET_ROOM_INFO | GET_ROOM_INFO_FOR_TEST => {
                Self::write_empty_room_info(c).unwrap_or_else(crate::fault_reply)
            }
            id => unreachable!("chat command {id} is not admitted"),
        }
    }
}

/// Virtual camera shim scoped object opened by `chat:u` command 3.
struct VirtualCameraSession;

impl Service for VirtualCameraSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id <= VIRTUAL_CAMERA_MAX_COMMAND).then(|| CommandSpec {
            input_size: Some(0),
            ..CommandSpec::default()
        })
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply::default()
    }
}

/// A chat session and its event, whose handle command 1 makes.
struct ChatSession {
    event: GuestEvent,
}

impl ChatSession {
    /// Command 1 (a u32, 2 in Mario Kart World 1.8.0): the session's event.
    fn event(&self, c: &RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let handle = self.event.handle(crate::receiving_host(c.host)?)?;
        Ok(wire::copy_handle(handle))
    }
}

impl Service for ChatSession {
    /// The request layout is unknown beyond its first u32, which the
    /// session does not read.
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && id == GET_EVENT).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.event(c).unwrap_or_else(crate::fault_reply)
    }
    fn close(&self) -> Result<(), ServiceFault> {
        self.event.close()
    }
}
