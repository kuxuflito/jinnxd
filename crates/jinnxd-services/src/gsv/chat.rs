//! GameChat's graphics session (gsv command 1202), for `nn::chat::gsv`.
//!
//! jinnxd has no GameChat: the session exists so the SDK initializes, and
//! its event never signals because no chat ever becomes active.
use super::{
    gpu::Events,
    protocol::{self, Request, Word},
    tipc,
};
use crate::application::wire;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};

/// The event id command 1 reports; `nn::chat::gsv::Initialize` aborts on an
/// id above 0x3ff.
const EVENT_ID: u32 = 0;
const CLOSE_VIRTUAL_DISPLAY: u32 = 102;
const CLOSE_VIRTUAL_DISPLAY_BYTES: usize = 8;
const OPEN_VIRTUAL_DISPLAY: u32 = 103;
const OPEN_VIRTUAL_DISPLAY_BYTES: usize = 12;

#[derive(Default)]
pub(super) struct ChatSession {
    events: Events,
}

impl ChatSession {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            // `GetEventId`: the id command 11 then names.
            1 => wire::data(EVENT_ID.to_le_bytes()),
            // `GetEvent {u32 id}`: the event the SDK attaches as a system
            // event.
            11 => {
                let Word(id) = protocol::decode(c)?;
                wire::copy_handle(self.events.handle(c, id)?)
            }
            // Virtual display open (`[u64 name, u32 slot]`) and close
            // (`[u64 name]`): GameChat never presents, so no virtual display
            // state is needed.
            CLOSE_VIRTUAL_DISPLAY | OPEN_VIRTUAL_DISPLAY => ServiceReply::default(),
            _ => unreachable!("chat session command {} is not admitted", c.command_id),
        })
    }
}

impl Service for ChatSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        match id {
            1 => tipc(protocol, 0, 0),
            11 => tipc(protocol, Word::SIZE, 0),
            CLOSE_VIRTUAL_DISPLAY => tipc(protocol, CLOSE_VIRTUAL_DISPLAY_BYTES, 0),
            OPEN_VIRTUAL_DISPLAY => tipc(protocol, OPEN_VIRTUAL_DISPLAY_BYTES, 0),
            _ => None,
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
    fn close(&self) -> Result<(), ServiceFault> {
        self.events.close()
    }
}
