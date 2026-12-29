//! Interfaces registered without dispatchable commands.
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceReply};
#[derive(Default)]
pub struct EmptyService;
impl Service for EmptyService {
    fn command(&self, _protocol: Protocol, _id: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _context: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!("empty interface has no dispatchable commands")
    }
}
