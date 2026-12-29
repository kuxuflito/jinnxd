//! Play-statistics queries enforce NACP policy and return no stored entries.
use super::{AccountStore, UserId, wire};
use crate::filesystem::LoadedPrograms;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::Arc;
pub struct PlayStatisticsService {
    accounts: Arc<AccountStore>,
    programs: Arc<LoadedPrograms>,
}
impl PlayStatisticsService {
    pub fn new(accounts: Arc<AccountStore>, programs: Arc<LoadedPrograms>) -> Self {
        Self { accounts, programs }
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        query_play_statistics(&self.accounts, &self.programs, c, c.command_id == 16)
    }
}
/// Shared by pdm:qry and application functions; the caller's process
/// supplies the NACP policy.
pub(crate) fn query_play_statistics(
    accounts: &AccountStore,
    programs: &LoadedPrograms,
    c: &mut RequestContext<'_>,
    by_user: bool,
) -> Result<ServiceReply, ServiceFault> {
    let input = wire::send_alias(c, 0)?;
    let output = wire::receive_alias(c, 0)?;
    if by_user && !accounts.contains(UserId::from_bytes(wire::input(c, 0)?)) {
        return Ok(ServiceReply::error(0xcab2));
    }
    let program = programs
        .get(wire::client_pid(c)?)
        .ok_or_else(|| wire::native("application process metadata missing"))?;
    let capability = program.control.play_log_query_capability();
    let mut ids = Vec::new();
    // Every entry reads the first input address, so later IDs do not
    // participate in the whitelist check.
    for _ in 0..input.size / 8 {
        let mut bytes = [0; 8];
        c.host
            .read(input.address, &mut bytes)
            .map_err(ServiceFault::Host)?;
        ids.push(u64::from_le_bytes(bytes));
    }
    if capability == 1
        && ids.iter().any(|id| {
            !program
                .control
                .play_log_queryable_application_ids()
                .any(|allowed| allowed == *id)
        })
    {
        return Ok(ServiceReply::error(0x3e880));
    }
    crate::fill_with_zeros(c.host, output.address, output.size as i32)?;
    // No play-statistics entries are stored.
    Ok(wire::data(0i32.to_le_bytes()))
}
impl Service for PlayStatisticsService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 13 | 16)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
