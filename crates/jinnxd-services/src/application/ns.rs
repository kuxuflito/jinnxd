use super::wire;
use crate::filesystem::LoadedPrograms;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::Arc;
pub struct ApplicationManagerService {
    programs: Arc<LoadedPrograms>,
}
pub struct ReadOnlyControlService {
    programs: Arc<LoadedPrograms>,
}
pub struct NsGetterService {
    programs: Arc<LoadedPrograms>,
}
impl ApplicationManagerService {
    pub fn new(programs: Arc<LoadedPrograms>) -> Self {
        Self { programs }
    }
}
impl ReadOnlyControlService {
    pub fn new(programs: Arc<LoadedPrograms>) -> Self {
        Self { programs }
    }
}
impl NsGetterService {
    pub fn new(programs: Arc<LoadedPrograms>) -> Self {
        Self { programs }
    }
}
fn control_data(
    programs: &LoadedPrograms,
    c: &mut RequestContext<'_>,
) -> Result<ServiceReply, ServiceFault> {
    wire::input::<8>(c, 0)?;
    wire::input::<8>(c, 8)?;
    let range = wire::receive_alias(c, 0)?;
    let program = programs
        .get(wire::client_pid(c)?)
        .ok_or_else(|| wire::native("application process metadata missing"))?;
    c.host
        .write(range.address, program.control.as_bytes())
        .map_err(ServiceFault::Host)?;
    Ok(ServiceReply::default())
}
impl Service for ApplicationManagerService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 400).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        control_data(&self.programs, c).unwrap_or_else(crate::fault_reply)
    }
}
impl Service for ReadOnlyControlService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        control_data(&self.programs, c).unwrap_or_else(crate::fault_reply)
    }
}
impl Service for NsGetterService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 7989 | 7996)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        if c.command_id == 7989 {
            wire::object(Arc::new(ReadOnlyControlService::new(self.programs.clone())))
        } else {
            wire::object(Arc::new(ApplicationManagerService::new(
                self.programs.clone(),
            )))
        }
    }
}
