use super::wire;
use crate::filesystem::LoadedPrograms;
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::{Arc, Mutex};
#[derive(Default)]
struct Restrictions {
    _title_id: u64,
    _rating_age: [i32; 32],
    _parental_flag: u32,
    free_communication: bool,
    stereo: bool,
}
pub struct ParentalService {
    permission: u32,
    pid: u64,
    programs: Arc<LoadedPrograms>,
    state: Mutex<Restrictions>,
}
impl ParentalService {
    pub fn new(programs: Arc<LoadedPrograms>, permission: u32, pid: u64) -> Self {
        Self {
            permission,
            pid,
            programs,
            state: Mutex::new(Restrictions::default()),
        }
    }
    fn initialize(&self) -> Result<ServiceReply, ServiceFault> {
        if self.permission & 0x8001 == 0 {
            return Ok(ServiceReply::error(0x10a8e));
        }
        if self.pid == 0 {
            return Ok(ServiceReply::error(0x1068e));
        }
        if self.permission & 0x40 == 0 {
            let title_id = self
                .programs
                .get(self.pid)
                .ok_or_else(|| wire::native("application process metadata missing"))?
                .program_id;
            if title_id != 0 {
                let mut state = self.state.lock().unwrap();
                state._title_id = title_id;
                let program = self
                    .programs
                    .get(self.pid)
                    .ok_or_else(|| wire::native("application process metadata missing"))?;
                state._rating_age = program.control.rating_ages().map(i32::from);
                state._parental_flag = program.control.parental_control_flags();
            }
        }
        if self.state.lock().unwrap()._title_id != 0 && self.permission & 0x8040 == 0 {
            crate::stub!(class "ServicePctl", "Initialize");
        }
        Ok(ServiceReply::default())
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        if c.command_id == 1 {
            return self.initialize();
        }
        let mut state = self.state.lock().unwrap();
        let denied = ServiceReply::error(0x10a8e);
        Ok(match c.command_id {
            1001 => {
                state.free_communication = true;
                crate::stub!(class "ServicePctl", "CheckFreeCommunicationPermission");
                ServiceReply::default()
            }
            1017 => {
                state.free_communication = false;
                ServiceReply::default()
            }
            1018 => {
                crate::stub!(class "ServicePctl", "IsFreeCommunicationAvailable");
                ServiceReply::default()
            }
            1064 => ServiceReply::default(),
            1031 => {
                if self.permission & 0x140 == 0 {
                    denied
                } else {
                    wire::data([0])
                }
            }
            1061 => {
                if self.permission & 2 == 0 {
                    denied
                } else {
                    ServiceReply::default()
                }
            }
            1062 => {
                if self.permission & 0x200 == 0 {
                    denied
                } else {
                    wire::data([u8::from(state.stereo)])
                }
            }
            1063 => {
                if self.permission & 0x200 == 0 {
                    denied
                } else {
                    state.stereo = wire::input::<1>(c, 0)?[0] != 0;
                    ServiceReply::default()
                }
            }
            1013 | 1065 => {
                let mut r = if c.command_id == 1065 {
                    wire::data([u8::from(!state.stereo)])
                } else {
                    ServiceReply::default()
                };
                if state.stereo {
                    r.result = 0xd08e;
                }
                r
            }
            _ => unreachable!(),
        })
    }
}
impl Service for ParentalService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 1 | 1001 | 1013 | 1017 | 1018 | 1031 | 1061..=1065))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
pub struct ParentalFactory {
    programs: Arc<LoadedPrograms>,
    permission: u32,
}
impl ParentalFactory {
    pub fn new(programs: Arc<LoadedPrograms>, permission: u32) -> Self {
        Self {
            programs,
            permission,
        }
    }
}
impl Service for ParentalFactory {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 1).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let pid = match wire::descriptor_pid(c) {
            Ok(pid) => pid,
            Err(e) => return crate::fault_reply(e),
        };
        let service = Arc::new(ParentalService::new(
            self.programs.clone(),
            self.permission,
            pid,
        ));
        if c.command_id == 0
            && let Err(e) = service.initialize()
        {
            return crate::fault_reply(e);
        }
        wire::object(service)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::tests::{Host, call, programs, session};
    #[test]
    fn parental_stereo_and_permissions_follow_service_mask() {
        let mut service = session(Arc::new(ParentalService::new(programs(), 0x303, 0)));
        let mut h = Host::default();
        assert_eq!(call(&mut service, &mut h, 1, &[]).result, 0x1068e);
        assert_eq!(call(&mut service, &mut h, 1065, &[]).data, [1]);
        assert_eq!(call(&mut service, &mut h, 1063, &[1]).result, 0);
        assert_eq!(call(&mut service, &mut h, 1062, &[]).data, [1]);
        let result = call(&mut service, &mut h, 1065, &[]);
        assert_eq!(result.result, 0xd08e);
        assert_eq!(result.data, [0]);
        let mut restricted = session(Arc::new(ParentalService::new(programs(), 0x8040, 7)));
        assert_eq!(call(&mut restricted, &mut h, 1063, &[0]).result, 0x10a8e);
        assert_eq!(call(&mut restricted, &mut h, 1061, &[]).result, 0x10a8e);
    }
}
