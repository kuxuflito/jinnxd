use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceReply};
use std::sync::{Arc, Mutex};
#[derive(Debug)]
pub struct PerformanceState {
    pub mode: i32,
    pub cpu_boost: u32,
    pub overclock: bool,
    pub default_configuration: u32,
    pub boost_configuration: u32,
}
impl Default for PerformanceState {
    fn default() -> Self {
        Self {
            mode: 0,
            cpu_boost: 0,
            overclock: false,
            default_configuration: 0x20003,
            boost_configuration: 0x20004,
        }
    }
}
#[derive(Clone, Copy)]
pub enum ApmKind {
    Manager,
    Privileged,
    System,
    Session,
}
pub struct ApmService {
    pub state: Arc<Mutex<PerformanceState>>,
    pub kind: ApmKind,
}
impl PerformanceState {
    pub fn configuration(&self, mode: i32) -> u32 {
        match mode {
            0 => self.default_configuration,
            1 => self.boost_configuration,
            _ => 0x20003,
        }
    }
}
impl Service for ApmService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        let supported = match self.kind {
            ApmKind::Manager => matches!(id, 0 | 1 | 6),
            ApmKind::Privileged => id == 0,
            ApmKind::System => matches!(id, 0 | 6 | 7),
            ApmKind::Session => matches!(id, 0..=2),
        };
        (protocol == Protocol::Cmif && supported).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = (|| -> Result<(), jinnxd_ipc::ServiceFault> {
            let mut state = self.state.lock().unwrap();
            match (self.kind, context.command_id) {
                (ApmKind::Manager | ApmKind::Privileged, 0) => {
                    reply.objects.push(Some(Arc::new(ApmService {
                        state: self.state.clone(),
                        kind: ApmKind::Session,
                    })))
                }
                (ApmKind::Manager, 1) => reply.data.extend(state.mode.to_le_bytes()),
                (ApmKind::Manager, 6) => reply.data.push(u8::from(state.overclock)),
                (ApmKind::System, 0) => {
                    state.mode = context.u32(0).map_err(|_| input_fault())? as i32
                }
                (ApmKind::System, 6) => {
                    state.cpu_boost = context.u32(0).map_err(|_| input_fault())?
                }
                (ApmKind::System, 7) => reply
                    .data
                    .extend(state.configuration(state.mode).to_le_bytes()),
                (ApmKind::Session, 0) => {
                    let mode = context.u32(0).map_err(|_| input_fault())?;
                    let value = context.u32(4).map_err(|_| input_fault())?;
                    if mode > 1 {
                        reply.result = (1 << 9) | 148;
                        return Ok(());
                    }
                    match mode {
                        0 => state.default_configuration = value,
                        1 => state.boost_configuration = value,
                        _ => {}
                    }
                }
                (ApmKind::Session, 1) => {
                    let mode = context.u32(0).map_err(|_| input_fault())?;
                    if mode > 1 {
                        reply.data.extend(0u32.to_le_bytes());
                        reply.result = (1 << 9) | 148;
                        return Ok(());
                    }
                    reply
                        .data
                        .extend(state.configuration(mode as i32).to_le_bytes());
                }
                (ApmKind::Session, 2) => {
                    state.overclock = *context.data.first().ok_or_else(input_fault)? != 0
                }
                _ => unreachable!(),
            };
            Ok(())
        })();
        if let Err(fault) = result {
            reply.fault = Some(fault);
        }
        reply
    }
}
fn input_fault() -> jinnxd_ipc::ServiceFault {
    jinnxd_ipc::ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::UnexpectedEof,
        "truncated APM scalar input",
    )))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::settings::tests::call;
    #[test]
    fn apm_rejects_unsigned_modes_and_keeps_invalid_get_payload() {
        let state = Arc::new(Mutex::new(PerformanceState::default()));
        let service = Arc::new(ApmService {
            state: state.clone(),
            kind: ApmKind::Session,
        });
        assert_eq!(
            call(service.clone(), 1, &0i32.to_le_bytes()).data,
            0x20003u32.to_le_bytes()
        );
        for (mode, configuration) in [(0u32, 7u32), (1, 8)] {
            let input = [mode.to_le_bytes(), configuration.to_le_bytes()].concat();
            assert_eq!(call(service.clone(), 0, &input).result, 0);
            assert_eq!(
                call(service.clone(), 1, &mode.to_le_bytes()).data,
                configuration.to_le_bytes()
            );
        }
        for mode in [2u32, 0x80000000, u32::MAX] {
            let input = [mode.to_le_bytes(), 9u32.to_le_bytes()].concat();
            assert_eq!(call(service.clone(), 0, &input).result, (1 << 9) | 148);
            let invalid = call(service.clone(), 1, &mode.to_le_bytes());
            assert_eq!(invalid.result, (1 << 9) | 148);
            assert_eq!(invalid.data, 0u32.to_le_bytes());
            let state = state.lock().unwrap();
            assert_eq!(
                (state.default_configuration, state.boost_configuration),
                (7, 8)
            );
        }
    }
}
#[cfg(test)]
mod malformed_tests {
    use super::*;
    use crate::system::settings::tests::short_scalar_call;
    use jinnxd_ipc::{DispatchOutcome, ServiceFault};
    #[test]
    fn apm_scalar_fault_precedes_validation_and_state_change() {
        let mut native = vec![];
        for (kind, command, input) in [
            (ApmKind::System, 0, vec![]),
            (ApmKind::System, 6, vec![]),
            (ApmKind::Session, 0, 2u32.to_le_bytes().to_vec()),
            (ApmKind::Session, 1, vec![]),
            (ApmKind::Session, 2, vec![]),
        ] {
            let state = Arc::new(Mutex::new(PerformanceState {
                mode: 1,
                cpu_boost: 2,
                overclock: true,
                default_configuration: 7,
                boost_configuration: 8,
            }));
            let service = Arc::new(ApmService {
                state: state.clone(),
                kind,
            });
            native.push(matches!(
                short_scalar_call(service, command, &input),
                DispatchOutcome::Fault(ServiceFault::Native(_))
            ));
            let state = state.lock().unwrap();
            assert_eq!(
                (
                    state.mode,
                    state.cpu_boost,
                    state.overclock,
                    state.default_configuration,
                    state.boost_configuration
                ),
                (1, 2, true, 7, 8)
            );
        }
        assert_eq!(native, [true; 5]);
    }
}
