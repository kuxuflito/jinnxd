//! Clock-rate, RTC and error-context adjuncts.
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::{Arc, Mutex};
#[derive(Default)]
pub struct ClockRateManager {
    handle: Mutex<u32>,
}
impl Service for ClockRateManager {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0 | 4 | 5)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = (|| -> Result<(), ServiceFault> {
            match c.command_id {
                0 => {
                    let device = c
                        .u32(0)
                        .map_err(|_| native("short clock-rate device code"))?;
                    let _unknown = c
                        .u32(4)
                        .map_err(|_| native("short clock-rate unknown value"))?;
                    reply
                        .objects
                        .push(Some(Arc::new(super::adjunct::ClockRateSession {
                            device,
                            rate: Mutex::new(0),
                        })));
                }
                4 => {
                    let mut handle = self.handle.lock().unwrap();
                    if *handle == 0 {
                        let host = crate::receiving_host(c.host)?;
                        *handle = host
                            .export_shared_memory(host.boot_memory().infrared.clone())
                            .map_err(|_| native("handle allocation failed"))?;
                    }
                    reply.copy_handles.push(*handle);
                }
                5 => reply.data.extend(26u32.to_le_bytes()),
                _ => unreachable!(),
            }
            Ok(())
        })();
        if let Err(fault) = result {
            reply.fault = Some(fault);
        }
        reply
    }
}
/// `bpc:r`: the real-time clock the system clocks start from.
pub struct RtcManager {
    pub(crate) time: Arc<super::time::TimeState>,
}
impl Service for RtcManager {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            data: self.time.rtc_seconds().to_le_bytes().to_vec(),
            ..Default::default()
        }
    }
}
pub type ContextSink = Arc<dyn Fn(i32, &[u8]) + Send + Sync>;
pub struct ContextWriter {
    sink: ContextSink,
}
impl ContextWriter {
    pub fn new(sink: ContextSink) -> Self {
        Self { sink }
    }
}
impl Service for ContextWriter {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            objects: vec![Some(Arc::new(ContextRegistrar {
                sink: self.sink.clone(),
            }))],
            ..Default::default()
        }
    }
}
struct ContextRegistrar {
    sink: ContextSink,
}
impl Service for ContextRegistrar {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = (|| -> Result<(), ServiceFault> {
            let result = c.u32(0).map_err(|_| native("short error-context result"))? as i32;
            let buffer = c
                .message
                .buffers(jinnxd_ipc::BufferKind::Send)
                .next()
                .ok_or_else(|| native("missing error-context send descriptor"))?;
            let size = usize::try_from(buffer.size)
                .map_err(|_| native("error-context array length exceeds host memory"))?;
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(size)
                .map_err(|e| ServiceFault::Native(Box::new(e)))?;
            bytes.resize(size, 0);
            c.host
                .read(buffer.address, &mut bytes)
                .map_err(ServiceFault::Host)?;
            reply.data.extend(0i32.to_le_bytes());
            crate::stub!(
                class "ServiceEctx",
                "Complete",
                message "Result: {}, rawContext: {}",
                crate::result_names::result_text(result as u32),
                bytes.iter().map(|b| format!("{b:02X}")).collect::<String>()
            );
            (self.sink)(result, &bytes);
            Ok(())
        })();
        if let Err(fault) = result {
            reply.fault = Some(fault);
        }
        reply
    }
}
fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message)))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::settings::tests::{call, descriptor_call};
    use jinnxd_ipc::{DispatchOutcome, ServiceFault};
    #[test]
    fn clock_rate_manager_max_count_is_26() {
        assert_eq!(
            call(Arc::new(ClockRateManager::default()), 5, &[]).data,
            26u32.to_le_bytes()
        );
    }
    #[test]
    fn context_reads_a_descriptor_and_reports_zero_stub_descriptor() {
        let reports = Arc::new(Mutex::new(Vec::new()));
        let copy = reports.clone();
        let registrar = Arc::new(ContextRegistrar {
            sink: Arc::new(move |result, bytes| {
                copy.lock().unwrap().push((result, bytes.to_vec()))
            }),
        });
        let (outcome, _) = descriptor_call(
            registrar,
            0,
            &(-17i32).to_le_bytes(),
            &[(0x100, 3)],
            &[(0x200, 4)],
            &[],
            &[(0x100, b"bad"), (0x200, &[1, 0, 2, 0])],
        );
        let DispatchOutcome::Reply(response) = outcome else {
            panic!("context completion should succeed")
        };
        assert_eq!(response.reply.data, 0i32.to_le_bytes());
        assert_eq!(*reports.lock().unwrap(), vec![(-17, vec![1, 0, 2, 0])]);
    }
    #[test]
    fn context_requires_a_descriptor_despite_x_presence() {
        let registrar = Arc::new(ContextRegistrar {
            sink: Arc::new(|_, _| panic!("must read the A buffer before logging")),
        });
        assert!(matches!(
            descriptor_call(
                registrar,
                0,
                &0i32.to_le_bytes(),
                &[(0x100, 1)],
                &[],
                &[],
                &[(0x100, &[1])]
            )
            .0,
            DispatchOutcome::Fault(ServiceFault::Native(_))
        ));
    }
}
