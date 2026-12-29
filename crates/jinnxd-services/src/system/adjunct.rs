use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceReply};
use std::sync::{Arc, Mutex};
pub struct BatteryService;
impl Service for BatteryService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0 | 1 | 7)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        if c.command_id == 7 {
            let (readable, writable) = match crate::receiving_event_pair(c.host) {
                Ok(pair) => pair,
                Err(fault) => return crate::fault_reply(fault),
            };
            return ServiceReply {
                objects: vec![Some(Arc::new(PsmSession {
                    readable,
                    _writable: writable,
                    handle: Mutex::new(-1),
                }))],
                ..Default::default()
            };
        }
        if c.command_id == 0 {
            crate::stub!(
                class "ServicePsm",
                "GetBatteryChargePercentage",
                "chargePercentage" = 100
            );
        } else {
            crate::stub!(class "ServicePsm", "GetChargerType", "chargerType" = "ChargerOrDock");
        }
        ServiceReply {
            data: (if c.command_id == 0 { 100u32 } else { 1 })
                .to_le_bytes()
                .to_vec(),
            ..Default::default()
        }
    }
}
pub struct PsmSession {
    readable: jinnxd_kernel::ReadableEvent,
    _writable: jinnxd_kernel::WritableEvent,
    handle: Mutex<i32>,
}
impl Service for PsmSession {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 4).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = (|| -> Result<(), jinnxd_ipc::ServiceFault> {
            match c.command_id {
                0 => {
                    let mut handle = self.handle.lock().unwrap();
                    if *handle == -1 {
                        match crate::receiving_host(c.host)?.export_readable_event(&self.readable) {
                            Ok(value) => *handle = value as i32,
                            Err(error) => {
                                *handle = 0;
                                reply.result = error.result_code();
                                return Ok(());
                            }
                        }
                    }
                    reply.copy_handles.push(*handle as u32);
                    crate::stub!(class "ServicePsm", "BindStateChangeEvent");
                }
                1 => {
                    let mut handle = self.handle.lock().unwrap();
                    if *handle != -1 {
                        crate::receiving_host(c.host)?.close_handle(*handle as u32)?;
                        *handle = -1;
                    }
                    crate::stub!(class "ServicePsm", "UnbindStateChangeEvent");
                }
                2..=4 => {
                    let enabled = crate::log_bool(*c.data.first().ok_or_else(input_fault)? != 0);
                    match c.command_id {
                        2 => crate::stub!(
                            class "ServicePsm",
                            "SetChargerTypeChangeEventEnabled",
                            "chargerTypeChangeEventEnabled" = enabled
                        ),
                        3 => crate::stub!(
                            class "ServicePsm",
                            "SetPowerSupplyChangeEventEnabled",
                            "powerSupplyChangeEventEnabled" = enabled
                        ),
                        _ => crate::stub!(
                            class "ServicePsm",
                            "SetBatteryVoltageStateChangeEventEnabled",
                            "batteryVoltageStateChangeEventEnabled" = enabled
                        ),
                    }
                }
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
pub struct ClockRateSession {
    pub device: u32,
    pub rate: Mutex<u32>,
}
impl Service for ClockRateSession {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 7 | 8)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut r = ServiceReply::default();
        let allowed = [
            1, 2, 0x11, 0x12, 0x1b, 0x1c, 0x20, 0x2c, 0x2f, 0x30, 0x31, 0x32, 0x36, 0x37, 0x39,
            0x3c, 0x42, 0x44, 0x45, 0x46, 0x4a, 0x4d, 0x52, 0x15, 0x16, 0x18,
        ];
        if !allowed.iter().any(|code| self.device == 0x40000000 | code) {
            r.result = (5 << 9) | 30;
            return r;
        }
        if c.command_id == 7 {
            match c.u32(0) {
                Ok(value) => {
                    *self.rate.lock().unwrap() = value;
                    crate::stub!(class "ServicePcv", "SetClockRate", "_clockRate" = value);
                }
                Err(_) => r.fault = Some(input_fault()),
            }
        } else {
            let rate = *self.rate.lock().unwrap();
            r.data.extend(rate.to_le_bytes());
            crate::stub!(class "ServicePcv", "GetClockRate", "_clockRate" = rate);
        }
        r
    }
}
pub struct TemperatureService {
    pub session: bool,
    /// The device code logged by each session stub.
    pub device_code: u32,
}
impl Service for TemperatureService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        if p != Protocol::Cmif
            || !(if self.session {
                matches!(id, 0 | 2 | 4)
            } else {
                id <= 4
            })
        {
            return None;
        }
        Some(CommandSpec {
            input_size: Some(if self.session {
                usize::from(id == 2)
            } else if id == 4 {
                4
            } else {
                2
            }),
            output_objects: usize::from(!self.session && id == 4),
            ..Default::default()
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut r = ServiceReply::default();
        let minimum = if self.session {
            if c.command_id == 2 { 1 } else { 0 }
        } else if c.command_id == 4 {
            4
        } else {
            2
        };
        if c.data.len() < minimum {
            r.fault = Some(input_fault());
            return r;
        }
        self.log_stub(c);
        match c.command_id {
            0 => {
                r.data.extend(0i32.to_le_bytes());
                r.data.extend(100i32.to_le_bytes());
            }
            1 | 4 if self.session || c.command_id == 1 => r.data.extend(42i32.to_le_bytes()),
            3 => r.data.extend(42000i32.to_le_bytes()),
            4 => r.objects.push(Some(Arc::new(TemperatureService {
                session: true,
                device_code: u32::from_le_bytes(c.data[..4].try_into().unwrap()),
            }))),
            2 => {}
            _ => unreachable!(),
        }
        r
    }
}
impl TemperatureService {
    /// Logs measurement server and session stubs. Location is a byte
    /// enum, so the server reads `measurementMode` at offset 1; the session's
    /// only argument is at offset 0.
    fn log_stub(&self, c: &RequestContext<'_>) {
        if !log::log_enabled!(target: "Stub::ServicePtm", log::Level::Warn) {
            return;
        }
        let caller = match (self.session, c.command_id) {
            (_, 0) => "GetTemperatureRange",
            (false, 1) | (true, 4) => "GetTemperature",
            (_, 2) => "SetMeasurementMode",
            (false, 3) => "GetTemperatureMilliC",
            _ => return,
        };
        let mode = || crate::data_at::<1>(c.data, usize::from(!self.session))[0];
        if self.session {
            let device = match self.device_code {
                0x41000001 => "Internal".to_owned(),
                0x41000002 => "External".to_owned(),
                other => other.to_string(),
            };
            if c.command_id == 2 {
                crate::stub!(class "ServicePtm", caller, "_deviceCode" = device, "measurementMode" = mode());
            } else {
                crate::stub!(class "ServicePtm", caller, "_deviceCode" = device);
            }
        } else {
            let location = match crate::data_at::<1>(c.data, 0)[0] {
                0 => "Internal".to_owned(),
                1 => "External".to_owned(),
                other => other.to_string(),
            };
            if c.command_id == 2 {
                crate::stub!(class "ServicePtm", caller, "location" = location, "measurementMode" = mode());
            } else {
                crate::stub!(class "ServicePtm", caller, "location" = location);
            }
        }
    }
}
fn input_fault() -> jinnxd_ipc::ServiceFault {
    jinnxd_ipc::ServiceFault::Native(Box::new(std::io::Error::new(
        std::io::ErrorKind::UnexpectedEof,
        "request ended early",
    )))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::settings::tests::call;
    use std::sync::Arc;
    #[test]
    fn battery_and_temperature_report_fixed_stub_values() {
        assert_eq!(
            call(Arc::new(BatteryService), 0, &[]).data,
            100u32.to_le_bytes()
        );
        assert_eq!(
            call(Arc::new(BatteryService), 1, &[]).data,
            1u32.to_le_bytes()
        );
        let service = Arc::new(TemperatureService {
            session: false,
            device_code: 0,
        });
        assert_eq!(
            call(service.clone(), 1, &9u32.to_le_bytes()).data,
            42i32.to_le_bytes()
        );
        assert_eq!(
            call(service, 3, &9u32.to_le_bytes()).data,
            42000i32.to_le_bytes()
        );
        assert_eq!(
            call(
                Arc::new(TemperatureService {
                    session: true,
                    device_code: 0,
                }),
                4,
                &[]
            )
            .data,
            42i32.to_le_bytes()
        );
    }
    #[test]
    fn clock_rate_is_per_session_and_checks_device_before_input() {
        let invalid = Arc::new(ClockRateSession {
            device: 0x02000001,
            rate: Mutex::new(0),
        });
        assert_eq!(call(invalid, 7, &[]).result, (5 << 9) | 30);
        let first = Arc::new(ClockRateSession {
            device: 0x40000001,
            rate: Mutex::new(0),
        });
        let second = Arc::new(ClockRateSession {
            device: 0x40000001,
            rate: Mutex::new(0),
        });
        assert_eq!(
            call(first.clone(), 7, &1020000000u32.to_le_bytes()).result,
            0
        );
        assert_eq!(call(first, 8, &[]).data, 1020000000u32.to_le_bytes());
        assert_eq!(call(second, 8, &[]).data, 0u32.to_le_bytes());
    }
}

#[cfg(test)]
mod service_edges_tests {
    use super::*;
    use crate::system::settings::tests::{Memory, call};
    use jinnxd_ipc::Message;
    use std::sync::Arc;

    #[test]
    fn measurement_server_accepts_word_padded_location_and_mode() {
        let service = Arc::new(TemperatureService {
            session: false,
            device_code: 0,
        });
        // HIPC words pad the two byte arguments to four, without a fifth byte.
        assert_eq!(call(service, 2, &[1, 7, 0, 0]).result, 0);
    }

    #[test]
    fn measurement_server_accepts_two_byte_arguments() {
        let service = TemperatureService {
            session: false,
            device_code: 0,
        };
        let message = Message::decode(&[0; 8]).unwrap();
        let backing = jinnxd_memory::GuestBacking::new(0x1000).unwrap();
        let mut host = Memory(jinnxd_memory::GuestAddressSpace::new(backing, 16).unwrap());
        for (command, expected) in [
            (0, [0i32.to_le_bytes(), 100i32.to_le_bytes()].concat()),
            (1, 42i32.to_le_bytes().to_vec()),
            (2, vec![]),
            (3, 42000i32.to_le_bytes().to_vec()),
        ] {
            let mut context = RequestContext {
                protocol: Protocol::Cmif,
                command_id: command,
                data: &[1, 7],
                message: &message,
                objects: vec![],
                buffers: vec![],
                receive_buffers: vec![],
                host: &mut host,
                publication: None,
            };
            let reply = service.dispatch(&mut context);
            assert!(reply.fault.is_none(), "command={command}");
            assert_eq!(reply.result, 0);
            assert_eq!(reply.data, expected);
        }
    }
}
