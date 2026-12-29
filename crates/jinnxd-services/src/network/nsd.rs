//! FQDN resolution using captured NSD system settings.
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::Arc;

/// Creates NSD sessions using the captured system settings on Common.
pub fn hle_factories(
    state: Arc<NsdState>,
) -> Vec<(
    jinnxd_ipc::sm::ServiceName,
    jinnxd_kernel::service_host::SmServiceFactory,
)> {
    use jinnxd_ipc::sm::ServiceName;
    use jinnxd_kernel::service_host::{HostedService, SmServiceFactory};
    ["nsd:a", "nsd:u"]
        .into_iter()
        .map(|name| {
            let state = state.clone();
            let factory: SmServiceFactory = Arc::new(move |_| {
                Ok(HostedService {
                    object: Arc::new(NsdService::new(state.clone())),
                    server: None,
                })
            });
            (ServiceName::decode(name.as_bytes()).unwrap(), factory)
        })
        .collect()
}

pub struct NsdState {
    test_mode: bool,
    environment: String,
}
impl NsdState {
    pub fn from_system_settings() -> Result<Self, ServiceFault> {
        use crate::system::settings::{SettingValue, setting};
        let Some(SettingValue::Bool(test_mode)) = setting("nsd", "test_mode") else {
            return Err(native("NSD test_mode has the wrong settings type"));
        };
        let Some(SettingValue::String(environment)) = setting("nsd", "environment_identifier")
        else {
            return Err(native("NSD environment has the wrong settings type"));
        };
        Ok(Self {
            test_mode,
            environment: environment.into(),
        })
    }
    /// Substitute FQDNs before NSD replies and DNS host lookups.
    pub fn resolve(&self, address: &str) -> String {
        if matches!(
            address,
            "api.sect.srv.nintendo.net"
                | "ctest.cdn.nintendo.net"
                | "ctest.cdn.n.nintendoswitch.cn"
                | "unknown.dummy.nintendo.net"
        ) {
            return address.into();
        }
        let address = address.replace('%', &self.environment);
        let resolved = match address.as_str() {
            "e97b8a9d672e4ce4845ec6947cd66ef6-sb-api.accounts.nintendo.com"
            | "e97b8a9d672e4ce4845ec6947cd66ef6-sb.accounts.nintendo.com" => {
                "e97b8a9d672e4ce4845ec6947cd66ef6-sb.baas.nintendo.com"
            }
            "api.accounts.nintendo.com" | "accounts.nintendo.com" => {
                "e0d67c509fb203858ebcb2fe3f88c2aa.baas.nintendo.com"
            }
            _ => &address,
        };
        resolved.into()
    }
    /// Captured system environment used by hosts-file substitutions.
    pub fn environment(&self) -> &str {
        &self.environment
    }
    fn checked_environment(&self) -> Result<&str, u32> {
        if self.test_mode {
            Err((1 << 9) | 141)
        } else {
            Ok(&self.environment)
        }
    }
}
pub struct NsdService {
    state: Arc<NsdState>,
}
impl NsdService {
    pub fn new(state: Arc<NsdState>) -> Self {
        Self { state }
    }
    fn execute(&self, request: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut reply = ServiceReply::default();
        match request.command_id {
            11 => {
                let output = request.output_buffer(0);
                crate::fill_with_zeros(request.host, output.address, output.size as i32)?;
                match self.state.checked_environment() {
                    Ok(identifier) => request
                        .host
                        .write(output.address, identifier.as_bytes())
                        .map_err(ServiceFault::Host)?,
                    Err(result) => reply.result = result,
                }
            }
            12 => {}
            60 => crate::stub!(class "ServiceNsd", "ReadSaveDataFromFsForTest"),
            13 => {
                let value = u32::from_le_bytes(
                    request
                        .data
                        .get(..4)
                        .ok_or_else(|| native("NSD scalar stream is truncated"))?
                        .try_into()
                        .unwrap(),
                );
                if value > 1 {
                    reply.result = (8 << 9) | 141;
                } else if value == 1 {
                    // Reread the setting without performing a filesystem operation.
                    crate::system::settings::setting("nsd", "environment_identifier");
                }
            }
            15 => {
                let disabled = request
                    .data
                    .first()
                    .ok_or_else(|| native("NSD scalar stream is truncated"))?;
                crate::stub!(
                    class "ServiceNsd",
                    "SetChangeEnvironmentIdentifierDisabled",
                    "disabled" = disabled
                );
            }
            20 | 21 => {
                // These commands use the raw alias descriptors, unlike command 11.
                let output = request
                    .message
                    .buffers(jinnxd_ipc::BufferKind::Receive)
                    .next()
                    .ok_or_else(|| native("NSD receive descriptor is absent"))?;
                let input = request
                    .message
                    .buffers(jinnxd_ipc::BufferKind::Send)
                    .next()
                    .ok_or_else(|| native("NSD send descriptor is absent"))?;
                let size = usize::try_from(input.size)
                    .ok()
                    .filter(|size| *size <= i32::MAX as usize)
                    .ok_or_else(|| native("NSD byte array length overflow"))?;
                let mut bytes = vec![0; size];
                request
                    .host
                    .read(input.address, &mut bytes)
                    .map_err(ServiceFault::Host)?;
                let address = String::from_utf8_lossy(&bytes);
                let resolved = self.state.resolve(address.trim_end_matches('\0'));
                if resolved.encode_utf16().count() as u64 > output.size {
                    reply.result = (8 << 9) | 141;
                    return Ok(reply);
                }
                crate::fill_with_zeros(request.host, output.address, output.size as i32)?;
                request
                    .host
                    .write(output.address, resolved.as_bytes())
                    .map_err(ServiceFault::Host)?;
                if request.command_id == 21 {
                    reply.data = 0u32.to_le_bytes().to_vec();
                }
            }
            61 | 62 => {
                if !self.state.test_mode {
                    reply.result = (1 << 9) | 141;
                } else if request.command_id == 61 {
                    crate::stub!(class "ServiceNsd", "WriteSaveDataToFsForTest");
                } else {
                    crate::stub!(class "ServiceNsd", "DeleteSaveDataOfFsForTest");
                }
            }
            63 => {
                reply.data.push(0);
                crate::stub!(
                    class "ServiceNsd",
                    "IsChangeEnvironmentIdentifierDisabled",
                    "disabled" = "False"
                );
            }
            100 => match self.state.checked_environment() {
                Err(result) => reply.result = result,
                Ok(identifier) => {
                    let mut units = identifier.encode_utf16();
                    let prefix = [
                        units
                            .next()
                            .ok_or_else(|| native("NSD environment prefix is too short"))?,
                        units
                            .next()
                            .ok_or_else(|| native("NSD environment prefix is too short"))?,
                    ];
                    reply.data.push(match prefix {
                        [108, 112] => 1,
                        [115, 100] => 2,
                        [115, 112] => 3,
                        [100, 112] => 4,
                        _ => 0,
                    });
                }
            },
            _ => return Err(native("NSD command is not implemented")),
        }
        Ok(reply)
    }
}
impl Service for NsdService {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (protocol == Protocol::Cmif && matches!(id, 5 | 10..=15 | 20..=21 | 30..=31 | 40..=43 | 50..=52 | 60..=63 | 100..=102))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, request: &mut RequestContext<'_>) -> ServiceReply {
        self.execute(request).unwrap_or_else(|fault| ServiceReply {
            fault: Some(fault),
            ..Default::default()
        })
    }
}
fn native(message: &'static str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jinnxd_ipc::{BufferRange, Message, ServiceHost, ServiceSession, SessionExport};

    struct Host {
        input: Vec<u8>,
        output: Vec<u8>,
        writes: Vec<(u64, Vec<u8>)>,
    }
    impl ServiceHost for Host {
        fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
            let offset = address.checked_sub(0x1000).ok_or(0xbad_u32)? as usize;
            output.copy_from_slice(
                self.input
                    .get(offset..offset + output.len())
                    .ok_or(0xbad_u32)?,
            );
            Ok(())
        }
        fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
            let offset = address.checked_sub(0x2000).ok_or(0xbad_u32)? as usize;
            self.output
                .get_mut(offset..offset + input.len())
                .ok_or(0xbad_u32)?
                .copy_from_slice(input);
            self.writes.push((address, input.to_vec()));
            Ok(())
        }
        fn export_session(
            &mut self,
            _: ServiceSession,
            _: SessionExport,
        ) -> Result<u32, ServiceFault> {
            panic!("NSD does not export sessions");
        }
    }
    fn fixture(test_mode: bool, environment: &str) -> NsdService {
        NsdService::new(Arc::new(NsdState {
            test_mode,
            environment: environment.into(),
        }))
    }
    fn request(
        service: &NsdService,
        id: u32,
        data: &[u8],
        input: &[u8],
        output_size: u64,
        backing: usize,
    ) -> (ServiceReply, Host) {
        let mut wire = [0; 48];
        wire[..4].copy_from_slice(&(4u32 | 1 << 20 | 1 << 24).to_le_bytes());
        wire[8..12].copy_from_slice(&(input.len() as u32).to_le_bytes());
        wire[12..16].copy_from_slice(&0x1000u32.to_le_bytes());
        wire[20..24].copy_from_slice(&(output_size as u32).to_le_bytes());
        wire[24..28].copy_from_slice(&0x2000u32.to_le_bytes());
        wire[28..32].copy_from_slice(&(((output_size >> 32) as u32) << 24).to_le_bytes());
        let message = Message::decode(&wire).unwrap();
        let mut host = Host {
            input: input.to_vec(),
            output: vec![0x55; backing],
            writes: vec![],
        };
        let reply = service.dispatch(&mut RequestContext {
            protocol: Protocol::Cmif,
            command_id: id,
            data,
            message: &message,
            objects: vec![],
            buffers: vec![],
            receive_buffers: vec![BufferRange {
                // Resolution ignores this automatic receive descriptor.
                address: if matches!(id, 20 | 21) {
                    0x3000
                } else {
                    0x2000
                },
                size: output_size,
            }],
            publication: None,
            host: &mut host,
        });
        (reply, host)
    }
    fn success(reply: &ServiceReply) {
        assert!(reply.fault.is_none(), "native fault: {:?}", reply.fault);
        assert_eq!(reply.result, 0);
    }
    #[test]
    fn nsd_captures_system_settings_and_preserves_literal_fqdn() {
        let state = NsdState::from_system_settings().unwrap();
        assert!(!state.test_mode);
        assert_eq!(state.environment(), "lp1");
        assert_eq!(
            state.resolve("api.sect.srv.nintendo.net"),
            "api.sect.srv.nintendo.net"
        );
    }
    #[test]
    fn nsd_environment_clears_fill_extents_and_writes_utf8_prefix() {
        let service = fixture(false, "lp1");
        let (reply, host) = request(&service, 11, &[], &[], 10, 10);
        success(&reply);
        assert_eq!(host.output, [b'l', b'p', b'1', 0, 0, 0, 0, 0, 0x55, 0x55]);
        assert_eq!(
            host.writes,
            [(0x2000, vec![0; 8]), (0x2000, b"lp1".to_vec())]
        );
        let (reply, host) = request(&service, 11, &[], &[], 2, 8);
        success(&reply);
        assert_eq!(
            &host.output[..3],
            b"lp1",
            "declared environment extent is not a write limit"
        );
        let (reply, host) = request(&service, 11, &[], &[], 16, 8);
        assert!(matches!(reply.fault, Some(ServiceFault::Host(0xbad))));
        assert_eq!(host.output, [0; 8]);
        assert_eq!(
            host.writes,
            [(0x2000, vec![0; 8])],
            "successful prefix survives the next write fault"
        );
        let (reply, host) = request(&service, 11, &[], &[], 1 << 31, 8);
        assert!(matches!(reply.fault, Some(ServiceFault::Host(0xbad))));
        assert!(
            host.writes.is_empty(),
            "unchecked signed size starts at a wrapped negative offset"
        );
        let (reply, host) = request(&service, 11, &[], &[], (1 << 32) | 10, 10);
        success(&reply);
        assert_eq!(host.output, [b'l', b'p', b'1', 0, 0, 0, 0, 0, 0x55, 0x55]);
    }
    #[test]
    fn nsd_resolve_keeps_nul_environment_and_error_payload() {
        let service = fixture(false, "lp1");
        let input = b"\0host.%.test\0\0";
        let (reply, host) = request(&service, 21, &[], input, 32, 32);
        success(&reply);
        assert_eq!(reply.data, 0u32.to_le_bytes());
        assert_eq!(&host.output[..16], b"\0host.lp1.test\0\0");
        let (reply, host) = request(&service, 20, &[], b"api.accounts.nintendo.com\0", 128, 128);
        success(&reply);
        assert!(
            host.output
                .starts_with(b"e0d67c509fb203858ebcb2fe3f88c2aa.baas.nintendo.com")
        );
    }
    #[test]
    fn nsd_resolve_capacity_uses_utf16_count_before_any_zero_fill() {
        let service = fixture(false, "lp1");
        let (reply, host) = request(&service, 20, &[], "é\0".as_bytes(), 1, 4);
        success(&reply);
        assert_eq!(&host.output[..2], "é".as_bytes());
        let (reply, host) = request(&service, 20, &[], b"long\0", 3, 4);
        assert!(reply.fault.is_none());
        assert_eq!(reply.result, (8 << 9) | 141);
        assert!(host.writes.is_empty());
    }
    #[test]
    fn nsd_gates_keep_byte_results_and_disabled_state() {
        let service = fixture(false, "lp1");
        for command in [12, 60] {
            success(&request(&service, command, &[], &[], 0, 0).0);
        }
        for command in [61, 62] {
            let (reply, host) = request(&service, command, &[], &[], 0, 0);
            assert!(reply.fault.is_none());
            assert_eq!(reply.result, (1 << 9) | 141);
            assert!(host.writes.is_empty());
        }
        success(&request(&service, 15, &[1], &[], 0, 0).0);
        let (reply, _) = request(&service, 63, &[], &[], 0, 0);
        success(&reply);
        assert_eq!(reply.data, [0]);
        let (reply, _) = request(&service, 100, &[], &[], 0, 0);
        success(&reply);
        assert_eq!(reply.data, [1]);
        let (reply, _) = request(&service, 13, &2u32.to_le_bytes(), &[], 0, 0);
        assert_eq!(reply.result, (8 << 9) | 141);
        for (environment, value) in [("sd1", 2), ("sp1", 3), ("dp1", 4), ("xx", 0)] {
            assert_eq!(
                request(&fixture(false, environment), 100, &[], &[], 0, 0)
                    .0
                    .data,
                [value]
            );
        }
        assert!(matches!(
            request(&fixture(false, "x"), 100, &[], &[], 0, 0).0.fault,
            Some(ServiceFault::Native(_))
        ));
        for (command, data) in [(13, &[0, 0][..]), (15, &[][..])] {
            assert!(matches!(
                request(&service, command, data, &[], 0, 0).0.fault,
                Some(ServiceFault::Native(_))
            ));
        }
    }
    #[test]
    fn nsd_test_mode_and_unsupported_commands_return_errors() {
        let service = fixture(true, "lp1");
        let (reply, host) = request(&service, 11, &[], &[], 8, 8);
        assert_eq!(reply.result, (1 << 9) | 141);
        assert_eq!(host.output, [0; 8]);
        for command in [61, 62] {
            success(&request(&service, command, &[], &[], 0, 0).0);
        }
        for command in [5, 10, 14, 30, 31, 40, 41, 42, 43, 50, 51, 52, 101, 102] {
            assert!(service.command(Protocol::Cmif, command).is_some());
            assert!(matches!(
                request(&service, command, &[], &[], 0, 0).0.fault,
                Some(ServiceFault::Native(_))
            ));
        }
        assert!(service.command(Protocol::Tipc, 11).is_none());
        assert_eq!(
            request(&service, 100, &[], &[], 0, 0).0.result,
            (1 << 9) | 141
        );
    }
}
