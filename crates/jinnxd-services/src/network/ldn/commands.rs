//! Guest preparation and wireless state transitions.
use super::{
    Client, MultiplayerMode, Role, UserService, native, read_u32, result, wire::NetworkInfo,
};
use jinnxd_ipc::{BufferRange, RequestContext, ServiceFault, ServiceReply};
use std::sync::Arc;

struct Input<'a> {
    data: &'a [u8],
    offset: usize,
}
impl<'a> Input<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, offset: 0 }
    }
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], ServiceFault> {
        let bytes = self
            .data
            .get(self.offset..self.offset + N)
            .ok_or_else(|| native("truncated LDN request"))?;
        self.offset += N;
        Ok(bytes.try_into().unwrap())
    }
    fn u32(&mut self) -> Result<u32, ServiceFault> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
}
fn fill(context: &mut RequestContext<'_>, address: u64, size: i32) -> Result<(), ServiceFault> {
    // Clear complete words, leaving a nonaligned tail for
    // sizes >= 8. Writes remain incremental across memory faults.
    let words = size & !7;
    let mut offset = 0;
    while offset < words {
        context
            .host
            .write(address.wrapping_add(offset as u64), &[0; 8])
            .map_err(ServiceFault::Host)?;
        offset += 8;
    }
    offset = words;
    while offset < size - words {
        context
            .host
            .write(address.wrapping_add(offset as u64), &[0])
            .map_err(ServiceFault::Host)?;
        offset += 1;
    }
    Ok(())
}
fn pointer(context: &RequestContext<'_>) -> Result<BufferRange, ServiceFault> {
    context
        .message
        .pointers()
        .next()
        .map(|p| BufferRange {
            address: p.address,
            size: u64::from(p.size),
        })
        .ok_or_else(|| native("LDN input pointer is absent"))
}
fn pointer_bytes(context: &mut RequestContext<'_>) -> Result<Vec<u8>, ServiceFault> {
    let pointer = pointer(context)?;
    let mut bytes = vec![0; pointer.size as usize];
    context
        .host
        .read(pointer.address, &mut bytes)
        .map_err(ServiceFault::Host)?;
    Ok(bytes)
}
impl UserService {
    fn state(&self) -> i32 {
        self.shared.state.lock().unwrap().network_state
    }
    fn nifm(&self) -> u32 {
        self.shared.state.lock().unwrap().nifm_result
    }
    fn control(
        &self,
        context: &RequestContext<'_>,
    ) -> Result<Arc<jinnxd_catalog::LaunchContent>, ServiceFault> {
        let pid = context
            .message
            .pid()
            .unwrap_or(crate::receiving_host(context.host)?.process_id());
        self.runtime
            .programs
            .get(pid)
            .ok_or_else(|| native("LDN application control property is unavailable"))
    }
    fn first_id(&self, context: &RequestContext<'_>) -> Result<[u8; 8], ServiceFault> {
        Ok(self
            .control(context)?
            .control
            .local_communication_ids()
            .next()
            .unwrap()
            .to_le_bytes())
    }
    fn permitted(&self, context: &RequestContext<'_>, id: &[u8]) -> Result<bool, ServiceFault> {
        let permitted = self
            .control(context)?
            .control
            .local_communication_ids()
            .any(|entry| entry.to_le_bytes().as_slice() == id);
        crate::msg!(
            netlog,
            "ServiceLdn",
            "CheckLocalCommunicationIdPermission: {}",
            if permitted {
                "Checked!"
            } else {
                "Check failed!"
            }
        );
        Ok(permitted)
    }
    fn info(&self) -> Result<Option<NetworkInfo>, ServiceFault> {
        let info = match self.state() {
            3 => {
                let info = self.role(false)?.info();
                crate::msg!(netlog, "ServiceLdn", "GetNetworkInfoImpl: _accessPoint");
                Some(info)
            }
            5 => {
                let info = self.role(true)?.info();
                crate::msg!(netlog, "ServiceLdn", "GetNetworkInfoImpl: _station");
                Some(info)
            }
            _ => {
                crate::msg!(netlog, "ServiceLdn", "GetNetworkInfoImpl: Invalid state!");
                None
            }
        };
        crate::msg!(
            netlog,
            "ServiceLdn",
            "GetNetworkInfo: network available = {}",
            info.is_some()
        );
        Ok(info)
    }
    fn destroy(&self) -> Result<u32, ServiceFault> {
        if self.nifm() != 0 {
            crate::msg!(
                netlog,
                "ServiceLdn",
                "DestroyNetworkImpl: _nifmResultCode = {}",
                result_name(self.nifm())
            );
            return Ok(self.nifm());
        }
        let created = self.state() == 3;
        self.close_role(false)?;
        if created {
            self.shared.set_state(2);
            Ok(0)
        } else {
            crate::msg!(netlog, "ServiceLdn", "DestroyNetworkImpl: Invalid state!");
            Ok(result(32))
        }
    }
    fn disconnect(&self) -> Result<u32, ServiceFault> {
        if self.nifm() != 0 {
            crate::msg!(
                netlog,
                "ServiceLdn",
                "DisconnectImpl: _nifmResultCode = {}",
                result_name(self.nifm())
            );
            return Ok(self.nifm());
        }
        let connected = self.state() == 5;
        if connected {
            self.shared.set_state(4);
        }
        self.close_role(true)?;
        if connected {
            self.shared.state.lock().unwrap().disconnect_reason = 1;
            crate::msg!(
                netlog,
                "ServiceLdn",
                "DisconnectImpl: _disconnectReason = {}",
                disconnect_reason_name(1)
            );
            Ok(0)
        } else {
            crate::msg!(netlog, "ServiceLdn", "DisconnectImpl: Invalid state!");
            Ok(result(32))
        }
    }
    fn initialize(&self, context: &RequestContext<'_>) -> Result<u32, ServiceFault> {
        let result = self.initialize_impl(context)?;
        crate::msg!(
            netlog,
            "ServiceLdn",
            "InitializeImpl: resultCode = {}",
            result_name(result)
        );
        Ok(result)
    }
    fn initialize_impl(&self, context: &RequestContext<'_>) -> Result<u32, ServiceFault> {
        if self.state() == 1 {
            return Ok(result(96));
        }
        if !crate::network::interfaces::is_available()? {
            self.shared.state.lock().unwrap().nifm_result = result(22);
            return Ok(result(22));
        }
        let (mode, interface_id) = {
            let config = self.runtime.config.read().unwrap();
            (config.mode, config.interface_id.clone())
        };
        log::info!(
            target: "Msg::ServiceLdn",
            "Initializing with multiplayer mode: {}",
            match mode {
                MultiplayerMode::Disabled => "Disabled",
                MultiplayerMode::LdnRyu => "LdnRyu",
                MultiplayerMode::LdnMitm => "LdnMitm",
            }
        );
        let client = match mode {
            MultiplayerMode::Disabled => Client::disabled(),
            MultiplayerMode::LdnMitm => {
                let interface = crate::network::interfaces::get_local_interface(&interface_id)?
                    .ok_or_else(|| native("LDN selected interface is null"))?;
                Client::lan(
                    interface.ipv4_address,
                    interface.subnet_mask,
                    self.runtime.host_fault.clone(),
                )?
            }
            MultiplayerMode::LdnRyu => {
                // Resolution or client-construction failures select the disabled backend.
                let server = self.runtime.config.read().unwrap().server.clone();
                let address = match server {
                    None => {
                        Err("Cannot initialize RyuLDN with a null Multiplayer server.".to_owned())
                    }
                    Some(server) => match server.parse::<std::net::IpAddr>() {
                        Ok(address) => Ok(address),
                        Err(_) => match dns_lookup::lookup_host(&server) {
                            Ok(mut addresses) => addresses.next().ok_or_else(|| {
                                "Index was outside the bounds of the array.".to_owned()
                            }),
                            Err(error) => Err(error.to_string()),
                        },
                    },
                };
                match address {
                    Ok(address) => Client::ryu(&self.runtime, (address, 30456).into()),
                    Err(message) => {
                        log::error!(
                            target: "ServiceLdn",
                            "InitializeImpl: Could not locate RyuLDN server. Defaulting to stubbed wireless."
                        );
                        log::error!(target: "ServiceLdn", "InitializeImpl: {message}");
                        Client::disabled()
                    }
                }
            }
        };
        self.shared.state.lock().unwrap().client = Some(client.clone());
        let control = self.control(context)?;
        client.version(control.control.display_version_bytes());
        let mut state = self.shared.state.lock().unwrap();
        state.nifm_result = 0;
        state.network_state = 1;
        self.shared.writable.signal();
        Ok(0)
    }
    pub(super) fn run(
        &self,
        context: &mut RequestContext<'_>,
    ) -> Result<ServiceReply, ServiceFault> {
        let mut reply = ServiceReply::default();
        match context.command_id {
            0 => {
                if self.nifm() != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "GetState: _nifmResultCode = {}",
                        result_name(self.nifm())
                    );
                }
                reply.data = (if self.nifm() == 0 { self.state() } else { 6 })
                    .to_le_bytes()
                    .to_vec()
            }
            3 => {
                let reason = self.shared.state.lock().unwrap().disconnect_reason;
                reply.data = reason.to_le_bytes().to_vec();
                crate::msg!(
                    netlog,
                    "ServiceLdn",
                    "GetDisconnectReason: {}",
                    disconnect_reason_name(reason as u16 as u32)
                );
            }
            100 => {
                let mut state = self.shared.state.lock().unwrap();
                if state.event_handle == 0 {
                    state.event_handle = crate::receiving_host(context.host)?
                        .export_readable_event(&self.event)
                        .map_err(|_| native("service handle allocation failed"))?;
                }
                reply.copy_handles.push(state.event_handle);
            }
            1 | 101 => {
                let output = *context
                    .receive_buffers
                    .first()
                    .ok_or_else(|| native("LDN receive list is absent"))?;
                fill(context, output.address, 0x480)?;
                let caller = if context.command_id == 1 {
                    "GetNetworkInfo"
                } else {
                    "GetNetworkInfoLatestUpdate"
                };
                reply.result = self.nifm();
                if reply.result != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "{}: _nifmResultCode = {}",
                        caller,
                        result_name(reply.result)
                    );
                }
                if reply.result == 0 {
                    if let Some(info) = self.info()? {
                        if context.command_id == 101 {
                            let latest = self
                                .role(self.state() == 5)?
                                .latest((output.size / 8) as i32)?;
                            fill(context, output.address, output.size as i32)?;
                            for (index, row) in latest.iter().enumerate() {
                                context
                                    .host
                                    .write(output.address.wrapping_add(index as u64 * 8), row)
                                    .map_err(ServiceFault::Host)?;
                            }
                        }
                        context
                            .host
                            .write(output.address, &info.0)
                            .map_err(ServiceFault::Host)?;
                        context.require_hle_reply_pointer(0)?;
                        reply.pointer_sizes.push((0, 0x480));
                    } else {
                        reply.result = result(32);
                        crate::msg!(
                            netlog,
                            "ServiceLdn",
                            "{}: resultCode = {}",
                            caller,
                            result_name(reply.result)
                        );
                    }
                }
            }
            2 => {
                reply.result = self.nifm();
                if reply.result == 0 {
                    if matches!(self.state(), 3 | 5) {
                        self.role(self.state() == 5)?;
                        let proxy = self.client()?.proxy_config();
                        if proxy[..4] != [0; 4] {
                            log::info!(
                                target: "NetLog::ServiceLdn",
                                "GetIpv4Address: LDN obtained proxy IP."
                            );
                            reply.data.extend_from_slice(&proxy);
                            return Ok(reply);
                        }
                        let id = self.runtime.config.read().unwrap().interface_id.clone();
                        let interface = crate::network::interfaces::get_local_interface(&id)?;
                        if let Some(interface) = &interface {
                            log::info!(
                                target: "NetLog::ServiceLdn",
                                "GetIpv4Address: Console's LDN IP is \"{}\".",
                                interface.ipv4_address
                            );
                        }
                        let (ip, mask) = interface
                            .map(|i| (i.ipv4_address, i.subnet_mask))
                            .unwrap_or((
                                std::net::Ipv4Addr::LOCALHOST,
                                std::net::Ipv4Addr::new(255, 255, 255, 0),
                            ));
                        reply.data.extend_from_slice(&u32::from(ip).to_le_bytes());
                        reply.data.extend_from_slice(&u32::from(mask).to_le_bytes());
                    } else {
                        reply.result = result(96);
                    }
                }
            }
            4 | 5 => {
                let caller = if context.command_id == 4 {
                    "GetSecurityParameter"
                } else {
                    "GetNetworkConfig"
                };
                reply.result = self.nifm();
                if reply.result != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "{caller}: _nifmResultCode = {}",
                        result_name(reply.result)
                    );
                }
                if reply.result == 0 {
                    if let Some(info) = self.info()? {
                        reply.data = vec![0; 32];
                        if context.command_id == 4 {
                            reply.data[16..32].copy_from_slice(&info.0[16..32]);
                            crate::msg!(
                                netlog,
                                "ServiceLdn",
                                "GetSecurityParameter: security parameter read"
                            );
                        } else {
                            reply.data[..16].copy_from_slice(&info.0[..16]);
                            reply.data[16..18].copy_from_slice(&info.0[0x48..0x4a]);
                            reply.data[18] = info.0[0x66];
                            reply.data[20..22].copy_from_slice(&info.node(0)[46..48]);
                            crate::msg!(
                                netlog,
                                "ServiceLdn",
                                "GetNetworkConfig: network configuration read"
                            );
                        }
                    } else {
                        reply.result = result(32);
                        crate::msg!(
                            netlog,
                            "ServiceLdn",
                            "{caller}: resultCode = {}",
                            result_name(reply.result)
                        );
                    }
                }
            }
            102 | 103 => {
                let mut input = Input::new(context.data);
                let channel = u64::from_le_bytes(input.bytes()?) as u16;
                let mut filter: [u8; 96] = input.bytes()?;
                let output = context.output_buffer(0);
                reply.result = self.nifm();
                if reply.result != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "ScanImpl: _nifmResultCode = {}",
                        result_name(reply.result)
                    );
                }
                if reply.result == 0 {
                    reply.result = result(96);
                    let flags = filter[92];
                    if output.address != 0
                        && output.size != 0
                        && (flags & 4 == 0
                            || u32::from_le_bytes(filter[32..36].try_into().unwrap()) <= 3)
                        && (flags & 16 == 0 || filter[42] > 31)
                    {
                        if flags & 8 != 0 {
                            return Err(native("LDN MAC scan is unsupported"));
                        }
                        if flags <= 63 {
                            if self.state() - 3 >= 2 {
                                crate::msg!(netlog, "ServiceLdn", "ScanImpl: Invalid state!");
                                reply.result = result(32);
                            } else {
                                if filter[..8] == [255; 8] && self.client()?.needs_real_id() {
                                    filter[..8].copy_from_slice(&self.first_id(context)?);
                                }
                                fill(context, output.address, output.size as i32)?;
                                let networks = self.client()?.scan(
                                    if context.command_id == 102 {
                                        0
                                    } else {
                                        channel
                                    },
                                    &filter,
                                )?;
                                let mut count = 0u64;
                                for info in networks {
                                    context
                                        .host
                                        .write(output.address.wrapping_add(count * 0x480), &info.0)
                                        .map_err(ServiceFault::Host)?;
                                    count += 1;
                                    if count >= output.size / 0x480 {
                                        break;
                                    }
                                }
                                crate::msg!(
                                    netlog,
                                    "ServiceLdn",
                                    "Scan: returned {count} network records"
                                );
                                reply.result = 0;
                                reply.data = count.to_le_bytes().to_vec();
                            }
                        }
                    }
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "ScanImpl: resultCode = {}",
                        result_name(reply.result)
                    );
                }
            }
            104 => {
                reply.result = if read_u32(context)? > 1 {
                    result(96)
                } else if self.state() != 1 {
                    result(32)
                } else {
                    0
                }
            }
            106 => {
                let protocol = read_u32(context)?;
                if !matches!(protocol, 1 | 3) {
                    return Err(native("LDN protocol must be 1 or 3"));
                }
                crate::msg!(
                    netlog,
                    "ServiceLdn",
                    "SetProtocol: protocolValue = {protocol}"
                );
                crate::stub!(class "ServiceLdn", "SetProtocol", "protocolValue" = protocol);
            }
            200 | 300 => {
                let caller = if context.command_id == 200 {
                    "OpenAccessPoint"
                } else {
                    "OpenStation"
                };
                reply.result = self.nifm();
                if reply.result != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "{caller}: _nifmResultCode = {}",
                        result_name(reply.result)
                    );
                }
                if reply.result == 0 {
                    if self.state() != 1 {
                        crate::msg!(netlog, "ServiceLdn", "{caller}: Invalid state!");
                        reply.result = result(32);
                    } else {
                        let station = context.command_id == 300;
                        self.close_role(!station)?;
                        self.shared.set_state(if station { 4 } else { 2 });
                        if station {
                            self.close_role(true)?;
                        }
                        let role = Role::new(&self.shared, station);
                        self.client()?.subscribe(role.clone());
                        let mut state = self.shared.state.lock().unwrap();
                        *(if station {
                            &mut state.station
                        } else {
                            &mut state.access_point
                        }) = Some(role);
                        drop(state);
                        if station {
                            crate::msg!(netlog, "ServiceLdn", "OpenStation: station opened");
                        }
                    }
                }
            }
            201 | 301 => {
                reply.result = self.nifm();
                let station = context.command_id == 301;
                let caller = if station {
                    "CloseStation"
                } else {
                    "CloseAccessPoint"
                };
                if reply.result != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "{caller}: _nifmResultCode = {}",
                        result_name(reply.result)
                    );
                }
                if reply.result == 0 {
                    if matches!((station, self.state()), (false, 2 | 3) | (true, 4 | 5)) {
                        let _ = if station {
                            self.disconnect()?
                        } else {
                            self.destroy()?
                        };
                        self.shared.set_state(1);
                        if station {
                            crate::msg!(netlog, "ServiceLdn", "CloseStation: Closed.");
                        }
                    } else {
                        crate::msg!(netlog, "ServiceLdn", "{caller}: Invalid state!");
                        reply.result = result(32);
                    }
                }
            }
            202 | 203 => {
                let private = context.command_id == 203;
                let mut input = Input::new(context.data);
                let mut security: [u8; 68] = input.bytes()?;
                let parameter = if private {
                    Some(input.bytes::<32>()?)
                } else {
                    None
                };
                let user = input.bytes()?;
                let _: [u8; 4] = input.bytes()?;
                let mut config: [u8; 32] = input.bytes()?;
                if config[..8] == [255; 8] && self.client()?.needs_real_id() {
                    config[..8].copy_from_slice(&self.first_id(context)?);
                }
                if !self.permitted(context, &config[..8])? && self.client()?.needs_real_id() {
                    crate::msg!(netlog, "ServiceLdn", "CreateNetworkImpl: Invalid object!");
                    reply.result = result(97);
                    return Ok(reply);
                }
                reply.result = self.nifm();
                if reply.result != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "CreateNetworkImpl: _nifmResultCode = {}",
                        result_name(reply.result)
                    );
                }
                if reply.result == 0 {
                    config[16..18].fill(0);
                    security[..2].copy_from_slice(&1u16.to_le_bytes());
                    if config[18] > 8 {
                        reply.result = result(96);
                    } else if self.state() != 2 {
                        crate::msg!(netlog, "ServiceLdn", "CreateNetworkImpl: Invalid state!");
                        reply.result = result(32);
                    } else {
                        let addresses = if private {
                            let bytes = pointer_bytes(context)?;
                            Some(
                                bytes
                                    .get(..96)
                                    .ok_or_else(|| native("truncated LDN address list"))?
                                    .to_vec(),
                            )
                        } else {
                            None
                        };
                        let advertise = self.role(false)?.advertise_data();
                        let mut request = vec![0; if private { 316 } else { 188 }];
                        request[..68].copy_from_slice(&security);
                        let user_offset = if private { 100 } else { 68 };
                        request[user_offset..user_offset + 48].copy_from_slice(&user);
                        request[user_offset + 48..user_offset + 80].copy_from_slice(&config);
                        if let (Some(parameter), Some(addresses)) = (parameter, addresses) {
                            request[68..100].copy_from_slice(&parameter);
                            request[180..276].copy_from_slice(&addresses);
                        }
                        let _ = self.client()?.create(
                            &security,
                            &user,
                            &config,
                            private,
                            request,
                            advertise.as_deref(),
                        )?;
                        if private {
                            crate::msg!(
                                netlog,
                                "ServiceLdn",
                                "CreateNetwork: private request processed"
                            );
                        } else {
                            crate::msg!(netlog, "ServiceLdn", "CreateNetwork: request processed");
                        }
                    }
                }
            }
            204 => reply.result = self.destroy()?,
            205 => {
                let node = read_u32(context)?;
                reply.result = if self.nifm() != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "RejectImpl: _nifmResultCode = {}",
                        result_name(self.nifm())
                    );
                    self.nifm()
                } else if self.state() != 3 {
                    crate::msg!(netlog, "ServiceLdn", "RejectImpl: Invalid state!");
                    result(32)
                } else {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "RejectImpl: disconnectReason = {} | nodeId = {node}",
                        disconnect_reason_name(5)
                    );
                    self.client()?.reject(node)
                };
            }
            206 => {
                let input = context.input_buffer(0);
                reply.result = self.nifm();
                if reply.result != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "SetAdvertiseData: _nifmResultCode = {}",
                        result_name(reply.result)
                    );
                }
                if reply.result == 0 {
                    if input.size == 0 || input.size > 384 {
                        crate::msg!(netlog, "ServiceLdn", "SetAdvertiseData: Invalid argument!");
                        reply.result = result(96);
                    } else if !matches!(self.state(), 2 | 3) {
                        crate::msg!(netlog, "ServiceLdn", "SetAdvertiseData: Invalid state!");
                        reply.result = result(32);
                    } else {
                        let mut bytes = vec![0; input.size as usize];
                        context
                            .host
                            .read(input.address, &mut bytes)
                            .map_err(ServiceFault::Host)?;
                        crate::msg!(
                            netlog,
                            "ServiceLdn",
                            "SetAdvertiseData: advertiseData = System.Byte[]"
                        );
                        self.role(false)?.advertise(bytes.clone());
                        self.client()?.advertise(&bytes)?;
                    }
                }
            }
            207 => {
                let policy = Input::new(context.data).bytes::<1>()?[0];
                reply.result = self.nifm();
                if reply.result != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "SetStationAcceptPolicy: _nifmResultCode = {}",
                        result_name(reply.result)
                    );
                }
                if reply.result == 0 {
                    reply.result = if policy > 3 {
                        crate::msg!(
                            netlog,
                            "ServiceLdn",
                            "SetStationAcceptPolicy: Invalid argument!"
                        );
                        result(96)
                    } else if !matches!(self.state(), 2 | 3) {
                        crate::msg!(
                            netlog,
                            "ServiceLdn",
                            "SetStationAcceptPolicy: Invalid state!"
                        );
                        result(32)
                    } else {
                        crate::msg!(
                            netlog,
                            "ServiceLdn",
                            "SetStationAcceptPolicy: acceptPolicy = {}",
                            ["AcceptAll", "RejectAll", "BlackList", "WhiteList"][policy as usize]
                        );
                        self.role(false)?;
                        self.client()?.policy(policy);
                        0
                    };
                }
            }
            208 | 209 => {
                reply.result = self.nifm();
                if reply.result != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "{}: _nifmResultCode = {}",
                        if context.command_id == 208 {
                            "AddAcceptFilterEntry"
                        } else {
                            "ClearAcceptFilter"
                        },
                        result_name(reply.result)
                    );
                }
            }
            302 | 303 => {
                let private = context.command_id == 303;
                let mut input = Input::new(context.data);
                let mut security: [u8; 68] = input.bytes()?;
                let parameter = if private {
                    Some(input.bytes::<32>()?)
                } else {
                    None
                };
                let user = input.bytes()?;
                let version = input.u32()?;
                let option = input.u32()?;
                let mut info = NetworkInfo::default();
                let private_config = if private {
                    let _: [u8; 4] = input.bytes()?;
                    Some(input.bytes::<32>()?)
                } else {
                    let bytes = pointer_bytes(context)?;
                    info.0.copy_from_slice(
                        bytes
                            .get(..0x480)
                            .ok_or_else(|| native("truncated LDN network info"))?,
                    );
                    None
                };
                if info.0[..8] == [255; 8] && self.client()?.needs_real_id() {
                    info.0[..8].copy_from_slice(&self.first_id(context)?);
                }
                if !self.permitted(context, &info.0[..8])? && self.client()?.needs_real_id() {
                    crate::msg!(netlog, "ServiceLdn", "ConnectImpl: Invalid object!");
                    reply.result = result(97);
                    return Ok(reply);
                }
                reply.result = self.nifm();
                if reply.result != 0 {
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "ConnectImpl: _nifmResultCode = {}",
                        result_name(reply.result)
                    );
                }
                if reply.result == 0 {
                    security[..2].copy_from_slice(&1u16.to_le_bytes());
                    if option > 1
                        || version >> 15 != 0
                        || u16::from_le_bytes(security[2..4].try_into().unwrap()) > 64
                    {
                        reply.result = result(96);
                    } else if self.state() != 4 {
                        crate::msg!(netlog, "ServiceLdn", "ConnectImpl: Invalid state!");
                        reply.result = result(32);
                    } else {
                        self.role(true)?;
                        let mut request = vec![0; if private { 192 } else { 1280 }];
                        request[..68].copy_from_slice(&security);
                        let user_offset = if private { 100 } else { 68 };
                        request[user_offset..user_offset + 48].copy_from_slice(&user);
                        request[user_offset + 48..user_offset + 52]
                            .copy_from_slice(&version.to_le_bytes());
                        request[user_offset + 52..user_offset + 56]
                            .copy_from_slice(&option.to_le_bytes());
                        if let (Some(parameter), Some(config)) = (parameter, private_config) {
                            request[68..100].copy_from_slice(&parameter);
                            request[160..192].copy_from_slice(&config);
                        } else {
                            request[128..].copy_from_slice(&info.0);
                        }
                        reply.result = match self
                            .client()?
                            .connect(&info, &user, version, private, &request)?
                        {
                            0 => 0,
                            2 => result(144),
                            3 => result(113),
                            4 => result(114),
                            5 => result(64),
                            6 => result(65),
                            7 => result(66),
                            8 => result(67),
                            _ => result(16),
                        };
                        if private {
                            crate::msg!(
                                netlog,
                                "ServiceLdn",
                                "Connect: private request result {}, communication version {version}, option {option}",
                                result_name(reply.result)
                            );
                        } else {
                            crate::msg!(
                                netlog,
                                "ServiceLdn",
                                "Connect: request result {}, communication version {version}, option {option}",
                                result_name(reply.result)
                            );
                        }
                    }
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "ConnectImpl: resultCode = {}",
                        result_name(reply.result)
                    );
                }
            }
            304 => reply.result = self.disconnect()?,
            400 | 402 => {
                if context.command_id == 402 {
                    let mut input = Input::new(context.data);
                    input.u32()?;
                    input.u32()?;
                }
                reply.result = self.initialize(context)?;
            }
            401 => {
                reply.result = self.nifm();
                if reply.result != 0 {
                    // Report the disconnect reason when the NIFM request fails.
                    let reason = self.shared.state.lock().unwrap().disconnect_reason;
                    crate::msg!(
                        netlog,
                        "ServiceLdn",
                        "Finalize: _disconnectReason = {}",
                        disconnect_reason_name(reason as u16 as u32)
                    );
                    return Ok(reply);
                }
                crate::msg!(netlog, "ServiceLdn", "FinalizeImpl");
                let state = self.state();
                match state {
                    2 => self.close_role(false)?,
                    3 => {
                        self.destroy()?;
                    }
                    4 => self.close_role(true)?,
                    5 => {
                        self.disconnect()?;
                    }
                    _ => {}
                }
                if state != 0 {
                    self.shared.set_state(0);
                    let client = self.shared.state.lock().unwrap().client.clone();
                    if let Some(client) = client {
                        client.dispose()?;
                    }
                    self.shared.state.lock().unwrap().client = None;
                }
                self.shared.disconnect_reason(0);
                let mut state = self.shared.state.lock().unwrap();
                if state.event_handle != 0 {
                    let _ = crate::receiving_host(context.host)?.close_handle(state.event_handle);
                    state.event_handle = 0;
                }
                drop(state);
                crate::msg!(
                    netlog,
                    "ServiceLdn",
                    "Finalize: resultCode = {}",
                    result_name(0)
                );
            }
            _ => unreachable!(),
        }
        Ok(reply)
    }
}
/// Format an LDN result code for logs.
fn result_name(code: u32) -> String {
    let name = if code == 0 {
        "Success"
    } else if code & 0x1ff == 203 {
        match code >> 9 {
            16 => "DeviceNotAvailable",
            22 => "DeviceDisabled",
            32 => "InvalidState",
            48 => "NodeNotFound",
            64 => "ConnectFailure",
            65 => "ConnectNotFound",
            66 => "ConnectTimeout",
            67 => "ConnectRejected",
            96 => "InvalidArgument",
            97 => "InvalidObject",
            113 => "VersionTooLow",
            114 => "VersionTooHigh",
            144 => "TooManyPlayers",
            _ => return (code as i32).to_string(),
        }
    } else {
        return (code as i32).to_string();
    };
    name.to_owned()
}
/// Format an LDN disconnect reason for logs.
fn disconnect_reason_name(reason: u32) -> String {
    [
        "None",
        "DisconnectedByUser",
        "DisconnectedBySystem",
        "DestroyedByUser",
        "DestroyedBySystem",
        "Rejected",
        "SignalLost",
    ]
    .get(reason as usize)
    .map_or_else(|| reason.to_string(), |name| (*name).to_owned())
}
