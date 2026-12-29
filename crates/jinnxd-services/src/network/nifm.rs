//! Network interface state and per-client internet requests.
mod address_change;
use super::interfaces::{self, LocalInterface};
use jinnxd_ipc::{
    CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply, sm::ServiceName,
};
use jinnxd_kernel::{
    ReadableEvent,
    service_host::{HostedService, SmServiceFactory},
};
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicBool, Ordering},
};

pub struct NifmState {
    internet: Arc<AtomicBool>,
    chosen_interface: Arc<RwLock<String>>,
    disable_accepted: Arc<AtomicBool>,
    clients: Mutex<Clients>,
    addresses: address_change::AddressMonitor,
}
impl NifmState {
    pub fn new(
        internet: Arc<AtomicBool>,
        chosen_interface: Arc<RwLock<String>>,
        disable_accepted: Arc<AtomicBool>,
    ) -> Self {
        Self {
            internet,
            chosen_interface,
            disable_accepted,
            clients: Mutex::default(),
            addresses: address_change::AddressMonitor::default(),
        }
    }
    fn general(self: &Arc<Self>) -> Result<GeneralService, ServiceFault> {
        let id = self.clients.lock().unwrap().count();
        let accepted = !self.disable_accepted.load(Ordering::SeqCst);
        let cache = Arc::new(Mutex::new(InterfaceCache::default()));
        self.addresses.subscribe(cache.clone())?;
        self.clients.lock().unwrap().add(id, accepted);
        Ok(GeneralService {
            state: self.clone(),
            id,
            cache,
            disposed: AtomicBool::new(false),
        })
    }
}
pub fn hle_factories(state: Arc<NifmState>) -> Vec<(ServiceName, SmServiceFactory)> {
    ["nifm:a", "nifm:s", "nifm:u"]
        .into_iter()
        .map(|name| {
            let state = state.clone();
            (
                ServiceName::decode(name.as_bytes()).unwrap(),
                Arc::new(move |_: &RequestContext<'_>| {
                    Ok(HostedService {
                        object: Arc::new(StaticService {
                            state: state.clone(),
                        }),
                        server: None,
                    })
                }) as SmServiceFactory,
            )
        })
        .collect()
}
struct StaticService {
    state: Arc<NifmState>,
}
impl Service for StaticService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 4 | 5)).then(CommandSpec::default)
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        match self.state.general() {
            Ok(general) => ServiceReply {
                objects: vec![Some(Arc::new(general))],
                ..Default::default()
            },
            Err(fault) => ServiceReply {
                fault: Some(fault),
                ..Default::default()
            },
        }
    }
}
const NO_INTERNET: u32 = (300 << 9) | 110;
struct GeneralService {
    state: Arc<NifmState>,
    id: i32,
    cache: Arc<Mutex<InterfaceCache>>,
    disposed: AtomicBool,
}
fn log_local_ip(caller: &str, interface: &LocalInterface) {
    log::info!(
        target: "ServiceNifm",
        "{caller}: Console's local IP is \"{}\".",
        interface.ipv4_address
    );
}
fn native_error(message: &str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message)))
}
fn scalar_u32(data: &[u8]) -> Result<u32, ServiceFault> {
    Ok(u32::from_le_bytes(
        data.get(..4)
            .ok_or_else(|| native_error("request ended early"))?
            .try_into()
            .unwrap(),
    ))
}
fn reply(data: Vec<u8>) -> ServiceReply {
    ServiceReply {
        data,
        ..Default::default()
    }
}
fn address_bytes(ip: Option<&std::net::IpAddr>) -> [u8; 4] {
    match ip {
        Some(std::net::IpAddr::V4(ip)) => ip.octets(),
        Some(std::net::IpAddr::V6(ip)) => ip.octets()[..4].try_into().unwrap(),
        None => [0; 4],
    }
}
fn ip_settings(interface: &LocalInterface) -> [u8; 22] {
    let mut data = [0; 22];
    data[0] = u8::from(interface.dhcp);
    data[1..5].copy_from_slice(&interface.ipv4_address.octets());
    data[5..9].copy_from_slice(&interface.subnet_mask.octets());
    data[9..13].copy_from_slice(&address_bytes(interface.gateways.first()));
    data[13] = u8::from(interface.dynamic_dns);
    data[14..18].copy_from_slice(&address_bytes(interface.dns.first()));
    data[18..22].copy_from_slice(&address_bytes(
        interface.dns.get(1).or_else(|| interface.dns.first()),
    ));
    data
}
/// The profile's name; its UUID is random, as the console's are.
const PROFILE_NAME: &[u8] = b"jinnxd Network";
/// `sf::NetworkProfileDataV1`: the 22 IP setting bytes, an empty proxy
/// setting and MTU, the UUID at 0xc2 and the name at 0xd2.
fn profile_v1(interface: &LocalInterface) -> Result<[u8; 0x17c], ServiceFault> {
    let mut profile = [0; 0x17c];
    profile[..22].copy_from_slice(&ip_settings(interface));
    random_uuid(&mut profile[0xc2..0xd2])?;
    profile[0xd2..0xd2 + PROFILE_NAME.len()].copy_from_slice(PROFILE_NAME);
    Ok(profile)
}
/// `sf::NetworkProfileDataV2`, laid out as nn::nifm's conversion to its
/// public profile reads it: `IpSettingDataV2` in its first 0xf8 bytes, with
/// the address mode at 0, the address, mask and gateway at 4, the DNS mode
/// at 0x20 and two servers at 0x24, an empty proxy setting at 0x4c and the
/// MTU at 0xf6; the UUID at 0xf8, the name at 0x108 and the profile flags
/// from 0x148. The flag at 0x14c is the one the conversion sets for every
/// V1 profile, so a V2 profile carries it too.
fn profile_v2(interface: &LocalInterface) -> Result<[u8; 0x1b4], ServiceFault> {
    let ip = ip_settings(interface);
    let mut profile = [0; 0x1b4];
    profile[0] = ip[0];
    profile[4..16].copy_from_slice(&ip[1..13]);
    profile[0x20] = ip[13];
    profile[0x24..0x2c].copy_from_slice(&ip[14..22]);
    random_uuid(&mut profile[0xf8..0x108])?;
    profile[0x108..0x108 + PROFILE_NAME.len()].copy_from_slice(PROFILE_NAME);
    profile[0x14c] = 1;
    Ok(profile)
}
fn random_uuid(uuid: &mut [u8]) -> Result<(), ServiceFault> {
    getrandom::getrandom(uuid).map_err(|error| native_error(&error.to_string()))
}
impl GeneralService {
    fn local_interface(&self) -> Result<Option<LocalInterface>, ServiceFault> {
        self.cache.lock().unwrap().get(
            interfaces::is_available,
            || self.state.chosen_interface.read().unwrap().clone(),
            interfaces::get_local_interface,
        )
    }
    fn execute(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        match c.command_id {
            1 => {
                let position = c
                    .receive_buffers
                    .first()
                    .ok_or_else(|| native_error("missing NIFM receive-list descriptor"))?
                    .address;
                c.require_hle_reply_pointer(0)?;
                c.host
                    .write(position, &self.id.to_le_bytes())
                    .map_err(ServiceFault::Host)?;
                Ok(ServiceReply {
                    pointer_sizes: vec![(0, 4)],
                    ..Default::default()
                })
            }
            4 => {
                let version = scalar_u32(c.data)?;
                crate::stub!(class "ServiceNifm", "CreateRequest", "version" = version);
                let (first, _) =
                    jinnxd_kernel::event_pair(&crate::receiving_host(c.host)?.scheduler_wake());
                let (second, _) =
                    jinnxd_kernel::event_pair(&crate::receiving_host(c.host)?.scheduler_wake());
                Ok(ServiceReply {
                    objects: vec![Some(Arc::new(RequestService {
                        internet: self.state.internet.clone(),
                        events: [first, second],
                        handles: Mutex::new([0; 2]),
                    }))],
                    ..Default::default()
                })
            }
            // `GetCurrentNetworkProfile`, with the Switch 1 profile layout
            // (5) or the Switch 2 one (101).
            5 | 101 => {
                let position = c
                    .receive_buffers
                    .first()
                    .ok_or_else(|| native_error("missing NIFM receive-list descriptor"))?
                    .address;
                let Some(interface) = self.local_interface()? else {
                    return Ok(ServiceReply {
                        result: NO_INTERNET,
                        ..Default::default()
                    });
                };
                log_local_ip("GetCurrentNetworkProfile", &interface);
                c.require_hle_reply_pointer(0)?;
                let size = if c.command_id == 5 {
                    let profile = profile_v1(&interface)?;
                    c.host.write(position, &profile).map(|()| profile.len())
                } else {
                    let profile = profile_v2(&interface)?;
                    c.host.write(position, &profile).map(|()| profile.len())
                }
                .map_err(ServiceFault::Host)?;
                Ok(ServiceReply {
                    pointer_sizes: vec![(0, size as u16)],
                    ..Default::default()
                })
            }
            12 | 15 => {
                let Some(interface) = self.local_interface()? else {
                    return Ok(ServiceReply {
                        result: NO_INTERNET,
                        ..Default::default()
                    });
                };
                log_local_ip(
                    if c.command_id == 12 {
                        "GetCurrentIpAddress"
                    } else {
                        "GetCurrentIpConfigInfo"
                    },
                    &interface,
                );
                Ok(reply(if c.command_id == 12 {
                    interface.ipv4_address.octets().to_vec()
                } else {
                    ip_settings(&interface).to_vec()
                }))
            }
            18 => Ok(if interfaces::is_available()? {
                reply(vec![1, 3, 4])
            } else {
                ServiceReply {
                    result: NO_INTERNET,
                    ..Default::default()
                }
            }),
            21 => {
                let position = c
                    .message
                    .pointers()
                    .next()
                    .ok_or_else(|| native_error("missing NIFM pointer descriptor"))?
                    .address;
                let mut bytes = [0; 4];
                c.host
                    .read(position, &mut bytes)
                    .map_err(ServiceFault::Host)?;
                let accepted = self
                    .state
                    .clients
                    .lock()
                    .unwrap()
                    .accepted(i32::from_le_bytes(bytes))?;
                Ok(reply(vec![u8::from(accepted)]))
            }
            _ => unreachable!(),
        }
    }
}
impl Service for GeneralService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 1 | 4 | 5 | 12 | 15 | 18 | 21 | 101))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.execute(c).unwrap_or_else(|fault| ServiceReply {
            fault: Some(fault),
            ..Default::default()
        })
    }
    fn close(&self) -> Result<(), ServiceFault> {
        if !self.disposed.swap(true, Ordering::SeqCst) {
            self.state.addresses.unsubscribe(&self.cache);
            self.state.clients.lock().unwrap().remove(self.id)?;
        }
        Ok(())
    }
}
struct RequestService {
    internet: Arc<AtomicBool>,
    events: [ReadableEvent; 2],
    handles: Mutex<[u32; 2]>,
}
impl RequestService {
    fn execute(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        match c.command_id {
            0 => {
                crate::stub!(class "ServiceNifm", "GetRequestState");
                Ok(reply(
                    if self.internet.load(Ordering::SeqCst) {
                        3i32
                    } else {
                        1i32
                    }
                    .to_le_bytes()
                    .to_vec(),
                ))
            }
            1 | 3 | 4 | 11 => {
                crate::stub!(
                    class "ServiceNifm",
                    match c.command_id {
                        1 => "GetResult",
                        3 => "Cancel",
                        4 => "Submit",
                        _ => "SetConnectionConfirmationOption",
                    }
                );
                Ok(ServiceReply::default())
            }
            2 => {
                let mut handles = self.handles.lock().unwrap();
                for (handle, event) in handles.iter_mut().zip(&self.events) {
                    if *handle == 0 {
                        *handle = crate::receiving_host(c.host)?
                            .export_readable_event(event)
                            .map_err(|_| native_error("service handle allocation failed"))?;
                    }
                }
                Ok(ServiceReply {
                    copy_handles: handles.to_vec(),
                    ..Default::default()
                })
            }
            21 => {
                let _theme = scalar_u32(c.data)?;
                crate::stub!(class "ServiceNifm", "GetAppletInfo");
                Ok(ServiceReply {
                    result: (180 << 9) | 110,
                    ..Default::default()
                })
            }
            _ => unreachable!(),
        }
    }
}
impl Service for RequestService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0..=4 | 11 | 21)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.execute(c).unwrap_or_else(|fault| ServiceReply {
            fault: Some(fault),
            ..Default::default()
        })
    }
}
#[derive(Default)]
struct InterfaceCache {
    chosen: Option<String>,
    interface: Option<LocalInterface>,
}
impl InterfaceCache {
    fn get(
        &mut self,
        available: impl FnOnce() -> Result<bool, ServiceFault>,
        chosen: impl FnOnce() -> String,
        lookup: impl FnOnce(&str) -> Result<Option<LocalInterface>, ServiceFault>,
    ) -> Result<Option<LocalInterface>, ServiceFault> {
        if !available()? {
            return Ok(None);
        }
        let chosen = chosen();
        if self.interface.is_none() || self.chosen.as_ref() != Some(&chosen) {
            self.chosen = Some(chosen.clone());
            self.interface = lookup(&chosen)?;
        }
        Ok(self.interface.clone())
    }
    fn invalidate(&mut self) {
        log::info!(
            target: "ServiceNifm",
            "LocalInterfaceCacheHandler: NetworkAddress changed, invalidating cached data."
        );
        self.interface = None;
    }
}
#[derive(Default)]
struct Clients(Vec<(i32, bool)>);
impl Clients {
    fn count(&self) -> i32 {
        self.0.len() as i32
    }
    fn add(&mut self, client_id: i32, accepted: bool) {
        self.0.push((client_id, accepted));
    }
    fn accepted(&self, id: i32) -> Result<bool, ServiceFault> {
        self.0
            .iter()
            .find(|(client, _)| *client == id)
            .map(|(_, accepted)| *accepted)
            .ok_or_else(|| native_error("NIFM client ID not found"))
    }
    fn remove(&mut self, id: i32) -> Result<(), ServiceFault> {
        let index = usize::try_from(id)
            .ok()
            .filter(|index| *index < self.0.len())
            .ok_or_else(|| native_error("NIFM client index out of range"))?;
        self.0.remove(index);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;
    fn interface(last: u8) -> LocalInterface {
        LocalInterface {
            ipv4_address: Ipv4Addr::new(192, 0, 2, last),
            subnet_mask: Ipv4Addr::new(255, 255, 255, 0),
            gateways: vec![],
            dns: vec![],
            dhcp: false,
            dynamic_dns: false,
        }
    }
    #[test]
    fn unavailable_preserves_cached_snapshot_and_chosen_id() {
        let mut cache = InterfaceCache::default();
        assert_eq!(
            cache
                .get(|| Ok(true), || "first".into(), |_| Ok(Some(interface(1))))
                .unwrap(),
            Some(interface(1))
        );
        assert_eq!(
            cache
                .get(
                    || Ok(false),
                    || "second".into(),
                    |_| panic!("unavailable must not look up NIC")
                )
                .unwrap(),
            None
        );
        assert_eq!(cache.chosen.as_deref(), Some("first"));
        assert_eq!(
            cache
                .get(
                    || Ok(true),
                    || "first".into(),
                    |_| panic!("cached snapshot remains")
                )
                .unwrap(),
            Some(interface(1))
        );
    }
    #[test]
    fn nifm_failed_id_lookup_keeps_old_snapshot_with_new_id() {
        let mut cache = InterfaceCache::default();
        cache
            .get(|| Ok(true), || "first".into(), |_| Ok(Some(interface(1))))
            .unwrap();
        assert!(matches!(
            cache.get(
                || Ok(true),
                || "second".into(),
                |_| Err(ServiceFault::Native(Box::new(std::io::Error::other(
                    "lookup failed"
                ))))
            ),
            Err(ServiceFault::Native(_))
        ));
        assert_eq!(cache.chosen.as_deref(), Some("second"));
        assert_eq!(
            cache
                .get(
                    || Ok(true),
                    || "second".into(),
                    |_| panic!("failed assignment must retain the existing snapshot")
                )
                .unwrap(),
            Some(interface(1))
        );
    }
    #[test]
    fn address_invalidation_and_null_selection_retry_current_id() {
        let mut cache = InterfaceCache::default();
        cache
            .get(|| Ok(true), || "first".into(), |_| Ok(Some(interface(1))))
            .unwrap();
        cache.invalidate();
        assert_eq!(cache.chosen.as_deref(), Some("first"));
        assert_eq!(
            cache
                .get(|| Ok(true), || "first".into(), |_| Ok(None))
                .unwrap(),
            None
        );
        assert_eq!(
            cache
                .get(|| Ok(true), || "first".into(), |_| Ok(Some(interface(2))))
                .unwrap(),
            Some(interface(2))
        );
    }
    #[test]
    fn nifm_count_ids_duplicate_and_removal_uses_saved_index() {
        let mut clients = Clients::default();
        let first = clients.count();
        clients.add(first, true);
        let second = clients.count();
        clients.add(second, false);
        assert_eq!((first, second), (0, 1));
        clients.remove(first).unwrap();
        let third = clients.count();
        clients.add(third, true);
        assert_eq!(third, second);
        assert!(!clients.accepted(third).unwrap());
        clients.remove(second).unwrap();
        assert!(!clients.accepted(second).unwrap());
        assert!(matches!(
            clients.remove(second),
            Err(ServiceFault::Native(_))
        ));
        assert!(matches!(
            clients.accepted(first),
            Err(ServiceFault::Native(_))
        ));
    }
}
