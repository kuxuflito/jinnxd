//! Host interface selection shared by NIFM and local networking callers.
use jinnxd_ipc::ServiceFault;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "linux")]
use linux as native;
#[cfg(target_os = "windows")]
use windows as native;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LocalInterface {
    pub ipv4_address: Ipv4Addr,
    pub subnet_mask: Ipv4Addr,
    pub gateways: Vec<IpAddr>,
    pub dns: Vec<IpAddr>,
    pub dhcp: bool,
    pub dynamic_dns: bool,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Other,
    Loopback,
    Tunnel,
}
struct Adapter {
    id: String,
    /// What the host calls the adapter; its ID where the host has no other name.
    name: String,
    kind: Kind,
    up: bool,
    unknown: bool,
    unicast: Vec<SocketAddr>,
    supports_ipv4: bool,
    ipv4: Vec<(Ipv4Addr, Ipv4Addr)>,
    gateways: Vec<IpAddr>,
    dns: Vec<IpAddr>,
    dhcp: bool,
    dynamic_dns: bool,
}
/// A host network adapter, as the LAN interface setting names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetworkAdapter {
    pub id: String,
    pub name: String,
}
/// The host's network adapters, in the host's order.
pub fn adapters() -> Result<Vec<NetworkAdapter>, ServiceFault> {
    Ok(native::enumerate()?
        .into_iter()
        .map(|adapter| NetworkAdapter {
            id: adapter.id,
            name: adapter.name,
        })
        .collect())
}
fn native_error(message: &str) -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::other(message)))
}
pub(crate) fn is_available() -> Result<bool, ServiceFault> {
    let adapters = native::enumerate();
    #[cfg(target_os = "windows")]
    if let Err(ServiceFault::Native(error)) = &adapters
        && error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|error| error.raw_os_error().is_some())
    {
        return Ok(false);
    }
    Ok(available(&adapters?))
}
pub(crate) fn get_local_interface(
    interface_id: &str,
) -> Result<Option<LocalInterface>, ServiceFault> {
    if !is_available()? {
        return Ok(None);
    }
    Ok(select(&native::enumerate()?, interface_id))
}
pub(crate) fn unicast_addresses() -> Result<Vec<SocketAddr>, ServiceFault> {
    Ok(collect_unicast(&native::enumerate()?))
}
fn collect_unicast(adapters: &[Adapter]) -> Vec<SocketAddr> {
    adapters
        .iter()
        .filter(|adapter| adapter.up || adapter.unknown)
        .flat_map(|adapter| adapter.unicast.iter().copied())
        .collect()
}
fn available(adapters: &[Adapter]) -> bool {
    adapters
        .iter()
        .any(|adapter| adapter.up && adapter.kind == Kind::Other)
}
fn select(adapters: &[Adapter], interface_id: &str) -> Option<LocalInterface> {
    let mut selected = None;
    let has_preference = interface_id != "0";
    for adapter in adapters {
        let preferred = adapter.id == interface_id;
        if !(preferred
            || (selected.is_none() && adapter.kind != Kind::Loopback && adapter.supports_ipv4))
        {
            continue;
        }
        if !preferred && (adapter.gateways.is_empty() || adapter.dns.is_empty()) {
            continue;
        }
        let Some(&(ipv4_address, subnet_mask)) = adapter.ipv4.first() else {
            continue;
        };
        selected = Some(LocalInterface {
            ipv4_address,
            subnet_mask,
            gateways: adapter.gateways.clone(),
            dns: adapter.dns.clone(),
            dhcp: adapter.dhcp,
            dynamic_dns: adapter.dynamic_dns,
        });
        if preferred || !has_preference {
            break;
        }
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    fn adapter(id: &str, address: [u8; 4]) -> Adapter {
        Adapter {
            id: id.into(),
            name: id.into(),
            kind: Kind::Other,
            up: true,
            unknown: false,
            unicast: vec![SocketAddr::from((address, 0))],
            supports_ipv4: true,
            ipv4: vec![(address.into(), [255, 255, 255, 0].into())],
            gateways: vec!["192.0.2.1".parse().unwrap()],
            dns: vec!["2001:db8::53".parse().unwrap()],
            dhcp: true,
            dynamic_dns: false,
        }
    }
    #[test]
    fn discovery_keeps_unicast_order_scope_and_loopback_state() {
        let mut down = adapter("down", [192, 0, 2, 9]);
        down.up = false;
        let mut loopback = adapter("lo", [127, 0, 0, 1]);
        loopback.kind = Kind::Loopback;
        loopback
            .unicast
            .push(std::net::SocketAddrV6::new("fe80::1".parse().unwrap(), 0, 0, 17).into());
        let mut unknown = adapter("unknown", [192, 0, 2, 2]);
        unknown.up = false;
        unknown.unknown = true;
        assert_eq!(
            collect_unicast(&[down, loopback, unknown]),
            vec![
                "127.0.0.1:0".parse().unwrap(),
                std::net::SocketAddrV6::new("fe80::1".parse().unwrap(), 0, 0, 17).into(),
                "192.0.2.2:0".parse().unwrap(),
            ]
        );
    }
    #[test]
    fn interface_preference_overrides_fallback_even_when_down() {
        let fallback = adapter("first", [192, 0, 2, 2]);
        let mut preferred = adapter("lo", [127, 0, 0, 1]);
        preferred.kind = Kind::Loopback;
        preferred.up = false;
        preferred.gateways.clear();
        preferred.dns.clear();
        let selected = select(&[fallback, preferred], "lo").unwrap();
        assert_eq!(selected.ipv4_address, Ipv4Addr::LOCALHOST);
        assert!(selected.gateways.is_empty());
        assert!(selected.dns.is_empty());
    }
    #[test]
    fn default_interface_uses_order_despite_operational_state() {
        let mut first = adapter("first", [192, 0, 2, 2]);
        first.up = false;
        first.kind = Kind::Tunnel;
        let second = adapter("second", [198, 51, 100, 2]);
        assert_eq!(
            select(&[first, second], "0").unwrap().ipv4_address,
            Ipv4Addr::new(192, 0, 2, 2)
        );
    }
    #[test]
    fn missing_ipv4_preference_keeps_first_eligible_fallback() {
        let mut no_dns = adapter("no_dns", [192, 0, 2, 1]);
        no_dns.dns.clear();
        let fallback = adapter("fallback", [192, 0, 2, 2]);
        let mut preferred = adapter("chosen", [192, 0, 2, 3]);
        preferred.ipv4.clear();
        let adapters = [no_dns, fallback, preferred];
        assert_eq!(
            select(&adapters, "missing").unwrap().ipv4_address,
            Ipv4Addr::new(192, 0, 2, 2)
        );
        assert_eq!(
            select(&adapters, "chosen").unwrap().ipv4_address,
            Ipv4Addr::new(192, 0, 2, 2)
        );
    }
    #[test]
    fn interface_selection_keeps_ipv4_dns_and_gateway_order() {
        let mut first = adapter("first", [192, 0, 2, 2]);
        first
            .ipv4
            .push((Ipv4Addr::new(192, 0, 2, 3), Ipv4Addr::new(255, 255, 0, 0)));
        first.gateways.insert(0, "2001:db8::1".parse().unwrap());
        let selected = select(&[first], "0").unwrap();
        assert_eq!(selected.ipv4_address, Ipv4Addr::new(192, 0, 2, 2));
        assert_eq!(selected.subnet_mask, Ipv4Addr::new(255, 255, 255, 0));
        assert_eq!(
            selected.gateways,
            [
                "2001:db8::1".parse::<IpAddr>().unwrap(),
                "192.0.2.1".parse().unwrap()
            ]
        );
        assert_eq!(selected.dns, ["2001:db8::53".parse::<IpAddr>().unwrap()]);
        assert!(selected.dhcp);
        assert!(!selected.dynamic_dns);
    }
    #[test]
    fn availability_excludes_loopback_and_tunnel_without_ipv4_gate() {
        let mut loopback = adapter("lo", [127, 0, 0, 1]);
        loopback.kind = Kind::Loopback;
        let mut tunnel = adapter("tun", [192, 0, 2, 1]);
        tunnel.kind = Kind::Tunnel;
        assert!(!available(&[loopback, tunnel]));
        let mut up = adapter("up", [192, 0, 2, 2]);
        up.ipv4.clear();
        up.supports_ipv4 = false;
        up.dns.clear();
        up.gateways.clear();
        assert!(available(&[up]));
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn native_linux_enumeration_retains_loopback_and_its_ipv4_mask() {
        let interfaces = native::enumerate().unwrap();
        let loopback = interfaces
            .iter()
            .find(|i| i.kind == Kind::Loopback)
            .expect("Linux loopback interface");
        assert!(
            loopback.ipv4.iter().any(
                |(ip, mask)| *ip == Ipv4Addr::LOCALHOST && *mask == Ipv4Addr::new(255, 0, 0, 0)
            )
        );
    }
}
