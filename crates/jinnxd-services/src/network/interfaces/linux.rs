use super::{Adapter, Kind, ServiceFault, native_error};
use std::{
    ffi::CStr,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV6},
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    path::Path,
};

fn read_text(path: impl AsRef<Path>) -> std::io::Result<String> {
    std::fs::read(path).map(|bytes| crate::text::decode_text(&bytes))
}
fn read_routes(path: &str) -> Result<String, ServiceFault> {
    if !Path::new(path).exists() {
        return Ok(String::new());
    }
    match read_text(path) {
        Ok(text) => Ok(text),
        Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => Ok(String::new()),
        Err(error) => Err(ServiceFault::Native(Box::new(error))),
    }
}
fn validate_forwarding(name: &str) -> Result<(), ServiceFault> {
    for path in [
        format!("/proc/sys/net/ipv4/conf/{name}/forwarding"),
        "/proc/sys/net/ipv4/ip_forward".into(),
    ] {
        if let Ok(text) = read_text(path) {
            text.trim()
                .parse::<i32>()
                .map_err(|error| ServiceFault::Native(Box::new(error)))?;
            return Ok(());
        }
    }
    Ok(())
}
pub(super) fn enumerate() -> Result<Vec<Adapter>, ServiceFault> {
    let routes4 = read_routes("/proc/net/route")?;
    let routes6 = read_routes("/proc/net/ipv6_route")?;
    let dns = match read_text("/etc/resolv.conf") {
        Ok(text) => dns(&text),
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            Vec::new()
        }
        Err(error) => return Err(ServiceFault::Native(Box::new(error))),
    };
    let mut first = std::ptr::null_mut();
    // SAFETY: getifaddrs initializes the output list; its owner below frees it once.
    if unsafe { libc::getifaddrs(&mut first) } != 0 {
        return Err(ServiceFault::Native(Box::new(
            std::io::Error::last_os_error(),
        )));
    }
    struct Addresses(*mut libc::ifaddrs);
    impl Drop for Addresses {
        fn drop(&mut self) {
            // SAFETY: the pointer is the successful getifaddrs allocation.
            unsafe { libc::freeifaddrs(self.0) };
        }
    }
    let _owner = Addresses(first);
    let mut adapters: Vec<(u32, Adapter)> = Vec::new();
    let mut link_socket = None;
    let mut entry = first;
    while !entry.is_null() {
        // SAFETY: all entries and strings remain owned by the getifaddrs list.
        let row = unsafe { &*entry };
        if row.ifa_name.is_null() {
            return Err(native_error("interface name unavailable"));
        }
        let name = unsafe { CStr::from_ptr(row.ifa_name) }
            .to_string_lossy()
            .into_owned();
        let index = unsafe { libc::if_nametoindex(row.ifa_name) };
        let position = if let Some(position) = adapters.iter().position(|(id, _)| *id == index) {
            position
        } else {
            let gateways = gateways(&routes4, &routes6, &name)?;
            let mut has_dhcp = false;
            for path in [
                "/var/lib/dhcp/dhclient.leases".into(),
                format!("/var/lib/dhcp/dhclient.{name}.leases"),
                format!("/var/lib/dhcp/dhclient6.{name}.leases"),
            ] {
                if let Ok(text) = read_text(path) {
                    has_dhcp |= dhcp(&text, &name);
                }
            }
            validate_forwarding(&name)?;
            adapters.push((
                index,
                Adapter {
                    name: name.clone(),
                    id: name,
                    kind: if row.ifa_flags & libc::IFF_LOOPBACK as u32 != 0 {
                        Kind::Loopback
                    } else {
                        Kind::Other
                    },
                    up: row.ifa_flags & (libc::IFF_UP | libc::IFF_RUNNING) as u32
                        == (libc::IFF_UP | libc::IFF_RUNNING) as u32,
                    unknown: false,
                    unicast: Vec::new(),
                    supports_ipv4: false,
                    ipv4: Vec::new(),
                    gateways,
                    dns: dns.clone(),
                    dhcp: has_dhcp,
                    dynamic_dns: false,
                },
            ));
            adapters.len() - 1
        };
        let adapter = &mut adapters[position].1;
        if !row.ifa_addr.is_null() {
            // SAFETY: family identifies the sockaddr layout in this native list.
            match unsafe { (*row.ifa_addr).sa_family as i32 } {
                libc::AF_INET => {
                    if row.ifa_netmask.is_null() {
                        return Err(native_error("IPv4 netmask unavailable"));
                    }
                    let ip = unsafe { &*row.ifa_addr.cast::<libc::sockaddr_in>() };
                    let mask = unsafe { &*row.ifa_netmask.cast::<libc::sockaddr_in>() };
                    let prefix =
                        u32::from_be_bytes(mask.sin_addr.s_addr.to_ne_bytes()).leading_ones();
                    let mask = if prefix == 0 {
                        0
                    } else {
                        u32::MAX << (32 - prefix)
                    };
                    let address = Ipv4Addr::from(ip.sin_addr.s_addr.to_ne_bytes());
                    push_unicast(adapter, SocketAddr::from((address, 0)));
                    adapter.ipv4.push((address, Ipv4Addr::from(mask)));
                    adapter.supports_ipv4 = true;
                }
                libc::AF_INET6 => {
                    let address = unsafe { &*row.ifa_addr.cast::<libc::sockaddr_in6>() };
                    let ip = Ipv6Addr::from(address.sin6_addr.s6_addr);
                    let scope = if ip.is_unicast_link_local() { index } else { 0 };
                    push_unicast(adapter, SocketAddrV6::new(ip, 0, 0, scope).into());
                }
                libc::AF_PACKET => {
                    let link = unsafe { &*row.ifa_addr.cast::<libc::sockaddr_ll>() };
                    if link_socket.is_none() {
                        // SAFETY: a successful descriptor is transferred to its RAII owner.
                        let fd = unsafe {
                            libc::socket(libc::AF_INET, libc::SOCK_DGRAM, libc::IPPROTO_IP)
                        };
                        if fd >= 0 {
                            link_socket = Some(unsafe { OwnedFd::from_raw_fd(fd) });
                        }
                    }
                    if queries_link(link.sll_hatype) {
                        let state = link_socket
                            .as_ref()
                            .and_then(|socket| query_link(socket, row.ifa_name));
                        adapter.up = link_up(adapter.up, state);
                    }
                    adapter.kind = match link.sll_hatype {
                        libc::ARPHRD_LOOPBACK => Kind::Loopback,
                        libc::ARPHRD_TUNNEL | libc::ARPHRD_TUNNEL6 => Kind::Tunnel,
                        _ => Kind::Other,
                    };
                }
                _ => {}
            }
        }
        entry = row.ifa_next;
    }
    Ok(adapters.into_iter().map(|(_, adapter)| adapter).collect())
}
fn push_unicast(adapter: &mut Adapter, address: SocketAddr) {
    if !address.ip().is_multicast() {
        adapter.unicast.push(address);
    }
}
fn gateways(v4: &str, v6: &str, name: &str) -> Result<Vec<IpAddr>, ServiceFault> {
    let mut addresses = Vec::new();
    for line in v4.split(['\r', '\n']).filter(|line| line.starts_with(name)) {
        let hex = line
            .split('\t')
            .filter(|part| !part.is_empty())
            .nth(2)
            .ok_or_else(|| native_error("route gateway missing"))?;
        let hex = hex.strip_prefix('+').unwrap_or(hex);
        let hex = hex
            .strip_prefix("0x")
            .or_else(|| hex.strip_prefix("0X"))
            .unwrap_or(hex);
        let address =
            u64::from_str_radix(hex, 16).map_err(|error| ServiceFault::Native(Box::new(error)))?;
        if address != 0 {
            let address =
                u32::try_from(address).map_err(|error| ServiceFault::Native(Box::new(error)))?;
            addresses.push(IpAddr::V4(Ipv4Addr::from(address.to_le_bytes())));
        }
    }
    for line in v6
        .split(['\r', '\n'])
        .filter(|line| line.starts_with("00000000000000000000000000000000"))
    {
        let columns: Vec<_> = line.split(' ').filter(|part| !part.is_empty()).collect();
        if columns.len() <= 9
            || columns[4] == "00000000000000000000000000000000"
            || (!name.is_empty() && columns[9] != name)
        {
            continue;
        }
        let mut bytes = [0; 16];
        for (index, byte) in bytes.iter_mut().enumerate() {
            let pair = columns[4]
                .get(index * 2..index * 2 + 2)
                .ok_or_else(|| native_error("IPv6 gateway too short"))?;
            *byte = u8::from_str_radix(pair, 16)
                .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        }
        addresses.push(IpAddr::V6(Ipv6Addr::from(bytes)));
    }
    Ok(addresses)
}
fn dns(text: &str) -> Vec<IpAddr> {
    let mut addresses = Vec::new();
    let key = "nameserver";
    let mut cursor = 0;
    while cursor < text.len() {
        let Some(relative) = text[cursor..].find(key) else {
            break;
        };
        let start = cursor + relative;
        let after_key = start + key.len();
        if (start != 0 && text.as_bytes()[start - 1] != b'\n')
            || !matches!(text.as_bytes().get(after_key), Some(b' ' | b'\t'))
        {
            cursor = after_key;
            continue;
        }
        let newline = text[after_key..]
            .find('\n')
            .map(|offset| after_key + offset);
        let end = newline.unwrap_or(text.len());
        let row = &text[start..end];
        let Some(space) = row.rfind('\t').or_else(|| row.rfind(' ')) else {
            break;
        };
        let value = &row[space + 1..];
        if value.is_empty() {
            break;
        }
        if let Some(ip) = super::super::dns::parse_ip(value) {
            addresses.push(ip);
        }
        cursor = end + usize::from(newline.is_some());
    }
    addresses
}
fn dhcp(text: &str, name: &str) -> bool {
    let mut cursor = 0;
    let mut found = false;
    while let Some(relative) = text[cursor..].find("lease") {
        let lease = cursor + relative;
        cursor = lease + 1;
        let parsed = (|| {
            let begin = lease + text[lease..].find('{')?;
            let end = lease + text[lease..].find('}')?;
            let block = text.get(begin..end)?;
            let interface = begin + block.find("interface")?;
            let end_name = interface + text[interface..].find(';')?;
            let before_name = text[..end_name].rfind(' ')?;
            let interface_name = text.get(before_name + 2..end_name.checked_sub(1)?)?;
            if interface_name != name {
                return Some(false);
            }
            let dhcp = begin + block.find("dhcp-server-identifier")?;
            let end_address = dhcp + text[dhcp..].find(';')?;
            let before_address = text[..end_address].rfind(' ')?;
            let address = text.get(before_address + 1..end_address)?;
            Some(super::super::dns::parse_ip(address).is_some())
        })();
        match parsed {
            Some(valid) => found |= valid,
            None => break,
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn multicast_stays_out_of_discovery_without_changing_profile() {
        let mut adapters = enumerate().unwrap();
        let adapter = adapters
            .iter_mut()
            .find(|adapter| adapter.kind == Kind::Loopback)
            .unwrap();
        adapter.unicast.clear();
        let profile = adapter.ipv4.clone();
        let addresses = [
            "192.0.2.7:0".parse().unwrap(),
            "239.255.255.250:0".parse().unwrap(),
            SocketAddrV6::new("fe80::1".parse().unwrap(), 0, 0, 17).into(),
            "[ff02::c]:0".parse().unwrap(),
        ];
        for address in addresses {
            push_unicast(adapter, address);
        }
        assert_eq!(adapter.ipv4, profile);
        assert_eq!(adapter.unicast, [addresses[0], addresses[2]]);
    }
    #[test]
    fn route_prefix_and_native_ipv6_order_are_preserved() {
        let v4 = "Iface\tDestination\tGateway\neth01\t00000000\t0100000A\neth0\t00000000\t00000000\nother\t00000000\t0200000A\n";
        let v6 = "00000000000000000000000000000000 00 00000000000000000000000000000000 00 20010db8000000000000000000000001 00000000 00000000 00000000 00000000   eth0\n";
        assert_eq!(
            gateways(v4, v6, "eth0").unwrap(),
            [
                "10.0.0.1".parse::<IpAddr>().unwrap(),
                "2001:db8::1".parse().unwrap()
            ]
        );
        assert!(matches!(
            gateways("eth0\t0\tmalformed", "", "eth0"),
            Err(ServiceFault::Native(_))
        ));
    }
    #[test]
    fn resolver_rows_keep_last_value_and_stop_on_empty() {
        let text = " nameserver 9.9.9.9\nnameserver 127.1\nnameserver\t2001:db8::53\nnameserver 8.8.8.8 #ignored\nnameserver 1.1.1.1 \nnameserver 4.4.4.4\n";
        assert_eq!(
            dns(text),
            [
                "127.0.0.1".parse::<IpAddr>().unwrap(),
                "2001:db8::53".parse().unwrap()
            ]
        );
    }
    #[test]
    fn resolver_bom_decoding_keeps_embedded_carriage_return() {
        let path =
            std::env::temp_dir().join(format!("jinnxd-nifm-resolver-{}", std::process::id()));
        let text = "nameserver 127.1\rnameserver 8.8.8.8\nnameserver 1.1.1.1\n";
        let mut bytes = vec![0xff, 0xfe];
        for unit in text.encode_utf16() {
            bytes.extend(unit.to_le_bytes());
        }
        std::fs::write(&path, bytes).unwrap();
        let decoded = read_text(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(
            dns(&decoded),
            [
                "8.8.8.8".parse::<IpAddr>().unwrap(),
                "1.1.1.1".parse().unwrap()
            ]
        );
    }
    #[test]
    fn dhcp_matches_interface_and_keeps_server_before_bad_lease() {
        let other = "lease { interface \"other\"; option dhcp-server-identifier 192.0.2.1; }";
        assert!(!dhcp(other, "eth0"));
        let valid = "lease { interface \"eth0\"; option dhcp-server-identifier 127.1; }";
        assert!(dhcp(&format!("{other}\n{valid}\nlease {{ broken"), "eth0"));
        assert!(!dhcp(
            "lease { interface \"eth0\"; option dhcp-server-identifier invalid; }",
            "eth0"
        ));
    }
}

fn link_up(flags_up: bool, queried: Option<bool>) -> bool {
    flags_up && queried != Some(false)
}
fn queries_link(hardware: u16) -> bool {
    matches!(
        hardware,
        libc::ARPHRD_ETHER
            | libc::ARPHRD_EETHER
            | libc::ARPHRD_PRONET
            | libc::ARPHRD_ATM
            | libc::ARPHRD_SLIP
            | libc::ARPHRD_CSLIP
            | libc::ARPHRD_SLIP6
            | libc::ARPHRD_CSLIP6
            | libc::ARPHRD_PPP
            | libc::ARPHRD_FDDI
            | libc::ARPHRD_IEEE80211
            | libc::ARPHRD_IEEE80211_PRISM
            | libc::ARPHRD_IEEE80211_RADIOTAP
    )
}
fn query_link(socket: &OwnedFd, name: *const libc::c_char) -> Option<bool> {
    #[repr(C)]
    struct Link {
        command: u32,
        data: u32,
    }
    let mut link = Link {
        command: 0xa,
        data: 0,
    }; // ETHTOOL_GLINK
    // SAFETY: ifreq is a C record; the live interface name and data record span this ioctl.
    unsafe {
        let mut request: libc::ifreq = std::mem::zeroed();
        let bytes = CStr::from_ptr(name).to_bytes();
        for (destination, &byte) in request
            .ifr_name
            .iter_mut()
            .take(libc::IFNAMSIZ - 1)
            .zip(bytes)
        {
            *destination = byte as libc::c_char;
        }
        request.ifr_ifru.ifru_data = (&mut link as *mut Link).cast();
        (libc::ioctl(socket.as_raw_fd(), libc::SIOCETHTOOL, &mut request) == 0)
            .then_some(link.data != 0)
    }
}
#[cfg(test)]
mod link_tests {
    use super::*;
    #[test]
    fn down_link_clears_availability_but_query_failure_keeps_flags() {
        let mut adapters = enumerate().unwrap();
        adapters.retain(|adapter| adapter.kind == Kind::Other);
        for adapter in &mut adapters {
            adapter.up = link_up(true, Some(false));
        }
        assert!(!super::super::available(&adapters));
        assert!(!link_up(true, Some(false)));
        assert!(link_up(true, None));
        assert!(link_up(true, Some(true)));
        assert!(!link_up(false, Some(true)));
    }
}
