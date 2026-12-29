use super::{Adapter, Kind, ServiceFault, native_error};
use std::{
    ffi::CStr,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV6},
};
use windows_sys::Win32::{
    Foundation::{ERROR_BUFFER_OVERFLOW, ERROR_INVALID_PARAMETER, ERROR_NO_DATA, ERROR_SUCCESS},
    NetworkManagement::{
        IpHelper::*,
        Ndis::{IfOperStatusUnknown, IfOperStatusUp},
    },
    Networking::WinSock::{AF_INET, AF_INET6, SOCKADDR_IN, SOCKADDR_IN6, SOCKET_ADDRESS},
};

fn address(socket: &SOCKET_ADDRESS) -> Result<IpAddr, ServiceFault> {
    if socket.lpSockaddr.is_null() || socket.iSockaddrLength < 2 {
        return Err(native_error("socket address unavailable"));
    }
    // SAFETY: GetAdaptersAddresses supplies sockaddr records in the retained buffer.
    unsafe {
        match (*socket.lpSockaddr).sa_family {
            AF_INET if socket.iSockaddrLength as usize >= size_of::<SOCKADDR_IN>() => {
                let address = &*socket.lpSockaddr.cast::<SOCKADDR_IN>();
                Ok(IpAddr::V4(Ipv4Addr::from(
                    address.sin_addr.S_un.S_addr.to_ne_bytes(),
                )))
            }
            AF_INET6 if socket.iSockaddrLength as usize >= size_of::<SOCKADDR_IN6>() => {
                let address = &*socket.lpSockaddr.cast::<SOCKADDR_IN6>();
                Ok(IpAddr::V6(Ipv6Addr::from(address.sin6_addr.u.Byte)))
            }
            _ => Err(native_error("invalid socket address")),
        }
    }
}
/// A NUL-terminated UTF-16 string; `None` when null or empty.
fn wide_text(text: *const u16) -> Option<String> {
    if text.is_null() {
        return None;
    }
    // SAFETY: GetAdaptersAddresses stores NUL-terminated strings in the
    // retained buffer, so every unit up to the terminator is readable.
    let length = (0..)
        .take_while(|&index| unsafe { *text.add(index) } != 0)
        .count();
    // SAFETY: the `length` units before the terminator were just read.
    let units = unsafe { std::slice::from_raw_parts(text, length) };
    (length > 0).then(|| String::from_utf16_lossy(units))
}
pub(super) fn enumerate() -> Result<Vec<Adapter>, ServiceFault> {
    let flags =
        GAA_FLAG_INCLUDE_GATEWAYS | GAA_FLAG_INCLUDE_WINS_INFO | GAA_FLAG_INCLUDE_ALL_INTERFACES;
    let mut size = 0;
    // SAFETY: null buffer with a writable size requests the native buffer size.
    let mut result = unsafe {
        GetAdaptersAddresses(0, flags, std::ptr::null(), std::ptr::null_mut(), &mut size)
    };
    let mut adapters = Vec::new();
    while result == ERROR_BUFFER_OVERFLOW {
        let mut storage = vec![0u64; (size as usize).div_ceil(8)];
        let buffer = storage.as_mut_ptr().cast::<IP_ADAPTER_ADDRESSES_LH>();
        // SAFETY: storage is aligned and covers the requested byte size.
        result = unsafe { GetAdaptersAddresses(0, flags, std::ptr::null(), buffer, &mut size) };
        if result != ERROR_SUCCESS {
            continue;
        }
        let mut entry = buffer;
        while !entry.is_null() {
            // SAFETY: native linked records and their pointers remain in storage.
            let row = unsafe { &*entry };
            if row.AdapterName.is_null() {
                return Err(native_error("interface name unavailable"));
            }
            let id = unsafe { CStr::from_ptr(row.AdapterName.cast()) }
                .to_string_lossy()
                .into_owned();
            let name = wide_text(row.FriendlyName).unwrap_or_else(|| id.clone());
            let mut ipv4 = Vec::new();
            let mut unicast_addresses = Vec::new();
            let mut unicast = row.FirstUnicastAddress;
            while !unicast.is_null() {
                let row = unsafe { &*unicast };
                let ip = address(&row.Address)?;
                let socket = match ip {
                    IpAddr::V4(ip) => SocketAddr::from((ip, 0)),
                    IpAddr::V6(ip) => {
                        // SAFETY: address() already checked the native sockaddr length and family.
                        let scope = unsafe {
                            (*row.Address.lpSockaddr.cast::<SOCKADDR_IN6>())
                                .Anonymous
                                .sin6_scope_id
                        };
                        SocketAddrV6::new(ip, 0, 0, scope).into()
                    }
                };
                unicast_addresses.push(socket);
                if let IpAddr::V4(ip) = ip {
                    let prefix = u32::from(row.OnLinkPrefixLength);
                    if prefix > 32 {
                        return Err(native_error("invalid IPv4 prefix"));
                    }
                    let mask = if prefix == 0 {
                        0
                    } else {
                        u32::MAX << (32 - prefix)
                    };
                    ipv4.push((ip, Ipv4Addr::from(mask)));
                }
                unicast = row.Next;
            }
            let mut gateways = Vec::new();
            let mut gateway = row.FirstGatewayAddress;
            while !gateway.is_null() {
                let row = unsafe { &*gateway };
                gateways.push(address(&row.Address)?);
                gateway = row.Next;
            }
            let mut dns = Vec::new();
            let mut server = row.FirstDnsServerAddress;
            while !server.is_null() {
                let row = unsafe { &*server };
                dns.push(address(&row.Address)?);
                server = row.Next;
            }
            let flags = unsafe { row.Anonymous2.Flags };
            adapters.push(Adapter {
                id,
                name,
                kind: match row.IfType {
                    IF_TYPE_SOFTWARE_LOOPBACK => Kind::Loopback,
                    IF_TYPE_TUNNEL => Kind::Tunnel,
                    _ => Kind::Other,
                },
                up: row.OperStatus == IfOperStatusUp,
                unknown: row.OperStatus == IfOperStatusUnknown,
                unicast: unicast_addresses,
                supports_ipv4: flags & 0x80 != 0,
                ipv4,
                gateways,
                dns,
                dhcp: !row.Dhcpv4Server.lpSockaddr.is_null()
                    || !row.Dhcpv6Server.lpSockaddr.is_null(),
                dynamic_dns: flags & 1 != 0,
            });
            entry = row.Next;
        }
    }
    match result {
        ERROR_SUCCESS | ERROR_NO_DATA | ERROR_INVALID_PARAMETER => Ok(adapters),
        error => Err(ServiceFault::Native(Box::new(
            std::io::Error::from_raw_os_error(error as i32),
        ))),
    }
}
