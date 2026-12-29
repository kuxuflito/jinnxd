//! BSD option validation and the supported host runtime's byte-buffer boundary.
#[cfg(target_os = "linux")]
use super::sockets::errno;
use super::{
    error::{BsdError, BsdResult},
    native_socket::NativeSocket,
    socket_owner::SocketOwner,
};
use socket2::Socket;

pub(super) fn validate(level: i32, option: i32, write: bool) -> BsdResult<()> {
    let direction = match level {
        65535 => match option {
            1
            | 4
            | 8
            | 0x10
            | 0x20
            | 0x40
            | 0x80
            | 0x100
            | 0x200
            | 0x400
            | 0x800
            | 0x1000
            | 0x2000
            | 0x10000
            | 0x1001..=0x1006 => 3,
            2 | 0x1007..=0x1009 | 0x1010..=0x1013 | 0x1016 => 1,
            0x4000 | 0x8000 | 0x1014 | 0x1015 => 2,
            _ => 0,
        },
        0 => match option {
            1..=21 | 23..=27 | 65..=68 | 70..=73 => 3,
            _ => 0,
        },
        6 => match option {
            1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 => 3,
            _ => 0,
        },
        _ => 0,
    };
    if direction == 0 {
        Err(92.into())
    } else if direction & (if write { 2 } else { 1 }) == 0 {
        Err(95.into())
    } else {
        Ok(())
    }
}
fn mapped(level: i32, option: i32) -> bool {
    match level {
        65535 => matches!(
            option,
            1 | 4 | 8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x800 | 0x1001..=0x1008
        ),
        0 => matches!(option, 1 | 2 | 4 | 9..=13 | 67 | 70 | 71),
        6 => matches!(option, 1 | 256 | 512 | 1024),
        _ => false,
    }
}
pub(super) fn clears_on_unsupported_get(level: i32, option: i32) -> bool {
    validate(level, option, false).is_ok() && !mapped(level, option)
}
pub(super) fn get(
    owner: &SocketOwner,
    level: i32,
    option: i32,
    temporary: &mut [u8],
) -> BsdResult<()> {
    validate(level, option, false)?;
    if clears_on_unsupported_get(level, option) {
        return Err(95.into());
    }
    let result = match owner {
        SocketOwner::Native(socket) => get_native(socket, level, option, temporary),
        SocketOwner::Ldn(socket) => socket.get_option(level, option, temporary),
    };
    super::error::log_socket_exception("GetSocketOption", &result);
    result
}
/// Log rejected or unsupported options with their guest option and level names.
pub(super) fn log_rejected(kind: &str, write: bool, level: i32, option: i32) {
    let (caller, operation) = if write {
        ("SetSocketOption", "SetSockOpt")
    } else {
        ("GetSocketOption", "GetSockOpt")
    };
    log::warn!(
        target: "ServiceBsd",
        "{caller}: {kind} {operation} Option: {} Level: {}",
        option_name(option),
        level_name(level)
    );
}
fn level_name(level: i32) -> String {
    match level {
        0 => "IP".to_owned(),
        6 => "Tcp".to_owned(),
        17 => "Udp".to_owned(),
        41 => "IPv6".to_owned(),
        65535 => "Socket".to_owned(),
        other => other.to_string(),
    }
}
/// Format an option value for logs; names from different levels share values.
fn option_name(option: i32) -> String {
    match option {
        1 => "IpOptions",
        2 => "IpHdrIncl",
        3 => "IpTos",
        4 => "IpTtl",
        5 => "IpRecvOpts",
        6 => "IpRecvRetOpts",
        7 => "IpRecvDstAddr",
        8 => "IpRetOpts",
        9 => "IpMulticastIf",
        10 => "IpMulticastTtl",
        11 => "IpMulticastLoop",
        12 => "IpAddMembership",
        13 => "IpDropMembership",
        14 => "IpMulticastVif",
        15 => "IpRsvpOn",
        16 => "SoDontRoute",
        17 => "IpRsvpVifOn",
        18 => "IpRsvpVifOff",
        19 => "IpPortRange",
        20 => "IpRecvIf",
        21 => "IpIpsecPolicy",
        23 => "IpOnesBcast",
        24 => "IpBindany",
        25 => "IpBindMulti",
        26 => "IpRssListenBucket",
        27 => "IpOrigDstAddr",
        32 => "SoBroadcast",
        40 => "IpFwTableAdd",
        41 => "IpFwTableDel",
        42 => "IpFwTableFlush",
        43 => "IpFwTableGetSize",
        44 => "IpFwTableList",
        48 => "IpFw3",
        49 => "IpDummyNet3",
        50 => "IpFwAdd",
        51 => "IpFwDel",
        52 => "IpFwFlush",
        53 => "IpFwZero",
        54 => "IpFwGet",
        55 => "IpFwResetLog",
        56 => "IpFwNatCfg",
        57 => "IpFwNatDel",
        58 => "IpFwNatGetConfig",
        59 => "IpFwNatGetLog",
        60 => "IpDummyNetConfigure",
        61 => "IpDummyNetDel",
        62 => "IpDummyNetFlush",
        64 => "SoUseLoopBack",
        65 => "IpRecvTtl",
        66 => "IpMinTtl",
        67 => "IpDontFrag",
        68 => "IpRecvTos",
        70 => "IpAddSourceMembership",
        71 => "IpDropSourceMembership",
        72 => "IpBlockSource",
        73 => "IpUnblockSource",
        128 => "TcpKeepInit",
        256 => "TcpKeepIdle",
        512 => "TcpKeepIntvl",
        1024 => "TcpKeepCnt",
        2048 => "SoNoSigpipe",
        4096 => "SoAcceptFilter",
        4097 => "SoSndBuf",
        4098 => "SoRcvBuf",
        4099 => "SoSndLoWat",
        4100 => "SoRcvLoWat",
        4101 => "SoSndTimeo",
        4102 => "SoRcvTimeo",
        4103 => "SoError",
        4104 => "SoType",
        4105 => "SoLabel",
        4112 => "SoPeerLabel",
        4113 => "SoListenQLimit",
        4114 => "SoListenQLen",
        4115 => "SoListenIncQLen",
        4116 => "SoSetFib",
        4117 => "SoUserCookie",
        4118 => "SoProtocol",
        4119 => "SoTsClock",
        4120 => "SoMaxPacingRate",
        4121 => "SoDomain",
        8192 => "SoBinTime",
        16384 => "SoNoOffload",
        32768 => "SoNoDdp",
        65536 => "SoReusePortLb",
        131072 => "SoRError",
        other => return other.to_string(),
    }
    .to_owned()
}
pub(super) fn set(owner: &SocketOwner, level: i32, option: i32, data: &[u8]) -> BsdResult<()> {
    if let Err(error) = validate(level, option, true) {
        log_rejected("Invalid", true, level, option);
        return Err(error);
    }
    if !mapped(level, option) {
        log_rejected("Unsupported", true, level, option);
        return Err(95.into());
    }
    let result = set_mapped(owner, level, option, data);
    super::error::log_socket_exception("SetSocketOption", &result);
    result
}
fn set_mapped(owner: &SocketOwner, level: i32, option: i32, data: &[u8]) -> BsdResult<()> {
    match owner {
        SocketOwner::Native(socket) => set_native(socket, level, option, data),
        SocketOwner::Ldn(socket) => {
            let value = if data.len() >= 4 {
                i32::from_le_bytes(data[..4].try_into().unwrap())
            } else {
                i32::from(
                    *data
                        .first()
                        .ok_or(BsdError::Unsupported("empty socket option"))?,
                )
            };
            if level == 65535 && option == 0x80 {
                return Ok(());
            }
            socket.set_option(level, option, &value.to_le_bytes())
        }
    }
}
fn get_native(
    owner: &NativeSocket,
    level: i32,
    option: i32,
    temporary: &mut [u8],
) -> BsdResult<()> {
    validate(level, option, false)?;
    if clears_on_unsupported_get(level, option) {
        return Err(95.into());
    }
    #[cfg(target_os = "linux")]
    let size = temporary.len();
    let socket = owner.socket()?;
    let (native_level, native_option) = native_option(level, option).ok_or(BsdError::Errno(95))?;
    #[cfg(target_os = "linux")]
    if level == 65535 && matches!(option, 4 | 0x200) && size != 4 {
        return Err(owner.option_error(22.into()));
    }
    #[cfg(target_os = "linux")]
    if level == 0 && option == 67 && temporary.is_empty() {
        // Query the integer option before rejecting an empty output buffer,
        // so native option-query errors take precedence.
        raw_get(&socket, native_level, native_option, &mut [0; 4])
            .map_err(|error| owner.option_error(error))?;
        return Err(BsdError::Unsupported(
            "empty Linux IP_DONTFRAGMENT native failure",
        ));
    }
    raw_get(&socket, native_level, native_option, temporary)
        .map_err(|error| owner.option_error(error))?;
    #[cfg(target_os = "linux")]
    {
        if level == 65535 && option == 0x1008 && size < 4 {
            return Err(95.into());
        }
        if level == 65535 && option == 0x1007 && size >= 4 {
            let error = i32::from_le_bytes(temporary[..4].try_into().unwrap());
            temporary[..4].copy_from_slice(&socket_error_enum(error).to_le_bytes());
        }
        if level == 0 && option == 67 && !temporary.is_empty() {
            if temporary.len() >= 4 {
                let value = i32::from_le_bytes(temporary[..4].try_into().unwrap());
                temporary[..4]
                    .copy_from_slice(&i32::from(value == libc::IP_PMTUDISC_DO).to_le_bytes());
            } else {
                temporary[0] = u8::from(i32::from(temporary[0]) == libc::IP_PMTUDISC_DO);
            }
        }
    }
    Ok(())
}
fn set_native(owner: &NativeSocket, level: i32, option: i32, data: &[u8]) -> BsdResult<()> {
    validate(level, option, true)?;
    if !mapped(level, option) {
        return Err(95.into());
    }
    let value = if data.len() >= 4 {
        i32::from_le_bytes(data[..4].try_into().unwrap())
    } else {
        i32::from(
            *data
                .first()
                .ok_or(BsdError::Unsupported("empty socket option"))?,
        )
    };
    if level == 65535 && option == 0x80 {
        let seconds = if data.len() >= 8 {
            i32::from_le_bytes(data[4..8].try_into().unwrap())
        } else {
            0
        };
        // Check socket disposal before validating linger seconds.
        let socket = owner.socket()?;
        if !(0..=65535).contains(&seconds) {
            return Err(BsdError::Unsupported("linger seconds"));
        }
        let (native_level, native_option) = native_option(level, option).unwrap();
        // Disabling linger retains its seconds value, unlike socket2's None.
        #[cfg(target_os = "linux")]
        let linger = [i32::from(value != 0).to_le_bytes(), seconds.to_le_bytes()].concat();
        #[cfg(target_os = "windows")]
        let linger = [
            u16::from(value != 0).to_le_bytes(),
            (seconds as u16).to_le_bytes(),
        ]
        .concat();
        return raw_set(&socket, native_level, native_option, &linger)
            .map_err(|error| owner.option_error(error));
    }
    let socket = owner.socket()?;
    let (native_level, native_option) = native_option(level, option).ok_or(BsdError::Errno(95))?;
    #[cfg(target_os = "linux")]
    {
        if level == 65535 && matches!(option, 0x1005 | 0x1006) {
            owner.record_timeout(option == 0x1006, value);
            if value < 0 {
                return Err(owner.option_error(22.into()));
            }
            let timeout = if value == 0 {
                None
            } else {
                Some(std::time::Duration::from_millis(value as u64))
            };
            return if option == 0x1006 {
                socket.set_read_timeout(timeout)
            } else {
                socket.set_write_timeout(timeout)
            }
            .map_err(|error| owner.option_error(errno(error).into()));
        }
        if level == 65535 && matches!(option, 4 | 0x200) {
            raw_set(
                &socket,
                libc::SOL_SOCKET,
                libc::SO_REUSEPORT,
                &value.to_le_bytes(),
            )
            .map_err(|error| owner.option_error(error))?;
            return raw_set(
                &socket,
                libc::SOL_SOCKET,
                libc::SO_REUSEADDR,
                &value.to_le_bytes(),
            )
            .map_err(|error| owner.option_error(error));
        }
        if level == 0 && option == 9 && value.swap_bytes() & (0xff000000u32 as i32) == 0 {
            let membership = libc::ip_mreqn {
                imr_multiaddr: libc::in_addr { s_addr: 0 },
                imr_address: libc::in_addr { s_addr: 0 },
                imr_ifindex: value.swap_bytes(),
            };
            // ip_mreqn contains three initialized 32-bit fields and no padding.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    (&membership as *const libc::ip_mreqn).cast::<u8>(),
                    std::mem::size_of::<libc::ip_mreqn>(),
                )
            };
            return raw_set(&socket, native_level, native_option, bytes)
                .map_err(|error| owner.option_error(error));
        }
    }
    let value = if cfg!(target_os = "linux") && level == 0 && option == 67 {
        if value != 0 { 2 } else { 0 }
    } else {
        value
    };
    raw_set(&socket, native_level, native_option, &value.to_le_bytes())
        .map_err(|error| owner.option_error(error))
}
#[cfg(target_os = "linux")]
fn native_option(level: i32, option: i32) -> Option<(i32, i32)> {
    Some(match level {
        65535 => (
            libc::SOL_SOCKET,
            match option {
                1 => libc::SO_DEBUG,
                4 | 0x200 => libc::SO_REUSEPORT,
                8 => libc::SO_KEEPALIVE,
                0x10 => libc::SO_DONTROUTE,
                0x20 => libc::SO_BROADCAST,
                0x80 => libc::SO_LINGER,
                0x100 => libc::SO_OOBINLINE,
                0x1001 => libc::SO_SNDBUF,
                0x1002 => libc::SO_RCVBUF,
                0x1003 => libc::SO_SNDLOWAT,
                0x1004 => libc::SO_RCVLOWAT,
                0x1005 => libc::SO_SNDTIMEO,
                0x1006 => libc::SO_RCVTIMEO,
                0x1007 => libc::SO_ERROR,
                0x1008 => libc::SO_TYPE,
                _ => return None,
            },
        ),
        0 => (
            libc::IPPROTO_IP,
            match option {
                1 => libc::IP_OPTIONS,
                2 => libc::IP_HDRINCL,
                4 => libc::IP_TTL,
                9 => libc::IP_MULTICAST_IF,
                10 => libc::IP_MULTICAST_TTL,
                11 => libc::IP_MULTICAST_LOOP,
                12 => libc::IP_ADD_MEMBERSHIP,
                13 => libc::IP_DROP_MEMBERSHIP,
                67 => libc::IP_MTU_DISCOVER,
                70 => libc::IP_ADD_SOURCE_MEMBERSHIP,
                71 => libc::IP_DROP_SOURCE_MEMBERSHIP,
                _ => return None,
            },
        ),
        6 => (
            libc::IPPROTO_TCP,
            match option {
                1 => libc::TCP_NODELAY,
                256 => libc::TCP_KEEPIDLE,
                512 => libc::TCP_KEEPINTVL,
                1024 => libc::TCP_KEEPCNT,
                _ => return None,
            },
        ),
        _ => return None,
    })
}
#[cfg(target_os = "windows")]
fn native_option(level: i32, option: i32) -> Option<(i32, i32)> {
    use windows_sys::Win32::Networking::WinSock::*;
    Some(match level {
        65535 => (
            SOL_SOCKET,
            match option {
                1 => SO_DEBUG,
                4 | 0x200 => SO_REUSEADDR,
                8 => SO_KEEPALIVE,
                0x10 => SO_DONTROUTE,
                0x20 => SO_BROADCAST,
                0x40 => SO_USELOOPBACK,
                0x80 => SO_LINGER,
                0x100 => SO_OOBINLINE,
                0x800 => SO_DONTLINGER,
                0x1001 => SO_SNDBUF,
                0x1002 => SO_RCVBUF,
                0x1003 => SO_SNDLOWAT,
                0x1004 => SO_RCVLOWAT,
                0x1005 => SO_SNDTIMEO,
                0x1006 => SO_RCVTIMEO,
                0x1007 => SO_ERROR,
                0x1008 => SO_TYPE,
                _ => return None,
            },
        ),
        0 => (
            IPPROTO_IP,
            match option {
                1 => IP_OPTIONS,
                2 => IP_HDRINCL,
                4 => IP_TTL,
                9 => IP_MULTICAST_IF,
                10 => IP_MULTICAST_TTL,
                11 => IP_MULTICAST_LOOP,
                12 => IP_ADD_MEMBERSHIP,
                13 => IP_DROP_MEMBERSHIP,
                67 => IP_DONTFRAGMENT,
                70 => IP_ADD_SOURCE_MEMBERSHIP,
                71 => IP_DROP_SOURCE_MEMBERSHIP,
                _ => return None,
            },
        ),
        6 => (
            IPPROTO_TCP,
            match option {
                1 => TCP_NODELAY,
                256 => TCP_KEEPIDLE,
                512 => TCP_KEEPINTVL,
                1024 => TCP_KEEPCNT,
                _ => return None,
            },
        ),
        _ => return None,
    })
}
#[cfg(target_os = "linux")]
fn raw_get(socket: &Socket, level: i32, option: i32, data: &mut [u8]) -> BsdResult<()> {
    use std::os::fd::AsRawFd;
    let mut length = data.len() as libc::socklen_t;
    // The retained socket lease prevents closing/reusing this fd throughout the call.
    // The output pointer spans exactly length initialized bytes (zero length is allowed).
    let result = unsafe {
        libc::getsockopt(
            socket.as_raw_fd(),
            level,
            option,
            data.as_mut_ptr().cast(),
            &mut length,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(errno(std::io::Error::last_os_error()).into())
    }
}
#[cfg(target_os = "linux")]
fn raw_set(socket: &Socket, level: i32, option: i32, data: &[u8]) -> BsdResult<()> {
    use std::os::fd::AsRawFd;
    // The socket lease and input slice remain live throughout this native call.
    let result = unsafe {
        libc::setsockopt(
            socket.as_raw_fd(),
            level,
            option,
            data.as_ptr().cast(),
            data.len() as libc::socklen_t,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(errno(std::io::Error::last_os_error()).into())
    }
}
#[cfg(target_os = "windows")]
fn raw_get(socket: &Socket, level: i32, option: i32, data: &mut [u8]) -> BsdResult<()> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{WSAGetLastError, getsockopt};
    let mut length = data.len() as i32;
    // The socket lease and initialized output slice remain live through WinSock.
    let result = unsafe {
        getsockopt(
            socket.as_raw_socket() as usize,
            level,
            option,
            data.as_mut_ptr(),
            &mut length,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(super::sockets::windows_errno(unsafe { WSAGetLastError() }).into())
    }
}
#[cfg(target_os = "windows")]
fn raw_set(socket: &Socket, level: i32, option: i32, data: &[u8]) -> BsdResult<()> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{WSAGetLastError, setsockopt};
    // The socket lease and input slice remain live through WinSock.
    let result = unsafe {
        setsockopt(
            socket.as_raw_socket() as usize,
            level,
            option,
            data.as_ptr(),
            data.len() as i32,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(super::sockets::windows_errno(unsafe { WSAGetLastError() }).into())
    }
}
#[cfg(target_os = "linux")]
pub(super) fn socket_error_enum(raw: i32) -> i32 {
    match raw {
        0 => 0,
        1 | 13 => 10013,
        2 | 99 => 10049,
        4 => 10004,
        6 => 11001,
        9 | 125 => 995,
        11 => 10035,
        14 => 10014,
        22 => 10022,
        23 | 24 => 10024,
        32 => 10058,
        108 => 10101,
        61 => 11004,
        88 => 10038,
        89 => 10039,
        90 => 10040,
        91 => 10041,
        92 => 10042,
        93 => 10043,
        94 => 10044,
        95 => 10045,
        96 => 10046,
        97 => 10047,
        98 => 10048,
        100 => 10050,
        101 => 10051,
        102 => 10052,
        103 => 10053,
        104 => 10054,
        105 => 10055,
        106 => 10056,
        107 => 10057,
        110 => 10060,
        111 => 10061,
        112 => 10064,
        113 => 10065,
        114 => 10037,
        115 => 10036,
        _ => -1,
    }
}
