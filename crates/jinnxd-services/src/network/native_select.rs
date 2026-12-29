//! Native Select retains each listed socket, including duplicate descriptors.
use super::{
    descriptor_wait::{Interest, wait_until},
    error::BsdResult,
    native_socket::SocketLease,
    socket_owner::SocketOwner,
    sockets::{Descriptor, POLL_ERROR, POLL_HANG_UP, POLL_IN, POLL_OUT, POLL_URGENT, errno},
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

type DescriptorGroups = [Vec<Option<Arc<Descriptor>>>; 3];
type SelectedGroups = [Vec<Arc<Descriptor>>; 3];

/// Waits until a listed descriptor is ready or the timeout, in microseconds, passes.
pub(super) fn select_captured(
    groups: &DescriptorGroups,
    timeout: i32,
) -> BsdResult<(i32, SelectedGroups)> {
    let selected = ready_now(groups)?;
    // Event and missing descriptors contribute no readiness, so without a socket there is
    // nothing to wait for and the timeout is not validated.
    let listed = || groups.iter().flatten().flatten();
    if selected.0 != 0 || !listed().any(|descriptor| descriptor.socket().is_ok()) {
        return Ok(selected);
    }
    let deadline = deadline(timeout)?;
    wait_until(
        deadline,
        |wait| {
            for (index, group) in groups.iter().enumerate() {
                for descriptor in group.iter().flatten() {
                    let interest = Interest {
                        readable: index == 0,
                        writable: index == 1,
                        exceptional: index == 2,
                    };
                    wait.watch(descriptor, interest)?;
                }
            }
            Ok(())
        },
        || {
            let selected = ready_now(groups)?;
            Ok((selected.0 != 0, selected))
        },
    )
}

/// The descriptors ready at this moment, in the order and multiplicity of the request.
fn ready_now(groups: &DescriptorGroups) -> BsdResult<(i32, SelectedGroups)> {
    /// The states each list counts as ready, as in BSD's select.
    const READY: [u16; 3] = [
        POLL_IN | POLL_HANG_UP | POLL_ERROR,
        POLL_OUT | POLL_HANG_UP | POLL_ERROR,
        POLL_URGENT | POLL_ERROR,
    ];
    let listed = || {
        groups.iter().enumerate().flat_map(|(index, group)| {
            group
                .iter()
                .flatten()
                .map(move |descriptor| (index, descriptor))
        })
    };
    let states = states(listed().map(|(_, descriptor)| descriptor))?;
    let mut selected: SelectedGroups = std::array::from_fn(|_| Vec::new());
    for ((index, descriptor), state) in listed().zip(states) {
        if state & READY[index] != 0 {
            selected[index].push(descriptor.clone());
        }
    }
    let count = selected.iter().map(Vec::len).sum::<usize>() as i32;
    Ok((count, selected))
}

/// Each socket's present state in the poll flags, whether a request asked for it or not.
/// Event descriptors have none: Select does not report them, and Poll reads them itself.
pub(super) fn states<'a>(
    descriptors: impl Iterator<Item = &'a Arc<Descriptor>> + Clone,
) -> BsdResult<Vec<u16>> {
    let mut leases = Vec::new();
    for descriptor in descriptors.clone() {
        if let Descriptor::Socket(SocketOwner::Native(socket)) = descriptor.as_ref() {
            leases.push(socket.socket()?);
        }
    }
    let mut native = if leases.is_empty() {
        Vec::new()
    } else {
        native_states(&leases)?
    }
    .into_iter();
    Ok(descriptors
        .map(|descriptor| match descriptor.as_ref() {
            Descriptor::Socket(SocketOwner::Native(_)) => {
                native.next().expect("one state for each lease")
            }
            Descriptor::Socket(SocketOwner::Ldn(socket)) => {
                let readable = if socket.readable() { POLL_IN } else { 0 };
                let writable = if socket.writable() { POLL_OUT } else { 0 };
                readable | writable
            }
            Descriptor::Event(_) => 0,
        })
        .collect())
}

/// The time a wait ends, or none for a wait without limit.
fn deadline(timeout: i32) -> BsdResult<Option<Instant>> {
    if timeout == -1 {
        return Ok(None);
    }
    #[cfg(target_os = "linux")]
    let duration = {
        // Truncating microseconds to milliseconds can produce the infinite-wait value -1.
        let millis = timeout / 1000;
        if millis == -1 {
            return Ok(None);
        }
        Duration::from_millis(u64::try_from(millis).map_err(|_| 22)?)
    };
    #[cfg(windows)]
    let duration = Duration::from_micros(u64::from(timeout as u32));
    Ok(Some(Instant::now() + duration))
}

#[cfg(target_os = "linux")]
fn native_states(leases: &[SocketLease<'_>]) -> BsdResult<Vec<u16>> {
    use std::os::fd::AsRawFd;
    let mut fds: Vec<_> = leases
        .iter()
        .map(|lease| libc::pollfd {
            fd: lease.as_raw_fd(),
            events: (POLL_IN | POLL_URGENT | POLL_OUT) as i16,
            revents: 0,
        })
        .collect();
    loop {
        // SAFETY: the leases keep every handle open, and poll changes only this initialized array.
        let result = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, 0) };
        if result >= 0 {
            break;
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(errno(error).into());
        }
    }
    // Linux and the guest number these flags alike.
    Ok(fds
        .iter()
        .map(|fd| {
            let mut state = fd.revents as u16;
            // BSD counts a pending error as readable and writable.
            if state & POLL_ERROR != 0 {
                state |= POLL_IN | POLL_OUT;
            }
            // Linux reports a stream socket that never connected as hung up and writable; BSD
            // reports nothing. A real hang-up is readable as well.
            if state & (POLL_HANG_UP | POLL_IN) == POLL_HANG_UP {
                state & !(POLL_HANG_UP | POLL_OUT)
            } else {
                state
            }
        })
        .collect())
}

#[cfg(windows)]
fn native_states(leases: &[SocketLease<'_>]) -> BsdResult<Vec<u16>> {
    use std::{collections::HashSet, os::windows::io::AsRawSocket};
    use windows_sys::Win32::Networking::WinSock::{FD_SET, TIMEVAL, WSAGetLastError, select};
    // WinSock accepts variable-length fd arrays, beyond the SDK's fixed 64-slot
    // declaration. SOCKET-aligned storage has one header slot followed by handles.
    let mut read: Vec<usize> = std::iter::once(leases.len())
        .chain(leases.iter().map(|lease| lease.as_raw_socket() as usize))
        .collect();
    let mut write = read.clone();
    let mut except = read.clone();
    debug_assert_eq!(
        std::mem::offset_of!(FD_SET, fd_array),
        std::mem::size_of::<usize>()
    );
    let no_wait = TIMEVAL {
        tv_sec: 0,
        tv_usec: 0,
    };
    // SAFETY: each count fits its allocated payload, alignment matches FD_SET, and the
    // socket leases outlive the call and the filtering of its returned handles.
    let result = unsafe {
        select(
            0,
            read.as_mut_ptr().cast::<FD_SET>(),
            write.as_mut_ptr().cast::<FD_SET>(),
            except.as_mut_ptr().cast::<FD_SET>(),
            &no_wait,
        )
    };
    if result == -1 {
        // SAFETY: reads the calling thread's last WinSock error.
        let code = unsafe { WSAGetLastError() };
        return Err(errno(std::io::Error::from_raw_os_error(code)).into());
    }
    let listed = |set: Vec<usize>| set[1..=set[0]].iter().copied().collect::<HashSet<_>>();
    let (read, write, except) = (listed(read), listed(write), listed(except));
    Ok(leases
        .iter()
        .map(|lease| {
            let handle = lease.as_raw_socket() as usize;
            let mut state = 0;
            if read.contains(&handle) {
                state |= POLL_IN;
            }
            if write.contains(&handle) {
                state |= POLL_OUT;
            }
            if except.contains(&handle) {
                // WinSock lists a failed connect here alone; BSD also reports it as readable
                // and writable. A connected socket is listed for urgent data.
                state |= if lease.peer_addr().is_err() {
                    POLL_IN | POLL_OUT | POLL_ERROR | POLL_HANG_UP
                } else {
                    POLL_URGENT
                };
            }
            state
        })
        .collect())
}
