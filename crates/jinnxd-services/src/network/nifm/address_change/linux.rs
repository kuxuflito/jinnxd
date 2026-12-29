use jinnxd_ipc::ServiceFault;
use std::{
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    sync::{Arc, Mutex, Weak},
    thread::JoinHandle,
};
pub(super) const STOP_WHEN_EMPTY: bool = true;
pub(super) struct Listener {
    socket: Arc<OwnedFd>,
    wake: Arc<OwnedFd>,
    worker: Option<JoinHandle<()>>,
}
fn descriptor(fd: i32) -> Result<OwnedFd, ServiceFault> {
    if fd < 0 {
        return Err(ServiceFault::Native(Box::new(
            std::io::Error::last_os_error(),
        )));
    }
    // SAFETY: a successful native creation returns a new owned descriptor.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}
#[cfg(test)]
struct HeldCallback {
    entered: std::sync::mpsc::Sender<()>,
    resume: std::sync::mpsc::Receiver<()>,
}
fn notify(
    subscribers: &Weak<Mutex<super::Subscribers>>,
    generation: u64,
    #[cfg(test)] hold: Option<&HeldCallback>,
) {
    if let Some(subscribers) = subscribers.upgrade() {
        #[cfg(test)]
        if let Some(hold) = hold {
            hold.entered.send(()).unwrap();
            hold.resume.recv().unwrap();
        }
        let inner = subscribers.lock().unwrap();
        if inner.generation == generation {
            for cache in &inner.caches {
                cache.lock().unwrap().invalidate();
            }
        }
    }
}
impl Listener {
    pub(super) fn create(
        subscribers: Weak<Mutex<super::Subscribers>>,
        generation: u64,
    ) -> Result<Self, ServiceFault> {
        Self::create_inner(
            subscribers,
            generation,
            #[cfg(test)]
            None,
        )
    }
    fn create_inner(
        subscribers: Weak<Mutex<super::Subscribers>>,
        generation: u64,
        #[cfg(test)] hold: Option<HeldCallback>,
    ) -> Result<Self, ServiceFault> {
        // SAFETY: socket and eventfd take no borrowed buffers.
        let socket = Arc::new(descriptor(unsafe {
            libc::socket(
                libc::AF_NETLINK,
                libc::SOCK_RAW | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
                libc::NETLINK_ROUTE,
            )
        })?);
        let mut address: libc::sockaddr_nl = unsafe { std::mem::zeroed() };
        address.nl_family = libc::AF_NETLINK as u16;
        address.nl_groups = (libc::RTMGRP_LINK
            | libc::RTMGRP_IPV4_IFADDR
            | libc::RTMGRP_IPV4_ROUTE
            | libc::RTMGRP_IPV6_ROUTE) as u32;
        // SAFETY: address is a complete native sockaddr_nl with its matching length.
        if unsafe {
            libc::bind(
                socket.as_raw_fd(),
                (&address as *const libc::sockaddr_nl).cast(),
                size_of::<libc::sockaddr_nl>() as libc::socklen_t,
            )
        } != 0
        {
            return Err(ServiceFault::Native(Box::new(
                std::io::Error::last_os_error(),
            )));
        }
        let wake = Arc::new(descriptor(unsafe {
            libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK)
        })?);
        let read_socket = socket.clone();
        let read_wake = wake.clone();
        let worker = std::thread::Builder::new()
            .name("NIFM address changes".into())
            .spawn(move || {
                #[cfg(test)]
                if let Some(hold) = &hold {
                    notify(&subscribers, generation, Some(hold));
                }
                let mut events = [
                    libc::pollfd {
                        fd: read_socket.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    },
                    libc::pollfd {
                        fd: read_wake.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    },
                ];
                let mut packet = [0; 4096];
                loop {
                    // SAFETY: both descriptors remain owned for the complete worker lifetime.
                    let ready = unsafe {
                        libc::poll(events.as_mut_ptr(), events.len() as libc::nfds_t, -1)
                    };
                    if ready < 0 {
                        if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
                        {
                            continue;
                        }
                        break;
                    }
                    if events[1].revents != 0 {
                        break;
                    }
                    if events[0].revents & libc::POLLIN == 0 {
                        break;
                    }
                    // SAFETY: recv writes no more than packet's supplied length.
                    let received = unsafe {
                        libc::recv(
                            read_socket.as_raw_fd(),
                            packet.as_mut_ptr().cast(),
                            packet.len(),
                            0,
                        )
                    };
                    if received < 0 {
                        if matches!(
                            std::io::Error::last_os_error().kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                        ) {
                            continue;
                        }
                        break;
                    }
                    if received == 0 {
                        break;
                    }
                    for _ in 0..address_changes(&packet[..received as usize]) {
                        notify(
                            &subscribers,
                            generation,
                            #[cfg(test)]
                            None,
                        );
                    }
                }
            })
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        Ok(Self {
            socket,
            wake,
            worker: Some(worker),
        })
    }
    pub(super) fn activate(&self) -> Result<(), ServiceFault> {
        Ok(())
    }
    pub(super) fn deactivate(&self) {}
}
impl Drop for Listener {
    fn drop(&mut self) {
        let value = 1u64;
        // SAFETY: eventfd accepts the exact native u64 while both owners remain live.
        unsafe {
            libc::write(
                self.wake.as_raw_fd(),
                (&value as *const u64).cast(),
                size_of::<u64>(),
            )
        };
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        // Retain the netlink endpoint until the worker has stopped using it.
        let _ = self.socket.as_raw_fd();
    }
}
fn address_changes(mut bytes: &[u8]) -> usize {
    let mut changes = 0;
    while bytes.len() >= 16 {
        let size = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as usize;
        if size < 16 || size > bytes.len() {
            break;
        }
        let kind = u16::from_ne_bytes(bytes[4..6].try_into().unwrap());
        if kind == libc::NLMSG_DONE as u16 || kind == libc::NLMSG_ERROR as u16 {
            break;
        }
        if matches!(kind, libc::RTM_NEWROUTE | libc::RTM_DELROUTE)
            && bytes.get(20) == Some(&libc::RT_TABLE_MAIN)
        {
            break;
        }
        if matches!(kind, libc::RTM_NEWADDR | libc::RTM_DELADDR) {
            changes += 1
        }
        let aligned = size.next_multiple_of(4);
        let Some(rest) = bytes.get(aligned..) else {
            break;
        };
        bytes = rest;
    }
    changes
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;
    fn message(kind: u16) -> [u8; 16] {
        let mut message = [0; 16];
        message[..4].copy_from_slice(&16u32.to_ne_bytes());
        message[4..6].copy_from_slice(&kind.to_ne_bytes());
        message
    }
    #[test]
    fn address_teardown_joins_callback_holding_last_state() {
        use std::{sync::mpsc, time::Duration};
        let monitor = super::super::AddressMonitor::default();
        let weak = Arc::downgrade(&monitor.inner);
        let (entered, entered_rx) = mpsc::channel();
        let (resume, resume_rx) = mpsc::channel();
        let listener = Listener::create_inner(
            weak.clone(),
            0,
            Some(HeldCallback {
                entered,
                resume: resume_rx,
            }),
        )
        .unwrap();
        let wake = listener.wake.clone();
        monitor.inner.lock().unwrap().listener = Some(listener);
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let (dropped, dropped_rx) = mpsc::channel();
        let teardown = std::thread::spawn(move || {
            drop(monitor);
            dropped.send(()).unwrap();
        });
        let mut cancellation = libc::pollfd {
            fd: wake.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // Cancellation proves teardown reached the listener, without releasing the callback.
        let canceled = unsafe { libc::poll(&mut cancellation, 1, 1000) };
        let returned_early = dropped_rx.try_recv().is_ok();
        // Remove an orphaned listener on the failing implementation so cleanup never joins itself.
        let retained = weak.upgrade().unwrap();
        let orphan = retained.lock().unwrap().listener.take();
        resume.send(()).unwrap();
        drop(orphan);
        drop(retained);
        teardown.join().unwrap();
        assert_eq!(
            canceled, 1,
            "runtime teardown must cancel the native listener"
        );
        assert!(!returned_early, "teardown must wait for the held callback");
        assert!(
            weak.upgrade().is_none(),
            "the callback must not retain runtime state"
        );
    }
    #[test]
    fn native_packets_only_invalidate_for_complete_address_messages() {
        let mut packet = message(libc::RTM_GETADDR).to_vec();
        packet.extend(message(libc::RTM_NEWADDR));
        packet.extend(message(libc::RTM_NEWLINK));
        packet.extend(message(libc::RTM_DELADDR));
        assert_eq!(address_changes(&packet), 2);
        let incomplete = &message(libc::RTM_NEWADDR)[..15];
        assert_eq!(address_changes(incomplete), 0);
        let mut bad_length = message(libc::RTM_NEWADDR);
        bad_length[..4].copy_from_slice(&15u32.to_ne_bytes());
        assert_eq!(address_changes(&bad_length), 0);
    }
    #[test]
    fn address_end_markers_and_main_route_stop_callbacks() {
        for kind in [libc::NLMSG_DONE as u16, libc::NLMSG_ERROR as u16] {
            let mut packet = message(kind).to_vec();
            packet.extend(message(libc::RTM_NEWADDR));
            assert_eq!(address_changes(&packet), 0);
        }
        let mut packet = message(libc::RTM_NEWADDR).to_vec();
        let mut route = [0; 28];
        route[..4].copy_from_slice(&28u32.to_ne_bytes());
        route[4..6].copy_from_slice(&libc::RTM_NEWROUTE.to_ne_bytes());
        route[20] = libc::RT_TABLE_MAIN;
        packet.extend(route);
        packet.extend(message(libc::RTM_DELADDR));
        assert_eq!(address_changes(&packet), 1);
    }
    #[test]
    fn address_listener_binds_groups_and_retires_endpoint() {
        let subscribers = Arc::new(Mutex::new(super::super::Subscribers::default()));
        let listener = Listener::create(Arc::downgrade(&subscribers), 0).unwrap();
        let fd = listener.socket.as_raw_fd();
        let mut address: libc::sockaddr_nl = unsafe { std::mem::zeroed() };
        let mut size = size_of::<libc::sockaddr_nl>() as libc::socklen_t;
        assert_eq!(
            unsafe {
                libc::getsockname(
                    fd,
                    (&mut address as *mut libc::sockaddr_nl).cast(),
                    &mut size,
                )
            },
            0
        );
        assert_eq!(
            address.nl_groups,
            (libc::RTMGRP_LINK
                | libc::RTMGRP_IPV4_IFADDR
                | libc::RTMGRP_IPV4_ROUTE
                | libc::RTMGRP_IPV6_ROUTE) as u32
        );
        let mut before: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::fstat(fd, &mut before) }, 0);
        drop(listener);
        let mut after: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut after) } == 0 {
            assert_ne!(
                before.st_ino, after.st_ino,
                "a reused FD must denote a different endpoint"
            );
        } else {
            assert_eq!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::EBADF)
            );
        }
    }
}
