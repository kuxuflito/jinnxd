use jinnxd_ipc::ServiceFault;
use socket2::{Domain, Socket, Type};
use std::{
    os::windows::io::AsRawSocket,
    sync::{Arc, Mutex, Weak},
    thread::JoinHandle,
};
use windows_sys::Win32::{Foundation::HANDLE, Networking::WinSock::*};
pub(super) const STOP_WHEN_EMPTY: bool = false;
const ADDRESS_EVENT: i32 = 1 << FD_ADDRESS_LIST_CHANGE_BIT;
struct Event(WSAEVENT);
impl Event {
    fn new() -> Result<Self, ServiceFault> {
        // SAFETY: the API returns a fresh event owned by this value.
        let event = unsafe { WSACreateEvent() };
        if event == WSA_INVALID_EVENT {
            Err(last_error())
        } else {
            Ok(Self(event))
        }
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: no native waiter uses this event after its owner joins the worker.
        unsafe { WSACloseEvent(self.0) };
    }
}
fn last_error() -> ServiceFault {
    ServiceFault::Native(Box::new(std::io::Error::from_raw_os_error(unsafe {
        WSAGetLastError()
    })))
}
struct SocketEvent {
    socket: Socket,
    event: Event,
    family: u8,
}
struct State {
    sockets: Vec<SocketEvent>,
    listening: bool,
    pending: bool,
}
impl State {
    fn activate(&mut self, family: u8) -> Result<(), ServiceFault> {
        if self.listening {
            return Ok(());
        }
        if !self.pending {
            for entry in self
                .sockets
                .iter()
                .filter(|entry| entry.family & family != 0)
            {
                let mut returned = 0;
                // SAFETY: no input/output buffers or asynchronous OVERLAPPED are supplied.
                let result = unsafe {
                    WSAIoctl(
                        entry.socket.as_raw_socket() as SOCKET,
                        SIO_ADDRESS_LIST_CHANGE,
                        std::ptr::null(),
                        0,
                        std::ptr::null_mut(),
                        0,
                        &mut returned,
                        std::ptr::null_mut(),
                        None,
                    )
                };
                if result == SOCKET_ERROR && unsafe { WSAGetLastError() } != WSAEWOULDBLOCK {
                    return Err(last_error());
                }
                // SAFETY: event and socket remain owned together for the worker lifetime.
                if unsafe {
                    WSAEventSelect(
                        entry.socket.as_raw_socket() as SOCKET,
                        entry.event.0,
                        ADDRESS_EVENT,
                    )
                } == SOCKET_ERROR
                {
                    return Err(last_error());
                }
            }
        }
        self.listening = true;
        self.pending = true;
        Ok(())
    }
}
pub(super) struct Listener {
    state: Arc<Mutex<State>>,
    stop: Arc<Event>,
    worker: Option<JoinHandle<()>>,
}
impl Listener {
    pub(super) fn create(
        subscribers: Weak<Mutex<super::Subscribers>>,
        generation: u64,
    ) -> Result<Self, ServiceFault> {
        let mut sockets = Vec::new();
        for (domain, family) in [(Domain::IPV4, 1), (Domain::IPV6, 2)] {
            let socket = match Socket::new(domain, Type::DGRAM, None) {
                Ok(socket) => socket,
                Err(error) if error.raw_os_error() == Some(WSAEAFNOSUPPORT) => continue,
                Err(error) => return Err(ServiceFault::Native(Box::new(error))),
            };
            socket
                .set_nonblocking(true)
                .map_err(|error| ServiceFault::Native(Box::new(error)))?;
            sockets.push(SocketEvent {
                socket,
                event: Event::new()?,
                family,
            });
        }
        let state = Arc::new(Mutex::new(State {
            sockets,
            listening: false,
            pending: false,
        }));
        let stop = Arc::new(Event::new()?);
        let reader_state = state.clone();
        let reader_stop = stop.clone();
        let worker = std::thread::Builder::new()
            .name("NIFM address changes".into())
            .spawn(move || {
                let mut events: Vec<HANDLE> = reader_state
                    .lock()
                    .unwrap()
                    .sockets
                    .iter()
                    .map(|entry| entry.event.0 as HANDLE)
                    .collect();
                events.push(reader_stop.0 as HANDLE);
                loop {
                    // SAFETY: all event owners survive the complete blocking wait.
                    let ready = unsafe {
                        WSAWaitForMultipleEvents(
                            events.len() as u32,
                            events.as_ptr(),
                            0,
                            WSA_INFINITE,
                            0,
                        )
                    };
                    if ready == WSA_WAIT_FAILED {
                        break;
                    }
                    let index = ready as usize;
                    if index >= events.len() - 1 {
                        break;
                    }
                    let Some(subscribers) = subscribers.upgrade() else {
                        break;
                    };
                    let subscribers = subscribers.lock().unwrap();
                    if subscribers.generation != generation {
                        continue;
                    }
                    let caches = {
                        let mut state = reader_state.lock().unwrap();
                        let entry = &state.sockets[index];
                        let mut network = WSANETWORKEVENTS::default();
                        // SAFETY: native event output has its complete declared layout.
                        if unsafe {
                            WSAEnumNetworkEvents(
                                entry.socket.as_raw_socket() as SOCKET,
                                entry.event.0,
                                &mut network,
                            )
                        } == SOCKET_ERROR
                        {
                            break;
                        }
                        if network.lNetworkEvents & ADDRESS_EVENT == 0 {
                            continue;
                        }
                        let family = entry.family;
                        state.pending = false;
                        if !state.listening {
                            continue;
                        }
                        state.listening = false;
                        let caches = subscribers.caches.clone();
                        if !caches.is_empty() {
                            // Invoke captured subscribers even if re-arming fails.
                            let _ = state.activate(family);
                        }
                        caches
                    };
                    drop(subscribers);
                    for cache in caches {
                        cache.lock().unwrap().invalidate();
                    }
                }
            })
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        Ok(Self {
            state,
            stop,
            worker: Some(worker),
        })
    }
    pub(super) fn activate(&self) -> Result<(), ServiceFault> {
        self.state.lock().unwrap().activate(3)
    }
    pub(super) fn deactivate(&self) {
        self.state.lock().unwrap().listening = false;
    }
}
impl Drop for Listener {
    fn drop(&mut self) {
        // SAFETY: the stop event remains owned until the waiter has exited.
        unsafe { WSASetEvent(self.stop.0) };
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
