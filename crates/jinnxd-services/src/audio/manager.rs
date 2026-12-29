//! Audio output/input managers and their completion worker.
use super::{direct::DirectAudioSession, event::AudioEvent, wire};
use jinnxd_audio::{
    device::{DeviceError, DirectOutput},
    native::NativePlayback,
    result::{DEVICE_NOT_FOUND, UNSUPPORTED_CHANNEL_CONFIGURATION, UNSUPPORTED_SAMPLE_RATE},
};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::service_host::HostedServer;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    thread::{JoinHandle, Thread},
};
/// Opens a direct session's output with the requested channel count.
pub type DirectOpener =
    Arc<dyn Fn(u32) -> Result<Arc<dyn DirectOutput>, DeviceError> + Send + Sync>;
struct Direction {
    sessions: Vec<Option<Arc<DirectAudioSession>>>,
    events: Vec<Arc<AudioEvent>>,
    free: Vec<usize>,
    closed: Arc<Mutex<VecDeque<usize>>>,
}
impl Direction {
    fn new(count: usize, wake: &jinnxd_kernel::SchedulerWake) -> Self {
        Self {
            sessions: vec![None; count],
            events: (0..count).map(|_| AudioEvent::new(wake)).collect(),
            free: (0..count).rev().collect(),
            closed: Arc::new(Mutex::new(VecDeque::with_capacity(count))),
        }
    }
    fn reap(&mut self) {
        loop {
            // Drop the close queue guard before dropping a session. Close does
            // not acquire RuntimeState, including during manager shutdown.
            let id = self.closed.lock().unwrap().pop_front();
            let Some(id) = id else { break };
            self.sessions[id].take();
            self.free.push(id);
        }
    }
}
struct RuntimeState {
    stopped: bool,
    output: Direction,
    input: Direction,
}
impl RuntimeState {
    fn direction(&mut self, input: bool) -> &mut Direction {
        if input {
            &mut self.input
        } else {
            &mut self.output
        }
    }
}
struct Shared {
    state: Mutex<RuntimeState>,
}
pub struct DirectAudioRuntime {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
    /// The completion worker. An unpark ensures it updates every session
    /// after a wake, even when it is already running.
    waker: Thread,
}
impl DirectAudioRuntime {
    pub fn new(wake: &jinnxd_kernel::SchedulerWake) -> Arc<Self> {
        let shared = Arc::new(Shared {
            state: Mutex::new(RuntimeState {
                stopped: false,
                output: Direction::new(12, wake),
                input: Direction::new(4, wake),
            }),
        });
        let owned = shared.clone();
        let worker = std::thread::Builder::new()
            .name("audio-device-update".into())
            .spawn(move || {
                loop {
                    {
                        let mut state = owned.state.lock().unwrap();
                        if state.stopped {
                            break;
                        }
                        for session in state
                            .output
                            .sessions
                            .iter()
                            .chain(state.input.sessions.iter())
                            .flatten()
                        {
                            session.update();
                        }
                        state.output.reap();
                        state.input.reap();
                    }
                    std::thread::park();
                }
            })
            .expect("audio completion worker could not start");
        Arc::new(Self {
            shared,
            waker: worker.thread().clone(),
            worker: Mutex::new(Some(worker)),
        })
    }
    pub fn attach_host(&self, host: &HostedServer) -> Result<(), ServiceFault> {
        let state = self.shared.state.lock().unwrap();
        if state.stopped {
            return Err(wire::native("audio managers already stopped"));
        }
        for event in state.output.events.iter().chain(state.input.events.iter()) {
            event.attach(host)?;
        }
        Ok(())
    }
    pub fn shutdown(&self) {
        {
            let mut state = self.shared.state.lock().unwrap();
            state.stopped = true;
        }
        self.waker.unpark();
        if let Some(worker) = self.worker.lock().unwrap().take() {
            let _ = worker.join();
        }
        let mut state = self.shared.state.lock().unwrap();
        let RuntimeState { output, input, .. } = &mut *state;
        for direction in [output, input] {
            for session in direction.sessions.iter_mut().filter_map(Option::take) {
                let _ = session.close();
            }
            for event in &direction.events {
                event.close();
            }
        }
    }
}
impl Drop for DirectAudioRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}
pub struct DirectAudioManager {
    runtime: Arc<DirectAudioRuntime>,
    open: Option<DirectOpener>,
}
impl DirectAudioManager {
    pub fn output(runtime: Arc<DirectAudioRuntime>, open: DirectOpener) -> Arc<Self> {
        Arc::new(Self {
            runtime,
            open: Some(open),
        })
    }
    pub fn native_output(runtime: Arc<DirectAudioRuntime>) -> Arc<Self> {
        Self::output(
            runtime,
            Arc::new(|channels| {
                NativePlayback::open(channels, 4800).map(|device| device as Arc<dyn DirectOutput>)
            }),
        )
    }
    pub fn input(runtime: Arc<DirectAudioRuntime>) -> Arc<Self> {
        Arc::new(Self {
            runtime,
            open: None,
        })
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let input = self.open.is_none();
        let name = if input { "BuiltInHeadset" } else { "DeviceOut" };
        if matches!(c.command_id, 0 | 2 | 4) {
            let range = wire::buffer(c, 0);
            let count = u32::from(range.size >= 256);
            if count != 0 {
                let mut bytes = [0; 256];
                bytes[..name.len()].copy_from_slice(name.as_bytes());
                c.host
                    .write(range.address, &bytes)
                    .map_err(ServiceFault::Host)?;
            }
            return Ok(wire::data(count.to_le_bytes()));
        }
        let process_handle = c
            .message
            .copy_handles()
            .next()
            .ok_or_else(|| wire::native("audio process handle missing"))?;
        let memory = crate::receiving_host(c.host)?
            .process_from_handle(process_handle)
            .ok_or_else(|| wire::native("audio process handle invalid"))?
            .resources
            .memory
            .clone();
        let offset = usize::from(c.command_id == 5) * 8;
        let rate = u32::from_le_bytes(wire::input(c, offset)?);
        let channels = u16::from_le_bytes(wire::input(c, offset + 4)?) as u32;
        let range = wire::buffer(c, 1);
        let mut requested = [0; 256];
        if range.size >= 256 {
            c.host
                .read(range.address, &mut requested)
                .map_err(ServiceFault::Host)?;
        }
        let requested = &requested[..requested.iter().position(|byte| *byte == 0).unwrap_or(256)];
        let requested_channels = if channels == 0 { 2 } else { channels };
        let (id, event, closed) = {
            let mut state = self.runtime.shared.state.lock().unwrap();
            if state.stopped {
                return Err(wire::native("audio managers already stopped"));
            }
            let direction = state.direction(input);
            direction.reap();
            let id = direction
                .free
                .pop()
                .ok_or_else(|| wire::native("audio session capacity exhausted"))?;
            direction.events[id].writable.clear();
            // Validate before opening the native device so unsupported guest
            // configurations do not reach host channel negotiation.
            let result = if !requested.is_empty() && requested != name.as_bytes() {
                DEVICE_NOT_FOUND
            } else if !matches!(rate, 0 | 48_000) {
                UNSUPPORTED_SAMPLE_RATE
            } else if !matches!(channels, 0 | 1 | 2 | 6) {
                UNSUPPORTED_CHANNEL_CONFIGURATION
            } else {
                0
            };
            if result != 0 {
                direction.free.push(id);
                return Ok(ServiceReply::error(result));
            }
            (id, direction.events[id].clone(), direction.closed.clone())
        };
        // The slot stays reserved while the device opens without the runtime
        // lock, so the completion worker and other sessions are not held off.
        // A backend failure leaves the slot reserved.
        let device = if let Some(open) = &self.open {
            Some(open(requested_channels).map_err(|e| ServiceFault::Native(Box::new(e)))?)
        } else {
            None
        };
        let worker = self.runtime.waker.clone();
        let waker = self.runtime.waker.clone();
        let session = DirectAudioSession::with_event(
            device,
            memory,
            requested_channels,
            event,
            // A closed session's slot returns to the free list when the worker
            // or the next open reaps it.
            Some(Arc::new(move || {
                closed.lock().unwrap().push_back(id);
                worker.unpark();
            })),
            Some(Arc::new(move || waker.unpark())),
        );
        session.attach_host(crate::receiving_host(c.host)?, process_handle)?;
        {
            let mut state = self.runtime.shared.state.lock().unwrap();
            if state.stopped {
                drop(state);
                let _ = session.close();
                return Err(wire::native("audio managers already stopped"));
            }
            state.direction(input).sessions[id] = Some(session.clone());
        }
        let out = wire::buffer(c, 0);
        if out.size >= 256 {
            let mut bytes = [0; 256];
            bytes[..name.len()].copy_from_slice(name.as_bytes());
            c.host
                .write(out.address, &bytes)
                .map_err(ServiceFault::Host)?;
        }
        let config = [48_000u32, if channels == 6 { 6 } else { 2 }, 2, 1];
        Ok(ServiceReply {
            data: config.into_iter().flat_map(u32::to_le_bytes).collect(),
            objects: vec![Some(session)],
            ..ServiceReply::default()
        })
    }
}
impl Service for DirectAudioManager {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        if protocol == Protocol::Cmif {
            super::contracts::manager(self.open.is_none(), id)
        } else {
            None
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
