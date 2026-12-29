use super::{Event, NvDriver, wire::*};
use crate::nv::IoctlBuffer;
use jinnxd_gpu::SyncpointWaiter;
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::service_host::HostedServer;
use std::sync::{Arc, Mutex, Weak};
struct State {
    fence: (u32, u32),
    waiting: bool,
    generation: u64,
    failures: u32,
    previous: Option<(u32, u32)>,
}
struct UserEvent {
    event: Event,
    state: Arc<Mutex<State>>,
    waiter: Option<SyncpointWaiter>,
}
#[derive(Default)]
pub(super) struct Control {
    events: BTreeEvents,
}
type BTreeEvents = std::collections::BTreeMap<u32, UserEvent>;
impl Control {
    pub fn query_event(&self, id: u32) -> Option<u32> {
        let (slot, syncpoint) = if id >> 28 == 1 {
            (id & 0xffff, (id >> 16) & 0xfff)
        } else {
            (id & 0xff, id >> 4)
        };
        let event = self.events.get(&slot)?;
        (event.state.lock().unwrap().fence.0 == syncpoint).then_some(event.event.handle)
    }
    fn unregister(&mut self, server: &Weak<HostedServer>, id: u32) -> Result<u32, ServiceFault> {
        if id >= 64 {
            return Ok(11);
        }
        if self
            .events
            .get(&id)
            .is_some_and(|e| e.state.lock().unwrap().waiting)
        {
            return Ok(14);
        }
        if let Some(mut event) = self.events.remove(&id) {
            event.waiter.take();
            if let Some(host) = server.upgrade() {
                event.event.close(&host)?;
            }
        }
        Ok(0)
    }
    fn register(&mut self, server: &Weak<HostedServer>, id: u32) -> Result<u32, ServiceFault> {
        let result = self.unregister(server, id)?;
        if result != 0 {
            return Ok(result);
        }
        let event = Event::new(super::server(server)?.as_ref())?;
        self.events.insert(
            id,
            UserEvent {
                event,
                state: Arc::new(Mutex::new(State {
                    fence: (0, 0),
                    waiting: false,
                    generation: 0,
                    failures: 0,
                    previous: None,
                })),
                waiter: None,
            },
        );
        Ok(0)
    }
    fn cancel(&mut self, id: u32) -> u32 {
        let Some(event) = self.events.get_mut(&(id & 0xffff)) else {
            return 11;
        };
        let mut state = event.state.lock().unwrap();
        if state.waiting {
            state.failures = if state.previous == Some(state.fence) {
                state.failures + 1
            } else {
                1
            };
            state.previous = Some(state.fence);
        }
        state.waiting = false;
        state.generation = state.generation.wrapping_add(1);
        drop(state);
        event.waiter.take();
        event.event.write.clear();
        0
    }
    pub(super) fn close(&mut self, server: &Weak<HostedServer>) -> Result<(), ServiceFault> {
        log::warn!(target: "ServiceNv", "Close: Closing channel");
        for id in self.events.keys().copied().collect::<Vec<_>>() {
            self.cancel(id);
            self.unregister(server, id)?;
        }
        Ok(())
    }
    pub fn ioctl(
        &mut self,
        driver: &NvDriver,
        server: &Weak<HostedServer>,
        command: Ioctl,
        a: &mut IoctlBuffer<'_>,
    ) -> Result<u32, ServiceFault> {
        if command.magic() != 0 {
            return Err(fault("NV ioctl is not implemented"));
        }
        let size = match command.number() {
            20 | 26 | 33 => 8,
            21 | 28 | 31 | 32 => 4,
            22 => 12,
            25 | 29 | 30 => 16,
            27 => 0x183,
            _ => 0,
        };
        require_size(a, size)?;
        let sync = driver.runtime.syncpoints();
        match command.number() {
            20 | 26 => {
                let id = u32_at(a, 0)?;
                let value = if command.number() == 20 {
                    if id as usize >= jinnxd_gpu::MAX_SYNCPOINTS {
                        return Ok(11);
                    }
                    Ok(driver.update_min(id)?)
                } else {
                    sync.max_value(id)
                };
                let Ok(value) = value else { return Ok(11) };
                put32(a, 4, value)?;
                Ok(0)
            }
            21 => {
                let id = u32_at(a, 0)?;
                Ok(if sync.increment_cpu(id).is_ok() {
                    0
                } else {
                    11
                })
            }
            27 => {
                require_size(a, 0x183)?;
                for offset in [0, 0x41] {
                    let mut field = [0; 0x41];
                    a.read(offset, &mut field)?;
                    if !field.contains(&0) {
                        return Err(fault("unterminated NV configuration field"));
                    }
                }
                Ok(11)
            }
            28 => {
                let id = u32_at(a, 0)?;
                let point = self
                    .events
                    .get(&(id & 0xffff))
                    .map(|event| event.state.lock().unwrap().fence.0);
                let result = self.cancel(id);
                if result == 0 {
                    driver.update_min(point.unwrap())?;
                }
                Ok(result)
            }
            31 => self.register(server, u32_at(a, 0)?),
            32 => self.unregister(server, u32_at(a, 0)?),
            33 => {
                let mask = u64_at(a, 0)?;
                let mut result = 0;
                for id in 0..64 {
                    if mask & (1u64 << id) != 0 {
                        let r = self.unregister(server, id)?;
                        if r != 0 {
                            result = r
                        }
                    }
                }
                Ok(result)
            }
            22 | 25 | 29 | 30 => {
                let id = u32_at(a, 0)?;
                let threshold = u32_at(a, 4)?;
                let timeout = u32_at(a, 8)? as i32;
                if id as usize >= jinnxd_gpu::MAX_SYNCPOINTS {
                    return Ok(11);
                }
                if driver.syncpoint_expired(id, threshold)? {
                    if command.number() != 22 {
                        put32(a, 12, driver.syncpoint_min(id)?)?;
                    }
                    return Ok(0);
                }
                let refreshed = driver.update_min(id)?;
                if driver.syncpoint_expired(id, threshold)? {
                    if command.number() != 22 {
                        put32(a, 12, refreshed)?;
                    }
                    return Ok(0);
                }
                if timeout == 0 {
                    return Ok(5);
                }
                let async_wait = command.number() == 30;
                let invalid_event = |index: u32| {
                    log::error!(
                        target: "ServiceNv",
                        "EventWait: Invalid Event at index {index} (isWaitEventAsyncCmd: {}, isWaitEventCmd: {})",
                        crate::log_bool(async_wait),
                        crate::log_bool(command.number() == 29)
                    );
                };
                let slot = if async_wait {
                    u32_at(a, 12)?
                } else {
                    let reusable = self
                        .events
                        .iter()
                        .filter(|(_, e)| !e.state.lock().unwrap().waiting)
                        .map(|(&i, e)| (i, e.state.lock().unwrap().fence.0))
                        .collect::<Vec<_>>();
                    if let Some((i, _)) = reusable.iter().find(|(_, point)| *point == id) {
                        *i
                    } else if let Some(i) = (0..64).find(|i| !self.events.contains_key(i)) {
                        self.register(server, i)?;
                        i
                    } else if let Some((i, _)) = reusable.last() {
                        *i
                    } else {
                        if command.number() != 22 {
                            put32(a, 12, 0)?
                        }
                        invalid_event(64);
                        return Ok(11);
                    }
                };
                let Some(event) = self.events.get_mut(&slot) else {
                    if slot < 64 {
                        invalid_event(slot);
                    }
                    return Ok(11);
                };
                let mut state = event.state.lock().unwrap();
                if state.waiting {
                    invalid_event(slot);
                    let (point, threshold) = state.fence;
                    log::error!(
                        target: "ServiceNv",
                        "EventWait: \nNvHostEvent {slot}:\n\tState: Waiting\n\tFence:\n\t\tId            : {point}\n\t\tThreshold     : {threshold}\n\t\tCurrent Value : {}\n\t\tWaiter Valid  : {}\n",
                        sync.value(point).unwrap_or_default(),
                        crate::log_bool(event.waiter.is_some())
                    );
                    return Ok(11);
                }
                if state.failures == 2 {
                    log::warn!(
                        target: "ServiceNv",
                        "Wait: GPU processing thread is too slow, waiting on CPU..."
                    );
                    let previous = state.fence;
                    drop(state);
                    sync.wait(previous.0, previous.1, std::time::Duration::from_secs(1))
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                    let mut state = event.state.lock().unwrap();
                    state.failures = 0;
                    state.previous = None;
                    if command.number() != 22 {
                        put32(a, 12, threshold)?
                    }
                    return Ok(0);
                }
                state.fence = (id, threshold);
                state.waiting = true;
                state.generation = state.generation.wrapping_add(1);
                let generation = state.generation;
                drop(state);
                let callback_state = event.state.clone();
                let writer = event.event.write.clone();
                event.waiter = sync
                    .register(id, threshold, move || {
                        let mut state = callback_state.lock().unwrap();
                        if state.generation == generation && state.waiting {
                            state.waiting = false;
                            state.failures = 0;
                            state.previous = None;
                            writer.signal();
                        }
                    })
                    .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                let value = if command.number() == 29 {
                    0x10000000 | ((id & 0xfff) << 16) | slot
                } else {
                    (id << 4) | slot
                };
                if command.number() != 22 {
                    put32(a, 12, value)?
                }
                Ok(5)
            }
            _ => Err(fault("NV ioctl is not implemented")),
        }
    }
}
