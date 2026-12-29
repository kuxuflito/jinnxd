//! Bluetooth services expose events without implementing device activity.
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{KernelError, ReadableEvent, WritableEvent};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct EventSlot {
    pair: Option<(ReadableEvent, WritableEvent)>,
    handle: u32,
}
impl EventSlot {
    fn acquire(
        &mut self,
        host: &jinnxd_kernel::service_host::HostedServer,
    ) -> Result<(), KernelError> {
        if self.handle == 0 {
            self.pair = Some(jinnxd_kernel::event_pair(&host.scheduler_wake()));
            self.handle = host.export_readable_event(&self.pair.as_ref().unwrap().0)?;
        }
        Ok(())
    }
}
/// Global events, shared by driver and user roots.
#[derive(Default)]
pub struct BluetoothEvents {
    slots: Mutex<[EventSlot; 3]>,
}
pub struct BluetoothDriver {
    events: Arc<BluetoothEvents>,
}
impl BluetoothDriver {
    pub fn new(events: Arc<BluetoothEvents>) -> Self {
        Self { events }
    }
}
impl Service for BluetoothDriver {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 46).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = (|| -> Result<(), ServiceFault> {
            let mut slots = self.events.slots.lock().unwrap();
            let host = crate::receiving_host(c.host)?;
            // All three handles are allocated before the initialize handle is copied.
            for slot in slots.iter_mut() {
                slot.acquire(host).map_err(|_| {
                    ServiceFault::Native(Box::new(std::io::Error::other(
                        "handle allocation failed",
                    )))
                })?;
            }
            reply.copy_handles.push(slots[0].handle);
            Ok(())
        })();
        if let Err(fault) = result {
            reply.fault = Some(fault);
        }
        reply
    }
}
pub struct BluetoothUser {
    events: Arc<BluetoothEvents>,
}
impl BluetoothUser {
    pub fn new(events: Arc<BluetoothEvents>) -> Self {
        Self { events }
    }
}
impl Service for BluetoothUser {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 9).then(CommandSpec::default)
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            copy_handles: vec![self.events.slots.lock().unwrap()[2].handle],
            ..Default::default()
        }
    }
}
pub struct BluetoothManagerUser;
impl Service for BluetoothManagerUser {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(CommandSpec::default)
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply {
            objects: vec![Some(Arc::new(BluetoothUserCore::default()))],
            ..Default::default()
        }
    }
}
#[derive(Default)]
struct BluetoothUserCore {
    slots: Mutex<[EventSlot; 4]>,
}
impl Service for BluetoothUserCore {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0 | 17 | 26 | 33)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        let mut reply = ServiceReply::default();
        let result = (|| -> Result<(), ServiceFault> {
            let (index, caller) = match c.command_id {
                0 => (0, "AcquireBleScanEvent"),
                17 => (1, "AcquireBleConnectionEvent"),
                26 => (2, "AcquireBleServiceDiscoveryEvent"),
                33 => (3, "AcquireBleMtuConfigEvent"),
                _ => unreachable!(),
            };
            let mut slots = self.slots.lock().unwrap();
            let slot = &mut slots[index];
            let success = slot.acquire(crate::receiving_host(c.host)?).is_ok();
            if !success {
                log::error!(target: "ServiceBsd", "{caller}: handle allocation failed");
            }
            // An allocation failure returns success with handle zero and an int32 false.
            reply.copy_handles.push(slot.handle);
            reply.data.extend(i32::from(success).to_le_bytes());
            Ok(())
        })();
        if let Err(fault) = result {
            reply.fault = Some(fault);
        }
        reply
    }
}
