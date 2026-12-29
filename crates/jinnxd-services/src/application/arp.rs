//! SDK ARP's two independently retained application instances.
use super::wire;
use jinnxd_ipc::{
    BufferArgument, BufferTransport, CommandSpec, Protocol, RequestContext, Service, ServiceFault,
    ServiceReply,
};
use jinnxd_kernel::{
    ReadableEvent, WritableEvent,
    service_host::{HostedServer, ReceivingWritableRegion},
};
use std::sync::{Arc, Mutex, Weak};
#[derive(Default)]
struct Instance {
    pid: u64,
    launch: Option<[u8; 16]>,
    process: Option<[u8; 16]>,
    control: Option<Box<[u8; 0x4000]>>,
    certificate: Option<Box<[u8; 0x528]>>,
}
struct EventOwner {
    host: Weak<HostedServer>,
    readable: Arc<ReadableEvent>,
    writable: Arc<WritableEvent>,
    readable_handle: u32,
    writable_handle: u32,
}
impl Drop for EventOwner {
    fn drop(&mut self) {
        if let Some(host) = self.host.upgrade() {
            drop(host.close_handle(self.readable_handle));
            drop(host.close_handle(self.writable_handle));
        }
    }
}
pub struct ArpRegistry {
    state: Mutex<[Option<Arc<Mutex<Instance>>>; 2]>,
    event: Mutex<Option<EventOwner>>,
}
impl Default for ArpRegistry {
    fn default() -> Self {
        Self::new()
    }
}
impl ArpRegistry {
    pub fn new() -> Self {
        Self {
            state: Mutex::new([None, None]),
            event: Mutex::new(None),
        }
    }
    /// Bind the endpoints returned by the receiving SDK thread's real CreateEvent SVC.
    pub fn initialize_event(
        &self,
        host: &HostedServer,
        writable_handle: u32,
        readable_handle: u32,
    ) -> Result<(), ServiceFault> {
        let writable = host
            .writable_event_from_handle(writable_handle)
            .ok_or_else(|| wire::native("ARP writable event handle missing"))?;
        let readable = host
            .readable_event_from_handle(readable_handle)
            .ok_or_else(|| wire::native("ARP readable event handle missing"))?;
        let mut event = self.event.lock().unwrap();
        if event.is_some() {
            return Err(wire::native("ARP already initialized"));
        }
        *event = Some(EventOwner {
            host: host.downgrade(),
            readable,
            writable,
            readable_handle,
            writable_handle,
        });
        Ok(())
    }
    pub fn shutdown(&self) {
        self.event.lock().unwrap().take();
    }
    fn acquire_instance(&self) -> Result<(u64, Arc<Mutex<Instance>>), u32> {
        let mut state = self.state.lock().unwrap();
        let index = state.iter().position(Option::is_none).ok_or(0xca9du32)?;
        let instance = Arc::new(Mutex::new(Instance::default()));
        state[index] = Some(instance.clone());
        Ok((index as u64, instance))
    }
    pub fn acquire(&self) -> Result<u64, u32> {
        self.acquire_instance().map(|(id, _)| id)
    }
    /// Publishes control and launch properties before binding the PID.
    pub fn register_application(
        &self,
        pid: u64,
        program_id: u64,
        program_index: u8,
        control: &[u8; 0x4000],
    ) -> Result<(), u32> {
        let (_, instance) = self.acquire_instance()?;
        let mut launch = [0; 16];
        launch[..8].copy_from_slice(&program_id.to_le_bytes());
        launch[12] = 4; // BuiltInUser; version, patch storage and kind stay zero.
        {
            let mut instance = instance.lock().unwrap();
            instance.control = Some(Box::new(*control));
            instance.launch = Some(launch);
        }
        // A failed PID lookup selects instance zero, rather than the newly
        // acquired instance.
        let id = self.instance_id(pid).unwrap_or(0);
        let mut process = [0; 16];
        process[0] = program_index;
        self.set_process(id, pid, process)
    }
    pub fn instance_id(&self, pid: u64) -> Result<u64, u32> {
        if pid == 0 {
            return Err(0x3e9d);
        }
        self.state
            .lock()
            .unwrap()
            .iter()
            .position(|e| e.as_ref().is_some_and(|e| e.lock().unwrap().pid == pid))
            .map(|i| i as u64)
            .ok_or(0x3e9d)
    }
    fn entry(&self, id: u64) -> Result<Option<Arc<Mutex<Instance>>>, ServiceFault> {
        self.state
            .lock()
            .unwrap()
            .get(id as usize)
            .cloned()
            .ok_or_else(|| wire::native("ARP instance index out of range"))
    }
    fn required_entry(&self, id: u64) -> Result<Arc<Mutex<Instance>>, ServiceFault> {
        self.entry(id)?
            .ok_or_else(|| wire::native("ARP instance is null"))
    }
    pub fn launch_property(&self, id: u64) -> Result<[u8; 16], u32> {
        self.state
            .lock()
            .unwrap()
            .get(id as usize)
            .and_then(Option::as_ref)
            .and_then(|e| e.lock().unwrap().launch)
            .ok_or(0xcc9d)
    }
    pub fn set_launch(&self, id: u64, launch: [u8; 16]) -> Result<(), u32> {
        let state = self.state.lock().unwrap();
        let entry = state
            .get(id as usize)
            .and_then(Option::as_ref)
            .ok_or(0xcc9du32)?;
        let mut e = entry.lock().unwrap();
        if e.launch.is_some() {
            return Err(0x549d);
        }
        e.launch = Some(launch);
        Ok(())
    }
    pub fn set_process(&self, id: u64, pid: u64, process: [u8; 16]) -> Result<(), u32> {
        if pid == 0 {
            return Err(0x3e9d);
        }
        let state = self.state.lock().unwrap();
        let entry = state
            .get(id as usize)
            .and_then(Option::as_ref)
            .ok_or(0xcc9du32)?;
        let mut e = entry.lock().unwrap();
        e.pid = pid;
        e.process = Some(process);
        Ok(())
    }
    pub fn unregister(&self, id: u64) -> Result<(), u32> {
        let mut state = self.state.lock().unwrap();
        *state.get_mut(id as usize).ok_or(0xcc9du32)? = None;
        drop(state);
        self.signal_unregistration();
        Ok(())
    }
    fn signal_unregistration(&self) {
        if let Some(e) = self.event.lock().unwrap().as_ref() {
            e.writable.signal();
        }
    }
}
fn spec(input: usize, objects: usize, buffers: Vec<BufferArgument>, send_pid: bool) -> CommandSpec {
    CommandSpec {
        input_size: Some(input),
        output_objects: objects,
        buffers,
        send_pid,
        ..CommandSpec::default()
    }
}
fn map(input: bool) -> BufferArgument {
    BufferArgument {
        input,
        transport: BufferTransport::MapAlias { mode: 0 },
    }
}
fn acquire_buffer(c: &RequestContext<'_>) -> Result<ReceivingWritableRegion, ServiceFault> {
    let range = c.buffers[0];
    let size = i32::try_from(range.size).map_err(|e| ServiceFault::Native(Box::new(e)))?;
    crate::receiving_host(c.host)?.acquire_writable_region(range.address, size as usize)
}
fn fixed_buffer<const N: usize>(c: &mut RequestContext<'_>) -> Result<[u8; N], ServiceFault> {
    let region = acquire_buffer(c)?;
    if region.size() < N {
        return Err(wire::native("ARP struct buffer too short"));
    }
    let mut bytes = [0; N];
    region.read(0, &mut bytes)?;
    // This read-only region needs no commit.
    Ok(bytes)
}

pub struct ReaderService {
    registry: Arc<ArpRegistry>,
}
impl ReaderService {
    pub fn new(registry: Arc<ArpRegistry>) -> Self {
        Self { registry }
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            0 | 2 => {
                let id = u64::from_le_bytes(wire::input(c, 0)?);
                let property = self.registry.entry(id)?.and_then(|e| {
                    let e = e.lock().unwrap();
                    if c.command_id == 0 {
                        e.launch
                    } else {
                        e.process
                    }
                });
                match property {
                    Some(p) => wire::data(p),
                    None => ServiceReply::error(0xcc9d),
                }
            }
            1 | 7 => {
                let mut region = acquire_buffer(c)?;
                let result = (|| {
                    if region.size() < if c.command_id == 1 { 0x4000 } else { 0x528 } {
                        return Err(wire::native("ARP struct buffer too short"));
                    }
                    let id = u64::from_le_bytes(wire::input(c, 0)?);
                    let entry = self.registry.entry(id)?;
                    let (property, result) = if let Some(e) = entry {
                        let e = e.lock().unwrap();
                        if c.command_id == 1 {
                            (
                                e.control
                                    .as_ref()
                                    .map(|p| p.as_slice().to_vec())
                                    .unwrap_or_else(|| vec![0; 0x4000]),
                                if e.control.is_some() { 0 } else { 0xcc9d },
                            )
                        } else {
                            (
                                e.certificate
                                    .as_ref()
                                    .ok_or_else(|| wire::native("ARP certificate has no value"))?
                                    .as_slice()
                                    .to_vec(),
                                0,
                            )
                        }
                    } else {
                        (
                            vec![0; if c.command_id == 1 { 0x4000 } else { 0x528 }],
                            0xcc9d,
                        )
                    };
                    region.write(0, &property)?;
                    Ok(ServiceReply::error(result))
                })();
                region.commit()?;
                result?
            }
            3 | 6 => {
                let pid = if c.command_id == 6 {
                    wire::descriptor_pid(c)?
                } else {
                    u64::from_le_bytes(wire::input(c, 0)?)
                };
                match self.registry.instance_id(pid) {
                    Ok(id) => wire::data(id.to_le_bytes()),
                    Err(e) => ServiceReply::error(e),
                }
            }
            4 => wire::object(Arc::new(UnregistrationNotifier {
                registry: self.registry.clone(),
            })),
            5 => {
                let mut region = acquire_buffer(c)?;
                let result = (|| {
                    let state = self.registry.state.lock().unwrap();
                    let mut count = 0u32;
                    for (id, e) in state.iter().enumerate() {
                        if e.is_some() {
                            if (count as usize + 1) * 8 > region.size() {
                                return Err(wire::native("ARP list index out of range"));
                            }
                            region.write(count as usize * 8, &(id as u64).to_le_bytes())?;
                            count += 1;
                        }
                    }
                    Ok(wire::data(count.to_le_bytes()))
                })();
                region.commit()?;
                result?
            }
            _ => unreachable!(),
        })
    }
}
impl Service for ReaderService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        if p != Protocol::Cmif {
            return None;
        }
        Some(match id {
            0 | 2 | 3 => spec(8, 0, vec![], false),
            1 | 7 => spec(8, 0, vec![map(false)], false),
            4 => spec(0, 1, vec![], false),
            5 => spec(0, 0, vec![map(false)], false),
            6 => spec(8, 0, vec![], true),
            _ => return None,
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
pub struct WriterService {
    registry: Arc<ArpRegistry>,
}
impl WriterService {
    pub fn new(registry: Arc<ArpRegistry>) -> Self {
        Self { registry }
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            0 => match self.registry.acquire_instance() {
                Ok((_, instance)) => wire::object(Arc::new(Registrar { instance })),
                Err(e) => ServiceReply::error(e),
            },
            1 => {
                let id = u64::from_le_bytes(wire::input(c, 0)?);
                let mut state = self.registry.state.lock().unwrap();
                *state
                    .get_mut(id as usize)
                    .ok_or_else(|| wire::native("ARP instance index out of range"))? = None;
                drop(state);
                self.registry.signal_unregistration();
                ServiceReply::default()
            }
            2 | 3 => wire::object(Arc::new(Updater {
                registry: self.registry.clone(),
                id: u64::from_le_bytes(wire::input(c, 0)?),
                certificate: c.command_id == 3,
            })),
            _ => unreachable!(),
        })
    }
}
impl Service for WriterService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 3).then(|| {
            spec(
                if id == 0 { 0 } else { 8 },
                usize::from(id != 1),
                vec![],
                false,
            )
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
struct Registrar {
    instance: Arc<Mutex<Instance>>,
}
impl Registrar {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        if c.command_id == 0 {
            return Err(wire::native("ARP Registrar.Issue is not implemented"));
        }
        let control = if c.command_id == 2 {
            Some(Box::new(fixed_buffer::<0x4000>(c)?))
        } else {
            None
        };
        let launch = if c.command_id == 1 {
            Some(wire::input(c, 0)?)
        } else {
            None
        };
        let mut e = self.instance.lock().unwrap();
        Ok(if c.command_id == 1 {
            if e.launch.is_some() {
                ServiceReply::error(0x549d)
            } else {
                e.launch = launch;
                ServiceReply::default()
            }
        } else if e.control.is_some() {
            ServiceReply::error(0x549d)
        } else {
            e.control = control;
            ServiceReply::default()
        })
    }
}
impl Service for Registrar {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 2).then(|| {
            spec(
                if id == 1 { 16 } else { 0 },
                0,
                if id == 2 { vec![map(true)] } else { vec![] },
                false,
            )
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
struct Updater {
    registry: Arc<ArpRegistry>,
    id: u64,
    certificate: bool,
}
impl Updater {
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        if c.command_id == 0 {
            return Err(wire::native("ARP Updater.Issue is not implemented"));
        }
        let certificate = if c.command_id == 3 {
            Some(Box::new(fixed_buffer::<0x528>(c)?))
        } else {
            None
        };
        if self.certificate != (c.command_id == 3) {
            return Ok(ServiceReply::error(0x549d));
        }
        let process = if c.command_id == 1 {
            Some((u64::from_le_bytes(wire::input(c, 0)?), wire::input(c, 8)?))
        } else {
            None
        };
        if process.as_ref().is_some_and(|(pid, _)| *pid == 0) {
            return Ok(ServiceReply::error(0x3e9d));
        }
        let entry = self.registry.required_entry(self.id)?;
        let mut e = entry.lock().unwrap();
        match c.command_id {
            1 => {
                let (pid, p) = process.unwrap();
                e.pid = pid;
                e.process = Some(p);
            }
            2 => e.process = Some([0; 16]),
            3 => e.certificate = certificate,
            _ => unreachable!(),
        }
        Ok(ServiceReply::default())
    }
}
impl Service for Updater {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 3).then(|| {
            spec(
                if id == 1 { 24 } else { 0 },
                0,
                if id == 3 {
                    vec![BufferArgument {
                        input: true,
                        transport: BufferTransport::Auto {
                            mode: 0,
                            fixed_size: None,
                        },
                    }]
                } else {
                    vec![]
                },
                false,
            )
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
struct UnregistrationNotifier {
    registry: Arc<ArpRegistry>,
}
impl Service for UnregistrationNotifier {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0).then(|| spec(0, 0, vec![], false))
    }
    fn dispatch(&self, _c: &mut RequestContext<'_>) -> ServiceReply {
        let e = self.registry.event.lock().unwrap();
        if let Some(e) = e.as_ref() {
            let _ = &e.readable;
            ServiceReply {
                copy_handles: vec![e.readable_handle],
                ..ServiceReply::default()
            }
        } else {
            crate::fault_reply(wire::native("ARP event not initialized"))
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arp_failed_pid_lookup_keeps_slot_zero_behavior() {
        let registry = ArpRegistry::new();
        registry
            .register_application(71, 0x100, 1, &[0x31; 0x4000])
            .unwrap();
        registry
            .register_application(72, 0x200, 2, &[0x32; 0x4000])
            .unwrap();
        assert_eq!(registry.instance_id(71), Err(0x3e9d));
        assert_eq!(registry.instance_id(72), Ok(0));
        assert_eq!(
            &registry.launch_property(0).unwrap()[..8],
            &0x100u64.to_le_bytes()
        );
        assert_eq!(
            &registry.launch_property(1).unwrap()[..8],
            &0x200u64.to_le_bytes()
        );
        let first = registry.required_entry(0).unwrap();
        let first = first.lock().unwrap();
        assert_eq!(first.process.unwrap()[0], 2);
        assert_eq!(first.control.as_deref().unwrap(), &[0x31; 0x4000]);
        let second = registry.required_entry(1).unwrap();
        let second = second.lock().unwrap();
        assert_eq!(second.pid, 0);
        assert_eq!(second.control.as_deref().unwrap(), &[0x32; 0x4000]);
    }
    #[test]
    fn arp_registry_binds_launch_and_reuses_unregistered_slots() {
        let registry = ArpRegistry::new();
        assert_eq!(registry.instance_id(0), Err(0x3e9d));
        assert_eq!(registry.acquire(), Ok(0));
        assert_eq!(registry.launch_property(0), Err(0xcc9d));
        registry.set_launch(0, [3; 16]).unwrap();
        assert_eq!(registry.set_launch(0, [4; 16]), Err(0x549d));
        registry.set_process(0, 77, [9; 16]).unwrap();
        assert_eq!(registry.instance_id(77), Ok(0));
        assert_eq!(registry.acquire(), Ok(1));
        assert_eq!(registry.acquire(), Err(0xca9d));
        registry.unregister(0).unwrap();
        assert_eq!(registry.instance_id(77), Err(0x3e9d));
        assert_eq!(registry.acquire(), Ok(0));
    }
}
