//! NV service wire contracts over the shared GPU channel runtime.
mod address_space;
mod buffer;
pub use buffer::IoctlBuffer;
mod channel;
mod control;
mod control_gpu;
pub mod host1x;
mod nvmap;
mod server_space;
pub(crate) use server_space::Fence;
mod tsg;
mod wire;
use jinnxd_gpu::{GpuRuntime, MAX_SYNCPOINTS};
use jinnxd_ipc::{
    CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply, sm::ServiceName,
};
use jinnxd_kernel::{
    ReadableEvent, RetainedProcessMemory, WritableEvent, event_pair,
    service_host::{HostedServer, HostedService, SmServiceFactory},
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, Weak},
};
use wire::*;

/// Executes Host1x contexts for NV channel operations.
pub trait Host1xEndpoint: Send + Sync {
    fn open(
        &self,
        path: &str,
        memory: RetainedProcessMemory,
        owner: u64,
    ) -> Result<u64, ServiceFault>;
    fn ioctl(
        &self,
        driver: &NvDriver,
        context: u64,
        command: u32,
        arguments: &mut IoctlBuffer<'_>,
    ) -> Result<u32, ServiceFault>;
    fn close(&self, context: u64) -> Result<(), ServiceFault>;
    fn shutdown(&self) -> Result<(), ServiceFault> {
        Ok(())
    }
}
/// An nvmap allocation resolved by display and Host1x consumers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NvMapInfo {
    pub address: u64,
    pub size: u32,
    pub alignment: u32,
    pub kind: u8,
    pub allocated: bool,
}
#[derive(Default)]
struct MapHandle {
    size: u32,
    align: u32,
    kind: u8,
    address: u64,
    allocated: bool,
    refs: i64,
    dma_address: u64,
}
#[derive(Default)]
struct Maps {
    next: u32,
    handles: BTreeMap<u32, MapHandle>,
}
struct Event {
    read: ReadableEvent,
    write: WritableEvent,
    handle: u32,
}
impl Event {
    fn unpublished(wake: &jinnxd_kernel::SchedulerWake) -> Self {
        let (read, write) = event_pair(wake);
        Self {
            read,
            write,
            handle: 0,
        }
    }
    fn new(host: &HostedServer) -> Result<Self, ServiceFault> {
        let (read, write) = event_pair(&host.scheduler_wake());
        let handle = host
            .export_readable_event(&read)
            .map_err(|_| fault("NV event handle allocation failed"))?;
        Ok(Self {
            read,
            write,
            handle,
        })
    }
    fn close(&mut self, host: &HostedServer) -> Result<(), ServiceFault> {
        if self.handle != 0 {
            host.close_handle(self.handle)?;
            self.handle = 0;
        }
        Ok(())
    }
}
enum Kind {
    Map,
    AddressSpace(address_space::AddressSpace),
    Channel(channel::Channel),
    Control(control::Control),
    ControlGpu(Vec<Event>),
    TaskSchedulingGroup(tsg::TaskSchedulingGroup),
}
struct Device {
    owner: u64,
    /// The server hosting the session that opened the device. The device's
    /// event handles live in its handle table, because replies on that
    /// session copy them from there.
    server: Weak<HostedServer>,
    kind: Mutex<Kind>,
}
struct Registry {
    devices: BTreeMap<i32, Arc<Device>>,
}
/// Global descriptors and maps are shared across nvdrv sessions.
pub struct NvDriver {
    wake: jinnxd_kernel::SchedulerWake,
    runtime: GpuRuntime,
    host: Weak<HostedServer>,
    registry: Mutex<Registry>,
    maps: Mutex<Maps>,
    module_syncpoints: Mutex<[u32; 16]>,
    minimum: Mutex<[u32; MAX_SYNCPOINTS]>,
    host1x: Option<Arc<dyn Host1xEndpoint>>,
    /// Server address spaces by id.
    server_spaces: Mutex<crate::id_slots::IdSlots<server_space::ServerSpace>>,
}
impl Drop for NvDriver {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}
impl NvDriver {
    pub fn new(runtime: GpuRuntime, host: &Arc<HostedServer>) -> Arc<Self> {
        let endpoint = Arc::new(host1x::Host1x::new(runtime.clone()));
        Self::with_host1x(runtime, host, Some(endpoint))
    }
    pub fn with_host1x(
        runtime: GpuRuntime,
        host: &Arc<HostedServer>,
        host1x: Option<Arc<dyn Host1xEndpoint>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            wake: host.scheduler_wake(),
            runtime,
            host: Arc::downgrade(host),
            registry: Mutex::new(Registry {
                devices: BTreeMap::new(),
            }),
            maps: Mutex::new(Maps::default()),
            module_syncpoints: Mutex::new([0; 16]),
            minimum: Mutex::new([0; MAX_SYNCPOINTS]),
            host1x,
            server_spaces: Mutex::default(),
        })
    }
    fn host(&self) -> Result<Arc<HostedServer>, ServiceFault> {
        self.host
            .upgrade()
            .ok_or_else(|| fault("NV receiving server has exited"))
    }
    fn syncpoint_min(&self, id: u32) -> Result<u32, ServiceFault> {
        self.minimum
            .lock()
            .unwrap()
            .get(id as usize)
            .copied()
            .ok_or_else(|| fault("invalid NV syncpoint"))
    }
    fn update_min(&self, id: u32) -> Result<u32, ServiceFault> {
        let value = self
            .runtime
            .syncpoints()
            .value(id)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        *self
            .minimum
            .lock()
            .unwrap()
            .get_mut(id as usize)
            .ok_or_else(|| fault("invalid NV syncpoint"))? = value;
        Ok(value)
    }
    fn syncpoint_expired(&self, id: u32, threshold: u32) -> Result<bool, ServiceFault> {
        let min = self.syncpoint_min(id)?;
        let sync = self.runtime.syncpoints();
        let max = sync
            .max_value(id)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        let client = sync
            .is_client_managed(id)
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        Ok(if client {
            (min.wrapping_sub(threshold) as i32) >= 0
        } else {
            max.wrapping_sub(threshold) >= min.wrapping_sub(threshold)
        })
    }
    pub(crate) fn scheduler_wake(&self) -> jinnxd_kernel::SchedulerWake {
        self.wake.clone()
    }

    pub fn runtime(&self) -> &GpuRuntime {
        &self.runtime
    }
    pub fn map_handle(&self, id: u32) -> Option<NvMapInfo> {
        self.maps
            .lock()
            .unwrap()
            .handles
            .get(&id)
            .map(|map| NvMapInfo {
                address: map.address,
                size: map.size,
                alignment: map.align,
                kind: map.kind,
                allocated: map.allocated,
            })
    }
    /// Creates an allocated handle for `size` bytes at the process address `address`, as
    /// nvmap's create and allocate would; a host graphics driver names the storage of its window
    /// textures with it.
    pub fn create_allocated_map(&self, address: u64, size: u32) -> Option<u32> {
        let mut maps = self.maps.lock().unwrap();
        maps.next = maps.next.checked_add(4).filter(|&id| id != 0)?;
        let id = maps.next;
        maps.handles.insert(
            id,
            MapHandle {
                size: size.checked_add(0xfff)? & !0xfff,
                align: 0x1000,
                address,
                allocated: true,
                refs: 1,
                ..MapHandle::default()
            },
        );
        Some(id)
    }
    pub fn retain_map(&self, id: u32) -> bool {
        let mut maps = self.maps.lock().unwrap();
        let Some(map) = maps.handles.get_mut(&id) else {
            return false;
        };
        map.refs += 1;
        true
    }
    pub fn release_map(&self, id: u32) -> bool {
        let mut maps = self.maps.lock().unwrap();
        let Some(map) = maps.handles.get_mut(&id) else {
            return false;
        };
        map.refs -= 1;
        if map.refs <= 0 {
            maps.handles.remove(&id);
            nvmap::log_deleted(id);
            true
        } else {
            false
        }
    }
    pub fn open_device_count(&self) -> usize {
        self.registry.lock().unwrap().devices.len()
    }
    fn lookup(&self, fd: i32, owner: u64) -> Result<Arc<Device>, u32> {
        if fd < 0 {
            return Err(4);
        }
        let registry = self.registry.lock().unwrap();
        let device = registry.devices.get(&fd).ok_or_else(|| {
            log::warn!(target: "ServiceNv", "GetDeviceFileFromFd: Invalid file descriptor {fd}");
            1u32
        })?;
        if device.owner != owner {
            return Err(0x30010);
        }
        Ok(device.clone())
    }
    pub fn shutdown(&self) -> Result<(), ServiceFault> {
        let devices = std::mem::take(&mut self.registry.lock().unwrap().devices);
        let mut failure = None;
        for device in devices.into_values() {
            if let Err(error) = self.close_device(&device) {
                failure.get_or_insert(error);
            }
        }
        let mut points = self.module_syncpoints.lock().unwrap();
        for point in points.iter_mut().filter(|point| **point != 0) {
            let _ = self.update_min(*point);
            if let Err(error) = self.runtime.syncpoints().release(*point) {
                failure.get_or_insert(ServiceFault::Native(Box::new(error)));
            }
            *point = 0;
        }
        if let Some(endpoint) = &self.host1x
            && let Err(error) = endpoint.shutdown()
        {
            failure.get_or_insert(error);
        }
        if let Some(error) = failure {
            Err(error)
        } else {
            Ok(())
        }
    }
    fn close_device(&self, device: &Device) -> Result<(), ServiceFault> {
        let mut kind = device.kind.lock().unwrap();
        match &mut *kind {
            Kind::Channel(c) => c.close(self, &device.server),
            Kind::Control(c) => c.close(&device.server),
            _ => Ok(()),
        }
    }
    fn open(
        &self,
        path: &str,
        memory: RetainedProcessMemory,
        owner: u64,
        gpu: control_gpu::GpuModel,
        server: Weak<HostedServer>,
    ) -> Result<(i32, u32), ServiceFault> {
        let kind = match path {
            "/dev/nvmap" => Kind::Map,
            "/dev/nvhost-as-gpu" => Kind::AddressSpace(address_space::AddressSpace::new(
                self.runtime
                    .create_address_space(&memory, gpu.architecture()),
                gpu,
            )),
            "/dev/nvhost-gpu" => Kind::Channel(channel::Channel::new(
                self, &server, memory, owner, path, gpu,
            )?),
            "/dev/nvhost-ctrl" => Kind::Control(control::Control::default()),
            "/dev/nvhost-ctrl-gpu" => {
                control_gpu::start_timer();
                Kind::ControlGpu(
                    (0..2)
                        .map(|_| Event::unpublished(&self.scheduler_wake()))
                        .collect::<Vec<_>>(),
                )
            }
            "/dev/nvhost-vic" | "/dev/nvhost-nvdec" => {
                let Some(endpoint) = &self.host1x else {
                    return Err(fault("Host1x execution is unavailable"));
                };
                let _ = endpoint;
                Kind::Channel(channel::Channel::new(
                    self, &server, memory, owner, path, gpu,
                )?)
            }
            "/dev/nvhost-tsg-gpu" if matches!(gpu, control_gpu::GpuModel::Ga10f) => {
                Kind::TaskSchedulingGroup(tsg::TaskSchedulingGroup)
            }
            "/dev/nvhost-dbg-gpu" | "/dev/nvhost-prof-gpu" => return Ok((-1, 2)),
            _ => {
                log::warn!(target: "ServiceNv", "Open: Cannot find file device \"{path}\"!");
                return Ok((-1, 0x30003));
            }
        };
        let mut registry = self.registry.lock().unwrap();
        let fd = (1..i32::MAX)
            .find(|fd| !registry.devices.contains_key(fd))
            .ok_or_else(|| fault("NV descriptor overflow"))?;
        registry.devices.insert(
            fd,
            Arc::new(Device {
                owner,
                server,
                kind: Mutex::new(kind),
            }),
        );
        Ok((fd, 0))
    }
    pub fn factories(self: &Arc<Self>) -> Vec<(ServiceName, SmServiceFactory)> {
        let mut factories = Vec::new();
        for name in ["nvdrv", "nvdrv:a", "nvdrv:s", "nvdrv:t"] {
            let driver = self.clone();
            let factory: SmServiceFactory = Arc::new(move |_| {
                Ok(HostedService {
                    object: NvService::new(driver.clone()),
                    server: Some(
                        driver
                            .host()
                            .map_err(|_| jinnxd_ipc::sm::SmHostFault::MissingHost)?,
                    ),
                })
            });
            factories.push((ServiceName::decode(name.as_bytes()).unwrap(), factory));
        }
        for name in ["nvdrvdbg", "nvgem:c", "nvgem:cd"] {
            let factory: SmServiceFactory = Arc::new(|_| {
                Ok(HostedService {
                    object: Arc::new(Empty),
                    server: None,
                })
            });
            factories.push((ServiceName::decode(name.as_bytes()).unwrap(), factory));
        }
        factories
    }
}
/// The server hosting a device's session, for exporting the device's
/// event handles.
fn server(server: &Weak<HostedServer>) -> Result<Arc<HostedServer>, ServiceFault> {
    server
        .upgrade()
        .ok_or_else(|| fault("NV hosting server has exited"))
}
struct Empty;
impl Service for Empty {
    fn command(&self, _: Protocol, _: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        unreachable!()
    }
}
#[derive(Default)]
struct Client {
    owner: u64,
    memory: Option<RetainedProcessMemory>,
    transfer_initialized: bool,
}
#[derive(Default)]
struct IoctlScratch {
    arguments: Vec<u8>,
    inline_input: Vec<u8>,
    inline_output: Vec<u8>,
}
pub struct NvService {
    driver: Arc<NvDriver>,
    gpu: control_gpu::GpuModel,
    client: Mutex<Client>,
    ioctl_scratch: Mutex<IoctlScratch>,
}
impl NvService {
    pub fn new(driver: Arc<NvDriver>) -> Arc<Self> {
        Arc::new(Self {
            driver,
            gpu: control_gpu::GpuModel::Gm20b,
            client: Mutex::new(Client::default()),
            ioctl_scratch: Mutex::new(IoctlScratch::default()),
        })
    }
    /// A session already bound to the `owner` process and its `memory`, so it
    /// takes no `Initialize`. The Switch 2 graphics supervisor opens these
    /// for the process it registered; there is no transfer memory, and the
    /// session reports the Switch 2 GPU.
    pub(crate) fn for_process(
        driver: Arc<NvDriver>,
        owner: u64,
        memory: RetainedProcessMemory,
    ) -> Arc<Self> {
        Arc::new(Self {
            driver,
            gpu: control_gpu::GpuModel::Ga10f,
            client: Mutex::new(Client {
                owner,
                memory: Some(memory),
                transfer_initialized: false,
            }),
            ioctl_scratch: Mutex::new(IoctlScratch::default()),
        })
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        if matches!(c.command_id, 7 | 10) {
            return Err(fault("NV service command is not implemented"));
        }
        if c.command_id == 3 {
            let _ = u64_at(c.data, 0)?;
            let mut copies = c.message.copy_handles();
            let process = copies
                .next()
                .ok_or_else(|| fault("missing NV process handle"))?;
            let transfer = copies
                .next()
                .ok_or_else(|| fault("missing NV transfer handle"))?;
            let host = crate::receiving_host(c.host)?;
            let process_identity = host
                .process_from_handle(process)
                .ok_or_else(|| fault("invalid NV process handle"))?;
            let mut client = self.client.lock().unwrap();
            client.owner = process_identity.id;
            client.memory = Some(process_identity.resources.memory.clone());
            client.transfer_initialized = true;
            host.close_handle(process)?;
            host.close_handle(transfer)?;
            return Ok(reply(0));
        }
        if c.command_id == 8 {
            let _ = u64_at(c.data, 0)?;
            return Ok(reply(0));
        }
        if matches!(c.command_id, 9 | 13) {
            crate::stub!(
                class "ServiceNv",
                if c.command_id == 9 {
                    "DumpGraphicsMemoryInfo"
                } else {
                    "FinishInitialize"
                }
            );
            return Ok(ServiceReply::default());
        }
        let client = self.client.lock().unwrap();
        if c.command_id == 6 {
            if !client.transfer_initialized {
                return Ok(reply(3));
            }
            let mut r = reply(0);
            r.data.splice(0..0, [0; 32]);
            crate::stub!(class "ServiceNv", "GetStatus");
            return Ok(r);
        }
        if client.owner == 0 {
            log::warn!(target: "ServiceNv", "EnsureInitialized: INvDrvServices is not initialized!");
            if c.command_id == 0 {
                let mut r = reply(3);
                r.data.splice(0..0, (-1i32).to_le_bytes());
                return Ok(r);
            }
            return Ok(reply(3));
        }
        let owner = client.owner;
        let memory = client.memory.as_ref().unwrap().clone();
        drop(client);
        if c.command_id == 0 {
            let range = c.input_buffer(0);
            let mut bytes = vec![0; range.size as usize];
            c.host
                .read(range.address, &mut bytes)
                .map_err(ServiceFault::Host)?;
            let path = String::from_utf8_lossy(bytes.split(|&b| b == 0).next().unwrap_or_default());
            let server = crate::receiving_host(c.host)?.downgrade();
            let (fd, result) = self.driver.open(&path, memory, owner, self.gpu, server)?;
            let mut r = reply(result);
            r.data.splice(0..0, fd.to_le_bytes());
            return Ok(r);
        }
        let fd = u32_at(c.data, 0)? as i32;
        if matches!(c.command_id, 1 | 11 | 12) {
            return self.ioctl(c, fd, owner);
        }
        let device = match self.driver.lookup(fd, owner) {
            Ok(d) => d,
            Err(result) => return Ok(reply(result)),
        };
        match c.command_id {
            2 => {
                self.driver.close_device(&device)?;
                self.driver.registry.lock().unwrap().devices.remove(&fd);
                Ok(reply(0))
            }
            4 => {
                let id = u32_at(c.data, 4)?;
                let mut kind = device.kind.lock().unwrap();
                let handle = match &mut *kind {
                    Kind::Channel(ch) => ch.query_event(id)?,
                    Kind::Control(ctrl) => ctrl.query_event(id),
                    Kind::ControlGpu(events) => {
                        if (1..=2).contains(&id) {
                            let host = server(&device.server)?;
                            Some(
                                host.export_readable_event(&events[(id - 1) as usize].read)
                                    .map_err(|_| fault("NV event handle allocation failed"))?,
                            )
                        } else {
                            None
                        }
                    }
                    _ => return Err(fault("NV query event is not implemented")),
                };
                let mut r = reply(if handle.is_some() { 0 } else { 11 });
                if let Some(h) = handle {
                    r.copy_handles.push(h)
                }
                Ok(r)
            }
            5 => {
                let _ = u32_at(c.data, 4)?;
                let handle = c
                    .message
                    .copy_handles()
                    .next()
                    .ok_or_else(|| fault("missing NV shared memory handle"))?;
                crate::receiving_host(c.host)?.close_handle(handle)?;
                Ok(reply(0x3000f))
            }
            _ => Err(fault("NV service command is not implemented")),
        }
    }
    fn ioctl(
        &self,
        c: &mut RequestContext<'_>,
        fd: i32,
        owner: u64,
    ) -> Result<ServiceReply, ServiceFault> {
        let command = Ioctl(u32_at(c.data, 4)?);
        let input = c.input_buffer(0);
        let output = c.output_buffer(0);
        let size_error = (command.read() && command.size() as u64 > input.size)
            || (command.write() && command.size() as u64 > output.size)
            || (command.read() && command.write() && output.size < input.size);
        if size_error {
            log::warn!(target: "ServiceNv", "GetIoctlArgument: Ioctl size inconsistency found!");
        }
        let mut scratch = self.ioctl_scratch.lock().unwrap();
        let IoctlScratch {
            arguments,
            inline_input,
            inline_output,
        } = &mut *scratch;
        let mut args = if size_error {
            IoctlBuffer::from_bytes(&mut [])
        } else if command.write() && !command.read() {
            IoctlBuffer::retained(arguments, output.size as usize)?
        } else {
            IoctlBuffer::acquire(c.host, input.address, input.size as usize, arguments)?
        };
        let inline_range = if c.command_id == 11 {
            c.input_buffer(1)
        } else {
            c.output_buffer(1)
        };
        let mut inline = if matches!(c.command_id, 11 | 12) {
            IoctlBuffer::acquire(
                c.host,
                inline_range.address,
                inline_range.size as usize,
                if c.command_id == 11 {
                    inline_input
                } else {
                    inline_output
                },
            )?
        } else {
            IoctlBuffer::from_bytes(&mut [])
        };
        if size_error {
            return Ok(reply(10));
        }
        let device = match self.driver.lookup(fd, owner) {
            Ok(d) => d,
            Err(result) => return Ok(reply(result)),
        };
        let mut kind = device.kind.lock().unwrap();
        let result = match &mut *kind {
            Kind::Map if c.command_id == 1 => {
                nvmap::ioctl(&mut self.driver.maps.lock().unwrap(), command, &mut args)?
            }
            Kind::AddressSpace(a) => {
                a.ioctl(&self.driver, command, &mut args, c.command_id, fd, owner)?
            }
            Kind::Channel(ch) => {
                ch.ioctl(&self.driver, command, &mut args, &inline, c.command_id)?
            }
            Kind::Control(ctrl) if c.command_id == 1 => {
                ctrl.ioctl(&self.driver, &device.server, command, &mut args)?
            }
            Kind::ControlGpu(_) => {
                control_gpu::ioctl(command, &mut args, &mut inline, c.command_id, self.gpu)?
            }
            Kind::TaskSchedulingGroup(group) => {
                group.ioctl(&self.driver, command, &mut args, c.command_id, fd, owner)?
            }
            _ => return Err(fault("NV ioctl is not implemented")),
        };
        if log::log_enabled!(target: "ServiceNv", log::Level::Debug)
            && let Some(method) = ioctl_method(&kind, command, c.command_id)
        {
            log::debug!(
                target: "ServiceNv",
                "PrintResult: {method} returned result {}",
                internal_result(result)
            );
        }
        if command.write() {
            args.copy_to(output.address, c.host)?;
            if c.command_id == 12 {
                inline.copy_to(inline_range.address, c.host)?;
            }
        }
        Ok(reply(result))
    }
}
/// The method label used to log each dispatched ioctl result at Debug level.
fn ioctl_method(kind: &Kind, command: Ioctl, variant: u32) -> Option<&'static str> {
    Some(match (kind, variant, command.magic(), command.number()) {
        (Kind::Map, 1, 1, 1) => "Create",
        (Kind::Map, 1, 1, 3) => "FromId",
        (Kind::Map, 1, 1, 4) => "Alloc",
        (Kind::Map, 1, 1, 5) => "Free",
        (Kind::Map, 1, 1, 9) => "Param",
        (Kind::Map, 1, 1, 14) => "GetId",
        (Kind::AddressSpace(_), 1, 0x41, 1) => "BindChannel",
        (Kind::AddressSpace(_), 1, 0x41, 2) => "AllocSpace",
        (Kind::AddressSpace(_), 1, 0x41, 3) => "FreeSpace",
        (Kind::AddressSpace(_), 1, 0x41, 5) => "UnmapBuffer",
        (Kind::AddressSpace(_), 1, 0x41, 6) => "MapBufferEx",
        (Kind::AddressSpace(_), 1 | 12, 0x41, 8) => "GetVaRegions",
        (Kind::AddressSpace(_), 1, 0x41, 9) => "InitializeEx",
        (Kind::AddressSpace(_), 1, 0x41, 11) => "GetSyncRoMap",
        (Kind::AddressSpace(_), 1, 0x41, 20) => "Remap",
        (Kind::Channel(_), 1, 0, 2) => "GetSyncpoint",
        (Kind::Channel(_), 1, 0, 3) => "GetWaitBase",
        (Kind::Channel(_), 1, 0, 7) => "SetSubmitTimeout",
        (Kind::Channel(_), 1, 0x48, 1) => "SetNvMapFd",
        (Kind::Channel(_), 1, 0x48, 3) => "SetTimeout",
        (Kind::Channel(_), 1, 0x48, 9) => "AllocObjCtx",
        (Kind::Channel(_), 1, 0x48, 11) => "ZcullBind",
        (Kind::Channel(_), 1, 0x48, 12) => "SetErrorNotifier",
        (Kind::Channel(_), 1, 0x48, 13) => "SetPriority",
        (Kind::Channel(_), 1, 0x48, 24) => "AllocGpfifoEx",
        (Kind::Channel(_), 1, 0x48, 26) => "AllocGpfifoEx2",
        (Kind::Channel(_), 1, 0x48, 29) => "SetTimeslice",
        (Kind::Channel(_), 1, 0x47, 20) => "SetUserData",
        (Kind::Channel(_), 11, 0x48, 27) => "SubmitGpfifoEx",
        (Kind::Control(_), 1, 0, 20) => "SyncptRead",
        (Kind::Control(_), 1, 0, 21) => "SyncptIncr",
        (Kind::Control(_), 1, 0, 22) => "SyncptWait",
        (Kind::Control(_), 1, 0, 25) => "SyncptWaitEx",
        (Kind::Control(_), 1, 0, 26) => "SyncptReadMax",
        (Kind::Control(_), 1, 0, 28) => "EventSignal",
        (Kind::Control(_), 1, 0, 29) => "EventWait",
        (Kind::Control(_), 1, 0, 30) => "EventWaitAsync",
        (Kind::Control(_), 1, 0, 31) => "EventRegister",
        (Kind::Control(_), 1, 0, 32) => "EventUnregister",
        (Kind::Control(_), 1, 0, 33) => "EventKill",
        (Kind::ControlGpu(_), 1, 0x47, 1) => "ZcullGetCtxSize",
        (Kind::ControlGpu(_), 1, 0x47, 2) => "ZcullGetInfo",
        (Kind::ControlGpu(_), 1, 0x47, 3) => "ZbcSetTable",
        (Kind::ControlGpu(_), 1 | 12, 0x47, 5) => "GetCharacteristics",
        (Kind::ControlGpu(_), 1 | 12, 0x47, 6) => "GetTpcMasks",
        (Kind::ControlGpu(_), 1 | 12, 0x47, 18) => "NumVsms",
        (Kind::ControlGpu(_), 1 | 12, 0x47, 19) => "VsmsMapping",
        (Kind::ControlGpu(_), 1, 0x47, 20) => "GetActiveSlotMask",
        (Kind::ControlGpu(_), 1, 0x47, 28) => "GetGpuTime",
        (Kind::ControlGpu(_), 1 | 12, 0x47, 31) => "GetEngineInfo",
        (Kind::TaskSchedulingGroup(_), 1, 0x54, 11) => "BindChannelEx",
        _ => return None,
    })
}
/// The internal result name behind an ioctl's converted result; these are
/// the internal results returned by the ioctl handlers.
fn internal_result(result: u32) -> std::borrow::Cow<'static, str> {
    match result {
        0 => "Success".into(),
        2 => "NotSupported".into(),
        5 => "TryAgain".into(),
        6 => "OutOfMemory".into(),
        11 => "InvalidInput".into(),
        14 => "Busy".into(),
        other => other.to_string().into(),
    }
}
impl Service for NvService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0..=13)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(|error| ServiceReply {
            fault: Some(error),
            ..ServiceReply::default()
        })
    }
}
