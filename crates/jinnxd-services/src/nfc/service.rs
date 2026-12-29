use super::{DetectionTask, Device, DeviceState, NfcState, io_fault, native, wake_watchers};
use crate::application::wire;
use jinnxd_ipc::{
    BufferKind, CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceObject,
    ServiceReply, sm::ServiceName,
};
use jinnxd_kernel::{
    ReadableEvent, WritableEvent,
    service_host::{HostedService, SmServiceFactory},
};
use std::{
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Permission {
    Debug,
    User,
    System,
}

/// NFC support is limited to initialization, state and enable queries.
pub struct NfcService {
    initialized: Mutex<bool>,
    permission: Permission,
}
impl NfcService {
    pub fn new(permission: Permission) -> Self {
        Self {
            initialized: Mutex::new(false),
            permission,
        }
    }
}
impl Service for NfcService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0..=3 | 400..=403)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        match c.command_id % 400 {
            0 => {
                *self.initialized.lock().unwrap() = true;
                crate::stub!(class "ServiceNfc", "Initialize", message "{{_permissionLevel: {:?}}}", self.permission);
                ServiceReply::default()
            }
            1 => {
                *self.initialized.lock().unwrap() = false;
                crate::stub!(class "ServiceNfc", "Finalize", message "{{_permissionLevel: {:?}}}", self.permission);
                ServiceReply::default()
            }
            2 => word(u32::from(*self.initialized.lock().unwrap())),
            3 => {
                crate::stub!(class "ServiceNfc", "IsNfcEnabled", message "{{_permissionLevel: {:?}}}", self.permission);
                wire::data([1])
            }
            _ => unreachable!(),
        }
    }
}

#[derive(Default)]
struct SessionState {
    initialized: bool,
    tasks: Vec<DetectionTask>,
    availability: Option<(ReadableEvent, WritableEvent)>,
}
struct TagService {
    owner: Arc<NfcState>,
    mifare: bool,
    permission: Permission,
    session: Mutex<SessionState>,
}
pub struct NfpService(TagService);
pub struct MifareService(TagService);
impl NfpService {
    pub fn new(owner: Arc<NfcState>, permission: Permission) -> Self {
        Self(TagService {
            owner,
            mifare: false,
            permission,
            session: Mutex::default(),
        })
    }
}
impl MifareService {
    pub fn new(owner: Arc<NfcState>) -> Self {
        Self(TagService {
            owner,
            mifare: true,
            permission: Permission::User,
            session: Mutex::default(),
        })
    }
}
impl Service for NfpService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && matches!(id, 0..=24 | 102)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.0.handle(c))
    }
}
impl Service for MifareService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 13).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        finish(self.0.handle(c))
    }
}
impl TagService {
    fn error(&self, description: u32) -> ServiceReply {
        ServiceReply::error((description << 9) | if self.mifare { 161 } else { 115 })
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        match c.command_id {
            0 => {
                if !self.mifare {
                    wire::input_u64(c, 0)?;
                    wire::input_u64(c, 8)?;
                    let range = wire::send_alias(c, 0)?;
                    wire::read(c, range)?;
                }
                let mut state = self.owner.inner.state.lock().unwrap();
                let devices = if self.mifare {
                    &mut state.mifare
                } else {
                    &mut state.nfp
                };
                devices.push(Device::player_one(DeviceState::Initialized));
                drop(state);
                self.session.lock().unwrap().initialized = true;
                Ok(ServiceReply::default())
            }
            1 => {
                let tasks = {
                    let mut session = self.session.lock().unwrap();
                    if !session.initialized {
                        return Ok(ServiceReply::default());
                    }
                    session.initialized = false;
                    std::mem::take(&mut session.tasks)
                };
                drop(tasks);
                let abandoned = {
                    let mut state = self.owner.inner.state.lock().unwrap();
                    if self.mifare {
                        state.mifare.clear();
                        None
                    } else {
                        state.nfp.clear();
                        state.cabinet.take()
                    }
                };
                drop(abandoned);
                Ok(ServiceReply::default())
            }
            2 => {
                let Some(range) = c.receive_buffers.first().copied() else {
                    return Ok(self.error(65));
                };
                let state = self.owner.inner.state.lock().unwrap();
                let devices = if self.mifare {
                    &state.mifare
                } else {
                    &state.nfp
                };
                if devices.is_empty() {
                    return Ok(self.error(64));
                }
                crate::fill_with_zeros(c.host, range.address, range.size as i32)?;
                for (index, device) in devices.iter().enumerate() {
                    c.host
                        .write(
                            range.address.wrapping_add(index as u64 * 8),
                            &device.handle.to_le_bytes(),
                        )
                        .map_err(ServiceFault::Host)?;
                }
                Ok(word(devices.len() as u32))
            }
            3 => {
                let handle = wire::input_u64(c, 0)? as u32;
                {
                    let mut state = self.owner.inner.state.lock().unwrap();
                    let devices = if self.mifare {
                        &mut state.mifare
                    } else {
                        &mut state.nfp
                    };
                    if let Some(device) = devices.iter_mut().find(|d| d.handle == handle) {
                        device.state = DeviceState::SearchingForTag;
                    }
                    wake_watchers(&mut state);
                }
                let task =
                    DetectionTask::start(&self.owner.inner, self.mifare).map_err(io_fault)?;
                self.session.lock().unwrap().tasks.push(task);
                Ok(ServiceReply::default())
            }
            4 => {
                let tasks = std::mem::take(&mut self.session.lock().unwrap().tasks);
                drop(tasks);
                let handle = wire::input_u64(c, 0)? as u32;
                let mut state = self.owner.inner.state.lock().unwrap();
                let devices = if self.mifare {
                    &mut state.mifare
                } else {
                    &mut state.nfp
                };
                if let Some(device) = devices.iter_mut().find(|d| d.handle == handle) {
                    device.state = DeviceState::Initialized;
                    if self.mifare {
                        device
                            .data
                            .as_mut()
                            .ok_or_else(|| native("Mifare tag data is absent"))?
                            .fill(0);
                        device
                            .deactivate
                            .as_ref()
                            .ok_or_else(|| native("Mifare deactivate event is not attached"))?
                            .1
                            .signal();
                    }
                }
                Ok(ServiceReply::default())
            }
            5 | 6 if self.mifare => self.mifare_blocks(c),
            7 if self.mifare => self.info(c, 13),
            8 | 9 if self.mifare => self.attach(c, c.command_id == 8),
            10 if self.mifare => Ok(word(u32::from(self.session.lock().unwrap().initialized))),
            11 | 12 if self.mifare => self.device_query(c, c.command_id == 11),
            13 if self.mifare => self.availability(c),
            5 => {
                let handle = wire::input_u64(c, 0)? as u32;
                let device_type = u32::from_le_bytes(wire::input(c, 8)?);
                let target = u32::from_le_bytes(wire::input(c, 12)?);
                if device_type != 0 || target & 3 == 0 {
                    return Ok(self.error(65));
                }
                let mut state = self.owner.inner.state.lock().unwrap();
                if let Some(device) = state.nfp.iter_mut().find(|d| d.handle == handle) {
                    if device.state == DeviceState::TagRemoved {
                        return Ok(self.error(97));
                    }
                    if device.state != DeviceState::TagFound {
                        return Ok(self.error(73));
                    }
                    device.state = DeviceState::TagMounted;
                }
                Ok(ServiceReply::default())
            }
            6 => {
                let handle = wire::input_u64(c, 0)? as u32;
                let mut state = self.owner.inner.state.lock().unwrap();
                if state.nfp.is_empty() {
                    return Ok(self.error(64));
                }
                if let Some(device) = state.nfp.iter_mut().find(|d| d.handle == handle) {
                    if device.state == DeviceState::TagRemoved {
                        return Ok(self.error(97));
                    }
                    device.state = DeviceState::TagFound;
                }
                wake_watchers(&mut state);
                Ok(ServiceReply::default())
            }
            7..=9 | 12 => self.application_area(c),
            10 => {
                wire::input_u64(c, 0)?;
                Ok(if self.owner.inner.state.lock().unwrap().nfp.is_empty() {
                    self.error(64)
                } else {
                    ServiceReply::default()
                })
            }
            11 | 24 => Err(native("NFP command is not implemented")),
            13..=16 => self.info(c, c.command_id),
            17 | 18 => self.attach(c, c.command_id == 17),
            19 => Ok(word(u32::from(self.session.lock().unwrap().initialized))),
            20 | 21 => self.device_query(c, c.command_id == 20),
            22 => Ok(word(216)),
            23 => self.availability(c),
            102 => {
                if self.permission == Permission::User {
                    Ok(self.error(64))
                } else {
                    self.info(c, 14)
                }
            }
            _ => unreachable!(),
        }
    }
    fn application_area(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let handle = wire::input_u64(c, 0)? as u32;
        if self.owner.inner.state.lock().unwrap().nfp.is_empty() {
            return Ok(self.error(64));
        }
        let area = if matches!(c.command_id, 7 | 12) {
            u32::from_le_bytes(wire::input(c, 8)?)
        } else {
            0
        };
        let input = if matches!(c.command_id, 9 | 12) {
            let range = wire::send_alias(c, 0)?;
            wire::read(c, range)?
        } else {
            Vec::new()
        };
        let output = if c.command_id == 8 {
            let range = wire::receive_alias(c, 0)?;
            crate::fill_with_zeros(c.host, range.address, range.size as i32)?;
            Some(range)
        } else {
            None
        };
        let mut state = self.owner.inner.state.lock().unwrap();
        if let Some(output) = output {
            // Initialization can add multiple devices with handle zero. The lookup
            // reads every matching device and retains the last result and size.
            let devices: Vec<_> = state
                .nfp
                .iter()
                .filter(|d| d.handle == handle)
                .map(|d| (d.state, d.amiibo_id.clone()))
                .collect();
            let mut result = 0;
            let mut size = 0;
            for (status, id) in devices {
                match status {
                    DeviceState::TagRemoved => result = 97,
                    DeviceState::TagMounted => {
                        let bytes = state.storage.get_area(&id).map_err(io_fault)?;
                        c.host
                            .write(output.address, &bytes)
                            .map_err(ServiceFault::Host)?;
                        size = bytes.len() as u32;
                        result = 0;
                    }
                    _ => result = 73,
                }
            }
            return Ok(if result != 0 {
                self.error(result)
            } else if size == 0 {
                self.error(128)
            } else {
                word(size)
            });
        }
        let device = state.nfp.iter().find(|d| d.handle == handle);
        let status = device.map(|d| d.state);
        let id = device.map(|d| d.amiibo_id.clone()).unwrap_or_default();
        let result = match status {
            Some(DeviceState::TagRemoved) => 97,
            Some(DeviceState::TagMounted) | None => 0,
            _ => 73,
        };
        if c.command_id == 7 || c.command_id == 12 {
            let success = if status == Some(DeviceState::TagMounted) {
                if c.command_id == 7 {
                    state.storage.open_area(&id, area).map_err(io_fault)?
                } else {
                    state
                        .storage
                        .create_area(&id, area, input)
                        .map_err(io_fault)?
                }
            } else {
                false
            };
            // A missing application area takes precedence over state or tag errors.
            return Ok(if success {
                ServiceReply::default()
            } else {
                self.error(128)
            });
        }
        if result != 0 {
            return Ok(self.error(result));
        }
        if status == Some(DeviceState::TagMounted) {
            state.storage.set_area(&id, input).map_err(io_fault)?;
        }
        Ok(ServiceReply::default())
    }
    fn info(&self, c: &mut RequestContext<'_>, command: u32) -> Result<ServiceReply, ServiceFault> {
        let Some(range) = c.receive_buffers.first().copied() else {
            return Ok(self.error(65));
        };
        c.require_hle_reply_pointer(0)?;
        let size = match command {
            13 => 0x58,
            14 => 0x100,
            _ => 0x40,
        };
        let mut reply = ServiceReply {
            pointer_sizes: vec![(0, size)],
            ..Default::default()
        };
        crate::fill_with_zeros(c.host, range.address, i32::from(size))?;
        let handle = wire::input_u64(c, 0)? as u32;
        let mut state = self.owner.inner.state.lock().unwrap();
        let devices = if self.mifare {
            &state.mifare
        } else {
            &state.nfp
        };
        if devices.is_empty() {
            reply.result = self.error(64).result;
            return Ok(reply);
        }
        let Some(device) = devices.iter().find(|d| d.handle == handle) else {
            return Ok(reply);
        };
        if device.state == DeviceState::TagRemoved {
            reply.result = self.error(97).result;
            return Ok(reply);
        }
        if device.state != DeviceState::TagMounted
            && !(command == 13 && device.state == DeviceState::TagFound)
        {
            reply.result = self.error(73).result;
            return Ok(reply);
        }
        let id = device.amiibo_id.clone();
        let bytes = match command {
            13 => {
                let (uuid, protocol, tag_type) = if self.mifare {
                    (
                        device
                            .data
                            .as_ref()
                            .and_then(|d| d.get(..4))
                            .ok_or_else(|| native("Mifare tag has no UID"))?
                            .to_vec(),
                        1,
                        64,
                    )
                } else {
                    (
                        state
                            .storage
                            .uuid(&id, device.random_uuid)
                            .map_err(io_fault)?,
                        u32::MAX,
                        u32::MAX,
                    )
                };
                if uuid.len() > 10 {
                    return Err(native("amiibo UUID exceeds ten bytes"));
                }
                let mut bytes = vec![0; 0x58];
                bytes[..uuid.len()].copy_from_slice(&uuid);
                bytes[10] = uuid.len() as u8;
                bytes[32..36].copy_from_slice(&protocol.to_le_bytes());
                bytes[36..40].copy_from_slice(&tag_type.to_le_bytes());
                bytes
            }
            14 => {
                if state.storage.load(&id).map_err(io_fault)?.unregistered {
                    reply.result = self.error(120).result;
                    return Ok(reply);
                }
                let username = self
                    .owner
                    .inner
                    .accounts
                    .last_opened_name()
                    .ok_or_else(|| native("no last opened account"))?
                    .ok_or_else(|| native("last opened account has no name"))?;
                state
                    .storage
                    .register_info(&id, &username)
                    .map_err(io_fault)?
                    .to_vec()
            }
            15 => state.storage.common_info(&id).map_err(io_fault)?.to_vec(),
            16 => {
                let mut bytes = vec![0; 0x40];
                let value = |start: usize, length: usize| -> Result<u16, ServiceFault> {
                    let part = id
                        .get(start..start + length)
                        .ok_or_else(|| native("amiibo ID is truncated"))?;
                    u16::from_str_radix(part, 16).map_err(|e| ServiceFault::Native(Box::new(e)))
                };
                bytes[..2].copy_from_slice(&value(0, 4)?.to_be_bytes());
                bytes[2] = value(4, 2)? as u8;
                bytes[3] = value(12, 2)? as u8;
                bytes[4..6].copy_from_slice(&value(8, 4)?.to_le_bytes());
                bytes[6] = value(6, 2)? as u8;
                bytes
            }
            _ => unreachable!(),
        };
        c.host
            .write(range.address, &bytes)
            .map_err(ServiceFault::Host)?;
        Ok(reply)
    }
    fn attach(
        &self,
        c: &mut RequestContext<'_>,
        activate: bool,
    ) -> Result<ServiceReply, ServiceFault> {
        let handle = if self.mifare {
            wire::input_u64(c, 0)? as u32
        } else {
            u32::from_le_bytes(wire::input(c, 0)?)
        };
        let mut state = self.owner.inner.state.lock().unwrap();
        let devices = if self.mifare {
            &mut state.mifare
        } else {
            &mut state.nfp
        };
        let Some(device) = devices.iter_mut().find(|d| d.handle == handle) else {
            return Ok(self.error(64));
        };
        let slot = if activate {
            &mut device.activate
        } else {
            &mut device.deactivate
        };
        *slot = Some(jinnxd_kernel::event_pair(
            &crate::receiving_host(c.host)?.scheduler_wake(),
        ));
        let host = crate::receiving_host(c.host)?;
        let handle = host
            .export_readable_event(&slot.as_ref().unwrap().0)
            .map_err(|_| native("service handle allocation failed"))?;
        Ok(wire::copy_handle(handle))
    }
    fn availability(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let mut session = self.session.lock().unwrap();
        session.availability = Some(jinnxd_kernel::event_pair(
            &crate::receiving_host(c.host)?.scheduler_wake(),
        ));
        let host = crate::receiving_host(c.host)?;
        let handle = host
            .export_readable_event(&session.availability.as_ref().unwrap().0)
            .map_err(|_| native("service handle allocation failed"))?;
        Ok(wire::copy_handle(handle))
    }
    fn device_query(
        &self,
        c: &mut RequestContext<'_>,
        state_query: bool,
    ) -> Result<ServiceReply, ServiceFault> {
        let handle = if self.mifare {
            wire::input_u64(c, 0)? as u32
        } else {
            u32::from_le_bytes(wire::input(c, 0)?)
        };
        let state = self.owner.inner.state.lock().unwrap();
        let devices = if self.mifare {
            &state.mifare
        } else {
            &state.nfp
        };
        if let Some(device) = devices.iter().find(|d| d.handle == handle) {
            Ok(word(if state_query {
                device.state as u32
            } else {
                index_to_npad(device.handle)?
            }))
        } else {
            let mut reply = self.error(64);
            if state_query {
                reply.data = (DeviceState::Unavailable as u32).to_le_bytes().to_vec();
            }
            Ok(reply)
        }
    }
    fn mifare_blocks(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let read = c.command_id == 5;
        let send = c.message.buffers(BufferKind::Send).next();
        let receive = c.message.buffers(BufferKind::Receive).next();
        if send.is_none() || (read && receive.is_none()) {
            return Ok(self.error(65));
        }
        let handle = wire::input_u64(c, 0)? as u32;
        if self.owner.inner.state.lock().unwrap().mifare.is_empty() {
            return Ok(self.error(64));
        }
        let out = if read {
            let out = wire::receive_alias(c, 0)?;
            crate::fill_with_zeros(c.host, out.address, out.size as i32)?;
            Some(out)
        } else {
            None
        };
        let input = wire::send_alias(c, 0)?;
        let bytes = wire::read(c, input)?;
        let stride = if read { 24 } else { 40 };
        let count = bytes.len() / stride;
        thread::sleep(Duration::from_millis(125 * count as u64));
        let mut state = self.owner.inner.state.lock().unwrap();
        for device in state.mifare.iter_mut().filter(|d| d.handle == handle) {
            if device.state == DeviceState::TagRemoved {
                return Ok(self.error(97));
            }
            for (index, parameter) in bytes.chunks_exact(stride).enumerate() {
                let sector = usize::from(parameter[if read { 0 } else { 16 }]);
                let command = parameter[if read { 8 } else { 24 }];
                if read && matches!(command, 0x30 | 0x60) {
                    let data = device
                        .data
                        .as_ref()
                        .ok_or_else(|| native("Mifare tag data is absent"))?;
                    let mut output = [0; 24];
                    output[16] = sector as u8;
                    if (sector + 1) % 4 == 0 {
                        output[6..10].copy_from_slice(
                            data.get(sector * 16 + 6..sector * 16 + 10)
                                .ok_or_else(|| native("Mifare sector is outside tag data"))?,
                        );
                    } else {
                        output[..16].copy_from_slice(
                            data.get(sector * 16..sector * 16 + 16)
                                .ok_or_else(|| native("Mifare sector is outside tag data"))?,
                        );
                    }
                    c.host
                        .write(
                            out.unwrap().address.wrapping_add(index as u64 * 24),
                            &output,
                        )
                        .map_err(ServiceFault::Host)?;
                } else if !read && matches!(command, 0xa0 | 0x60) {
                    device
                        .data
                        .as_mut()
                        .and_then(|data| data.get_mut(sector * 16..sector * 16 + 16))
                        .ok_or_else(|| native("Mifare sector is outside tag data"))?
                        .copy_from_slice(&parameter[..16]);
                }
            }
        }
        Ok(ServiceReply::default())
    }
}
fn index_to_npad(index: u32) -> Result<u32, ServiceFault> {
    Ok(match index {
        0..=7 => index,
        8 => 32,
        9 => 16,
        _ => return Err(native("Npad player index is out of range")),
    })
}
fn word(value: u32) -> ServiceReply {
    wire::data(value.to_le_bytes())
}
fn finish(result: Result<ServiceReply, ServiceFault>) -> ServiceReply {
    result.unwrap_or_else(crate::fault_reply)
}

#[derive(Clone, Copy)]
enum Interface {
    Nfc(Permission),
    Nfp(Permission),
    Mifare,
    Empty,
}
struct Manager {
    owner: Arc<NfcState>,
    interface: Interface,
}
impl Service for Manager {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id == 0 && !matches!(self.interface, Interface::Empty))
            .then(CommandSpec::default)
    }
    fn dispatch(&self, _: &mut RequestContext<'_>) -> ServiceReply {
        let object: ServiceObject = match self.interface {
            Interface::Nfc(p) => Arc::new(NfcService::new(p)),
            Interface::Nfp(p) => Arc::new(NfpService::new(self.owner.clone(), p)),
            Interface::Mifare => Arc::new(MifareService::new(self.owner.clone())),
            Interface::Empty => unreachable!(),
        };
        wire::object(object)
    }
}
pub fn hle_factories(owner: Arc<NfcState>) -> Vec<(ServiceName, SmServiceFactory)> {
    [
        ("nfc:am", Interface::Empty),
        ("nfc:user", Interface::Nfc(Permission::User)),
        ("nfc:sys", Interface::Nfc(Permission::System)),
        ("nfp:dbg", Interface::Nfp(Permission::Debug)),
        ("nfp:user", Interface::Nfp(Permission::User)),
        ("nfp:sys", Interface::Nfp(Permission::System)),
        ("nfc:mf:u", Interface::Mifare),
    ]
    .into_iter()
    .map(|(name, interface)| {
        let owner = owner.clone();
        let factory: SmServiceFactory = Arc::new(move |_| {
            Ok(HostedService {
                object: Arc::new(Manager {
                    owner: owner.clone(),
                    interface,
                }),
                server: None,
            })
        });
        (ServiceName::decode(name.as_bytes()).unwrap(), factory)
    })
    .collect()
}
