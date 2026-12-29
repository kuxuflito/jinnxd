//! SDK Friends owns its completion event and shares the emulator's account store.
use super::{AccountStore, UserId, empty::EmptyService, wire};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{WritableEvent, event_pair, service_host::HostedServer};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, Weak},
};
#[path = "friends_contracts.rs"]
mod contracts;
#[path = "friends_stubs.rs"]
mod stubs;
struct SystemEvent {
    host: Weak<HostedServer>,
    writable: WritableEvent,
    read_handle: u32,
    write_handle: u32,
}
impl SystemEvent {
    fn new(host: &HostedServer) -> Result<Self, ServiceFault> {
        let (readable, writable) = event_pair(&host.scheduler_wake());
        // Insert the writable endpoint first and roll it back if the second insert fails.
        let write_handle = host
            .export_writable_event(&writable)
            .map_err(|_| wire::native("service handle table is full"))?;
        let read_handle = match host.export_readable_event(&readable) {
            Ok(handle) => handle,
            Err(_) => {
                drop(host.close_handle(write_handle));
                return Err(wire::native("service handle table is full"));
            }
        };
        Ok(Self {
            host: host.downgrade(),
            writable,
            read_handle,
            write_handle,
        })
    }
    fn close(&self) {
        if let Some(host) = self.host.upgrade() {
            drop(host.close_handle(self.read_handle));
            drop(host.close_handle(self.write_handle));
        }
    }
    fn reply(&self) -> ServiceReply {
        ServiceReply {
            copy_handles: vec![self.read_handle],
            ..ServiceReply::default()
        }
    }
}
fn key_index(mut next: impl FnMut() -> Result<u32, ServiceFault>) -> Result<u8, ServiceFault> {
    loop {
        let value = next()?;
        if value != 0x7fff_ffff {
            return Ok((value & 7) as u8);
        }
    }
}
pub struct FriendsService {
    accounts: Arc<AccountStore>,
    completion: Mutex<Option<SystemEvent>>,
}
impl FriendsService {
    /// Account-only construction for the direct account consumer; SDK creators use for_sdk.
    pub fn new(accounts: Arc<AccountStore>) -> Self {
        Self {
            accounts,
            completion: Mutex::new(None),
        }
    }
    pub fn for_sdk(accounts: Arc<AccountStore>, host: &HostedServer) -> Result<Self, ServiceFault> {
        let event = SystemEvent::new(host)?;
        event.writable.signal();
        Ok(Self {
            accounts,
            completion: Mutex::new(Some(event)),
        })
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        let contract = contracts::contract(c.command_id).unwrap();
        let mut regions = Vec::new();
        let mut result = (|| {
            // Acquire all argument buffers before invoking the handler.
            for (index, range) in c.buffers.clone().into_iter().enumerate() {
                i32::try_from(range.size).map_err(|e| ServiceFault::Native(Box::new(e)))?;
                regions.push(
                    crate::receiving_host(c.host)?
                        .acquire_writable_region(range.address, range.size as usize)?,
                );
                if contract
                    .fixed
                    .iter()
                    .any(|(i, n)| *i == index && range.size < *n as u64)
                {
                    return Err(wire::native("Friends struct buffer too short"));
                }
            }
            stubs::log_stub(c, &regions);
            let invalid = match c.command_id {
                10100 | 10101 | 10700 => UserId::from_bytes(wire::input(c, 8)?).is_null(),
                10600 | 10601 => UserId::from_bytes(wire::input(c, 0)?).is_null(),
                _ => false,
            };
            if matches!(c.command_id, 10600 | 10601) && !invalid {
                self.accounts
                    .set_online(
                        UserId::from_bytes(wire::input(c, 0)?),
                        c.command_id == 10600,
                    )
                    .map_err(|e| ServiceFault::Native(Box::new(e)))?;
            }
            if c.command_id == 0 {
                return self
                    .completion
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map(SystemEvent::reply)
                    .ok_or_else(|| wire::native("Friends completion event missing"));
            }
            for (index, size) in &contract.fixed {
                if contract.buffers[*index].input {
                    continue;
                }
                let mut output = vec![0; *size];
                if c.command_id == 10700 && !invalid {
                    let mut random = [0; 16];
                    getrandom::getrandom(&mut random)
                        .map_err(|e| ServiceFault::Native(Box::new(std::io::Error::other(e))))?;
                    output[..2].copy_from_slice(&0x101u16.to_le_bytes());
                    output[2] = key_index(|| {
                        let mut bytes = [0; 4];
                        getrandom::getrandom(&mut bytes).map_err(|e| {
                            ServiceFault::Native(Box::new(std::io::Error::other(e)))
                        })?;
                        Ok(u32::from_le_bytes(bytes) >> 1)
                    })?;
                    output[4] = u8::from(wire::input::<1>(c, 0)?[0] != 0);
                    // The UUID uses little-endian encoding for its first three fields.
                    random[7] = (random[7] & 0x0f) | 0x40;
                    random[8] = (random[8] & 0x3f) | 0x80;
                    output[16..32].copy_from_slice(&random[..16]);
                }
                regions[*index].write(0, &output)?;
            }
            let mut reply = wire::data(vec![0; contract.output]);
            if matches!(c.command_id, 10120 | 10420) {
                reply.data[0] = 1;
            }
            if invalid {
                reply.result = 0x479;
            }
            Ok(reply)
        })();
        // Commit writable arguments in reverse order even when preparation or
        // the handler fails.
        for (index, region) in regions.into_iter().enumerate().rev() {
            if !contract.buffers[index].input
                && let Err(error) = region.commit()
            {
                // Continue committing after an error; a later commit failure
                // replaces any preceding failure.
                result = Err(error);
            }
        }
        result
    }
}
impl Service for FriendsService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif)
            .then(|| contracts::contract(id).map(|c| c.spec()))
            .flatten()
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        if let Some(event) = self.completion.lock().unwrap().take() {
            event.close();
        }
        Ok(())
    }
}
#[derive(Default)]
struct Queue {
    notifications: VecDeque<[u8; 16]>,
    request: bool,
    update: bool,
}
struct NotificationState {
    user: UserId,
    permission: u32,
    queue: Mutex<Queue>,
    event: SystemEvent,
}
impl NotificationState {
    fn update(queue: &mut Queue) {
        if !queue.update {
            let mut update = queue.notifications.pop_front().unwrap_or_default();
            update[..4].copy_from_slice(&1u32.to_le_bytes());
            queue.update = true;
            if queue.request {
                let mut request = queue.notifications.pop_front().unwrap_or_default();
                request[..4].copy_from_slice(&0x65u32.to_le_bytes());
                queue.notifications.push_front(request);
            }
            queue.notifications.push_front(update);
        }
    }
    fn signal(&self, target: UserId, request: bool) {
        if self.user != target || (request && self.permission & 2 == 0) {
            return;
        }
        let mut queue = self.queue.lock().unwrap();
        if request {
            if !queue.request {
                if queue.notifications.len() == 100 {
                    Self::update(&mut queue);
                }
                let mut notification = [0; 16];
                notification[..4].copy_from_slice(&0x65u32.to_le_bytes());
                queue.notifications.push_back(notification);
                queue.request = true;
            }
        } else {
            Self::update(&mut queue);
        }
        self.event.writable.signal();
    }
}
pub struct NotificationHub {
    registry: Mutex<[Option<Arc<NotificationState>>; 32]>,
}
impl Default for NotificationHub {
    fn default() -> Self {
        Self {
            registry: Mutex::new(std::array::from_fn(|_| None)),
        }
    }
}
impl NotificationHub {
    fn register(&self, state: Arc<NotificationState>) {
        if let Some(entry) = self
            .registry
            .lock()
            .unwrap()
            .iter_mut()
            .find(|e| e.is_none())
        {
            *entry = Some(state);
        }
    }
    fn unregister(&self, state: &Arc<NotificationState>) {
        if let Some(entry) = self
            .registry
            .lock()
            .unwrap()
            .iter_mut()
            .find(|e| e.as_ref().is_some_and(|e| Arc::ptr_eq(e, state)))
        {
            *entry = None;
        }
    }
    pub fn signal_friend_list_update(&self, id: UserId) {
        for state in self.registry.lock().unwrap().clone().into_iter().flatten() {
            state.signal(id, false);
        }
    }
    pub fn signal_new_friend_request(&self, id: UserId) {
        for state in self.registry.lock().unwrap().clone().into_iter().flatten() {
            state.signal(id, true);
        }
    }
}
struct NotificationService {
    hub: Arc<NotificationHub>,
    state: Arc<NotificationState>,
}
impl Service for NotificationService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 2).then(|| CommandSpec {
            input_size: Some(0),
            ..CommandSpec::default()
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        if c.command_id == 0 {
            return self.state.event.reply();
        }
        let mut queue = self.state.queue.lock().unwrap();
        if c.command_id == 1 {
            *queue = Queue::default();
            ServiceReply::default()
        } else if let Some(info) = queue.notifications.pop_front() {
            match u32::from_le_bytes(info[..4].try_into().unwrap()) {
                1 => queue.update = false,
                0x65 => queue.request = false,
                _ => {}
            }
            wire::data(info)
        } else {
            let mut reply = wire::data([0; 16]);
            reply.result = 0x1e79;
            reply
        }
    }
    fn close(&self) -> Result<(), jinnxd_ipc::ServiceFault> {
        self.hub.unregister(&self.state);
        Ok(())
    }
}
pub struct FriendsCreator {
    accounts: Arc<AccountStore>,
    hub: Arc<NotificationHub>,
    permission: u32,
}
impl FriendsCreator {
    pub fn new(accounts: Arc<AccountStore>, hub: Arc<NotificationHub>, permission: u32) -> Self {
        Self {
            accounts,
            hub,
            permission,
        }
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            0 => wire::object(Arc::new(FriendsService::for_sdk(
                self.accounts.clone(),
                crate::receiving_host(c.host)?,
            )?)),
            1 => {
                let user = UserId::from_bytes(wire::input(c, 0)?);
                if user.is_null() {
                    return Ok(ServiceReply::error(0x479));
                }
                let state = Arc::new(NotificationState {
                    user,
                    permission: self.permission,
                    queue: Mutex::new(Queue::default()),
                    event: SystemEvent::new(crate::receiving_host(c.host)?)?,
                });
                self.hub.register(state.clone());
                wire::object(Arc::new(NotificationService {
                    hub: self.hub.clone(),
                    state,
                }))
            }
            2 => wire::object(Arc::new(EmptyService)),
            _ => unreachable!(),
        })
    }
}
impl Service for FriendsCreator {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && id <= 2).then(|| CommandSpec {
            input_size: Some(if id == 1 { 16 } else { 0 }),
            output_objects: 1,
            ..CommandSpec::default()
        })
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::{
        UserId,
        tests::{Directory, Host, call, session},
    };
    #[test]
    fn friends_online_updates_persisted_account_profile() {
        let root = Directory::new();
        let store = Arc::new(AccountStore::open(&root.0, None).unwrap());
        let mut friends = session(Arc::new(FriendsService::new(store.clone())));
        let mut host = Host::default();
        assert_eq!(call(&mut friends, &mut host, 10600, &[0; 16]).result, 0x479);
        let mut id = [0; 16];
        id[0] = 1;
        assert_eq!(call(&mut friends, &mut host, 10600, &id).result, 0);
        assert!(
            store
                .profile(UserId::DEFAULT)
                .unwrap()
                .lock()
                .unwrap()
                .online
        );
        call(&mut friends, &mut host, 10601, &id);
        assert!(
            !store
                .profile(UserId::DEFAULT)
                .unwrap()
                .lock()
                .unwrap()
                .online
        );
        assert_eq!(call(&mut friends, &mut host, 10120, &[0; 16]).data, [1]);
    }
    #[test]
    fn friends_index_rejects_excluded_i32_endpoint_before_masking() {
        let mut values = [0x7fff_ffffu32, 9].into_iter();
        assert_eq!(key_index(|| Ok(values.next().unwrap())).unwrap(), 1);
        assert!(values.next().is_none());
        assert_eq!(key_index(|| Ok(0x7fff_fffe)).unwrap(), 6);
        assert_eq!(key_index(|| Ok(0)).unwrap(), 0);
    }
}
