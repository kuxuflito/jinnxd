use crate::{
    CommandSpec, Protocol, RequestContext, Service, ServiceReply,
    result::{sf, sm},
};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ServiceName(pub [u8; 8]);
impl ServiceName {
    /// The active HLE SM discards non-printable bytes even inside a name.
    pub fn decode(bytes: &[u8]) -> Result<Self, u32> {
        let mut name = [0; 8];
        let mut length = 0;
        for byte in bytes
            .iter()
            .take(8)
            .filter(|byte| (0x20..0x7f).contains(*byte))
        {
            name[length] = *byte;
            length += 1;
        }
        if length == 0 {
            Err(sm::INVALID_NAME)
        } else {
            Ok(Self(name))
        }
    }
}

/// Owns retained registered ports. Registration has no limit and no
/// owner/access-control policy. The runtime wakes registration waiters when
/// `generation` changes.
pub struct ServiceRegistry<P> {
    services: BTreeMap<ServiceName, P>,
    generation: u64,
}
impl<P> Default for ServiceRegistry<P> {
    fn default() -> Self {
        Self::new()
    }
}
impl<P> ServiceRegistry<P> {
    pub fn new() -> Self {
        Self {
            services: BTreeMap::new(),
            generation: 0,
        }
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn get(&self, name: ServiceName) -> Option<&P> {
        self.services.get(&name)
    }
    /// Create runs only after duplicate validation. The caller owns the order of
    /// registration and the outgoing server-port handle allocation.
    pub fn register(
        &mut self,
        name: ServiceName,
        create: impl FnOnce() -> Result<P, u32>,
    ) -> Result<(), u32> {
        if self.services.contains_key(&name) {
            return Err(sm::ALREADY_REGISTERED);
        }
        let port = create()?;
        self.services.insert(name, port);
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }
    pub fn unregister(&mut self, name: ServiceName) -> Result<(), u32> {
        self.services
            .remove(&name)
            .map(|_| ())
            .ok_or(sm::NOT_REGISTERED)
    }
}

/// The kernel adapter binds this contract to retained ports and its receiving
/// process handle table. The runtime resolves missing registrations through its
/// built-in service factories and existing ignore-missing policy.
pub trait SmBackend: Send {
    fn get_service(
        &mut self,
        name: ServiceName,
        context: &mut RequestContext<'_>,
    ) -> Result<u32, SmBackendError>;
    fn register_service(
        &mut self,
        name: ServiceName,
        max_sessions: i32,
        is_light: bool,
    ) -> Result<u32, SmBackendError>;
    fn unregister_service(&mut self, name: ServiceName) -> Result<(), SmBackendError>;
    fn destroy_at_exit(&mut self) -> Result<(), crate::ServiceFault> {
        Ok(())
    }
}

#[derive(Debug)]
pub enum SmHostFault {
    MissingService(ServiceName),
    Kernel(u32),
    MissingHost,
    Native(Box<dyn std::error::Error + Send + Sync>),
}
#[derive(Debug)]
pub enum SmBackendError {
    Result(u32),
    HostFault(SmHostFault),
}
pub struct SmUserService<B> {
    backend: Arc<Mutex<B>>,
    initialized: Mutex<bool>,
}
impl<B> SmUserService<B> {
    pub fn new(backend: Arc<Mutex<B>>) -> Self {
        Self {
            backend,
            initialized: Mutex::new(false),
        }
    }
}
impl<B: SmBackend + 'static> Service for SmUserService<B> {
    fn destroy_at_exit(&self) -> Result<(), crate::ServiceFault> {
        self.backend.lock().unwrap().destroy_at_exit()
    }
    fn command(&self, _protocol: Protocol, id: u32) -> Option<CommandSpec> {
        (id <= 3).then(CommandSpec::default)
    }
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply {
        if context.command_id == 0 {
            *self.initialized.lock().unwrap() = true;
            return ServiceReply::default();
        }
        let mut reply = ServiceReply::default();
        if context.protocol == Protocol::Tipc && context.command_id == 1 {
            reply.move_handles.push(0);
        }
        if !*self.initialized.lock().unwrap() {
            if context.protocol == Protocol::Tipc && context.command_id == 2 {
                reply.move_handles.push(0);
            }
            reply.result = sm::INVALID_CLIENT;
            return reply;
        }
        let name = match ServiceName::decode(context.data) {
            Ok(name) => name,
            Err(result) => {
                reply.result = result;
                return reply;
            }
        };
        let mut backend = self.backend.lock().unwrap();
        let result = match context.command_id {
            1 => backend.get_service(name, context).map(Some),
            2 => {
                let first = match context.u32(8) {
                    Ok(value) => value,
                    Err(result) => {
                        reply.result = result;
                        return reply;
                    }
                };
                let second = match context.u32(12) {
                    Ok(value) => value,
                    Err(result) => {
                        reply.result = result;
                        return reply;
                    }
                };
                let (max_sessions, is_light) = if context.protocol == Protocol::Cmif {
                    (second as i32, first & 1 != 0)
                } else {
                    (first as i32, second & 1 != 0)
                };
                backend
                    .register_service(name, max_sessions, is_light)
                    .map(Some)
            }
            3 => {
                if context.data.len() < 16 {
                    reply.result = sf::INVALID_HEADER_SIZE;
                    return reply;
                }
                backend.unregister_service(name).map(|()| None)
            }
            _ => Err(SmBackendError::Result(sf::UNKNOWN_COMMAND)),
        };
        match result {
            Ok(Some(handle)) => reply.move_handles = vec![handle],
            Ok(None) => {}
            Err(SmBackendError::Result(result)) => reply.result = result,
            Err(SmBackendError::HostFault(fault)) => {
                reply.fault = Some(crate::ServiceFault::Sm(fault));
            }
        }
        reply
    }
}

/// The active `sm:m` interface has no implemented commands.
pub struct SmManagerService;
impl Service for SmManagerService {
    fn command(&self, _protocol: Protocol, _id: u32) -> Option<CommandSpec> {
        None
    }
    fn dispatch(&self, _context: &mut RequestContext<'_>) -> ServiceReply {
        ServiceReply::error(sf::UNKNOWN_COMMAND)
    }
}
