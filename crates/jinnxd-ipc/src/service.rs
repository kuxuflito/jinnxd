use crate::{
    BufferArgument, BufferRange, CmifAlignment, CmifReply, CmifRequest, DomainHeader,
    DomainRequest, Message, ReceiveEntry, ReplyHandles, ReplyPointer, TipcReply, WireError,
    prepare_buffers, prepare_hle_receive,
    result::{hipc, sf},
    write_cmif_reply, write_hle_domain_close_reply, write_tipc_reply,
};
use std::{
    any::Any,
    sync::{Arc, Mutex},
};

mod domain;
mod session;
mod unsupported;
pub use domain::DomainPool;
use domain::SessionObject;
pub use unsupported::{CapturedDescriptor, UnsupportedRequest};

pub type ServiceObject = Arc<dyn Service>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    Cmif,
    Tipc,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceProfile {
    Horizon,
    Hle,
}

/// Concrete services describe only their wire contract and implement native
/// handlers. Mutable service state uses locks owned by that service.
pub trait Service: Any + Send + Sync {
    /// Concrete interface identity for failure diagnostics, including domain children.
    fn diagnostic_name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec>;
    fn dispatch(&self, context: &mut RequestContext<'_>) -> ServiceReply;
    /// Called after dispatch publishes a newly created child session or domain object.
    /// Control clones and CopyFromCurrentDomain retain an existing object and skip this.
    fn child_created(&self) {}
    /// An explicit close disposes the object even when a clone remains.
    fn close(&self) -> Result<(), ServiceFault> {
        Ok(())
    }
    fn destroy_at_exit(&self) -> Result<(), ServiceFault> {
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub struct CommandSpec {
    /// None retains HLE's handler-managed marshalling and validation.
    pub input_size: Option<usize>,
    pub send_pid: bool,
    pub copy_handles: usize,
    pub move_handles: usize,
    pub input_objects: usize,
    pub output_objects: usize,
    pub buffers: Vec<BufferArgument>,
}

impl CommandSpec {
    fn prepare(
        &self,
        message: &Message<'_>,
        input_data_len: usize,
        pointer_buffer: BufferRange,
        protocol: Protocol,
        domain: bool,
        input_objects: usize,
    ) -> Result<crate::PreparedBuffers, u32> {
        let is_domain = domain;
        Ok(if let Some(input_size) = self.input_size {
            let valid = message.pid().is_some() == self.send_pid
                && message.copy_handles().len() == self.copy_handles
                && message.move_handles().len() == self.move_handles
                && input_data_len >= input_size;
            let expected_send = self
                .buffers
                .iter()
                .filter(|arg| {
                    arg.input && !matches!(arg.transport, crate::BufferTransport::Pointer { .. })
                })
                .count();
            let expected_receive = self
                .buffers
                .iter()
                .filter(|arg| {
                    !arg.input && !matches!(arg.transport, crate::BufferTransport::Pointer { .. })
                })
                .count();
            let expected_pointers = self
                .buffers
                .iter()
                .filter(|arg| {
                    arg.input && !matches!(arg.transport, crate::BufferTransport::MapAlias { .. })
                })
                .count();
            if !valid
                || message.buffers(crate::BufferKind::Send).len() != expected_send
                || message.buffers(crate::BufferKind::Receive).len() != expected_receive
                || message.pointers().len() != expected_pointers
                || message.buffers(crate::BufferKind::Exchange).len() != 0
            {
                return Err(hipc::INVALID_CMIF_REQUEST);
            }
            // The size table follows the headers, input arguments and 16 bytes
            // of raw padding. Domain object IDs are part of the input extent.
            let size_start = input_size
                + if protocol == Protocol::Tipc {
                    0
                } else {
                    (if is_domain { 16 + input_objects * 4 } else { 0 }) + 32
                };
            let variable_pointers = self
                .buffers
                .iter()
                .filter(|argument| {
                    !argument.input
                        && matches!(
                            argument.transport,
                            crate::BufferTransport::Pointer { fixed_size: None }
                                | crate::BufferTransport::Auto {
                                    fixed_size: None,
                                    ..
                                }
                        )
                })
                .count();
            if message.raw_data().len() < (size_start + variable_pointers * 2).next_multiple_of(4) {
                return Err(hipc::INVALID_CMIF_REQUEST);
            }
            let sizes: Vec<_> = message
                .raw_data()
                .get(size_start..)
                .unwrap_or_default()
                .chunks_exact(2)
                .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
                .collect();
            prepare_buffers(message, &self.buffers, pointer_buffer, &sizes)?
        } else {
            crate::PreparedBuffers {
                ranges: Vec::new(),
                reply_pointers: Vec::new(),
            }
        })
    }
}

/// Implemented by the kernel/runtime adapter. Addresses and handles refer to
/// the receiving service process after kernel transfer. Session publication
/// occurs before reply transmission; it is not a reply transaction.
pub trait ServiceHost {
    /// Returns the concrete native receiver when a handler needs its kernel
    /// objects. IPC remains independent of the kernel's handle and memory types.
    fn native_host(&self) -> Option<&dyn Any> {
        None
    }
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32>;
    fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32>;
    fn export_session(
        &mut self,
        session: ServiceSession,
        kind: SessionExport,
    ) -> Result<u32, ServiceFault>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionExport {
    Object,
    Clone,
}

/// Publication authority is supplied only by a receiving HLE session.
pub struct HlePublication {
    domain: Option<Arc<domain::Domain>>,
    pointer_buffer: BufferRange,
    domain_pool: DomainPool,
    ignore_missing: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishedObject {
    Session(u32),
    Domain(u32),
}

pub struct RequestContext<'a> {
    pub protocol: Protocol,
    pub command_id: u32,
    pub data: &'a [u8],
    pub message: &'a Message<'a>,
    pub objects: Vec<Option<ServiceObject>>,
    pub buffers: Vec<BufferRange>,
    pub receive_buffers: Vec<BufferRange>,
    pub host: &'a mut dyn ServiceHost,
    pub publication: Option<HlePublication>,
}
impl RequestContext<'_> {
    /// Publishes the object when the handler makes it, before later handler work.
    /// A token has no cleanup; the receiving table retains the published object.
    pub fn publish_hle_object(
        &mut self,
        object: ServiceObject,
    ) -> Result<PublishedObject, ServiceFault> {
        let publisher = self
            .publication
            .as_ref()
            .ok_or(ServiceFault::ObjectPublicationUnavailable)?;
        let token = if let Some(domain) = &publisher.domain {
            let id = domain.reserve(1).map_err(ServiceFault::Host)?[0];
            domain.register(id, SessionObject::Object(object.clone()));
            object.child_created();
            PublishedObject::Domain(id)
        } else {
            PublishedObject::Session(self.export_session(object)?)
        };
        Ok(token)
    }
    /// Serves `object` on a new session of its own and returns the client
    /// handle for the reply, also when the request came through a domain.
    /// Interfaces that return a raw session handle, rather than an object of
    /// the caller's domain, publish with this.
    pub fn export_session(&mut self, object: ServiceObject) -> Result<u32, ServiceFault> {
        let publisher = self
            .publication
            .as_ref()
            .ok_or(ServiceFault::ObjectPublicationUnavailable)?;
        let mut session = ServiceSession::new(
            object.clone(),
            ServiceProfile::Hle,
            publisher.pointer_buffer,
            publisher.domain_pool.clone(),
        );
        session.ignore_missing = publisher.ignore_missing;
        let handle = self.host.export_session(session, SessionExport::Object)?;
        object.child_created();
        Ok(handle)
    }
    /// Validates the descriptor before a handler changes its size or
    /// writes output. A nonnull receive alias suppresses HLE response pointers.
    pub fn require_hle_reply_pointer(&self, index: usize) -> Result<(), ServiceFault> {
        if index < self.receive_buffers.len()
            && !self
                .message
                .buffers(crate::BufferKind::Receive)
                .any(|buffer| buffer.address != 0)
        {
            Ok(())
        } else {
            Err(ServiceFault::MissingReplyPointer(index))
        }
    }
    pub fn input_buffer(&self, index: usize) -> BufferRange {
        if let Some(pointer) = self
            .message
            .pointers()
            .nth(index)
            .filter(|pointer| pointer.address != 0)
        {
            return BufferRange {
                address: pointer.address,
                size: u64::from(pointer.size),
            };
        }
        self.message
            .buffers(crate::BufferKind::Send)
            .nth(index)
            .map(|buffer| BufferRange {
                address: buffer.address,
                size: buffer.size,
            })
            .unwrap_or(BufferRange {
                address: 0,
                size: 0,
            })
    }
    pub fn output_buffer(&self, index: usize) -> BufferRange {
        if let Some(range) = self
            .receive_buffers
            .get(index)
            .filter(|range| range.address != 0)
        {
            return *range;
        }
        self.message
            .buffers(crate::BufferKind::Receive)
            .nth(index)
            .map(|buffer| BufferRange {
                address: buffer.address,
                size: buffer.size,
            })
            .unwrap_or(BufferRange {
                address: 0,
                size: 0,
            })
    }
    pub fn read_buffer(&mut self, index: usize, offset: u64, output: &mut [u8]) -> Result<(), u32> {
        let range = *self.buffers.get(index).ok_or(hipc::INVALID_CMIF_REQUEST)?;
        self.host
            .read(range.subrange(offset, output.len())?, output)
    }
    pub fn u32(&self, offset: usize) -> Result<u32, u32> {
        let bytes = self
            .data
            .get(offset..offset.checked_add(4).ok_or(sf::INVALID_HEADER_SIZE)?)
            .ok_or(sf::INVALID_HEADER_SIZE)?;
        Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
    }
}

#[derive(Default)]
pub struct ServiceReply {
    pub result: u32,
    /// Source host exceptions bypass guest result serialization.
    pub fault: Option<ServiceFault>,
    pub data: Vec<u8>,
    pub copy_handles: Vec<u32>,
    pub move_handles: Vec<u32>,
    pub objects: Vec<Option<ServiceObject>>,
    /// HLE IDs already published by the handler, before automatic objects.
    pub published_domain_objects: Vec<u32>,
    /// Explicit HLE handler changes to an existing response pointer descriptor.
    pub pointer_sizes: Vec<(usize, u16)>,
}
impl ServiceReply {
    pub fn error(result: u32) -> Self {
        Self {
            result,
            ..Self::default()
        }
    }
}

pub struct ServiceSession {
    object: Arc<Mutex<SessionObject>>,
    pub profile: ServiceProfile,
    pub pointer_buffer: BufferRange,
    pub ignore_missing: bool,
    pub domain_pool: DomainPool,
    closed: bool,
}
impl Clone for ServiceSession {
    fn clone(&self) -> Self {
        Self {
            object: if self.profile == ServiceProfile::Hle {
                self.object.clone()
            } else {
                Arc::new(Mutex::new(self.object.lock().unwrap().clone()))
            },
            profile: self.profile,
            pointer_buffer: self.pointer_buffer,
            ignore_missing: self.ignore_missing,
            domain_pool: self.domain_pool.clone(),
            closed: self.closed,
        }
    }
}
#[expect(
    clippy::large_enum_variant,
    reason = "dispatch returns the reply on the stack; boxing it would allocate on every successful request"
)]
pub enum DispatchOutcome {
    Reply(ServiceResponse),
    Closed,
    ContextChanged(u32),
    /// HLE throws on unsupported commands unless ignore-missing is enabled.
    Unsupported {
        protocol: Protocol,
        command_id: u32,
        request: Box<UnsupportedRequest>,
    },
    /// Horizon rejects framing/metadata before preparing a command reply.
    Rejected(u32),
    Fault(ServiceFault),
}
#[derive(Debug)]
pub enum ServiceFault {
    Sm(crate::sm::SmHostFault),
    Host(u32),
    Native(Box<dyn std::error::Error + Send + Sync>),
    NestedDomainDispatch,
    MissingDomainTarget(u32),
    InvalidDomainCommand(u8),
    MalformedReceiveList,
    MissingReplyPointer(usize),
    ObjectPublicationUnavailable,
}
pub struct ServiceResponse {
    pub profile: ServiceProfile,
    pub protocol: Protocol,
    pub command_type: u16,
    pub reply: ServiceReply,
    pub domain_objects: Option<Vec<u32>>,
    pub pointers: Vec<ReplyPointer>,
    pub domain_close: bool,
    pub raw_reply: Option<Vec<u8>>,
    pub raw_domain_header: Option<[u8; 16]>,
    pub auto_receive: Option<ReceiveEntry>,
}
impl ServiceResponse {
    fn preserve_domain_header(mut self, message: &Message<'_>) -> Self {
        if self.domain_objects.is_some() {
            let handles = self.reply.copy_handles.len() + self.reply.move_handles.len();
            let raw_start =
                if handles == 0 { 8 } else { 12 + handles * 4 } + self.pointers.len() * 8;
            let offset = raw_start.next_multiple_of(16);
            let mut header = [0; 16];
            if let Some(bytes) = message.wire_bytes().get(offset..offset + 16) {
                header.copy_from_slice(bytes);
            }
            self.raw_domain_header = Some(header);
        }
        self
    }
    pub fn encode(&self, output: &mut [u8], command_address: u64) -> Result<usize, WireError> {
        if let Some(bytes) = &self.raw_reply {
            if output.len() < bytes.len() {
                return Err(WireError::OutputTooSmall {
                    required: bytes.len(),
                    available: output.len(),
                });
            }
            output[..bytes.len()].copy_from_slice(bytes);
            return Ok(bytes.len());
        }
        if self.domain_close {
            return write_hle_domain_close_reply(
                output,
                command_address,
                &self.pointers,
                self.auto_receive,
            );
        }
        let handles = ReplyHandles {
            copy: &self.reply.copy_handles,
            move_: &self.reply.move_handles,
        };
        match self.protocol {
            Protocol::Cmif => {
                let command_address = if self.profile == ServiceProfile::Horizon {
                    0
                } else {
                    command_address
                };
                let length = write_cmif_reply(
                    output,
                    command_address,
                    &CmifReply {
                        result: self.reply.result,
                        version: 0,
                        token: 0,
                        data: &self.reply.data,
                        objects: self.domain_objects.as_deref(),
                        handles,
                        pointers: &self.pointers,
                        auto_receive: self.auto_receive,
                    },
                )?;
                if let Some(header) = self.raw_domain_header {
                    let handles = self.reply.copy_handles.len() + self.reply.move_handles.len();
                    let raw_start =
                        if handles == 0 { 8 } else { 12 + handles * 4 } + self.pointers.len() * 8;
                    let offset = raw_start.next_multiple_of(16);
                    output[offset..offset + 16].copy_from_slice(&header);
                }
                Ok(length)
            }
            Protocol::Tipc => write_tipc_reply(
                output,
                &TipcReply {
                    command_type: self.command_type,
                    result: self.reply.result,
                    data: &self.reply.data,
                    handles,
                    auto_receive: self.auto_receive,
                },
            ),
        }
    }
}
