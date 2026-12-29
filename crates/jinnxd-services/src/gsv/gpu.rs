//! The GPU session (gsv command 497): graphics devices, server address
//! spaces and the events of the kernel-user worker session it hands out.
//!
//! The GPU session owns a range of event ids. A worker operation names one of
//! them and signals its event when the operation completes.
use super::{
    GsvError, Process,
    kuser::KUserWorker,
    protocol::{self, CreateGraphicsDevice, Request, Word},
    tipc,
};
use crate::{
    application::wire,
    guest_event::{self, GuestEvent},
    nv::NvDriver,
};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use std::sync::{Arc, Mutex, OnceLock};

/// Event ids run from 0 to this count minus one; nn::gpu uses at most 64.
const EVENT_IDS: u32 = 32;

/// What a GPU session and its worker share: the application process and
/// the session's events.
pub(super) struct GpuClient {
    pub(super) nv: Arc<NvDriver>,
    pub(super) process: Process,
    pub(super) events: Events,
}

/// A session's events by id below `EVENT_IDS`, each made unsignalled at its
/// first use.
#[derive(Default)]
pub(super) struct Events([OnceLock<GuestEvent>; EVENT_IDS as usize]);

impl Events {
    /// The event for `id`.
    pub(super) fn get(&self, c: &RequestContext<'_>, id: u32) -> Result<&GuestEvent, ServiceFault> {
        let slot = self
            .0
            .get(id as usize)
            .ok_or(GsvError::InvalidEventId(id))?;
        if let Some(event) = slot.get() {
            return Ok(event);
        }
        let wake = crate::receiving_host(c.host)?.scheduler_wake();
        Ok(slot.get_or_init(|| GuestEvent::new(&wake)))
    }

    /// The handle of the event for `id` in the receiving server's table.
    pub(super) fn handle(&self, c: &RequestContext<'_>, id: u32) -> Result<u32, ServiceFault> {
        self.get(c, id)?.handle(crate::receiving_host(c.host)?)
    }

    /// Closes the handles of the events handed out.
    pub(super) fn close(&self) -> Result<(), ServiceFault> {
        let made = self
            .0
            .iter()
            .enumerate()
            .filter_map(|(id, slot)| slot.get().map(|event| (id, event)));
        guest_event::close_all("ServiceGsv", made)
    }
}

/// The GPU address range a server address space's user partition reports,
/// the range the graphics driver reserves fixed GPU addresses in and the
/// worker maps into, as inclusive bounds.
pub(super) const USER_PARTITION: (u64, u64) = (0x800_0000, 0xc0_0000_0000 - 1);
/// The empty partition: the minimum above the maximum.
const EMPTY_PARTITION: (u64, u64) = (u64::MAX, 0);

pub(super) struct GpuSession {
    client: Arc<GpuClient>,
    /// The session's one worker, which command 22 returns.
    worker: Arc<KUserWorker>,
    /// Graphics devices created so far; device ids run from 1.
    devices: Mutex<u8>,
}

/// The kind command 203 reports with its range.
const VA_RANGE_KIND: u64 = 1;

fn partition_bytes((min, max): (u64, u64)) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&min.to_le_bytes());
    bytes[8..].copy_from_slice(&max.to_le_bytes());
    bytes
}

fn partition(bounds: (u64, u64)) -> ServiceReply {
    wire::data(partition_bytes(bounds))
}

impl GpuSession {
    pub(super) fn new(nv: Arc<NvDriver>, process: Process) -> Self {
        let client = Arc::new(GpuClient {
            nv,
            process,
            events: Events::default(),
        });
        Self {
            worker: Arc::new(KUserWorker::new(client.clone())),
            client,
            devices: Mutex::new(0),
        }
    }

    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            // `GetEventIdRange`: the first and last event id.
            11 => {
                let mut reply = [0; 8];
                reply[4..].copy_from_slice(&(EVENT_IDS - 1).to_le_bytes());
                wire::data(reply)
            }
            // `CreateEvent`.
            12 => {
                let Word(id) = protocol::decode(c)?;
                wire::copy_handle(self.client.events.handle(c, id)?)
            }
            // `RequestKUserWorkerSession`: the worker is ready at once, so
            // the event signals now.
            21 => {
                let Word(id) = protocol::decode(c)?;
                self.client.events.get(c, id)?.signal();
                ServiceReply::default()
            }
            // `GetKUserWorkerSession`.
            22 => wire::object(self.worker.clone()),
            // `CreateGraphicsDevice {u64 name, u64 flags, u64 debug label}`:
            // the reply's first byte is the new device's id, which later
            // driver calls name. Id 0 is not valid.
            41 => {
                let request: CreateGraphicsDevice = protocol::decode(c)?;
                let mut devices = self.devices.lock().unwrap();
                *devices = devices.checked_add(1).ok_or(GsvError::IdsExhausted)?;
                let id = *devices;
                stub!(
                    "CreateGraphicsDevice",
                    "name" = format!("{:#x}", request.name),
                    "flags" = format!("{:#x}", request.flags),
                    "id" = id,
                );
                wire::data(u32::from(id).to_le_bytes())
            }
            // `CreateGpuAddressSpace {u32 kind}`: a new server address
            // space's id, which 201, 202, worker mappings, supervisor command
            // 434 and the NV driver's `InitializeEx` name.
            33 => {
                let Word(kind) = protocol::decode(c)?;
                let Process { id: owner, memory } = &self.client.process;
                let id = self
                    .client
                    .nv
                    .create_server_space(*owner, memory)
                    .ok_or(GsvError::IdsExhausted)?;
                stub!("CreateGpuAddressSpace", "kind" = kind, "id" = id,);
                wire::data(id.to_le_bytes())
            }
            // `GetUserPartition {u32 id}`: the partition's minimum and maximum.
            201 => partition(USER_PARTITION),
            // `GetGsvPartition {u32 id}`: the server maps nothing for the
            // application, so its partition is empty.
            202 => partition(EMPTY_PARTITION),
            // `GetVaRange {u32 id}`: `{u64 kind, u64 minimum, u64 maximum}`.
            // nn::gpu requires a kind below 5 and reads kind 0 as an empty
            // range; the meaning of the others is undocumented. The reply is
            // the user partition with kind 1, the kind the reference
            // implementations report.
            203 => {
                let mut reply = Vec::with_capacity(24);
                reply.extend(VA_RANGE_KIND.to_le_bytes());
                reply.extend(partition_bytes(USER_PARTITION));
                wire::data(reply)
            }
            _ => unreachable!(),
        })
    }
}

impl Service for GpuSession {
    fn command(&self, protocol: Protocol, id: u32) -> Option<CommandSpec> {
        match id {
            11 | 22 => tipc(protocol, 0, 0),
            12 | 21 | 33 | 201..=203 => tipc(protocol, Word::SIZE, 0),
            41 => tipc(protocol, CreateGraphicsDevice::SIZE, 0),
            _ => None,
        }
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
    /// The worker shares the events but only signals them, so every handle
    /// was made here.
    fn close(&self) -> Result<(), ServiceFault> {
        self.client.events.close()
    }
}
