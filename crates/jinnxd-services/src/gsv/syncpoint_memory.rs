//! The syncpoint memory of gsv command 204, through which nn::syncpt reads
//! syncpoint values.
use super::{GsvError, protocol::AttachSyncpointMemory};
use crate::nv::NvDriver;
use jinnxd_ipc::{RequestContext, ServiceFault, ServiceReply};
use jinnxd_kernel::{
    KernelError, Permission, TransferMemory, WritableEvent, event_pair,
    service_host::{HostedEventHandler, HostedServer},
};
use std::sync::{
    Arc, Weak,
    atomic::{Ordering, fence},
};

/// The protocol version the header reports; nn::syncpt requires 1.
const VERSION: u32 = 1;
/// Offsets in the read-only memory: the header, the u64 value of each
/// syncpoint, the acknowledge summary word and the acknowledge bit words.
const VALUES: u64 = 0x40;
const ACKNOWLEDGE_SUMMARY: u64 = 0x1040;
const ACKNOWLEDGE_BITS: u64 = 0x1100;
/// Offsets in the writable memory: the request summary word and the request
/// bit words.
const REQUEST_SUMMARY: u64 = 0;
const REQUEST_BITS: u64 = 0x100;
/// The sizes nn::syncpt gives the two memories.
const WRITABLE_SIZE: u64 = 0x1000;
const READ_ONLY_SIZE: u64 = 0x2000;
/// The most syncpoints the values fit before the acknowledge summary.
const MAX_COUNT: u32 = ((ACKNOWLEDGE_SUMMARY - VALUES) / 8) as u32;
/// Bit words that cover `MAX_COUNT` syncpoints.
const MAX_BIT_WORDS: usize = MAX_COUNT.div_ceil(64) as usize;
/// The value of a syncpoint the GPU does not have, which nn::syncpt reports as
/// invalid.
const INVALID_VALUE: u64 = u64::MAX;

/// The two memories, which the request event's handler reads and writes.
struct Pages {
    writable: Arc<TransferMemory>,
    read_only: Arc<TransferMemory>,
    /// Syncpoints the header reports, at most `MAX_COUNT`.
    count: u32,
    acknowledge: WritableEvent,
    nv: Arc<NvDriver>,
}

impl Pages {
    fn read(memory: &TransferMemory, offset: u64) -> Result<u64, ServiceFault> {
        let mut bytes = [0; 8];
        memory.pages().read(offset, &mut bytes).map_err(fault)?;
        Ok(u64::from_le_bytes(bytes))
    }
    fn write(memory: &TransferMemory, offset: u64, value: &[u8]) -> Result<(), ServiceFault> {
        memory.write(offset, value).map_err(fault)
    }
    fn bit_words(&self) -> usize {
        self.count.div_ceil(64) as usize
    }

    /// Writes the header. The word at 0x04 is unconfirmed: nn::syncpt copies
    /// it but indexes values by id without it; it is 0, as the behaviour
    /// references write.
    fn write_header(&self) -> Result<(), ServiceFault> {
        let mut header = [0; 0x20];
        for (index, word) in [
            VERSION,
            0,
            self.count,
            VALUES as u32,
            REQUEST_SUMMARY as u32,
            ACKNOWLEDGE_SUMMARY as u32,
            REQUEST_BITS as u32,
            ACKNOWLEDGE_BITS as u32,
        ]
        .into_iter()
        .enumerate()
        {
            header[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        Self::write(&self.read_only, 0, &header)
    }

    /// Writes syncpoint `id`'s current value into its slot.
    fn publish(&self, id: u32) -> Result<(), ServiceFault> {
        let value = self
            .nv
            .runtime()
            .syncpoints()
            .value(id)
            .map_or(INVALID_VALUE, u64::from);
        Self::write(
            &self.read_only,
            VALUES + u64::from(id) * 8,
            &value.to_le_bytes(),
        )
    }

    /// Publishes the value of every syncpoint whose request bit differs from
    /// its acknowledge bit, then acknowledges them. Returns whether any was.
    fn acknowledge_requests(&self) -> Result<bool, ServiceFault> {
        let summary = Self::read(&self.writable, REQUEST_SUMMARY)?;
        let mut requests = [0; MAX_BIT_WORDS];
        let mut pending = false;
        for (word, request) in requests.iter_mut().enumerate().take(self.bit_words()) {
            let offset = word as u64 * 8;
            *request = Self::read(&self.writable, REQUEST_BITS + offset)?;
            let mut changed = *request ^ Self::read(&self.read_only, ACKNOWLEDGE_BITS + offset)?;
            pending |= changed != 0;
            while changed != 0 {
                let id = word as u32 * 64 + changed.trailing_zeros();
                if id < self.count {
                    self.publish(id)?;
                }
                changed &= changed - 1;
            }
        }
        // A client that sees its bit acknowledged reads the value written
        // for it.
        fence(Ordering::Release);
        for (word, request) in requests.iter().enumerate().take(self.bit_words()) {
            Self::write(
                &self.read_only,
                ACKNOWLEDGE_BITS + word as u64 * 8,
                &request.to_le_bytes(),
            )?;
        }
        Self::write(&self.read_only, ACKNOWLEDGE_SUMMARY, &summary.to_le_bytes())?;
        Ok(pending)
    }
}

impl HostedEventHandler for Pages {
    fn signalled(&self) -> Result<(), ServiceFault> {
        if self.acknowledge_requests()? {
            self.acknowledge.signal();
        }
        Ok(())
    }
}

/// An attached syncpoint memory, which the supervisor session keeps until it
/// closes.
pub(super) struct SyncpointMemory {
    server: Weak<HostedServer>,
    /// The request event's registration with the server.
    registration: u32,
    /// The server's handles to the two transfer memories and to the two
    /// events it exported.
    handles: [u32; 4],
}

impl SyncpointMemory {
    /// Serves `AttachSyncpointMemory`: writes the header and the values,
    /// registers the request event and replies with the request event's
    /// writable side and the acknowledge event's readable side. A refused
    /// request closes the copied handles and every handle it exported.
    pub(super) fn attach(
        c: &RequestContext<'_>,
        nv: Arc<NvDriver>,
    ) -> Result<(Self, ServiceReply), ServiceFault> {
        let host = crate::receiving_host(c.host)?;
        let mut open = OpenHandles::new(host);
        let mut copied = c.message.copy_handles();
        let writable_handle = copied.next().map(|handle| open.push(handle));
        let read_only_handle = copied.next().map(|handle| open.push(handle));
        let request: AttachSyncpointMemory = super::protocol::decode(c)?;
        if request.version != VERSION {
            return Err(GsvError::SyncpointMemoryVersion(request.version).into());
        }
        let (Some(writable_handle), Some(read_only_handle)) = (writable_handle, read_only_handle)
        else {
            return Err(GsvError::MissingHandle.into());
        };
        let memory = |handle, size, permission| {
            host.transfer_memory_from_handle(handle)
                .filter(|memory| memory.size() >= size && memory.permission() == permission)
                .ok_or(GsvError::InvalidSyncpointMemory(handle))
        };
        let (acknowledge_read, acknowledge) = event_pair(&host.scheduler_wake());
        let pages = Arc::new(Pages {
            writable: memory(writable_handle, WRITABLE_SIZE, Permission::ReadWrite)?,
            read_only: memory(read_only_handle, READ_ONLY_SIZE, Permission::Read)?,
            count: request.count.min(MAX_COUNT),
            acknowledge,
            nv,
        });
        pages.write_header()?;
        for id in 0..pages.count {
            pages.publish(id)?;
        }
        pages.acknowledge_requests()?;
        let (request_read, request_write) = event_pair(&host.scheduler_wake());
        let request_handle = open.push(
            host.export_writable_event(&request_write)
                .map_err(host_fault)?,
        );
        let acknowledge_handle = open.push(
            host.export_readable_event(&acknowledge_read)
                .map_err(host_fault)?,
        );
        let registration = host
            .register_event(&request_read, pages)
            .map_err(host_fault)?;
        let attached = Self {
            server: host.downgrade(),
            registration,
            handles: open.commit(),
        };
        let reply = ServiceReply {
            copy_handles: vec![request_handle, acknowledge_handle],
            ..ServiceReply::default()
        };
        Ok((attached, reply))
    }

    /// Stops answering requests, then closes the server's handles.
    pub(super) fn detach(self) -> Result<(), ServiceFault> {
        let Some(server) = self.server.upgrade() else {
            return Ok(());
        };
        server.unregister_event(self.registration)?;
        for handle in self.handles {
            server.close_handle(handle)?;
        }
        Ok(())
    }
}

/// The server's handles of an attachment in progress: the copied transfer
/// memories, then the exported events. They close when the attachment is
/// refused, unless `commit` hands them to the attachment.
struct OpenHandles<'a> {
    server: &'a HostedServer,
    handles: [u32; 4],
    count: usize,
}

impl<'a> OpenHandles<'a> {
    fn new(server: &'a HostedServer) -> Self {
        Self {
            server,
            handles: [0; 4],
            count: 0,
        }
    }
    /// Takes ownership of `handle` and returns it.
    fn push(&mut self, handle: u32) -> u32 {
        self.handles[self.count] = handle;
        self.count += 1;
        handle
    }
    /// The four handles, which the caller now owns; the attachment closes
    /// them when it detaches.
    fn commit(mut self) -> [u32; 4] {
        debug_assert_eq!(self.count, 4, "an attachment holds four handles");
        self.count = 0;
        self.handles
    }
}

impl Drop for OpenHandles<'_> {
    fn drop(&mut self) {
        for &handle in &self.handles[..self.count] {
            // The refusal is the error the guest sees; a handle that fails to
            // close is reported here, since a drop cannot return it.
            if let Err(error) = self.server.close_handle(handle) {
                log::error!(
                    target: "ServiceGsv",
                    "AttachSyncpointMemory: closing handle {handle:#x} failed: {error:?}"
                );
            }
        }
    }
}

fn host_fault(error: KernelError) -> ServiceFault {
    ServiceFault::Host(error.result_code())
}

fn fault(error: jinnxd_kernel::PreparationError) -> ServiceFault {
    ServiceFault::Native(Box::new(error))
}
