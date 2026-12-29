//! GPU memory lifetimes through the GPU session's worker, with the server
//! address space bound to an NV channel the way NvRm binds one.
//!
//! The fixture builds a Switch 2 kernel process, a GPU session over it and an
//! NV channel bound to a server space, and frames TIPC requests by hand: the
//! services crate's shared receiver serves Switch 1 CMIF sessions only, and
//! these tests need the worker's crate-private types.
use super::super::{GsvError, Process, gpu::GpuSession};
use super::descriptor;
use crate::nv::{NvDriver, NvService};
use jinnxd_content::GuestTarget;
use jinnxd_gpu::{
    ChannelError, ChannelId, DisplayFrame, GpuAddressSpace, GpuArchitecture, GpuBack, GpuFront,
    GpuRuntime, MapError, NativeEngineExecutor, NativeEngineSettings, QueueOwner,
};
use jinnxd_ipc::{
    BufferRange, CmifAlignment, DispatchOutcome, DomainPool, Message, ServiceFault, ServiceHost,
    ServiceProfile, ServiceReply, ServiceSession, SessionExport,
};
use jinnxd_kernel::{
    GuestPlatform, HostedThread, KernelError, KernelMemoryConfiguration, PreparationOptions,
    ProcessMemoryInput, ProcessRegistry, Resource, RetainedProcessMemory, SELF_PROCESS_HANDLE,
    SvcCall, SvcReply,
    service_host::{HostedOptions, HostedServer, ServiceStorage},
};
use jinnxd_memory::GuestMemory;
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[path = "../../../../jinnxd-gpu/tests/common/gal.rs"]
mod gal;
#[expect(
    dead_code,
    reason = "the worker tests use only part of the shared GPU helper"
)]
#[path = "../../../../jinnxd-gpu/tests/common/router.rs"]
mod router;

const PAGE: u64 = 0x1000;
/// GPU memory pages at the start of the heap; IPC buffers follow them.
const MEMORY_PAGES: u64 = 4;
const BUFFERS: u64 = 0x10000;
/// A GPU address in the user partition, unlike the memory's CPU address.
const GPU: u64 = 0x1000_0000;
/// The sparse region flag word nn::gpu sends for texture pools.
const TEXTURE_POOL_REGION: u32 = 0xa0c;
/// The flag word of a region the graphics server backs with remote memory.
const REMOTE_REGION: u32 = 0;

/// Serves requests with the hosted process as both the application and the
/// service process.
struct Host {
    server: Arc<HostedServer>,
    memory: RetainedProcessMemory,
    /// Sessions replies exported, in reply order.
    sessions: Vec<ServiceSession>,
}
impl ServiceHost for Host {
    fn native_host(&self) -> Option<&dyn std::any::Any> {
        Some(&*self.server)
    }
    fn read(&mut self, address: u64, bytes: &mut [u8]) -> Result<(), u32> {
        self.memory.read(address, bytes).map_err(|_| 1)
    }
    fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), u32> {
        self.memory.write(address, bytes).map_err(|_| 1)
    }
    fn export_session(
        &mut self,
        session: ServiceSession,
        _: SessionExport,
    ) -> Result<u32, ServiceFault> {
        self.sessions.push(session);
        Ok(self.sessions.len() as u32)
    }
}

fn session(object: jinnxd_ipc::ServiceObject) -> ServiceSession {
    ServiceSession::new(
        object,
        ServiceProfile::Hle,
        BufferRange {
            address: 0,
            size: 0,
        },
        DomainPool::new(0, 0),
    )
}

/// A request message with `send` and `receive` buffers.
fn message(
    tipc: Option<u32>,
    data: &[u8],
    send: &[(u64, u64)],
    receive: &[(u64, u64)],
    cmif: Option<u32>,
) -> Vec<u8> {
    let kind = tipc.map_or(4, |id| 16 + id);
    let mut bytes = vec![0; 0x100];
    let words = if cmif.is_some() { 32 } else { 0 } + data.len();
    bytes[..4].copy_from_slice(
        &(kind | ((send.len() as u32) << 20) | ((receive.len() as u32) << 24)).to_le_bytes(),
    );
    bytes[4..8].copy_from_slice(&(words.div_ceil(4) as u32).to_le_bytes());
    let mut position = 8;
    for &(address, size) in send.iter().chain(receive) {
        for word in descriptor(address, size) {
            bytes[position..position + 4].copy_from_slice(&word.to_le_bytes());
            position += 4;
        }
    }
    if let Some(id) = cmif {
        position = position.next_multiple_of(16);
        bytes[position..position + 4].copy_from_slice(b"SFCI");
        bytes[position + 8..position + 12].copy_from_slice(&id.to_le_bytes());
        position += 16;
    }
    bytes[position..position + data.len()].copy_from_slice(data);
    bytes
}

struct Fixture {
    thread: HostedThread,
    host: Host,
    nv: Arc<NvDriver>,
    gpu: ServiceSession,
    /// The worker session GPU session command 22 returns.
    worker: Option<ServiceSession>,
    /// The GPU queue's consumer, for a test that runs the GPU.
    queue: Option<QueueOwner>,
    /// The NV session and the descriptor of the channel bound to the space.
    nv_session: Option<ServiceSession>,
    channel: u32,
    /// The heap, whose first pages are GPU-sharable.
    heap: u64,
    space: u32,
    /// Dropped last, after the thread finishes and the sessions drop.
    _registry: ProcessRegistry,
}

impl Fixture {
    /// A GPU session, its worker and a server address space bound to an
    /// NV channel, in a Switch 2 kernel.
    fn new() -> Self {
        let mut registry = ProcessRegistry::configured(
            KernelMemoryConfiguration::default().for_target(GuestTarget::Nx2),
            GuestPlatform::for_target(GuestTarget::Nx2),
        )
        .unwrap();
        registry
            .kernel
            .resource_limit
            .set_limit(Resource::Memory, 0x1000000)
            .unwrap();
        let process = registry
            .create_hosted(
                ProcessMemoryInput::hosted_service(b"gsv-fixture", PreparationOptions::default())
                    .unwrap(),
            )
            .unwrap();
        process.start_hosted().unwrap();
        let tid = process.main_thread_id();
        let mut thread = HostedThread::attach(process.clone(), tid).unwrap();
        let server = HostedServer::new(
            &process,
            tid,
            HostedOptions {
                storage: ServiceStorage::Hle { sm_server: false },
                domain_entries: 0,
                max_domains: 0,
                ignore_missing: false,
            },
        )
        .unwrap();
        let (heap, memory, owner) = {
            let _callback = thread.enter_callback();
            let heap = thread
                .call(SvcCall::SetHeapSize { size: 0x200000 })
                .unwrap()
                .outputs[0];
            let reply = thread
                .call(SvcCall::SetGpuMemoryAttribute {
                    address: heap,
                    size: MEMORY_PAGES * PAGE,
                    attribute_mask: 0x20,
                    attribute_value: 0x20,
                })
                .unwrap();
            assert_eq!(reply.result, 0);
            let context = thread.ipc_context();
            (
                heap,
                context.process.memory.clone(),
                context.process.process_id,
            )
        };
        let (runtime, queue) = GpuRuntime::new();
        let nv = NvDriver::new(runtime, &server);
        let mut fixture = Self {
            _registry: registry,
            thread,
            host: Host {
                server,
                memory: memory.clone(),
                sessions: Vec::new(),
            },
            gpu: session(Arc::new(GpuSession::new(
                nv.clone(),
                Process { id: owner, memory },
            ))),
            worker: None,
            queue: Some(queue),
            nv_session: None,
            channel: 0,
            nv,
            heap,
            space: 0,
        };
        fixture.call_gpu(22, &[]);
        fixture.worker = fixture.host.sessions.pop();
        fixture.space = word(&fixture.call_gpu(33, &0u32.to_le_bytes()));
        fixture.bind_channel(owner);
        fixture
    }

    fn dispatch(&mut self, session: Which, bytes: &[u8]) -> Result<ServiceReply, ServiceFault> {
        let _callback = self.thread.enter_callback();
        let message = Message::decode(bytes).unwrap();
        let session = match session {
            Which::Gpu => &mut self.gpu,
            Which::Worker => self.worker.as_mut().unwrap(),
        };
        match session.dispatch(&message, CmifAlignment::MessageStart, &mut self.host) {
            DispatchOutcome::Reply(response) => {
                let mut reply = response.reply;
                match reply.fault.take() {
                    Some(fault) => Err(fault),
                    None => Ok(reply),
                }
            }
            DispatchOutcome::Fault(fault) => Err(fault),
            _ => panic!("the request has no reply"),
        }
    }

    fn call_gpu(&mut self, id: u32, data: &[u8]) -> ServiceReply {
        self.dispatch(Which::Gpu, &message(Some(id), data, &[], &[], None))
            .unwrap()
    }

    fn call(&mut self, id: u32, data: &[u8]) -> Result<ServiceReply, ServiceFault> {
        self.dispatch(Which::Worker, &message(Some(id), data, &[], &[], None))
    }

    /// Opens an address-space device attached to the server space and a
    /// channel bound to it, through the NV driver session nvsrv uses.
    fn bind_channel(&mut self, owner: u64) {
        let memory = self.host.memory.clone();
        let mut nv = session(NvService::for_process(self.nv.clone(), owner, memory));
        let open = |fixture: &mut Self, nv: &mut ServiceSession, path: &[u8]| {
            fixture
                .host
                .memory
                .write(fixture.heap + BUFFERS, path)
                .unwrap();
            let bytes = message(
                None,
                &[],
                &[(fixture.heap + BUFFERS, path.len() as u64)],
                &[],
                Some(0),
            );
            let reply = fixture.dispatch_nv(nv, &bytes);
            assert_eq!(reply.data[4..8], [0; 4]);
            word(&reply)
        };
        let address_space = open(self, &mut nv, b"/dev/nvhost-as-gpu\0");
        let channel = open(self, &mut nv, b"/dev/nvhost-gpu\0");
        let mut initialize = [0u8; 40];
        initialize[4..8].copy_from_slice(&self.space.to_le_bytes());
        initialize[16..24].copy_from_slice(&0x800_0000u64.to_le_bytes());
        initialize[24..32].copy_from_slice(&0xc0_0000_0000u64.to_le_bytes());
        self.ioctl(&mut nv, address_space, 0x4028_4109, &initialize);
        self.ioctl(&mut nv, address_space, 0x4004_4101, &channel.to_le_bytes());
        self.nv_session = Some(nv);
        self.channel = channel;
    }

    /// Submits one GPFIFO entry of `words` command words at `gpu` on the
    /// bound channel, with one syncpoint increment appended, and returns the
    /// channel's syncpoint and fence.
    fn submit(&mut self, gpu: u64, words: u64) -> (u32, u32) {
        /// `SubmitGpfifo`'s flag that appends the increments the value counts.
        const INCREMENT: u32 = 0x100;
        let mut submit = [0u8; 32];
        submit[8..12].copy_from_slice(&1u32.to_le_bytes());
        submit[12..16].copy_from_slice(&INCREMENT.to_le_bytes());
        submit[20..24].copy_from_slice(&1u32.to_le_bytes());
        let entry = (gpu & 0xffff_fffc) | (((gpu >> 32) & 0xff) | (words << 10)) << 32;
        submit[24..].copy_from_slice(&entry.to_le_bytes());
        let mut nv = self.nv_session.take().unwrap();
        self.ioctl(&mut nv, self.channel, 0xc020_4808, &submit);
        self.nv_session = Some(nv);
        let runtime = self.nv.runtime();
        let point = runtime.channel_syncpoint(ChannelId(1)).unwrap();
        (point, runtime.syncpoints().max_value(point).unwrap())
    }

    /// Whether job event `id` signals before a deadline; removals apply on
    /// their own thread once the GPU reaches their fences.
    fn signals(&mut self, id: u32) -> bool {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !self.signalled(id) {
            if Instant::now() > deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    fn ioctl(&mut self, nv: &mut ServiceSession, fd: u32, command: u32, input: &[u8]) {
        let address = self.heap + BUFFERS;
        self.host.memory.write(address, input).unwrap();
        let mut data = fd.to_le_bytes().to_vec();
        data.extend(command.to_le_bytes());
        let bytes = message(
            None,
            &data,
            &[(address, input.len() as u64)],
            &[(address, input.len() as u64)],
            Some(1),
        );
        assert_eq!(self.dispatch_nv(nv, &bytes).data, [0; 4]);
    }

    fn dispatch_nv(&mut self, nv: &mut ServiceSession, bytes: &[u8]) -> ServiceReply {
        let _callback = self.thread.enter_callback();
        let message = Message::decode(bytes).unwrap();
        let DispatchOutcome::Reply(response) =
            nv.dispatch(&message, CmifAlignment::MessageStart, &mut self.host)
        else {
            panic!("the NV request has no reply");
        };
        assert!(response.reply.fault.is_none(), "{:?}", response.reply.fault);
        response.reply
    }

    /// A GetInfo value for this process.
    fn info(&mut self, id: u32) -> u64 {
        let reply = self.svc(SvcCall::GetInfo {
            id,
            handle: SELF_PROCESS_HANDLE as i32,
            sub_id: 0,
        });
        assert_eq!(reply.result, 0);
        reply.outputs[0]
    }

    fn svc(&mut self, call: SvcCall) -> SvcReply {
        let _callback = self.thread.enter_callback();
        self.thread.call(call).unwrap()
    }

    /// Whether job event `id` is signalled.
    fn signalled(&mut self, id: u32) -> bool {
        let handle = self.call_gpu(12, &id.to_le_bytes()).copy_handles[0];
        self.host
            .server
            .readable_event_from_handle(handle)
            .unwrap()
            .is_signaled()
    }

    /// The server address space as the bound channel's commands see it.
    fn space(&self) -> Arc<Mutex<GpuAddressSpace>> {
        self.nv
            .runtime()
            .channel_context(ChannelId(1))
            .unwrap()
            .current_address_space()
    }

    /// A GPU write of `bytes` at `gpu`, as an engine writes through the
    /// channel's address space.
    fn gpu_write(&self, gpu: u64, bytes: &[u8]) -> Result<(), MapError> {
        let view = self.host.memory.device_view();
        self.space().lock().unwrap().write(&view, gpu, bytes)
    }

    fn gpu_read(&self, gpu: u64, bytes: &mut [u8]) -> Result<(), MapError> {
        let view = self.host.memory.device_view();
        self.space()
            .lock()
            .unwrap()
            .read_untracked(&view, gpu, bytes)
    }

    /// Registers the GPU-sharable pages as GPU memory; returns its handle.
    fn create_memory(&mut self) -> u32 {
        let mut request = [0; 24];
        request[..8].copy_from_slice(&self.heap.to_le_bytes());
        request[8..16].copy_from_slice(&(self.heap + MEMORY_PAGES * PAGE - 1).to_le_bytes());
        word(&self.call(101, &request).unwrap())
    }

    /// `NormalMapGpuMemory4K` of `pages` pages at `offset` in `memory`.
    fn map(
        &mut self,
        gpu: u64,
        pages: u64,
        memory: u32,
        offset: u64,
        job: u32,
    ) -> Result<(), ServiceFault> {
        let mut request = [0; 64];
        request[..4].copy_from_slice(&self.space.to_le_bytes());
        request[4..12].copy_from_slice(&gpu.to_le_bytes());
        request[12..20].copy_from_slice(&(gpu + pages * PAGE - 1).to_le_bytes());
        request[0x14..0x18].copy_from_slice(&memory.to_le_bytes());
        request[0x18..0x20].copy_from_slice(&offset.to_le_bytes());
        request[0x3c..0x40].copy_from_slice(&job.to_le_bytes());
        self.call(211, &request).map(drop)
    }

    /// A worker request over `pages` pages at `gpu`: 213, 214 and 215.
    fn range_request(
        &mut self,
        id: u32,
        gpu: u64,
        pages: u64,
        flags: u32,
        job: u32,
    ) -> Result<(), ServiceFault> {
        let mut request = [0; 0x28];
        request[..4].copy_from_slice(&self.space.to_le_bytes());
        request[4..12].copy_from_slice(&gpu.to_le_bytes());
        request[12..20]
            .copy_from_slice(&(gpu.wrapping_add(pages * PAGE).wrapping_sub(1)).to_le_bytes());
        request[0x14..0x18].copy_from_slice(&flags.to_le_bytes());
        let job_offset = if id == 214 { 0x24 } else { 0x18 };
        request[job_offset..job_offset + 4].copy_from_slice(&job.to_le_bytes());
        self.call(id, &request).map(drop)
    }

    /// `ExecuteSparseMapRequests` of one page at `gpu`, from `memory`'s
    /// first page or, for memory 0, back to sparse.
    fn sparse_map(&mut self, gpu: u64, memory: u32, job: u32) -> Result<(), ServiceFault> {
        let mut tile = [0u8; 40];
        tile[..8].copy_from_slice(&gpu.to_le_bytes());
        tile[8..16].copy_from_slice(&PAGE.to_le_bytes());
        tile[0x18..0x1c].copy_from_slice(&memory.to_le_bytes());
        let requests = self.heap + BUFFERS;
        self.host.memory.write(requests, &tile).unwrap();
        let mut data = [0u8; 0x1c];
        data[..8].copy_from_slice(&1u64.to_le_bytes());
        data[8..12].copy_from_slice(&self.space.to_le_bytes());
        data[12..20].copy_from_slice(&40u64.to_le_bytes());
        data[0x18..0x1c].copy_from_slice(&job.to_le_bytes());
        let bytes = message(
            Some(216),
            &data,
            &[(requests, 40)],
            &[(requests + 0x100, 1)],
            None,
        );
        self.dispatch(Which::Worker, &bytes).map(drop)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let finish = {
            let _callback = self.thread.enter_callback();
            self.thread.finish()
        };
        if !std::thread::panicking() {
            finish.unwrap();
        }
    }
}

#[derive(Clone, Copy)]
enum Which {
    Gpu,
    Worker,
}

fn word(reply: &ServiceReply) -> u32 {
    u32::from_le_bytes(reply.data[..4].try_into().unwrap())
}

fn gsv_error(result: Result<(), ServiceFault>) -> GsvError {
    match result {
        Err(ServiceFault::Native(error)) => *error.downcast::<GsvError>().unwrap(),
        other => panic!("expected a gsv error, got {other:?}"),
    }
}

/// A GPU write after the unmap job does not reach the page the guest reuses.
#[test]
fn unmapped_memory_is_out_of_reach_of_later_gpu_writes() {
    let mut fixture = Fixture::new();
    let memory = fixture.create_memory();
    fixture.map(GPU, 2, memory, PAGE, 1).unwrap();
    assert!(fixture.signalled(1));
    fixture.gpu_write(GPU, &[0x11; 4]).unwrap();
    let mut page = [0; 4];
    fixture
        .host
        .memory
        .read(fixture.heap + PAGE, &mut page)
        .unwrap();
    assert_eq!(page, [0x11; 4]);
    fixture.range_request(213, GPU, 2, 0, 2).unwrap();
    assert!(fixture.signalled(2));
    fixture
        .host
        .memory
        .write(fixture.heap + PAGE, &[0x22; 4])
        .unwrap();
    assert!(matches!(
        fixture.gpu_write(GPU, &[0x33; 4]),
        Err(MapError::Unmapped { .. })
    ));
    fixture
        .host
        .memory
        .read(fixture.heap + PAGE, &mut page)
        .unwrap();
    assert_eq!(page, [0x22; 4]);
}

/// Destroying memory while the bound channel has admitted work keeps the
/// mapping for that work, which the GPU has not run, and removes it with
/// the job's completion once the work's fence is reached.
#[test]
fn destroy_keeps_the_mapping_until_admitted_work_runs() {
    let mut fixture = Fixture::new();
    let memory = fixture.create_memory();
    fixture.map(GPU, 1, memory, 0, 1).unwrap();
    let runtime = fixture.nv.runtime().clone();
    let syncpoint = runtime.channel_syncpoint(ChannelId(1)).unwrap();
    runtime.syncpoints().reserve(syncpoint, 1).unwrap();
    let mut request = [0; 8];
    request[..4].copy_from_slice(&memory.to_le_bytes());
    request[4..].copy_from_slice(&3u32.to_le_bytes());
    fixture.call(102, &request).unwrap();
    assert!(!fixture.signalled(3));
    fixture.gpu_write(GPU, &[1]).unwrap();
    assert!(matches!(
        gsv_error(fixture.map(GPU, 1, memory, 0, 4)),
        GsvError::InvalidGpuMemoryHandle(_)
    ));
    runtime.syncpoints().increment(syncpoint).unwrap();
    assert!(fixture.signals(3));
    assert!(matches!(
        fixture.gpu_write(GPU, &[1]),
        Err(MapError::Unmapped { .. })
    ));
}

/// A command buffer submitted before an unmap runs through the mapping on
/// the GPU after the unmap request: its fetch and its semaphore release
/// reach the memory, and the unmap job completes after it.
#[test]
#[ignore = "requires headless Vulkan"]
fn queued_work_runs_through_a_mapping_unmapped_after_submission() {
    /// Host `SEM_EXECUTE` release of a 32-bit payload, without a wait for
    /// idle or a timestamp.
    const RELEASE: u32 = 1;
    let mut fixture = Fixture::new();
    let memory = fixture.create_memory();
    fixture.map(GPU, 2, memory, 0, 1).unwrap();
    let words = [
        (1 << 29) | (5 << 16) | (0x5c / 4),
        (GPU + PAGE) as u32,
        ((GPU + PAGE) >> 32) as u32,
        0x1234_5678,
        0,
        RELEASE,
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    fixture.host.memory.write(fixture.heap, &bytes).unwrap();
    let (point, fence) = fixture.submit(GPU, words.len() as u64);
    fixture.range_request(213, GPU, 2, 0, 2).unwrap();
    assert!(!fixture.signalled(2));
    let instance = jinnxd_vulkan::Instance::new(&[], true).unwrap();
    let (device, queue) = jinnxd_vulkan::Device::headless(&instance).unwrap();
    let mut native = gal::Native::new(device, queue);
    let mut gpu = router::Gpu::new(
        NativeEngineExecutor::new_with_settings(
            fixture.queue.take().unwrap(),
            native.take_producer(),
            native.compiler.clone(),
            NativeEngineSettings {
                architecture: GpuArchitecture::Ampere,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    gpu.dispatch_until(point, fence, Instant::now() + Duration::from_secs(30));
    assert!(fixture.signals(2));
    let mut payload = [0; 4];
    fixture
        .host
        .memory
        .read(fixture.heap + PAGE, &mut payload)
        .unwrap();
    assert_eq!(u32::from_le_bytes(payload), 0x1234_5678);
    assert!(matches!(
        fixture.gpu_read(GPU, &mut payload),
        Err(MapError::Unmapped { .. })
    ));
    gpu.retire().unwrap();
    native.finish().unwrap();
}

/// A sparse region reads zero, and its first nonzero GPU write to a block
/// gives the block remote memory that keeps the write; zeros take none. The
/// first tile ends that: the region shows the tile's memory, then reads zero
/// and drops writes outside tiles, and its blocks' memory is freed.
#[test]
fn sparse_region_backs_blocks_on_write_until_its_first_tile() {
    let mut fixture = Fixture::new();
    let memory = fixture.create_memory();
    fixture.host.memory.write(fixture.heap, &[0x44; 4]).unwrap();
    fixture
        .range_request(214, GPU, 4, TEXTURE_POOL_REGION, 1)
        .unwrap();
    let mut bytes = [0xff; 4];
    fixture.gpu_read(GPU + PAGE, &mut bytes).unwrap();
    assert_eq!(bytes, [0; 4]);
    fixture.gpu_write(GPU + PAGE, &[0; 4]).unwrap();
    assert_eq!(fixture.info(31), 0);
    fixture.gpu_write(GPU + PAGE, &[0x55; 4]).unwrap();
    assert_eq!(fixture.info(31), 4 * PAGE);
    fixture.gpu_read(GPU + PAGE, &mut bytes).unwrap();
    assert_eq!(bytes, [0x55; 4]);
    fixture.gpu_read(GPU + 2 * PAGE, &mut bytes).unwrap();
    assert_eq!(bytes, [0; 4]);

    fixture.sparse_map(GPU + PAGE, memory, 2).unwrap();
    assert!(fixture.signalled(2));
    assert_eq!(fixture.info(31), 0);
    fixture.gpu_read(GPU + PAGE, &mut bytes).unwrap();
    assert_eq!(bytes, [0x44; 4]);
    fixture.gpu_read(GPU + 2 * PAGE, &mut bytes).unwrap();
    assert_eq!(bytes, [0; 4]);
    fixture.gpu_write(GPU + 2 * PAGE, &[0x66; 4]).unwrap();
    fixture.gpu_read(GPU + 2 * PAGE, &mut bytes).unwrap();
    assert_eq!(bytes, [0; 4]);
    fixture.sparse_map(GPU + PAGE, 0, 2).unwrap();
    fixture.gpu_read(GPU + PAGE, &mut bytes).unwrap();
    assert_eq!(bytes, [0; 4]);
    fixture.range_request(215, GPU, 4, 0, 3).unwrap();
    assert!(fixture.signalled(3));
    assert!(matches!(
        fixture.gpu_read(GPU + PAGE, &mut bytes),
        Err(MapError::Unmapped { .. })
    ));
}

/// Destroying a sparse region frees the memory its written blocks took.
#[test]
fn destroying_a_sparse_region_frees_its_written_blocks() {
    let mut fixture = Fixture::new();
    fixture
        .range_request(214, GPU, 4, TEXTURE_POOL_REGION, 1)
        .unwrap();
    fixture.gpu_write(GPU, &[0x55; 4]).unwrap();
    assert_eq!(fixture.info(31), 4 * PAGE);
    fixture.range_request(215, GPU, 4, 0, 2).unwrap();
    assert!(fixture.signalled(2));
    assert_eq!(fixture.info(31), 0);
}

/// Requests over mapped or reserved pages, unaligned bounds and tiles outside
/// a sparse region fail before anything changes.
#[test]
fn overlapping_and_unaligned_requests_are_rejected() {
    let mut fixture = Fixture::new();
    let memory = fixture.create_memory();
    fixture.map(GPU, 2, memory, 0, 1).unwrap();
    assert!(matches!(
        gsv_error(fixture.map(GPU + PAGE, 1, memory, 0, 1)),
        GsvError::MappingOverlaps { .. }
    ));
    assert!(matches!(
        gsv_error(fixture.map(GPU + 2 * PAGE + 1, 1, memory, 0, 1)),
        GsvError::InvalidGpuMemory { .. }
    ));
    assert!(matches!(
        gsv_error(fixture.map(GPU + 2 * PAGE, 1, memory, 1, 1)),
        GsvError::MappingOutsideMemory { .. }
    ));
    for flags in [TEXTURE_POOL_REGION, REMOTE_REGION] {
        assert!(matches!(
            gsv_error(fixture.range_request(214, GPU + PAGE, 2, flags, 1)),
            GsvError::MappingOverlaps { .. }
        ));
    }
    assert!(matches!(
        gsv_error(fixture.sparse_map(GPU + 8 * PAGE, memory, 1)),
        GsvError::InvalidSparseRegion { .. }
    ));
    let mut bytes = [0; 4];
    fixture.gpu_read(GPU + PAGE, &mut bytes).unwrap();
    assert!(matches!(
        fixture.gpu_read(GPU + 2 * PAGE, &mut bytes),
        Err(MapError::Unmapped { .. })
    ));
}

/// A region without the sparse flag is remote memory in the remote region,
/// and GPU writes to it reach that memory.
#[test]
fn remote_region_backs_gpu_writes_with_remote_memory() {
    let mut fixture = Fixture::new();
    fixture
        .range_request(214, GPU, 4, REMOTE_REGION, 1)
        .unwrap();
    assert!(fixture.signalled(1));
    let cpu = fixture
        .space()
        .lock()
        .unwrap()
        .translate(GPU + PAGE)
        .unwrap();
    let start = fixture.info(29);
    assert!((start..start + fixture.info(30)).contains(&cpu));
    let mut bytes = [0xff; 4];
    fixture.gpu_read(GPU + PAGE, &mut bytes).unwrap();
    assert_eq!(bytes, [0; 4]);
    fixture.gpu_write(GPU + PAGE, &[0x66; 4]).unwrap();
    fixture.host.memory.read(cpu, &mut bytes).unwrap();
    assert_eq!(bytes, [0x66; 4]);
}

/// A tile mapped into a GPU-only region shows the game's memory once the
/// work admitted before the request has run, and unmapping it shows the
/// region's own remote memory again.
#[test]
fn tiles_in_a_remote_region_point_at_memory_after_admitted_work() {
    let mut fixture = Fixture::new();
    let memory = fixture.create_memory();
    fixture.host.memory.write(fixture.heap, &[0x77; 4]).unwrap();
    fixture
        .range_request(214, GPU, 4, REMOTE_REGION, 1)
        .unwrap();
    fixture.gpu_write(GPU + PAGE, &[0x66; 4]).unwrap();
    let runtime = fixture.nv.runtime().clone();
    let syncpoint = runtime.channel_syncpoint(ChannelId(1)).unwrap();
    runtime.syncpoints().reserve(syncpoint, 1).unwrap();
    fixture.sparse_map(GPU + PAGE, memory, 2).unwrap();
    let mut bytes = [0; 4];
    fixture.gpu_read(GPU + PAGE, &mut bytes).unwrap();
    assert_eq!(bytes, [0x66; 4]);
    runtime.syncpoints().increment(syncpoint).unwrap();
    assert!(fixture.signals(2));
    fixture.gpu_read(GPU + PAGE, &mut bytes).unwrap();
    assert_eq!(bytes, [0x77; 4]);
    fixture.sparse_map(GPU + PAGE, 0, 3).unwrap();
    assert!(fixture.signalled(3));
    fixture.gpu_read(GPU + PAGE, &mut bytes).unwrap();
    assert_eq!(bytes, [0x66; 4]);
}

/// GetInfo 31 and 32 report the remote memory mapped now and at most, also
/// after a region is destroyed.
#[test]
fn remote_usage_reports_current_and_peak() {
    let mut fixture = Fixture::new();
    fixture
        .range_request(214, GPU, 4, REMOTE_REGION, 1)
        .unwrap();
    fixture
        .range_request(214, GPU + 8 * PAGE, 2, REMOTE_REGION, 1)
        .unwrap();
    assert_eq!((fixture.info(31), fixture.info(32)), (6 * PAGE, 6 * PAGE));
    fixture.range_request(215, GPU, 4, 0, 2).unwrap();
    assert!(fixture.signalled(2));
    assert_eq!((fixture.info(31), fixture.info(32)), (2 * PAGE, 6 * PAGE));
}

/// No other mapping lands in the remote region.
#[test]
fn map_memory_into_remote_region_is_rejected() {
    let mut fixture = Fixture::new();
    let remote = fixture.info(29);
    let heap = fixture.heap;
    let reply = fixture.svc(SvcCall::MapMemory {
        dst: remote,
        src: heap,
        size: PAGE,
    });
    assert_eq!(
        reply.result,
        u64::from(KernelError::InvalidMemoryRange.result_code())
    );
}

/// Switch 2 NVN links channel event 7 into the event pool it polls; without
/// a handle the poll fails with InvalidHandle and Mario Kart World ends.
#[test]
fn switch2_channel_event_seven_is_an_event() {
    let mut fixture = Fixture::new();
    let mut nv = fixture.nv_session.take().unwrap();
    let query = [fixture.channel.to_le_bytes(), 7u32.to_le_bytes()].concat();
    let reply = fixture.dispatch_nv(&mut nv, &message(None, &query, &[], &[], Some(4)));
    assert_eq!(reply.data, [0; 4]);
    assert!(
        !fixture
            .host
            .server
            .readable_event_from_handle(reply.copy_handles[0])
            .unwrap()
            .is_signaled()
    );
    fixture.nv_session = Some(nv);
}
