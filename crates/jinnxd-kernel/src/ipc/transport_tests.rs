use crate as jinnxd_kernel;
mod test_kernel {
    use crate as jinnxd_kernel;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/kernel.rs"
    ));
}
use jinnxd_ipc::{BufferKind, Message};
use jinnxd_kernel::{
    CountedObject, HandleTable, KernelError, OwnedObject, PageState, Permission, RetainedObject,
    RetainedProcessMemory, ipc::*,
};
use jinnxd_memory::GuestMemory;
use std::sync::{Arc, Mutex, atomic::Ordering};
mod executable {
    use crate as jinnxd_kernel;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/executable.rs"
    ));
}

fn release_action(
    action: jinnxd_kernel::OwnedObject,
) -> Result<(), jinnxd_kernel::KernelRetirementFault> {
    action.release(&jinnxd_kernel::RetirementContext::native())
}
fn drive_ipc(result: Result<(), IpcFailure>) -> Result<(), IpcError> {
    result.map_err(|failure| failure.error)
}
/// Fixtures adopt the same constructor/queue owners used by actual syscalls.
struct Endpoint<T: CountedObject> {
    object: Arc<T>,
    owner: Mutex<Option<OwnedObject>>,
}
impl<T: CountedObject> Endpoint<T> {
    fn initial(object: Arc<T>) -> Self {
        Self {
            owner: Mutex::new(Some(OwnedObject::initial(object.clone()))),
            object,
        }
    }
    fn owned(owner: OwnedObject) -> Self {
        Self {
            object: owner.get_typed::<T>().unwrap(),
            owner: Mutex::new(Some(owner)),
        }
    }
    fn close(&self) -> Result<(), jinnxd_kernel::KernelRetirementFault> {
        let owner = self.owner.lock().unwrap().take();
        if let Some(owner) = owner {
            release_action(owner)?;
        }
        Ok(())
    }
}
impl Endpoint<ServerSession> {
    fn receive(&self, caller: &IpcThreadContext, buffer: CommandBuffer) -> Result<(), IpcError> {
        drive_ipc(self.object.receive(caller, buffer))
    }
    fn reply(&self, caller: &IpcThreadContext, buffer: CommandBuffer) -> Result<(), IpcError> {
        drive_ipc(self.object.reply(caller, buffer))
    }
}
impl<T: CountedObject> std::ops::Deref for Endpoint<T> {
    type Target = Arc<T>;
    fn deref(&self) -> &Self::Target {
        &self.object
    }
}
impl<T: CountedObject> Drop for Endpoint<T> {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.get_mut().unwrap().take() {
            owner.abandon();
        }
    }
}
fn session_pair(
    resource: Option<SessionResource>,
) -> (Endpoint<ServerSession>, Endpoint<ClientSession>) {
    let (server, client) = jinnxd_kernel::ipc::session_pair(&test_kernel::wake(), resource);
    (Endpoint::initial(server), Endpoint::initial(client))
}
fn creator() -> jinnxd_kernel::ProcessExecutionOwner {
    crate::test_support::process(
        executable::input(&[executable::image(false, &[0xd503201f])]),
        jinnxd_kernel::ProcessConfig {
            process_id: 0x51,
            main_thread_id: 1,
            memory_limit: 0x20000000,
            thread_limit: 16,
            tls_page_limit: 16,
            check_kernel_version: false,
            allow_code_memory_for_jit: false,
        },
    )
    .unwrap()
}
fn session_resource(process: &jinnxd_kernel::Process) -> SessionResource {
    SessionResource::reserved(
        process.identity(),
        process
            .identity()
            .resources
            .resource_limit
            .reserve(jinnxd_kernel::Resource::Session, 1)
            .unwrap(),
        jinnxd_kernel::KernelRetirementOwner::new(),
    )
}
struct Actor {
    memory: RetainedProcessMemory,
    handles: Arc<jinnxd_kernel::HandleTableLock>,
    thread: IpcThreadContext,
    heap: u64,
}
impl Actor {
    fn new(pid: u64, capacity: u32) -> Self {
        Self::new_with_pool(pid, capacity, None)
    }
    fn new_with_pool(
        pid: u64,
        capacity: u32,
        pool: Option<(Arc<jinnxd_kernel::MemoryPools>, jinnxd_kernel::MemoryRegion)>,
    ) -> Self {
        let prepared = if let Some((pools, region)) = pool {
            let mut metadata =
                include_bytes!("../../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
            let acid = u32::from_le_bytes(metadata[0x78..0x7c].try_into().unwrap()) as usize;
            let flags =
                u32::from_le_bytes(metadata[acid + 0x20c..acid + 0x210].try_into().unwrap());
            metadata[acid + 0x20c..acid + 0x210]
                .copy_from_slice(&((flags & !0x3c) | ((region as u32) << 2)).to_le_bytes());
            let npdm = jinnxd_content::npdm::parse_npdm(&metadata).unwrap();
            let input = jinnxd_kernel::ProcessMemoryInput::application(
                &[executable::image(false, &[0xd503201f])],
                &npdm,
                b"ipc",
                pid,
                jinnxd_kernel::PreparationLimits {
                    max_modules: 2,
                    max_code_bytes: 0x20000,
                    max_metadata_bytes: 0x40000,
                },
                jinnxd_kernel::PreparationOptions::default(),
            )
            .unwrap();
            let mut initialization = input
                .create_address_space(Some(pools))
                .and_then(|space| {
                    space.initialize_memory_with_context_ids(
                        Some(jinnxd_kernel::MemoryBlockSlab::new(64)),
                        &crate::KernelContextIds::new(),
                    )
                })
                .unwrap();
            initialization
                .initialize_capabilities(crate::GuestPlatform::for_target(
                    jinnxd_content::GuestTarget::Nx1,
                ))
                .unwrap();
            initialization.load_modules().unwrap()
        } else {
            crate::test_support::load(executable::input(&[executable::image(
                false,
                &[0xd503201f],
            )]))
            .unwrap()
        };
        prepared.set_heap_capacity(0x20000);
        let heap = prepared.set_heap_size(0x20000).unwrap();
        let tls = prepared
            .allocate_pages(
                prepared.layout().tls_io.clone(),
                0x1000,
                PageState::ThreadLocal,
                Permission::ReadWrite,
            )
            .unwrap();
        let memory = prepared.retained_owner();
        let handles = Arc::new(jinnxd_kernel::HandleTableLock::new(
            HandleTable::new(capacity).unwrap(),
        ));
        let process = IpcProcessContext::new(pid, memory.clone(), Arc::new(pid), &handles);
        let thread = IpcThreadContext {
            process,
            thread_id: {
                static NEXT: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0x1000000);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            thread_object: Arc::new(pid * 2),
            tls_address: tls,
            termination_requested: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        let kernel = test_kernel::scheduler();
        let mut scheduler = kernel.lock().unwrap();
        let id = jinnxd_kernel::ThreadId(thread.thread_id);
        scheduler.register(id, pid, 44, 3, Arc::default()).unwrap();
        scheduler.make_hosted(id).unwrap();
        scheduler.start(id).unwrap();
        drop(scheduler);
        Self {
            memory,
            handles,
            thread,
            heap,
        }
    }
    fn buffer(&self) -> CommandBuffer {
        CommandBuffer::tls(self.thread.tls_address)
    }
    fn write(&self, buffer: CommandBuffer, bytes: &[u8]) {
        self.memory.write(buffer.address, bytes).unwrap();
    }
    fn read(&self, buffer: CommandBuffer, size: usize) -> Vec<u8> {
        let mut bytes = vec![0; size];
        self.memory.read(buffer.address, &mut bytes).unwrap();
        bytes
    }
    fn send(&self, client: &ClientSession, bytes: &[u8]) -> RequestTicket {
        self.write(self.buffer(), bytes);
        self.submit(client, self.buffer())
    }
    fn submit(&self, client: &ClientSession, buffer: CommandBuffer) -> RequestTicket {
        let kernel = test_kernel::scheduler();
        let mut scheduler = kernel.lock().unwrap();
        super::test_support::submit_sync(&mut scheduler, client, &self.thread, buffer, |_| 0)
    }
    fn submit_async(
        &self,
        client: &ClientSession,
        buffer: CommandBuffer,
        borrowed: BorrowedCommandBuffer,
        completion: jinnxd_kernel::WritableEvent,
    ) -> RequestTicket {
        let kernel = test_kernel::scheduler();
        let mut scheduler = kernel.lock().unwrap();
        client
            .begin_async(&self.thread, buffer, completion)
            .unwrap()
            .publish(borrowed, &mut scheduler)
    }
    fn handle(&self, object: RetainedObject) -> u32 {
        self.handles.lock().unwrap().insert(object).unwrap()
    }
}
impl Drop for Actor {
    fn drop(&mut self) {
        let kernel = test_kernel::scheduler();
        let mut scheduler = kernel.lock().unwrap();
        let id = jinnxd_kernel::ThreadId(self.thread.thread_id);
        scheduler.exit(id).unwrap();
        scheduler.unregister(id).unwrap();
    }
}
fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}
fn empty() -> Vec<u8> {
    words(&[4, 0, 0])
}
fn raw(value: u32) -> Vec<u8> {
    words(&[4, 1, value])
}
fn handle_message(pid: bool, copy: &[u32], moved: &[u32]) -> Vec<u8> {
    let mut bytes = words(&[
        4,
        1 << 31,
        u32::from(pid) | ((copy.len() as u32) << 1) | ((moved.len() as u32) << 5),
    ]);
    if pid {
        bytes.extend_from_slice(&0xbadbadbadbadbadu64.to_le_bytes());
    }
    bytes.extend_from_slice(&words(copy));
    bytes.extend_from_slice(&words(moved));
    bytes
}
fn pointer(address: u64, size: u16, index: u8) -> [u32; 2] {
    [
        u32::from(size) << 16
            | u32::from(index)
            | ((address >> 20) as u32 & 0xf000)
            | ((address >> 30) as u32 & 0xffc0),
        address as u32,
    ]
}
fn pointer_message(address: u64, size: u16, index: u8) -> Vec<u8> {
    let p = pointer(address, size, index);
    words(&[4 | (1 << 16), 0, p[0], p[1]])
}
fn descriptor(address: u64, size: u64, mode: u8) -> [u32; 3] {
    [
        size as u32,
        address as u32,
        u32::from(mode)
            | (((size >> 32) as u32 & 15) << 24)
            | ((address >> 34) as u32 & 0x3ffffffc)
            | ((address >> 4) as u32 & 0xf0000000),
    ]
}
fn buffers(kind: BufferKind, descriptors: &[[u32; 3]]) -> Vec<u8> {
    let shift = match kind {
        BufferKind::Send => 20,
        BufferKind::Receive => 24,
        BufferKind::Exchange => 28,
    };
    let mut bytes = words(&[4 | ((descriptors.len() as u32) << shift), 0]);
    for descriptor in descriptors {
        bytes.extend_from_slice(&words(descriptor));
    }
    bytes
}
#[test]
fn queued_requests_are_fifo_and_active_request_blocks_readiness() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let client_actor = Actor::new(0x51, 8);
    let second_actor = Actor::new(0x52, 8);
    let server_actor = Actor::new(0x53, 8);
    let (server, client) = session_pair(None);
    let first = client_actor.send(&client, &raw(11));
    let second = second_actor.send(&client, &raw(22));
    assert!(server.readiness().is_signaled());
    server_actor.write(server_actor.buffer(), &empty());
    server
        .receive(&server_actor.thread, server_actor.buffer())
        .unwrap();
    assert_eq!(server_actor.read(server_actor.buffer(), 12), raw(11));
    assert!(!server.readiness().is_signaled());
    assert!(matches!(
        server.receive(&server_actor.thread, server_actor.buffer()),
        Err(IpcError::Kernel(KernelError::NotFound))
    ));
    server_actor.write(server_actor.buffer(), &raw(33));
    server
        .reply(&server_actor.thread, server_actor.buffer())
        .unwrap();
    assert_eq!(first.result(), Some(Ok(())));
    assert!(server.readiness().is_signaled());
    server_actor.write(server_actor.buffer(), &empty());
    server
        .receive(&server_actor.thread, server_actor.buffer())
        .unwrap();
    assert_eq!(server_actor.read(server_actor.buffer(), 12), raw(22));
    server.close().unwrap();
    assert_eq!(second.result(), Some(Err(KernelError::PortRemoteClosed)));
    assert!(server.shared.state.lock().unwrap().active.is_none());
    assert!(matches!(
        server.reply(&server_actor.thread, server_actor.buffer()),
        Err(IpcError::Kernel(KernelError::InvalidState))
    ));
}

#[test]
fn close_and_termination_complete_requests_and_free_resources() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let actor = Actor::new(0x51, 8);
    let creator = creator();
    let (server, client) = session_pair(Some(session_resource(&creator)));
    assert!(matches!(
        client.begin_sync(&actor.thread, actor.buffer(), true),
        Err(KernelError::ThreadTerminating)
    ));
    let ticket = actor.send(&client, &empty());
    server.close().unwrap();
    drop(server);
    assert_eq!(ticket.result(), Some(Err(KernelError::PortRemoteClosed)));
    assert_eq!(
        creator
            .identity()
            .resources
            .resource_limit
            .values(jinnxd_kernel::Resource::Session)
            .current,
        1
    );
    assert!(matches!(
        client.begin_sync(&actor.thread, actor.buffer(), false),
        Err(KernelError::PortRemoteClosed)
    ));
    client.close().unwrap();
    drop(client);
    assert_eq!(
        creator
            .identity()
            .resources
            .resource_limit
            .values(jinnxd_kernel::Resource::Session)
            .current,
        0
    );
    assert!(ticket.result().is_some());
}

#[test]
fn ports_count_endpoints_and_release_unaccepted_connections() {
    let (server, client) = port_pair(&test_kernel::wake(), 1, false).unwrap();
    let session = Endpoint::initial(client.connect(None).unwrap());
    assert!(server.readiness().is_signaled());
    assert!(matches!(
        client.connect(None),
        Err(IpcError::Kernel(KernelError::SessionCountExceeded))
    ));
    let accepted = Endpoint::<ServerSession>::owned(server.accept().unwrap());
    assert!(!server.readiness().is_signaled());
    session.close().unwrap();
    drop(session);
    assert_eq!(client.session_count(), 1);
    accepted.close().unwrap();
    drop(accepted);
    assert_eq!(client.session_count(), 0);
    let pending = Endpoint::initial(client.connect(None).unwrap());
    drop(server);
    pending.close().unwrap();
    drop(pending);
    // The client port retains its pending server endpoint until it is closed.
    assert_eq!(client.session_count(), 1);
    drop(client);
    let (server, client) = port_pair(&test_kernel::wake(), 1, true).unwrap();
    let light = client.connect_light().unwrap();
    let accepted = server.accept_light().unwrap();
    drop(light);
    drop(accepted);
    assert_eq!(client.session_count(), 1);
    assert!(matches!(
        client.connect_light(),
        Err(KernelError::SessionCountExceeded)
    ));
}

#[test]
fn pid_and_copy_handles_use_objects_and_pseudo_identities() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    let object = Arc::new(123u32);
    let original = source.handle(object.clone());
    let (server, client) = session_pair(None);
    let request = source.send(
        &client,
        &handle_message(true, &[original, 0xffff8001, 0xffff8000, 0], &[]),
    );
    target.write(target.buffer(), &empty());
    server.receive(&target.thread, target.buffer()).unwrap();
    let bytes = target.read(target.buffer(), 36);
    let message = Message::decode(&bytes).unwrap();
    assert_eq!(message.pid(), Some(0x51));
    let handles = message.copy_handles().collect::<Vec<_>>();
    assert!(Arc::ptr_eq(
        &object,
        &target
            .handles
            .lock()
            .unwrap()
            .get_typed::<u32>(handles[0])
            .unwrap()
    ));
    assert_eq!(
        *target
            .handles
            .lock()
            .unwrap()
            .get_typed::<u64>(handles[1])
            .unwrap(),
        0x51
    );
    assert_eq!(
        *target
            .handles
            .lock()
            .unwrap()
            .get_typed::<u64>(handles[2])
            .unwrap(),
        0xa2
    );
    assert_eq!(handles[3], 0);
    let original = source.handles.lock().unwrap().remove(original).unwrap();
    release_action(original).unwrap();
    assert_eq!(
        *target
            .handles
            .lock()
            .unwrap()
            .get_typed::<u32>(handles[0])
            .unwrap(),
        123
    );
    target.write(target.buffer(), &empty());
    server.reply(&target.thread, target.buffer()).unwrap();
    assert_eq!(request.result(), Some(Ok(())));
}

#[test]
fn receive_failure_rolls_back_copies_and_rejects_moves() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    let original = source.handle(Arc::new(123u32));
    let (server, client) = session_pair(None);
    let request = source.send(&client, &handle_message(true, &[original, 0xdead], &[]));
    target.write(target.buffer(), &empty());
    assert!(matches!(
        server.receive(&target.thread, target.buffer()),
        Err(IpcError::Kernel(KernelError::NotFound))
    ));
    assert_eq!(request.result(), Some(Err(KernelError::InvalidHandle)));
    assert!(target.handles.lock().unwrap().is_empty());
    let bytes = target.read(target.buffer(), 28);
    let message = Message::decode(&bytes).unwrap();
    assert_eq!(message.pid(), Some(0));
    assert_eq!(message.copy_handles().collect::<Vec<_>>(), [0, 0]);
    let request = source.send(&client, &handle_message(false, &[], &[original]));
    assert!(matches!(
        server.receive(&target.thread, target.buffer()),
        Err(IpcError::Kernel(KernelError::InvalidCombination))
    ));
    assert_eq!(request.result(), Some(Ok(())));
    assert!(source.handles.lock().unwrap().get(original).is_some());
}

/// A reply whose copy handle is invalid fails the client's request with
/// InvalidHandle instead of handing it a zero handle, and clears the special
/// data the client receives; the moves still consume their sources.
#[test]
fn reply_copy_failure_fails_the_request() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 1);
    let target = Actor::new(0x52, 8);
    let (server, client) = session_pair(None);
    let request = source.send(&client, &empty());
    target.write(target.buffer(), &empty());
    server.receive(&target.thread, target.buffer()).unwrap();
    let first = target.handle(Arc::new(1u32));
    let second = target.handle(Arc::new(2u32));
    source.handle(Arc::new(3u32));
    target.write(
        target.buffer(),
        &handle_message(true, &[0xdead], &[first, second]),
    );
    server.reply(&target.thread, target.buffer()).unwrap();
    assert_eq!(request.result(), Some(Err(KernelError::InvalidHandle)));
    assert!(target.handles.lock().unwrap().is_empty());
    let bytes = source.read(source.buffer(), 32);
    let message = Message::decode(&bytes).unwrap();
    assert_eq!(message.pid(), Some(0));
    assert_eq!(message.copy_handles().collect::<Vec<_>>(), [0]);
    assert_eq!(message.move_handles().collect::<Vec<_>>(), [0, 0]);
}

#[test]
fn auto_receive_pointer_aligns_unaligned_entry_to_sixteen() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    source.memory.write(source.heap + 7, b"pointer").unwrap();
    target.memory.write(target.heap + 8, &[0xa5; 64]).unwrap();
    let (server, client) = session_pair(None);
    let request = source.send(&client, &pointer_message(source.heap + 7, 7, 0));
    let entry = (target.heap + 8) | (64u64 << 48);
    target.write(
        target.buffer(),
        &words(&[0, 2 << 10, entry as u32, (entry >> 32) as u32]),
    );
    server.receive(&target.thread, target.buffer()).unwrap();
    let bytes = target.read(target.buffer(), 32);
    let pointer = Message::decode(&bytes).unwrap().pointers().next().unwrap();
    let payload = target.read(CommandBuffer::tls(pointer.address), 7);
    let destination = target.read(CommandBuffer::tls(target.heap + 8), 24);
    target.write(target.buffer(), &empty());
    server.reply(&target.thread, target.buffer()).unwrap();
    let result = request.result();
    server.close().unwrap();
    client.close().unwrap();
    assert_eq!(result, Some(Ok(())));
    assert_eq!(pointer.address, target.heap + 16);
    assert_eq!(payload, b"pointer");
    assert_eq!(&destination[..8], &[0xa5; 8]);
    assert_eq!(&destination[8..15], b"pointer");
    assert_eq!(&destination[15..], &[0xa5; 9]);
}

#[test]
fn pointer_buffers_rewrite_addresses_and_align_receive_cursors() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    source.memory.write(source.heap + 7, b"pointer").unwrap();
    let (server, client) = session_pair(None);
    let request = source.send(&client, &pointer_message(source.heap + 7, 7, 0));
    target.write(target.buffer(), &words(&[0, 1 << 10, 0]));
    server.receive(&target.thread, target.buffer()).unwrap();
    let bytes = target.read(target.buffer(), 32);
    let pointer = Message::decode(&bytes).unwrap().pointers().next().unwrap();
    assert_eq!(pointer.address, target.buffer().address + 16);
    assert_eq!(
        target.read(CommandBuffer::tls(pointer.address), 7),
        b"pointer"
    );
    target.write(target.buffer(), &empty());
    server.reply(&target.thread, target.buffer()).unwrap();
    assert_eq!(request.result(), Some(Ok(())));
}

#[test]
fn mapped_buffers_share_pages_copy_edges_and_restore_on_reply() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for kind in [BufferKind::Send, BufferKind::Receive, BufferKind::Exchange] {
        let source = Actor::new(0x51, 8);
        let target = Actor::new(0x52, 8);
        let address = source.heap + 3;
        let size = 0x2005;
        source
            .memory
            .write(address, &vec![0x5a; size as usize])
            .unwrap();
        let (server, client) = session_pair(None);
        let request = source.send(&client, &buffers(kind, &[descriptor(address, size, 0)]));
        target.write(target.buffer(), &empty());
        server.receive(&target.thread, target.buffer()).unwrap();
        let bytes = target.read(target.buffer(), 20);
        let mapped = Message::decode(&bytes)
            .unwrap()
            .buffers(kind)
            .next()
            .unwrap()
            .address;
        assert_eq!(mapped & 0xfff, 3);
        let mut byte = [0; 1];
        target.memory.read(mapped, &mut byte).unwrap();
        assert_eq!(byte[0], if kind == BufferKind::Receive { 0 } else { 0x5a });
        let shared_address = source.heap + 0x1000;
        let shared_alias = mapped + (shared_address - address);
        let borrowed = source.memory.query_memory(shared_address).unwrap();
        assert_eq!(borrowed.ipc_ref_count, 1);
        assert_eq!(borrowed.source_permission, Permission::ReadWrite);
        assert_eq!(
            borrowed.permission,
            if kind == BufferKind::Send {
                Permission::Read
            } else {
                Permission::None
            }
        );
        // IPC narrows metadata; accesses retain the saved source permission.
        source.memory.read(shared_address, &mut byte).unwrap();
        assert_eq!(byte, [0x5a]);
        if kind == BufferKind::Send {
            source.memory.write(shared_address, &[1]).unwrap();
            target.memory.read(shared_alias, &mut byte).unwrap();
            assert_eq!(byte, [1]);
            source.memory.write(shared_address, &[0x5a]).unwrap();
        } else {
            target
                .memory
                .write(mapped, &vec![0x7b; size as usize])
                .unwrap();
            source.memory.read(shared_address, &mut byte).unwrap();
            assert_eq!(byte, [0x7b]);
            // The private edge copies become visible to the source on reply.
            for edge in [address, address + size - 1] {
                source.memory.read(edge, &mut byte).unwrap();
                assert_eq!(byte, [0x5a]);
            }
        }
        target.write(target.buffer(), &empty());
        server.reply(&target.thread, target.buffer()).unwrap();
        assert_eq!(request.result(), Some(Ok(())));
        let mut data = vec![0; size as usize];
        source.memory.read(address, &mut data).unwrap();
        assert!(
            data.iter()
                .all(|byte| *byte == if kind == BufferKind::Send { 0x5a } else { 0x7b })
        );
        let restored = source.memory.query_memory(shared_address).unwrap();
        assert_eq!(restored.permission, Permission::ReadWrite);
        assert_eq!(restored.source_permission, Permission::None);
        assert_eq!(restored.ipc_ref_count, 0);
        assert_eq!(
            target.memory.query_memory(mapped).unwrap().state,
            PageState::Unmapped
        );
    }
}

#[test]
fn server_close_releases_map_and_async_borrow_before_signal() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    let custom = CommandBuffer::user(source.heap, 0x1000).unwrap();
    source.write(
        custom,
        &buffers(
            BufferKind::Exchange,
            &[descriptor(source.heap + 0x2000, 0x1000, 1)],
        ),
    );
    let (server, client) = session_pair(None);
    let (completion_read, completion) = jinnxd_kernel::event_pair(&test_kernel::wake());
    let borrow = BorrowedCommandBuffer::new(source.memory.clone(), custom).unwrap();
    let ticket = source.submit_async(&client, custom, borrow, completion.clone());
    assert_eq!(
        source
            .memory
            .query_memory(custom.address)
            .unwrap()
            .attribute,
        1
    );
    target.write(target.buffer(), &empty());
    server.receive(&target.thread, target.buffer()).unwrap();
    let bytes = target.read(target.buffer(), 20);
    let mapped = Message::decode(&bytes)
        .unwrap()
        .buffers(BufferKind::Exchange)
        .next()
        .unwrap()
        .address;
    server.close().unwrap();
    assert_eq!(ticket.result(), Some(Err(KernelError::PortRemoteClosed)));
    assert!(completion_read.is_signaled());
    assert_eq!(
        source
            .memory
            .query_memory(custom.address)
            .unwrap()
            .attribute,
        0
    );
    assert_eq!(
        source
            .memory
            .query_memory(source.heap + 0x2000)
            .unwrap()
            .permission,
        Permission::ReadWrite
    );
    assert_eq!(
        target.memory.query_memory(mapped).unwrap().state,
        PageState::Unmapped
    );
    assert_eq!(
        source.read(custom, 12),
        words(&[0, 0, KernelError::PortRemoteClosed.result_code()])
    );
}

#[test]
fn ninth_descriptor_keeps_orphan_mapping_without_host_owners() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    let descriptors = (0..9)
        .map(|index| descriptor(source.heap + index * 0x1000, 0x1000, 0))
        .collect::<Vec<_>>();
    let (server, client) = session_pair(None);
    let ticket = source.send(&client, &buffers(BufferKind::Send, &descriptors));
    target.write(target.buffer(), &empty());
    assert!(matches!(
        server.receive(&target.thread, target.buffer()),
        Err(IpcError::Kernel(KernelError::NotFound))
    ));
    assert_eq!(ticket.result(), Some(Err(KernelError::OutOfMemory)));
    for index in 0..8 {
        assert_eq!(
            source
                .memory
                .query_memory(source.heap + index * 0x1000)
                .unwrap()
                .ipc_ref_count,
            0
        );
    }
    assert_eq!(
        source
            .memory
            .query_memory(source.heap + 0x8000)
            .unwrap()
            .ipc_ref_count,
        1
    );
    let source_owner_count = source.memory.clone();
    drop(ticket);
    server.close().unwrap();
    drop(server);
    client.close().unwrap();
    drop(client);
    // Resolve the remaining alias through the real owner's policy rather than a
    // transport lease. Dropping the process releases its mapping metadata.
    let mut aliases = 0;
    let mut address = target.memory.layout().alias.start;
    while address < target.memory.layout().alias.end {
        let info = target.memory.query_memory(address).unwrap();
        if info.state == PageState::IpcBuffer0 {
            aliases += 1;
        }
        address = info.range.end;
    }
    assert_eq!(aliases, 1);
    drop(source);
    drop(target);
    drop(source_owner_count);
}

#[test]
fn malformed_user_buffers_and_mapping_modes_acquire_no_leases() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    assert_eq!(
        CommandBuffer::user(1, 0x1000),
        Err(KernelError::InvalidAddress)
    );
    assert_eq!(
        CommandBuffer::user(0x1000, 0),
        Err(KernelError::InvalidSize)
    );
    assert_eq!(
        CommandBuffer::user(!0xfffu64, 0x1000),
        Err(KernelError::InvalidMemoryState)
    );
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    let (server, client) = session_pair(None);
    let ticket = source.send(
        &client,
        &buffers(BufferKind::Send, &[descriptor(source.heap, 0x1000, 2)]),
    );
    target.write(target.buffer(), &empty());
    assert!(matches!(
        server.receive(&target.thread, target.buffer()),
        Err(IpcError::Kernel(KernelError::NotFound))
    ));
    assert_eq!(ticket.result(), Some(Err(KernelError::InvalidCombination)));
    assert_eq!(
        source
            .memory
            .query_memory(source.heap)
            .unwrap()
            .ipc_ref_count,
        0
    );
    assert!(server.shared.state.lock().unwrap().active.is_none());
}

#[test]
fn named_ports_share_endpoints_and_removal_keeps_connections() {
    let names = NamedPorts::new();
    let (server, client) = port_pair(&test_kernel::wake(), 2, false).unwrap();
    names.register("sm:", client.clone()).unwrap();
    assert_eq!(
        names.register("sm:", client.clone()),
        Err(KernelError::InvalidState)
    );
    drop(client);
    let retained = names.lookup("sm:").unwrap();
    let session = Endpoint::initial(retained.connect(None).unwrap());
    names.remove("sm:").unwrap();
    assert!(matches!(names.lookup("sm:"), Err(KernelError::NotFound)));
    assert_eq!(names.remove("sm:"), Err(KernelError::NotFound));
    let accepted = Endpoint::<ServerSession>::owned(server.accept().unwrap());
    assert_eq!(retained.session_count(), 1);
    session.close().unwrap();
    drop(session);
    accepted.close().unwrap();
    drop(accepted);
    assert_eq!(retained.session_count(), 0);
}

#[test]
fn reply_pointer_index_and_missing_space_report_client_errors() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    let (server, client) = session_pair(None);
    let entry0 = source.heap | (16u64 << 48);
    let entry1 = (source.heap + 0x40) | (16u64 << 48);
    let mut request_bytes = words(&[4, 4 << 10]);
    request_bytes.extend_from_slice(&entry0.to_le_bytes());
    request_bytes.extend_from_slice(&entry1.to_le_bytes());
    let ticket = source.send(&client, &request_bytes);
    target.write(target.buffer(), &empty());
    server.receive(&target.thread, target.buffer()).unwrap();
    target.memory.write(target.heap, b"reply").unwrap();
    target.write(target.buffer(), &pointer_message(target.heap, 5, 1));
    server.reply(&target.thread, target.buffer()).unwrap();
    assert_eq!(ticket.result(), Some(Ok(())));
    assert_eq!(
        source.read(CommandBuffer::tls(source.heap + 0x40), 5),
        b"reply"
    );
    let ticket = source.send(&client, &empty());
    target.write(target.buffer(), &empty());
    server.receive(&target.thread, target.buffer()).unwrap();
    target.write(target.buffer(), &pointer_message(target.heap, 5, 0));
    server.reply(&target.thread, target.buffer()).unwrap();
    assert_eq!(ticket.result(), Some(Err(KernelError::OutOfResource)));
}

#[test]
fn syscall_owned_sync_borrow_survives_reply_until_client_resume() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    let custom = CommandBuffer::user(source.heap, 0x1000).unwrap();
    source.write(custom, &empty());
    let borrow = BorrowedCommandBuffer::new(source.memory.clone(), custom).unwrap();
    let (server, client) = session_pair(None);
    let ticket = source.submit(&client, custom);
    target.write(target.buffer(), &empty());
    server.receive(&target.thread, target.buffer()).unwrap();
    target.write(target.buffer(), &raw(0x1234));
    server.reply(&target.thread, target.buffer()).unwrap();
    assert_eq!(ticket.result(), Some(Ok(())));
    assert_eq!(
        source
            .memory
            .query_memory(custom.address)
            .unwrap()
            .attribute,
        1
    );
    borrow.finish().unwrap();
    assert_eq!(
        source
            .memory
            .query_memory(custom.address)
            .unwrap()
            .attribute,
        0
    );
    assert_eq!(source.read(custom, 12), raw(0x1234));
}

#[test]
fn malformed_receive_list_keeps_destination_handle_cleanup() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    let outgoing = source.handle(Arc::new(1u32));
    let stale = target.handle(Arc::new(2u32));
    target.write(target.buffer(), &handle_message(false, &[stale], &[]));
    let mut bytes = handle_message(false, &[outgoing], &[]);
    bytes[4..8].copy_from_slice(&((1u32 << 31) | (3 << 20)).to_le_bytes());
    let (server, client) = session_pair(None);
    let ticket = source.send(&client, &bytes);
    assert!(matches!(
        server.receive(&target.thread, target.buffer()),
        Err(IpcError::Kernel(KernelError::InvalidCombination))
    ));
    assert_eq!(ticket.result(), Some(Ok(())));
    assert!(target.handles.lock().unwrap().get(stale).is_none());
    assert!(source.handles.lock().unwrap().get(outgoing).is_some());
    assert_eq!(&target.read(target.buffer(), 16)[12..], &[0; 4]);
}

#[test]
fn unreadable_server_receive_entry_leaves_request_active() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    let (server, client) = session_pair(None);
    let ticket = source.send(&client, &empty());
    target.write(target.buffer(), &words(&[4, (2 << 10) | (0x400 << 20), 0]));
    let entry = target.buffer().address + 0x1000;
    assert!(matches!(server.receive(&target.thread, target.buffer()),
        Err(IpcError::Fault(IpcFault::CommandBufferRead { address })) if address == entry));
    assert!(server.shared.state.lock().unwrap().active.is_some());
    assert_eq!(ticket.result(), None);
    server.close().unwrap();
    assert_eq!(ticket.result(), Some(Err(KernelError::PortRemoteClosed)));
}

#[test]
fn server_inline_receive_ignores_unused_declared_list_offset() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(0x51, 8);
    let target = Actor::new(0x52, 8);
    source.memory.write(source.heap, b"hello").unwrap();
    let (server, client) = session_pair(None);
    let ticket = source.send(&client, &pointer_message(source.heap, 5, 0));
    target.write(
        target.buffer(),
        &words(&[4 | (15 << 28), 0x3ff | (1 << 10) | (0x7ff << 20)]),
    );
    server.receive(&target.thread, target.buffer()).unwrap();
    assert_eq!(
        target.read(CommandBuffer::tls(target.buffer().address + 16), 5),
        b"hello"
    );
    target.write(target.buffer(), &empty());
    server.reply(&target.thread, target.buffer()).unwrap();
    assert_eq!(ticket.result(), Some(Ok(())));
    assert!(!client.readiness().is_signaled());
    let (_port_server, port_client) = port_pair(&test_kernel::wake(), 1, false).unwrap();
    assert!(!port_client.readiness().is_signaled());
    let connected = Endpoint::initial(port_client.connect(None).unwrap());
    assert!(!port_client.readiness().is_signaled());
    connected.close().unwrap();
    drop(connected);
    assert!(!port_client.readiness().is_signaled());
}

#[test]
fn pending_connection_keeps_server_backing_after_port_disposal() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let actor = Actor::new(0x51, 8);
    let creator = creator();
    let (server, client) = port_pair(&test_kernel::wake(), 1, false).unwrap();
    let pending = Endpoint::initial(client.connect(Some(session_resource(&creator))).unwrap());
    let weak = Arc::downgrade(&pending.object);
    drop(server);
    drop(client);
    let ticket = actor.send(&pending, &empty());
    assert_eq!(ticket.result(), None);
    assert_eq!(
        creator
            .identity()
            .resources
            .resource_limit
            .values(jinnxd_kernel::Resource::Session)
            .current,
        1
    );
    pending.close().unwrap();
    drop(pending);
    assert!(weak.upgrade().is_none());
    assert_eq!(
        creator
            .identity()
            .resources
            .resource_limit
            .values(jinnxd_kernel::Resource::Session)
            .current,
        1
    );
    assert_eq!(ticket.result(), None);
}

#[test]
fn client_close_keeps_map_and_completes_nonterminating_async() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for terminating in [false, true] {
        let source = Actor::new(0x51, 8);
        let target = Actor::new(0x52, 8);
        let custom = CommandBuffer::user(source.heap, 0x1000).unwrap();
        source.write(
            custom,
            &buffers(
                BufferKind::Exchange,
                &[descriptor(source.heap + 0x2000, 0x1000, 1)],
            ),
        );
        let borrow = BorrowedCommandBuffer::new(source.memory.clone(), custom).unwrap();
        let (server, client) = session_pair(None);
        let (completion_read, completion) = jinnxd_kernel::event_pair(&test_kernel::wake());
        let ticket = source.submit_async(&client, custom, borrow, completion.clone());
        target.write(target.buffer(), &empty());
        server.receive(&target.thread, target.buffer()).unwrap();
        let bytes = target.read(target.buffer(), 20);
        let mapped = Message::decode(&bytes)
            .unwrap()
            .buffers(BufferKind::Exchange)
            .next()
            .unwrap()
            .address;
        source
            .thread
            .termination_requested
            .store(terminating, Ordering::Release);
        client.close().unwrap();
        drop(client);
        assert!(server.readiness().is_signaled());
        assert_eq!(
            source
                .memory
                .query_memory(source.heap + 0x2000)
                .unwrap()
                .ipc_ref_count,
            1
        );
        assert_eq!(
            target.memory.query_memory(mapped).unwrap().state,
            PageState::IpcBuffer1
        );
        assert_eq!(completion_read.is_signaled(), !terminating);
        assert_eq!(
            source
                .memory
                .query_memory(custom.address)
                .unwrap()
                .attribute,
            u8::from(terminating)
        );
        assert_eq!(
            ticket.result(),
            if terminating {
                None
            } else {
                Some(Err(KernelError::PortRemoteClosed))
            }
        );
        drop(ticket);
        assert_eq!(
            source
                .memory
                .query_memory(custom.address)
                .unwrap()
                .attribute,
            u8::from(terminating)
        );
    }
}

#[test]
fn failed_move_releases_after_request_lock_before_reply_return() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    type ObservedCompletion = Arc<Mutex<Option<Option<Result<(), KernelError>>>>>;
    struct ObserveDrop {
        ticket: Arc<Mutex<Option<Arc<RequestTicket>>>>,
        observed: ObservedCompletion,
    }
    impl Drop for ObserveDrop {
        fn drop(&mut self) {
            let ticket = self.ticket.lock().unwrap().take().unwrap();
            *self.observed.lock().unwrap() = Some(ticket.result());
        }
    }
    let source = Actor::new(0x51, 1);
    let target = Actor::new(0x52, 8);
    source.handle(Arc::new(0u32));
    let (server, client) = session_pair(None);
    let ticket = Arc::new(source.send(&client, &empty()));
    target.write(target.buffer(), &empty());
    server.receive(&target.thread, target.buffer()).unwrap();
    let observed = Arc::new(Mutex::new(None));
    let moved = target.handle(Arc::new(ObserveDrop {
        ticket: Arc::new(Mutex::new(Some(ticket.clone()))),
        observed: observed.clone(),
    }));
    target.write(target.buffer(), &handle_message(false, &[], &[moved]));
    server.reply(&target.thread, target.buffer()).unwrap();
    assert_eq!(ticket.result(), Some(Err(KernelError::HandleTableFull)));
    assert_eq!(*observed.lock().unwrap(), Some(None));
    assert!(target.handles.lock().unwrap().get(moved).is_none());
}

#[test]
fn pooled_maps_pin_source_and_allocate_edges_from_destination() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_kernel::{MemoryPools, MemoryRegion, MemoryRegionConfig};
    let pools = MemoryPools::new(std::array::from_fn(|index| MemoryRegionConfig {
        address: 0x90000000 + index as u64 * 0x10000000,
        size: 0x100000,
    }))
    .unwrap();
    let source = Actor::new_with_pool(0x51, 8, Some((pools.clone(), MemoryRegion::Application)));
    let target = Actor::new_with_pool(0x52, 8, Some((pools.clone(), MemoryRegion::Applet)));
    let source_free = pools.region_info(0).unwrap().free_pages;
    let target_free = pools.region_info(1).unwrap().free_pages;
    let source_page = source
        .memory
        .resolve_pages(source.heap + 0x1000, 0x1000)
        .unwrap()
        .physical_address(0)
        .unwrap();
    let (server, client) = session_pair(None);
    let ticket = source.send(
        &client,
        &buffers(BufferKind::Send, &[descriptor(source.heap + 3, 0x2005, 0)]),
    );
    target.write(target.buffer(), &empty());
    server.receive(&target.thread, target.buffer()).unwrap();
    let bytes = target.read(target.buffer(), 20);
    let mapped = Message::decode(&bytes)
        .unwrap()
        .buffers(BufferKind::Send)
        .next()
        .unwrap()
        .address;
    assert_eq!(pools.region_info(0).unwrap().free_pages, source_free);
    assert_eq!(pools.region_info(1).unwrap().free_pages, target_free - 2);
    assert_eq!(
        target
            .memory
            .resolve_pages((mapped & !0xfff) + 0x1000, 0x1000)
            .unwrap()
            .physical_address(0),
        Some(source_page)
    );
    let edge = target
        .memory
        .resolve_pages(mapped & !0xfff, 0x1000)
        .unwrap()
        .physical_address(0)
        .unwrap();
    let destination = pools.region_info(1).unwrap();
    assert!((destination.address..destination.address + destination.size).contains(&edge));
    target.write(target.buffer(), &empty());
    server.reply(&target.thread, target.buffer()).unwrap();
    assert_eq!(ticket.result(), Some(Ok(())));
    assert_eq!(pools.region_info(0).unwrap().free_pages, source_free);
    assert_eq!(pools.region_info(1).unwrap().free_pages, target_free);
}

#[test]
fn one_owner_map_commits_alias_and_client_permissions() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let actor = Actor::new(0x51, 8);
    let server_tls = actor
        .memory
        .allocate_pages(
            actor.memory.layout().tls_io.clone(),
            0x1000,
            PageState::ThreadLocal,
            Permission::ReadWrite,
        )
        .unwrap();
    let context = IpcThreadContext {
        process: actor.thread.process.clone(),
        thread_id: actor.thread.thread_id + 1,
        thread_object: Arc::new(0x123u32),
        tls_address: server_tls,
        termination_requested: Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };
    let buffer = CommandBuffer::tls(server_tls);
    let (server, client) = session_pair(None);
    let ticket = actor.send(
        &client,
        &buffers(BufferKind::Send, &[descriptor(actor.heap, 0x1000, 0)]),
    );
    actor.write(buffer, &empty());
    server.receive(&context, buffer).unwrap();
    let bytes = actor.read(buffer, 20);
    let mapped = Message::decode(&bytes)
        .unwrap()
        .buffers(BufferKind::Send)
        .next()
        .unwrap()
        .address;
    assert_eq!(
        actor.memory.query_memory(mapped).unwrap().state,
        PageState::IpcBuffer0
    );
    assert_eq!(
        actor.memory.query_memory(actor.heap).unwrap().permission,
        Permission::Read
    );
    actor.write(buffer, &empty());
    server.reply(&context, buffer).unwrap();
    assert_eq!(ticket.result(), Some(Ok(())));
    assert_eq!(
        actor.memory.query_memory(mapped).unwrap().state,
        PageState::Unmapped
    );
    assert_eq!(
        actor.memory.query_memory(actor.heap).unwrap().permission,
        Permission::ReadWrite
    );
}

#[test]
fn service_registration_keeps_nonpositive_signed_port_limits() {
    for max_sessions in [0, -1, i32::MIN] {
        let (server, client) = service_port_pair(&test_kernel::wake(), max_sessions, false);
        assert!(!server.readiness().is_signaled());
        assert!(matches!(
            client.connect(None),
            Err(IpcError::Kernel(KernelError::SessionCountExceeded))
        ));
        assert_eq!(client.session_count(), 0);
        let (server, client) = service_port_pair(&test_kernel::wake(), max_sessions, true);
        assert!(!server.readiness().is_signaled());
        assert!(matches!(
            client.connect_light(),
            Err(KernelError::SessionCountExceeded)
        ));
    }
}

#[test]
fn discarded_sync_admission_defers_release_without_publication() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let caller = Actor::new(1, 8);
    let receiver = Actor::new(2, 8);
    let (server, client) = session_pair(None);
    caller.write(caller.buffer(), &empty());
    let references = Arc::strong_count(&caller.thread.thread_object);
    let lock = test_kernel::scheduler();
    let scheduler = lock.lock().unwrap();
    let admission = client
        .begin_sync(&caller.thread, caller.buffer(), false)
        .unwrap();
    let discarded = admission.discard();
    drop(scheduler);
    assert!(!server.readiness().is_signaled());
    assert_eq!(
        Arc::strong_count(&caller.thread.thread_object),
        references + 1
    );
    assert!(matches!(
        server.receive(&receiver.thread, receiver.buffer()),
        Err(IpcError::Kernel(KernelError::NotFound))
    ));
    drop(discarded);
    assert_eq!(Arc::strong_count(&caller.thread.thread_object), references);
}

#[test]
fn sync_admission_serializes_close_with_queue_publication() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let caller = Actor::new(1, 8);
    let (server, client) = session_pair(None);
    let lock = test_kernel::scheduler();
    let mut scheduler = lock.lock().unwrap();
    let admission = client
        .begin_sync(&caller.thread, caller.buffer(), false)
        .unwrap();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let closer = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        server.close().unwrap();
        drop(server);
    });
    started_rx.recv().unwrap();
    let ticket = admission.publish(&mut scheduler);
    drop(scheduler);
    closer.join().unwrap();
    assert!(ticket.result().is_some());
    assert_eq!(ticket.result(), Some(Err(KernelError::PortRemoteClosed)));
    caller
        .thread
        .termination_requested
        .store(true, Ordering::Release);
    assert!(matches!(
        client.begin_sync(&caller.thread, caller.buffer(), false),
        Err(KernelError::PortRemoteClosed)
    ));
}

#[test]
fn direct_sm_enqueue_bypasses_capacity_and_keeps_readiness() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for light in [false, true] {
        let (port, client_port) = service_port_pair(&test_kernel::wake(), 0, light);
        let (server, client) = jinnxd_kernel::ipc::session_pair(&test_kernel::wake(), None);
        let client = Endpoint::initial(client);
        port.enqueue(server).unwrap();
        assert_eq!(client_port.session_count(), 0);
        assert_eq!(port.readiness().is_signaled(), !light);
        if !light {
            let accepted = Endpoint::<ServerSession>::owned(port.accept().unwrap());
            assert!(accepted.shared.state.lock().unwrap().active.is_none());
            assert!(!port.readiness().is_signaled());
            accepted.close().unwrap();
            drop(accepted);
            let caller = Actor::new(1, 8);
            assert!(matches!(
                client.begin_sync(&caller.thread, caller.buffer(), false),
                Err(KernelError::PortRemoteClosed)
            ));
        } else {
            assert!(matches!(port.accept_light(), Err(KernelError::NotFound)));
        }
    }
}

#[test]
fn endpoint_retirement_closes_channel_without_backing_disposal() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let caller = Actor::new(1, 8);
    let receiver = Actor::new(2, 8);
    let (server, client) = session_pair(None);
    let ticket = caller.send(&client, &empty());
    assert!(server.readiness().is_signaled());
    client.close().unwrap();
    assert!(server.readiness().is_signaled());
    assert!(matches!(
        server.receive(&receiver.thread, receiver.buffer()),
        Err(IpcError::Kernel(KernelError::PortRemoteClosed))
    ));
    assert_eq!(ticket.result(), None);
    assert!(matches!(
        client.begin_sync(&caller.thread, caller.buffer(), false),
        Err(KernelError::PortRemoteClosed)
    ));
    server.close().unwrap();
    assert_eq!(ticket.result(), None);
}

#[test]
fn parent_retirement_frees_capacity_and_charge_before_backing() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let creator = creator();
    let (port, client_port) = port_pair(&test_kernel::wake(), 1, false).unwrap();
    let client = Endpoint::initial(
        client_port
            .connect(Some(session_resource(&creator)))
            .unwrap(),
    );
    let server = Endpoint::<ServerSession>::owned(port.accept().unwrap());
    let raw_client = client.clone();
    let raw_server = server.clone();
    client.close().unwrap();
    assert_eq!(client_port.session_count(), 1);
    assert_eq!(
        creator
            .identity()
            .resources
            .resource_limit
            .values(jinnxd_kernel::Resource::Session)
            .current,
        1
    );
    server.close().unwrap();
    assert_eq!(client_port.session_count(), 0);
    assert_eq!(
        creator
            .identity()
            .resources
            .resource_limit
            .values(jinnxd_kernel::Resource::Session)
            .current,
        0
    );
    assert_eq!(raw_client.references().count(), 0);
    assert_eq!(raw_server.references().count(), 0);
}

#[test]
fn client_zero_retirement_releases_parent_before_server() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let creator = creator();
    let (port, client_port) = port_pair(&test_kernel::wake(), 1, false).unwrap();
    let client = Endpoint::initial(
        client_port
            .connect(Some(session_resource(&creator)))
            .unwrap(),
    );
    let server = Endpoint::<ServerSession>::owned(port.accept().unwrap());
    client.close().unwrap();
    assert_eq!(client_port.session_count(), 1);
    release_action(OwnedObject::retain(client.clone())).unwrap();
    assert_eq!(client_port.session_count(), 0);
    assert_eq!(
        creator
            .identity()
            .resources
            .resource_limit
            .values(jinnxd_kernel::Resource::Session)
            .current,
        0
    );
    assert_eq!(server.references().count(), 1);
    server.close().unwrap();
    assert_eq!(client_port.session_count(), 0);
}

#[test]
fn orphan_queue_disposal_keeps_charge_without_host_graph() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let creator = creator();
    let identity = creator.identity();
    let before = identity.references().count();
    let (port, client_port) = port_pair(&test_kernel::wake(), 1, false).unwrap();
    let client = Endpoint::initial(
        client_port
            .connect(Some(session_resource(&creator)))
            .unwrap(),
    );
    let weak_client = Arc::downgrade(&client.object);
    assert_eq!(identity.references().count(), before + 1);
    drop(port);
    client.close().unwrap();
    drop(client);
    assert_eq!(client_port.session_count(), 1);
    drop(client_port);
    assert!(weak_client.upgrade().is_none());
    assert_eq!(
        creator
            .identity()
            .resources
            .resource_limit
            .values(jinnxd_kernel::Resource::Session)
            .current,
        1
    );
    assert_eq!(identity.references().count(), before + 1);
}

#[test]
fn private_edge_mapping_keeps_source_geometry_and_permission() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let caller = Actor::new(1, 8);
    let receiver = Actor::new(2, 8);
    caller.memory.write(caller.heap + 1, &[0x5a]).unwrap();
    let before = caller.memory.query_memory(caller.heap).unwrap();
    let (server, client) = session_pair(None);
    let ticket = caller.send(
        &client,
        &buffers(BufferKind::Send, &[descriptor(caller.heap + 1, 1, 0)]),
    );
    receiver.write(receiver.buffer(), &empty());
    server.receive(&receiver.thread, receiver.buffer()).unwrap();
    assert_eq!(caller.memory.query_memory(caller.heap).unwrap(), before);
    let received = receiver.read(receiver.buffer(), 20);
    let address = Message::decode(&received)
        .unwrap()
        .buffers(BufferKind::Send)
        .next()
        .unwrap()
        .address;
    assert_eq!(receiver.read(CommandBuffer::tls(address), 1), [0x5a]);
    receiver.write(receiver.buffer(), &empty());
    server.reply(&receiver.thread, receiver.buffer()).unwrap();
    assert_eq!(ticket.result(), Some(Ok(())));
    assert_eq!(caller.memory.query_memory(caller.heap).unwrap(), before);
}

fn receive_pointer_into(source: &Actor, target: &Actor, destination: u64, size: u16) {
    let (server, client) = session_pair(None);
    let ticket = source.send(&client, &pointer_message(source.heap, size, 0));
    let buffer = CommandBuffer::user(target.heap + 0x8000, 0x1000).unwrap();
    let entry = destination | (u64::from(size) << 48);
    target.write(
        buffer,
        &words(&[0, 3 << 10, entry as u32, (entry >> 32) as u32]),
    );
    server.receive(&target.thread, buffer).unwrap();
    target.write(buffer, &empty());
    server.reply(&target.thread, buffer).unwrap();
    assert_eq!(ticket.result(), Some(Ok(())));
}

#[test]
fn same_process_contiguous_pointer_overlap_copies_one_live_span() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let actor = Actor::new(1, 8);
    let bytes: Vec<_> = (0..0x2001).map(|index| (index % 251) as u8).collect();
    actor.memory.write(actor.heap, &bytes).unwrap();
    let mut expected = bytes.clone();
    expected.copy_within(0..0x2000, 1);
    receive_pointer_into(&actor, &actor, actor.heap + 1, 0x2000);
    assert_eq!(
        actor.read(CommandBuffer::tls(actor.heap), bytes.len()),
        expected
    );
}

#[test]
fn fragmented_pointer_aliases_keep_cross_process_run_boundaries() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(1, 8);
    let target = Actor::new(2, 8);
    source
        .memory
        .write(source.heap, &vec![0x11; 0x1000])
        .unwrap();
    source.memory.write(source.heap + 0xfff, &[0xa7]).unwrap();
    source
        .memory
        .write(source.heap + 0x2000, &vec![0x22; 0x1000])
        .unwrap();
    let first = source.memory.resolve_pages(source.heap, 0x1000).unwrap();
    let third = source
        .memory
        .resolve_pages(source.heap + 0x2000, 0x1000)
        .unwrap();
    let second = source
        .memory
        .resolve_pages(source.heap + 0x1000, 0x1000)
        .unwrap();
    source
        .memory
        .unmap_pages(source.heap + 0x1000, &second, PageState::Heap)
        .unwrap();
    source
        .memory
        .map_pages(
            source.heap + 0x1000,
            &third,
            PageState::Heap,
            Permission::ReadWrite,
        )
        .unwrap();
    let old = target.memory.resolve_pages(target.heap, 0x3000).unwrap();
    target
        .memory
        .unmap_pages(target.heap, &old, PageState::Heap)
        .unwrap();
    for (offset, pages) in [(0, &first), (0x1000, &third), (0x2000, &third)] {
        target
            .memory
            .map_pages(
                target.heap + offset,
                pages,
                PageState::Heap,
                Permission::ReadWrite,
            )
            .unwrap();
    }
    receive_pointer_into(&source, &target, target.heap + 1, 0x2000);
    // The first destination-page memmove overwrites the last source byte
    // before the following page copy reads it into the next live source run.
    assert_eq!(
        source.read(CommandBuffer::tls(source.heap + 0x1000), 3),
        [0x22, 0x11, 0x22]
    );
    assert_eq!(
        target.read(CommandBuffer::tls(target.heap + 0x1000), 3),
        [0x22, 0x11, 0x22]
    );
}

#[test]
fn reply_rejection_checks_captured_extent_before_body_read() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let caller = Actor::new(1, 8);
    let receiver = Actor::new(2, 8);
    let (server, client) = session_pair(None);
    let ticket = caller.send(&client, &empty());
    receiver.write(receiver.buffer(), &empty());
    server.receive(&receiver.thread, receiver.buffer()).unwrap();
    receiver.write(receiver.buffer(), &words(&[4, 0x3ff, 0]));
    assert!(
        receiver
            .memory
            .read(receiver.buffer().address + 0x1000, &mut [0])
            .is_err()
    );
    assert!(matches!(
        server.reply(&receiver.thread, receiver.buffer()),
        Err(IpcError::Kernel(KernelError::CommandBufferTooSmall))
    ));
    assert_eq!(ticket.result(), Some(Ok(())));
}

#[test]
fn fragmented_destination_fault_keeps_prior_write_and_request() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(1, 8);
    let target = Actor::new(2, 8);
    source
        .memory
        .write(source.heap, &vec![0x5a; 0x1000])
        .unwrap();
    let destination = target.heap + 0x1f001;
    let entry = destination | (0x1000u64 << 48);
    let (server, client) = session_pair(None);
    let ticket = source.send(&client, &pointer_message(source.heap, 0x1000, 0));
    target.write(
        target.buffer(),
        &words(&[0, 3 << 10, entry as u32, (entry >> 32) as u32]),
    );
    assert!(
        matches!(server.receive(&target.thread, target.buffer()), Err(IpcError::Fault(IpcFault::MemoryCopy { address, write: true })) if address == target.heap + 0x20000)
    );
    assert_eq!(
        target.read(CommandBuffer::tls(destination), 0xfff),
        vec![0x5a; 0xfff]
    );
    assert!(server.shared.state.lock().unwrap().active.is_some());
    assert_eq!(ticket.result(), None);
}

#[test]
fn late_raw_policy_failure_keeps_published_copy_handle() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let caller = Actor::new(1, 8);
    let receiver = Actor::new(2, 8);
    let custom = CommandBuffer::user(caller.heap, 0x2000).unwrap();
    caller.write(custom, &empty());
    let borrowed = BorrowedCommandBuffer::new(caller.memory.clone(), custom).unwrap();
    let (server, client) = session_pair(None);
    let ticket = caller.submit(&client, custom);
    receiver.write(receiver.buffer(), &empty());
    server.receive(&receiver.thread, receiver.buffer()).unwrap();
    // Client termination can unborrow independently while the server retains
    // the request. The first raw policy block is now uncached, followed by a
    // normal heap block, so the source check fails before any raw byte copy.
    borrowed.finish().unwrap();
    caller
        .memory
        .set_memory_attribute(caller.heap, 0x1000, 8, 8)
        .unwrap();
    let copied = receiver.handle(Arc::new(0x51u64));
    let reply = CommandBuffer::user(receiver.heap, 0x2000).unwrap();
    let mut bytes = words(&[4, (1 << 31) | 0x3ff, 1 << 1, copied]);
    bytes.resize(bytes.len() + 0x3ff * 4, 0x5a);
    receiver.write(reply, &bytes);
    server.reply(&receiver.thread, reply).unwrap();
    assert_eq!(ticket.result(), Some(Err(KernelError::InvalidMemoryState)));
    let header = caller.read(custom, 16);
    let handle = u32::from_le_bytes(header[12..16].try_into().unwrap());
    assert_eq!(
        *caller
            .handles
            .lock()
            .unwrap()
            .get_typed::<u64>(handle)
            .unwrap(),
        0x51
    );
    assert!(receiver.handles.lock().unwrap().get(copied).is_some());
}

#[test]
fn descriptor_range_failure_precedes_invalid_ipc_mode() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let source = Actor::new(1, 8);
    let target = Actor::new(2, 8);
    let (server, client) = session_pair(None);
    let ticket = source.send(
        &client,
        &buffers(BufferKind::Send, &[descriptor(0x7fffffffff, 0x1000, 2)]),
    );
    target.write(target.buffer(), &empty());
    assert!(matches!(
        server.receive(&target.thread, target.buffer()),
        Err(IpcError::Kernel(KernelError::NotFound))
    ));
    assert_eq!(ticket.result(), Some(Err(KernelError::InvalidMemoryState)));
}
