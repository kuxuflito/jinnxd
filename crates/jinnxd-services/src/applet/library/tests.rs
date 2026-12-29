use super::{
    super::{
        context::{AppletContext, AppletFocus},
        provider::*,
        result,
        storage::StorageService,
    },
    engine::{AppletIo, LibraryApplet},
    *,
};
use crate::application::{AccountStore, UserId};
use jinnxd_ipc::{
    Message, Protocol, RequestContext, Service, ServiceFault, ServiceObject, ServiceReply,
};
use jinnxd_kernel::SvcCall;
use jinnxd_memory::GuestMemory;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

// The native receiving process fixture; its BSD/TLS conveniences are unused here.
#[expect(
    dead_code,
    reason = "these unit tests use native receiving memory without the shared BSD request helpers"
)]
mod receiver_fixture {
    use crate as jinnxd_services;
    include!("../../../tests/support/network_receiver.rs");
}
use receiver_fixture::Receiver;

#[derive(Default)]
struct Focus(AtomicUsize);
impl AppletFocus for Focus {
    fn return_focus(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

/// Answers user selection inside the call, or keeps the reply for the test.
#[derive(Default)]
struct Provider {
    defer: bool,
    user: UserId,
    pending: Mutex<Option<Reply<UserSelection>>>,
}
impl AppletProvider for Provider {
    fn select_user(&self, _: UserSelectRequest, reply: Reply<UserSelection>) {
        if self.defer {
            *self.pending.lock().unwrap() = Some(reply);
        } else {
            reply.send(UserSelection::Selected(self.user));
        }
    }
    fn controller_support(&self, _: ControllerSupportRequest, _: Reply<ControllerSupportAnswer>) {}
    fn text_input(&self, _: TextInputRequest, _: Reply<TextInputAnswer>) {}
    fn inline_keyboard(&self, _: InlineKeyboardOpen) -> Box<dyn InlineKeyboardFrontend> {
        unimplemented!("no inline keyboard in these tests")
    }
    fn show_error(&self, _: ErrorReport, _: Reply<ErrorAcknowledgement>) {}
    fn web_session(&self, _: WebRequest, _: Reply<WebExit>) {}
    fn amiibo_settings(&self, _: AmiiboSettingsRequest, _: Reply<AmiiboSettingsAnswer>) {}
}

/// Requests a user on `Start` and reports the answer as its output.
struct AskingApplet;
impl LibraryApplet for AskingApplet {
    fn start(&mut self, io: &mut AppletIo<'_>) -> Result<u32, ServiceFault> {
        io.context().provider.select_user(
            UserSelectRequest {
                mode: UserSelectMode::Select,
                invalid_users: Vec::new(),
                permit_creation: false,
                show_skip: false,
            },
            io.reply(),
        );
        Ok(0)
    }
    fn answer(
        &mut self,
        answer: ProviderAnswer,
        io: &mut AppletIo<'_>,
    ) -> Result<(), ServiceFault> {
        let output = match answer {
            ProviderAnswer::UserSelection(UserSelection::Selected(user)) if user.is_null() => {
                return Err(crate::application::wire::native("null user"));
            }
            ProviderAnswer::UserSelection(UserSelection::Selected(user)) => {
                user.to_bytes().to_vec()
            }
            _ => vec![0xff],
        };
        io.push_normal(output);
        io.complete();
        io.return_focus();
        Ok(())
    }
}

struct Fixture {
    receiver: Receiver,
    context: Arc<AppletContext>,
    focus: Arc<Focus>,
    provider: Arc<Provider>,
    root: std::path::PathBuf,
}
impl Fixture {
    fn new(defer: bool) -> Self {
        Self::answering(defer, UserId([7, 8]))
    }
    fn answering(defer: bool, user: UserId) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "applet-library-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let receiver = Receiver::new();
        let focus = Arc::new(Focus::default());
        let provider = Arc::new(Provider {
            defer,
            user,
            ..Provider::default()
        });
        let context = AppletContext::new(
            &receiver.server,
            provider.clone(),
            Arc::new(AccountStore::open(&root, None).unwrap()),
            focus.clone(),
        );
        Self {
            receiver,
            context,
            focus,
            provider,
            root,
        }
    }
    /// Dispatches directly so domain input objects can be supplied.
    fn call(
        &mut self,
        service: &dyn Service,
        id: u32,
        data: &[u8],
        copies: &[u32],
        objects: Vec<ServiceObject>,
        buffer: Option<(bool, u64, u64)>,
    ) -> ServiceReply {
        let (send, receive) = match buffer {
            Some((true, address, size)) => (Some((address, size)), None),
            Some((false, address, size)) => (None, Some((address, size))),
            None => (None, None),
        };
        let mut bytes = vec![0; 0x100];
        bytes[..4].copy_from_slice(
            &(4 | (u32::from(send.is_some()) << 20) | (u32::from(receive.is_some()) << 24))
                .to_le_bytes(),
        );
        bytes[4..8].copy_from_slice(
            &(((32 + data.len()).div_ceil(4) as u32) | (u32::from(!copies.is_empty()) << 31))
                .to_le_bytes(),
        );
        let mut position = 8;
        if !copies.is_empty() {
            bytes[position..position + 4]
                .copy_from_slice(&((copies.len() as u32) << 1).to_le_bytes());
            position += 4;
            for handle in copies {
                bytes[position..position + 4].copy_from_slice(&handle.to_le_bytes());
                position += 4;
            }
        }
        for (address, size) in send.into_iter().chain(receive) {
            for word in [
                size as u32,
                address as u32,
                (((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2),
            ] {
                bytes[position..position + 4].copy_from_slice(&word.to_le_bytes());
                position += 4;
            }
        }
        let message = Message::decode(&bytes).unwrap();
        service.dispatch(&mut RequestContext {
            protocol: Protocol::Cmif,
            command_id: id,
            data,
            message: &message,
            objects: objects.into_iter().map(Some).collect(),
            buffers: vec![],
            receive_buffers: vec![],
            host: &mut self.receiver,
            publication: None,
        })
    }
    fn object(
        &mut self,
        service: &dyn Service,
        id: u32,
        data: &[u8],
        objects: Vec<ServiceObject>,
    ) -> ServiceObject {
        let mut reply = self.call(service, id, data, &[], objects, None);
        assert!(reply.fault.is_none(), "{:?}", reply.fault);
        assert_eq!(reply.result, 0);
        reply.objects.remove(0).unwrap()
    }
    fn signaled(&self, handle: u32) -> bool {
        self.receiver
            .server
            .readable_event_from_handle(handle)
            .unwrap()
            .is_signaled()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}
fn applet_args(id: AppletId) -> Vec<u8> {
    [id.0.to_le_bytes(), 0i32.to_le_bytes()].concat()
}
fn storage_bytes(storage: &ServiceObject) -> Vec<u8> {
    (storage.as_ref() as &dyn std::any::Any)
        .downcast_ref::<StorageService>()
        .unwrap()
        .data()
        .lock()
        .unwrap()
        .clone()
}

#[test]
fn dummy_applet_round_trips_storage_and_signals_completion() {
    let mut f = Fixture::new(false);
    let creator = LibraryAppletCreator::new(f.context.clone());
    let accessor = f.object(&creator, 0, &applet_args(AppletId::MII_EDIT), vec![]);
    let storage = f.object(&creator, 10, &8u64.to_le_bytes(), vec![]);
    let storage_accessor = f.object(&*storage, 0, &[], vec![]);
    let heap = f.receiver.heap;
    f.receiver
        .memory
        .write(heap, &[1, 2, 3, 4, 5, 6, 7, 8, 9])
        .unwrap();
    // The write is clamped to the storage end.
    let written = f.call(
        &*storage_accessor,
        10,
        &4u64.to_le_bytes(),
        &[],
        vec![],
        Some((true, heap, 9)),
    );
    assert_eq!(written.result, 0);
    assert_eq!(storage_bytes(&storage), [0, 0, 0, 0, 1, 2, 3, 4]);
    assert_eq!(
        f.call(&*storage_accessor, 0, &[], &[], vec![], None).data,
        8i64.to_le_bytes()
    );
    let read = f.call(
        &*storage_accessor,
        11,
        &2u64.to_le_bytes(),
        &[],
        vec![],
        Some((false, heap + 0x100, 4)),
    );
    assert_eq!(read.result, 0);
    let mut bytes = [0; 4];
    f.receiver.memory.read(heap + 0x100, &mut bytes).unwrap();
    assert_eq!(bytes, [0, 0, 1, 2]);
    assert_eq!(
        f.call(&*accessor, 100, &[], &[], vec![storage], None)
            .result,
        0
    );

    let state = f.call(&*accessor, 0, &[], &[], vec![], None).copy_handles[0];
    let output = f.call(&*accessor, 105, &[], &[], vec![], None).copy_handles[0];
    assert_eq!(
        f.call(&*accessor, 0, &[], &[], vec![], None).copy_handles,
        [state]
    );
    assert!(!f.signaled(state) && !f.signaled(output));
    assert_eq!(f.call(&*accessor, 10, &[], &[], vec![], None).result, 0);
    assert!(f.signaled(state) && f.signaled(output));
    assert_eq!(f.focus.0.load(Ordering::SeqCst), 1);
    let popped = f.object(&*accessor, 101, &[], vec![]);
    assert_eq!(storage_bytes(&popped), 0u64.to_le_bytes());
    assert!(!f.signaled(output));
    assert_eq!(
        f.call(&*accessor, 101, &[], &[], vec![], None).result,
        result::NOT_AVAILABLE
    );
    assert_eq!(f.call(&*accessor, 30, &[], &[], vec![], None).result, 0);
    assert_eq!(
        f.call(&*accessor, 110, &[], &[], vec![], None).result,
        result::STUBBED
    );
    let layer = f.call(&*accessor, 160, &[], &[], vec![], None).data;
    assert_eq!(layer, 1u64.to_le_bytes());
    assert!(
        f.call(&*accessor, 90, &[1; 32], &[], vec![], None)
            .fault
            .is_some()
    );

    accessor.close().unwrap();
    assert!(
        f.receiver
            .server
            .readable_event_from_handle(state)
            .is_none()
    );
    assert!(
        f.receiver
            .server
            .readable_event_from_handle(output)
            .is_none()
    );
    assert!(f.context.layers.get(1).is_none());
}

/// Ocarina of Time on the Switch 2 asks for the controller applet as
/// 0x0100000C and opens accessor command 170's event; a dummy applet or a
/// rejected 170 ends the game's session.
#[test]
fn switch_2_controller_request_opens_the_controller_applet() {
    let mut f = Fixture::new(false);
    let creator = LibraryAppletCreator::new(f.context.clone());
    let accessor = f.object(&creator, 0, &applet_args(AppletId(0x0100_000c)), vec![]);
    let event = f.call(&*accessor, 170, &[], &[], vec![], None).copy_handles[0];
    assert!(!f.signaled(event));
    // Launch parameters, a support request whose argument size no version
    // has, and that argument: the controller applet answers "canceled".
    let mut private = vec![0; 20];
    private[..4].copy_from_slice(&20u32.to_le_bytes());
    private[4..8].copy_from_slice(&7u32.to_le_bytes());
    for data in [vec![0; 32], private, vec![0; 7]] {
        let storage: ServiceObject = Arc::new(StorageService::new(data, false));
        assert_eq!(
            f.call(&*accessor, 100, &[], &[], vec![storage], None)
                .result,
            0
        );
    }
    assert_eq!(f.call(&*accessor, 10, &[], &[], vec![], None).result, 0);
    let output = storage_bytes(&f.object(&*accessor, 101, &[], vec![]));
    assert_eq!(output.len(), 144, "a ControllerSupportResultInfo output");
    assert_eq!(output[8..12], 2u32.to_le_bytes());
    accessor.close().unwrap();
    assert!(
        f.receiver
            .server
            .readable_event_from_handle(event)
            .is_none()
    );
}

#[test]
fn applets_without_an_implementation_are_created_as_the_dummy() {
    let mut f = Fixture::new(false);
    let creator = LibraryAppletCreator::new(f.context.clone());
    // Photo viewer (0x15) through the 20.0.0 creation command.
    assert!(
        f.call(
            &creator,
            3,
            &[0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            &[],
            vec![],
            None
        )
        .fault
        .is_none()
    );
}

#[test]
fn transfer_storage_copies_closes_and_checks_access_and_bounds() {
    let mut f = Fixture::new(false);
    let creator = LibraryAppletCreator::new(f.context.clone());
    let heap = f.receiver.heap;
    let mut transfer = |address| {
        f.receiver.memory.write(address, b"applet").unwrap();
        let _callback = f.receiver.thread.enter_callback();
        f.receiver
            .thread
            .call(SvcCall::CreateTransferMemory {
                address,
                size: 0x1000,
                permission: 0,
            })
            .unwrap()
            .outputs[0] as u32
    };
    // Borrowed memory cannot back a second transfer memory.
    let kept = transfer(heap + 0x1000);
    let handle = transfer(heap + 0x2000);
    // A non-positive size fails before the handle is consumed.
    let mut args = [0u8; 16];
    assert_eq!(
        f.call(&creator, 11, &args, &[kept], vec![], None).result,
        result::OBJECT_INVALID
    );
    assert!(
        f.receiver
            .server
            .transfer_memory_from_handle(kept)
            .is_some()
    );
    args[8..].copy_from_slice(&4u64.to_le_bytes());
    let mut reply = f.call(&creator, 11, &args, &[handle], vec![], None);
    assert_eq!(reply.result, 0);
    assert!(
        f.receiver
            .server
            .transfer_memory_from_handle(handle)
            .is_none()
    );
    let storage = reply.objects.remove(0).unwrap();
    // The storage holds the whole transfer memory, not the requested size.
    let bytes = storage_bytes(&storage);
    assert_eq!((bytes.len(), &bytes[..6]), (0x1000, b"applet".as_slice()));
    let storage_accessor = f.object(&*storage, 0, &[], vec![]);
    let write = f.call(
        &*storage_accessor,
        10,
        &0u64.to_le_bytes(),
        &[],
        vec![],
        Some((true, heap, 1)),
    );
    assert_eq!(write.result, result::OBJECT_INVALID);
    let read = f.call(
        &*storage_accessor,
        11,
        &0x1001u64.to_le_bytes(),
        &[],
        vec![],
        Some((false, heap, 1)),
    );
    assert_eq!(read.result, result::OUT_OF_BOUNDS);
    assert_eq!(
        f.call(&creator, 10, &0u64.to_le_bytes(), &[], vec![], None)
            .result,
        result::OBJECT_INVALID
    );
}

#[test]
fn provider_reply_wakes_guest_waiting_on_output() {
    let mut f = Fixture::new(true);
    let accessor = Arc::new(LibraryAppletAccessor::with_applet(
        Box::new(AskingApplet),
        f.context.clone(),
    ));
    let output = f.call(&*accessor, 105, &[], &[], vec![], None).copy_handles[0];
    assert_eq!(f.call(&*accessor, 10, &[], &[], vec![], None).result, 0);
    assert!(!f.signaled(output));
    let reply = f.provider.pending.lock().unwrap().take().unwrap();
    let answer = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(50));
        reply.send(UserSelection::Selected(UserId([3, 4])));
    });
    let scratch = f.receiver.heap + 0x3000;
    f.receiver
        .memory
        .write(scratch, &output.to_le_bytes())
        .unwrap();
    let wait = {
        let _callback = f.receiver.thread.enter_callback();
        f.receiver.thread.call(SvcCall::WaitSynchronization {
            handles_ptr: scratch,
            handles_count: 1,
            timeout: 5_000_000_000,
        })
    }
    .unwrap();
    answer.join().unwrap();
    assert_eq!(wait.result, 0);
    let popped = f.object(&*accessor, 101, &[], vec![]);
    assert_eq!(storage_bytes(&popped), UserId([3, 4]).to_bytes());
    assert_eq!(f.focus.0.load(Ordering::SeqCst), 1);
}

#[test]
fn synchronous_reply_completes_start_and_close_ignores_replies() {
    let mut f = Fixture::new(false);
    let accessor = LibraryAppletAccessor::with_applet(Box::new(AskingApplet), f.context.clone());
    let output = f.call(&accessor, 105, &[], &[], vec![], None).copy_handles[0];
    assert_eq!(f.call(&accessor, 10, &[], &[], vec![], None).result, 0);
    assert!(f.signaled(output));
    let popped = f.object(&accessor, 101, &[], vec![]);
    assert_eq!(storage_bytes(&popped), UserId([7, 8]).to_bytes());

    // An applet fault while applying a synchronous answer fails Start.
    let mut f = Fixture::answering(false, UserId([0, 0]));
    let accessor = LibraryAppletAccessor::with_applet(Box::new(AskingApplet), f.context.clone());
    assert!(
        f.call(&accessor, 10, &[], &[], vec![], None)
            .fault
            .is_some()
    );

    // A dropped reply answers with the cancel outcome.
    let mut f = Fixture::new(true);
    let accessor = LibraryAppletAccessor::with_applet(Box::new(AskingApplet), f.context.clone());
    f.call(&accessor, 10, &[], &[], vec![], None);
    drop(f.provider.pending.lock().unwrap().take());
    assert_eq!(
        storage_bytes(&f.object(&accessor, 101, &[], vec![])),
        [0xff]
    );

    // After close, an outstanding reply is inert.
    let accessor = LibraryAppletAccessor::with_applet(Box::new(AskingApplet), f.context.clone());
    f.call(&accessor, 10, &[], &[], vec![], None);
    assert!(
        f.provider
            .pending
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .is_live()
    );
    accessor.close().unwrap();
    assert!(
        !f.provider
            .pending
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .is_live()
    );
    let focus = f.focus.0.load(Ordering::SeqCst);
    f.provider
        .pending
        .lock()
        .unwrap()
        .take()
        .unwrap()
        .send(UserSelection::Cancelled);
    assert_eq!(f.focus.0.load(Ordering::SeqCst), focus);
    assert!(
        f.call(&accessor, 101, &[], &[], vec![], None)
            .fault
            .is_some()
    );
}

#[test]
fn self_accessor_serves_only_the_standalone_mii_editor() {
    let mut f = Fixture::new(false);
    assert!(LibraryAppletSelfAccessor::new(0x0100000000001000).is_err());
    let accessor = LibraryAppletSelfAccessor::new(0x0100000000001009).unwrap();
    let input = f.object(&accessor, 0, &[], vec![]);
    let bytes = storage_bytes(&input);
    assert_eq!((bytes.len(), bytes[0]), (0x100, 3));
    assert!(f.call(&accessor, 0, &[], &[], vec![], None).fault.is_some());
    let empty: ServiceObject = Arc::new(StorageService::new(Vec::new(), false));
    assert_eq!(
        f.call(&accessor, 1, &[], &[], vec![empty], None).result,
        result::NULL_OBJECT
    );
    let out: ServiceObject = Arc::new(StorageService::new(vec![5], false));
    assert_eq!(f.call(&accessor, 1, &[], &[], vec![out], None).result, 0);
    assert_eq!(storage_bytes(&f.object(&accessor, 0, &[], vec![])), [5]);
    assert_eq!(
        f.call(&accessor, 11, &[], &[], vec![], None).data,
        [0x12, 0, 0, 0, 0, 0, 0, 0]
    );
    let identity = f.call(&accessor, 14, &[], &[], vec![], None).data;
    assert_eq!(&identity[..4], &3u32.to_le_bytes());
    assert_eq!(&identity[8..], &0x0100000000001000u64.to_le_bytes());
}
