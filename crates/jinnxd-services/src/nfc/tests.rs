use super::crypto::RetailKeys;
use super::*;
use crate::application::{
    UserId,
    tests::{Directory, Host, call, call_buffers, call_outcome, receiving_server, session},
};
use jinnxd_ipc::{
    DispatchOutcome, Message, Protocol, RequestContext, Service, ServiceObject, ServiceReply,
    ServiceSession,
};
use std::{
    fs,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

const ID: &str = "0123456789ABCDEF";

#[test]
fn cabinet_target_keeps_search_and_returns_mutated_tag_data() {
    use crate::applet::provider::AmiiboOperation;
    let fixture = Fixture::new();
    fixture.owner.begin_search(Reply::new(|_| {})).unwrap();
    let target = fixture.owner.open_settings().unwrap();
    fixture.owner.scan_settings(target, ID, None).unwrap();
    assert_eq!(fixture.owner.searching_for_amiibo(), Some(0));
    let rename = fixture
        .owner
        .complete_settings(
            target,
            AmiiboOperation::NicknameAndOwner,
            ID,
            Some("Name🎮"),
        )
        .unwrap();
    assert_eq!(rename.len(), 0x188);
    assert_eq!(rename[0], 6);
    assert_eq!(rename[22], 9);
    assert_eq!(&rename[44..52], &[0xff; 8]);
    assert!(fixture.owner.settings_figure(target).unwrap().2);
    let erased = fixture
        .owner
        .complete_settings(target, AmiiboOperation::EraseGameData, ID, None)
        .unwrap();
    assert_eq!(erased[0], 2);
    fixture
        .owner
        .complete_settings(target, AmiiboOperation::Format, ID, None)
        .unwrap();
    assert!(fixture.owner.settings_figure(target).unwrap().1.is_empty());
    fixture
        .owner
        .complete_settings(target, AmiiboOperation::Restore, ID, None)
        .unwrap();
    assert_eq!(fixture.owner.settings_figure(target).unwrap().1, "Name🎮");
    fixture.owner.close_settings(target);
    assert!(fixture.owner.scan_settings(target, ID, None).is_err());
    assert_eq!(fixture.owner.searching_for_amiibo(), Some(0));
}
struct Fixture {
    root: Directory,
    owner: Arc<NfcState>,
}
impl Fixture {
    fn new() -> Self {
        let root = Directory::new();
        let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
        let owner =
            Arc::new(NfcState::new(&root.0, root.0.join("key_retail.bin"), accounts).unwrap());
        Self { root, owner }
    }
    fn nfp(&self, permission: Permission) -> (ServiceSession, Host) {
        let mut service = session(Arc::new(NfpService::new(self.owner.clone(), permission)));
        let mut host = Host {
            memory: vec![0xcc; 0x3000],
            ..Default::default()
        };
        assert_eq!(
            call_buffers(
                &mut service,
                &mut host,
                0,
                &[0; 16],
                &[(0x300, 0)],
                &[],
                &[],
                &[]
            )
            .result,
            0
        );
        (service, host)
    }
    fn mounted(&self) -> (ServiceSession, Host) {
        let (mut service, mut host) = self.nfp(Permission::User);
        assert_eq!(call(&mut service, &mut host, 3, &[0; 8]).result, 0);
        self.owner.scan_amiibo(0, ID, false).unwrap();
        assert_eq!(
            call(
                &mut service,
                &mut host,
                5,
                &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0]
            )
            .result,
            0
        );
        (service, host)
    }
}
#[test]
fn nfc_stubs_keep_aliases_and_sessions_share_nfp_state() {
    let fixture = Fixture::new();
    let mut nfc = session(Arc::new(NfcService::new(Permission::System)));
    let mut host = Host::default();
    assert_eq!(call(&mut nfc, &mut host, 402, &[]).data, 0u32.to_le_bytes());
    assert_eq!(call(&mut nfc, &mut host, 400, &[]).result, 0);
    assert_eq!(call(&mut nfc, &mut host, 2, &[]).data, 1u32.to_le_bytes());
    assert_eq!(call(&mut nfc, &mut host, 403, &[]).data, [1]);
    call(&mut nfc, &mut host, 401, &[]);
    assert_eq!(call(&mut nfc, &mut host, 2, &[]).data, 0u32.to_le_bytes());
    let (mut first, mut host) = fixture.nfp(Permission::User);
    let (mut second, _) = fixture.nfp(Permission::System);
    let listed = call_buffers(&mut first, &mut host, 2, &[], &[], &[], &[], &[(0x400, 16)]);
    assert_eq!(listed.data, 2u32.to_le_bytes());
    assert_eq!(&host.memory[0x1000..0x1010], &[0; 16]);
    assert_eq!(
        call(&mut first, &mut host, 20, &7u32.to_le_bytes()).result,
        0x8073
    );
    assert_eq!(
        call(&mut first, &mut host, 20, &7u32.to_le_bytes()).data,
        5u32.to_le_bytes()
    );
    assert_eq!(
        call(&mut first, &mut host, 21, &[0; 4]).data,
        0u32.to_le_bytes()
    );
    call(&mut first, &mut host, 1, &[]);
    assert_eq!(
        call(&mut second, &mut host, 19, &[]).data,
        1u32.to_le_bytes()
    );
    assert_eq!(
        call_buffers(
            &mut second,
            &mut host,
            2,
            &[],
            &[],
            &[],
            &[],
            &[(0x400, 16)]
        )
        .result,
        0x8073
    );
    let factories = hle_factories(fixture.owner.clone());
    assert_eq!(factories.len(), 7);
    assert!(factories.iter().any(|(name, _)| name.0 == *b"nfc:am\0\0"));
    let (mut npads, mut host) = fixture.nfp(Permission::User);
    for (index, expected) in (0..10u32).zip([0, 1, 2, 3, 4, 5, 6, 7, 32, 16]) {
        fixture.owner.inner.state.lock().unwrap().nfp[0].handle = index;
        assert_eq!(
            call(&mut npads, &mut host, 21, &index.to_le_bytes()).data,
            (expected as u32).to_le_bytes()
        );
    }
    fixture.owner.inner.state.lock().unwrap().nfp[0].handle = 10;
    assert!(matches!(
        call_outcome(&mut npads, &mut host, 21, &10u32.to_le_bytes()),
        DispatchOutcome::Fault(_)
    ));
}
#[test]
fn application_areas_persist_and_missing_area_takes_precedence() {
    let fixture = Fixture::new();
    let (mut service, mut host) = fixture.nfp(Permission::User);
    let mut area_request = vec![0; 8];
    area_request.extend(0x2345u32.to_le_bytes());
    assert_eq!(
        call(&mut service, &mut host, 7, &area_request).result,
        0x10073
    );
    assert_eq!(call(&mut service, &mut host, 5, &[0; 16]).result, 0x8273);
    call(&mut service, &mut host, 3, &[0; 8]);
    fixture.owner.scan_amiibo(0, ID, false).unwrap();
    let mut mount = vec![0; 12];
    mount.extend(3u32.to_le_bytes());
    assert_eq!(call(&mut service, &mut host, 5, &mount).result, 0);
    host.memory[0x300..0x305].copy_from_slice(&[1, 2, 3, 4, 5]);
    let created = call_buffers(
        &mut service,
        &mut host,
        12,
        &area_request,
        &[(0x300, 5)],
        &[],
        &[],
        &[],
    );
    assert_eq!(created.result, 0);
    assert_eq!(
        call_buffers(
            &mut service,
            &mut host,
            12,
            &area_request,
            &[(0x300, 5)],
            &[],
            &[],
            &[]
        )
        .result,
        0x10073
    );
    assert_eq!(call(&mut service, &mut host, 7, &area_request).result, 0);
    assert_eq!(
        call_buffers(
            &mut service,
            &mut host,
            8,
            &[0; 8],
            &[],
            &[(0x400, 2)],
            &[],
            &[]
        )
        .data,
        5u32.to_le_bytes()
    );
    assert_eq!(&host.memory[0x400..0x405], &[1, 2, 3, 4, 5]);
    host.memory[0x300..0x303].copy_from_slice(&[9, 8, 7]);
    assert_eq!(
        call_buffers(
            &mut service,
            &mut host,
            9,
            &[0; 8],
            &[(0x300, 3)],
            &[],
            &[],
            &[]
        )
        .result,
        0
    );
    let saved: serde_json::Value = serde_json::from_slice(
        &fs::read(fixture.root.0.join(format!("system/amiibo/{ID}.json"))).unwrap(),
    )
    .unwrap();
    assert_eq!(saved["ApplicationAreas"][0]["ApplicationArea"], "CQgH");
    let restarted =
        storage::TagStorage::new(&fixture.root.0, fixture.root.0.join("key_retail.bin"));
    assert_eq!(
        restarted.load(ID).unwrap().application_areas[0].application_area,
        [9, 8, 7]
    );
    assert_eq!(
        call(&mut service, &mut host, 22, &[]).data,
        216u32.to_le_bytes()
    );
    assert!(matches!(
        call_outcome(&mut service, &mut host, 11, &[0; 8]),
        DispatchOutcome::Fault(_)
    ));
    assert!(matches!(
        call_outcome(&mut service, &mut host, 24, &area_request),
        DispatchOutcome::Fault(_)
    ));
    call_buffers(
        &mut service,
        &mut host,
        0,
        &[0; 16],
        &[(0x300, 0)],
        &[],
        &[],
        &[],
    );
    let duplicate = call_buffers(
        &mut service,
        &mut host,
        8,
        &[0; 8],
        &[],
        &[(0x400, 16)],
        &[],
        &[],
    );
    assert_eq!(duplicate.result, 0x9273);
    assert_eq!(&host.memory[0x400..0x403], &[9, 8, 7]);
}
#[test]
fn info_uses_persistent_uuid_default_mii_and_permission_gate() {
    let fixture = Fixture::new();
    let (mut service, mut host) = fixture.mounted();
    let tag = call_buffers(
        &mut service,
        &mut host,
        13,
        &[0; 8],
        &[],
        &[],
        &[],
        &[(0x400, 0x58)],
    );
    assert_eq!(tag.result, 0);
    assert_eq!(tag.pointer_sizes, [(0, 0x58)]);
    let first = host.memory[0x1000..0x1059].to_vec();
    assert_eq!(first[10], 9);
    assert_eq!(first[3], 0x88 ^ first[0] ^ first[1] ^ first[2]);
    assert_eq!(first[8], first[3] ^ first[4] ^ first[5] ^ first[6]);
    assert_eq!(&first[32..40], &[0xff; 8]);
    call_buffers(
        &mut service,
        &mut host,
        13,
        &[0; 8],
        &[],
        &[],
        &[],
        &[(0x400, 0x58)],
    );
    assert_eq!(&host.memory[0x1000..0x1009], &first[..9]);
    call_buffers(
        &mut service,
        &mut host,
        16,
        &[0; 8],
        &[],
        &[],
        &[],
        &[(0x400, 0x40)],
    );
    assert_eq!(
        &host.memory[0x1000..0x1007],
        &[0x01, 0x23, 0x45, 0xcd, 0xab, 0x89, 0x67]
    );
    assert_eq!(call(&mut service, &mut host, 102, &[]).result, 0x8073);
    fixture.owner.update_nickname(ID, "Tag name").unwrap();
    let accounts = &fixture.owner.inner.accounts;
    accounts.set_name(UserId::DEFAULT, "Player").unwrap();
    // NFP uses the retained account profile after its map entry is replaced.
    accounts
        .add_user(UserId::DEFAULT, "Replacement", Vec::new())
        .unwrap();
    let mut system = session(Arc::new(NfpService::new(
        fixture.owner.clone(),
        Permission::System,
    )));
    assert_eq!(
        call_buffers(
            &mut system,
            &mut host,
            102,
            &[0; 8],
            &[],
            &[],
            &[],
            &[(0x400, 0x100)]
        )
        .result,
        0
    );
    let register = &host.memory[0x1000..0x1100];
    assert!(register[..16].iter().any(|&b| b != 0));
    assert_eq!(register[8] & 0xc0, 0x80);
    assert_eq!(
        &register[16..28],
        &[80, 0, 108, 0, 97, 0, 121, 0, 101, 0, 114, 0]
    );
    assert_eq!(&register[0x5c..0x64], b"Tag name");
    assert_eq!(register[41], 64);
}
#[test]
fn cabinet_replies_reenter_and_drop_outside_owner_lock() {
    let fixture = Fixture::new();
    let weak = Arc::downgrade(&fixture.owner);
    let (sender, receiver) = mpsc::channel();
    fixture
        .owner
        .begin_search(Reply::new(move |scan| {
            let owner = weak.upgrade().unwrap();
            if let AmiiboScan::Found(id) = &scan {
                owner.update_nickname(id, "Cabinet").unwrap();
            }
            owner.end_search().unwrap();
            sender.send(scan).unwrap();
        }))
        .unwrap();
    fixture.owner.scan_amiibo(0, ID, false).unwrap();
    assert_eq!(
        receiver.recv_timeout(Duration::from_secs(1)).unwrap(),
        AmiiboScan::Found(ID.into())
    );
    assert!(fixture.owner.searching_for_amiibo().is_none());
    let count = Arc::new(AtomicUsize::new(0));
    let observed = count.clone();
    let weak = Arc::downgrade(&fixture.owner);
    fixture
        .owner
        .begin_search(Reply::new(move |scan| {
            assert_eq!(scan, AmiiboScan::Abandoned);
            assert!(weak.upgrade().unwrap().searching_for_amiibo().is_none());
            observed.fetch_add(1, Ordering::Relaxed);
        }))
        .unwrap();
    fixture.owner.end_search().unwrap();
    assert_eq!(count.load(Ordering::Relaxed), 1);
    assert!(fixture.owner.end_search().is_err());
    fixture.owner.begin_search(Reply::new(|_| {})).unwrap();
    fixture.owner.scan_amiibo(0, ID, false).unwrap();
    let calling_thread = thread::current().id();
    let (sender, receiver) = mpsc::channel();
    let weak = Arc::downgrade(&fixture.owner);
    fixture
        .owner
        .begin_search(Reply::new(move |scan| {
            assert_ne!(thread::current().id(), calling_thread);
            weak.upgrade()
                .unwrap()
                .update_nickname(ID, "Existing")
                .unwrap();
            sender.send(scan).unwrap();
        }))
        .unwrap();
    assert_eq!(
        receiver.recv_timeout(Duration::from_secs(2)).unwrap(),
        AmiiboScan::Found(ID.into())
    );
    fixture.owner.end_search().unwrap();
    fixture.owner.end_search().unwrap();
}

#[test]
fn cabinet_applet_renames_through_the_global_nfp_owner() {
    use crate::applet::{
        configured::{AppletAnswers, ConfiguredProvider},
        context::AppletContext,
        library::{AppletId, LibraryAppletCreator},
        seams::Seams,
        state::AppletState,
        storage::StorageService,
    };
    let fixture = Fixture::new();
    let accounts = fixture.owner.inner.accounts.clone();
    let (_registry, server, mut thread) = receiving_server();
    let mut host = Host {
        receiving: Some(server.clone()),
        ..Default::default()
    };
    let context = AppletContext::composed(
        &server,
        Arc::new(ConfiguredProvider::new(
            AppletAnswers {
                amiibo_nickname: Some("Cabinet".into()),
                ..Default::default()
            },
            accounts.clone(),
        )),
        accounts,
        Arc::new(AppletState::boot(&crate::tests::fixture_wake())),
        Arc::default(),
        Seams {
            amiibo: Some(fixture.owner.clone()),
            ..Default::default()
        },
    );
    let creator = LibraryAppletCreator::new(context);
    let mut created = direct(
        &creator,
        &mut host,
        0,
        &[AppletId::CABINET.0.to_le_bytes(), [0; 4]].concat(),
        Vec::new(),
    );
    let accessor = created.objects.remove(0).unwrap();
    let mut start = vec![0; 424];
    start[100..104].copy_from_slice(&[9, 8, 7, 6]);
    for bytes in [vec![0; 8], start.clone()] {
        let pushed = direct(
            accessor.as_ref(),
            &mut host,
            100,
            &[],
            vec![Arc::new(StorageService::new(bytes, false))],
        );
        assert_eq!(pushed.result, 0);
        assert!(pushed.fault.is_none());
    }
    let event_handle = direct(accessor.as_ref(), &mut host, 0, &[], Vec::new()).copy_handles[0];
    let event = server.readable_event_from_handle(event_handle).unwrap();
    let started = direct(accessor.as_ref(), &mut host, 10, &[], Vec::new());
    assert!(started.fault.is_none());
    assert_eq!(started.result, 0);
    assert!(!event.is_signaled());
    fixture
        .owner
        .scan_amiibo(fixture.owner.searching_for_amiibo().unwrap(), ID, false)
        .unwrap();
    assert!(event.is_signaled());
    let mut popped = direct(accessor.as_ref(), &mut host, 101, &[], Vec::new());
    let output = popped.objects.remove(0).unwrap();
    let storage = (output.as_ref() as &dyn std::any::Any)
        .downcast_ref::<StorageService>()
        .unwrap();
    let data = storage.data().lock().unwrap();
    assert_eq!((data.len(), data[0]), (392, 4));
    assert_eq!(&data[100..104], &[9, 8, 7, 6]);
    assert_eq!(&data[192..199], b"Cabinet");
    assert_eq!(
        fixture
            .owner
            .inner
            .state
            .lock()
            .unwrap()
            .storage
            .load(ID)
            .unwrap()
            .nickname
            .as_deref(),
        Some("Cabinet")
    );
    assert_eq!(
        direct(accessor.as_ref(), &mut host, 30, &[], Vec::new()).result,
        0
    );
    assert!(fixture.owner.inner.state.lock().unwrap().nfp.is_empty());

    const SECOND_ID: &str = "FEDCBA9876543210";
    fixture.owner.begin_search(Reply::new(|_| {})).unwrap();
    fixture.owner.scan_amiibo(0, ID, false).unwrap();
    fixture.owner.begin_search(Reply::new(|_| {})).unwrap();
    fixture.owner.scan_amiibo(1, SECOND_ID, false).unwrap();
    fixture.owner.update_nickname(ID, "First").unwrap();
    fixture.owner.update_nickname(SECOND_ID, "Second").unwrap();
    let mut created = direct(
        &creator,
        &mut host,
        0,
        &[AppletId::CABINET.0.to_le_bytes(), [0; 4]].concat(),
        Vec::new(),
    );
    let accessor = created.objects.remove(0).unwrap();
    for bytes in [vec![0; 8], start] {
        let pushed = direct(
            accessor.as_ref(),
            &mut host,
            100,
            &[],
            vec![Arc::new(StorageService::new(bytes, false))],
        );
        assert!(pushed.fault.is_none());
        assert_eq!(pushed.result, 0);
    }
    let handle = direct(accessor.as_ref(), &mut host, 0, &[], Vec::new()).copy_handles[0];
    let event = server.readable_event_from_handle(handle).unwrap();
    let started = direct(accessor.as_ref(), &mut host, 10, &[], Vec::new());
    assert!(started.fault.is_none());
    assert_eq!(started.result, 0);
    let deadline = Instant::now() + Duration::from_secs(2);
    while !event.is_signaled() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(2));
    }
    assert!(event.is_signaled());
    let state = fixture.owner.inner.state.lock().unwrap();
    assert_eq!(
        state.storage.load(ID).unwrap().nickname.as_deref(),
        Some("First")
    );
    assert_eq!(
        state.storage.load(SECOND_ID).unwrap().nickname.as_deref(),
        Some("Cabinet")
    );
    drop(state);
    assert_eq!(
        direct(accessor.as_ref(), &mut host, 30, &[], Vec::new()).result,
        0
    );
    thread.finish().unwrap();
}
fn direct(
    service: &dyn Service,
    host: &mut Host,
    id: u32,
    data: &[u8],
    objects: Vec<ServiceObject>,
) -> ServiceReply {
    let bytes = [0; 8];
    let message = Message::decode(&bytes).unwrap();
    service.dispatch(&mut RequestContext {
        protocol: Protocol::Cmif,
        command_id: id,
        data,
        message: &message,
        objects: objects.into_iter().map(Some).collect(),
        buffers: Vec::new(),
        receive_buffers: Vec::new(),
        host,
        publication: None,
    })
}
#[test]
fn nfc_detection_signals_and_guest_handles_survive_finalize() {
    let fixture = Fixture::new();
    let (mut service, mut host) = fixture.nfp(Permission::User);
    let (_registry, server, mut thread) = receiving_server();
    host.receiving = Some(server.clone());
    let activate_handle = call(&mut service, &mut host, 17, &[0; 4]).copy_handles[0];
    let deactivate_handle = call(&mut service, &mut host, 18, &[0; 4]).copy_handles[0];
    let activate = server.readable_event_from_handle(activate_handle).unwrap();
    let deactivate = server
        .readable_event_from_handle(deactivate_handle)
        .unwrap();
    call(&mut service, &mut host, 3, &[0; 8]);
    assert!(!activate.is_signaled());
    fixture.owner.scan_amiibo(0, ID, false).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while !activate.is_signaled() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(2));
    }
    assert!(activate.is_signaled());
    assert!(!deactivate.is_signaled());
    while !deactivate.is_signaled() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(2));
    }
    assert!(deactivate.is_signaled());
    call(&mut service, &mut host, 1, &[]);
    assert!(fixture.owner.inner.state.lock().unwrap().nfp.is_empty());
    assert!(server.readable_event_from_handle(activate_handle).is_some());
    assert!(deactivate.is_signaled());
    thread.finish().unwrap();
}
fn keys_and_plaintext() -> (RetailKeys, [u8; 160], [u8; 540]) {
    let mut raw = [0; 160];
    for (index, byte) in raw.iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(17);
    }
    raw[31] = 10;
    raw[111] = 7;
    let keys = RetailKeys::from_bytes(&raw).unwrap();
    let mut data = [0; 540];
    for (index, byte) in data.iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(29).wrapping_add(3);
    }
    data[532..].fill(0);
    data[84..91].copy_from_slice(&[1, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd]);
    data[264..266].copy_from_slice(&1u16.to_le_bytes());
    crypto::set_nickname(&mut data, "Original").unwrap();
    (keys, raw, data)
}
#[test]
fn retail_crypto_authenticates_and_keeps_input_file() {
    let fixture = Fixture::new();
    let (keys, raw, plain) = keys_and_plaintext();
    let encrypted = keys.encrypt(plain).unwrap();
    let unlocked = keys.decrypt(&encrypted).unwrap();
    assert_eq!(&unlocked[0xa0..0x208], &plain[0xa0..0x208]);
    assert_eq!(crypto::nickname(&unlocked), "Original");
    let mut corrupt = encrypted;
    corrupt[0x14] ^= 1;
    assert!(keys.decrypt(&corrupt).is_err());
    assert!(RetailKeys::from_bytes(&raw[..159]).is_err());
    assert!(keys.decrypt(&encrypted[..531]).is_err());
    assert_eq!(keys.decrypt(&encrypted[..532]).unwrap(), unlocked);
    fs::write(fixture.root.0.join("key_retail.bin"), raw).unwrap();
    let input = fixture.root.0.join("tag.bin");
    fs::write(&input, &encrypted[..532]).unwrap();
    assert!(fixture.owner.has_amiibo_keys());
    let (mut service, mut host) = fixture.nfp(Permission::User);
    call(&mut service, &mut host, 3, &[0; 8]);
    fixture.owner.scan_amiibo_bin(&input).unwrap();
    assert_eq!(
        fixture.owner.inner.state.lock().unwrap().nfp[0].amiibo_id,
        "0123456789ABCD02"
    );
    let mut mount = vec![0; 12];
    mount.extend(3u32.to_le_bytes());
    call(&mut service, &mut host, 5, &mount);
    let mut open = vec![0; 8];
    open.extend(0xf00du32.to_le_bytes());
    assert_eq!(call(&mut service, &mut host, 7, &open).result, 0);
    assert_eq!(
        call_buffers(
            &mut service,
            &mut host,
            8,
            &[0; 8],
            &[],
            &[(0x400, 216)],
            &[],
            &[]
        )
        .data,
        216u32.to_le_bytes()
    );
    assert_eq!(&host.memory[0x400..0x4d0], &plain[304..512]);
    assert_eq!(&host.memory[0x4d0..0x4d8], &[0; 8]);
    assert_eq!(
        call_buffers(
            &mut service,
            &mut host,
            8,
            &[0; 8],
            &[],
            &[(0x400, 216)],
            &[],
            &[]
        )
        .result,
        0x10073
    );
    host.memory[0x300..0x3d8].fill(0x5a);
    assert_eq!(
        call_buffers(
            &mut service,
            &mut host,
            9,
            &[0; 8],
            &[(0x300, 216)],
            &[],
            &[],
            &[]
        )
        .result,
        0
    );
    let output = fs::read(fixture.root.0.join("tag_modified.bin")).unwrap();
    assert_eq!(output.len(), 540);
    assert_eq!(&keys.decrypt(&output).unwrap()[304..520], &[0x5a; 216]);
    assert_eq!(fs::read(&input).unwrap(), encrypted[..532]);
    fixture.owner.update_nickname(ID, "Changed").unwrap();
    let updated = keys
        .decrypt(&fs::read(fixture.root.0.join("tag_modified.bin")).unwrap())
        .unwrap();
    assert_eq!(crypto::nickname(&updated), "Changed");
    // A nickname write preserves the figure's latest application area.
    assert_eq!(&updated[304..520], &[0x5a; 216]);
    assert!(fixture.owner.update_nickname(ID, "elevenunits").is_err());
}
#[test]
fn mifare_reads_mask_keys_and_writes_keep_supported_commands() {
    let fixture = Fixture::new();
    let mut service = session(Arc::new(MifareService::new(fixture.owner.clone())));
    let mut host = Host {
        memory: vec![0xcc; 0x3000],
        ..Default::default()
    };
    let (_registry, server, mut thread) = receiving_server();
    host.receiving = Some(server.clone());
    call(&mut service, &mut host, 0, &[]);
    assert_eq!(call(&mut service, &mut host, 5, &[0; 8]).result, 0x82a1);
    call(&mut service, &mut host, 3, &[0; 8]);
    fixture.owner.scan_mifare(0, (0..64).collect()).unwrap();
    let info = call_buffers(
        &mut service,
        &mut host,
        7,
        &[0; 8],
        &[],
        &[],
        &[],
        &[(0x400, 0x58)],
    );
    assert_eq!(info.result, 0);
    assert_eq!(
        &host.memory[0x1000..0x100b],
        &[0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 4]
    );
    assert_eq!(&host.memory[0x1020..0x1028], &[1, 0, 0, 0, 64, 0, 0, 0]);
    host.memory[0x300..0x330].fill(0);
    host.memory[0x300] = 3;
    host.memory[0x308] = 0x30;
    host.memory[0x318] = 1;
    host.memory[0x320] = 0x61;
    let read = call_buffers(
        &mut service,
        &mut host,
        5,
        &[0; 8],
        &[(0x300, 48)],
        &[(0x400, 48)],
        &[],
        &[],
    );
    assert_eq!(read.result, 0);
    assert_eq!(&host.memory[0x406..0x40a], &[54, 55, 56, 57]);
    assert_eq!(&host.memory[0x400..0x406], &[0; 6]);
    assert_eq!(host.memory[0x410], 3);
    assert_eq!(&host.memory[0x418..0x430], &[0; 24]);
    host.memory[0x300..0x328].fill(0);
    host.memory[0x300..0x310].fill(0x5a);
    host.memory[0x310] = 3;
    host.memory[0x318] = 0x60;
    assert_eq!(
        call_buffers(
            &mut service,
            &mut host,
            6,
            &[0; 8],
            &[(0x300, 40)],
            &[],
            &[],
            &[]
        )
        .result,
        0
    );
    assert_eq!(
        &fixture.owner.inner.state.lock().unwrap().mifare[0]
            .data
            .as_ref()
            .unwrap()[48..64],
        &[0x5a; 16]
    );
    thread.finish().unwrap();
}
