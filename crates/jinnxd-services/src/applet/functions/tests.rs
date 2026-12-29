use super::*;
use crate::application::tests::{
    Directory, Host, call, call_buffers, launch_content, programs, receiving_server, session,
};
use jinnxd_filesystem::{EmulatedStorage, SaveRepository};
use jinnxd_ipc::{CmifAlignment, DispatchOutcome, Message, ServiceResponse, ServiceSession};

type BufferDescriptors<'a> = &'a [(u32, u32)];

const PID: u64 = 0x51;
const PROGRAM: u64 = 0x0100000000010000;
const USER: [u8; 16] = [7, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0];

#[derive(Default)]
struct RecordedTransitions(Mutex<Vec<(u32, u64)>>);
impl ProgramTransition for RecordedTransitions {
    fn execute_program(&self, kind: u32, value: u64) -> Result<(), ServiceFault> {
        self.0.lock().unwrap().push((kind, value));
        Ok(())
    }
}

struct Fixture {
    _root: Directory,
    repository: Arc<SaveRepository>,
    channel: Arc<InMemoryUserChannel>,
    transitions: Arc<RecordedTransitions>,
    settings: Arc<RwLock<SettingsState>>,
    applet: Arc<crate::applet::state::AppletState>,
    session: ServiceSession,
    host: Host,
}
impl Fixture {
    fn new(nacp: [u8; 0x4000], with_transition: bool) -> Self {
        Self::with_final_program(nacp, with_transition, PROGRAM)
    }
    fn with_final_program(nacp: [u8; 0x4000], with_transition: bool, final_program: u64) -> Self {
        let root = Directory::new();
        let repository = Arc::new(SaveRepository::new(Arc::new(
            EmulatedStorage::new(&root.0).unwrap(),
        )));
        let saves = Arc::new(ApplicationSaveData::new(
            repository.clone(),
            Default::default(),
            Default::default(),
            repository.storage(),
            Arc::new(AtomicBool::new(true)),
            jinnxd_content::GuestTarget::Nx1,
        ));
        let programs = programs();
        let mut launch = launch_content(PROGRAM, nacp);
        let mut npdm = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../jinnxd-content/src/npdm/homebrew.npdm"
        ))
        .to_vec();
        let aci = u32::from_le_bytes(npdm[0x70..0x74].try_into().unwrap()) as usize;
        npdm[aci + 0x10..aci + 0x18].copy_from_slice(&final_program.to_le_bytes());
        Arc::get_mut(&mut launch).unwrap().metadata =
            jinnxd_catalog::ProgramMetadata::from_bytes(npdm).unwrap();
        programs.register(PID, launch, true);
        let channel = Arc::new(InMemoryUserChannel::default());
        let transitions = Arc::new(RecordedTransitions::default());
        let settings = Arc::new(RwLock::new(SettingsState::default()));
        let applet = Arc::new(crate::applet::state::AppletState::boot(
            &crate::tests::fixture_wake(),
        ));
        let factory = application_functions_factory(ApplicationFunctionsContext {
            wake: crate::tests::fixture_wake(),
            programs,
            accounts: Arc::new(AccountStore::open(&root.0, None).unwrap()),
            settings: settings.clone(),
            saves,
            user_channel: channel.clone(),
            program_transition: with_transition
                .then(|| transitions.clone() as Arc<dyn ProgramTransition>),
            jit: None,
            applet: applet.clone(),
            target: jinnxd_content::GuestTarget::Nx2,
        });
        Self {
            _root: root,
            repository,
            channel,
            transitions,
            settings,
            applet,
            session: session(factory(PID)),
            host: Host {
                memory: vec![0; 0x1000],
                ..Host::default()
            },
        }
    }
    fn call(&mut self, command: u32, data: &[u8]) -> ServiceReply {
        call(&mut self.session, &mut self.host, command, data)
    }
    fn outcome(&mut self, command: u32, data: &[u8]) -> DispatchOutcome {
        self.domain(None, command, data, &[])
    }
    /// Sends a request; once converted to a domain, through object `domain`.
    fn domain(
        &mut self,
        domain: Option<u32>,
        command: u32,
        data: &[u8],
        objects: &[u32],
    ) -> DispatchOutcome {
        self.domain_buffers(domain, command, data, objects, (&[], &[]))
    }
    fn domain_buffers(
        &mut self,
        domain: Option<u32>,
        command: u32,
        data: &[u8],
        objects: &[u32],
        buffers: (BufferDescriptors<'_>, BufferDescriptors<'_>),
    ) -> DispatchOutcome {
        let (send, receive) = buffers;
        let start = 8 + (send.len() + receive.len()) * 12;
        let domain_start = start.next_multiple_of(16);
        let header = if domain.is_some() { 16 } else { 0 };
        let payload = 16 + data.len();
        let raw =
            (domain_start - start + header + payload + objects.len() * 4 + 16).next_multiple_of(4);
        let mut wire = vec![0; start + raw];
        wire[..4].copy_from_slice(
            &(4u32 | ((send.len() as u32) << 20) | ((receive.len() as u32) << 24)).to_le_bytes(),
        );
        wire[4..8].copy_from_slice(&((raw / 4) as u32).to_le_bytes());
        for (i, &(address, size)) in send.iter().chain(receive).enumerate() {
            let at = 8 + i * 12;
            wire[at..at + 4].copy_from_slice(&size.to_le_bytes());
            wire[at + 4..at + 8].copy_from_slice(&address.to_le_bytes());
        }
        if let Some(object) = domain {
            wire[domain_start] = 1;
            wire[domain_start + 1] = objects.len() as u8;
            wire[domain_start + 2..domain_start + 4]
                .copy_from_slice(&(payload as u16).to_le_bytes());
            wire[domain_start + 4..domain_start + 8].copy_from_slice(&object.to_le_bytes());
            for (i, id) in objects.iter().enumerate() {
                let at = domain_start + header + payload + i * 4;
                wire[at..at + 4].copy_from_slice(&id.to_le_bytes());
            }
        }
        let cmif = domain_start + header;
        wire[cmif..cmif + 4].copy_from_slice(b"SFCI");
        wire[cmif + 8..cmif + 12].copy_from_slice(&command.to_le_bytes());
        wire[cmif + 16..cmif + 16 + data.len()].copy_from_slice(data);
        let message = Message::decode(&wire).unwrap();
        self.session
            .dispatch(&message, CmifAlignment::MessageStart, &mut self.host)
    }
    fn write_accessor(&mut self, object: u32, data: &[u8]) {
        self.host.memory[0x100..0x100 + data.len()].copy_from_slice(data);
        let reply = response(self.domain_buffers(
            Some(object),
            10,
            &0u64.to_le_bytes(),
            &[],
            (&[(0x100, data.len() as u32)], &[]),
        ));
        assert_eq!(reply.reply.result, 0);
    }
    fn read_accessor(&mut self, object: u32, size: usize) -> Vec<u8> {
        let reply = response(self.domain_buffers(
            Some(object),
            11,
            &0u64.to_le_bytes(),
            &[],
            (&[], &[(0x200, size as u32)]),
        ));
        assert_eq!(reply.reply.result, 0);
        self.host.memory[0x200..0x200 + size].to_vec()
    }
    fn close_domain_object(&mut self, object: u32) {
        let mut wire = vec![0; 32];
        wire[..4].copy_from_slice(&4u32.to_le_bytes());
        wire[4..8].copy_from_slice(&6u32.to_le_bytes());
        wire[16] = 2;
        wire[20..24].copy_from_slice(&object.to_le_bytes());
        let message = Message::decode(&wire).unwrap();
        let reply = response(self.session.dispatch(
            &message,
            CmifAlignment::MessageStart,
            &mut self.host,
        ));
        assert_eq!(reply.reply.result, 0);
    }
    fn convert_to_domain(&mut self) -> u32 {
        let mut wire = vec![0; 40];
        wire[..4].copy_from_slice(&5u32.to_le_bytes());
        wire[4..8].copy_from_slice(&8u32.to_le_bytes());
        wire[16..20].copy_from_slice(b"SFCI");
        let message = Message::decode(&wire).unwrap();
        let reply = response(self.session.dispatch(
            &message,
            CmifAlignment::MessageStart,
            &mut self.host,
        ));
        u32::from_le_bytes(reply.reply.data[..4].try_into().unwrap())
    }
    /// Pops a launch parameter and reads the returned storage back.
    fn pop_launch_parameter(&mut self, kind: u32) -> Result<Vec<u8>, u32> {
        let reply = self.call(1, &kind.to_le_bytes());
        if reply.result != 0 {
            return Err(reply.result);
        }
        let mut storage = self.host.sessions.remove(0);
        call(&mut storage, &mut self.host, 0, &[]);
        let mut accessor = self.host.sessions.remove(0);
        let size = call(&mut accessor, &mut self.host, 0, &[]).data;
        let size = i64::from_le_bytes(size.try_into().unwrap()) as usize;
        let read = call_buffers(
            &mut accessor,
            &mut self.host,
            11,
            &0u64.to_le_bytes(),
            &[],
            &[(0x100, size as u32)],
            &[],
            &[],
        );
        assert_eq!(read.result, 0);
        Ok(self.host.memory[0x100..0x100 + size].to_vec())
    }
    fn saves(&self, kind: u8) -> usize {
        self.repository
            .list(1)
            .unwrap()
            .iter()
            .filter(|(key, _)| key.kind() == kind && key.program_id() == PROGRAM)
            .count()
    }
}
fn response(outcome: DispatchOutcome) -> ServiceResponse {
    match outcome {
        DispatchOutcome::Reply(reply) => reply,
        _ => panic!("expected a reply"),
    }
}
fn nacp() -> [u8; 0x4000] {
    let mut nacp = [0; 0x4000];
    nacp[0x302c..0x3030].copy_from_slice(&4u32.to_le_bytes()); // Japanese only
    nacp[0x3060..0x3065].copy_from_slice(b"1.2.3");
    nacp[0x3078..0x3080].copy_from_slice(&PROGRAM.to_le_bytes());
    nacp[0x3080..0x3088].copy_from_slice(&0x100000i64.to_le_bytes());
    nacp[0x3088..0x3090].copy_from_slice(&0x100000i64.to_le_bytes());
    nacp[0x3090..0x3098].copy_from_slice(&0x80000i64.to_le_bytes());
    nacp[0x3098..0x30a0].copy_from_slice(&0x80000i64.to_le_bytes());
    nacp[0x3180..0x3188].copy_from_slice(&0x400000i64.to_le_bytes());
    nacp[0x3188..0x318a].copy_from_slice(&1u16.to_le_bytes());
    nacp
}

#[test]
fn launch_parameter_uses_last_user_and_rejects_other_kinds() {
    let mut fixture = Fixture::new(nacp(), false);
    let data = fixture.pop_launch_parameter(2).unwrap();
    assert_eq!(data.len(), 0x88);
    assert_eq!(data[..8], [0xca, 0x97, 0x94, 0xc7, 1, 0, 0, 0]);
    assert_eq!(data[8..24], UserId::DEFAULT.to_bytes());
    assert!(data[24..].iter().all(|byte| *byte == 0));
    assert_eq!(fixture.pop_launch_parameter(1), Err(NOT_AVAILABLE));
    assert_eq!(fixture.pop_launch_parameter(4), Err(OBJECT_INVALID));
    assert!(matches!(
        fixture.outcome(1, &3u32.to_le_bytes()),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
}

#[test]
fn ensure_save_creates_once_and_sizes_follow_extension() {
    let mut fixture = Fixture::new(nacp(), false);
    let reply = fixture.call(20, &USER);
    assert_eq!((reply.result, reply.data), (0, 0i64.to_le_bytes().to_vec()));
    assert_eq!((fixture.saves(1), fixture.saves(3)), (1, 1));
    let account = fixture.repository.list(1).unwrap();
    let (key, _) = account.iter().find(|(key, _)| key.kind() == 1).unwrap();
    assert_eq!(key.0[8..24], USER);
    assert_eq!(fixture.call(20, &USER).result, 0);
    assert_eq!(fixture.call(20, &[0; 16]).result, 0);
    assert_eq!((fixture.saves(1), fixture.saves(3)), (1, 1));

    let mut request = vec![1, 0, 0, 0, 0, 0, 0, 0];
    request.extend(USER);
    assert_eq!(fixture.call(26, &request).data, pair(0x100000, 0x100000));
    let mut extend = request.clone();
    extend.extend(pair(0x300000, 0x200000));
    assert_eq!(fixture.call(25, &extend).data, 0u32.to_le_bytes());
    assert_eq!(fixture.call(26, &request).data, pair(0x300000, 0x200000));
    assert_eq!(fixture.call(28, &[]).data, pair(0x300000, 0x200000));
}

#[test]
fn ensure_save_uses_final_npdm_id_after_exefs_mods() {
    const FINAL: u64 = PROGRAM + 0x123;
    let mut fixture = Fixture::with_final_program(nacp(), false, FINAL);
    assert_eq!(fixture.call(20, &USER).result, 0);
    let saves = fixture.repository.list(1).unwrap();
    let account = saves.iter().find(|(key, _)| key.kind() == 1).unwrap();
    let device = saves.iter().find(|(key, _)| key.kind() == 3).unwrap();
    for (key, _) in [account, device] {
        assert_eq!(key.program_id(), FINAL & !0xf);
    }
    let (_, value) = account;
    assert_eq!(
        fixture
            .repository
            .read_extra_data(1, value.save_id(), 1)
            .unwrap()
            .owner_id(),
        PROGRAM,
        "the NACP save owner is independent of the final application ID"
    );
}

#[test]
fn cache_storage_uses_final_npdm_id_after_exefs_mods() {
    const FINAL: u64 = PROGRAM + 0x123;
    let mut fixture = Fixture::with_final_program(nacp(), false, FINAL);
    let mut request = 0u64.to_le_bytes().to_vec();
    request.extend(pair(0x10000, 0x10000));
    assert_eq!(fixture.call(27, &request).result, 0);
    let caches = fixture.repository.list(4).unwrap();
    let (key, _) = caches.iter().find(|(key, _)| key.kind() == 5).unwrap();
    assert_eq!(key.program_id(), FINAL & !0xf);
}

#[test]
fn cache_storage_uses_sd_and_reports_limit_or_existing_index() {
    let mut fixture = Fixture::new(nacp(), false);
    let request = |index: u64, size: i64| {
        let mut data = index.to_le_bytes().to_vec();
        data.extend(pair(size, 0x10000));
        data
    };
    assert_eq!(
        fixture.call(27, &request(2, 0x10000)).result,
        (6070 << 9) | 2
    );
    assert_eq!(
        fixture.call(27, &request(0, 0x400000)).result,
        (6069 << 9) | 2
    );
    let created = fixture.call(27, &request(1, 0x10000));
    assert_eq!((created.result, created.data), (0, pair(2, 0)));
    let caches = |fixture: &Fixture| {
        fixture
            .repository
            .list(4)
            .unwrap()
            .iter()
            .filter(|(key, _)| key.kind() == 5)
            .count()
    };
    assert_eq!(caches(&fixture), 1);
    assert_eq!(
        fixture.call(27, &request(1, 0x10000)).result,
        (3003 << 9) | 2
    );
    // The size limit check adds the sizes with signed wrap-around.
    assert_eq!(fixture.call(27, &request(0, i64::MAX)).result, 0);
    assert_eq!(caches(&fixture), 2);
}

#[test]
fn user_channel_round_trips_and_switch_updates_previous_index() {
    let mut fixture = Fixture::new(nacp(), true);
    fixture
        .channel
        .push(Arc::new(Mutex::new(b"first".to_vec())));
    fixture
        .channel
        .push(Arc::new(Mutex::new(b"second".to_vec())));
    let domain = fixture.convert_to_domain();
    let popped = response(fixture.domain(Some(domain), 1, &1u32.to_le_bytes(), &[]));
    let storage = popped.domain_objects.unwrap()[0];
    assert_eq!(&*fixture.channel.pop().unwrap().lock().unwrap(), b"first");
    assert!(fixture.channel.is_empty());
    let unpopped = response(fixture.domain(Some(domain), 122, &[], &[storage]));
    assert_eq!(unpopped.reply.result, 0);
    assert_eq!(&*fixture.channel.pop().unwrap().lock().unwrap(), b"second");
    fixture
        .channel
        .push(Arc::new(Mutex::new(b"third".to_vec())));
    response(fixture.domain(Some(domain), 121, &[], &[]));
    assert!(fixture.channel.is_empty());

    let previous = |fixture: &mut Fixture| {
        let reply = response(fixture.domain(Some(domain), 123, &[], &[])).reply;
        i32::from_le_bytes(reply.data.try_into().unwrap())
    };
    assert_eq!(previous(&mut fixture), -1);
    let mut execute = 0u64.to_le_bytes().to_vec();
    execute.extend(2u64.to_le_bytes());
    response(fixture.domain(Some(domain), 120, &execute, &[]));
    assert_eq!(previous(&mut fixture), 0);
    assert_eq!(
        (fixture.channel.index(), fixture.channel.should_restart()),
        (2, true)
    );
    let restart = response(fixture.domain(Some(domain), 12, &0u64.to_le_bytes(), &[]));
    assert_eq!(restart.reply.result, 0);
    assert_eq!(previous(&mut fixture), 2);
    assert_eq!(
        *fixture.transitions.0.lock().unwrap(),
        [
            (ProgramSpecifyKind::ExecuteProgram as u32, 2),
            (ProgramSpecifyKind::RestartProgram as u32, 0)
        ]
    );
    execute[0] = 1;
    assert!(matches!(
        fixture.domain(Some(domain), 120, &execute, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(fixture.transitions.0.lock().unwrap().len(), 2);
}

#[test]
fn program_switch_without_host_transition_keeps_channel() {
    let mut fixture = Fixture::new(nacp(), false);
    let mut execute = 0u64.to_le_bytes().to_vec();
    execute.extend(3u64.to_le_bytes());
    assert!(matches!(
        fixture.outcome(120, &execute),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));
    assert_eq!(
        (fixture.channel.index(), fixture.channel.previous_index()),
        (0, -1)
    );
    assert!(!fixture.channel.should_restart());
}

#[test]
fn desired_language_uses_first_supported_title_fallback() {
    let mut fixture = Fixture::new(nacp(), false);
    fixture.settings.write().unwrap().language_code = language_code(1).unwrap();
    assert_eq!(
        fixture.call(21, &[]).data,
        language_code(0).unwrap().to_le_bytes()
    );
    fixture.settings.write().unwrap().language_code = language_code(0).unwrap();
    assert_eq!(
        fixture.call(21, &[]).data,
        language_code(0).unwrap().to_le_bytes()
    );
    let mut unsupported = nacp();
    unsupported[0x302c..0x3030].copy_from_slice(&0u32.to_le_bytes());
    let mut fixture = Fixture::new(unsupported, false);
    fixture.settings.write().unwrap().language_code = language_code(3).unwrap();
    assert_eq!(
        fixture.call(21, &[]).data,
        language_code(3).unwrap().to_le_bytes()
    );
    let version = fixture.call(23, &[]).data;
    assert_eq!(&version[..6], b"1.2.3\0");
    assert_eq!(version.len(), 16);
}

#[test]
fn application_events_export_once() {
    let (_registry, server, mut thread) = receiving_server();
    let mut fixture = Fixture::new(nacp(), false);
    fixture.host.receiving = Some(server.clone());
    let first = fixture.call(130, &[]).copy_handles;
    assert_eq!(fixture.call(130, &[]).copy_handles, first);
    let second = fixture.call(140, &[]).copy_handles;
    assert_ne!(second, first);
    assert!(
        !server
            .readable_event_from_handle(second[0])
            .unwrap()
            .is_signaled()
    );
    assert_eq!(fixture.call(141, &[]).result, NOT_AVAILABLE);
    // 210 signals at each operation mode change.
    let refresh = fixture.call(210, &[]).copy_handles;
    let refresh = server.readable_event_from_handle(refresh[0]).unwrap();
    assert!(!refresh.is_signaled());
    fixture.applet.change_operation_mode();
    assert!(refresh.is_signaled());
    drop(fixture);
    thread.finish().unwrap();
}

#[test]
fn user_channel_keeps_aliases_across_unpop_and_pop() {
    let mut fixture = Fixture::new(nacp(), false);
    fixture.channel.push(Arc::new(Mutex::new(b"seed".to_vec())));
    let functions = fixture.convert_to_domain();
    let storage = response(fixture.domain(Some(functions), 1, &1u32.to_le_bytes(), &[]))
        .domain_objects
        .unwrap()[0];
    let retained = response(fixture.domain(Some(storage), 0, &[], &[]))
        .domain_objects
        .unwrap()[0];
    assert_eq!(
        response(fixture.domain(Some(functions), 122, &[], &[storage]))
            .reply
            .result,
        0
    );
    fixture.write_accessor(retained, b"live");
    let popped = response(fixture.domain(Some(functions), 1, &1u32.to_le_bytes(), &[]))
        .domain_objects
        .unwrap()[0];
    let accessor = response(fixture.domain(Some(popped), 0, &[], &[]))
        .domain_objects
        .unwrap()[0];
    assert_eq!(fixture.read_accessor(accessor, 4), b"live");
    fixture.write_accessor(accessor, b"back");
    assert_eq!(fixture.read_accessor(retained, 4), b"back");
    assert!(fixture.channel.is_empty());
    assert_eq!(
        response(fixture.domain(Some(functions), 122, &[], &[popped]))
            .reply
            .result,
        0
    );
    assert_eq!(
        response(fixture.domain(Some(functions), 121, &[], &[]))
            .reply
            .result,
        0
    );
    fixture.close_domain_object(storage);
    fixture.close_domain_object(popped);
    // Clearing the channel and closing both storage wrappers must leave the
    // retained accessors sharing their live backing.
    fixture.write_accessor(accessor, b"kept");
    assert_eq!(fixture.read_accessor(retained, 4), b"kept");
}
