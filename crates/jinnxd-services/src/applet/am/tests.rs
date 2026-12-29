//! AM requests through real HLE sessions and a receiving kernel process.
use super::{AmEnvironment, ProxyRoot, ProxyRootKind, result};
use crate::applet::{
    am_hle_registrations,
    configured::{AppletAnswers, ConfiguredProvider},
    context::AppletContext,
    provider::AppletProvider,
    seams::{Backlight, Capture, DisplayLayers, Seams, Unavailable},
    state::AppletState,
};
use crate::application::{
    AccountStore,
    empty::EmptyService,
    tests::{Host, call, call_outcome, call_pid_outcome, receiving_server, session},
};
use crate::system::{power::PerformanceState, settings::SettingsState};
use jinnxd_ipc::{DispatchOutcome, ServiceFault, ServiceReply, ServiceSession};
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicUsize, Ordering},
};

const PID: u64 = 0x51;

struct Fixture {
    env: Arc<AmEnvironment>,
    host: Host,
    thread: jinnxd_kernel::HostedThread,
    _registry: jinnxd_kernel::ProcessRegistry,
    root: std::path::PathBuf,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let result = self.thread.finish();
        let _ = std::fs::remove_dir_all(&self.root);
        if !std::thread::panicking() {
            result.unwrap();
        }
    }
}

impl Fixture {
    fn new(seams: Seams) -> Self {
        Self::with_functions(seams, None)
    }
    /// A docked launch: docked settings and the boost performance mode, as the
    /// runtime sets them from the docked option.
    fn docked(seams: Seams) -> Self {
        let f = Self::new(seams);
        f.env.settings.write().unwrap().docked = true;
        f.env.performance.lock().unwrap().mode = 1;
        f
    }
    fn with_functions(seams: Seams, functions: Option<super::ApplicationFunctionsFactory>) -> Self {
        Self::build(seams, functions, |accounts| {
            Arc::new(ConfiguredProvider::new(AppletAnswers::default(), accounts))
        })
    }
    /// Applets share the environment's settings and seams, as the runtime
    /// composition does.
    fn build(
        seams: Seams,
        functions: Option<super::ApplicationFunctionsFactory>,
        provider: impl FnOnce(Arc<AccountStore>) -> Arc<dyn AppletProvider>,
    ) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "applet-am-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let (registry, server, thread) = receiving_server();
        let state = Arc::new(AppletState::boot(&crate::tests::fixture_wake()));
        let accounts = Arc::new(AccountStore::open(&root, None).unwrap());
        let provider = provider(accounts.clone());
        let settings = Arc::new(RwLock::new(SettingsState::default()));
        let env = Arc::new(AmEnvironment {
            applets: AppletContext::composed(
                &server,
                provider,
                accounts,
                state.clone(),
                settings.clone(),
                seams.clone(),
            ),
            programs: crate::application::tests::programs(),
            state,
            settings,
            performance: Arc::new(Mutex::new(PerformanceState::default())),
            seams,
            application_functions: functions,
            target: jinnxd_content::GuestTarget::Nx1,
            graphics: None,
        });
        let host = Host {
            receiving: Some(server),
            ..Host::default()
        };
        Self {
            env,
            host,
            thread,
            _registry: registry,
            root,
        }
    }
    fn root(&self, name: &[u8; 8]) -> ServiceSession {
        let kind = match name {
            b"appletOE" => ProxyRootKind::Application,
            _ => ProxyRootKind::AllSystemApplets,
        };
        session(Arc::new(ProxyRoot::new(self.env.clone(), kind)))
    }
    /// Opens a proxy through `root` command `id` with a PID descriptor.
    fn proxy(&mut self, root: &[u8; 8], id: u32) -> ServiceSession {
        let mut root = self.root(root);
        let DispatchOutcome::Reply(reply) =
            call_pid_outcome(&mut root, &mut self.host, id, PID, &[])
        else {
            panic!("proxy open failed");
        };
        assert_eq!(reply.reply.result, 0);
        self.host.sessions.pop().unwrap()
    }
    fn child(&mut self, parent: &mut ServiceSession, id: u32) -> ServiceSession {
        let reply = call(parent, &mut self.host, id, &[]);
        assert_eq!(reply.result, 0);
        self.host.sessions.pop().unwrap()
    }
    fn call(&mut self, target: &mut ServiceSession, id: u32, data: &[u8]) -> ServiceReply {
        call(target, &mut self.host, id, data)
    }
    fn fault(&mut self, target: &mut ServiceSession, id: u32, data: &[u8]) -> ServiceFault {
        match call_outcome(target, &mut self.host, id, data) {
            DispatchOutcome::Fault(fault) => fault,
            _ => panic!("expected a host fault"),
        }
    }
    fn readable(&self, handle: u32) -> Arc<jinnxd_kernel::ReadableEvent> {
        self.host
            .receiving
            .as_ref()
            .unwrap()
            .readable_event_from_handle(handle)
            .unwrap()
    }
}

fn unavailable_owner(fault: ServiceFault) -> String {
    match fault {
        ServiceFault::Native(error) => error.downcast_ref::<Unavailable>().unwrap().0.to_owned(),
        _ => panic!("expected a native fault"),
    }
}

fn word(reply: &ServiceReply) -> u32 {
    u32::from_le_bytes(reply.data[..4].try_into().unwrap())
}

#[test]
fn application_gets_focus_state_changed_when_notified() {
    let mut f = Fixture::new(Seams::default());
    let mut proxy = f.proxy(b"appletOE", 0);
    let mut common = f.child(&mut proxy, 0);

    let handle = f.call(&mut common, 0, &[]).copy_handles[0];
    assert_eq!(f.call(&mut common, 0, &[]).copy_handles, [handle]);
    let event = f.readable(handle);
    assert!(event.is_signaled());
    assert_eq!(f.call(&mut common, 9, &[]).data, [1]);
    // An application gets FocusStateChanged alone, never ChangeIntoForeground.
    assert_eq!(word(&f.call(&mut common, 1, &[])), 15);
    assert!(!event.is_signaled());
    let empty = f.call(&mut common, 1, &[]);
    assert_eq!((empty.result, empty.data.len()), (result::NO_MESSAGES, 0));

    let resolution = f.call(&mut common, 61, &[]).copy_handles[0];
    let resolution = f.readable(resolution);
    assert!(!resolution.is_signaled());
    assert_eq!(f.call(&mut common, 5, &[]).data, [0]);
    assert_eq!(
        f.call(&mut common, 60, &[]).data,
        [0x00, 5, 0, 0, 0xd0, 2, 0, 0]
    );

    // Each getter caches its own handle to the shared message event.
    let mut other = f.child(&mut proxy, 0);
    let other_handle = f.call(&mut other, 0, &[]).copy_handles[0];
    assert_ne!(other_handle, handle);
    f.env.state.return_focus();
    assert!(f.readable(other_handle).is_signaled());
    assert_eq!(word(&f.call(&mut other, 1, &[])), 15);
    // A finished library applet sends no ChangeIntoForeground.
    let empty = f.call(&mut other, 1, &[]);
    assert_eq!((empty.result, empty.data.len()), (result::NO_MESSAGES, 0));

    // With SetFocusHandlingMode's notify flag off, a focus change stays
    // pending without a message until the flag is set again.
    let mut controller = f.child(&mut proxy, 1);
    assert_eq!(f.call(&mut controller, 13, &[0, 0, 1]).result, 0);
    f.env.state.return_focus();
    assert!(!event.is_signaled());
    let empty = f.call(&mut common, 1, &[]);
    assert_eq!((empty.result, empty.data.len()), (result::NO_MESSAGES, 0));
    assert_eq!(f.call(&mut controller, 13, &[1, 0, 1]).result, 0);
    assert!(event.is_signaled());
    assert_eq!(word(&f.call(&mut common, 1, &[])), 15);
    assert!(!event.is_signaled());
}

#[test]
fn docked_launch_reports_docked_mode_performance_and_resolution() {
    let mut f = Fixture::docked(Seams::default());
    let mut proxy = f.proxy(b"appletOE", 0);
    let mut common = f.child(&mut proxy, 0);
    assert_eq!(f.call(&mut common, 5, &[]).data, [1]);
    assert_eq!(f.call(&mut common, 6, &[]).data, 1u32.to_le_bytes());
    assert_eq!(f.call(&mut common, 91, &[]).data, 0x20004u32.to_le_bytes());
    assert_eq!(
        f.call(&mut common, 60, &[]).data,
        [0x80, 7, 0, 0, 0x38, 4, 0, 0]
    );
}

/// Docking or undocking while the game runs changes what AM reports and
/// gives the application `OperationModeChanged` and
/// `PerformanceModeChanged` while it receives them; setting the current mode
/// sends nothing.
#[test]
fn operation_mode_change_notifies_the_application() {
    let mut f = Fixture::new(Seams::default());
    let mode = crate::applet::operation_mode::OperationMode {
        settings: f.env.settings.clone(),
        performance: f.env.performance.clone(),
        hid: crate::tests::hid_state(),
        applet: f.env.state.clone(),
    };
    let mut proxy = f.proxy(b"appletOE", 0);
    let mut common = f.child(&mut proxy, 0);
    let messages = f.call(&mut common, 0, &[]).copy_handles[0];
    let messages = f.readable(messages);
    let resolution = f.call(&mut common, 61, &[]).copy_handles[0];
    let resolution = f.readable(resolution);
    assert_eq!(word(&f.call(&mut common, 1, &[])), 15);

    mode.set_docked(true);
    assert!(messages.is_signaled());
    assert!(resolution.is_signaled());
    assert_eq!(word(&f.call(&mut common, 1, &[])), 30);
    assert_eq!(word(&f.call(&mut common, 1, &[])), 31);
    assert!(!messages.is_signaled());
    assert_eq!(f.call(&mut common, 5, &[]).data, [1]);
    assert_eq!(f.call(&mut common, 6, &[]).data, 1u32.to_le_bytes());
    resolution.clear();
    mode.set_docked(true);
    assert!(!resolution.is_signaled());
    assert_eq!(f.call(&mut common, 1, &[]).result, result::NO_MESSAGES);

    let mut controller = f.child(&mut proxy, 1);
    assert_eq!(f.call(&mut controller, 11, &[0]).result, 0);
    assert_eq!(f.call(&mut controller, 12, &[0]).result, 0);
    mode.set_docked(false);
    assert!(resolution.is_signaled());
    assert!(!messages.is_signaled());
    assert_eq!(f.call(&mut common, 1, &[]).result, result::NO_MESSAGES);
    assert_eq!(f.call(&mut common, 5, &[]).data, [0]);
    assert_eq!(f.call(&mut common, 6, &[]).data, 0u32.to_le_bytes());
}

#[test]
fn common_state_checks_boost_and_updates_lbl_on_vr_change() {
    #[derive(Default)]
    struct Lbl(Mutex<Vec<bool>>);
    impl Backlight for Lbl {
        fn set_vr_mode(&self, enabled: bool) -> Result<(), ServiceFault> {
            self.0.lock().unwrap().push(enabled);
            Ok(())
        }
    }
    let lbl = Arc::new(Lbl::default());
    let mut f = Fixture::new(Seams {
        backlight: Some(lbl.clone()),
        ..Seams::default()
    });
    let mut proxy = f.proxy(b"appletOE", 0);
    let mut common = f.child(&mut proxy, 0);
    assert_eq!(
        f.call(&mut common, 66, &2u32.to_le_bytes()).result,
        result::INVALID_PARAMETERS
    );
    assert_eq!(f.call(&mut common, 66, &1u32.to_le_bytes()).result, 0);
    assert_eq!(f.env.performance.lock().unwrap().cpu_boost, 1);
    f.call(&mut common, 51, &[1]);
    f.call(&mut common, 53, &[]);
    assert_eq!(f.call(&mut common, 50, &[]).data, [1]);
    f.call(&mut common, 54, &[]);
    f.call(&mut common, 51, &[0]);
    assert_eq!(*lbl.0.lock().unwrap(), [true, false]);
    f.env.settings.write().unwrap().region = 4;
    assert_eq!(f.call(&mut common, 300, &[]).data, [2]);

    let mut f = Fixture::new(Seams::default());
    let mut proxy = f.proxy(b"appletOE", 0);
    let mut common = f.child(&mut proxy, 0);
    assert!(unavailable_owner(f.fault(&mut common, 53, &[])).contains("lbl"));
    // The field changes before the lbl call.
    assert_eq!(f.call(&mut common, 50, &[]).data, [1]);
}

#[test]
fn self_controller_tracks_fatal_sections_events_and_inputs() {
    let mut f = Fixture::new(Seams::default());
    let mut proxy = f.proxy(b"appletOE", 0);
    let mut controller = f.child(&mut proxy, 1);
    assert_eq!(
        f.call(&mut controller, 4, &[]).result,
        result::UNBALANCED_FATAL_SECTION
    );
    f.call(&mut controller, 3, &[]);
    f.call(&mut controller, 3, &[]);
    assert_eq!(f.call(&mut controller, 4, &[]).result, 0);
    assert_eq!(f.call(&mut controller, 4, &[]).result, 0);
    assert_eq!(
        f.call(&mut controller, 4, &[]).result,
        result::UNBALANCED_FATAL_SECTION
    );

    let launchable = f.call(&mut controller, 9, &[]).copy_handles[0];
    let event = f.readable(launchable);
    assert!(event.is_signaled());
    event.clear();
    assert_eq!(f.call(&mut controller, 9, &[]).copy_handles, [launchable]);
    assert!(event.is_signaled());

    let tick = f.call(&mut controller, 91, &[]).copy_handles[0];
    assert!(f.readable(tick).is_signaled());
    assert_eq!(f.call(&mut controller, 91, &[]).copy_handles, [tick]);
    assert_eq!(f.call(&mut controller, 90, &[]).data, [0; 8]);

    f.call(&mut controller, 62, &7u32.to_le_bytes());
    assert_eq!(f.call(&mut controller, 63, &[]).data, 7u32.to_le_bytes());
    assert_eq!(f.call(&mut controller, 69, &[]).data, [0]);
    f.call(&mut controller, 68, &[1]);
    assert_eq!(f.call(&mut controller, 69, &[]).data, [1]);
    assert_eq!(
        f.call(&mut controller, 41, &[]).result,
        result::NOT_IMPLEMENTED
    );
    assert_eq!(
        f.call(&mut controller, 80, &3i32.to_le_bytes()).result,
        result::INVALID_PARAMETERS
    );
    assert_eq!(
        f.call(&mut controller, 80, &(-1i32).to_le_bytes()).result,
        0
    );
    assert_eq!(
        f.call(&mut controller, 120, &4i32.to_le_bytes()).result,
        result::INVALID_PARAMETERS
    );
    let mut illuminance = 1i32.to_le_bytes().to_vec();
    illuminance.extend(10000f32.to_le_bytes());
    assert_eq!(f.call(&mut controller, 71, &[]).data, illuminance);
    assert!(
        unavailable_owner(f.fault(&mut controller, 120, &3i32.to_le_bytes()))
            .contains("screenshot capture")
    );
    assert!(unavailable_owner(f.fault(&mut controller, 40, &[])).contains("display layers"));
}

#[test]
fn self_controller_creates_layers_and_screenshots_through_seams() {
    #[derive(Default)]
    struct Layers {
        created: Mutex<Vec<u64>>,
        rendered: Mutex<Vec<i64>>,
    }
    impl DisplayLayers for Layers {
        fn create_layer(&self, pid: u64) -> Result<i64, ServiceFault> {
            let mut created = self.created.lock().unwrap();
            created.push(pid);
            Ok(created.len() as i64 + 10)
        }
        fn set_render_layer(&self, layer: i64) -> Result<(), ServiceFault> {
            self.rendered.lock().unwrap().push(layer);
            Ok(())
        }
    }
    #[derive(Default)]
    struct Shots(Mutex<u32>);
    impl Capture for Shots {
        fn take_screenshot(&self) -> Result<(), ServiceFault> {
            *self.0.lock().unwrap() += 1;
            Ok(())
        }
    }
    let layers = Arc::new(Layers::default());
    let shots = Arc::new(Shots::default());
    let mut f = Fixture::new(Seams {
        display_layers: Some(layers.clone()),
        capture: Some(shots.clone()),
        ..Seams::default()
    });
    let mut proxy = f.proxy(b"appletOE", 0);
    let mut controller = f.child(&mut proxy, 1);
    assert_eq!(f.call(&mut controller, 40, &[]).data, 11i64.to_le_bytes());
    let mut separable = 12i64.to_le_bytes().to_vec();
    separable.extend(13i64.to_le_bytes());
    assert_eq!(f.call(&mut controller, 44, &[]).data, separable);
    assert_eq!(*layers.created.lock().unwrap(), [PID; 3]);
    assert_eq!(*layers.rendered.lock().unwrap(), [11, 12]);
    assert_eq!(
        f.call(&mut controller, 120, &(-5i32).to_le_bytes()).result,
        0
    );
    assert_eq!(*shots.0.lock().unwrap(), 1);
}

#[test]
fn window_and_display_register_ids_and_track_capture_buffers() {
    let mut f = Fixture::new(Seams::default());
    let mut proxy = f.proxy(b"appletOE", 0);
    let mut window = f.child(&mut proxy, 2);
    assert_eq!(f.call(&mut window, 1, &[]).data, 1i64.to_le_bytes());
    assert_eq!(f.call(&mut window, 1, &[]).data, 2i64.to_le_bytes());
    assert_eq!(f.env.state.resource_user_process(2), Some(PID));

    let mut display = f.child(&mut proxy, 4);
    let capture = f
        .host
        .receiving
        .as_ref()
        .unwrap()
        .boot_memory()
        .capture
        .clone();
    let retained = Arc::strong_count(&capture);
    assert_eq!(
        f.call(&mut display, 11, &[]).result,
        result::BUFFER_NOT_ACQUIRED
    );
    let first = f.call(&mut display, 16, &[]);
    assert_eq!(
        (first.data.as_slice(), first.copy_handles.len()),
        ([1].as_slice(), 1)
    );
    let exported = Arc::strong_count(&capture);
    assert!(exported > retained);
    assert_eq!(
        f.call(&mut display, 16, &[]).result,
        result::BUFFER_ALREADY_ACQUIRED
    );
    assert_eq!(f.call(&mut display, 18, &[]).data, [1]);
    assert_eq!(f.call(&mut display, 11, &[]).result, 0);
    let again = f.call(&mut display, 16, &[]).copy_handles[0];
    assert_ne!(again, first.copy_handles[0]);
    // The exported handles are never closed.
    assert!(Arc::strong_count(&capture) > exported);
    assert_eq!(f.call(&mut display, 15, &[]).result, 0);
    assert_eq!(
        f.call(&mut display, 15, &[]).result,
        result::BUFFER_NOT_ACQUIRED
    );
}

#[test]
fn am_roots_open_each_proxy_and_fault_missing_owners() {
    let mut f = Fixture::new(Seams::default());
    let mut root = f.root(b"appletOE");
    assert!(matches!(
        call_outcome(&mut root, &mut f.host, 0, &[]),
        DispatchOutcome::Fault(ServiceFault::Native(_))
    ));

    let mut application = f.proxy(b"appletAE", 350);
    f.child(&mut application, 11);
    assert!(
        unavailable_owner(f.fault(&mut application, 20, &[])).contains("IApplicationFunctions")
    );
    let mut audio = f.child(&mut application, 3);
    assert_eq!(f.call(&mut audio, 1, &[]).data, 1f32.to_le_bytes());
    assert_eq!(f.call(&mut audio, 3, &[0; 12]).result, 0);

    let mut system = f.proxy(b"appletAE", 100);
    let mut home = f.child(&mut system, 20);
    let channel = f.call(&mut home, 21, &[]).copy_handles[0];
    assert!(!f.readable(channel).is_signaled());
    assert_eq!(f.call(&mut home, 21, &[]).copy_handles, [channel]);
    for id in [21, 22, 23, 1000] {
        f.child(&mut system, id);
    }

    for id in [200, 201] {
        let mut library = f.proxy(b"appletAE", id);
        let mut winding = f.child(&mut library, 10);
        assert_eq!(f.call(&mut winding, 0, &[]).data, [0; 5]);
        // No program is registered for the proxy PID.
        assert!(matches!(
            f.fault(&mut library, 20, &[]),
            ServiceFault::Native(_)
        ));
        f.child(&mut library, 21);
    }
    // The standalone Mii editor program gets its self accessor.
    f.env.programs.register(
        PID,
        crate::application::tests::launch_content(0x0100000000001009, [0; 0x4000]),
        true,
    );
    let mut library = f.proxy(b"appletAE", 201);
    let mut accessor = f.child(&mut library, 20);
    assert_eq!(
        f.call(&mut accessor, 11, &[]).data,
        [0x12, 0, 0, 0, 0, 0, 0, 0]
    );

    let names: Vec<_> = am_hle_registrations(f.env.clone())
        .into_iter()
        .map(|(name, _)| name.0)
        .collect();
    assert_eq!(
        names,
        [
            *b"appletOE",
            *b"appletAE",
            *b"omm\0\0\0\0\0",
            *b"spsm\0\0\0\0",
            *b"idle:sys",
            *b"tcap\0\0\0\0"
        ]
    );
}

#[test]
fn application_factory_receives_proxy_pid() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();
    let mut f = Fixture::with_functions(
        Seams::default(),
        Some(Arc::new(move |pid| {
            record.lock().unwrap().push(pid);
            Arc::new(EmptyService)
        })),
    );
    let mut proxy = f.proxy(b"appletOE", 0);
    f.child(&mut proxy, 20);
    assert_eq!(*seen.lock().unwrap(), [PID]);
}

fn domain(target: u32, command: u32, data: &[u8], objects: &[u32]) -> Vec<u8> {
    domain_buffers(target, command, data, objects, &[], &[])
}
/// A domain request with type-A (`send`) and type-B (`receive`) buffers given
/// as host fixture memory offsets and sizes.
fn domain_buffers(
    target: u32,
    command: u32,
    data: &[u8],
    objects: &[u32],
    send: &[(u32, u32)],
    receive: &[(u32, u32)],
) -> Vec<u8> {
    let start = 8 + (send.len() + receive.len()) * 12;
    let header = start.next_multiple_of(16);
    let raw = (header - start + 40 + data.len() + objects.len() * 4).next_multiple_of(4);
    let mut bytes = vec![0; start + raw];
    bytes[..4].copy_from_slice(
        &(4u32 | ((send.len() as u32) << 20) | ((receive.len() as u32) << 24)).to_le_bytes(),
    );
    bytes[4..8].copy_from_slice(&(raw as u32 / 4).to_le_bytes());
    for (index, &(address, size)) in send.iter().chain(receive).enumerate() {
        let at = 8 + index * 12;
        bytes[at..at + 4].copy_from_slice(&size.to_le_bytes());
        bytes[at + 4..at + 8].copy_from_slice(&address.to_le_bytes());
    }
    bytes[header] = 1;
    bytes[header + 1] = objects.len() as u8;
    bytes[header + 2..header + 4].copy_from_slice(&((16 + data.len()) as u16).to_le_bytes());
    bytes[header + 4..header + 8].copy_from_slice(&target.to_le_bytes());
    bytes[header + 16..header + 20].copy_from_slice(&0x49434653u32.to_le_bytes());
    bytes[header + 24..header + 28].copy_from_slice(&command.to_le_bytes());
    bytes[header + 32..header + 32 + data.len()].copy_from_slice(data);
    for (index, object) in objects.iter().enumerate() {
        let at = header + 32 + data.len() + index * 4;
        bytes[at..at + 4].copy_from_slice(&object.to_le_bytes());
    }
    bytes
}
fn domain_call(
    f: &mut Fixture,
    session: &mut ServiceSession,
    bytes: &[u8],
) -> jinnxd_ipc::ServiceResponse {
    let message = jinnxd_ipc::Message::decode(bytes).unwrap();
    match session.dispatch(
        &message,
        jinnxd_ipc::CmifAlignment::MessageStart,
        &mut f.host,
    ) {
        DispatchOutcome::Reply(reply) => reply,
        _ => panic!("expected a domain reply"),
    }
}

#[test]
fn library_applet_completes_through_application_proxy() {
    use crate::applet::library::AppletId;
    let mut f = Fixture::new(Seams::default());
    let mut proxy = f.proxy(b"appletOE", 0);
    // ConvertCurrentObjectToDomain.
    let mut control = vec![0; 8 + 32];
    control[..4].copy_from_slice(&5u32.to_le_bytes());
    control[4..8].copy_from_slice(&8u32.to_le_bytes());
    control[16..20].copy_from_slice(&0x49434653u32.to_le_bytes());
    let root = u32::from_le_bytes(
        domain_call(&mut f, &mut proxy, &control).reply.data[..4]
            .try_into()
            .unwrap(),
    );
    let mut object = |f: &mut Fixture, target, command, data: &[u8], objects: &[u32]| {
        let reply = domain_call(f, &mut proxy, &domain(target, command, data, objects));
        assert_eq!(reply.reply.result, 0);
        reply
    };
    let creator = object(&mut f, root, 11, &[], &[]).domain_objects.unwrap()[0];
    let mut args = AppletId::MII_EDIT.0.to_le_bytes().to_vec();
    args.extend(0i32.to_le_bytes());
    let accessor = object(&mut f, creator, 0, &args, &[])
        .domain_objects
        .unwrap()[0];
    let storage = object(&mut f, creator, 10, &8u64.to_le_bytes(), &[])
        .domain_objects
        .unwrap()[0];
    object(&mut f, accessor, 100, &[], &[storage]);
    let state = object(&mut f, accessor, 0, &[], &[]).reply.copy_handles[0];
    let output = object(&mut f, accessor, 105, &[], &[]).reply.copy_handles[0];
    let messages = f.env.state.message_event().clone();
    messages.clear();
    object(&mut f, accessor, 10, &[], &[]);
    assert!(f.readable(state).is_signaled() && f.readable(output).is_signaled());
    // The dummy applet returned focus through the shared applet state.
    assert!(messages.is_signaled());
    let popped = object(&mut f, accessor, 101, &[], &[])
        .domain_objects
        .unwrap()[0];
    let reader = object(&mut f, popped, 0, &[], &[]).domain_objects.unwrap()[0];
    assert_eq!(
        object(&mut f, reader, 0, &[], &[]).reply.data,
        8i64.to_le_bytes()
    );
    assert_eq!(
        domain_call(&mut f, &mut proxy, &domain(accessor, 101, &[], &[]))
            .reply
            .result,
        crate::applet::result::NOT_AVAILABLE
    );
}

#[test]
fn proxy_pops_preselected_user_launch_parameter() {
    use crate::applet::functions::{
        ApplicationFunctionsContext, InMemoryUserChannel, application_functions_factory,
    };
    use crate::application::tests::{Directory, programs};
    let root = Directory::new();
    let repository = Arc::new(jinnxd_filesystem::SaveRepository::new(Arc::new(
        jinnxd_filesystem::EmulatedStorage::new(&root.0).unwrap(),
    )));
    let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
    let factory = application_functions_factory(ApplicationFunctionsContext {
        wake: crate::tests::fixture_wake(),
        programs: programs(),
        accounts,
        settings: Arc::new(RwLock::new(SettingsState::default())),
        saves: Arc::new(crate::filesystem::ApplicationSaveData::new(
            repository.clone(),
            Default::default(),
            Default::default(),
            repository.storage(),
            Arc::new(std::sync::atomic::AtomicBool::new(true)),
            jinnxd_content::GuestTarget::Nx1,
        )),
        user_channel: Arc::new(InMemoryUserChannel::default()),
        program_transition: None,
        jit: None,
        applet: Arc::new(AppletState::boot(&crate::tests::fixture_wake())),
        target: jinnxd_content::GuestTarget::Nx2,
    });
    let mut f = Fixture::with_functions(Seams::default(), Some(factory));
    let mut proxy = f.proxy(b"appletOE", 0);
    let mut functions = f.child(&mut proxy, 20);
    // Launch parameter kind 2: the preselected user.
    assert_eq!(f.call(&mut functions, 1, &2u32.to_le_bytes()).result, 0);
    let mut storage = f.host.sessions.pop().unwrap();
    let mut accessor = f.child(&mut storage, 0);
    assert_eq!(f.call(&mut accessor, 0, &[]).data, 0x88i64.to_le_bytes());
    f.host.memory = vec![0; 0x1000];
    let read = crate::application::tests::call_buffers(
        &mut accessor,
        &mut f.host,
        11,
        &0u64.to_le_bytes(),
        &[],
        &[(0x100, 0x88)],
        &[],
        &[],
    );
    assert_eq!(read.result, 0);
    assert_eq!(
        &f.host.memory[0x100..0x118],
        &crate::applet::storage::launch_params(crate::application::UserId::DEFAULT)[..0x18]
    );
}

/// Library applets through `appletOE`, the creator and storages.
mod applets;
