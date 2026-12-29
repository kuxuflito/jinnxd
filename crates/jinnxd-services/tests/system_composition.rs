#[path = "../../jinnxd-kernel/tests/support/registry.rs"]
mod registry;
mod support;
use jinnxd_ipc::{CmifAlignment, Message, Protocol, ServiceObject, sm::ServiceName};
use jinnxd_kernel::{
    HostedThread, KernelError, SvcCall,
    service_host::{
        HleServerOwner, HostedOptions, HostedRunError, ServiceStorage, SmServiceFactory, start_hle,
    },
};
use jinnxd_memory::GuestMemory;
use jinnxd_services::{
    filesystem::{ContentAccess, LoadedPrograms},
    system::{
        bluetooth::BluetoothEvents,
        power::PerformanceState,
        registrations::{
            adjunct_hle_registrations, empty_hle_registrations, power_hle_registrations,
            settings_hle_registrations, time_hle_registrations,
        },
        settings::SettingsState,
        time::{StaticTimeService, TimeState},
        timezone_service::TimeZoneState,
    },
};
use std::sync::{Arc, Mutex, RwLock};
use support::{GuestRuntime, request};

fn name(value: &str) -> ServiceName {
    ServiceName::decode(value.as_bytes()).unwrap()
}
fn data(bytes: &[u8]) -> Vec<u8> {
    Message::decode(bytes)
        .unwrap()
        .cmif_data(CmifAlignment::MessageStart)
        .unwrap()[16..]
        .to_vec()
}
fn result(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(
        Message::decode(bytes)
            .unwrap()
            .cmif_data(CmifAlignment::MessageStart)
            .unwrap()[8..12]
            .try_into()
            .unwrap(),
    )
}
fn handle(bytes: &[u8], copy: bool) -> u32 {
    let message = Message::decode(bytes).unwrap();
    if copy {
        message.copy_handles().next().unwrap()
    } else {
        message.move_handles().next().unwrap()
    }
}
fn close(thread: &mut HostedThread, handle: u32) -> Result<(), HostedRunError> {
    let context = thread.ipc_context().clone();
    let mut wire = [0; 0x100];
    wire[..4].copy_from_slice(&2u32.to_le_bytes());
    context
        .process
        .memory
        .write(context.tls_address, &wire)
        .unwrap();
    assert_eq!(
        thread
            .call(SvcCall::SendSyncRequest {
                handle: handle as i32
            })?
            .result,
        u64::from(KernelError::PortRemoteClosed.result_code())
    );
    assert_eq!(
        thread
            .call(SvcCall::CloseHandle {
                handle: handle as i32
            })?
            .result,
        0
    );
    Ok(())
}
struct Families {
    _time_owner: Arc<HleServerOwner>,
    factories: Vec<(ServiceName, SmServiceFactory)>,
    settings: Arc<RwLock<SettingsState>>,
    performance: Arc<Mutex<PerformanceState>>,
    programs: Arc<LoadedPrograms>,
    fatal_reports: Arc<Mutex<Vec<String>>>,
}
fn families(runtime: &GuestRuntime) -> Families {
    let content = Arc::new(ContentAccess::new(
        Arc::new(Mutex::new(
            jinnxd_catalog::InstalledCatalog::new(
                &std::env::temp_dir().join("jinnxd-system-composition-empty"),
            )
            .unwrap(),
        )),
        Arc::new(RwLock::new(jinnxd_content::keys::KeySet::default())),
        jinnxd_catalog::LaunchOptions::default(),
    ));
    let timezone = Arc::new(TimeZoneState::new(content.clone()).unwrap());
    let kernel = runtime.processes.lock().unwrap().kernel.clone();
    let time = Arc::new(
        TimeState::new(
            &kernel.scheduler.wake_handle(),
            kernel.boot_memory.time.clone(),
            Arc::new(|| (0, 1)),
            100,
        )
        .unwrap(),
    );
    timezone.initialize("UTC", &time).unwrap();
    let time_owner = start_hle(
        &runtime.processes,
        b"Time",
        HostedOptions {
            storage: ServiceStorage::Hle { sm_server: false },
            domain_entries: 0,
            max_domains: 0,
            ignore_missing: false,
        },
        None,
    )
    .unwrap();
    time_owner.wait_ready().unwrap();
    let settings = Arc::new(RwLock::new(SettingsState {
        language_code: 0x4241,
        theme_color: 3,
        ..Default::default()
    }));
    let performance = Arc::new(Mutex::new(PerformanceState::default()));
    let mut factories = empty_hle_registrations();
    factories.extend(settings_hle_registrations(settings.clone(), [0; 0x100]));
    factories.extend(power_hle_registrations(performance.clone()));
    factories.extend(time_hle_registrations(
        time.clone(),
        timezone,
        time_owner.server().unwrap(),
    ));
    let programs = Arc::new(LoadedPrograms::new(
        runtime.processes.lock().unwrap().kernel.clone(),
    ));
    let fatal_reports = Arc::new(Mutex::new(Vec::new()));
    let reports = fatal_reports.clone();
    factories.extend(adjunct_hle_registrations(
        time,
        Arc::new(BluetoothEvents::default()),
        programs.clone(),
        Arc::new(|_, _| {}),
        Arc::new(move |report| reports.lock().unwrap().push(report.to_owned())),
    ));
    Families {
        _time_owner: time_owner,
        factories,
        settings,
        performance,
        programs,
        fatal_reports,
    }
}
const NONEMPTY: &[&str] = &[
    "set", "set:sys", "apm", "apm:am", "apm:p", "apm:sys", "time:a", "time:r", "time:u", "time:s",
    "time:su", "time:m", "psm", "clkrst", "clkrst:i", "bpc:r", "ectx:aw", "bt", "btdrv", "btm:u",
    "fatal:u",
];
#[test]
fn system_composition_assigns_time_and_opens_fresh_roots() {
    let runtime = GuestRuntime::new();
    let families = families(&runtime);
    let expected = [
        "set:cal", "set:fd", "bgtc:sc", "bgtc:t", "btm", "btm:dbg", "btm:sys", "cec-mgr", "ectx:r",
        "ectx:w", "erpt:c", "erpt:r", "eupld:c", "eupld:r", "fatal:p", "pcie", "pcie:log", "fan",
        "fgm:dbg", "fgm", "fgm:0", "fgm:9", "pcm", "tc", "bpc", "pcv", "clkrst:a", "rgltr", "rtc",
        "time:al", "time:p",
    ];
    let mut expected = expected
        .into_iter()
        .chain(NONEMPTY.iter().copied())
        .map(name)
        .collect::<Vec<_>>();
    let mut actual = families
        .factories
        .iter()
        .map(|(name, _)| *name)
        .collect::<Vec<_>>();
    expected.sort_by_key(|n| n.0);
    actual.sort_by_key(|n| n.0);
    assert_eq!(actual, expected);
    let observations = Arc::new(Mutex::new(
        Vec::<(ServiceName, ServiceObject, Option<u64>)>::new(),
    ));
    for (name, factory) in families.factories {
        let observed = observations.clone();
        runtime
            .services
            .register_factory(
                name,
                Arc::new(move |context| {
                    let hosted = factory(context)?;
                    observed.lock().unwrap().push((
                        name,
                        hosted.object.clone(),
                        hosted.server.as_ref().map(|s| s.process_id()),
                    ));
                    Ok(hosted)
                }),
            )
            .unwrap();
    }
    let (client, thread) = runtime.client();
    runtime.execute(&client, thread, move |thread, sm| {
        for service in actual.into_iter().chain(NONEMPTY.iter().map(|n| name(n))) {
            let root = sm.get_service(thread, service)?;
            close(thread, root)?;
        }
        Ok(())
    });
    let observations = observations.lock().unwrap();
    for &port in NONEMPTY {
        let roots = observations
            .iter()
            .filter(|(n, _, _)| *n == name(port))
            .collect::<Vec<_>>();
        assert_eq!(roots.len(), 2);
        assert!(!Arc::ptr_eq(&roots[0].1, &roots[1].1), "{port}");
        let assigned = if matches!(port, "time:a" | "time:r" | "time:u") {
            Some(families._time_owner.server().unwrap().process_id())
        } else {
            None
        };
        assert_eq!(roots[0].2, assigned, "{port}");
        assert_eq!(roots[1].2, assigned, "{port}");
    }
    for (port, permissions, glue) in [
        ("time:a", 11, true),
        ("time:r", 16, true),
        ("time:u", 0, true),
        ("time:s", 4, false),
        ("time:su", 32, false),
    ] {
        for (_, object, _) in observations.iter().filter(|(n, _, _)| *n == name(port)) {
            let root = (object.as_ref() as &dyn std::any::Any)
                .downcast_ref::<StaticTimeService>()
                .unwrap();
            assert_eq!((root.permissions, root.glue), (permissions, glue));
            assert!(root.shared_handle.lock().unwrap().is_none());
        }
    }
    for port in expected
        .iter()
        .filter(|n| !NONEMPTY.iter().any(|p| name(p) == **n))
    {
        let root = observations.iter().find(|(n, _, _)| n == port).unwrap();
        assert!(root.1.command(Protocol::Cmif, 0).is_none());
    }
}
#[test]
fn system_sessions_share_settings_power_and_clock_owners() {
    let runtime = GuestRuntime::new();
    let families = families(&runtime);
    assert_eq!(families.factories.len(), 52);
    let static_roots = Arc::new(Mutex::new(vec![]));
    for (port, factory) in families.factories {
        let roots = static_roots.clone();
        runtime
            .services
            .register_factory(
                port,
                Arc::new(move |context| {
                    let hosted = factory(context)?;
                    if port == name("time:s") {
                        roots.lock().unwrap().push(hosted.object.clone());
                    }
                    Ok(hosted)
                }),
            )
            .unwrap();
    }
    let (client, thread) = runtime.client();
    let pid = client.identity().id;
    families.programs.register(
        pid,
        Arc::new(jinnxd_catalog::LaunchContent {
            source: "composition.nro".into(),
            application_id: 0x010000000000abcd,
            program_id: 0x010000000000abcd,
            program_index: 0,
            metadata: jinnxd_catalog::ProgramMetadata::default(),
            control: jinnxd_content::nacp::Nacp::empty(),
            modules: Vec::new(),
            exefs: None,
            romfs: None,
            content_metadata: None,
            homebrew: true,
            program_name: "composition sender".into(),
            display_version: String::new(),
            add_on_content: Default::default(),
        }),
        true,
    );
    runtime.execute(&client, thread, move |thread, sm| {
        let set = sm.get_service(thread, name("set"))?;
        assert_eq!(
            &data(&request(thread, set, 0, &[], false)?)[..8],
            &0x4241i64.to_le_bytes()
        );
        close(thread, set)?;
        let sys = sm.get_service(thread, name("set:sys"))?;
        assert_eq!(
            result(&request(thread, sys, 24, &7u32.to_le_bytes(), false)?),
            0
        );
        close(thread, sys)?;
        let sys = sm.get_service(thread, name("set:sys"))?;
        assert_eq!(
            &data(&request(thread, sys, 23, &[], false)?)[..4],
            &7i32.to_le_bytes()
        );
        close(thread, sys)?;
        let power = sm.get_service(thread, name("apm:sys"))?;
        assert_eq!(
            result(&request(thread, power, 0, &1u32.to_le_bytes(), false)?),
            0
        );
        close(thread, power)?;
        for alias in ["apm", "apm:am"] {
            let root = sm.get_service(thread, name(alias))?;
            assert_eq!(
                &data(&request(thread, root, 1, &[], false)?)[..4],
                &1u32.to_le_bytes()
            );
            close(thread, root)?;
        }
        let fatal = sm.get_service(thread, name("fatal:u"))?;
        assert_eq!(
            result(&request(
                thread,
                fatal,
                0,
                &0x80000003u64.to_le_bytes(),
                true
            )?),
            0
        );
        close(thread, fatal)?;
        let user = sm.get_service(thread, name("bt"))?;
        assert_eq!(handle(&request(thread, user, 9, &[], false)?, true), 0);
        let driver = sm.get_service(thread, name("btdrv"))?;
        let initialize = handle(&request(thread, driver, 46, &[], false)?, true);
        let register = handle(&request(thread, user, 9, &[], false)?, true);
        assert_ne!(initialize, 0);
        assert_ne!(register, 0);
        for copy in [initialize, register] {
            assert_eq!(
                thread
                    .call(SvcCall::CloseHandle {
                        handle: copy as i32
                    })?
                    .result,
                0
            );
        }
        close(thread, driver)?;
        close(thread, user)?;
        for (port, command, expected) in
            [("psm", 0, 100u32), ("clkrst", 5, 26), ("clkrst:i", 5, 26)]
        {
            let root = sm.get_service(thread, name(port))?;
            assert_eq!(
                &data(&request(thread, root, command, &[], false)?)[..4],
                &expected.to_le_bytes()
            );
            close(thread, root)?;
        }
        for port in ["ectx:aw", "btm:u"] {
            let root = sm.get_service(thread, name(port))?;
            let child = handle(&request(thread, root, 0, &[], false)?, false);
            close(thread, child)?;
            close(thread, root)?;
        }
        let user = sm.get_service(thread, name("time:u"))?;
        let clock = handle(&request(thread, user, 4, &[], false)?, false);
        assert_eq!(
            result(&request(thread, clock, 1, &333i64.to_le_bytes(), false)?),
            jinnxd_services::system::time::PERMISSION_DENIED
        );
        close(thread, clock)?;
        close(thread, user)?;
        let admin = sm.get_service(thread, name("time:a"))?;
        let clock = handle(&request(thread, admin, 4, &[], false)?, false);
        assert_eq!(
            result(&request(thread, clock, 1, &333i64.to_le_bytes(), false)?),
            0
        );
        close(thread, clock)?;
        close(thread, admin)?;
        let user = sm.get_service(thread, name("time:u"))?;
        let clock = handle(&request(thread, user, 4, &[], false)?, false);
        assert_eq!(
            &data(&request(thread, clock, 0, &[], false)?)[..8],
            &333i64.to_le_bytes()
        );
        close(thread, clock)?;
        close(thread, user)?;
        for _ in 0..2 {
            let root = sm.get_service(thread, name("time:s"))?;
            for _ in 0..2 {
                let copy = handle(&request(thread, root, 20, &[], false)?, true);
                assert_eq!(
                    thread
                        .call(SvcCall::CloseHandle {
                            handle: copy as i32
                        })?
                        .result,
                    0
                );
            }
            close(thread, root)?;
        }
        Ok(())
    });
    let reports = families.fatal_reports.lock().unwrap();
    assert_eq!(reports.len(), 1);
    assert!(reports[0].contains("TitleId: 010000000000abcd"));
    assert!(reports[0].contains(&format!("Pid: {pid}")));
    assert_eq!(families.settings.read().unwrap().theme_color, 7);
    assert_eq!(families.performance.lock().unwrap().mode, 1);
    let roots = static_roots.lock().unwrap();
    assert_eq!(roots.len(), 2);
    let handles = roots
        .iter()
        .map(|root| {
            (root.as_ref() as &dyn std::any::Any)
                .downcast_ref::<StaticTimeService>()
                .unwrap()
                .shared_handle
                .lock()
                .unwrap()
                .unwrap()
        })
        .collect::<Vec<_>>();
    assert_ne!(handles[0], handles[1]);
    for handle in handles {
        runtime.common_server().close_handle(handle).unwrap();
    }
}
