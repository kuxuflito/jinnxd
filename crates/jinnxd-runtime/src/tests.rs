use crate::test_fixtures::program_npdm;
use crate::*;
use jinnxd_host::GuestLifecycle;
use jinnxd_kernel::ProcessStatus;
use jinnxd_memory::GuestMemory;
use jinnxd_services::applet::{functions::InMemoryUserChannel, seams::ProgramTransition};
use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
pub(super) struct Application {
    root: PathBuf,
    pub(super) path: PathBuf,
}
impl Application {
    pub(super) fn new(code: &[u32]) -> Self {
        let root = std::env::temp_dir().join(format!(
            "jinnxd-runtime-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("guest.nro");
        let mut bytes = vec![0; 0x3000];
        fn word(bytes: &mut [u8], at: usize, value: u32) {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        word(&mut bytes, 0, 0x14000020);
        bytes[0x10..0x14].copy_from_slice(b"NRO0");
        word(&mut bytes, 0x18, 0x3000);
        for (at, start) in [(0x20, 0), (0x28, 0x1000), (0x30, 0x2000)] {
            word(&mut bytes, at, start);
            word(&mut bytes, at + 4, 0x1000);
        }
        for (index, code) in code.iter().enumerate() {
            word(&mut bytes, 0x80 + index * 4, *code);
        }
        std::fs::write(&path, bytes).unwrap();
        Self { root, path }
    }
    pub(super) fn options(&self) -> RuntimeOptions {
        RuntimeOptions {
            data_directory: self.root.clone(),
            audio: AudioOptions {
                backend: AudioBackend::Dummy,
                volume: 1.0,
            },
            ..Default::default()
        }
    }
    fn prepare(&self) -> Session {
        Session::prepare(
            self.options(),
            LaunchRequest::new(&self.path),
            RuntimeProviders::default(),
        )
        .unwrap()
    }
}
impl Drop for Application {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}
fn output(control: &SessionControl, pid: u64) -> u64 {
    let processes = control.process_registry().unwrap();
    let registry = processes.lock().unwrap();
    let mut bytes = [0; 8];
    registry
        .process(pid)
        .unwrap()
        .memory()
        .unwrap()
        .read(0x8502000, &mut bytes)
        .unwrap();
    u64::from_le_bytes(bytes)
}
/// Interrupt stalled guest execution after five seconds. This helper does not
/// join native threads; the contained runner bounds a hung native join.
fn bounded<T>(control: &SessionControl, what: &str, operation: impl FnOnce() -> T) -> T {
    let done = std::sync::atomic::AtomicBool::new(false);
    let fired = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !done.load(Ordering::Acquire) {
                if Instant::now() >= deadline {
                    fired.store(true, Ordering::Release);
                    control.shared.wake.interrupt_all();
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        });
        let result = operation();
        done.store(true, Ordering::Release);
        assert!(
            !fired.load(Ordering::Acquire),
            "{what} did not finish after guest interruption"
        );
        result
    })
}

fn wait_for(mut predicate: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(3);
    while !predicate() {
        assert!(
            Instant::now() < deadline,
            "runtime condition did not complete"
        );
        std::thread::yield_now();
    }
}

#[test]
fn created_debugger_access_excludes_concurrent_startup() {
    let app = Application::new(&[0x14000000]);
    let mut session = app.prepare();
    session.attached = true;
    let control = session.control();
    let pid = session.process_id();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let debugger_control = control.clone();
    let debugger = std::thread::spawn(move || {
        crate::debugger::tests::access_created_process(debugger_control, pid, |process| {
            assert_eq!(process.status(), ProcessStatus::Created);
            entered_tx.send(()).unwrap();
            release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            Ok(process.status())
        })
    });
    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let (attempt_tx, attempt_rx) = std::sync::mpsc::channel();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let startup = std::thread::spawn(move || {
        attempt_tx.send(()).unwrap();
        let result = GuestLifecycle::start(&mut session);
        started_tx.send(()).unwrap();
        (session, result)
    });
    attempt_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let returned_early = started_rx.recv_timeout(Duration::from_millis(200)).is_ok();
    release_tx.send(()).unwrap();
    let debug_status = debugger.join().unwrap().unwrap();
    let (mut session, started) = startup.join().unwrap();
    control.stop();
    let shutdown = session.shutdown();
    started.unwrap();
    shutdown.unwrap();
    assert!(
        !returned_early,
        "startup completed during Created debugger access"
    );
    assert_eq!(debug_status, ProcessStatus::Created);
}

#[test]
fn application_heap_region_follows_the_memory_configuration() {
    use jinnxd_kernel::MemorySize::{GiB4, GiB6, GiB8, GiB12};
    let app = Application::new(&[0xd40000e1]);
    let mut heaps = Vec::new();
    for size in [GiB4, GiB6, GiB8, GiB12] {
        let mut options = app.options();
        options.system.memory.size = size;
        let mut session = Session::prepare(
            options,
            LaunchRequest::new(&app.path),
            RuntimeProviders::default(),
        )
        .unwrap();
        let registry = session.control().process_registry().unwrap();
        let heap_size = {
            let registry = registry.lock().unwrap();
            let identity = registry.process(session.process_id()).unwrap().identity();
            let heap = &identity.layout.heap;
            heap.end - heap.start
        };
        heaps.push((size, heap_size));
        drop(registry);
        session.shutdown().unwrap();
    }
    assert_eq!(
        heaps,
        [
            (GiB4, 0x180000000),
            (GiB6, 0x180000000),
            (GiB8, 0x180000000),
            (GiB12, 0x300000000),
        ]
    );
}

#[test]
fn nca_application_allows_code_memory_for_jit() {
    let app = Application::new(&[0xd40000e1]);
    let mut homebrew = app.prepare();
    assert!(homebrew.launch.homebrew);
    let registry = homebrew.control().process_registry().unwrap();
    assert!(
        registry
            .lock()
            .unwrap()
            .process(homebrew.process_id())
            .unwrap()
            .identity()
            .allow_code_memory_for_jit
    );
    drop(registry);
    homebrew.shutdown().unwrap();
    drop(homebrew);

    let root = package::Temp::new();
    let path = root.0.join("application.nsp");
    std::fs::write(&path, application_package(package::APP, &[0])).unwrap();
    let mut session = Session::prepare(
        data_options(&root.0),
        LaunchRequest::new(&path),
        package_providers(),
    )
    .unwrap();
    assert!(!session.launch.homebrew);
    let registry = session.control().process_registry().unwrap();
    assert!(
        registry
            .lock()
            .unwrap()
            .process(session.process_id())
            .unwrap()
            .identity()
            .allow_code_memory_for_jit
    );
    drop(registry);
    session.shutdown().unwrap();
}

#[test]
fn launch_requires_attachment_and_shutdown_is_repeatable() {
    let app = Application::new(&[
        0xd2840010, 0xf2a10a10, 0xd2800009, 0x91000529, 0xf9000209, 0x17fffffe,
    ]);
    for mode in [LaunchMode::Run, LaunchMode::PrewarmShaders] {
        let mut options = app.options();
        options.cpu.low_power_cache = true;
        options.cpu.execution.workers = 7;
        let mut request = LaunchRequest::new(&app.path);
        request.mode = mode;
        let (events_tx, events_rx) = std::sync::mpsc::channel();
        let providers = RuntimeProviders {
            event_sink: Some(Arc::new(move |event| {
                assert!(events_tx.send(event).is_ok())
            })),
            ..Default::default()
        };
        let mut session = Session::prepare(options, request, providers).unwrap();
        let control = session.control();
        let pid = session.process_id();
        let registry = control.process_registry().unwrap();
        let weak = Arc::downgrade(&registry);
        let prepared_status = {
            let registry = registry.lock().unwrap();
            let process = registry.process(pid).unwrap();
            process.status()
        };
        assert_eq!(prepared_status, ProcessStatus::Created);
        assert!(GuestLifecycle::start(&mut session).is_err());
        let unattached_status = registry.lock().unwrap().process(pid).unwrap().status();
        assert_eq!(unattached_status, ProcessStatus::Created);
        assert!(session.cpu.is_none());
        assert_eq!(output(&control, pid), 0);
        assert_eq!(control.state(), SessionState::Prepared);
        assert!(
            !events_rx
                .try_iter()
                .any(|event| matches!(event, SessionEvent::ApplicationLoaded { .. }))
        );

        // Supply the CPU-only attachment handshake; no physical Vulkan device or
        // GPU methods are exercised.
        session.attached = true;
        GuestLifecycle::start(&mut session).unwrap();
        if mode == LaunchMode::PrewarmShaders {
            assert!(session.cpu.is_none());
            let status = registry.lock().unwrap().process(pid).unwrap().status();
            assert_eq!(status, ProcessStatus::Created);
            assert_eq!(output(&control, pid), 0);
            assert_eq!(control.state(), SessionState::Prepared);
        } else {
            wait_for(|| output(&control, pid) != 0);
            let status = registry.lock().unwrap().process(pid).unwrap().status();
            assert_eq!(status, ProcessStatus::Started);
            assert!(session.cpu.is_some());
            assert_eq!(control.state(), SessionState::Running);
        }
        assert_eq!(
            events_rx
                .try_iter()
                .filter(|event| matches!(event, SessionEvent::ApplicationLoaded { .. }))
                .count(),
            usize::from(mode == LaunchMode::Run)
        );
        drop(registry);
        bounded(&control, "shutdown", || session.shutdown()).unwrap();
        assert!(session.cpu.is_none());
        session.shutdown().unwrap();
        assert_eq!(control.state(), SessionState::Stopped);
        assert!(weak.upgrade().is_none());
        assert!(control.process_registry().is_none());
        assert!(control.pause().is_err());
        assert_eq!(
            events_rx
                .try_iter()
                .filter(|event| matches!(event, SessionEvent::StateChanged(SessionState::Stopped)))
                .count(),
            1
        );
    }
}

/// Writes to a segment of the session's guest memory, runs `end` and returns
/// the written bytes and what the segment, which outlives `end`, holds then.
#[cfg(target_os = "linux")]
fn held_guest_memory_after(session: Session, end: impl FnOnce(Session)) -> ([u8; 8], [u8; 8]) {
    const GUEST_BYTES: [u8; 8] = [0xa5; 8];
    let segment = {
        let processes = session.control().process_registry().unwrap();
        let process = processes.lock().unwrap().process(session.process_id());
        let memory = process.unwrap().memory().unwrap().retained_owner();
        let view = memory.device_view();
        let mappings = view.capture_mappings();
        let mut segments = mappings.physical_segments(0x8502000, 8).unwrap();
        segments.next().unwrap()
    };
    segment
        .backing()
        .write(segment.offset(), &GUEST_BYTES)
        .unwrap();
    end(session);
    let mut held = [0; 8];
    segment.backing().read(segment.offset(), &mut held).unwrap();
    (GUEST_BYTES, held)
}

#[test]
#[cfg(target_os = "linux")]
fn ended_session_frees_guest_memory_that_is_still_held() {
    let app = Application::new(&[0xd40000e1]);
    let (_, held) = held_guest_memory_after(app.prepare(), drop);
    assert_eq!(held, [0; 8]);
}

/// The threads that a panicked shutdown had yet to stop may use the memory.
#[test]
#[cfg(target_os = "linux")]
fn panicked_shutdown_keeps_guest_memory() {
    struct Hook;
    impl ApplicationHooks for Hook {
        fn prepare(
            &self,
            _: &mut jinnxd_catalog::LaunchContent,
            _: jinnxd_catalog::LaunchOptions,
        ) -> Result<()> {
            Ok(())
        }
        fn process_created(
            &self,
            _: &jinnxd_kernel::Process,
            _: &jinnxd_catalog::LaunchContent,
            _: Option<&str>,
        ) -> Result<()> {
            Ok(())
        }
        fn shutdown(&self) -> Result<()> {
            panic!("intentional shutdown panic");
        }
        fn user_channel(&self) -> Arc<dyn jinnxd_services::applet::functions::UserChannel> {
            Arc::new(InMemoryUserChannel::default())
        }
    }
    let app = Application::new(&[0xd40000e1]);
    let session = Session::prepare(
        app.options(),
        LaunchRequest::new(&app.path),
        RuntimeProviders {
            application: Some(Arc::new(Hook)),
            ..Default::default()
        },
    )
    .unwrap();
    let (written, held) = held_guest_memory_after(session, |session| {
        let dropped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(session)));
        assert!(dropped.is_err());
    });
    assert_eq!(held, written);
}

#[test]
fn mute_toggle_keeps_adjusted_volume_and_restore_volume() {
    let app = Application::new(&[0xd40000e1]);
    let mut options = app.options();
    options.audio.volume = 0.0;
    let mut session = Session::prepare(
        options,
        LaunchRequest::new(&app.path),
        RuntimeProviders::default(),
    )
    .unwrap();
    let control = session.control();
    session.toggle_mute().unwrap();
    assert_eq!(control.volume(), 0.0);
    control.set_volume(0.5).unwrap();
    session.toggle_mute().unwrap();
    assert_eq!(control.volume(), 0.0);
    session.change_volume(0.05).unwrap();
    assert_eq!(control.volume(), 0.05);
    session.toggle_mute().unwrap();
    assert_eq!(control.volume(), 0.0);
    session.toggle_mute().unwrap();
    assert_eq!(control.volume(), 0.05);
    session.change_volume(-0.05).unwrap();
    session.toggle_mute().unwrap();
    assert_eq!(control.volume(), 0.05);
    session.shutdown().unwrap();
}

/// A volume saved while the game is muted keeps it silent until it unmutes,
/// and unmuting restores the saved volume.
#[test]
fn saved_volume_while_muted_is_restored_on_unmute() {
    let app = Application::new(&[0xd40000e1]);
    let mut options = app.options();
    options.audio.volume = 0.8;
    let mut session = Session::prepare(
        options,
        LaunchRequest::new(&app.path),
        RuntimeProviders::default(),
    )
    .unwrap();
    let control = session.control();
    session.toggle_mute().unwrap();
    session.apply_setting(SettingChange::Volume(0.3)).unwrap();
    assert_eq!(control.volume(), 0.0);
    session.toggle_mute().unwrap();
    assert_eq!(control.volume(), 0.3);
    session.apply_setting(SettingChange::Volume(0.6)).unwrap();
    assert_eq!(control.volume(), 0.6);
    session.shutdown().unwrap();
}

#[test]
fn pause_quiesces_guest_writes_before_orderly_stop() {
    let app = Application::new(&[
        0xd2840010, 0xf2a10a10, 0xd2800009, 0x91000529, 0xf9000209, 0x17fffffe,
    ]);
    let mut session = app.prepare();
    let control = session.control();
    let pid = session.process_id();
    // The host invokes start only after native attachment. This test supplies
    // that handshake without a physical Vulkan device and runs no GPU methods.
    session.attached = true;
    GuestLifecycle::start(&mut session).unwrap();
    wait_for(|| output(&control, pid) != 0);
    bounded(&control, "pause", || control.pause()).unwrap();
    let paused = output(&control, pid);
    let counter = jinnxd_cpu::guest::SystemRegisterSource::counter(&*control.shared.clock);
    assert_eq!(
        control
            .process_registry()
            .unwrap()
            .lock()
            .unwrap()
            .kernel
            .sample_guest_counter(),
        Some(counter)
    );
    for _ in 0..32 {
        std::thread::yield_now();
        assert_eq!(output(&control, pid), paused);
        assert_eq!(
            jinnxd_cpu::guest::SystemRegisterSource::counter(&*control.shared.clock),
            counter
        );
    }
    assert_eq!(control.state(), SessionState::Paused);
    control.resume().unwrap();
    wait_for(|| output(&control, pid) > paused);
    control.stop();
    assert!(bounded(&control, "stop", || GuestLifecycle::update(&mut session)).unwrap());
    bounded(&control, "shutdown", || session.shutdown()).unwrap();
    assert!(control.process_registry().is_none());
}

#[test]
fn guest_exit_delivers_an_event_and_stops_without_host_gpu_work() {
    let app = Application::new(&[0xd2840010, 0xf2a10a10, 0xd2800aa9, 0xf9000209, 0xd40000e1]);
    let (events_tx, events_rx) = std::sync::mpsc::channel();
    let providers = RuntimeProviders {
        event_sink: Some(Arc::new(move |event| {
            assert!(events_tx.send(event).is_ok())
        })),
        ..Default::default()
    };
    let mut session =
        Session::prepare(app.options(), LaunchRequest::new(&app.path), providers).unwrap();
    let control = session.control();
    session.attached = true;
    GuestLifecycle::start(&mut session).unwrap();
    wait_for(|| control.shared.state.lock().unwrap().stop);
    assert!(GuestLifecycle::update(&mut session).unwrap());
    session.shutdown().unwrap();
    assert_eq!(
        events_rx
            .try_iter()
            .filter(|event| matches!(event, SessionEvent::ApplicationExited { .. }))
            .count(),
        1,
    );
}

struct FailedApplication {
    shutdowns: AtomicUsize,
    identity: Mutex<Option<std::sync::Weak<jinnxd_kernel::ProcessIdentity>>>,
}
impl ApplicationHooks for FailedApplication {
    fn prepare(
        &self,
        _: &mut jinnxd_catalog::LaunchContent,
        _: jinnxd_catalog::LaunchOptions,
    ) -> Result<()> {
        Ok(())
    }
    fn process_created(
        &self,
        process: &jinnxd_kernel::Process,
        _: &jinnxd_catalog::LaunchContent,
        _: Option<&str>,
    ) -> Result<()> {
        *self.identity.lock().unwrap() = Some(Arc::downgrade(&process.identity()));
        Err(Error::new("test launch", "application hook failed"))
    }
    fn shutdown(&self) -> Result<()> {
        self.shutdowns.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn user_channel(&self) -> Arc<dyn jinnxd_services::applet::functions::UserChannel> {
        Arc::new(InMemoryUserChannel::default())
    }
}
#[test]
fn launch_hook_failure_rolls_back_process_and_all_services_once() {
    let app = Application::new(&[0xd40000e1]);
    let hooks = Arc::new(FailedApplication {
        shutdowns: AtomicUsize::new(0),
        identity: Mutex::new(None),
    });
    let events = Arc::new(Mutex::new(Vec::new()));
    let recorded = events.clone();
    let result = Session::prepare(
        app.options(),
        LaunchRequest::new(&app.path),
        RuntimeProviders {
            application: Some(hooks.clone()),
            event_sink: Some(Arc::new(move |event| recorded.lock().unwrap().push(event))),
            ..Default::default()
        },
    );
    assert!(matches!(
        result,
        Err(Error {
            phase: "test launch",
            ..
        })
    ));
    assert_eq!(hooks.shutdowns.load(Ordering::Relaxed), 1);
    assert!(
        hooks
            .identity
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .upgrade()
            .is_none()
    );
    assert!(
        events
            .lock()
            .unwrap()
            .iter()
            .any(|event| matches!(event, SessionEvent::Failed(_)))
    );
    app.prepare().shutdown().unwrap();
}

/// User plus system CPU time of a Linux thread (`stat` fields 14 and 15, in
/// 100 Hz clock ticks).
fn thread_cpu(stat: &std::path::Path) -> Option<Duration> {
    let stat = std::fs::read_to_string(stat).ok()?;
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace().skip(11);
    let user: u64 = fields.next()?.parse().ok()?;
    let system: u64 = fields.next()?.parse().ok()?;
    Some(Duration::from_millis((user + system) * 10))
}

#[test]
fn display_spawn_failure_retires_callbacks() {
    let app = Application::new(&[0xd40000e1]);
    let options = app.options();
    let path = app.path.clone();
    let (finished, finish) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let callbacks = jinnxd_kernel::fault::track_callback_threads();
        let _failure = jinnxd_services::display::test_support::fail_pacing_spawn();
        let error = Session::prepare(
            options,
            LaunchRequest::new(&path),
            RuntimeProviders::default(),
        )
        .err();
        finished.send((error, callbacks.live())).unwrap();
    });
    let (error, callbacks) = match finish.recv_timeout(Duration::from_secs(60)) {
        Ok(completed) => completed,
        Err(_) => {
            // Abort prevents unfinished startup from outliving the test.
            std::process::abort();
        }
    };
    worker.join().expect("display startup worker panicked");
    let error = error.expect("display startup should return an error");
    assert_eq!(error.phase, "display startup");
    assert_eq!(error.message, "injected display pacing spawn failure");
    assert_eq!(
        callbacks, 0,
        "hosted callback bodies remain after startup failure"
    );
}

#[test]
fn service_startup_failure_bounds_teardown() {
    let app = Application::new(&[0xd40000e1]);
    let options = app.options();
    let path = app.path.clone();
    let (started, start) = std::sync::mpsc::channel();
    let (finished, finish) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let stat = std::fs::read_link("/proc/thread-self")
            .ok()
            .map(|task| std::path::Path::new("/proc").join(task).join("stat"));
        started.send(stat.clone()).unwrap();
        let before = stat.as_deref().and_then(thread_cpu);
        // Service callbacks started by this session, including those SM starts.
        let services = jinnxd_kernel::fault::track_callback_threads();
        // The last SDK service: every other service is running when its
        // callback's native thread cannot be created.
        let _failure = jinnxd_kernel::fault::fail_callback_spawn("Wlan");
        let result = Session::prepare(
            options,
            LaunchRequest::new(&path),
            RuntimeProviders::default(),
        );
        let after = stat.as_deref().and_then(thread_cpu);
        let used = after.zip(before).map(|(after, before)| after - before);
        let _ = finished.send((result.err(), used, services.live()));
    });
    let stat = start.recv().unwrap();
    // Generous for parallel test load; alone, startup and teardown take well
    // under a second.
    let limit = Duration::from_secs(60);
    let (error, cpu, services) = match finish.recv_timeout(limit) {
        Ok(finished) => finished,
        Err(_) => {
            let before = stat.as_deref().and_then(thread_cpu);
            std::thread::sleep(Duration::from_secs(1));
            let used = stat
                .as_deref()
                .and_then(thread_cpu)
                .zip(before)
                .map(|(after, before)| after - before);
            panic!(
                "failed startup did not return within {limit:?}; CPU used in the next second: {used:?}"
            );
        }
    };
    // The injected failure ends startup at the last SDK service; under a task
    // limit, an earlier thread creation can fail first.
    assert!(
        error.is_some(),
        "startup succeeded despite the failed callback spawn"
    );
    // Teardown joined every service callback the session started.
    assert_eq!(
        services, 0,
        "service callbacks still running after teardown"
    );
    if let Some(cpu) = cpu {
        assert!(
            cpu < Duration::from_secs(10),
            "failed startup used {cpu:?} of CPU"
        );
    }
}

#[test]
fn program_transition_terminates_with_the_session() {
    let app = Application::new(&[0xd40000e1]);
    let mut session = app.prepare();
    let control = session.control();
    assert!(control.execute_program(1, 2).is_err());
    assert_eq!(control.state(), SessionState::Prepared);
    control.execute_program(0, 3).unwrap();
    session.shutdown().unwrap();
    let request = control.take_program_request().unwrap();
    assert_eq!(
        LaunchRequest::new(&app.path)
            .transition(request)
            .unwrap()
            .options
            .program_index,
        3
    );
    assert!(control.take_program_request().is_none());
}

struct NativeReadFixture {
    session: Session,
    process: Arc<jinnxd_kernel::Process>,
    _tracking: jinnxd_memory::RegionHandle,
    entered: std::result::Result<std::thread::ThreadId, std::sync::mpsc::RecvTimeoutError>,
    release: Option<std::sync::mpsc::Sender<()>>,
    _app: Application,
}
impl NativeReadFixture {
    fn new() -> Self {
        Self::with_hooks(None)
    }
    fn with_hooks(hooks: Option<Arc<dyn ApplicationHooks>>) -> Self {
        let app = Application::new(&[0xd2840001, 0xf2a10a01, 0xf9400020, 0x14000000]);
        let session = Session::prepare(
            app.options(),
            LaunchRequest::new(&app.path),
            RuntimeProviders {
                application: hooks,
                ..Default::default()
            },
        )
        .unwrap();
        let process = session
            .control()
            .process_registry()
            .unwrap()
            .lock()
            .unwrap()
            .process(session.process_id())
            .unwrap();
        let memory = process.memory().unwrap().retained_owner();
        let tracking = memory
            .begin_tracking(
                0x8502000,
                jinnxd_memory::PAGE_SIZE,
                1,
                jinnxd_memory::RegionFlags::NONE,
            )
            .unwrap();
        tracking.reprotect(false).unwrap();
        let (send, entered) = std::sync::mpsc::channel();
        let (release, receive) = std::sync::mpsc::channel();
        let receive = Mutex::new(receive);
        tracking
            .register_action(Some(Arc::new(move |_, _| {
                send.send(std::thread::current().id())
                    .expect("native observer remains live");
                receive
                    .lock()
                    .unwrap()
                    .recv()
                    .expect("native access is released");
            })))
            .unwrap();
        let mut fixture = Self {
            session,
            process,
            _tracking: tracking,
            entered: Err(std::sync::mpsc::RecvTimeoutError::Timeout),
            release: Some(release),
            _app: app,
        };
        fixture.session.attached = true;
        GuestLifecycle::start(&mut fixture.session).unwrap();
        fixture.entered = entered.recv_timeout(Duration::from_secs(5));
        fixture
    }
    fn release(&mut self) {
        if let Some(release) = self.release.take() {
            let _ = release.send(());
        }
    }
}
impl Drop for NativeReadFixture {
    fn drop(&mut self) {
        self.release();
    }
}
fn observe_pause_request(control: &SessionControl) -> bool {
    let deadline = Instant::now() + Duration::from_secs(3);
    while !control.is_paused() && Instant::now() < deadline {
        std::thread::yield_now();
    }
    control.is_paused()
}

#[test]
fn concurrent_pause_and_resume_acknowledge_native_invocation() {
    use std::sync::mpsc;
    for resume in [false, true] {
        let mut fixture = NativeReadFixture::new();
        let control = fixture.session.control();
        let (send_first, receive_first) = mpsc::channel();
        let first_control = control.clone();
        let first = std::thread::spawn(move || {
            let _ = send_first.send(first_control.pause());
        });
        let requested = observe_pause_request(&control);
        let first_early = receive_first.recv_timeout(Duration::from_millis(20));
        let (send_second, receive_second) = mpsc::channel();
        let second_control = control.clone();
        let second = std::thread::spawn(move || {
            let result = if resume {
                second_control.resume()
            } else {
                second_control.pause()
            };
            let _ = send_second.send(result);
        });
        let second_early = receive_second.recv_timeout(if resume {
            Duration::from_secs(3)
        } else {
            Duration::from_millis(20)
        });
        let while_held = (
            control.is_paused(),
            control.pause_settled(),
            control.state(),
        );
        fixture.release();
        let first_blocked = matches!(first_early, Err(mpsc::RecvTimeoutError::Timeout));
        let second_blocked = matches!(second_early, Err(mpsc::RecvTimeoutError::Timeout));
        let first_result =
            first_early.or_else(|_| receive_first.recv_timeout(Duration::from_secs(3)));
        let second_result =
            second_early.or_else(|_| receive_second.recv_timeout(Duration::from_secs(3)));
        if first_result.is_err() || second_result.is_err() {
            control.stop();
        }
        let first_joined = first.join();
        let second_joined = second.join();
        let final_state = (
            control.is_paused(),
            control.pause_settled(),
            control.state(),
        );
        let quiescent = fixture.process.execution_quiescent();
        control.stop();
        let shutdown = fixture.session.shutdown();

        assert!(
            fixture.entered.is_ok(),
            "native read callback did not enter"
        );
        assert_ne!(
            fixture.entered.as_ref().unwrap(),
            &std::thread::current().id()
        );
        assert!(requested);
        assert!(
            first_blocked,
            "pause acknowledged a still-running invocation"
        );
        first_joined.unwrap();
        second_joined.unwrap();
        shutdown.unwrap();
        second_result.unwrap().unwrap();
        if resume {
            assert!(
                !second_blocked,
                "resume waited for a paused invocation to return"
            );
            assert!(matches!(first_result, Ok(Err(error)) if error.phase == "pause"));
            assert_eq!(while_held, (false, false, SessionState::Running));
            assert_eq!(final_state, (false, false, SessionState::Running));
        } else {
            assert!(second_blocked);
            first_result.unwrap().unwrap();
            assert_eq!(while_held, (true, false, SessionState::Running));
            assert_eq!(final_state, (true, true, SessionState::Paused));
            assert!(quiescent);
        }
    }
    let mut fixture = NativeReadFixture::new();
    let control = fixture.session.control();
    let requested = control.request_pause(true);
    let pending = control.poll_pause();
    let while_held = (
        control.is_paused(),
        control.pause_settled(),
        control.state(),
    );
    fixture.release();
    let quiescent = fixture.process.wait_execution_quiescent();
    let settled = control.poll_pause();
    let final_state = (
        control.is_paused(),
        control.pause_settled(),
        control.state(),
    );
    control.stop();
    let shutdown = fixture.session.shutdown();
    assert!(fixture.entered.is_ok());
    requested.unwrap();
    pending.unwrap();
    quiescent.unwrap();
    settled.unwrap();
    shutdown.unwrap();
    assert_eq!(while_held, (true, false, SessionState::Running));
    assert_eq!(final_state, (true, true, SessionState::Paused));
}

#[test]
fn stop_releases_pause_before_memory_callback_returns() {
    let mut fixture = NativeReadFixture::new();
    let control = fixture.session.control();
    let registry = control.process_registry().unwrap();
    let pid = fixture.session.process_id();
    let (send, receive) = std::sync::mpsc::channel();
    let paused_control = control.clone();
    let paused = std::thread::spawn(move || {
        let _ = send.send(paused_control.pause());
    });
    let requested = observe_pause_request(&control);
    control.stop();
    let stopping = control.state();
    let resume = control.resume();
    let paused_before_release = receive.recv_timeout(Duration::from_secs(3));
    fixture.release();
    let paused_joined = paused.join();
    let shutdown = fixture.session.shutdown();
    assert!(fixture.entered.is_ok());
    assert!(requested);
    assert_eq!(stopping, SessionState::Stopping);
    assert!(matches!(resume, Err(error) if error.phase == "pause"));
    assert!(matches!(paused_before_release, Ok(Err(error)) if error.phase == "pause"));
    paused_joined.unwrap();
    shutdown.unwrap();
    assert_eq!(control.state(), SessionState::Stopped);
    // Successful shutdown joins native threads; registry removal alone is not the completion oracle.
    assert!(registry.lock().unwrap().process(pid).is_none());
}

/// A previous emulator process left temporary storage, an NCM system save with
/// a wrong owner and an interrupted multi-commit context.
#[test]
fn first_session_recovers_saves_from_earlier_process() {
    use jinnxd_filesystem::{
        EmulatedStorage, ExtraData, FileSystem, FsError, SaveAttribute, SaveRepository,
    };
    const TEMPORARY_SPACE: u8 = 3;
    let app = Application::new(&[0xd40000e1]);
    let storage = Arc::new(EmulatedStorage::new(&app.root).unwrap());
    let saves = SaveRepository::new(storage.clone());
    let temporary = SaveAttribute::new(0x0100000000010000, [0; 2], 0, 4, 0, 0);
    let create_temporary = || {
        let id = SaveRepository::new(storage.clone())
            .create(TEMPORARY_SPACE, temporary, ExtraData::default())
            .unwrap();
        let path = storage
            .save_root(TEMPORARY_SPACE)
            .unwrap()
            .join(format!("{id:016x}"));
        assert!(path.is_dir());
        path
    };
    let leftover = create_temporary();
    let ncm = 0x8000000000000120;
    let mut extra = ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&0x0100000000000001u64.to_le_bytes());
    saves
        .create(0, SaveAttribute::new(0, [0; 2], ncm, 0, 0, 0), extra)
        .unwrap();
    assert_ne!(saves.read_extra_data(0, ncm, 0).unwrap().owner_id(), 0);
    let context = SaveAttribute::new(0, [0; 2], 0x8000000000000001, 0, 0, 0);
    saves.create(0, context, ExtraData::default()).unwrap();
    let save = saves.open(0, &context, false).unwrap();
    save.create_file("/commitinfo", 512).unwrap();
    save.commit().unwrap();
    drop((save, saves));

    let mut session = app.prepare();
    session.shutdown().unwrap();
    let saves = SaveRepository::new(storage.clone());
    assert_eq!(
        (
            leftover.exists(),
            saves.read_extra_data(0, ncm, 0).unwrap().owner_id(),
            saves
                .open(0, &context, false)
                .unwrap()
                .entry_type("/commitinfo"),
        ),
        (false, 0, Err(FsError::PATH_NOT_FOUND))
    );
}

/// The FS startup ignores the results of its steps, so a step that fails with
/// a Horizon result neither fails the launch nor skips the later steps.
#[test]
fn startup_recovery_continues_after_horizon_result() {
    use jinnxd_filesystem::{
        EmulatedStorage, ExtraData, FileSystem, FsError, SaveAttribute, SaveRepository,
    };
    let app = Application::new(&[0xd40000e1]);
    let storage = Arc::new(EmulatedStorage::new(&app.root).unwrap());
    let saves = SaveRepository::new(storage.clone());
    let ncm = 0x8000000000000120;
    let mut extra = ExtraData::default();
    extra.0[0x40..0x48].copy_from_slice(&0x0100000000000001u64.to_le_bytes());
    saves
        .create(0, SaveAttribute::new(0, [0; 2], ncm, 0, 0, 0), extra)
        .unwrap();
    let context = SaveAttribute::new(0, [0; 2], 0x8000000000000001, 0, 0, 0);
    saves.create(0, context, ExtraData::default()).unwrap();
    let save = saves.open(0, &context, false).unwrap();
    save.create_file("/commitinfo", 512).unwrap();
    save.commit().unwrap();
    drop((save, saves));
    // A file where the temporary save root belongs makes the first step, the
    // temporary storage cleanup, return PathNotFound.
    std::fs::create_dir_all(app.root.join("bis/user")).unwrap();
    std::fs::write(app.root.join("bis/user/temp"), b"").unwrap();
    assert_eq!(
        SaveRepository::new(storage.clone()).clean_up_temporary_storage(),
        Err(FsError::PATH_NOT_FOUND)
    );

    let mut session = app.prepare();
    session.shutdown().unwrap();
    let saves = SaveRepository::new(storage);
    assert_eq!(saves.read_extra_data(0, ncm, 0).unwrap().owner_id(), 0);
    assert_eq!(
        saves
            .open(0, &context, false)
            .unwrap()
            .entry_type("/commitinfo"),
        Err(FsError::PATH_NOT_FOUND)
    );
}

/// The FS server is created once per process. Later sessions, from a
/// relaunch or a program transition, continue its temporary save indexer and
/// the System/User index's first open.
#[test]
fn later_sessions_continue_process_fs_save_state() {
    use jinnxd_filesystem::{EntryType, ExtraData, FileSystem, FsError, SaveAttribute};
    const TEMPORARY_SPACE: u8 = 3;
    const TEMPORARY: u8 = 4;
    let app = Application::new(&[0xd40000e1]);
    let repository = |session: &Session| {
        session
            .composition
            .as_ref()
            .unwrap()
            .filesystem
            .save_repository()
    };
    let temporary = |program| SaveAttribute::new(program, [0; 2], 0, TEMPORARY, 0, 0);
    let (a, b) = (temporary(0x0100000000010000), temporary(0x0100000000020000));
    let marked = SaveAttribute::new(0, [0; 2], 0x8000000000004000, 0, 0, 0);

    let mut session = app.prepare();
    let saves = repository(&session);
    assert_eq!(
        saves.create(TEMPORARY_SPACE, a, ExtraData::default()),
        Ok(0x4000000000000000)
    );
    saves
        .open(TEMPORARY_SPACE, &a, false)
        .unwrap()
        .create_file("/a", 1)
        .unwrap();
    // Only the first open of the System/User index in a process deletes saves
    // marked for deletion.
    let id = saves.create(0, marked, ExtraData::default()).unwrap();
    saves.set_state(0, id, 3).unwrap();
    drop(saves);
    session.shutdown().unwrap();

    let mut session = app.prepare();
    let saves = repository(&session);
    saves.initialize_service_index(0).unwrap();
    assert!(has_save(&saves, 0, marked));
    // The indexer still holds A, so A's relaunch keeps its storage.
    assert_eq!(
        saves.create(TEMPORARY_SPACE, a, ExtraData::default()),
        Err(FsError::PATH_EXISTS)
    );
    assert_eq!(
        saves
            .open(TEMPORARY_SPACE, &a, false)
            .unwrap()
            .entry_type("/a"),
        Ok(EntryType::File)
    );
    // B replaces A in the one-entry indexer and gets the next ID.
    assert_eq!(
        saves.create(TEMPORARY_SPACE, b, ExtraData::default()),
        Ok(0x4000000000000001)
    );
    assert_eq!(
        saves
            .open(TEMPORARY_SPACE, &b, false)
            .unwrap()
            .entry_type("/a"),
        Err(FsError::PATH_NOT_FOUND)
    );
    drop(saves);
    session.shutdown().unwrap();

    // A symlinked alias of the data directory reaches the same FS server, so
    // it neither repeats the recovery nor cleans B's live storage.
    #[cfg(unix)]
    {
        let alias = app.root.with_extension("alias");
        std::os::unix::fs::symlink(&app.root, &alias).unwrap();
        let mut session = Session::prepare(
            RuntimeOptions {
                data_directory: alias.clone(),
                ..app.options()
            },
            LaunchRequest::new(&app.path),
            RuntimeProviders::default(),
        )
        .unwrap();
        let saves = repository(&session);
        assert!(saves.open(TEMPORARY_SPACE, &b, false).is_ok());
        assert!(has_save(&saves, 0, marked));
        drop(saves);
        session.shutdown().unwrap();
        std::fs::remove_file(alias).unwrap();
    }
}

/// Earlier jinnxd launches opened the account store at `<data>/system`.
fn nested_profiles(root: &std::path::Path) -> std::path::PathBuf {
    root.join("system")
}
fn write_profiles(root: &std::path::Path, user: jinnxd_services::application::UserId, name: &str) {
    let store = jinnxd_services::application::AccountStore::open(root, None).unwrap();
    store.add_user(user, name, Vec::new()).unwrap();
    store.open_user(user).unwrap();
}
fn opened_profiles(app: &Application) -> Arc<jinnxd_services::application::AccountStore> {
    let mut session = app.prepare();
    let accounts = session.composition.as_ref().unwrap().accounts.clone();
    session.shutdown().unwrap();
    accounts
}
fn profile_name(
    accounts: &jinnxd_services::application::AccountStore,
    user: jinnxd_services::application::UserId,
) -> Option<String> {
    accounts.profile(user)?.lock().unwrap().name.clone()
}

#[test]
fn sessions_migrate_nested_profiles_to_profiles_path() {
    use jinnxd_services::application::{AccountStore, UserId};
    let user = UserId([0x1111, 0x2222]);
    let app = Application::new(&[0xd40000e1]);
    write_profiles(&app.root, user, "Current");
    assert_eq!(opened_profiles(&app).last_opened_user(), Some(user));
    assert!(!app.root.join("system/system").exists());

    let app = Application::new(&[0xd40000e1]);
    write_profiles(&nested_profiles(&app.root), user, "Earlier");
    assert_eq!(opened_profiles(&app).last_opened_user(), Some(user));
    assert!(!app.root.join("system/system/Profiles.json").exists());
    let reopened = AccountStore::open(&app.root, None).unwrap();
    assert_eq!(profile_name(&reopened, user).as_deref(), Some("Earlier"));
}

#[test]
fn missing_profiles_are_added_and_nested_file_is_kept() {
    use jinnxd_services::application::{AccountStore, UserId};
    let (current, earlier) = (UserId([0x1111, 0x2222]), UserId([0x3333, 0x4444]));
    let app = Application::new(&[0xd40000e1]);
    write_profiles(&app.root, current, "Current");
    write_profiles(&nested_profiles(&app.root), earlier, "Earlier");
    let accounts = opened_profiles(&app);
    assert_eq!(accounts.last_opened_user(), Some(current));
    assert_eq!(profile_name(&accounts, earlier).as_deref(), Some("Earlier"));
    assert!(!app.root.join("system/system/Profiles.json").exists());
    let copy = app.root.join("kept");
    std::fs::create_dir_all(copy.join("system")).unwrap();
    std::fs::copy(
        app.root.join("system/system/Profiles.json.migrated"),
        copy.join("system/Profiles.json"),
    )
    .unwrap();
    let kept = AccountStore::open(&copy, None).unwrap();
    assert_eq!(kept.last_opened_user(), Some(earlier));
}

#[path = "../../jinnxd-catalog/tests/support/mod.rs"]
mod package;

const USER_SPACE: u8 = 1;
const SD_USER_SPACE: u8 = 4;
const ACCOUNT_SAVE: u8 = 1;
const DEVICE_SAVE: u8 = 3;
const CACHE_SAVE: u8 = 5;

fn data_options(root: &std::path::Path) -> RuntimeOptions {
    RuntimeOptions {
        data_directory: root.to_owned(),
        audio: AudioOptions {
            backend: AudioBackend::Dummy,
            volume: 1.0,
        },
        ..Default::default()
    }
}
/// A main module with page-aligned segments that exits when run.
fn exefs_nso() -> Vec<u8> {
    let mut bytes = vec![0; 0x3100];
    bytes[..4].copy_from_slice(b"NSO0");
    for (header, file, memory) in [
        (0x10, 0x100u32, 0u32),
        (0x20, 0x1100, 0x1000),
        (0x30, 0x2100, 0x2000),
    ] {
        bytes[header..header + 4].copy_from_slice(&file.to_le_bytes());
        bytes[header + 4..header + 8].copy_from_slice(&memory.to_le_bytes());
        bytes[header + 8..header + 12].copy_from_slice(&0x1000u32.to_le_bytes());
    }
    bytes[0x100..0x104].copy_from_slice(&0xd40000e1u32.to_le_bytes());
    bytes
}
/// An application package with one program per index. Every program's NACP
/// declares user, device and cache saves owned by the application.
fn application_package(application: u64, indices: &[u8]) -> Vec<u8> {
    use package::*;
    let mut declared = nacp("1.0");
    for (at, value) in [
        (0x3078, application),
        (0x3080, 0x10000),
        (0x3088, 0x10000),
        (0x3090, 0x8000),
        (0x3098, 0x8000),
        (0x3170, 0x20000),
        (0x3178, 0x10000),
    ] {
        put64(&mut declared, at, value);
    }
    let mut contents = Vec::new();
    let mut files = Vec::new();
    for &index in indices {
        let program_id = application + u64::from(index);
        let (program, control) = (0x10 + 2 * index, 0x11 + 2 * index);
        let exefs = pfs(&[
            ("main".into(), exefs_nso()),
            ("main.npdm".into(), program_npdm(program_id)),
        ]);
        files.push((
            format!("{}.nca", hex(program)),
            nca(program_id, 0, &[(0, false, exefs)]),
        ));
        files.push((
            format!("{}.nca", hex(control)),
            nca(program_id, 2, &[(0, true, rom("control.nacp", &declared))]),
        ));
        contents.push((program, 1, index, [0; 32]));
        contents.push((control, 3, index, [0; 32]));
    }
    let meta = cnmt(application, 0x80, application, 1, &contents, &[]);
    files.insert(
        0,
        (
            format!("{}.cnmt.nca", hex(1)),
            meta_nca(application, 0x80, meta),
        ),
    );
    pfs(&files)
}
fn package_providers() -> RuntimeProviders {
    RuntimeProviders {
        keys: Some(package::keys()),
        ..Default::default()
    }
}

enum ProgramRejection {
    None,
    MemoryRegion,
    Capability,
}
fn package_with_root_exefs(
    application: u64,
    root_program: u64,
    rejection: ProgramRejection,
) -> Vec<u8> {
    use package::*;
    let mut metadata = program_npdm(application);
    match rejection {
        ProgramRejection::None => {}
        ProgramRejection::MemoryRegion => {
            let acid = u32::from_le_bytes(metadata[0x78..0x7c].try_into().unwrap()) as usize;
            metadata[acid + 0x20c..acid + 0x210].copy_from_slice(&(0xfu32 << 2).to_le_bytes());
        }
        ProgramRejection::Capability => {
            let aci = u32::from_le_bytes(metadata[0x70..0x74].try_into().unwrap()) as usize;
            let offset =
                u32::from_le_bytes(metadata[aci + 0x30..aci + 0x34].try_into().unwrap()) as usize;
            metadata[aci + offset..aci + offset + 4].fill(0);
        }
    }
    let mut main = exefs_nso();
    main[0x40] = 0x42;
    let exefs = pfs(&[
        ("main".into(), main.clone()),
        ("main.npdm".into(), metadata),
    ]);
    let meta = cnmt(
        application,
        0x80,
        application,
        1,
        &[(0x10, 1, 0, [0; 32])],
        &[],
    );
    pfs(&[
        (
            format!("{}.cnmt.nca", hex(1)),
            meta_nca(application, 0x80, meta),
        ),
        (
            format!("{}.nca", hex(0x10)),
            nca(application, 0, &[(0, false, exefs)]),
        ),
        ("main".into(), main),
        ("main.npdm".into(), program_npdm(root_program)),
    ])
}

#[test]
fn nsp_exefs_fallback_prepares_process_without_saves() {
    let root = package::Temp::new();
    let path = root.0.join("homebrew.nsp");
    std::fs::write(
        &path,
        package::pfs(&[
            ("main".into(), exefs_nso()),
            ("main.npdm".into(), program_npdm(package::APP)),
        ]),
    )
    .unwrap();
    let mut session = Session::prepare(
        data_options(&root.0),
        LaunchRequest::new(&path),
        package_providers(),
    )
    .unwrap();
    assert_ne!(session.process_id(), 0);
    assert!(session.launch.homebrew);
    assert_eq!(session.launch.metadata.view().program_id(), package::APP);
    // The fallback supplies an empty NACP and is treated as homebrew, even
    // when its NPDM names an ordinary application.
    let repository = jinnxd_filesystem::SaveRepository::new(Arc::new(
        jinnxd_filesystem::EmulatedStorage::new(&root.0).unwrap(),
    ));
    assert!(repository.list(USER_SPACE).unwrap().is_empty());
    assert!(repository.list(SD_USER_SPACE).unwrap().is_empty());
    session.shutdown().unwrap();
}

#[test]
fn exefs_retry_preserves_missing_keys() {
    use package::*;
    let mut rejected = program_npdm(APP);
    let acid = u32::from_le_bytes(rejected[0x78..0x7c].try_into().unwrap()) as usize;
    rejected[acid + 0x20c..acid + 0x210].copy_from_slice(&(0xfu32 << 2).to_le_bytes());
    for (metadata, expected) in [
        (None, ErrorKind::MissingKey),
        (Some(Vec::new()), ErrorKind::MissingKey),
        (Some(rejected), ErrorKind::MissingKey),
    ] {
        let root = Temp::new();
        let path = root.0.join("encrypted.nsp");
        let mut files = vec![(
            format!("{}.cnmt.nca", hex(1)),
            meta_nca(APP, 0x80, cnmt(APP, 0x80, APP, 1, &[], &[])),
        )];
        if let Some(metadata) = metadata {
            files.extend([("main".into(), exefs_nso()), ("main.npdm".into(), metadata)]);
        }
        std::fs::write(&path, pfs(&files)).unwrap();
        let error = Session::prepare(
            data_options(&root.0),
            LaunchRequest::new(&path),
            RuntimeProviders::default(),
        )
        .err()
        .expect("the ExeFS retry fails");
        assert_eq!(error.kind, expected);
    }
}

#[test]
fn nsp_exefs_retry_keeps_program_index_map() {
    use package::*;
    // Both the loader's ACID-region refusal and process initialization's
    // capability result permit retry, unlike initialization faults.
    for rejection in [ProgramRejection::MemoryRegion, ProgramRejection::Capability] {
        let root = Temp::new();
        let path = root.0.join("hybrid.nsp");
        const SELECTED: u64 = 0x0100_f340_0332_c000;
        std::fs::write(
            &path,
            package_with_root_exefs(SELECTED, APP + 0x1000, rejection),
        )
        .unwrap();
        let mut options = data_options(&root.0);
        options.system.xc2_menu_softlock_fix = true;
        let mut session =
            Session::prepare(options, LaunchRequest::new(&path), package_providers()).unwrap();
        assert!(session.launch.homebrew);
        assert_eq!(session.launch.program_id, APP + 0x1000);
        let map = session
            .composition
            .as_ref()
            .unwrap()
            .filesystem
            .program_index_map();
        assert_eq!(map.count(), 1);
        assert_eq!(
            map.get(SELECTED)
                .map(|entry| (entry.main_program_id, entry.program_index)),
            Some((SELECTED, 0))
        );
        let composition = session.composition.as_ref().unwrap();
        let registry = composition.filesystem.program_registry();
        assert!(registry.get_by_program_id(SELECTED).is_some());
        assert!(registry.get_by_program_id(APP + 0x1000).is_some());
        assert_eq!(
            composition.bcat_application_id.load(Ordering::Acquire),
            APP + 0x1000
        );
        assert!(
            !composition.filesystem.xc2_menu_fix(),
            "the rejected XC2 title must not configure the fallback's storage"
        );
        session.shutdown().unwrap();
    }
}

#[test]
fn nsp_exefs_retry_applies_mods_and_keeps_caches() {
    let root = package::Temp::new();
    let path = root.0.join("hybrid.nsp");
    std::fs::write(
        &path,
        package_with_root_exefs(package::APP, package::APP, ProgramRejection::MemoryRegion),
    )
    .unwrap();
    let patches = root.0.join("mods/exefs_patches/Fallback");
    std::fs::create_dir_all(&patches).unwrap();
    let mut ips = b"PATCH\0\x01\0\0\x04".to_vec();
    ips.extend_from_slice(&0xd503201fu32.to_le_bytes());
    ips.extend_from_slice(b"EOF");
    std::fs::write(patches.join("42.ips"), ips).unwrap();
    let mut options = data_options(&root.0);
    options.cpu.persistent_cache = true;
    let mut session =
        Session::prepare(options, LaunchRequest::new(&path), package_providers()).unwrap();
    assert_eq!(
        &session.launch.modules[0].image.program()[..4],
        &0xd503201fu32.to_le_bytes()
    );
    assert!(
        root.0
            .join("games")
            .join(format!("{:016x}", package::APP))
            .join("cache/cpu/0")
            .is_dir(),
        "ExeFS fallback retains the application CPU-cache directory"
    );
    session.shutdown().unwrap();
}

#[test]
fn nsp_exefs_replacement_precedes_reading_the_original_modules() {
    let root = package::Temp::new();
    let path = root.0.join("homebrew.nsp");
    std::fs::write(
        &path,
        package::pfs(&[
            ("main".into(), b"invalid NSO".to_vec()),
            ("main.npdm".into(), program_npdm(package::APP)),
        ]),
    )
    .unwrap();
    let mods = root.0.join(format!("mods/contents/{:016x}", package::APP));
    std::fs::create_dir_all(&mods).unwrap();
    std::fs::write(
        mods.join("exefs.nsp"),
        package::pfs(&[
            ("main".into(), exefs_nso()),
            ("main.npdm".into(), program_npdm(package::APP + 0x2000)),
        ]),
    )
    .unwrap();
    let state = Arc::new(ApplicationState::new(ApplicationStateOptions::new(
        root.0.clone(),
    )));
    // A failed package selection does not recollect; the direct ExeFS fallback
    // uses the collection retained by the loader from its previous application.
    state
        .collect_mods(package::APP, &Default::default(), true)
        .unwrap();
    let mut session = Session::prepare(
        data_options(&root.0),
        LaunchRequest::new(&path),
        RuntimeProviders {
            application: Some(state),
            ..package_providers()
        },
    )
    .unwrap();
    assert_eq!(session.launch.program_id, package::APP);
    assert_eq!(
        session.launch.metadata.view().program_id(),
        package::APP + 0x2000
    );
    assert_eq!(
        &session.launch.modules[0].image.program()[..4],
        &0xd40000e1u32.to_le_bytes()
    );
    session.shutdown().unwrap();
}

#[test]
fn nsp_hook_fault_prevents_process_creation_retry() {
    struct Hook(AtomicUsize);
    impl ApplicationHooks for Hook {
        fn prepare(
            &self,
            _: &mut jinnxd_catalog::LaunchContent,
            _: jinnxd_catalog::LaunchOptions,
        ) -> Result<()> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn process_created(
            &self,
            _: &jinnxd_kernel::Process,
            _: &jinnxd_catalog::LaunchContent,
            _: Option<&str>,
        ) -> Result<()> {
            Err(Error::new("process creation", "hook fault"))
        }
        fn user_channel(&self) -> Arc<dyn jinnxd_services::applet::functions::UserChannel> {
            Arc::new(InMemoryUserChannel::default())
        }
    }
    let root = package::Temp::new();
    let path = root.0.join("hybrid.nsp");
    std::fs::write(
        &path,
        package_with_root_exefs(package::APP, package::APP, ProgramRejection::None),
    )
    .unwrap();
    let hooks = Arc::new(Hook(AtomicUsize::new(0)));
    let error = Session::prepare(
        data_options(&root.0),
        LaunchRequest::new(&path),
        RuntimeProviders {
            application: Some(hooks.clone()),
            ..package_providers()
        },
    )
    .err()
    .expect("hook must fail");
    assert_eq!(error.message, "hook fault");
    assert_eq!(hooks.0.load(Ordering::Relaxed), 1);
}

#[test]
fn nsp_initialization_exception_prevents_exefs_retry() {
    struct Hook(AtomicUsize);
    impl ApplicationHooks for Hook {
        fn prepare(
            &self,
            launch: &mut jinnxd_catalog::LaunchContent,
            _: jinnxd_catalog::LaunchOptions,
        ) -> Result<()> {
            self.0.fetch_add(1, Ordering::Relaxed);
            let mut metadata = launch.metadata.bytes().unwrap().to_vec();
            // This address-space flag value faults in the page table setup rather
            // than returning a failed process result to the NSP loader.
            metadata[0xc] = 9;
            launch.metadata = jinnxd_catalog::ProgramMetadata::from_bytes(metadata).unwrap();
            Ok(())
        }
        fn user_channel(&self) -> Arc<dyn jinnxd_services::applet::functions::UserChannel> {
            Arc::new(InMemoryUserChannel::default())
        }
    }
    let root = package::Temp::new();
    let path = root.0.join("hybrid.nsp");
    std::fs::write(
        &path,
        package_with_root_exefs(package::APP, package::APP, ProgramRejection::None),
    )
    .unwrap();
    let hooks = Arc::new(Hook(AtomicUsize::new(0)));
    let error = Session::prepare(
        data_options(&root.0),
        LaunchRequest::new(&path),
        RuntimeProviders {
            application: Some(hooks.clone()),
            ..package_providers()
        },
    )
    .err()
    .expect("address-space flags must throw");
    assert_eq!(error.phase, "process creation");
    assert_eq!(hooks.0.load(Ordering::Relaxed), 1);
}

#[test]
fn unpacked_nsp_directory_skips_package_fallback() {
    let root = package::Temp::new();
    let path = root.0.join("unpacked.nsp");
    std::fs::create_dir_all(&path).unwrap();
    std::fs::write(path.join("main"), exefs_nso()).unwrap();
    let mut metadata = program_npdm(package::APP);
    let acid = u32::from_le_bytes(metadata[0x78..0x7c].try_into().unwrap()) as usize;
    metadata[acid + 0x20c..acid + 0x210].copy_from_slice(&(0xfu32 << 2).to_le_bytes());
    std::fs::write(path.join("main.npdm"), metadata).unwrap();
    let error = Session::prepare(
        data_options(&root.0),
        LaunchRequest::new(&path),
        package_providers(),
    )
    .err()
    .expect("invalid memory region must fail");
    assert_eq!(error.phase, "process preparation");
}

#[test]
fn package_launch_publishes_pid_and_program_index_to_arp() {
    use jinnxd_ipc::{CmifAlignment, Message, sm::ServiceName};
    use jinnxd_kernel::service_host::{HostedRunError, SmClient};
    use jinnxd_kernel::{HostedThread, PreparationOptions, ProcessMemoryInput, SvcCall};

    fn query(
        thread: &mut HostedThread,
        handle: u32,
        command: u32,
        value: u64,
    ) -> std::result::Result<Vec<u8>, HostedRunError> {
        let context = thread.ipc_context().clone();
        let mut bytes = vec![0; 0x100];
        bytes[..4].copy_from_slice(&4u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&10u32.to_le_bytes());
        bytes[16..20].copy_from_slice(b"SFCI");
        bytes[24..28].copy_from_slice(&command.to_le_bytes());
        bytes[32..40].copy_from_slice(&value.to_le_bytes());
        context
            .process
            .memory
            .write(context.tls_address, &bytes)
            .unwrap();
        let response = thread.call(SvcCall::SendSyncRequest {
            handle: handle as i32,
        })?;
        assert_eq!(response.result, 0);
        context
            .process
            .memory
            .read(context.tls_address, &mut bytes)
            .unwrap();
        let message = Message::decode(&bytes).unwrap();
        let raw = message.cmif_data(CmifAlignment::MessageStart).unwrap();
        assert_eq!(&raw[..4], b"SFCO");
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0);
        Ok(raw[16..].to_vec())
    }

    let root = package::Temp::new();
    let path = root.0.join("application.nsp");
    std::fs::write(&path, application_package(package::APP, &[0, 1])).unwrap();
    let mut request = LaunchRequest::new(&path);
    request.options.program_index = 1;
    let mut session =
        Session::prepare(data_options(&root.0), request, package_providers()).unwrap();
    let pid = session.process_id();
    let processes = session.control().process_registry().unwrap();
    let input =
        ProcessMemoryInput::hosted_service(b"ARP query", PreparationOptions::default()).unwrap();
    let client = processes.lock().unwrap().create_hosted(input).unwrap();
    client.start_hosted().unwrap();
    let client_pid = client.identity().id;
    let thread_id = client.main_thread_id();
    let mut thread = HostedThread::attach(client, thread_id).unwrap();
    let (send, receive) = std::sync::mpsc::channel();
    jinnxd_kernel::spawn_hosted_callback(&processes, client_pid, "ARP query".into(), move || {
        let _caller = thread.enter_callback();
        let mut sm = SmClient::new();
        sm.initialize(&mut thread)?;
        let reader = sm.get_service(&mut thread, ServiceName(*b"arp:r\0\0\0"))?;
        let id = query(&mut thread, reader, 3, pid)?;
        let id = u64::from_le_bytes(id[..8].try_into().unwrap());
        let launch = query(&mut thread, reader, 0, id)?;
        assert_eq!(
            u64::from_le_bytes(launch[..8].try_into().unwrap()),
            package::APP + 1
        );
        assert_eq!(&launch[8..16], &[0, 0, 0, 0, 4, 0, 0, 0]);
        let process = query(&mut thread, reader, 2, id)?;
        assert_eq!(
            &process[..16],
            &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            thread
                .call(SvcCall::CloseHandle {
                    handle: reader as i32
                })?
                .result,
            0
        );
        sm.close(&mut thread)?;
        thread.finish()?;
        send.send(()).unwrap();
        Ok(())
    })
    .unwrap();
    let completion = receive.recv_timeout(Duration::from_secs(3));
    assert!(
        !matches!(completion, Err(std::sync::mpsc::RecvTimeoutError::Timeout)),
        "ARP query did not complete"
    );
    jinnxd_kernel::join_hosted_callback(&processes, client_pid).unwrap();
    let result = processes
        .lock()
        .unwrap()
        .take_hosted_callback_result(client_pid)
        .unwrap();
    match result {
        Ok(result) => result.unwrap(),
        Err(payload) => std::panic::resume_unwind(payload),
    }
    session.shutdown().unwrap();
}
fn has_save(
    saves: &jinnxd_filesystem::SaveRepository,
    space: u8,
    attribute: jinnxd_filesystem::SaveAttribute,
) -> bool {
    saves
        .list(space)
        .unwrap()
        .iter()
        .any(|(saved, _)| *saved == attribute)
}

#[test]
fn package_launch_registers_program_and_open_user_saves() {
    use jinnxd_filesystem::SaveAttribute;
    use package::{APP, Temp};
    let root = Temp::new();
    let path = root.0.join("title.nsp");
    std::fs::write(&path, application_package(APP, &[0])).unwrap();
    let launch = |accounts| {
        Session::prepare(
            data_options(&root.0),
            LaunchRequest::new(&path),
            RuntimeProviders {
                accounts,
                ..package_providers()
            },
        )
        .unwrap()
    };
    let mut session = launch(None);
    let composition = session.composition.as_ref().unwrap();
    let map = composition.filesystem.program_index_map();
    assert_eq!(map.count(), 1);
    assert_eq!(
        map.get(APP)
            .map(|entry| (entry.main_program_id, entry.program_index)),
        Some((APP, 0))
    );
    let user = composition.accounts.last_opened_user().unwrap();
    let saves = composition.filesystem.save_repository();
    assert!(has_save(
        &saves,
        USER_SPACE,
        SaveAttribute::new(APP, user.0, 0, ACCOUNT_SAVE, 0, 0)
    ));
    assert!(has_save(
        &saves,
        USER_SPACE,
        SaveAttribute::new(APP, [0; 2], 0, DEVICE_SAVE, 0, 0)
    ));
    assert!(has_save(
        &saves,
        SD_USER_SPACE,
        SaveAttribute::new(APP, [0; 2], 0, CACHE_SAVE, 0, 0)
    ));
    session.shutdown().unwrap();
    drop(session);

    // The existing cache storage is accepted, so the next launch still creates
    // the newly opened user's save.
    let second = jinnxd_services::application::UserId([2, 0]);
    let accounts = jinnxd_services::application::AccountStore::open(&root.0, None).unwrap();
    accounts.add_user(second, "Second", Vec::new()).unwrap();
    accounts.open_user(second).unwrap();
    let mut session = launch(Some(Arc::new(accounts)));
    let saves = session
        .composition
        .as_ref()
        .unwrap()
        .filesystem
        .save_repository();
    assert!(has_save(
        &saves,
        USER_SPACE,
        SaveAttribute::new(APP, second.0, 0, ACCOUNT_SAVE, 0, 0)
    ));
    session.shutdown().unwrap();
}

#[test]
fn second_program_registers_application_programs_and_saves() {
    use jinnxd_filesystem::SaveAttribute;
    use package::{APP, Temp};
    let root = Temp::new();
    let path = root.0.join("title.nsp");
    std::fs::write(&path, application_package(APP, &[0, 1])).unwrap();
    let mut request = LaunchRequest::new(&path);
    request.options.program_index = 1;
    let mut session =
        Session::prepare(data_options(&root.0), request, package_providers()).unwrap();
    assert_eq!(session.launch_content().program_id, APP + 1);
    let composition = session.composition.as_ref().unwrap();
    let map = composition.filesystem.program_index_map();
    assert_eq!(map.count(), 2);
    for index in [0, 1] {
        assert_eq!(
            map.get(APP + u64::from(index))
                .map(|entry| (entry.main_program_id, entry.program_index)),
            Some((APP, index))
        );
    }
    assert_eq!(map.save_data_owner(APP + 1), APP);
    let user = composition.accounts.last_opened_user().unwrap();
    let account_saves: Vec<_> = composition
        .filesystem
        .save_repository()
        .list(USER_SPACE)
        .unwrap()
        .into_iter()
        .map(|(attribute, _)| attribute)
        .filter(|attribute| {
            attribute.kind() == ACCOUNT_SAVE && attribute.program_id() & !0xf == APP
        })
        .collect();
    assert_eq!(
        account_saves,
        vec![SaveAttribute::new(APP, user.0, 0, ACCOUNT_SAVE, 0, 0)]
    );
    session.shutdown().unwrap();
}

#[test]
fn system_applet_package_launch_creates_no_saves() {
    const APPLET: u64 = 0x0100000000001000;
    let root = package::Temp::new();
    let path = root.0.join("applet.nsp");
    std::fs::write(&path, application_package(APPLET, &[0])).unwrap();
    let mut session = Session::prepare(
        data_options(&root.0),
        LaunchRequest::new(&path),
        package_providers(),
    )
    .unwrap();
    assert_eq!(session.launch_content().program_id, APPLET);
    let saves = session
        .composition
        .as_ref()
        .unwrap()
        .filesystem
        .save_repository();
    for space in [USER_SPACE, SD_USER_SPACE] {
        assert!(
            !saves
                .list(space)
                .unwrap()
                .iter()
                .any(|(attribute, _)| attribute.program_id() == APPLET)
        );
    }
    session.shutdown().unwrap();
}

fn assert_unpacked_content_failure_creates_save(invalid_module: bool) {
    use jinnxd_filesystem::SaveAttribute;
    use jinnxd_services::application::{AccountStore, UserId};
    use package::{APP, Temp};

    let root = Temp::new();
    let exefs = root.0.join("exefs");
    std::fs::create_dir_all(&exefs).unwrap();
    std::fs::write(exefs.join("main.npdm"), program_npdm(APP + 1)).unwrap();
    let main = if invalid_module {
        b"invalid NSO".to_vec()
    } else {
        exefs_nso()
    };
    std::fs::write(exefs.join("main"), main).unwrap();
    let user = UserId([2, 0]);
    let accounts = Arc::new(AccountStore::open(&root.0, None).unwrap());
    accounts.add_user(user, "Second", Vec::new()).unwrap();
    let mut options = data_options(&root.0);
    options.applet_answers.user = Some(user);
    let mut request = LaunchRequest::new(&exefs);
    if !invalid_module {
        request.romfs = Some(root.0.join("missing.romfs"));
    }
    let result = Session::prepare(
        options,
        request,
        RuntimeProviders {
            accounts: Some(accounts),
            ..Default::default()
        },
    );
    let error = result.err().expect("content preparation must fail");
    assert_eq!(error.phase, "content launch");

    let saves = jinnxd_filesystem::SaveRepository::new(Arc::new(
        jinnxd_filesystem::EmulatedStorage::new(&root.0).unwrap(),
    ));
    assert!(
        has_save(
            &saves,
            USER_SPACE,
            SaveAttribute::new(APP + 1, user.0, 0, ACCOUNT_SAVE, 0, 0)
        ),
        "missing account save after content failure (invalid_module={invalid_module})"
    );
    assert!(!has_save(
        &saves,
        USER_SPACE,
        SaveAttribute::new(APP + 1, UserId::DEFAULT.0, 0, ACCOUNT_SAVE, 0, 0)
    ));
}

#[test]
fn unpacked_launch_creates_save_before_module_failure() {
    assert_unpacked_content_failure_creates_save(true);
}

#[test]
fn unpacked_launch_creates_save_before_romfs_failure() {
    assert_unpacked_content_failure_creates_save(false);
}

#[test]
fn unpacked_launch_creates_save_before_process_creation() {
    // Without main.npdm the default homebrew metadata supplies the program ID.
    const PROGRAM: u64 = 0x010000000000100d;
    let root = package::Temp::new();
    let exefs = root.0.join("exefs");
    std::fs::create_dir_all(&exefs).unwrap();
    std::fs::write(exefs.join("main"), exefs_nso()).unwrap();
    // The hook fails process creation, after the saves exist.
    let hooks = Arc::new(FailedApplication {
        shutdowns: AtomicUsize::new(0),
        identity: Mutex::new(None),
    });
    let result = Session::prepare(
        data_options(&root.0),
        LaunchRequest::new(&exefs),
        RuntimeProviders {
            application: Some(hooks),
            ..Default::default()
        },
    );
    assert!(matches!(
        result,
        Err(Error {
            phase: "test launch",
            ..
        })
    ));
    let saves = jinnxd_filesystem::SaveRepository::new(Arc::new(
        jinnxd_filesystem::EmulatedStorage::new(&root.0).unwrap(),
    ));
    let user = jinnxd_services::application::UserId::DEFAULT;
    let created: Vec<_> = saves
        .list(USER_SPACE)
        .unwrap()
        .into_iter()
        .filter(|(attribute, _)| attribute.program_id() == PROGRAM)
        .collect();
    assert_eq!(created.len(), 1);
    let (attribute, value) = created[0];
    assert_eq!(
        attribute,
        jinnxd_filesystem::SaveAttribute::new(PROGRAM, user.0, 0, ACCOUNT_SAVE, 0, 0)
    );
    assert_eq!(
        saves
            .read_extra_data(USER_SPACE, value.save_id(), ACCOUNT_SAVE)
            .unwrap()
            .owner_id(),
        PROGRAM
    );
    assert!(saves.list(SD_USER_SPACE).unwrap().is_empty());
}

#[test]
fn unpacked_process_failure_precedes_missing_external_romfs() {
    let root = package::Temp::new();
    let exefs = root.0.join("exefs");
    std::fs::create_dir_all(&exefs).unwrap();
    std::fs::write(exefs.join("main"), exefs_nso()).unwrap();
    let hooks = Arc::new(FailedApplication {
        shutdowns: AtomicUsize::new(0),
        identity: Mutex::new(None),
    });
    let mut request = LaunchRequest::new(&exefs);
    request.romfs = Some(root.0.join("missing.romfs"));
    let error = Session::prepare(
        data_options(&root.0),
        request,
        RuntimeProviders {
            application: Some(hooks.clone()),
            ..Default::default()
        },
    )
    .err()
    .expect("the process hook fails");
    assert_eq!(error.phase, "test launch");
    assert!(hooks.identity.lock().unwrap().is_some());
    assert_eq!(hooks.shutdowns.load(Ordering::Relaxed), 1);
}

#[test]
fn unpacked_romfs_opens_after_hook_and_keeps_raw_bytes() {
    struct Hook(PathBuf);
    impl ApplicationHooks for Hook {
        fn prepare(
            &self,
            _: &mut jinnxd_catalog::LaunchContent,
            _: jinnxd_catalog::LaunchOptions,
        ) -> Result<()> {
            Ok(())
        }
        fn process_created(
            &self,
            _: &jinnxd_kernel::Process,
            _: &jinnxd_catalog::LaunchContent,
            _: Option<&str>,
        ) -> Result<()> {
            std::fs::write(&self.0, b"raw external storage")
                .map_err(|e| Error::new("test RomFS", e))
        }
        fn user_channel(&self) -> Arc<dyn jinnxd_services::applet::functions::UserChannel> {
            Arc::new(InMemoryUserChannel::default())
        }
    }
    let root = package::Temp::new();
    let exefs = root.0.join("exefs");
    std::fs::create_dir_all(&exefs).unwrap();
    std::fs::write(exefs.join("main"), exefs_nso()).unwrap();
    let romfs = root.0.join("external.romfs");
    let mut request = LaunchRequest::new(&exefs);
    request.romfs = Some(romfs.clone());
    let mut session = Session::prepare(
        data_options(&root.0),
        request,
        RuntimeProviders {
            application: Some(Arc::new(Hook(romfs))),
            ..Default::default()
        },
    )
    .unwrap();
    let mut bytes = [0; 20];
    session
        .launch
        .romfs
        .as_ref()
        .unwrap()
        .read(0, &mut bytes)
        .unwrap();
    assert_eq!(&bytes, b"raw external storage");
    session.shutdown().unwrap();
}

#[test]
fn account_provider_keeps_state_and_validates_selected_user() {
    use jinnxd_services::application::{AccountStore, UserId};
    let application = Application::new(&[]);
    let mut options = application.options();
    let selected = UserId([7, 8]);
    let seed = AccountStore::open(&options.data_directory, None).unwrap();
    seed.add_user(selected, "Selected", vec![]).unwrap();
    drop(seed);
    options.profile_name = Some("Selected".into());
    let accounts = Arc::new(
        AccountStore::open(&options.data_directory, options.profile_name.as_deref()).unwrap(),
    );
    let retained = Arc::downgrade(&accounts);
    let prepare = |options: &RuntimeOptions| {
        crate::services::prepare_accounts(
            options,
            &mut RuntimeProviders {
                accounts: Some(accounts.clone()),
                ..Default::default()
            },
        )
    };
    let first = prepare(&options).unwrap();
    assert!(Arc::ptr_eq(&first, &accounts));
    assert_eq!(first.last_opened_user(), Some(selected));
    first.close_user(selected).unwrap();
    first.set_online(selected, true).unwrap();
    drop(first);
    let next = prepare(&options).unwrap();
    assert!(Arc::ptr_eq(&next, &accounts));
    let profile = next.profile(selected).unwrap();
    assert!(!profile.lock().unwrap().open);
    assert!(profile.lock().unwrap().online);
    drop(next);
    options.applet_answers.user = Some(UserId([99, 99]));
    assert!(prepare(&options).is_err());
    assert_eq!(accounts.last_opened_user(), Some(selected));
    options.applet_answers.user = Some(UserId::DEFAULT);
    let next = prepare(&options).unwrap();
    assert_eq!(next.last_opened_user(), Some(UserId::DEFAULT));
    assert!(next.profile(UserId::DEFAULT).unwrap().lock().unwrap().open);
    drop(next);
    drop(accounts);
    assert!(retained.upgrade().is_none());
    let reopened = AccountStore::open(&options.data_directory, None).unwrap();
    assert_eq!(reopened.last_opened_user(), Some(UserId::DEFAULT));
    assert!(reopened.contains(selected));
}

#[path = "time_setup_tests.rs"]
mod time_setup_tests;

#[path = "unsupported_ipc_tests.rs"]
mod unsupported_ipc_tests;

#[path = "audio_shutdown_tests.rs"]
mod audio_shutdown_tests;

#[path = "launch_log_tests.rs"]
mod launch_logging;

#[test]
fn terminal_fetch_fault_reaches_failed_and_releases_owners() {
    // MOV X9,#0x55; MOV X16,#0; BR X16. The zero page is unmapped.
    let app = Application::new(&[0xd2800aa9, 0xd2800010, 0xd61f0200]);
    let (events_tx, events_rx) = std::sync::mpsc::channel();
    let providers = RuntimeProviders {
        event_sink: Some(Arc::new(move |event| {
            assert!(events_tx.send(event).is_ok())
        })),
        ..Default::default()
    };
    let mut session =
        Session::prepare(app.options(), LaunchRequest::new(&app.path), providers).unwrap();
    let control = session.control();
    let registry = control.process_registry().unwrap();
    let registry_weak = Arc::downgrade(&registry);
    let identity_weak = {
        let registry = registry.lock().unwrap();
        let process = registry.process(session.process_id()).unwrap();
        Arc::downgrade(&process.identity())
    };
    // Reuse the existing CPU-only test attachment handshake. This is not native
    // attachment or an app-worker end-to-end presentation test.
    session.attached = true;
    GuestLifecycle::start(&mut session).unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while control.state() != SessionState::Failed && Instant::now() < deadline {
        std::thread::yield_now();
    }
    let state = control.state();
    let polled = GuestLifecycle::update(&mut session).map_err(|error| error.to_string());
    // The worker sets the Failed phase before it publishes the Failed event.
    let mut events = Vec::new();
    while !events
        .iter()
        .any(|event| matches!(event, SessionEvent::Failed(_)))
        && Instant::now() < deadline
    {
        events.extend(events_rx.try_iter());
        std::thread::yield_now();
    }
    let failures: Vec<_> = events
        .into_iter()
        .filter_map(|event| match event {
            SessionEvent::Failed(error) => Some(error),
            _ => None,
        })
        .collect();
    control.stop();
    let shutdown = bounded(&control, "terminal fault shutdown", || session.shutdown());
    drop(registry);
    drop(session);
    let owners_released = registry_weak.upgrade().is_none() && identity_weak.upgrade().is_none();
    eprintln!(
        "actual worker state={state:?}, poll={polled:?}, failures={failures:?}, shutdown={shutdown:?}, owners_released={owners_released}"
    );
    assert_eq!(
        state,
        SessionState::Failed,
        "actual guest fault did not complete"
    );
    assert!(shutdown.is_ok());
    assert_eq!(control.state(), SessionState::Failed);
    assert!(owners_released);
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].phase, "guest execution");
    assert!(failures[0].message.contains("Fetch {"), "{:?}", failures[0]);
    assert!(
        failures[0].message.contains("Unmapped { address: 0 }"),
        "{:?}",
        failures[0]
    );
    assert!(polled.unwrap_err().contains("guest execution"));
}

#[test]
fn same_intent_pause_waits_for_application_publication() {
    use std::sync::mpsc;
    struct Hook {
        armed: std::sync::atomic::AtomicBool,
        direction: std::sync::atomic::AtomicBool,
        entered: mpsc::Sender<()>,
        release: Mutex<mpsc::Receiver<()>>,
    }
    impl ApplicationHooks for Hook {
        fn prepare(
            &self,
            _: &mut jinnxd_catalog::LaunchContent,
            _: jinnxd_catalog::LaunchOptions,
        ) -> Result<()> {
            Ok(())
        }
        fn pause(&self, paused: bool) -> Result<()> {
            if paused == self.direction.load(Ordering::Acquire)
                && self.armed.swap(false, Ordering::AcqRel)
            {
                self.entered
                    .send(())
                    .map_err(|e| Error::new("pause test", e))?;
                self.release
                    .lock()
                    .unwrap()
                    .recv()
                    .map_err(|e| Error::new("pause test", e))?;
            }
            Ok(())
        }
        fn user_channel(&self) -> Arc<dyn jinnxd_services::applet::functions::UserChannel> {
            Arc::new(InMemoryUserChannel::default())
        }
    }
    struct Release(Option<mpsc::Sender<()>>);
    impl Release {
        fn now(&mut self) {
            if let Some(release) = self.0.take() {
                let _ = release.send(());
            }
        }
    }
    impl Drop for Release {
        fn drop(&mut self) {
            self.now();
        }
    }
    let (entered, hook_entered) = mpsc::channel();
    let (release, hook_release) = mpsc::channel();
    let hooks = Arc::new(Hook {
        armed: std::sync::atomic::AtomicBool::new(false),
        direction: std::sync::atomic::AtomicBool::new(true),
        entered,
        release: Mutex::new(hook_release),
    });
    let mut fixture = NativeReadFixture::with_hooks(Some(hooks.clone()));
    let control = fixture.session.control();
    for paused in [true, false] {
        let mut release_hook = Release(Some(release.clone()));
        hooks.direction.store(paused, Ordering::Release);
        hooks.armed.store(true, Ordering::Release);
        let (first_sent, first_received) = mpsc::channel();
        let first_control = control.clone();
        let first = std::thread::spawn(move || {
            let result = if paused {
                first_control.pause()
            } else {
                first_control.resume()
            };
            let _ = first_sent.send(result);
        });
        let requested = if paused {
            observe_pause_request(&control)
        } else {
            true
        };
        fixture.release();
        let publishing = hook_entered.recv_timeout(Duration::from_secs(3));
        let (second_sent, second_received) = mpsc::channel();
        let second_control = control.clone();
        let second = std::thread::spawn(move || {
            let result = if paused {
                second_control.pause()
            } else {
                second_control.resume()
            };
            let _ = second_sent.send(result);
        });
        let early = second_received.recv_timeout(Duration::from_millis(30));
        let pending = matches!(early, Err(mpsc::RecvTimeoutError::Timeout));
        let while_publishing = (control.pause_settled(), control.state());
        release_hook.now();
        let first_result = first_received.recv_timeout(Duration::from_secs(3));
        let second_result = early.or_else(|_| second_received.recv_timeout(Duration::from_secs(3)));
        if first_result.is_err() || second_result.is_err() {
            control.stop();
        }
        let first_joined = first.join();
        let second_joined = second.join();
        let settled = (control.pause_settled(), control.state());
        assert!(
            fixture.entered.is_ok(),
            "native read callback did not enter"
        );
        assert!(requested);
        publishing.expect("first control did not enter the application hook");
        first_joined.unwrap();
        second_joined.unwrap();
        assert!(
            pending,
            "same-intent control returned before application publication: paused={paused}"
        );
        assert_eq!(
            while_publishing,
            (
                false,
                if paused {
                    SessionState::Running
                } else {
                    SessionState::Paused
                }
            )
        );
        first_result.unwrap().unwrap();
        second_result.unwrap().unwrap();
        assert_eq!(
            settled,
            (
                paused,
                if paused {
                    SessionState::Paused
                } else {
                    SessionState::Running
                }
            )
        );
        if paused {
            assert!(fixture.process.execution_quiescent());
        }
    }
    control.stop();
    fixture.session.shutdown().unwrap();
}

#[test]
fn tracking_failure_reaches_session_shutdown_without_host_death() {
    let app = Application::new(&[
        0xd2840010, 0xf2a10a10, // x16 = application data
        0xf9400200, 0xf9000600, 0xd40000e1,
    ]);
    let mut session = app.prepare();
    let control = session.control();
    let pid = session.process_id();
    let process = control
        .process_registry()
        .unwrap()
        .lock()
        .unwrap()
        .process(pid)
        .unwrap();
    let memory = process.memory().unwrap().retained_owner();
    let tracked = memory
        .begin_tracking(
            0x8502000,
            jinnxd_memory::PAGE_SIZE,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    tracked
        .register_fallible_action(Some(Arc::new(|_, _| {
            Err(Box::new(std::io::Error::other(
                "renderer cancelled readback",
            )))
        })))
        .unwrap();
    session.attached = true;
    GuestLifecycle::start(&mut session).unwrap();
    wait_for(|| control.state() == SessionState::Failed);
    assert!(matches!(
        process.halt().as_deref(),
        Some(jinnxd_kernel::ProcessHalt::Cpu(
            jinnxd_cpu::dispatch::lifecycle::ExecutionExit::Fault(
                jinnxd_cpu::guest::SemanticFault::MemoryAccess { .. }
            )
        ))
    ));
    let failure = control
        .shared
        .state
        .lock()
        .unwrap()
        .failure
        .clone()
        .unwrap();
    assert!(failure.to_string().contains("renderer cancelled readback"));
    drop(tracked);
    let _ = bounded(&control, "tracking failure shutdown", || session.shutdown());
    assert!(control.process_registry().is_none());
    assert!(process.memory().is_none());
    // The host remains usable for a second independent session after teardown.
    let mut next = app.prepare();
    next.shutdown().unwrap();
}
