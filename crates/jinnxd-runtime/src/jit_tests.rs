use super::tests::Application;
use super::*;
use jinnxd_host::GuestLifecycle;
use jinnxd_kernel::{Process, ProcessStatus};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

fn start(bytes: &[u8], debugging: bool) -> (Application, Session, Arc<Process>) {
    let app = Application::new(&[]);
    std::fs::write(&app.path, bytes).unwrap();
    let mut options = app.options();
    options.cpu.execution.workers = 0;
    options.debugger.enabled = debugging;
    options.debugger.address.set_port(0);
    options.debugger.suspend_on_start = false;
    let mut session = Session::prepare(
        options,
        LaunchRequest::new(&app.path),
        RuntimeProviders::default(),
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
    session.attached = true;
    GuestLifecycle::start(&mut session).unwrap();
    (app, session, process)
}
fn wait(session: &mut Session) -> jinnxd_vulkan::Result<bool> {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        match session.update() {
            Ok(false) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(1)),
            result => return result,
        }
    }
}
#[test]
fn jit_publishes_replacement_code_and_retains_closed_handles() {
    for bytes in [
        include_bytes!("../../../tests/guests/jit/client-normal.nro").as_slice(),
        include_bytes!("../../../tests/guests/jit/client-publication.nro").as_slice(),
    ] {
        let (_app, mut session, process) = start(bytes, false);
        let registry = Arc::downgrade(&session.control().process_registry().unwrap());
        let result = wait(&mut session);
        let halt = process.halt();
        let status = process.status();
        let shutdown = session.shutdown();
        assert!(
            matches!(result, Ok(true)),
            "execution: {result:?}; halt: {halt:?}"
        );
        assert!(halt.is_none(), "client fault: {halt:?}");
        assert_eq!(status, ProcessStatus::Exited);
        shutdown.unwrap();
        drop(process);
        drop(session);
        assert!(
            registry.upgrade().is_none(),
            "JIT session retained its registry after shutdown"
        );
    }
}
#[test]
fn jit_plugin_faults_do_not_return_success() {
    use jinnxd_cpu::{
        dispatch::lifecycle::ExecutionExit,
        guest::{GuestEvent, SemanticFault},
    };
    use jinnxd_kernel::ProcessHalt;
    let breakpoint = |halt: &ProcessHalt| {
        matches!(
            halt,
            ProcessHalt::Cpu(ExecutionExit::Event(GuestEvent::Breakpoint {
                immediate: 0x117,
                ..
            }))
        )
    };
    // An unmapped data access halts the plugin process instead of the host.
    let unmapped = |halt: &ProcessHalt| {
        matches!(
            halt,
            ProcessHalt::Cpu(ExecutionExit::Fault(SemanticFault::MemoryAccess {
                error: jinnxd_memory::GuestMemoryError::Unmapped { .. },
                write: false,
                ..
            }))
        )
    };
    type ExpectedHalt = fn(&ProcessHalt) -> bool;
    let cases: [(&[u8], ExpectedHalt); 2] = [
        (
            include_bytes!("../../../tests/guests/jit/client-brk.nro"),
            breakpoint,
        ),
        (
            include_bytes!("../../../tests/guests/jit/client-fault.nro"),
            unmapped,
        ),
    ];
    for (bytes, expected) in cases {
        let (_app, mut session, _) = start(bytes, false);
        let registry = Arc::downgrade(&session.control().process_registry().unwrap());
        let result = wait(&mut session);
        let failed = session.control().state() == crate::SessionState::Failed;
        let guest = session
            .control()
            .process_registry()
            .unwrap()
            .lock()
            .unwrap()
            .guest_processes()
            .into_iter()
            .find(|guest| guest.identity().metadata.name == b"Jit")
            .unwrap();
        assert!(
            guest.halt().as_deref().is_some_and(expected),
            "wrong plugin fault: {:?}",
            guest.halt()
        );
        let shutdown = session.shutdown();
        assert!(
            result.is_err() || failed,
            "plugin fault was not reported: {result:?}"
        );
        assert!(
            shutdown.is_err(),
            "faulted service unexpectedly completed normal retirement"
        );
        drop(guest);
        drop(session);
        assert!(
            registry.upgrade().is_none(),
            "faulted JIT session retained its registry"
        );
    }
}
#[test]
fn jit_guest_loop_pauses_and_stops_with_its_session() {
    let (_app, mut session, process) = start(
        include_bytes!("../../../tests/guests/jit/client-loop.nro"),
        true,
    );
    let control = session.control();
    let deadline = Instant::now() + Duration::from_secs(15);
    let guest = loop {
        assert!(!session.update().unwrap());
        control.pause().unwrap();
        process.debug_stop().unwrap();
        let state = process
            .debug_thread_state(process.main_thread_id())
            .unwrap();
        if state.registers.x[28] == 9 {
            let guest = control
                .process_registry()
                .unwrap()
                .lock()
                .unwrap()
                .guest_processes()
                .into_iter()
                .find(|guest| guest.identity().metadata.name == b"Jit")
                .unwrap();
            guest.enable_debugger().unwrap();
            guest.debug_stop().unwrap();
            assert!(guest.execution_quiescent());
            break guest;
        }
        process.debug_resume(None).unwrap();
        control.resume().unwrap();
        assert!(
            Instant::now() < deadline,
            "client did not enter the plugin loop"
        );
        std::thread::sleep(Duration::from_millis(5));
    };
    let first = guest.debug_thread_state(guest.main_thread_id()).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    let second = guest.debug_thread_state(guest.main_thread_id()).unwrap();
    assert_eq!(first.pc, second.pc);
    control.resume().unwrap();
    let id = guest.main_thread_id();
    guest.debug_begin_step(id).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !guest.debug_step_finished(id) || !guest.execution_quiescent() {
        assert!(Instant::now() < deadline, "hosted guest step did not stop");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(guest.take_debug_stops().iter().any(|stop| stop.stepped));
    guest.debug_resume(None).unwrap();
    process.debug_resume(None).unwrap();
    control.stop();
    session.shutdown().unwrap();
    assert_eq!(control.state(), crate::SessionState::Stopped);
}

#[test]
fn jit_blocked_supervisor_call_cancels_with_session() {
    let (_app, mut session, process) = start(
        include_bytes!("../../../tests/guests/jit/client-sleep.nro"),
        true,
    );
    let control = session.control();
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        assert!(!session.update().unwrap());
        control.pause().unwrap();
        process.debug_stop().unwrap();
        let state = process
            .debug_thread_state(process.main_thread_id())
            .unwrap();
        if state.registers.x[28] == 9 {
            let guest = control
                .process_registry()
                .unwrap()
                .lock()
                .unwrap()
                .guest_processes()
                .into_iter()
                .find(|guest| guest.identity().metadata.name == b"Jit")
                .unwrap();
            guest.enable_debugger().unwrap();
            guest.debug_stop().unwrap();
            let state = guest.debug_thread_state(guest.main_thread_id()).unwrap();
            if state.registers.x[0] == 0x7fff_ffff_ffff_ffff {
                break;
            }
            guest.debug_resume(None).unwrap();
        }
        process.debug_resume(None).unwrap();
        control.resume().unwrap();
        assert!(
            Instant::now() < deadline,
            "plugin did not block in SleepThread"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    control.stop();
    session.shutdown().unwrap();
    assert_eq!(control.state(), crate::SessionState::Stopped);
}
