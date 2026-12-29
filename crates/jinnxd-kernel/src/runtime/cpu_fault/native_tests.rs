use super::*;
use std::{
    fs::File,
    io::Write,
    os::{fd::AsRawFd, unix::process::ExitStatusExt},
    sync::{OnceLock, atomic::AtomicI32},
};

static TRACE: OnceLock<Mutex<File>> = OnceLock::new();
static TRACE_FD: AtomicI32 = AtomicI32::new(-1);
struct Logger;
static LOGGER: Logger = Logger;

fn trace(value: serde_json::Value) {
    writeln!(TRACE.get().unwrap().lock().unwrap(), "{value}").unwrap();
}
impl log::Log for Logger {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }
    fn log(&self, record: &log::Record<'_>) {
        if matches!(record.target(), "Cpu" | "jinnxd_kernel::memory_storage") {
            trace(
                serde_json::json!({"phase":"log", "level":record.level().to_string(),
                "target":record.target(), "message":record.args().to_string()}),
            );
        }
    }
    fn flush(&self) {
        trace(serde_json::json!({"phase":"flush"}));
        TRACE.get().unwrap().lock().unwrap().sync_all().unwrap();
    }
}

#[expect(
    unsafe_code,
    reason = "the fatal-signal fixture writes a marker and restores the default signal disposition"
)]
unsafe extern "C" fn prior(signal: i32, _: *mut libc::siginfo_t, _: *mut libc::c_void) {
    let marker = b"{\"phase\":\"prior\"}\n";
    // SAFETY: the trace file remains open until fatal delivery. Resetting the
    // disposition and re-raising preserves the signal's default fatal chain.
    unsafe {
        libc::write(
            TRACE_FD.load(Ordering::Acquire),
            marker.as_ptr().cast(),
            marker.len(),
        );
        libc::signal(signal, libc::SIG_DFL);
        libc::raise(signal);
    }
}
#[expect(
    unsafe_code,
    reason = "the fixture registers a process signal callback through sigaction"
)]
fn install_prior() {
    // SAFETY: a zeroed sigaction and initialized mask are valid inputs; the
    // callback has the SA_SIGINFO signature and lives for the child lifetime.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = prior as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO;
        libc::sigemptyset(&mut action.sa_mask);
        assert_eq!(
            libc::sigaction(libc::SIGSEGV, &action, std::ptr::null_mut()),
            0
        );
    }
}
#[expect(
    unsafe_code,
    reason = "the disposable child disables crash collection through prctl"
)]
fn disable_child_dump() {
    // SAFETY: this disposable child changes only its own dumpability. Piped
    // crash collectors can delay reaping despite the job's zero core limit.
    assert_eq!(unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) }, 0);
}

fn process(id: u64) -> ProcessExecutionOwner {
    process_with_code(id, &[0xd4000001])
}

fn process_with_code(id: u64, instructions: &[u32]) -> ProcessExecutionOwner {
    let memory = super::super::tests::prepared_instructions(7, 0x1000, 44, 0, &[], instructions);
    crate::test_support::process(
        memory,
        ProcessConfig {
            process_id: id,
            main_thread_id: 7,
            memory_limit: 0x100000,
            thread_limit: 1,
            tls_page_limit: 1,
            check_kernel_version: false,
            allow_code_memory_for_jit: false,
        },
    )
    .unwrap()
}

fn run_child(test: &str, mode: &str, path: &std::path::Path) -> std::process::Output {
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            test,
            "--nocapture",
            "--test-threads=1",
        ])
        .env("JINNXD_NATIVE_INVALID_CHILD", mode)
        .env("JINNXD_NATIVE_INVALID_TRACE", path)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let mut timed_out = false;
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() >= deadline {
            child.kill().unwrap();
            timed_out = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let result = child.wait_with_output().unwrap();
    assert!(!timed_out, "{mode} child timed out: {result:?}");
    result
}

#[test]
fn invalid_access_prints_current_thread_before_its_outcome() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for mode in [
        "same",
        "foreign",
        "atomic",
        "arm",
        "arm_store",
        "vector",
        "cache_zero",
        "debug_step",
        "semantic",
    ] {
        let path = std::env::temp_dir().join(format!(
            "native-invalid-{}-{mode}.jsonl",
            std::process::id()
        ));
        let result = run_child(
            "runtime::cpu_fault::native_tests::native_invalid_access_child",
            mode,
            &path,
        );
        // A host read of guest memory is a host defect and is fatal; a
        // guest access ends its invocation with a typed memory fault.
        let host_read = matches!(mode, "same" | "foreign");
        if host_read {
            assert_eq!(
                result.status.signal(),
                Some(libc::SIGSEGV),
                "{mode}: {result:?}"
            );
        } else {
            assert!(result.status.success(), "{mode}: {result:?}");
        }
        let records: Vec<serde_json::Value> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let fault = records
            .iter()
            .find(|record| record["phase"] == "fault")
            .unwrap();
        assert_eq!(fault["current_process"], 0x51);
        assert_eq!(
            fault["memory_process"],
            if mode == "foreign" { 0x52 } else { 0x51 }
        );
        let snapshot = records
            .iter()
            .position(|record| record["phase"] == "snapshot")
            .unwrap();
        let tail = &records[snapshot + 1..];
        assert_eq!(tail.len(), 5, "{records:?}");
        for (record, level) in tail[..3].iter().zip(["INFO", "INFO", "ERROR"]) {
            assert_eq!(record["phase"], "log");
            assert_eq!(record["target"], "Cpu");
            assert_eq!(record["level"], level);
        }
        let address = fault["address"].as_u64().unwrap();
        assert!(
            tail[2]["message"]
                .as_str()
                .unwrap()
                .contains(&format!("0x{address:016X}"))
        );
        assert_eq!(tail[3]["phase"], "flush");
        assert_eq!(tail[4]["phase"], if host_read { "prior" } else { "halt" });
    }
}

#[test]
#[ignore = "subprocess entry; the parent verifies the access outcome and diagnostics"]
#[expect(
    unsafe_code,
    reason = "the child reads unmapped native mappings to exercise the fault handler"
)]
fn native_invalid_access_child() {
    disable_child_dump();
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mode = std::env::var("JINNXD_NATIVE_INVALID_CHILD")
        .expect("the invalid-access child requires its parent's mode");
    let file = File::create(std::env::var_os("JINNXD_NATIVE_INVALID_TRACE").unwrap()).unwrap();
    TRACE_FD.store(file.as_raw_fd(), Ordering::Release);
    assert!(TRACE.set(Mutex::new(file)).is_ok());
    log::set_logger(&LOGGER).unwrap();
    log::set_max_level(log::LevelFilter::Info);
    install_prior();
    let stepped = mode == "debug_step";
    let current = if stepped {
        process_with_code(0x51, &[0xf9400020]) // LDR X0,[X1]
    } else {
        process(0x51)
    };
    let other = (mode == "foreign").then(|| process(0x52));
    let current_memory = current.resources.memory.clone();
    current_memory.set_heap_capacity(PAGE_SIZE * 2);
    let frame = current_memory.set_heap_size(PAGE_SIZE).unwrap();
    let mut stack = [0; 16];
    stack[8..].copy_from_slice(&0x1234_5678_9abc_d000u64.to_le_bytes());
    current_memory.write(frame, &stack).unwrap();
    let faulting: &Process = other.as_deref().unwrap_or(&current);
    let memory = faulting.resources.memory.clone();
    memory.set_heap_capacity(PAGE_SIZE * 2);
    let mapped = memory.set_heap_size(PAGE_SIZE).unwrap();
    let hole = mapped + PAGE_SIZE;
    assert!(!memory.is_range_mapped(hole, 1));
    let view = memory.0.native.as_ref().unwrap().native_view().unwrap();
    let tracker = memory.0.tracker.clone();
    configure_diagnostics(&current, tracker, mapped, frame, stack, stepped);
    trace(serde_json::json!({"phase":"fault", "mode":mode,
        "memory_process":faulting.identity.id, "current_process":current.identity.id,
        "address":if matches!(mode.as_str(), "arm" | "arm_store" | "vector") {
            u64::from(hole as u32)
        } else { hole }}));
    if stepped {
        current.set_execution_paused(true).unwrap();
        crate::test_support::enable_debugger(&current);
        current.debug_stop().unwrap();
        current.start().unwrap();
        let id = current.main_thread_id();
        current
            .debug_update_thread(id, |state| {
                state.registers.x[1] = hole;
                state.registers.x[9] = 0x7788;
                state.registers.x[29] = frame;
                state.registers.sp = frame + 32;
            })
            .unwrap();
        current.set_execution_paused(false).unwrap();
        current.debug_begin_step(id).unwrap();
        super::super::tests::wait_native(&current);
        let halt = current.halt();
        assert!(
            matches!(
                halt.as_deref(),
                Some(ProcessHalt::Cpu(ExecutionExit::Fault(
                    jinnxd_cpu::guest::SemanticFault::MemoryAccess { address, .. }
                ))) if *address == hole
            ),
            "{halt:?}"
        );
        halted();
    }
    current.start_hosted().unwrap();
    let host = crate::HostedThread::attach(current.backing(), current.main_thread_id()).unwrap();
    {
        let mut context = super::super::host::tests::host_context(&host);
        context.state.registers.x[9] = 0x7788;
        context.state.registers.x[29] = frame;
        context.state.registers.sp = frame + 32;
        context.state.pc = 0x8500080;
    }
    let _callback = host.enter_callback();
    if !matches!(mode.as_str(), "same" | "foreign") {
        use jinnxd_cpu::guest::{GuestState, SemanticOptions, SystemRegisters};
        let (execution_mode, word): (_, u32) = match mode.as_str() {
            "atomic" => (ExecutionMode::A64, 0xc85f7c20), // LDXR X0,[X1]
            "cache_zero" => (ExecutionMode::A64, 0xd50b7421), // DC ZVA,X1
            "arm_store" => (ExecutionMode::Arm, 0xe5810000), // STR R0,[R1]
            "arm" => (ExecutionMode::Arm, 0xe5910000),    // LDR R0,[R1]
            "vector" => (ExecutionMode::Arm, 0xed910b00), // VLDR D0,[R1]
            "semantic" => (ExecutionMode::A64, 0xf9400020),
            _ => panic!("unknown invalid-access child mode: {mode}"),
        };
        let mut state = GuestState {
            mode: execution_mode,
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.x[1] = hole;
        let cpu_memory = crate::native_memory::CpuMemoryView(&memory.0);
        let fault = if mode == "semantic" {
            jinnxd_cpu::guest::DecodedInstruction::decode(execution_mode, word)
                .unwrap()
                .execute(&mut state, &cpu_memory, SystemRegisters::default())
                .unwrap_err()
        } else {
            jinnxd_cpu::x86_64::compiler::CompiledGraph::compile(
                0x1000,
                0x1000,
                execution_mode,
                &word.to_le_bytes(),
                SemanticOptions::host(),
                jinnxd_cpu::x86_64::compiler::Optimization::Optimized,
            )
            .unwrap()
            .execute_with_memory(&mut state, &cpu_memory)
            .unwrap_err()
            .fault
        };
        let expected = if execution_mode == ExecutionMode::A64 {
            hole
        } else {
            u64::from(hole as u32)
        };
        assert!(
            matches!(
                fault,
                jinnxd_cpu::guest::SemanticFault::MemoryAccess {
                    address,
                    error: jinnxd_memory::GuestMemoryError::Unmapped { .. },
                    ..
                } if address == expected
            ),
            "{mode}: {fault:?}"
        );
        halted();
    }
    // SAFETY: the retained production view owns the complete reservation. This
    // deliberate unmapped read exercises its real OS fault handler and chain.
    unsafe { std::ptr::read_volatile((view.base() + hole as usize) as *const u8) };
    panic!("an unmapped native read must reach fatal delivery");
}

/// Records the typed outcome and exits without dropping the fixture, which is
/// never shut down.
fn halted() -> ! {
    trace(serde_json::json!({"phase":"halt"}));
    std::process::exit(0);
}

fn configure_diagnostics(
    current: &Process,
    tracker: jinnxd_memory::MemoryTracker,
    mapped: u64,
    frame: u64,
    stack: [u8; 16],
    stepped: bool,
) {
    let native_thread = std::thread::current().id();
    let expected_pc = if stepped {
        current.memory().unwrap().entrypoint()
    } else {
        0x8500080
    };
    current
        .configure_execution(
            ProcessExecutionEnvironment {
                system: Arc::new(jinnxd_cpu::guest::SystemRegisters::default()),
                stop: Arc::new(AtomicBool::new(false)),
                gpu_ready: None,
                notify: Some(Arc::new(move |event| {
                    let ProcessNotification::InvalidAccess { snapshot, memory } = event else {
                        return;
                    };
                    if stepped {
                        assert_ne!(std::thread::current().id(), native_thread);
                    } else {
                        assert_eq!(std::thread::current().id(), native_thread);
                    }
                    assert_eq!((snapshot.process_id, snapshot.thread_id.0), (0x51, 7));
                    assert_eq!(snapshot.registers[9], 0x7788);
                    assert_eq!(snapshot.registers[29], frame);
                    assert_eq!((snapshot.pc, snapshot.sp), (expected_pc, frame + 32));
                    let mut observed = [0; 16];
                    memory.read_mapped(frame, &mut observed).unwrap();
                    assert_eq!(observed, stack);
                    let (done, completion) = std::sync::mpsc::channel();
                    let tracker = tracker.clone();
                    let worker = std::thread::spawn(move || {
                        let region = tracker
                            .begin_tracking(mapped, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
                            .unwrap();
                        region.reprotect(false).unwrap();
                        drop(region);
                        done.send(()).unwrap();
                    });
                    completion
                        .recv_timeout(std::time::Duration::from_secs(2))
                        .unwrap();
                    worker.join().unwrap();
                    trace(
                        serde_json::json!({"phase":"snapshot", "process":snapshot.process_id,
                "thread":snapshot.thread_id.0,"register":snapshot.registers[9],"frame":frame}),
                    );
                    print_basic_diagnostics(&snapshot, &memory);
                })),
            },
            false,
        )
        .unwrap();
}

#[test]
fn reprotect_failure_keeps_mapping_publication_and_access() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let path = std::env::temp_dir().join(format!("mapped-reprotect-{}.jsonl", std::process::id()));
    let output = run_child(
        "runtime::cpu_fault::native_tests::mapped_reprotect_failure_child",
        "mapping",
        &path,
    );
    assert!(output.status.success(), "{output:?}");
    let records: Vec<serde_json::Value> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let mapped = records
        .iter()
        .find(|record| record["phase"] == "mapped")
        .unwrap();
    let errors: Vec<_> = records
        .iter()
        .filter(|record| record["phase"] == "log")
        .collect();
    assert_eq!(errors.len(), 1, "{records:?}");
    assert_eq!(errors[0]["target"], "jinnxd_kernel::memory_storage");
    assert_eq!(errors[0]["level"], "ERROR");
    let message = errors[0]["message"].as_str().unwrap();
    for endpoint in ["start", "end"] {
        let address = mapped[endpoint].as_u64().unwrap();
        assert!(
            message.contains(&format!("0x{address:016X}")),
            "{records:?}"
        );
    }
}

#[test]
#[ignore = "subprocess entry; its parent verifies successful publication after host reprotection failure"]
#[expect(
    unsafe_code,
    reason = "the fixture writes a retained raw mapping after a failed tracking reprotection"
)]
fn mapped_reprotect_failure_child() {
    disable_child_dump();
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    assert_eq!(
        std::env::var("JINNXD_NATIVE_INVALID_CHILD").unwrap(),
        "mapping"
    );
    let file = File::create(std::env::var_os("JINNXD_NATIVE_INVALID_TRACE").unwrap()).unwrap();
    assert!(TRACE.set(Mutex::new(file)).is_ok());
    log::set_logger(&LOGGER).unwrap();
    log::set_max_level(log::LevelFilter::Info);
    let current = process(0x51);
    let memory = current.resources.memory.clone();
    memory.set_heap_capacity(2 * PAGE_SIZE);
    let address = memory.set_heap_size(0).unwrap();
    let _region = memory
        .0
        .tracker
        .begin_tracking(address, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let second = memory
        .0
        .tracker
        .begin_tracking(
            address + PAGE_SIZE,
            PAGE_SIZE,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    assert!(!memory.is_range_mapped(address, 2 * PAGE_SIZE));
    let view = memory.0.native.as_ref().unwrap().native_view().unwrap();
    let pointer = view.base() + address as usize;
    crate::test_support::reject_syscall::install_first_argument(libc::SYS_mprotect as u32, pointer);
    assert_eq!(memory.set_heap_size(2 * PAGE_SIZE).unwrap(), address);
    assert!(memory.is_range_mapped(address, 2 * PAGE_SIZE));
    let _pages = memory
        .0
        .read()
        .resolve_pages_storage(address, 2 * PAGE_SIZE)
        .unwrap();
    // SAFETY: the retained view owns this newly mapped writable page. The failed
    // tracking mprotect must neither revoke it nor turn mapping into an error.
    unsafe { std::ptr::write_volatile(pointer as *mut u64, 0x51) };
    let mut copied = [0; 8];
    memory.read_mapped(address, &mut copied).unwrap();
    assert_eq!(u64::from_le_bytes(copied), 0x51);
    assert!(!second.dirty());
    let _scope = jinnxd_memory::GuestMemoryScope::enter(Some(view.clone())).unwrap();
    // SAFETY: the second page is retained and mapped. Its real write fault must
    // recover through tracking, proving publication continued past the denial.
    unsafe { std::ptr::write_volatile((pointer + PAGE_SIZE as usize) as *mut u64, 0x52) };
    assert!(second.dirty());
    trace(serde_json::json!({"phase":"mapped", "start":address, "end":address+2*PAGE_SIZE}));
    // The child retains the denied tracked page until process exit. Retirement
    // would attempt another intentionally denied mprotect unrelated to mapping.
    std::process::exit(0);
}
