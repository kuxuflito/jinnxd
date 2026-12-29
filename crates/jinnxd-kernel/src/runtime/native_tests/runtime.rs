mod region_queries {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../jinnxd-memory/tests/support/region_queries.rs"
    ));
}
use super::guest::*;
use crate::{ProcessHalt, ProcessStatus};
use jinnxd_cpu::{dispatch::lifecycle::ExecutionExit, guest::GuestEvent};
use jinnxd_memory::{GuestMemory, GuestMemoryError};
use region_queries::RegionQueries;

#[test]
fn started_guest_executes_on_its_native_thread_without_driver() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_memory::PAGE_SIZE;
    use std::{sync::mpsc, thread, time::Duration};

    let mut code = Vec::new();
    mov(&mut code, 1, OUTPUT);
    code.extend([load(0, 1, 0), svc(10)]);
    let process =
        crate::test_support::process(prepare(false, &code, 7, 0x1001, true), config()).unwrap();
    let memory = process.memory().unwrap().retained_owner();
    let tracked = memory
        .begin_tracking(OUTPUT, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    tracked.modified_ranges().unwrap();
    let (observed, observation) = mpsc::channel();
    tracked
        .register_action(Some(std::sync::Arc::new(move |_, _| {
            observed
                .send(thread::current().id())
                .expect("native observer remains live");
        })))
        .unwrap();

    let controller = thread::current().id();
    process.start().unwrap();
    let native = observation.recv_timeout(Duration::from_secs(5));
    process.shutdown().unwrap();

    let native = native.expect("Start must execute guest code without a caller-side driver");
    assert_ne!(
        native, controller,
        "guest code must use its own persistent native thread"
    );
}

#[test]
fn loaded_nso_and_nro_observe_launch_stack_tls_and_process_exit() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for nro in [false, true] {
        let mut code = Vec::new();
        mov(&mut code, 16, OUTPUT);
        code.extend([
            store(0, 16, 0),
            store(1, 16, 8),
            store(18, 16, 16),
            0x910003e9,
            store(9, 16, 24),
            0xd53bd069,
            store(9, 16, 32),
        ]);
        mov(&mut code, 10, 0x12345678);
        code.extend([
            0xd10043ff,
            store(10, 31, 0),
            load(11, 31, 0),
            0x910043ff,
            store(11, 16, 40),
            svc(7),
            store(10, 16, 0x100),
        ]);
        let process = started(nro, &code);
        wait_native(&process);
        assert!(process.halt().is_none());
        assert_eq!(process.status(), ProcessStatus::Exited);
        assert_eq!(
            words(&process, OUTPUT, 6),
            [0, 0x8000, 1, 0x1008606000, 0x8604200, 0x12345678]
        );
        assert_eq!(words(&process, OUTPUT + 0x100, 1), [0]);
        // The exception slot and the main thread's slot are zero but for the
        // main thread's handle, 0x8000, at offset 0x110 of its slot.
        let mut tls = vec![0; 128];
        tls[0x310 / 8] = 0x8000;
        assert_eq!(words(&process, 0x8604000, 128), tls);
        process.shutdown().unwrap();
        assert!(process.memory().is_none());
    }
}

#[test]
fn close_handle_invalidates_lookup_but_keeps_current_thread() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 16, BSS);
    mov(&mut code, 0, 0xfeed000000008000);
    code.push(svc(0x16));
    code.push(store(0, 16, 0));
    mov(&mut code, 1, 0x8000);
    code.push(svc(0x25));
    code.extend([store(0, 16, 8), store(1, 16, 16)]);
    mov(&mut code, 1, 0xffff8000);
    code.push(svc(0x25));
    code.extend([
        store(0, 16, 24),
        store(1, 16, 32),
        svc(7),
        store(16, 16, 40),
    ]);
    let process = started(false, &code);
    wait_native(&process);
    assert!(process.halt().is_none());
    assert_eq!(words(&process, BSS, 6), [0, 0xe401, 0, 0, 0, 0]);
    assert_eq!(process.status(), ProcessStatus::Exited);
}

#[test]
fn open_handle_keeps_exited_thread_and_tls_until_shutdown() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 16, OUTPUT);
    code.extend([svc(10), store(16, 16, 0)]);
    let process = started(true, &code);
    wait_native(&process);
    assert!(process.halt().is_none());
    assert_eq!(process.status(), ProcessStatus::Started);
    assert_eq!(words(&process, OUTPUT, 1), [0]);
    process.memory().unwrap().write(0x8604200, &[0x9a]).unwrap();
    let mut byte = [0];
    process
        .memory()
        .unwrap()
        .read(0x8604200, &mut byte)
        .unwrap();
    assert_eq!(byte, [0x9a]);
    let limit = process.identity().resources.resource_limit.clone();
    assert_eq!(limit.values(crate::Resource::Thread).current, 1);
    process.shutdown().unwrap();
    assert_eq!(limit.values(crate::Resource::Thread).current, 0);
    assert!(process.memory().is_none());
    process.shutdown().unwrap();
}

#[test]
fn paused_native_start_runs_each_svc_once_after_resume() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 0, 0x8000);
    code.push(svc(0x16));
    mov(&mut code, 16, OUTPUT);
    code.push(store(0, 16, 0));
    code.push(svc(0x10));
    code.push(store(0, 16, 8));
    code.push(svc(7));
    let process =
        crate::test_support::process(prepare(false, &code, 7, 0x1001, true), config()).unwrap();
    assert_eq!(process.status(), ProcessStatus::Created);
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    assert!(process.execution_quiescent());
    assert_eq!(words(&process, OUTPUT, 2), [0, 0]);
    process.set_execution_paused(false).unwrap();
    wait_native(&process);
    assert!(process.halt().is_none());
    assert_eq!(process.status(), ProcessStatus::Exited);
    assert_eq!(words(&process, OUTPUT, 2), [0, 2]);
}

#[test]
fn unknown_svc_latches_original_address_without_effects() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let id = 0xff;
    let disable = 0u16;
    let mut code = Vec::new();
    mov(&mut code, 0, 0x8000);
    code.push(svc(id));
    mov(&mut code, 16, OUTPUT);
    code.push(store(0, 16, 0));
    let process =
        crate::test_support::process(prepare(false, &code, 7, 0x1001, true), config()).unwrap();
    process.start().unwrap();
    wait_native(&process);
    let halt = process
        .halt()
        .expect("unsupported SVC halts native execution");
    match halt.as_ref() {
        ProcessHalt::UnsupportedSvc { address, immediate } => {
            assert_eq!(*address, BASE + 0x90);
            assert_eq!(*immediate, id);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(process.status(), ProcessStatus::Started);
    assert_eq!(words(&process, OUTPUT, 1), [0]);
    process
        .memory()
        .unwrap()
        .write(0x8604300, &disable.to_le_bytes())
        .unwrap();
    assert!(std::sync::Arc::ptr_eq(&halt, &process.halt().unwrap()));
    assert!(native_execution_complete(&process));
    assert!(process.shutdown().is_err());
    assert!(process.memory().is_none());
}

#[test]
fn cpu_fault_is_retained_and_never_resumed_as_a_guest_exception() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    let target = BASE + 0x4000;
    mov(&mut code, 16, target);
    code.push(0xd61f0200); // BR X16 to an unmapped code page.
    let process = started(false, &code);
    assert!(
        !process
            .memory()
            .unwrap()
            .retained_owner()
            .is_range_mapped(target, 4)
    );
    wait_native(&process);
    let halt = process.halt().expect("fetch failure is retained");
    assert!(
        matches!(halt.as_ref(), ProcessHalt::Cpu(ExecutionExit::Fetch {
            address, error: GuestMemoryError::Unmapped { address: invalid },
        }) if *address == target && *invalid == target)
    );
    assert!(process.shutdown().is_err());
    assert!(process.memory().is_none());
    assert_eq!(process.status(), ProcessStatus::Started);
    assert!(std::sync::Arc::ptr_eq(&halt, &process.halt().unwrap()));
}

#[test]
fn decode_and_unmapped_fetch_fault_diagnostics_remain_terminal() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = started(false, &[0]);
    wait_native(&process);
    assert!(
        matches!(process.halt().as_deref(), Some(ProcessHalt::Cpu(ExecutionExit::Event(GuestEvent::Undefined { address, .. }))) if *address == BASE + 0x80)
    );
    let target = BASE + 0x4000;
    let mut code = Vec::new();
    mov(&mut code, 16, target);
    code.push(0xd61f0200);
    let process = started(false, &code);
    assert!(
        !process
            .memory()
            .unwrap()
            .retained_owner()
            .is_range_mapped(target, 4)
    );
    wait_native(&process);
    let halt = process
        .halt()
        .expect("invalid fetch halts the native guest");
    assert!(matches!(
        halt.as_ref(),
        ProcessHalt::Cpu(ExecutionExit::Fetch {
            address,
            error: GuestMemoryError::Unmapped { address: invalid },
        }) if *address == target && *invalid == target
    ));
    assert!(native_execution_complete(&process));
    assert!(std::sync::Arc::ptr_eq(&halt, &process.halt().unwrap()));
}

#[test]
fn configured_process_and_thread_ids_keep_all_64_bits() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 16, OUTPUT);
    mov(&mut code, 1, 0xffff8001);
    code.extend([svc(0x24), store(1, 16, 0)]);
    mov(&mut code, 1, 0xffff8000);
    code.extend([svc(0x25), store(1, 16, 8), svc(7)]);
    let cfg = crate::ProcessConfig {
        process_id: 0x123456789abcdef0,
        main_thread_id: 0xfedcba9876543210,
        ..config()
    };
    let process = crate::test_support::process(prepare(true, &code, 7, 0x1001, true), cfg).unwrap();
    process.start().unwrap();
    wait_native(&process);
    assert_eq!(process.status(), ProcessStatus::Exited);
    assert_eq!(
        words(&process, OUTPUT, 2),
        [cfg.process_id, cfg.main_thread_id]
    );
}

#[cfg(target_os = "linux")]
#[test]
fn exclusive_process_owner_can_move_while_native_guest_finishes() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 16, OUTPUT);
    mov(&mut code, 9, 7);
    code.extend([0x91000529; 4]); // add x9, x9, #1
    code.extend([store(9, 16, 0), svc(7)]);
    let process =
        crate::test_support::process(prepare(false, &code, 7, 0x1001, true), config()).unwrap();
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    let process = std::thread::spawn(move || {
        process.set_execution_paused(false).unwrap();
        wait_native(&process);
        assert_eq!(words(&process, OUTPUT, 1), [11]);
        process
    })
    .join()
    .unwrap();
    assert_eq!(process.status(), ProcessStatus::Exited);
    assert_eq!(words(&process, OUTPUT, 1), [11]);
    process.shutdown().unwrap();
}

#[test]
fn loaded_execution_flushes_device_reads_and_tracks_stores() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_memory::{MemoryRange, PAGE_SIZE};
    let mut code = Vec::new();
    mov(&mut code, 1, OUTPUT);
    mov(&mut code, 2, BSS);
    code.extend([load(0, 1, 0), store(0, 2, 0)]);
    code.push(svc(10));
    let process =
        crate::test_support::process(prepare(false, &code, 7, 0x1001, true), config()).unwrap();
    let owner = process.memory().unwrap().retained_owner();
    owner.write(OUTPUT, &1u64.to_le_bytes()).unwrap();
    let read = owner
        .begin_tracking(OUTPUT, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    let write = owner
        .begin_tracking(BSS, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    read.modified_ranges().unwrap();
    write.modified_ranges().unwrap();
    let pages = owner.resolve_pages(OUTPUT, PAGE_SIZE).unwrap();
    read.register_action(Some(std::sync::Arc::new(move |_, _| {
        pages
            .write(0, &42u64.to_le_bytes())
            .expect("fixture readback failed");
    })))
    .unwrap();
    process.start().unwrap();
    wait_native(&process);
    assert!(process.halt().is_none());
    assert_eq!(words(&process, BSS, 1), [42]);
    assert_eq!(
        write.modified_ranges().unwrap(),
        vec![MemoryRange::new(BSS, PAGE_SIZE)]
    );
}

#[test]
fn cpu_memory_answers_mapping_queries_for_call_flag_analysis() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    // The call-boundary prescan asks the memory whether a page is mapped; a facade
    // without mapping queries keeps the analysis disabled for every title.
    let process =
        crate::test_support::process(prepare(false, &[svc(10)], 7, 0x1001, true), config())
            .unwrap();
    let memory = crate::loading::retained_cpu_memory(&process.memory().unwrap().retained_owner());
    assert_eq!(memory.mapped_size(BASE, 0x1000), Some(0x1000));
    assert_eq!(memory.mapped_size(BASE - 0x1000, 0x1000), Some(0));
}

#[test]
fn tracking_failure_preserves_bytes_and_halts_guest_calls() {
    use jinnxd_cpu::guest::SemanticFault;
    use jinnxd_memory::{PAGE_SIZE, RegionFlags};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut code = Vec::new();
    mov(&mut code, 1, OUTPUT);
    // BL enters a separate translated callee. Its failure must return through
    // the linked caller without executing this store or its following SVC.
    code.extend([
        0x94000003,
        store(0, 1, 8),
        svc(7),
        load(0, 1, 0),
        0xd65f03c0,
    ]);
    let process =
        crate::test_support::process(prepare(false, &code, 7, 0x1001, true), config()).unwrap();
    let memory = process.memory().unwrap().retained_owner();
    memory.write_mapped(OUTPUT, &[0xcc; 16]).unwrap();
    let tracked = memory
        .begin_tracking(OUTPUT, PAGE_SIZE, 1, RegionFlags::NONE)
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    tracked
        .register_fallible_action(Some(Arc::new({
            let calls = calls.clone();
            move |_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
                Err(Box::new(std::io::Error::other("renderer readback failed")))
            }
        })))
        .unwrap();
    for _ in 0..2 {
        let mut destination = [0x5a; 8];
        assert!(matches!(
            memory.cpu_view().read(OUTPUT, &mut destination),
            Err(GuestMemoryError::Tracking(_))
        ));
        assert_eq!(destination, [0x5a; 8]);
    }
    process.start().unwrap();
    wait_native(&process);
    assert!(
        matches!(process.halt().as_deref(), Some(ProcessHalt::Cpu(ExecutionExit::Fault(
        SemanticFault::MemoryAccess { address, error: GuestMemoryError::Tracking(_), .. }
    ))) if *address == OUTPUT)
    );
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    let mut stored = [0; 16];
    memory.read_mapped(OUTPUT, &mut stored).unwrap();
    assert_eq!(stored, [0xcc; 16]);
    drop(tracked);
    assert!(process.shutdown().is_err());
    assert!(process.memory().is_none());
}
