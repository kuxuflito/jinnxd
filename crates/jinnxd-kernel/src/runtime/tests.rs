mod region_queries {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../jinnxd-memory/tests/support/region_queries.rs"
    ));
}
use super::*;
use crate::{PageState, Permission, PreparationError, PreparationLimits};
use jinnxd_content::{npdm::parse_npdm, parse_nso};
use jinnxd_memory::{GuestMemory, GuestMemoryError};
use region_queries::RegionQueries;
use serde_json::Value;

pub(crate) use super::host::tests::{host_context, thread_context};

struct MainSnapshot {
    id: ThreadId,
    state: jinnxd_cpu::a64::A64State,
    pc: u64,
    running: bool,
}
fn main_snapshot(process: &Process) -> Option<MainSnapshot> {
    let id = process.main_thread_id();
    let slot = process.threads.lock().unwrap().get(&id)?.upgrade()?;
    if !slot.identity.scheduling.is_halted() {
        return None;
    }
    let context = thread_context(process, &slot.thread).ok()?;
    if !slot.identity.scheduling.is_halted() {
        return None;
    }
    Some(MainSnapshot {
        id,
        state: context.state.registers.clone(),
        pc: context.state.pc,
        running: process.running.lock().unwrap().slots.contains_key(&id),
    })
}
fn main_thread(process: &Process) -> MainSnapshot {
    main_snapshot(process).expect("main context is available")
}
fn lookup(process: &Process, handle: u32) -> Option<ThreadId> {
    process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(handle)
        .map(|slot| slot.identity.id)
}
fn finish_native_retirement(_process: &Process, action: crate::OwnedObject) {
    assert!(matches!(
        (action)
            .release(&crate::RetirementContext::native())
            .unwrap(),
        ()
    ));
}
fn paused_process(
    memory: crate::ProcessMemoryInput,
    config: ProcessConfig,
) -> Result<ProcessExecutionOwner, ProcessError> {
    let owner = crate::test_support::process(memory, config)?;
    owner.set_execution_paused(true)?;
    Ok(owner)
}
pub(crate) fn native_thread_finished(slot: &ThreadSlot) -> bool {
    slot.native
        .lock()
        .unwrap()
        .handle
        .as_ref()
        .is_some_and(std::thread::JoinHandle::is_finished)
}
pub(super) fn native_execution_complete(process: &Process) -> bool {
    process
        .native_threads
        .lock()
        .unwrap()
        .values()
        .all(|slot| native_thread_finished(slot))
}
pub(crate) fn wait_native(process: &Process) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !native_execution_complete(process) {
        assert!(
            std::time::Instant::now() < deadline,
            "native guest did not complete"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
pub(crate) fn wait_until(condition: impl Fn() -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !condition() {
        assert!(
            std::time::Instant::now() < deadline,
            "native observation timed out"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
fn wait_debug_step(process: &Process, id: ThreadId) {
    wait_until(|| process.debug_step_finished(id) && process.execution_quiescent());
}

fn resume_to_completion(process: &Process) {
    process.set_execution_paused(false).unwrap();
    wait_native(process);
}

pub(crate) fn config() -> ProcessConfig {
    ProcessConfig {
        process_id: 0x51,
        main_thread_id: 0,
        memory_limit: 0x100000,
        thread_limit: 1,
        tls_page_limit: 1,
        check_kernel_version: false,
        allow_code_memory_for_jit: false,
    }
}

fn prepared(flags: u8, stack: u32) -> crate::ProcessMemoryInput {
    prepared_profile(flags, stack, 44, 2, &[])
}

fn prepared_profile(
    flags: u8,
    stack: u32,
    priority: u8,
    core: u8,
    caps: &[u32],
) -> crate::ProcessMemoryInput {
    prepared_instructions(flags, stack, priority, core, caps, &[0xd4000001])
}

pub(crate) fn prepared_instructions(
    flags: u8,
    stack: u32,
    priority: u8,
    core: u8,
    caps: &[u32],
    instructions: &[u32],
) -> crate::ProcessMemoryInput {
    prepared_with_resources(flags, stack, priority, core, caps, instructions, 0)
}

pub(crate) fn prepared_with_resources(
    flags: u8,
    stack: u32,
    priority: u8,
    core: u8,
    caps: &[u32],
    instructions: &[u32],
    system_resource_size: u32,
) -> crate::ProcessMemoryInput {
    prepared_with_resource_region(
        flags,
        stack,
        priority,
        core,
        caps,
        instructions,
        (system_resource_size, 0),
    )
}

pub(crate) fn prepared_applet_with_resources(
    flags: u8,
    stack: u32,
    priority: u8,
    core: u8,
    caps: &[u32],
    instructions: &[u32],
    system_resource_size: u32,
) -> crate::ProcessMemoryInput {
    prepared_with_resource_region(
        flags,
        stack,
        priority,
        core,
        caps,
        instructions,
        (system_resource_size, 1),
    )
}

fn prepared_with_resource_region(
    flags: u8,
    stack: u32,
    priority: u8,
    core: u8,
    caps: &[u32],
    instructions: &[u32],
    resource_region: (u32, u32),
) -> crate::ProcessMemoryInput {
    input_with_resource_region(
        flags,
        stack,
        priority,
        core,
        caps,
        instructions,
        resource_region,
    )
}

fn input_with_resource_region(
    flags: u8,
    stack: u32,
    priority: u8,
    core: u8,
    caps: &[u32],
    instructions: &[u32],
    resource_region: (u32, u32),
) -> crate::ProcessMemoryInput {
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
    for (index, instruction) in instructions.iter().enumerate() {
        bytes[0x100 + index * 4..0x104 + index * 4].copy_from_slice(&instruction.to_le_bytes());
    }
    let image = parse_nso(&bytes, 0x3000).unwrap();
    let mut meta = include_bytes!("../../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
    meta[0xc] = flags;
    meta[0xe] = priority;
    meta[0xf] = core;
    meta[0x14..0x18].copy_from_slice(&resource_region.0.to_le_bytes());
    let acid = u32::from_le_bytes(meta[0x78..0x7c].try_into().unwrap()) as usize;
    let acid_flags = u32::from_le_bytes(meta[acid + 0x20c..acid + 0x210].try_into().unwrap());
    meta[acid + 0x20c..acid + 0x210]
        .copy_from_slice(&((acid_flags & !0x3c) | resource_region.1 << 2).to_le_bytes());
    let aci = u32::from_le_bytes(meta[0x70..0x74].try_into().unwrap()) as usize;
    let caps_start =
        aci + u32::from_le_bytes(meta[aci + 0x30..aci + 0x34].try_into().unwrap()) as usize;
    let caps_size = u32::from_le_bytes(meta[aci + 0x34..aci + 0x38].try_into().unwrap()) as usize;
    meta[caps_start..caps_start + caps_size].fill(0xff);
    for (index, word) in caps.iter().enumerate() {
        meta[caps_start + index * 4..caps_start + index * 4 + 4]
            .copy_from_slice(&word.to_le_bytes());
    }
    meta[0x1c..0x20].copy_from_slice(&stack.to_le_bytes());
    crate::ProcessMemoryInput::application(
        &[image],
        &parse_npdm(&meta).unwrap(),
        b"runtime",
        0,
        PreparationLimits {
            max_modules: 1,
            max_code_bytes: 0x3000,
            max_metadata_bytes: 0x8000,
        },
        crate::PreparationOptions::default(),
    )
    .unwrap()
}

fn recorded_rows() -> impl Iterator<Item = Value> {
    include_str!("../../../../tests/fixtures/kernel-runtime.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
}

#[test]
fn runtime_start_matches_the_recorded_launches() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut cases = 0;
    for row in
        recorded_rows().filter(|row| row["operation"] == "start" && row["input"]["failure"] == "")
    {
        cases += 1;
        let process = paused_process(
            prepared(
                row["input"]["flags"].as_u64().unwrap() as u8 & !0x40,
                row["input"]["stack"].as_u64().unwrap() as u32,
            ),
            config(),
        )
        .unwrap();
        assert_eq!(process.status(), ProcessStatus::Created);
        assert_eq!(
            process.accounting_snapshot().reserved_memory,
            row["before"]["memory"].as_u64().unwrap()
        );
        assert_eq!(
            process.identity.exception_tls,
            row["exceptionTls"].as_u64().unwrap()
        );
        process.start().unwrap();
        assert_eq!(process.status(), ProcessStatus::Started);
        assert_eq!(
            process.accounting_snapshot().reserved_memory,
            row["after"]["memory"].as_u64().unwrap()
        );
        assert_eq!(process.accounting_snapshot().reserved_threads, 1);
        assert_eq!(
            process.accounting_snapshot().heap_capacity,
            row["after"]["heapCapacity"].as_u64().unwrap()
        );
        let thread = main_thread(&process);
        let registers: Vec<_> = thread
            .state
            .x
            .iter()
            .copied()
            .chain([thread.state.sp])
            .collect();
        assert_eq!(
            registers,
            row["registers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect::<Vec<_>>()
        );
        assert_eq!(thread.pc, row["pc"].as_u64().unwrap());
        assert_eq!(thread.state.tpidrro_el0, row["tls"].as_u64().unwrap());
        assert!(thread.running);
        assert_eq!(thread.state.v, [[0; 2]; 32]);
        assert_eq!(
            thread.state.nzcv(),
            jinnxd_cpu::a64::A64State::default().nzcv()
        );
        assert_eq!((thread.state.fpcr(), thread.state.fpsr), (0, 0));
        assert_eq!(
            process.handles.lock().unwrap().capacity() as u64,
            row["after"]["handleTableSize"].as_u64().unwrap()
        );
        assert_eq!(
            process.accounting_snapshot().tls_slots as usize,
            row["after"]["tlsSlots"][0]["free"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|value| **value == false)
                .count()
        );
        assert_eq!(lookup(&process, 0x8000), Some(thread.id));
        for (address, field) in [
            (process.identity.exception_tls, "exceptionBytes"),
            (thread.state.tpidrro_el0, "threadBytes"),
        ] {
            let mut expected: Vec<_> = row[field]
                .as_str()
                .unwrap()
                .as_bytes()
                .chunks_exact(2)
                .map(|bytes| u8::from_str_radix(std::str::from_utf8(bytes).unwrap(), 16).unwrap())
                .collect();
            // The recording leaves out the main thread's handle, which the
            // kernel stores at offset 0x110 of the thread's TLS slot.
            if field == "threadBytes" {
                expected[0x110..0x114].copy_from_slice(&0x8000u32.to_le_bytes());
            }
            let mut actual = vec![0xa5; expected.len()];
            process
                .memory()
                .unwrap()
                .read(address, &mut actual)
                .unwrap();
            assert_eq!(actual, expected);
        }
        assert!(matches!(
            process.start(),
            Err(ProcessError::Kernel(KernelError::InvalidState))
        ));
    }
    assert_eq!(cases, 4);
}

#[test]
fn all_a64_layouts_share_tls_slots_and_keep_guards_unmapped() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for (flags, tls, stack) in [
        (1, 0x204000, 0x209000),
        (3, 0x8004000, 0x8009000),
        (5, 0x204000, 0x209000),
        (7, 0x8604000, 0x1008604000),
    ] {
        let process = paused_process(prepared(flags, 0x1001), config()).unwrap();
        assert!(Arc::ptr_eq(
            &process.kernel.process(process.identity.id).unwrap(),
            &process.identity,
        ));
        assert_eq!(process.identity.exception_tls, tls);
        process.start().unwrap();
        let memory = process.memory().unwrap();
        let state = &main_thread(&process).state;
        assert_eq!(state.sp, stack + 0x2000);
        assert_eq!(state.tpidrro_el0, tls + 0x200);
        assert_eq!(process.accounting_snapshot().tls_slots, 2);
        for (address, kind) in [(tls, PageState::ThreadLocal), (stack, PageState::Stack)] {
            let page = memory.page_at(address).unwrap();
            assert_eq!((page.state, page.permission), (kind, Permission::ReadWrite));
            let mut expected = [0; 4096];
            if kind == PageState::ThreadLocal {
                // The main thread's slot follows the exception slot and holds
                // the main thread's handle.
                expected[0x310..0x314].copy_from_slice(&(state.x[1] as u32).to_le_bytes());
            }
            let mut bytes = [0xa5; 4096];
            memory.read(address, &mut bytes).unwrap();
            assert_eq!(bytes, expected);
            memory.write(address, &[9]).unwrap();
            memory.read(address, &mut bytes[..1]).unwrap();
            assert_eq!(bytes[0], 9);
            assert!(matches!(
                memory.read(address - 1, &mut [0]),
                Err(GuestMemoryError::Unmapped { .. })
            ));
        }
        assert_eq!(memory.fetch_word(0x8500000).unwrap(), 0xd4000001);
        memory.write(stack + 0x1fff, &[0x7e]).unwrap();
        let mut last = [0];
        memory.read(stack + 0x1fff, &mut last).unwrap();
        assert_eq!(last, [0x7e]);
        for end in [stack + 0x2000, tls + 0x1000] {
            assert!(matches!(
                memory.read(end, &mut last),
                Err(GuestMemoryError::Unmapped { .. })
            ));
        }
    }
}

#[test]
fn runtime_admission_order_and_stack_rounding() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let cfg = ProcessConfig {
        thread_limit: 0,
        memory_limit: 0x3000,
        ..config()
    };
    let process = paused_process(prepared(1, u32::MAX), cfg).unwrap();
    assert!(matches!(
        process.start(),
        Err(ProcessError::Kernel(KernelError::ResourceLimitExceeded))
    ));
    let cfg = ProcessConfig {
        thread_limit: 1,
        ..cfg
    };
    let process = paused_process(prepared(1, u32::MAX), cfg).unwrap();
    assert!(matches!(
        process.start(),
        Err(ProcessError::Kernel(KernelError::OutOfMemory))
    ));
    assert_eq!(process.status(), ProcessStatus::Created);
    assert_eq!(process.accounting_snapshot().reserved_memory, 0x3000);
    assert_eq!(process.accounting_snapshot().reserved_threads, 0);
    for (flags, stack) in [(3, u32::MAX), (7, 0x1001)] {
        let process = paused_process(prepared(flags, stack), cfg).unwrap();
        assert!(matches!(
            process.start(),
            Err(ProcessError::Kernel(KernelError::ResourceLimitExceeded))
        ));
    }
    let cfg = ProcessConfig {
        memory_limit: 0x5000,
        ..cfg
    };
    let process = paused_process(prepared(7, 0x1001), cfg).unwrap();
    process.start().unwrap();
    assert_eq!(process.accounting_snapshot().reserved_memory, 0x5000);
}

#[test]
fn startup_tls_exhaustion_finishes_returned_error_cleanup() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = paused_process(prepared(7, 0x2000), config()).unwrap();
    // Exception TLS occupies one slot; fill the real remaining slots before Start.
    for _ in 0..7 {
        process.resources.allocate_tls().unwrap();
    }
    assert!(matches!(
        process.start(),
        Err(ProcessError::Kernel(KernelError::OutOfMemory))
    ));
    assert_eq!(process.status(), ProcessStatus::Created);
    assert_eq!(process.accounting_snapshot().main_thread_stack_size, 0);
    assert!(process.handles.lock().unwrap().is_empty());
    assert_eq!(process.resources.thread_count(), 0);
    let thread = process.resources.resource_limit.values(Resource::Thread);
    assert_eq!((thread.current, thread.available_current), (0, 0));
    let memory = process.resources.resource_limit.values(Resource::Memory);
    assert_eq!((memory.current, memory.available_current), (0x3000, 0x3000));
    assert!(process.identity.lifecycle.try_lock().is_ok());
}

#[test]
fn stack_map_failure_keeps_cleanup_fault_and_skipped_charges() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut registry = crate::test_support::registry(0x100000).unwrap();
    let mut regions = crate::KernelMemoryConfiguration::default()
        .regions()
        .unwrap();
    regions[0].size = 0x6000;
    Arc::get_mut(&mut registry.kernel).unwrap().memory_pools =
        crate::MemoryPools::new(regions).unwrap();
    let id = registry
        .create_application(prepared(7, 0x2000), config())
        .unwrap();
    let _other_pages = registry
        .kernel
        .memory_pools
        .allocate(crate::MemoryRegion::Application, 2)
        .unwrap();
    assert_eq!(
        registry
            .kernel
            .memory_pools
            .region_info(0)
            .unwrap()
            .free_pages,
        1
    );
    let process = registry.process(id).unwrap();
    assert!(matches!(
        process.start(),
        Err(ProcessError::UninitializedHandleTable)
    ));
    assert!(*process.teardown_stopped.lock().unwrap());
    assert_eq!(process.status(), ProcessStatus::Created);
    assert_eq!(process.accounting_snapshot().main_thread_stack_size, 0);
    assert_eq!(process.resources.thread_count(), 0);
    let thread = process.resources.resource_limit.values(Resource::Thread);
    assert_eq!((thread.current, thread.available_current), (1, 1));
    let memory = process.resources.resource_limit.values(Resource::Memory);
    assert_eq!((memory.current, memory.available_current), (0x5000, 0x5000));
    assert!(process.identity.lifecycle.try_lock().is_ok());
}

#[test]
fn startup_rejects_native_prepopulated_table_before_admission() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = paused_process(prepared(7, 0x2000), config()).unwrap();
    let handle = process
        .handles
        .lock()
        .unwrap()
        .insert(Arc::new(7u64))
        .unwrap();
    assert!(matches!(process.start(), Err(ProcessError::InvalidConfig)));
    assert_eq!(
        *process
            .handles
            .lock()
            .unwrap()
            .get_typed::<u64>(handle)
            .unwrap(),
        7
    );
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Thread)
            .current,
        0
    );
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Memory)
            .current,
        0x3000
    );
}

#[test]
fn runtime_rejects_invalid_config_and_admits_arm() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for process_id in [0, 0x50, u64::MAX] {
        assert!(matches!(
            paused_process(
                prepared(7, 0),
                ProcessConfig {
                    process_id,
                    ..config()
                }
            ),
            Err(ProcessError::InvalidConfig)
        ));
    }
    let arm = paused_process(prepared(0, 0), config()).unwrap();
    arm.start().unwrap();
    assert_eq!(
        thread_context(
            &arm,
            &arm.threads.lock().unwrap()[&ThreadId(0)]
                .upgrade()
                .unwrap()
                .thread
        )
        .unwrap()
        .state
        .mode,
        ExecutionMode::Arm
    );
    let mut cfg = config();
    cfg.tls_page_limit = 0;
    assert!(matches!(
        paused_process(prepared(7, 0), cfg),
        Err(ProcessError::Kernel(KernelError::OutOfMemory))
    ));
    cfg.memory_limit = 0;
    assert!(matches!(
        paused_process(prepared(7, 0), cfg),
        Err(ProcessError::Kernel(KernelError::ResourceLimitExceeded))
    ));
}

#[test]
fn closed_guest_engine_halts_native_admission_without_executing() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = running_program(&[0x91000400, 0x17ffffff]);
    let engine = process.cpu_engine().unwrap();
    let before = main_thread(&process).pc;
    engine.shutdown();
    resume_to_completion(&process);
    assert!(matches!(
        process.halt().as_deref(),
        Some(ProcessHalt::Svc(crate::SvcFault::Process(
            ProcessError::Host(_)
        )))
    ));
    assert_eq!(main_thread(&process).pc, before);
}

#[test]
fn cpu_config_replaces_created_owner_and_retirement_stops_it() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::{
        dispatch::lifecycle::ExecutionContext,
        guest::{GuestState, SystemRegisters},
    };
    let process = paused_process(prepared(7, 0), config()).unwrap();
    let previous = process.cpu_engine().unwrap();
    let weak_previous = Arc::downgrade(&previous);
    let address = process.memory().unwrap().modules()[0].text.start;
    process
        .configure_cpu(CpuOptions {
            workers: 0,
            ..Default::default()
        })
        .unwrap();
    let engine = process.cpu_engine().unwrap();
    assert!(!Arc::ptr_eq(&previous, &engine));
    let mut context = ExecutionContext::with_control(
        Default::default(),
        GuestState {
            pc: address,
            ..Default::default()
        },
    );
    assert!(matches!(
        previous
            .run(&mut context, 1, SystemRegisters::default())
            .exit,
        ExecutionExit::Shutdown
    ));
    drop(previous);
    assert!(weak_previous.upgrade().is_none());
    let outcome = engine.run(&mut context, 1, SystemRegisters::default());
    assert_eq!(outcome.executed, 1);
    assert!(matches!(outcome.exit, ExecutionExit::Event(_)));
    process.start().unwrap();
    assert!(matches!(
        process.configure_cpu(CpuOptions::default()),
        Err(ProcessError::Kernel(KernelError::InvalidState))
    ));
    process.shutdown().unwrap();

    process.shutdown().unwrap();
    assert_eq!(process.status(), ProcessStatus::Exited);
    assert!(matches!(
        engine.run(&mut context, 1, SystemRegisters::default()).exit,
        ExecutionExit::Shutdown
    ));
}

#[test]
fn process_exit_flushes_cache_before_disposal_and_restarts_warm() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let root = std::env::temp_dir().join(format!("jinnxd-process-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let paths = PersistentPaths::initialize(
        &root,
        jinnxd_cpu::dispatch::persistence_session::PtcCacheInfo::new(
            1,
            "0000000000000002".into(),
            "0000000000000002".into(),
            0,
            "1.0".into(),
            "Application".into(),
            "default".into(),
        ),
        true,
    )
    .unwrap()
    .unwrap();
    let code = [0x91000673, 0xd40000e1];
    let make = |workers, instructions: &[u32]| {
        let process = paused_process(
            prepared_instructions(7, 0x1001, 44, 2, &[], instructions),
            config(),
        )
        .unwrap();
        process
            .configure_cpu(CpuOptions {
                workers,
                ..Default::default()
            })
            .unwrap();
        process
    };
    let first = make(0, &code);
    first.start_cpu_persistence(paths.clone()).unwrap();
    first.start().unwrap();
    let slot = first.running.lock().unwrap().slots[&first.main_thread_id()].clone();
    let entrypoint = first.memory().unwrap().entrypoint();
    let before = main_thread(&first).state.x[19];
    resume_to_completion(&first);
    assert!(first.halt().is_none());
    assert_eq!(
        thread_context(&first, &slot.thread)
            .unwrap()
            .state
            .registers
            .x[19],
        before + 1
    );
    let cold_profile = first.cpu_engine().unwrap().profile();
    assert_eq!(cold_profile.len(), 1);
    assert_eq!(
        cold_profile[0].tier,
        jinnxd_cpu::dispatch::provider::CompilationTier::Baseline
    );
    assert_eq!(first.status(), ProcessStatus::Exited);
    assert!(first.cpu_persistence_error().is_none());
    assert!(paths.native.is_file());
    assert!(paths.profile.is_file());
    first.shutdown().unwrap();
    first.shutdown().unwrap();
    drop(first);

    let second = make(1, &code);
    // The cache loads at the first guest entry, not at registration.
    second.start_cpu_persistence(paths.clone()).unwrap();
    let engine = second.cpu_engine().unwrap();
    assert!(engine.profile().is_empty());
    assert_eq!(engine.cached_count(), 0);
    second.start().unwrap();
    let slot = second.running.lock().unwrap().slots[&second.main_thread_id()].clone();
    let before = thread_context(&second, &slot.thread)
        .unwrap()
        .state
        .registers
        .x[19];
    resume_to_completion(&second);
    assert!(second.halt().is_none());
    assert_eq!(engine.profile(), cold_profile);
    let context = thread_context(&second, &slot.thread).unwrap();
    assert_eq!(context.state.registers.x[19], before + 1);
    assert_eq!(context.state.pc, entrypoint + 8);
    drop(context);
    assert_eq!(engine.cached_count(), 0);
    assert_eq!(second.status(), ProcessStatus::Exited);
    second.shutdown().unwrap();
    second.shutdown().unwrap();
    assert!(second.cpu_persistence_error().is_none());
    drop(second);

    let changed = make(1, &[0x91000a73, 0xd40000e1]);
    changed.start_cpu_persistence(paths).unwrap();
    let engine = changed.cpu_engine().unwrap();
    assert_eq!(engine.cached_count(), 0);
    changed.start().unwrap();
    let slot = changed.running.lock().unwrap().slots[&changed.main_thread_id()].clone();
    let before = thread_context(&changed, &slot.thread)
        .unwrap()
        .state
        .registers
        .x[19];
    resume_to_completion(&changed);
    assert!(changed.halt().is_none());
    assert_eq!(engine.profile(), cold_profile);
    let context = thread_context(&changed, &slot.thread).unwrap();
    assert_eq!(context.state.registers.x[19], before + 2);
    assert_eq!(context.state.pc, entrypoint + 8);
    drop(context);
    assert_eq!(engine.cached_count(), 0);
    assert_eq!(changed.status(), ProcessStatus::Exited);
    assert!(changed.cpu_persistence_error().is_none());
    changed.shutdown().unwrap();
    changed.shutdown().unwrap();
    drop(changed);
    std::fs::remove_dir_all(root).unwrap();
}

/// Runs a process whose code is the one `instruction` until it ends, with
/// `notify` observing its notifications.
fn run_observed(
    instruction: u32,
    notify: impl Fn(ProcessNotification) + Send + Sync + 'static,
) -> ProcessExecutionOwner {
    let process = paused_process(
        prepared_instructions(7, 0x1001, 44, 2, &[], &[instruction]),
        config(),
    )
    .unwrap();
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: Arc::new(execution::KernelClock {
                    wake: process.scheduler.wake().clone(),
                    platform: process.scheduler.platform(),
                }),
                stop: Arc::new(AtomicBool::new(false)),
                gpu_ready: None,
                notify: Some(Arc::new(notify)),
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    resume_to_completion(&process);
    process
}

#[test]
fn finish_panic_publishes_completion_without_replaying_exit() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let exits = Arc::new(AtomicU64::new(0));
    let observed = exits.clone();
    let process = run_observed(0xd40000e1, move |event| {
        if matches!(event, ProcessNotification::Exited { .. }) {
            observed.fetch_add(1, Ordering::AcqRel);
            panic!("native exit observer failed");
        }
    });
    assert_eq!(exits.load(Ordering::Acquire), 1);
    assert!(matches!(
        process.halt().as_deref(),
        Some(ProcessHalt::NativeThreadPanicked)
    ));
    let limit = process.resources.resource_limit.clone();
    assert_eq!(limit.values(Resource::Thread).available_current, 0);
    assert!(process.shutdown().is_err());
    assert!(process.shutdown().is_err());
    assert_eq!(exits.load(Ordering::Acquire), 1);
    assert_eq!(limit.values(Resource::Thread).available_current, 0);
    assert!(process.memory().is_none());
}

/// A break ends the process as a halt: its one notification is `Halted`, so
/// no observer sees the process exit before it halts.
#[test]
fn break_notifies_a_halt_and_no_exit() {
    /// `svc 0x26`: Break, with the reason in x0.
    const BREAK: u32 = 0xd40004c1;
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let ends = Arc::new(Mutex::new(Vec::new()));
    let observed = ends.clone();
    let process = run_observed(BREAK, move |event| match event {
        ProcessNotification::Halted { .. } => observed.lock().unwrap().push("halted"),
        ProcessNotification::Exited { .. } => observed.lock().unwrap().push("exited"),
        _ => {}
    });
    assert_eq!(*ends.lock().unwrap(), ["halted"]);
    assert!(matches!(
        process.halt().as_deref(),
        Some(ProcessHalt::Svc(crate::SvcFault::GuestBreak { .. }))
    ));
}

#[test]
fn runtime_shutdown_is_idempotent_from_created_and_started() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for start in [false, true] {
        let process = paused_process(prepared(7, 0x1001), config()).unwrap();
        if start {
            process.start().unwrap();
        }
        for _ in 0..3 {
            process.shutdown().unwrap();

            process.shutdown().unwrap();
            assert_eq!(process.status(), ProcessStatus::Exited);
            assert!(process.memory().is_none());
            assert!(process.threads.lock().unwrap().is_empty());
            assert!(process.handles.lock().unwrap().is_empty());
            assert_eq!(
                (
                    process.accounting_snapshot().reserved_memory,
                    process.accounting_snapshot().reserved_threads,
                    process.accounting_snapshot().tls_slots
                ),
                (0, 0, 0)
            );
            assert!(matches!(
                process.start(),
                Err(ProcessError::Kernel(KernelError::InvalidState))
            ));
        }
    }
}

#[test]
fn process_creation_checks_the_intended_kernel_version() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    // (major, minor, checked, accepted): the kernel accepts 3.0 through 26.2,
    // compared by major and then minor.
    let cases = [
        (2, 15, true, false),
        (3, 0, true, true),
        (9, 5, true, true),
        (26, 2, true, true),
        (26, 3, true, false),
        (27, 0, true, false),
        (27, 0, false, true),
    ];
    for (major, minor, checked, accepted) in cases {
        let version = (major << 19) | (minor << 15) | 0x3fff;
        let result = paused_process(
            prepared_profile(7, 0, 44, 2, &[version]),
            ProcessConfig {
                check_kernel_version: checked,
                ..config()
            },
        );
        let result = match result {
            Ok(_) => Ok(()),
            Err(ProcessError::Kernel(KernelError::InvalidCombination)) => {
                Err(KernelError::InvalidCombination)
            }
            Err(error) => panic!("{major}.{minor}: {error}"),
        };
        assert_eq!(result.is_ok(), accepted, "{major}.{minor}");
    }
}

#[test]
fn main_profile_bounds_are_host_errors_and_masks_do_not_gate() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for (priority, core) in [(44, 4), (44, 255)] {
        assert!(matches!(
            paused_process(prepared_profile(7, 0, priority, core, &[]), config()),
            Err(ProcessError::UnsupportedLaunchProfile)
        ));
    }
    for (priority, core) in [(0, 0), (63, 3)] {
        let memory = prepared_profile(7, 0, priority, core, &[]);
        let process = paused_process(memory, config()).unwrap();
        assert!(
            !process
                .identity
                .capabilities
                .permits_priority(u32::from(priority))
        );
        assert!(!process.identity.capabilities.permits_core(u32::from(core)));
        process.start().unwrap();
        assert_eq!(process.status(), ProcessStatus::Started);
        assert_eq!(main_thread(&process).id, ThreadId(0));
    }
}

#[test]
fn decoded_main_priority_outside_queue_starts_with_live_owners() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for priority in [64, 255] {
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        let id = registry
            .create_application(prepared_profile(7, 0, priority, 2, &[]), config())
            .unwrap();
        let process = registry.process(id).unwrap();
        process.set_execution_paused(true).unwrap();
        process.start().unwrap();
        assert_eq!(process.status(), ProcessStatus::Started);
        let slot = process
            .running
            .lock()
            .unwrap()
            .slots
            .values()
            .next()
            .unwrap()
            .clone();
        let scheduler = process.scheduler.lock().unwrap();
        assert_eq!(scheduler.selected(2), None);
        let thread = scheduler.thread(slot.identity.id).unwrap();
        assert_eq!(thread.status, crate::ThreadStatus::Runnable);
        assert_eq!(thread.base_priority, i32::from(priority));
        assert_eq!(thread.dynamic_priority, i32::from(priority));
        let limit = &process.resources.resource_limit;
        assert_eq!(limit.values(Resource::Thread).current, 1);
        assert_eq!(limit.values(Resource::Thread).available_current, 1);
        assert_eq!(limit.values(Resource::Memory).current, 0x3000);
        assert_eq!(process.resources.thread_count(), 1);
        assert_eq!(crate::CountedObject::references(slot.as_ref()).count(), 2);
        assert_eq!(
            crate::CountedObject::references(process.identity.as_ref()).count(),
            2
        );
    }
}

#[test]
fn runtime_handle_capacity_keeps_the_recorded_interpretation() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for (descriptor, capacity) in [(0x02007fff, 1024), (0x04007fff, 1), (0xfc007fff, 63)] {
        let memory = prepared_profile(7, 0, 44, 2, &[descriptor]);
        let process = paused_process(memory, config()).unwrap();
        process.start().unwrap();
        let mut handles = process.handles.lock().unwrap();
        assert_eq!(handles.capacity(), capacity);
        for handle in [0, 0x10000, 0x8001, 0xc0008000, 0xffff8000, 0xffff8001] {
            assert_eq!(
                handles
                    .get_typed::<ThreadSlot>(handle)
                    .map(|slot| slot.identity.id),
                None
            );
            assert!(handles.remove(handle).is_none());
        }
        let removed = handles.remove(0x8000).unwrap();
        assert_eq!(
            removed.get_typed::<ThreadSlot>().unwrap().identity.id,
            ThreadId(0)
        );
        assert_eq!(
            handles
                .get_typed::<ThreadSlot>(0x8000)
                .map(|slot| slot.identity.id),
            None
        );
        assert!(handles.remove(0x8000).is_none());
        drop(handles);
        finish_native_retirement(&process, removed);
    }
    assert!(matches!(
        HandleTable::new(1025),
        Err(ProcessError::Kernel(KernelError::OutOfMemory))
    ));
}

#[test]
fn first_fit_uses_allocations_and_shared_four_page_guards() {
    use crate::permissions::Permissions;
    let pages = Permissions::new(0x50000..0x51000, 1 << 39).unwrap();
    for row in recorded_rows().filter(|row| row["operation"] == "placement") {
        let start = row["input"]["start"].as_u64().unwrap();
        let end = start + row["input"]["size"].as_u64().unwrap();
        if let Some(count) = row["input"]["pages"].as_u64() {
            let actual = pages
                .first_fit(start..end, count * 4096)
                .map_or(0, |range| range.start);
            assert_eq!(actual, row["address"].as_u64().unwrap());
        } else {
            let first = pages.first_fit(start..end, 4096).unwrap();
            assert_eq!(first.start, row["first"].as_u64().unwrap());
            let mut next = Permissions::new(0x50000..0x51000, 1 << 39).unwrap();
            next.with_startup_region(first.clone(), PageState::ThreadLocal)
                .unwrap();
            let second = next.first_fit(start..end, 8192).unwrap();
            assert_eq!(second.start, row["second"].as_u64().unwrap());
            assert_eq!(second.start - first.end, row["gap"].as_u64().unwrap());
        }
    }
    let mut pages = Permissions::new(0x13000..0x15000, 1 << 39).unwrap();
    assert_eq!(
        pages.first_fit(0x10000..0x20000, 0x2000),
        Some(0x19000..0x1b000)
    );
    assert!(
        pages
            .with_startup_region(0x14000..0x16000, PageState::Stack)
            .is_err()
    );
}

#[test]
fn retained_process_keeps_pages_after_owner_shutdown() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = paused_process(prepared(7, 0x1001), config()).unwrap();
    let kernel = process.kernel.clone();
    let identity = process.identity();
    let region = crate::MemoryRegion::Application as usize;
    let prepared_free = kernel.memory_pools.region_info(region).unwrap().free_pages;
    process.start().unwrap();
    let started_free = kernel.memory_pools.region_info(region).unwrap().free_pages;
    assert_eq!(prepared_free - started_free, 2);
    process.shutdown().unwrap();

    process.shutdown().unwrap();
    assert_eq!(
        kernel.memory_pools.region_info(region).unwrap().free_pages,
        started_free
    );
    assert_eq!(
        identity.resources.memory.fetch_word(0x8500000).unwrap(),
        0xd4000001
    );
    assert_eq!(
        identity
            .resources
            .resource_limit
            .values(Resource::Memory)
            .current,
        0
    );
    drop(process);
    assert_eq!(
        kernel.memory_pools.region_info(region).unwrap().free_pages,
        started_free
    );
    drop(identity);
    assert_eq!(
        kernel.memory_pools.region_info(region).unwrap().free_pages,
        started_free
    );
}

#[cfg(target_os = "linux")]
#[test]
fn runtime_startup_storage_is_released() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    if std::env::var_os("JINNXD_STARTUP_LIFETIME_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "runtime::tests::runtime_startup_storage_is_released",
                "--nocapture",
            ])
            .env("JINNXD_STARTUP_LIFETIME_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    fn mappings() -> Vec<String> {
        std::fs::read_to_string("/proc/self/maps")
            .unwrap()
            .lines()
            .filter(|line| line.contains("/memfd:jinnxd-memory"))
            .map(str::to_owned)
            .collect()
    }
    let initial = mappings();
    let mut cfg = config();
    cfg.check_kernel_version = true;
    let version = (27u32 << 19) | 0x3fff;
    assert!(matches!(
        paused_process(prepared_profile(7, 0, 44, 2, &[version]), cfg),
        Err(ProcessError::Kernel(KernelError::InvalidCombination))
    ));
    assert_eq!(mappings(), initial);
    for stack in [0, 0x2000] {
        for started in [false, true] {
            let process = paused_process(prepared(7, stack), config()).unwrap();
            if started {
                process.start().unwrap();
            }
            process.shutdown().unwrap();
            drop(process);
            assert_eq!(mappings(), initial);
        }
    }
}

#[test]
fn runtime_admission_errors_match_the_recorded_results() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for (name, cfg, start) in [
        (
            "image-admission",
            ProcessConfig {
                memory_limit: 0,
                ..config()
            },
            false,
        ),
        (
            "tls-slab",
            ProcessConfig {
                tls_page_limit: 0,
                ..config()
            },
            false,
        ),
        (
            "thread-admission",
            ProcessConfig {
                thread_limit: 0,
                ..config()
            },
            true,
        ),
        (
            "stack-admission",
            ProcessConfig {
                memory_limit: 0x3000,
                ..config()
            },
            true,
        ),
    ] {
        let row = recorded_rows().find(|row| row["name"] == name).unwrap();
        let result = match paused_process(prepared(7, 0x1001), cfg) {
            Ok(process) if start => process.start(),
            Ok(_) => panic!("construction should fail: {name}"),
            Err(error) => Err(error),
        };
        let Err(ProcessError::Kernel(error)) = result else {
            panic!("expected a kernel result: {name}")
        };
        assert_eq!(
            u64::from(error.result_code()),
            row["result"].as_u64().unwrap()
        );
    }
}

fn running_program(instructions: &[u32]) -> ProcessExecutionOwner {
    let process = paused_process(
        prepared_instructions(7, 0x1001, 44, 2, &[], instructions),
        config(),
    )
    .unwrap();
    process.start().unwrap();
    process
}

fn debugged_program(instructions: &[u32]) -> ProcessExecutionOwner {
    let process = paused_process(
        prepared_instructions(7, 0x1001, 44, 2, &[], instructions),
        config(),
    )
    .unwrap();
    crate::test_support::enable_debugger(&process);
    process.start().unwrap();
    process
}

fn thread_holds(process: &Process) -> u64 {
    u64::from(
        process
            .running
            .lock()
            .unwrap()
            .slots
            .contains_key(&process.main_thread_id()),
    ) + u64::from(lookup(process, 0x8000).is_some())
}

#[test]
fn runtime_halts_preserve_consumed_svc_state_and_owned_handles() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let (instruction, disable) = (0xd4001fe1, 0u16);
    let process = running_program(&[0xd2900000, instruction]);
    let mut expected = main_thread(&process).state.clone();
    expected.x[0] = 0x8000;
    process
        .memory()
        .unwrap()
        .write(0x8604300, &disable.to_le_bytes())
        .unwrap();
    resume_to_completion(&process);
    assert!(matches!(
        process.halt().as_deref(),
        Some(ProcessHalt::UnsupportedSvc {
            immediate: 0xff,
            ..
        })
    ));
    assert_eq!(main_thread(&process).state, expected);
    assert_eq!(thread_holds(&process), 2);
    assert_eq!(
        (
            process.accounting_snapshot().reserved_memory,
            process.accounting_snapshot().reserved_threads,
            process.accounting_snapshot().tls_slots
        ),
        (0x5000, 1, 2)
    );
    let mut bytes = [0; 4];
    process
        .memory()
        .unwrap()
        .read(0x8604300, &mut bytes)
        .unwrap();
    assert_eq!(&bytes[..2], &disable.to_le_bytes());
    assert_eq!(&bytes[2..], &[0, 0]);
}

#[cfg(target_os = "linux")]
#[test]
fn runtime_shutdown_and_drop_release_executable_mappings() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    if std::env::var_os("JINNXD_RUNTIME_CODE_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "runtime::tests::runtime_shutdown_and_drop_release_executable_mappings",
                "--nocapture",
            ])
            .env("JINNXD_RUNTIME_CODE_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    fn executable_mappings() -> Vec<String> {
        std::fs::read_to_string("/proc/self/maps")
            .unwrap()
            .lines()
            .filter(|line| line.split_whitespace().nth(1).unwrap().contains('x'))
            .map(str::to_owned)
            .collect()
    }
    let before = executable_mappings();
    for instruction in [0x91000400, 0xd4000141, 0xd4001fe1, 0xd40000e1] {
        for explicit in [false, true] {
            let process = running_program(&[0x91000400, instruction]);
            resume_to_completion(&process);
            // Ordinary guest exit retains the CPU engine until native shutdown.
            assert_ne!(executable_mappings(), before);
            if explicit {
                let _ = process.shutdown();
                let _ = process.shutdown();
            }
            drop(process);
            assert_eq!(executable_mappings(), before);
        }
    }
}

#[test]
fn runtime_identity_svcs_use_the_admitted_priority_and_core() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    for (instruction, expected) in [(0xd4000201, [3, 0]), (0xd4000181, [0, 63])] {
        let code = [0xd2900001, instruction, 0xaa0003f3, 0xaa0103f4, 0xd4000141];
        let memory = prepared_instructions(7, 0x1001, 63, 3, &[], &code);
        let process = paused_process(memory, config()).unwrap();
        process.start().unwrap();
        let main = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
        resume_to_completion(&process);
        assert!(process.halt().is_none());
        assert_eq!(
            &thread_context(&process, &main.thread)
                .unwrap()
                .state
                .registers
                .x[19..21],
            &expected
        );
        process.shutdown().unwrap();
    }
}

#[test]
fn distinct_guest_cores_execute_on_independent_native_threads() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    use std::{sync::mpsc, time::Duration};
    struct CounterGate {
        entered: mpsc::Sender<(ThreadId, std::thread::ThreadId)>,
        release: [Mutex<mpsc::Receiver<()>>; 2],
    }
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for CounterGate {}
    impl SystemRegisterSource for CounterGate {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            let id = current::current()
                .expect("native guest has its caller binding")
                .slot
                .identity
                .id;
            self.entered
                .send((id, std::thread::current().id()))
                .unwrap();
            self.release[id.0 as usize]
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5))
                .unwrap();
            [11, 29][id.0 as usize]
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    let caps = [7 | (63 << 4) | (3 << 24)];
    let process = paused_process(
        prepared_instructions(7, 0x1000, 44, 0, &caps, &[0xd53be053, 0xd4000141]),
        ProcessConfig {
            thread_limit: 2,
            ..config()
        },
    )
    .unwrap();
    let (entered, observation) = mpsc::channel();
    let (left, left_release) = mpsc::channel();
    let (right, right_release) = mpsc::channel();
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: Arc::new(CounterGate {
                    entered,
                    release: [Mutex::new(left_release), Mutex::new(right_release)],
                }),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let main = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    let entrypoint = process.memory().unwrap().entrypoint();
    let stack = thread_context(&process, &main.thread)
        .unwrap()
        .state
        .registers
        .sp;
    let handle = process.create_thread(entrypoint, 0, stack, 44, 1).unwrap();
    let child = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(handle)
        .unwrap();
    process.start_thread(child.clone()).unwrap();
    process.set_execution_paused(false).unwrap();
    let entered = [
        observation.recv_timeout(Duration::from_secs(2)),
        observation.recv_timeout(Duration::from_secs(2)),
    ];
    // Release both real CPU callbacks before any assertion can unwind the owner.
    let _ = left.send(());
    let _ = right.send(());
    wait_native(&process);
    let mut entered: Vec<_> = entered.into_iter().map(Result::unwrap).collect();
    entered.sort_by_key(|(id, _)| *id);
    assert_eq!(
        [entered[0].0, entered[1].0],
        [main.identity.id, child.identity.id]
    );
    assert_ne!(entered[0].1, entered[1].1);
    assert_ne!(entered[0].1, std::thread::current().id());
    assert_ne!(entered[1].1, std::thread::current().id());
    assert_eq!(
        thread_context(&process, &main.thread)
            .unwrap()
            .state
            .registers
            .x[19],
        11
    );
    assert_eq!(
        thread_context(&process, &child.thread)
            .unwrap()
            .state
            .registers
            .x[19],
        29
    );
    assert!(process.halt().is_none());
    process.shutdown().unwrap();
}

#[test]
fn guest_keeps_host_thread_across_svc_wait_migration_and_resume() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    use std::time::{Duration, Instant};
    type Observation = (ThreadId, std::thread::ThreadId, i32);
    struct Observe(Mutex<Vec<Observation>>);
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for Observe {}
    impl SystemRegisterSource for Observe {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            let caller = current::current().unwrap();
            let id = caller.slot.identity.id;
            let core = caller
                .process
                .scheduler
                .lock()
                .unwrap()
                .calling_core(id)
                .unwrap();
            let mut observations = self.0.lock().unwrap();
            observations.push((id, std::thread::current().id(), core));
            observations.len() as u64
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    let code = [
        0xd53be049, 0xd4000201, 0xf9000280, 0xd53be049, 0xaa1503e1, 0xd2800022, 0x92800003,
        0xd4000301, 0xf9000680, 0xf9000a81, 0xd53be049, 0xd4000201, 0xf9000e80, 0xd4000141,
    ];
    let process = paused_process(
        prepared_instructions(7, 0x2000, 44, 0, &[7 | (63 << 4) | (3 << 24)], &code),
        config(),
    )
    .unwrap();
    let observe = Arc::new(Observe(Mutex::new(Vec::new())));
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: observe.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let id = process.main_thread_id();
    let slot = process.running.lock().unwrap().slots[&id].clone();
    let (readable, writable) = crate::event_pair(process.scheduler.wake());
    let source = readable.wait_source();
    let handle = process
        .handles
        .lock()
        .unwrap()
        .insert(Arc::new(readable))
        .unwrap();
    process.resources.memory.set_heap_capacity(0x1000);
    let output = process.resources.memory.set_heap_size(0x1000).unwrap();
    process.resources.memory.write(output, &[0xff; 32]).unwrap();
    process
        .resources
        .memory
        .write(output + 64, &handle.to_le_bytes())
        .unwrap();
    {
        let mut context = thread_context(&process, &slot.thread).unwrap();
        context.state.registers.x[20] = output;
        context.state.registers.x[21] = output + 64;
    }
    process.set_execution_paused(false).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let waiting = loop {
        let waiting = process.scheduler.lock().unwrap().thread(id).unwrap().status
            == crate::ThreadStatus::Waiting;
        if waiting || native_thread_finished(&slot) || Instant::now() >= deadline {
            break waiting;
        }
        std::thread::yield_now();
    };
    let blocked_unsignaled = !source.is_signaled();
    process.set_execution_paused(true).unwrap();
    let quiescent = process.wait_execution_quiescent();
    let before_signal = observe.0.lock().unwrap().clone();
    process
        .scheduler
        .lock()
        .unwrap()
        .set_affinity(id, 1, 1 << 1)
        .unwrap();
    writable.signal();
    let paused_count = observe.0.lock().unwrap().len();
    let mut paused_output = [0; 32];
    process
        .resources
        .memory
        .read(output, &mut paused_output)
        .unwrap();
    process.set_execution_paused(false).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !native_thread_finished(&slot) && Instant::now() < deadline {
        std::thread::yield_now();
    }
    let completed = native_thread_finished(&slot);
    let mut final_output = [0; 32];
    process
        .resources
        .memory
        .read(output, &mut final_output)
        .unwrap();
    let observations = observe.0.lock().unwrap().clone();
    let halt = process.halt();
    let shutdown = process.shutdown();
    quiescent.unwrap();
    assert!(
        waiting && blocked_unsignaled,
        "the real event must block the guest"
    );
    assert_eq!(before_signal.len(), 2);
    assert_eq!(paused_count, 2);
    assert_eq!(&paused_output[8..], &[0xff; 24]);
    assert!(
        completed,
        "the signaled continuation must complete after resume"
    );
    assert!(halt.is_none(), "{halt:?}");
    shutdown.unwrap();
    assert_eq!(observations.len(), 3);
    assert!(observations.iter().all(|o| o.0 == id));
    assert!(observations.iter().all(|o| o.1 == observations[0].1));
    assert_ne!(observations[0].1, std::thread::current().id());
    assert_eq!(
        observations.iter().map(|o| o.2).collect::<Vec<_>>(),
        [0, 0, 1]
    );
    let words: Vec<_> = final_output
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(words, [0, 0, 0, 1]);
}

#[test]
fn persistent_native_execution_runs_until_stopped() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct InterruptAfter {
        reads: AtomicU64,
        control: std::sync::OnceLock<Arc<jinnxd_cpu::dispatch::lifecycle::ExecutionControl>>,
        stop: Arc<AtomicBool>,
    }
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter callback for generated-code calls"
    )]
    // SAFETY: Counter sampling uses only fixed-size atomics and a published
    // immutable control pointer; it cannot unwind or change FP control.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for InterruptAfter {}
    impl SystemRegisterSource for InterruptAfter {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            let reads = self.reads.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
            if reads == 400_000 {
                self.stop.store(true, Ordering::Release);
                if let Some(control) = self.control.get() {
                    control.request_interrupt();
                }
            }
            reads
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    let process = paused_process(
        prepared_instructions(7, 0x1000, 44, 0, &[], &[0xd53be041, 0x91000673, 0x17fffffe]),
        config(),
    )
    .unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let source = Arc::new(InterruptAfter {
        reads: AtomicU64::new(0),
        control: std::sync::OnceLock::new(),
        stop: stop.clone(),
    });
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: source.clone(),
                stop,
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let slot = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    assert!(source.control.set(slot.identity.control.clone()).is_ok());
    resume_to_completion(&process);
    process.shutdown().unwrap();
    // A stopped thread's context is not stored.
    assert_eq!(source.reads.load(Ordering::Acquire), 400_000);
}

#[test]
fn native_debugger_steps_preserve_registers_and_guest_events() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = paused_process(
        prepared_instructions(7, 0x1000, 44, 0, &[], &[0x91000400, 0x91000400, 0xd40eeee1]),
        config(),
    )
    .unwrap();
    crate::test_support::enable_debugger(&process);
    process.debug_stop().unwrap();
    process.start().unwrap();
    let id = process.main_thread_id();
    let slot = process.running.lock().unwrap().slots[&id].clone();
    let entrypoint = process.memory().unwrap().entrypoint();
    process.set_execution_paused(false).unwrap();
    for step in 1..=2 {
        process.debug_begin_step(id).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !process.debug_step_finished(id)
            || !slot.identity.scheduling.is_halted()
            || slot.identity.scheduling.is_owned()
        {
            assert!(
                std::time::Instant::now() < deadline,
                "debugger step did not stop"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let state = process.debug_thread_state(id).unwrap();
        assert_eq!(state.registers.x[0], step);
        assert_eq!(state.pc, entrypoint + step * 4);
        assert_eq!(
            process.take_debug_stops(),
            [DebugStop {
                thread: id,
                signal: 5,
                stepped: true
            }]
        );
    }
    process.debug_begin_step(id).unwrap();
    wait_native(&process);
    let halt = process.halt();
    let state = thread_context(&process, &slot.thread)
        .unwrap()
        .state
        .clone();
    assert!(process.shutdown().is_err());
    assert!(
        matches!(halt.as_deref(), Some(ProcessHalt::UnsupportedSvc { address, immediate: 0x7777 }) if *address == entrypoint + 8)
    );
    assert_eq!(state.pc, entrypoint + 12);
    assert_eq!(state.registers.x[0], 2);
}

#[test]
fn counter_callback_preemption_hands_off_inside_native_callback() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct Preempt {
        scheduler: Arc<crate::SchedulerLock>,
        reads: AtomicU64,
        child: AtomicU64,
        child_exited: AtomicBool,
    }
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for Preempt {}
    impl SystemRegisterSource for Preempt {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            self.scheduler.lock().unwrap().preempt();
            // The leave hands core 0 to the child until the child exits.
            let child = ThreadId(self.child.load(Ordering::Acquire));
            let exited = self
                .scheduler
                .lock()
                .unwrap()
                .thread(child)
                .map_or(true, |thread| thread.status == crate::ThreadStatus::Exited);
            self.child_exited.store(exited, Ordering::Release);
            self.reads.fetch_add(1, Ordering::AcqRel) + 1
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    let caps = [7 | (63 << 4) | (3 << 24)];
    // ExitThread's generated ABI clears X0..X7. Keep the callback result
    // and the child's progress in registers the SVC preserves instead.
    let code = [0xd53be053, 0xd4000141, 0xd2800534, 0xd4000141];
    let process = paused_process(
        prepared_instructions(7, 0x1000, 59, 0, &caps, &code),
        ProcessConfig {
            thread_limit: 2,
            ..config()
        },
    )
    .unwrap();
    crate::scheduler::reset_manual_scheduler(&process.scheduler);
    let source = Arc::new(Preempt {
        scheduler: process.scheduler.clone(),
        reads: AtomicU64::new(0),
        child: AtomicU64::new(u64::MAX),
        child_exited: AtomicBool::new(false),
    });
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: source.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let main = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    let entrypoint = process.memory().unwrap().entrypoint();
    let stack = thread_context(&process, &main.thread)
        .unwrap()
        .state
        .registers
        .sp;
    let handle = process
        .create_thread(entrypoint + 8, 0, stack, 59, 0)
        .unwrap();
    let child = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(handle)
        .unwrap();
    source.child.store(child.identity.id.0, Ordering::Release);
    process.start_thread(child.clone()).unwrap();
    resume_to_completion(&process);
    let (main_value, main_pc, main_scratch) = {
        let context = thread_context(&process, &main.thread).unwrap();
        (
            context.state.registers.x[19],
            context.state.pc,
            context.state.registers.x[1],
        )
    };
    let (child_value, child_scratch) = {
        let context = thread_context(&process, &child.thread).unwrap();
        (context.state.registers.x[20], context.state.registers.x[0])
    };
    process.shutdown().unwrap();
    assert_eq!(
        source.reads.load(Ordering::Acquire),
        1,
        "main x19={main_value} pc={main_pc:#x} entry={entrypoint:#x}; child x20={child_value}"
    );
    assert!(source.child_exited.load(Ordering::Acquire));
    assert_eq!(main_value, 1);
    assert_eq!(child_value, 41);
    assert_eq!((main_scratch, child_scratch), (0, 0));
}

#[test]
fn memory_writer_completes_while_other_guest_core_runs() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct Progress(AtomicU64);
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for Progress {}
    impl SystemRegisterSource for Progress {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            self.0.fetch_add(1, Ordering::AcqRel) + 1
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    fn wait_for(condition: impl Fn() -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !condition() {
            assert!(
                std::time::Instant::now() < deadline,
                "native guest made no progress"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    let caps = [7 | (63 << 4) | (3 << 24)];
    // The child publishes SetHeapSize's actual result before its kernel Exit.
    let code = [
        0xd53be041, 0x91000400, 0x17fffffe, 0xd2800001, 0xd4000021, 0xd2840002, 0xf2a10a02,
        0xf9000040, 0xf9000441, 0xd4000141,
    ];
    let process = paused_process(
        prepared_instructions(7, 0x1000, 44, 0, &caps, &code),
        ProcessConfig {
            thread_limit: 2,
            ..config()
        },
    )
    .unwrap();
    let progress = Arc::new(Progress(AtomicU64::new(0)));
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: progress.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let main = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    let entrypoint = process.memory().unwrap().entrypoint();
    let heap = process.memory().unwrap().layout().heap.start;
    let stack = thread_context(&process, &main.thread)
        .unwrap()
        .state
        .registers
        .sp;
    let handle = process
        .create_thread(entrypoint + 12, 0, stack, 44, 1)
        .unwrap();
    let child = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(handle)
        .unwrap();
    process.set_execution_paused(false).unwrap();
    wait_for(|| progress.0.load(Ordering::Acquire) != 0);
    process.start_thread(child.clone()).unwrap();
    wait_for(|| native_thread_finished(&child));
    let running_after_write = !native_thread_finished(&main);
    let before = progress.0.load(Ordering::Acquire);
    wait_for(|| progress.0.load(Ordering::Acquire) > before);
    let mut output = [0; 16];
    process
        .resources
        .memory
        .read(0x8502000, &mut output)
        .unwrap();
    process.request_execution_stop();
    wait_native(&process);
    let reads = progress.0.load(Ordering::Acquire);
    process.shutdown().unwrap();
    assert!(running_after_write);
    assert_eq!(u64::from_le_bytes(output[..8].try_into().unwrap()), 0);
    assert_eq!(u64::from_le_bytes(output[8..].try_into().unwrap()), heap);
    assert!(reads > before);
}

#[test]
fn close_handle_completes_each_endpoint_before_guest_resume() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::CountedObject;
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct ObserveClose {
        peers: [Arc<crate::ipc::ServerSession>; 2],
        observed: [AtomicBool; 2],
    }
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for ObserveClose {}
    impl SystemRegisterSource for ObserveClose {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            let index = current::current().unwrap().slot.identity.id.0 as usize;
            let closed = self.peers[index].readiness().is_signaled();
            self.observed[index].store(closed, Ordering::Release);
            u64::from(closed)
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    let caps = [7 | (63 << 4) | (3 << 24)];
    let process = paused_process(
        prepared_instructions(
            7,
            0x1000,
            44,
            0,
            &caps,
            &[0xd40002c1, 0xd53be053, 0xd4000141],
        ),
        ProcessConfig {
            thread_limit: 2,
            ..config()
        },
    )
    .unwrap();
    let (low_peer, low_client) = crate::ipc::session_pair(process.scheduler.wake(), None);
    let (high_peer, high_client) = crate::ipc::session_pair(process.scheduler.wake(), None);
    let observation = Arc::new(ObserveClose {
        peers: [low_peer.clone(), high_peer.clone()],
        observed: [AtomicBool::new(false), AtomicBool::new(false)],
    });
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: observation.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let main = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    let stack = thread_context(&process, &main.thread)
        .unwrap()
        .state
        .registers
        .sp;
    let child_handle = process
        .create_thread(process.memory().unwrap().entrypoint(), 0, stack, 44, 1)
        .unwrap();
    let child = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(child_handle)
        .unwrap();
    for (slot, client) in [(&main, &low_client), (&child, &high_client)] {
        let handle = process
            .handles
            .lock()
            .unwrap()
            .insert(client.clone())
            .unwrap();
        finish_native_retirement(
            &process,
            crate::KernelReference::initial(client.clone()).into_owned(),
        );
        assert_eq!(client.references().count(), 1);
        thread_context(&process, &slot.thread)
            .unwrap()
            .state
            .registers
            .x[0] = handle.into();
    }
    process.start_thread(child.clone()).unwrap();
    resume_to_completion(&process);
    for (index, slot) in [&main, &child].into_iter().enumerate() {
        assert!(observation.observed[index].load(Ordering::Acquire));
        let context = thread_context(&process, &slot.thread).unwrap();
        assert_eq!(context.state.registers.x[0], 0);
        assert_eq!(context.state.registers.x[19], 1);
    }
    assert_eq!(
        (
            low_client.references().count(),
            high_client.references().count()
        ),
        (0, 0)
    );
    assert!(process.halt().is_none());
    process.shutdown().unwrap();
    for peer in [low_peer, high_peer] {
        finish_native_retirement(&process, crate::KernelReference::initial(peer).into_owned());
    }
}

#[test]
fn pending_interrupt_allows_native_guest_continuation() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = running_program(&[0xd2800553, 0xd4000141]);
    let main = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    main.identity.control.request_interrupt();
    resume_to_completion(&process);
    assert_eq!(
        thread_context(&process, &main.thread)
            .unwrap()
            .state
            .registers
            .x[19],
        42
    );
    assert!(main.identity.exited().is_signaled());
    assert!(process.halt().is_none());
    process.shutdown().unwrap();
}

#[test]
fn native_close_handle_drops_backing_once_before_return() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    struct CountDrop(Arc<AtomicU64>);
    impl Drop for CountDrop {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::AcqRel);
        }
    }
    let process = running_program(&[0xd40002c1, 0xd4000141]);
    let main = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    let drops = Arc::new(AtomicU64::new(0));
    let handle = process
        .handles
        .lock()
        .unwrap()
        .insert(Arc::new(CountDrop(drops.clone())))
        .unwrap();
    thread_context(&process, &main.thread)
        .unwrap()
        .state
        .registers
        .x[0] = handle.into();
    assert_eq!(drops.load(Ordering::Acquire), 0);
    resume_to_completion(&process);
    assert!(process.handles.lock().unwrap().get(handle).is_none());
    assert_eq!(drops.load(Ordering::Acquire), 1);
    assert_eq!(
        thread_context(&process, &main.thread)
            .unwrap()
            .state
            .registers
            .x[0],
        0
    );
    process.shutdown().unwrap();
    drop(process);
    assert_eq!(drops.load(Ordering::Acquire), 1);
}

#[test]
fn native_termination_releases_charges_without_resurrection() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct Progress(AtomicBool);
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for Progress {}
    impl SystemRegisterSource for Progress {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            self.0.store(true, Ordering::Release);
            1
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    let process = paused_process(
        prepared_instructions(7, 0x1000, 44, 2, &[], &[0xd53be040, 0x17ffffff]),
        config(),
    )
    .unwrap();
    let progress = Arc::new(Progress(AtomicBool::new(false)));
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: progress.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let id = process.main_thread_id();
    let slot = process.running.lock().unwrap().slots[&id].clone();
    let metadata = slot.identity.clone();
    let limit = process.resources.resource_limit.clone();
    process.set_execution_paused(false).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !progress.0.load(Ordering::Acquire) {
        assert!(
            std::time::Instant::now() < deadline,
            "guest did not enter CPU execution"
        );
        std::thread::yield_now();
    }
    process.terminate().unwrap();
    wait_native(&process);
    assert_eq!(process.status(), ProcessStatus::Exited);
    assert_eq!(limit.values(Resource::Thread).available_current, 0);
    assert_eq!(limit.values(Resource::Thread).current, 0);
    assert!(metadata.exited().is_signaled());
    assert!(process.scheduler.lock().unwrap().thread(id).is_err());
    assert!(process.running.lock().unwrap().slots.is_empty());
    process.shutdown().unwrap();
    assert_eq!(limit.values(Resource::Thread).current, 0);
    drop(slot);
    assert_eq!(limit.values(Resource::Thread).current, 0);
    assert_eq!(metadata.resources.thread_count(), 0);
    assert!(metadata.exited().is_signaled());
}

#[test]
fn process_start_failure_keeps_execution_and_shared_pool() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let existing = registry
        .create_application(prepared(7, 0x1000), config())
        .unwrap();
    let existing_process = registry.process(existing).unwrap();
    existing_process.set_execution_paused(true).unwrap();
    existing_process.start().unwrap();
    let identity = existing_process.identity();
    let limit = identity.resources.resource_limit.clone();
    assert_eq!(limit.values(Resource::Thread).limit, 608);
    assert_eq!(limit.values(Resource::TransferMemory).limit, 128);
    assert_eq!(limit.values(Resource::Session).limit, 894);
    assert!(!Arc::ptr_eq(&limit, &registry.kernel.resource_limit));
    let before = registry
        .kernel
        .memory_pools
        .region_info(0)
        .unwrap()
        .free_pages;
    let failed_id = registry
        .create_application(prepared(7, u32::MAX), config())
        .unwrap();
    let failed = registry.process(failed_id).unwrap();
    failed.set_execution_paused(true).unwrap();
    assert!(matches!(
        failed.start(),
        Err(ProcessError::Kernel(KernelError::ResourceLimitExceeded))
    ));
    let failed_owner = registry.remove(failed_id).unwrap();
    failed_owner.shutdown().unwrap();
    drop(failed_owner);
    drop(failed);
    assert_eq!(existing_process.status(), ProcessStatus::Started);
    assert_eq!(limit.values(Resource::Thread).current, 1);
    assert_eq!(registry.kernel.process_ids(), [existing, failed_id]);
    assert!(registry.process(failed_id).is_none());
    // The final context disposal retires host storage without regional unmaps.
    assert!(
        registry
            .kernel
            .memory_pools
            .region_info(0)
            .unwrap()
            .free_pages
            < before
    );
    let existing_owner = registry.remove(existing).unwrap();
    existing_owner.shutdown().unwrap();
    assert_eq!(limit.values(Resource::Thread).current, 0);
}

#[test]
fn registry_apps_share_large_slab_after_owner_retirement() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let first = registry
        .create_application(prepared(1, 0x2000), config())
        .unwrap();
    let second = registry
        .create_application(prepared(1, 0x2000), config())
        .unwrap();
    let initial = registry
        .process(first)
        .unwrap()
        .resources
        .memory
        .policy_block_count()
        + registry
            .process(second)
            .unwrap()
            .resources
            .memory
            .policy_block_count()
        - 2;
    assert_eq!(registry.kernel.large_memory_blocks.count(), initial as i32);
    assert_eq!(registry.kernel.small_memory_blocks.count(), 0);
    registry.process(first).unwrap().start().unwrap();
    let baseline = registry.kernel.large_memory_blocks.count();
    registry
        .process(first)
        .unwrap()
        .resources
        .memory
        .set_heap_size(0x1000)
        .unwrap();
    assert_eq!(registry.kernel.large_memory_blocks.count(), baseline + 2);
    registry
        .process(first)
        .unwrap()
        .resources
        .memory
        .set_heap_size(0)
        .unwrap();
    assert_eq!(registry.kernel.large_memory_blocks.count(), baseline);
    drop(registry.remove(second).unwrap());
    assert_eq!(registry.kernel.large_memory_blocks.count(), baseline);
    assert_eq!(registry.kernel.process_ids(), [first, second]);
}

#[test]
fn applet_acid_excludes_personal_memory_from_usage() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let memory = prepared_applet_with_resources(7, 0x2000, 44, 2, &[], &[0xd4000001], 0x1001);
    assert_eq!(memory.memory_region(), crate::MemoryRegion::Applet);
    assert_eq!(memory.metadata().system_resource_size, 0x1000);
    assert_eq!(memory.metadata().creation_flags & 0x80, 0);
    let process = paused_process(memory, config()).unwrap();
    assert_eq!(process.identity.personal_mm_heap_size, 0);
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Memory)
            .current,
        0x3000
    );
    process.start().unwrap();
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Memory)
            .current,
        0x5000
    );
    assert_eq!(
        process.identity.memory_usage.load(Ordering::Acquire),
        0x5000
    );
}

#[test]
fn personal_slab_admits_app_when_shared_slab_is_full() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    Arc::get_mut(&mut registry.kernel)
        .unwrap()
        .large_memory_blocks = crate::MemoryBlockSlab::new(0);
    assert!(matches!(
        registry.create_application(prepared(1, 0x2000), config()),
        Err(ProcessError::Kernel(KernelError::OutOfResource))
    ));
    let subpage = prepared_with_resources(1, 0x2000, 44, 2, &[], &[0xd4000001], 0xfff);
    assert_eq!(subpage.metadata().system_resource_size, 0);
    assert!(matches!(
        registry.create_application(subpage, config()),
        Err(ProcessError::Kernel(KernelError::OutOfResource))
    ));
    let memory = prepared_with_resources(1, 0x2000, 44, 2, &[], &[0xd4000001], 0x1001);
    assert_eq!(memory.metadata().system_resource_size, 0x1000);
    let id = registry.create_application(memory, config()).unwrap();
    assert_eq!(
        registry.process(id).unwrap().identity.personal_mm_heap_size,
        0x1000
    );
    registry.process(id).unwrap().start().unwrap();
    registry
        .process(id)
        .unwrap()
        .resources
        .memory
        .set_heap_size(0x1000)
        .unwrap();
    assert_eq!(registry.kernel.large_memory_blocks.count(), 0);
    assert_eq!(registry.kernel.small_memory_blocks.count(), 0);
}

#[test]
fn transferred_thread_start_retains_execution_owner() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use crate::CountedObject;
    let caps = [7 | (63 << 4) | (3 << 24)];
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let owner_id = registry
        .create_application(
            prepared_instructions(
                7,
                0x2000,
                44,
                2,
                &caps,
                &[0xd4000141, 0xd2800541, 0xf9000001, 0xd4000141],
            ),
            config(),
        )
        .unwrap();
    let caller_id = registry
        .create_application(
            prepared_instructions(
                7,
                0x2000,
                44,
                3,
                &caps,
                &[0xaa0003f3, 0xd4000121, 0xaa1303e0, 0xd40002c1, 0xd4000141],
            ),
            config(),
        )
        .unwrap();
    let owner = registry.process(owner_id).unwrap();
    let caller = registry.process(caller_id).unwrap();
    owner.set_execution_paused(true).unwrap();
    caller.set_execution_paused(true).unwrap();
    owner.start().unwrap();
    caller.start().unwrap();
    let owner_main = owner.main_thread_id();
    owner
        .scheduler
        .lock()
        .unwrap()
        .suspend(owner_main, crate::PauseReason::Thread)
        .unwrap();
    owner.resources.memory.set_heap_capacity(0x10000);
    let output = owner.resources.memory.set_heap_size(0x1000).unwrap();
    let handle = owner
        .create_thread(
            owner.memory().unwrap().entrypoint() + 4,
            output,
            main_thread(&owner).state.sp,
            42,
            1,
        )
        .unwrap();
    let object = owner.handles.lock().unwrap().remove(handle).unwrap();
    let child = object.get_typed::<ThreadSlot>().unwrap();
    let child_id = child.identity.id;
    let owner_limit = owner.resources.resource_limit.clone();
    let transferred_handle = caller
        .handles
        .lock()
        .unwrap()
        .insert(object.backing())
        .unwrap();
    finish_native_retirement(&caller, object);
    let current = caller.running.lock().unwrap().slots[&caller.main_thread_id()].clone();
    thread_context(&caller, &current.thread)
        .unwrap()
        .state
        .registers
        .x[0] = transferred_handle.into();
    struct NativeCleanup {
        owner: Arc<Process>,
        caller: Arc<Process>,
        child: Arc<ThreadSlot>,
        slots: Vec<Arc<ThreadSlot>>,
        finished: bool,
    }
    impl NativeCleanup {
        fn finish(&mut self) -> bool {
            if self.finished {
                return true;
            }
            self.owner.request_execution_stop();
            self.caller.request_execution_stop();
            for slot in &self.slots {
                slot.identity.control.stop();
                slot.identity.scheduling.event.set();
            }
            let mut joined = true;
            for slot in &self.slots {
                let handle = slot.native.lock().unwrap().handle.take();
                if let Some(handle) = handle {
                    joined &= handle.join().is_ok();
                }
            }
            // A misowned native tail can fail before its actual owner's Exit.
            // Close only that joined orphan, after saving every test observation.
            let orphan = self
                .owner
                .scheduler
                .lock()
                .unwrap()
                .thread(self.child.identity.id)
                .is_ok_and(|thread| thread.status != crate::ThreadStatus::Exited);
            if orphan {
                self.owner.exit_thread(self.child.identity.id);
            }
            self.finished = true;
            joined
        }
    }
    impl Drop for NativeCleanup {
        fn drop(&mut self) {
            let _ = self.finish();
        }
    }
    let mut cleanup = NativeCleanup {
        owner: owner.clone(),
        caller: caller.clone(),
        child: child.clone(),
        slots: vec![
            current.clone(),
            child.clone(),
            owner.running.lock().unwrap().slots[&owner_main].clone(),
        ],
        finished: false,
    };
    caller.set_execution_paused(false).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !native_thread_finished(&current) && std::time::Instant::now() < deadline {
        std::thread::yield_now();
    }
    let caller_complete = native_thread_finished(&current);
    let caller_halt = caller.halt();
    let handle_closed = caller
        .handles
        .lock()
        .unwrap()
        .get(transferred_handle)
        .is_none();
    let initial_charges = owner_limit.values(Resource::Thread);
    let caller_has_child = caller.running.lock().unwrap().slots.contains_key(&child_id);
    let owner_has_child = owner.running.lock().unwrap().slots.contains_key(&child_id);
    let child_paused = !native_thread_finished(&child);
    let proper_owner = caller_complete
        && caller_halt.is_none()
        && !caller_has_child
        && owner_has_child
        && child_paused;
    let mut written = [0; 8];
    let mut child_complete = false;
    if proper_owner {
        owner.set_execution_paused(false).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !native_thread_finished(&child) && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        child_complete = native_thread_finished(&child);
        owner.resources.memory.read(output, &mut written).unwrap();
    }
    let owner_halt = owner.halt();
    let child_exited = child.identity.exited().is_signaled();
    let child_refs = child.references().count();
    let final_charges = owner_limit.values(Resource::Thread);
    let joined = cleanup.finish();
    let owner_lifecycle = registry.remove(owner_id).unwrap();
    let caller_lifecycle = registry.remove(caller_id).unwrap();
    let caller_shutdown = caller_lifecycle.shutdown();
    let owner_shutdown = owner_lifecycle.shutdown();

    assert!(
        caller_complete,
        "the caller's own native main must complete"
    );
    assert!(caller_halt.is_none(), "{caller_halt:?}");
    assert!(handle_closed);
    assert!(
        !caller_has_child,
        "StartThread attached the transferred child to the SVC caller"
    );
    assert!(
        owner_has_child,
        "StartThread omitted the actual execution owner"
    );
    assert_eq!(child.identity.process_id, owner_id);
    assert!(child_paused);
    assert_eq!(
        (initial_charges.current, initial_charges.available_current),
        (2, 2)
    );
    assert!(child_complete);
    assert_eq!(u64::from_le_bytes(written), 42);
    assert!(owner_halt.is_none(), "{owner_halt:?}");
    assert!(child_exited);
    assert_eq!(child_refs, 0);
    // ExitThread and its post-syscall hook each release the available hint.
    assert_eq!(
        (final_charges.current, final_charges.available_current),
        (1, 0)
    );
    assert!(joined);
    caller_shutdown.unwrap();
    owner_shutdown.unwrap();
}

#[test]
fn capability_failure_consumes_pid_after_code_only_map() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let before = registry
        .kernel
        .memory_pools
        .region_info(0)
        .unwrap()
        .free_pages;
    let input = input_with_resource_region(7, 0, 44, 2, &[0], &[0xd503201f], (0, 0));
    assert!(matches!(
        registry.create_application(input, config()),
        Err(ProcessError::Kernel(KernelError::InvalidCapability))
    ));
    assert_eq!(
        registry
            .kernel
            .memory_pools
            .region_info(0)
            .unwrap()
            .free_pages,
        before - 3
    );
    assert_eq!(registry.kernel.large_memory_blocks.count(), 2);
    assert!(registry.kernel.process_ids().is_empty());
    let input = input_with_resource_region(7, 0, 44, 2, &[], &[0xd503201f], (0, 0));
    assert_eq!(registry.create_application(input, config()).unwrap(), 0x52);
}

#[test]
fn module_permission_failure_keeps_image_charge_and_tls() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let registry = crate::test_support::registry(0x1000000).unwrap();
    let kernel = registry.kernel.clone();
    let input = input_with_resource_region(7, 0, 44, 2, &[], &[0xd503201f], (0, 0));
    let limit = Arc::new(ResourceLimit::new(kernel.scheduler.wake()));
    limit.set_limit(Resource::Memory, 0x100000).unwrap();
    let charge = Process::reserve_image(&input, &limit).unwrap();
    // Code mapping consumes two blocks and TLS two more. The first image
    // permission transition then fails its two-block admission check.
    drop(registry);
    let mut kernel = kernel;
    Arc::get_mut(&mut kernel).unwrap().large_memory_blocks = crate::MemoryBlockSlab::new(5);
    let before = kernel.memory_pools.region_info(0).unwrap().free_pages;
    assert!(matches!(
        Process::new_from_input(
            input,
            config(),
            limit.clone(),
            kernel.clone(),
            Arc::new(AtomicU64::new(0)),
            charge
        ),
        Err(ProcessError::Kernel(KernelError::OutOfResource))
    ));
    assert_eq!(kernel.large_memory_blocks.count(), 4);
    assert_eq!(
        kernel.memory_pools.region_info(0).unwrap().free_pages,
        before - 3
    );
    let values = limit.values(Resource::Memory);
    assert_eq!((values.current, values.available_current), (0x3000, 0x3000));
}

#[test]
fn version_failure_frees_image_admission_before_exception_tls() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let registry = crate::test_support::registry(0x1000000).unwrap();
    let kernel = registry.kernel.clone();
    let version = (27u32 << 19) | 0x3fff;
    let input = input_with_resource_region(7, 0, 44, 2, &[version], &[0xd503201f], (0, 0));
    let limit = Arc::new(ResourceLimit::new(kernel.scheduler.wake()));
    limit.set_limit(Resource::Memory, 0x100000).unwrap();
    let charge = Process::reserve_image(&input, &limit).unwrap();
    let before = kernel.memory_pools.region_info(0).unwrap().free_pages;
    let mut cfg = config();
    cfg.check_kernel_version = true;
    assert!(matches!(
        Process::new_from_input(
            input,
            cfg,
            limit.clone(),
            kernel.clone(),
            Arc::new(AtomicU64::new(0)),
            charge
        ),
        Err(ProcessError::Kernel(KernelError::InvalidCombination))
    ));
    assert_eq!(kernel.large_memory_blocks.count(), 2);
    assert_eq!(
        kernel.memory_pools.region_info(0).unwrap().free_pages,
        before - 3
    );
    let values = limit.values(Resource::Memory);
    assert_eq!((values.current, values.available_current), (0, 0));
}

#[test]
fn registry_map_failure_keeps_pre_table_cleanup_fault() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    Arc::get_mut(&mut registry.kernel)
        .unwrap()
        .large_memory_blocks = crate::MemoryBlockSlab::new(14);
    let main = registry
        .create_application(
            input_with_resource_region(7, 0x2000, 44, 2, &[], &[0xd503201f], (0, 0)),
            config(),
        )
        .unwrap();
    let other = registry
        .create_application(
            input_with_resource_region(7, 0, 44, 1, &[], &[0xd503201f], (0, 0)),
            config(),
        )
        .unwrap();
    registry.process(other).unwrap().start().unwrap();
    registry
        .process(other)
        .unwrap()
        .resources
        .memory
        .set_heap_size(0x1000)
        .unwrap();
    assert_eq!(registry.kernel.large_memory_blocks.count(), 14);
    let process = registry.process(main).unwrap();
    assert!(matches!(
        process.start(),
        Err(ProcessError::UninitializedHandleTable)
    ));
    assert!(*process.teardown_stopped.lock().unwrap());
    assert_eq!(process.status(), ProcessStatus::Created);
    assert_eq!(process.accounting_snapshot().main_thread_stack_size, 0);
    assert_eq!(process.resources.thread_count(), 0);
    assert!(process.handles.lock().unwrap().is_empty());
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Thread)
            .current,
        1
    );
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Memory)
            .current,
        0x5000
    );
    // A full slab also rejects shrinking the other heap: unmap checks
    // its pessimistic two-block admission before it can release policy blocks.
    assert!(matches!(
        registry
            .process(other)
            .unwrap()
            .resources
            .memory
            .set_heap_size(0),
        Err(crate::PreparationError::Kernel(KernelError::OutOfResource))
    ));
    assert_eq!(registry.kernel.large_memory_blocks.count(), 14);
}

#[test]
fn registry_permission_failure_consumes_pid_after_exception_tls() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    Arc::get_mut(&mut registry.kernel)
        .unwrap()
        .large_memory_blocks = crate::MemoryBlockSlab::new(5);
    let before = registry
        .kernel
        .memory_pools
        .region_info(0)
        .unwrap()
        .free_pages;
    let input = input_with_resource_region(7, 0, 44, 2, &[], &[0xd503201f], (0, 0));
    assert!(matches!(
        registry.create_application(input, config()),
        Err(ProcessError::Kernel(KernelError::OutOfResource))
    ));
    assert_eq!(
        registry
            .kernel
            .memory_pools
            .region_info(0)
            .unwrap()
            .free_pages,
        before - 3
    );
    assert_eq!(registry.kernel.large_memory_blocks.count(), 4);
    Arc::get_mut(&mut registry.kernel)
        .unwrap()
        .large_memory_blocks = crate::MemoryBlockSlab::new(0x4e20);
    assert_eq!(
        registry
            .create_application(
                input_with_resource_region(7, 0, 44, 2, &[], &[0xd503201f], (0, 0)),
                config(),
            )
            .unwrap(),
        0x52
    );
}

#[test]
fn decoded_application_admission_failure_precedes_caps_and_pid() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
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
    // BSS contributes to the image reservation without expanding the decoded
    // payload allocation used by this failed-input witness.
    bytes[0x3c..0x40].copy_from_slice(&0xf0000000u32.to_le_bytes());
    let image = parse_nso(&bytes, 0x3000).unwrap();
    let mut meta = include_bytes!("../../../jinnxd-content/src/npdm/homebrew.npdm").to_vec();
    meta[0xc] = 7;
    let aci = u32::from_le_bytes(meta[0x70..0x74].try_into().unwrap()) as usize;
    let caps = aci + u32::from_le_bytes(meta[aci + 0x30..aci + 0x34].try_into().unwrap()) as usize;
    meta[caps..caps + 4].fill(0);
    let input = crate::ProcessMemoryInput::application(
        &[image],
        &parse_npdm(&meta).unwrap(),
        b"sparse",
        0,
        PreparationLimits {
            max_modules: 1,
            max_code_bytes: u64::from(u32::MAX),
            max_metadata_bytes: 0x8000,
        },
        crate::PreparationOptions::default(),
    )
    .unwrap();
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let before = registry
        .kernel
        .memory_pools
        .region_info(0)
        .unwrap()
        .free_pages;
    assert!(matches!(
        registry.create_application(input, config()),
        Err(ProcessError::Kernel(KernelError::ResourceLimitExceeded))
    ));
    assert_eq!(
        registry
            .kernel
            .memory_pools
            .region_info(0)
            .unwrap()
            .free_pages,
        before
    );
    assert_eq!(registry.kernel.large_memory_blocks.count(), 0);
    assert_eq!(
        registry
            .create_application(
                input_with_resource_region(7, 0, 44, 2, &[], &[0xd503201f], (0, 0)),
                config(),
            )
            .unwrap(),
        0x51
    );
}

#[test]
fn failed_syscall_on_terminating_thread_skips_exit() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct TerminateBeforeSvc;
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for TerminateBeforeSvc {}
    impl SystemRegisterSource for TerminateBeforeSvc {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            current::current()
                .unwrap()
                .slot
                .identity
                .termination_requested
                .store(true, Ordering::Release);
            0
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    let process = paused_process(
        prepared_instructions(7, 0x1000, 44, 2, &[], &[0xd53be040, 0xd4001fe1]),
        config(),
    )
    .unwrap();
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: Arc::new(TerminateBeforeSvc),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let id = process.main_thread_id();
    let slot = process.running.lock().unwrap().slots[&id].clone();
    let limit = process.resources.resource_limit.clone();
    resume_to_completion(&process);
    assert!(matches!(
        process.halt().as_deref(),
        Some(ProcessHalt::UnsupportedSvc {
            immediate: 0xff,
            ..
        })
    ));
    assert_eq!(limit.values(Resource::Thread).available_current, 1);
    assert_eq!(limit.values(Resource::Thread).current, 1);
    assert!(!slot.identity.exited().is_signaled());
    assert!(process.running.lock().unwrap().references.contains_key(&id));
    assert!(process.shutdown().is_err());
}

#[test]
fn termination_prepares_threads_before_waiting_for_callbacks() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct Gates {
        entered: AtomicU64,
        release: AtomicBool,
    }
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for Gates {}
    impl SystemRegisterSource for Gates {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            let id = current::current().unwrap().slot.identity.id.0;
            self.entered.fetch_or(1 << id, Ordering::AcqRel);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !self.release.load(Ordering::Acquire) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "native gates were not released"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            0
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    let caps = [7 | (63 << 4) | (3 << 24)];
    let process = paused_process(
        prepared_instructions(7, 0x1000, 44, 2, &caps, &[0xd53be040, 0x17ffffff]),
        ProcessConfig {
            thread_limit: 3,
            ..config()
        },
    )
    .unwrap();
    let gates = Arc::new(Gates {
        entered: AtomicU64::new(0),
        release: AtomicBool::new(false),
    });
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: gates.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let entry = process.memory().unwrap().entrypoint();
    let stack = main_thread(&process).state.sp;
    let first_handle = process.create_thread(entry, 0, stack, 44, 0).unwrap();
    let second_handle = process.create_thread(entry, 0, stack, 44, 1).unwrap();
    let first = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(first_handle)
        .unwrap();
    let second = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(second_handle)
        .unwrap();
    process.start_thread(first.clone()).unwrap();
    process.start_thread(second.clone()).unwrap();
    {
        let mut scheduler = process.scheduler.lock().unwrap();
        let now = scheduler.elapsed_ns();
        scheduler
            .sleep_timeout(second.identity.id, -1, &|| now)
            .unwrap();
        scheduler
            .set_priority(second.identity.id, -1, None)
            .unwrap();
    }
    process.set_execution_paused(false).unwrap();
    wait_until(|| gates.entered.load(Ordering::Acquire) & 3 == 3);
    let result = process.terminate();
    let first_requested = first.identity.termination_requested.load(Ordering::Acquire);
    let first_exited = first.identity.exited().is_signaled();
    let first_retained = process
        .running
        .lock()
        .unwrap()
        .references
        .contains_key(&first.identity.id);
    let available = process
        .resources
        .resource_limit
        .values(Resource::Thread)
        .available_current;
    gates.release.store(true, Ordering::Release);
    let shutdown = process.shutdown();
    assert!(matches!(result, Err(ProcessError::Termination(ref halt))
        if matches!(halt.as_ref(), ProcessHalt::Scheduler(crate::SchedulerError::PriorityIndex(-1)))));
    assert!(first_requested);
    assert!(!first_exited);
    assert!(first_retained);
    assert_eq!(available, 3);
    assert!(shutdown.is_err());
}

#[test]
fn context_invalid_flags_consumes_pid_and_retains_image_charge() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let before = registry
        .kernel
        .memory_pools
        .region_info(0)
        .unwrap()
        .free_pages;
    let input = input_with_resource_region(9, 0, 44, 2, &[], &[0xd503201f], (0, 0));
    assert!(matches!(
        registry.create_application(input, config()),
        Err(ProcessError::Preparation(
            PreparationError::AddressSpaceFlags { flags: 0x49 }
        ))
    ));
    assert_eq!(registry.kernel.context_ids.attempts(), 1);
    assert_eq!(
        registry
            .kernel
            .memory_pools
            .region_info(0)
            .unwrap()
            .free_pages,
        before
    );
    assert_eq!(registry.kernel.large_memory_blocks.count(), 0);
    assert!(registry.kernel.process_ids().is_empty());

    // The same initialization path with a retained caller limit exposes the
    // ledger of a host fault; returned kernel errors instead release it.
    let input = input_with_resource_region(9, 0, 44, 2, &[], &[0xd503201f], (0, 0));
    let limit = Arc::new(ResourceLimit::new(registry.kernel.scheduler.wake()));
    limit.set_limit(Resource::Memory, 0x100000).unwrap();
    let charge = Process::reserve_image(&input, &limit).unwrap();
    assert!(matches!(
        Process::new_from_input(
            input,
            config(),
            limit.clone(),
            registry.kernel.clone(),
            Arc::new(AtomicU64::new(0)),
            charge
        ),
        Err(ProcessError::Preparation(
            PreparationError::AddressSpaceFlags { flags: 0x49 }
        ))
    ));
    assert_eq!(registry.kernel.context_ids.attempts(), 2);
    let values = limit.values(Resource::Memory);
    assert_eq!((values.current, values.available_current), (0x3000, 0x3000));
    assert_eq!(
        registry
            .create_application(
                input_with_resource_region(7, 0, 44, 2, &[], &[0xd503201f], (0, 0)),
                config(),
            )
            .unwrap(),
        0x52
    );
    assert_eq!(registry.kernel.context_ids.attempts(), 3);
}

#[test]
fn manager_failure_consumes_attempt_and_releases_image_charge() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    Arc::get_mut(&mut registry.kernel)
        .unwrap()
        .large_memory_blocks = crate::MemoryBlockSlab::new(0);
    let before = registry
        .kernel
        .memory_pools
        .region_info(0)
        .unwrap()
        .free_pages;
    assert!(matches!(
        registry.create_application(
            input_with_resource_region(7, 0, 44, 2, &[], &[0xd503201f], (0, 0)),
            config()
        ),
        Err(ProcessError::Kernel(KernelError::OutOfResource))
    ));
    let input = input_with_resource_region(7, 0, 44, 2, &[], &[0xd503201f], (0, 0));
    let limit = Arc::new(ResourceLimit::new(registry.kernel.scheduler.wake()));
    limit.set_limit(Resource::Memory, 0x100000).unwrap();
    let charge = Process::reserve_image(&input, &limit).unwrap();
    assert!(matches!(
        Process::new_from_input(
            input,
            config(),
            limit.clone(),
            registry.kernel.clone(),
            Arc::new(AtomicU64::new(0)),
            charge
        ),
        Err(ProcessError::Kernel(KernelError::OutOfResource))
    ));
    assert_eq!(registry.kernel.context_ids.attempts(), 2);
    let values = limit.values(Resource::Memory);
    assert_eq!((values.current, values.available_current), (0, 0));
    assert_eq!(
        registry
            .kernel
            .memory_pools
            .region_info(0)
            .unwrap()
            .free_pages,
        before
    );
    Arc::get_mut(&mut registry.kernel)
        .unwrap()
        .large_memory_blocks = crate::MemoryBlockSlab::new(0x4e20);
    assert_eq!(
        registry
            .create_application(
                input_with_resource_region(7, 0, 44, 2, &[], &[0xd503201f], (0, 0)),
                config(),
            )
            .unwrap(),
        0x52
    );
    assert_eq!(registry.kernel.context_ids.attempts(), 3);
}

#[test]
fn concurrent_foreign_termination_runs_inline_process_exit_once() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct ChildGate {
        entered: AtomicBool,
        release: AtomicBool,
    }
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for ChildGate {}
    impl SystemRegisterSource for ChildGate {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            self.entered.store(true, Ordering::Release);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !self.release.load(Ordering::Acquire) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "child gate was not released"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            0
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    struct CountDrop(Arc<AtomicU64>);
    impl Drop for CountDrop {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::AcqRel);
        }
    }
    let caps = [7 | (63 << 4) | (3 << 24)];
    let process = paused_process(
        prepared_instructions(
            7,
            0x1000,
            44,
            2,
            &caps,
            &[0xd40000e1, 0xd53be040, 0xd4000141],
        ),
        ProcessConfig {
            thread_limit: 2,
            ..config()
        },
    )
    .unwrap();
    let gate = Arc::new(ChildGate {
        entered: AtomicBool::new(false),
        release: AtomicBool::new(false),
    });
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: gate.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let main_id = process.main_thread_id();
    let main = process.running.lock().unwrap().slots[&main_id].clone();
    process
        .scheduler
        .lock()
        .unwrap()
        .suspend(main_id, crate::PauseReason::Thread)
        .unwrap();
    let stack = thread_context(&process, &main.thread)
        .unwrap()
        .state
        .registers
        .sp;
    let child_handle = process
        .create_thread(process.memory().unwrap().entrypoint() + 4, 0, stack, 44, 0)
        .unwrap();
    let child = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(child_handle)
        .unwrap();
    process.start_thread(child.clone()).unwrap();
    let drops = Arc::new(AtomicU64::new(0));
    process
        .handles
        .lock()
        .unwrap()
        .insert(Arc::new(CountDrop(drops.clone())))
        .unwrap();
    process.set_execution_paused(false).unwrap();
    wait_until(|| gate.entered.load(Ordering::Acquire));
    process
        .scheduler
        .lock()
        .unwrap()
        .resume(main_id, crate::PauseReason::Thread)
        .unwrap();
    wait_until(|| process.status() == ProcessStatus::Exiting);
    let main_exited_early = main.identity.exited().is_signaled();
    let available = process
        .resources
        .resource_limit
        .values(Resource::Thread)
        .available_current;
    let dropped_early = drops.load(Ordering::Acquire);
    let losing_termination = process.terminate();
    gate.release.store(true, Ordering::Release);
    wait_native(&process);
    losing_termination.unwrap();
    assert!(!main_exited_early);
    assert_eq!(available, 2);
    assert_eq!(dropped_early, 0);
    assert!(process.halt().is_none());
    assert_eq!(process.status(), ProcessStatus::Exited);
    assert!(main.identity.exited().is_signaled());
    assert!(child.identity.exited().is_signaled());
    assert_eq!(drops.load(Ordering::Acquire), 1);
    process.shutdown().unwrap();
    process.shutdown().unwrap();
    assert_eq!(drops.load(Ordering::Acquire), 1);
}

#[test]
fn hosted_termination_unpins_only_on_its_native_caller_core() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct TargetGate {
        entered: AtomicBool,
        release: AtomicBool,
    }
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for TargetGate {}
    impl SystemRegisterSource for TargetGate {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            self.entered.store(true, Ordering::Release);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !self.release.load(Ordering::Acquire) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "target gate was not released"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            0
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    for caller_core in [1, 3] {
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        let caps = [7 | (63 << 4) | (3 << 24)];
        let target_id = registry
            .create_application(
                prepared_instructions(7, 0x1000, 44, 1, &caps, &[0xd53be040, 0xd4000141]),
                config(),
            )
            .unwrap();
        let caller_id = registry
            .create_application(
                prepared_profile(7, 0x1000, 44, caller_core, &caps),
                config(),
            )
            .unwrap();
        let target = registry.process(target_id).unwrap();
        let caller = registry.process(caller_id).unwrap();
        let gate = Arc::new(TargetGate {
            entered: AtomicBool::new(false),
            release: AtomicBool::new(false),
        });
        target
            .configure_execution(
                ProcessExecutionEnvironment {
                    system: gate.clone(),
                    stop: Arc::new(AtomicBool::new(false)),
                    notify: None,
                    gpu_ready: None,
                },
                false,
            )
            .unwrap();
        target.start().unwrap();
        caller.start_hosted().unwrap();
        let caller_thread = caller.main_thread_id();
        let mut host = crate::HostedThread::attach(caller.clone(), caller_thread).unwrap();
        let handle = caller
            .handles
            .lock()
            .unwrap()
            .insert(target.identity.clone())
            .unwrap();
        wait_until(|| gate.entered.load(Ordering::Acquire));
        let target_thread = target.main_thread_id();
        let target_slot = target.running.lock().unwrap().slots[&target_thread].clone();
        target
            .scheduler
            .lock()
            .unwrap()
            .pin(target_thread, 1, 1 << 28)
            .unwrap();
        let (observed, observation) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _callback = host.enter_callback();
            let context = current::current().unwrap();
            observed
                .send((
                    context
                        .slot
                        .identity
                        .scheduling
                        .current_core
                        .load(Ordering::Acquire),
                    context.process.identity.id,
                    context.slot.identity.id,
                ))
                .unwrap();
            let result = host.call(crate::svc::SvcCall::TerminateProcess {
                handle: handle as i32,
            });
            let finished = host.finish();
            (result, finished)
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !target_slot
            .identity
            .termination_requested
            .load(Ordering::Acquire)
            && std::time::Instant::now() < deadline
        {
            std::thread::yield_now();
        }
        let requested = target_slot
            .identity
            .termination_requested
            .load(Ordering::Acquire);
        let pin = target.scheduler.lock().unwrap().pinned_thread(target_id, 1);
        let exited = target_slot.identity.exited().is_signaled();
        let captured = observation.recv_timeout(std::time::Duration::from_secs(2));
        gate.release.store(true, Ordering::Release);
        let (result, finished) = worker.join().unwrap();
        let target_owner = registry.remove(target_id).unwrap();
        let caller_owner = registry.remove(caller_id).unwrap();
        target_owner.shutdown().unwrap();
        caller_owner.shutdown().unwrap();
        assert!(requested);
        assert!(!exited);
        assert_eq!(pin, (caller_core != 1).then_some(target_thread));
        assert_eq!(
            captured.unwrap(),
            (i32::from(caller_core), caller_id, caller_thread)
        );
        assert_eq!(result.unwrap().result, 0);
        finished.unwrap();
    }
}

#[test]
fn detached_registry_owner_completes_kernel_cleanup() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let mut registry = crate::test_support::registry(0x1000000).unwrap();
    let id = registry
        .create_application(prepared(7, 0x1000), config())
        .unwrap();
    let process = registry.process(id).unwrap();
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    let owner = registry.remove(id).unwrap();
    assert!(registry.process(id).is_none());
    let limit = process.resources.resource_limit.clone();
    owner.shutdown().unwrap();
    assert_eq!(process.status(), ProcessStatus::Exited);
    assert_eq!(limit.values(Resource::Thread).current, 0);
    assert!(
        process
            .scheduler
            .lock()
            .unwrap()
            .thread(process.main_thread_id())
            .is_err()
    );
    owner.shutdown().unwrap();
    assert_eq!(limit.values(Resource::Thread).current, 0);
}

#[test]
fn later_kernel_termination_retains_preexisting_guest_fault() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = running_program(&[0xd4001fe1]);
    resume_to_completion(&process);
    let fault = process.halt().unwrap();
    assert!(matches!(
        fault.as_ref(),
        ProcessHalt::UnsupportedSvc {
            immediate: 0xff,
            ..
        }
    ));
    for _ in 0..2 {
        assert!(
            matches!(process.terminate(), Err(ProcessError::Termination(ref retained))
            if Arc::ptr_eq(retained, &fault))
        );
        assert_eq!(process.status(), ProcessStatus::Started);
        assert_eq!(process.resources.thread_count(), 1);
    }
    assert!(process.shutdown().is_err());
    assert!(Arc::ptr_eq(&fault, &process.halt().unwrap()));
    assert_eq!(process.resources.thread_count(), 1);
}

#[test]
fn completed_timed_sleep_resumes_on_its_native_caller() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct ObserveReply(Mutex<Option<std::thread::ThreadId>>);
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for ObserveReply {}
    impl SystemRegisterSource for ObserveReply {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            let caller = current::current().unwrap();
            assert_eq!(caller.slot.identity.id, caller.process.main_thread_id());
            *self.0.lock().unwrap() = Some(std::thread::current().id());
            7
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    let process = paused_process(
        prepared_instructions(
            7,
            0x1000,
            44,
            2,
            &[],
            &[0xd4000161, 0xd53be041, 0xf9000281, 0xd4000141],
        ),
        config(),
    )
    .unwrap();
    let observation = Arc::new(ObserveReply(Mutex::new(None)));
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: observation.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let id = process.main_thread_id();
    let main = process.running.lock().unwrap().slots[&id].clone();
    let output_address = {
        let mut context = thread_context(&process, &main.thread).unwrap();
        context.state.registers.x[0] = 1_000_000_000;
        let address = context.state.registers.sp - 8;
        context.state.registers.x[20] = address;
        address
    };
    process.set_execution_paused(false).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while process.scheduler.lock().unwrap().thread(id).unwrap().status
        != crate::ThreadStatus::Waiting
    {
        assert!(
            std::time::Instant::now() < deadline,
            "guest did not register sleep"
        );
        std::thread::yield_now();
    }
    let native_id = main
        .native
        .lock()
        .unwrap()
        .handle
        .as_ref()
        .unwrap()
        .thread()
        .id();
    assert!(observation.0.lock().unwrap().is_none());
    process
        .scheduler
        .lock()
        .unwrap()
        .advance_to(process.now_ns() + 1_000_000_105)
        .unwrap();
    wait_native(&process);
    assert_eq!(*observation.0.lock().unwrap(), Some(native_id));
    let context = thread_context(&process, &main.thread).unwrap();
    assert_eq!(context.state.registers.x[0], 0);
    assert_eq!(context.state.registers.x[1], 0);
    drop(context);
    // ExitThread's void ABI clears x1; the guest stores the counter first.
    let mut stored_counter = [0; 8];
    process
        .resources
        .memory
        .read(output_address, &mut stored_counter)
        .unwrap();
    assert_eq!(u64::from_le_bytes(stored_counter), 7);
    process.shutdown().unwrap();
}

#[test]
fn debugger_state_access_requires_native_halt_acknowledgement() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct CounterGate {
        entered: AtomicBool,
        release: AtomicBool,
    }
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for CounterGate {}
    impl SystemRegisterSource for CounterGate {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            self.entered.store(true, Ordering::Release);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !self.release.load(Ordering::Acquire) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "counter gate was not released"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            0
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    let process = paused_process(
        prepared_instructions(7, 0x1000, 44, 2, &[], &[0xd53be040, 0x17ffffff]),
        config(),
    )
    .unwrap();
    let gate = Arc::new(CounterGate {
        entered: AtomicBool::new(false),
        release: AtomicBool::new(false),
    });
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: gate.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    crate::test_support::enable_debugger(&process);
    process.start().unwrap();
    let thread = process.main_thread_id();
    process.set_execution_paused(false).unwrap();
    wait_until(|| gate.entered.load(Ordering::Acquire));
    let stopped = process.debug_stop();
    let state = process.debug_thread_state(thread);
    let executing = process
        .debug_threads()
        .iter()
        .any(|info| info.id == thread && info.paused && info.executing);
    gate.release.store(true, Ordering::Release);
    stopped.unwrap();
    assert_eq!(state, Err(KernelError::InvalidState));
    assert!(executing);
    wait_until(|| process.execution_quiescent());
    process
        .debug_update_thread(thread, |state| state.registers.x[0] = 77)
        .unwrap();
    assert_eq!(
        process.debug_thread_state(thread).unwrap().registers.x[0],
        77
    );
    process.debug_resume(None).unwrap();
    assert_eq!(
        process.debug_thread_state(thread),
        Err(KernelError::InvalidState)
    );
    process.shutdown().unwrap();
}

#[test]
fn debugger_step_invalidation_keeps_event_and_stops() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = debugged_program(&[0xd50b7520, 0x14000000]);
    let thread = process.main_thread_id();
    let entry = process.memory().unwrap().entrypoint();
    process.debug_stop().unwrap();
    process
        .debug_update_thread(thread, |state| state.registers.x[0] = entry)
        .unwrap();
    process.set_execution_paused(false).unwrap();
    process.debug_begin_step(thread).unwrap();
    wait_debug_step(&process, thread);
    assert!(process.halt().is_none());
    assert_eq!(process.debug_thread_state(thread).unwrap().pc, entry + 4);
    assert_eq!(
        process.take_debug_stops(),
        vec![super::debugger::DebugStop {
            thread,
            signal: 5,
            stepped: true,
        }]
    );
    assert!(process.execution_quiescent());
    process.shutdown().unwrap();
}

#[test]
fn debugger_instruction_write_invalidates_warmed_native_code() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = debugged_program(&[0x91000400, 0x14000000]);
    let entry = process.memory().unwrap().entrypoint();
    process.debug_stop().unwrap();
    let thread = process.main_thread_id();
    process.set_execution_paused(false).unwrap();
    process.debug_begin_step(thread).unwrap();
    wait_debug_step(&process, thread);
    assert_eq!(
        process.debug_thread_state(thread).unwrap().registers.x[0],
        1
    );
    process.take_debug_stops();
    process
        .debug_update_thread(thread, |state| state.pc = entry)
        .unwrap();
    let tracking = process
        .resources
        .memory
        .begin_tracking(entry, PAGE_SIZE, 1, jinnxd_memory::RegionFlags::NONE)
        .unwrap();
    tracking.modified_ranges().unwrap();
    process
        .debug_write_memory(entry, &0xd28000e0u32.to_le_bytes())
        .unwrap();
    assert_eq!(
        tracking.modified_ranges().unwrap(),
        vec![jinnxd_memory::MemoryRange::new(entry, PAGE_SIZE)]
    );
    process.debug_begin_step(thread).unwrap();
    wait_debug_step(&process, thread);
    assert_eq!(
        process.debug_thread_state(thread).unwrap().registers.x[0],
        7
    );
    assert!(process.halt().is_none());
    process.shutdown().unwrap();
}

#[test]
fn replacing_a_translated_mapping_runs_the_new_code() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    use jinnxd_cpu::guest::SystemRegisterSource;
    struct PauseAtMarker(AtomicU64);
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for PauseAtMarker {}
    impl SystemRegisterSource for PauseAtMarker {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            let marker = self.0.fetch_add(1, Ordering::AcqRel);
            current::current()
                .unwrap()
                .process
                .set_execution_paused(true)
                .unwrap();
            marker
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    // BL f; B back to BL. f: ADD X0,X0,#1; STR X0,[X20]; MRS X1,CNTVCT_EL0; RET.
    // Each call looks f up again, as calls go through the function table.
    let process = paused_process(
        prepared_instructions(
            7,
            0x1000,
            44,
            2,
            &[],
            &[
                0x94000002, 0x17ffffff, 0x91000400, 0xf9000280, 0xd53be041, 0xd65f03c0,
            ],
        ),
        config(),
    )
    .unwrap();
    let marker = Arc::new(PauseAtMarker(AtomicU64::new(0)));
    process
        .configure_execution(
            ProcessExecutionEnvironment {
                system: marker.clone(),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            },
            false,
        )
        .unwrap();
    process.start().unwrap();
    let entry = process.memory().unwrap().entrypoint();
    let output = {
        let id = process.main_thread_id();
        let slot = process.running.lock().unwrap().slots[&id].clone();
        let mut context = thread_context(&process, &slot.thread).unwrap();
        let output = context.state.registers.sp - 8;
        context.state.registers.x[20] = output;
        output
    };
    // The counter parks the thread inside the read, before the next store.
    let stored = || {
        let mut bytes = [0; 8];
        process.memory().unwrap().read(output, &mut bytes).unwrap();
        u64::from_le_bytes(bytes)
    };
    process.set_execution_paused(false).unwrap();
    wait_until(|| marker.0.load(Ordering::Acquire) == 1 && process.execution_quiescent());
    assert_eq!(stored(), 1);
    let owner = process.memory().unwrap().retained_owner();
    let page = entry & !(PAGE_SIZE - 1);
    let mut bytes = vec![0; PAGE_SIZE as usize];
    owner
        .resolve_pages(page, PAGE_SIZE)
        .unwrap()
        .read(0, &mut bytes)
        .unwrap();
    let at = (entry + 8 - page) as usize;
    bytes[at..at + 4].copy_from_slice(&0x91000800u32.to_le_bytes());
    {
        let mut inner = owner.lock_mut();
        let replacement = inner
            .allocate_storage(PAGE_SIZE, PageState::CodeStatic)
            .unwrap();
        replacement.write(0, &bytes).unwrap();
        inner.map_pages_storage(page, &replacement).unwrap();
    }
    process.set_execution_paused(false).unwrap();
    wait_until(|| marker.0.load(Ordering::Acquire) == 2 && process.execution_quiescent());
    assert_eq!(stored(), 3);
    assert!(process.halt().is_none());
    process.shutdown().unwrap();
}

#[test]
fn paused_poll_resumes_with_debugger_register_and_pc_edits() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = debugged_program(&[0x91000673, 0xf9000293, 0x17fffffe, 0x91000673, 0xd40000e1]);
    process.resources.memory.set_heap_capacity(0x1000);
    let output = process.resources.memory.set_heap_size(0x1000).unwrap();
    let slot = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    let entry = process.memory().unwrap().entrypoint();
    thread_context(&process, &slot.thread)
        .unwrap()
        .state
        .registers
        .x[20] = output;
    process.set_execution_paused(false).unwrap();
    wait_until(|| {
        let mut bytes = [0; 8];
        process.resources.memory.read(output, &mut bytes).unwrap();
        u64::from_le_bytes(bytes) != 0
    });
    process.debug_stop().unwrap();
    wait_until(|| process.execution_quiescent());
    let id = process.main_thread_id();
    assert!(process.debug_thread_state(id).unwrap().registers.x[19] > 0);
    process
        .debug_update_thread(id, |state| {
            state.pc = entry + 12;
            state.registers.x[19] = 77;
        })
        .unwrap();
    process.debug_resume(None).unwrap();
    wait_native(&process);
    assert_eq!(
        thread_context(&process, &slot.thread)
            .unwrap()
            .state
            .registers
            .x[19],
        78
    );
    assert!(process.halt().is_none());
    process.shutdown().unwrap();
}

#[test]
fn breakpoint_over_translated_code_stops_next_resume() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = debugged_program(&[0x91000400, 0x17ffffff]);
    process.debug_stop().unwrap();
    process.set_execution_paused(false).unwrap();
    let thread = process.main_thread_id();
    let entry = process.memory().unwrap().entrypoint();
    process.debug_begin_step(thread).unwrap();
    wait_debug_step(&process, thread);
    assert_eq!(
        process.debug_thread_state(thread).unwrap().registers.x[0],
        1
    );
    process.take_debug_stops();
    process
        .debug_update_thread(thread, |state| {
            state.pc = entry;
            state.registers.x[0] = 10;
        })
        .unwrap();
    process
        .debug_write_memory(entry + 4, &0xd4200000u32.to_le_bytes())
        .unwrap();
    process.debug_resume(None).unwrap();
    wait_until(|| process.execution_quiescent());
    let state = process.debug_thread_state(thread).unwrap();
    assert_eq!((state.pc, state.registers.x[0]), (entry + 4, 11));
    assert_eq!(
        process.take_debug_stops(),
        vec![super::debugger::DebugStop {
            thread,
            signal: 5,
            stepped: false,
        }]
    );
    assert!(process.halt().is_none());
    process.shutdown().unwrap();
}

#[test]
fn debugger_breakpoint_pauses_without_termination() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = debugged_program(&[0xd4200000]);
    let entry = process.memory().unwrap().entrypoint();
    process.set_execution_paused(false).unwrap();
    let thread = process.main_thread_id();
    wait_until(|| process.execution_quiescent() && process.debug_thread_state(thread).is_ok());
    assert!(process.halt().is_none());
    assert_eq!(process.status(), ProcessStatus::Started);
    assert_eq!(process.debug_thread_state(thread).unwrap().pc, entry);
    assert_eq!(
        process.take_debug_stops(),
        vec![super::debugger::DebugStop {
            thread,
            signal: 5,
            stepped: false,
        }]
    );
    process.shutdown().unwrap();
}

// Pinning and SynchronizePreemptionState use physical TLS access so a guest
// memory writer cannot block the kernel boundary while holding its memory lock.
#[test]
fn tls_pin_sets_and_clears_while_memory_writer_holds_lock() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let process = running_program(&[0xd503201f]);
    let id = process.main_thread_id();
    let slot = process.running.lock().unwrap().slots[&id].clone();
    let thread = slot.thread.clone();
    let tls = thread.tls_address;
    let memory = process.resources.memory.clone();
    memory.write(tls + 0x100, &[1, 0]).unwrap();
    let writer = memory.lock_mut();
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let process = &process;
        let thread = &thread;
        scope.spawn(move || {
            sender
                .send(process.pin_for_user_scheduling(thread, 0).is_ok())
                .unwrap()
        });
        let pinned = receiver.recv_timeout(std::time::Duration::from_secs(10));
        drop(writer);
        assert_eq!(pinned, Ok(true));
    });
    let mut flag = [0; 2];
    memory.read(tls + 0x102, &mut flag).unwrap();
    assert_eq!(flag, [1, 0]);
    let writer = memory.lock_mut();
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let process = &process;
        let thread = &thread;
        scope.spawn(move || {
            let outcome =
                process.dispatch_svc(thread, crate::svc::SvcCall::SynchronizePreemptionState {});
            sender
                .send(matches!(outcome, crate::svc::SvcOutcome::Returned(_)))
                .unwrap()
        });
        let cleared = receiver.recv_timeout(std::time::Duration::from_secs(10));
        drop(writer);
        assert_eq!(cleared, Ok(true));
    });
    memory.read(tls + 0x102, &mut flag).unwrap();
    assert_eq!(flag, [0, 0]);
}

// Newer SDKs identify the current thread by the handle at TLS offset 0x110,
// for example to check a mutex's owner, and abort when it is missing.
#[test]
fn created_thread_tls_holds_its_handle() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let caps = [7 | (63 << 4) | (3 << 24)];
    let process = paused_process(
        prepared_instructions(7, 0x1000, 44, 0, &caps, &[0xd503201f]),
        ProcessConfig {
            thread_limit: 2,
            ..config()
        },
    )
    .unwrap();
    process.start().unwrap();
    let main = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    let stack = thread_context(&process, &main.thread)
        .unwrap()
        .state
        .registers
        .sp;
    let entrypoint = process.memory().unwrap().entrypoint();
    let handle = process.create_thread(entrypoint, 0, stack, 44, 1).unwrap();
    let child = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(handle)
        .unwrap();
    let mut stored = [0; 4];
    process
        .resources
        .memory
        .read(child.thread.tls_address + 0x110, &mut stored)
        .unwrap();
    assert_eq!(u32::from_le_bytes(stored), handle);
}

impl Process {
    pub(crate) fn exit_thread(&self, id: ThreadId) {
        let slot = self
            .threads
            .lock()
            .unwrap()
            .get(&id)
            .and_then(std::sync::Weak::upgrade);
        let identity = slot.as_ref().map(|slot| slot.identity.clone());
        self.exit_thread_with_identity(id, identity);
    }
    pub(crate) fn waiting_threads(&self) -> Vec<ThreadId> {
        self.scheduler
            .lock()
            .unwrap()
            .threads
            .iter()
            .filter_map(|(&id, thread)| {
                (thread.process_id == self.identity.id
                    && thread.status == crate::ThreadStatus::Waiting)
                    .then_some(id)
            })
            .collect()
    }
}

/// Guest code runs once the GPU is ready, and a thread still waiting returns
/// when its process stops.
#[test]
fn guest_code_waits_until_the_gpu_is_ready() {
    use jinnxd_cpu::guest::SystemRegisterSource;
    use std::{
        sync::atomic::AtomicU64,
        time::{Duration, Instant},
    };
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    struct Progress(AtomicU64);
    #[expect(
        unsafe_code,
        reason = "the test certifies its counter source for generated-code calls"
    )]
    // SAFETY: test counters never change FP controls; a failed assertion
    // aborts at the native boundary instead of unwinding through it.
    unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for Progress {}
    impl SystemRegisterSource for Progress {
        fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
            Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
        }
        fn counter(&self) -> u64 {
            self.0.fetch_add(1, Ordering::AcqRel)
        }
        fn frequency(&self) -> u64 {
            19_200_000
        }
    }
    for ready in [true, false] {
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        crate::scheduler::reset_manual_scheduler(&registry.kernel.scheduler);
        let id = registry
            .create_application(
                prepared_instructions(7, 0x1000, 50, 3, &[], &[0xd53be040, 0x17ffffff]),
                config(),
            )
            .unwrap();
        let process = registry.process(id).unwrap();
        let progress = Arc::new(Progress(AtomicU64::new(0)));
        let gpu = Arc::new(GpuReady::default());
        process
            .configure_execution(
                ProcessExecutionEnvironment {
                    system: progress.clone(),
                    stop: Arc::new(AtomicBool::new(false)),
                    notify: None,
                    gpu_ready: Some(gpu.clone()),
                },
                false,
            )
            .unwrap();
        process.start().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(
            progress.0.load(Ordering::Acquire),
            0,
            "guest code ran before the GPU was ready"
        );
        if ready {
            gpu.set();
            let deadline = Instant::now() + Duration::from_secs(5);
            while progress.0.load(Ordering::Acquire) == 0 {
                assert!(Instant::now() < deadline, "guest did not run");
                std::thread::yield_now();
            }
        }
        drop(process);
        registry.remove(id).unwrap().shutdown().unwrap();
        assert_eq!(ready, progress.0.load(Ordering::Acquire) != 0);
    }
}
