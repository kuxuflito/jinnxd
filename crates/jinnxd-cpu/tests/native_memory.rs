use jinnxd_cpu as cpu;
use jinnxd_memory as memory_api;
#[path = "../../jinnxd-memory/tests/support/native_mapping.rs"]
mod native_mapping;
#[path = "../../jinnxd-memory/tests/support/native_memory.rs"]
mod native_memory;
#[path = "support/raw_execution.rs"]
mod raw_execution;
use jinnxd_cpu::{
    dispatch::lifecycle::{
        CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture,
    },
    guest::{GuestEvent, GuestState, SystemRegisters},
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::{GuestBacking, MemoryTracker, PAGE_SIZE, RegionFlags};
use native_memory::NativeMemory;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn alias_store_keeps_active_code_and_invalidates_future_entries() {
    let page = PAGE_SIZE as usize;
    let backing = GuestBacking::new(2 * page).unwrap();
    // STR W1,[X2]; ADD X0,X0,#1; SVC. The store changes ADD to ADD #2.
    for (index, word) in [0xb9000041u32, 0x91000400, 0xd4000001]
        .into_iter()
        .enumerate()
    {
        backing
            .write(index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    for (index, word) in [0x91000c00u32, 0xd4000001].into_iter().enumerate() {
        backing
            .write(PAGE_SIZE + index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    let mut owner = native_memory::space(backing.clone(), 4 * page).unwrap();
    owner.map(page as u64, 0, page as u64).unwrap();
    owner.map((3 * page) as u64, 0, page as u64).unwrap();
    let tracker = MemoryTracker::new(0, 4 * PAGE_SIZE).unwrap();
    tracker.notify_map(PAGE_SIZE, PAGE_SIZE).unwrap();
    tracker.notify_map(3 * PAGE_SIZE, PAGE_SIZE).unwrap();
    let mapping = Arc::new(
        // SAFETY: this fixture retains the owner without replacing its storage;
        // mapping transitions use the registration until all native views retire.
        unsafe { NativeMemory::register(tracker.clone(), Arc::new(Mutex::new(owner))) }.unwrap(),
    );
    let engine = Arc::new(CpuEngine::new(
        mapping.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            ..Default::default()
        },
    ));
    let handle = tracker
        .begin_tracking(3 * PAGE_SIZE, PAGE_SIZE, 0, RegionFlags::NONE)
        .unwrap();
    handle.reprotect(false).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    handle.register_dirty_event(Arc::new({
        let engine = Arc::downgrade(&engine);
        let calls = calls.clone();
        move || {
            calls.fetch_add(1, Ordering::SeqCst);
            engine.upgrade().unwrap().invalidate(PAGE_SIZE, PAGE_SIZE);
        }
    }));
    let mut context = ExecutionContext::with_control(
        Default::default(),
        GuestState {
            pc: PAGE_SIZE,
            ..Default::default()
        },
    );
    context.state.registers.x[1] = 0x91000800;
    context.state.registers.x[2] = 3 * PAGE_SIZE + 4;
    let run = |context: &mut ExecutionContext| {
        raw_execution::run_native(
            &engine,
            context,
            mapping.as_ref(),
            &SystemRegisters::default(),
        )
    };
    let result = run(&mut context);
    assert!(
        matches!(result, ExecutionExit::Event(GuestEvent::SupervisorCall { address, immediate: 0 }) if address == PAGE_SIZE + 8),
        "{result:?}"
    );
    assert_eq!(context.state.pc, PAGE_SIZE + 12);
    // The active translation keeps its captured ADD.
    assert_eq!(context.state.registers.x[0], 1);
    let mut patched = [0; 4];
    backing.read(4, &mut patched).unwrap();
    assert_eq!(u32::from_le_bytes(patched), 0x91000800);
    assert!(handle.dirty());
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Invalidation retires future entries; the active captured ADD finishes.
    // A fresh entry at the patched ADD must observe its new immediate.
    context.state.pc = PAGE_SIZE + 4;
    let result = run(&mut context);
    assert!(
        matches!(result, ExecutionExit::Event(GuestEvent::SupervisorCall { address, immediate: 0 }) if address == PAGE_SIZE + 8),
        "{result:?}"
    );
    assert_eq!(context.state.pc, PAGE_SIZE + 12);
    assert_eq!(context.state.registers.x[0], 3);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    mapping
        .change_mapping(PAGE_SIZE, PAGE_SIZE, true, |owner| {
            owner.map(page as u64, page as u64, page as u64)
        })
        .unwrap();
    // The kernel invalidates a replaced mapping.
    engine.invalidate(PAGE_SIZE, PAGE_SIZE);
    context.state.pc = PAGE_SIZE;
    let result = run(&mut context);
    assert!(
        matches!(result, ExecutionExit::Event(GuestEvent::SupervisorCall { address, immediate: 0 }) if address == PAGE_SIZE + 4),
        "{result:?}"
    );
    assert_eq!(context.state.pc, PAGE_SIZE + 8);
    assert_eq!(context.state.registers.x[0], 6);
    engine.shutdown();
}

#[test]
fn noticed_store_reports_later_writes_without_faulting() {
    let page = PAGE_SIZE as usize;
    let backing = GuestBacking::new(2 * page).unwrap();
    // STR W1,[X2]; SVC.
    for (index, word) in [0xb9000041u32, 0xd4000001].into_iter().enumerate() {
        backing
            .write(index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    let mut owner = native_memory::space(backing.clone(), 4 * page).unwrap();
    owner.map(page as u64, 0, page as u64).unwrap();
    owner
        .map((3 * page) as u64, page as u64, page as u64)
        .unwrap();
    let tracker = MemoryTracker::new(0, 4 * PAGE_SIZE).unwrap();
    tracker.notify_map(PAGE_SIZE, PAGE_SIZE).unwrap();
    tracker.notify_map(3 * PAGE_SIZE, PAGE_SIZE).unwrap();
    let mapping = Arc::new(
        // SAFETY: this fixture retains the owner without replacing its storage;
        // mapping transitions use the registration until all native views retire.
        unsafe { NativeMemory::register(tracker.clone(), Arc::new(Mutex::new(owner))) }.unwrap(),
    );
    let engine = CpuEngine::new(
        mapping.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            ..Default::default()
        },
    );
    let pool = tracker
        .begin_granular_tracking(
            3 * PAGE_SIZE,
            PAGE_SIZE,
            Vec::new(),
            PAGE_SIZE,
            0,
            RegionFlags::WRITE_NOTICES,
        )
        .unwrap();
    pool.query_modified(|_, _| {}).unwrap();
    let events = Arc::new(AtomicUsize::new(0));
    pool.handles()[0].register_dirty_event(Arc::new({
        let events = events.clone();
        move || {
            events.fetch_add(1, Ordering::SeqCst);
        }
    }));
    let mut context = ExecutionContext::with_control(Default::default(), GuestState::default());
    context.state.registers.x[2] = 3 * PAGE_SIZE + 8;
    let mut store = |value: u64| {
        context.state.pc = PAGE_SIZE;
        context.state.registers.x[1] = value;
        let result = raw_execution::run_native(
            &engine,
            &mut context,
            mapping.as_ref(),
            &SystemRegisters::default(),
        );
        assert!(
            matches!(
                result,
                ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
            ),
            "{result:?}"
        );
        let mut stored = [0; 4];
        backing.read(PAGE_SIZE + 8, &mut stored).unwrap();
        assert_eq!(u32::from_le_bytes(stored), value as u32);
        let mut groups = Vec::new();
        tracker.written_groups(|group| groups.push(group));
        let mut written = Vec::new();
        pool.take_written(3 * PAGE_SIZE, PAGE_SIZE, |page| written.push(page))
            .unwrap();
        (written, groups)
    };

    // The first store faults and takes the tracking event.
    assert_eq!(store(0x1122_3344), (vec![], vec![]));
    assert_eq!(events.load(Ordering::SeqCst), 1);
    let mut modified = 0;
    pool.query_modified(|_, size| modified += size).unwrap();
    assert_eq!(modified, PAGE_SIZE);

    // Its recompiled form marks the page written instead, which the space's marked groups
    // show.
    #[expect(
        clippy::single_range_in_vec_init,
        reason = "the written groups are a list of ranges, here one group"
    )]
    let expected = (vec![0], vec![0..4 * PAGE_SIZE]);
    assert_eq!(store(0x5566_7788), expected);
    assert_eq!(events.load(Ordering::SeqCst), 1);
    pool.query_modified(|_, _| panic!("noticed store took a tracking event"))
        .unwrap();
    engine.shutdown();
}
