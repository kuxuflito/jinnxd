//! Native frames retain replaced executable owners until engine teardown.
use super::*;
use crate::{guest::GuestEvent, x86_64::compiler::OptimizingProvider};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
use std::sync::atomic::AtomicBool;
const BASE: u64 = 0x10_0000;
const ADD_X0_1: u32 = 0x9100_0400;
const SVC_0: u32 = 0xd400_0001;
const RET: u32 = 0xd65f_03c0;

struct SuspendedCounter {
    entered: Mutex<bool>,
    changed: Condvar,
    released: AtomicBool,
}
impl SuspendedCounter {
    fn release(&self) {
        let _entered = self
            .entered
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.released.store(true, Ordering::Release);
        self.changed.notify_one();
    }
}
impl SystemRegisterSource for SuspendedCounter {
    fn counter(&self) -> u64 {
        let mut entered = self
            .entered
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *entered = true;
        self.changed.notify_one();
        while !self.released.load(Ordering::Acquire) {
            entered = self
                .changed
                .wait(entered)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        100
    }
    fn frequency(&self) -> u64 {
        19_200_000
    }
    fn native_source(&self) -> Option<crate::guest::NativeSystemRegisters<'_>> {
        Some(crate::guest::NativeSystemRegisters::new(self))
    }
}
// SAFETY: the callback only waits on its own condition and returns integers;
// it neither unwinds nor edits FP controls or retains architectural pointers.
#[expect(
    unsafe_code,
    reason = "the test certifies its blocking counter callback for generated-code calls"
)]
unsafe impl crate::guest::NativeSystemRegisterSource for SuspendedCounter {}

#[test]
fn invalidated_callee_remains_live_below_a_suspended_callback() {
    let mut space =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    space.map(BASE, 0, PAGE_SIZE).unwrap();
    for (offset, word) in [
        (0, 0x94000008u32),
        (4, 0x91000800),
        (8, SVC_0),
        (32, 0xd53be022),
        (36, ADD_X0_1),
        (40, RET),
    ] {
        space.write(BASE + offset, &word.to_le_bytes()).unwrap();
    }
    let memory = Arc::new(space);
    let engine = Arc::new(CpuEngine::new(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    ));
    let source = Arc::new(SuspendedCounter {
        entered: Mutex::new(false),
        changed: Condvar::new(),
        released: AtomicBool::new(false),
    });
    let guest_engine = engine.clone();
    let guest_source = source.clone();
    let guest_memory = memory.clone();
    let guest = std::thread::spawn(move || {
        let mut context = ExecutionContext::with_control(Default::default(), Default::default());
        context.state.pc = BASE;
        let exit = guest_engine.run_until_interrupt_with_memory_and_system_source(
            &mut context,
            &*guest_memory,
            &*guest_source,
        );
        (context.state.clone(), exit)
    });
    let entered = source.entered.lock().unwrap();
    let (entered, timeout) = source
        .changed
        .wait_timeout_while(entered, std::time::Duration::from_secs(10), |entered| {
            !*entered
        })
        .unwrap();
    if timeout.timed_out() {
        drop(entered);
        source.release();
        let _ = guest.join();
        panic!("native callee did not reach its counter callback");
    }
    drop(entered);
    let old = engine
        .shared
        .table
        .get(&(BASE + 32, ExecutionMode::A64))
        .unwrap();
    let weak = Arc::downgrade(&old.code);
    let pointer = old.code.native_entry().unwrap().code() as usize;
    engine.invalidate(BASE + 32, 12);
    assert!(
        engine
            .shared
            .table
            .get(&(BASE + 32, ExecutionMode::A64))
            .is_none()
    );
    assert_ne!(
        crate::dispatch::function_table::tests::load_cell(
            engine.shared.native_bindings.cell(BASE + 32).unwrap()
        ),
        pointer
    );
    drop(old);
    assert!(weak.upgrade().is_some());
    memory
        .write(BASE + 36, &0x91001000u32.to_le_bytes())
        .unwrap();
    source.release();
    let (state, exit) = guest.join().unwrap();
    assert!(matches!(
        exit,
        ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
    ));
    assert_eq!((state.registers.x[0], state.registers.x[2]), (3, 100));
    assert!(
        weak.upgrade().is_some(),
        "old code lives until cache teardown"
    );
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = BASE;
    assert!(matches!(
        engine.run_until_interrupt_with_memory_and_system_source(&mut context, &*memory, &*source),
        ExecutionExit::Event(_)
    ));
    assert_eq!(context.state.registers.x[0], 6);
    assert_eq!(
        engine.cached_count(),
        2,
        "call continuation was not published"
    );
    engine.shutdown();
    assert!(
        weak.upgrade().is_some(),
        "the engine still owns its retained collection"
    );
    drop(engine);
    assert!(weak.upgrade().is_none());
}

#[cfg(target_os = "linux")]
#[test]
fn callee_counter_callback_retains_the_generated_caller_frame() {
    use crate::x86_64::compiler::StackWalkingCounter;

    let mut space =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    space.map(BASE, 0, PAGE_SIZE).unwrap();
    for (offset, word) in [
        (0, 0x9400_0008u32), // BL to the counter-reading callee.
        (4, ADD_X0_1),
        (8, SVC_0),
        (32, 0xd53b_e022), // MRS X2, CNTPCT_EL0.
        (36, RET),
    ] {
        space.write(BASE + offset, &word.to_le_bytes()).unwrap();
    }
    let memory = Arc::new(space);
    let engine = CpuEngine::new(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.pc = BASE;
    let source = StackWalkingCounter::default();
    let exit =
        engine.run_until_interrupt_with_memory_and_system_source(&mut context, &*memory, &source);
    assert!(matches!(
        exit,
        ExecutionExit::Event(GuestEvent::SupervisorCall { address, immediate: 0 })
            if address == BASE + 8
    ));
    assert_eq!(
        (context.state.registers.x[0], context.state.registers.x[2]),
        (1, 100)
    );
    let caller = engine
        .shared
        .table
        .get(&(BASE, ExecutionMode::A64))
        .unwrap();
    let callee = engine
        .shared
        .table
        .get(&(BASE + 32, ExecutionMode::A64))
        .unwrap();
    let range = |unit: &Unit| {
        let native = unit.code.native_entry().unwrap();
        let start = native.code() as usize;
        start..start + native.code_bytes()
    };
    let frames = source.captured_addresses();
    assert!(frames.iter().any(|ip| range(&callee).contains(ip)));
    assert!(
        frames.iter().any(|ip| range(&caller).contains(ip)),
        "the counter callback must retain the generated caller below its callee"
    );
}
