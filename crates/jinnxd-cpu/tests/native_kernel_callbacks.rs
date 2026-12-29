use jinnxd_cpu::{
    dispatch::lifecycle::{
        CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture,
    },
    guest::{
        GuestEvent, NativeCallbackResult, NativeEventHandler, NativeKernelCallbacks,
        SystemRegisters,
    },
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
use std::{
    cell::UnsafeCell,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread::ThreadId,
};

struct Handler {
    context: usize,
    owner: ThreadId,
    observed: Mutex<Vec<(u32, u64, u64, u64)>>,
    synchronized: AtomicUsize,
}
impl NativeEventHandler for Handler {
    fn handle_guest_event(&self, event: GuestEvent) -> NativeCallbackResult {
        assert_eq!(std::thread::current().id(), self.owner);
        let GuestEvent::SupervisorCall { immediate, .. } = event else {
            panic!("unexpected event {event:?}")
        };
        // SAFETY: Only the owning native thread invokes this capability; the stable context is
        // live and no architectural borrow spans the callback.
        let observed = unsafe {
            let context = &mut *(self.context as *mut ExecutionContext);
            let observed = (
                immediate,
                context.state.registers.x[0],
                context.state.registers.x[21],
                context.state.registers.x[1],
            );
            assert!(context.state.registers.packed_mode());
            if immediate == 1 {
                assert_eq!(context.state.pstate(), 0x6000_0000);
                context
                    .state
                    .registers
                    .set_nzcv(jinnxd_cpu::a64::Nzcv::from_bits(0));
                context.state.registers.x[0] = 40;
                context.state.registers.x[21] = 17;
            } else {
                assert_eq!(context.state.pstate(), 0);
                assert_eq!(context.state.registers.x[2], 0);
                context.state.registers.x[0] = 99;
            }
            observed
        };
        self.observed.lock().unwrap().push(observed);
        if immediate == 1 {
            NativeCallbackResult::Continue
        } else {
            NativeCallbackResult::Stop
        }
    }
    fn synchronize(&self) -> NativeCallbackResult {
        assert_eq!(std::thread::current().id(), self.owner);
        self.synchronized.fetch_add(1, Ordering::Relaxed);
        NativeCallbackResult::Continue
    }
}

#[test]
fn generated_svc_publishes_and_reloads_same_context() {
    let backing = GuestBacking::new(PAGE_SIZE as usize).unwrap();
    // MOV X21,#7; ADD X0,X0,#1; SUBS X2,X0,#1; SVC #1;
    // ADD X0,X0,#2; ADD X1,X21,#1; MRS X2,NZCV; SVC #2.
    for (index, word) in [
        0xd28000f5u32,
        0x91000400,
        0xf1000402,
        0xd4000021,
        0x91000800,
        0x910006a1,
        0xd53b4202,
        0xd4000041,
    ]
    .into_iter()
    .enumerate()
    {
        backing
            .write(index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    let mut memory = GuestAddressSpace::new(backing, 32).unwrap();
    memory.map(0, 0, PAGE_SIZE).unwrap();
    let memory = Arc::new(memory);
    let engine = CpuEngine::new(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let context = UnsafeCell::new(ExecutionContext::with_control(
        Default::default(),
        Default::default(),
    ));
    let handler = Handler {
        context: context.get() as usize,
        owner: std::thread::current().id(),
        observed: Mutex::new(Vec::new()),
        synchronized: AtomicUsize::new(0),
    };
    let callbacks = NativeKernelCallbacks::new(&handler);
    // SAFETY: The fixture retains its stable cell and memory/callback owners, exclusively on
    // this native thread through every frame.
    let exit = unsafe {
        engine.run_until_interrupt_raw_with_memory_and_system_source(
            context.get(),
            &*memory,
            &SystemRegisters::default(),
            &callbacks,
        )
    };
    engine.shutdown();
    assert!(matches!(exit, ExecutionExit::Stopped), "{exit:?}");
    assert!(!callbacks.panicked());
    assert_eq!(
        *handler.observed.lock().unwrap(),
        [(1, 1, 7, 0), (2, 42, 17, 18)]
    );
    assert_eq!(handler.synchronized.load(Ordering::Relaxed), 0);
    let context = context.into_inner();
    assert_eq!(context.state.registers.x[0], 99);
    assert!(context.state.registers.packed_mode());
    assert_eq!(context.state.pstate(), 0);
}

struct CacheHandler {
    context: usize,
    observed: Mutex<Vec<(u64, u64, u64)>>,
}
impl NativeEventHandler for CacheHandler {
    fn handle_guest_event(&self, event: GuestEvent) -> NativeCallbackResult {
        match event {
            GuestEvent::InvalidateCacheLine { address } => {
                // This is the native owner's last stored context, not a full
                // publication boundary for cache maintenance.
                // SAFETY: Only the owning native thread invokes this capability; the stable
                // context is live and no architectural borrow spans the callback.
                let (x0, sp) = unsafe {
                    let state = &(&*(self.context as *const ExecutionContext)).state;
                    (state.registers.x[0], state.registers.sp)
                };
                self.observed.lock().unwrap().push((address, x0, sp));
                NativeCallbackResult::Continue
            }
            GuestEvent::SupervisorCall { .. } => NativeCallbackResult::Stop,
            other => panic!("unexpected event {other:?}"),
        }
    }
    fn synchronize(&self) -> NativeCallbackResult {
        NativeCallbackResult::Continue
    }
}

#[test]
fn generated_ic_uses_allocations_without_publishing_context() {
    let backing = GuestBacking::new(PAGE_SIZE as usize).unwrap();
    // MOV X0,#0x123; IC IVAU,X0; ADD SP,X0,#4; IC IVAU,SP;
    // ADD X1,X0,#1; SVC #2.
    for (index, word) in [
        0xd2802460u32,
        0xd50b7520,
        0x9100101f,
        0xd50b753f,
        0x91000401,
        0xd4000041,
    ]
    .into_iter()
    .enumerate()
    {
        backing
            .write(index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    let mut memory = GuestAddressSpace::new(backing, 32).unwrap();
    memory.map(0, 0, PAGE_SIZE).unwrap();
    let memory = Arc::new(memory);
    let engine = CpuEngine::new(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let mut initial = ExecutionContext::with_control(Default::default(), Default::default());
    initial.state.registers.x[0] = 3;
    initial.state.registers.sp = 0x100;
    let context = UnsafeCell::new(initial);
    let handler = CacheHandler {
        context: context.get() as usize,
        observed: Mutex::new(Vec::new()),
    };
    let callbacks = NativeKernelCallbacks::new(&handler);
    // SAFETY: The fixture retains its stable cell and memory/callback owners, exclusively on
    // this native thread through every frame.
    let exit = unsafe {
        engine.run_until_interrupt_raw_with_memory_and_system_source(
            context.get(),
            &*memory,
            &SystemRegisters::default(),
            &callbacks,
        )
    };
    engine.shutdown();
    assert!(matches!(exit, ExecutionExit::Stopped), "{exit:?}");
    assert!(!callbacks.panicked());
    assert_eq!(
        *handler.observed.lock().unwrap(),
        [(0x123, 3, 0x100), (0x127, 3, 0x100)]
    );
    let context = context.into_inner();
    assert_eq!(context.state.registers.x[0], 0x123);
    assert_eq!(context.state.registers.x[1], 0x124);
    assert_eq!(context.state.registers.sp, 0x127);
}

struct SnapshotMemory {
    inner: GuestAddressSpace,
    context: AtomicUsize,
    observed: Mutex<Vec<u32>>,
}
impl jinnxd_memory::GuestMemory for SnapshotMemory {
    fn fetch_word(&self, address: u64) -> Result<u32, jinnxd_memory::GuestMemoryError> {
        jinnxd_memory::GuestMemory::fetch_word(&self.inner, address)
    }
    fn read(&self, address: u64, output: &mut [u8]) -> Result<(), jinnxd_memory::GuestMemoryError> {
        if address == 0x100 {
            let pointer = self.context.load(Ordering::Acquire) as *mut ExecutionContext;
            // SAFETY: The native owner synchronously entered this helper with its stable
            // context live; no architectural borrow spans the callback.
            let mut view = unsafe { (*pointer).architectural_state() };
            self.observed.lock().unwrap().push(view.pstate());
            view.registers.set_nzcv(jinnxd_cpu::a64::Nzcv {
                negative: true,
                overflow: true,
                ..Default::default()
            });
            // SAFETY: The native owner synchronously entered this helper with its stable
            // context live; no architectural borrow spans the callback.
            unsafe { (*pointer).set_architectural_state(view) };
        }
        jinnxd_memory::GuestMemory::read(&self.inner, address, output)
    }
    fn write(&self, address: u64, input: &[u8]) -> Result<(), jinnxd_memory::GuestMemoryError> {
        jinnxd_memory::GuestMemory::write(&self.inner, address, input)
    }
}
struct StopHandler;
impl NativeEventHandler for StopHandler {
    fn handle_guest_event(&self, event: GuestEvent) -> NativeCallbackResult {
        assert!(matches!(event, GuestEvent::SupervisorCall { .. }));
        NativeCallbackResult::Stop
    }
    fn synchronize(&self) -> NativeCallbackResult {
        NativeCallbackResult::Continue
    }
}
#[test]
fn helper_flags_decode_and_debug_edits_survive_return() {
    let backing = GuestBacking::new(PAGE_SIZE as usize).unwrap();
    // SUBS X1,X0,#1; LDR X2,[X3]; MRS X4,NZCV; SVC #2.
    for (index, word) in [0xf1000401u32, 0xf9400062, 0xd53b4204, 0xd4000041]
        .into_iter()
        .enumerate()
    {
        backing
            .write(index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    backing.write(0x100, &37u64.to_le_bytes()).unwrap();
    let mut inner = GuestAddressSpace::new(backing, 32).unwrap();
    inner.map(0, 0, PAGE_SIZE).unwrap();
    let memory = Arc::new(SnapshotMemory {
        inner,
        context: AtomicUsize::new(0),
        observed: Mutex::new(Vec::new()),
    });
    let engine = CpuEngine::new(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let mut initial = ExecutionContext::with_control(Default::default(), Default::default());
    initial.state.registers.x[0] = 1;
    initial.state.registers.x[3] = 0x100;
    let context = UnsafeCell::new(initial);
    memory
        .context
        .store(context.get() as usize, Ordering::Release);
    let handler = StopHandler;
    let callbacks = NativeKernelCallbacks::new(&handler);
    // The stable cell has one native owner through every generated frame.
    // SAFETY: The fixture retains its stable cell and memory/callback owners, exclusively on
    // this native thread through every frame.
    let exit = unsafe {
        engine.run_until_interrupt_raw_with_memory_and_system_source(
            context.get(),
            &*memory,
            &SystemRegisters::default(),
            &callbacks,
        )
    };
    engine.shutdown();
    assert!(matches!(exit, ExecutionExit::Stopped), "{exit:?}");
    assert!(!callbacks.panicked());
    assert_eq!(*memory.observed.lock().unwrap(), [0x6000_0000]);
    let context = context.into_inner();
    assert_eq!(context.state.registers.x[2], 37);
    assert_eq!(context.state.registers.x[4], 0x9000_0000);
    assert!(context.state.registers.packed_mode());
    assert_eq!(context.state.pstate(), 0x9000_0000);
    assert_eq!(context.architectural_state().pstate(), 0x9000_0000);
}
