use super::*;
use crate::dispatch::common::SystemInputs;
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
use std::sync::atomic::AtomicUsize;
#[path = "../../../tests/support/lifecycle.rs"]
mod fixtures;
use crate::guest::{GuestEvent, SystemRegisterSource};
use fixtures::*;
use jinnxd_memory::GuestMemoryError;
use std::{
    cell::{Cell, RefCell},
    sync::{RwLock, RwLockReadGuard, Weak, atomic::AtomicBool},
    thread::ThreadId,
};

struct MemoryOwner {
    space: RwLock<GuestAddressSpace>,
    foreground: ThreadId,
    view_held: AtomicBool,
    reentries: AtomicUsize,
    background_gate: Option<Arc<Gate>>,
}
impl MemoryOwner {
    fn new(words: &[u32], background_gate: Option<Arc<Gate>>) -> Arc<Self> {
        Arc::new(Self {
            space: RwLock::new(Arc::try_unwrap(memory(words)).ok().unwrap()),
            foreground: std::thread::current().id(),
            view_held: AtomicBool::new(false),
            reentries: AtomicUsize::new(0),
            background_gate,
        })
    }
    fn view(&self) -> View<'_> {
        assert!(!self.view_held.swap(true, Ordering::SeqCst));
        View {
            owner: self,
            space: self.space.read().unwrap(),
            reads: Cell::new(0),
            writes: Cell::new(0),
            invalidate: RefCell::new(None),
        }
    }
    fn owned<T>(
        &self,
        access: impl FnOnce(&GuestAddressSpace) -> Result<T, GuestMemoryError>,
    ) -> Result<T, GuestMemoryError> {
        if std::thread::current().id() == self.foreground {
            if self.view_held.load(Ordering::SeqCst) {
                // Fail instead of blocking on a nested read behind a waiting writer.
                self.reentries.fetch_add(1, Ordering::SeqCst);
                return Err(GuestMemoryError::UnsupportedAccess);
            }
        } else if let Some(gate) = &self.background_gate {
            gate.enter();
        }
        access(&self.space.read().unwrap())
    }
}
impl GuestMemory for MemoryOwner {
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
        self.owned(|space| space.fetch_word(address))
    }
    fn fetch_halfword(&self, address: u64) -> Result<u16, GuestMemoryError> {
        self.owned(|space| space.fetch_halfword(address))
    }
    fn read(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
        self.owned(|space| space.read(address, bytes))
    }
    fn write(&self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
        self.owned(|space| space.write(address, bytes))
    }
}
struct View<'a> {
    owner: &'a MemoryOwner,
    space: RwLockReadGuard<'a, GuestAddressSpace>,
    reads: Cell<usize>,
    writes: Cell<usize>,
    invalidate: RefCell<Option<Weak<CpuEngine>>>,
}
impl View<'_> {
    fn before_fetch(&self) {
        if let Some(engine) = self
            .invalidate
            .borrow_mut()
            .take()
            .and_then(|engine| engine.upgrade())
        {
            engine.invalidate(PAGE_SIZE, 4);
        }
    }
}
impl GuestMemory for View<'_> {
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
        self.before_fetch();
        self.space.fetch_word(address)
    }
    fn fetch_halfword(&self, address: u64) -> Result<u16, GuestMemoryError> {
        self.before_fetch();
        self.space.fetch_halfword(address)
    }
    fn read(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
        self.reads.set(self.reads.get() + 1);
        self.space.read(address, bytes)
    }
    fn write(&self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
        self.writes.set(self.writes.get() + 1);
        self.space.write(address, bytes)
    }
}
impl Drop for View<'_> {
    fn drop(&mut self) {
        self.owner.view_held.store(false, Ordering::SeqCst);
    }
}

#[test]
fn foreground_capture_and_transfers_use_the_borrowed_owner() {
    // STR W1,[X2]; LDR W0,[X2]; SVC.
    let owner = MemoryOwner::new(&[0xb9000041, 0xb9400040, 0xd4000001], None);
    let engine = CpuEngine::native(
        owner.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    for value in [0x12345678, 0xfedcba98] {
        let view = owner.view();
        let mut context = context();
        context.state.registers.x[1] = value;
        context.state.registers.x[2] = 3 * PAGE_SIZE + 0x200;
        let outcome = engine.run_with_memory(&mut context, &view, 64, SystemRegisters::default());
        assert_eq!(owner.reentries.load(Ordering::SeqCst), 0);
        assert_eq!(outcome.executed, 3);
        assert!(matches!(
            outcome.exit,
            ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
        ));
        assert_eq!(
            (context.state.pc, context.state.registers.x[0]),
            (PAGE_SIZE + 12, value)
        );
        assert_eq!((view.reads.get(), view.writes.get()), (1, 1));
        drop(view);
        assert!(
            owner.space.try_write().is_ok(),
            "the engine retained a borrowed read guard"
        );
    }
    assert_eq!(owner.reentries.load(Ordering::SeqCst), 0);
}

#[test]
fn foreground_successor_capture_uses_the_borrowed_owner() {
    let owner = MemoryOwner::new(&[0x94000002, 0xd4000001, 0x91000400, 0xd4000001], None);
    /// Counts the native compiler's translations.
    #[derive(Default)]
    struct Counting {
        native: crate::x86_64::compiler::OptimizingProvider,
        compilations: AtomicUsize,
    }
    impl CompileProvider for Counting {
        fn compatibility(&self) -> Compatibility {
            self.native.compatibility()
        }
        fn capture(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            maximum: u32,
        ) -> Result<CapturedRequest, CaptureError> {
            self.native.capture(memory, entry, mode, maximum)
        }
        fn capture_for_tier(
            &self,
            memory: &dyn GuestMemory,
            entry: u64,
            mode: ExecutionMode,
            maximum: u32,
            tier: CompilationTier,
        ) -> Result<CapturedRequest, CaptureError> {
            self.native
                .capture_for_tier(memory, entry, mode, maximum, tier)
        }
        fn compile(
            &self,
            captured: &CapturedRequest,
            tier: CompilationTier,
        ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
            self.compilations.fetch_add(1, Ordering::SeqCst);
            self.native.compile(captured, tier)
        }
    }
    let provider = Arc::new(Counting::default());
    let engine = CpuEngine::new(
        owner.clone(),
        provider.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            translate_ahead: true,
            ..Default::default()
        },
    );
    engine.prepare_code_range(PAGE_SIZE, 16).unwrap();
    // BL PAGE_SIZE+8 resolves and captures its callee in the foreground.
    let run = |context: &mut ExecutionContext, view: &View<'_>| {
        let exit = engine.run_until_interrupt_with_memory_and_system_source(
            context,
            view,
            &SystemRegisters::default(),
        );
        assert!(
            matches!(
                exit,
                ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
            ),
            "{exit:?}"
        );
        assert_eq!(
            (context.state.pc, context.state.registers.x[0]),
            (PAGE_SIZE + 16, 1)
        );
    };
    let view = owner.view();
    run(&mut context(), &view);
    assert_eq!(owner.reentries.load(Ordering::SeqCst), 0);
    drop(view);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while engine.cached_count() < 2 {
        assert!(
            std::time::Instant::now() < deadline,
            "borrowed call target did not publish"
        );
        std::thread::yield_now();
    }
    let compiled = provider.compilations.load(Ordering::SeqCst);
    let view = owner.view();
    run(&mut context(), &view);
    assert_eq!(provider.compilations.load(Ordering::SeqCst), compiled);
    assert_eq!(owner.reentries.load(Ordering::SeqCst), 0);
    drop(view);
    engine.shutdown();
}

#[test]
fn borrowed_foreground_runs_during_blocked_background_capture() {
    let gate = Arc::new(Gate::default());
    let owner = MemoryOwner::new(&[0x91000400, 0xd4000001], Some(gate.clone()));
    let engine = CpuEngine::native(
        owner.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 1,
            ..Default::default()
        },
    )
    .unwrap();
    struct Release(Arc<Gate>);
    impl Drop for Release {
        fn drop(&mut self) {
            self.0.release();
        }
    }
    let _release = Release(gate.clone());
    engine.prepare_code_range(PAGE_SIZE, 8).unwrap();
    let view = owner.view();
    let run = || {
        let mut context = context();
        let exit = engine.run_until_interrupt_with_memory_and_system_source(
            &mut context,
            &view,
            &SystemRegisters::default(),
        );
        assert!(matches!(
            exit,
            ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
        ));
        assert_eq!(context.state.registers.x[0], 1);
    };
    // Promotion happens on entry 101; the promotion's owned capture blocks.
    for _ in 0..101 {
        run();
    }
    gate.entered();
    run();
    assert_eq!(owner.reentries.load(Ordering::SeqCst), 0);
    assert!(!gate.state.lock().unwrap().1);
    drop(view);
    assert!(owner.space.try_write().is_ok());
    gate.release();
    engine.shutdown();
    assert!(engine.worker_failures().is_empty());
}

#[test]
fn borrowed_live_entry_keeps_irq_step_and_invalidation_checks() {
    struct Counter(AtomicUsize);
    impl SystemRegisterSource for Counter {
        fn counter(&self) -> u64 {
            self.0.fetch_add(1, Ordering::SeqCst) as u64 + 100
        }
        fn frequency(&self) -> u64 {
            24000000
        }
    }
    let owner = MemoryOwner::new(&[0xd53be020, 0xd53be041, 0xd4000001], None);
    let engine = Arc::new(
        CpuEngine::native(
            owner.clone(),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let counter = Counter(AtomicUsize::new(0));
    let mut context = context();
    let view = owner.view();
    context.control.request_step();
    let interrupt = engine.run_with_inputs(&mut context, &view, 64, SystemInputs::Live(&counter));
    assert_eq!(interrupt.executed, 0);
    assert!(matches!(interrupt.exit, ExecutionExit::Interrupted));
    let step = engine.run_with_inputs(&mut context, &view, 64, SystemInputs::Live(&counter));
    assert_eq!(step.executed, 1);
    assert!(matches!(
        step.exit,
        ExecutionExit::StepComplete { event: None }
    ));
    assert_eq!(
        (context.state.pc, context.state.registers.x[0]),
        (PAGE_SIZE + 4, 100)
    );
    let tail = engine.run_with_inputs(&mut context, &view, 64, SystemInputs::Live(&counter));
    assert_eq!(tail.executed, 2);
    assert!(matches!(
        tail.exit,
        ExecutionExit::Event(GuestEvent::SupervisorCall { .. })
    ));
    assert_eq!(context.state.registers.x[1], 101);
    assert_eq!(counter.0.load(Ordering::SeqCst), 2);
    // An invalidation during the borrowed capture makes the compile capture
    // again before it runs and publishes.
    context.state.pc = PAGE_SIZE;
    engine.invalidate(PAGE_SIZE, 4);
    *view.invalidate.borrow_mut() = Some(Arc::downgrade(&engine));
    let recaptured = engine.run_with_inputs(&mut context, &view, 1, SystemInputs::Live(&counter));
    assert_eq!(recaptured.executed, 1);
    assert!(matches!(recaptured.exit, ExecutionExit::Budget));
    assert_eq!(context.state.registers.x[0], 102);
    assert!(view.invalidate.borrow().is_none());
    assert_eq!(owner.reentries.load(Ordering::SeqCst), 0);
    drop(view);
    assert!(owner.space.try_write().is_ok());
}
