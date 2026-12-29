//! Bounded observation of the real linked provider and native execution path.
use super::*;
use crate::dispatch::lifecycle::{
    CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture,
};
use crate::x86_64::compiler::tests_helpers::native_memory::{self, NativeMemory};
use jinnxd_memory::{GuestBacking, GuestMemoryError, MemoryTracker, NativeMemoryView};
use std::sync::Mutex;

struct Memory(Arc<NativeMemory>);
impl GuestMemory for Memory {
    fn native_view(&self) -> Option<NativeMemoryView> {
        self.0.native_view()
    }
    fn read(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
        self.0.read(address, bytes)
    }
    fn write(&self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
        self.0.write(address, bytes)
    }
    fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
        self.0.fetch_word(address)
    }
}
struct Observer {
    inner: OptimizingProvider,
    units: Mutex<usize>,
}
impl CompileProvider for Observer {
    fn compatibility(&self) -> Compatibility {
        self.inner.compatibility()
    }
    fn capture(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        limit: u32,
    ) -> Result<CapturedRequest, CaptureError> {
        self.inner.capture(memory, entry, mode, limit)
    }
    fn capture_for_tier(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        limit: u32,
        tier: CompilationTier,
    ) -> Result<CapturedRequest, CaptureError> {
        self.inner
            .capture_for_tier(memory, entry, mode, limit, tier)
    }
    fn compile(
        &self,
        captured: &CapturedRequest,
        tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        let compiled = self.inner.compile(captured, tier)?;
        *self.units.lock().unwrap() += 1;
        Ok(compiled)
    }
}

#[test]
fn ordinary_memory_accesses_execute_directly_in_the_linked_body() {
    let backing = GuestBacking::new(0x3000).unwrap();
    for (i, word) in [0xb9000041u32, 0xb9400040, 0xd4000001]
        .into_iter()
        .enumerate()
    {
        backing.write(i as u64 * 4, &word.to_le_bytes()).unwrap();
    }
    backing.write(0x1000, &[0x5a; 8]).unwrap();
    let mut space = native_memory::space(backing.clone(), 0x10000).unwrap();
    space.map(0x1000, 0, 0x3000).unwrap();
    let tracker = MemoryTracker::new(0, 0x10000).unwrap();
    tracker.notify_map(0x1000, 0x3000).unwrap();
    let memory = Arc::new(Memory(Arc::new(
        // SAFETY: this fixture retains the owner without replacing its storage;
        // mapping transitions use the registration until all native views retire.
        unsafe { NativeMemory::register(tracker, Arc::new(Mutex::new(space))) }.unwrap(),
    )));
    let provider = Arc::new(Observer {
        inner: OptimizingProvider::default(),
        units: Mutex::new(0),
    });
    let engine = CpuEngine::new(
        memory.clone(),
        provider.clone(),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            hottest_promotion: false,
            ..Default::default()
        },
    );
    let mut context = ExecutionContext::with_control(
        Default::default(),
        GuestState {
            pc: 0x1000,
            ..Default::default()
        },
    );
    context.state.registers.x[1] = 0x12345678;
    context.state.registers.x[2] = 0x2000;
    let exit = crate::test_support::raw_execution::run_native(
        &engine,
        &mut context,
        &*memory,
        &SystemRegisters::default(),
    );
    assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
    assert_eq!(context.state.registers.x[0], 0x12345678);
    assert_eq!(context.state.pc, 0x100c);
    let mut bytes = [0; 8];
    backing.read(0x1000, &mut bytes).unwrap();
    assert_eq!(&bytes[..4], &0x12345678u32.to_le_bytes());
    assert_eq!(&bytes[4..], &[0x5a; 4]);
    assert_eq!(*provider.units.lock().unwrap(), 1);
}
