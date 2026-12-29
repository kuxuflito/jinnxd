use super::cpu::{
    dispatch::{
        lifecycle::{CpuEngine, CpuOptions, ExecutionContext, ProcessArchitecture},
        provider::*,
    },
    guest::{ExecutionMode, GuestState},
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::{GuestAddressSpace, GuestMemory, PAGE_SIZE};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
#[derive(Default)]
pub struct Observe {
    pub compiler: OptimizingProvider,
    pub compilations: AtomicUsize,
    pub captures: AtomicUsize,
    pub imports: AtomicUsize,
}
impl CompileProvider for Observe {
    fn compatibility(&self) -> Compatibility {
        self.compiler.compatibility()
    }
    fn capture(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        budget: u32,
    ) -> Result<CapturedRequest, CaptureError> {
        self.captures.fetch_add(1, Ordering::Relaxed);
        self.compiler.capture(memory, entry, mode, budget)
    }
    fn capture_for_tier(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        budget: u32,
        tier: CompilationTier,
    ) -> Result<CapturedRequest, CaptureError> {
        self.captures.fetch_add(1, Ordering::Relaxed);
        self.compiler
            .capture_for_tier(memory, entry, mode, budget, tier)
    }
    fn compile(
        &self,
        captured: &CapturedRequest,
        tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.compilations.fetch_add(1, Ordering::Relaxed);
        self.compiler.compile(captured, tier)
    }
    fn compile_prefix(
        &self,
        request: &TranslationRequest,
        tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.compilations.fetch_add(1, Ordering::Relaxed);
        self.compiler.compile_prefix(request, tier)
    }
    fn import(
        &self,
        request: &TranslationRequest,
        tier: CompilationTier,
        bytes: &[u8],
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.imports.fetch_add(1, Ordering::Relaxed);
        self.compiler.import(request, tier, bytes)
    }
}
pub fn context() -> ExecutionContext {
    let mut state = GuestState {
        pc: PAGE_SIZE,
        ..Default::default()
    };
    state.registers.x[30] = PAGE_SIZE;
    ExecutionContext::with_control(Default::default(), state)
}
pub fn engine(memory: Arc<GuestAddressSpace>, provider: Arc<Observe>) -> CpuEngine {
    engine_for(memory, provider, ProcessArchitecture::Aarch64)
}
pub fn engine_for(
    memory: Arc<GuestAddressSpace>,
    provider: Arc<Observe>,
    architecture: ProcessArchitecture,
) -> CpuEngine {
    CpuEngine::new(
        memory,
        provider,
        architecture,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
}
