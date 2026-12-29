use super::*;
use crate::x86_64::compiler::OptimizingProvider;
use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};

struct FailingProvider {
    native: OptimizingProvider,
    panic: bool,
}
impl CompileProvider for FailingProvider {
    fn compatibility(&self) -> Compatibility {
        self.native.compatibility()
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
        _captured: &CapturedRequest,
        _tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        assert!(!self.panic, "test compiler panic");
        Err(TranslationError("test compiler failure".into()))
    }
}

#[test]
fn compile_failures_report_guest_entry_and_execution_mode() {
    const ENTRY: u64 = PAGE_SIZE + 0x40;
    // Unconditional returns end native capture before the injected compiler failure.
    // Thumb includes a NOP halfword because capture reads four bytes per instruction.
    for (mode, instruction, label) in [
        (ExecutionMode::A64, 0xd65f03c0u32, "A64"),
        (ExecutionMode::Arm, 0xe12fff1e, "A32 ARM"),
        (ExecutionMode::Thumb, 0xbf004770, "A32 Thumb"),
    ] {
        for panic in [false, true] {
            let mut memory =
                GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
            memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
            memory.write(ENTRY, &instruction.to_le_bytes()).unwrap();
            let engine = CpuEngine::new(
                Arc::new(memory),
                Arc::new(FailingProvider {
                    native: Default::default(),
                    panic,
                }),
                ProcessArchitecture::running(mode),
                CpuOptions {
                    workers: 0,
                    ..Default::default()
                },
            );
            let mut context =
                ExecutionContext::with_control(Default::default(), Default::default());
            context.state.pc = ENTRY;
            context.state.mode = mode;
            let exit = engine.run_until_interrupt_with_memory_and_system_source(
                &mut context,
                &*engine.memory,
                &SystemRegisters::default(),
            );
            let ExecutionExit::Compile(error) = exit else {
                panic!("expected compile failure for {mode:?}, got {exit:?}");
            };
            let cause = if panic {
                "compiler panicked before publication"
            } else {
                "test compiler failure"
            };
            assert_eq!(
                error.to_string(),
                format!("guest compilation at PC 0x{ENTRY:016x} ({label}): {cause}")
            );
            assert_eq!(context.state.pc, ENTRY);
            assert_eq!(engine.cached_count(), 0);
        }
    }
}
