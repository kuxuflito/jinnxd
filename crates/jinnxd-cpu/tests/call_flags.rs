//! Call-boundary flag elision arms a process-global proof, so these cases run in
//! their own test binary instead of beside code compiled under the full policy.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]
use jinnxd_cpu as cpu;

use jinnxd_cpu::{
    dispatch::{
        call_flags::{BoundaryPolicy, session},
        lifecycle::*,
        provider::*,
    },
    guest::{ExecutionMode, SystemRegisters},
    x86_64::compiler::OptimizingProvider,
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemory, PAGE_SIZE};
use std::sync::Arc;

#[path = "support/raw_execution.rs"]
mod raw_execution;

/// Compiles every unit at one tier.
struct AtTier {
    compiler: OptimizingProvider,
    tier: CompilationTier,
}
impl CompileProvider for AtTier {
    fn compatibility(&self) -> Compatibility {
        self.compiler.compatibility()
    }
    fn capture_for_tier(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        budget: u32,
        _tier: CompilationTier,
    ) -> Result<CapturedRequest, CaptureError> {
        self.compiler
            .capture_for_tier(memory, entry, mode, budget, self.tier)
    }
    fn compile(
        &self,
        captured: &CapturedRequest,
        _tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.compiler.compile(captured, self.tier)
    }
}

#[test]
fn elided_flags_preserve_the_return_snapshot() {
    // Caller: MOV X19,#0x13; MOV X20,#0x14; MOV X21,#0x15; MOV X0,#1;
    // BL callee; ADD X0,X19,X20; ADD X0,X0,X21; BRK #0.
    // Callee: CMP X0,#1; MOV X1,#7; RET.
    // No return site reads NZCV, so the proof elides the callee's return flags.
    // The return snapshot must not keep the NZCV operand once emission drops
    // the NZCV home; otherwise every later home takes its neighbour's value.
    // The rtld symbol lookup of The Legend of Zelda: Tears of the Kingdom
    // (nnrtld 0x6bc) returns through this shape.
    let words = [
        0xd2800273, 0xd2800294, 0xd28002b5, 0xd2800020, 0x94000004, 0x8b140260, 0x8b150000,
        0xd4200000, 0xf100041f, 0xd28000e1, 0xd65f03c0,
    ];
    let mut memory =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    let bytes: Vec<_> = words
        .iter()
        .flat_map(|word: &u32| word.to_le_bytes())
        .collect();
    memory.write(PAGE_SIZE, &bytes).unwrap();
    let memory = Arc::new(memory);

    session().configure(true);
    session().register_text_range(PAGE_SIZE, PAGE_SIZE);
    let startup = session().prepare_startup(memory.as_ref(), (PAGE_SIZE, PAGE_SIZE), None, 1);
    assert!(startup.violations.is_empty());
    assert_eq!(session().boundary_policy(), BoundaryPolicy::Elide);
    assert!(!session().must_sync_return(PAGE_SIZE + 0x14));

    for tier in [CompilationTier::Baseline, CompilationTier::Optimized] {
        let engine = CpuEngine::new(
            memory.clone(),
            Arc::new(AtTier {
                compiler: OptimizingProvider::default(),
                tier,
            }),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        );
        let mut context = ExecutionContext::with_control(Default::default(), Default::default());
        context.state.pc = PAGE_SIZE;
        context.state.registers.sp = 0x8000;
        let exit = raw_execution::run_native(
            &engine,
            &mut context,
            memory.as_ref(),
            &SystemRegisters::default(),
        );
        assert!(matches!(exit, ExecutionExit::Event(_)), "{tier:?}/{exit:?}");
        let registers = &context.state.registers;
        assert_eq!(
            (
                registers.x[0],
                registers.x[1],
                registers.x[19],
                registers.x[20],
                registers.x[21]
            ),
            (0x3c, 7, 0x13, 0x14, 0x15),
            "{tier:?}"
        );
        assert_eq!(registers.sp, 0x8000, "{tier:?}");
        engine.shutdown();
    }
}
