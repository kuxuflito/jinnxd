mod artifact;
use super::{CompiledGraph, Optimization};
use crate::{
    a64::{Branch, Instruction},
    dispatch::provider::{
        CaptureError, CapturedRequest, Compatibility, CompilationTier, CompileProvider,
        ExecutableTranslation, NativeFault, NativeRun, Successor, SuccessorKind, TranslationError,
        TranslationRequest, capture_limit, valid_capture_limit,
    },
    guest::{ExecutionMode, GuestState, SemanticOptions, SystemRegisterSource, SystemRegisters},
};
use jinnxd_memory::GuestMemory;
use std::sync::Arc;

/// Native compiler provider. Unsupported lowering is an explicit compile error;
/// no instruction interpreter is installed as a replacement execution body.
pub struct OptimizingProvider {
    host_entry: Arc<super::fp_mode::chain::Entry>,
    _storage: Arc<crate::x86_64::CodeStorage>,
    options: SemanticOptions,
    /// Polls keep a precise context for the guest debugger.
    debugging: super::Debugging,
    compatibility: Compatibility,
}
/// The production provider uses this host's feature paths. Their selection is
/// part of the compatibility identity, so code persisted on a host with other
/// features is rejected and recompiled.
impl Default for OptimizingProvider {
    fn default() -> Self {
        Self::with_options(SemanticOptions::host())
    }
}
impl CompileProvider for OptimizingProvider {
    fn call_flags_sweep_version(&self) -> Option<u32> {
        let identity = format!(
            "{:?}-cbf{:?}",
            self.compatibility,
            crate::dispatch::call_flags::session().configuration()
        );
        Some(xxhash_rust::xxh3::xxh3_128(identity.as_bytes()) as u32)
    }

    fn prepare_call_flags(&self, memory: &dyn GuestMemory, captured: &CapturedRequest) -> bool {
        self.prepare_call_flags_decoded(memory, &captured.request, &captured.decoded.blocks)
    }
    fn prepare_imported_call_flags(
        &self,
        memory: &dyn GuestMemory,
        request: &TranslationRequest,
    ) -> bool {
        use crate::dispatch::call_flags::{Configuration, session};
        let proof = session();
        if request.mode == ExecutionMode::A64
            && proof.configuration() == Configuration::Unchecked
            && proof.active()
        {
            // An imported unit was never decoded in this session.
            return super::capture::decode_bytes(request, self.options).is_ok_and(|decoded| {
                self.prepare_call_flags_decoded(memory, request, &decoded.blocks)
            });
        }
        self.prepare_call_flags_decoded(memory, request, &[])
    }

    fn debugging(&self) -> bool {
        self.debugging == super::Debugging::On
    }
    fn compatibility(&self) -> Compatibility {
        let proof = crate::dispatch::call_flags::session();
        with_call_flags(
            self.compatibility.clone(),
            proof.configuration(),
            proof.ever_armed(),
        )
    }
    fn capture_for_tier(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        max_instructions: u32,
        tier: CompilationTier,
    ) -> Result<CapturedRequest, CaptureError> {
        if !valid_capture_limit(max_instructions, tier) {
            return Err(CaptureError::InvalidLimit(max_instructions));
        }
        super::capture::capture(
            memory,
            entry,
            mode,
            max_instructions,
            self.options,
            self.compatibility(),
        )
    }
    fn compile_for_store(
        &self,
        memory: &dyn GuestMemory,
        entry: u64,
        mode: ExecutionMode,
        bindings: &crate::dispatch::provider::NativeBindings,
        retire_call_flags: &dyn Fn(),
    ) -> Result<Option<crate::dispatch::provider::StaticUnit>, TranslationError> {
        let CapturedRequest {
            mut request,
            decoded,
        } = super::capture::capture(
            memory,
            entry,
            mode,
            capture_limit(CompilationTier::Optimized),
            self.options,
            self.compatibility(),
        )
        .map_err(|error| TranslationError(format!("static capture failed: {error}")))?;
        let blocks = &decoded.blocks;
        if self.prepare_call_flags_decoded(memory, &request, blocks) {
            retire_call_flags();
        }
        if undefined_in_first_block(blocks, &decoded.exits).is_some() {
            return Ok(None);
        }
        request.compatibility = self.compatibility();
        self.validate(&request, CompilationTier::Optimized)?;
        let encoded = super::graph::EncodedGraph::compile(
            entry,
            mode,
            self.options,
            Optimization::Optimized,
            host_abi(),
            Some(
                request
                    .instruction_count
                    .min(crate::dispatch::provider::MAX_INSTRUCTIONS_PER_FUNCTION),
            ),
            false,
            request.native_memory.clone(),
            Some(bindings.clone()),
            self.debugging,
            blocks,
            super::memory::AccessStrategy::select(),
        )
        .map_err(error)?;
        let mut artifact = artifact::prefix(
            &request,
            CompilationTier::Optimized,
            &graph_successors(mode, blocks),
        );
        let flags = encoded.export_native(
            &super::graph::Source {
                base: request.coverage_start,
                bytes: request.bytes.clone(),
                options: self.options,
            },
            &mut artifact,
        );
        Ok(Some(crate::dispatch::provider::StaticUnit {
            request,
            artifact,
            call_flags: flags,
            exits: decoded.exits,
        }))
    }
    fn compile(
        &self,
        captured: &CapturedRequest,
        tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.compile_native(
            captured,
            tier,
            None,
            crate::dispatch::provider::CompileOrigin::Demand,
        )
        .map(|native| Arc::new(native) as Arc<dyn ExecutableTranslation>)
    }
    fn compile_bound(
        &self,
        captured: &CapturedRequest,
        tier: CompilationTier,
        bindings: &crate::dispatch::provider::NativeBindings,
        origin: crate::dispatch::provider::CompileOrigin,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.compile_native(captured, tier, Some(bindings.clone()), origin)
            .map(|native| Arc::new(native) as Arc<dyn ExecutableTranslation>)
    }
    fn compile_prefix(
        &self,
        request: &TranslationRequest,
        tier: CompilationTier,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.validate(request, tier)?;
        let optimization = match tier {
            CompilationTier::Baseline => Optimization::Baseline,
            CompilationTier::Optimized => Optimization::Optimized,
        };
        let offset = usize::try_from(request.entry - request.coverage_start).map_err(|_| {
            TranslationError("native entry offset exceeds host address space".into())
        })?;
        let word = u32::from_le_bytes(request.bytes[offset..offset + 4].try_into().unwrap());
        let code = CompiledGraph::compile_step(
            request.entry,
            request.mode,
            word,
            self.options,
            optimization,
            host_abi(),
            Some(self.host_entry.clone()),
        )
        .map_err(error)?;
        Ok(Arc::new(Native {
            code,
            request: request.clone(),
            tier,
            successors: vec![],
            step: true,
        }))
    }
    fn import(
        &self,
        request: &TranslationRequest,
        tier: CompilationTier,
        artifact: &[u8],
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.import_artifact(request, tier, artifact)
    }
    fn import_bound(
        &self,
        request: &TranslationRequest,
        tier: CompilationTier,
        artifact: &[u8],
        bindings: &crate::dispatch::provider::NativeBindings,
    ) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
        self.import_artifact_bound(request, tier, artifact, Some(bindings.clone()))
    }
}
impl OptimizingProvider {
    fn prepare_call_flags_decoded(
        &self,
        memory: &dyn GuestMemory,
        request: &TranslationRequest,
        blocks: &[super::graph::decode::GuestBlock],
    ) -> bool {
        use crate::dispatch::call_flags::{Configuration, session};
        if request.mode != ExecutionMode::A64 {
            return false;
        }
        let proof = session();
        match proof.configuration() {
            Configuration::Proven => {
                proof.ensure_covered(memory, request.coverage_start, request.bytes.len() as u64)
            }
            Configuration::Unchecked if proof.active() => {
                proof
                    .check_unit(
                        memory,
                        blocks.iter().flat_map(|block| {
                            block
                                .instructions
                                .iter()
                                .map(|(pc, value)| (*pc, value.word()))
                        }),
                    )
                    .1
            }
            _ => false,
        }
    }

    /// The translation cache format; a cache of another format is not read.
    pub const SCHEMA_VERSION: u32 = 42;

    /// Compiles the capture's decoded graph; a request without one (an import
    /// or a published translation) has nothing to compile.
    fn compile_native(
        &self,
        captured: &CapturedRequest,
        tier: CompilationTier,
        bindings: Option<crate::dispatch::provider::NativeBindings>,
        origin: crate::dispatch::provider::CompileOrigin,
    ) -> Result<Native, TranslationError> {
        let CapturedRequest { request, decoded } = captured;
        self.validate(request, tier)?;
        let optimization = match tier {
            CompilationTier::Baseline => Optimization::Baseline,
            CompilationTier::Optimized => Optimization::Optimized,
        };
        let (guest, exits) = (&decoded.blocks, &decoded.exits);
        if origin == crate::dispatch::provider::CompileOrigin::Startup
            && let Some((address, word)) = undefined_in_first_block(guest, exits)
        {
            return Err(error(crate::x86_64::CompileError::UnsupportedAt {
                address,
                mode: request.mode,
                word,
            }));
        }
        let code = CompiledGraph::compile_linked_decoded_owned(
            request.coverage_start,
            request.entry,
            request.mode,
            request.bytes.clone(),
            self.options,
            optimization,
            request.instruction_count,
            host_abi(),
            false,
            Some(self.host_entry.clone()),
            request.native_memory.clone(),
            bindings,
            self.debugging,
            guest,
        )
        .map_err(error)?;
        Ok(Native {
            code,
            request: request.clone(),
            tier,
            successors: graph_successors(request.mode, guest),
            step: false,
        })
    }
    /// The semantic options are fixed for the provider's life; whether the host has the features
    /// is checked separately at native compilation.
    pub fn with_options(options: SemanticOptions) -> Self {
        Self::with_storage(
            options,
            super::Debugging::Off,
            Arc::new(crate::x86_64::CodeStorage::new()),
        )
        .expect("native chain entry allocation")
    }
    pub(crate) fn with_storage(
        options: SemanticOptions,
        debugging: super::Debugging,
        storage: Arc<crate::x86_64::CodeStorage>,
    ) -> Result<Self, crate::x86_64::CompileError> {
        Ok(Self {
            host_entry: Arc::new(super::fp_mode::chain::Entry::new_in(host_abi(), &storage)?),
            _storage: storage,
            options,
            debugging,
            compatibility: compiler_compatibility(options, debugging),
        })
    }
    fn validate(
        &self,
        request: &TranslationRequest,
        tier: CompilationTier,
    ) -> Result<(), TranslationError> {
        let width = if request.mode == ExecutionMode::Thumb {
            2
        } else {
            4
        };
        let offset = request.entry.checked_sub(request.coverage_start);
        if request.compatibility != self.compatibility()
            || !valid_capture_limit(request.instruction_count, tier)
            || !request.entry.is_multiple_of(width)
            || !request.coverage_start.is_multiple_of(width)
            || !request.bytes.len().is_multiple_of(width as usize)
            || offset
                .and_then(|offset| offset.checked_add(4))
                .is_none_or(|end| end > request.bytes.len() as u64)
        {
            return Err(TranslationError(
                "native compiler request is incompatible or unsupported".into(),
            ));
        }
        Ok(())
    }
}
fn error(error: super::CompileError) -> TranslationError {
    TranslationError(error.to_string())
}

/// A persistent translation with an undefined opcode anywhere in sorted block zero produces no
/// code, so an uninitialized hook is never mapped. Returns the address and word of that opcode. A
/// not-implemented form before it fails the emission first.
fn undefined_in_first_block(
    guest: &[super::graph::decode::GuestBlock],
    exits: &[u64],
) -> Option<(u64, u32)> {
    let first = guest.first()?;
    if exits.first().is_some_and(|exit| *exit <= first.pc) {
        return None;
    }
    first
        .instructions
        .iter()
        .find(|(_, decoded)| {
            decoded.is_undefined_opcode()
                || matches!(decoded.semantics(), crate::guest::Semantics::NotImplemented)
        })
        .filter(|(_, decoded)| decoded.is_undefined_opcode())
        .map(|(pc, decoded)| (*pc, decoded.word()))
}

fn graph_successors(
    mode: ExecutionMode,
    blocks: &[super::graph::decode::GuestBlock],
) -> Vec<Successor> {
    use crate::guest::{
        Semantics,
        a32::{A32Instruction, flow::Flow},
    };
    let mut result = Vec::new();
    for block in blocks {
        for (pc, value) in &block.instructions {
            let target = if let Some(Instruction::Branch(Branch::Direct { offset, link: true })) =
                value.a64_fast()
            {
                Some(pc.wrapping_add_signed(offset))
            } else if let Semantics::A32(A32Instruction::Flow(Flow::Direct {
                offset,
                link: true,
                exchange: false,
                aligned,
            })) = value.semantics()
            {
                let base =
                    (*pc as u32).wrapping_add(if mode == ExecutionMode::Thumb { 4 } else { 8 });
                let base = if aligned { base & !3 } else { base };
                Some((i64::from(base) + i64::from(offset)) as u64)
            } else {
                None
            };
            if let Some(target) = target {
                result.push(Successor {
                    address: target,
                    kind: SuccessorKind::Callee,
                });
            }
            let call = matches!(
                value.a64_fast(),
                Some(Instruction::Branch(
                    Branch::Direct { link: true, .. } | Branch::Register { link: true, .. }
                ))
            ) || matches!(
                value.semantics(),
                Semantics::A32(A32Instruction::Flow(
                    Flow::Direct { link: true, .. } | Flow::Register { link: true, .. }
                ))
            );
            if call {
                result.push(Successor {
                    address: super::graph::decode::next(*pc, *value),
                    kind: SuccessorKind::Continuation,
                });
            }
        }
        if let Some((pc, value)) = block.instructions.last()
            && value.native_boundary() == crate::guest::NativeBoundary::Continue
            && block.successors.is_empty()
        {
            result.push(Successor {
                address: super::graph::decode::next(*pc, *value),
                kind: SuccessorKind::Continuation,
            });
        }
    }
    result.sort_by_key(|successor| (successor.address, successor.kind as u8));
    result.dedup();
    result
}
struct Native {
    step: bool,
    code: CompiledGraph,
    request: TranslationRequest,
    tier: CompilationTier,
    successors: Vec<Successor>,
}
impl ExecutableTranslation for Native {
    fn call_flags(&self) -> crate::dispatch::call_flags::Emission {
        self.code.call_flags()
    }

    fn native_call_count(&self) -> Option<u32> {
        self.code.native_call_count()
    }
    fn reset_native_call_count(&self) -> bool {
        self.code.reset_native_call_count()
    }
    fn successors(&self) -> &[Successor] {
        &self.successors
    }
    fn fixed_length(&self) -> Option<u32> {
        self.step.then_some(1)
    }

    fn native_entry(&self) -> Option<crate::dispatch::native_entry::NativeEntryCode<'_>> {
        (!self.step).then(|| self.code.native_entry())
    }
    fn execute(
        &self,
        memory: &dyn GuestMemory,
        state: &mut GuestState,
        system: SystemRegisters,
        bound: u32,
    ) -> Result<NativeRun, NativeFault> {
        assert!(
            self.step && bound >= 1,
            "instruction limits require an explicit step entry"
        );
        self.code
            .execute_with_memory_and_system(state, memory, system)
            .map(|run| NativeRun {
                executed: 1,
                event: run.event,
            })
            .map_err(|fault| NativeFault {
                executed: 0,
                fault: fault.fault,
            })
    }
    fn execute_with_system_source(
        &self,
        memory: &dyn GuestMemory,
        state: &mut GuestState,
        system: &dyn SystemRegisterSource,
        bound: u32,
    ) -> Result<NativeRun, NativeFault> {
        assert!(
            self.step && bound >= 1,
            "instruction limits require an explicit step entry"
        );
        self.code
            .execute_with_memory_and_system_source(state, memory, system)
            .map(|run| NativeRun {
                executed: 1,
                event: run.event,
            })
            .map_err(|fault| NativeFault {
                executed: 0,
                fault: fault.fault,
            })
    }
    unsafe fn execute_step_raw(
        &self,
        memory: &dyn GuestMemory,
        control: &crate::dispatch::lifecycle::ExecutionControl,
        system: &dyn SystemRegisterSource,
    ) -> Option<Result<NativeRun, NativeFault>> {
        if !self.step {
            return None;
        }
        // SAFETY: the engine retains this bounded code and admits the raw cell
        // through all memory/system callbacks without an architectural borrow.
        Some(
            unsafe {
                self.code
                    .run_body_raw(control, Some(memory), None, Some(system))
            }
            .map(|run| NativeRun {
                executed: 1,
                event: run.event,
            })
            .map_err(|fault| NativeFault {
                executed: 0,
                fault: fault.fault,
            }),
        )
    }
    fn export(&self) -> Option<Vec<u8>> {
        self.export_artifact()
    }
}

/// The host CPU features translated code is compiled for, one bit each; a
/// cache compiled for other features is not read.
pub fn host_features() -> u64 {
    [
        std::is_x86_feature_detected!("sse2"),
        std::is_x86_feature_detected!("sse4.1"),
        std::is_x86_feature_detected!("avx"),
        std::is_x86_feature_detected!("fma"),
        std::is_x86_feature_detected!("f16c"),
        std::is_x86_feature_detected!("ssse3"),
        std::is_x86_feature_detected!("sse4.2"),
        std::is_x86_feature_detected!("pclmulqdq"),
        super::flags::enabled(),
        std::is_x86_feature_detected!("sse3"),
        std::is_x86_feature_detected!("aes"),
        std::is_x86_feature_detected!("sha"),
        std::is_x86_feature_detected!("gfni"),
        std::is_x86_feature_detected!("avx512f"),
        std::is_x86_feature_detected!("avx512vl"),
    ]
    .into_iter()
    .enumerate()
    .fold(0, |bits, (index, present)| {
        bits | (u64::from(present) << index)
    })
}
fn compiler_compatibility(options: SemanticOptions, debugging: super::Debugging) -> Compatibility {
    use std::mem::{align_of, offset_of};
    let features = host_features();
    let convention = super::call_convention::CONVENTION.identity();
    let stack_guard = super::stack_guard::enabled();
    let layout = [
        size_of::<GuestState>(),
        align_of::<GuestState>(),
        offset_of!(GuestState, registers),
        offset_of!(GuestState, pc),
        offset_of!(GuestState, mode),
        offset_of!(GuestState, exclusive),
        offset_of!(GuestState, a32),
        offset_of!(GuestState, tpidr_el0),
        size_of::<crate::a64::A64State>(),
        align_of::<crate::a64::A64State>(),
        offset_of!(crate::a64::A64State, x),
        offset_of!(crate::a64::A64State, tpidrro_el0),
        offset_of!(crate::a64::A64State, packed_nzcv),
        offset_of!(crate::a64::A64State, packed_mode),
        size_of::<super::native::Context>(),
        offset_of!(super::native::Context, failed),
        super::layout::CODE_BIAS,
    ];
    Compatibility {
        schema: OptimizingProvider::SCHEMA_VERSION,
        host_features: features,
        host_abi: host_platform().into(),
        compiler: format!(
            "jinnxd-x86-chain-{}-cfg-74-fp-boundary-ambient-math-ssa-move-cleanup-edge-pruning-static-store-workers-final-units-integer-forms-pptc-und-address-forms-call-flags-native-kernel-callbacks-mode-flags-stack-probes-range-handler-memory-r1r2r3r4r5r6m3-lse-inline-reg{convention}-poll{}-guard{stack_guard}{}-{layout:?}-{options:?}-debug{}",
            super::link::CHAIN_SCHEMA,
            u8::from(super::call_convention::CONVENTION.poll_stub(host_abi())),
            allocator_suffix(),
            u8::from(debugging == super::Debugging::On)
        ),
    }
}

/// The compiler string's mark of the host's register allocator: Windows optimized units take
/// the general allocator, which caches without the mark did not use for them.
fn allocator_suffix() -> &'static str {
    if cfg!(target_os = "windows") {
        "-win-ion"
    } else {
        ""
    }
}

fn with_call_flags(
    mut compatibility: Compatibility,
    mode: crate::dispatch::call_flags::Configuration,
    armed: bool,
) -> Compatibility {
    compatibility
        .compiler
        .push_str(&format!("-cbf{mode:?}-armed{}", u8::from(armed)));
    compatibility
}

pub(crate) fn cache_target_compatibility(elide: bool, debugger: bool) -> Vec<Compatibility> {
    use crate::dispatch::call_flags::{Configuration, configured_mode};
    let mode = configured_mode(elide);
    let states: &[bool] = match mode {
        Configuration::Off => &[false],
        Configuration::Proven => &[false, true],
        Configuration::Audit | Configuration::Unchecked => &[],
    };
    let debugger = if debugger {
        super::Debugging::On
    } else {
        super::Debugging::Off
    };
    let compatibility = compiler_compatibility(SemanticOptions::host(), debugger);
    states
        .iter()
        .map(|armed| with_call_flags(compatibility.clone(), mode, *armed))
        .collect()
}

/// The host calling convention translated code is compiled for.
pub fn host_platform() -> &'static str {
    if cfg!(target_os = "windows") {
        "windows-x64"
    } else {
        "sysv-x64"
    }
}
fn host_abi() -> crate::x86_64::Abi {
    if cfg!(target_os = "windows") {
        crate::x86_64::Abi::Windows
    } else {
        crate::x86_64::Abi::SystemV
    }
}

#[cfg(test)]
mod successor_tests {
    use super::test_words::*;
    use super::*;
    use crate::dispatch::lifecycle::ProcessArchitecture;

    #[test]
    fn cache_admission_uses_first_block_and_undefined_identity() {
        let provider = OptimizingProvider::default();
        for (mode, entry, words, admitted) in [
            (ExecutionMode::A64, 0x1000, vec![0x91000400, 0], false),
            (ExecutionMode::A64, 0x1004, vec![0, 0x17ffffff], false),
            // Tail-call trimming keeps the detached lower block as an exit, so
            // its undefined opcode is not part of the first ordinary emitted block.
            (
                ExecutionMode::A64,
                0x1010,
                vec![0, 0xd503201f, 0xd503201f, 0xd503201f, 0x17fffffc],
                true,
            ),
            // The allowance is four bytes for A64, ARM and narrow Thumb.
            (
                ExecutionMode::A64,
                0x1008,
                vec![0, 0xd503201f, 0x17fffffe],
                false,
            ),
            (
                ExecutionMode::A64,
                0x100c,
                vec![0, 0xd503201f, 0xd503201f, 0x17fffffd],
                true,
            ),
            (
                ExecutionMode::Arm,
                0x1008,
                vec![0xe120f000, 0xe1a00000, 0xeafffffc],
                false,
            ),
            (
                ExecutionMode::Arm,
                0x100c,
                vec![0xe120f000, 0xe1a00000, 0xe1a00000, 0xeafffffb],
                true,
            ),
            (
                ExecutionMode::Thumb,
                0x1006,
                vec![0xbf00be03, 0xe7fbbf00, 0xbf00bf00],
                false,
            ),
            (
                ExecutionMode::Thumb,
                0x1008,
                vec![0xbf00be03, 0xbf00bf00, 0xbf00e7fa],
                true,
            ),
            (ExecutionMode::A64, 0x1000, vec![0x14000002, 0, 0], true),
            // The exit at 0xffc precedes the undefined-opcode block at 0x1000, so
            // sorted block zero is an exit rather than that ordinary block.
            (
                ExecutionMode::A64,
                0x1004,
                vec![0, 0xb4ffffe0, 0x17fffffd],
                true,
            ),
            (ExecutionMode::A64, 0x1000, vec![0x52c00000], false),
            (ExecutionMode::Arm, 0x1000, vec![0xe120f000], false),
            (ExecutionMode::Thumb, 0x1000, vec![0xbf00be03], false),
            // This recognized MRC raises Undefined when emitted. It decodes as
            // MRC, not as an undefined opcode, so the persistence rule admits it.
            (ExecutionMode::Arm, 0x1000, vec![0xee1d0e50], true),
        ] {
            let bindings = crate::dispatch::provider::NativeBindings::new(
                ProcessArchitecture::running(mode),
                false,
                Arc::new(super::super::link::NativeDispatchStub::new().unwrap()),
            )
            .unwrap();
            let captured = captured_words(&provider, entry, mode, &words, 16);
            for tier in [CompilationTier::Baseline, CompilationTier::Optimized] {
                assert!(
                    provider
                        .compile_bound(
                            &captured,
                            tier,
                            &bindings,
                            crate::dispatch::provider::CompileOrigin::Demand
                        )
                        .is_ok(),
                    "ordinary {mode:?}/{entry:#x}/{tier:?}"
                );
                let result = provider.compile_bound(
                    &captured,
                    tier,
                    &bindings,
                    crate::dispatch::provider::CompileOrigin::Startup,
                );
                assert_eq!(
                    result.is_ok(),
                    admitted,
                    "persistent {mode:?}/{entry:#x}/{tier:?}"
                );
            }
        }
    }

    #[test]
    fn a_tail_call_target_holding_a_not_implemented_form_is_an_exit() {
        // B 0x1040; at 0x1040 an MRS of a system register the emitter does not
        // implement, then RET. Tail-call trimming makes the far target an exit,
        // so only block 0x1000 is emitted.
        let provider = OptimizingProvider::default();
        let mut words = [0; 18];
        words[0] = 0x14000010;
        words[16] = 0xd53bd080;
        words[17] = 0xd65f03c0;
        let captured = captured_words(&provider, 0x1000, ExecutionMode::A64, &words, 500);
        let starts: Vec<_> = captured
            .decoded
            .blocks
            .iter()
            .map(|block| block.pc)
            .collect();
        assert_eq!(starts, [0x1000]);
        assert_eq!(captured.decoded.exits, [0x1040]);
        for tier in [CompilationTier::Baseline, CompilationTier::Optimized] {
            assert!(provider.compile(&captured, tier).is_ok(), "{tier:?}");
        }
    }

    #[test]
    fn a_thumb_branch_has_a_next_block_only_inside_an_it_block() {
        // B 0x1008; NOP; NOP; NOP; 0x1008: BX LR. No next block is decoded
        // after an unconditional branch, so the target is not contiguous with
        // the entry and tail-call trimming makes it an exit.
        let provider = OptimizingProvider::default();
        let starts = |words: &[u32]| -> Vec<u64> {
            captured_words(&provider, 0x1000, ExecutionMode::Thumb, words, 500)
                .decoded
                .blocks
                .iter()
                .map(|block| block.pc)
                .collect()
        };
        assert_eq!(starts(&[0xbf00e002, 0xbf00bf00, 0xbf004770]), [0x1000]);
        // IT EQ; B 0x1008; NOP; NOP; 0x1008: BX LR. The skipped branch
        // continues at the next instruction.
        assert_eq!(
            starts(&[0xe001bf08, 0xbf00bf00, 0xbf004770]),
            [0x1000, 0x1004, 0x1008]
        );
    }

    #[test]
    fn native_import_restores_successors() {
        let provider = OptimizingProvider::default();
        let captured = captured_words(&provider, 0x1000, ExecutionMode::A64, &CALL_ADD_RETURN, 3);
        let expected = [
            Successor {
                address: 0x1004,
                kind: SuccessorKind::Continuation,
            },
            Successor {
                address: 0x2000,
                kind: SuccessorKind::Callee,
            },
        ];
        for tier in [CompilationTier::Baseline, CompilationTier::Optimized] {
            let code = provider.compile(&captured, tier).unwrap();
            assert_eq!(code.successors(), expected);
            let artifact = code.export().unwrap();
            let imported = provider.import(&captured.request, tier, &artifact).unwrap();
            assert_eq!(imported.successors(), expected);
        }
    }
}

/// Requests built from words, shared by this module's tests.
#[cfg(test)]
mod test_words {
    use super::*;

    /// BL 0x2000; ADD X0, X0, #1; RET.
    pub(super) const CALL_ADD_RETURN: [u32; 3] = [0x94000400, 0x91000400, 0xd65f03c0];

    /// `words` at 0x1000 decoded as a capture of them would be.
    pub(super) fn captured_words(
        provider: &OptimizingProvider,
        entry: u64,
        mode: ExecutionMode,
        words: &[u32],
        instruction_count: u32,
    ) -> CapturedRequest {
        let request = TranslationRequest {
            entry,
            coverage_start: 0x1000,
            mode,
            bytes: words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
                .into(),
            instruction_count,
            compatibility: provider.compatibility(),
            native_memory: None,
        };
        let decoded = super::super::capture::decode_bytes(&request, provider.options).unwrap();
        CapturedRequest { request, decoded }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod debugging_tests {
    use super::*;
    use crate::dispatch::lifecycle::ProcessArchitecture;

    /// Debugger polls in an optimized System V A64 unit keep their precise
    /// publication ahead of the register-passing poll stub.
    #[test]
    fn debugging_provider_compiles_optimized_polls() {
        let provider = OptimizingProvider::with_storage(
            SemanticOptions::host(),
            super::super::Debugging::On,
            Arc::new(crate::x86_64::CodeStorage::new()),
        )
        .unwrap();
        let bindings = crate::dispatch::provider::NativeBindings::new(
            ProcessArchitecture::Aarch64,
            false,
            Arc::new(super::super::link::NativeDispatchStub::new().unwrap()),
        )
        .unwrap();
        // SUBS X1, X1, #1; B.NE 0x1000; SVC #0.
        let captured = super::test_words::captured_words(
            &provider,
            0x1000,
            ExecutionMode::A64,
            &[0xf1000421, 0x54ffffe1, 0xd4000001],
            3,
        );
        provider
            .compile_bound(
                &captured,
                CompilationTier::Optimized,
                &bindings,
                crate::dispatch::provider::CompileOrigin::Demand,
            )
            .unwrap();
    }
}

#[cfg(all(test, target_os = "linux"))]
mod owner_tests {
    use super::*;
    use crate::x86_64::compiler::{graph::CompiledGraph, link::NativeDispatchStub};

    #[test]
    fn chain_entries_share_owners_and_release_executable_mappings() {
        crate::test_support::in_child_process(
            module_path!(),
            "chain_entries_share_owners_and_release_executable_mappings",
            &[],
            || {
                let maps = || {
                    std::fs::read_to_string("/proc/self/maps")
                        .unwrap()
                        .lines()
                        .filter(|line| line.split_whitespace().nth(1).unwrap().contains('x'))
                        .map(str::to_owned)
                        .collect::<Vec<_>>()
                };
                let before = maps();
                let storage = Arc::new(crate::x86_64::CodeStorage::test_small());
                let provider = OptimizingProvider::with_storage(
                    SemanticOptions::host(),
                    super::super::Debugging::Off,
                    storage.clone(),
                )
                .unwrap();
                let inventory = Arc::downgrade(&storage);
                drop(storage);
                let weak = Arc::downgrade(&provider.host_entry);
                let bytes: Arc<[u8]> = 0x91000400u32.to_le_bytes().into(); // add x0, x0, #1
                let graph = CompiledGraph::compile_linked_owned(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    bytes.clone(),
                    provider.options,
                    Optimization::Baseline,
                    1,
                    host_abi(),
                    false,
                    Some(provider.host_entry.clone()),
                    None,
                )
                .unwrap();
                // Force an unrelated second region, then release its interval. The live
                // provider inventory owns it until provider drop; retained graph/Entry
                // owners must keep only their required region, including lazy publication.
                let unrelated = provider._storage.publish(&vec![0xc3; 64 * 1024]).unwrap();
                let unrelated_address = unrelated.ptr(dynasmrt::AssemblyOffset(0)) as usize;
                let contains = |address: usize| {
                    std::fs::read_to_string("/proc/self/maps")
                        .unwrap()
                        .lines()
                        .any(|line| {
                            let (start, end) = line
                                .split_whitespace()
                                .next()
                                .unwrap()
                                .split_once('-')
                                .unwrap();
                            (usize::from_str_radix(start, 16).unwrap()
                                ..usize::from_str_radix(end, 16).unwrap())
                                .contains(&address)
                        })
                };
                drop(unrelated);
                assert!(contains(unrelated_address));
                drop(provider);
                assert!(inventory.upgrade().is_none());
                assert!(!contains(unrelated_address));
                assert!(weak.upgrade().is_some());
                let mut state = GuestState {
                    pc: 0x1000,
                    mode: ExecutionMode::A64,
                    ..GuestState::default()
                };
                graph.execute(&mut state).unwrap();
                assert_eq!(state.registers.x[0], 1);
                assert_eq!(state.pc, 0x1004);
                drop(graph);
                assert!(weak.upgrade().is_none());
                assert_eq!(maps(), before);
                let dispatcher = NativeDispatchStub::new().unwrap();
                assert_ne!(maps(), before);
                drop(dispatcher);
                assert_eq!(maps(), before);
            },
        );
    }
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
mod native_text_probe;
