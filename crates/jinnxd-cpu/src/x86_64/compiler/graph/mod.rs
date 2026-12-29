mod address;
mod allocation_moves;
mod artifact;
mod baseline;
#[cfg(debug_assertions)]
mod baseline_check;
mod context_homes;
mod context_register;
pub(super) mod decode;
mod emit;
mod equality;
mod frame;
mod hybrid;
mod invocation;
pub use invocation::{GraphFault, GraphRun};
pub(super) mod ir;
mod move_cleanup;
mod nzcv;
mod synchronization;
#[cfg(test)]
pub(super) mod tests_helpers;
#[cfg(test)]
mod tests_stack_probing;
#[cfg(test)]
mod tracking_failure_tests;
mod vector_zero;

use super::super::{Abi, CompileError, ExecutableCode};
use super::{Optimization, unwind};
use crate::guest::{
    ExecutionMode, GuestEvent, GuestState, SemanticOptions, SystemRegisterSource, SystemRegisters,
};
use jinnxd_memory::GuestMemory;
use regalloc2::RegallocOptions;
use std::{cell::RefCell, sync::Arc};

thread_local! {
    // Each compiler thread keeps the allocator's scratch capacity between compilations.
    static ALLOCATION_CONTEXT: RefCell<regalloc2::Ctx> = RefCell::new(regalloc2::Ctx::default());
}

/// A retained native translation and its executable publication metadata.
pub struct CompiledGraph {
    pub(super) host_entry: Arc<super::fp_mode::chain::Entry>,
    _unwind: Vec<unwind::Registration>,
    _memory_landing: Option<jinnxd_memory::NativeCodeRange>,
    code: Arc<ExecutableCode>,
    body_offset: usize,
    fast_offset: usize,
    /// Original native body, before platform unwind data and padding.
    body_len: usize,
    call_counter: Option<Arc<std::sync::atomic::AtomicU32>>,
    entry: u64,
    mode: ExecutionMode,
    abi: Abi,
    events: Vec<GuestEvent>,
    plan: emit::Plan,
    image: super::artifact::NativeImage,
    unwind_saves: Vec<super::frame::Save>,
    source: Option<Source>,
}
pub(super) struct EncodedGraph {
    entry: u64,
    mode: ExecutionMode,
    abi: Abi,
    events: Vec<GuestEvent>,
    plan: emit::Plan,
    image: super::artifact::NativeImage,
}
impl EncodedGraph {
    #[expect(
        clippy::too_many_arguments,
        reason = "encoding consumes guest, platform and native publication policy"
    )]
    pub(super) fn compile(
        entry: u64,
        mode: ExecutionMode,
        options: SemanticOptions,
        optimization: Optimization,
        abi: Abi,
        static_limit: Option<u32>,
        bounded: bool,
        native_memory: Option<jinnxd_memory::NativeMemoryView>,
        bindings: Option<crate::dispatch::provider::NativeBindings>,
        debugging: ir::Debugging,
        guest: &[decode::GuestBlock],
        access: super::memory::AccessStrategy,
    ) -> Result<Self, CompileError> {
        let linked = static_limit.is_some();
        for (pc, decoded) in guest.iter().flat_map(|block| &block.instructions) {
            if !super::native::supported(*decoded, abi) {
                return Err(CompileError::UnsupportedAt {
                    address: *pc,
                    mode,
                    word: decoded.word(),
                });
            }
        }
        super::native::validate_host(
            guest
                .iter()
                .flat_map(|block| block.instructions.iter().map(|(_, decoded)| *decoded)),
            options,
        )?;
        let checked_memory =
            native_memory.is_some() && access == super::memory::AccessStrategy::Checked;
        let retained_memory = native_memory.clone();
        let native_memory = if checked_memory { None } else { native_memory };
        let noticed = bindings.as_ref().map_or_else(Vec::new, |bindings| {
            bindings.noticed_stores(
                guest
                    .iter()
                    .flat_map(|block| block.instructions.iter().map(|(pc, _)| *pc)),
            )
        });
        let ir = ir::Ir::build_policy_memory(
            entry,
            guest,
            optimization,
            linked,
            bounded,
            abi,
            native_memory,
            &noticed,
            ir::PollPublication::select(debugging),
        );
        let mut encoded = Self::compile_ir(
            entry,
            mode,
            optimization,
            abi,
            static_limit,
            bounded,
            bindings,
            ir,
        )?;
        encoded.plan.native_memory = retained_memory;
        encoded.plan.checked_memory = checked_memory;
        Ok(encoded)
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "allocation consumes the same guest and native publication policy"
    )]
    fn compile_ir(
        entry: u64,
        mode: ExecutionMode,
        optimization: Optimization,
        abi: Abi,
        static_limit: Option<u32>,
        bounded: bool,
        bindings: Option<crate::dispatch::provider::NativeBindings>,
        mut ir: ir::Ir,
    ) -> Result<Self, CompileError> {
        let layout = frame::Frame::select(
            &ir,
            abi,
            emit::fast(emit::context_homes(&ir, abi, mode, optimization), abi),
        );
        if layout == frame::Frame::Compact {
            ir.keep_context_in_rdi();
        }
        let mut environment = super::environment(abi);
        if static_limit.is_some()
            && !bounded
            && mode == ExecutionMode::A64
            && optimization == Optimization::Optimized
            && super::call_convention::CONVENTION.enabled(abi)
        {
            let reserved = super::call_convention::CONVENTION.reserved();
            environment.preferred_regs_by_class[0] = environment.preferred_regs_by_class[0]
                .into_iter()
                .filter(|register| reserved & (1 << register.hw_enc()) == 0)
                .collect();
            environment.non_preferred_regs_by_class[0] = environment.non_preferred_regs_by_class[0]
                .into_iter()
                .filter(|register| reserved & (1 << register.hw_enc()) == 0)
                .collect();
        }
        let generate = |output: &regalloc2::Output| {
            #[cfg(debug_assertions)]
            {
                if ir.locals.is_some() {
                    baseline_check::check(&ir, &environment, output)?;
                } else {
                    let mut checker = regalloc2::checker::Checker::new(&ir, &environment);
                    checker.prepare(output);
                    checker.run().map_err(|error| {
                        CompileError::Allocation(format!("allocation checker: {error:?}"))
                    })?;
                }
            }
            emit::generate(
                &ir,
                output,
                abi,
                mode,
                optimization,
                bindings.clone(),
                layout,
            )
        };
        let (image, mut plan) = if optimization == Optimization::Baseline && !bounded {
            generate(&hybrid::run(&ir, &environment)?)?
        } else {
            ALLOCATION_CONTEXT.with(|context| {
                // Allocation and recipe construction invoke no guest or provider
                // callbacks. Release the borrow before publication or execution.
                let mut context = context.borrow_mut();
                let output = regalloc2::run_with_ctx(
                    &ir,
                    &environment,
                    &RegallocOptions {
                        algorithm: regalloc2::Algorithm::Ion,
                        validate_ssa: cfg!(debug_assertions),
                        ..Default::default()
                    },
                    &mut context,
                )
                .map_err(|error| CompileError::Allocation(error.to_string()))?;
                generate(output)
            })?
        };
        plan.static_limit = static_limit.unwrap_or(0);
        Ok(Self {
            entry,
            mode,
            abi,
            events: ir.events,
            plan,
            image,
        })
    }
    fn publish(
        self,
        host_entry: Option<Arc<super::fp_mode::chain::Entry>>,
    ) -> Result<CompiledGraph, CompileError> {
        CompiledGraph::publish(
            self.entry,
            self.mode,
            self.abi,
            self.events,
            self.plan,
            self.image,
            host_entry,
        )
    }
}
#[derive(Clone)]
pub(super) struct Source {
    pub base: u64,
    pub bytes: Arc<[u8]>,
    pub options: SemanticOptions,
}
impl CompiledGraph {
    pub(crate) fn call_flags(&self) -> crate::dispatch::call_flags::Emission {
        self.plan.call_flags
    }

    pub fn compile(
        base: u64,
        entry: u64,
        mode: ExecutionMode,
        bytes: &[u8],
        options: SemanticOptions,
        optimization: Optimization,
    ) -> Result<Self, CompileError> {
        Self::compile_for_abi(
            base,
            entry,
            mode,
            bytes,
            options,
            optimization,
            if cfg!(target_os = "windows") {
                Abi::Windows
            } else {
                Abi::SystemV
            },
        )
    }
    pub(super) fn compile_for_abi(
        base: u64,
        entry: u64,
        mode: ExecutionMode,
        bytes: &[u8],
        options: SemanticOptions,
        optimization: Optimization,
        abi: Abi,
    ) -> Result<Self, CompileError> {
        let guest = decode::discover(base, entry, mode, bytes, options)?;
        EncodedGraph::compile(
            entry,
            mode,
            options,
            optimization,
            abi,
            None,
            true,
            None,
            None,
            ir::Debugging::Off,
            &guest,
            super::memory::AccessStrategy::select(),
        )?
        .publish(None)
    }
    #[cfg(test)]
    pub(super) fn compile_linked(
        base: u64,
        entry: u64,
        mode: ExecutionMode,
        bytes: Arc<[u8]>,
        options: SemanticOptions,
        optimization: Optimization,
        static_limit: u32,
    ) -> Result<Self, CompileError> {
        Self::compile_linked_owned(
            base,
            entry,
            mode,
            bytes,
            options,
            optimization,
            static_limit,
            if cfg!(target_os = "windows") {
                Abi::Windows
            } else {
                Abi::SystemV
            },
            false,
            None,
            None,
        )
    }
    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the test compiler selects guest source, semantic options, optimization and host ABI independently"
    )]
    pub(super) fn compile_linked_for_abi(
        base: u64,
        entry: u64,
        mode: ExecutionMode,
        bytes: Arc<[u8]>,
        options: SemanticOptions,
        optimization: Optimization,
        static_limit: u32,
        abi: Abi,
    ) -> Result<Self, CompileError> {
        Self::compile_linked_owned(
            base,
            entry,
            mode,
            bytes,
            options,
            optimization,
            static_limit,
            abi,
            true,
            None,
            None,
        )
    }
    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "linked compilation combines guest source with bounded execution and native publication owners"
    )]
    pub(super) fn compile_linked_owned(
        base: u64,
        entry: u64,
        mode: ExecutionMode,
        bytes: Arc<[u8]>,
        options: SemanticOptions,
        optimization: Optimization,
        static_limit: u32,
        abi: Abi,
        bounded: bool,
        host_entry: Option<Arc<super::fp_mode::chain::Entry>>,
        native_memory: Option<jinnxd_memory::NativeMemoryView>,
    ) -> Result<Self, CompileError> {
        let guest = decode::discover_linked(
            base,
            entry,
            mode,
            &bytes,
            options,
            static_limit.min(crate::dispatch::provider::MAX_INSTRUCTIONS_PER_FUNCTION),
        )?
        .0;
        Self::compile_linked_decoded_owned(
            base,
            entry,
            mode,
            bytes,
            options,
            optimization,
            static_limit,
            abi,
            bounded,
            host_entry,
            native_memory,
            None,
            ir::Debugging::Off,
            &guest,
        )
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "decoded compilation combines retained guest source, graph policy and native publication owners"
    )]
    pub(super) fn compile_linked_decoded_owned(
        base: u64,
        entry: u64,
        mode: ExecutionMode,
        bytes: Arc<[u8]>,
        options: SemanticOptions,
        optimization: Optimization,
        static_limit: u32,
        abi: Abi,
        bounded: bool,
        host_entry: Option<Arc<super::fp_mode::chain::Entry>>,
        native_memory: Option<jinnxd_memory::NativeMemoryView>,
        bindings: Option<crate::dispatch::provider::NativeBindings>,
        debugging: ir::Debugging,
        guest: &[decode::GuestBlock],
    ) -> Result<Self, CompileError> {
        let compile = |access| {
            EncodedGraph::compile(
                entry,
                mode,
                options,
                optimization,
                abi,
                Some(static_limit.min(crate::dispatch::provider::MAX_INSTRUCTIONS_PER_FUNCTION)),
                bounded,
                native_memory.clone(),
                bindings.clone(),
                debugging,
                guest,
                access,
            )?
            .publish(host_entry.clone())
        };
        let mut graph = match compile(super::memory::AccessStrategy::select()) {
            Err(CompileError::NativeLandingUnavailable) => {
                compile(super::memory::AccessStrategy::Checked)?
            }
            result => result?,
        };
        graph.source = Some(Source {
            base,
            bytes,
            options,
        });
        // Production publication has consumed allocation and control-flow state.
        // Diagnostic tests retain it for explicit template inspection.
        #[cfg(not(test))]
        if !bounded {
            graph.plan.blocks = Vec::new();
            graph.plan.successors = Vec::new();
        }
        Ok(graph)
    }
    pub(super) fn compile_step(
        pc: u64,
        mode: ExecutionMode,
        word: u32,
        options: SemanticOptions,
        optimization: Optimization,
        abi: Abi,
        host_entry: Option<Arc<super::fp_mode::chain::Entry>>,
    ) -> Result<Self, CompileError> {
        let decoded = crate::guest::DecodedInstruction::decode_with_options(mode, word, options)
            .map_err(|_| CompileError::UnsupportedAt {
                address: pc,
                mode,
                word,
            })?;
        EncodedGraph::compile(
            pc,
            mode,
            options,
            optimization,
            abi,
            None,
            true,
            None,
            None,
            ir::Debugging::Off,
            &[decode::single(pc, decoded)],
            super::memory::AccessStrategy::select(),
        )?
        .publish(host_entry)
    }
    fn publish(
        entry: u64,
        mode: ExecutionMode,
        abi: Abi,
        events: Vec<GuestEvent>,
        plan: emit::Plan,
        image: super::artifact::NativeImage,
        host_entry: Option<Arc<super::fp_mode::chain::Entry>>,
    ) -> Result<Self, CompileError> {
        let saves = plan.saves(abi);
        Self::publish_with_metadata(entry, mode, abi, events, plan, image, host_entry, saves)
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "publication consumes the native image, execution plan, unwind saves and retained entry owner"
    )]
    fn publish_with_metadata(
        entry: u64,
        mode: ExecutionMode,
        abi: Abi,
        events: Vec<GuestEvent>,
        plan: emit::Plan,
        mut image: super::artifact::NativeImage,
        host_entry: Option<Arc<super::fp_mode::chain::Entry>>,
        saves: Vec<super::frame::Save>,
    ) -> Result<Self, CompileError> {
        let call_counter = image
            .relocations
            .iter()
            .any(|(_, symbol)| *symbol == super::artifact::symbols::Symbol::NativeCounter)
            .then(|| Arc::new(std::sync::atomic::AtomicU32::new(0)));
        if let Some(counter) = &call_counter {
            for (relocation, symbol) in &image.relocations {
                if *symbol == super::artifact::symbols::Symbol::NativeCounter {
                    let offset = *relocation as usize;
                    image
                        .code
                        .get_mut(offset..offset + 8)
                        .ok_or_else(|| CompileError::Artifact("native counter patch span".into()))?
                        .copy_from_slice(&(Arc::as_ptr(counter) as u64).to_le_bytes());
                }
            }
        }
        let body_len = image.code.len();
        if body_len == 0
            || image.canonical.len() != body_len
            || image.relocations.iter().any(|(offset, _)| {
                (*offset as usize)
                    .checked_add(8)
                    .is_none_or(|end| end > body_len)
            })
        {
            return Err(CompileError::Artifact(
                "invalid native body metadata".into(),
            ));
        }
        let host_entry = match host_entry {
            Some(entry) => entry,
            None => Arc::new(super::fp_mode::chain::Entry::new(abi)?),
        };
        let frame = plan.frame;
        let prefix = if super::call_convention::CONVENTION.enabled(abi) {
            Some(if plan.fast(abi) {
                super::call_convention::CONVENTION.wrapper()?
            } else {
                super::call_convention::CONVENTION.adapter()?
            })
        } else {
            None
        };
        let body_offset = prefix.as_ref().map_or(0, |prefix| prefix.body_offset);
        let fast_offset = prefix.as_ref().map_or(0, |prefix| prefix.fast_offset);
        let mut bytes = prefix
            .as_ref()
            .map_or_else(Vec::new, |prefix| prefix.bytes.clone());
        bytes.extend_from_slice(&image.code);
        let code = Arc::new(host_entry.publish(&unwind::image_with_saves(&bytes, frame, &saves))?);
        let memory_landing = if plan.accesses.is_empty() {
            None
        } else {
            // SAFETY: emitted spans contain only guest-memory instructions. The
            // landing uses this body's original frame and normal exceptional RET.
            let registration = unsafe {
                jinnxd_memory::NativeCodeRange::new(
                    code.ptr(dynasmrt::AssemblyOffset(body_offset)),
                    body_len,
                    &plan.accesses,
                    code.clone(),
                )
            };
            match registration {
                Ok(registration) => Some(registration),
                Err(error) if error.kind() == std::io::ErrorKind::Unsupported => {
                    super::memory::require_checked();
                    return Err(CompileError::NativeLandingUnavailable);
                }
                Err(error) => {
                    return Err(CompileError::Artifact(format!("memory landing: {error}")));
                }
            }
        };
        let mut registrations = Vec::new();
        #[cfg(target_os = "linux")]
        {
            if let Some(prefix) = prefix {
                if prefix.offset != 0 {
                    registrations.push(
                        unwind::Registration::new_range_with_epilogues_and_saves(
                            &code,
                            0,
                            prefix.offset,
                            0,
                            &[],
                            &[],
                        )
                        .map_err(CompileError::Memory)?,
                    );
                }
                registrations.push(
                    unwind::Registration::new_range_with_epilogues_and_saves(
                        &code,
                        prefix.offset,
                        prefix.length,
                        prefix.frame,
                        &[prefix.epilogue],
                        &prefix.saves,
                    )
                    .map_err(CompileError::Memory)?,
                );
            }
            registrations.push(
                unwind::Registration::new_range_with_epilogues_and_saves(
                    &code,
                    body_offset,
                    body_len,
                    frame,
                    &plan.epilogues,
                    &saves,
                )
                .map_err(CompileError::Memory)?,
            );
        }
        #[cfg(target_os = "windows")]
        {
            assert_eq!(body_offset, 0);
            registrations.push(
                unwind::Registration::new_with_epilogues_and_saves(
                    &code,
                    body_len,
                    frame,
                    &plan.epilogues,
                    &saves,
                )
                .map_err(CompileError::Memory)?,
            );
        }
        image.code = Vec::new();
        image.canonical = Vec::new();
        Ok(Self {
            host_entry,
            _unwind: registrations,
            _memory_landing: memory_landing,
            code,
            body_offset,
            fast_offset,
            body_len,
            call_counter,
            entry,
            mode,
            abi,
            events,
            plan,
            image,
            unwind_saves: saves,
            source: None,
        })
    }
    /// Materialize the existing relocatable body directly in its final artifact.
    fn append_canonical(&self, output: &mut Vec<u8>) {
        let start = output.len();
        self.code
            .append_body_range(self.body_offset, self.body_len, output);
        // Publication validated these spans. Only the copied artifact changes;
        // native text, its live helper bindings and fault recovery stay immutable.
        for (offset, _) in &self.image.relocations {
            let offset = start + *offset as usize;
            output[offset..offset + 8].fill(0);
        }
    }
    pub(super) fn native_entry(&self) -> crate::dispatch::native_entry::NativeEntryCode<'_> {
        // SAFETY: this translation retains its immutable ordinary/fast entries,
        // unwind registrations and process cell bindings through this borrow.
        unsafe {
            crate::dispatch::native_entry::NativeEntryCode::new_for_abi(
                self.code.ptr(dynasmrt::AssemblyOffset(0)),
                self.abi,
                self.fast_offset as u32,
                super::link::CHAIN_SCHEMA,
                self.body_offset + self.body_len,
            )
        }
    }
    pub(super) fn native_call_count(&self) -> Option<u32> {
        self.call_counter
            .as_ref()
            .map(|counter| counter.load(std::sync::atomic::Ordering::Relaxed))
    }
    pub(super) fn reset_native_call_count(&self) -> bool {
        if let Some(counter) = &self.call_counter {
            counter.store(0, std::sync::atomic::Ordering::Relaxed);
            true
        } else {
            false
        }
    }
    #[cfg(test)]
    pub(super) fn target_keys(&self) -> &[(u64, ExecutionMode)] {
        &self.plan.targets
    }
    pub(super) fn is_production(&self) -> bool {
        self.plan.linked && !self.plan.bounded
    }
    pub(super) fn is_linked(&self) -> bool {
        self.plan.linked
    }
    #[cfg(test)]
    pub(super) fn entry_pointer(&self) -> *const u8 {
        self.code.ptr(dynasmrt::AssemblyOffset(0))
    }
    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn code_range(&self) -> std::ops::Range<usize> {
        let start = self.entry_pointer() as usize;
        start..start + self.code.len()
    }
}

#[cfg(test)]
impl CompiledGraph {
    /// Exercise the fast-body contract independently of allocator preferences:
    /// these valid allocated operations overwrite every ABI nonvolatile register
    /// and record their values in disjoint guest homes before the real graph.
    pub(super) fn with_entry_nonvolatile_writes(
        &self,
        scalar: u8,
        vector: u8,
        marker: u64,
    ) -> Self {
        use super::{backend::Place, ir::Operation as Scalar};
        let mut plan = self.plan.clone();
        let old_spill_base = plan.spill_base(self.abi);
        let mut writes = Vec::new();
        // The entry receives the context in the first argument register.
        let context = super::encoding::first_argument(self.abi);
        let general = [3, 5, 6, 7, 12, 13, 14, 15]
            .into_iter()
            .filter(|r| matches!(self.abi, Abi::Windows) || !matches!(r, 6 | 7));
        for (i, register) in general.enumerate() {
            writes.push(emit::Allocated::Node {
                operation: ir::Operation::Scalar(Scalar::Constant(marker + u64::from(register))),
                places: vec![Place::Register(register)],
            });
            writes.push(emit::Allocated::Node {
                operation: ir::Operation::Scalar(Scalar::Store(super::super::register_offset(
                    scalar + i as u8,
                ))),
                places: vec![Place::Register(context), Place::Register(register)],
            });
        }
        for register in 6..16 {
            writes.push(emit::Allocated::Node {
                operation: ir::Operation::Scalar(Scalar::LoadVector(
                    super::super::fp::vector_offset(0),
                )),
                places: vec![Place::Register(context), Place::VectorRegister(register)],
            });
            writes.push(emit::Allocated::Node {
                operation: ir::Operation::Scalar(Scalar::StoreVector(
                    super::super::fp::vector_offset(vector + register - 6),
                )),
                places: vec![Place::Register(context), Place::VectorRegister(register)],
            });
        }
        plan.blocks[0].splice(0..0, writes);
        plan.frame += plan.spill_base(self.abi) - old_spill_base;
        let mut epilogues = Vec::new();
        let mut accesses = Vec::new();
        let image = super::artifact::collect(|| {
            let (bytes, ranges, sites) =
                emit::tests::encode_with_metadata(&plan, self.abi, self.mode)?;
            epilogues = ranges;
            accesses = sites;
            Ok(bytes)
        })
        .unwrap();
        plan.epilogues = epilogues;
        plan.accesses = accesses;
        Self::publish(
            self.entry,
            self.mode,
            self.abi,
            self.events.clone(),
            plan,
            image,
            Some(self.host_entry.clone()),
        )
        .unwrap()
    }
}
