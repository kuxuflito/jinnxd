use super::*;
use crate::dispatch::lifecycle::ProcessArchitecture;
use crate::{
    dispatch::{
        function_table::NativeBindings,
        lifecycle::{ExecutionControl, ExecutionExit},
        provider::{ExecutableTranslation, NativeFault, NativeRun},
    },
    guest::{
        GuestEvent, NativeCallbackResult, NativeEventHandler, NativeKernelCallbacks,
        SystemRegisterSource, SystemRegisters,
    },
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking, GuestMemory};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

#[test]
fn chain_abi_retains_standalone_exact_events_on_both_hosts() {
    let bytes: Vec<_> = [0x91000400u32, 0xd40000e1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    for abi in [Abi::SystemV, Abi::Windows] {
        let graph = CompiledGraph::compile_for_abi(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            &bytes,
            crate::guest::SemanticOptions::SSE2_FAST_FP,
            Optimization::Baseline,
            abi,
        )
        .unwrap();
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        let run = graph.execute(&mut state).unwrap();
        assert_eq!(
            run.event,
            Some(GuestEvent::SupervisorCall {
                address: 0x1004,
                immediate: 7
            })
        );
        assert_eq!((state.pc, state.registers.x[0]), (0x1008, 1));
    }
}

pub(super) struct GraphOwner(pub(super) CompiledGraph, u64, graph::Source);
impl ExecutableTranslation for GraphOwner {
    fn call_flags(&self) -> crate::dispatch::call_flags::Emission {
        self.0.call_flags()
    }
    fn fixed_length(&self) -> Option<u32> {
        None
    }
    fn native_entry(&self) -> Option<crate::dispatch::native_entry::NativeEntryCode<'_>> {
        Some(self.0.native_entry())
    }
    fn native_call_count(&self) -> Option<u32> {
        self.0.native_call_count()
    }
    fn reset_native_call_count(&self) -> bool {
        self.0.reset_native_call_count()
    }
    fn execute(
        &self,
        _: &dyn GuestMemory,
        _: &mut GuestState,
        _: SystemRegisters,
        _: u32,
    ) -> Result<NativeRun, NativeFault> {
        panic!("this fixture admits actual native entries, not host stepping")
    }
}

pub(super) struct NativeFixture {
    abi: Abi,
    bindings: NativeBindings,
    code: Mutex<HashMap<u64, Arc<GraphOwner>>>,
    retired: Mutex<Vec<Arc<GraphOwner>>>,
    event: Mutex<Option<GuestEvent>>,
    synchronizations: AtomicUsize,
    promotions: AtomicUsize,
    /// The context the fixture's runs execute on.
    pub(super) control: ExecutionControl,
}
impl NativeFixture {
    pub(super) fn new(abi: Abi) -> Self {
        Self {
            abi,
            bindings: NativeBindings::new(
                ProcessArchitecture::Aarch64,
                false,
                Arc::new(link::NativeDispatchStub::new_for_abi(abi).unwrap()),
            )
            .unwrap(),
            code: Mutex::new(HashMap::new()),
            retired: Mutex::new(Vec::new()),
            event: Mutex::new(None),
            synchronizations: AtomicUsize::new(0),
            promotions: AtomicUsize::new(0),
            control: ExecutionControl::default(),
        }
    }
    pub(super) fn compile(&self, entry: u64, words: &[u32], tier: Optimization) -> GraphOwner {
        let bytes: Arc<[u8]> = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>()
            .into();
        let options = crate::guest::SemanticOptions::SSE2_FAST_FP;
        let guest =
            graph::decode::discover_linked(entry, entry, ExecutionMode::A64, &bytes, options, 500)
                .unwrap()
                .0;
        let source = graph::Source {
            base: entry,
            bytes: bytes.clone(),
            options,
        };
        let code = CompiledGraph::compile_linked_decoded_owned(
            entry,
            entry,
            ExecutionMode::A64,
            bytes,
            options,
            tier,
            500,
            self.abi,
            false,
            None,
            None,
            Some(self.bindings.clone()),
            super::Debugging::Off,
            &guest,
        )
        .unwrap();
        GraphOwner(code, entry, source)
    }
    pub(super) fn publish(&self, graph: GraphOwner) -> Arc<GraphOwner> {
        let address = graph.1;
        let code = Arc::new(graph);
        if let Some(old) = self.code.lock().unwrap().insert(address, code.clone()) {
            self.retired.lock().unwrap().push(old);
        }
        self.bindings
            .cell(address)
            .unwrap()
            .store(code.0.native_entry().code() as usize);
        code
    }
    /// The architecture of the fixture's context, which runs execute on.
    pub(super) fn state(&self) -> *mut GuestState {
        // SAFETY: the fixture's control is live.
        unsafe { link::ChainContext::architecture(self.control.native()) }
    }
    /// Installs a run on the fixture's context.
    pub(super) fn install<'a>(
        &'a self,
        capabilities: &'a link::Capabilities<'a>,
        system: Option<SystemRegisters>,
    ) -> link::Installed<'a> {
        let inputs = link::NativeInputs {
            bindings: &self.bindings,
            shutdown: None,
            debugging: false,
        };
        // SAFETY: the fixture's control outlives the installation, and no
        // Rust reference to its storage survives this call.
        unsafe { link::ChainContext::install(&self.control, capabilities, inputs, system) }.unwrap()
    }
    /// Runs `state` on the fixture's context.
    pub(super) fn run(
        &self,
        state: &mut GuestState,
        memory: Option<&dyn GuestMemory>,
        source: Option<&dyn SystemRegisterSource>,
    ) -> Result<graph::GraphRun, graph::GraphFault> {
        *self.event.lock().unwrap() = None;
        // SAFETY: no run is active; the swaps are the only accesses.
        unsafe { core::ptr::swap(self.state(), state) };
        let next = self.run_with(memory, source, self);
        // SAFETY: as above.
        unsafe { core::ptr::swap(self.state(), state) };
        Ok(graph::GraphRun {
            next: next?,
            event: self.event.lock().unwrap().take(),
        })
    }
    /// Runs the code at the context's PC with `handler` as the kernel. The
    /// handler may access the architecture through `state()`.
    pub(super) fn run_with(
        &self,
        memory: Option<&dyn GuestMemory>,
        source: Option<&dyn SystemRegisterSource>,
        handler: &dyn NativeEventHandler,
    ) -> Result<u64, graph::GraphFault> {
        // SAFETY: no run is active; this short read is the only access.
        let pc = unsafe { (*self.state()).pc };
        let code = self.code.lock().unwrap().get(&pc).unwrap().clone();
        let callbacks = NativeKernelCallbacks::new(handler);
        let capabilities = link::Capabilities {
            memory,
            system_source: source,
            resolver: Some(self),
            callbacks: Some(&callbacks),
        };
        let context = self.install(&capabilities, Some(SystemRegisters::default()));
        // SAFETY: the fixture retains current and replaced code, its actual cell
        // table, unwind registrations and borrowed helpers through the whole call.
        let next = unsafe { context.invoke(&code.0.native_entry(), self.bindings.dispatcher()) };
        assert!(!callbacks.panicked());
        assert!(matches!(
            context.take_resolution_failure(),
            None | Some(ExecutionExit::HostReturn)
        ));
        if let Some(fault) = context.take_fault() {
            return Err(graph::GraphFault { fault });
        }
        Ok(next)
    }
}
impl link::NativeCodeResolver for NativeFixture {
    fn resolve(
        &self,
        address: u64,
        _: ExecutionMode,
    ) -> Result<Arc<dyn ExecutableTranslation>, ExecutionExit> {
        self.code
            .lock()
            .unwrap()
            .get(&address)
            .cloned()
            .map(|code| code as Arc<dyn ExecutableTranslation>)
            .ok_or(ExecutionExit::HostReturn)
    }
    fn promote(&self, _: u64, _: ExecutionMode) {
        self.promotions.fetch_add(1, Ordering::Relaxed);
    }
}
impl NativeEventHandler for NativeFixture {
    fn handle_guest_event(&self, event: GuestEvent) -> NativeCallbackResult {
        *self.event.lock().unwrap() = Some(event);
        NativeCallbackResult::Stop
    }
    fn synchronize(&self) -> NativeCallbackResult {
        self.synchronizations.fetch_add(1, Ordering::Relaxed);
        NativeCallbackResult::Continue
    }
}

#[test]
fn table_calls_inline_continuations_and_observe_replacement() {
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            for indirect in [false, true] {
                for sparse in [false, true] {
                    let mut fixture = NativeFixture::new(abi);
                    if sparse {
                        fixture.bindings = NativeBindings::new(
                            ProcessArchitecture::Aarch64,
                            true,
                            Arc::new(link::NativeDispatchStub::new_for_abi(abi).unwrap()),
                        )
                        .unwrap();
                    }
                    let caller = fixture.publish(fixture.compile(
                        0x1000,
                        &[
                            if indirect { 0xd63f0020 } else { 0x94000008 },
                            0x91000800,
                            0xd40000e1,
                        ],
                        tier,
                    ));
                    let old =
                        fixture.publish(fixture.compile(0x1020, &[0x91000400, 0xd65f03c0], tier));
                    let weak = Arc::downgrade(&old);
                    drop(old);
                    let caller_pointer = caller.0.native_entry().code();
                    for replaced in [false, true] {
                        if replaced {
                            fixture.publish(fixture.compile(
                                0x1020,
                                &[0x91001000, 0xd65f03c0],
                                tier,
                            ));
                        }
                        let mut state = GuestState {
                            pc: 0x1000,
                            ..Default::default()
                        };
                        state.registers.x[1] = 0x1020;
                        let result = fixture.run(&mut state, None, None).unwrap();
                        assert_eq!(
                            result.event,
                            Some(GuestEvent::SupervisorCall {
                                address: 0x1008,
                                immediate: 7
                            })
                        );
                        assert_eq!(
                            (state.pc, state.registers.x[0], state.registers.x[30]),
                            (0x100c, if replaced { 6 } else { 3 }, 0x1004)
                        );
                        // The event exit returns the stop address 0.
                        assert_eq!(result.next, 0);
                        assert_eq!(fixture.code.lock().unwrap().len(), 2);
                        assert_eq!(caller.0.native_entry().code(), caller_pointer);
                    }
                    assert!(weak.upgrade().is_some());
                    drop(caller);
                    drop(fixture);
                    assert!(weak.upgrade().is_none());
                }
            }
        }
    }
}

#[test]
fn unexpected_return_unwinds_and_skips_inline_continuation() {
    for abi in [Abi::SystemV, Abi::Windows] {
        let fixture = NativeFixture::new(abi);
        fixture.publish(fixture.compile(
            0x1000,
            &[0x94000008, 0x91000800, 0xd40000e1],
            Optimization::Optimized,
        ));
        fixture.publish(fixture.compile(0x1020, &[0x91000400, 0xd65f0040], Optimization::Baseline)); // RET X2.
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.x[2] = 0x3000;
        let result = fixture.run(&mut state, None, None).unwrap();
        assert_eq!((result.next, result.event), (0x3000, None));
        assert_eq!(
            (state.pc, state.registers.x[0], state.registers.x[30]),
            (0x3000, 1, 0x1004)
        );
    }
}

#[test]
fn callee_event_preserves_completed_caller_effects() {
    for abi in [Abi::SystemV, Abi::Windows] {
        let fixture = NativeFixture::new(abi);
        fixture.publish(fixture.compile(
            0x1000,
            &[0x91000800, 0x94000007, 0xd40000e1],
            Optimization::Baseline,
        ));
        fixture.publish(fixture.compile(0x1020, &[0x91000400, 0xd4000061], Optimization::Baseline));
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        let result = fixture.run(&mut state, None, None);
        assert_eq!(
            result.unwrap().event,
            Some(GuestEvent::SupervisorCall {
                address: 0x1024,
                immediate: 3
            })
        );
        assert_eq!(state.pc, 0x1028);
        assert_eq!((state.registers.x[0], state.registers.x[30]), (3, 0x1008));
    }
}

#[test]
fn call_to_continuation_reads_callee_cell_before_inline_code() {
    for abi in [Abi::SystemV, Abi::Windows] {
        let fixture = NativeFixture::new(abi);
        fixture.publish(fixture.compile(
            0x1000,
            &[0x94000001, 0x91000400, 0xd4000061],
            Optimization::Baseline,
        ));
        for replaced in [false, true] {
            fixture.publish(fixture.compile(
                0x1004,
                &[
                    if replaced { 0x91000800 } else { 0x91000400 },
                    if replaced { 0xd40000e1 } else { 0xd4000061 },
                ],
                Optimization::Baseline,
            ));
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            let result = fixture.run(&mut state, None, None).unwrap();
            assert_eq!(
                result.event,
                Some(GuestEvent::SupervisorCall {
                    address: 0x1008,
                    immediate: if replaced { 7 } else { 3 }
                })
            );
            assert_eq!(
                (state.pc, state.registers.x[0], state.registers.x[30]),
                (0x100c, if replaced { 2 } else { 1 }, 0x1004)
            );
        }
    }
}

#[test]
fn native_imports_rebind_cells_and_own_fresh_invocation_heat() {
    for abi in [Abi::SystemV, Abi::Windows] {
        let first = NativeFixture::new(abi);
        let original = first.publish(first.compile(
            0x1000,
            &[0x94000008, 0x91000800, 0xd4000061],
            Optimization::Baseline,
        ));
        first.publish(first.compile(0x1020, &[0x91000400, 0xd65f03c0], Optimization::Baseline));
        let mut expected = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        first.run(&mut expected, None, None).unwrap();
        assert_eq!(original.native_call_count(), Some(1));
        let mut bytes = Vec::new();
        original.0.export_native(&mut bytes);
        let different_layout = NativeBindings::new(
            ProcessArchitecture::Aarch32,
            false,
            Arc::new(link::NativeDispatchStub::new_for_abi(abi).unwrap()),
        )
        .unwrap();
        assert!(matches!(
            CompiledGraph::import_native(
                &bytes,
                0,
                0x1000,
                ExecutionMode::A64,
                abi,
                original.2.clone(),
                500,
                original.0.host_entry.clone(),
                None,
                Some(different_layout),
                crate::x86_64::compiler::memory::AccessStrategy::select(),
            ),
            Err(CompileError::Artifact(_))
        ));
        let second = NativeFixture::new(abi);
        second.publish(second.compile(0x1020, &[0x91001000, 0xd65f03c0], Optimization::Baseline));
        let imported = CompiledGraph::import_native(
            &bytes,
            0,
            0x1000,
            ExecutionMode::A64,
            abi,
            original.2.clone(),
            500,
            original.0.host_entry.clone(),
            None,
            Some(second.bindings.clone()),
            crate::x86_64::compiler::memory::AccessStrategy::select(),
        )
        .unwrap();
        let imported = second.publish(GraphOwner(imported, 0x1000, original.2.clone()));
        assert_eq!(imported.native_call_count(), Some(0));
        let mut actual = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        let result = second.run(&mut actual, None, None).unwrap();
        assert_eq!(
            result.event,
            Some(GuestEvent::SupervisorCall {
                address: 0x1008,
                immediate: 3
            })
        );
        assert_eq!(
            (actual.pc, actual.registers.x[0], actual.registers.x[30]),
            (0x100c, 6, 0x1004)
        );
        assert_eq!(imported.native_call_count(), Some(1));
        assert_eq!(original.native_call_count(), Some(1));
    }
}

#[test]
fn sparse_indirect_tail_survives_compact_cache_rebinding() {
    let abi = Abi::SystemV;
    let mut first = NativeFixture::new(abi);
    first.bindings = NativeBindings::new(
        ProcessArchitecture::Aarch64,
        true,
        Arc::new(link::NativeDispatchStub::new_for_abi(abi).unwrap()),
    )
    .unwrap();
    let original = first.compile(0x1000, &[0xd61f0020], Optimization::Optimized);
    let source = original.2.clone();
    let mut bytes = Vec::new();
    original.0.export_native(&mut bytes);
    let mut second = NativeFixture::new(abi);
    second.bindings = NativeBindings::new(
        ProcessArchitecture::Aarch64,
        true,
        Arc::new(link::NativeDispatchStub::new_for_abi(abi).unwrap()),
    )
    .unwrap();
    second.publish(second.compile(0x1020, &[0x91000400, 0xd4000061], Optimization::Optimized));
    let imported = CompiledGraph::import_native(
        &bytes,
        0,
        0x1000,
        ExecutionMode::A64,
        abi,
        source.clone(),
        500,
        original.0.host_entry.clone(),
        None,
        Some(second.bindings.clone()),
        crate::x86_64::compiler::memory::AccessStrategy::select(),
    )
    .unwrap();
    second.publish(GraphOwner(imported, 0x1000, source));
    drop(original);
    drop(first);
    let mut state = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    state.registers.x[1] = 0x1020;
    let result = second.run(&mut state, None, None).unwrap();
    assert_eq!(
        result.event,
        Some(GuestEvent::SupervisorCall {
            address: 0x1024,
            immediate: 3
        })
    );
    assert_eq!((state.pc, state.registers.x[0]), (0x1028, 1));
}

#[test]
fn baseline_heat_promotes_only_on_previous_value_one_hundred() {
    for abi in [Abi::SystemV, Abi::Windows] {
        let fixture = NativeFixture::new(abi);
        let code = fixture.publish(fixture.compile(0x1000, &[0xd4000061], Optimization::Baseline));
        for count in 1..=102 {
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            assert!(fixture.run(&mut state, None, None).unwrap().event.is_some());
            assert_eq!(code.native_call_count(), Some(count));
            assert_eq!(
                fixture.promotions.load(Ordering::Relaxed),
                usize::from(count >= 101)
            );
        }
        assert!(code.reset_native_call_count());
        assert_eq!(code.native_call_count(), Some(0));
        for _ in 0..101 {
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            fixture.run(&mut state, None, None).unwrap();
        }
        assert_eq!(code.native_call_count(), Some(101));
        assert_eq!(fixture.promotions.load(Ordering::Relaxed), 2);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn nested_calls_keep_frames_and_tails_release_them() {
    for abi in [Abi::SystemV, Abi::Windows] {
        for tail in [false, true] {
            let fixture = NativeFixture::new(abi);
            let first = fixture.publish(fixture.compile(
                0x1000,
                if tail {
                    &[0x14000008]
                } else {
                    &[0x94000008, 0x91001000, 0xd40000e1]
                },
                Optimization::Baseline,
            ));
            let middle = fixture.publish(fixture.compile(
                0x1020,
                if tail {
                    &[0x14000008]
                } else {
                    &[0xaa1e03f3, 0x94000007, 0xaa1303fe, 0x91000800, 0xd65f03c0]
                },
                Optimization::Baseline,
            ));
            let leaf = fixture.publish(fixture.compile(
                0x1040,
                if tail {
                    &[0xd53be022, 0x91000400, 0xd4000061]
                } else {
                    &[0xd53be022, 0x91000400, 0xd65f03c0]
                },
                Optimization::Baseline,
            ));
            let ranges: Vec<_> = [&first, &middle, &leaf]
                .into_iter()
                .map(|owner| {
                    let view = owner.0.native_entry();
                    let start = view.code() as usize;
                    start..start + view.code_bytes()
                })
                .collect();
            let source = StackWalkingCounter::default();
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            let result = fixture.run(&mut state, None, Some(&source)).unwrap();
            assert!(result.event.is_some());
            assert_eq!(
                (state.registers.x[0], state.registers.x[2]),
                (if tail { 1 } else { 7 }, 100)
            );
            let frames = source.captured_addresses();
            for (index, range) in ranges.iter().enumerate() {
                assert_eq!(
                    frames.iter().any(|ip| range.contains(ip)),
                    !tail || index == 2,
                    "{abi:?}/tail={tail}/unit={index}: {frames:x?}"
                );
            }
        }
    }
}

/// CMPXCHG16B writes RBX outside allocation, and the body preserves it.
#[cfg(target_os = "linux")]
#[test]
fn inline_pair_exclusive_load_preserves_nonvolatiles() {
    use super::tests_helpers::native_memory::{self, NativeMemory};
    let backing = GuestBacking::new(0x1000).unwrap();
    let mut space = native_memory::space(backing.clone(), 0x10000).unwrap();
    space.map(0x4000, 0, 0x1000).unwrap();
    let tracker = jinnxd_memory::MemoryTracker::new(0, 0x10000).unwrap();
    tracker.notify_map(0x4000, 0x1000).unwrap();
    // SAFETY: the test retains the owner without replacing its storage.
    let memory = unsafe { NativeMemory::register(tracker, Arc::new(Mutex::new(space))) }.unwrap();
    backing
        .write(
            0,
            &[0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888]
                .map(u64::to_le_bytes)
                .concat(),
        )
        .unwrap();
    // LDXP X0, X1, [X2]
    let word = 0xc87f_0440u32;
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let graph = CompiledGraph::compile_linked_owned(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                word.to_le_bytes().into(),
                crate::guest::SemanticOptions::SSE2_FAST_FP,
                tier,
                1,
                abi,
                false,
                None,
                memory.native_view(),
            )
            .unwrap();
            let fixture = NativeFixture::new(abi);
            let callbacks = NativeKernelCallbacks::new(&fixture);
            // SAFETY: no run is active; this write is the only access.
            let state = unsafe { &mut *fixture.state() };
            *state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.x[2] = 0x4000;
            let _scope = jinnxd_memory::GuestMemoryScope::enter(memory.native_view()).unwrap();
            let capabilities = link::Capabilities {
                memory: Some(&memory),
                resolver: Some(&fixture),
                callbacks: Some(&callbacks),
                ..Default::default()
            };
            let context = fixture.install(&capabilities, Some(SystemRegisters::default()));
            invoke_with_sentinels(
                abi,
                graph.host_entry.pointer(),
                &[
                    fixture.control.native() as usize + super::layout::CODE_BIAS,
                    graph.native_entry().code() as usize,
                ],
            );
            assert!(context.take_fault().is_none(), "{abi:?}/{tier:?}");
            drop(context);
            // SAFETY: the run returned; this read is the only access.
            let state = unsafe { &*fixture.state() };
            assert_eq!(
                (state.pc, state.registers.x[0], state.registers.x[1]),
                (0x1004, 0x1111_2222_3333_4444, 0x5555_6666_7777_8888),
                "{abi:?}/{tier:?}"
            );
        }
    }
}

#[test]
fn outer_entry_keeps_nonvolatiles_across_linked_clobbers() {
    for abi in [Abi::SystemV, Abi::Windows] {
        let fixture = NativeFixture::new(abi);
        let mut caller = fixture.compile(0x1000, &[0x94000400, 0xd4000061], Optimization::Baseline);
        caller.0 = caller.0.with_entry_nonvolatile_writes(8, 6, 0x100);
        let caller = fixture.publish(caller);
        let mut callee = fixture.compile(0x2000, &[0x91000400, 0xd65f03c0], Optimization::Baseline);
        callee.0 = callee.0.with_entry_nonvolatile_writes(16, 16, 0x200);
        fixture.publish(callee);
        // SAFETY: no run is active; this write is the only access.
        let state = unsafe { &mut *fixture.state() };
        *state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.v[0] = [0x1122334455667788, 0x8877665544332211];
        let callbacks = NativeKernelCallbacks::new(&fixture);
        let capabilities = link::Capabilities {
            resolver: Some(&fixture),
            callbacks: Some(&callbacks),
            ..Default::default()
        };
        let context = fixture.install(&capabilities, Some(SystemRegisters::default()));
        // Both bodies use integer ADD without flag inputs. The sentinel wrapper
        // enters the real FP/host boundary with that body's actual ordinary entry.
        let next = invoke_with_sentinels(
            abi,
            caller.0.host_entry.pointer(),
            &[
                fixture.control.native() as usize + super::layout::CODE_BIAS,
                caller.0.native_entry().code() as usize,
            ],
        );
        assert!(context.take_fault().is_none());
        drop(context);
        // SAFETY: the run returned; this read is the only access.
        let state = unsafe { &*fixture.state() };
        assert!(!callbacks.panicked());
        assert_eq!(
            *fixture.event.lock().unwrap(),
            Some(GuestEvent::SupervisorCall {
                address: 0x1004,
                immediate: 3
            })
        );
        // The exit after the event returns the stop address 0 and leaves
        // the next PC published.
        assert_eq!(
            (next, state.pc, state.registers.x[0], state.registers.x[30]),
            (0, 0x1008, 1, 0x1004)
        );
        for (index, register) in [3, 5, 6, 7, 12, 13, 14, 15]
            .into_iter()
            .filter(|r| matches!(abi, Abi::Windows) || !matches!(r, 6 | 7))
            .enumerate()
        {
            assert_eq!(state.registers.x[8 + index], 0x100 + register);
            assert_eq!(state.registers.x[16 + index], 0x200 + register);
        }
        for vector in 6..26 {
            assert_eq!(state.registers.v[vector], state.registers.v[0]);
        }
    }
}

/// Requests an interrupt from its counter read.
struct SignalCounter<'a> {
    control: &'a ExecutionControl,
}
impl SystemRegisterSource for SignalCounter<'_> {
    fn counter(&self) -> u64 {
        self.control.request_interrupt();
        42
    }
    fn frequency(&self) -> u64 {
        19_200_000
    }
    fn native_source(&self) -> Option<crate::guest::NativeSystemRegisters<'_>> {
        Some(crate::guest::NativeSystemRegisters::new(self))
    }
}
// SAFETY: these methods perform only atomic updates and return integer
// constants, retain no native pointer and cannot unwind or change FP controls.
unsafe impl crate::guest::NativeSystemRegisterSource for SignalCounter<'_> {}

#[test]
fn forward_paths_sync_at_the_back_edge_without_chunk_polls() {
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            for flags in [false, true] {
                let fixture = NativeFixture::new(abi);
                let mut words = vec![0xd53be022];
                words.extend(std::iter::repeat_n(
                    if flags { 0xb1000400 } else { 0x91000400 },
                    300,
                ));
                words.push(0x54000000 | (((-301_i32 as u32) & 0x7ffff) << 5)); // B.EQ entry; Z is clear.
                words.push(0xd4000061);
                fixture.publish(fixture.compile(0x1000, &words, tier));
                let source = SignalCounter {
                    control: &fixture.control,
                };
                let mut state = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                let result = fixture.run(&mut state, None, Some(&source)).unwrap();
                assert_eq!(
                    result.event,
                    Some(GuestEvent::SupervisorCall {
                        address: 0x14b8,
                        immediate: 3
                    })
                );
                assert_eq!(
                    (state.pc, state.registers.x[0], state.registers.x[2]),
                    (0x14bc, 300, 42)
                );
                assert_eq!(
                    fixture.synchronizations.load(Ordering::Relaxed),
                    1,
                    "{abi:?}/{tier:?}/{flags}"
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn physical_pins_keep_blr_x30_and_publish_at_observers() {
    crate::test_support::in_child_process(
        module_path!(),
        "physical_pins_keep_blr_x30_and_publish_at_observers",
        &[("JINNXD_CPU_REG_PASSING_COUNT", "2")],
        || {
            assert_eq!(
                call_convention::CONVENTION.pinned().collect::<Vec<_>>(),
                [(0, 3), (30, 5)]
            );
            struct Observer {
                state: usize,
                calls: AtomicUsize,
                observed: Mutex<Option<(u64, u64)>>,
            }
            impl NativeEventHandler for Observer {
                fn handle_guest_event(&self, _: GuestEvent) -> NativeCallbackResult {
                    if self.calls.fetch_add(1, Ordering::Relaxed) == 0 {
                        let state = self.state as *mut GuestState;
                        // SAFETY: the synchronous raw invocation admits this callback
                        // on the same single cell. Generated code has published all
                        // registers and holds no Rust reference to the architecture.
                        unsafe {
                            *self.observed.lock().unwrap() =
                                Some(((*state).registers.x[0], (*state).registers.x[30]));
                            (*state).registers.x[0] = 21;
                        }
                        NativeCallbackResult::Continue
                    } else {
                        NativeCallbackResult::Stop
                    }
                }
                fn synchronize(&self) -> NativeCallbackResult {
                    NativeCallbackResult::Continue
                }
            }
            for (callee_tier, alternate) in [Optimization::Baseline, Optimization::Optimized]
                .into_iter()
                .flat_map(|tier| [(tier, false), (tier, true)])
            {
                let fixture = NativeFixture::new(Abi::SystemV);
                fixture.publish(fixture.compile(
                    0x1000,
                    &[
                        0xd282201e, // MOV X30, #0x1100.
                        0xd63f03c0, // BLR X30: read the old target before writing LR.
                        0xb4000064, // CBZ X4, alternate.
                        0x91000400, // ADD X0, X0, #1 on one CFG predecessor.
                        0x14000002, // B join.
                        0x91000800, // ADD X0, X0, #2 on the other predecessor.
                        0xf9400023, // LDR X3, [X1] through the checked memory helper.
                        0xd4000061, // Observer sees the joined pin after the helper.
                        0x91000c02, // ADD X2, X0, #3 after the callback changes X0.
                        0xd4000061,
                    ],
                    Optimization::Optimized,
                ));
                fixture.publish(fixture.compile(0x1100, &[0x91001000, 0xd65f03c0], callee_tier));
                // SAFETY: no run is active; this write is the only access.
                let state = unsafe { &mut *fixture.state() };
                *state = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                state.registers.x[0] = 7;
                state.registers.x[1] = 0x4000;
                state.registers.x[4] = u64::from(!alternate);
                let mut memory =
                    GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
                memory.map(0x4000, 0, 0x1000).unwrap();
                memory.write(0x4000, &42u64.to_le_bytes()).unwrap();
                let observer = Observer {
                    state: fixture.state() as usize,
                    calls: AtomicUsize::new(0),
                    observed: Mutex::new(None),
                };
                let next = fixture.run_with(Some(&memory), None, &observer).unwrap();
                // SAFETY: the run returned; this read is the only access.
                let state = unsafe { &*fixture.state() };
                assert_eq!(observer.calls.load(Ordering::Relaxed), 2);
                assert_eq!(
                    *observer.observed.lock().unwrap(),
                    Some((if alternate { 13 } else { 12 }, 0x1008))
                );
                assert_eq!(state.registers.x[3], 42);
                // The observer stops at the second SVC: the stop address 0, with
                // the next PC published.
                assert_eq!(
                    (
                        next,
                        state.pc,
                        state.registers.x[0],
                        state.registers.x[2],
                        state.registers.x[30]
                    ),
                    (0, 0x1028, 21, 24, 0x1008),
                    "callee tier {callee_tier:?}"
                );
            }
        },
    );
}

#[cfg(target_os = "linux")]
#[test]
fn physical_pins_publish_counter_last_store_at_backedge_poll() {
    crate::test_support::in_child_process(
        module_path!(),
        "physical_pins_publish_counter_last_store_at_backedge_poll",
        &[("JINNXD_CPU_REG_PASSING_COUNT", "2")],
        || {
            assert_eq!(
                call_convention::CONVENTION.pinned().collect::<Vec<_>>(),
                [(0, 3), (30, 5)]
            );
            struct Observer<'a> {
                state: usize,
                control: &'a ExecutionControl,
                counter_seen: std::sync::atomic::AtomicU64,
                poll_seen: std::sync::atomic::AtomicU64,
            }
            impl SystemRegisterSource for Observer<'_> {
                fn counter(&self) -> u64 {
                    // SAFETY: the raw invocation admits this same-thread diagnostic
                    // read of the single cell, with no architectural Rust reference.
                    // This minimal callback observes only the last stored register bank.
                    let value = unsafe { (*(self.state as *const GuestState)).registers.x[0] };
                    self.counter_seen.store(value, Ordering::Relaxed);
                    self.control.request_interrupt();
                    42
                }
                fn frequency(&self) -> u64 {
                    19_200_000
                }
                fn native_source(&self) -> Option<crate::guest::NativeSystemRegisters<'_>> {
                    Some(crate::guest::NativeSystemRegisters::new(self))
                }
            }
            // SAFETY: the invocation owns this stable cell exclusively. Reads/stores
            // cannot panic, retain no borrowed state and perform no floating operation.
            unsafe impl crate::guest::NativeSystemRegisterSource for Observer<'_> {}
            impl NativeEventHandler for Observer<'_> {
                fn handle_guest_event(&self, _: GuestEvent) -> NativeCallbackResult {
                    NativeCallbackResult::Stop
                }
                fn synchronize(&self) -> NativeCallbackResult {
                    // SAFETY: the full observer runs synchronously after publication.
                    let value = unsafe { (*(self.state as *const GuestState)).registers.x[0] };
                    self.poll_seen.store(value, Ordering::Relaxed);
                    NativeCallbackResult::Continue
                }
            }
            let fixture = NativeFixture::new(Abi::SystemV);
            let mut words = vec![0x91001400, 0xd53be022]; // ADD X0,#5; MRS X2,CNTPCT_EL0.
            words.extend(std::iter::repeat_n(0xb1000400, 300)); // ADDS X0,#1; clears Z.
            words.push(0x54000000 | (((-302_i32 as u32) & 0x7ffff) << 5)); // B.EQ entry, not taken.
            words.push(0xd4000061);
            fixture.publish(fixture.compile(0x1000, &words, Optimization::Optimized));
            // SAFETY: no run is active; this write is the only access.
            let state = unsafe { &mut *fixture.state() };
            *state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.x[0] = 7;
            let observer = Observer {
                state: fixture.state() as usize,
                control: &fixture.control,
                counter_seen: std::sync::atomic::AtomicU64::new(u64::MAX),
                poll_seen: std::sync::atomic::AtomicU64::new(u64::MAX),
            };
            fixture.run_with(None, Some(&observer), &observer).unwrap();
            // SAFETY: the run returned; this read is the only access.
            let state = unsafe { &*fixture.state() };
            assert_eq!(observer.counter_seen.load(Ordering::Relaxed), 7);
            assert_eq!(observer.poll_seen.load(Ordering::Relaxed), 312);
            assert_eq!((state.registers.x[0], state.registers.x[2]), (312, 42));
        },
    );
}

#[cfg(target_os = "linux")]
#[test]
fn proven_flags_control_sync_and_reject_unarmed_imports() {
    crate::test_support::in_child_process(
        module_path!(),
        "proven_flags_control_sync_and_reject_unarmed_imports",
        &[
            ("JINNXD_CPU_CALL_FLAGS", "1"),
            ("JINNXD_CPU_CALL_FLAGS_CHECKS", "2"),
        ],
        || {
            use crate::dispatch::call_flags::{BoundaryPolicy, Configuration, session};
            assert_eq!(session().configuration(), Configuration::Proven);
            for (caller_tier, callee_tier, live_return) in
                [Optimization::Baseline, Optimization::Optimized]
                    .into_iter()
                    .flat_map(|caller| {
                        [Optimization::Baseline, Optimization::Optimized]
                            .into_iter()
                            .flat_map(move |callee| {
                                [(caller, callee, false), (caller, callee, true)]
                            })
                    })
            {
                session().clear();
                let caller_words: [u32; 4] = [
                    0xb1000400,
                    0x9400003f,
                    if live_return { 0xd53b4201 } else { 0xb1000442 },
                    0xd4000061,
                ];
                let callee_words: [u32; 2] = [0xb1000400, 0xd65f03c0];
                let mut memory =
                    GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
                memory.map(0x1000, 0, 0x1000).unwrap();
                for (base, words) in [(0x1000, &caller_words[..]), (0x1100, &callee_words[..])] {
                    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                    memory.write(base, &bytes).unwrap();
                }
                session().register_text_range(0x1000, 0x1000);
                let startup = session().prepare_startup(&memory, (0x1000, 0x1000), None, 1);
                assert!(startup.violations.is_empty());
                assert!(session().active());
                assert_eq!(session().must_sync_call(0x1004), live_return);
                assert_eq!(session().must_sync_return(0x1104), live_return);
                let fixture = NativeFixture::new(Abi::SystemV);
                let caller = fixture.publish(fixture.compile(0x1000, &caller_words, caller_tier));
                let callee = fixture.publish(fixture.compile(0x1100, &callee_words, callee_tier));
                assert_eq!(caller.0.call_flags().policy, BoundaryPolicy::Elide);
                assert_eq!(callee.0.call_flags().policy, BoundaryPolicy::Elide);
                let mut state = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                state.registers.x[0] = u64::MAX - 1;
                fixture.run(&mut state, Some(&memory), None).unwrap();
                assert_eq!((state.pc, state.registers.x[0]), (0x1010, 0));
                if live_return {
                    assert_eq!(state.registers.x[1], 0x6000_0000);
                } else {
                    assert_eq!(state.registers.x[2], 1);
                }
                let mut artifact = Vec::new();
                caller.0.export_native(&mut artifact);
                session().clear();
                assert!(
                    CompiledGraph::import_native(
                        &artifact,
                        0,
                        0x1000,
                        ExecutionMode::A64,
                        Abi::SystemV,
                        caller.2.clone(),
                        500,
                        caller.0.host_entry.clone(),
                        None,
                        Some(fixture.bindings.clone()),
                        crate::x86_64::compiler::memory::AccessStrategy::select(),
                    )
                    .is_err(),
                    "eliding native cache must not install before a fresh proof arms"
                );
            }
        },
    );
}

#[expect(
    clippy::useless_conversion,
    reason = "dynasm converts register operands to their own type"
)]
fn invoke_with_sentinels(abi: Abi, entry: *const u8, arguments: &[usize]) -> u64 {
    use dynasmrt::{DynasmApi, dynasm};
    assert!(arguments.len() <= 3);
    let mut observed = [0u64; 28];
    let mut asm = super::super::NativeAssembler::new(0);
    // A SysV probe preserves its caller before installing the tested ABI's
    // sentinels. Arguments and result storage remain borrowed until return.
    dynasm!(asm; .arch x64; sub rsp, DWORD 296);
    frame::save(&mut asm, Abi::Windows, 64, u32::MAX);
    let general: Vec<u8> = [3, 5, 6, 7, 12, 13, 14, 15]
        .into_iter()
        .filter(|r| matches!(abi, Abi::Windows) || !matches!(r, 6 | 7))
        .collect();
    for &register in &general {
        dynasm!(asm; .arch x64; mov Rq(register), QWORD (0x1234567800000000u64 + u64::from(register)) as i64);
    }
    for register in 6..16 {
        dynasm!(asm; .arch x64; pcmpeqd Rx(register), Rx(register));
    }
    let registers = match abi {
        Abi::SystemV => [7, 6, 2],
        Abi::Windows => [1, 2, 8],
    };
    for (&argument, register) in arguments.iter().zip(registers) {
        dynasm!(asm; .arch x64; mov Rq(register), QWORD argument as i64);
    }
    dynasm!(asm; .arch x64; mov rax, QWORD entry as i64; call rax; mov [rsp + 56], rax
        ; mov r10, QWORD observed.as_mut_ptr() as i64);
    for (index, &register) in general.iter().enumerate() {
        let offset = index as i32 * 8;
        dynasm!(asm; .arch x64; mov [r10 + offset], Rq(register));
    }
    if matches!(abi, Abi::Windows) {
        for register in 6..16 {
            let offset = 64 + (register - 6) as i32 * 16;
            dynasm!(asm; .arch x64; movdqu [r10 + offset], Rx(register));
        }
    }
    frame::restore(&mut asm, Abi::Windows, 64, u32::MAX);
    dynasm!(asm; .arch x64; mov rax, [rsp + 56]; add rsp, DWORD 296; ret);
    let probe = crate::x86_64::CodeStorage::new()
        .publish(&asm.finalize().unwrap())
        .unwrap();
    // SAFETY: probe owns the finalized System V fn() -> u64 body for this call.
    // Its caller retains the ABI-matched entry and embedded arguments; observed
    // remains writable at its embedded address until the synchronous return.
    let result = unsafe {
        let invoke: unsafe extern "sysv64" fn() -> u64 =
            std::mem::transmute(probe.ptr(dynasmrt::AssemblyOffset(0)));
        invoke()
    };
    for (index, register) in general.iter().enumerate() {
        assert_eq!(
            observed[index],
            0x1234567800000000 + u64::from(*register),
            "nonvolatile GPR {register}"
        );
    }
    if matches!(abi, Abi::Windows) {
        assert_eq!(&observed[8..], &[u64::MAX; 20]);
    }
    result
}
