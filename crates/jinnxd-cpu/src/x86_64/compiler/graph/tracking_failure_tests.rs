use super::super::{call_convention::CONVENTION, memory::AccessStrategy};
use super::*;
use crate::x86_64::compiler::tests_helpers::native_memory::{self, NativeMemory};
use jinnxd_memory::{GuestBacking, MemoryTracker, PAGE_SIZE};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
const PAGE: usize = PAGE_SIZE as usize;

fn mapping() -> (GuestBacking, MemoryTracker, Arc<NativeMemory>) {
    let backing = GuestBacking::new(3 * PAGE).unwrap();
    let mut owner = native_memory::space(backing.clone(), 8 * PAGE).unwrap();
    owner.map((4 * PAGE) as u64, 0, (2 * PAGE) as u64).unwrap();
    let tracker = MemoryTracker::new(0, 8 * PAGE_SIZE).unwrap();
    tracker.notify_map(4 * PAGE_SIZE, 2 * PAGE_SIZE).unwrap();
    let mapping = Arc::new(
        // SAFETY: this fixture retains the owner without replacing its storage;
        // mapping transitions use the registration until all native views retire.
        unsafe { NativeMemory::register(tracker.clone(), Arc::new(Mutex::new(owner))) }.unwrap(),
    );
    (backing, tracker, mapping)
}

fn compile_transfer(
    bytes: Arc<[u8]>,
    tier: Optimization,
    abi: Abi,
    memory: Option<jinnxd_memory::NativeMemoryView>,
    access: AccessStrategy,
) -> CompiledGraph {
    let options = SemanticOptions::SSE2_FAST_FP;
    let guest = decode::discover_linked(0x1000, 0x1000, ExecutionMode::A64, &bytes, options, 10)
        .unwrap()
        .0;
    let mut graph = EncodedGraph::compile(
        0x1000,
        ExecutionMode::A64,
        options,
        tier,
        abi,
        Some(10),
        false,
        memory,
        None,
        ir::Debugging::Off,
        &guest,
        access,
    )
    .unwrap()
    .publish(None)
    .unwrap();
    graph.source = Some(Source {
        base: 0x1000,
        bytes,
        options,
    });
    graph
}

#[test]
fn tracking_failures_stop_native_and_checked_transfers() {
    use jinnxd_memory::{GuestMemory, GuestMemoryError};
    for access in [AccessStrategy::Direct, AccessStrategy::Checked] {
        let checked = access == AccessStrategy::Checked;
        for word in [0xf9400020u32, 0xc85f7c20] {
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let (backing, tracker, memory) = mapping();
                    let value = 0x8877665544332211u64;
                    backing.write(0, &value.to_le_bytes()).unwrap();
                    backing.write(PAGE_SIZE, &[0xcc; 8]).unwrap();
                    let handle = tracker
                        .begin_tracking(
                            4 * PAGE_SIZE,
                            PAGE_SIZE,
                            0,
                            jinnxd_memory::RegionFlags::NONE,
                        )
                        .unwrap();
                    let calls = Arc::new(AtomicUsize::new(0));
                    handle
                        .register_fallible_action(Some(Arc::new({
                            let calls = calls.clone();
                            move |_, _| {
                                calls.fetch_add(1, Ordering::SeqCst);
                                Err(Box::new(std::io::Error::other("readback cancelled")))
                            }
                        })))
                        .unwrap();
                    let bytes = [word, 0xf9000040, 0xd4000001]
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect::<Vec<_>>();
                    let view = memory.native_view();
                    let graph = compile_transfer(bytes.into(), tier, abi, view, access);
                    assert_eq!(graph.plan.checked_memory, checked);
                    for _ in 0..2 {
                        let mut state = GuestState {
                            pc: 0x1000,
                            ..Default::default()
                        };
                        state.registers.x[1] = 4 * PAGE_SIZE;
                        state.registers.x[2] = 5 * PAGE_SIZE;
                        state.registers.set_fpcr((3 << 22) | (1 << 24));
                        let mut before = 0u32;
                        // SAFETY: the separate DWORD is writable; STMXCSR only snapshots host state.
                        unsafe {
                            std::arch::asm!("stmxcsr [{0}]", in(reg) &mut before, options(nostack))
                        };
                        let failure = graph
                            .execute_with_memory(&mut state, memory.as_ref())
                            .unwrap_err();
                        let mut after = 0u32;
                        unsafe {
                            std::arch::asm!("stmxcsr [{0}]", in(reg) &mut after, options(nostack))
                        };
                        assert_eq!(before, after);
                        assert!(
                            matches!(failure.fault, crate::guest::SemanticFault::MemoryAccess {
                            address, bytes: 8, write: false, error: GuestMemoryError::Tracking(_),
                        } if address == 4 * PAGE_SIZE),
                            "{checked}/{word:x}/{abi:?}/{tier:?}"
                        );
                        assert_eq!(state.pc, 0x1000);
                        let mut output = [0; 8];
                        backing.read(PAGE_SIZE, &mut output).unwrap();
                        assert_eq!(
                            output, [0xcc; 8],
                            "failed load must not reach following store"
                        );
                    }
                    assert_eq!(calls.load(Ordering::SeqCst), 2);
                    drop(handle);
                    let mut state = GuestState {
                        pc: 0x1000,
                        ..Default::default()
                    };
                    state.registers.x[1] = 4 * PAGE_SIZE;
                    state.registers.x[2] = 5 * PAGE_SIZE;
                    graph
                        .execute_with_memory(&mut state, memory.as_ref())
                        .unwrap();
                    let mut output = [0; 8];
                    memory.read(5 * PAGE_SIZE, &mut output).unwrap();
                    assert_eq!(u64::from_le_bytes(output), value);
                }
            }
        }
    }
}

#[test]
fn cached_access_strategy_preserves_tracking_failures() {
    use jinnxd_memory::GuestMemoryError;
    let (_backing, tracker, memory) = mapping();
    let bytes: Arc<[u8]> = [0xf9400020u32, 0xf9000040, 0xd4000001]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>()
        .into();
    let options = SemanticOptions::SSE2_FAST_FP;
    for access in [AccessStrategy::Direct, AccessStrategy::Checked] {
        let checked = access == AccessStrategy::Checked;
        let mut graph = compile_transfer(
            bytes.clone(),
            Optimization::Optimized,
            Abi::SystemV,
            memory.native_view(),
            access,
        );
        if !checked {
            let landing = graph.plan.accesses[0].landing;
            graph.plan.accesses[0].landing = u32::MAX;
            let mut malformed = Vec::new();
            graph.export_native(&mut malformed);
            graph.plan.accesses[0].landing = landing;
            assert!(matches!(
                CompiledGraph::import_native(
                    &malformed,
                    0,
                    0x1000,
                    ExecutionMode::A64,
                    Abi::SystemV,
                    super::Source {
                        base: 0x1000,
                        bytes: bytes.clone(),
                        options
                    },
                    10,
                    graph.host_entry.clone(),
                    memory.native_view(),
                    None,
                    AccessStrategy::select(),
                ),
                Err(CompileError::Artifact(_))
            ));
            assert!(AccessStrategy::select() == AccessStrategy::Direct);
        }
        let mut artifact = Vec::new();
        graph.export_native(&mut artifact);
        if !checked {
            assert!(matches!(
                CompiledGraph::import_native(
                    &artifact,
                    0,
                    0x1000,
                    ExecutionMode::A64,
                    Abi::SystemV,
                    super::Source {
                        base: 0x1000,
                        bytes: bytes.clone(),
                        options
                    },
                    10,
                    graph.host_entry.clone(),
                    memory.native_view(),
                    None,
                    AccessStrategy::Checked,
                ),
                Err(crate::x86_64::CompileError::NativeLandingUnavailable)
            ));
        }
        let imported = CompiledGraph::import_native(
            &artifact,
            0,
            0x1000,
            ExecutionMode::A64,
            Abi::SystemV,
            super::Source {
                base: 0x1000,
                bytes: bytes.clone(),
                options,
            },
            10,
            graph.host_entry.clone(),
            memory.native_view(),
            None,
            AccessStrategy::select(),
        )
        .unwrap();
        assert_eq!(imported.plan.checked_memory, checked);
        let tracked = tracker
            .begin_tracking(
                4 * PAGE_SIZE,
                PAGE_SIZE,
                0,
                jinnxd_memory::RegionFlags::NONE,
            )
            .unwrap();
        tracked
            .register_fallible_action(Some(Arc::new(|_, _| {
                Err(Box::new(std::io::Error::other("cached readback cancelled")))
            })))
            .unwrap();
        let mut state = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        state.registers.x[1] = 4 * PAGE_SIZE;
        state.registers.x[2] = 5 * PAGE_SIZE;
        let failure = imported
            .execute_with_memory(&mut state, memory.as_ref())
            .unwrap_err();
        assert!(matches!(
            failure.fault,
            crate::guest::SemanticFault::MemoryAccess {
                error: GuestMemoryError::Tracking(_),
                ..
            }
        ));
        drop(tracked);
        let mut old = artifact;
        old[..8].copy_from_slice(b"JNCODP06");
        let checksum = old.len() - 16;
        let hash = xxhash_rust::xxh3::xxh3_128(&old[..checksum]);
        old[checksum..].copy_from_slice(&hash.to_le_bytes());
        assert!(
            CompiledGraph::import_native(
                &old,
                0,
                0x1000,
                ExecutionMode::A64,
                Abi::SystemV,
                super::Source {
                    base: 0x1000,
                    bytes: bytes.clone(),
                    options
                },
                10,
                graph.host_entry.clone(),
                memory.native_view(),
                None,
                AccessStrategy::select(),
            )
            .is_err()
        );
    }
}

#[test]
fn failed_wide_reads_and_stores_preserve_backing() {
    use jinnxd_memory::GuestMemoryError;
    for access in [AccessStrategy::Direct, AccessStrategy::Checked] {
        let checked = access == AccessStrategy::Checked;
        // Ordinary store, pair load crossing a page, vector load crossing a
        // page, and the CMPXCHG16B implementations of a pair load/store.
        for (word, cross_page, width, write) in [
            (0xf9000020u32, false, 8, true),
            (0xa9400c20, true, 8, false),
            (0x3dc00020, true, 16, false),
            (0xc87f0c20, false, 16, false),
            (0xc8240c20, false, 16, true),
        ] {
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let (backing, tracker, memory) = mapping();
                    backing.write(0, &vec![0x11; 2 * PAGE]).unwrap();
                    let protected = if cross_page {
                        5 * PAGE_SIZE
                    } else {
                        4 * PAGE_SIZE
                    };
                    let address = if cross_page {
                        protected - 8
                    } else {
                        protected + 16
                    };
                    let handle = tracker
                        .begin_tracking(protected, PAGE_SIZE, 0, jinnxd_memory::RegionFlags::NONE)
                        .unwrap();
                    handle
                        .register_fallible_action(Some(Arc::new(|_, _| {
                            Err(Box::new(std::io::Error::other("wide readback cancelled")))
                        })))
                        .unwrap();
                    let bytes = [word, 0xf9000040, 0xd4000001]
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect::<Vec<_>>();
                    let graph =
                        compile_transfer(bytes.into(), tier, abi, memory.native_view(), access);
                    let mut state = GuestState {
                        pc: 0x1000,
                        ..Default::default()
                    };
                    state.registers.x[0] = 0xdeadbeef;
                    state.registers.x[1] = address;
                    state.registers.x[2] = 4 * PAGE_SIZE + 128;
                    state.registers.x[3] = 0xfeedface;
                    state.exclusive.address =
                        address & crate::guest::ExclusiveMonitor::ADDRESS_MASK;
                    state.exclusive.value = u128::from_le_bytes([0x11; 16]);
                    let failure = graph
                        .execute_with_memory(&mut state, memory.as_ref())
                        .unwrap_err();
                    let expected_address = if checked && word != 0xa9400c20 {
                        address
                    } else {
                        address.max(protected)
                    };
                    assert!(
                        matches!(failure.fault, crate::guest::SemanticFault::MemoryAccess {
                        address: failed, bytes, write: stored, error: GuestMemoryError::Tracking(_),
                    } if failed == expected_address && bytes == width && stored == write),
                        "{word:x}/{checked}/{abi:?}/{tier:?}"
                    );
                    let mut output = vec![0; 2 * PAGE];
                    backing.read(0, &mut output).unwrap();
                    assert_eq!(output, vec![0x11; 2 * PAGE]);
                }
            }
        }
    }
}

#[test]
fn terminal_native_read_returns_through_allocated_frames() {
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let (_backing, tracker, memory) = mapping();
            let mut words = Vec::new();
            for register in 3..30 {
                words.push(0x91000400 | (register << 5) | register);
            }
            let failed_pc = 0x1000 + words.len() as u64 * 4;
            words.push(0xf9400020);
            for register in 3..30 {
                words.push(0x8b000000 | (register << 16));
            }
            words.extend([0xf9000040, 0xd65f03c0]);
            let bytes = words
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            let graph = CompiledGraph::compile_linked_owned(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                bytes.into(),
                SemanticOptions::SSE2_FAST_FP,
                tier,
                100,
                abi,
                false,
                None,
                memory.native_view(),
            )
            .unwrap();
            let graph = graph.with_entry_nonvolatile_writes(10, 10, 0x55667788);
            // Optimized units take context homes and the compact frame where the host's
            // register-passing convention has its poll stub.
            if tier == Optimization::Optimized && CONVENTION.poll_stub(abi) {
                assert!(graph.plan.context_homes);
                assert!(graph.plan.layout == super::frame::Frame::Compact);
            }
            let handle = tracker
                .begin_tracking(
                    4 * PAGE_SIZE,
                    PAGE_SIZE,
                    0,
                    jinnxd_memory::RegionFlags::NONE,
                )
                .unwrap();
            handle
                .register_fallible_action(Some(Arc::new(|_, _| {
                    Err(Box::new(std::io::Error::other(
                        "spilled readback cancelled",
                    )))
                })))
                .unwrap();
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.x = std::array::from_fn(|index| 0x88770000 + index as u64);
            state.registers.x[1] = 4 * PAGE_SIZE;
            state.registers.x[2] = 5 * PAGE_SIZE;
            state.registers.x[30] = 0;
            let failure = graph
                .execute_with_memory(&mut state, memory.as_ref())
                .unwrap_err();
            assert!(matches!(
                failure.fault,
                crate::guest::SemanticFault::MemoryAccess { .. }
            ));
            assert_eq!(
                state.pc, failed_pc,
                "terminal snapshot identifies the actual access"
            );
        }
    }
}

/// An LSE access across its 16-byte region in a unit without host calls,
/// such as a leaf atomic function, which runs in a compact frame, leaves with
/// the alignment fault and its registers intact.
#[test]
fn compact_lse_alignment_fault_leaves_with_the_fault() {
    let options = SemanticOptions {
        guest_features: crate::guest::GuestFeatures::nx2(),
        ..SemanticOptions::SSE2_FAST_FP
    };
    // LDADDAL W1, W0, [X0]; RET.
    let words = [0xb8e1_0000u32, 0xd65f_03c0];
    let bytes: Arc<[u8]> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let (_backing, _tracker, memory) = mapping();
            let graph = CompiledGraph::compile_linked_owned(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                bytes.clone(),
                options,
                tier,
                100,
                abi,
                false,
                None,
                memory.native_view(),
            )
            .unwrap();
            if tier == Optimization::Optimized && CONVENTION.poll_stub(abi) {
                assert!(graph.plan.layout == super::frame::Frame::Compact);
            }
            let address = 4 * PAGE_SIZE + 0x80e;
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            state.registers.x = std::array::from_fn(|index| 0x88770000 + index as u64);
            state.registers.x[0] = address;
            state.registers.x[30] = 0;
            let initial = state.clone();
            let failure = graph
                .execute_with_memory(&mut state, memory.as_ref())
                .unwrap_err();
            assert!(
                matches!(
                    failure.fault,
                    crate::guest::SemanticFault::UnsupportedAtomicAlignment {
                        pc: 0x1000,
                        address: faulting,
                        bytes: 4,
                    } if faulting == address
                ),
                "{abi:?}/{tier:?}: {:?}",
                failure.fault
            );
            assert_eq!(state, initial, "{abi:?}/{tier:?}");
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn unadmitted_faults_and_unexpected_panics_remain_fatal() {
    use std::os::unix::process::ExitStatusExt;
    for mode in ["host", "callback-panic", "accessor-panic"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "x86_64::compiler::graph::tracking_failure_tests::tracking_fault_fatal_child",
                "--nocapture",
            ])
            .env("JINNXD_TRACKING_FATAL_MODE", mode)
            .output()
            .unwrap();
        assert!(String::from_utf8_lossy(&output.stderr).contains("enter tracking fatal boundary"));
        // A panicking checked accessor aborts; the other host faults reach
        // the previous SIGSEGV disposition.
        let expected = if mode == "accessor-panic" {
            libc::SIGABRT
        } else {
            libc::SIGSEGV
        };
        assert_eq!(
            output.status.signal(),
            Some(expected),
            "{mode}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn tracking_fault_fatal_child() {
    use jinnxd_memory::{GuestMemory, GuestMemoryError, NativeMemoryAccess};
    let Ok(mode) = std::env::var("JINNXD_TRACKING_FATAL_MODE") else {
        return;
    };
    let (_backing, tracker, memory) = mapping();
    let handle = tracker
        .begin_tracking(
            4 * PAGE_SIZE,
            PAGE_SIZE,
            0,
            jinnxd_memory::RegionFlags::NONE,
        )
        .unwrap();
    if mode == "callback-panic" {
        handle
            .register_action(Some(Arc::new(|_, _| panic!("unexpected tracking panic"))))
            .unwrap();
    } else {
        handle
            .register_fallible_action(Some(Arc::new(|_, _| {
                Err(Box::new(std::io::Error::other("explicit tracking failure")))
            })))
            .unwrap();
    }
    eprintln!("enter tracking fatal boundary: {mode}");
    if mode == "host" {
        let _registered = CompiledGraph::compile_linked_owned(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            0xf9400020u32.to_le_bytes().into(),
            SemanticOptions::SSE2_FAST_FP,
            Optimization::Optimized,
            1,
            Abi::SystemV,
            false,
            None,
            memory.native_view(),
        )
        .unwrap();
        unsafe fn selected(context: *mut (), _: NativeMemoryAccess, _: u64, _: GuestMemoryError) {
            // SAFETY: this scoped writable flag remains live through the attempted access.
            unsafe {
                *context.cast::<bool>() = true;
            }
        }
        let mut called = false;
        let view = memory.native_view().unwrap();
        // SAFETY: the flag remains live and only this thread can touch it. The
        // Rust load below is outside all registered generated access spans.
        let _scope = unsafe {
            jinnxd_memory::NativeFailureScope::enter(
                view.base(),
                (&mut called as *mut bool).cast(),
                selected,
                |_, _| false,
            )
        };
        unsafe {
            std::ptr::read_volatile((view.base() + 4 * PAGE) as *const u64);
        }
        panic!("unadmitted host access returned: {called}");
    }
    struct PanicMemory<'a>(&'a NativeMemory);
    impl GuestMemory for PanicMemory<'_> {
        fn native_view(&self) -> Option<jinnxd_memory::NativeMemoryView> {
            self.0.native_view()
        }
        fn read(&self, _: u64, _: &mut [u8]) -> Result<(), GuestMemoryError> {
            panic!("unexpected accessor panic")
        }
        fn write(&self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
            self.0.write(address, bytes)
        }
        fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
            self.0.fetch_word(address)
        }
    }
    let view = (mode != "accessor-panic").then(|| memory.native_view().unwrap());
    let graph = CompiledGraph::compile_linked_owned(
        0x1000,
        0x1000,
        ExecutionMode::A64,
        0xf9400020u32.to_le_bytes().into(),
        SemanticOptions::SSE2_FAST_FP,
        Optimization::Optimized,
        1,
        Abi::SystemV,
        false,
        None,
        view,
    )
    .unwrap();
    let mut state = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    state.registers.x[1] = 4 * PAGE_SIZE;
    if mode == "accessor-panic" {
        graph
            .execute_with_memory(&mut state, &PanicMemory(memory.as_ref()))
            .unwrap();
    } else {
        graph
            .execute_with_memory(&mut state, memory.as_ref())
            .unwrap();
    }
    panic!("unexpected callback/accessor panic returned");
}
