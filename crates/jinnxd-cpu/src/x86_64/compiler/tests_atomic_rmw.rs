use super::*;
use crate::guest::{GuestEvent, GuestFeatures, GuestState, SemanticOptions, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn options() -> SemanticOptions {
    SemanticOptions {
        guest_features: GuestFeatures::nx2(),
        ..SemanticOptions::SSE2_FAST_FP
    }
}

#[test]
fn lse_snapshots_overlapping_registers_and_pair_halves() {
    let mut memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    memory.map(0x4000, 0, 4096).unwrap();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.sp = 0x4800;
    initial.registers.x = std::array::from_fn(|index| 0xfedc_ba98_0000_0000 | index as u64);
    initial.registers.update_nzcv(|flags| {
        flags.negative = true;
        flags.carry = true;
    });
    let mut cases = Vec::new();

    // W-pair operands truncate each half before packing, including upper poison bits.
    initial.registers.x[0] = 0x4800;
    initial.registers.x[1] = 0xfedc_ba98_1122_3344;
    initial.registers.x[2] = 0xfedc_ba98_5566_7788;
    initial.registers.x[3] = 0xfedc_ba98_99aa_bbcc;
    let mut expected = initial.clone();
    expected.registers.x[1] = 0x1122_3344;
    cases.push((
        0x0820_7c02u32,
        initial.clone(),
        expected,
        0x1122_3344_0000_4800u128,
        0x99aa_bbcc_5566_7788u128,
    ));

    // Register 31 in the last pair is zero; the same number as a base denotes SP.
    initial.registers.x[30] = 0x0123_4567_89ab_cdef;
    expected = initial.clone();
    cases.push((
        0x487e_ffe2,
        initial.clone(),
        expected,
        0x0123_4567_89ab_cdef,
        (u128::from(initial.registers.x[3]) << 64) | u128::from(initial.registers.x[2]),
    ));

    initial.registers.x[1] = 0x4800;
    expected = initial.clone();
    expected.registers.x[1] = 0xdead_beef;
    cases.push((
        0xc8e1_fc21,
        initial.clone(),
        expected,
        0xdead_beef,
        0xdead_beef,
    ));
    expected = initial.clone();
    expected.registers.x[1] = 0x77;
    cases.push((0xf8e1_8021, initial.clone(), expected, 0x77, 0x4800));

    initial.registers.x[2] = 0xfedc_ba98_7f01_ff01;
    expected = initial.clone();
    expected.registers.x[2] = 0x80;
    cases.push((
        0x3822_4022,
        initial.clone(),
        expected,
        0x807f_ff01_80ff_7f80,
        0x807f_ff01_80ff_7f01,
    ));

    for (word, initial, mut expected, before, after) in cases {
        expected.pc += 4;
        memory.write(0x4800, &before.to_le_bytes()).unwrap();
        let mut actual = initial.clone();
        let event = DecodedInstruction::decode(ExecutionMode::A64, word)
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap();
        assert!(matches!(event.event, Some(GuestEvent::Undefined { .. })));
        assert_eq!(actual.registers, initial.registers);
        assert_eq!(memory.atomic_read(0x4800, 16).unwrap(), before);
        let mut actual = initial.clone();
        DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options())
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!(actual, expected, "interpreter {word:08x}");
        assert_eq!(memory.atomic_read(0x4800, 16).unwrap(), after);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                memory.write(0x4800, &before.to_le_bytes()).unwrap();
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &word.to_le_bytes(),
                    options(),
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                code.execute_with_memory(&mut actual, &memory).unwrap();
                assert_eq!(actual, expected, "{word:08x}/{abi:?}/{tier:?}");
                assert_eq!(memory.atomic_read(0x4800, 16).unwrap(), after);
            }
        }
    }
    for word in [0x0821_7c02, 0x0820_7c03] {
        let mut actual = initial.clone();
        let event = DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options())
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap();
        assert!(matches!(event.event, Some(GuestEvent::Undefined { .. })));
        assert_eq!(actual.registers, initial.registers);
    }
}

#[test]
fn atomic_alignment_fault_preserves_prefix_and_access_state() {
    use crate::guest::SemanticFault;

    let mut memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    memory.map(0x4000, 0, 4096).unwrap();
    let before = [0x35; 32];
    memory.write(0x4800, &before).unwrap();
    // LSE accesses crossing a 16-byte region, then LDXP X4, X5, [X0] and
    // STXP W8, X4, X5, [X0] on a misaligned pair, which faults like the LSE
    // cases.
    for (word, address, bytes) in [
        (0xf822_0004u32, 0x4809, 8),
        (0x4820_7c04, 0x4808, 16),
        (0xc87f_1404, 0x4808, 16),
        (0xc828_1404, 0x4808, 16),
    ] {
        let words = [0xd280_00e6, word]; // MOV X6, #7 precedes the faulting access.
        let code_bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let mut initial = GuestState {
            pc: 0x1000,
            ..Default::default()
        };
        initial.registers.x = std::array::from_fn(|index| 0xfeed_0000 | index as u64);
        initial.registers.x[0] = address;
        initial.exclusive.address = 0x4800;
        initial.exclusive.value = 0x3535;
        let mut expected = initial.clone();
        expected.pc = 0x1004;
        expected.registers.x[6] = 7;
        let check = |fault, actual: &GuestState| {
            assert!(matches!(fault, SemanticFault::UnsupportedAtomicAlignment {
                pc: 0x1004, address: observed, bytes: width,
            } if observed == address && width == bytes));
            assert_eq!(actual, &expected);
            let mut after = [0; 32];
            memory.read(0x4800, &mut after).unwrap();
            assert_eq!(after, before);
        };
        let mut actual = initial.clone();
        DecodedInstruction::decode_with_options(ExecutionMode::A64, words[0], options())
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap();
        let fault = DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options())
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap_err();
        check(fault, &actual);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &code_bytes,
                    options(),
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                let fault = code.execute_with_memory(&mut actual, &memory).unwrap_err();
                check(fault.fault, &actual);
            }
        }
    }
}

#[test]
fn lse_updates_serialize_across_concurrent_memory_aliases() {
    const UPDATES: usize = 500;
    let mut memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    memory.map(0x4000, 0, 4096).unwrap();
    memory.map(0x5000, 0, 4096).unwrap();
    let start = std::sync::Barrier::new(4);
    let mut observed = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..4)
            .map(|worker| {
                let memory = &memory;
                let start = &start;
                scope.spawn(move || {
                    let word = 0xf8e1_0002u32;
                    let decoded = DecodedInstruction::decode_with_options(
                        ExecutionMode::A64,
                        word,
                        options(),
                    )
                    .unwrap();
                    let tier = if worker == 1 {
                        Optimization::Baseline
                    } else {
                        Optimization::Optimized
                    };
                    let graph = CompiledGraph::compile(
                        0x1000,
                        0x1000,
                        ExecutionMode::A64,
                        &word.to_le_bytes(),
                        options(),
                        tier,
                    )
                    .unwrap();
                    let mut state = GuestState::default();
                    state.registers.x[0] = if worker & 1 == 0 { 0x4800 } else { 0x5800 };
                    state.registers.x[1] = 1;
                    let mut observed = Vec::with_capacity(UPDATES);
                    start.wait();
                    for _ in 0..UPDATES {
                        state.pc = 0x1000;
                        if worker == 0 {
                            decoded
                                .execute(&mut state, memory, SystemRegisters::default())
                                .unwrap();
                        } else {
                            graph.execute_with_memory(&mut state, memory).unwrap();
                        }
                        observed.push(state.registers.x[2]);
                    }
                    observed
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>()
    });
    observed.sort_unstable();
    assert_eq!(observed, (0..(UPDATES * 4) as u64).collect::<Vec<_>>());
    assert_eq!(
        memory.atomic_read(0x4800, 8).unwrap(),
        (UPDATES * 4) as u128
    );
}

/// Inline LSE accesses on a native mapping, against the Arm pseudocode.
mod inline {
    use super::*;
    use crate::guest::SemanticFault;
    use crate::x86_64::compiler::tests_helpers::native_memory::NativeMemory;
    use crate::x86_64::compiler::tests_memory::native_mapping::mapping;
    use jinnxd_memory::{GuestBacking, PAGE_SIZE};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    /// The fixture maps guest pages 4 and 5 to backing pages 0 and 1.
    const DATA: u64 = 4 * PAGE_SIZE + 0x800;

    #[derive(Clone, Copy)]
    enum Kind {
        /// LD<op> or SWP, with its o3:opc field.
        Load(u32),
        Compare,
        ComparePair,
    }
    impl Kind {
        fn bytes(self, size: u32) -> usize {
            match self {
                Self::ComparePair => 8 << size,
                _ => 1 << size,
            }
        }
        /// Bits per register operand.
        fn bits(self, size: u32) -> u32 {
            match self {
                Self::ComparePair => 32 << size,
                _ => 8 << size,
            }
        }
    }

    /// `ordering` bit 0 selects acquire and bit 1 release.
    fn encode(kind: Kind, size: u32, ordering: u32, [rs, rt, rn]: [u32; 3]) -> u32 {
        let (acquire, release) = (ordering & 1, ordering >> 1);
        let common = size << 30 | rs << 16 | rn << 5 | rt;
        match kind {
            Kind::Load(operation) => {
                0x3820_0000 | common | acquire << 23 | release << 22 | operation << 12
            }
            Kind::Compare => 0x08a0_7c00 | common | acquire << 22 | release << 15,
            Kind::ComparePair => 0x0820_7c00 | common | acquire << 22 | release << 15,
        }
    }

    fn register(state: &GuestState, register: u32) -> u64 {
        state
            .registers
            .x
            .get(register as usize)
            .copied()
            .unwrap_or(0)
    }

    fn set_register(state: &mut GuestState, register: u32, value: u64) {
        if let Some(slot) = state.registers.x.get_mut(register as usize) {
            *slot = value;
        }
    }

    /// The state after `kind` and the stored value, from the Arm pseudocode
    /// of LD<op>, SWP, CAS and CASP.
    fn architecture(
        kind: Kind,
        size: u32,
        [rs, rt, _]: [u32; 3],
        state: &GuestState,
        prior: u128,
    ) -> (GuestState, u128) {
        let bits = kind.bits(size);
        let mask = u64::MAX >> (64 - bits);
        let operand = |register_index: u32| {
            let value = |index| u128::from(register(state, index) & mask);
            match kind {
                Kind::ComparePair => value(register_index) | value(register_index + 1) << bits,
                _ => value(register_index),
            }
        };
        let mut after = state.clone();
        after.pc += 4;
        let mut result = |register_index: u32, value: u128| {
            set_register(&mut after, register_index, value as u64 & mask);
            if let Kind::ComparePair = kind {
                set_register(
                    &mut after,
                    register_index + 1,
                    (value >> bits) as u64 & mask,
                );
            }
        };
        let stored = match kind {
            Kind::Load(operation) => {
                result(rt, prior);
                let (old, value) = (prior as u64, operand(rs) as u64);
                let signed = |value: u64| (value << (64 - bits)) as i64;
                u128::from(match operation {
                    0 => old.wrapping_add(value) & mask,
                    1 => old & !value,
                    2 => old ^ value,
                    3 => old | value,
                    4 if signed(old) >= signed(value) => old,
                    5 if signed(old) <= signed(value) => old,
                    6 => old.max(value),
                    7 => old.min(value),
                    _ => value,
                })
            }
            Kind::Compare | Kind::ComparePair => {
                result(rs, prior);
                if prior == operand(rs) {
                    operand(rt)
                } else {
                    prior
                }
            }
        };
        (after, stored)
    }

    fn compile(
        word: u32,
        memory: &Arc<NativeMemory>,
        (abi, tier): (Abi, Optimization),
        inline: bool,
    ) -> CompiledGraph {
        CompiledGraph::compile_linked_owned(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            word.to_le_bytes().into(),
            options(),
            tier,
            1,
            abi,
            false,
            None,
            inline.then(|| memory.native_view().unwrap()),
        )
        .unwrap()
    }

    fn run(
        code: &CompiledGraph,
        state: &mut GuestState,
        memory: &Arc<NativeMemory>,
    ) -> Result<(), SemanticFault> {
        state.pc = 0x1000;
        code.execute_with_memory_and_system(state, memory.as_ref(), SystemRegisters::default())
            .map(|_| ())
            .map_err(|failure| failure.fault)
    }

    fn targets() -> impl Iterator<Item = (Abi, Optimization)> {
        [Abi::SystemV, Abi::Windows].into_iter().flat_map(|abi| {
            [Optimization::Baseline, Optimization::Optimized]
                .into_iter()
                .map(move |tier| (abi, tier))
        })
    }

    fn read(backing: &GuestBacking, address: u64, bytes: usize) -> u128 {
        let mut value = [0; 16];
        backing
            .read(address - 4 * PAGE_SIZE, &mut value[..bytes])
            .unwrap();
        u128::from_le_bytes(value)
    }

    fn write(backing: &GuestBacking, address: u64, bytes: usize, value: u128) {
        backing
            .write(address - 4 * PAGE_SIZE, &value.to_le_bytes()[..bytes])
            .unwrap();
    }

    /// Every operation, size and ordering, with boundary values, aliased and
    /// zero registers, SP as the base, and unaligned addresses inside a
    /// 16-byte region.
    #[test]
    fn inline_lse_matches_the_arm_pseudocode() {
        let (backing, _tracker, memory) = mapping();
        let single = [
            [1, 2, 0],
            [1, 31, 0],
            [31, 2, 0],
            [1, 1, 0],
            [1, 0, 0],
            [1, 2, 31],
        ];
        let pairs = [[2, 4, 0], [2, 30, 0], [0, 2, 4], [4, 4, 0], [6, 8, 31]];
        let kinds = (0..9)
            .map(|operation| (Kind::Load(operation), &single[..], 0..4))
            .chain([(Kind::Compare, &single[..], 0..4)])
            .chain([(Kind::ComparePair, &pairs[..], 0..2)]);
        let mut checked = 0;
        for (kind, registers, sizes) in kinds {
            for size in sizes {
                let (bytes, bits) = (kind.bytes(size), kind.bits(size));
                let mask = u64::MAX >> (64 - bits);
                let sign = 1 << (bits - 1);
                let values = [
                    (0, 1),
                    (mask, 1),
                    (sign, sign - 1),
                    (sign - 1, sign),
                    (0x5a5a_5a5a_5a5a_5a5a & mask, 0xa5a5_a5a5_a5a5_a5a5 & mask),
                    (0x8000_0000_0000_0001 & mask, 0x8000_0000_0000_0001 & mask),
                ];
                for (index, (prior, operand)) in values.into_iter().enumerate() {
                    let index = index + size as usize;
                    let operands = registers[index % registers.len()];
                    let [rs, rt, rn] = operands;
                    let offset = if index % 2 == 1 && rn != 31 && bytes < 16 {
                        (16 - bytes as u64) / 2 + 1
                    } else {
                        0
                    };
                    let address = DATA + offset;
                    let mut state = GuestState {
                        pc: 0x1000,
                        ..Default::default()
                    };
                    let poison = 0xbeef_u64.checked_shl(bits).unwrap_or(0);
                    state.registers.x = std::array::from_fn(|index| poison | index as u64);
                    state.registers.update_nzcv(|flags| {
                        flags.negative = true;
                        flags.carry = true;
                    });
                    let prior = match kind {
                        Kind::ComparePair => u128::from(prior) | u128::from(!prior & mask) << bits,
                        _ => u128::from(prior),
                    };
                    let split = |value: u128| [value as u64 & mask, (value >> bits) as u64 & mask];
                    match kind {
                        Kind::Load(_) => set_register(&mut state, rs, operand | poison),
                        Kind::Compare => {
                            // Every other case compares equal.
                            let expected = if index.is_multiple_of(2) {
                                prior as u64
                            } else {
                                operand
                            };
                            set_register(&mut state, rs, expected | poison);
                            set_register(&mut state, rt, operand | poison);
                        }
                        Kind::ComparePair => {
                            let expected = if index.is_multiple_of(2) {
                                prior
                            } else {
                                prior ^ 1 << bits
                            };
                            let value = u128::from(operand) | u128::from(prior as u64) << bits;
                            for (base, words) in [(rs, split(expected)), (rt, split(value))] {
                                set_register(&mut state, base, words[0] | poison);
                                set_register(&mut state, base + 1, words[1] | poison);
                            }
                        }
                    }
                    if rn == 31 {
                        state.registers.sp = address;
                    } else {
                        set_register(&mut state, rn, address);
                    }
                    let word = encode(kind, size, index as u32 % 4, operands);
                    let (expected, stored) = architecture(kind, size, operands, &state, prior);
                    for target in targets() {
                        let code = compile(word, &memory, target, true);
                        write(&backing, address, bytes, prior);
                        let mut actual = state.clone();
                        run(&code, &mut actual, &memory).unwrap();
                        assert_eq!(actual, expected, "{word:08x}/{target:?}");
                        assert_eq!(
                            read(&backing, address, bytes),
                            stored,
                            "{word:08x}/{target:?}"
                        );
                    }
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, (9 * 4 + 4 + 2) * 6);
    }

    /// A page whose tracking action runs on access (a pending GPU write) and
    /// a write-tracked page both resolve, and the access then completes on
    /// the current data.
    #[test]
    fn inline_lse_resolves_tracked_pages_and_retries() {
        // LDADD, a single locked instruction a retry must not apply twice,
        // and LDUMAX, a compare-exchange loop.
        let bytes = 8;
        for word in [0xf822_0003, 0xf822_6003] {
            for target in targets() {
                let (backing, tracker, memory) = mapping();
                let flushed = 0x0123_4567_89ab_cdefu128;
                let handle = tracker
                    .begin_tracking(
                        4 * PAGE_SIZE,
                        PAGE_SIZE,
                        0,
                        jinnxd_memory::RegionFlags::NONE,
                    )
                    .unwrap();
                let actions = Arc::new(AtomicUsize::new(0));
                handle
                    .register_action(Some(Arc::new({
                        let (backing, actions) = (backing.clone(), actions.clone());
                        move |_, _| {
                            write(&backing, DATA, bytes, flushed);
                            actions.fetch_add(1, Ordering::SeqCst);
                        }
                    })))
                    .unwrap();
                let mut state = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                state.registers.x[0] = DATA;
                state.registers.x[2] = 0x10;
                let (kind, size) = (Kind::Load(word >> 12 & 15), 3);
                let operands = [word >> 16 & 31, word & 31, word >> 5 & 31];
                let (expected, stored) = architecture(kind, size, operands, &state, flushed);
                let code = compile(word, &memory, target, true);
                run(&code, &mut state, &memory).unwrap();
                let context = format!("{word:08x}/{target:?}");
                assert_eq!(state, expected, "{context}");
                assert_eq!(read(&backing, DATA, bytes), stored, "{context}");
                assert_eq!(actions.load(Ordering::SeqCst), 1, "{context}");
                drop(handle);

                let handle = tracker
                    .begin_granular_tracking(
                        4 * PAGE_SIZE,
                        PAGE_SIZE,
                        Vec::new(),
                        PAGE_SIZE,
                        0,
                        jinnxd_memory::RegionFlags::NONE,
                    )
                    .unwrap();
                handle.query_modified(|_, _| {}).unwrap();
                let dirty = Arc::new(AtomicUsize::new(0));
                for child in handle.handles() {
                    child.register_dirty_event(Arc::new({
                        let dirty = dirty.clone();
                        move || {
                            dirty.fetch_add(1, Ordering::SeqCst);
                        }
                    }));
                }
                write(&backing, DATA, bytes, flushed);
                let mut state = GuestState {
                    pc: 0x1000,
                    ..expected
                };
                let (expected, stored) = architecture(kind, size, operands, &state, flushed);
                run(&code, &mut state, &memory).unwrap();
                assert_eq!(state, expected, "{context}");
                assert_eq!(read(&backing, DATA, bytes), stored, "{context}");
                assert_eq!(dirty.load(Ordering::SeqCst), 1, "{context}");
            }
        }
    }

    /// Accesses across a 16-byte region fault with `UnsupportedAtomicAlignment`
    /// at the access, and an access to an unmapped page with a write fault at
    /// its address; both leave memory and registers unchanged.
    /// `compact_lse_alignment_fault_leaves_with_the_fault` covers compact frames.
    #[test]
    fn inline_lse_faults_leave_state_unchanged() {
        let (backing, _tracker, memory) = mapping();
        memory
            .change_mapping(5 * PAGE_SIZE, PAGE_SIZE, false, |owner| {
                owner.unmap(5 * PAGE_SIZE, PAGE_SIZE)
            })
            .unwrap();
        let before = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
        write(&backing, DATA, 16, before);
        // LDADDH and SWP X across the region at DATA, and LDSET X unmapped.
        let unmapped = 5 * PAGE_SIZE + 8;
        for (word, address, bytes) in [
            (0x7822_0003, DATA + 15, 2),
            (0xf822_8003, DATA + 12, 8),
            (0xf822_3003, unmapped, 8),
        ] {
            for target in targets() {
                let mut state = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                state.registers.x[0] = address;
                state.registers.x[2] = 0x1234;
                let initial = state.clone();
                let code = compile(word, &memory, target, true);
                let fault = run(&code, &mut state, &memory).unwrap_err();
                let context = format!("{word:08x}/{target:?}: {fault:?}");
                let reported = match fault {
                    SemanticFault::UnsupportedAtomicAlignment {
                        pc: 0x1000,
                        address,
                        bytes,
                    } => (address, bytes),
                    SemanticFault::MemoryAccess {
                        address,
                        bytes,
                        write: true,
                        error: jinnxd_memory::GuestMemoryError::Unmapped { .. },
                    } if address == unmapped => (address, bytes),
                    _ => panic!("{context}"),
                };
                assert_eq!(reported, (address, bytes), "{context}");
                assert_eq!(state, initial, "{context}");
                assert_eq!(read(&backing, DATA, 16), before, "{context}");
                assert_eq!(read(&backing, DATA + 16, 16), 0, "{context}");
            }
        }
    }

    /// Inline and helper updates from several threads serialize: LDADD
    /// returns every count once, and each LDEOR thread sees only its own
    /// toggles of its bit, which a lost compare-exchange retry would break.
    #[test]
    fn inline_lse_updates_serialize_across_threads() {
        const UPDATES: u64 = 2000;
        let (backing, _tracker, memory) = mapping();
        let start = std::sync::Barrier::new(4);
        let counts = std::thread::scope(|scope| {
            let workers: Vec<_> = targets()
                .enumerate()
                .map(|(worker, target)| {
                    let (memory, start) = (&memory, &start);
                    scope.spawn(move || {
                        // LDADD X1, X2, [X0]; LDEOR X3, X4, [X5].
                        let inline = worker != 0;
                        let add = compile(0xf821_0002, memory, target, inline);
                        let toggle = compile(0xf823_20a4, memory, target, inline);
                        let mut state = GuestState::default();
                        state.registers.x[0] = DATA;
                        state.registers.x[1] = 1;
                        state.registers.x[3] = 1 << worker;
                        state.registers.x[5] = DATA + 8;
                        let mut counts = Vec::new();
                        start.wait();
                        for update in 0..UPDATES {
                            run(&add, &mut state, memory).unwrap();
                            counts.push(state.registers.x[2]);
                            run(&toggle, &mut state, memory).unwrap();
                            assert_eq!(state.registers.x[4] >> worker & 1, update & 1);
                        }
                        counts
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().unwrap())
                .collect::<Vec<_>>()
        });
        let mut counts = counts;
        counts.sort_unstable();
        assert_eq!(counts, (0..UPDATES * 4).collect::<Vec<_>>());
        assert_eq!(read(&backing, DATA, 8), u128::from(UPDATES * 4));
        assert_eq!(read(&backing, DATA + 8, 8), 0);
    }
}
