use jinnxd_cpu::guest::{DecodedInstruction, ExecutionMode, GuestState, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn execute(state: &mut GuestState, word: u32) {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    DecodedInstruction::decode(state.mode, word)
        .unwrap()
        .execute(state, &memory, SystemRegisters::default())
        .unwrap();
}
fn halfwords(values: [u16; 8]) -> [u64; 2] {
    let mut bytes = [0; 16];
    for (chunk, value) in bytes.chunks_exact_mut(2).zip(values) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    [
        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..].try_into().unwrap()),
    ]
}

#[test]
fn a32_integer_add_wraps_bytes_and_keeps_adjacent_d() {
    for (mode, word) in [
        (ExecutionMode::Arm, 0xf2020804),
        (ExecutionMode::Thumb, 0x0804ef02),
    ] {
        let mut state = GuestState {
            mode,
            ..Default::default()
        };
        state.registers.v[0] = [0, 0x1122334455667788];
        state.registers.v[1] = [0xff00fe01807f0203, 0];
        state.registers.v[2] = [0x010102ff8080ff01, 0];
        execute(&mut state, word);
        assert_eq!(
            state.registers.v[0],
            [0x0001000000ff0104, 0x1122334455667788]
        );
        assert_eq!(state.registers.v[1], [0xff00fe01807f0203, 0]);
        assert_eq!(state.registers.v[2], [0x010102ff8080ff01, 0]);
    }
}

#[test]
fn integer_accumulate_selects_high_halfword_and_lanes() {
    let mut state = GuestState::default();
    state.registers.v[7] = halfwords([100, 200, 300, 400, 500, 600, 700, 800]);
    state.registers.v[19] = halfwords([1, 2, 3, 4, 5, 6, 7, 8]);
    state.registers.v[13] = halfwords([11, 12, 13, 14, 15, 16, 17, 9]);
    execute(&mut state, 0x6f7d0a67); // MLA V7.8H,V19.8H,V13.H[7]
    assert_eq!(
        state.registers.v[7],
        halfwords([109, 218, 327, 436, 545, 654, 763, 872])
    );
    assert_eq!(
        state.registers.v[13],
        halfwords([11, 12, 13, 14, 15, 16, 17, 9])
    );
}

#[test]
fn integer_scalar_pair_sum_and_across_max_clear_unused_lanes() {
    let mut state = GuestState::default();
    state.registers.v[13] = [u64::MAX, 2];
    state.registers.v[7] = [u64::MAX; 2];
    execute(&mut state, 0x5ef1b9a7); // ADDP D7,V13.2D
    assert_eq!(state.registers.v[7], [1, 0]);
    state.registers.v[13] = [0x807f01fe00ff0203, 0x8081828384858604];
    execute(&mut state, 0x4e30a9a7); // SMAXV B7,V13.16B
    assert_eq!(state.registers.v[7], [0x7f, 0]);
}

#[test]
fn arm_bit_select_uses_old_mask_and_snapshots_aliased_input() {
    let mut state = GuestState {
        mode: ExecutionMode::Arm,
        ..Default::default()
    };
    state.registers.v[0] = [0xff00ff00ff00ff00, 0xdeadbeef01234567];
    state.registers.v[1] = [0x123456789abcdef0, 0];
    execute(&mut state, 0xf3120110); // VBSL D0,D2,D0
    assert_eq!(
        state.registers.v[0],
        [0x120056009a00de00, 0xdeadbeef01234567]
    );
}

#[test]
fn population_and_leading_counts_are_lane_results() {
    let mut state = GuestState::default();
    state.registers.v[13] = [0xff7f010080aa55fe, 0];
    execute(&mut state, 0x0e2059a7); // CNT V7.8B,V13.8B
    assert_eq!(state.registers.v[7], [0x0807010001040407, 0]);
    execute(&mut state, 0x0e2049a7); // CLS V7.8B,V13.8B
    assert_eq!(state.registers.v[7], [0x0700060700000006, 0]);
}

#[test]
fn compiler_admits_integer_neighbors_after_scalar_prefix() {
    use jinnxd_cpu::guest::SemanticOptions;
    use jinnxd_cpu::x86_64::compiler::{CompiledGraph, Optimization};
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let mut covered = std::collections::HashSet::new();
    for line in include_str!("data/guest-vector-widening-decode.tsv")
        .lines()
        .chain(include_str!("data/guest-vector-fixed-shift-decode.tsv").lines())
        .chain(include_str!("data/guest-vector-shift-decode.tsv").lines())
    {
        let fields: Vec<_> = line.split('\t').collect();
        if fields[2] == "Und" {
            continue;
        }
        let mode = match fields[0] {
            "a64" => ExecutionMode::A64,
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        };
        let word = u32::from_str_radix(fields[1], 16).unwrap();
        let (prefix, width): (u32, usize) = match mode {
            ExecutionMode::A64 => (0xd2800020, 4),
            ExecutionMode::Arm => (0xe3a00001, 4),
            ExecutionMode::Thumb => (0x2001, 2),
        };
        let mut bytes = prefix.to_le_bytes()[..width].to_vec();
        bytes.extend_from_slice(&word.to_le_bytes());
        let code = CompiledGraph::compile(
            0x1000,
            0x1000,
            mode,
            &bytes,
            SemanticOptions::SSE2_FAST_FP,
            Optimization::Baseline,
        )
        .unwrap_or_else(|error| panic!("native integer neighbor: {mode:?} {word:08x}: {error}"));
        let initial = GuestState {
            pc: 0x1000,
            mode,
            registers: {
                let mut registers = jinnxd_cpu::a64::A64State::default();
                registers.v = std::array::from_fn(|i| {
                    [0x0102030405060708 + i as u64, 0xfedcba9876543210 - i as u64]
                });
                registers
            },
            ..Default::default()
        };
        let mut expected = initial.clone();
        DecodedInstruction::decode(mode, prefix)
            .unwrap()
            .execute(&mut expected, &memory, SystemRegisters::default())
            .unwrap();
        DecodedInstruction::decode(mode, word)
            .unwrap()
            .execute(&mut expected, &memory, SystemRegisters::default())
            .unwrap();
        let mut actual = initial;
        code.execute(&mut actual).unwrap();
        assert_eq!(
            actual, expected,
            "native integer neighbor: {mode:?} {word:08x}"
        );
        covered.insert((mode, fields[2]));
    }
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        for family in [
            "Vaddl", "Vmull", "Vpadal", "Vshll", "Vuzp", "Vdup", "Vmovn", "Vshr", "Vshl", "Vshrn",
            "Vqrshrn", "Vmovl",
        ] {
            assert!(
                covered.contains(&(mode, family)),
                "missing native {mode:?} {family}"
            );
        }
    }
}

thread_local! { static ALLOCATIONS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) }; }
struct CountingAllocator;
// SAFETY: The allocation layout and ownership pass unchanged to System.
unsafe impl std::alloc::GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| {
            if let Some(value) = count.get() {
                count.set(Some(value + 1));
            }
        });
        unsafe { std::alloc::System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| {
            if let Some(value) = count.get() {
                count.set(Some(value + 1));
            }
        });
        unsafe { std::alloc::System.realloc(pointer, layout, size) }
    }
}
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn recorded_integer_vector_views_execute_without_allocations() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let shift_fixture = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-vector-shift-decode.tsv"
    ))
    .unwrap();
    let high_narrow_fixture = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-vector-high-narrow-decode.tsv"
    ))
    .unwrap();
    let instructions: Vec<_> = include_str!("data/guest-vector-integer-decode.tsv")
        .lines()
        .chain(include_str!("data/guest-vector-saturation-decode.tsv").lines())
        .chain(include_str!("data/guest-vector-narrowing-decode.tsv").lines())
        .chain(include_str!("data/guest-vector-widening-decode.tsv").lines())
        .chain(include_str!("data/guest-vector-fixed-shift-decode.tsv").lines())
        .chain(shift_fixture.lines())
        .chain(high_narrow_fixture.lines())
        .map(|line| {
            let f: Vec<_> = line.split('\t').collect();
            let mode = match f[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            (
                mode,
                DecodedInstruction::decode(mode, u32::from_str_radix(f[1], 16).unwrap()).unwrap(),
            )
        })
        .collect();
    let mut state = GuestState::default();
    state.registers.v = [[0x800000007fffffff, 0x0102030405060708]; 32];
    ALLOCATIONS.with(|count| count.set(Some(0)));
    for _ in 0..32 {
        for (mode, instruction) in &instructions {
            state.mode = *mode;
            instruction
                .execute(&mut state, &memory, SystemRegisters::default())
                .unwrap();
        }
    }
    let allocations = ALLOCATIONS.with(|count| count.replace(None).unwrap());
    assert_eq!(allocations, 0);
    assert_ne!(state.pc, 0);
}
