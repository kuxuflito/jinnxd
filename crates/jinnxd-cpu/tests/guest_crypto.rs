use jinnxd_cpu::guest::{DecodedInstruction, ExecutionMode, GuestState, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn execute(state: &mut GuestState, word: u32) {
    use jinnxd_cpu::{
        guest::SemanticOptions,
        x86_64::compiler::{CompiledGraph, Optimization},
    };
    let initial = state.clone();
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    DecodedInstruction::decode(ExecutionMode::A64, word)
        .unwrap()
        .execute(state, &memory, SystemRegisters::default())
        .unwrap();
    for tier in [Optimization::Baseline, Optimization::Optimized] {
        let code = CompiledGraph::compile(
            initial.pc,
            initial.pc,
            initial.mode,
            &word.to_le_bytes(),
            SemanticOptions::SSE2_FAST_FP,
            tier,
        )
        .unwrap();
        let mut actual = initial.clone();
        code.execute(&mut actual).unwrap();
        assert_eq!(&actual, state);
    }
}

fn bytes(hex: &str) -> [u64; 2] {
    let mut bytes = [0; 16];
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap();
    }
    [
        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..].try_into().unwrap()),
    ]
}
fn pack(words: [u32; 4]) -> [u64; 2] {
    [
        u64::from(words[0]) | u64::from(words[1]) << 32,
        u64::from(words[2]) | u64::from(words[3]) << 32,
    ]
}
fn unpack(words: [u64; 2]) -> [u32; 4] {
    [
        words[0] as u32,
        (words[0] >> 32) as u32,
        words[1] as u32,
        (words[1] >> 32) as u32,
    ]
}

#[test]
fn aes_first_round_matches_fips_197_intermediate_states() {
    let mut state = GuestState::default();
    state.registers.v[0] = bytes("00112233445566778899aabbccddeeff");
    state.registers.v[1] = bytes("000102030405060708090a0b0c0d0e0f");
    execute(&mut state, 0x4e284820); // AESE V0,V1
    assert_eq!(
        state.registers.v[0],
        bytes("6353e08c0960e104cd70b751bacad0e7")
    );
    state.registers.v[2] = state.registers.v[0];
    execute(&mut state, 0x4e286800); // AESMC V0,V0
    assert_eq!(
        state.registers.v[0],
        bytes("5f72641557f5bc92f7be3b291db9f91a")
    );
    execute(&mut state, 0x4e287800); // AESIMC V0,V0
    assert_eq!(state.registers.v[0], state.registers.v[2]);
    state.registers.v[1] = [0; 2];
    execute(&mut state, 0x4e285820); // AESD V0,V1
    assert_eq!(
        state.registers.v[0],
        bytes("00102030405060708090a0b0c0d0e0f0")
    );
}

#[test]
fn polynomial_multiply_has_carryless_cross_half_terms() {
    let mut state = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    state.registers.v[1] = [1 << 63, 0x57];
    state.registers.v[2] = [1 << 63, 0x83];
    execute(&mut state, 0x0ee2e020); // PMULL V0,V1.D[0],V2.D[0]
    assert_eq!(state.registers.v[0], [0, 1 << 62]);
    execute(&mut state, 0x4ee2e020); // PMULL2 V0,V1.D[1],V2.D[1]
    assert_eq!(state.registers.v[0], [0x2b79, 0]);
    state.registers.v[1] = [0x5757575757575757, 0];
    state.registers.v[2] = [0x8383838383838383, 0];
    execute(&mut state, 0x0e22e020);
    assert_eq!(state.registers.v[0], [0x2b792b792b792b79; 2]);
}

#[test]
fn sha256_guest_rounds_and_schedule_match_abc_digest() {
    let mut state = GuestState::default();
    let initial = [
        0x6a09e667_u32,
        0xbb67ae85,
        0x3c6ef372,
        0xa54ff53a,
        0x510e527f,
        0x9b05688c,
        0x1f83d9ab,
        0x5be0cd19,
    ];
    let constants = [
        0x428a2f98_u32,
        0x71374491,
        0xb5c0fbcf,
        0xe9b5dba5,
        0x3956c25b,
        0x59f111f1,
        0x923f82a4,
        0xab1c5ed5,
        0xd807aa98,
        0x12835b01,
        0x243185be,
        0x550c7dc3,
        0x72be5d74,
        0x80deb1fe,
        0x9bdc06a7,
        0xc19bf174,
        0xe49b69c1,
        0xefbe4786,
        0x0fc19dc6,
        0x240ca1cc,
        0x2de92c6f,
        0x4a7484aa,
        0x5cb0a9dc,
        0x76f988da,
        0x983e5152,
        0xa831c66d,
        0xb00327c8,
        0xbf597fc7,
        0xc6e00bf3,
        0xd5a79147,
        0x06ca6351,
        0x14292967,
        0x27b70a85,
        0x2e1b2138,
        0x4d2c6dfc,
        0x53380d13,
        0x650a7354,
        0x766a0abb,
        0x81c2c92e,
        0x92722c85,
        0xa2bfe8a1,
        0xa81a664b,
        0xc24b8b70,
        0xc76c51a3,
        0xd192e819,
        0xd6990624,
        0xf40e3585,
        0x106aa070,
        0x19a4c116,
        0x1e376c08,
        0x2748774c,
        0x34b0bcb5,
        0x391c0cb3,
        0x4ed8aa4a,
        0x5b9cca4f,
        0x682e6ff3,
        0x748f82ee,
        0x78a5636f,
        0x84c87814,
        0x8cc70208,
        0x90befffa,
        0xa4506ceb,
        0xbef9a3f7,
        0xc67178f2,
    ];
    let mut schedule = [0_u32; 64];
    schedule[0] = 0x61626380;
    schedule[15] = 24;
    for t in (16..64).step_by(4) {
        state.registers.v[4] = pack(schedule[t - 16..t - 12].try_into().unwrap());
        state.registers.v[5] = pack(schedule[t - 12..t - 8].try_into().unwrap());
        state.registers.v[6] = pack(schedule[t - 8..t - 4].try_into().unwrap());
        state.registers.v[7] = pack(schedule[t - 4..t].try_into().unwrap());
        execute(&mut state, 0x5e282800 | (5 << 5) | 4);
        execute(&mut state, 0x5e006000 | (7 << 16) | (6 << 5) | 4);
        schedule[t..t + 4].copy_from_slice(&unpack(state.registers.v[4]));
    }
    state.registers.v[0] = pack(initial[..4].try_into().unwrap());
    state.registers.v[1] = pack(initial[4..].try_into().unwrap());
    for t in (0..64).step_by(4) {
        state.registers.v[2] = pack(std::array::from_fn(|i| {
            schedule[t + i].wrapping_add(constants[t + i])
        }));
        state.registers.v[3] = state.registers.v[0];
        execute(&mut state, 0x5e024020);
        execute(&mut state, 0x5e025061);
    }
    let a = unpack(state.registers.v[0]);
    let b = unpack(state.registers.v[1]);
    let digest: [u32; 8] =
        std::array::from_fn(|i| initial[i].wrapping_add(if i < 4 { a[i] } else { b[i - 4] }));
    assert_eq!(
        digest,
        [
            0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61,
            0xf20015ad
        ]
    );
}

#[test]
fn sha1_guest_rounds_and_schedule_match_abc_digest() {
    let mut state = GuestState::default();
    let initial = [
        0x67452301_u32,
        0xefcdab89,
        0x98badcfe,
        0x10325476,
        0xc3d2e1f0,
    ];
    let mut schedule = [0_u32; 80];
    schedule[0] = 0x61626380;
    schedule[15] = 24;
    for t in (16..80).step_by(4) {
        state.registers.v[4] = pack(schedule[t - 16..t - 12].try_into().unwrap());
        state.registers.v[5] = pack(schedule[t - 12..t - 8].try_into().unwrap());
        state.registers.v[6] = pack(schedule[t - 8..t - 4].try_into().unwrap());
        state.registers.v[7] = pack(schedule[t - 4..t].try_into().unwrap());
        execute(&mut state, 0x5e003000 | (6 << 16) | (5 << 5) | 4);
        execute(&mut state, 0x5e281800 | (7 << 5) | 4);
        schedule[t..t + 4].copy_from_slice(&unpack(state.registers.v[4]));
    }
    state.registers.v[0] = pack(initial[..4].try_into().unwrap());
    state.registers.v[1] = pack([initial[4], 0, 0, 0]);
    for t in (0..80).step_by(4) {
        let (instruction, constant) = match t {
            0..20 => (0x5e020020, 0x5a827999),
            20..40 => (0x5e021020, 0x6ed9eba1),
            40..60 => (0x5e022020, 0x8f1bbcdc),
            _ => (0x5e021020, 0xca62c1d6),
        };
        state.registers.v[2] = pack(std::array::from_fn(|i| {
            schedule[t + i].wrapping_add(constant)
        }));
        state.registers.v[3] = state.registers.v[0];
        execute(&mut state, instruction);
        execute(&mut state, 0x5e280861); // SHA1H S1,S3
        assert_eq!(state.registers.v[1][1], 0);
        assert_eq!(state.registers.v[1][0] >> 32, 0);
    }
    let abcd = unpack(state.registers.v[0]);
    let e = unpack(state.registers.v[1])[0];
    let digest: [u32; 5] =
        std::array::from_fn(|i| initial[i].wrapping_add(if i < 4 { abcd[i] } else { e }));
    assert_eq!(
        digest,
        [0xa9993e36, 0x4706816a, 0xba3e2571, 0x7850c26c, 0x9cd0d89d]
    );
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
fn all_recorded_crypto_views_execute_without_allocating() {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    let instructions: Vec<_> = include_str!("data/guest-crypto-decode.tsv")
        .lines()
        .map(|line| {
            let fields: Vec<_> = line.split('\t').collect();
            let mode = match fields[0] {
                "a64" => ExecutionMode::A64,
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => unreachable!(),
            };
            (
                mode,
                DecodedInstruction::decode(mode, u32::from_str_radix(fields[1], 16).unwrap())
                    .unwrap(),
            )
        })
        .collect();
    let mut state = GuestState::default();
    state.registers.v = [[0xfedcba9876543210, 0x0807060504030201]; 32];
    ALLOCATIONS.with(|count| count.set(Some(0)));
    for _ in 0..128 {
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

#[test]
fn native_crypto_after_a_scalar_prefix_preserves_complete_state() {
    use jinnxd_cpu::{
        guest::SemanticOptions,
        x86_64::compiler::{CompiledGraph, Optimization},
    };
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    for row in include_str!("data/guest-crypto-decode.tsv").lines() {
        let fields: Vec<_> = row.split('\t').collect();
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
        let mut initial = GuestState {
            pc: 0x1000,
            mode,
            ..Default::default()
        };
        initial.registers.x[0] = 8;
        initial.registers.v =
            std::array::from_fn(|i| [0xfedcba9876543210 ^ i as u64, 0x0807060504030201 + i as u64]);
        initial.registers.fpsr = 0x0800009f;
        let mut expected = initial.clone();
        for instruction in [prefix, word] {
            assert_eq!(
                DecodedInstruction::decode(mode, instruction)
                    .unwrap()
                    .execute(&mut expected, &memory, SystemRegisters::default())
                    .unwrap()
                    .event,
                None
            );
        }
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let code = CompiledGraph::compile(
                initial.pc,
                initial.pc,
                mode,
                &bytes,
                SemanticOptions::SSE2_FAST_FP,
                tier,
            )
            .unwrap();
            let mut actual = initial.clone();
            code.execute(&mut actual).unwrap();
            assert_eq!(actual, expected, "{mode:?}/{word:08x}/{tier:?}");
        }
    }
}

#[path = "support/raw_execution.rs"]
mod raw_execution;
use jinnxd_cpu as cpu;

#[test]
fn warmed_native_crypto_execution_allocates_nothing() {
    use jinnxd_cpu::{
        dispatch::lifecycle::{
            CpuEngine, CpuOptions, ExecutionContext, ExecutionExit, ProcessArchitecture,
        },
        x86_64::compiler::OptimizingProvider,
    };
    use jinnxd_memory::PAGE_SIZE;
    use std::sync::Arc;
    // AESE V0,V2; AESMC-class V1,V3; SHA1C Q0,S1,V2; AESE V1,V0; BRK #0.
    let words = [
        0x4e284840u32,
        0x4e284861,
        0x5e020020,
        0x4e284801,
        0xd4200000,
    ];
    let mut memory =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    memory.map(PAGE_SIZE, 0, PAGE_SIZE).unwrap();
    for (index, word) in words.iter().enumerate() {
        memory
            .write(PAGE_SIZE + index as u64 * 4, &word.to_le_bytes())
            .unwrap();
    }
    let memory = Arc::new(memory);
    let engine = CpuEngine::new(
        memory.clone(),
        Arc::new(OptimizingProvider::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    );
    let mut context = ExecutionContext::with_control(Default::default(), Default::default());
    context.state.registers.v = [[0xfedcba9876543210, 0x0807060504030201]; 32];
    let run = |context: &mut ExecutionContext| {
        context.state.pc = PAGE_SIZE;
        let exit = raw_execution::run_native(
            &engine,
            context,
            memory.as_ref(),
            &SystemRegisters::default(),
        );
        assert!(matches!(exit, ExecutionExit::Event(_)), "{exit:?}");
    };
    run(&mut context);
    let warmed = context.state.registers.v[0];
    ALLOCATIONS.with(|count| count.set(Some(0)));
    for _ in 0..256 {
        run(&mut context);
    }
    let allocations = ALLOCATIONS.with(|count| count.replace(None).unwrap());
    assert_eq!(allocations, 0);
    assert_ne!(context.state.registers.v[0], warmed);
}
