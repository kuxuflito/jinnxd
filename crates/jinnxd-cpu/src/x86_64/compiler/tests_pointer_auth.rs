use super::*;
use crate::guest::{GuestEvent, GuestFeatures, GuestState, SemanticOptions, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

pub(super) fn options(features: GuestFeatures) -> SemanticOptions {
    SemanticOptions {
        guest_features: features,
        ..SemanticOptions::SSE2_FAST_FP
    }
}

/// A page at 0x4000 whose doubleword at each offset holds the offset with top byte 0x77.
pub(super) fn memory() -> GuestAddressSpace {
    let mut memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    memory.map(0x4000, 0, 4096).unwrap();
    for offset in (0..4096).step_by(8) {
        let value = offset | 0x77 << 56;
        memory.write(0x4000 + offset, &value.to_le_bytes()).unwrap();
    }
    memory
}

pub(super) fn initial() -> GuestState {
    let mut state = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    state.registers.x = std::array::from_fn(|index| 0x5a5a_0000_0000_0000 | index as u64);
    state.registers.sp = 0x4000;
    state
}

/// Runs WORD through the interpreter and both native tiers under both ABIs.
fn execute(word: u32, features: GuestFeatures, initial: &GuestState, expected: &GuestState) {
    execute_checked(word, features, initial, expected, |_, _| {});
}

/// Runs WORD as `execute` does, passing each run's memory and name to CHECK.
pub(super) fn execute_checked(
    word: u32,
    features: GuestFeatures,
    initial: &GuestState,
    expected: &GuestState,
    check: impl Fn(&GuestAddressSpace, &str),
) {
    let memory = memory();
    let mut actual = initial.clone();
    DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options(features))
        .unwrap()
        .execute(&mut actual, &memory, SystemRegisters::default())
        .unwrap();
    assert_eq!(&actual, expected, "interpreter {word:08x}");
    check(&memory, &format!("interpreter {word:08x}"));
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let bytes = word.to_le_bytes();
            let graph = CompiledGraph::compile_for_abi(
                initial.pc,
                initial.pc,
                ExecutionMode::A64,
                &bytes,
                options(features),
                tier,
                abi,
            )
            .unwrap();
            let memory = self::memory();
            let mut actual = initial.clone();
            graph.execute_with_memory(&mut actual, &memory).unwrap();
            assert_eq!(&actual, expected, "{word:08x}/{abi:?}/{tier:?}");
            check(&memory, &format!("{word:08x}/{abi:?}/{tier:?}"));
        }
    }
}

#[test]
fn pointer_authentication_decodes_only_for_nx2() {
    let memory = memory();
    let mut state = initial();
    state.registers.x[1] = 0x4000;
    let outcome = |word, features| {
        DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options(features)).map(
            |decoded| {
                let mut state = state.clone();
                let result = decoded.execute(&mut state, &memory, SystemRegisters::default());
                result.unwrap().event
            },
        )
    };
    let undefined = |result| matches!(result, Ok(Some(GuestEvent::Undefined { .. })));
    // RETAA, RETAB, BRAA, BRABZ, BLRAB, BLRAAZ, PACIA, AUTDB, PACIZA, AUTDZB, XPACI, XPACD,
    // PACGA, LDRAA and LDRAB.
    for word in [
        0xd65f0bff, 0xd65f0fff, 0xd71f0822, 0xd61f0c3f, 0xd73f0c22, 0xd63f083f, 0xdac10020,
        0xdac11fe0, 0xdac123e0, 0xdac13fe3, 0xdac143e0, 0xdac147e0, 0x9ac23020, 0xf8200420,
        0xf8a00c20,
    ] {
        assert!(undefined(outcome(word, GuestFeatures::nx1())), "{word:08x}");
        assert_eq!(outcome(word, GuestFeatures::nx2()), Ok(None), "{word:08x}");
    }
    // Zero-modifier forms with Rm or Rn other than 31, RETAA with Rn = 30 and ERETAA.
    for word in [
        0xd61f0820, 0xd63f0821, 0xdac12020, 0xdac14000, 0xd65f0bdf, 0xd69f0bff,
    ] {
        assert!(undefined(outcome(word, GuestFeatures::nx2())), "{word:08x}");
    }
}

#[test]
fn keys_disabled_forms_branch_load_and_keep_registers() {
    let mut initial = initial();
    initial.registers.x[1] = 0x4808;
    initial.registers.x[4] = 0x5000;
    initial.registers.x[6] = 0x2000;
    initial.registers.x[30] = 0x3000;
    let loaded = |address: u64| (address - 0x4000) | 0x77 << 56;
    // Each case gives a word, the next PC and the register writes.
    type Case<'a> = (u32, u64, &'a [(usize, u64)]);
    let cases: [Case; 11] = [
        // RETAB; BRAA X6, X2; BRABZ X6; BLRAA X6, SP; BLRABZ X6.
        (0xd65f0fff, 0x3000, &[]),
        (0xd71f08c2, 0x2000, &[]),
        (0xd61f0cdf, 0x2000, &[]),
        (0xd73f08df, 0x2000, &[(30, 0x1004)]),
        (0xd63f0cdf, 0x2000, &[(30, 0x1004)]),
        // LDRAA X7, [X1, #-8]!; LDRAB X2, [SP, #4088]; LDRAA X3, [X4, #-4096].
        (0xf87ffc27, 0x1004, &[(7, loaded(0x4800)), (1, 0x4800)]),
        (0xf8bff7e2, 0x1004, &[(2, loaded(0x4ff8))]),
        (0xf8600483, 0x1004, &[(3, loaded(0x4000))]),
        // XPACI X0; XPACD X5; PACIA X0, X1.
        (0xdac143e0, 0x1004, &[]),
        (0xdac147e5, 0x1004, &[]),
        (0xdac10020, 0x1004, &[]),
    ];
    for (word, pc, writes) in cases {
        let mut expected = initial.clone();
        expected.pc = pc;
        for &(register, value) in writes {
            expected.registers.x[register] = value;
        }
        execute(word, GuestFeatures::nx2(), &initial, &expected);
    }
}

#[test]
fn pacga_keeps_the_high_half_of_xn_xor_xm_or_sp() {
    let mut initial = initial();
    initial.registers.x[1] = 0x1234_5678_9abc_def0;
    initial.registers.sp = 0x0f0f_0000_0000_4000;
    // PACGA X3, X1, X2 and PACGA X3, X1, SP.
    let modifiers = [
        (0x9ac2_3023, initial.registers.x[2]),
        (0x9adf_3023, initial.registers.sp),
    ];
    for (word, modifier) in modifiers {
        let mut expected = initial.clone();
        expected.pc += 4;
        expected.registers.x[3] = (initial.registers.x[1] ^ modifier) & 0xffff_ffff_0000_0000;
        execute(word, GuestFeatures::nx2(), &initial, &expected);
    }
}
