use super::*;
use crate::guest::{GuestEvent, GuestFeatures, GuestState, SemanticOptions, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn execute(words: &[u32], initial: &GuestState, expected: &GuestState, features: GuestFeatures) {
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    for mut options in [SemanticOptions::SSE2_FAST_FP, SemanticOptions::host()] {
        options.guest_features = features;
        let mut actual = initial.clone();
        for &word in words {
            DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options)
                .unwrap()
                .execute(&mut actual, &memory, SystemRegisters::default())
                .unwrap();
        }
        assert_eq!(&actual, expected, "interpreter {words:x?}");
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    initial.pc,
                    initial.pc,
                    ExecutionMode::A64,
                    &bytes,
                    options,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                graph.execute(&mut actual).unwrap();
                assert_eq!(&actual, expected, "{words:x?} {options:?} {abi:?} {tier:?}");
            }
        }
    }
}

#[test]
fn fp16_flush_control_is_target_specific_and_untrapped() {
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[0] = (1 << 19) | (1 << 11);
    initial.registers.v[1] = [0x0400, 0];
    initial.registers.v[2] = [0x3800, 0];
    let control = [0xd51b4400, 0xd53b4401]; // MSR FPCR, X0; MRS X1, FPCR.
    for features in [GuestFeatures::nx1(), GuestFeatures::nx2()] {
        let mut expected = initial.clone();
        let mask = if features == GuestFeatures::nx2() {
            (1 << 19) | (1 << 11)
        } else {
            1 << 11
        };
        expected.registers.set_fpcr(mask);
        expected.registers.x[1] = u64::from(mask);
        expected.pc += 8;
        execute(&control, &initial, &expected, features);
    }
    let mut expected = initial.clone();
    expected.registers.set_fpcr(initial.registers.x[0] as u32);
    expected.registers.x[1] = initial.registers.x[0];
    expected.registers.fpsr = 1 << 3;
    expected.pc += 12;
    execute(
        &[control[0], control[1], 0x1ee20820],
        &initial,
        &expected,
        GuestFeatures::nx2(),
    );
}

#[test]
fn fp16_fused_lanes_preserve_inputs_and_round_once() {
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[0] = [0xbc00_bc00_bc00_bc00; 2];
    initial.registers.v[1] = [0x3c01_3c01_3c01_3c01; 2];
    initial.registers.v[2] = [0x3bfe_3bfe_3bfe_3bfe; 2];
    // (1 + 2^-10) * (1 - 2^-10) - 1 is exactly -2^-20.
    for (word, destination, result) in [
        (0x4e42_0c20u32, 0, [0x8010_8010_8010_8010; 2]),
        (0x0e42_0c20, 0, [0x8010_8010_8010_8010, 0]),
        (0x1fc2_0021, 1, [0x8010, 0]),
    ] {
        let mut expected = initial.clone();
        expected.registers.v[destination] = result;
        expected.pc += 4;
        execute(&[word], &initial, &expected, GuestFeatures::nx2());
        let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
        let mut actual = initial.clone();
        let outcome = DecodedInstruction::decode(ExecutionMode::A64, word)
            .unwrap()
            .execute(&mut actual, &memory, SystemRegisters::default())
            .unwrap();
        assert!(matches!(outcome.event, Some(GuestEvent::Undefined { .. })));
        assert_eq!(actual.registers, initial.registers);
    }
}

#[test]
fn fp16_indexed_operands_survive_destination_overlap() {
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[1] = [0x3c00_3c00_3c00_3c00; 2];
    initial.registers.v[15] = [0x4400_4200_4000_3c00, 0x4000_4700_4600_4500];
    // H:L:M selects lanes 0 and 7 of V15 even when V15 receives the result.
    for (word, result) in [
        (
            0x4f0f_102fu32,
            [0x4500_4400_4200_4000, 0x4200_4800_4700_4600],
        ),
        (0x4f3f_182f, [0x4600_4500_4400_4200, 0x4400_4880_4800_4700]),
        (0x5f3f_982f, [0x4000, 0]),
    ] {
        let mut expected = initial.clone();
        expected.registers.v[15] = result;
        expected.pc += 4;
        execute(&[word], &initial, &expected, GuestFeatures::nx2());
    }
}

#[test]
fn fp16_pair_lanes_preserve_overlapping_sources() {
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.v[1] = [0x4400_4200_4000_3c00, 0x4800_4700_4600_4500];
    initial.registers.v[2] = [0x4500_4600_4700_4800, 0x3c00_4000_4200_4400];
    // Vector forms concatenate N's pair sums with M's; the scalar reads one N pair.
    for (word, result) in [
        (
            0x6e42_1421u32,
            [0x4b80_4980_4700_4200, 0x4200_4700_4980_4b80],
        ),
        (0x2e42_1421, [0x4980_4b80_4700_4200, 0]),
        (0x5e30_d821, [0x4200, 0]),
    ] {
        let mut expected = initial.clone();
        expected.registers.v[1] = result;
        expected.pc += 4;
        execute(&[word], &initial, &expected, GuestFeatures::nx2());
    }
}
