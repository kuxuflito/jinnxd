use super::simd_corrections as corrections;

use super::tests_reference::{number, state};
use super::*;
use crate::guest::{GuestState, SemanticOptions, Semantics, crypto::Operation};

fn compare(word: u32, initial: &GuestState, expected: &GuestState) {
    compare_with_observation(word, initial, expected, false)
}
fn compare_with_observation(word: u32, initial: &GuestState, expected: &GuestState, observe: bool) {
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let code = CompiledGraph::compile_for_abi(
                initial.pc,
                initial.pc,
                initial.mode,
                &word.to_le_bytes(),
                SemanticOptions::SSE2_FAST_FP,
                tier,
                abi,
            )
            .unwrap();
            let code = if observe {
                super::graph::tests_helpers::observed(&code).unwrap()
            } else {
                code
            };
            let mut actual = initial.clone();
            code.execute(&mut actual).unwrap();
            assert_eq!(
                &actual, expected,
                "graph {:?}/{word:08x}/{abi:?}/{tier:?}",
                initial.mode
            );
        }
    }
}

#[test]
fn crypto_rounds_and_schedules_match_recording_and_aliases() {
    let mut cases = 0;
    let mut aliases = std::collections::HashSet::new();
    for row in crate::test_fixture("guest-crypto-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!(fields[17], "-");
        let mode = match fields[0] {
            "a64" => ExecutionMode::A64,
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        };
        let word = number(fields[1]) as u32;
        let decoded = DecodedInstruction::decode(mode, word).unwrap();
        if fields[15] != "-" {
            let callback: Vec<_> = fields[15].split(':').collect();
            assert_eq!(callback[0], "und");
            assert_eq!(
                decoded.trap_event(0x1002),
                Some(crate::guest::GuestEvent::Undefined {
                    address: number(callback[1]),
                    word: number(callback[2]) as u32,
                })
            );
            continue;
        }
        let Semantics::Crypto(value) = decoded.semantics() else {
            unreachable!()
        };
        if matches!(value.operation, Operation::Polynomial { .. }) {
            continue;
        }
        if value.destination.register == value.n.register
            || value.destination.register == value.m.register
        {
            aliases.insert(mode);
        }
        compare(
            word,
            &state(&fields, false, mode),
            &state(&fields, true, mode),
        );
        cases += 1;
    }
    for mode in [ExecutionMode::A64, ExecutionMode::Arm, ExecutionMode::Thumb] {
        assert!(aliases.contains(&mode));
    }
    eprintln!(
        "native crypto rounds/schedules: {cases} recorded states, {} ABI/tier executions",
        cases * 4
    );
}

#[test]
fn thumb_it_skips_crypto_call_without_fp_or_alias_effects() {
    let mut initial = GuestState {
        pc: 0x1002,
        mode: ExecutionMode::Thumb,
        tpidr_el0: 0xabcdef,
        ..Default::default()
    };
    initial.a32.it = 8;
    initial.registers.v = [[u64::MAX, 0x8000000000000080]; 32];
    initial.registers.fpsr = 0x0800009f;
    let mut expected = initial.clone();
    expected.pc += 4;
    expected.a32.it = 0;
    thread_local! { static CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
    fn count_call() {
        CALLS.set(CALLS.get() + 1);
    }
    struct Restore(Option<fn()>);
    impl Drop for Restore {
        fn drop(&mut self) {
            crate::x86_64::compiler::tests_helpers::INSPECTOR.with(|hook| hook.set(self.0));
        }
    }
    let _restore = Restore(
        crate::x86_64::compiler::tests_helpers::INSPECTOR
            .with(|hook| hook.replace(Some(count_call))),
    );
    for features in [
        simd_features::Features::host(),
        simd_features::Features::SSE2,
    ] {
        simd_features::with_features(features, || {
            CALLS.set(0);
            compare_with_observation(0x0300ffb0, &initial, &expected, true);
            assert_eq!(CALLS.get(), 0, "false IT predicate called crypto helper");
            let mut taken = initial.clone();
            taken.registers.update_nzcv(|flags| flags.zero = true);
            let mut result = expected.clone();
            result.registers.update_nzcv(|flags| flags.zero = true);
            result.registers.v[0] = [0x6363636363636363; 2];
            compare_with_observation(0x0300ffb0, &taken, &result, true);
            assert_eq!(CALLS.get(), if features.aes { 0 } else { 4 });
        });
    }
}

#[test]
fn completed_aes_round_and_prefix_survive_pair_accumulate() {
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        let words: [u32; 3] = if mode == ExecutionMode::Arm {
            [0xe3a00001, 0xf3b00304, 0xf3f0f62f]
        } else {
            [0x2001, 0x0304ffb0, 0xf62ffff0]
        }; // MOV; AESE Q0,Q2; VPADAL.S8 D31,D31.
        let prefix_bytes = if mode == ExecutionMode::Arm { 4 } else { 2 };
        let mut bytes = words[0].to_le_bytes()[..prefix_bytes].to_vec();
        bytes.extend(words[1..].iter().flat_map(|word| word.to_le_bytes()));
        let mut initial = GuestState {
            pc: 0x1000,
            mode,
            tpidr_el0: 0xabcdef,
            ..Default::default()
        };
        initial.exclusive.address = 0x4800;
        initial.registers.x[0] = 8;
        initial.registers.v = std::array::from_fn(|i| [i as u64 * 17, !(i as u64)]);
        initial.registers.v[0] = [0x7766554433221100, 0xffeeddccbbaa9988];
        initial.registers.v[2] = [0x0706050403020100, 0x0f0e0d0c0b0a0908];
        initial.registers.fpsr = 0x0800009f;
        let mut expected = initial.clone();
        expected.pc += prefix_bytes as u64 + 4;
        expected.registers.x[0] = 1;
        // FIPS 197 first-round SubBytes/ShiftRows after the initial key XOR.
        expected.registers.v[0] = [0x04e160098ce05363, 0xe7d0caba51b770cd];
        let prefix = expected.clone();
        corrections::correct(words[2], &prefix, &mut expected);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    mode,
                    &bytes,
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                code.execute(&mut actual).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn crypto_preserves_host_fp_controls_status_and_guest_state() {
    fn mxcsr() -> u32 {
        let mut value = 0;
        // SAFETY: The initialized output word remains live for this store.
        unsafe {
            core::arch::asm!("stmxcsr [{value}]", value=in(reg)&mut value, options(nostack));
        }
        value
    }
    fn set_mxcsr(value: u32) {
        // SAFETY: Callers supply valid SSE2 controls or the saved host value.
        unsafe {
            core::arch::asm!("ldmxcsr [{value}]", value=in(reg)&value, options(nostack));
        }
    }
    struct Restore(u32);
    impl Drop for Restore {
        fn drop(&mut self) {
            set_mxcsr(self.0);
        }
    }
    let _restore = Restore(mxcsr());
    let mut views = std::collections::HashSet::new();
    for row in crate::test_fixture("guest-crypto-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        if fields[15] != "-" {
            continue;
        }
        let mode = match fields[0] {
            "a64" => ExecutionMode::A64,
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        };
        let word = number(fields[1]) as u32;
        let Semantics::Crypto(value) = DecodedInstruction::decode(mode, word).unwrap().semantics()
        else {
            unreachable!()
        };
        if matches!(value.operation, Operation::Polynomial { .. }) || !views.insert((mode, word)) {
            continue;
        }
        for host in [0x1f80, 0x7fbf, 0xbfc1, 0xdf82] {
            set_mxcsr(host);
            compare(
                word,
                &state(&fields, false, mode),
                &state(&fields, true, mode),
            );
            assert_eq!(mxcsr(), host, "{mode:?}/{word:08x}");
        }
    }
    assert_eq!(views.len(), 172);
}

#[test]
fn crypto_ssa_feature_fallbacks_preserve_aliases() {
    use super::simd_features::{Features, with_features};
    let host = Features::host();
    let profiles = [
        Features::SSE2,
        Features { avx: false, ..host },
        Features {
            pclmul: false,
            ..host
        },
        Features {
            ssse3: false,
            ..host
        },
    ];
    let mut selected = std::collections::HashSet::new();
    for row in crate::test_fixture("guest-crypto-source.tsv.zst").lines() {
        let f: Vec<_> = row.split('\t').collect();
        if f[15] != "-" {
            continue;
        }
        let mode = match f[0] {
            "a64" => ExecutionMode::A64,
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        };
        let word = number(f[1]) as u32;
        let decoded = DecodedInstruction::decode(mode, word).unwrap();
        let Semantics::Crypto(value) = decoded.semantics() else {
            unreachable!()
        };
        if !selected.insert((
            mode,
            format!("{:?}", value.operation),
            value.n.offset,
            value.destination.bytes,
        )) {
            continue;
        }
        let initial = state(&f, false, mode);
        let expected = state(&f, true, mode);
        for features in profiles {
            with_features(features, || {
                for abi in [Abi::SystemV, Abi::Windows] {
                    let code = CompiledGraph::compile_for_abi(
                        initial.pc,
                        initial.pc,
                        mode,
                        &word.to_le_bytes(),
                        SemanticOptions::SSE2_FAST_FP,
                        Optimization::Optimized,
                        abi,
                    )
                    .unwrap();
                    let mut actual = initial.clone();
                    code.execute(&mut actual).unwrap();
                    assert_eq!(actual, expected, "graph {word:08x}/{abi:?}");
                }
            });
        }
    }
    assert!(selected.len() > 40);
}

#[test]
fn crypto_ssa_calls_retain_dirty_vectors_integers_and_flags() {
    use super::simd_features::{Features, with_features};
    use crate::guest::SystemRegisters;
    use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
    // ADDS; AESE V0,V2; AESE V1,V3; SHA1C V0,S1,V2; AESE V1,V0; ADD X1,X0,#1.
    let words = [
        0xb1000400u32,
        0x4e284840,
        0x4e284861,
        0x5e020020,
        0x4e284801,
        0x91000401,
    ];
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let memory =
        GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap();
    let mut initial = GuestState {
        pc: 0x1000,
        ..Default::default()
    };
    initial.registers.x[0] = u64::MAX;
    initial.registers.v =
        std::array::from_fn(|i| [0x807f00ff55aa0102u64.wrapping_add(i as u64), !(i as u64)]);
    initial.registers.fpsr = 0x0800009f;
    let mut expected = initial.clone();
    for word in words {
        DecodedInstruction::decode(ExecutionMode::A64, word)
            .unwrap()
            .execute(&mut expected, &memory, SystemRegisters::default())
            .unwrap();
    }
    for features in [Features::host(), Features::SSE2] {
        with_features(features, || {
            for abi in [Abi::SystemV, Abi::Windows] {
                for tier in [Optimization::Baseline, Optimization::Optimized] {
                    let code = CompiledGraph::compile_for_abi(
                        initial.pc,
                        initial.pc,
                        ExecutionMode::A64,
                        &bytes,
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        abi,
                    )
                    .unwrap();
                    let mut actual = initial.clone();
                    code.execute(&mut actual).unwrap();
                    assert_eq!(actual, expected, "{abi:?}/{tier:?}");
                }
            }
        });
    }
}
