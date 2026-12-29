#[path = "support/a32_memory_corrections.rs"]
mod a32_memory_corrections;
#[path = "support/fixture.rs"]
mod fixture;
#[path = "support/fp_consistency.rs"]
mod fp_consistency;
#[path = "support/simd_corrections.rs"]
mod simd_corrections;

use fixture::test_fixture;
use jinnxd_cpu::a64::Nzcv;
use jinnxd_cpu::guest::{
    DecodedInstruction, ExecutionMode, GuestEvent, GuestState, SemanticOptions, SystemRegisters,
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn parse(value: &str) -> u64 {
    u64::from_str_radix(value, 16).unwrap()
}
fn words(value: &str) -> Vec<u64> {
    value.split(',').map(parse).collect()
}

#[test]
fn a32_vector_memory_matches_the_recording_or_its_corrections() {
    compare_memory(&test_fixture("guest-a32-vector-memory-source.tsv.zst"));
}

#[test]
fn a32_pc_vector_transfers_match_recorded_and_corrected_results() {
    compare_memory(&test_fixture("guest-a32-vector-memory-full-source.tsv.zst"));
}

#[test]
fn a64_structure_transfers_match_the_recorded_state_and_memory() {
    compare_with_options(
        &test_fixture("guest-a64-structure-source.tsv.zst"),
        SemanticOptions::SSE2_FAST_FP,
    );
}

#[test]
fn a32_memory_matches_the_recording_or_its_corrections() {
    compare_memory(&test_fixture("guest-a32-memory-source.tsv.zst"));
}

#[test]
fn a64_memory_operand_forms_match_the_recorded_state_and_memory() {
    compare_with_options(
        &test_fixture("guest-memory-forms-source.tsv.zst"),
        SemanticOptions::SSE2_FAST_FP,
    );
}

#[test]
fn pair_add_semantics_match_archived_unicorn_in_all_profiles() {
    for (data, fast_fp, sse41) in [
        (
            test_fixture("guest-floating-pair-add-default-source.tsv.zst"),
            true,
            true,
        ),
        (
            test_fixture("guest-floating-pair-add-no-sse41-source.tsv.zst"),
            true,
            false,
        ),
        (
            test_fixture("guest-floating-pair-add-slow-source.tsv.zst"),
            false,
            true,
        ),
    ] {
        fp_consistency::pair_add_architecture(
            &data,
            SemanticOptions {
                sse3: false,
                fast_fp,
                sse41,
                avx: true,
                fma: true,
                f16c: true,
                ssse3: true,
                ..SemanticOptions::SSE2_FAST_FP
            },
        );
    }
}

#[test]
fn a32_scalar_selection_matches_recording() {
    let data = test_fixture("guest-scalar-select-source.tsv.zst");
    compare(&data);
    compare_with_options(
        &data,
        SemanticOptions {
            fast_fp: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn a32_vector_sign_bits_match_recorded_feature_profiles() {
    let data = test_fixture("guest-floating-sign-source.tsv.zst");
    compare(&data);
    compare_with_options(
        &data,
        SemanticOptions {
            fast_fp: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn high_narrow_carry_rounding_and_aliases_match_recording() {
    compare(&test_fixture("guest-vector-high-narrow-source.tsv.zst"));
}

#[test]
fn a32_branch_widening_and_thumb_signs_match_recording() {
    compare(&test_fixture("guest-a32-branch-source.tsv.zst"));
}

#[test]
fn integer_dsp_callbacks_and_pc_match_the_recording() {
    compare(&test_fixture("guest-integer-source.tsv.zst"));
}

#[test]
fn vector_transfer_state_and_memory_match_recording() {
    compare_memory(&test_fixture("guest-vector-memory-source.tsv.zst"));
}

#[test]
fn invalid_integer_conversion_registers_are_undefined() {
    compare(&test_fixture(
        "guest-floating-integer-invalid-register-source.tsv.zst",
    ));
}

#[test]
fn integer_estimates_and_invalid_registers_admit_differently() {
    use jinnxd_cpu::guest::DecodeError;
    for row in test_fixture("guest-floating-estimate-unsupported-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        let mode = if fields[0] == "arm" {
            ExecutionMode::Arm
        } else {
            ExecutionMode::Thumb
        };
        let word = parse(fields[1]) as u32;
        if fields[17] != "-" {
            assert!(fields[17].starts_with("NotImplementedException:"));
            assert!(matches!(
                DecodedInstruction::decode(mode, word),
                Err(DecodeError::NotImplemented { .. })
            ));
        } else {
            assert!(fields[15].starts_with("und:"));
            compare(row);
        }
    }
}

#[test]
fn software_reciprocal_quantization_indices_match_the_recording() {
    compare_with_options(
        &test_fixture("guest-floating-estimate-quantization-source.tsv.zst"),
        SemanticOptions {
            sse3: false,
            fast_fp: false,
            avx: true,
            fma: true,
            sse41: true,
            f16c: true,
            ssse3: false,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

fn compare(data: &str) {
    compare_with_options(data, SemanticOptions::SSE2_FAST_FP);
}
fn compare_memory(data: &str) {
    compare_impl(data, SemanticOptions::SSE2_FAST_FP, true);
}
fn compare_with_options(data: &str, options: SemanticOptions) {
    compare_impl(data, options, false);
}
fn compare_impl(data: &str, options: SemanticOptions, memory_corrections: bool) {
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x10000).unwrap(), 32).unwrap();
    memory.map(0, 0, 0x10000).unwrap();
    let mut initial = vec![0; 0x10000];
    for index in 0..0x1000 {
        initial[0x4000 + index] = (index * 37 + 0x81) as u8;
    }
    let mut mismatches = Vec::new();
    for (index, row) in data.lines().enumerate() {
        let f: Vec<_> = row.split('\t').collect();
        assert_eq!(
            f[17], "-",
            "a recorded exception requires an explicit correction"
        );
        let mode = match f[0] {
            "a64" => ExecutionMode::A64,
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => panic!(),
        };
        let word = parse(f[1]) as u32;
        initial[0x1002..0x1006].copy_from_slice(&word.to_le_bytes());
        memory.write(0, &initial).unwrap();
        let mut state = GuestState {
            mode,
            pc: 0x1002,
            ..Default::default()
        };
        state
            .registers
            .set_nzcv(Nzcv::from_bits(parse(f[2]) as u32));
        state.a32.q = parse(f[2]) & (1 << 27) != 0;
        state.a32.ge = ((parse(f[2]) >> 16) & 15) as u8;
        state.a32.big_endian = parse(f[2]) & 512 != 0;
        let x = words(f[3]);
        state.registers.x.copy_from_slice(&x[..31]);
        state.registers.sp = x[31];
        let v = words(f[4]);
        for i in 0..32 {
            state.registers.v[i] = [v[i * 2], v[i * 2 + 1]];
        }
        state.registers.set_fpcr(parse(f[5]) as u32);
        state.registers.fpsr = parse(f[6]) as u32;
        state.a32.fp_nzcv = Nzcv::from_bits(parse(f[7]) as u32);
        let decoded = match DecodedInstruction::decode_with_options(mode, word, options) {
            Ok(value) => value,
            Err(error) => {
                mismatches.push(format!("{index}: {mode:?} {word:08x} {error}"));
                continue;
            }
        };
        let result = decoded.execute(
            &mut state,
            &memory,
            SystemRegisters {
                counter: 123,
                frequency: 19200000,
            },
        );
        let event = result
            .unwrap_or_else(|error| {
                panic!("{mode:?} {word:08x}: unexpected execution fault {error:?}")
            })
            .event;
        let event = match event {
            Some(GuestEvent::Breakpoint { address, immediate }) => {
                format!("break:{address:x}:{immediate:x}")
            }
            Some(GuestEvent::SupervisorCall { address, immediate }) => {
                format!("svc:{address:x}:{immediate:x}")
            }
            Some(GuestEvent::Undefined { address, word }) => format!("und:{address:x}:{word:x}"),
            None => "-".into(),
            other => panic!("{other:?}"),
        };
        let x = words(f[10]);
        let v = words(f[11]);
        let mut bytes = vec![0; 0x1000];
        memory.read(0x4000, &mut bytes).unwrap();
        let changes = bytes
            .iter()
            .enumerate()
            .filter(|(index, value)| **value != initial[0x4000 + index])
            .map(|(index, value)| format!("{index:x}:{value:02x}"))
            .collect::<Vec<_>>()
            .join(",");
        let changes = if changes.is_empty() {
            "-".into()
        } else {
            changes
        };
        let outside = if f.len() > 18 {
            let mut bytes = vec![0; initial.len()];
            memory.read(0, &mut bytes).unwrap();
            let changes = bytes
                .iter()
                .enumerate()
                .filter(|(i, byte)| (*i < 0x4000 || *i >= 0x5000) && **byte != initial[*i])
                .map(|(i, byte)| format!("{i:x}:{byte:02x}"))
                .collect::<Vec<_>>()
                .join(",");
            if changes.is_empty() {
                "-".into()
            } else {
                changes
            }
        } else {
            "-".into()
        };
        if state.pc != parse(f[8])
            || state.pstate() != parse(f[9]) as u32
            || state.registers.x != x[..31]
            || state.registers.sp != x[31]
            || state
                .registers
                .v
                .iter()
                .flatten()
                .copied()
                .collect::<Vec<_>>()
                != v
            || state.registers.fpcr() != parse(f[12]) as u32
            || state.registers.fpsr != parse(f[13]) as u32
            || state.a32.fp_nzcv.bits() != parse(f[14]) as u32
            || event != f[15]
            || changes != f[16]
            || (f.len() > 18 && outside != f[18])
        {
            if memory_corrections
                && mode != ExecutionMode::A64
                && event == "-"
                && f[15] == "-"
                && a32_memory_corrections::corrected_policy(
                    mode == ExecutionMode::Thumb,
                    word,
                    parse(f[2]) & 512 != 0,
                )
            {
                // These categories depart from the recording to follow the architecture; Unicorn
                // checks them outside the build.
                continue;
            }
            let vectors = state
                .registers
                .v
                .iter()
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            let diff = vectors
                .iter()
                .zip(&v)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(i, (a, b))| format!("vword{i}={a:x}/{b:x}"))
                .collect::<Vec<_>>()
                .join(",");
            mismatches.push(format!("{index}: {mode:?} {word:08x} pc {:x}/{}, flags {:x}/{}, {diff}, event {event}/{}, memory {changes}/{}, outside {outside}/{}",state.pc,f[8],state.pstate(),f[9],f[15],f[16],f.get(18).unwrap_or(&"-")));
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} execution mismatches against the recording; first cases:\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(15)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn register_moves_and_selection_match_recording() {
    compare(&test_fixture("guest-movement-source.tsv.zst"));
}

#[test]
fn permutations_and_a32_aliases_match_recording() {
    compare_with_options(
        &test_fixture("guest-permutation-source.tsv.zst"),
        SemanticOptions {
            ssse3: true,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn permutation_fallback_corrects_distinct_register_overlap() {
    compare_simd(&test_fixture("guest-permutation-no-ssse3-source.tsv.zst"));
}

#[test]
fn crypto_matches_the_recorded_complete_guest_state() {
    // The recording's native and software captures produce the same complete states.
    compare(&test_fixture("guest-crypto-source.tsv.zst"));
}

#[test]
fn integer_arithmetic_and_reductions_match_recording() {
    compare_simd_with_options(
        &test_fixture("guest-vector-integer-source.tsv.zst"),
        SemanticOptions {
            ssse3: true,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn integer_boundaries_correct_recorded_table_aliases() {
    compare_simd(&test_fixture(
        "guest-vector-integer-boundary-no-ssse3-source.tsv.zst",
    ));
}

#[test]
fn a32_i32_width_boundaries_correct_recorded_disagreements() {
    compare_simd(&test_fixture(
        "guest-vector-integer-width-boundary-source.tsv.zst",
    ));
}

#[test]
fn saturation_qc_and_aliases_match_recording() {
    compare(&test_fixture("guest-vector-saturation-source.tsv.zst"));
}

#[test]
fn narrowing_backing_flags_and_aliases_match_recording() {
    compare(&test_fixture("guest-vector-narrowing-source.tsv.zst"));
}

#[test]
fn widening_long_pairs_check_architectural_results() {
    let data = test_fixture("guest-vector-widening-source.tsv.zst");
    compare_simd_with_options(
        &data,
        SemanticOptions {
            ssse3: true,
            ..SemanticOptions::SSE2_FAST_FP
        },
    );
}

#[test]
fn widening_shifts_match_recorded_widths_and_aliases() {
    compare(&test_fixture("guest-vector-fixed-shift-source.tsv.zst"));
}

#[test]
fn simd_shifts_match_recorded_counts_rounding_and_qc() {
    compare_simd(&test_fixture("guest-vector-shift-source.tsv.zst"));
}

// The recorded rows stay unchanged; only these SIMD callers replace the results of families
// measured against Unicorn with the corrected mathematical results.
fn compare_simd(data: &str) {
    compare_simd_with_options(data, SemanticOptions::SSE2_FAST_FP);
}
fn compare_simd_with_options(data: &str, options: SemanticOptions) {
    let corrected = data
        .lines()
        .map(|row| {
            let mut f: Vec<String> = row.split('\t').map(str::to_owned).collect();
            if f[15] != "-" {
                return row.to_owned();
            }
            let mode = match f[0].as_str() {
                "arm" => ExecutionMode::Arm,
                "thumb" => ExecutionMode::Thumb,
                _ => return row.to_owned(),
            };
            let mut initial = GuestState {
                mode,
                pc: 0x1002,
                ..Default::default()
            };
            let pstate = parse(&f[2]) as u32;
            assert_eq!(
                pstate & 0x0600fc00,
                0,
                "SIMD row has IT state; compare it against Unicorn instead"
            );
            initial.registers.set_nzcv(Nzcv::from_bits(pstate));
            initial.a32.q = pstate & (1 << 27) != 0;
            initial.a32.ge = ((pstate >> 16) & 15) as u8;
            initial.a32.big_endian = pstate & 512 != 0;
            let x = words(&f[3]);
            initial.registers.x.copy_from_slice(&x[..31]);
            initial.registers.sp = x[31];
            for (dst, src) in initial
                .registers
                .v
                .iter_mut()
                .zip(words(&f[4]).chunks_exact(2))
            {
                dst.copy_from_slice(src);
            }
            initial.registers.set_fpcr(parse(&f[5]) as u32);
            initial.registers.fpsr = parse(&f[6]) as u32;
            initial.a32.fp_nzcv = Nzcv::from_bits(parse(&f[7]) as u32);
            let mut expected = initial.clone();
            expected.pc = parse(&f[8]);
            for (dst, src) in expected
                .registers
                .v
                .iter_mut()
                .zip(words(&f[11]).chunks_exact(2))
            {
                dst.copy_from_slice(src);
            }
            expected.registers.fpsr = parse(&f[13]) as u32;
            if simd_corrections::correct(parse(&f[1]) as u32, &initial, &mut expected) {
                if f[17] != "-" {
                    assert!(f[17].starts_with("ArgumentOutOfRangeException:"));
                    assert_eq!(f[3], f[10]);
                    assert_eq!(f[4], f[11]);
                    assert_eq!(f[8], "0");
                }
                f[8] = format!("{:x}", expected.pc);
                f[11] = expected
                    .registers
                    .v
                    .iter()
                    .flatten()
                    .map(|v| format!("{v:x}"))
                    .collect::<Vec<_>>()
                    .join(",");
                f[13] = format!("{:x}", expected.registers.fpsr);
                f[17] = "-".into();
            }
            f.join("\t")
        })
        .collect::<Vec<_>>()
        .join("\n");
    compare_with_options(&corrected, options);
}
