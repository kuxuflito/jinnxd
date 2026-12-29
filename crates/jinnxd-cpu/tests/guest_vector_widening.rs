#[path = "support/simd_corrections.rs"]
mod corrections;

use jinnxd_cpu::guest::{DecodedInstruction, ExecutionMode, GuestState, SystemRegisters};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn execute(state: &mut GuestState, word: u32) {
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    DecodedInstruction::decode(state.mode, word)
        .unwrap()
        .execute(state, &memory, SystemRegisters::default())
        .unwrap();
}

#[test]
fn upper_signed_byte_add_widens_and_snapshots_aliases() {
    let mut state = GuestState::default();
    state.registers.v[1] = [0xdeadbeef01234567, 0x7f807f807f807f80];
    state.registers.v[2] = [0, 0x017f017f017f017f];
    state.registers.fpsr = 0x9f;
    execute(&mut state, 0x4e220021); // SADDL2 V1.8H,V1.16B,V2.16B
    assert_eq!(state.registers.v[1], [0x0080ffff0080ffff; 2]);
    assert_eq!(state.registers.fpsr, 0x9f);
}

#[test]
fn arm_and_thumb_signed_word_difference_uses_widened_ir() {
    for (mode, word) in [
        (ExecutionMode::Arm, 0xf2a20704),
        (ExecutionMode::Thumb, 0x0704efa2),
    ] {
        let mut state = GuestState {
            mode,
            ..Default::default()
        };
        state.registers.v[1] = [0x7fffffff7fffffff, 0];
        state.registers.v[2] = [0x8000000080000000, 0];
        execute(&mut state, word); // VABDL.S32 Q0,D2,D4
        assert_eq!(state.registers.v[0], [u64::from(u32::MAX); 2]);
    }
}

#[test]
fn unsigned_long_selected_product_uses_high_halfword() {
    let mut state = GuestState::default();
    state.registers.v[19] = [0, 0x0004000300020001];
    state.registers.v[13] = [0x1111111111111111, 0xffff222222222222];
    execute(&mut state, 0x6f7daa67); // UMULL2 V7.4S,V19.8H,V13.H[7]
    assert_eq!(
        state.registers.v[7],
        [0x0001fffe0000ffff, 0x0003fffc0002fffd]
    );
}

#[test]
fn widened_pair_accumulate_and_sum_keep_full_width() {
    let mut state = GuestState::default();
    state.registers.v[1] = [0xffffffff00000001, 0x800000007fffffff];
    state.registers.v[0] = [u64::MAX, 5];
    execute(&mut state, 0x6ea06820); // UADALP V0.2D,V1.4S
    assert_eq!(state.registers.v[0], [u64::from(u32::MAX), 0x100000004]);
    execute(&mut state, 0x6eb03820); // UADDLV D0,V1.4S
    assert_eq!(state.registers.v[0], [0x1ffffffff, 0]);
}

#[test]
fn odd_d_pair_accumulate_checks_lane_and_unrelated_state() {
    use jinnxd_cpu::a64::Nzcv;
    use jinnxd_cpu::guest::ExclusiveMonitor;
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    for raw in [
        0xf3f0f62fu32,
        0xf3f0f6af,
        0xf3f4f62f,
        0xf3f4f6af,
        0xf3f8f62f,
        0xf3f8f6af,
    ] {
        for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
            let word = if mode == ExecutionMode::Thumb {
                (raw | 0x0c000000).rotate_left(16)
            } else {
                raw
            };
            for qc in [0, 1 << 27] {
                let mut state = GuestState {
                    mode,
                    pc: 0x1234,
                    tpidr_el0: 0xabcdef,
                    tpidr2_el0: 0xfedcba,
                    exclusive: ExclusiveMonitor {
                        address: 0x4400,
                        value: u128::MAX,
                    },
                    ..Default::default()
                };
                state.registers.x = std::array::from_fn(|index| 0x8877665500000000 + index as u64);
                state.registers.sp = 0x12345678;
                state.registers.v = std::array::from_fn(|index| {
                    [
                        0x807f00ff01020304 + index as u64,
                        0x800000007fffffff - index as u64,
                    ]
                });
                state.registers.set_nzcv(Nzcv::from_bits(0xa0000000));
                state.registers.fpsr = 0x9f | qc;
                state.registers.set_fpcr(0x3c00000);
                state.a32.q = true;
                state.a32.ge = 10;
                state.a32.fp_nzcv = Nzcv::from_bits(0x50000000);
                let before = state.clone();
                let mut expected = before.clone();
                assert!(corrections::correct(word, &before, &mut expected));
                DecodedInstruction::decode(mode, word)
                    .unwrap()
                    .execute(&mut state, &memory, SystemRegisters::default())
                    .unwrap();
                assert_eq!(state, expected);
            }
        }
    }
}

#[test]
fn pair_long_keeps_neighbor_and_even_d_accumulate_completes() {
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        let mut state = GuestState {
            mode,
            ..Default::default()
        };
        state.registers.v[15] = [0x0011002200330044, 0x0102030405060708];
        let word = |raw: u32| {
            if mode == ExecutionMode::Thumb {
                (raw | 0x0c000000).rotate_left(16)
            } else {
                raw
            }
        };
        execute(&mut state, word(0xf3f0f22f)); // VPADDL.S8 D31,D31
        assert_eq!(
            state.registers.v[15],
            [0x0011002200330044, 0x00030007000b000f]
        );
        execute(&mut state, word(0xf3f0e6af)); // VPADAL.U8 D30,D31
        assert_eq!(
            state.registers.v[15],
            [0x00140029003e0053, 0x00030007000b000f]
        );
    }
}

#[test]
fn thumb_failed_condition_skips_the_lane_failure() {
    let mut state = GuestState {
        mode: ExecutionMode::Thumb,
        pc: 0x1002,
        ..Default::default()
    };
    state.a32.it = 0x08; // IT EQ with Z clear.
    state.registers.v[15] = [0x12345678, u64::MAX];
    let before = state.registers.clone();
    execute(&mut state, 0xf62ffff0);
    assert_eq!(state.registers, before);
    assert_eq!(state.pc, 0x1006);
    assert_eq!(state.a32.it, 0);
}

#[test]
fn full_element_widening_places_unsigned_lanes_above_zero() {
    for mode in [ExecutionMode::Arm, ExecutionMode::Thumb] {
        for (raw, expected) in [
            (0xf3b20304u32, [0xff00ff00ff00ff00; 2]),
            (0xf3b60304, [0xffff0000ffff0000; 2]),
            (0xf3ba0304, [0xffffffff00000000; 2]),
        ] {
            let mut state = GuestState {
                mode,
                ..Default::default()
            };
            state.registers.v[2] = [u64::MAX, 0x123456789abcdef0];
            let word = if mode == ExecutionMode::Thumb {
                (raw | 0x0c000000).rotate_left(16)
            } else {
                raw
            };
            execute(&mut state, word);
            assert_eq!(state.registers.v[0], expected);
            assert_eq!(state.registers.v[2], [u64::MAX, 0x123456789abcdef0]);
        }
    }
}

#[test]
fn unicorn_confirms_corrected_odd_d_pair_index_and_state() {
    use jinnxd_cpu::a64::Nzcv;
    let parse = |value: &str| u64::from_str_radix(value, 16).unwrap();
    let words = |value: &str| value.split(',').map(parse).collect::<Vec<_>>();
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    for row in include_str!("data/guest-vector-widening-lane-unicorn.tsv").lines() {
        let f: Vec<_> = row.split('\t').collect();
        let mode = match f[0] {
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        };
        let word = parse(f[1]) as u32;
        let raw = if mode == ExecutionMode::Thumb {
            word.rotate_left(16)
        } else {
            word
        };
        let width = 2 << ((raw >> 18) & 3);
        let small = width / 2;
        let signed = raw & 128 == 0;
        let mut state = GuestState {
            mode,
            pc: 0x1000,
            ..Default::default()
        };
        let x = words(f[3]);
        state.registers.x.copy_from_slice(&x[..31]);
        state.registers.sp = x[31];
        let v = words(f[4]);
        for (register, values) in state.registers.v.iter_mut().zip(v.chunks_exact(2)) {
            register.copy_from_slice(values);
        }
        state
            .registers
            .set_nzcv(Nzcv::from_bits(parse(f[2]) as u32));
        state.a32.q = parse(f[2]) & (1 << 27) != 0;
        state.a32.ge = ((parse(f[2]) >> 16) & 15) as u8;
        state.a32.big_endian = parse(f[2]) & 512 != 0;
        state.registers.set_fpcr(parse(f[5]) as u32);
        state.registers.fpsr = parse(f[6]) as u32;
        state.a32.fp_nzcv = Nzcv::from_bits(parse(f[7]) as u32);
        let before = state.clone();
        DecodedInstruction::decode(mode, word)
            .unwrap()
            .execute(&mut state, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!(f[15], "-", "Unicorn validation gap: {}", f[15]);
        assert_eq!(parse(f[8]), 0x1004);
        assert_eq!(words(f[10]), x);
        assert_eq!(
            parse(f[9]) & 0xf80f0200,
            u64::from(before.pstate()) & 0xf80f0200
        );
        assert_eq!(
            (parse(f[12]), parse(f[13]), parse(f[14])),
            (
                u64::from(before.registers.fpcr()),
                u64::from(before.registers.fpsr),
                u64::from(before.a32.fp_nzcv.bits())
            )
        );

        // Candidate indexing reads and writes the high D31 slice at wide width.
        let source = before.registers.v[15][1].to_le_bytes();
        let read = |offset: usize, bytes: usize| {
            let mut value = [0; 8];
            value[..bytes].copy_from_slice(&source[offset..offset + bytes]);
            u64::from_le_bytes(value)
        };
        let extend = |value: u64| {
            if signed {
                let shift = 64 - small * 8;
                i128::from(((value << shift) as i64) >> shift)
            } else {
                i128::from(value)
            }
        };
        let mut corrected = [0; 8];
        for (index, destination) in corrected.chunks_exact_mut(width as usize).enumerate() {
            let offset = index * width as usize;
            let value = i128::from(read(offset, width as usize))
                + extend(read(offset, small as usize))
                + extend(read(offset + small as usize, small as usize));
            destination.copy_from_slice(&(value as u64).to_le_bytes()[..width as usize]);
        }
        let mut expected = v;
        expected[31] = u64::from_le_bytes(corrected);
        assert_eq!(words(f[11]), expected, "{mode:?} {word:08x}");
        let mut architectural = before;
        architectural.pc = parse(f[8]);
        for (dst, src) in architectural
            .registers
            .v
            .iter_mut()
            .zip(expected.chunks_exact(2))
        {
            dst.copy_from_slice(src);
        }
        assert_eq!(state, architectural);
    }
}

#[test]
fn full_element_shifts_check_unicorn_and_validation_gaps() {
    use jinnxd_cpu::a64::Nzcv;
    let parse = |value: &str| u64::from_str_radix(value, 16).unwrap();
    let words = |value: &str| value.split(',').map(parse).collect::<Vec<_>>();
    for row in include_str!("data/guest-vector-fixed-shift-unicorn.tsv").lines() {
        let f: Vec<_> = row.split('\t').collect();
        let mode = match f[0] {
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        };
        let word = parse(f[1]) as u32;
        if f[15] != "-" {
            assert_eq!(f[15], "Invalid instruction (UC_ERR_INSN_INVALID)");
            assert!(matches!(
                (mode, word),
                (ExecutionMode::Arm, 0xf3f2f32f | 0xf3f6f32f | 0xf3faf32f)
                    | (ExecutionMode::Thumb, 0xf32ffff2 | 0xf32ffff6 | 0xf32ffffa)
            ));
            continue; // Forms the recording admits but this Unicorn model rejects.
        }
        let mut state = GuestState {
            mode,
            pc: 0x1000,
            ..Default::default()
        };
        let x = words(f[3]);
        state.registers.x.copy_from_slice(&x[..31]);
        state.registers.sp = x[31];
        for (register, values) in state
            .registers
            .v
            .iter_mut()
            .zip(words(f[4]).chunks_exact(2))
        {
            register.copy_from_slice(values);
        }
        state
            .registers
            .set_nzcv(Nzcv::from_bits(parse(f[2]) as u32));
        state.a32.q = parse(f[2]) & (1 << 27) != 0;
        state.a32.ge = ((parse(f[2]) >> 16) & 15) as u8;
        state.registers.set_fpcr(parse(f[5]) as u32);
        state.registers.fpsr = parse(f[6]) as u32;
        state.a32.fp_nzcv = Nzcv::from_bits(parse(f[7]) as u32);
        let mut expected = state.clone();
        expected.pc = parse(f[8]);
        let x = words(f[10]);
        expected.registers.x.copy_from_slice(&x[..31]);
        expected.registers.sp = x[31];
        for (register, values) in expected
            .registers
            .v
            .iter_mut()
            .zip(words(f[11]).chunks_exact(2))
        {
            register.copy_from_slice(values);
        }
        expected
            .registers
            .set_nzcv(Nzcv::from_bits(parse(f[9]) as u32));
        expected.a32.q = parse(f[9]) & (1 << 27) != 0;
        expected.a32.ge = ((parse(f[9]) >> 16) & 15) as u8;
        expected.registers.set_fpcr(parse(f[12]) as u32);
        expected.registers.fpsr = parse(f[13]) as u32;
        expected.a32.fp_nzcv = Nzcv::from_bits(parse(f[14]) as u32);
        execute(&mut state, word);
        assert_eq!(state, expected, "{mode:?} {word:08x}");
    }
}
