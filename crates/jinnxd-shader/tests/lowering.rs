use super::lower_instruction;
use crate::tests::common::scalar;

use crate::{ir::Guard, maxwell::identify};

fn execute(word: u64, registers: &mut [u32; 266], cb: &[u32]) {
    let body = lower_instruction(identify(8, word)).unwrap();
    scalar::evaluate(&body, registers, |slot, word| {
        assert_eq!(slot, 0);
        cb[usize::from(word)]
    });
}

#[test]
fn float_arithmetic_modifiers_preserve_words_and_cc() {
    let mut state = [0; 266];
    state[1] = (-1.25f32).to_bits();
    state[2] = (-2.5f32).to_bits();
    state[264] = u32::MAX;
    state[265] = u32::MAX;
    let add = 0x5c58_0000_0027_0104 | (1 << 46) | (1 << 45) | (1 << 47);
    execute(add, &mut state, &[]);
    assert_eq!(state[4], 3.75f32.to_bits());
    assert_eq!(&state[262..], &[0, 0, u32::MAX, u32::MAX]);
    execute(add | (1 << 50), &mut state, &[]);
    assert_eq!(state[4], 1f32.to_bits());

    state[1] = 2;
    state[2] = 1f32.to_bits();
    let multiply = 0x5c68_0000_0027_0104 | (1 << 41) | (1 << 44);
    execute(multiply, &mut state, &[]);
    assert_eq!(state[4], 1);
    state[1] = 8f32.to_bits();
    state[2] = 3f32.to_bits();
    execute(multiply | (1 << 48), &mut state, &[]);
    assert_eq!(state[4], (-12f32).to_bits());

    state[1] = f32::MAX.to_bits();
    state[2] = 0.125f32.to_bits();
    execute(0x5c68_0000_0027_0104 | (4 << 41), &mut state, &[]);
    assert_eq!(state[4], f32::INFINITY.to_bits());

    state[1] = (-0f32).to_bits();
    state[2] = (-0f32).to_bits();
    execute(0x5c58_0000_0027_0104 | (1 << 47), &mut state, &[]);
    assert_eq!(state[4], (-0f32).to_bits());
    assert_eq!(&state[262..], &[u32::MAX, 0, u32::MAX, u32::MAX]);
}

#[test]
fn float_fma_fuses_product_and_reads_old_wide_destination() {
    let mut state = [0; 266];
    state[1] = 0x3f80_0001;
    state[2] = 0x3f7f_fffe;
    state[3] = (-1f32).to_bits();
    execute(0x5980_0180_0027_0104, &mut state, &[]);
    assert_eq!(state[4], 0xa880_0000);

    state[1] = 2f32.to_bits();
    state[4] = 5f32.to_bits();
    let wide = 0x0c00_0000_0007_0104 | (u64::from(3f32.to_bits()) << 20);
    execute(wide, &mut state, &[]);
    assert_eq!(state[4], 11f32.to_bits());
}

#[test]
fn float_minmax_applies_modifiers_before_predicate_selection() {
    let mut state = [0; 266];
    state[1] = (-7f32).to_bits();
    let word = 0x4c60_0000_0007_0104 | (1 << 46);
    state[255] = u32::MAX;
    execute(word, &mut state, &[3f32.to_bits()]);
    assert_eq!(state[4], 3f32.to_bits());
    execute(word | (1 << 42), &mut state, &[3f32.to_bits()]);
    assert_eq!(state[4], 7f32.to_bits());
}

#[test]
fn float_conditions_distinguish_nan_order_and_signed_zero() {
    for (a, b) in [
        (1f32, 2f32),
        (2f32, 1f32),
        (1f32, 1f32),
        (-0f32, 0f32),
        (f32::INFINITY, f32::NEG_INFINITY),
        (f32::NAN, 1f32),
        (1f32, f32::NAN),
        (f32::NAN, f32::NAN),
    ] {
        let unordered = a.is_nan() || b.is_nan();
        for condition in 0..16u64 {
            let expected = match condition {
                0 => false,
                7 => !unordered,
                8 => unordered,
                15 => true,
                _ => {
                    let ordered = !unordered
                        && match condition & 7 {
                            1 => a < b,
                            2 => a == b,
                            3 => a <= b,
                            4 => a > b,
                            5 => a != b,
                            6 => a >= b,
                            _ => unreachable!(),
                        };
                    ordered || (condition & 8 != 0 && unordered)
                }
            };
            for boolean_float in [false, true] {
                let mut state = [0; 266];
                state[1] = a.to_bits();
                state[2] = b.to_bits();
                state[264] = u32::MAX;
                state[265] = u32::MAX;
                let word = 0x5800_0380_0027_0104
                    | (condition << 48)
                    | (u64::from(boolean_float) << 52)
                    | (1 << 47);
                execute(word, &mut state, &[]);
                let output = if !expected {
                    0
                } else if boolean_float {
                    1f32.to_bits()
                } else {
                    u32::MAX
                };
                assert_eq!(state[4], output, "condition {condition} {a:?}/{b:?}");
                assert_eq!(state[262], if expected { 0 } else { u32::MAX });
                assert_eq!(
                    state[263],
                    if expected && !boolean_float {
                        u32::MAX
                    } else {
                        0
                    }
                );
                assert_eq!(&state[264..], &[u32::MAX; 2]);
            }
        }
    }
}

#[test]
fn paired_float_predicates_snapshot_aliases_and_preserve_cc() {
    let mut state = [0; 266];
    state[1] = 1f32.to_bits();
    state[2] = 2f32.to_bits();
    state[255] = u32::MAX;
    state[262..].copy_from_slice(&[u32::MAX, 0, u32::MAX, 0]);
    execute(
        0x5bb0_0000_0027_0101 | (1 << 48) | (1 << 45) | (1 << 47),
        &mut state,
        &[],
    );
    assert_eq!(&state[255..257], &[u32::MAX; 2]);
    assert_eq!(&state[262..], &[u32::MAX, 0, u32::MAX, 0]);
}

#[test]
fn float_comparison_selection_keeps_words_and_set_modifiers() {
    let mut state = [0; 266];
    state[1] = 0x7fa1_2345;
    state[3] = 0xdead_beef;
    for (condition, selector, expected) in [
        (1, -1f32, state[1]),
        (1, 1f32, state[3]),
        (8, f32::NAN, state[1]),
        (7, f32::NAN, state[3]),
    ] {
        execute(
            0x53a0_0180_0007_0104 | (condition << 48),
            &mut state,
            &[selector.to_bits()],
        );
        assert_eq!(state[4], expected);
    }
    state[1] = (-3f32).to_bits();
    state[2] = (-2f32).to_bits();
    let modified = 0x5800_0380_0027_0104 | (1 << 48) | (1 << 54) | (1 << 43) | (1 << 44);
    execute(modified, &mut state, &[]);
    assert_eq!(state[4], u32::MAX);
}

fn i2i_word(
    source_format: u8,
    destination_format: u8,
    byte: u8,
    modifiers: u8,
    saturate: bool,
) -> u64 {
    0x5ce0_0000_0027_0004
        | (u64::from(destination_format & 3) << 8)
        | (u64::from(destination_format & 4) << 10)
        | (u64::from(source_format & 3) << 10)
        | (u64::from(source_format & 4) << 11)
        | (u64::from(byte) << 41)
        | (u64::from(modifiers & 1) << 49)
        | (u64::from(modifiers >> 1) << 45)
        | (u64::from(saturate) << 50)
        | (1 << 47)
}

#[test]
fn integer_conversion_saturates_and_narrows_by_source_sign() {
    let inputs = [
        0,
        1,
        127,
        128,
        255,
        256,
        32767,
        32768,
        65535,
        65536,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0x807f_01ff,
    ];
    for source in [0, 1, 2, 4, 5, 6] {
        let width = [8, 16, 32][usize::from(source & 3)];
        for destination in [0, 1, 2, 4, 5, 6] {
            let destination_width = [8, 16, 32][usize::from(destination & 3)];
            let mask = u32::MAX >> (32 - destination_width);
            for byte in 0..4 {
                if width < 32 && byte * 8 + width > 32 {
                    continue;
                }
                for input in inputs {
                    for modifiers in 0..4 {
                        for saturate in [false, true] {
                            let mut value = if width == 32 {
                                input
                            } else {
                                let bits = (input >> (byte * 8)) & (u32::MAX >> (32 - width));
                                if source & 4 != 0 {
                                    ((bits << (32 - width)) as i32 >> (32 - width)) as u32
                                } else {
                                    bits
                                }
                            };
                            if modifiers & 1 != 0 {
                                value = (value as i32).wrapping_abs() as u32;
                            }
                            if modifiers & 2 != 0 {
                                value = value.wrapping_neg();
                            }
                            let signed_destination = destination & 4 != 0;
                            let max = if signed_destination { mask >> 1 } else { mask };
                            let min = if signed_destination {
                                -(1i64 << (destination_width - 1))
                            } else {
                                0
                            };
                            let expected = if saturate {
                                if source & 4 == 0 {
                                    value.min(max)
                                } else {
                                    (i64::from(value as i32)).clamp(min, i64::from(max)) as u32
                                }
                            } else {
                                value & mask
                            };
                            let mut state = [0; 266];
                            state[2] = input;
                            state[264..].fill(u32::MAX);
                            execute(
                                i2i_word(source, destination, byte, modifiers, saturate),
                                &mut state,
                                &[],
                            );
                            assert_eq!(
                                state[4], expected,
                                "I2I {source}/{destination} byte{byte} mod{modifiers} sat{saturate} input{input:x}"
                            );
                            assert_eq!(state[262], if expected == 0 { u32::MAX } else { 0 });
                            assert_eq!(
                                state[263],
                                if (expected as i32) < 0 { u32::MAX } else { 0 }
                            );
                            assert_eq!(&state[264..], &[u32::MAX; 2]);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn invalid_integer_conversion_keeps_registers_and_warns_if_run() {
    for (source, destination) in [(3, 0), (7, 0), (0, 3), (0, 7)] {
        let word = i2i_word(source, destination, 0, 3, true);
        let body = lower_instruction(identify(8, word)).unwrap();
        assert_eq!(body.warnings, ["Invalid I2I encoding."]);
        let mut state = [0x1234_5678; 266];
        let before = state;
        scalar::evaluate(&body, &mut state, |_, _| unreachable!());
        assert_eq!(state, before);
        let skipped = lower_instruction(identify(8, word | (1 << 19))).unwrap();
        assert!(skipped.warnings.is_empty());
    }
}

fn put_double(state: &mut [u32; 266], register: usize, bits: u64) {
    state[register] = bits as u32;
    state[register | 1] = (bits >> 32) as u32;
}

fn double_bits(state: &[u32; 266], register: usize) -> u64 {
    u64::from(state[register]) | (u64::from(state[register | 1]) << 32)
}

#[test]
fn double_arithmetic_preserves_word_pairs_precision_and_flags() {
    let mut state = [0; 266];
    put_double(&mut state, 2, (-1.25f64).to_bits());
    put_double(&mut state, 4, (-2.5f64).to_bits());
    state[264..].fill(u32::MAX);
    let add = (0x171cu64 << 50)
        | 6
        | (2 << 8)
        | (4 << 20)
        | (7 << 16)
        | (1 << 46)
        | (1 << 45)
        | (1 << 47);
    execute(add, &mut state, &[]);
    assert_eq!(double_bits(&state, 6), 3.75f64.to_bits());
    assert_eq!(&state[262..], &[0, 0, u32::MAX, u32::MAX]);

    put_double(&mut state, 2, 0x3ff0_0000_0000_0001);
    put_double(&mut state, 4, 0x3fef_ffff_ffff_fffe);
    put_double(&mut state, 6, (-1f64).to_bits());
    let fused = (0x16dcu64 << 50) | 8 | (2 << 8) | (4 << 20) | (6 << 39) | (7 << 16);
    execute(fused, &mut state, &[]);
    assert_eq!(double_bits(&state, 8), 0xb970_0000_0000_0000);

    put_double(&mut state, 2, (-0f64).to_bits());
    put_double(&mut state, 4, 1f64.to_bits());
    let multiply = (0x1720u64 << 50) | 6 | (2 << 8) | (4 << 20) | (7 << 16) | (1 << 47);
    execute(multiply, &mut state, &[]);
    assert_eq!(double_bits(&state, 6), (-0f64).to_bits());
    assert_eq!(&state[262..], &[u32::MAX, 0, u32::MAX, u32::MAX]);
}

#[test]
fn double_cb_and_immediate_inputs_select_paired_and_high_words() {
    let mut state = [0; 266];
    put_double(&mut state, 2, 1.25f64.to_bits());
    let add_cb = (0x131cu64 << 50) | 6 | (2 << 8) | (7 << 16);
    let bits = 2.5f64.to_bits();
    execute(add_cb, &mut state, &[bits as u32, (bits >> 32) as u32]);
    assert_eq!(double_bits(&state, 6), 3.75f64.to_bits());
    let add_immediate = (0x0e1cu64 << 50) | 6 | (2 << 8) | (7 << 16) | (0x40040 << 20);
    execute(add_immediate, &mut state, &[]);
    assert_eq!(double_bits(&state, 6), 3.75f64.to_bits());
}

#[test]
fn double_pair_aliases_and_rz_match_recorded_words() {
    let mut state = [0; 266];
    state[3] = 0x3ff0_0000;
    put_double(&mut state, 4, 1f64.to_bits());
    state[8] = 0x1234_5678;
    let value = f64::from_bits(0x3ff0_0000_3ff0_0000) + 1f64;
    let add = (0x171cu64 << 50) | 7 | (3 << 8) | (4 << 20) | (7 << 16);
    execute(add, &mut state, &[]);
    assert_eq!(state[7], (value.to_bits() >> 32) as u32);
    assert_eq!(state[8], 0x1234_5678);

    put_double(&mut state, 2, f64::NAN.to_bits());
    let before = state;
    let discard = (0x1720u64 << 50) | 255 | (2 << 8) | (4 << 20) | (7 << 16) | (1 << 47);
    execute(discard, &mut state, &[]);
    assert_eq!(&state[..262], &before[..262]);
    assert_eq!(&state[262..264], &[0, 0]);
}

#[test]
fn double_conditions_preserve_precision_and_order_nan() {
    for (a, b) in [
        (1f64, f64::from_bits(0x3ff0_0000_0000_0001)),
        (2f64, 1f64),
        (1f64, 1f64),
        (-0f64, 0f64),
        (f64::NAN, 1f64),
        (1f64, f64::NAN),
    ] {
        let unordered = a.is_nan() || b.is_nan();
        for condition in 0..16 {
            let expected = match condition {
                0 => false,
                7 => !unordered,
                8 => unordered,
                15 => true,
                _ => {
                    let ordered = !unordered
                        && match condition & 7 {
                            1 => a < b,
                            2 => a == b,
                            3 => a <= b,
                            4 => a > b,
                            5 => a != b,
                            6 => a >= b,
                            _ => unreachable!(),
                        };
                    ordered || (condition & 8 != 0 && unordered)
                }
            };
            for boolean_float in [false, true] {
                let mut state = [0; 266];
                put_double(&mut state, 2, a.to_bits());
                put_double(&mut state, 4, b.to_bits());
                state[7] = 0xdead_beef;
                state[264..].fill(u32::MAX);
                let word = (0x1640u64 << 50)
                    | 6
                    | (2 << 8)
                    | (4 << 20)
                    | (7 << 16)
                    | (7 << 39)
                    | (condition << 48)
                    | (u64::from(boolean_float) << 52)
                    | (1 << 47);
                execute(word, &mut state, &[]);
                assert_eq!(
                    state[6],
                    if !expected {
                        0
                    } else if boolean_float {
                        1f32.to_bits()
                    } else {
                        u32::MAX
                    }
                );
                assert_eq!(state[7], 0xdead_beef);
                assert_eq!(
                    &state[262..],
                    &[
                        if expected { 0 } else { u32::MAX },
                        if expected && !boolean_float {
                            u32::MAX
                        } else {
                            0
                        },
                        u32::MAX,
                        u32::MAX
                    ]
                );
            }
        }
    }
}

#[test]
fn double_minmax_and_paired_sets_snapshot_predicate() {
    let mut state = [0; 266];
    put_double(
        &mut state,
        2,
        (-f64::from_bits(0x3ff0_0000_0000_0001)).to_bits(),
    );
    put_double(&mut state, 4, 2f64.to_bits());
    state[255] = u32::MAX;
    state[262..].copy_from_slice(&[u32::MAX, 0, u32::MAX, 0]);
    let minmax = (0x1714u64 << 50) | 6 | (2 << 8) | (4 << 20) | (7 << 16) | (1 << 46);
    execute(minmax, &mut state, &[]);
    assert_eq!(double_bits(&state, 6), 0x3ff0_0000_0000_0001);
    execute(minmax | (1 << 42), &mut state, &[]);
    assert_eq!(double_bits(&state, 6), 2f64.to_bits());
    let paired = (0x16e0u64 << 50)
        | 1
        | (2 << 8)
        | (4 << 20)
        | (7 << 16)
        | (1 << 48)
        | (1 << 45)
        | (1 << 47);
    execute(paired, &mut state, &[]);
    assert_eq!(&state[255..257], &[u32::MAX; 2]);
    assert_eq!(&state[262..], &[u32::MAX, 0, u32::MAX, 0]);
}

#[test]
fn integer_to_float_modifies_before_byte_selection() {
    let mut state = [0; 266];
    state[2] = 0x8000_0001;
    state[3] = 0x1234_5678;
    state[262..].copy_from_slice(&[u32::MAX, 0, u32::MAX, 0]);
    let convert = (0x172eu64 << 50) | 4 | (2 << 20) | (7 << 16) | (2 << 8) | (1 << 49) | (1 << 47);
    execute(convert, &mut state, &[]);
    assert_eq!(state[4], 255f32.to_bits());
    state[2] = 255;
    execute(convert | (4 << 11), &mut state, &[]);
    assert_eq!(state[4], (-1f32).to_bits());
    state[2] = u32::MAX;
    let wide = (0x172eu64 << 50) | 4 | (2 << 20) | (7 << 16) | (3 << 8) | (3 << 10);
    execute(wide, &mut state, &[]);
    assert_eq!(double_bits(&state, 4), f64::from(u32::MAX).to_bits());
    execute(wide | (4 << 11), &mut state, &[]);
    assert_eq!(double_bits(&state, 4), (-1f64).to_bits());
    let unsigned_word = (convert & !((7 << 10) | (1 << 13) | (1 << 49))) | (2 << 10);
    state[2] = u32::MAX;
    execute(unsigned_word, &mut state, &[]);
    assert_eq!(state[4], 0x4f80_0000);
    let half = (unsigned_word & !(3 << 8)) | (1 << 8);
    for (input, output) in [(2049, 0x6800), (65504, 0x7bff), (u32::MAX, 0x7c00)] {
        state[2] = input;
        execute(half, &mut state, &[]);
        assert_eq!(state[4], output);
    }
    assert_eq!(&state[262..], &[u32::MAX, 0, u32::MAX, 0]);
}

#[test]
fn float_conversion_keeps_half_bounds_and_zeroes_unused_half() {
    let mut state = [0; 266];
    state[262..].copy_from_slice(&[u32::MAX, 0, u32::MAX, 0]);
    let unpack = (0x172au64 << 50)
        | 4
        | (2 << 20)
        | (7 << 16)
        | (2 << 8)
        | (1 << 10)
        | (1 << 44)
        | (1 << 47);
    for (half, expected) in [
        (1, (2f32).powi(-24)),
        (0x8000, -0f32),
        (0x7bff, 65504f32),
        (0x7c00, f32::INFINITY),
        (0xfc00, f32::NEG_INFINITY),
    ] {
        state[2] = half | (0xdead << 16);
        execute(unpack, &mut state, &[]);
        assert_eq!(state[4], expected.to_bits());
        state[2] = (half << 16) | 0xdead;
        execute(unpack | (1 << 41), &mut state, &[]);
        assert_eq!(state[4], expected.to_bits());
    }
    state[2] = 0x7e00;
    execute(unpack, &mut state, &[]);
    assert!(f32::from_bits(state[4]).is_nan());
    let pack = (0x172au64 << 50) | 4 | (2 << 20) | (7 << 16) | (1 << 8) | (2 << 10);
    for (input, expected) in [
        (1.0f32 + 2f32.powi(-11), 0x3c00),
        (1.0 + 3.0 * 2f32.powi(-11), 0x3c02),
        (-0f32, 0x8000),
        (f32::INFINITY, 0x7c00),
        (f32::NEG_INFINITY, 0xfc00),
        ((2f32).powi(-24), 1),
        ((2f32).powi(-25), 0),
        (3.0 * (2f32).powi(-25), 2),
        ((2f32).powi(-14), 0x400),
        (66000.0, 0x7c00),
    ] {
        state[2] = input.to_bits();
        execute(pack, &mut state, &[]);
        assert_eq!(state[4], expected);
    }
    assert_eq!(&state[262..], &[u32::MAX, 0, u32::MAX, 0]);
}

#[test]
fn float_to_integer_rounds_first_and_keeps_partial_u64_behavior() {
    let mut state = [0; 266];
    state[5] = 0x1234_5678;
    state[262..].copy_from_slice(&[u32::MAX, 0, u32::MAX, 0]);
    let convert = (0x172cu64 << 50)
        | 4
        | (2 << 20)
        | (7 << 16)
        | (2 << 8)
        | (1 << 12)
        | (2 << 10)
        | (1 << 47);
    for (input, expected) in [(2.5f32, [2, 2, 3, 2]), (-2.5, [-2, -3, -2, -2])] {
        state[2] = input.to_bits();
        for (mode, result) in expected.into_iter().enumerate() {
            execute(convert | ((mode as u64) << 39), &mut state, &[]);
            assert_eq!(state[4], result as u32);
        }
    }
    state[2] = (-2.5f32).to_bits();
    let unsigned_wide = (convert & !((3 << 8) | (1 << 12))) | (3 << 8);
    let body = lower_instruction(identify(8, unsigned_wide)).unwrap();
    assert_eq!(body.warnings, ["Unimplemented 64-bits F2I."]);
    execute(unsigned_wide, &mut state, &[]);
    assert_eq!(state[4], 0);
    assert_eq!(state[5], 0x1234_5678);
    assert_eq!(&state[262..], &[u32::MAX, 0, u32::MAX, 0]);
}

#[test]
fn float_width_conversion_keeps_double_rounding_and_saturation() {
    let mut state = [0; 266];
    let convert = (0x172au64 << 50) | 4 | (2 << 20) | (7 << 16);
    state[2] = 0x3f80_0001;
    execute(convert | (2 << 10) | (3 << 8), &mut state, &[]);
    assert_eq!(
        u64::from(state[4]) | (u64::from(state[5]) << 32),
        0x3ff0_0000_2000_0000
    );
    let bits = (1.0f64 + 2f64.powi(-24)).to_bits();
    state[2] = bits as u32;
    state[3] = (bits >> 32) as u32;
    execute(convert | (3 << 10) | (2 << 8), &mut state, &[]);
    assert_eq!(state[4], 1f32.to_bits());
    let same_double = convert | (3 << 10) | (3 << 8);
    for (input, outputs) in [
        (2.5f64, [2f64, 2.0, 3.0, 2.0]),
        (-2.5, [-2.0, -3.0, -2.0, -2.0]),
    ] {
        for (mode, output) in outputs.into_iter().enumerate() {
            let bits = input.to_bits();
            state[2] = bits as u32;
            state[3] = (bits >> 32) as u32;
            let round = 4 + mode as u64;
            execute(
                same_double | ((round & 3) << 39) | ((round & 4) << 40),
                &mut state,
                &[],
            );
            assert_eq!(
                u64::from(state[4]) | (u64::from(state[5]) << 32),
                output.to_bits()
            );
        }
    }
    for (input, output) in [(-2f64, 0f64), (2.0, 1.0), (0.25, 0.25)] {
        let bits = input.to_bits();
        state[2] = bits as u32;
        state[3] = (bits >> 32) as u32;
        execute(same_double | (1 << 50), &mut state, &[]);
        assert_eq!(
            u64::from(state[4]) | (u64::from(state[5]) << 32),
            output.to_bits()
        );
    }
}

#[test]
fn float_to_integer_clamps_after_conversion_at_wide_precision() {
    let mut state = [0; 266];
    let convert = (0x172cu64 << 50) | 4 | (2 << 20) | (7 << 16) | (3 << 39);
    for (input, signed, output) in [
        (40000f32, true, 32767u32),
        (-40000.0, true, (-32768i32) as u32),
        (70000.0, false, 65535),
        (-1.0, false, 0),
    ] {
        state[2] = input.to_bits();
        execute(
            convert | (2 << 10) | (1 << 8) | (u64::from(signed) << 12),
            &mut state,
            &[],
        );
        assert_eq!(state[4], output);
    }
    let bits = (3f64 - 2f64.powi(-51)).to_bits();
    state[2] = bits as u32;
    state[3] = (bits >> 32) as u32;
    execute(convert | (3 << 10) | (2 << 8) | (1 << 12), &mut state, &[]);
    assert_eq!(state[4], 2);
    state[2] = 0xc100_0000;
    execute(
        convert | (1 << 10) | (2 << 8) | (1 << 12) | (1 << 41),
        &mut state,
        &[],
    );
    assert_eq!(state[4], (-2i32) as u32);
}

#[test]
fn float_formats_reject_invalid_and_half_double_conversions() {
    for (prefix, source, destination) in [
        (0x172a, 0, 2),
        (0x172a, 2, 0),
        (0x172a, 1, 3),
        (0x172a, 3, 1),
        (0x172c, 0, 2),
        (0x172e, 2, 0),
    ] {
        let word = (prefix << 50) | (7 << 16) | (source << 10) | (destination << 8);
        assert!(lower_instruction(identify(8, word)).is_err());
        let never = lower_instruction(identify(8, word | (1 << 19))).unwrap();
        assert!(never.operations.is_empty());
        assert!(never.warnings.is_empty());
    }
}

#[test]
fn range_reduction_is_a_move_with_operand_modifiers() {
    let mut state = [0; 266];
    state[2] = (-2.5f32).to_bits();
    let reduce = (0x1724u64 << 50) | 4 | (2 << 20) | (7 << 16);
    for mode in [0, 1] {
        execute(reduce | (mode << 39), &mut state, &[]);
        assert_eq!(state[4], (-2.5f32).to_bits());
        execute(reduce | (mode << 39) | (1 << 49), &mut state, &[]);
        assert_eq!(state[4], 2.5f32.to_bits());
        execute(
            reduce | (mode << 39) | (1 << 49) | (1 << 45),
            &mut state,
            &[],
        );
        assert_eq!(state[4], (-2.5f32).to_bits());
    }
    state[2] = 0x7fc0_1234;
    execute(reduce, &mut state, &[]);
    assert_eq!(state[4], 0x7fc0_1234);
}

#[test]
fn multifunction_and_double_high_operations_preserve_words() {
    let mut state = [0; 266];
    state[262..].copy_from_slice(&[u32::MAX, 0, u32::MAX, 0]);
    let math = (0x1420u64 << 50) | 4 | (2 << 8) | (7 << 16);
    for (operation, input, expected) in [
        (0, 0f32, 1f32),
        (1, 0.0, 0.0),
        (2, 3.0, 8.0),
        (3, 8.0, 3.0),
        (4, 2.0, 0.5),
        (5, 4.0, 0.5),
        (8, 4.0, 2.0),
    ] {
        state[2] = input.to_bits();
        execute(math | (operation << 20), &mut state, &[]);
        assert_eq!(state[4], expected.to_bits());
    }
    for (operation, input, output) in [(6, 0x4000_0000, 0x3fe0_0000), (7, 0x4010_0000, 0x3fe0_0000)]
    {
        state[2] = input;
        execute(math | (operation << 20), &mut state, &[]);
        assert_eq!(state[4], output);
    }
    state[2] = 0x4000_0000;
    execute(math | (6 << 20) | (1 << 50), &mut state, &[]);
    assert_eq!(state[4], 1f32.to_bits());
    state[2] = (-0f32).to_bits();
    execute(math | (1 << 20), &mut state, &[]);
    assert_eq!(state[4], (-0f32).to_bits());
    state[2] = 0;
    execute(math | (4 << 20), &mut state, &[]);
    assert_eq!(state[4], f32::INFINITY.to_bits());
    execute(math | (3 << 20), &mut state, &[]);
    assert_eq!(state[4], f32::NEG_INFINITY.to_bits());
    state[2] = (-1f32).to_bits();
    execute(math | (8 << 20), &mut state, &[]);
    assert!(f32::from_bits(state[4]).is_nan());
    state[2] = (-2f32).to_bits();
    execute(math | (4 << 20) | (1 << 46), &mut state, &[]);
    assert_eq!(state[4], 0.5f32.to_bits());
    execute(
        math | (4 << 20) | (1 << 46) | (1 << 48) | (1 << 50),
        &mut state,
        &[],
    );
    assert_eq!(state[4], 0f32.to_bits());
    // The evaluator accepts only angles in the range Vulkan specifies precision for.
    for (cosine, angle) in [(true, 800_000f32), (false, -800_000f32), (false, 0.5)] {
        state[2] = angle.to_bits();
        execute(math | (u64::from(!cosine) << 20), &mut state, &[]);
        let exact = f64::from(angle);
        let exact = if cosine { exact.cos() } else { exact.sin() };
        assert!((f64::from(f32::from_bits(state[4])) - exact).abs() < 0.03);
    }
    state[2] = (-2f32).to_bits();
    for operation in 9..16 {
        let word = math | (operation << 20);
        let body = lower_instruction(identify(8, word)).unwrap();
        assert_eq!(
            body.warnings,
            [format!("Invalid MUFU operation \"{operation}\".")]
        );
        execute(word, &mut state, &[]);
        assert_eq!(state[4], state[2]);
        assert!(
            lower_instruction(identify(8, word | (1 << 19)))
                .unwrap()
                .warnings
                .is_empty()
        );
    }
    assert_eq!(&state[262..], &[u32::MAX, 0, u32::MAX, 0]);
}

#[test]
fn packed_half_arithmetic_keeps_swizzles_and_merges_halves() {
    let mut state = [0; 266];
    state[2] = 0x4000_3c00;
    state[3] = 0x4400_4200;
    state[6] = 0x4800_4700;
    let add = (0x1744u64 << 50) | 6 | (2 << 8) | (3 << 20) | (7 << 16);
    execute(add, &mut state, &[]);
    assert_eq!(state[6], 0x4600_4400);
    state[6] = 0x4800_4700;
    execute(add | (2 << 49), &mut state, &[]);
    assert_eq!(state[6], 0x4800_4400);
    state[6] = 0x4800_4700;
    execute(add | (3 << 49), &mut state, &[]);
    assert_eq!(state[6], 0x4600_4700);
    execute(add | (1 << 49), &mut state, &[]);
    assert_eq!(state[6], 4f32.to_bits());
    execute(add | (2 << 47) | (3 << 28), &mut state, &[]);
    assert_eq!(state[6], 0x4500_4500);
    let multiply = (0x1742u64 << 50) | 6 | (2 << 8) | (3 << 20) | (7 << 16) | (1 << 31);
    execute(multiply, &mut state, &[]);
    assert_eq!(state[6], 0xc800_c200);
}

#[test]
fn packed_half_fma_uses_f32_lanes_and_old_immediate_destination() {
    let mut state = [0; 266];
    state[2] = 0x3f80_0001;
    state[3] = 0x3f7f_fffe;
    state[4] = (-1f32).to_bits();
    let fused = (0x1740u64 << 50)
        | 6
        | (2 << 8)
        | (3 << 20)
        | (4 << 39)
        | (7 << 16)
        | (1 << 47)
        | (1 << 28)
        | (1 << 35)
        | (1 << 49);
    execute(fused, &mut state, &[]);
    assert_eq!(state[6], 0xa880_0000);
    state[2] = 0x4000_3c00;
    state[6] = 0x4400_4200;
    let immediate = (0x0a00u64 << 50) | 6 | (2 << 8) | (7 << 16) | (0x4000_3c00u64 << 20);
    execute(immediate, &mut state, &[]);
    assert_eq!(state[6], 0x4800_4400);
}

#[test]
fn packed_half_rounding_and_saturation_preserve_flags() {
    let mut state = [0; 266];
    state[262..].copy_from_slice(&[u32::MAX, 0, u32::MAX, 0]);
    let add = (0x1744u64 << 50) | 6 | (2 << 8) | (3 << 20) | (7 << 16);
    state[2] = 0x0001_0001;
    state[3] = 0x0001_0001;
    execute(add, &mut state, &[]);
    assert_eq!(state[6], 0x0002_0002);
    state[3] = 0x1000_1000;
    for (input, expected) in [(0x3c00_3c00, 0x3c00_3c00), (0x3c01_3c01, 0x3c02_3c02)] {
        state[2] = input;
        execute(add, &mut state, &[]);
        assert_eq!(state[6], expected);
    }
    state[2] = 0x8000_8000;
    state[3] = 0x8000_8000;
    execute(add, &mut state, &[]);
    assert_eq!(state[6], 0x8000_8000);
    let multiply = (0x1742u64 << 50) | 6 | (2 << 8) | (3 << 20) | (7 << 16) | (1 << 32);
    state[2] = 0x7bff_c000;
    state[3] = 0x4000_4200;
    execute(multiply, &mut state, &[]);
    assert_eq!(state[6], 0x3c00_0000);
    assert_eq!(&state[262..], &[u32::MAX, 0, u32::MAX, 0]);
}

#[test]
fn packed_half_sets_keep_lane_booleans_and_flags() {
    let mut state = [0; 266];
    state[2] = 0x4200_3c00;
    state[3] = 0x4000_4000;
    state[262..].copy_from_slice(&[u32::MAX, 0, u32::MAX, 0]);
    let set = (0x1746u64 << 50) | 6 | (2 << 8) | (3 << 20) | (7 << 16) | (1 << 35) | (3 << 45);
    execute(set, &mut state, &[]);
    assert_eq!(state[6], 0x0000_ffff);
    execute(set | (1 << 49), &mut state, &[]);
    assert_eq!(state[6], 0x0000_3c00);
    state[255] = u32::MAX;
    for (mode, expected) in [
        (0, 0x0000_ffff),
        (1, u32::MAX),
        (2, 0xffff_0000),
        (3, 0x0000_ffff),
    ] {
        execute((set & !(3 << 45)) | (mode << 45), &mut state, &[]);
        assert_eq!(state[6], expected);
    }
    let paired = (0x1748u64 << 50) | 1 | (2 << 8) | (3 << 20) | (7 << 16) | (1 << 35) | (3 << 45);
    execute(paired, &mut state, &[]);
    assert_eq!(&state[255..257], &[u32::MAX, 0]);
    execute(paired | (1 << 49), &mut state, &[]);
    assert_eq!(&state[255..257], &[0, u32::MAX]);
    state[2] = 0x0000_3c00;
    execute(paired, &mut state, &[]);
    assert_eq!(&state[255..257], &[u32::MAX; 2]);
    execute(paired | (1 << 49), &mut state, &[]);
    assert_eq!(&state[255..257], &[u32::MAX, 0]);
    state[2] = 0x4200_3c00;
    state[255] = 0;
    execute((paired & !(3 << 45)) | (1 << 45), &mut state, &[]);
    assert_eq!(&state[255..257], &[u32::MAX, 0]);
    state[2] = 0xc000_3c00;
    let cb = (0x1fa0u64 << 50)
        | 1
        | (2 << 8)
        | (7 << 16)
        | (1 << 49)
        | (3 << 45)
        | (1 << 44)
        | (1 << 54);
    execute(cb, &mut state, &[(-1.5f32).to_bits()]);
    assert_eq!(&state[255..257], &[u32::MAX, 0]);
    assert_eq!(&state[262..], &[u32::MAX, 0, u32::MAX, 0]);
}

#[test]
fn packed_half_conditions_distinguish_nan_and_numeric_lanes() {
    let mut state = [0; 266];
    state[2] = 0x3c00_7e00;
    state[3] = 0x4000_3c00;
    let set = (0x1746u64 << 50) | 6 | (2 << 8) | (3 << 20) | (7 << 16) | (3 << 45);
    let nan = [
        false, false, false, false, false, false, false, false, true, true, true, true, true, true,
        true, true,
    ];
    let less = [
        false, true, false, true, false, true, false, true, false, true, false, true, false, true,
        false, true,
    ];
    for (a, b) in [(0x3c00_7e00, 0x4000_3c00), (0x3c00_3c00, 0x4000_7e00)] {
        state[2] = a;
        state[3] = b;
        for condition in 0..16 {
            execute(set | ((condition as u64) << 35), &mut state, &[]);
            assert_eq!(
                state[6],
                (u32::from(nan[condition]) * 0xffff)
                    | ((u32::from(less[condition]) * 0xffff) << 16)
            );
        }
    }
    state[2] = 0x8000_0000;
    state[3] = 0x0000_8000;
    execute(set | (2 << 35), &mut state, &[]);
    assert_eq!(state[6], u32::MAX);
}

#[test]
fn scalar_stubs_preserve_all_words_and_exact_emission_warnings() {
    for (form, prefix) in [
        ("FchkR", 5922u64),
        ("FchkI", 3618),
        ("FchkC", 4898),
        ("PrmtR", 5872),
        ("PrmtI", 3504),
        ("PrmtC", 4848),
        ("PrmtRc", 5360),
        ("IdpR", 5374),
        ("IdpC", 5366),
        ("ImadspR", 5792),
        ("ImadspI", 3360),
        ("ImadspC", 4768),
        ("ImadspRc", 5280),
        ("Vabsdiff", 5376),
        ("Vabsdiff4", 5120),
        ("Vadd", 2048),
        ("Vset", 4096),
        ("Vshl", 5568),
        ("Vshr", 5504),
    ] {
        for (predicate, inverted) in [(0, false), (0, true), (7, false), (7, true)] {
            let word = (prefix << 50)
                | 3
                | (1 << 8)
                | (2 << 20)
                | (3 << 39)
                | (predicate << 16)
                | (u64::from(inverted) << 19);
            let body = lower_instruction(identify(8, word)).unwrap();
            assert!(body.operations.is_empty(), "{form}");
            let warnings = if predicate == 7 && inverted {
                vec![]
            } else {
                vec![format!("Shader instruction {form} is not implemented.")]
            };
            assert_eq!(body.warnings, warnings, "{form}");
            let mut state = std::array::from_fn(|index| (index as u32).wrapping_mul(0x1357_9bdf));
            let expected = state;
            scalar::evaluate(&body, &mut state, |_, _| {
                panic!("unimplemented-instruction stubs do not read CB inputs")
            });
            assert_eq!(state, expected, "{form}");
        }
    }
}

#[test]
fn system_resource_stubs_keep_words_and_ignore_predicate_fields() {
    for (form, prefix, no_predicate) in [
        ("AtomCas", 0x3bbcu64, false),
        ("AtomsCas", 0x3b80, false),
        ("B2r", 0x3c2e, false),
        ("Bpt", 0x38e8, true),
        ("Cctl", 0x3bd8, false),
        ("Cctll", 0x3be0, false),
        ("Cctlt", 0x3afc, false),
        ("Cs2r", 0x1432, false),
        ("Getcrsptr", 0x38b0, true),
        ("Getlmembase", 0x38b4, true),
        ("Ide", 0x38e4, true),
        ("Lepc", 0x1434, false),
        ("Pixld", 0x3bfa, false),
        ("R2b", 0x3c30, false),
        ("Ram", 0x38e0, true),
        ("Sam", 0x38dc, true),
        ("Setcrsptr", 0x38b8, true),
        ("Setlmembase", 0x38bc, true),
        ("Stp", 0x3ba8, true),
        ("Txa", 0x37d0, false),
    ] {
        for (predicate, inverted) in [(0, false), (0, true), (7, false), (7, true)] {
            let word = (prefix << 50)
                | 6
                | (2 << 8)
                | (3 << 20)
                | (predicate << 16)
                | (u64::from(inverted) << 19);
            let body = lower_instruction(identify(8, word)).unwrap();
            assert!(body.operations.is_empty(), "{form}");
            if no_predicate {
                assert_eq!(body.guard, Guard::Always, "{form}");
            }
            let warnings = if !no_predicate && predicate == 7 && inverted {
                vec![]
            } else {
                vec![format!("Shader instruction {form} is not implemented.")]
            };
            assert_eq!(body.warnings, warnings, "{form}");
            let mut state = std::array::from_fn(|index| (index as u32).wrapping_mul(0x1357_9bdf));
            let expected = state;
            scalar::evaluate(&body, &mut state, |_, _| {
                panic!("unimplemented-instruction stubs read no resource words")
            });
            assert_eq!(state, expected, "{form}");
        }
    }
}

#[test]
fn isberd_copies_the_vertex_offset_and_preserves_other_words() {
    for (destination, source) in [(6, 2), (2, 2), (6, 255), (255, 2)] {
        for flags in [0u64, (3 << 47) | (3 << 33) | (1 << 32) | (1 << 31)] {
            for predicate in [0, 7] {
                for inverted in [false, true] {
                    let word = (0x3bf4 << 50)
                        | destination
                        | (source << 8)
                        | flags
                        | (predicate << 16)
                        | (u64::from(inverted) << 19);
                    let body = lower_instruction(identify(8, word)).unwrap();
                    assert!(body.warnings.is_empty());
                    for value in [0, 0x8000_0001, u32::MAX] {
                        let mut state = [0x5555_aaaa; 266];
                        state[2] = value;
                        let mut expected = state;
                        if destination != 255 && ((predicate == 7 || state[255] != 0) != inverted) {
                            expected[destination as usize] = if source == 255 { 0 } else { value };
                        }
                        scalar::evaluate(&body, &mut state, |_, _| unreachable!());
                        assert_eq!(state, expected);
                    }
                }
            }
        }
    }
}

#[test]
fn proprietary_vote_is_silently_omitted_for_all_guards() {
    for (predicate, inverted) in [(0, false), (0, true), (7, false), (7, true)] {
        let word =
            (5176u64 << 50) | (predicate << 16) | (u64::from(inverted) << 19) | (0x0fff_ffff << 20);
        let body = lower_instruction(identify(8, word)).unwrap();
        assert!(body.operations.is_empty());
        assert!(body.warnings.is_empty());
    }
}

fn video_selects(word: u64, a: u8, b: u8) -> u64 {
    word | (u64::from(a & 7) << 36)
        | (u64::from(a >> 3) << 48)
        | (u64::from(b & 7) << 28)
        | (u64::from(b >> 3) << 49)
}

#[test]
fn video_multiply_add_selects_bytes_and_halves_without_cc() {
    let mut state = [0; 266];
    state[2] = 0x807f_fe01;
    state[3] = 1;
    state[262..].copy_from_slice(&[u32::MAX, 0, u32::MAX, 0]);
    let word = (0x17c0u64 << 50)
        | 6
        | (2 << 8)
        | (3 << 20)
        | (7 << 16)
        | (255 << 39)
        | (1 << 50)
        | (1 << 47);
    let expected = [
        1,
        254,
        127,
        128,
        0xfe01,
        0x807f,
        0x807f_fe01,
        0x807f_fe01,
        1,
        (-2i32) as u32,
        127,
        (-128i32) as u32,
        (-511i32) as u32,
        (-32641i32) as u32,
        0x807f_fe01,
        0x807f_fe01,
    ];
    for (selection, expected) in expected.into_iter().enumerate() {
        execute(video_selects(word, selection as u8, 6), &mut state, &[]);
        assert_eq!(state[6], expected, "selection {selection}");
        assert_eq!(&state[262..], &[u32::MAX, 0, u32::MAX, 0]);
    }
    let immediate = word & !((1 << 50) | (0xffff << 20));
    execute(
        video_selects(immediate | (0xffff << 20), 0, 8),
        &mut state,
        &[],
    );
    assert_eq!(state[6], u32::MAX);
}

#[test]
fn video_multiply_add_matches_carries_scaling_and_saturation() {
    let base = (0x17c0u64 << 50) | 6 | (2 << 8) | (3 << 20) | (4 << 39) | (7 << 16) | (1 << 50);
    for (a, b, c) in [
        (0, 1, u32::MAX),
        (1, 1, u32::MAX),
        (u32::MAX, u32::MAX, 1),
        (0x8000_0000, 2, 0),
        (0x7fff_ffff, 2, 0),
        (0x8000_0001, 0x8000_0001, 0x8000_0000),
    ] {
        for signed_a in [false, true] {
            for signed_b in [false, true] {
                for mode in 0..4u64 {
                    for (scale, shift) in [(0, 0), (1, 7), (2, 15), (3, 0)] {
                        for saturate in [false, true] {
                            let a_wide = if signed_a {
                                i128::from(a as i32)
                            } else {
                                i128::from(a)
                            };
                            let b_wide = if signed_b {
                                i128::from(b as i32)
                            } else {
                                i128::from(b)
                            };
                            let product = a_wide * b_wide * if mode == 2 { -1 } else { 1 };
                            let addend = if mode == 1 { c.wrapping_neg() } else { c };
                            let wide =
                                (product + i128::from(addend) + i128::from(mode == 3)) as u64;
                            let signed_result = signed_a || signed_b || matches!(mode, 1 | 2);
                            let wide = if signed_result {
                                ((wide as i64) >> shift) as u64
                            } else {
                                wide >> shift
                            };
                            let expected = if !saturate {
                                wide as u32
                            } else if signed_result {
                                (wide as i64).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as u32
                            } else {
                                (wide as i64).clamp(0, i64::from(u32::MAX)) as u32
                            };
                            let word = video_selects(
                                base,
                                if signed_a { 14 } else { 6 },
                                if signed_b { 14 } else { 6 },
                            ) | (mode << 53)
                                | (scale << 51)
                                | (u64::from(saturate) << 55);
                            let mut state = [0; 266];
                            state[2] = a;
                            state[3] = b;
                            state[4] = c;
                            execute(word, &mut state, &[]);
                            assert_eq!(
                                state[6], expected,
                                "{a:08x} * {b:08x} + {c:08x}, mode {mode}, shift {shift}, sat {saturate}, signed {signed_a}/{signed_b}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn video_minmax_selects_mixed_sign_saturates_and_accumulates() {
    let mut state = [0; 266];
    state[2] = (-5i32) as u32;
    state[3] = u32::MAX;
    state[4] = 0;
    let base = video_selects(
        (0x0e80u64 << 50) | 6 | (2 << 8) | (3 << 20) | (4 << 39) | (7 << 16) | (1 << 50),
        14,
        6,
    );
    // The unsigned word above INT_MAX is selected even for this minimum, as in the recorded
    // reference.
    execute(base | (4 << 51), &mut state, &[]);
    assert_eq!(state[6], u32::MAX);
    state[4] = 1;
    execute(
        base | (1 << 56) | (1 << 55) | (1 << 54) | (4 << 51),
        &mut state,
        &[],
    );
    assert_eq!(state[6], 0x8000_0000);
    state[2] = 0xabcd_1234;
    state[3] = 0x1234_5678;
    state[4] = 0x8765_4321;
    let merge = video_selects(
        (0x0e80u64 << 50)
            | 6
            | (2 << 8)
            | (3 << 20)
            | (4 << 39)
            | (7 << 16)
            | (1 << 50)
            | (1 << 56),
        4,
        4,
    );
    for (operation, expected) in [
        (0, 0x5678_4321),
        (1, 0x8765_5678),
        (2, 0x8765_4378),
        (3, 0x8778_4321),
        (7, 0x5678),
    ] {
        execute(merge | (operation << 51), &mut state, &[]);
        assert_eq!(state[6], expected);
    }
}

#[test]
fn video_predicates_keep_mixed_sign_and_wide_false_results() {
    let base = (0x143cu64 << 50) | 1 | (2 << 8) | (3 << 20) | (7 << 16) | (1 << 50);
    let mut state = [0; 266];
    state[2] = 0xff;
    state[3] = 0xffff;
    state[255] = u32::MAX;
    execute(
        video_selects(base, 8, 4) | (1 << 43) | (2 << 45),
        &mut state,
        &[],
    );
    assert_eq!(&state[255..257], &[0, u32::MAX]);
    state[2] = u32::MAX;
    state[3] = u32::MAX;
    for condition in 0..8u64 {
        execute(
            video_selects(base, 14, 6)
                | ((condition & 3) << 43)
                | ((condition >> 2) << 47)
                | (3 << 45),
            &mut state,
            &[],
        );
        assert_eq!(&state[255..257], &[0, u32::MAX]);
    }
}

fn add_immediate(destination: u8, source: u8, immediate: u32, extended: bool) -> u64 {
    0x1c00_0000_0007_0000
        | u64::from(destination)
        | (u64::from(source) << 8)
        | (u64::from(immediate) << 20)
        | (1 << 52)
        | (u64::from(extended) << 53)
}

#[test]
fn multiword_add_preserves_carry_and_accumulates_zero() {
    let mut registers = [0; 266];
    registers[0] = u32::MAX;
    registers[1] = u32::MAX;
    execute(add_immediate(2, 0, 1, false), &mut registers, &[]);
    assert_eq!(
        (registers[2], registers[262], registers[264]),
        (0, u32::MAX, u32::MAX)
    );
    execute(add_immediate(3, 1, 0, true), &mut registers, &[]);
    assert_eq!(
        (registers[3], registers[262], registers[264]),
        (0, u32::MAX, u32::MAX)
    );
    registers[0] = 1;
    execute(add_immediate(2, 0, 0, false), &mut registers, &[]);
    registers[1] = u32::MAX;
    registers[264] = u32::MAX;
    execute(add_immediate(3, 1, 0, true), &mut registers, &[]);
    assert_eq!((registers[3], registers[262]), (0, 0));
}

#[test]
fn signed_overflow_guards_and_rz_follow_guest_operands() {
    let mut registers = [0; 266];
    registers[0] = i32::MAX as u32;
    execute(add_immediate(1, 0, 1, false), &mut registers, &[]);
    assert_eq!(
        (registers[1], registers[263], registers[265]),
        (0x8000_0000, u32::MAX, u32::MAX)
    );
    let predicated = (add_immediate(1, 0, 17, false) & !(7 << 16)) | (2 << 16);
    execute(predicated, &mut registers, &[]);
    assert_eq!(registers[1], 0x8000_0000);
    registers[257] = u32::MAX;
    execute(predicated, &mut registers, &[]);
    assert_eq!(registers[1], 0x8000_0010);
    execute(add_immediate(255, 255, 0, false), &mut registers, &[]);
    assert_eq!((registers[262], registers[263]), (u32::MAX, 0));
}

#[test]
fn mixed_signed_high_products_match_full_width_arithmetic() {
    for a in [0, 1, u32::MAX, 0x8000_0000] {
        for b in [3, u32::MAX, 0x8000_0000] {
            for signed_a in [false, true] {
                for signed_b in [false, true] {
                    let mut registers = [0; 266];
                    registers[1] = a;
                    registers[2] = b;
                    let word = 0x5c38_0000_0007_0104
                        | (2 << 20)
                        | (1 << 39)
                        | (u64::from(signed_a) << 40)
                        | (u64::from(signed_b) << 41);
                    execute(word, &mut registers, &[]);
                    let a = if signed_a {
                        i128::from(a as i32)
                    } else {
                        i128::from(a)
                    };
                    let b = if signed_b {
                        i128::from(b as i32)
                    } else {
                        i128::from(b)
                    };
                    assert_eq!(registers[4], ((a * b) >> 32) as u32);
                }
            }
        }
    }
}

#[test]
fn high_address_negation_carries_from_low_word() {
    for low in [0, 1, u32::MAX, 0x8000_0000] {
        for shift in [0, 1, 31] {
            for negate in [false, true] {
                let mut registers = [0; 266];
                registers[1] = low;
                registers[2] = 17;
                registers[3] = 0x0123_4567;
                let word = 0x5bd8_0000_0007_0104
                    | (2 << 20)
                    | (shift << 28)
                    | (u64::from(negate) << 37)
                    | (3 << 39);
                execute(word, &mut registers, &[]);
                let mut address =
                    ((u64::from(registers[3]) << 32) | u64::from(low)).wrapping_shl(shift as u32);
                if negate {
                    address = address.wrapping_neg();
                }
                assert_eq!(registers[4], ((address >> 32) as u32).wrapping_add(17));
            }
        }
    }
}

#[test]
fn constant_move_and_selected_predicate_preserve_bits() {
    let mut registers = [0; 266];
    execute(
        0x4c98_0000_0007_0001 | (5 << 20),
        &mut registers,
        &[0, 0, 0, 0, 0, 0x8000_0001],
    );
    assert_eq!(registers[1], 0x8000_0001);
    registers[2] = 0x1234_5678;
    let select = 0x5ca0_0000_0007_0103 | (2 << 20) | (6 << 39);
    execute(select, &mut registers, &[]);
    assert_eq!(registers[3], registers[2]);
    registers[261] = u32::MAX;
    execute(select, &mut registers, &[]);
    assert_eq!(registers[3], registers[1]);
    execute(select | (1 << 42), &mut registers, &[]);
    assert_eq!(registers[3], registers[2]);
}

#[test]
fn baseline_extended_xmad_uses_carry_in_place_of_addend() {
    let mut registers = [0; 266];
    registers[1] = 2;
    registers[2] = 3;
    registers[3] = 101;
    let word = 0x5b00_0000_0007_0104 | (2 << 20) | (3 << 39);
    execute(word, &mut registers, &[]);
    assert_eq!(registers[4], 107);
    registers[264] = u32::MAX;
    execute(word | (1 << 38), &mut registers, &[]);
    assert_eq!(registers[4], 7);
}

#[test]
fn ternary_logic_covers_every_boolean_function() {
    for table in 0u8..=255 {
        let mut registers = [0; 266];
        registers[1] = 0xf0f0_f0f0;
        registers[2] = 0xcccc_cccc;
        registers[3] = 0xaaaa_aaaa;
        let word =
            0x5be0_0000_0007_0104 | (2 << 20) | (3 << 39) | (7 << 48) | (u64::from(table) << 28);
        execute(word, &mut registers, &[]);
        assert_eq!(registers[4], u32::from(table) * 0x0101_0101);
        let zero_a = (word & !(255 << 8)) | (255 << 8);
        execute(zero_a, &mut registers, &[]);
        assert_eq!(registers[4], u32::from(table & 15) * 0x1111_1111);
    }
}

#[test]
fn bitfield_operations_preserve_unselected_bits() {
    for (input, position, width, signed, reverse, expected) in [
        (0x8765_4321, 24, 8, false, false, 0x87),
        (0x8765_4321, 24, 8, true, false, 0xffff_ff87),
        (0x8765_4321, 0, 32, true, false, 0x8765_4321),
        (0x8765_4321, 0, 0, true, false, 0),
        (1, 31, 1, false, true, 1),
        (1, 31, 1, true, true, u32::MAX),
    ] {
        let mut registers = [0; 266];
        registers[1] = input;
        registers[2] = position | (width << 8);
        registers[262..].fill(u32::MAX);
        let word = 0x5c00_0000_0007_0104
            | (2 << 20)
            | (1 << 47)
            | (u64::from(signed) << 48)
            | (u64::from(reverse) << 40);
        execute(word, &mut registers, &[]);
        assert_eq!(registers[4], expected);
        assert_eq!(&registers[262..], &[u32::MAX; 4], "CC stays unchanged");
    }
    let mut registers = [0; 266];
    registers[1] = 0x1234_5678;
    registers[2] = 0x0808;
    registers[3] = 0xa5a5_a5a5;
    execute(
        0x5bf0_0000_0007_0104 | (2 << 20) | (3 << 39),
        &mut registers,
        &[],
    );
    assert_eq!(registers[4], 0xa5a5_78a5);
}

#[test]
fn bit_search_and_popcount_handle_zero_sign_and_inversion() {
    for (value, modifiers, expected) in [
        (0, 0, u32::MAX),
        (u32::MAX, 1 << 48, u32::MAX),
        (0x8000_0000, 1 << 48, 30),
        (0x8000_0000, 0, 31),
        (0x8000_0000, 1 << 41, 0),
        (0, 1 << 40, 31),
    ] {
        let mut registers = [0; 266];
        registers[2] = value;
        execute(
            0x5c30_0000_0007_0004 | (2 << 20) | modifiers,
            &mut registers,
            &[],
        );
        assert_eq!(registers[4], expected);
    }
    let mut registers = [0; 266];
    registers[2] = 0xaaaa_aaaa;
    execute(0x5c08_0000_0007_0004 | (2 << 20), &mut registers, &[]);
    assert_eq!(registers[4], 16);
    registers[2] = 0;
    execute(
        0x5c08_0000_0007_0004 | (2 << 20) | (1 << 40),
        &mut registers,
        &[],
    );
    assert_eq!(registers[4], 32);
}

#[test]
fn ordinary_shifts_mask_or_clamp_counts_and_leave_cc_unchanged() {
    for value in [0, 1, 0x89ab_cdef, u32::MAX] {
        for count in [0, 1, 31, 32, 33, 63, 64, 65, u32::MAX] {
            for mask in [false, true] {
                for signed in [false, true] {
                    for reverse in [false, true] {
                        let mut registers = [0; 266];
                        registers[1] = value;
                        registers[2] = count;
                        registers[262..266].fill(u32::MAX);
                        let word = 0x5c28_0000_0027_0104
                            | (u64::from(mask) << 39)
                            | (u64::from(reverse) << 40)
                            | (u64::from(signed) << 48)
                            | (1 << 47)
                            | (1 << 43);
                        execute(word, &mut registers, &[]);
                        let value = if reverse { value.reverse_bits() } else { value };
                        let count = if mask { count & 31 } else { count };
                        let expected = if count < 32 {
                            if signed {
                                ((value as i32) >> count) as u32
                            } else {
                                value >> count
                            }
                        } else if signed {
                            ((value as i32) >> 31) as u32
                        } else {
                            0
                        };
                        assert_eq!(registers[4], expected);
                        assert_eq!(&registers[262..266], &[u32::MAX; 4]);
                    }
                }
                let mut registers = [0; 266];
                registers[1] = value;
                registers[2] = count;
                execute(
                    0x5c48_0000_0027_0104 | (u64::from(mask) << 39),
                    &mut registers,
                    &[],
                );
                let count = if mask { count & 31 } else { count };
                assert_eq!(registers[4], if count < 32 { value << count } else { 0 });
            }
        }
    }
}

#[test]
fn paired_funnel_shifts_match_word_boundary_values() {
    for low in [0, 1, 0x0123_4567, u32::MAX] {
        for high in [0, 0x89ab_cdef, u32::MAX] {
            for count in [0, 1, 31, 32, 33, 63, 64, 65, u32::MAX] {
                for mask in [false, true] {
                    for signed in [false, true] {
                        let mut registers = [0; 266];
                        registers[1] = low;
                        registers[2] = count;
                        registers[3] = high;
                        registers[264] = u32::MAX;
                        registers[265] = u32::MAX;
                        let fields = (3 << 39)
                            | (u64::from(mask) << 50)
                            | ((if signed { 3 } else { 2 }) << 37)
                            | (1 << 47);
                        let count = if mask { count & 63 } else { count };
                        let value = (u64::from(high) << 32) | u64::from(low);
                        let right = if count >= 64 {
                            0
                        } else if signed {
                            ((value as i64) >> count) as u64
                        } else {
                            value >> count
                        };
                        execute(0x5cf8_0000_0027_0104 | fields, &mut registers, &[]);
                        assert_eq!(registers[4], right as u32);
                        execute(
                            0x5cf8_0000_0027_0105 | fields | (1 << 48),
                            &mut registers,
                            &[],
                        );
                        assert_eq!(registers[5], (right >> 32) as u32);
                        let left = if count >= 64 { 0 } else { value << count };
                        execute(0x5bf8_0000_0027_0106 | fields, &mut registers, &[]);
                        assert_eq!(registers[6], (left >> 32) as u32);
                        assert_eq!(registers[262], if registers[6] == 0 { u32::MAX } else { 0 });
                        assert_eq!(
                            registers[263],
                            if (registers[6] as i32) < 0 {
                                u32::MAX
                            } else {
                                0
                            }
                        );
                        assert_eq!(&registers[264..266], &[u32::MAX; 2]);
                    }
                }
            }
        }
    }
}

#[test]
fn word_funnels_drop_the_other_word_at_zero_and_clamp_at_32() {
    for count in [0u32, 1, 31, 32, 33, u32::MAX] {
        for mask in [false, true] {
            let low = 0x0123_4567u32;
            let high = 0x89ab_cdefu32;
            let mut registers = [0; 266];
            registers[1] = low;
            registers[2] = count;
            registers[3] = high;
            let fields = (3 << 39) | (u64::from(mask) << 50);
            execute(0x5cf8_0000_0027_0104 | fields, &mut registers, &[]);
            execute(0x5bf8_0000_0027_0105 | fields, &mut registers, &[]);
            let count = if mask { count & 31 } else { count };
            let pair = (u64::from(high) << 32) | u64::from(low);
            let (right, left) = if count < 32 {
                ((pair >> count) as u32, ((pair << count) >> 32) as u32)
            } else {
                (0, 0)
            };
            assert_eq!((registers[4], registers[5]), (right, left));
        }
    }
}

#[test]
fn predicate_and_flag_transfers_keep_masks_and_guard_snapshot() {
    for flags in [false, true] {
        let count = if flags { 4 } else { 7 };
        let start = if flags { 262 } else { 255 };
        for byte in 0..4 {
            for mask in [0, 1, 0x55, 0x7f, 0xff] {
                let mut registers = [0; 266];
                registers[start..start + count].fill(u32::MAX);
                registers[1] = 0x963c_a569;
                registers[2] = mask;
                let fields = (u64::from(flags) << 40) | (byte << 41);
                execute(0x5cf0_0000_0027_0100 | fields, &mut registers, &[]);
                let mut bits = 0u32;
                for bit in 0..count {
                    let enabled = mask & (1 << bit) != 0;
                    let expected = !enabled || registers[1] & (1 << (bit + byte as usize * 8)) != 0;
                    assert_eq!(registers[start + bit], if expected { u32::MAX } else { 0 });
                    bits |= u32::from(expected) << bit;
                }
                registers[1] = 0xdead_beef;
                execute(0x5ce8_0000_0027_0104 | fields, &mut registers, &[]);
                let shifted_mask = (mask & 255) << (byte * 8);
                assert_eq!(
                    registers[4],
                    (0xdead_beef & !shifted_mask) | ((bits << (byte * 8)) & shifted_mask)
                );
            }
        }
    }
    let mut registers = [0; 266];
    registers[255] = u32::MAX;
    registers[2] = 0x7f;
    // P0 guards the entire R2P, even though its first output clears P0.
    execute(0x5cf0_0000_0020_0100, &mut registers, &[]);
    assert_eq!(&registers[255..262], &[0; 7]);
}

fn predicate_logic(mode: u64, a: bool, b: bool) -> bool {
    match mode {
        0 => a && b,
        1 => a || b,
        2 => a ^ b,
        _ => a,
    }
}

#[test]
fn predicate_sets_write_complements_before_combination() {
    for bits in 0u32..8 {
        for invert in 0u64..8 {
            for mode_ab in 0u64..4 {
                for mode_c in 0u64..4 {
                    let a = (bits & 1 != 0) ^ (invert & 1 != 0);
                    let b = (bits & 2 != 0) ^ (invert & 2 != 0);
                    let c = (bits & 4 != 0) ^ (invert & 4 != 0);
                    let mut registers = [0; 266];
                    for i in 0..3 {
                        registers[255 + i] = if bits & (1 << i) != 0 { u32::MAX } else { 0 };
                    }
                    let fields = (1 << 29)
                        | (2 << 39)
                        | ((invert & 1) << 15)
                        | (((invert >> 1) & 1) << 32)
                        | (((invert >> 2) & 1) << 42)
                        | (mode_ab << 24)
                        | (mode_c << 45);
                    execute(0x5090_0000_0007_002b | fields, &mut registers, &[]);
                    let ab = predicate_logic(mode_ab, a, b);
                    assert_eq!(registers[260] != 0, predicate_logic(mode_c, ab, c));
                    assert_eq!(registers[258] != 0, predicate_logic(mode_c, !ab, c));
                    for float in [false, true] {
                        execute(
                            0x5088_0000_0007_0004 | fields | (u64::from(float) << 44),
                            &mut registers,
                            &[],
                        );
                        let expected = if predicate_logic(mode_c, ab, c) {
                            if float { 1f32.to_bits() } else { u32::MAX }
                        } else {
                            0
                        };
                        assert_eq!(registers[4], expected);
                    }
                }
            }
        }
    }
}

#[test]
fn condition_sets_cover_conditions_and_keep_unimplemented_cc() {
    for bits in 0u32..16 {
        let z = bits & 1 != 0;
        let n = bits & 2 != 0;
        let c = bits & 4 != 0;
        let v = bits & 8 != 0;
        let expected = [
            false,
            (n && !z) ^ v,
            !n && z,
            n ^ (z || v),
            !((n ^ v) || z),
            !z,
            !(n ^ v),
            !(n && z),
            n && z,
            n ^ v,
            z,
            (n ^ v) || z,
            !n ^ (v || z),
            n || !z,
            (!n || z) ^ v,
            true,
            !v,
            !c,
            !n,
            z || !c,
            c && !z,
            n,
            c,
            v,
            true,
            true,
            true,
            true,
            true,
            true,
            n || z,
            !(n || z),
        ];
        for (condition, result) in expected.into_iter().enumerate() {
            let mut registers = [0; 266];
            for i in 0..4 {
                registers[262 + i] = if bits & (1 << i) != 0 { u32::MAX } else { 0 };
            }
            let flags: [u32; 4] = registers[262..266].try_into().unwrap();
            // OR with false P0 retains the condition, without touching flags.
            let fields = (condition as u64) << 8 | (1 << 45) | (1 << 47);
            execute(0x5098_0000_0007_0004 | fields, &mut registers, &[]);
            assert_eq!(registers[4], if result { u32::MAX } else { 0 });
            execute(0x50a0_0000_0007_002b | fields, &mut registers, &[]);
            assert_eq!(
                (registers[260] != 0, registers[258] != 0),
                (result, !result)
            );
            assert_eq!(&registers[262..266], &flags);
        }
    }
}

fn integer_condition(condition: u64, order: std::cmp::Ordering) -> bool {
    use std::cmp::Ordering::{Equal, Greater, Less};
    match condition {
        0 => false,
        1 => order == Less,
        2 => order == Equal,
        3 => order != Greater,
        4 => order == Greater,
        5 => order != Equal,
        6 => order != Less,
        _ => true,
    }
}

#[test]
fn extended_integer_predicates_compare_complete_two_word_values() {
    for high_a in [0, 1, 0x8000_0000, u32::MAX] {
        for high_b in [0, 1, 0x8000_0000, u32::MAX] {
            for (low_a, low_b) in [(0, 0), (0, 1), (1, 0), (u32::MAX, 0), (1, u32::MAX)] {
                for signed in [false, true] {
                    let a = (u64::from(high_a) << 32) | u64::from(low_a);
                    let b = (u64::from(high_b) << 32) | u64::from(low_b);
                    let order = if signed {
                        (a as i64).cmp(&(b as i64))
                    } else {
                        a.cmp(&b)
                    };
                    for condition in 0..8 {
                        let mut registers = [0; 266];
                        registers[1] = high_a;
                        registers[2] = high_b;
                        registers[262] = if low_a == low_b { u32::MAX } else { 0 };
                        registers[264] = if low_a >= low_b { u32::MAX } else { 0 };
                        let fields =
                            (condition << 49) | (u64::from(signed) << 48) | (1 << 43) | (7 << 39);
                        execute(0x5b60_0000_0027_012b | fields, &mut registers, &[]);
                        let expected = integer_condition(condition, order);
                        assert_eq!(
                            (registers[260] != 0, registers[258] != 0),
                            (expected, !expected)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn integer_set_flags_distinguish_word_and_float_boolean_outputs() {
    for a in [0, 1, 0x8000_0000, u32::MAX] {
        for b in [0, 1, 0x8000_0000, u32::MAX] {
            for signed in [false, true] {
                for condition in 0..8 {
                    for float in [false, true] {
                        let mut registers = [0; 266];
                        registers[1] = a;
                        registers[2] = b;
                        registers[264..266].fill(u32::MAX);
                        let order = if signed {
                            (a as i32).cmp(&(b as i32))
                        } else {
                            a.cmp(&b)
                        };
                        let expected = integer_condition(condition, order);
                        execute(
                            0x5b50_0000_0027_0104
                                | (condition << 49)
                                | (u64::from(signed) << 48)
                                | (u64::from(float) << 44)
                                | (1 << 47)
                                | (7 << 39),
                            &mut registers,
                            &[],
                        );
                        assert_eq!(
                            registers[4],
                            if expected {
                                if float { 1f32.to_bits() } else { u32::MAX }
                            } else {
                                0
                            }
                        );
                        assert_eq!(registers[262] != 0, !expected);
                        assert_eq!(registers[263] != 0, expected && !float);
                        assert_eq!(&registers[264..266], &[u32::MAX; 2]);
                    }
                }
            }
        }
    }
}

#[test]
fn integer_select_and_minmax_use_signed_values_and_predicates() {
    for a in [0, 7, 0x8000_0000, u32::MAX] {
        for b in [1, 9, 0x8000_0000, u32::MAX] {
            for signed in [false, true] {
                for predicate in [false, true] {
                    let mut registers = [0; 266];
                    registers[1] = a;
                    registers[2] = b;
                    registers[255] = if predicate { u32::MAX } else { 0 };
                    execute(
                        0x5c20_0000_0027_0104 | (u64::from(signed) << 48),
                        &mut registers,
                        &[],
                    );
                    let expected = if signed {
                        (if predicate {
                            (a as i32).min(b as i32)
                        } else {
                            (a as i32).max(b as i32)
                        }) as u32
                    } else if predicate {
                        a.min(b)
                    } else {
                        a.max(b)
                    };
                    assert_eq!(registers[4], expected);
                }
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    for condition in 0..8 {
                        let mut registers = [0; 266];
                        registers[1] = a;
                        registers[2] = b;
                        registers[3] = c;
                        let order = if signed {
                            (c as i32).cmp(&0)
                        } else {
                            c.cmp(&0)
                        };
                        execute(
                            0x5b40_0000_0027_0104
                                | (3 << 39)
                                | (condition << 49)
                                | (u64::from(signed) << 48),
                            &mut registers,
                            &[],
                        );
                        assert_eq!(
                            registers[4],
                            if integer_condition(condition, order) {
                                a
                            } else {
                                b
                            }
                        );
                    }
                }
            }
        }
    }
}
