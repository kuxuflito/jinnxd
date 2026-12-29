use super::super::*;
use crate::a64::IntegerAlu;

#[test]
fn reserved_integer_encodings_are_rejected() {
    let mut words = vec![
        0x0bc0_0000,
        0x8bc0_0000,
        0x0b00_8000,
        0x0a00_8000,
        0x1240_0000,
        0x9240_fc00,
    ];
    for shift in 5..8 {
        words.push(0x8b20_0000 | shift << 10);
    }
    // Bit 23 is left out: toggling it selects the conditional-select family.
    for bit in [10, 11, 12, 13, 14, 15, 21, 22] {
        words.push(0x9a00_0000 | 1 << bit);
    }
    for bit in [22, 23] {
        words.push(0x8b20_0000 | 1 << bit);
    }
    for word in words {
        assert!(IntegerAlu::decode(word).is_err(), "{word:08x}");
    }
}

#[test]
fn decoded_fields_match_the_recorded_decodes() {
    use crate::a64::{AluOperation, Operand, Shift};
    for row in crate::test_fixture("a64-integer-decode.tsv").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        let word = u32::from_str_radix(fields[0], 16).unwrap();
        let decoded = IntegerAlu::decode(word);
        if fields[1] == "unsupported" {
            assert!(decoded.is_err(), "{row}");
            continue;
        }
        let decoded = decoded.unwrap();
        let carry = matches!(decoded.operand(), Operand::Carry { .. });
        let invert = matches!(decoded.operand(), Operand::Shifted { invert: true, .. });
        let name = match (decoded.operation(), decoded.sets_flags(), carry, invert) {
            (AluOperation::Add, false, false, _) => "Add",
            (AluOperation::Add, true, false, _) => "Adds",
            (AluOperation::Add, false, true, _) => "Adc",
            (AluOperation::Add, true, true, _) => "Adcs",
            (AluOperation::Subtract, false, false, _) => "Sub",
            (AluOperation::Subtract, true, false, _) => "Subs",
            (AluOperation::Subtract, false, true, _) => "Sbc",
            (AluOperation::Subtract, true, true, _) => "Sbcs",
            (AluOperation::And, false, _, false) => "And",
            (AluOperation::And, true, _, false) => "Ands",
            (AluOperation::And, false, _, true) => "Bic",
            (AluOperation::And, true, _, true) => "Bics",
            (AluOperation::Or, _, _, false) => "Orr",
            (AluOperation::Or, _, _, true) => "Orn",
            (AluOperation::Xor, _, _, false) => "Eor",
            (AluOperation::Xor, _, _, true) => "Eon",
        };
        assert_eq!(name, fields[1], "{row}");
        let bits = if decoded.width() == Width::W32 {
            32
        } else {
            64
        };
        assert_eq!(bits, fields[2].parse::<u32>().unwrap(), "{row}");
        assert_eq!(decoded.source(), fields[3].parse::<u8>().unwrap(), "{row}");
        assert_eq!(
            decoded.destination(),
            fields[4].parse::<u8>().unwrap(),
            "{row}"
        );
        match decoded.operand() {
            Operand::Immediate(value) => {
                assert_eq!(fields[5], "immediate");
                let reference =
                    u64::from_str_radix(fields[6], 16).unwrap() & (u64::MAX >> (64 - bits));
                assert_eq!(value, reference, "{row}");
            }
            operand => {
                let (register, kind, amount) = match operand {
                    Operand::Carry { register } => (register, 0, 0),
                    Operand::Shifted {
                        register,
                        shift,
                        amount,
                        ..
                    } => (
                        register,
                        match shift {
                            Shift::Left => 0,
                            Shift::Right => 1,
                            Shift::SignedRight => 2,
                            Shift::RotateRight => 3,
                        },
                        amount,
                    ),
                    Operand::Extended {
                        register,
                        bits: extension_bits,
                        signed,
                        amount,
                    } => {
                        let option = fields[7].parse::<u8>().unwrap();
                        assert_eq!(
                            extension_bits,
                            (8_u8 << (option % 4)).min(bits as u8),
                            "{row}"
                        );
                        assert_eq!(signed, option >= 4, "{row}");
                        (register, option, amount)
                    }
                    Operand::Immediate(_) => unreachable!(),
                };
                assert_eq!(
                    fields[5],
                    if matches!(operand, Operand::Extended { .. }) {
                        "extended"
                    } else {
                        "shifted"
                    }
                );
                assert_eq!(register, fields[6].parse::<u8>().unwrap(), "{row}");
                assert_eq!(kind, fields[7].parse::<u8>().unwrap(), "{row}");
                assert_eq!(amount, fields[8].parse::<u8>().unwrap(), "{row}");
            }
        }
    }
}
