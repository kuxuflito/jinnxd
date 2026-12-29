use super::super::*;
use crate::a64::{ScalarInteger, ScalarOperation};

#[test]
fn scalar_reserved_words_are_rejected() {
    for word in [
        0x13400000, 0x93000000, 0x13008000, 0x13808000, 0x13c00000, 0x93e00000, 0x1b400000,
        0x9b608000, 0x5ac00c00, 0xdac01800, 0xba820020, 0x9a820820, 0xfa420435, 0xfa421010,
        0x9ac24020, 0x1ac24c20,
    ] {
        assert!(ScalarInteger::decode(word).is_err(), "{word:08x}");
    }
}

fn operation_name(operation: ScalarOperation) -> &'static str {
    match operation {
        ScalarOperation::Multiply {
            subtract, signed, ..
        } => match (signed, subtract) {
            (None, false) => "Madd",
            (None, true) => "Msub",
            (Some(true), false) => "Smaddl",
            (Some(true), true) => "Smsubl",
            (Some(false), false) => "Umaddl",
            (Some(false), true) => "Umsubl",
        },
        ScalarOperation::MultiplyHigh { signed: true } => "Smulh",
        ScalarOperation::MultiplyHigh { signed: false } => "Umulh",
        ScalarOperation::Divide { signed: true } => "Sdiv",
        ScalarOperation::Divide { signed: false } => "Udiv",
        ScalarOperation::Shift(kind) => ["Lslv", "Lsrv", "Asrv", "Rorv"][kind as usize],
        ScalarOperation::Bitfield { kind, .. } => ["Sbfm", "Bfm", "Ubfm"][kind as usize],
        ScalarOperation::Extract(_) => "Extr",
        ScalarOperation::Reverse(kind) => ["Rbit", "Rev16", "Rev32", "Rev64"][kind as usize],
        ScalarOperation::Count { signed: true } => "Cls",
        ScalarOperation::Count { signed: false } => "Clz",
        ScalarOperation::Select { transform, .. } => {
            ["Csel", "Csinc", "Csinv", "Csneg"][transform as usize]
        }
        ScalarOperation::Compare { subtract: true, .. } => "Ccmp",
        ScalarOperation::Compare {
            subtract: false, ..
        } => "Ccmn",
        ScalarOperation::Address { page: false, .. } => "Adr",
        ScalarOperation::Address { page: true, .. } => "Adrp",
        ScalarOperation::Crc { bytes, castagnoli } => match (bytes, castagnoli) {
            (1, false) => "Crc32b",
            (2, false) => "Crc32h",
            (4, false) => "Crc32w",
            (8, false) => "Crc32x",
            (1, true) => "Crc32cb",
            (2, true) => "Crc32ch",
            (4, true) => "Crc32cw",
            (8, true) => "Crc32cx",
            _ => unreachable!(),
        },
        ScalarOperation::GenericCode => "Pacga",
    }
}

#[test]
fn scalar_operands_and_rejections_match_the_recorded_decodes() {
    let mut accepted = 0;
    let mut rejected = 0;
    for row in crate::test_fixture("a64-scalar-integer-decode.tsv").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        let word = u32::from_str_radix(fields[0], 16).unwrap();
        let decoded = ScalarInteger::decode(word);
        if fields[1] == "unsupported" {
            assert!(decoded.is_err(), "{row}");
            rejected += 1;
            continue;
        }
        accepted += 1;
        let decoded = decoded.unwrap_or_else(|_| panic!("{row}"));
        let number = |index: usize| fields[index].parse::<i64>().unwrap();
        assert_eq!(operation_name(decoded.operation()), fields[1], "{row}");
        assert_eq!(
            if decoded.width() == Width::X64 {
                64
            } else {
                32
            },
            number(2),
            "{row}"
        );
        assert_eq!(i64::from(decoded.source()), number(3), "{row}");
        assert_eq!(i64::from(decoded.destination()), number(4), "{row}");
        match decoded.operation() {
            ScalarOperation::Multiply { accumulator, .. } => {
                assert_eq!(i64::from(decoded.second()), number(5));
                assert_eq!(i64::from(accumulator), number(6));
            }
            ScalarOperation::MultiplyHigh { .. }
            | ScalarOperation::Divide { .. }
            | ScalarOperation::Shift(_)
            | ScalarOperation::Crc { .. } => assert_eq!(i64::from(decoded.second()), number(5)),
            ScalarOperation::Bitfield { rotate, end, .. } => {
                assert_eq!(i64::from(rotate), number(5));
                assert_eq!(i64::from(end), number(6));
                let bits = number(2) as u32;
                for (column, length) in [
                    (7, u32::from(end) + 1),
                    (
                        8,
                        (u32::from(end).wrapping_sub(u32::from(rotate)) & (bits - 1)) + 1,
                    ),
                ] {
                    let mut mask = 0;
                    for bit in 0..64 {
                        let lane_bit = if column == 7 {
                            (bit + u32::from(rotate)) % bits
                        } else {
                            bit % bits
                        };
                        if lane_bit < length {
                            mask |= 1_u64 << bit;
                        }
                    }
                    assert_eq!(
                        mask,
                        u64::from_str_radix(fields[column], 16).unwrap(),
                        "{row}"
                    );
                }
            }
            ScalarOperation::Extract(shift) => {
                assert_eq!(i64::from(decoded.second()), number(5));
                assert_eq!(i64::from(shift), number(6));
            }
            ScalarOperation::Select { condition, .. } => {
                assert_eq!(i64::from(decoded.second()), number(5));
                assert_eq!(i64::from(condition), number(6));
            }
            ScalarOperation::Compare {
                condition,
                flags,
                immediate,
                ..
            } => {
                assert_eq!(fields[5], if immediate { "immediate" } else { "register" });
                assert_eq!(i64::from(decoded.second()), number(6));
                assert_eq!(i64::from(condition), number(7));
                assert_eq!(i64::from(flags), number(8));
            }
            ScalarOperation::Address { displacement, .. } => assert_eq!(displacement, number(5)),
            ScalarOperation::Reverse(_)
            | ScalarOperation::Count { .. }
            | ScalarOperation::GenericCode => {}
        }
    }
    assert!(accepted > 0 && rejected > 0);
}
