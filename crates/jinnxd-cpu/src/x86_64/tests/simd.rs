use crate::a64::SimdInstruction;

fn number(value: &str) -> u64 {
    u64::from_str_radix(value, 16).unwrap()
}

#[test]
fn simd_decode_matches_recorded_decodes_including_bit_mutations() {
    let mut accepted = 0;
    for line in crate::test_fixture("a64-integer-simd-decode.tsv").lines() {
        let mut fields = line.split('\t');
        let word = number(fields.next().unwrap()) as u32;
        let name = fields.next().unwrap();
        let size = fields.next().unwrap().parse::<u8>().ok();
        let n = fields.next().unwrap().parse::<u8>().ok();
        let destination = fields.next().unwrap().parse::<u8>().ok();
        let source_lane = fields.next().unwrap().parse::<u8>().ok();
        let lane = fields.next().and_then(|v| v.parse::<u8>().ok());
        let q = word & (1 << 30) != 0;
        let copy_valid = matches!(
            name,
            "Dup_Gp" | "Dup_V" | "Dup_S" | "Ins_Gp" | "Ins_V" | "Smov_S" | "Umov_S"
        );
        let expected = copy_valid
            || matches!(
                name,
                "And_V"
                    | "Bic_V"
                    | "Orr_V"
                    | "Orn_V"
                    | "Eor_V"
                    | "Not_V"
                    | "Bsl_V"
                    | "Bit_V"
                    | "Bif_V"
                    | "Add_V"
                    | "Sub_V"
            );
        assert_eq!(
            SimdInstruction::decode(word).is_ok(),
            expected,
            "{word:08x} {name}"
        );
        if copy_valid {
            use crate::a64::simd::LaneSource;
            let actual = SimdInstruction::decode(word).unwrap();
            let (actual_destination, actual_size, source, actual_lane) = match actual {
                SimdInstruction::Duplicate {
                    destination,
                    size,
                    source,
                    q: actual_q,
                    scalar,
                } => {
                    assert_eq!(scalar, name == "Dup_S");
                    assert_eq!(actual_q, q);
                    (destination, size, source, None)
                }
                SimdInstruction::Insert {
                    destination,
                    size,
                    source,
                    lane,
                } => (destination, size, source, Some(lane)),
                SimdInstruction::ToGeneral {
                    destination,
                    size,
                    source,
                    lane,
                    signed,
                    x,
                } => {
                    assert_eq!(signed, name == "Smov_S");
                    assert_eq!(x, q || (!signed && size == 3));
                    (
                        destination,
                        size,
                        LaneSource::Vector {
                            register: source,
                            lane,
                        },
                        None,
                    )
                }
                _ => panic!("copy decoded as another family: {word:08x}"),
            };
            assert_eq!(Some(actual_destination), destination, "{word:08x}");
            assert_eq!(Some(actual_size), size, "{word:08x}");
            match source {
                LaneSource::General(register) => {
                    assert!(matches!(name, "Dup_Gp" | "Ins_Gp"));
                    assert_eq!(Some(register), n);
                }
                LaneSource::Vector {
                    register,
                    lane: actual_source_lane,
                } => {
                    assert_eq!(Some(register), n);
                    assert_eq!(
                        Some(actual_source_lane),
                        if name == "Ins_V" { source_lane } else { lane }
                    );
                }
            }
            if name.starts_with("Ins_") {
                assert_eq!(actual_lane, lane);
            }
        }
        accepted += usize::from(expected);
    }
    assert!(accepted > 1000);
}
