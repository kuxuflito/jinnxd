use jinnxd_cpu::guest::{DecodeError, DecodedInstruction, ExecutionMode, GuestEvent};

#[test]
fn a32_vector_memory_admission_matches_the_recorded_decodes() {
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-a32-vector-memory-decode.tsv"
    ))
    .unwrap();
    compare_factories(&data);
}

#[test]
fn a32_memory_admission_matches_the_recorded_decodes() {
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-a32-memory-decode.tsv"
    ))
    .unwrap();
    compare_factories(&data);
}

#[test]
fn a64_structure_admission_matches_the_recorded_decodes() {
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-a64-structure-decode.tsv"
    ))
    .unwrap();
    compare_factories(&data);
}

#[test]
fn memory_operand_admission_matches_the_recorded_decodes() {
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-memory-forms-decode.tsv"
    ))
    .unwrap();
    compare_factories(&data);
}

#[test]
fn floating_pair_add_admission_matches_the_recorded_decodes() {
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-floating-pair-add-decode.tsv"
    ))
    .unwrap();
    compare_factories(&data);
}

#[test]
fn simd_shift_admission_and_undefined_callbacks_match_recording() {
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-vector-shift-decode.tsv"
    ))
    .unwrap();
    compare_factories(&data);
}

#[test]
fn high_narrow_admission_matches_recording() {
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-vector-high-narrow-decode.tsv"
    ))
    .unwrap();
    compare_factories(&data);
}

#[test]
fn floating_sign_admission_matches_recording() {
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-floating-sign-decode.tsv"
    ))
    .unwrap();
    compare_factories(&data);
}

#[test]
fn scalar_selection_admission_matches_the_recorded_decodes() {
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/guest-scalar-select-decode.tsv"
    ))
    .unwrap();
    compare_factories(&data);
}

fn compare_factories(data: &str) {
    for row in data.lines() {
        let f: Vec<_> = row.split('\t').collect();
        let mode = match f[0] {
            "a64" => ExecutionMode::A64,
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => unreachable!(),
        };
        let word = u32::from_str_radix(f[1], 16).unwrap();
        let decoded = DecodedInstruction::decode(mode, word).unwrap();
        assert_eq!(decoded.size(), f[3].parse::<u8>().unwrap());
        let expected = if f[2] == "Und" {
            Some(GuestEvent::Undefined {
                address: 0x1002,
                word: u32::from_str_radix(f[4], 16).unwrap(),
            })
        } else {
            None
        };
        assert_eq!(
            decoded.trap_event(0x1002),
            expected,
            "{mode:?}/{word:08x}: {}",
            f[2]
        );
    }
}

fn implemented_system_key(mode: ExecutionMode, name: &str, raw: u32) -> bool {
    if mode == ExecutionMode::A64 {
        let id = (raw >> 5) & 0xffff;
        return match name {
            "Msr" => matches!(id, 0xda10 | 0xda20 | 0xda21 | 0xde82 | 0xde85),
            "Mrs" => matches!(
                id,
                0xd801
                    | 0xd807
                    | 0xda10
                    | 0xda20
                    | 0xda21
                    | 0xde82
                    | 0xde83
                    | 0xde85
                    | 0xdf00
                    | 0xdf01
                    | 0xdf02
            ),
            _ => panic!("unexpected A64 unsupported-system opcode {name}"),
        };
    }
    let crn = (raw >> 16) & 15;
    let crm = raw & 15;
    let opc2 = (raw >> 5) & 7;
    match name {
        "Mrc" | "Mcr" => {
            // Other coprocessor and opc1 values decode as undefined before this check.
            assert_eq!(((raw >> 8) & 15, (raw >> 21) & 7), (15, 0));
            if name == "Mrc" {
                crn == 13 && crm == 0 && matches!(opc2, 2 | 3)
            } else {
                (crn == 13 && crm == 0 && opc2 == 2) || (crn == 7 && crm == 10 && opc2 == 5)
            }
        }
        "Mrrc" => {
            assert_eq!((raw >> 8) & 15, 15);
            crm == 14 && (raw >> 4) & 15 == 0
        }
        "Mrs" => raw & (1 << 22) == 0,
        "Msr" => raw & (1 << 22) == 0 && crn == 8,
        "Vmrs" | "Vmsr" => crn == 1,
        _ => panic!("unexpected A32 unsupported-system opcode {name}"),
    }
}

#[test]
fn shared_admission_matches_recorded_undefined_results() {
    let mut mismatches = Vec::new();
    let mut implemented = 0;
    let mut integer_estimates = 0;
    for row in include_str!("data/guest-decode.tsv").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        let mode = match fields[0] {
            "a64" => ExecutionMode::A64,
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => panic!("invalid mode"),
        };
        let word = u32::from_str_radix(fields[1], 16).unwrap();
        assert_eq!(
            jinnxd_cpu::guest::instruction_size(mode, word),
            fields[3].parse::<u8>().unwrap(),
            "recorded instruction width {} {}",
            fields[0],
            fields[1]
        );
        let decoded = DecodedInstruction::decode(mode, word);
        match decoded {
            Ok(instruction) => {
                implemented += 1;
                if instruction.size() != fields[3].parse::<u8>().unwrap() {
                    mismatches.push(format!(
                        "{} {} size {} expected {}",
                        fields[0],
                        fields[1],
                        instruction.size(),
                        fields[3]
                    ));
                }
                if fields[2] == "Und" {
                    let raw = u32::from_str_radix(fields[4], 16).unwrap();
                    if instruction.trap_event(0x1002)
                        != Some(GuestEvent::Undefined {
                            address: 0x1002,
                            word: raw,
                        })
                    {
                        mismatches.push(format!(
                            "{} {} expected undefined callback {raw:08x}",
                            fields[0], fields[1]
                        ));
                    }
                } else if !matches!(
                    instruction.trap_event(0x1002),
                    Some(GuestEvent::Undefined { .. })
                ) && matches!(
                    (mode, fields[2]),
                    (ExecutionMode::A64, "Mrs" | "Msr")
                        | (
                            ExecutionMode::Arm | ExecutionMode::Thumb,
                            "Mrc" | "Mcr" | "Mrrc" | "Mrs" | "Msr" | "Vmrs" | "Vmsr"
                        )
                ) && !implemented_system_key(
                    mode,
                    fields[2],
                    if mode == ExecutionMode::Thumb && fields[3] == "4" {
                        word.rotate_left(16)
                    } else {
                        word
                    },
                ) {
                    mismatches.push(format!(
                        "{} {} decodes a system operand the recording leaves unimplemented",
                        fields[0], fields[1]
                    ));
                } else if matches!(
                    instruction.trap_event(0x1002),
                    Some(GuestEvent::Undefined { .. })
                ) && !((fields[2] == "Mrrc" && (word >> 8) & 15 != 15)
                    || (matches!(fields[2], "Mcr" | "Mrc")
                        && ((word >> 8) & 15 != 15 || (word >> 21) & 7 != 0)))
                {
                    mismatches.push(format!(
                        "{} {} expected {}",
                        fields[0], fields[1], fields[2]
                    ));
                }
            }
            Err(DecodeError::NotImplemented { .. }) => {
                let raw = if mode == ExecutionMode::Thumb && fields[3] == "4" {
                    word.rotate_left(16)
                } else {
                    word
                };
                if matches!(fields[2], "Vrecpe" | "Vrsqrte") {
                    integer_estimates += 1;
                    assert_eq!(
                        raw & (1 << 8),
                        0,
                        "only the integer estimate forms lack an implementation"
                    );
                    continue;
                }
                assert!(
                    !implemented_system_key(mode, fields[2], raw),
                    "{mode:?}/{word:08x}: a system operand the recording implements must decode"
                );
            }
        }
    }
    assert!(
        integer_estimates > 0,
        "the recording covers the unimplemented integer estimates"
    );
    assert!(implemented > 50_000);
    assert!(
        mismatches.is_empty(),
        "{} decode mismatches against the recording; first cases:\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(25)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
