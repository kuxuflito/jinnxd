use super::*;

fn memory_form(decoded: crate::guest::DecodedInstruction) -> Option<LoadStore> {
    match decoded.semantics() {
        crate::guest::Semantics::Memory(value) => Some(value),
        _ => None,
    }
}

#[test]
fn scalar_memory_literal_operands_and_boundaries() {
    for (word, bytes, operation, offset) in [
        (0x1800_0041, 4, Transfer::LoadZero, 8),
        (0x587f_ffe1, 8, Transfer::LoadZero, 1_048_572),
        (0x9880_001f, 4, Transfer::LoadSigned64, -1_048_576),
    ] {
        let decoded =
            crate::guest::DecodedInstruction::decode(crate::guest::ExecutionMode::A64, word)
                .ok()
                .and_then(memory_form)
                .unwrap();
        assert_eq!(decoded.bytes(), bytes);
        assert_eq!(decoded.transfer, operation);
        assert_eq!(decoded.address, Address::Literal(offset));
        assert_eq!(decoded.registers[0], (word & 31) as u8);
        assert_eq!(decoded.count, 1);
    }
}

#[test]
fn scalar_memory_single_sizes_modes_and_extensions() {
    for size in 0..4 {
        for opc in 0..4 {
            let expected = match opc {
                0 => Some(Transfer::Store),
                1 => Some(Transfer::LoadZero),
                2 if size < 3 => Some(Transfer::LoadSigned64),
                3 if size < 2 => Some(Transfer::LoadSigned32),
                _ => None,
            };
            for mode in 0..4 {
                for (imm, offset) in [(0, 0), (255, 255), (256, -256), (511, -1)] {
                    let word = 0x3800_0000
                        | size << 30
                        | opc << 22
                        | imm << 12
                        | mode << 10
                        | 31 << 5
                        | 30;
                    let result = crate::guest::DecodedInstruction::decode(
                        crate::guest::ExecutionMode::A64,
                        word,
                    )
                    .ok()
                    .and_then(memory_form);
                    if let Some(transfer) = expected {
                        let decoded = result.unwrap();
                        assert_eq!(decoded.transfer, transfer);
                        assert_eq!(decoded.bytes(), 1 << size);
                        assert_eq!(decoded.registers[0], 30);
                        assert_eq!(
                            decoded.address,
                            Address::Immediate {
                                base: 31,
                                offset,
                                mode: match mode {
                                    1 => Index::Post,
                                    3 => Index::Pre,
                                    _ => Index::Offset,
                                }
                            }
                        );
                    } else {
                        assert!(result.is_none(), "{word:08x}");
                    }
                }
            }
            for imm in [0, 4095] {
                let word = 0x3900_0000 | size << 30 | opc << 22 | imm << 10 | 1 << 5 | 31;
                let result = crate::guest::DecodedInstruction::decode(
                    crate::guest::ExecutionMode::A64,
                    word,
                )
                .ok()
                .and_then(memory_form);
                if let Some(transfer) = expected {
                    let decoded = result.unwrap();
                    assert_eq!(decoded.transfer, transfer);
                    assert_eq!(
                        decoded.address,
                        Address::Immediate {
                            base: 1,
                            offset: i64::from(imm << size),
                            mode: Index::Offset
                        }
                    );
                } else {
                    assert!(result.is_none());
                }
            }
            for option in 0..8 {
                for scaled in [false, true] {
                    let word = 0x3820_0800
                        | size << 30
                        | opc << 22
                        | 31 << 16
                        | option << 13
                        | u32::from(scaled) << 12
                        | 1 << 5;
                    let result = crate::guest::DecodedInstruction::decode(
                        crate::guest::ExecutionMode::A64,
                        word,
                    )
                    .ok()
                    .and_then(memory_form);
                    if expected.is_some() {
                        assert_eq!(
                            result.unwrap().address,
                            Address::Register {
                                base: 1,
                                index: 31,
                                extension: option as u8,
                                shift: if scaled { size as u8 } else { 0 }
                            }
                        );
                    } else {
                        assert!(result.is_none(), "{word:08x}");
                    }
                }
            }
        }
    }
}

#[test]
fn scalar_memory_pairs_and_exclusions() {
    for opc in 0..4 {
        for load in 0..2 {
            for mode in 0..4 {
                for (imm, signed) in [(0, 0), (63, 63), (64, -64), (127, -1)] {
                    let word = 0x2800_0000
                        | opc << 30
                        | mode << 23
                        | load << 22
                        | imm << 15
                        | 30 << 10
                        | 31 << 5
                        | 1;
                    let result = crate::guest::DecodedInstruction::decode(
                        crate::guest::ExecutionMode::A64,
                        word,
                    )
                    .ok()
                    .and_then(memory_form);
                    if opc == 0 || opc == 2 || (opc == 1 && load == 1) {
                        let decoded = result.unwrap();
                        let bytes = if opc == 2 { 8 } else { 4 };
                        assert_eq!(decoded.bytes(), bytes);
                        assert_eq!(decoded.count, 2);
                        assert_eq!(decoded.registers, [1, 30]);
                        assert_eq!(
                            decoded.transfer,
                            if load == 0 {
                                Transfer::Store
                            } else if opc == 1 {
                                Transfer::LoadSigned64
                            } else {
                                Transfer::LoadZero
                            }
                        );
                        assert_eq!(
                            decoded.address,
                            Address::Immediate {
                                base: 31,
                                offset: signed * i64::from(bytes),
                                mode: match mode {
                                    1 => Index::Post,
                                    3 => Index::Pre,
                                    _ => Index::Offset,
                                }
                            }
                        );
                    } else {
                        assert!(result.is_none(), "{word:08x}");
                    }
                }
            }
        }
    }
    for word in [
        0xd800_0000,
        0xf980_0000,
        0xf880_0000,
        0xf8a0_6800,
        0xc85f_7c00,
        0xc8df_fc00,
        0xf820_0000,
        0,
    ] {
        assert!(
            crate::guest::DecodedInstruction::decode(crate::guest::ExecutionMode::A64, word)
                .ok()
                .and_then(memory_form)
                .is_none(),
            "{word:08x}"
        );
    }
}

#[test]
fn scalar_memory_operands_match_the_recorded_decodes() {
    for line in crate::test_fixture("a64-scalar-memory.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let word = u32::from_str_radix(fields[0], 16).unwrap();
        let Some(decoded) =
            crate::guest::DecodedInstruction::decode(crate::guest::ExecutionMode::A64, word)
                .ok()
                .and_then(memory_form)
        else {
            // The recording is not filtered. The forms it accepts that this decoder leaves out are
            // named here, so a new exclusion fails the test.
            let recorded_only_register = word & 0x3f20_0c00 == 0x3820_0800 && (word >> 13) & 2 == 0;
            let recorded_only_pair = word & 0xffc0_0000 == 0x6840_0000;
            let literal_prefetch = word & 0xff00_0000 == 0xd800_0000;
            assert!(
                recorded_only_register
                    || recorded_only_pair
                    || literal_prefetch
                    || !matches!(
                        fields[1],
                        "Ldr" | "Ldrs" | "Ldr_Literal" | "Ldp" | "Str" | "Stp"
                    )
                    || word & (1 << 26) != 0,
                "unexpected exclusion {line}"
            );
            continue;
        };
        if decoded.bank() != RegisterBank::Integer {
            continue;
        }
        assert_eq!(
            decoded.bytes(),
            1u8 << fields[2].parse::<u8>().unwrap(),
            "{line}"
        );
        assert_eq!(decoded.registers[0], fields[4].parse::<u8>().unwrap());
        let address: Vec<_> = fields[6].split(',').collect();
        match decoded.address {
            Address::Literal(offset) => {
                assert_eq!(0x1000i64 + offset, address[1].parse::<i64>().unwrap())
            }
            Address::Immediate { base, offset, mode } => {
                assert_eq!(base, fields[3].parse::<u8>().unwrap());
                assert_eq!(offset, address[1].parse::<i64>().unwrap());
                assert_eq!(mode != Index::Offset, address[2] == "True");
                assert_eq!(mode == Index::Post, address[3] == "True");
                if decoded.count == 2 {
                    assert_eq!(decoded.registers[1], address[4].parse::<u8>().unwrap());
                }
            }
            Address::Register {
                base,
                index,
                extension,
                shift,
            } => {
                assert_eq!(base, fields[3].parse::<u8>().unwrap());
                assert_eq!(index, address[1].parse::<u8>().unwrap());
                assert_eq!(extension, address[2].parse::<u8>().unwrap());
                assert_eq!(
                    shift,
                    if address[3] == "True" {
                        decoded.size
                    } else {
                        0
                    }
                );
            }
        }
        assert_eq!(
            decoded.transfer == Transfer::Store,
            matches!(fields[1], "Str" | "Stp")
        );
        if matches!(
            decoded.transfer,
            Transfer::LoadSigned32 | Transfer::LoadSigned64
        ) {
            assert_eq!(
                fields[5] == "True",
                decoded.transfer == Transfer::LoadSigned64
            );
        }
    }
}

#[test]
fn unsigned_vector_decodes_match_recording_and_reject_bad_scale() {
    for line in crate::test_fixture("a64-fp-decode.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let word = u32::from_str_radix(fields[0], 16).unwrap();
        let Some(decoded) =
            crate::guest::DecodedInstruction::decode(crate::guest::ExecutionMode::A64, word)
                .ok()
                .and_then(memory_form)
        else {
            continue;
        };
        if decoded.bank() != RegisterBank::Vector || word & 0x3f00_0000 != 0x3d00_0000 {
            continue;
        }
        assert_eq!(
            fields[1],
            if decoded.transfer() == Transfer::Store {
                "Str"
            } else {
                "Ldr"
            }
        );
        assert_eq!(decoded.bytes(), 1 << fields[2].parse::<u8>().unwrap());
        assert_eq!(decoded.registers[0], fields[4].parse().unwrap());
        assert_eq!(
            decoded.address,
            Address::Immediate {
                base: fields[3].parse().unwrap(),
                offset: i64::from_str_radix(fields[5], 16).unwrap(),
                mode: Index::Offset
            }
        );
        assert_eq!(decoded.count(), 1);
    }
    for size in 5..8 {
        for load in 0..2 {
            let word = 0x3d000000 | (size & 3) << 30 | (size >> 2) << 23 | load << 22;
            assert!(
                crate::guest::DecodedInstruction::decode(crate::guest::ExecutionMode::A64, word)
                    .ok()
                    .and_then(memory_form)
                    .is_none(),
                "{word:08x}"
            );
        }
    }
}
