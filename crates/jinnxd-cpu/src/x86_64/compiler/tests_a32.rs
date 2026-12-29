use super::*;
use crate::guest::a32::alu::Operation::*;
use crate::{
    a64::Nzcv,
    guest::{
        A32Status, DecodedInstruction, GuestState, SemanticOptions, Semantics, a32::A32Instruction,
    },
};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

fn number(value: &str) -> u64 {
    u64::from_str_radix(value, 16).unwrap()
}
fn words(value: &str) -> Vec<u64> {
    value.split(',').map(number).collect()
}
fn vectors(value: &str) -> [[u64; 2]; 32] {
    let values = words(value);
    std::array::from_fn(|index| [values[index * 2], values[index * 2 + 1]])
}
#[test]
fn decoded_a32_core_matches_the_recorded_executions() {
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    let mut operations = Vec::new();
    for row in crate::test_fixture("compiler-a32-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        let mode = if fields[0] == "arm" {
            ExecutionMode::Arm
        } else {
            ExecutionMode::Thumb
        };
        let word = number(fields[1]) as u32;
        let decoded = DecodedInstruction::decode(mode, word).unwrap();
        if let Semantics::A32(A32Instruction::Alu(value)) = decoded.semantics() {
            operations.push(value.operation);
        }
        let pstate = number(fields[3]) as u32;
        let seed: usize = fields[2].parse().unwrap();
        let values = [
            0_u64, 1, 31, 32, 33, 255, 0x7fffffff, 0x80000000, 0xffffffff,
        ];
        let x: [u64; 32] = std::array::from_fn(|index| {
            ((0x88776655 + index as u64) << 32) | values[(index + seed) % values.len()]
        });
        let initial = GuestState {
            registers: {
                let mut registers = A64State::default();
                registers.x = x[..31].try_into().unwrap();
                registers.sp = x[31];
                registers.v = std::array::from_fn(|index| {
                    [
                        0x8877665544332200 + index as u64 * 2,
                        0x8877665544332201 + index as u64 * 2,
                    ]
                });
                registers.nzcv = Nzcv::from_bits(pstate);
                registers
            },
            mode,
            pc: 0x1002,
            a32: A32Status {
                q: pstate & (1 << 27) != 0,
                ge: ((pstate >> 16) & 15) as u8,
                big_endian: pstate & 512 != 0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut expected = initial.clone();
        expected.pc = number(fields[4]);
        let output_flags = number(fields[5]) as u32;
        expected.mode = if output_flags & 32 == 0 {
            ExecutionMode::Arm
        } else {
            ExecutionMode::Thumb
        };
        expected.registers.set_nzcv(Nzcv::from_bits(output_flags));
        expected.a32.q = output_flags & (1 << 27) != 0;
        expected.a32.ge = ((output_flags >> 16) & 15) as u8;
        expected.a32.big_endian = output_flags & 512 != 0;
        if fields[6] != "-" {
            for change in fields[6].split(',') {
                let (register, value) = change.split_once(':').unwrap();
                let register: usize = register.parse().unwrap();
                if register == 31 {
                    expected.registers.sp = number(value);
                } else {
                    expected.registers.x[register] = number(value);
                }
            }
        }
        let mut common = initial.clone();
        let common_result = decoded
            .execute(&mut common, &memory, Default::default())
            .unwrap();
        assert_eq!(
            common, expected,
            "common {mode:?} word={word:08x}, flags={pstate:x}"
        );
        let event = match common_result.event {
            None => "-".into(),
            Some(crate::guest::GuestEvent::SupervisorCall { address, immediate }) => {
                format!("svc:{address:x}:{immediate:x}")
            }
            Some(crate::guest::GuestEvent::Breakpoint { address, immediate }) => {
                format!("break:{address:x}:{immediate:x}")
            }
            Some(crate::guest::GuestEvent::Undefined { address, word }) => {
                format!("und:{address:x}:{word:x}")
            }
            _ => panic!("unexpected event"),
        };
        assert_eq!(event, fields[7]);
    }
    for operation in [
        Add, Adc, Sub, Sbc, Rsb, Rsc, And, Orr, Orn, Bic, Eor, Mov, Movt, Mvn, Cmp, Cmn, Tst, Teq,
        Mul, Clz, Rbit, Rev, Rev16, Revsh,
    ] {
        assert!(operations.contains(&operation), "no {operation:?}");
    }
}

#[test]
fn allocated_a32_scalar_families_match_existing_source_cases() {
    let mut cases = 0;
    for row in crate::test_fixture("guest-integer-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        let mode = match fields[0] {
            "arm" => ExecutionMode::Arm,
            "thumb" => ExecutionMode::Thumb,
            _ => continue,
        };
        let word = number(fields[1]) as u32;
        let decoded = DecodedInstruction::decode(mode, word).unwrap();
        if !matches!(
            decoded.semantics(),
            Semantics::A32(
                A32Instruction::Alu(_) | A32Instruction::Multiply(_) | A32Instruction::Dsp(_)
            )
        ) {
            continue;
        }
        let x = words(fields[3]);
        let pstate = number(fields[2]) as u32;
        let initial = GuestState {
            registers: {
                let mut registers = A64State::default();
                registers.x = x[..31].try_into().unwrap();
                registers.sp = x[31];
                registers.v = vectors(fields[4]);
                registers.set_fpcr(number(fields[5]) as u32);
                registers.fpsr = number(fields[6]) as u32;
                registers.nzcv = Nzcv::from_bits(pstate);
                registers
            },
            mode,
            pc: 0x1002,
            a32: A32Status {
                q: pstate & (1 << 27) != 0,
                ge: ((pstate >> 16) & 15) as u8,
                big_endian: pstate & 512 != 0,
                fp_nzcv: Nzcv::from_bits(number(fields[7]) as u32),
                it: 0,
            },
            ..Default::default()
        };
        for abi in [Abi::SystemV, Abi::Windows] {
            let mut builder = lower::Builder::new_for_abi(abi);
            assert!(
                builder.guest_instruction(decoded, initial.pc),
                "{mode:?}/{word:08x}"
            );
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    initial.pc,
                    initial.pc,
                    mode,
                    &word.to_le_bytes(),
                    SemanticOptions::host(),
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                code.execute(&mut actual).unwrap();
                assert_eq!(
                    actual.pc,
                    number(fields[8]),
                    "pc {mode:?}/{word:08x}/{tier:?}/{abi:?}"
                );
                assert_eq!(
                    actual.pstate(),
                    number(fields[9]) as u32,
                    "flags {mode:?}/{word:08x}/{tier:?}/{abi:?}"
                );
                assert_eq!(
                    actual.registers.x,
                    words(fields[10])[..31],
                    "GPR {mode:?}/{word:08x}/{tier:?}/{abi:?}"
                );
                assert_eq!(actual.registers.sp, words(fields[10])[31]);
                assert_eq!(actual.registers.v, vectors(fields[11]));
            }
        }
        cases += 1;
    }
    assert!(cases > 0);
}

#[test]
fn thumb_it_adr_and_implicit_multiply_flags_retain_state() {
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    let words = [0xbf08u32, 0x4348, 0xa202];
    let bytes: Vec<_> = words
        .iter()
        .flat_map(|w| (*w as u16).to_le_bytes())
        .chain([0, 0])
        .collect();
    for flags in [0, 0x40000000, 0xb0000000] {
        let mut initial = GuestState {
            mode: ExecutionMode::Thumb,
            pc: 0x1002,
            ..Default::default()
        };
        initial.registers.x = std::array::from_fn(|i| 0x9876543280000001 + i as u64);
        initial.registers.set_nzcv(Nzcv::from_bits(flags));
        let mut expected = initial.clone();
        for word in words {
            DecodedInstruction::decode(initial.mode, word)
                .unwrap()
                .execute(
                    &mut expected,
                    &memory,
                    crate::guest::SystemRegisters::default(),
                )
                .unwrap();
        }
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    initial.pc,
                    initial.pc,
                    initial.mode,
                    &bytes,
                    SemanticOptions::host(),
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                code.execute(&mut actual).unwrap();
                assert_eq!(actual, expected, "{abi:?}/{tier:?}/{flags:x}");
            }
        }
    }
}

#[test]
fn a32_multiwrite_pc_returns_before_later_effects() {
    let memory = GuestAddressSpace::new(GuestBacking::new(4096).unwrap(), 32).unwrap();
    // These encodings are UNPREDICTABLE; the PC write returns before the later effects in the
    // interpreter and in compiled code.
    for (word, n, m, pc, mode) in [
        (
            0xe08f0291u32,
            0x10000000,
            0x12345671,
            0x01234566,
            ExecutionMode::Thumb,
        ), // UMULL R0,PC,R1,R2.
        (0xe6a7ff31, 0x7fff0004, 0, 4, ExecutionMode::Arm), // SSAT16 PC,#8,R1: high half must not set Q.
    ] {
        let mut initial = GuestState {
            mode: ExecutionMode::Arm,
            pc: 0x1000,
            ..Default::default()
        };
        initial.registers.x[0] = 0x98765432abcd1234;
        initial.registers.x[1] = n;
        initial.registers.x[2] = m;
        let mut expected = initial.clone();
        expected.pc = pc;
        expected.mode = mode;
        let mut actual = initial.clone();
        DecodedInstruction::decode(initial.mode, word)
            .unwrap()
            .execute(
                &mut actual,
                &memory,
                crate::guest::SystemRegisters::default(),
            )
            .unwrap();
        assert_eq!(actual, expected);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    initial.pc,
                    initial.pc,
                    initial.mode,
                    &word.to_le_bytes(),
                    SemanticOptions::host(),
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
