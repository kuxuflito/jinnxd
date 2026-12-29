use super::tests_pointer_auth::{execute_checked, initial, memory, options};
use super::*;
use crate::guest::{GuestEvent, GuestFeatures, GuestState, SystemRegisters};

/// The doubleword `memory` places at ADDRESS.
fn pattern(address: u64) -> u64 {
    (address - 0x4000) | 0x77 << 56
}

#[test]
fn memory_tagging_decodes_only_for_nx2() {
    let memory = memory();
    let mut state = initial();
    state.registers.x[1] = 0x4800;
    state.registers.sp = 0x4800;
    let outcome = |word, features| {
        DecodedInstruction::decode_with_options(ExecutionMode::A64, word, options(features)).map(
            |decoded| {
                let mut state = state.clone();
                let result = decoded.execute(&mut state, &memory, SystemRegisters::default());
                result.unwrap().event
            },
        )
    };
    let undefined = |result| matches!(result, Ok(Some(GuestEvent::Undefined { .. })));
    // LDG, STG, STZG, ST2G, STZ2G, STGP, IRG, GMI, ADDG and SUBG.
    for word in [
        0xd9600020, 0xd9200820, 0xd9601820, 0xd9a01fe0, 0xd9e02420, 0x69bf8fe2, 0x9ac013e3,
        0x9ac21423, 0x918207e3, 0xd1bf003f,
    ] {
        assert!(undefined(outcome(word, GuestFeatures::nx1())), "{word:08x}");
        assert_eq!(outcome(word, GuestFeatures::nx2()), Ok(None), "{word:08x}");
    }
    // STGM, STZGM, LDGM and STGP with mode 0 are not application forms.
    for word in [0xd9a00020, 0xd9200020, 0xd9e00020, 0x68000000] {
        assert!(undefined(outcome(word, GuestFeatures::nx2())), "{word:08x}");
    }
}

#[test]
fn zero_tags_reduce_to_address_arithmetic_and_data_stores() {
    let mut initial = initial();
    initial.registers.x[1] = 0x4800;
    initial.registers.sp = 0x4800;
    // Each case gives a word, the register writes, SP and the zeroed or stored doublewords.
    type Case<'a> = (u32, &'a [(usize, u64)], u64, &'a [(u64, u64)]);
    let x2 = initial.registers.x[2];
    let x3 = initial.registers.x[3];
    let cases: [Case; 11] = [
        // LDG X0, [X1]; STG X0, [X1, #0]; GMI XZR, X1, X2.
        (0xd9600020, &[], 0x4800, &[]),
        (0xd9200820, &[], 0x4800, &[]),
        (0x9ac2143f, &[], 0x4800, &[]),
        // STG X0, [X1], #-4096; ST2G X0, [SP, #16]!.
        (0xd9300420, &[(1, 0x3800)], 0x4800, &[]),
        (0xd9a01fe0, &[], 0x4810, &[]),
        // IRG X3, SP; GMI X3, X1, X2; ADDG X3, SP, #32, #1; SUBG SP, X1, #1008, #0.
        (0x9ac013e3, &[(3, 0x4800)], 0x4800, &[]),
        (0x9ac21423, &[(3, x2 | 1)], 0x4800, &[]),
        (0x918207e3, &[(3, 0x4820)], 0x4800, &[]),
        (0xd1bf003f, &[], 0x4410, &[]),
        // STZG X0, [X1, #16]; STZ2G X0, [X1], #32.
        (0xd9601820, &[], 0x4800, &[(0x4810, 0), (0x4818, 0)]),
        (
            0xd9e02420,
            &[(1, 0x4820)],
            0x4800,
            &[(0x4800, 0), (0x4808, 0), (0x4810, 0), (0x4818, 0)],
        ),
    ];
    for (word, writes, sp, stores) in cases {
        check(word, &initial, writes, sp, stores);
    }
    // STGP X2, X3, [SP, #-16]!.
    check(
        0x69bf8fe2,
        &initial,
        &[],
        0x47f0,
        &[(0x47f0, x2), (0x47f8, x3)],
    );
}

fn check(word: u32, initial: &GuestState, writes: &[(usize, u64)], sp: u64, stores: &[(u64, u64)]) {
    let mut expected = initial.clone();
    expected.pc += 4;
    expected.registers.sp = sp;
    for &(register, value) in writes {
        expected.registers.x[register] = value;
    }
    execute_checked(
        word,
        GuestFeatures::nx2(),
        initial,
        &expected,
        |memory, run| {
            for address in (0x4000..0x5000).step_by(8) {
                let mut bytes = [0; 8];
                memory.read(address, &mut bytes).unwrap();
                let expected = stores
                    .iter()
                    .find(|(stored, _)| *stored == address)
                    .map_or(pattern(address), |(_, value)| *value);
                assert_eq!(u64::from_le_bytes(bytes), expected, "{run} at {address:#x}");
            }
        },
    );
}
