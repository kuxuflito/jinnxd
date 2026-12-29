use super::tests_reference::{number, state};
use super::*;
use crate::guest::{
    FpException, GuestState, SemanticFault, SemanticOptions, Semantics, vector_integer::Operation,
};

#[test]
fn high_narrow_matches_recorded_widths_halves_and_aliases() {
    let fixture = crate::test_fixture("guest-vector-high-narrow-source.tsv.zst");
    let mut covered = std::collections::HashSet::new();
    let mut cases = 0;
    let mut undefined = 0;
    for row in fixture.lines() {
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!(fields[17], "-");
        let word = number(fields[1]) as u32;
        let decoded = DecodedInstruction::decode(ExecutionMode::A64, word).unwrap();
        if fields[15] != "-" {
            assert_eq!(
                decoded.trap_event(0x1002),
                Some(crate::guest::GuestEvent::Undefined {
                    address: 0x1002,
                    word
                })
            );
            undefined += 1;
            continue;
        }
        let Semantics::VectorInteger(value) = decoded.semantics() else {
            unreachable!()
        };
        let Operation::HighNarrow { subtract, round } = value.operation else {
            unreachable!()
        };
        covered.insert((
            subtract,
            round,
            value.element_bytes,
            value.destination.offset,
        ));
        let initial = state(&fields, false, ExecutionMode::A64);
        let expected = state(&fields, true, ExecutionMode::A64);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let code = CompiledGraph::compile_for_abi(
                    0x1002,
                    0x1002,
                    initial.mode,
                    &word.to_le_bytes(),
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                code.execute(&mut actual).unwrap();
                assert_eq!(actual, expected, "graph {word:08x}/{abi:?}/{tier:?}");
            }
        }
        cases += 1;
    }
    assert_eq!(covered.len(), 24);
    assert_eq!(undefined, 832);
    eprintln!(
        "native high narrowing: {cases} recorded states, {} ABI/tier executions",
        cases * 4
    );
}

#[test]
fn aliased_rounded_high_add_keeps_low_half_and_fault_prefix() {
    let words: [u32; 3] = [0x91000400, 0x6eb341b3, 0x1e63c109]; // ADD; RADDHN2 V19.4S,V13.2D,V19.2D; FCVT H9,D8.
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let mut initial = GuestState {
        pc: 0x1000,
        tpidr_el0: 0xabcdef,
        ..Default::default()
    };
    initial.registers.x[0] = 5;
    initial.registers.v[13] = [u64::MAX, 0x0000000100000000];
    initial.registers.v[19] = [1, 0x7fffffff];
    initial.registers.v[8] = [1, 0x0123456789abcdef];
    initial.registers.v[9] = [0xabcdef0123456789, 0x0123456789abcdef];
    initial.registers.set_fpcr((2 << 22) | (1 << 11));
    initial.registers.fpsr = 0x0800009f;
    let mut expected = initial.clone();
    expected.pc = 0x1008;
    expected.registers.x[0] = 6;
    expected.registers.v[19] = [1, 0x0000000100000000];
    let check = |fault: crate::guest::SemanticFault| {
        assert!(matches!(
            fault,
            SemanticFault::UnsupportedFloatingPointTrap {
                address: 0x1008,
                exception: FpException::Underflow
            }
        ));
    };
    for abi in [Abi::SystemV, Abi::Windows] {
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            let code = CompiledGraph::compile_for_abi(
                0x1000,
                0x1000,
                initial.mode,
                &bytes,
                SemanticOptions::SSE2_FAST_FP,
                tier,
                abi,
            )
            .unwrap();
            let mut actual = initial.clone();
            check(
                code.execute(&mut actual)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap_err(),
            );
            assert_eq!(actual, expected);
        }
    }
}
