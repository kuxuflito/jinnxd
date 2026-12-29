use super::super::{Optimization, artifact, frame};
use super::{CompiledGraph, emit};
use crate::{
    a64::A64State,
    guest::{DecodedInstruction, ExecutionMode, GuestState, SemanticOptions, SystemRegisters},
    x86_64::Abi,
};

fn padded_frame(frame: u32, minimum: u32) -> u32 {
    let padding = if minimum > frame {
        (minimum - frame).checked_add(15).unwrap() & !15
    } else {
        0
    };
    frame::checked(frame.checked_add(padding).unwrap()).unwrap()
}

pub(super) fn padded_graph(original: &CompiledGraph, minimum: u32) -> CompiledGraph {
    // Cache imports retain executable metadata, not allocated operations to re-encode.
    assert!(!original.plan.blocks.is_empty());
    let mut plan = original.plan.clone();
    plan.frame = padded_frame(plan.frame, minimum);
    let mut epilogues = Vec::new();
    let mut accesses = Vec::new();
    let image = artifact::collect(|| {
        let (bytes, ranges, sites) =
            emit::tests::encode_with_metadata(&plan, original.abi, original.mode)?;
        epilogues = ranges;
        accesses = sites;
        Ok(bytes)
    })
    .unwrap();
    plan.epilogues = epilogues;
    plan.accesses = accesses;
    let mut graph = CompiledGraph::publish(
        original.entry,
        original.mode,
        original.abi,
        original.events.clone(),
        plan,
        image,
        Some(original.host_entry.clone()),
    )
    .unwrap();
    graph.source = original.source.clone();
    graph
}

#[test]
fn explicit_frame_fixtures_preserve_guest_results() {
    // Large explicit graph frames execute on this bounded stack.
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            let words = [0xb1000400, 0x9a020021, 0x1e222820];
            let bytes: Vec<_> = words
                .iter()
                .flat_map(|word: &u32| word.to_le_bytes())
                .collect();
            let mut initial = A64State::default();
            initial.x[0] = u64::MAX;
            initial.x[1] = 15;
            initial.x[2] = 27;
            initial.v[1][0] = 1.5_f32.to_bits() as u64;
            initial.v[2][0] = 2.25_f32.to_bits() as u64;
            let mut expected = GuestState {
                pc: 0x1000,
                registers: initial.clone(),
                ..Default::default()
            };
            let memory = jinnxd_memory::GuestAddressSpace::new(
                jinnxd_memory::GuestBacking::new(0x1000).unwrap(),
                32,
            )
            .unwrap();
            for word in words {
                DecodedInstruction::decode(ExecutionMode::A64, word)
                    .unwrap()
                    .execute(&mut expected, &memory, SystemRegisters::default())
                    .unwrap();
            }
            let expected_pc = expected.pc;
            for abi in [Abi::SystemV, Abi::Windows] {
                for minimum in [4112, 8192, 65536] {
                    for optimization in [Optimization::Baseline, Optimization::Optimized] {
                        let original = CompiledGraph::compile_for_abi(
                            0x1000,
                            0x1000,
                            ExecutionMode::A64,
                            &bytes,
                            SemanticOptions::SSE2_FAST_FP,
                            optimization,
                            abi,
                        )
                        .unwrap();
                        let graph = padded_graph(&original, minimum);
                        assert!(graph.plan.frame >= minimum);
                        assert_eq!(graph.plan.frame % 16, original.plan.frame % 16);
                        let mut actual = GuestState {
                            pc: 0x1000,
                            registers: initial.clone(),
                            ..Default::default()
                        };
                        graph.execute(&mut actual).unwrap();
                        assert_eq!(actual.pc, expected_pc);
                        assert_eq!(actual, expected, "graph {minimum}/{abi:?}/{optimization:?}");
                    }
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
