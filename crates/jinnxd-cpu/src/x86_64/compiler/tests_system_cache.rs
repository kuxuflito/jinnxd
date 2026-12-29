use super::*;
use crate::guest::{GuestEvent, GuestState, SemanticOptions};
use jinnxd_memory::{GuestAddressSpace, GuestBacking};

#[test]
fn unaligned_cache_zero_preserves_store_results() {
    check_cache_zero_stores(&[0x4800]);
}

#[test]
fn cache_zero_high_address_alias_preserves_store_results() {
    check_cache_zero_stores(&[0x1_00004800]);
}

fn check_cache_zero_stores(blocks: &[u64]) {
    use jinnxd_memory::{GuestMemory, GuestMemoryError};
    use std::cell::Cell;
    struct CountingOwner<'a> {
        memory: &'a GuestAddressSpace,
        completed: Cell<u8>,
    }
    impl GuestMemory for CountingOwner<'_> {
        fn read(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
            self.memory.read(address, bytes)
        }
        fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
            self.memory.fetch_word(address)
        }
        fn write(&self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
            self.memory.write(address, bytes)?;
            self.completed.set(self.completed.get() + 1);
            Ok(())
        }
    }
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 39).unwrap();
    memory.map(0x4000, 0, 0x1000).unwrap();
    memory.map(0x1_00004000, 0, 0x1000).unwrap();
    let poison: Vec<u8> = (0..0x1000).map(|i| (i * 37 + 0x81) as u8).collect();
    let words = [0xd28000e0u32, 0xd50b7421];
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for abi in [Abi::SystemV, Abi::Windows] {
        let graphs: Vec<_> = [Optimization::Baseline, Optimization::Optimized]
            .into_iter()
            .map(|tier| {
                CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &bytes,
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap()
            })
            .collect();
        for &block in blocks {
            for offset in [0, 0x3f] {
                for path in 0..=graphs.len() {
                    memory.write(0x4000, &poison).unwrap();
                    let owner = CountingOwner {
                        memory: &memory,
                        completed: Cell::new(0),
                    };
                    let mut initial = GuestState {
                        pc: 0x1000,
                        ..Default::default()
                    };
                    initial.registers.x[1] = block + offset;
                    initial.exclusive.address = initial.registers.x[1];
                    initial.exclusive.value = u128::MAX;
                    let mut expected = initial.clone();
                    expected.registers.x[0] = 7;
                    expected.pc = 0x1008;
                    let mut actual = initial;
                    if path == 0 {
                        let result =
                            crate::guest::DecodedInstruction::decode(actual.mode, words[1])
                                .unwrap();
                        actual.registers.x[0] = 7;
                        actual.pc += 4;
                        let result = result.execute(
                            &mut actual,
                            &owner,
                            crate::guest::SystemRegisters::default(),
                        );
                        result.unwrap();
                    } else {
                        let run = graphs[path - 1]
                            .execute_with_memory(&mut actual, &owner)
                            .map(|run| run.event)
                            .map_err(|fault| fault.fault);
                        assert_eq!(run.unwrap(), None);
                    }
                    assert_eq!(actual, expected);
                    assert_eq!(owner.completed.get(), 8);
                    let mut actual_bytes = vec![0; 0x1000];
                    memory.read(0x4000, &mut actual_bytes).unwrap();
                    let mut expected_bytes = poison.clone();
                    let start = 0x800 + offset as usize;
                    expected_bytes[start..start + 64].fill(0);
                    assert_eq!(actual_bytes, expected_bytes);
                }
            }
        }
    }
}

#[test]
fn cache_invalidation_returns_the_dynamic_target() {
    let prefix = 0xd28000e0u32;
    let word = 0xd50b7521;
    let following = 0xd2800120;
    let bytes: Vec<_> = [prefix, word, following]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    for abi in [Abi::SystemV, Abi::Windows] {
        for target in [0, 0x1234, u64::MAX, 0x1234] {
            let mut initial = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            initial.registers.x[1] = target;
            let mut expected = initial.clone();
            expected.pc = 0x1008;
            expected.registers.x[0] = 7;
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &bytes,
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                let run = graph.execute(&mut actual).unwrap();
                assert_eq!(
                    (run.event),
                    (Some(GuestEvent::InvalidateCacheLine { address: target }))
                );
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn dynamic_system_reads_and_cache_zero_match_the_recordings() {
    use super::tests_reference::number;
    use crate::guest::SystemRegisters;
    let system = SystemRegisters {
        counter: 123,
        frequency: 19200000,
    };
    let mut memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    memory.map(0x4000, 0, 0x1000).unwrap();
    let poison: Vec<_> = (0..0x1000).map(|i| (i * 37 + 0x81) as u8).collect();
    let mut comparisons = 0;
    for row in crate::test_fixture("guest-system-dynamic-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!((fields[18], fields[20]), ("-", "-"));
        let mode = if fields[0] == "a64" {
            ExecutionMode::A64
        } else {
            ExecutionMode::Arm
        };
        let word = number(fields[1]) as u32;
        let (initial, expected) = super::tests_system::recorded_states(&fields, mode);
        let event = if (word >> 5) & 0xffff == 0x5ba9 {
            Some(GuestEvent::InvalidateCacheLine {
                address: initial.registers.x[(word & 31) as usize],
            })
        } else {
            None
        };
        let mut expected_bytes = poison.clone();
        if fields[19] != "-" {
            for change in fields[19].split(',') {
                let (offset, byte) = change.split_once(':').unwrap();
                expected_bytes[number(offset) as usize] = number(byte) as u8;
            }
        }
        for abi in [Abi::SystemV, Abi::Windows] {
            let graphs: Vec<_> = [Optimization::Baseline, Optimization::Optimized]
                .into_iter()
                .map(|tier| {
                    CompiledGraph::compile_for_abi(
                        initial.pc,
                        initial.pc,
                        mode,
                        &word.to_le_bytes(),
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        abi,
                    )
                    .unwrap()
                })
                .collect();
            for (path, graph) in graphs.iter().enumerate() {
                memory.write(0x4000, &poison).unwrap();
                let mut actual = initial.clone();
                let run = graph
                    .execute_with_memory_and_system(&mut actual, &memory, system)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap();
                assert_eq!(run, event);
                assert_eq!(
                    actual, expected,
                    "recorded {mode:?} {word:08x} {abi:?} path {path}"
                );
                let mut bytes = vec![0; 0x1000];
                memory.read(0x4000, &mut bytes).unwrap();
                assert_eq!(bytes, expected_bytes, "recorded page {word:08x}");
                comparisons += 1;
            }
        }
    }
    assert_eq!(comparisons, 576);
}

#[test]
fn cache_invalidation_operand_views_match_recorded_evictions() {
    use super::tests_reference::number;
    use crate::guest::{DecodedInstruction, SystemRegisters};
    let memory = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    for row in crate::test_fixture("guest-system-cache-events-source.tsv.zst").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!(fields.len(), 25);
        assert_eq!((fields[18], fields[20]), ("-", "-"));
        let removed: Vec<_> = fields[24]
            .strip_prefix("cache:")
            .unwrap()
            .split(',')
            .filter_map(|entry| {
                let (address, state) = entry.split_once(':').unwrap();
                (state == "removed").then(|| number(address))
            })
            .collect();
        assert_eq!(removed.len(), 1);
        let event = Some(GuestEvent::InvalidateCacheLine {
            address: removed[0],
        });
        let word = number(fields[1]) as u32;
        let (initial, expected) =
            super::tests_system::recorded_states(&fields[..24], ExecutionMode::A64);
        let mut rust = initial.clone();
        let result = DecodedInstruction::decode(initial.mode, word)
            .unwrap()
            .execute(&mut rust, &memory, SystemRegisters::default())
            .unwrap();
        assert_eq!(result.event, event, "source operand {word:08x}");
        assert_eq!(rust, expected);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    initial.pc,
                    initial.pc,
                    initial.mode,
                    &word.to_le_bytes(),
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                let mut actual = initial.clone();
                let run = graph.execute(&mut actual).unwrap();
                assert_eq!((run.event), (event));
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn cache_zero_reuses_the_current_owner() {
    let mut first = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    first.map(0x4000, 0, 0x1000).unwrap();
    let mut second = GuestAddressSpace::new(GuestBacking::new(0x1000).unwrap(), 32).unwrap();
    second.map(0x4000, 0, 0x1000).unwrap();
    let word = 0xd50b7421u32;
    for abi in [Abi::SystemV, Abi::Windows] {
        let graphs: Vec<_> = [Optimization::Baseline, Optimization::Optimized]
            .into_iter()
            .map(|tier| {
                CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &word.to_le_bytes(),
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap()
            })
            .collect();
        for graph in &graphs {
            let mut initial = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            initial.registers.x[1] = 0x4800;
            for owner in [&first, &second, &first] {
                first.write(0x4800, &[0xaa; 0x80]).unwrap();
                second.write(0x4800, &[0xbb; 0x80]).unwrap();
                let mut actual = initial.clone();
                let run = graph
                    .execute_with_memory(&mut actual, owner)
                    .map(|run| run.event)
                    .map_err(|fault| fault.fault)
                    .unwrap();
                assert_eq!(run, None);
                let mut expected = initial.clone();
                expected.pc += 4;
                assert_eq!(actual, expected);
                for other in [&first, &second] {
                    let mut bytes = [0; 0x80];
                    other.read(0x4800, &mut bytes).unwrap();
                    let fill = if std::ptr::eq(other, &first) {
                        0xaa
                    } else {
                        0xbb
                    };
                    let mut expected = [fill; 0x80];
                    if std::ptr::eq(other, owner) {
                        expected[..64].fill(0);
                    }
                    assert_eq!(bytes, expected);
                }
            }
        }
    }
}
