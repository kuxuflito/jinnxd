pub(super) mod cache;
use super::super::artifact;
use super::{CompiledGraph, emit::Plan};
use crate::guest::{ExecutionMode, GuestEvent, GuestFeatures, SemanticOptions};
use crate::x86_64::{Abi, CompileError};
use std::sync::Arc;

fn invalid() -> CompileError {
    CompileError::Artifact("invalid native graph artifact".into())
}
fn u32_out(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}
fn u64_out(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}
fn count(out: &mut Vec<u8>, value: usize) {
    u32_out(out, u32::try_from(value).expect("bounded native graph"));
}
fn mode_byte(mode: ExecutionMode) -> u8 {
    match mode {
        ExecutionMode::A64 => 0,
        ExecutionMode::Arm => 1,
        ExecutionMode::Thumb => 2,
    }
}
fn options_byte(options: SemanticOptions) -> u8 {
    [
        options.fast_fp,
        options.avx,
        options.fma,
        options.sse41,
        options.f16c,
        options.ssse3,
        options.sse3,
    ]
    .into_iter()
    .enumerate()
    .fold(0, |bits, (i, value)| bits | (u8::from(value) << i))
}
fn parse_options(bits: u8, guest_bits: u8) -> Result<SemanticOptions, CompileError> {
    if bits >= 128 {
        return Err(invalid());
    }
    Ok(SemanticOptions {
        guest_features: GuestFeatures::from_bits(guest_bits).ok_or_else(invalid)?,
        fast_fp: bits & 1 != 0,
        avx: bits & 2 != 0,
        fma: bits & 4 != 0,
        sse41: bits & 8 != 0,
        f16c: bits & 16 != 0,
        ssse3: bits & 32 != 0,
        sse3: bits & 64 != 0,
    })
}
struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, size: usize) -> Result<&'a [u8], CompileError> {
        let end = self.position.checked_add(size).ok_or_else(invalid)?;
        let result = self.bytes.get(self.position..end).ok_or_else(invalid)?;
        self.position = end;
        Ok(result)
    }
    fn byte(&mut self) -> Result<u8, CompileError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, CompileError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, CompileError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn count(&mut self, minimum: usize) -> Result<usize, CompileError> {
        let value = self.u32()? as usize;
        if value > (self.bytes.len() - self.position) / minimum {
            return Err(invalid());
        }
        Ok(value)
    }
    fn boolean(&mut self) -> Result<bool, CompileError> {
        match self.byte()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::Optimization;
    use super::super::{emit::Allocated, ir::Operation};
    use super::*;
    use crate::guest::DecodedInstruction;
    use crate::guest::GuestState;

    #[test]
    fn finite_recursive_routes_complete_without_recurring_polls() {
        let arm = |words: &[u32]| {
            words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let thumb = |words: &[u16]| {
            words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let cases = [
            (
                ExecutionMode::A64,
                arm(&[0x91000400, 0xf1000c1f, 0x54000040, 0x97fffffd, 0xd4000021]),
            ),
            (
                ExecutionMode::Arm,
                arm(&[0xe2800001, 0xe3500003, 0x1bfffffc, 0xef000001]),
            ),
            (
                ExecutionMode::Thumb,
                thumb(&[0x3001, 0x2803, 0xbf18, 0xf7ff, 0xfffb, 0xdf01, 0]),
            ),
        ];
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                for (mode, bytes) in &cases {
                    let graph = CompiledGraph::compile_linked_owned(
                        0x1000,
                        0x1000,
                        *mode,
                        bytes.clone().into(),
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        500,
                        abi,
                        false,
                        None,
                        None,
                    )
                    .unwrap();
                    let reference = CompiledGraph::compile_for_abi(
                        0x1000,
                        0x1000,
                        *mode,
                        bytes,
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        abi,
                    )
                    .unwrap();
                    let mut initial = GuestState {
                        pc: 0x1000,
                        mode: *mode,
                        ..Default::default()
                    };
                    initial.registers.x = std::array::from_fn(|i| 0x8877665500000000 | i as u64);
                    initial.registers.x[0] = 0;
                    let mut expected = initial.clone();
                    let expected_run = reference.execute(&mut expected).unwrap();
                    assert!(matches!(
                        expected_run.event,
                        Some(GuestEvent::SupervisorCall { immediate: 1, .. })
                    ));
                    assert_eq!((expected.registers.x[0], expected.a32.it), (3, 0));
                    assert!(!graph.plan.bounded);
                    assert!(!graph.target_keys().contains(&(0x1000, *mode)));
                    let operations: Vec<_> = graph
                        .plan
                        .blocks
                        .iter()
                        .flatten()
                        .filter_map(|item| match item {
                            Allocated::Node { operation, .. } => Some(operation),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(
                        operations
                            .iter()
                            .filter(|operation| matches!(operation, Operation::EntryPoll))
                            .count(),
                        1
                    );
                    assert!(!operations.iter().any(|operation| matches!(
                        operation,
                        Operation::Checkpoint { poll: true, .. }
                            | Operation::BlockStart { poll: true, .. }
                    )));
                    assert!(operations.iter().any(|operation| matches!(operation, Operation::RouteBranch { call: true, targets, .. } if targets.iter().any(|(pc, _)| *pc == 0x1000))));
                    let mut actual = initial.clone();
                    let run = graph.execute(&mut actual).unwrap();
                    assert_eq!(run.event, expected_run.event);
                    assert_eq!(actual, expected, "{abi:?}/{tier:?}/{mode:?}");
                }
            }
        }
    }
    #[test]
    fn a32_routes_preserve_conditions_and_it_links() {
        let arm = |words: &[u32]| {
            words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let thumb = |words: &[u16]| {
            words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let cases = [
            (ExecutionMode::A64, arm(&[0x91000400, 0xd4000021])),
            (
                ExecutionMode::Arm,
                arm(&[0xe2800001, 0xe3500003, 0x1afffffc, 0xef000001]),
            ),
            (
                ExecutionMode::Thumb,
                thumb(&[0x3001, 0x2803, 0xd1fc, 0xdf01]),
            ),
            (
                ExecutionMode::Arm,
                arm(&[0xe2800001, 0xe3500003, 0x1afffffc, 0xef000001]),
            ),
            (
                ExecutionMode::Thumb,
                thumb(&[0x3001, 0x2803, 0xd1fc, 0xdf01]),
            ),
            (
                ExecutionMode::Thumb,
                thumb(&[0xbf08, 0xe001, 0x3101, 0xe001, 0x3201, 0xdf01, 0]),
            ),
            (
                ExecutionMode::Thumb,
                thumb(&[0xb108, 0x3101, 0xe000, 0x3201, 0xdf01, 0]),
            ),
            (
                ExecutionMode::Thumb,
                thumb(&[0xb908, 0x3101, 0xe000, 0x3201, 0xdf01, 0]),
            ),
            (
                ExecutionMode::Arm,
                arm(&[0x0b000002, 0xef000001, 0, 0, 0xe12fff1e]),
            ),
            (
                ExecutionMode::Thumb,
                thumb(&[0xf000, 0xf802, 0xdf01, 0, 0x4770, 0]),
            ),
        ];
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                for (mode, bytes) in &cases {
                    let graph = CompiledGraph::compile_linked_for_abi(
                        0x1000,
                        0x1000,
                        *mode,
                        bytes.clone().into(),
                        SemanticOptions::SSE2_FAST_FP,
                        tier,
                        500,
                        abi,
                    )
                    .unwrap();
                    for flags in [0, 0x40000000, 0xf0000000] {
                        let mut expected = GuestState {
                            pc: 0x1000,
                            mode: *mode,
                            ..Default::default()
                        };
                        expected.registers.x =
                            std::array::from_fn(|i| 0x8877665500000000 | i as u64);
                        expected.registers.x[0] = 0;
                        expected
                            .registers
                            .set_nzcv(crate::a64::Nzcv::from_bits(flags));
                        let mut actual = expected.clone();
                        let memory = jinnxd_memory::GuestAddressSpace::new(
                            jinnxd_memory::GuestBacking::new(0x1000).unwrap(),
                            32,
                        )
                        .unwrap();
                        let warm = graph.execute(&mut actual).unwrap();
                        let mut expected_event = None;
                        for count in 0..64 {
                            let offset = (expected.pc - 0x1000) as usize;
                            let Some(word) = bytes.get(offset..offset + 4) else {
                                break;
                            };
                            let decoded = DecodedInstruction::decode_with_options(
                                expected.mode,
                                u32::from_le_bytes(word.try_into().unwrap()),
                                SemanticOptions::SSE2_FAST_FP,
                            )
                            .unwrap();
                            expected_event = decoded
                                .execute(
                                    &mut expected,
                                    &memory,
                                    crate::guest::SystemRegisters::default(),
                                )
                                .unwrap()
                                .event;
                            // A taken call leaves this standalone body at its
                            // unpublished callee.
                            if expected_event.is_some()
                                || warm.event.is_none() && expected.pc == actual.pc
                            {
                                break;
                            }
                            assert!(count < 63, "finite routing fixture did not finish");
                        }
                        assert_eq!(
                            warm.event, expected_event,
                            "{abi:?}/{tier:?}/{mode:?}/{flags:x}"
                        );
                        assert_eq!(actual, expected, "{abi:?}/{tier:?}/{mode:?}/{flags:x}");
                    }
                }
            }
        }
    }
    #[test]
    fn thumb_it_execution_preserves_neighboring_status() {
        let words = [0xbf0cu16, 0x2001, 0x2002, 0x3001, 0xdf01];
        let mut bytes: Vec<_> = words.into_iter().flat_map(u16::to_le_bytes).collect();
        bytes.extend_from_slice(&[0; 2]);
        for abi in [Abi::SystemV, Abi::Windows] {
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_for_abi(
                    0x1000,
                    0x1000,
                    ExecutionMode::Thumb,
                    &bytes,
                    SemanticOptions::SSE2_FAST_FP,
                    tier,
                    abi,
                )
                .unwrap();
                for flags in [0, 0x40000000, 0xf0000000] {
                    let mut expected = GuestState {
                        pc: 0x1000,
                        mode: ExecutionMode::Thumb,
                        ..Default::default()
                    };
                    expected.registers.x = std::array::from_fn(|i| 0x8877665500000000 | i as u64);
                    expected
                        .registers
                        .set_nzcv(crate::a64::Nzcv::from_bits(flags));
                    expected.a32.q = true;
                    expected.a32.ge = 0xf;
                    expected.a32.big_endian = true;
                    expected.a32.fp_nzcv = crate::a64::Nzcv::from_bits(0xf0000000);
                    let mut actual = expected;
                    graph.execute(&mut actual).unwrap();
                    assert_eq!(
                        (
                            actual.a32.q,
                            actual.a32.ge,
                            actual.a32.big_endian,
                            actual.a32.fp_nzcv
                        ),
                        (true, 0xf, true, crate::a64::Nzcv::from_bits(0xf0000000)),
                        "IT snapshots must preserve neighboring status fields"
                    );
                }
            }
        }
    }
}
