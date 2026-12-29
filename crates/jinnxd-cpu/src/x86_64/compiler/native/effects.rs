//! Registers changed by the native instruction templates, including their ABI calls.
use crate::{
    guest::{DecodedInstruction, ExecutionMode, GuestEvent, Semantics, a32::A32Instruction},
    x86_64::Abi,
};
use regalloc2::{PReg, PRegSet, RegClass};

const AX: u16 = 1;
const CX: u16 = 1 << 1;
const R8: u16 = 1 << 8;
const R9: u16 = 1 << 9;
const R10: u16 = 1 << 10;
fn condition(condition: u8) -> u16 {
    R8 | if condition >> 1 == 6 { R9 } else { 0 }
}

pub(in crate::x86_64::compiler) fn clobbers(
    decoded: DecodedInstruction,
    abi: Abi,
    commit_next: bool,
) -> PRegSet {
    let (mut integer, vector) = if super::uses_helper(decoded, abi) {
        match abi {
            Abi::SystemV => (
                AX | CX | (1 << 2) | (1 << 6) | (1 << 7) | R8 | R9 | R10 | (1 << 11),
                u16::MAX,
            ),
            Abi::Windows => (AX | CX | (1 << 2) | R8 | R9 | R10 | (1 << 11), 0x3f),
        }
    } else if let Some(instruction) = decoded.a64_fast() {
        (
            super::super::ir::inline_integer_clobbers(instruction),
            super::super::ir::inline_vector_clobbers(instruction),
        )
    } else {
        match decoded.semantics() {
            Semantics::Noop | Semantics::Barrier | Semantics::ClearExclusive => (0, 0),
            Semantics::Trap(_) => (
                if matches!(
                    decoded.trap_event(0),
                    Some(GuestEvent::SupervisorCall { .. })
                ) {
                    0
                } else {
                    AX
                },
                0,
            ),
            Semantics::VectorMove(value) => (movement(value), 0),
            Semantics::VectorPermutation(value) => permutation(value),
            Semantics::Crypto(value) => {
                use crate::guest::crypto::Operation;
                match value.operation {
                    Operation::Sha1Rotate => (AX, 1 << 3),
                    Operation::Polynomial { bits: 64, .. } => (AX | CX | R8, 0x1f),
                    Operation::Polynomial { .. } => (AX | R8 | R9 | R10, 0x1b),
                    _ => unreachable!("crypto helper classified above"),
                }
            }
            Semantics::VectorInteger(value) => vector_integer(value),
            Semantics::Floating(value) => {
                use crate::guest::floating::{Operation, View};
                let mask = matches!(value.operation, Operation::Absolute | Operation::Negate);
                let scalar_store =
                    matches!(value.view, View::A64 { scalar: true, .. }) && !value.double();
                // A64 estimates round through XMM1-XMM3 with EAX constants.
                let estimate = matches!(value.operation, Operation::Estimate(_))
                    && matches!(value.view, View::A64 { .. });
                (
                    if mask || scalar_store || estimate {
                        AX
                    } else {
                        0
                    } | value.conditional.map_or(0, |(c, _)| condition(c)),
                    3 | if mask { 1 << 3 } else { 0 } | if estimate { 0b1100 } else { 0 },
                )
            }
            Semantics::System(value) => (system(value), 0),
            Semantics::A32(value) => a32(value),
            _ => unreachable!("native helper or fast instruction classified above"),
        }
    };
    if commit_next {
        integer |= AX;
    }
    integer |= match decoded.mode() {
        ExecutionMode::A64 => 0,
        ExecutionMode::Arm => condition(decoded.condition()),
        ExecutionMode::Thumb => AX | CX | R8 | R9,
    };
    (0..16)
        .filter(|r| integer & (1 << r) != 0)
        .map(|r| PReg::new(r, RegClass::Int))
        .chain(
            (0..16)
                .filter(|r| vector & (1 << r) != 0)
                .map(|r| PReg::new(r, RegClass::Float)),
        )
        .collect()
}
fn movement(value: crate::guest::vector_move::VectorMove) -> u16 {
    use crate::guest::vector_move::{ImmediateOperation, VectorMove::*};
    AX | match value {
        SelectA32 { condition: c, .. } | Select { condition: c, .. } => R10 | condition(c),
        PairGeneral { .. } | Duplicate { .. } => R10,
        Immediate {
            operation: ImmediateOperation::Or | ImmediateOperation::Clear,
            ..
        } => R10,
        _ => 0,
    }
}
fn system(value: crate::guest::system::SystemInstruction) -> u16 {
    use crate::guest::system::SystemInstruction::*;
    match value {
        Register {
            id: 0xda10,
            register,
            write: false,
        } if register != 31 => {
            AX | CX
                | if super::super::flags::enabled() {
                    1 << 2
                } else {
                    0
                }
        }
        Register {
            id: 0xda10,
            write: true,
            ..
        } if super::super::flags::enabled() => AX | CX | (1 << 2),
        Register {
            register, write, ..
        } if write || register != 31 => AX,
        _ => 0,
    }
}
fn a32(value: A32Instruction) -> (u16, u16) {
    use crate::guest::a32::{
        alu, dsp::Operation as D, flow::Flow, multiply::Operation as M, system::System,
    };
    match value {
        A32Instruction::Alu(value) => {
            let shift = match value.operand {
                alu::Operand::Shift {
                    kind: 3,
                    amount: alu::Amount::Immediate(0),
                    ..
                } => R10,
                alu::Operand::Shift { .. } => CX,
                _ => 0,
            };
            (
                AX | R8
                    | R9
                    | shift
                    | if matches!(
                        value.operation,
                        alu::Operation::Adc
                            | alu::Operation::Sbc
                            | alu::Operation::Rsc
                            | alu::Operation::Rbit
                    ) {
                        R10
                    } else {
                        0
                    },
                0,
            )
        }
        A32Instruction::Flow(value) => (
            match value {
                Flow::It(_) => 0,
                Flow::Register { link, .. } => R8 | if link { AX } else { 0 },
                _ => AX,
            },
            0,
        ),
        A32Instruction::Multiply(value) => (
            AX | R8
                | R9
                | if matches!(value.operation, M::Sdiv | M::Udiv | M::SmlaHalf | M::Smlaw)
                    || matches!(value.operation, M::Smmla | M::Smmls) && value.round
                {
                    R10
                } else {
                    0
                },
            0,
        ),
        A32Instruction::Dsp(value) => {
            let extra = match value.operation {
                D::Sxtb16 | D::Uxtb16 => CX | R10 | if value.rn != 15 { R9 } else { 0 },
                D::Sel | D::Sadd8 | D::Ssub8 | D::Uadd8 | D::Usub8 => CX | R9 | R10,
                D::Shadd8 | D::Uhadd8 | D::Shsub8 | D::Uhsub8 => R9 | R10,
                D::Ssat16 | D::Usat16 => R10,
                D::Crc32b | D::Crc32h | D::Crc32w | D::Crc32cb | D::Crc32ch | D::Crc32cw => CX,
                _ => 0,
            };
            (
                AX | R8 | extra,
                if matches!(
                    value.operation,
                    D::Qadd16 | D::Uqadd16 | D::Uqsub16 | D::Uqadd8 | D::Uqsub8
                ) {
                    3
                } else {
                    0
                },
            )
        }
        A32Instruction::System(value) => (
            match value {
                System::ReadStatus(_) => AX | CX,
                System::ReadFpStatus(rt) => AX | CX | if rt != 15 { R10 } else { 0 },
                System::WriteFpStatus(_) => AX | CX | R8 | R10,
                _ => AX,
            },
            0,
        ),
        A32Instruction::Memory(_) => unreachable!("memory helper classified above"),
    }
}
fn permutation(value: crate::guest::vector_permutation::VectorPermutation) -> (u16, u16) {
    use crate::guest::vector_permutation::Operation;
    match value.operation {
        Operation::Swap => (0, 3),
        Operation::Table { length, .. } => (
            AX | CX | R8 | if length > 1 { R9 } else { 0 } | if !value.a32 { R10 } else { 0 },
            ((1 << length) - 1) | (1 << 4) | (1 << 5),
        ),
        Operation::Extract { offset } if value.destination.bytes == 16 && offset % 16 == 0 => {
            (0, 0x17)
        }
        Operation::Reverse {
            element_bytes,
            container_bytes,
        } if value.destination.bytes == 16 && element_bytes == container_bytes => (0, 0x17),
        Operation::Shuffle { .. } => (AX, 0x17 | if value.a32 { 1 << 3 } else { 0 }),
        _ => (AX, 0x17),
    }
}
fn vector_integer(value: crate::guest::vector_integer::VectorInteger) -> (u16, u16) {
    use crate::guest::vector_integer::{
        Logical, Narrowing, Operation, Saturating, Shift, Traversal, Unary, Widening,
    };
    let mut integer = AX;
    let vector = match value.operation {
        Operation::DotProduct => {
            integer |= CX | R8 | R9 | R10;
            0x1f
        }
        Operation::HighNarrow { .. } => {
            integer |= R8;
            0x1b
        }
        Operation::Narrow(kind) => {
            if !matches!(kind, Narrowing::Plain) {
                integer |= R8;
            }
            0x19
        }
        Operation::Widen(kind) => {
            if !matches!(kind, Widening::FixedShift) {
                integer |= R8;
            }
            if matches!(
                kind,
                Widening::MultiplyAccumulate { .. }
                    | Widening::PairAdd { accumulate: true }
                    | Widening::AbsoluteDifference { accumulate: true }
            ) {
                integer |= R9;
            }
            if matches!(kind, Widening::AbsoluteDifference { .. }) {
                integer |= CX;
            }
            0x1f
        }
        Operation::Shift(kind) => {
            match kind {
                Shift::Widen { .. } => {}
                Shift::Narrow { count, round, mode } => {
                    if !matches!(mode, Narrowing::Plain)
                        || round && count < value.element_bytes * 16
                    {
                        integer |= R8;
                    }
                }
                Shift::Register { round, saturating } => {
                    integer |= CX;
                    if round || saturating {
                        integer |= R8;
                    }
                    if saturating {
                        integer |= R9;
                        if value.signed {
                            integer |= R10;
                        }
                    }
                }
                Shift::Immediate {
                    count,
                    round,
                    accumulate,
                    insert,
                    saturating,
                } => {
                    if accumulate
                        || insert
                        || count < 0
                            && round
                            && count.unsigned_abs() < u16::from(value.element_bytes * 8)
                    {
                        integer |= R8;
                    }
                    if insert {
                        integer |= R9;
                    }
                    if count > 0 && saturating {
                        if count < i16::from(value.element_bytes * 8) {
                            integer |= R8 | R9;
                        }
                        if value.signed {
                            integer |= R9 | R10;
                        }
                    }
                }
            }
            0x1f
        }
        operation => {
            integer |= R8;
            if matches!(value.traversal, Traversal::Parallel) {
                integer |= R9;
            }
            if matches!(operation,Operation::Unary(kind) if !matches!(kind,Unary::Negate))
                || matches!(
                    operation,
                    Operation::AbsoluteDifference { .. } | Operation::Logical(Logical::InsertNot)
                )
                || matches!(operation,Operation::Saturating(kind) if value.element_bytes!=8 || matches!(kind,Saturating::Add|Saturating::Subtract|Saturating::Absolute) || matches!(kind,Saturating::MixedAccumulate)&&value.signed)
            {
                integer |= CX;
            }
            0x1f
        }
    };
    (integer, vector)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::{GuestState, SemanticOptions};
    use crate::x86_64::compiler::{CompiledGraph, Optimization};

    #[test]
    fn call_free_system_templates_preserve_live_values_on_both_abis() {
        let inert = [0xd503201fu32, 0xd5033bbf, 0xd5033f5f]; // NOP, DMB ISH, CLREX.
        for abi in [Abi::SystemV, Abi::Windows] {
            for word in inert {
                let decoded = DecodedInstruction::decode(ExecutionMode::A64, word).unwrap();
                assert_eq!(clobbers(decoded, abi, false), PRegSet::empty());
                assert_eq!(
                    clobbers(decoded, abi, true),
                    [PReg::new(0, RegClass::Int)].into_iter().collect()
                );
            }
            let mut words: Vec<u32> = (0..31).map(|r| 0x91000400 | r << 5 | r).collect();
            words.extend(inert);
            words.extend((0..31).map(|r| 0x91000800 | r << 5 | r));
            words.push(0xd4000061); // SVC 3.
            let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let graph = CompiledGraph::compile_linked_for_abi(
                0x1000,
                0x1000,
                ExecutionMode::A64,
                bytes.into(),
                SemanticOptions::SSE2_FAST_FP,
                Optimization::Baseline,
                100,
                abi,
            )
            .unwrap();
            let mut state = GuestState {
                pc: 0x1000,
                ..Default::default()
            };
            for (r, value) in state.registers.x.iter_mut().enumerate() {
                *value = 0xaabb_ccdd_1234_0000 | r as u64;
            }
            let initial = state.registers.x;
            state.exclusive.address = 0x1234;
            let run = graph.execute(&mut state).unwrap();

            assert_eq!(
                run.event,
                Some(GuestEvent::SupervisorCall {
                    address: 0x1104,
                    immediate: 3
                })
            );
            assert_eq!(state.pc, 0x1108);
            assert_eq!(state.exclusive.address, u64::MAX);
            for (actual, initial) in state.registers.x.into_iter().zip(initial) {
                assert_eq!(actual, initial + 3);
            }
        }
    }
}
