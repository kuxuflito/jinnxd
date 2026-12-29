use crate::a64::{AluOperation, Instruction, Shift, Width};
use regalloc2::{Operand, PRegSet, RegClass, VReg};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Binary {
    Add,
    Subtract,
    And,
    Or,
    Xor,
}
impl From<AluOperation> for Binary {
    fn from(value: AluOperation) -> Self {
        match value {
            AluOperation::Add => Self::Add,
            AluOperation::Subtract => Self::Subtract,
            AluOperation::And => Self::And,
            AluOperation::Or => Self::Or,
            AluOperation::Xor => Self::Xor,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Operation {
    SystemRead {
        pc: u64,
        frequency: bool,
    },
    MemoryBase,
    MonitorStore(u8),
    MemoryFence,
    GuestExclusiveStore {
        pc: u64,
        bytes: u8,
        predicated: bool,
        /// Compares only the low reservation word, as A32's 32-bit address.
        a32: bool,
    },
    /// An LSE read-modify-write of `bytes` bytes on directly mapped guest
    /// memory. Its operands are the guest address, the host pointer, the
    /// operand, the expected value of a compare, and the prior value when
    /// `result` is set.
    GuestAtomicRmw {
        pc: u64,
        operation: crate::guest::atomic_rmw::Operation,
        bytes: u8,
        result: bool,
    },
    GuestAccess {
        pc: u64,
        displacement: i32,
        scale: u8,
        bytes: u8,
        write: bool,
        vector: bool,
        predicated: bool,
        /// A store that reports writes to notice pages through the write-notice tables: it
        /// keeps the guest address operand and takes two scratch registers after the others.
        noticed: bool,
    },
    CryptoCall {
        kind: super::crypto_call::Kind,
        abi: super::super::Abi,
    },
    Sha256 {
        kind: u8,
    },
    IntegerToFloat {
        width: Width,
        double: bool,
        vex: bool,
    },
    FloatToInteger {
        width: Width,
        double: bool,
    },
    FloatingMultiplyAdd {
        double: bool,
        scalar: bool,
        subtract: bool,
        negate: bool,
    },
    VectorTable {
        length: u8,
        bytes: u8,
    },
    VectorBlend {
        vex: bool,
    },
    LaneGreater {
        signed: bool,
    },
    LaneShift {
        bytes: u8,
        signed: bool,
        round: bool,
        saturating: bool,
    },
    VectorAny {
        vex: bool,
    },
    VectorGet {
        bytes: u8,
        lane: u8,
        vex: bool,
    },
    VectorPut {
        bytes: u8,
        lane: u8,
        vex: bool,
    },
    Packed {
        kind: super::packed::Packed,
        vex: bool,
        immediate: u8,
    },
    PackedFlags(super::flags::Packed),
    FpControl,
    FpMathCall {
        mode: u8,
        double: bool,
        bits: u8,
        signed: bool,
        abi: super::super::Abi,
    },
    Crc32(u8),
    CrcCall {
        bytes: u8,
        castagnoli: bool,
        abi: super::super::Abi,
    },
    VectorFromInteger {
        width: Width,
        vex: bool,
    },
    VectorXor {
        vex: bool,
    },
    VectorZero {
        vex: bool,
    },
    VectorInsertLow {
        bits: u8,
        vex: bool,
    },
    VectorShift {
        vex: bool,
        bytes: bool,
        amount: u8,
    },
    CarrylessMultiply {
        selector: u8,
        vex: bool,
    },
    VectorExtract32 {
        vex: bool,
        lane: u8,
        sse41: bool,
    },
    Carry {
        width: Width,
        subtract: bool,
        flags: bool,
    },
    IntegerCompare {
        width: Width,
        condition: u8,
        immediate: Option<i32>,
    },
    CompareSelect {
        operation: Binary,
        width: Width,
        condition: u8,
        immediate: Option<i32>,
    },
    Multiply(Width),
    MultiplyImmediate {
        width: Width,
        immediate: i32,
    },
    MultiplyHigh {
        signed: bool,
    },
    Divide {
        width: Width,
        signed: bool,
    },
    VariableShift {
        width: Width,
        shift: Shift,
    },
    LeadingZeros(Width),
    ByteSwap(Width),
    ContextArgument,
    ContextLoad,
    PinnedRead(u8),
    PinnedWrite(u8),
    Constant(u64),
    Load(i32),
    LoadVector(i32),
    StoreVector(i32),
    Store(i32),
    Load32(i32),
    Store32(i32),
    Load8(i32),
    Store8(i32),
    ThumbCondition(u8),
    AdvanceIt,
    ShiftA32(u8),
    ArithmeticFlags {
        operation: Binary,
        width: Width,
    },
    Condition(u8),
    Select,
    Binary {
        operation: Binary,
        width: Width,
        flags: bool,
    },
    BinaryImmediate {
        operation: Binary,
        width: Width,
        immediate: i32,
    },
    Shift {
        shift: Shift,
        amount: u8,
        width: Width,
    },
    Extend {
        width: Width,
        bits: u8,
        signed: bool,
    },
    Inline {
        instruction: Instruction,
        pc: u64,
    },
}

impl Operation {
    pub fn separate_integer_destination(self) -> bool {
        matches!(self, Self::LeadingZeros(_))
            || matches!(self, Self::Extend { bits: 32, .. })
            || matches!(
                self,
                Self::Extend {
                    bits: 8 | 16,
                    signed: true,
                    ..
                }
            )
            || matches!(
                self,
                Self::Extend {
                    bits: 8 | 16,
                    width: Width::X64,
                    ..
                }
            )
    }

    pub fn separate_vector_destination(self) -> bool {
        if matches!(
            self,
            Self::VectorPut { vex: true, .. }
                | Self::VectorBlend { vex: true }
                | Self::IntegerToFloat { vex: true, .. }
        ) {
            return true;
        }
        if let Self::Packed { kind, vex, .. } = self {
            return kind.independent(vex);
        }
        matches!(
            self,
            Self::VectorXor { vex: true }
                | Self::VectorShift { vex: true, .. }
                | Self::CarrylessMultiply { vex: true, .. }
                | Self::VectorInsertLow { vex: true, .. }
        )
    }

    pub fn integer_clobbers(self) -> u16 {
        match self {
            Self::PinnedWrite(register) => 1 << register,
            Self::GuestExclusiveStore { .. } => 1 << 0,
            Self::GuestAtomicRmw { .. } => (1 << 0) | (1 << 1),
            Self::FpControl => (1 << 0) | (1 << 8) | (1 << 10),
            Self::LaneShift { .. } => 1 << 1,
            Self::Store32(offset)
                if offset
                    == crate::x86_64::compiler::layout::registers(std::mem::offset_of!(
                        crate::a64::A64State,
                        fpsr
                    ))
                    || offset
                        == crate::x86_64::compiler::layout::registers(
                            crate::a64::A64State::FPCR_OFFSET,
                        ) =>
            {
                0
            }
            Self::AdvanceIt | Self::ThumbCondition(_) | Self::Store32(_) => 1 << 10,
            Self::Condition(condition) => {
                if condition_uses_scratch(condition) {
                    1 << 10
                } else {
                    0
                }
            }
            Self::Carry { flags: true, .. } => (1 << 2) | (1 << 8) | (1 << 9) | (1 << 10),
            Self::MultiplyHigh { .. } => (1 << 0) | (1 << 2),
            Self::Divide { signed, .. } => (1 << 0) | (1 << 2) | if signed { 1 << 10 } else { 0 },
            Self::CryptoCall { abi, .. }
            | Self::CrcCall { abi, .. }
            | Self::FpMathCall { abi, .. } => super::crc::integer_clobbers(abi),
            Self::ArithmeticFlags { .. } => (1 << 2) | (1 << 8) | (1 << 9) | (1 << 10),
            Self::ShiftA32(_) => (1 << 1) | (1 << 8) | (1 << 9) | (1 << 10),
            Self::Inline { instruction, .. } => inline_integer_clobbers(instruction),
            _ => 0,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Node {
    pub operation: Operation,
    pub operands: Vec<Operand>,
    pub clobbers: PRegSet,
}
#[derive(Clone, Default)]
pub(super) struct Ir {
    pub nodes: Vec<Node>,
    pub values: usize,
}
impl Ir {
    pub fn vector_from_integer(&mut self, value: VReg, width: Width) -> VReg {
        let result = self.vector_value();
        self.nodes.push(Node {
            operation: Operation::VectorFromInteger {
                width,
                vex: std::is_x86_feature_detected!("avx"),
            },
            operands: vec![Operand::reg_use(value), Operand::reg_def(result)],
            clobbers: PRegSet::empty(),
        });
        result
    }
    pub fn vector_binary(&mut self, operation: Operation, left: VReg, right: VReg) -> VReg {
        let result = self.vector_value();
        self.nodes.push(Node {
            operation,
            operands: vec![
                Operand::reg_use(left),
                Operand::reg_use(right),
                if operation.separate_vector_destination() {
                    Operand::reg_def(result)
                } else {
                    Operand::reg_reuse_def(result, 0)
                },
            ],
            clobbers: PRegSet::empty(),
        });
        result
    }

    pub fn value(&mut self) -> VReg {
        let result = VReg::new(self.values, RegClass::Int);
        self.values += 1;
        result
    }
    pub fn vector_value(&mut self) -> VReg {
        let result = VReg::new(self.values, RegClass::Float);
        self.values += 1;
        result
    }
    pub fn vector_unary(&mut self, operation: Operation, input: Option<VReg>) -> VReg {
        let result = self.vector_value();
        self.nodes.push(Node {
            operation,
            operands: match input {
                Some(input) => vec![
                    Operand::reg_use(input),
                    if operation.separate_vector_destination() {
                        Operand::reg_def(result)
                    } else {
                        Operand::reg_reuse_def(result, 0)
                    },
                ],
                None => vec![Operand::reg_def(result)],
            },
            clobbers: PRegSet::empty(),
        });
        result
    }
    pub fn unary(&mut self, operation: Operation, input: Option<VReg>) -> VReg {
        let result = self.value();
        let operands = match input {
            Some(input) => vec![
                Operand::reg_use(input),
                if operation.separate_integer_destination() {
                    Operand::reg_def(result)
                } else {
                    Operand::reg_reuse_def(result, 0)
                },
            ],
            None => vec![Operand::reg_def(result)],
        };
        self.nodes.push(Node {
            operation,
            operands,
            clobbers: if matches!(operation, Operation::AdvanceIt)
                || matches!(operation, Operation::Condition(c) if condition_uses_scratch(c))
            {
                [regalloc2::PReg::new(10, RegClass::Int)]
                    .into_iter()
                    .collect()
            } else {
                PRegSet::empty()
            },
        });
        result
    }
    pub fn binary(
        &mut self,
        operation: Binary,
        width: Width,
        flags: bool,
        left: VReg,
        right: VReg,
    ) -> VReg {
        let result = self.value();
        self.nodes.push(Node {
            operation: Operation::Binary {
                operation,
                width,
                flags,
            },
            operands: vec![
                Operand::reg_use(left),
                Operand::reg_use(right),
                if operation == Binary::Add && !flags {
                    Operand::reg_def(result)
                } else {
                    Operand::reg_reuse_def(result, 0)
                },
            ],
            clobbers: PRegSet::empty(),
        });
        result
    }
    pub fn carry(
        &mut self,
        width: Width,
        subtract: bool,
        flags: bool,
        left: VReg,
        right: VReg,
        carry: VReg,
    ) -> VReg {
        let result = self.value();
        let register = |index| regalloc2::PReg::new(index, RegClass::Int);
        let operands = if flags {
            vec![
                Operand::reg_use(left),
                Operand::reg_use_at_end(right),
                Operand::reg_use(carry),
                Operand::reg_fixed_def(result, register(2)),
            ]
        } else {
            vec![
                Operand::reg_use(left),
                Operand::reg_use(right),
                Operand::reg_use(carry),
                Operand::reg_reuse_def(result, 0),
            ]
        };
        self.nodes.push(Node {
            operation: Operation::Carry {
                width,
                subtract,
                flags,
            },
            operands,
            clobbers: if flags {
                [register(8), register(9), register(10)]
                    .into_iter()
                    .collect()
            } else {
                PRegSet::empty()
            },
        });
        result
    }
    pub fn scalar_binary(&mut self, operation: Operation, left: VReg, right: VReg) -> VReg {
        let result = self.value();
        let register = |index| regalloc2::PReg::new(index, RegClass::Int);
        let (operands, clobbers) = match operation {
            Operation::MultiplyHigh { .. } => (
                vec![
                    Operand::reg_fixed_use(left, register(0)),
                    Operand::reg_use(right),
                    Operand::reg_fixed_def(result, register(2)),
                ],
                [register(0)].into_iter().collect(),
            ),
            Operation::Divide { signed, .. } => (
                vec![
                    Operand::reg_fixed_use(left, register(0)),
                    Operand::reg_use_at_end(right),
                    Operand::reg_fixed_def(result, register(0)),
                ],
                if signed {
                    [register(2), register(10)].into_iter().collect()
                } else {
                    [register(2)].into_iter().collect()
                },
            ),
            Operation::VariableShift { .. } => (
                vec![
                    Operand::reg_use(left),
                    Operand::reg_fixed_use(right, register(1)),
                    Operand::reg_reuse_def(result, 0),
                ],
                PRegSet::empty(),
            ),
            Operation::Multiply(_) => (
                vec![
                    Operand::reg_use(left),
                    Operand::reg_use(right),
                    Operand::reg_reuse_def(result, 0),
                ],
                PRegSet::empty(),
            ),
            _ => unreachable!("scalar binary operation"),
        };
        self.nodes.push(Node {
            operation,
            operands,
            clobbers,
        });
        result
    }
    pub fn integer_compare_immediate(
        &mut self,
        width: Width,
        condition: u8,
        left: VReg,
        immediate: i32,
    ) -> VReg {
        let result = self.value();
        self.nodes.push(Node {
            operation: Operation::IntegerCompare {
                width,
                condition,
                immediate: Some(immediate),
            },
            operands: vec![Operand::reg_use(left), Operand::reg_def(result)],
            clobbers: PRegSet::empty(),
        });
        result
    }
    pub fn integer_compare(
        &mut self,
        width: Width,
        condition: u8,
        left: VReg,
        right: VReg,
    ) -> VReg {
        let result = self.value();
        self.nodes.push(Node {
            operation: Operation::IntegerCompare {
                width,
                condition,
                immediate: None,
            },
            operands: vec![
                Operand::reg_use(left),
                Operand::reg_use(right),
                Operand::reg_def(result),
            ],
            clobbers: PRegSet::empty(),
        });
        result
    }
    pub fn thumb_condition(&mut self, condition: u8, flags: VReg, it: VReg) -> VReg {
        let result = self.value();
        self.nodes.push(Node {
            operation: Operation::ThumbCondition(condition),
            operands: vec![
                Operand::reg_use(flags),
                Operand::reg_use(it),
                Operand::reg_reuse_def(result, 0),
            ],
            clobbers: [regalloc2::PReg::new(10, RegClass::Int)]
                .into_iter()
                .collect(),
        });
        result
    }
    pub fn shift_a32(&mut self, kind: u8, value: VReg, amount: VReg, carry: VReg) -> VReg {
        let result = self.value();
        let register = |index| regalloc2::PReg::new(index, RegClass::Int);
        self.nodes.push(Node {
            operation: Operation::ShiftA32(kind),
            operands: vec![
                Operand::reg_fixed_use(value, register(8)),
                Operand::reg_fixed_use(amount, register(1)),
                Operand::reg_fixed_use(carry, register(9)),
                Operand::reg_fixed_def(result, register(8)),
            ],
            clobbers: [register(1), register(9), register(10)]
                .into_iter()
                .collect(),
        });
        result
    }
    pub fn arithmetic_flags(
        &mut self,
        operation: Binary,
        width: Width,
        left: VReg,
        right: VReg,
    ) -> VReg {
        let result = self.value();
        self.nodes.push(Node {
            operation: Operation::ArithmeticFlags { operation, width },
            operands: vec![
                Operand::reg_use(left),
                Operand::reg_use_at_end(right),
                Operand::reg_fixed_def(result, regalloc2::PReg::new(2, RegClass::Int)),
            ],
            clobbers: [8, 9, 10]
                .into_iter()
                .map(|r| regalloc2::PReg::new(r, RegClass::Int))
                .collect(),
        });
        result
    }
    pub fn select(&mut self, condition: VReg, taken: VReg, other: VReg) -> VReg {
        let result = self.value();
        self.nodes.push(Node {
            operation: Operation::Select,
            operands: vec![
                Operand::reg_use(condition),
                Operand::reg_use(taken),
                Operand::reg_use(other),
                Operand::reg_reuse_def(result, 2),
            ],
            clobbers: PRegSet::empty(),
        });
        result
    }
    pub fn store(&mut self, offset: i32, value: VReg, context: VReg) {
        self.nodes.push(Node {
            operation: Operation::Store(offset),
            operands: vec![Operand::reg_use(context), Operand::reg_use(value)],
            clobbers: PRegSet::empty(),
        });
    }
}

/// Scratch written by the call-free inline instruction templates. These do
/// not inherit a host caller mask: no host call occurs at an Inline node.
pub(super) fn inline_integer_clobbers(instruction: Instruction) -> u16 {
    use crate::a64::simd::SimdInstruction;
    use crate::a64::{
        BitfieldOperation, Branch, FpInstruction, MoveOperation, ReverseOperation, ScalarOperation,
    };
    const AX: u16 = 1;
    const CX: u16 = 1 << 1;
    const R8: u16 = 1 << 8;
    const R9: u16 = 1 << 9;
    const R10: u16 = 1 << 10;
    let condition = |c: u8| R8 | if c >> 1 == 6 { R9 } else { 0 };
    match instruction {
        Instruction::AddSub(_) => AX,
        Instruction::Tls(value) => {
            if value.destination == 31 {
                0
            } else {
                AX
            }
        }
        Instruction::Simd(value) => match value {
            SimdInstruction::Duplicate { .. } | SimdInstruction::Insert { .. } => AX,
            SimdInstruction::ToGeneral { destination, .. } if destination != 31 => AX,
            _ => 0,
        },
        Instruction::Move(value) => {
            if value.destination() == 31 {
                0
            } else {
                AX | if value.operation() == MoveOperation::Keep {
                    R10
                } else {
                    0
                }
            }
        }
        Instruction::Integer(_) => AX | R8,
        Instruction::Fp(value) => match value {
            FpInstruction::ToInteger {
                destination: 31, ..
            } => 0,
            FpInstruction::System {
                register: 31,
                write: false,
                ..
            } => 0,
            FpInstruction::System {
                status: false,
                write: true,
                ..
            } => R8 | R10,
            FpInstruction::System {
                status: true,
                write: true,
                ..
            } => R10,
            _ => AX,
        },
        Instruction::Branch(branch) => {
            AX | match branch {
                Branch::Direct { link, .. } | Branch::Register { link, .. } => {
                    if link {
                        R10
                    } else {
                        0
                    }
                }
                Branch::Conditional { condition: c, .. } => condition(c) | R10,
                _ => R8 | R10,
            }
        }
        Instruction::Scalar(value) => {
            AX | match value.operation() {
                ScalarOperation::Multiply { .. } | ScalarOperation::Crc { .. } => R8 | R9,
                ScalarOperation::MultiplyHigh { .. } => R8 | R10,
                ScalarOperation::Divide { signed } => R8 | R10 | if signed { R9 } else { 0 },
                ScalarOperation::Shift(_) => R8 | CX,
                ScalarOperation::Bitfield {
                    kind: BitfieldOperation::Insert,
                    ..
                } => R8 | R9,
                ScalarOperation::Extract(_)
                | ScalarOperation::Count { .. }
                | ScalarOperation::GenericCode => R8,
                ScalarOperation::Reverse(kind) => {
                    if matches!(
                        kind,
                        ReverseOperation::DoublewordBytes | ReverseOperation::WordBytes
                    ) {
                        0
                    } else {
                        R8 | R9
                    }
                }
                ScalarOperation::Select { condition: c, .. } => condition(c) | CX,
                ScalarOperation::Compare { condition: c, .. } => condition(c),
                _ => 0,
            }
        }
    }
}
pub(super) fn inline_vector_clobbers(instruction: Instruction) -> u16 {
    use crate::a64::simd::{Logical, SimdInstruction};
    match instruction {
        Instruction::Simd(SimdInstruction::Duplicate { .. }) => 1,
        Instruction::Simd(SimdInstruction::Arithmetic { .. }) => 3,
        Instruction::Simd(SimdInstruction::Logical { operation, .. }) => match operation {
            Logical::Not => 9,
            Logical::Orn => 11,
            Logical::Bsl | Logical::Bit | Logical::Bif => 7,
            _ => 3,
        },
        _ => 0,
    }
}

pub(super) fn condition_uses_scratch(condition: u8) -> bool {
    matches!(condition >> 1, 5 | 6)
}
