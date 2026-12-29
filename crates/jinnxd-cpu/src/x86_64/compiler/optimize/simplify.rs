use super::super::ir::{Binary, Operation};
use crate::a64::Width;
use regalloc2::{Operand, OperandKind, PRegSet, RegClass, VReg};

pub struct Simplifier {
    aliases: Vec<VReg>,
    constants: Vec<Option<u64>>,
    bits: Vec<u8>,
}
impl Simplifier {
    pub fn new(values: usize) -> Self {
        Self {
            aliases: (0..values)
                .map(|index| VReg::new(index, RegClass::Int))
                .collect(),
            constants: vec![None; values],
            bits: vec![64; values],
        }
    }
    pub fn value(&self, mut value: VReg) -> VReg {
        if value.class() != RegClass::Int {
            return value;
        }
        while self.aliases[value.vreg()] != value {
            value = self.aliases[value.vreg()];
        }
        value
    }
    pub fn uses(&self, operands: &mut [Operand]) {
        for operand in operands {
            if operand.kind() == OperandKind::Use {
                *operand = Operand::new(
                    self.value(operand.vreg()),
                    operand.constraint(),
                    operand.kind(),
                    operand.pos(),
                );
            }
        }
    }
    pub fn operation(
        &mut self,
        operation: &mut Operation,
        operands: &mut Vec<Operand>,
        clobbers: &mut PRegSet,
    ) {
        self.uses(operands);
        let Some(destination) = operands
            .iter()
            .find(|operand| operand.kind() == OperandKind::Def)
            .map(|operand| operand.vreg())
        else {
            return;
        };
        let input = |index: usize| operands[index].vreg();
        let constant = |index: usize| self.constants[input(index).vreg()];
        let mask = if matches!(
            operation,
            Operation::Binary {
                width: Width::W32,
                ..
            } | Operation::Shift {
                width: Width::W32,
                ..
            }
        ) {
            u64::from(u32::MAX)
        } else {
            u64::MAX
        };
        let mut literal = None;
        let mut replacement = None;
        match *operation {
            Operation::Binary {
                operation,
                flags: false,
                ..
            } => {
                let left = constant(0).map(|value| value & mask);
                let right = constant(1).map(|value| value & mask);
                replacement = match operation {
                    Binary::Add | Binary::Or | Binary::Xor if left == Some(0) => Some(input(1)),
                    Binary::Add | Binary::Subtract | Binary::Or | Binary::Xor
                        if right == Some(0) =>
                    {
                        Some(input(0))
                    }
                    Binary::And if left == Some(mask) => Some(input(1)),
                    Binary::And if right == Some(mask) => Some(input(0)),
                    Binary::And | Binary::Or if input(0) == input(1) => Some(input(0)),
                    _ => None,
                };
                if matches!(operation, Binary::And) && (left == Some(0) || right == Some(0))
                    || matches!(operation, Binary::Subtract | Binary::Xor) && input(0) == input(1)
                {
                    literal = Some(0);
                } else if matches!(operation, Binary::Or)
                    && (left == Some(mask) || right == Some(mask))
                {
                    literal = Some(mask);
                }
            }
            Operation::Shift { amount: 0, .. } => replacement = Some(input(0)),
            Operation::Extend { bits, signed, .. }
                if self.bits[input(0).vreg()] <= bits.saturating_sub(u8::from(signed)) =>
            {
                replacement = Some(input(0))
            }
            Operation::Select => {
                replacement = match constant(0) {
                    Some(value) => Some(input(if value == 0 { 2 } else { 1 })),
                    None if input(1) == input(2) => Some(input(1)),
                    _ => None,
                };
            }
            _ => {}
        }
        if let Some(value) = literal {
            *operation = Operation::Constant(value);
            *operands = vec![Operand::reg_def(destination)];
            *clobbers = PRegSet::empty();
        } else if let Some(source) = replacement {
            if mask == u64::from(u32::MAX) && self.bits[source.vreg()] > 32 {
                // A W32 identity still clears the upper backing bits.
                *operation = Operation::Extend {
                    width: Width::X64,
                    bits: 32,
                    signed: false,
                };
                *operands = vec![Operand::reg_use(source), Operand::reg_def(destination)];
                *clobbers = PRegSet::empty();
            } else {
                self.aliases[destination.vreg()] = source;
                self.constants[destination.vreg()] = self.constants[source.vreg()];
                self.bits[destination.vreg()] = self.bits[source.vreg()];
                return;
            }
        }
        let input = |index: usize| operands[index].vreg();
        let bits = match *operation {
            Operation::GuestAccess {
                bytes: bytes @ (1 | 2 | 4),
                write: false,
                vector: false,
                ..
            } => bytes * 8,
            Operation::IntegerCompare { .. } => 1,
            Operation::Constant(value) => {
                self.constants[destination.vreg()] = Some(value);
                (64 - value.leading_zeros()) as u8
            }
            Operation::Crc32(_)
            | Operation::CrcCall { .. }
            | Operation::VectorExtract32 { .. }
            | Operation::Multiply(Width::W32)
            | Operation::ByteSwap(Width::W32)
            | Operation::Divide {
                width: Width::W32, ..
            }
            | Operation::VariableShift {
                width: Width::W32, ..
            }
            | Operation::Carry {
                width: Width::W32, ..
            }
            | Operation::Extend {
                width: Width::W32, ..
            }
            | Operation::Load32(_)
            | Operation::Binary {
                width: Width::W32, ..
            }
            | Operation::Shift {
                width: Width::W32, ..
            } => 32,
            Operation::LeadingZeros(_) => 7,
            Operation::Load8(_) | Operation::AdvanceIt => 8,
            Operation::Condition(_) | Operation::ThumbCondition(_) => 1,
            Operation::ArithmeticFlags { .. } => 25,
            Operation::ShiftA32(_) => 33,
            Operation::Extend {
                bits,
                signed: false,
                ..
            } => bits.min(self.bits[input(0).vreg()]),
            Operation::Select => self.bits[input(1).vreg()].max(self.bits[input(2).vreg()]),
            Operation::Binary {
                operation: Binary::And,
                ..
            } => self.bits[input(0).vreg()].min(self.bits[input(1).vreg()]),
            Operation::Binary {
                operation: Binary::Or | Binary::Xor,
                ..
            } => self.bits[input(0).vreg()].max(self.bits[input(1).vreg()]),
            _ => 64,
        };
        self.bits[destination.vreg()] = bits;
    }
}
