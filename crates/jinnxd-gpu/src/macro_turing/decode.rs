//! Decoding of MME64 instruction groups, with the field layout of NVIDIA's
//! MME64 notes, and the operand rules a group must follow.
//!
//! The notes define the fields but no rules. A group that breaks a rule of
//! the documented programs (Mesa's macro builder, which its hardware tests
//! run, and the simulator's checks) fails: the documents do not say what
//! the hardware does with it.
use crate::macro_engine::MacroError;

/// General registers R0 to R23.
pub(super) const REGISTERS: usize = 24;
/// `JAL`'s immediate bit 15, which every documented `JAL` sets; its meaning
/// is unknown.
const JUMP_FLAG: u16 = 0x8000;
/// A branch immediate: the expected condition in bit 15 and a 13-bit signed
/// group offset. Bit 14 of a taken branch cancels the end flag of its
/// group, so that a loop's back edge can share a group with the end of the
/// program; bit 13 is ignored. Mesa's simulator ignores both bits and its
/// builder sets neither; Mario Kart World's branches set bit 14.
const BRANCH_EXPECTED: u16 = 0x8000;
const BRANCH_CANCELS_END: u16 = 0x4000;
/// `MERGE`'s destination position field is six bits; positions from 32 on
/// leave the field outside the result.
const MERGE_POSITION_LIMIT: u16 = 32;

/// An operand source or destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Register {
    General(u8),
    Zero,
    Immediate,
    ImmediatePair,
    Immediate32,
    Load0,
    Load1,
}

impl Register {
    fn decode(bits: u32, group: u32) -> Result<Self, MacroError> {
        Ok(match bits {
            0..=23 => Self::General(bits as u8),
            24 => Self::Zero,
            25 => Self::Immediate,
            26 => Self::ImmediatePair,
            27 => Self::Immediate32,
            28 => Self::Load0,
            29 => Self::Load1,
            _ => return Err(MacroError::InvalidInstruction(group)),
        })
    }
}

/// The 32 ALU operations, in encoding order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Operation {
    Add,
    AddCarry,
    Subtract,
    SubtractBorrow,
    Multiply,
    MultiplyHigh,
    MultiplyUnsigned,
    Extended,
    CountLeadingZeros,
    ShiftLeft,
    ShiftRight,
    ShiftRightArithmetic,
    And,
    Nand,
    Or,
    Xor,
    Merge,
    SetLess,
    SetLessUnsigned,
    SetLessEqual,
    SetLessEqualUnsigned,
    SetEqual,
    State,
    Loop,
    JumpAndLink,
    BranchLess,
    BranchLessUnsigned,
    BranchLessEqual,
    BranchLessEqualUnsigned,
    BranchEqual,
    DataRead,
    DataWrite,
}

impl Operation {
    const ALL: [Self; 32] = [
        Self::Add,
        Self::AddCarry,
        Self::Subtract,
        Self::SubtractBorrow,
        Self::Multiply,
        Self::MultiplyHigh,
        Self::MultiplyUnsigned,
        Self::Extended,
        Self::CountLeadingZeros,
        Self::ShiftLeft,
        Self::ShiftRight,
        Self::ShiftRightArithmetic,
        Self::And,
        Self::Nand,
        Self::Or,
        Self::Xor,
        Self::Merge,
        Self::SetLess,
        Self::SetLessUnsigned,
        Self::SetLessEqual,
        Self::SetLessEqualUnsigned,
        Self::SetEqual,
        Self::State,
        Self::Loop,
        Self::JumpAndLink,
        Self::BranchLess,
        Self::BranchLessUnsigned,
        Self::BranchLessEqual,
        Self::BranchLessEqualUnsigned,
        Self::BranchEqual,
        Self::DataRead,
        Self::DataWrite,
    ];

    /// Whether the operation is a conditional branch.
    pub(super) fn is_branch(self) -> bool {
        matches!(
            self,
            Self::BranchLess
                | Self::BranchLessUnsigned
                | Self::BranchLessEqual
                | Self::BranchLessEqualUnsigned
                | Self::BranchEqual
        )
    }

    /// Whether the operation can choose the next group.
    pub(super) fn is_control_flow(self) -> bool {
        matches!(self, Self::Loop | Self::JumpAndLink) || self.is_branch()
    }
}

#[derive(Clone, Copy)]
pub(super) struct Alu {
    pub(super) operation: Operation,
    pub(super) destination: Register,
    pub(super) sources: [Register; 2],
}

/// An output's value: an ALU result, a loaded parameter or an immediate.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputValue {
    None,
    Alu(usize),
    Load(usize),
    Immediate(usize),
    ImmediateHigh(usize),
    Immediate32,
}

impl OutputValue {
    fn decode(bits: u32, group: u32) -> Result<Self, MacroError> {
        Ok(match bits {
            0 => Self::None,
            1 | 2 => Self::Alu(bits as usize - 1),
            3 | 4 => Self::Load(bits as usize - 3),
            5 | 6 => Self::Immediate(bits as usize - 5),
            8 | 9 => Self::ImmediateHigh(bits as usize - 8),
            10 => Self::Immediate32,
            _ => return Err(MacroError::InvalidInstruction(group)),
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Output {
    pub(super) method: OutputValue,
    pub(super) emit: OutputValue,
}

/// One decoded instruction group.
#[derive(Clone, Copy)]
pub(super) struct Group {
    /// The group's first word, which errors name.
    pub(super) word: u32,
    pub(super) end_next: bool,
    /// The predicate's four letters as enable masks: bit `i` enables ALU 0,
    /// ALU 1, output 0 and output 1 when the predicate register is zero
    /// (`when_zero`) or not (`when_nonzero`).
    pub(super) when_zero: u8,
    pub(super) when_nonzero: u8,
    /// The predicate register, which a mode other than UUUU tests.
    pub(super) predicate: Register,
    /// Whether the mode is other than UUUU.
    pub(super) conditional: bool,
    pub(super) immediates: [u16; 2],
    pub(super) alus: [Alu; 2],
    pub(super) outputs: [Output; 2],
    /// Whether the group pops a parameter into LOAD0 and LOAD1.
    pub(super) loads: [bool; 2],
}

/// For each predicate mode, the letters for ALU 0, ALU 1, output 0 and
/// output 1: U runs unconditionally, T when the predicate register is
/// zero, F when it is not. Mario Kart World's fill macro writes its odd
/// last word under FFFF on the count's low bit, which fixes the sense.
const PREDICATE_MODES: [&[u8; 4]; 16] = [
    b"UUUU", b"TTTT", b"FFFF", b"TTUU", b"FFUU", b"TFUU", b"TUUU", b"FUUU", b"UUTT", b"UUTF",
    b"UUTU", b"UUFT", b"UUFF", b"UUFU", b"UUUT", b"UUUF",
];

impl Group {
    pub(super) fn decode(words: [u32; 3]) -> Result<Self, MacroError> {
        let bits = u128::from(words[0]) << 64 | u128::from(words[1]) << 32 | u128::from(words[2]);
        let field = |low: u32, width: u32| ((bits >> low) as u32) & ((1 << width) - 1);
        let word = words[0];
        let alu = |base: u32| -> Result<Alu, MacroError> {
            Ok(Alu {
                operation: Operation::ALL[field(base, 5) as usize],
                destination: Register::decode(field(base + 5, 5), word)?,
                sources: [
                    Register::decode(field(base + 10, 5), word)?,
                    Register::decode(field(base + 15, 5), word)?,
                ],
            })
        };
        let output = |base: u32| -> Result<Output, MacroError> {
            Ok(Output {
                method: OutputValue::decode(field(base, 3), word)?,
                emit: OutputValue::decode(field(base + 3, 4), word)?,
            })
        };
        let mode_index = field(1, 4) as usize;
        let mode = PREDICATE_MODES[mode_index];
        let mask = |letters: &[u8]| {
            (0..4)
                .filter(|&index| mode[index] == b'U' || letters.contains(&mode[index]))
                .fold(0, |mask, index| mask | 1 << index)
        };
        let predicate = Register::decode(field(5, 5), word)?;
        let mut group = Self {
            word,
            end_next: field(0, 1) != 0,
            when_zero: mask(b"T"),
            when_nonzero: mask(b"F"),
            predicate,
            conditional: mode_index != 0,
            immediates: [field(30, 16) as u16, field(66, 16) as u16],
            alus: [alu(10)?, alu(46)?],
            outputs: [output(82)?, output(89)?],
            loads: [false; 2],
        };
        group.loads = [
            group.reads(Register::Load0, OutputValue::Load(0)),
            group.reads(Register::Load1, OutputValue::Load(1)),
        ];
        group.validate()?;
        Ok(group)
    }

    fn reads(&self, register: Register, output: OutputValue) -> bool {
        self.predicate == register
            || self.alus.iter().any(|alu| alu.sources.contains(&register))
            || self
                .outputs
                .iter()
                .any(|out| out.method == output || out.emit == output)
    }

    /// Checks the rules of the documented programs.
    fn validate(&self) -> Result<(), MacroError> {
        let invalid = MacroError::InvalidInstruction(self.word);
        // The simulator reads LOAD1 only after LOAD0; the immediates are
        // ALU operands, which a predicate is not.
        let follows = !self.loads[1] || self.loads[0];
        let predicate = !self.conditional
            || !matches!(
                self.predicate,
                Register::Immediate | Register::ImmediatePair
            );
        // The documented programs never put STATE in both ALUs.
        let states = self
            .alus
            .iter()
            .filter(|alu| alu.operation == Operation::State)
            .count();
        let alus = (0..2).all(|index| self.alu_follows_rules(index));
        if follows && predicate && states < 2 && alus {
            Ok(())
        } else {
            Err(invalid)
        }
    }

    /// The operand rules of ALU `index`. A carry, borrow or high product
    /// is read in ALU 1 from the operation ALU 0 runs in the same group;
    /// control flow runs in ALU 0; and the operations whose immediate or
    /// destination is implicit take ZERO for the operand they ignore.
    fn alu_follows_rules(&self, index: usize) -> bool {
        let alu = self.alus[index];
        let first = self.alus[0].operation;
        let immediate = self.immediates[index];
        let zero_destination = alu.destination == Register::Zero;
        let zero_sources = alu.sources == [Register::Zero; 2];
        if alu.operation.is_control_flow() && index != 0 {
            return false;
        }
        match alu.operation {
            Operation::AddCarry => index == 1 && first == Operation::Add,
            Operation::SubtractBorrow => index == 1 && first == Operation::Subtract,
            Operation::MultiplyHigh => {
                index == 1
                    && matches!(first, Operation::Multiply | Operation::MultiplyUnsigned)
                    && zero_sources
            }
            Operation::Merge => immediate >> 10 < MERGE_POSITION_LIMIT,
            Operation::Loop => {
                zero_destination && alu.sources[1] == Register::Zero && immediate >= 2
            }
            Operation::JumpAndLink => {
                zero_destination && zero_sources && immediate & JUMP_FLAG != 0
            }
            Operation::BranchLess
            | Operation::BranchLessUnsigned
            | Operation::BranchLessEqual
            | Operation::BranchLessEqualUnsigned
            | Operation::BranchEqual => zero_destination,
            Operation::DataRead => alu.sources[1] == Register::Zero,
            Operation::DataWrite => zero_destination,
            _ => true,
        }
    }
}

/// A branch's fields: the condition that takes it, the group offset and
/// whether taking it cancels the group's end flag.
pub(super) struct Branch {
    pub(super) expected: bool,
    pub(super) offset: i32,
    pub(super) cancels_end: bool,
}

/// The fields of a branch immediate.
pub(super) fn branch(immediate: u16) -> Branch {
    Branch {
        expected: immediate & BRANCH_EXPECTED != 0,
        offset: i32::from((immediate << 3) as i16) >> 3,
        cancels_end: immediate & BRANCH_CANCELS_END != 0,
    }
}

/// `JAL`'s group offset: the immediate's low 15 bits.
pub(super) fn jump(immediate: u16) -> i32 {
    i32::from(immediate & !JUMP_FLAG)
}
