//! Cheat instruction text: words of eight hexadecimal digits, read as nybbles.

use std::fmt;

/// Why a cheat failed to compile; `Display` gives the logged text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CompileError {
    /// A malformed cheat; the message is logged as it is.
    Cheat(String),
    /// An instruction too short for its fields.
    ShortInstruction,
    /// A loop end with no open block.
    UnmatchedLoopEnd,
    /// A character that is not a hexadecimal digit.
    InvalidHexDigit(String),
}

impl CompileError {
    pub(crate) fn cheat(message: impl Into<String>) -> Self {
        Self::Cheat(message.into())
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cheat(message) => f.write_str(message),
            Self::ShortInstruction => f.write_str("Instruction is too short for its fields"),
            Self::UnmatchedLoopEnd => f.write_str("Loop end has no matching open block"),
            Self::InvalidHexDigit(input) => {
                write!(f, "Invalid hexadecimal digit '{input}'")
            }
        }
    }
}

/// The Atmosphere opcodes. `Display` gives the opcode name, or the number for
/// an undefined value, as compile errors print them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CodeType {
    StoreConstantToAddress,
    BeginMemoryConditionalBlock,
    EndConditionalBlock,
    StartEndLoop,
    LoadRegisterWithContant,
    LoadRegisterWithMemory,
    StoreConstantToMemory,
    LegacyArithmetic,
    BeginKeypressConditionalBlock,
    Arithmetic,
    StoreRegisterToMemory,
    BeginRegisterConditionalBlock,
    SaveOrRestoreRegister,
    SaveOrRestoreRegisterWithMask,
    ReadOrWriteStaticRegister,
    PauseProcess,
    ResumeProcess,
    DebugLog,
    Undefined(u32),
}

impl CodeType {
    fn from_value(value: u32) -> Self {
        match value {
            0x0 => Self::StoreConstantToAddress,
            0x1 => Self::BeginMemoryConditionalBlock,
            0x2 => Self::EndConditionalBlock,
            0x3 => Self::StartEndLoop,
            0x4 => Self::LoadRegisterWithContant,
            0x5 => Self::LoadRegisterWithMemory,
            0x6 => Self::StoreConstantToMemory,
            0x7 => Self::LegacyArithmetic,
            0x8 => Self::BeginKeypressConditionalBlock,
            0x9 => Self::Arithmetic,
            0xA => Self::StoreRegisterToMemory,
            0xC0 => Self::BeginRegisterConditionalBlock,
            0xC1 => Self::SaveOrRestoreRegister,
            0xC2 => Self::SaveOrRestoreRegisterWithMask,
            0xC3 => Self::ReadOrWriteStaticRegister,
            0xFF0 => Self::PauseProcess,
            0xFF1 => Self::ResumeProcess,
            0xFFF => Self::DebugLog,
            other => Self::Undefined(other),
        }
    }
}

impl fmt::Display for CodeType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Undefined(value) => write!(f, "{value}"),
            known => write!(f, "{known:?}"),
        }
    }
}

/// One instruction as nybbles, eight per word; never empty.
#[derive(Clone, Debug)]
pub(crate) struct Instruction(Vec<u8>);

const WORD_NYBBLES: usize = 8;

impl Instruction {
    /// Splits `raw` at Unicode white space into words of exactly eight UTF-16
    /// code units, each a hexadecimal digit.
    pub(crate) fn parse(raw: &str) -> Result<Self, CompileError> {
        let words: Vec<&str> = raw
            .split(char::is_whitespace)
            .filter(|word| !word.is_empty())
            .collect();
        if words.is_empty() {
            return Err(CompileError::cheat("Empty instruction in Atmosphere cheat"));
        }
        let mut nybbles = Vec::with_capacity(words.len() * WORD_NYBBLES);
        for word in words {
            let units: Vec<u16> = word.encode_utf16().collect();
            if units.len() != WORD_NYBBLES {
                return Err(CompileError::cheat(format!(
                    "Invalid word length for {word} in Atmosphere cheat"
                )));
            }
            for unit in units {
                let digit = char::from_u32(u32::from(unit)).and_then(|c| c.to_digit(16));
                match digit {
                    Some(digit) => nybbles.push(digit as u8),
                    None => {
                        return Err(CompileError::InvalidHexDigit(String::from_utf16_lossy(&[
                            unit,
                        ])));
                    }
                }
            }
        }
        Ok(Self(nybbles))
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn nybble(&self, index: usize) -> Result<u8, CompileError> {
        self.0
            .get(index)
            .copied()
            .ok_or(CompileError::ShortInstruction)
    }

    /// `count` nybbles from `index`, most significant first.
    pub(crate) fn immediate(&self, index: usize, count: usize) -> Result<u64, CompileError> {
        (index..index + count).try_fold(0u64, |value, i| {
            Ok((value << 4) | u64::from(self.nybble(i)?))
        })
    }

    /// The opcode: one nybble, two from 0xC, three from 0xFF.
    pub(crate) fn code_type(&self) -> CodeType {
        // A parsed instruction has at least one word, so these nybbles exist.
        let nybble = |index: usize| u32::from(self.0[index]);
        let mut value = nybble(0);
        if value >= 0xC {
            let extension = nybble(1);
            value = (value << 4) | extension;
            if extension == 0xF {
                value = (value << 4) | nybble(2);
            }
        }
        CodeType::from_value(value)
    }
}
