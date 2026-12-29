//! A compiled cheat and its virtual machine.
//!
//! A cheat is a flat operation list with jumps, executed without recursion.
//! Values are `u64` masked to the operation width, so arithmetic is unsigned
//! and wraps at every width.

use crate::LOG_TARGET;
use crate::instruction::CompileError;
use crate::process::{ExecError, ProcessAccess};

/// Operand width of an operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Width {
    W1,
    W2,
    W4,
    W8,
}

impl Width {
    /// Only 1, 2, 4 and 8 bytes are valid.
    pub(crate) fn new(width: u8) -> Result<Self, CompileError> {
        match width {
            1 => Ok(Self::W1),
            2 => Ok(Self::W2),
            4 => Ok(Self::W4),
            8 => Ok(Self::W8),
            _ => Err(CompileError::cheat(format!(
                "Invalid instruction width {width} in Atmosphere cheat"
            ))),
        }
    }

    pub(crate) fn bytes(self) -> usize {
        match self {
            Self::W1 => 1,
            Self::W2 => 2,
            Self::W4 => 4,
            Self::W8 => 8,
        }
    }

    fn mask(self) -> u64 {
        u64::MAX >> (64 - 8 * self.bytes())
    }

    /// The operand type name that a shift error prints.
    pub(crate) fn type_name(self) -> &'static str {
        match self {
            Self::W1 => "byte",
            Self::W2 => "ushort",
            Self::W4 => "uint",
            Self::W8 => "ulong",
        }
    }
}

/// Index of a register or temporary value in the program's value table.
pub(crate) type Slot = usize;

/// Where a memory operand's address comes from.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Address {
    Constant(u64),
    Slot(Slot),
}

/// A value read by an operation.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Operand {
    Constant(u64),
    Slot(Slot),
    Memory(Address),
}

/// A value written by an operation.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Destination {
    Slot(Slot),
    Memory(Address),
}

impl From<Destination> for Operand {
    fn from(destination: Destination) -> Self {
        match destination {
            Destination::Slot(slot) => Self::Slot(slot),
            Destination::Memory(address) => Self::Memory(address),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BinaryOp {
    Add,
    Sub,
    Mul,
    Lsh,
    Rsh,
    And,
    Or,
    Xor,
}

/// Every comparison is unsigned at the operation width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Comparison {
    Greater,
    GreaterOrEqual,
    Less,
    LessOrEqual,
    Equal,
    NotEqual,
}

impl Comparison {
    pub(crate) fn new(value: u8) -> Result<Self, CompileError> {
        Ok(match value {
            1 => Self::Greater,
            2 => Self::GreaterOrEqual,
            3 => Self::Less,
            4 => Self::LessOrEqual,
            5 => Self::Equal,
            6 => Self::NotEqual,
            _ => {
                return Err(CompileError::cheat(format!(
                    "Invalid comparison {value} in Atmosphere cheat"
                )));
            }
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Condition {
    Compare {
        comparison: Comparison,
        width: Width,
        lhs: Operand,
        rhs: Operand,
    },
    /// Every button of the mask is pressed.
    Keys(i64),
}

#[derive(Clone, Debug)]
pub(crate) enum Op {
    Mov {
        width: Width,
        destination: Destination,
        source: Operand,
    },
    Binary {
        op: BinaryOp,
        width: Width,
        destination: Destination,
        lhs: Operand,
        rhs: Operand,
    },
    Not {
        width: Width,
        destination: Destination,
        source: Operand,
    },
    Log {
        width: Width,
        id: u8,
        source: Operand,
    },
    ProcessControl {
        pause: bool,
    },
    /// Runs `prelude` (the address sums the condition's operands use), then
    /// continues at the next operation if `condition` holds, else at
    /// `otherwise`.
    If {
        prelude: Vec<Op>,
        condition: Condition,
        otherwise: usize,
    },
    Jump(usize),
    /// Sets `register` to each iteration index before the body, from a counter
    /// the body cannot change; `exit` follows `LoopEnd`.
    LoopStart {
        counter: usize,
        register: Slot,
        count: u64,
        exit: usize,
    },
    LoopEnd {
        counter: usize,
        register: Slot,
        count: u64,
        body: usize,
    },
}

/// A compiled cheat with its registers.
#[derive(Debug)]
pub(crate) struct AtmosphereProgram {
    code: Vec<Op>,
    /// Registers zeroed at the start of every run, in first-use order.
    zeroed: Vec<Slot>,
    state: State,
}

#[derive(Debug)]
struct State {
    values: Vec<u64>,
    /// Register names for the debug log; `None` for temporary values.
    aliases: Vec<Option<String>>,
    counters: Vec<u64>,
}

impl AtmosphereProgram {
    pub(crate) fn new(
        code: Vec<Op>,
        zeroed: Vec<Slot>,
        aliases: Vec<Option<String>>,
        loops: usize,
    ) -> Self {
        let state = State {
            values: vec![0; aliases.len()],
            aliases,
            counters: vec![0; loops],
        };
        Self {
            code,
            zeroed,
            state,
        }
    }

    /// One run; an error leaves earlier writes and register values in place.
    pub(crate) fn execute(
        &mut self,
        process: &ProcessAccess,
        pressed_keys: i64,
    ) -> Result<(), ExecError> {
        let Self {
            code,
            zeroed,
            state,
        } = self;
        for &slot in zeroed.iter() {
            state.set(Destination::Slot(slot), Width::W8, 0, process)?;
        }
        let mut pc = 0;
        while let Some(op) = code.get(pc) {
            pc = match op {
                Op::If {
                    prelude,
                    condition,
                    otherwise,
                } => {
                    for op in prelude {
                        state.run(op, process)?;
                    }
                    if state.evaluate(condition, pressed_keys, process)? {
                        pc + 1
                    } else {
                        *otherwise
                    }
                }
                Op::Jump(target) => *target,
                Op::LoopStart {
                    counter,
                    register,
                    count,
                    exit,
                } => {
                    state.counters[*counter] = 0;
                    if *count == 0 {
                        *exit
                    } else {
                        state.set(Destination::Slot(*register), Width::W8, 0, process)?;
                        pc + 1
                    }
                }
                Op::LoopEnd {
                    counter,
                    register,
                    count,
                    body,
                } => {
                    let index = state.counters[*counter] + 1;
                    state.counters[*counter] = index;
                    if index < *count {
                        state.set(Destination::Slot(*register), Width::W8, index, process)?;
                        *body
                    } else {
                        pc + 1
                    }
                }
                op => {
                    state.run(op, process)?;
                    pc + 1
                }
            };
        }
        Ok(())
    }
}

impl State {
    fn address(&self, address: Address) -> u64 {
        match address {
            Address::Constant(value) => value,
            Address::Slot(slot) => self.values[slot],
        }
    }

    fn get(
        &self,
        operand: Operand,
        width: Width,
        process: &ProcessAccess,
    ) -> Result<u64, ExecError> {
        match operand {
            Operand::Constant(value) => Ok(value & width.mask()),
            Operand::Slot(slot) => Ok(self.values[slot] & width.mask()),
            Operand::Memory(address) => process.read(self.address(address), width),
        }
    }

    /// Stores a value already masked to `width`; named registers and memory
    /// writes are logged at debug level.
    fn set(
        &mut self,
        destination: Destination,
        width: Width,
        value: u64,
        process: &ProcessAccess,
    ) -> Result<(), ExecError> {
        match destination {
            Destination::Slot(slot) => {
                if let Some(alias) = &self.aliases[slot] {
                    log::debug!(target: LOG_TARGET, "Set: {alias}: {value}");
                }
                self.values[slot] = value;
                Ok(())
            }
            Destination::Memory(address) => {
                let address = self.address(address);
                log::debug!(target: LOG_TARGET, "Set: 0x{address:016X}@{}: {value:X}", width.bytes());
                process.write(address, width, value)
            }
        }
    }

    /// Operations without control flow.
    fn run(&mut self, op: &Op, process: &ProcessAccess) -> Result<(), ExecError> {
        match *op {
            Op::Mov {
                width,
                destination,
                source,
            } => {
                let value = self.get(source, width, process)?;
                self.set(destination, width, value, process)
            }
            Op::Binary {
                op,
                width,
                destination,
                lhs,
                rhs,
            } => {
                let lhs = self.get(lhs, width, process)?;
                let rhs = self.get(rhs, width, process)?;
                let value = binary(op, width, lhs, rhs)?;
                self.set(destination, width, value, process)
            }
            Op::Not {
                width,
                destination,
                source,
            } => {
                let value = !self.get(source, width, process)? & width.mask();
                self.set(destination, width, value, process)
            }
            Op::Log { width, id, source } => {
                let value = self.get(source, width, process)?;
                log::debug!(target: LOG_TARGET, "Execute: Tamper debug log id={id} value={value:X}");
                Ok(())
            }
            Op::ProcessControl { pause } => {
                if pause {
                    process.process().pause_process();
                } else {
                    process.process().resume_process();
                }
                Ok(())
            }
            Op::If { .. } | Op::Jump(_) | Op::LoopStart { .. } | Op::LoopEnd { .. } => Ok(()),
        }
    }

    fn evaluate(
        &self,
        condition: &Condition,
        pressed_keys: i64,
        process: &ProcessAccess,
    ) -> Result<bool, ExecError> {
        Ok(match *condition {
            Condition::Compare {
                comparison,
                width,
                lhs,
                rhs,
            } => {
                let lhs = self.get(lhs, width, process)?;
                let rhs = self.get(rhs, width, process)?;
                match comparison {
                    Comparison::Greater => lhs > rhs,
                    Comparison::GreaterOrEqual => lhs >= rhs,
                    Comparison::Less => lhs < rhs,
                    Comparison::LessOrEqual => lhs <= rhs,
                    Comparison::Equal => lhs == rhs,
                    Comparison::NotEqual => lhs != rhs,
                }
            }
            Condition::Keys(mask) => pressed_keys & mask == mask,
        })
    }
}

/// 8- and 16-bit operands are computed at 32 bits (shift counts masked to 5
/// bits) and the result truncated; 32- and 64-bit arithmetic wraps; a 32- or
/// 64-bit shift fails the run with [`ExecError::Shift`].
fn binary(op: BinaryOp, width: Width, lhs: u64, rhs: u64) -> Result<u64, ExecError> {
    let shift = |operator: &'static str| match width {
        Width::W1 | Width::W2 => Ok((rhs & 31) as u32),
        Width::W4 | Width::W8 => Err(ExecError::Shift { operator, width }),
    };
    let value = match op {
        BinaryOp::Add => lhs.wrapping_add(rhs),
        BinaryOp::Sub => lhs.wrapping_sub(rhs),
        BinaryOp::Mul => lhs.wrapping_mul(rhs),
        BinaryOp::Lsh => lhs << shift("<<")?,
        BinaryOp::Rsh => lhs >> shift(">>")?,
        BinaryOp::And => lhs & rhs,
        BinaryOp::Or => lhs | rhs,
        BinaryOp::Xor => lhs ^ rhs,
    };
    Ok(value & width.mask())
}
