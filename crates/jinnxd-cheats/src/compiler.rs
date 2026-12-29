//! The Atmosphere cheat compiler.
//!
//! The emitters read fields in a fixed order and stop at the first error.
//! Conditional blocks are compiled when they end: errors in a block's first
//! instruction surface at its end.

use std::collections::HashMap;

use crate::LOG_TARGET;
use crate::instruction::{CodeType, CompileError, Instruction};
use crate::process::RegionBases;
use crate::program::{
    Address, AtmosphereProgram, BinaryOp, Comparison, Condition, Destination, Op, Operand, Slot,
    Width,
};

/// Compiles a cheat, logging and rejecting it on any error.
pub(crate) fn compile<S: AsRef<str>>(
    name: &str,
    raw_instructions: impl IntoIterator<Item = S>,
    bases: RegionBases,
) -> Option<AtmosphereProgram> {
    log::debug!(
        target: LOG_TARGET,
        "Compile: Compiling Atmosphere cheat {name}...\n    Executable address: 0x{:016X}\n    Heap address      : 0x{:016X}\n    Alias address     : 0x{:016X}\n    Aslr address      : 0x{:016X}",
        bases.exe,
        bases.heap,
        bases.alias,
        bases.aslr
    );
    match compile_cheat(raw_instructions, bases) {
        Ok(program) => Some(program),
        Err(error) => {
            log::error!(target: LOG_TARGET, "Compile: {error}");
            log::error!(target: LOG_TARGET, "Compile: There was a problem while compiling the Atmosphere cheat '{name}'");
            None
        }
    }
}

fn compile_cheat<S: AsRef<str>>(
    raw_instructions: impl IntoIterator<Item = S>,
    bases: RegionBases,
) -> Result<AtmosphereProgram, CompileError> {
    let mut context = Context::new(bases);
    for raw in raw_instructions {
        let raw = raw.as_ref();
        log::debug!(target: LOG_TARGET, "CompileImpl: Compiling instruction {raw}");
        let instruction = Instruction::parse(raw)?;
        match instruction.code_type() {
            CodeType::StoreConstantToAddress => context.store_constant_to_address(&instruction)?,
            CodeType::BeginMemoryConditionalBlock
            | CodeType::BeginKeypressConditionalBlock
            | CodeType::BeginRegisterConditionalBlock => context.begin_block(instruction),
            CodeType::EndConditionalBlock => context.end_conditional_block(&instruction)?,
            CodeType::StartEndLoop => context.start_end_loop(instruction)?,
            CodeType::LoadRegisterWithContant => {
                context.load_register_with_constant(&instruction)?
            }
            CodeType::LoadRegisterWithMemory => context.load_register_with_memory(&instruction)?,
            CodeType::StoreConstantToMemory => context.store_constant_to_memory(&instruction)?,
            CodeType::LegacyArithmetic => context.legacy_arithmetic(&instruction)?,
            CodeType::Arithmetic => context.arithmetic(&instruction)?,
            CodeType::StoreRegisterToMemory => context.store_register_to_memory(&instruction)?,
            CodeType::SaveOrRestoreRegister => context.save_or_restore_register(&instruction)?,
            CodeType::SaveOrRestoreRegisterWithMask => {
                context.save_or_restore_register_with_mask(&instruction)?
            }
            CodeType::ReadOrWriteStaticRegister => {
                context.read_or_write_static_register(&instruction)?
            }
            CodeType::PauseProcess => context.emit(Op::ProcessControl { pause: true }),
            CodeType::ResumeProcess => context.emit(Op::ProcessControl { pause: false }),
            CodeType::DebugLog => context.debug_log(&instruction)?,
            undefined @ CodeType::Undefined(_) => {
                return Err(CompileError::cheat(format!(
                    "Code type {undefined} not implemented in Atmosphere cheat compiler"
                )));
            }
        }
    }
    if context.blocks.len() != 1 {
        return Err(CompileError::cheat(
            "Reached end of compilation with unmatched conditional(s) or loop(s)",
        ));
    }
    Ok(AtmosphereProgram::new(
        context.code,
        context.registers_in_order,
        context.aliases,
        context.loops,
    ))
}

/// An open block: its first instruction (none for the whole cheat) and the
/// position of the operation patched when the block ends.
struct Block {
    base: Option<Instruction>,
    head: usize,
}

const ELSE: u8 = 1;

struct Context {
    bases: RegionBases,
    code: Vec<Op>,
    /// Collects the operations a condition emits; they run as the `If`
    /// prelude.
    prelude: Option<Vec<Op>>,
    blocks: Vec<Block>,
    registers: HashMap<u8, Slot>,
    registers_in_order: Vec<Slot>,
    /// Save registers. Static registers share this table, so static register
    /// `n` and save register `n` are one register.
    saved: HashMap<u8, Slot>,
    aliases: Vec<Option<String>>,
    loops: usize,
}

impl Context {
    fn new(bases: RegionBases) -> Self {
        Self {
            bases,
            code: Vec::new(),
            prelude: None,
            blocks: vec![Block {
                base: None,
                head: 0,
            }],
            registers: HashMap::new(),
            registers_in_order: Vec::new(),
            saved: HashMap::new(),
            aliases: Vec::new(),
            loops: 0,
        }
    }

    fn emit(&mut self, op: Op) {
        match &mut self.prelude {
            Some(prelude) => prelude.push(op),
            None => self.code.push(op),
        }
    }

    fn slot(&mut self, alias: Option<String>) -> Slot {
        self.aliases.push(alias);
        self.aliases.len() - 1
    }

    fn register(&mut self, index: u8) -> Slot {
        if let Some(&slot) = self.registers.get(&index) {
            return slot;
        }
        let slot = self.slot(Some(format!("R_{index:02X}")));
        self.registers.insert(index, slot);
        self.registers_in_order.push(slot);
        slot
    }

    fn saved_register(&mut self, index: u8, prefix: char) -> Slot {
        if let Some(&slot) = self.saved.get(&index) {
            return slot;
        }
        let slot = self.slot(Some(format!("{prefix}_{index:02X}")));
        self.saved.insert(index, slot);
        slot
    }

    /// A 64-bit value that an operation writes and no register names.
    fn temporary(&mut self) -> Slot {
        self.slot(None)
    }

    fn emit_mov(
        &mut self,
        width: u8,
        destination: Destination,
        source: Operand,
    ) -> Result<(), CompileError> {
        let width = Width::new(width)?;
        self.emit(Op::Mov {
            width,
            destination,
            source,
        });
        Ok(())
    }

    fn add(&mut self, lhs: Operand, rhs: Operand) -> Address {
        let sum = self.temporary();
        self.emit(Op::Binary {
            op: BinaryOp::Add,
            width: Width::W8,
            destination: Destination::Slot(sum),
            lhs,
            rhs,
        });
        Address::Slot(sum)
    }

    // Memory operands.

    fn region_base(&self, region: u8) -> Result<u64, CompileError> {
        match region {
            0 => Ok(self.bases.exe),
            1 => Ok(self.bases.heap),
            2 => Ok(self.bases.alias),
            3 => Ok(self.bases.aslr),
            _ => Err(CompileError::cheat(format!(
                "Invalid memory source {region} in Atmosphere cheat"
            ))),
        }
    }

    fn pointer_at(address: u64) -> Destination {
        Destination::Memory(Address::Constant(address))
    }

    fn pointer_register(register: Slot) -> Destination {
        Destination::Memory(Address::Slot(register))
    }

    fn pointer_register_offset(&mut self, register: Slot, offset: u64) -> Destination {
        Destination::Memory(self.add(Operand::Slot(register), Operand::Constant(offset)))
    }

    fn pointer_registers(&mut self, register: Slot, offset: Slot) -> Destination {
        Destination::Memory(self.add(Operand::Slot(register), Operand::Slot(offset)))
    }

    fn pointer_region(&self, region: u8, offset: u64) -> Result<Destination, CompileError> {
        Ok(Self::pointer_at(
            offset.wrapping_add(self.region_base(region)?),
        ))
    }

    fn pointer_region_register(
        &mut self,
        region: u8,
        offset: Slot,
    ) -> Result<Destination, CompileError> {
        let base = self.region_base(region)?;
        Ok(self.pointer_register_offset(offset, base))
    }

    fn pointer_region_register_offset(
        &mut self,
        region: u8,
        register: Slot,
        offset: u64,
    ) -> Result<Destination, CompileError> {
        let offset = offset.wrapping_add(self.region_base(region)?);
        Ok(self.pointer_register_offset(register, offset))
    }

    // Blocks.

    fn begin_block(&mut self, base: Instruction) {
        let head = self.code.len();
        self.code.push(Op::Jump(head));
        self.blocks.push(Block {
            base: Some(base),
            head,
        });
    }

    /// Code type 2: `2X000000`, X = 0 ends the innermost conditional, 1 starts its else block.
    fn end_conditional_block(&mut self, instruction: &Instruction) -> Result<(), CompileError> {
        match instruction.nybble(1)? {
            0 => self.end_conditional(None),
            ELSE => {
                // The else marker is a block of its own.
                self.begin_block(instruction.clone());
                Ok(())
            }
            other => Err(CompileError::cheat(format!(
                "Unknown conditional termination type {other}"
            ))),
        }
    }

    fn end_conditional(&mut self, else_head: Option<usize>) -> Result<(), CompileError> {
        let (base, head) = match self.blocks.pop_if(|block| block.base.is_some()) {
            Some(Block {
                base: Some(base),
                head,
            }) => (base, head),
            _ => {
                return Err(CompileError::cheat(
                    "Base instruction in current block was null; termination type '0'",
                ));
            }
        };
        let code_type = base.code_type();
        if else_head.is_some() && code_type == CodeType::EndConditionalBlock {
            return Err(CompileError::cheat(
                "Expected an upper 'if' conditional instead of 'end conditional'",
            ));
        }
        self.prelude = Some(Vec::new());
        let condition = match code_type {
            CodeType::BeginMemoryConditionalBlock => self.memory_conditional(&base),
            CodeType::BeginKeypressConditionalBlock => self.keypress_conditional(&base),
            CodeType::BeginRegisterConditionalBlock => self.register_conditional(&base),
            CodeType::EndConditionalBlock => {
                self.prelude = None;
                let termination = base.nybble(1)?;
                if termination != ELSE {
                    return Err(CompileError::cheat(format!(
                        "Expected an upper 'else' conditional instead of {termination}"
                    )));
                }
                return self.end_conditional(Some(head));
            }
            other => Err(CompileError::cheat(format!(
                "Conditional end does not match code type {other} in Atmosphere cheat"
            ))),
        };
        let prelude = self.prelude.take().unwrap_or_default();
        let condition = condition?;
        let end = self.code.len();
        self.code[head] = Op::If {
            prelude,
            condition,
            otherwise: else_head.map_or(end, |marker| marker + 1),
        };
        if let Some(marker) = else_head {
            self.code[marker] = Op::Jump(end);
        }
        Ok(())
    }

    /// Code type 3: `300R0000 VVVVVVVV` starts a loop of V iterations counted
    /// in register R; `310R0000` ends it.
    fn start_end_loop(&mut self, instruction: Instruction) -> Result<(), CompileError> {
        let mode = instruction.nybble(1)?;
        let register_index = instruction.nybble(3)?;
        match mode {
            0 => {
                self.begin_block(instruction);
                return Ok(());
            }
            1 => {}
            _ => {
                return Err(CompileError::cheat(format!(
                    "Invalid loop {mode} in Atmosphere cheat"
                )));
            }
        }
        let Some(base) = self.blocks.last().and_then(|block| block.base.as_ref()) else {
            return Err(CompileError::UnmatchedLoopEnd);
        };
        let code_type = base.code_type();
        if code_type != CodeType::StartEndLoop {
            return Err(CompileError::cheat(format!(
                "Loop end does not match code type {code_type} in Atmosphere cheat"
            )));
        }
        let old_index = base.nybble(3)?;
        if register_index != old_index {
            return Err(CompileError::cheat(format!(
                "The register used for the loop changed from {old_index} to {register_index} in Atmosphere cheat"
            )));
        }
        let count = base.immediate(8, 8)?;
        let register = self.register(register_index);
        let Some(block) = self.blocks.pop() else {
            return Err(CompileError::UnmatchedLoopEnd);
        };
        let counter = self.loops;
        self.loops += 1;
        let end = self.code.len();
        self.code[block.head] = Op::LoopStart {
            counter,
            register,
            count,
            exit: end + 1,
        };
        self.code.push(Op::LoopEnd {
            counter,
            register,
            count,
            body: block.head + 1,
        });
        Ok(())
    }

    // Conditions.

    fn condition(
        comparison: u8,
        width: u8,
        lhs: Operand,
        rhs: Operand,
    ) -> Result<Condition, CompileError> {
        let comparison = Comparison::new(comparison)?;
        let width = Width::new(width)?;
        Ok(Condition::Compare {
            comparison,
            width,
            lhs,
            rhs,
        })
    }

    /// Code type 1: `1TMC00AA AAAAAAAA VVVVVVVV (VVVVVVVV)`.
    fn memory_conditional(&mut self, instruction: &Instruction) -> Result<Condition, CompileError> {
        let width = instruction.nybble(1)?;
        let region = instruction.nybble(2)?;
        let comparison = instruction.nybble(3)?;
        let address = instruction.immediate(6, 10)?;
        let source = self.pointer_region(region, address)?;
        let value = instruction.immediate(16, if width <= 4 { 8 } else { 16 })?;
        Self::condition(comparison, width, source.into(), Operand::Constant(value))
    }

    /// Code type 8: `8kkkkkkk`, the buttons that must all be pressed.
    fn keypress_conditional(
        &mut self,
        instruction: &Instruction,
    ) -> Result<Condition, CompileError> {
        Ok(Condition::Keys(instruction.immediate(1, 7)? as i64))
    }

    /// Code type 0xC0: `C0TcSX##`, register S against an operand of type X.
    fn register_conditional(
        &mut self,
        instruction: &Instruction,
    ) -> Result<Condition, CompileError> {
        let width = instruction.nybble(2)?;
        let comparison = instruction.nybble(3)?;
        let source = self.register(instruction.nybble(4)?);
        let operand_type = instruction.nybble(5)?;
        let register_or_region = instruction.nybble(6)?;
        let offset_register = instruction.nybble(7)?;
        let operand = match operand_type {
            0 => {
                let offset = instruction.immediate(7, 9)?;
                self.pointer_region(register_or_region, offset)?.into()
            }
            1 => {
                let offset = self.register(offset_register);
                self.pointer_region_register(register_or_region, offset)?
                    .into()
            }
            2 => {
                let address = self.register(register_or_region);
                let offset = instruction.immediate(7, 9)?;
                self.pointer_register_offset(address, offset).into()
            }
            3 => {
                let address = self.register(register_or_region);
                let offset = self.register(offset_register);
                self.pointer_registers(address, offset).into()
            }
            4 => Operand::Constant(instruction.immediate(8, if width <= 4 { 8 } else { 16 })?),
            5 => Operand::Slot(self.register(register_or_region)),
            _ => {
                return Err(CompileError::cheat(format!(
                    "Invalid operand type {operand_type} in Atmosphere cheat"
                )));
            }
        };
        Self::condition(comparison, width, Operand::Slot(source), operand)
    }

    // Operations.

    /// Code type 0: `0TMR00AA AAAAAAAA VVVVVVVV (VVVVVVVV)`.
    fn store_constant_to_address(&mut self, instruction: &Instruction) -> Result<(), CompileError> {
        let width = instruction.nybble(1)?;
        let region = instruction.nybble(2)?;
        let offset_register = self.register(instruction.nybble(3)?);
        let offset = instruction.immediate(6, 10)?;
        let destination = self.pointer_region_register_offset(region, offset_register, offset)?;
        let value = instruction.immediate(16, if width <= 4 { 8 } else { 16 })?;
        self.emit_mov(width, destination, Operand::Constant(value))
    }

    /// Code type 4: `400R0000 VVVVVVVV VVVVVVVV`.
    fn load_register_with_constant(
        &mut self,
        instruction: &Instruction,
    ) -> Result<(), CompileError> {
        let register = self.register(instruction.nybble(3)?);
        let value = instruction.immediate(8, 16)?;
        self.emit_mov(8, Destination::Slot(register), Operand::Constant(value))
    }

    /// Code type 5: `5TMR00AA AAAAAAAA` loads from a region, `5TMR10AA AAAAAAAA` through register R.
    fn load_register_with_memory(&mut self, instruction: &Instruction) -> Result<(), CompileError> {
        let width = instruction.nybble(1)?;
        let region = instruction.nybble(2)?;
        let register = self.register(instruction.nybble(3)?);
        let mode = instruction.nybble(4)?;
        let address = instruction.immediate(6, 10)?;
        let source = match mode {
            0 => self.pointer_region(region, address)?,
            1 => self.pointer_register_offset(register, address),
            _ => {
                return Err(CompileError::cheat(format!(
                    "Invalid source mode {mode} in Atmosphere cheat"
                )));
            }
        };
        self.emit_mov(width, Destination::Slot(register), source.into())
    }

    /// Code type 6: `6T0RIor0 VVVVVVVV VVVVVVVV`, store to register R (plus
    /// register r if o) and advance R by T if I.
    fn store_constant_to_memory(&mut self, instruction: &Instruction) -> Result<(), CompileError> {
        let width = instruction.nybble(1)?;
        let register = self.register(instruction.nybble(3)?);
        let increment = instruction.nybble(4)?;
        let use_offset = instruction.nybble(5)?;
        let value = instruction.immediate(8, 16)?;
        let destination = match use_offset {
            0 => Self::pointer_register(register),
            1 => {
                let offset = self.register(instruction.nybble(6)?);
                self.pointer_registers(register, offset)
            }
            _ => {
                return Err(CompileError::cheat(format!(
                    "Invalid offset mode {use_offset} in Atmosphere cheat"
                )));
            }
        };
        self.emit_mov(width, destination, Operand::Constant(value))?;
        self.increment(increment, register, width)
    }

    fn increment(&mut self, increment: u8, register: Slot, width: u8) -> Result<(), CompileError> {
        match increment {
            0 => Ok(()),
            1 => {
                self.emit(Op::Binary {
                    op: BinaryOp::Add,
                    width: Width::W8,
                    destination: Destination::Slot(register),
                    lhs: Operand::Slot(register),
                    rhs: Operand::Constant(u64::from(width)),
                });
                Ok(())
            }
            _ => Err(CompileError::cheat(format!(
                "Invalid increment mode {increment} in Atmosphere cheat"
            ))),
        }
    }

    /// Code type 7: `7T0RC000 VVVVVVVV`, register R = R op V.
    fn legacy_arithmetic(&mut self, instruction: &Instruction) -> Result<(), CompileError> {
        let width = instruction.nybble(1)?;
        let register = self.register(instruction.nybble(3)?);
        let operation = instruction.nybble(4)?;
        let value = instruction.immediate(8, 8)?;
        let op = match operation {
            0 => BinaryOp::Add,
            1 => BinaryOp::Sub,
            2 => BinaryOp::Mul,
            3 => BinaryOp::Lsh,
            4 => BinaryOp::Rsh,
            _ => {
                return Err(CompileError::cheat(format!(
                    "Invalid arithmetic operation {operation} in Atmosphere cheat"
                )));
            }
        };
        let width = Width::new(width)?;
        self.emit(Op::Binary {
            op,
            width,
            destination: Destination::Slot(register),
            lhs: Operand::Slot(register),
            rhs: Operand::Constant(value),
        });
        Ok(())
    }

    /// Code type 9: `9TCRS0s0` (register right-hand side) or `9TCRS100 VVVVVVVV (VVVVVVVV)`.
    fn arithmetic(&mut self, instruction: &Instruction) -> Result<(), CompileError> {
        let width = instruction.nybble(1)?;
        let operation = instruction.nybble(2)?;
        let destination = Destination::Slot(self.register(instruction.nybble(3)?));
        let lhs = Operand::Slot(self.register(instruction.nybble(4)?));
        let rhs_mode = instruction.nybble(5)?;
        let rhs = match rhs_mode {
            0 => Operand::Slot(self.register(instruction.nybble(6)?)),
            1 => Operand::Constant(instruction.immediate(8, if width <= 4 { 8 } else { 16 })?),
            _ => {
                return Err(CompileError::cheat(format!(
                    "Invalid right-hand side switch {rhs_mode} in Atmosphere cheat"
                )));
            }
        };
        let op = match operation {
            0 => BinaryOp::Add,
            1 => BinaryOp::Sub,
            2 => BinaryOp::Mul,
            3 => BinaryOp::Lsh,
            4 => BinaryOp::Rsh,
            5 => BinaryOp::And,
            6 => BinaryOp::Or,
            8 => BinaryOp::Xor,
            7 => {
                let width = Width::new(width)?;
                self.emit(Op::Not {
                    width,
                    destination,
                    source: lhs,
                });
                return Ok(());
            }
            9 => return self.emit_mov(width, destination, lhs),
            _ => {
                return Err(CompileError::cheat(format!(
                    "Invalid arithmetic operation {operation} in Atmosphere cheat"
                )));
            }
        };
        let width = Width::new(width)?;
        self.emit(Op::Binary {
            op,
            width,
            destination,
            lhs,
            rhs,
        });
        Ok(())
    }

    /// Code type 0xA: `ATSRIOxa (aaaaaaaa)`, store register S at an address of
    /// type O and advance register R by T if I.
    fn store_register_to_memory(&mut self, instruction: &Instruction) -> Result<(), CompileError> {
        let width = instruction.nybble(1)?;
        let source = self.register(instruction.nybble(2)?);
        let address = self.register(instruction.nybble(3)?);
        let increment = instruction.nybble(4)?;
        let offset_type = instruction.nybble(5)?;
        let register_or_region = instruction.nybble(6)?;
        let offset = instruction.immediate(7, if instruction.len() <= 8 { 1 } else { 9 })?;
        let destination = match offset_type {
            0 => Self::pointer_register(address),
            1 => {
                let offset = self.register(register_or_region);
                self.pointer_registers(address, offset)
            }
            2 => self.pointer_register_offset(address, offset),
            3 => self.pointer_region_register(register_or_region, address)?,
            4 => self.pointer_region(register_or_region, offset)?,
            5 => self.pointer_region_register_offset(register_or_region, address, offset)?,
            _ => {
                return Err(CompileError::cheat(format!(
                    "Invalid offset type {offset_type} in Atmosphere cheat"
                )));
            }
        };
        self.emit_mov(width, destination, Operand::Slot(source))?;
        self.increment(increment, address, width)
    }

    /// Code type 0xC1: `C10D0Sx0`, restore (0), save (1), or clear (2, 3).
    fn save_or_restore_register(&mut self, instruction: &Instruction) -> Result<(), CompileError> {
        let destination = instruction.nybble(3)?;
        let source = instruction.nybble(5)?;
        let operation = instruction.nybble(6)?;
        self.save_or_restore(operation, destination, source)
    }

    fn save_or_restore(
        &mut self,
        operation: u8,
        destination: u8,
        source: u8,
    ) -> Result<(), CompileError> {
        let (destination, source) = match operation {
            0 => (self.register(destination), self.saved_register(source, 'S')),
            1 => (self.saved_register(destination, 'S'), self.register(source)),
            // A clear moves the value into a fresh temporary instead of zeroing
            // the register, so both clears leave it unchanged, as in the
            // recorded reference.
            2 => (self.temporary(), self.saved_register(source, 'S')),
            3 => (self.temporary(), self.register(source)),
            _ => {
                return Err(CompileError::cheat(format!(
                    "Invalid register operation type {operation} in Atmosphere cheat"
                )));
            }
        };
        self.emit_mov(8, Destination::Slot(destination), Operand::Slot(source))
    }

    /// Code type 0xC2: `C2x0XXXX`, operation x on every register in mask X.
    fn save_or_restore_register_with_mask(
        &mut self,
        instruction: &Instruction,
    ) -> Result<(), CompileError> {
        let operation = instruction.nybble(2)?;
        let mask = instruction.immediate(4, 4)?;
        for index in 0..16 {
            if mask & (1 << index) != 0 {
                self.save_or_restore(operation, index, index)?;
            }
        }
        Ok(())
    }

    /// Code type 0xC3: `C3000XXx`, static register XX (reads below 0x80,
    /// writes to XX - 0x80 from 0x80) with register x.
    fn read_or_write_static_register(
        &mut self,
        instruction: &Instruction,
    ) -> Result<(), CompileError> {
        let index = instruction.immediate(5, 2)? as u8;
        let register = self.register(instruction.nybble(7)?);
        let (destination, source) = if index < 0x80 {
            (register, self.saved_register(index, 'T'))
        } else {
            (self.saved_register(index - 0x80, 'T'), register)
        };
        self.emit_mov(8, Destination::Slot(destination), Operand::Slot(source))
    }

    /// Code type 0xFFF: `FFFTIX##`, log operand X at width T with id I.
    fn debug_log(&mut self, instruction: &Instruction) -> Result<(), CompileError> {
        let width = instruction.nybble(3)?;
        let id = instruction.nybble(4)?;
        let operand_type = instruction.nybble(5)?;
        let register_or_region = instruction.nybble(6)?;
        let offset_register = instruction.nybble(7)?;
        let source = match operand_type {
            0 => {
                let offset = instruction.immediate(7, 9)?;
                self.pointer_region(register_or_region, offset)?.into()
            }
            1 => {
                let offset = self.register(offset_register);
                self.pointer_region_register(register_or_region, offset)?
                    .into()
            }
            2 => {
                let address = self.register(register_or_region);
                let offset = instruction.immediate(7, 9)?;
                self.pointer_register_offset(address, offset).into()
            }
            3 => {
                let address = self.register(register_or_region);
                let offset = self.register(offset_register);
                self.pointer_registers(address, offset).into()
            }
            4 => Operand::Slot(self.register(register_or_region)),
            _ => {
                return Err(CompileError::cheat(format!(
                    "Invalid operand type {operand_type} in Atmosphere cheat"
                )));
            }
        };
        let width = Width::new(width)?;
        self.emit(Op::Log { width, id, source });
        Ok(())
    }
}
