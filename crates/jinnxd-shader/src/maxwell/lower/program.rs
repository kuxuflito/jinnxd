use super::predicate::condition;
use super::{InstructionContext, LoweringError, instruction_guard, lower_instruction_internal};
use crate::cfg::{Block, ControlFlowGraph, GraphError, Terminator};
use crate::context::{
    AssembledFunction, AssembledProgram, FunctionRegisters, load_store_context, register_context,
};
use crate::ir::{Builder, Guard, InstructionBody, Opcode, Operation, Value};
use crate::maxwell::function_match::{FunctionKind, FunctionRecognition, recognize};
use crate::maxwell::{
    DecodedInstruction, DiscoveredFunction, DiscoveredProgram, Encoding, InstructionName,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssemblyError {
    Lowering(LoweringError),
    Graph(GraphError),
    UnsupportedFlow { address: u64, encoding: Encoding },
    MissingTarget(u64),
    MissingFallthrough(u64),
    MissingFunction(u64),
    AmbiguousFunction(u64),
}

impl std::fmt::Display for AssemblyError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "incomplete Maxwell program assembly: {self:?}")
    }
}
impl std::error::Error for AssemblyError {}

pub(crate) fn assemble_program_with_context(
    program: &DiscoveredProgram,
    context: &InstructionContext<'_>,
) -> Result<AssembledProgram, AssemblyError> {
    assemble_program_internal(program, Some(context))
}

fn assemble_program_internal(
    program: &DiscoveredProgram,
    context: Option<&InstructionContext<'_>>,
) -> Result<AssembledProgram, AssemblyError> {
    finalize_program(assemble_raw_program(program, context)?)
}

pub(crate) fn assemble_raw_program(
    program: &DiscoveredProgram,
    context: Option<&InstructionContext<'_>>,
) -> Result<Vec<AssembledFunction>, AssemblyError> {
    let recognition = recognize(program);
    let mut ordered: Vec<_> = program
        .functions
        .iter()
        .filter(|function| recognition.kind(function.address) == FunctionKind::Ordinary)
        .collect();
    ordered.sort_by_key(|function| function.address);
    if ordered.is_empty() {
        return Err(AssemblyError::Graph(GraphError::Empty));
    }
    let mut entries = BTreeMap::from([(ordered[0].address, 0)]);
    for instruction in ordered
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.instructions)
    {
        if instruction.name == InstructionName::Cal {
            let raw = instruction.relative_target();
            let canonical = if raw.is_multiple_of(32) {
                raw.wrapping_add(8)
            } else {
                raw
            };
            if recognition.kind(canonical) != FunctionKind::Ordinary {
                continue;
            }
            if let Some(previous) = entries.insert(canonical, raw)
                && previous != raw
            {
                // Discovery does not keep these distinct guest function identities.
                return Err(AssemblyError::AmbiguousFunction(canonical));
            }
        }
    }
    let mut ids = BTreeMap::new();
    for (index, function) in ordered.iter().enumerate() {
        ids.insert(
            function.address,
            index
                .try_into()
                .map_err(|_| AssemblyError::Graph(GraphError::ValueLimit))?,
        );
    }
    ordered
        .iter()
        .enumerate()
        .map(|(index, function)| {
            assemble(
                function,
                index == 0,
                entries
                    .get(&function.address)
                    .copied()
                    .unwrap_or(function.address),
                &ids,
                context,
                Some(&recognition),
            )
        })
        .collect()
}

pub(crate) fn finalize_program(
    mut functions: Vec<AssembledFunction>,
) -> Result<AssembledProgram, AssemblyError> {
    let mut registers = Vec::with_capacity(functions.len());
    for (index, function) in functions.iter_mut().enumerate() {
        let context = if index == 0 {
            FunctionRegisters {
                inputs: Vec::new(),
                outputs: Vec::new(),
            }
        } else {
            let context = register_context(&function.graph).map_err(AssemblyError::Graph)?;
            load_store_context(&mut function.graph, &context).map_err(AssemblyError::Graph)?;
            context
        };
        registers.push(context);
    }
    for function in &mut functions {
        for operation in function
            .graph
            .blocks
            .iter_mut()
            .flat_map(|block| &mut block.operations)
        {
            if let Opcode::Call(index) = operation.opcode {
                let context = registers
                    .get(index as usize)
                    .ok_or(AssemblyError::MissingFunction(u64::from(index)))?;
                operation.sources = context
                    .inputs
                    .iter()
                    .copied()
                    .map(Value::Register)
                    .collect();
                operation.destinations = context
                    .outputs
                    .iter()
                    .copied()
                    .map(Value::Register)
                    .collect();
            }
        }
    }
    Ok(AssembledProgram {
        functions,
        registers,
    })
}

fn assemble(
    function: &DiscoveredFunction,
    is_main: bool,
    entry: u64,
    functions: &BTreeMap<u64, u32>,
    context: Option<&InstructionContext<'_>>,
    recognition: Option<&FunctionRecognition>,
) -> Result<AssembledFunction, AssemblyError> {
    if function.blocks.is_empty() {
        return Err(AssemblyError::Graph(GraphError::Empty));
    }
    let push_targets: BTreeMap<_, _> = function
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|instruction| instruction.push())
        .map(|instruction| (instruction.address, instruction.relative_target()))
        .collect();
    // A scheduling address stays an entry block when a branch targets the following executable
    // address. Discovery canonicalizes instruction addresses, so assembly restores this
    // first-invocation edge.
    let preheader = entry.is_multiple_of(32)
        && function
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|instruction| {
                (instruction.name == InstructionName::Bra || instruction.push())
                    && instruction.relative_target() == entry.wrapping_add(8)
            });
    let offset = usize::from(preheader);
    let mut assembly = Assembly {
        blocks: (0..function.blocks.len() + offset)
            .map(|_| empty_block())
            .collect(),
        entries: function
            .blocks
            .iter()
            .enumerate()
            .map(|(i, block)| (block.address, i + offset))
            .collect(),
        next_local: 0,
        warnings: Vec::new(),
        positions: (0..offset)
            .map(|_| (entry, 0))
            .chain(function.blocks.iter().map(|block| (block.address, 0)))
            .collect(),
        address: entry,
    };
    assembly.entries.insert(entry, 0);
    if preheader {
        assembly.blocks[0].terminator = Terminator::Jump(assembly.target(entry.wrapping_add(8))?);
    }
    for (index, block) in function.blocks.iter().enumerate() {
        let mut current = Some(index + offset);
        for &instruction in &block.instructions {
            let Some(mut active) = current else { break };
            assembly.address = instruction.address;
            let emit_comments = context.is_some();
            // Instruction comments keep their blocks non-empty through block cleanup.
            if emit_comments {
                assembly.blocks[active].operations.push(Operation {
                    opcode: Opcode::Comment,
                    destinations: Box::new([]),
                    sources: Box::new([]),
                });
            }
            match instruction.name {
                InstructionName::Bra
                | InstructionName::Brk
                | InstructionName::Cont
                | InstructionName::Sync => {
                    let guard = instruction_guard(instruction.word);
                    if guard == Guard::Never {
                        continue;
                    }
                    if instruction.pop() && block.reconvergence.len() > 1 {
                        // Each selector's constant ID copy propagates globally, so the first
                        // target wins when the pop executes; CCC is ignored. The other CFG
                        // edges stay for resource registration.
                        let predicate = assembly.guard_value(active, guard)?;
                        for &(_, target) in &block.reconvergence {
                            let unmatched = assembly.new_block();
                            assembly.blocks[active].terminator = Terminator::Branch {
                                condition: predicate,
                                when_true: assembly.target(target)?,
                                when_false: unmatched,
                            };
                            active = unmatched;
                        }
                        let next = assembly.new_block();
                        assembly.blocks[active].terminator = Terminator::Jump(next);
                        current = Some(next);
                        continue;
                    }
                    let target =
                        if instruction.name == InstructionName::Bra {
                            instruction.relative_target()
                        } else {
                            let &(push, _) = block.reconvergence.first().ok_or(
                                AssemblyError::UnsupportedFlow {
                                    address: instruction.address,
                                    encoding: instruction.encoding,
                                },
                            )?;
                            *push_targets
                                .get(&push)
                                .ok_or(AssemblyError::MissingTarget(push))?
                        };
                    let target = assembly.target(target)?;
                    let selected =
                        assembly.branch_condition(active, instruction, guard, u32::MAX)?;
                    current = match selected {
                        Value::Constant(0) => Some(active),
                        Value::Constant(_) => {
                            assembly.blocks[active].terminator = Terminator::Jump(target);
                            None
                        }
                        _ => {
                            let next = assembly.fallthrough(block.address, &block.successors)?;
                            assembly.blocks[active].terminator = Terminator::Branch {
                                condition: selected,
                                when_true: target,
                                when_false: next,
                            };
                            None
                        }
                    };
                }
                InstructionName::Exit if is_main => {
                    let guard = instruction_guard(instruction.word);
                    if guard == Guard::Never {
                        continue;
                    }
                    let selected = assembly.branch_condition(active, instruction, guard, 0)?;
                    current = match selected {
                        Value::Constant(0) => Some(active),
                        Value::Constant(_) => {
                            assembly.blocks[active].terminator = Terminator::Return;
                            None
                        }
                        _ => {
                            let returned = assembly.new_block();
                            let next = assembly.new_block();
                            assembly.blocks[active].terminator = Terminator::Branch {
                                condition: selected,
                                when_true: returned,
                                when_false: next,
                            };
                            Some(next)
                        }
                    };
                }
                InstructionName::Ret if !is_main => match instruction_guard(instruction.word) {
                    Guard::Never => continue,
                    Guard::Always => {
                        assembly.blocks[active].terminator = Terminator::Return;
                        current = None;
                    }
                    selected => {
                        let value = assembly.guard_value(active, selected)?;
                        let returned = assembly.new_block();
                        let next = assembly.new_block();
                        assembly.blocks[active].terminator = Terminator::Branch {
                            condition: value,
                            when_true: returned,
                            when_false: next,
                        };
                        current = Some(next);
                    }
                },
                InstructionName::Cal => {
                    // CAL is NO_PRED in the instruction table.
                    let target = instruction.relative_target();
                    let target = if target.is_multiple_of(32) {
                        target.wrapping_add(8)
                    } else {
                        target
                    };
                    match recognition.map_or(FunctionKind::Ordinary, |roles| roles.kind(target)) {
                        FunctionKind::Unused => continue,
                        FunctionKind::InterlockBegin | FunctionKind::InterlockEnd => {
                            let kind = recognition.unwrap().kind(target);
                            assembly.blocks[active].operations.push(Operation {
                                opcode: if kind == FunctionKind::InterlockBegin {
                                    Opcode::InterlockBegin
                                } else {
                                    Opcode::InterlockEnd
                                },
                                destinations: Box::new([]),
                                sources: Box::new([]),
                            });
                            continue;
                        }
                        FunctionKind::Ordinary => {}
                    }
                    let index = *functions
                        .get(&target)
                        .ok_or(AssemblyError::MissingFunction(target))?;
                    if index == 0 {
                        // Main has no ordinary register-context record, so it cannot be called.
                        return Err(AssemblyError::UnsupportedFlow {
                            address: instruction.address,
                            encoding: instruction.encoding,
                        });
                    }
                    assembly.blocks[active].operations.push(Operation {
                        opcode: Opcode::Call(index),
                        destinations: Box::new([]),
                        sources: Box::new([]),
                    });
                }
                InstructionName::Kil
                    if context.is_some_and(|c| c.stage().stage() == crate::Stage::Fragment) =>
                {
                    match instruction_guard(instruction.word) {
                        Guard::Never => continue,
                        Guard::Always => {
                            assembly.blocks[active].terminator = Terminator::Discard;
                            current = None;
                        }
                        selected => {
                            let value = assembly.guard_value(active, selected)?;
                            let discarded = assembly.new_block();
                            assembly.blocks[discarded].terminator = Terminator::Discard;
                            let next = assembly.new_block();
                            assembly.blocks[active].terminator = Terminator::Branch {
                                condition: value,
                                when_true: discarded,
                                when_false: next,
                            };
                            current = Some(next);
                        }
                    }
                }
                InstructionName::Brx => {
                    if block.indirect_targets.is_empty()
                        || block
                            .indirect_targets
                            .iter()
                            .enumerate()
                            .any(|(index, &(_, entry))| {
                                block.indirect_targets[..index]
                                    .iter()
                                    .any(|&(_, previous)| previous == entry)
                            })
                    {
                        return Err(AssemblyError::UnsupportedFlow {
                            address: instruction.address,
                            encoding: instruction.encoding,
                        });
                    }
                    let guard = instruction_guard(instruction.word);
                    if guard == Guard::Never {
                        continue;
                    }
                    let mut targets = block.indirect_targets.clone();
                    // Test farthest targets first so forward targets nest inside each
                    // preceding branch's range during structuring instead of creating a
                    // goto flag per case. The nearest target is the untested default;
                    // the order is free because the recovered targets are every address
                    // the branch can reach.
                    targets.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                    let address = assembly.binary(
                        active,
                        Opcode::Add,
                        Value::gpr((instruction.word >> 8) as u8),
                        Value::Constant(instruction.relative_target() as u32),
                    )?;
                    let guarded = if guard == Guard::Always {
                        None
                    } else {
                        let selected = assembly.guard_value(active, guard)?;
                        let origin = active;
                        let executed = assembly.new_block();
                        active = executed;
                        Some((origin, selected, executed))
                    };
                    for &(raw, entry) in &targets[..targets.len() - 1] {
                        let equal = assembly.binary(
                            active,
                            Opcode::CompareEqual,
                            address,
                            Value::Constant(raw as u32),
                        )?;
                        let unmatched = assembly.new_block();
                        assembly.blocks[active].terminator = Terminator::Branch {
                            condition: equal,
                            when_true: assembly.target(entry)?,
                            when_false: unmatched,
                        };
                        active = unmatched;
                    }
                    assembly.blocks[active].terminator =
                        Terminator::Jump(assembly.target(targets.last().unwrap().1)?);
                    current = guarded.map(|(origin, selected, executed)| {
                        let next = assembly.new_block();
                        assembly.blocks[origin].terminator = Terminator::Branch {
                            condition: selected,
                            when_true: executed,
                            when_false: next,
                        };
                        next
                    });
                }
                InstructionName::Ret | InstructionName::Exit | InstructionName::Kil => {
                    return Err(AssemblyError::UnsupportedFlow {
                        address: instruction.address,
                        encoding: instruction.encoding,
                    });
                }
                _ => {
                    let body = if instruction.push() {
                        // SSY, PBK and PCNT are NO_PRED in the instruction table.
                        InstructionBody {
                            address: instruction.address,
                            guard: Guard::Always,
                            operations: Vec::new(),
                            warnings: Vec::new(),
                        }
                    } else {
                        lower_instruction_internal(instruction, context)
                            .map_err(AssemblyError::Lowering)?
                    };
                    match body.guard {
                        Guard::Never => continue,
                        Guard::Always => {}
                        selected => {
                            let value = assembly.guard_value(active, selected)?;
                            let executed = assembly.new_block();
                            let next = assembly.new_block();
                            assembly.blocks[active].terminator = Terminator::Branch {
                                condition: value,
                                when_true: executed,
                                when_false: next,
                            };
                            assembly.blocks[executed].terminator = Terminator::Jump(next);
                            active = executed;
                            current = Some(next);
                        }
                    }
                    assembly.warnings.extend(body.warnings);
                    assembly.append(active, body.operations)?;
                }
            }
        }
        if let Some(active) = current {
            let target = assembly.fallthrough(block.address, &block.successors)?;
            assembly.blocks[active].terminator = Terminator::Jump(target);
        }
    }
    assembly.finish()
}

fn empty_block() -> Block {
    Block {
        operations: Vec::new(),
        terminator: Terminator::Return,
    }
}

struct Assembly {
    blocks: Vec<Block>,
    entries: BTreeMap<u64, usize>,
    next_local: u32,
    warnings: Vec<String>,
    /// Guest position of each block: the address of its guest block or of
    /// the instruction that created it, then the creation sequence.
    positions: Vec<(u64, usize)>,
    /// Address of the instruction being lowered.
    address: u64,
}

impl Assembly {
    fn target(&self, address: u64) -> Result<usize, AssemblyError> {
        self.entries
            .get(&address)
            .or_else(|| {
                address
                    .is_multiple_of(32)
                    .then(|| self.entries.get(&address.wrapping_add(8)))
                    .flatten()
            })
            .copied()
            .ok_or(AssemblyError::MissingTarget(address))
    }

    fn fallthrough(&self, address: u64, successors: &[u64]) -> Result<usize, AssemblyError> {
        self.target(
            *successors
                .first()
                .ok_or(AssemblyError::MissingFallthrough(address))?,
        )
    }

    fn new_block(&mut self) -> usize {
        let index = self.blocks.len();
        self.blocks.push(empty_block());
        self.positions.push((self.address, index));
        index
    }

    fn append(
        &mut self,
        block: usize,
        mut operations: Vec<Operation>,
    ) -> Result<u32, AssemblyError> {
        let offset = self.next_local;
        let count = operations
            .iter()
            .flat_map(|op| op.destinations.iter().chain(op.sources.iter()))
            .filter_map(|value| {
                if let Value::Local(index) = value {
                    Some(*index)
                } else {
                    None
                }
            })
            .max()
            .map_or(Ok(0), |index| {
                index
                    .checked_add(1)
                    .ok_or(AssemblyError::Graph(GraphError::ValueLimit))
            })?;
        self.next_local = self
            .next_local
            .checked_add(count)
            .ok_or(AssemblyError::Graph(GraphError::ValueLimit))?;
        for operation in &mut operations {
            for value in operation
                .destinations
                .iter_mut()
                .chain(operation.sources.iter_mut())
            {
                if let Value::Local(index) = value {
                    *index += offset;
                }
            }
        }
        self.blocks[block].operations.extend(operations);
        Ok(offset)
    }

    fn append_value(
        &mut self,
        block: usize,
        builder: Builder,
        value: Value,
    ) -> Result<Value, AssemblyError> {
        let offset = self.append(block, builder.operations)?;
        Ok(if let Value::Local(index) = value {
            Value::Local(index + offset)
        } else {
            value
        })
    }

    fn guard_value(&mut self, block: usize, guard: Guard) -> Result<Value, AssemblyError> {
        let mut builder = Builder::new();
        let value = match guard {
            Guard::Always => Value::Constant(u32::MAX),
            Guard::Never => Value::Constant(0),
            Guard::Predicate { index, inverted } => {
                let predicate = Value::predicate(index);
                if inverted {
                    builder.unary(Opcode::BitwiseNot, predicate)
                } else {
                    predicate
                }
            }
        };
        self.append_value(block, builder, value)
    }

    fn branch_condition(
        &mut self,
        block: usize,
        instruction: DecodedInstruction,
        guard: Guard,
        default: u32,
    ) -> Result<Value, AssemblyError> {
        let mut builder = Builder::new();
        let condition = condition(&mut builder, (instruction.word & 31) as u8, default);
        let condition = self.append_value(block, builder, condition)?;
        if guard == Guard::Always {
            return Ok(condition);
        }
        let predicate = self.guard_value(block, guard)?;
        if condition == Value::Constant(u32::MAX) {
            return Ok(predicate);
        }
        if condition == Value::Constant(0) {
            return Ok(condition);
        }
        self.binary(block, Opcode::BitwiseAnd, predicate, condition)
    }

    /// Flow operands already use assembly-wide local identities.
    fn binary(
        &mut self,
        block: usize,
        opcode: Opcode,
        left: Value,
        right: Value,
    ) -> Result<Value, AssemblyError> {
        let result = Value::Local(self.next_local);
        self.next_local = self
            .next_local
            .checked_add(1)
            .ok_or(AssemblyError::Graph(GraphError::ValueLimit))?;
        self.blocks[block].operations.push(Operation {
            opcode,
            destinations: Box::new([result]),
            sources: Box::new([left, right]),
        });
        Ok(result)
    }

    fn finish(self) -> Result<AssembledFunction, AssemblyError> {
        let mut reachable = BTreeSet::new();
        let mut pending = vec![0];
        while let Some(block) = pending.pop() {
            if reachable.insert(block) {
                pending.extend(self.blocks[block].terminator.successors());
            }
        }
        // Blocks follow guest address order: a block created for a predicated EXIT, RET, KIL or
        // instruction sits at that instruction, before the code that follows it. Structured control
        // takes the last Return in this order as the function exit.
        let mut ordered: Vec<_> = reachable.iter().copied().collect();
        ordered.sort_by_key(|&index| (index != 0, self.positions[index]));
        let indices: BTreeMap<_, _> = ordered
            .iter()
            .enumerate()
            .map(|(new, &old)| (old, new))
            .collect();
        let mut blocks: Vec<_> = self.blocks.into_iter().map(Some).collect();
        let blocks = ordered
            .iter()
            .map(|&old| {
                let mut block = blocks[old].take().unwrap();
                match &mut block.terminator {
                    Terminator::Jump(target) => *target = indices[target],
                    Terminator::Branch {
                        when_true,
                        when_false,
                        ..
                    } => {
                        *when_true = indices[when_true];
                        *when_false = indices[when_false];
                    }
                    Terminator::Return | Terminator::ReturnValue(_) | Terminator::Discard => {}
                }
                block
            })
            .collect();
        let graph = ControlFlowGraph { blocks };
        graph.order().map_err(AssemblyError::Graph)?;
        Ok(AssembledFunction {
            graph,
            warnings: self.warnings,
        })
    }
}

#[cfg(test)]
#[path = "../../../tests/assembly_checks.rs"]
mod tests;
