use super::table::{BRA, REGISTER_DEST, SECOND_REGISTER_DEST};
use super::{
    DecodedInstruction, DiscoveryError, DiscoveryInput, Encoding, InstructionName as N, Usage,
    identify,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredProgram {
    pub functions: Vec<DiscoveredFunction>,
    pub usage: Usage,
    pub code_size: u64,
    pub cb1_data_size: u32,
    pub cb1_offsets: Vec<u32>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredFunction {
    pub address: u64,
    pub callers: Vec<u64>,
    pub blocks: Vec<DiscoveredBlock>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredBlock {
    pub address: u64,
    pub end_address: u64,
    pub instructions: Vec<DecodedInstruction>,
    /// Fallthrough is first when present, followed by branch targets.
    pub successors: Vec<u64>,
    pub predecessors: Vec<u64>,
    /// Push instruction address and its merge target, in discovery order.
    pub reconvergence: Vec<(u64, u64)>,
    /// Raw jump-table address and canonical instruction entry, in table order.
    pub indirect_targets: Vec<(u64, u64)>,
}
impl DiscoveredBlock {
    fn last(&self) -> DecodedInstruction {
        *self.instructions.last().unwrap()
    }
    fn has_next(&self) -> bool {
        !self.last().unconditional_branch()
    }
}
fn executable(address: u64) -> u64 {
    if address.is_multiple_of(32) {
        address.wrapping_add(8)
    } else {
        address
    }
}

struct FunctionDiscovery {
    entry: u64,
    nodes: BTreeMap<u64, DecodedInstruction>,
    leaders: BTreeSet<u64>,
    pending: VecDeque<u64>,
    indirect: BTreeMap<u64, Vec<(u64, u64)>>,
}
impl FunctionDiscovery {
    fn new(entry: u64) -> Self {
        Self {
            entry,
            nodes: BTreeMap::new(),
            leaders: BTreeSet::from([entry]),
            pending: VecDeque::from([entry]),
            indirect: BTreeMap::new(),
        }
    }
    fn target(&mut self, address: u64) {
        let address = executable(address);
        self.leaders.insert(address);
        self.pending.push_back(address);
    }
    fn walk(
        &mut self,
        input: &DiscoveryInput,
        queries: &dyn super::queries::CodeQueries,
        usage: &mut Usage,
        calls: &mut Vec<(u64, u64)>,
    ) -> Result<(), DiscoveryError> {
        while let Some(mut address) = self.pending.pop_front() {
            loop {
                if self.nodes.contains_key(&address) {
                    break;
                }
                let op = identify(address, queries.code_word(address)?);
                super::usage::record(usage, op, input.stage());
                self.nodes.insert(address, op);
                if op.push() {
                    self.target(op.relative_target());
                }
                if op.properties & BRA != 0 {
                    if op.name == N::Bra {
                        self.target(op.relative_target());
                    } else if op.name == N::Cal {
                        calls.push((self.entry, executable(op.relative_target())));
                    }
                    if !op.unconditional_branch() {
                        self.target(address + 8);
                    }
                    break;
                }
                address = executable(address + 8);
            }
        }
        Ok(())
    }
    fn blocks(&self) -> BTreeMap<u64, DiscoveredBlock> {
        let mut blocks = BTreeMap::new();
        for &leader in &self.leaders {
            let mut instructions = Vec::new();
            let mut address = leader;
            let mut successors = Vec::new();
            loop {
                let op = self.nodes[&address];
                instructions.push(op);
                let next = executable(address + 8);
                if op.properties & BRA != 0 {
                    if !op.unconditional_branch() {
                        successors.push(next);
                    }
                    if op.name == N::Bra {
                        successors.push(executable(op.relative_target()));
                    }
                    if let Some(targets) = self.indirect.get(&address) {
                        successors.extend(targets.iter().map(|&(_, entry)| entry));
                    }
                    break;
                }
                if self.leaders.contains(&next) {
                    successors.push(next);
                    break;
                }
                address = next;
            }
            blocks.insert(
                leader,
                DiscoveredBlock {
                    address: leader,
                    end_address: address + 8,
                    instructions,
                    successors,
                    predecessors: Vec::new(),
                    reconvergence: Vec::new(),
                    indirect_targets: self.indirect.get(&address).cloned().unwrap_or_default(),
                },
            );
        }
        predecessors(&mut blocks);
        blocks
    }
}
fn predecessors(blocks: &mut BTreeMap<u64, DiscoveredBlock>) {
    let edges: Vec<_> = blocks
        .values()
        .flat_map(|b| b.successors.iter().map(|&target| (b.address, target)))
        .collect();
    for (source, target) in edges {
        blocks.get_mut(&target).unwrap().predecessors.push(source);
    }
}

fn merge_type(name: N) -> u8 {
    match name {
        N::Pbk | N::Brk => 0,
        N::Pcnt | N::Cont => 1,
        _ => 2,
    }
}
fn reconvergence(blocks: &mut BTreeMap<u64, DiscoveredBlock>) {
    let pushes: Vec<_> = blocks
        .values()
        .flat_map(|b| {
            b.instructions
                .iter()
                .enumerate()
                .filter(|(_, op)| op.push())
                .map(|(i, op)| (b.address, i, *op))
        })
        .collect();
    for (start_block, start_index, push) in pushes {
        let mut visited = BTreeSet::new();
        let mut pending = vec![(start_block, start_index, Vec::<(u64, u8)>::new())];
        while let Some((address, index, mut stack)) = pending.pop() {
            if !visited.insert(address) {
                continue;
            }
            let block = &blocks[&address];
            for op in &block.instructions[index..] {
                if op.push() {
                    stack.push((executable(op.relative_target()), merge_type(op.name)));
                }
            }
            let op = block.last();
            if block.has_next() {
                pending.push((block.successors[0], 0, stack.clone()));
            }
            if op.pop() {
                while let Some((target, kind)) = stack.pop() {
                    if kind == merge_type(op.name) {
                        if stack.is_empty() {
                            let block = blocks.get_mut(&address).unwrap();
                            if !block.reconvergence.iter().any(|(p, _)| *p == push.address) {
                                block.reconvergence.push((push.address, target));
                                block.successors.push(target);
                                blocks.get_mut(&target).unwrap().predecessors.push(address);
                            }
                        } else {
                            pending.push((target, 0, stack));
                        }
                        break;
                    }
                }
            } else {
                let mut targets: Vec<_> = block
                    .successors
                    .iter()
                    .copied()
                    .filter(|&target| !block.has_next() || target != block.successors[0])
                    .collect();
                targets.sort_unstable_by(|a, b| b.cmp(a));
                for target in targets {
                    pending.push((target, 0, stack.clone()));
                }
            }
        }
    }
}

fn first_write<'a>(
    blocks: &'a BTreeMap<u64, DiscoveredBlock>,
    visited: &mut BTreeSet<u64>,
    block: u64,
    index: usize,
    register: u8,
) -> Option<(u64, usize, &'a DecodedInstruction)> {
    let mut pending = VecDeque::from([(block, index)]);
    visited.insert(block);
    while let Some((address, index)) = pending.pop_front() {
        let block = &blocks[&address];
        for i in (0..index).rev() {
            let op = &block.instructions[i];
            if op.properties & (REGISTER_DEST | SECOND_REGISTER_DEST) != 0
                && (op.word as u8 == register
                    || (op.properties & SECOND_REGISTER_DEST != 0
                        && (op.word >> 28) as u8 == register))
            {
                return Some((address, i, op));
            }
        }
        for &predecessor in &block.predecessors {
            if visited.insert(predecessor) {
                pending.push_back((predecessor, blocks[&predecessor].instructions.len()));
            }
        }
    }
    None
}
fn jump_table(
    blocks: &BTreeMap<u64, DiscoveredBlock>,
    block: &DiscoveredBlock,
) -> Option<(u32, u32)> {
    let mut visited = BTreeSet::new();
    let (address, index, ldc) = first_write(
        blocks,
        &mut visited,
        block.address,
        block.instructions.len() - 1,
        (block.last().word >> 8) as u8,
    )?;
    if ldc.name != N::Ldc || (ldc.word >> 36) & 31 != 1 || (ldc.word >> 44) & 3 != 0 {
        return None;
    }
    let offset = ((ldc.word >> 20) & 0xffff) as u32;
    let (address, index, shl) =
        first_write(blocks, &mut visited, address, index, (ldc.word >> 8) as u8)?;
    if shl.encoding != Encoding::ShlI || immediate20(shl.word) != 2 {
        return None;
    }
    let (_, _, imnmx) = first_write(blocks, &mut visited, address, index, (shl.word >> 8) as u8)?;
    if imnmx.encoding != Encoding::ImnmxI
        || imnmx.word & (1 << 48) != 0
        || (imnmx.word >> 39) & 15 != 7
    {
        return None;
    }
    Some((offset, immediate20(imnmx.word) + 1))
}
fn immediate20(word: u64) -> u32 {
    ((word >> 37) & 0x80000) as u32 | ((word >> 20) & 0x7ffff) as u32
}

pub fn discover(input: &DiscoveryInput) -> Result<DiscoveredProgram, DiscoveryError> {
    discover_with_queries(input, input)
}
pub(crate) fn discover_with_queries(
    input: &DiscoveryInput,
    queries: &dyn super::queries::CodeQueries,
) -> Result<DiscoveredProgram, DiscoveryError> {
    let mut functions = BTreeMap::new();
    let mut pending_functions = VecDeque::from([8]);
    let mut callers = BTreeMap::<u64, BTreeSet<u64>>::new();
    let mut usage = Usage::default();
    let mut cb1_data_size = 0;
    let mut cb1_offsets = BTreeSet::new();
    while let Some(entry) = pending_functions.pop_front() {
        if functions.contains_key(&entry) {
            continue;
        }
        let mut discovery = FunctionDiscovery::new(entry);
        let mut calls = Vec::new();
        let blocks = loop {
            discovery.walk(input, queries, &mut usage, &mut calls)?;
            let mut blocks = discovery.blocks();
            reconvergence(&mut blocks);
            let mut changed = false;
            for block in blocks.values() {
                let op = block.last();
                if op.name != N::Brx || discovery.indirect.contains_key(&op.address) {
                    continue;
                }
                if let Some((offset, count)) = jump_table(&blocks, block) {
                    let end = offset
                        .checked_add(
                            count
                                .checked_mul(4)
                                .ok_or(DiscoveryError::JumpTableTooLarge(count))?,
                        )
                        .ok_or(DiscoveryError::JumpTableTooLarge(count))?;
                    cb1_data_size = cb1_data_size.max(end);
                    let mut targets = Vec::new();
                    for i in 0..count {
                        cb1_offsets.insert(offset + i * 4);
                        let raw = op
                            .relative_target()
                            .wrapping_add(u64::from(queries.cb1_word(offset + i * 4)?));
                        let entry = executable(raw);
                        if !targets.iter().any(|&(address, _)| address == raw) {
                            targets.push((raw, entry));
                            discovery.target(entry);
                        }
                    }
                    discovery.indirect.insert(op.address, targets);
                    changed = true;
                }
            }
            if !changed {
                break blocks;
            }
        };
        for (caller, callee) in calls {
            callers.entry(callee).or_default().insert(caller);
            pending_functions.push_back(callee);
        }
        functions.insert(
            entry,
            DiscoveredFunction {
                address: entry,
                callers: Vec::new(),
                blocks: blocks.into_values().collect(),
            },
        );
    }
    for (&entry, function) in &mut functions {
        function.callers = callers
            .remove(&entry)
            .unwrap_or_default()
            .into_iter()
            .collect();
    }
    let code_size = functions
        .values()
        .flat_map(|f| f.blocks.iter().map(|b| b.end_address))
        .max()
        .unwrap_or(0);
    Ok(DiscoveredProgram {
        functions: functions.into_values().collect(),
        usage,
        code_size,
        cb1_data_size,
        cb1_offsets: cb1_offsets.into_iter().collect(),
    })
}
