use super::super::super::CompileError;
use crate::{
    a64::{Branch, Instruction},
    guest::{
        DecodedInstruction, ExecutionMode, NativeBoundary, SemanticOptions, Semantics,
        a32::{A32Instruction, flow::Flow},
    },
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone)]
pub(in crate::x86_64::compiler) struct GuestBlock {
    pub(in crate::x86_64::compiler) pc: u64,
    end: u64,
    pub(in crate::x86_64::compiler) instructions: Vec<(u64, DecodedInstruction)>,
    pub(in crate::x86_64::compiler) successors: Vec<u64>,
}

pub(in crate::x86_64::compiler) fn next(pc: u64, decoded: DecodedInstruction) -> u64 {
    if decoded.mode() == ExecutionMode::A64 {
        pc.wrapping_add(u64::from(decoded.size()))
    } else {
        u64::from((pc as u32).wrapping_add(u32::from(decoded.size())))
    }
}

pub(super) fn single(pc: u64, decoded: DecodedInstruction) -> GuestBlock {
    GuestBlock {
        pc,
        end: next(pc, decoded),
        instructions: vec![(pc, decoded)],
        successors: Vec::new(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::x86_64::compiler) enum Discovery {
    Standalone,
    Linked,
}

pub(in crate::x86_64::compiler) fn discover(
    base: u64,
    entry: u64,
    mode: ExecutionMode,
    bytes: &[u8],
    options: SemanticOptions,
) -> Result<Vec<GuestBlock>, CompileError> {
    discover_with_policy(
        base,
        entry,
        mode,
        bytes,
        options,
        Discovery::Standalone,
        u32::MAX,
    )
    .map(|(blocks, _)| blocks)
}

pub(in crate::x86_64::compiler) fn discover_linked(
    base: u64,
    entry: u64,
    mode: ExecutionMode,
    bytes: &[u8],
    options: SemanticOptions,
    static_limit: u32,
) -> Result<(Vec<GuestBlock>, Vec<u64>), CompileError> {
    discover_with_policy(
        base,
        entry,
        mode,
        bytes,
        options,
        Discovery::Linked,
        static_limit,
    )
}

fn discover_with_policy(
    base: u64,
    entry: u64,
    mode: ExecutionMode,
    bytes: &[u8],
    options: SemanticOptions,
    policy: Discovery,
    static_limit: u32,
) -> Result<(Vec<GuestBlock>, Vec<u64>), CompileError> {
    let read = |pc: u64| {
        let offset = usize::try_from(pc.wrapping_sub(base)).map_err(|_| ())?;
        let raw = bytes
            .get(offset..offset.checked_add(4).ok_or(())?)
            .ok_or(())?;
        Ok(u32::from_le_bytes(raw.try_into().unwrap()))
    };
    // The captured bytes stand for the mapped memory the capture read.
    let mapped = |pc: u64| {
        pc.checked_sub(base)
            .is_some_and(|offset| offset < bytes.len() as u64)
    };
    discover_from_with_policy(
        entry,
        mode,
        options,
        read,
        mapped,
        policy,
        Unreadable::EndsBlock,
        static_limit,
    )
    .map_err(|failure| match failure {
        DecodeFailure::Fetch { address, error: () } => CompileError::ControlFlow {
            address,
            reason: "instruction outside the captured bytes",
        },
        DecodeFailure::Graph(error) => error,
    })
}

/// Why a decode produced no graph.
pub(in crate::x86_64::compiler) enum DecodeFailure<E> {
    /// A word the fill decodes could not be read; the decode fails.
    Fetch {
        address: u64,
        error: E,
    },
    Graph(CompileError),
}

pub(in crate::x86_64::compiler) fn discover_from_linked<E>(
    entry: u64,
    mode: ExecutionMode,
    options: SemanticOptions,
    static_limit: u32,
    read: impl FnMut(u64) -> Result<u32, E>,
    mapped: impl Fn(u64) -> bool,
) -> Result<(Vec<GuestBlock>, Vec<u64>), DecodeFailure<E>> {
    discover_from_with_policy(
        entry,
        mode,
        options,
        read,
        mapped,
        Discovery::Linked,
        Unreadable::Fails,
        static_limit,
    )
}

/// What an unreadable word inside a fill means.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Unreadable {
    /// Captured bytes end where their capture ended.
    EndsBlock,
    /// An unreadable word fails the decode.
    Fails,
}

fn terminal(value: DecodedInstruction, policy: Discovery) -> bool {
    match policy {
        Discovery::Standalone => value.ends_block(),
        Discovery::Linked => {
            value.native_boundary() != NativeBoundary::Continue && !is_cache_invalidation(value)
        }
    }
}

pub(super) fn is_cache_invalidation(value: DecodedInstruction) -> bool {
    matches!(
        value.semantics(),
        Semantics::System(crate::guest::system::SystemInstruction::Cache { id: 0x5ba9, .. })
    )
}

/// Blocks are created breadth-first and filled up to the next block or exit already listed. A block
/// created once more than `static_limit` instructions are decoded, or at an address that is not
/// `mapped`, is an exit; an exit later found inside a decoded block splits it.
#[expect(
    clippy::too_many_arguments,
    reason = "discovery combines decoding policy with separate fallible fetch and mapping callbacks"
)]
fn discover_from_with_policy<E>(
    entry: u64,
    mode: ExecutionMode,
    options: SemanticOptions,
    mut read: impl FnMut(u64) -> Result<u32, E>,
    mapped: impl Fn(u64) -> bool,
    policy: Discovery,
    unreadable: Unreadable,
    static_limit: u32,
) -> Result<(Vec<GuestBlock>, Vec<u64>), DecodeFailure<E>> {
    if static_limit == 0 {
        return Err(DecodeFailure::Graph(CompileError::ControlFlow {
            address: entry,
            reason: "empty instruction limit",
        }));
    }
    if let Err(error) = read(entry) {
        return Err(DecodeFailure::Fetch {
            address: entry,
            error,
        });
    }
    let mut blocks: BTreeMap<u64, GuestBlock> = BTreeMap::new();
    // Every created block start, and whether it was created as an exit.
    let mut created = BTreeMap::from([(entry, false)]);
    // Dequeued exits that no decoded block covers; they bound later fills.
    let mut exits = BTreeSet::new();
    let mut queue = VecDeque::from([entry]);
    // Instructions decoded into filled blocks.
    let mut ops_count = 0usize;
    let mut returns = BTreeSet::new();
    let mut indirect = BTreeSet::new();
    while let Some(start) = queue.pop_front() {
        let covering = blocks
            .range(..start)
            .next_back()
            .and_then(|(pc, block)| (block.end > start).then_some(*pc));
        if let Some(left_address) = covering {
            let left = blocks.get_mut(&left_address).unwrap();
            // A split advances to the next existing opcode. A target inside the final opcode fails
            // because no suffix remains.
            let split = left.instructions.partition_point(|(pc, _)| *pc < start);
            if split == left.instructions.len() {
                return Err(DecodeFailure::Graph(CompileError::ControlFlow {
                    address: start,
                    reason: "block split has no instruction suffix",
                }));
            }
            let right = GuestBlock {
                pc: start,
                end: std::mem::replace(&mut left.end, start),
                instructions: left.instructions.split_off(split),
                successors: std::mem::replace(&mut left.successors, vec![start]),
            };
            if indirect.remove(&left_address) {
                indirect.insert(start);
            }
            blocks.insert(start, right);
            continue;
        }
        if created[&start] {
            exits.insert(start);
            continue;
        }
        let limit = [
            blocks.range(start..).next().map(|(pc, _)| *pc),
            exits.range(start..).next().copied(),
        ]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(u64::MAX);
        let mut pc = start;
        let mut instructions = Vec::new();
        let mut successors = vec![];
        let mut call_return = None;
        let mut it_remaining = 0u8;
        while pc < limit || it_remaining != 0 {
            // An IT group may continue across a block boundary. Its remaining
            // condition lives in state.
            let word = match read(pc) {
                Ok(word) => word,
                Err(_) if unreadable == Unreadable::EndsBlock => break,
                Err(error) => return Err(DecodeFailure::Fetch { address: pc, error }),
            };
            let decoded = DecodedInstruction::decode_opcode(mode, word, options);
            instructions.push((pc, decoded));
            let in_it = it_remaining != 0;
            // The fill advances its 64-bit decode address independently of the A32 guest-visible
            // pipeline/register PC arithmetic.
            let following = pc.wrapping_add(u64::from(decoded.size()));
            if let Semantics::A32(A32Instruction::Flow(Flow::It(value))) = decoded.semantics() {
                let mut mask = value & 15;
                it_remaining = 1;
                while mask & 7 != 0 {
                    mask <<= 1;
                    it_remaining += 1;
                }
            } else {
                it_remaining = it_remaining.saturating_sub(1);
            }
            if terminal(decoded, policy) {
                let (mut targets, call, dynamic) = targets(pc, decoded);
                // A Thumb B outside an IT block is unconditional and has no next block. Inside one,
                // the skipped path keeps the next instruction as successor and falls through to
                // the next emitted block.
                if !in_it && unconditional_thumb_branch(decoded) {
                    targets.retain(|target| *target != following);
                }
                successors = targets;
                if call {
                    returns.insert(following);
                    call_return = Some(following);
                }
                if policy == Discovery::Linked {
                    if is_host_call(decoded) && !is_recursive_call(entry, pc, decoded) {
                        successors = vec![following];
                    } else {
                        if call {
                            if is_recursive_call(entry, pc, decoded) {
                                // Predicated calls also retain their skipped-instruction edge.
                                successors.retain(|target| *target == following);
                                successors.push(entry);
                            } else {
                                successors.clear();
                            }
                        }
                        // A conditional A32 indirect branch keeps its next block.
                        if dynamic && decoded.condition() >= 14 {
                            successors.clear();
                        }
                    }
                } else if dynamic {
                    indirect.insert(start);
                }
                pc = following;
                break;
            }
            pc = following;
        }
        if instructions.is_empty() {
            exits.insert(start);
            continue;
        }
        ops_count += instructions.len();
        if !instructions
            .last()
            .is_some_and(|(_, value)| terminal(*value, policy))
        {
            successors = vec![pc];
        }
        successors.dedup();
        // Blocks are created for the branch target, then the next address (a call's continuation
        // is the caller's next block).
        for target in successors.iter().copied().chain(call_return) {
            if let std::collections::btree_map::Entry::Vacant(slot) = created.entry(target) {
                slot.insert(ops_count > static_limit as usize || !mapped(target));
                queue.push_back(target);
            }
        }
        blocks.insert(
            start,
            GuestBlock {
                pc: start,
                end: pc,
                instructions,
                successors,
            },
        );
    }
    trim_tail_calls(entry, &mut blocks, &mut exits).map_err(DecodeFailure::Graph)?;
    indirect.retain(|pc| blocks.contains_key(pc));
    Ok((
        finish_blocks(blocks, returns, indirect, policy),
        exits.into_iter().collect(),
    ))
}

// Keeps the contiguous function surrounding the entry: blocks outside it are dropped and branches
// to them become exits. Exit blocks participate in sorted order but contribute no instruction
// extent.
fn trim_tail_calls(
    entry: u64,
    blocks: &mut BTreeMap<u64, GuestBlock>,
    exits: &mut BTreeSet<u64>,
) -> Result<(), CompileError> {
    const ALLOWANCE: u64 = 4;
    let mut ranges: Vec<_> = blocks
        .values()
        .map(|block| (block.pc, block.end))
        .chain(exits.iter().map(|pc| (*pc, *pc)))
        .collect();
    ranges.sort_unstable_by_key(|(pc, _)| *pc);
    let entry_index = ranges
        .binary_search_by_key(&entry, |(pc, _)| *pc)
        .map_err(|_| CompileError::ControlFlow {
            address: entry,
            reason: "function entry is not contained in a decoded block",
        })?;
    let mut first = entry_index;
    let mut last = entry_index;
    while last + 1 < ranges.len() && ranges[last].1 >= ranges[last + 1].0.wrapping_sub(ALLOWANCE) {
        last += 1;
    }
    while first != 0 && ranges[first].0 <= ranges[first - 1].1.wrapping_add(ALLOWANCE) {
        first -= 1;
    }
    if first == 0 && last + 1 == ranges.len() {
        return Ok(());
    }
    let start = ranges[first].0;
    let end = ranges[last].1;
    let last_start = ranges[last].0;
    for block in blocks.range(start..=last_start).map(|(_, block)| block) {
        if let Some((pc, decoded)) = block.instructions.last()
            && let Some(target) = immediate_branch_target(*pc, *decoded)
            && let Some(target_end) = blocks
                .get(&target)
                .map(|block| block.end)
                .or_else(|| exits.contains(&target).then_some(target))
            && (target > end || target_end < start)
        {
            exits.insert(target);
        }
    }
    blocks.retain(|pc, _| start <= *pc && *pc <= last_start && !exits.contains(pc));
    Ok(())
}

fn unconditional_thumb_branch(value: DecodedInstruction) -> bool {
    value.mode() == ExecutionMode::Thumb
        && value.condition() >= 14
        && matches!(
            value.semantics(),
            Semantics::A32(A32Instruction::Flow(Flow::Direct { link: false, .. }))
        )
}

fn immediate_branch_target(pc: u64, decoded: DecodedInstruction) -> Option<u64> {
    let immediate = matches!(
        decoded.a64_fast(),
        Some(Instruction::Branch(
            Branch::Direct { link: false, .. }
                | Branch::Conditional { .. }
                | Branch::Compare { .. }
                | Branch::Test { .. }
        ))
    ) || matches!(
        decoded.semantics(),
        Semantics::A32(A32Instruction::Flow(
            Flow::Direct {
                link: false,
                exchange: false,
                ..
            } | Flow::Compare { .. }
        ))
    );
    immediate.then(|| targets(pc, decoded).0[0])
}

// Sorted fallthrough and indirect-return edges need the completed block map.
fn finish_blocks(
    mut blocks: BTreeMap<u64, GuestBlock>,
    returns: BTreeSet<u64>,
    indirect: BTreeSet<u64>,
    policy: Discovery,
) -> Vec<GuestBlock> {
    let addresses: BTreeSet<_> = blocks.keys().copied().collect();
    // Labels are emitted in sorted block order without an explicit jump after ordinary
    // instructions. An overlapping Thumb opcode can therefore fall through to a block before its
    // sequential instruction address.
    for block in blocks.values_mut() {
        if block
            .instructions
            .last()
            .is_some_and(|(_, value)| !terminal(*value, policy))
        {
            block.successors = addresses
                .range((
                    std::ops::Bound::Excluded(block.pc),
                    std::ops::Bound::Unbounded,
                ))
                .next()
                .copied()
                .filter(|next| policy == Discovery::Standalone || *next <= block.end)
                .into_iter()
                .collect();
        }
    }
    for pc in indirect {
        let block = blocks.get_mut(&pc).unwrap();
        block
            .successors
            .extend(returns.iter().filter(|pc| addresses.contains(pc)).copied());
    }
    for block in blocks.values_mut() {
        block.successors.retain(|pc| addresses.contains(pc));
        block.successors.sort_unstable();
        block.successors.dedup();
    }
    blocks.into_values().collect()
}

fn targets(pc: u64, value: DecodedInstruction) -> (Vec<u64>, bool, bool) {
    let following = next(pc, value);
    if let Some(Instruction::Branch(branch)) = value.a64_fast() {
        return match branch {
            Branch::Direct { offset, link } => (vec![pc.wrapping_add_signed(offset)], link, false),
            Branch::Conditional { offset, .. }
            | Branch::Compare { offset, .. }
            | Branch::Test { offset, .. } => (
                vec![pc.wrapping_add_signed(offset), following],
                false,
                false,
            ),
            Branch::Register { link, .. } => (vec![], link, true),
        };
    }
    if let Semantics::A32(A32Instruction::Flow(flow)) = value.semantics() {
        match flow {
            Flow::Direct {
                offset,
                link,
                exchange,
                aligned,
            } => {
                let base = (pc as u32).wrapping_add(if value.mode() == ExecutionMode::Thumb {
                    4
                } else {
                    8
                });
                let base = if aligned { base & !3 } else { base };
                let mut result = if exchange {
                    vec![]
                } else {
                    vec![(i64::from(base) + i64::from(offset)) as u64]
                };
                if value.condition() < 14 || value.mode() == ExecutionMode::Thumb {
                    result.push(following);
                }
                return (result, link, false);
            }
            Flow::Register { link, .. } => return (vec![following], link, true),
            Flow::Compare { offset, .. } => {
                let target = (pc as i32).wrapping_add(4).wrapping_add(offset as i32);
                return (vec![i64::from(target) as u64, following], false, false);
            }
            Flow::It(_) | Flow::Adr { .. } => {}
        }
    }
    if let Some(event) = value.trap_event(pc) {
        return (
            if matches!(event, crate::guest::GuestEvent::SupervisorCall { .. }) {
                vec![following]
            } else {
                vec![]
            },
            false,
            false,
        );
    }
    // IC IVAU continues in the current compiled unit after invalidation.
    if matches!(
        value.semantics(),
        Semantics::System(crate::guest::system::SystemInstruction::Cache { id: 0x5ba9, .. })
    ) {
        return (vec![following], false, false);
    }
    // DC ZVA retains its checked whole-instruction boundary.
    if matches!(
        value.semantics(),
        Semantics::System(crate::guest::system::SystemInstruction::Cache { id: 0x5ba1, .. })
    ) {
        return (vec![], false, false);
    }
    (vec![following], false, value.ends_block())
}

pub(super) fn is_call(value: DecodedInstruction) -> bool {
    matches!(
        value.a64_fast(),
        Some(Instruction::Branch(
            Branch::Direct { link: true, .. } | Branch::Register { link: true, .. }
        ))
    ) || matches!(
        value.semantics(),
        Semantics::A32(A32Instruction::Flow(
            Flow::Direct { link: true, .. } | Flow::Register { link: true, .. }
        ))
    )
}

/// Immediate calls to the entry reuse its label, including A32 link/exchange.
pub(super) fn is_recursive_call(entry: u64, pc: u64, value: DecodedInstruction) -> bool {
    is_host_call(value)
        && external_keys(pc, value)
            .first()
            .is_some_and(|(address, _)| *address == entry)
}

/// Known external PCs are guest symbols.
pub(super) fn external_keys(pc: u64, value: DecodedInstruction) -> Vec<(u64, ExecutionMode)> {
    let mode = value.mode();
    if value.trap_event(pc).is_some() {
        return vec![];
    }
    if matches!(
        value.a64_fast(),
        Some(Instruction::Branch(Branch::Register { .. }))
    ) || matches!(
        value.semantics(),
        Semantics::A32(A32Instruction::Flow(Flow::Register { .. }))
    ) {
        return vec![];
    }
    if let Semantics::A32(A32Instruction::Flow(Flow::Direct {
        offset,
        exchange: true,
        aligned,
        ..
    })) = value.semantics()
    {
        let visible = (pc as u32).wrapping_add(if mode == ExecutionMode::Thumb { 4 } else { 8 });
        let base = if aligned { visible & !3 } else { visible };
        let target = (i64::from(base) + i64::from(offset)) as u64;
        let target_mode = if mode == ExecutionMode::Thumb {
            ExecutionMode::Arm
        } else {
            ExecutionMode::Thumb
        };
        return vec![(target, target_mode), (next(pc, value), mode)];
    }
    targets(pc, value)
        .0
        .into_iter()
        .map(|address| (address, mode))
        .collect()
}

pub(in crate::x86_64::compiler) fn symbolic_targets(
    entry: u64,
    blocks: &[GuestBlock],
) -> Vec<(u64, ExecutionMode)> {
    let addresses: std::collections::HashSet<_> = blocks.iter().map(|block| block.pc).collect();
    let mut result = Vec::new();
    for block in blocks {
        if let Some((pc, decoded)) = block.instructions.last() {
            result.extend(
                external_keys(*pc, *decoded)
                    .into_iter()
                    .filter(|(target, mode)| {
                        (is_call(*decoded) && !is_recursive_call(entry, *pc, *decoded))
                            || *mode != decoded.mode()
                            || !addresses.contains(target)
                    }),
            );
        }
    }
    result.sort_unstable_by_key(|(address, mode)| (*address, *mode as u8));
    result.dedup();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_transfer_families_share_admission_with_continuation() {
        for (mode, memory, suffix) in [
            (ExecutionMode::A64, 0xf9400020u32, 0x91000400u32),
            (ExecutionMode::A64, 0xc85f7c20, 0x91000400),
            (ExecutionMode::A64, 0x4cdf7020, 0x91000400),
            (ExecutionMode::Arm, 0xe5910000, 0xe2800001),
            (ExecutionMode::Arm, 0xe1910f9f, 0xe2800001),
            (ExecutionMode::Arm, 0xecb10a02, 0xe2800001),
            (ExecutionMode::Thumb, 0x00006808, 0x00003001),
        ] {
            let size = crate::guest::instruction_size(mode, memory) as usize;
            let mut bytes = memory.to_le_bytes()[..size].to_vec();
            bytes.extend(suffix.to_le_bytes());
            let blocks = discover_linked(
                0x1000,
                0x1000,
                mode,
                &bytes,
                SemanticOptions::SSE2_FAST_FP,
                2,
            )
            .unwrap()
            .0;
            assert_eq!(blocks.len(), 1, "{mode:?}/{memory:08x}");
            assert_eq!(blocks[0].instructions.len(), 2);
            assert_eq!(blocks[0].instructions[1].0, 0x1000 + size as u64);
            assert!(blocks[0].successors.is_empty());
            assert_eq!(
                symbolic_targets(0x1000, &blocks),
                [(
                    next(0x1000 + size as u64, blocks[0].instructions[1].1),
                    mode
                )]
            );
        }
    }

    #[test]
    fn the_limit_applies_when_a_block_is_created() {
        // CBZ x0,+8; three ADDs; B -4. The target is filled first, then
        // its backward edge splits that block after the fallthrough is filled.
        let bytes: Vec<_> = [
            0xb4000040u32,
            0x91000421,
            0x91000442,
            0x91000463,
            0x17ffffff,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        let blocks = discover_linked(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            &bytes,
            SemanticOptions::SSE2_FAST_FP,
            5,
        )
        .unwrap()
        .0;
        let starts: BTreeSet<_> = blocks
            .iter()
            .flat_map(|block| block.instructions.iter().map(|(pc, _)| *pc))
            .collect();
        assert_eq!(
            starts,
            BTreeSet::from([0x1000, 0x1004, 0x1008, 0x100c, 0x1010])
        );
        let fallthrough = blocks.iter().find(|block| block.pc == 0x1004).unwrap();
        assert_eq!(fallthrough.successors, [0x1008]);
        let split = blocks.iter().find(|block| block.pc == 0x100c).unwrap();
        assert_eq!(split.instructions.len(), 2);
        assert_eq!(split.successors, [0x100c]);
        let limited = discover_linked(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            &bytes,
            SemanticOptions::SSE2_FAST_FP,
            4,
        )
        .unwrap()
        .0;
        // The fallthrough and the split target were created with at most four instructions
        // decoded, so both are blocks.
        assert_eq!(
            limited
                .iter()
                .map(|block| block.instructions.len())
                .sum::<usize>(),
            5
        );
        assert!(symbolic_targets(0x1000, &limited).is_empty());
        // The wide Thumb branch targets its own second half; the instruction
        // limit must not hide the invalid split.
        assert!(matches!(
            discover_linked(
                0x1000,
                0x1000,
                ExecutionMode::Thumb,
                &0xbffff7ffu32.to_le_bytes(),
                SemanticOptions::SSE2_FAST_FP,
                1
            ),
            Err(CompileError::ControlFlow {
                address: 0x1002,
                reason: "block split has no instruction suffix"
            })
        ));
    }
}

/// Calls that keep the native caller. A32 register BLX is one only in Arm state and
/// unconditional; a conditional or Thumb one takes the BX path.
pub(super) fn is_host_call(value: DecodedInstruction) -> bool {
    matches!(
        value.a64_fast(),
        Some(Instruction::Branch(
            Branch::Direct { link: true, .. } | Branch::Register { link: true, .. }
        ))
    ) || matches!(
        value.semantics(),
        Semantics::A32(A32Instruction::Flow(Flow::Direct { link: true, .. }))
    ) || is_register_call(value)
}

/// An unconditional Arm-state BLX (register) whose target is not the PC.
pub(super) fn is_register_call(value: DecodedInstruction) -> bool {
    value.mode() == ExecutionMode::Arm
        && value.condition() >= super::ir::CONDITION_ALWAYS
        && matches!(
            value.semantics(),
            Semantics::A32(A32Instruction::Flow(Flow::Register { register, link: true }))
                if register != 15
        )
}

/// Return hints that select host RET: A64 RET, RETAA, RETAB and register branches from X30; A32
/// transfers from LR, load multiples and writeback loads from SP. Other computed transfers
/// tail-call.
pub(super) fn is_native_return(value: DecodedInstruction) -> bool {
    if value.native_boundary() != NativeBoundary::Flow {
        return false;
    }
    if value.mode() == ExecutionMode::A64 {
        // RET, RETAA and RETAB share opc (bits 24:21) 0b0010.
        const RETURN_OPC: u32 = 0b0010;
        return matches!(
            value.a64_fast(),
            Some(Instruction::Branch(Branch::Register { register, link: false }))
                if register == 30 || (value.word() >> 21) & 15 == RETURN_OPC
        );
    }
    use crate::guest::a32::{alu::Operand, memory::MemoryInstruction};
    match value.semantics() {
        Semantics::A32(A32Instruction::Flow(Flow::Register {
            register: 14,
            link: false,
        })) => true,
        Semantics::A32(A32Instruction::Alu(alu)) => matches!(
            alu.operand,
            Operand::Register(14) | Operand::Shift { register: 14, .. }
        ),
        Semantics::A32(A32Instruction::Memory(MemoryInstruction::Multiple { .. })) => true,
        Semantics::A32(A32Instruction::Memory(MemoryInstruction::Single {
            base: 13,
            index: false,
            writeback: true,
            ..
        })) => true,
        _ => false,
    }
}

#[cfg(test)]
mod native_flow_tests {
    use super::*;

    #[test]
    fn native_return_hints_and_host_calls_follow_the_encoding() {
        for (mode, word, call, returns) in [
            (ExecutionMode::A64, 0x9400_0008, true, false),
            (ExecutionMode::A64, 0xd63f_0000, true, false),
            (ExecutionMode::A64, 0xd65f_0000, false, true),
            (ExecutionMode::A64, 0xd61f_03c0, false, true),
            (ExecutionMode::A64, 0xd61f_0000, false, false),
            (ExecutionMode::Arm, 0xe12f_ff3e, true, false),
            (ExecutionMode::Arm, 0xe12f_ff1e, false, true),
            (ExecutionMode::Arm, 0xe1a0_f00e, false, true),
            (ExecutionMode::Thumb, 0x4770, false, true),
            (ExecutionMode::Thumb, 0xbd00, false, true),
        ] {
            let decoded = DecodedInstruction::decode(mode, word).unwrap();
            assert_eq!(
                (is_host_call(decoded), is_native_return(decoded)),
                (call, returns)
            );
        }
    }
}
