//! Discovery of reachable instructions and their lowering into one control
//! flow graph. Each guarded instruction becomes a conditional block, so the
//! guard precedes every register, predicate and memory effect.
use super::decode::{self, Decoded, Instruction, Operation};
use super::fields::Predicate;
use super::frames::{Exit, Frames, Instance};
use super::subgroup::WARP_SIZE;
use super::{Context, at_exit, atomic, attribute, jump_table, memory};
use super::{INSTRUCTION_BYTES, unsupported};
use crate::cfg::{Block, ControlFlowGraph, Terminator};
use crate::context::{AssembledFunction, AssembledProgram, FunctionRegisters};
use crate::ir::{Builder, Opcode, Value};
use crate::queries::CodeQueries;
use crate::spirv::ShaderError;
use crate::{Stage, Usage};
use rspirv::spirv::{MemorySemantics, Scope};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

struct Record {
    address: u64,
    end: u64,
    words: [u64; 2],
    decoded: Decoded,
    /// The targets of an indirect branch, from its jump table.
    targets: Vec<u64>,
    /// Where the proof of an indirect branch's table bound lies.
    table_proof: Option<jump_table::Proof>,
}

impl Record {
    fn never(&self) -> bool {
        self.decoded.guard.is_constant(false)
    }

    /// Whether the instruction runs, or for a branch is taken, on every
    /// invocation that reaches it.
    fn always(&self) -> bool {
        self.decoded.guard.is_constant(true)
            && match self.decoded.instruction {
                Instruction::Branch {
                    condition,
                    convergence,
                    ..
                } => condition.is_constant(true) && convergence.is_none(),
                Instruction::Exit { condition } => condition.is_constant(true),
                _ => true,
            }
    }

    /// The instructions control can reach next. A call's second successor
    /// is its return site, which the callee's return reaches.
    fn successors(&self) -> [Option<u64>; 2] {
        match self.decoded.instruction {
            Instruction::Branch { target, .. } if !self.never() => {
                [Some(target), (!self.always()).then_some(self.end)]
            }
            Instruction::Call { target, .. } if !self.never() => [Some(target), Some(self.end)],
            Instruction::Exit { .. }
            | Instruction::Kill
            | Instruction::Return { .. }
            | Instruction::IndirectBranch { .. }
                if self.always() =>
            {
                [None; 2]
            }
            _ => [Some(self.end), None],
        }
    }

    /// The successors and, unless the instruction never runs, the targets of
    /// an indirect branch.
    fn reachable(&self) -> impl Iterator<Item = u64> + '_ {
        let targets = if self.never() { &[][..] } else { &self.targets };
        self.successors()
            .into_iter()
            .flatten()
            .chain(targets.iter().copied())
    }

    fn ends_block(&self) -> bool {
        matches!(
            self.decoded.instruction,
            Instruction::Branch { .. }
                | Instruction::IndirectBranch { .. }
                | Instruction::Call { .. }
                | Instruction::Return { .. }
                | Instruction::Exit { .. }
                | Instruction::Kill
        )
    }
}

struct GuestBlock {
    instructions: Range<usize>,
    successors: [Option<usize>; 2],
    /// The address and block of each target of an ending indirect branch.
    targets: Vec<(u64, usize)>,
}

/// A discovered program: its reachable instructions in address order, the
/// stage features and attributes they use, and the end of its code.
pub(crate) struct Program {
    records: Vec<Record>,
    usage: Usage,
    extent: u64,
    /// The byte offsets of the compiler constant bank words that jump tables
    /// occupy, in order.
    compiler_constants: Vec<u32>,
}

impl std::fmt::Debug for Program {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Program")
            .field("instructions", &self.records.len())
            .field("usage", &self.usage)
            .field("extent", &self.extent)
            .finish()
    }
}

impl Program {
    /// Discovers the program of a stage whose header declares the user
    /// inputs `declared_inputs` (see `GraphicsHeader::declared_input_components`).
    pub(crate) fn discover(
        queries: &dyn CodeQueries,
        context: Context<'_>,
        stage: Stage,
        declared_inputs: u128,
    ) -> Result<Self, ShaderError> {
        let (records, compiler_constants) = discover(queries, context)?;
        let mut usage = Usage::default();
        let mut reads_warp = false;
        for record in records.iter().filter(|record| !record.never()) {
            match &record.decoded.instruction {
                Instruction::Operation(operation) => {
                    operation.usage(&mut usage, stage, declared_inputs);
                    reads_warp |= operation.reads_warp();
                }
                Instruction::Branch {
                    convergence: Some(_),
                    ..
                } => usage.features |= Usage::SUBGROUP,
                _ => {}
            }
        }
        // The lowerings address the warp's 32 lanes within one host
        // subgroup, which a narrower subgroup cannot hold. A wider subgroup
        // holds several warps. Where the host cannot create a compute stage
        // with subgroups of the warp's width (`SubgroupWidth::Warp`), the
        // subgroup barriers of the matrix multiply-adds' fragment exchange
        // may then run while another warp of the subgroup is on a different
        // path. The translation assumes the host waits only for the
        // subgroup's invocations that reach the barrier, as RADV does, where
        // a subgroup is one hardware wave; Vulkan does not guarantee it.
        if (reads_warp || usage.features & Usage::SUBGROUP != 0)
            && context.host.subgroup_size < WARP_SIZE
        {
            return Err(ShaderError::UnsupportedState(
                "host subgroup narrower than the 32-lane guest warp",
            ));
        }
        Ok(Self {
            extent: records.last().expect("discovery includes the entry").end,
            records,
            usage,
            compiler_constants,
        })
    }

    /// The bytes of the compiler constant bank through the last jump table
    /// word.
    pub(crate) fn compiler_constant_bytes(&self) -> u32 {
        self.compiler_constants
            .last()
            .map_or(0, |offset| offset + 4)
    }

    pub(crate) fn compiler_constant_offsets(&self) -> &[u32] {
        &self.compiler_constants
    }

    pub(crate) fn usage(&self) -> &Usage {
        &self.usage
    }

    pub(crate) fn usage_mut(&mut self) -> &mut Usage {
        &mut self.usage
    }

    /// The byte length of the code through the last reachable instruction.
    pub(crate) fn code_size(&self) -> u64 {
        self.extent
    }

    pub(crate) fn assemble(&self, context: Context<'_>) -> Result<AssembledProgram, ShaderError> {
        let blocks = guest_blocks(&self.records);
        let frames = Frames::expand(&exits(&self.records, &blocks)).map_err(|recursion| {
            let record = &self.records[blocks[recursion.block].instructions.end - 1];
            unsupported(record.address, record.words)
        })?;
        let (graph, warnings) = emit(&self.records, &blocks, &frames, context)?;
        Ok(AssembledProgram {
            functions: vec![AssembledFunction { graph, warnings }],
            registers: vec![FunctionRegisters {
                inputs: Vec::new(),
                outputs: Vec::new(),
            }],
        })
    }
}

/// The reachable instructions in address order, and the compiler constant
/// words their jump tables read.
fn discover(
    queries: &dyn CodeQueries,
    context: Context<'_>,
) -> Result<(Vec<Record>, Vec<u32>), ShaderError> {
    let mut records = BTreeMap::new();
    let mut constants = BTreeSet::new();
    let mut pending = vec![0u64];
    let handler = at_exit::Handler::find(queries)?;
    // Jump tables are found from the instructions before their branch, so
    // they are resolved once everything reachable without them is known.
    while !pending.is_empty() {
        while let Some(address) = pending.pop() {
            if let std::collections::btree_map::Entry::Vacant(entry) = records.entry(address) {
                let record = entry.insert(decode_at(queries, address, context, handler)?);
                pending.extend(record.reachable());
            }
        }
        let unresolved: Vec<u64> = records
            .values()
            .filter(|record| {
                matches!(
                    record.decoded.instruction,
                    Instruction::IndirectBranch { .. }
                ) && !record.never()
                    && record.targets.is_empty()
            })
            .map(|record| record.address)
            .collect();
        if unresolved.is_empty() {
            continue;
        }
        let jumps = jumps(&records);
        for address in unresolved {
            let (targets, proof) = jump_targets(
                &records,
                &jumps,
                &records[&address],
                queries,
                context,
                &mut constants,
            )?;
            pending.extend(&targets);
            let record = records.get_mut(&address).expect("the branch is discovered");
            record.targets = targets;
            record.table_proof = Some(proof);
        }
        // A table whose bound the round's edges bypass fails at its branch
        // before its targets are decoded.
        verify_table_bounds(&records)?;
    }
    jump_calls_without_return(&mut records);
    verify_table_bounds(&records)?;
    Ok((
        records.into_values().collect(),
        constants.into_iter().collect(),
    ))
}

/// Turns calls without a reachable return into branches. For a
/// `CALL.REL.NOINC`, guarded or not, only a return in its own frame counts:
/// a return inside a callee it calls in turn goes to that call's site. The
/// guest compiler uses such calls as loop exits. Rewriting a nested call can
/// make its return site unreachable.
fn jump_calls_without_return(records: &mut BTreeMap<u64, Record>) {
    loop {
        let jumps: Vec<(u64, u64)> = records
            .values()
            .filter(|record| !record.never())
            .filter_map(|record| {
                let Instruction::Call {
                    target,
                    no_increment,
                } = record.decoded.instruction
                else {
                    return None;
                };
                let calls = if no_increment {
                    CallTargets::Skip
                } else {
                    CallTargets::Enter
                };
                (!reaches_return(records, target, calls)).then_some((record.address, target))
            })
            .collect();
        if jumps.is_empty() {
            return;
        }
        for (address, target) in jumps {
            records
                .get_mut(&address)
                .expect("the call is discovered")
                .decoded
                .instruction = Instruction::Branch {
                target,
                condition: Predicate::TRUE,
                convergence: None,
            };
        }
        let reachable: BTreeSet<_> = reachable_from(records, 0, CallTargets::Enter)
            .map(|record| record.address)
            .collect();
        records.retain(|address, _| reachable.contains(address));
    }
}

fn reaches_return(records: &BTreeMap<u64, Record>, start: u64, calls: CallTargets) -> bool {
    reachable_from(records, start, calls).any(|record| {
        matches!(record.decoded.instruction, Instruction::Return { .. })
            && (matches!(calls, CallTargets::Enter) || !record.never())
    })
}

#[derive(Clone, Copy)]
enum CallTargets {
    Enter,
    Skip,
}

/// The discovered instructions control reaches from `start`.
fn reachable_from(
    records: &BTreeMap<u64, Record>,
    start: u64,
    calls: CallTargets,
) -> impl Iterator<Item = &Record> {
    let mut reached = BTreeSet::new();
    let mut pending = vec![start];
    std::iter::from_fn(move || {
        while let Some(address) = pending.pop() {
            if reached.insert(address) {
                let record = &records[&address];
                if matches!(calls, CallTargets::Skip)
                    && matches!(record.decoded.instruction, Instruction::Call { .. })
                {
                    pending.push(record.end);
                } else {
                    pending.extend(record.reachable());
                }
                return Some(record);
            }
        }
        None
    })
}

fn decode_at(
    queries: &dyn CodeQueries,
    address: u64,
    context: Context<'_>,
    handler: Option<at_exit::Handler>,
) -> Result<Record, ShaderError> {
    let end = address
        .checked_add(INSTRUCTION_BYTES)
        .ok_or(ShaderError::Limit("Ampere instruction address"))?;
    let words = [
        queries.code_word(address).map_err(ShaderError::Discovery)?,
        queries
            .code_word(address + 8)
            .map_err(ShaderError::Discovery)?,
    ];
    let mut decoded = decode::decode(address, words, context)?;
    decoded.instruction = at_exit(decoded.instruction, address, words, handler)?;
    Ok(Record {
        address,
        end,
        words,
        decoded,
        targets: Vec::new(),
        table_proof: None,
    })
}

/// Applies the installed at-exit handler: an `EXIT` without `.NO_ATEXIT`
/// before the handler's clear jumps to the handler, and the installation and
/// clear themselves change nothing else. Any other `BMOV.64 ATEXIT_PC` is
/// unsupported.
fn at_exit(
    instruction: Instruction,
    address: u64,
    words: [u64; 2],
    handler: Option<at_exit::Handler>,
) -> Result<Instruction, ShaderError> {
    const NO_AT_EXIT: u64 = 1 << (85 - 64);
    Ok(match (instruction, handler) {
        (Instruction::AtExit { install }, Some(handler))
            if address
                == if install {
                    handler.install
                } else {
                    handler.clear
                } =>
        {
            Instruction::Nop
        }
        (Instruction::AtExit { .. }, _) => return Err(unsupported(address, words)),
        (Instruction::Exit { condition }, Some(handler))
            if address != handler.exit && words[1] & NO_AT_EXIT == 0 =>
        {
            Instruction::Branch {
                target: handler.start,
                condition,
                convergence: None,
            }
        }
        (instruction, _) => instruction,
    })
}

/// Rejects a jump table whose bound another edge bypasses: a jump to an
/// instruction after the bounding instruction, through the branch, other
/// than a forward jump between two instructions after the table load. Every
/// path from the load to the branch then runs forward through instructions
/// the walk checked. Checked after each round of tables, so a rejected
/// table's targets are never decoded, and again once every edge is
/// discovered, since a later table may add a target inside an earlier
/// sequence.
fn verify_table_bounds(records: &BTreeMap<u64, Record>) -> Result<(), ShaderError> {
    let jumps = jumps(records);
    for branch in records.values() {
        let Some(proof) = branch.table_proof else {
            continue;
        };
        let entries = (proof.bound + INSTRUCTION_BYTES, 0)..=(branch.address, u64::MAX);
        if jumps
            .range(entries)
            .any(|&(target, source)| source <= proof.load || source >= target)
        {
            return Err(unsupported(branch.address, branch.words));
        }
    }
    Ok(())
}

/// Each address control reaches other than by falling through from the
/// instruction before, paired with an instruction that jumps there: branch,
/// jump table and return targets, and the return sites of calls.
fn jumps(records: &BTreeMap<u64, Record>) -> BTreeSet<(u64, u64)> {
    let mut jumps = BTreeSet::new();
    for record in records.values().filter(|record| !record.never()) {
        let falls_through = !matches!(record.decoded.instruction, Instruction::Call { .. });
        jumps.extend(
            record
                .reachable()
                .filter(|&next| next != record.end || !falls_through)
                .map(|target| (target, record.address)),
        );
    }
    jumps
}

/// Whether a jump in `jumps` enters `address`.
fn entered(jumps: &BTreeSet<(u64, u64)>, address: u64) -> bool {
    jumps
        .range((address, 0)..=(address, u64::MAX))
        .next()
        .is_some()
}

/// The distinct targets of the indirect branch `branch`, read from its jump
/// table, and where the proof of the table's bound lies; records the table's
/// words in `constants`. The walk reads where `jumps` enter.
fn jump_targets(
    records: &BTreeMap<u64, Record>,
    jumps: &BTreeSet<(u64, u64)>,
    branch: &Record,
    queries: &dyn CodeQueries,
    context: Context<'_>,
    constants: &mut BTreeSet<u32>,
) -> Result<(Vec<u64>, jump_table::Proof), ShaderError> {
    let failure = || unsupported(branch.address, branch.words);
    let Instruction::IndirectBranch { register, base } = branch.decoded.instruction else {
        unreachable!("only indirect branches have jump tables");
    };
    let instruction = |address| {
        records
            .get(&address)
            .map(|record: &Record| (&record.decoded, record.words))
    };
    let entered = |address| entered(jumps, address);
    let table = jump_table::find(instruction, entered, context, branch.address, register)
        .ok_or_else(failure)?;
    let mut targets = Vec::new();
    for entry in 0..table.entries {
        let offset = table
            .offset
            .checked_add(entry * 4)
            .ok_or(ShaderError::Limit("Ampere jump table offset"))?;
        constants.insert(offset);
        let word = queries.cb1_word(offset).map_err(ShaderError::Discovery)?;
        // The register pair holds the word sign-extended, or zero-extended
        // where the walk found a move of zero, which a negative word would
        // tell apart.
        let word = word as i32;
        if table.zero_extended && word < 0 {
            return Err(failure());
        }
        let target = base
            .checked_add(i64::from(word))
            .and_then(|target| u64::try_from(target).ok())
            .filter(|target| target.is_multiple_of(INSTRUCTION_BYTES))
            .ok_or_else(failure)?;
        if !targets.contains(&target) {
            targets.push(target);
        }
    }
    Ok((targets, table.proof))
}

fn guest_blocks(records: &[Record]) -> Vec<GuestBlock> {
    let mut leaders = BTreeSet::from([0]);
    for record in records.iter().filter(|record| record.ends_block()) {
        leaders.extend(record.reachable());
    }
    let entries: BTreeMap<_, _> = leaders
        .into_iter()
        .enumerate()
        .map(|(index, address)| (address, index))
        .collect();
    let starts: Vec<_> = records
        .iter()
        .enumerate()
        .filter_map(|(index, record)| entries.contains_key(&record.address).then_some(index))
        .collect();
    starts
        .iter()
        .enumerate()
        .map(|(index, &start)| {
            let end = starts.get(index + 1).copied().unwrap_or(records.len());
            let last = &records[end - 1];
            GuestBlock {
                instructions: start..end,
                successors: last
                    .successors()
                    .map(|next| next.map(|address| entries[&address])),
                targets: last
                    .targets
                    .iter()
                    .map(|&address| (address, entries[&address]))
                    .collect(),
            }
        })
        .collect()
}

/// How each block's last instruction leaves it, for call expansion.
fn exits(records: &[Record], blocks: &[GuestBlock]) -> Vec<Exit> {
    blocks
        .iter()
        .map(|block| {
            let last = &records[block.instructions.end - 1];
            let [first, second] = block.successors;
            match last.decoded.instruction {
                _ if last.never() => Exit::Local(block.successors),
                Instruction::Call { .. } => Exit::Call {
                    callee: first.expect("call target is discovered"),
                    site: second.expect("call return site is discovered"),
                    address: last.end,
                    guarded: !last.always(),
                },
                Instruction::Return { .. } => Exit::Return { fallthrough: first },
                Instruction::IndirectBranch { .. } => Exit::Indirect {
                    targets: block.targets.iter().map(|&(_, target)| target).collect(),
                    fallthrough: first,
                },
                _ => Exit::Local(block.successors),
            }
        })
        .collect()
}

/// Blocks are created in guest order, with the body and join of each guarded
/// instruction appended; `order` records the emission order that places each
/// conditional successor directly after its branch, as structuring requires.
struct Emitter<'a> {
    graph: ControlFlowGraph,
    builder: Builder,
    order: Vec<usize>,
    context: Context<'a>,
}

impl Emitter<'_> {
    fn push(&mut self) -> usize {
        self.graph.blocks.push(empty_block());
        self.graph.blocks.len() - 1
    }

    fn finish(&mut self, index: usize, terminator: Terminator) {
        self.order.push(index);
        self.graph.blocks[index] = Block {
            operations: std::mem::take(&mut self.builder.operations),
            terminator,
        };
    }

    /// Ends block `first` with a jump to the case whose program address is
    /// `base` plus the register, and with `otherwise` for any other value.
    fn select(&mut self, selection: Selection) {
        let mut current = selection.first;
        for (address, block) in selection.cases {
            let offset = i64::try_from(address)
                .ok()
                .and_then(|address| address.checked_sub(selection.base))
                .and_then(|offset| i32::try_from(offset).ok());
            let Some(offset) = offset else {
                continue;
            };
            let condition = self.builder.binary(
                Opcode::CompareEqual,
                selection.register,
                Value::Constant(offset as u32),
            );
            let next = self.push();
            self.finish(
                current,
                Terminator::Branch {
                    condition,
                    when_true: block,
                    when_false: next,
                },
            );
            current = next;
        }
        self.finish(current, selection.otherwise);
    }

    /// Repeats a retried atomic's attempt in its own block until it
    /// succeeds, and returns the block after it.
    fn retry(&mut self, current: usize, atomic: atomic::Instruction) -> usize {
        let attempts = atomic.begin_attempts(&mut self.builder);
        let attempt = self.push();
        self.finish(current, Terminator::Jump(attempt));
        let [observed, condition] = attempts.lower(&mut self.builder);
        let done = self.push();
        self.finish(
            attempt,
            Terminator::Branch {
                condition,
                when_true: done,
                when_false: attempt,
            },
        );
        attempts.finish(&mut self.builder, observed);
        done
    }

    fn lower(&mut self, record: &Record, operation: Operation) -> Result<(), ShaderError> {
        operation
            .lower(&mut self.builder, self.context)
            .map_err(|_| unsupported(record.address, record.words))
    }
}

fn emit(
    records: &[Record],
    blocks: &[GuestBlock],
    frames: &Frames,
    context: Context<'_>,
) -> Result<(ControlFlowGraph, Vec<String>), ShaderError> {
    let mut emitter = Emitter {
        graph: ControlFlowGraph {
            blocks: Vec::with_capacity(frames.instances().len()),
        },
        builder: Builder::new(),
        order: Vec::new(),
        context,
    };
    emitter
        .graph
        .blocks
        .resize_with(frames.instances().len(), empty_block);
    for (entry, &instance) in frames.instances().iter().enumerate() {
        let copy = BlockCopy {
            frames,
            instance,
            block: &blocks[instance.block],
        };
        emitter.copy(records, copy, entry)?;
    }
    let warnings = std::mem::take(&mut emitter.builder.warnings);
    Ok((reorder(emitter.graph, &emitter.order), warnings))
}

/// One emitted copy of a guest block, with the frame its successors resolve
/// in.
#[derive(Clone, Copy)]
struct BlockCopy<'a> {
    frames: &'a Frames,
    instance: Instance,
    block: &'a GuestBlock,
}

impl BlockCopy<'_> {
    /// The emitted block of a successor in this copy's frame.
    fn local(self, successor: usize, what: &str) -> usize {
        let block = self.block.successors[successor].expect(what);
        self.frames.position(self.instance.frame, block)
    }

    /// The terminator of a copy whose control instructions do not choose
    /// one: the fallthrough in the same frame, or a return from the program
    /// for a copy that ends it.
    fn fallthrough(self, records: &[Record]) -> Terminator {
        let last = &records[self.block.instructions.end - 1];
        let leaves_frame = !last.never()
            && matches!(
                last.decoded.instruction,
                Instruction::Call { .. } | Instruction::Return { .. }
            );
        match self.block.successors[0] {
            Some(next) if !leaves_frame => {
                Terminator::Jump(self.frames.position(self.instance.frame, next))
            }
            _ => Terminator::Return,
        }
    }
}

/// The blocks a guarded control instruction leaves to fill after the body of
/// its copy.
#[derive(Default)]
struct Tails {
    /// A guarded `EXIT` or `KILL` and how it ends the invocation.
    end: Option<(usize, Terminator)>,
    /// The comparison chain of a `RET` or `BRX`.
    selection: Option<Selection>,
}

/// A jump chosen by the program address in a register pair: `RET` compares
/// it with each enclosing caller's return site, innermost first, and `BRX`
/// with each jump table target. Any other address ends the invocation.
struct Selection {
    first: usize,
    /// The low register of the pair holding the program offset.
    register: Value,
    base: i64,
    cases: Vec<(u64, usize)>,
    otherwise: Terminator,
}

impl Emitter<'_> {
    /// Emits one copy of a guest block into the blocks starting at `entry`.
    fn copy(
        &mut self,
        records: &[Record],
        copy: BlockCopy<'_>,
        entry: usize,
    ) -> Result<(), ShaderError> {
        let mut current = entry;
        let mut tails = Tails::default();
        let mut terminator = copy.fallthrough(records);
        for record in &records[copy.block.instructions.clone()] {
            if record.never() || matches!(record.decoded.instruction, Instruction::Nop) {
                continue;
            }
            if let Some(control) = self.control(record, copy, &mut tails)? {
                terminator = control;
            } else {
                current = self.operation(current, record)?;
            }
        }
        self.finish(current, terminator);
        if let Some((end, terminator)) = tails.end {
            self.finish(end, terminator);
        }
        if let Some(selection) = tails.selection {
            self.select(selection);
        }
        Ok(())
    }

    /// The terminator a control instruction gives its copy; `None` for an
    /// instruction that is not one. An unconditional branch keeps the copy's
    /// fallthrough, which is its target.
    fn control(
        &mut self,
        record: &Record,
        copy: BlockCopy<'_>,
        tails: &mut Tails,
    ) -> Result<Option<Terminator>, ShaderError> {
        let guard = record.decoded.guard;
        let always = record.always();
        let terminator = match &record.decoded.instruction {
            Instruction::Branch { .. } if always => {
                Terminator::Jump(copy.local(0, "branch target is discovered"))
            }
            &Instruction::Branch {
                condition,
                convergence,
                ..
            } => {
                let taken = copy.local(0, "branch target is discovered");
                let fallthrough = copy.local(1, "guarded branch has fallthrough");
                if condition.is_constant(true) && convergence.is_none() {
                    guarded(guard, taken, fallthrough)
                } else {
                    let mut taken_when = guard.and(condition, &mut self.builder);
                    if let Some(convergence) = convergence {
                        let subgroup_size = self.context.host.subgroup_size;
                        let test = convergence.lower(&mut self.builder, subgroup_size);
                        taken_when = self.builder.binary(Opcode::BitwiseAnd, taken_when, test);
                    }
                    Terminator::Branch {
                        condition: taken_when,
                        when_true: taken,
                        when_false: fallthrough,
                    }
                }
            }
            Instruction::Call { .. } => {
                let callee = copy.block.successors[0].expect("call target is discovered");
                let callee = copy.frames.callee(copy.instance, callee);
                if always {
                    Terminator::Jump(callee)
                } else {
                    guarded(
                        guard,
                        callee,
                        copy.local(1, "call return site is discovered"),
                    )
                }
            }
            &Instruction::Return { register, base } => {
                let cases = copy.frames.return_sites(copy.instance.frame);
                // A return outside every call has nowhere to go.
                if cases.is_empty() {
                    return Err(unsupported(record.address, record.words));
                }
                let Some(register) = register else {
                    let site = cases[0].1;
                    return Ok(Some(if always {
                        Terminator::Jump(site)
                    } else {
                        guarded(guard, site, copy.local(0, "guarded return has fallthrough"))
                    }));
                };
                let first = self.push();
                tails.selection = Some(Selection {
                    first,
                    register: Value::gpr(register),
                    base,
                    cases,
                    otherwise: Terminator::Return,
                });
                if always {
                    Terminator::Jump(first)
                } else {
                    guarded(
                        guard,
                        first,
                        copy.local(0, "guarded return has fallthrough"),
                    )
                }
            }
            &Instruction::IndirectBranch { register, base } => {
                let first = self.push();
                let cases = copy
                    .block
                    .targets
                    .iter()
                    .map(|&(address, block)| {
                        (address, copy.frames.position(copy.instance.frame, block))
                    })
                    .collect();
                tails.selection = Some(Selection {
                    first,
                    register: Value::Register(register),
                    base,
                    cases,
                    otherwise: Terminator::Return,
                });
                if always {
                    Terminator::Jump(first)
                } else {
                    guarded(
                        guard,
                        first,
                        copy.local(0, "guarded indirect branch has fallthrough"),
                    )
                }
            }
            ending @ (Instruction::Exit { .. } | Instruction::Kill) => {
                let (condition, end) = match ending {
                    Instruction::Exit { condition } => (*condition, Terminator::Return),
                    _ => (
                        Predicate::TRUE,
                        attribute::kill(self.context.graphics())
                            .ok_or_else(|| unsupported(record.address, record.words))?,
                    ),
                };
                if always {
                    end
                } else {
                    let block = self.push();
                    tails.end = Some((block, end));
                    let fallthrough = copy.local(0, "guarded end has fallthrough");
                    if condition.is_constant(true) {
                        guarded(guard, block, fallthrough)
                    } else {
                        Terminator::Branch {
                            condition: guard.and(condition, &mut self.builder),
                            when_true: block,
                            when_false: fallthrough,
                        }
                    }
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(terminator))
    }

    /// Emits a zero-fill predicated global load (`LDG`): performs the
    /// memory load only when its predicate holds, and writes zeros otherwise.
    fn predicated_load(&mut self, current: usize, load: memory::Instruction) -> usize {
        let predicate = load.load_predicate();
        if predicate.is_constant(false) {
            load.lower_zero(&mut self.builder);
            return current;
        }
        let when_true = self.push();
        let when_false = self.push();
        let join = self.push();
        self.finish(current, guarded(predicate, when_true, when_false));
        load.lower(&mut self.builder, self.context);
        self.finish(when_true, Terminator::Jump(join));
        load.lower_zero(&mut self.builder);
        self.finish(when_false, Terminator::Jump(join));
        join
    }

    /// Emits a non-control instruction into `current`, under its guard, and
    /// returns the block that continues after it.
    fn operation(&mut self, mut current: usize, record: &Record) -> Result<usize, ShaderError> {
        let join = (!record.always()).then(|| {
            let body = self.push();
            let join = self.push();
            self.finish(current, guarded(record.decoded.guard, body, join));
            current = body;
            join
        });
        match &record.decoded.instruction {
            Instruction::Operation(Operation::Atomic(atomic)) if atomic.retries() => {
                current = self.retry(current, *atomic);
            }
            Instruction::Operation(Operation::Memory(load))
                if !load.load_predicate().is_constant(true) =>
            {
                current = self.predicated_load(current, *load);
            }
            Instruction::Operation(operation) => self.lower(record, operation.clone())?,
            Instruction::Barrier => barrier(&mut self.builder),
            _ => unreachable!("control instructions are handled by `control`"),
        }
        let Some(join) = join else {
            return Ok(current);
        };
        self.finish(current, Terminator::Jump(join));
        Ok(join)
    }
}

fn barrier(builder: &mut Builder) {
    builder.effect(
        Opcode::Synchronize {
            execution_scope: Some(Scope::Workgroup),
            memory_scope: Scope::Workgroup,
            semantics: MemorySemantics::ACQUIRE_RELEASE
                | MemorySemantics::WORKGROUP_MEMORY
                | MemorySemantics::UNIFORM_MEMORY,
        },
        [],
    );
}

fn reorder(mut graph: ControlFlowGraph, order: &[usize]) -> ControlFlowGraph {
    let mut indices = vec![0; order.len()];
    for (index, &previous) in order.iter().enumerate() {
        indices[previous] = index;
    }
    let blocks = order
        .iter()
        .map(|&previous| {
            let mut block = std::mem::replace(&mut graph.blocks[previous], empty_block());
            match &mut block.terminator {
                Terminator::Jump(target) => *target = indices[*target],
                Terminator::Branch {
                    when_true,
                    when_false,
                    ..
                } => {
                    *when_true = indices[*when_true];
                    *when_false = indices[*when_false];
                }
                _ => {}
            }
            block
        })
        .collect();
    ControlFlowGraph { blocks }
}

fn empty_block() -> Block {
    Block {
        operations: Vec::new(),
        terminator: Terminator::Return,
    }
}

/// A branch to `taken` when the guard holds.
fn guarded(guard: Predicate, taken: usize, fallthrough: usize) -> Terminator {
    let (when_true, when_false) = if guard.inverted {
        (fallthrough, taken)
    } else {
        (taken, fallthrough)
    };
    let condition = if guard.uniform {
        Value::uniform_predicate(guard.index)
    } else {
        Value::predicate(guard.index)
    };
    Terminator::Branch {
        condition,
        when_true,
        when_false,
    }
}
