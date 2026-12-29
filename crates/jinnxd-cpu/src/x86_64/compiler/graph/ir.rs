use super::super::{
    Optimization,
    ir::{Node as ScalarNode, Operation as Scalar},
    lower,
};
use super::decode::GuestBlock;
use crate::{
    a64::{Branch, Instruction},
    guest::{DecodedInstruction, ExecutionMode, GuestEvent, NativeBoundary},
};
use regalloc2::{Block, Function, Inst, InstRange, Operand, PReg, PRegSet, RegClass, VReg};
use std::collections::{BTreeSet, HashMap};

mod build;

#[derive(Clone)]
pub(super) enum Operation {
    Scalar(Scalar),
    LocalCopy,
    SystemRead {
        pc: u64,
        frequency: bool,
        homes: Vec<lower::Home>,
    },
    InvalidateCache,
    GuestCall {
        pc: u64,
        next: u64,
        mode: ExecutionMode,
        branch: Branch,
    },
    EntryPoll,
    Heat,
    Checkpoint {
        homes: Vec<lower::Home>,
        pc: u64,
        poll: bool,
        nzcv: bool,
    },
    BlockStart {
        homes: Vec<lower::Home>,
        pc: u64,
        poll: bool,
        nzcv: bool,
    },
    BlockCommit {
        next: Option<u64>,
    },
    Native {
        pc: u64,
        decoded: DecodedInstruction,
        tag: u32,
    },
    Branch {
        pc: u64,
        branch: Branch,
        comparison: Option<super::super::flags::BranchComparison>,
    },
    RouteBranch {
        homes: Vec<lower::Home>,
        pc: u64,
        next: u64,
        mode: ExecutionMode,
        call: bool,
        returns: bool,
        branch: Branch,
        comparison: Option<super::super::flags::BranchComparison>,
        nzcv: bool,
        targets: Vec<(u64, Block)>,
    },
    Complete {
        next: Option<u64>,
    },
    Jump,
    Predicate,
    ExitCheck {
        homes: Vec<lower::Home>,
        nzcv: bool,
        addresses: Vec<u64>,
        external: Vec<u32>,
        call: bool,
        returns: bool,
    },
    Transfer {
        targets: Vec<(u64, Block)>,
    },
}
impl Operation {
    pub(super) fn snapshot_homes(&self) -> Option<&[lower::Home]> {
        match self {
            Self::Checkpoint { homes, .. }
            | Self::BlockStart { homes, .. }
            | Self::ExitCheck { homes, .. }
            | Self::RouteBranch { homes, .. } => Some(homes),
            _ => None,
        }
    }
    pub(super) fn snapshot_homes_mut(&mut self) -> Option<&mut Vec<lower::Home>> {
        match self {
            Self::Checkpoint { homes, .. }
            | Self::BlockStart { homes, .. }
            | Self::ExitCheck { homes, .. }
            | Self::RouteBranch { homes, .. } => Some(homes),
            _ => None,
        }
    }
    pub(super) fn snapshot_prefix(&self) -> usize {
        match self {
            Self::RouteBranch {
                branch, comparison, ..
            } => comparison.map_or_else(
                || usize::from(!matches!(branch, Branch::Direct { .. })),
                |comparison| comparison.inputs(),
            ),
            _ => 0,
        }
    }
    /// Whether the operation runs host code (a helper, a kernel callback or a
    /// system-register source) or a native FP path using frame scratch, so its
    /// unit keeps the helper frame and no context value survives it unseen.
    pub(super) fn calls_host(&self, abi: crate::x86_64::Abi) -> bool {
        match self {
            Self::Native { decoded, .. } => {
                super::super::native::uses_helper(*decoded, abi)
                    || super::super::fp_mode::required(*decoded)
                    || decoded.native_boundary() != crate::guest::NativeBoundary::Continue
            }
            Self::SystemRead { .. }
            | Self::InvalidateCache
            | Self::Heat
            | Self::ExitCheck { .. } => true,
            Self::Scalar(operation) => matches!(
                operation,
                Scalar::CryptoCall { .. }
                    | Scalar::CrcCall { .. }
                    | Scalar::FpMathCall { .. }
                    | Scalar::SystemRead { .. }
            ),
            _ => false,
        }
    }
    pub fn snapshot_nzcv(&self) -> bool {
        match self {
            Self::Checkpoint { nzcv, .. }
            | Self::BlockStart { nzcv, .. }
            | Self::ExitCheck { nzcv, .. }
            | Self::RouteBranch { nzcv, .. } => *nzcv,
            _ => true,
        }
    }
}
pub(super) struct Node {
    pub operation: Operation,
    pub operands: Vec<Operand>,
    pub clobbers: PRegSet,
}
impl Node {
    pub(super) fn pure(&self) -> bool {
        matches!(self.operation, Operation::LocalCopy)
            || matches!(
                self.operation,
                Operation::Scalar(
                    Scalar::MemoryBase
                        | Scalar::ContextArgument
                        | Scalar::ContextLoad
                        | Scalar::PinnedRead(_)
                        | Scalar::LoadVector(_)
                        | Scalar::Packed { .. }
                        | Scalar::VectorZero { .. }
                        | Scalar::VectorFromInteger { .. }
                        | Scalar::VectorXor { .. }
                        | Scalar::VectorGet { .. }
                        | Scalar::VectorPut { .. }
                        | Scalar::VectorBlend { .. }
                        | Scalar::VectorAny { .. }
                        | Scalar::LaneGreater { .. }
                        | Scalar::IntegerCompare { .. }
                        | Scalar::CompareSelect { .. }
                        | Scalar::Multiply(_)
                        | Scalar::MultiplyImmediate { .. }
                        | Scalar::PackedFlags(
                            super::super::flags::Packed::Alu { .. }
                                | super::super::flags::Packed::Condition(_)
                                | super::super::flags::Packed::Compare { .. }
                                | super::super::flags::Packed::Fp { .. }
                        )
                        | Scalar::Constant(_)
                        | Scalar::Load(_)
                        | Scalar::Load32(_)
                        | Scalar::Load8(_)
                        | Scalar::ThumbCondition(_)
                        | Scalar::AdvanceIt
                        | Scalar::ShiftA32(_)
                        | Scalar::ArithmeticFlags { .. }
                        | Scalar::Condition(_)
                        | Scalar::Select
                        | Scalar::Shift { .. }
                        | Scalar::Extend { .. }
                        | Scalar::Binary { flags: false, .. }
                        | Scalar::BinaryImmediate { .. }
                )
            )
    }
}
pub(super) struct BasicBlock {
    pub range: InstRange,
    pub params: Vec<VReg>,
    pub successors: Vec<Block>,
    pub predecessors: Vec<Block>,
    pub arguments: Vec<Vec<VReg>>,
}
pub(super) struct MutableHomes {
    pub identities: Vec<lower::Home>,
    // Each value indexes its first binding. Additional aliases occupy the same
    // flat buffer as (home, next), with no allocation for an individual value.
    origins: Vec<usize>,
    bindings: Vec<(usize, usize)>,
    #[cfg(test)]
    indices: HashMap<lower::Home, usize>,
}
impl MutableHomes {
    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self {
            identities: Vec::new(),
            origins: Vec::new(),
            bindings: Vec::new(),
            indices: HashMap::new(),
        }
    }
    #[cfg(test)]
    pub(super) fn bind(&mut self, value: VReg, home: lower::Home) {
        let identity = *self.indices.entry(home).or_insert_with(|| {
            let identity = self.identities.len();
            self.identities.push(home);
            identity
        });
        self.bind_identity(value, identity);
    }
    fn bind_identity(&mut self, value: VReg, identity: usize) {
        self.origins
            .resize(self.origins.len().max(value.vreg() + 1), usize::MAX);
        // An earlier binding is a placement candidate. Later aliases do not
        // change the value or the Builder's current bindings.
        if self.candidates(value.vreg()).any(|home| home == identity) {
            return;
        }
        let first = self.origins[value.vreg()];
        let index = self.bindings.len();
        if first == usize::MAX {
            self.origins[value.vreg()] = index;
            self.bindings.push((identity, usize::MAX));
        } else {
            let next = self.bindings[first].1;
            self.bindings[first].1 = index;
            self.bindings.push((identity, next));
        }
    }
    pub fn origin(&self, value: VReg) -> Option<usize> {
        self.candidates(value.vreg()).next()
    }
    pub fn candidates(&self, value: usize) -> impl Iterator<Item = usize> + '_ {
        let mut index = self.origins.get(value).copied().unwrap_or(usize::MAX);
        std::iter::from_fn(move || {
            if index == usize::MAX {
                return None;
            }
            let (home, next) = self.bindings[index];
            index = next;
            Some(home)
        })
    }
}
/// Whether translated code serves the guest debugger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Debugging {
    Off,
    On,
}
/// What a synchronization poll stores before its callback: its address and
/// every guest register held outside the context, because the callback may
/// park the thread and a paused thread's context is read there
/// (GetThreadContext3). A stop then returns without storing again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PollPublication {
    /// The callback reads the stored context and leaves it unchanged.
    Stored,
    /// The debugger may also edit a parked thread's context, so no home keeps
    /// a known value across the poll. No context homes pass runs in this mode.
    Debugger,
}
impl PollPublication {
    pub(in crate::x86_64::compiler) fn select(debugging: Debugging) -> Self {
        match debugging {
            Debugging::On => Self::Debugger,
            Debugging::Off => Self::Stored,
        }
    }
}
pub(super) struct Ir {
    pub entry: u64,
    pub nodes: Vec<Node>,
    pub blocks: Vec<BasicBlock>,
    pub(super) split_edges: Vec<Block>,
    pub homes: Vec<lower::Home>,
    // Optional Home identities used by SSA allocator diagnostics.
    pub mutable_homes: Option<MutableHomes>,
    pub locals: Option<super::baseline::Program>,
    pub values: usize,
    pub events: Vec<crate::guest::GuestEvent>,
    pub targets: Vec<(u64, ExecutionMode)>,
    pub linked: bool,
    pub bounded: bool,
    pub polls: PollPublication,
    pub call_flags: crate::dispatch::call_flags::Emission,
    pub native_memory: Option<jinnxd_memory::NativeMemoryView>,
}

impl Ir {
    #[cfg(test)]
    pub fn build_policy(
        entry: u64,
        blocks: &[GuestBlock],
        optimization: Optimization,
        linked: bool,
        bounded: bool,
        abi: crate::x86_64::Abi,
    ) -> Self {
        Self::build_policy_memory(
            entry,
            blocks,
            optimization,
            linked,
            bounded,
            abi,
            None,
            &[],
            PollPublication::select(Debugging::Off),
        )
    }

    fn compact_events(&mut self) {
        // Unreachable blocks can leave holes in the original trap numbering.
        let events = std::mem::take(&mut self.events);
        for node in &mut self.nodes {
            if let Operation::Native { tag, .. } = &mut node.operation
                && *tag != 0
            {
                self.events.push(events[(*tag - 1) as usize]);
                *tag = self.events.len() as u32;
            }
        }
    }
    fn append_scalar(&mut self, builder: &mut lower::Builder) {
        if let Some(events) = &mut builder.local_events {
            self.locals
                .as_mut()
                .unwrap()
                .append(self.nodes.len(), events.drain(..));
        }
        for ScalarNode {
            operation,
            mut operands,
            clobbers,
        } in builder.ir.nodes.drain(..)
        {
            let operation = if let Scalar::SystemRead { pc, frequency, .. } = operation {
                let snapshot = builder
                    .system_snapshots
                    .remove(&operands[0].vreg())
                    .expect("counter snapshot");
                let (homes, values): (Vec<_>, Vec<_>) = snapshot.into_iter().unzip();
                operands.extend(snapshot_operands(&homes, values));
                Operation::SystemRead {
                    pc,
                    frequency,
                    homes,
                }
            } else {
                Operation::Scalar(operation)
            };
            self.nodes.push(Node {
                operation,
                operands,
                clobbers,
            });
        }
        self.values = builder.ir.values;
    }

    fn connect(&mut self) {
        for block in &mut self.blocks {
            block.predecessors.clear();
        }
        for index in 0..self.blocks.len() {
            for successor in self.blocks[index].successors.clone() {
                self.blocks[successor.index()]
                    .predecessors
                    .push(Block::new(index));
            }
        }
    }
    fn split_critical_edges(&mut self) {
        let original = self.blocks.len();
        for index in 0..original {
            let routed = matches!(
                self.nodes[self.blocks[index].range.last().index()].operation,
                Operation::RouteBranch { .. }
            );
            if self.blocks[index].successors.len() <= 1
                && !routed
                && self.nodes[self.blocks[index].range.last().index()]
                    .operands
                    .is_empty()
            {
                continue;
            }
            for successor_index in 0..self.blocks[index].successors.len() {
                let destination = self.blocks[index].successors[successor_index];
                if self.blocks[destination.index()].predecessors.len() <= 1 {
                    continue;
                }
                let edge = Block::new(self.blocks.len());
                self.split_edges.push(edge);
                let params: Vec<_> = self.blocks[destination.index()]
                    .params
                    .iter()
                    .map(|parameter| {
                        let value = VReg::new(self.values, parameter.class());
                        self.values += 1;
                        if let Some(homes) = &mut self.mutable_homes
                            && let Some(origin) = homes.origin(*parameter)
                        {
                            homes.bind_identity(value, origin);
                        }
                        value
                    })
                    .collect();
                let start = self.nodes.len();
                self.nodes.push(Node {
                    operation: Operation::Jump,
                    operands: vec![],
                    clobbers: PRegSet::empty(),
                });
                self.blocks.push(BasicBlock {
                    range: InstRange::new(Inst::new(start), Inst::new(start + 1)),
                    arguments: vec![params.clone()],
                    params,
                    successors: vec![destination],
                    predecessors: vec![Block::new(index)],
                });
                self.blocks[index].successors[successor_index] = edge;
                let last = self.blocks[index].range.last().index();
                if let Operation::Transfer { targets } | Operation::RouteBranch { targets, .. } =
                    &mut self.nodes[last].operation
                {
                    targets[successor_index].1 = edge;
                }
            }
        }
        self.connect();
    }
    fn order_blocks(&mut self, postorder: Option<Vec<Block>>) {
        // Guest decoding keeps address order. The allocator and its checker
        // receive reverse postorder so incoming paths precede loop bodies.
        let mut postorder = postorder.unwrap_or_else(|| {
            let mut seen = vec![false; self.blocks.len()];
            let mut postorder = Vec::new();
            let mut pending = vec![(Block::new(0), false)];
            while let Some((block, expanded)) = pending.pop() {
                if expanded {
                    postorder.push(block);
                } else if !seen[block.index()] {
                    seen[block.index()] = true;
                    pending.push((block, true));
                    for successor in self.blocks[block.index()].successors.iter().rev() {
                        pending.push((*successor, false));
                    }
                }
            }
            postorder
        });
        postorder.reverse();
        let mut indices = vec![Block::invalid(); self.blocks.len()];
        for (index, old) in postorder.iter().enumerate() {
            indices[old.index()] = Block::new(index);
        }
        self.split_edges.retain_mut(|edge| {
            *edge = indices[edge.index()];
            edge.is_valid()
        });
        let mut old_nodes: Vec<_> = std::mem::take(&mut self.nodes)
            .into_iter()
            .map(Some)
            .collect();
        let mut old_blocks: Vec<_> = std::mem::take(&mut self.blocks)
            .into_iter()
            .map(Some)
            .collect();
        for old in postorder {
            let mut block = old_blocks[old.index()].take().unwrap();
            let start = self.nodes.len();
            for inst in block.range.iter() {
                let mut node = old_nodes[inst.index()].take().unwrap();
                if let Operation::Transfer { targets } | Operation::RouteBranch { targets, .. } =
                    &mut node.operation
                {
                    for (_, target) in targets {
                        *target = indices[target.index()];
                    }
                }
                self.nodes.push(node);
            }
            block.range = InstRange::new(Inst::new(start), Inst::new(self.nodes.len()));
            for successor in &mut block.successors {
                *successor = indices[successor.index()];
            }
            self.blocks.push(block);
        }
        self.connect();
    }
    fn fold(&mut self) {
        let mut constants = vec![None; self.values];
        loop {
            let mut changed = false;
            for (index, block) in self.blocks.iter().enumerate() {
                for (parameter_index, parameter) in block.params.iter().enumerate() {
                    if constants[parameter.vreg()].is_some() {
                        continue;
                    }
                    let mut incoming = None;
                    let mut complete = !block.predecessors.is_empty();
                    for predecessor in &block.predecessors {
                        let predecessor = &self.blocks[predecessor.index()];
                        let edge = predecessor
                            .successors
                            .iter()
                            .position(|block| block.index() == index)
                            .unwrap();
                        let value = constants[predecessor.arguments[edge][parameter_index].vreg()];
                        if value.is_none() || incoming.is_some_and(|old| value != Some(old)) {
                            complete = false;
                            break;
                        }
                        incoming = value;
                    }
                    if complete {
                        constants[parameter.vreg()] = incoming;
                        changed = true;
                    }
                }
                for inst in block.range.iter() {
                    let node = &self.nodes[inst.index()];
                    let Operation::Scalar(operation) = node.operation else {
                        continue;
                    };
                    let scalar = ScalarNode {
                        operation,
                        operands: node.operands.clone(),
                        clobbers: node.clobbers,
                    };
                    let value = super::super::optimize::evaluate(&scalar, |index| {
                        constants[node.operands[index].vreg().vreg()]
                    });
                    if let Some(value) = value {
                        let dest = node.operands.last().unwrap().vreg().vreg();
                        if constants[dest].is_none() {
                            constants[dest] = Some(value);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for node in &mut self.nodes {
            let Operation::Scalar(operation) = node.operation else {
                continue;
            };
            if matches!(
                operation,
                Scalar::GuestAccess { .. }
                    | Scalar::GuestExclusiveStore { .. }
                    | Scalar::GuestAtomicRmw { .. }
                    | Scalar::MonitorStore(_)
                    | Scalar::MemoryFence
                    | Scalar::StoreVector(_)
                    | Scalar::FpControl
                    | Scalar::Store(_)
                    | Scalar::Store32(_)
                    | Scalar::Store8(_)
                    | Scalar::Inline { .. }
            ) {
                continue;
            }
            // A store's final operand is a use, not a result. Only replace a
            // single SSA definition; never turn a constant store source into
            // a second definition or drop a multi-result operation's effects.
            let mut definitions = node
                .operands
                .iter()
                .filter(|operand| operand.kind() == regalloc2::OperandKind::Def);
            let Some(destination) = definitions.next().map(|operand| operand.vreg()) else {
                continue;
            };
            if definitions.next().is_some() {
                continue;
            }
            if let Some(value) = constants[destination.vreg()] {
                node.operation = Operation::Scalar(Scalar::Constant(value));
                node.operands = vec![Operand::reg_def(destination)];
                node.clobbers = PRegSet::empty();
            }
        }
    }
    fn fuse_integer_selects(&mut self) {
        use super::super::{flags::Packed, ir::Binary};
        use regalloc2::OperandKind;

        let mut definitions = vec![None; self.values];
        let mut uses = vec![0usize; self.values];
        for (index, node) in self.nodes.iter().enumerate() {
            for operand in &node.operands {
                match operand.kind() {
                    OperandKind::Use => uses[operand.vreg().vreg()] += 1,
                    OperandKind::Def => definitions[operand.vreg().vreg()] = Some(index),
                }
            }
        }
        // Edge and snapshot uses are real uses, even when the boolean also
        // reaches a select. Snapshot values occur in the node operands above.
        for value in self
            .blocks
            .iter()
            .flat_map(|block| block.arguments.iter().flatten())
        {
            uses[value.vreg()] += 1;
        }
        for block in &self.blocks {
            let mut after_barrier = block.range.first().index();
            for inst in block.range.iter() {
                let index = inst.index();
                let node = &self.nodes[index];
                // No callback, memory access, publication, or other observer
                // may move from before the comparison to after it. Only pure
                // value recipes are transparent here.
                if !node.pure() {
                    after_barrier = index + 1;
                    continue;
                }
                if !matches!(node.operation, Operation::Scalar(Scalar::Select)) {
                    continue;
                }
                let condition = node.operands[0].vreg();
                if uses[condition.vreg()] != 1 {
                    continue;
                }
                let Some(producer) = definitions[condition.vreg()] else {
                    continue;
                };
                if producer < after_barrier || producer >= index {
                    continue;
                }
                let (operation, width, predicate, immediate) = match self.nodes[producer].operation
                {
                    Operation::Scalar(Scalar::IntegerCompare {
                        width,
                        condition,
                        immediate,
                    }) => (Binary::Subtract, width, condition, immediate),
                    Operation::Scalar(Scalar::PackedFlags(Packed::Compare {
                        operation,
                        width,
                        condition,
                        immediate,
                    })) => (operation, width, condition, immediate),
                    _ => continue,
                };
                if predicate >= CONDITION_ALWAYS {
                    continue;
                }
                let taken = node.operands[1].vreg();
                let other = node.operands[2].vreg();
                let destination = node.operands[3].vreg();
                let inputs = if immediate.is_some() { 1 } else { 2 };
                let mut operands: Vec<_> = self.nodes[producer].operands[..inputs]
                    .iter()
                    .map(|input| Operand::reg_use_at_end(input.vreg()))
                    .collect();
                // The false arm is copied into the tied result before this
                // recipe executes. Keep compare inputs and the taken arm live
                // through that copy, including aliases of the false SSA value.
                operands.push(Operand::reg_use_at_end(taken));
                operands.push(Operand::reg_use(other));
                operands.push(Operand::reg_reuse_def(destination, inputs + 1));
                self.nodes[index] = Node {
                    operation: Operation::Scalar(Scalar::CompareSelect {
                        operation,
                        width,
                        condition: predicate,
                        immediate,
                    }),
                    operands,
                    clobbers: PRegSet::empty(),
                };
            }
        }
    }
    fn lower_operands(&mut self) {
        let mut constants = vec![None; self.values];
        for node in &self.nodes {
            if let Operation::Scalar(Scalar::Constant(value)) = node.operation {
                constants[node.operands[0].vreg().vreg()] = Some(value);
            }
        }
        use super::super::{flags::Packed, ir::Binary};
        use crate::a64::Width;
        // The 32-bit immediate an x86 operand of `width` sign-extends to the
        // constant, selected for constant operands.
        let immediate = |operand: &Operand, width: Width| {
            let value = constants[operand.vreg().vreg()]?;
            let immediate = value as i32;
            (width == Width::W32 || i64::from(immediate) as u64 == value).then_some(immediate)
        };
        for node in &mut self.nodes {
            match &mut node.operation {
                Operation::Scalar(Scalar::PackedFlags(
                    Packed::Alu {
                        carry: false,
                        width,
                        immediate: folded,
                        ..
                    }
                    | Packed::Compare {
                        operation: Binary::Subtract,
                        width,
                        immediate: folded,
                        ..
                    },
                )) => {
                    if let Some(value) = immediate(&node.operands[1], *width) {
                        *folded = Some(value);
                        node.operands.remove(1);
                    }
                }
                Operation::Scalar(operation) => {
                    super::super::optimize::immediate(operation, &mut node.operands, &constants);
                }
                Operation::RouteBranch {
                    comparison: Some(comparison),
                    ..
                }
                | Operation::Branch {
                    comparison: Some(comparison),
                    ..
                } => {
                    let right = usize::from(comparison.fallback.is_some()) + 1;
                    if let super::super::flags::Comparison::Integer {
                        operation: Binary::Subtract,
                        width,
                        immediate: folded @ None,
                        ..
                    } = &mut comparison.comparison
                        && let Some(value) = immediate(&node.operands[right], *width)
                    {
                        *folded = Some(value);
                        node.operands.remove(right);
                    }
                }
                _ => {}
            }
        }
    }
    fn simplify(&mut self) {
        let mut simplifier = super::super::optimize::Simplifier::new(self.values);
        for node in &mut self.nodes {
            if let Operation::Scalar(operation) = &mut node.operation {
                simplifier.operation(operation, &mut node.operands, &mut node.clobbers);
            } else {
                simplifier.uses(&mut node.operands);
            }
        }
        for node in &mut self.nodes {
            simplifier.uses(&mut node.operands);
        }
        for block in &mut self.blocks {
            for value in block.arguments.iter_mut().flatten() {
                *value = simplifier.value(*value);
            }
        }
    }
    /// Edge arguments are live only when their destination parameter reaches
    /// an instruction use. Cycles of unused parameters do not keep themselves
    /// alive. Pruning before allocation avoids spilling overwritten guest homes.
    fn remove_dead_parameters(&mut self) {
        let mut incoming = vec![Vec::new(); self.values];
        for block in &self.blocks {
            for (successor, arguments) in block.successors.iter().zip(&block.arguments) {
                for (parameter, argument) in
                    self.blocks[successor.index()].params.iter().zip(arguments)
                {
                    incoming[parameter.vreg()].push(argument.vreg());
                }
            }
        }
        let mut live = vec![false; self.values];
        let mut pending: Vec<_> = self
            .nodes
            .iter()
            .flat_map(|node| &node.operands)
            .filter(|operand| operand.kind() == regalloc2::OperandKind::Use)
            .map(|operand| operand.vreg().vreg())
            .collect();
        while let Some(value) = pending.pop() {
            if !std::mem::replace(&mut live[value], true) {
                pending.extend(incoming[value].iter().copied());
            }
        }
        let retain: Vec<Vec<bool>> = self
            .blocks
            .iter()
            .map(|block| {
                block
                    .params
                    .iter()
                    .map(|parameter| live[parameter.vreg()])
                    .collect()
            })
            .collect();
        for block in &mut self.blocks {
            for (successor, arguments) in block.successors.iter().zip(&mut block.arguments) {
                let mut index = 0;
                arguments.retain(|_| {
                    let keep = retain[successor.index()][index];
                    index += 1;
                    keep
                });
            }
        }
        for (block, retain) in self.blocks.iter_mut().zip(retain) {
            let mut index = 0;
            block.params.retain(|_| {
                let keep = retain[index];
                index += 1;
                keep
            });
        }
    }
    fn remove_dead_values(&mut self) {
        if self.locals.is_some() {
            super::baseline::prune(self);
            return;
        }
        let mut uses = vec![0usize; self.values];
        for node in &self.nodes {
            for operand in &node.operands {
                if operand.kind() == regalloc2::OperandKind::Use {
                    uses[operand.vreg().vreg()] += 1;
                }
            }
        }
        for block in &self.blocks {
            for argument in block.arguments.iter().flatten() {
                uses[argument.vreg()] += 1;
            }
        }
        let mut keep = vec![true; self.nodes.len()];
        loop {
            let mut removed = false;
            for (index, node) in self.nodes.iter_mut().enumerate() {
                if let Operation::Scalar(operation) = &mut node.operation {
                    super::super::flags::discard_capture(operation, &mut node.operands, |value| {
                        uses[value.vreg()] != 0
                    });
                }
                let pure = node.pure();
                if !keep[index]
                    || !pure
                    || node
                        .operands
                        .iter()
                        .filter(|operand| operand.kind() == regalloc2::OperandKind::Def)
                        .count()
                        != 1
                {
                    continue;
                }
                if node
                    .operands
                    .iter()
                    .filter(|operand| operand.kind() == regalloc2::OperandKind::Def)
                    .all(|operand| uses[operand.vreg().vreg()] == 0)
                {
                    keep[index] = false;
                    removed = true;
                    for operand in &node.operands {
                        if operand.kind() == regalloc2::OperandKind::Use {
                            uses[operand.vreg().vreg()] -= 1;
                        }
                    }
                }
            }
            if !removed {
                break;
            }
        }
        let mut positions = Vec::with_capacity(keep.len() + 1);
        positions.push(0);
        for keep in &keep {
            positions.push(positions.last().unwrap() + usize::from(*keep));
        }
        for block in &mut self.blocks {
            let start = positions[block.range.first().index()];
            let end = positions[block.range.last().index() + 1];
            block.range = InstRange::new(Inst::new(start), Inst::new(end));
        }
        let mut index = 0;
        self.nodes.retain(|_| {
            let retained = keep[index];
            index += 1;
            retained
        });
    }
}
/// Production uses guest blocks; the diagnostic companion admits each
/// instruction so arbitrary finite budgets reuse its retained code.
pub(super) fn block_ranges(
    instructions: &[(u64, DecodedInstruction)],
    bounded: bool,
) -> Vec<(usize, u16)> {
    if bounded {
        (0..instructions.len()).map(|index| (index, 1)).collect()
    } else if instructions.is_empty() {
        vec![]
    } else {
        vec![(0, instructions.len() as u16)]
    }
}
fn branch_register(branch: Branch) -> Option<u8> {
    match branch {
        Branch::Register { register, .. }
        | Branch::Compare { register, .. }
        | Branch::Test { register, .. } => Some(register),
        _ => None,
    }
}
fn branch_link(branch: Branch) -> bool {
    matches!(
        branch,
        Branch::Direct { link: true, .. } | Branch::Register { link: true, .. }
    )
}
/// Whether every outcome of a branch stays in this unit, as the emitter's
/// internal branch lowers it.
pub(super) fn internal_targets(
    pc: u64,
    next: u64,
    branch: Branch,
    targets: &[(u64, Block)],
) -> bool {
    let offset = match branch {
        Branch::Direct { offset, .. }
        | Branch::Conditional { offset, .. }
        | Branch::Compare { offset, .. }
        | Branch::Test { offset, .. } => offset,
        Branch::Register { .. } => return false,
    };
    let internal = |address| targets.iter().any(|(target, _)| *target == address);
    internal(pc.wrapping_add_signed(offset))
        && (matches!(branch, Branch::Direct { .. }) || internal(next))
}
fn poll_clobbers(abi: crate::x86_64::Abi, fast: bool) -> PRegSet {
    if fast && super::super::call_convention::CONVENTION.poll_stub(abi) {
        return [PReg::new(0, RegClass::Int)].into_iter().collect();
    }
    let registers: &[usize] = match abi {
        crate::x86_64::Abi::SystemV => &[0, 1, 2, 6, 7, 8, 9, 10, 11],
        crate::x86_64::Abi::Windows => &[0, 1, 2, 8, 9, 10, 11],
    };
    registers
        .iter()
        .copied()
        .map(|register| PReg::new(register, RegClass::Int))
        .chain(
            (0..if matches!(abi, crate::x86_64::Abi::SystemV) {
                16
            } else {
                6
            })
                .map(|register| PReg::new(register, RegClass::Float)),
        )
        .collect()
}
fn guest_call_clobbers() -> PRegSet {
    (0..16)
        .filter(|register| *register != 4)
        .map(|register| PReg::new(register, RegClass::Int))
        .chain((0..16).map(|register| PReg::new(register, RegClass::Float)))
        .collect()
}
fn scratch() -> PRegSet {
    [PReg::new(10, RegClass::Int)].into_iter().collect()
}
/// ARM condition AL; it and NV always hold, so there is no comparison to fuse.
pub(super) const CONDITION_ALWAYS: u8 = 14;
/// A translated call publishes its target PC through R11.
fn call_context(context: VReg) -> Operand {
    Operand::reg_fixed_use(context, PReg::new(11, RegClass::Int))
}
fn context_operand(context: VReg) -> Operand {
    Operand::new(
        context,
        regalloc2::OperandConstraint::Reg,
        regalloc2::OperandKind::Use,
        regalloc2::OperandPos::Late,
    )
}
fn snapshot_operands(homes: &[lower::Home], values: Vec<VReg>) -> Vec<Operand> {
    homes
        .iter()
        .zip(values)
        .map(|(home, value)| {
            if *home == lower::Home::Context {
                context_operand(value)
            } else {
                Operand::new(
                    value,
                    regalloc2::OperandConstraint::Any,
                    regalloc2::OperandKind::Use,
                    regalloc2::OperandPos::Late,
                )
            }
        })
        .collect()
}
pub(in crate::x86_64::compiler) fn inline_clobbers(instruction: Instruction) -> PRegSet {
    let mask = super::super::ir::inline_integer_clobbers(instruction);
    (0..16)
        .filter(|r| mask & (1 << r) != 0)
        .map(|r| PReg::new(r, RegClass::Int))
        .chain(
            (0..16)
                .filter(|r| super::super::ir::inline_vector_clobbers(instruction) & (1 << r) != 0)
                .map(|r| PReg::new(r, RegClass::Float)),
        )
        .collect()
}
pub(in crate::x86_64::compiler) fn native_clobbers(
    decoded: DecodedInstruction,
    abi: crate::x86_64::Abi,
    linked: bool,
) -> PRegSet {
    if decoded.trap_event(0).is_some() {
        return poll_clobbers(abi, false);
    }
    super::super::native::effects::clobbers(
        decoded,
        abi,
        !linked || decoded.native_boundary() != NativeBoundary::Continue,
    )
}

impl Function for Ir {
    fn num_insts(&self) -> usize {
        self.nodes.len()
    }
    fn num_blocks(&self) -> usize {
        self.blocks.len()
    }
    fn entry_block(&self) -> Block {
        Block::new(0)
    }
    fn block_insns(&self, block: Block) -> InstRange {
        self.blocks[block.index()].range
    }
    fn block_succs(&self, block: Block) -> &[Block] {
        &self.blocks[block.index()].successors
    }
    fn block_preds(&self, block: Block) -> &[Block] {
        &self.blocks[block.index()].predecessors
    }
    fn block_params(&self, block: Block) -> &[VReg] {
        &self.blocks[block.index()].params
    }
    fn is_ret(&self, inst: Inst) -> bool {
        matches!(&self.nodes[inst.index()].operation, Operation::Transfer {targets} | Operation::RouteBranch {targets, ..} if targets.is_empty())
    }
    fn is_branch(&self, inst: Inst) -> bool {
        matches!(
            &self.nodes[inst.index()].operation,
            Operation::Jump
                | Operation::Predicate
                | Operation::Transfer { .. }
                | Operation::RouteBranch { .. }
        ) && !self.is_ret(inst)
    }
    fn branch_blockparams(&self, block: Block, _: Inst, successor: usize) -> &[VReg] {
        &self.blocks[block.index()].arguments[successor]
    }
    fn inst_operands(&self, inst: Inst) -> &[Operand] {
        &self.nodes[inst.index()].operands
    }
    fn inst_clobbers(&self, inst: Inst) -> PRegSet {
        self.nodes[inst.index()].clobbers
    }
    fn num_vregs(&self) -> usize {
        self.values
    }
    fn spillslot_size(&self, class: RegClass) -> usize {
        if class == RegClass::Float { 2 } else { 1 }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CompiledGraph, emit::Allocated};
    use super::*;
    use crate::{guest::SemanticOptions, x86_64::compiler::Optimization};

    /// Guest block boundaries survive allocation without diagnostic operands.
    fn block_starts(words: &[u32]) -> Vec<usize> {
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let graph = CompiledGraph::compile_linked(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            bytes.into(),
            SemanticOptions::SSE2_FAST_FP,
            Optimization::Baseline,
            500,
        )
        .unwrap();
        graph
            .plan
            .blocks
            .iter()
            .map(|block| {
                block
                    .iter()
                    .filter(|item| {
                        matches!(
                            item,
                            Allocated::Node {
                                operation: Operation::BlockStart { .. },
                                ..
                            }
                        )
                    })
                    .count()
            })
            .filter(|count| *count != 0)
            .collect()
    }

    #[test]
    fn counter_has_only_result_and_retains_live_values_in_both_abis() {
        use crate::guest::{
            GuestState, NativeSystemRegisterSource, NativeSystemRegisters, SystemRegisterSource,
        };
        use std::cell::Cell;
        fn mxcsr() -> u32 {
            let mut csr = 0u32;
            // SAFETY: The four-byte output is valid for STMXCSR.
            unsafe {
                core::arch::asm!("stmxcsr [{value}]", value=in(reg)&mut csr, options(nostack));
            }
            csr
        }
        struct Clock {
            seen: Cell<u32>,
        }
        // SAFETY: Sampling writes only Cell and reads MXCSR, with no fallible operations.
        unsafe impl NativeSystemRegisterSource for Clock {}
        impl SystemRegisterSource for Clock {
            fn counter(&self) -> u64 {
                self.seen.set(mxcsr() & 0xe040);
                42
            }
            fn frequency(&self) -> u64 {
                19_200_000
            }
            fn native_source(&self) -> Option<NativeSystemRegisters<'_>> {
                Some(NativeSystemRegisters::new(self))
            }
        }
        // Dead X4/V5 updates precede counter; X7 and updated V6 remain live.
        // ADD X4; MOV V5,V6; ADD X7,#2; ADD V6.16B,V6,V8; MRS X0;
        // ADD X1,X0,X7; MOV V7,V6; MOV X4,#0; MOVI V5,#0; SVC #0.
        let words = [
            0x91000484u32,
            0x4ea61cc5,
            0x910008e7,
            0x4e2884c6,
            0xd53be020,
            0x8b070001,
            0x4ea61cc7,
            0xd2800004,
            0x4f00e405,
            0xd4000001,
        ];
        let bytes: std::sync::Arc<[u8]> = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>()
            .into();
        for abi in [crate::x86_64::Abi::SystemV, crate::x86_64::Abi::Windows] {
            let mut asm = crate::x86_64::NativeAssembler::new(0);
            super::super::super::system::inputs::emit_native(&mut asm, false, abi);
            let boundary = asm.finalize().unwrap();
            println!(
                "{abi:?} production counter boundary: {} bytes {boundary:02x?}",
                boundary.len()
            );
            assert!(
                boundary.len() <= 24,
                "ordinary context/data loads and indirect call only"
            );
            for tier in [Optimization::Baseline, Optimization::Optimized] {
                let graph = CompiledGraph::compile_linked_owned(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    bytes.clone(),
                    SemanticOptions::host(),
                    tier,
                    100,
                    abi,
                    false,
                    None,
                    None,
                )
                .unwrap();
                let calls: Vec<_> = graph
                    .plan
                    .blocks
                    .iter()
                    .flatten()
                    .filter_map(|item| match item {
                        Allocated::Node {
                            operation: Operation::SystemRead { homes, .. },
                            places,
                        } => Some((homes, places)),
                        _ => None,
                    })
                    .collect();
                assert_eq!(calls.len(), 1);
                assert!(
                    calls[0].0.is_empty(),
                    "production must not retain diagnostic homes"
                );
                assert_eq!(
                    calls[0].1,
                    &[super::super::super::backend::Place::Register(0)]
                );
                let mut state = GuestState {
                    pc: 0x1000,
                    ..Default::default()
                };
                state.registers.x[7] = 100;
                state.registers.v[6] = [123, 456];
                state.registers.v[8] = [1, 2];
                state.registers.set_fpcr((3 << 22) | (1 << 24));
                let source = Clock { seen: Cell::new(0) };
                let host = mxcsr();
                graph
                    .execute_with_system_source(&mut state, &source)
                    .unwrap();
                assert_eq!(mxcsr(), host);
                assert_eq!(state.registers.x[0], 42);
                assert_eq!(state.registers.x[1], 144);
                assert_eq!(state.registers.x[4], 0);
                assert_eq!(state.registers.v[5], [0, 0]);
                assert_eq!(state.registers.v[6], [124, 458]);
                assert_eq!(state.registers.v[7], [124, 458]);
                assert_eq!(source.seen.get(), 0xe040);
            }
        }
    }

    #[test]
    fn unlimited_blocks_have_no_diagnostic_snapshot_operands() {
        // Two forward blocks followed by a retreating branch.
        let words = [0x91000400u32, 0x14000001, 0x91000421, 0x17fffffd];
        let graph = CompiledGraph::compile_linked(
            0x1000,
            0x1000,
            ExecutionMode::A64,
            words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
                .into(),
            SemanticOptions::SSE2_FAST_FP,
            Optimization::Optimized,
            500,
        )
        .unwrap();
        assert!(!graph.plan.bounded);
        let mut polls = Vec::new();
        let mut blocks = 0;
        for item in graph.plan.blocks.iter().flatten() {
            if let Allocated::Node { operation, places } = item {
                match operation {
                    Operation::BlockStart { poll, .. } => {
                        blocks += 1;
                        assert!(!poll);
                        assert!(places.is_empty());
                    }
                    Operation::Checkpoint { pc, poll, .. } => {
                        assert!(*poll);
                        polls.push(*pc);
                    }
                    _ => {}
                }
            }
        }
        for block in graph.plan.blocks.iter().skip(1) {
            assert!(!block.iter().any(|item| matches!(
                item,
                Allocated::Node {
                    operation: Operation::Scalar(Scalar::ContextLoad),
                    ..
                }
            )));
            for item in block {
                if let Allocated::Node {
                    operation: Operation::BlockCommit { next, .. },
                    places,
                } = item
                {
                    assert!(next.is_none());
                    assert!(places.is_empty());
                }
            }
        }
        assert_eq!(blocks, 2);
        assert_eq!(polls, [0x100c]);
    }

    #[test]
    fn each_guest_block_has_one_source_region() {
        // Loop: ADD X0; SUBS X1, X1, #1; B.NE loop. Exit: ADD X2; RET.
        let counts = block_starts(&[
            0x9100_0400,
            0xf100_0421,
            0x54ff_ffc1,
            0x9100_0842,
            0xd65f_03c0,
        ]);
        assert_eq!(counts, [1, 1]);
        // A lone branch keeps its own segment.
        assert_eq!(block_starts(&[0x1400_0000]), [1]);
    }
}

#[cfg(test)]
mod simd_tests {
    use super::*;
    use crate::x86_64::Abi;
    #[test]
    fn simd_graph_removes_unused_packed_preparation() {
        use crate::guest::SemanticOptions;
        use regalloc2::OperandKind;
        for tier in [Optimization::Baseline, Optimization::Optimized] {
            for word in [0x0e2029a7u32, 0x4e3f0fff] {
                let guest = super::super::decode::discover(
                    0x1000,
                    0x1000,
                    ExecutionMode::A64,
                    &word.to_le_bytes(),
                    SemanticOptions::host(),
                )
                .unwrap();
                let graph = Ir::build_policy(0x1000, &guest, tier, false, true, Abi::SystemV);
                let mut uses = std::collections::HashSet::new();
                for node in &graph.nodes {
                    for operand in &node.operands {
                        if operand.kind() == OperandKind::Use {
                            uses.insert(operand.vreg());
                        }
                    }
                }
                for block in &graph.blocks {
                    uses.extend(block.arguments.iter().flatten().copied());
                }
                let mut widening = 0;
                for node in &graph.nodes {
                    if let Operation::Scalar(operation) = node.operation {
                        if matches!(
                            operation,
                            Scalar::Packed {
                                kind: super::super::super::packed::Packed::Pmovsxbw,
                                ..
                            }
                        ) {
                            widening += 1;
                        }
                        if matches!(
                            operation,
                            Scalar::Packed { .. }
                                | Scalar::VectorZero { .. }
                                | Scalar::VectorFromInteger { .. }
                        ) {
                            assert!(
                                uses.contains(&node.operands.last().unwrap().vreg()),
                                "unused {operation:?}"
                            );
                        }
                        if word == 0x4e3f0fff {
                            assert!(!matches!(operation, Scalar::VectorZero { .. }));
                        }
                    }
                }
                if word == 0x0e2029a7 && std::is_x86_feature_detected!("sse4.1") {
                    assert_eq!(widening, 2);
                }
            }
        }
    }
}
