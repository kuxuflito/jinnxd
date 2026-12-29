//! Architectural context identities across SSA edges and translated calls.
use super::{
    super::ir::Operation as Scalar,
    super::lower::Home,
    ir::{Ir, Node, Operation, PollPublication},
};
use regalloc2::VReg;
use std::collections::HashMap;

/// What a context span holds: unknown, or the value of each listed SSA value.
/// Several values hold it when one value reaches a block in several
/// parameters (a guest register copy such as `mov x19, x0`).
#[derive(Clone, PartialEq, Eq)]
enum Identity {
    Unvisited,
    Unknown,
    Values(Vec<VReg>),
}
impl Identity {
    fn meet(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Unvisited, value) | (value, Self::Unvisited) => value.clone(),
            (Self::Values(left), Self::Values(right)) => {
                let common: Vec<_> = left
                    .iter()
                    .copied()
                    .filter(|value| right.contains(value))
                    .collect();
                if common.is_empty() {
                    Self::Unknown
                } else {
                    Self::Values(common)
                }
            }
            _ => Self::Unknown,
        }
    }
    fn holds(&self, value: VReg) -> bool {
        matches!(self, Self::Values(values) if values.contains(&value))
    }
    /// The identity in a successor: a passed value continues as every
    /// parameter it is passed to, a parameter of the successor that the edge
    /// does not pass is rebound and lost, another value continues as itself.
    fn across(&self, arguments: &[VReg], params: &[VReg]) -> Self {
        let Self::Values(values) = self else {
            return self.clone();
        };
        let mut mapped = Vec::new();
        for value in values {
            let passed: Vec<_> = arguments
                .iter()
                .zip(params)
                .filter(|(argument, _)| *argument == value)
                .map(|(_, param)| *param)
                .collect();
            if passed.is_empty() {
                if !params.contains(value) {
                    mapped.push(*value);
                }
            } else {
                mapped.extend(passed);
            }
        }
        mapped.sort_unstable();
        mapped.dedup();
        if mapped.is_empty() {
            Self::Unknown
        } else {
            Self::Values(mapped)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Span {
    offset: i32,
    bytes: i32,
}
impl Span {
    fn overlaps(self, other: Self) -> bool {
        i64::from(self.offset) < i64::from(other.offset) + i64::from(other.bytes)
            && i64::from(other.offset) < i64::from(self.offset) + i64::from(self.bytes)
    }
}

fn home_span(home: Home) -> Option<Span> {
    Some(Span {
        offset: home.offset(),
        bytes: home.store()?.bytes(),
    })
}

#[derive(Clone, Copy)]
struct Access {
    span: Span,
    write: bool,
    base: VReg,
    value: VReg,
}
fn access(node: &Node) -> Option<Access> {
    let Operation::Scalar(operation) = node.operation else {
        return None;
    };
    let (offset, bytes, write) = match operation {
        Scalar::Load(offset) => (offset, 8, false),
        Scalar::LoadVector(offset) => (offset, 16, false),
        Scalar::Load32(offset) => (offset, 4, false),
        Scalar::Load8(offset) => (offset, 1, false),
        Scalar::Store(offset) => (offset, 8, true),
        Scalar::StoreVector(offset) => (offset, 16, true),
        Scalar::Store32(offset) => (offset, 4, true),
        Scalar::Store8(offset) => (offset, 1, true),
        _ => return None,
    };
    Some(Access {
        span: Span { offset, bytes },
        write,
        base: node.operands[0].vreg(),
        value: node.operands[1].vreg(),
    })
}

struct Context {
    abi: crate::x86_64::Abi,
    polls: PollPublication,
    values: Vec<bool>,
    spans: Vec<Span>,
    indices: HashMap<Span, usize>,
}
impl Context {
    fn new(ir: &Ir, abi: crate::x86_64::Abi) -> Self {
        let values = super::context_register::context_values(ir);
        let spans: Vec<_> = ir
            .nodes
            .iter()
            .filter_map(access)
            .filter(|access| values[access.base.vreg()])
            .map(|access| access.span)
            .chain(
                ir.nodes
                    .iter()
                    .filter_map(|node| node.operation.snapshot_homes())
                    .flatten()
                    .copied()
                    .filter_map(home_span),
            )
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let indices = spans
            .iter()
            .copied()
            .enumerate()
            .map(|(index, span)| (span, index))
            .collect();
        Self {
            abi,
            polls: ir.polls,
            values,
            spans,
            indices,
        }
    }
    fn update(&self, node: &Node, state: &mut [Identity]) -> bool {
        if let Some(access) = access(node) {
            if !self.values[access.base.vreg()] {
                if access.write {
                    state.fill(Identity::Unknown);
                }
                return false;
            }
            let index = self.indices[&access.span];
            let redundant = access.write && state[index].holds(access.value);
            if access.write {
                for (span, identity) in self.spans.iter().zip(state.iter_mut()) {
                    if span.overlaps(access.span) {
                        *identity = Identity::Unknown;
                    }
                }
            }
            // A load adds its value to what the span holds; an unvisited span
            // stays unvisited so the fixed point is monotone.
            match &mut state[index] {
                Identity::Unvisited if !access.write => {}
                Identity::Values(values) if !access.write => {
                    if !values.contains(&access.value) {
                        values.push(access.value);
                        values.sort_unstable();
                    }
                }
                identity => *identity = Identity::Values(vec![access.value]),
            }
            return redundant;
        }
        let poll = matches!(
            node.operation,
            Operation::Checkpoint { poll: true, .. } | Operation::BlockStart { poll: true, .. }
        );
        // Outside debugger mode a firing poll stores the homes of its snapshot.
        if poll && self.polls == PollPublication::Stored {
            let prefix = node.operation.snapshot_prefix();
            for (home, operand) in node
                .operation
                .snapshot_homes()
                .into_iter()
                .flatten()
                .zip(&node.operands[prefix..])
            {
                let Some(span) = home_span(*home) else {
                    continue;
                };
                // The home holds the stored value if the poll fires and keeps
                // its identity if it does not. An unvisited home is assumed to
                // hold it, which keeps this transfer monotone.
                let index = self.indices[&span];
                let stored = Identity::Values(vec![operand.vreg()]);
                if !matches!(state[index], Identity::Unvisited)
                    && !state[index].holds(operand.vreg())
                {
                    for (other, identity) in self.spans.iter().zip(state.iter_mut()) {
                        if other.overlaps(span) {
                            *identity = Identity::Unknown;
                        }
                    }
                }
                state[index] = state[index].meet(&stored);
            }
        }
        // Host code, translated calls and debugger polls may read or write
        // any home; monitor and NZCV stores write the context directly.
        if node.operation.calls_host(self.abi)
            || poll && self.polls == PollPublication::Debugger
            || matches!(
                node.operation,
                Operation::Native { .. }
                    | Operation::GuestCall { .. }
                    | Operation::Scalar(
                        Scalar::Inline { .. }
                            | Scalar::MonitorStore(_)
                            | Scalar::GuestExclusiveStore { .. }
                            | Scalar::PackedFlags(super::super::flags::Packed::Store)
                    )
            )
        {
            state.fill(Identity::Unknown);
        }
        false
    }
}

pub(super) fn run(ir: &mut Ir, pinned: bool, abi: crate::x86_64::Abi) {
    let context = Context::new(ir, abi);
    if context.spans.is_empty() {
        return;
    }
    let mut incoming = vec![vec![Identity::Unvisited; context.spans.len()]; ir.blocks.len()];
    incoming[0].fill(Identity::Unknown);
    loop {
        let mut next = vec![vec![Identity::Unvisited; context.spans.len()]; ir.blocks.len()];
        next[0].fill(Identity::Unknown);
        for (index, block) in ir.blocks.iter().enumerate() {
            let mut state = incoming[index].clone();
            for inst in block.range.iter() {
                context.update(&ir.nodes[inst.index()], &mut state);
            }
            for (edge, successor) in block.successors.iter().enumerate() {
                let arguments = &block.arguments[edge];
                let params = &ir.blocks[successor.index()].params;
                for (out, input) in state.iter().zip(&mut next[successor.index()]) {
                    *input = input.meet(&out.across(arguments, params));
                }
            }
        }
        if incoming == next {
            break;
        }
        incoming = next;
    }
    for (index, block) in ir.blocks.iter().enumerate() {
        let mut state = incoming[index].clone();
        for inst in block.range.iter() {
            let node = &mut ir.nodes[inst.index()];
            let prefix = node.operation.snapshot_prefix();
            if let Some(homes) = node.operation.snapshot_homes_mut() {
                let end = prefix + homes.len();
                let mut read = prefix;
                let mut write = prefix;
                homes.retain(|home| {
                    let operand = node.operands[read];
                    read += 1;
                    let retained = home_span(*home).is_none_or(|span| {
                        pinned
                            && matches!(home, Home::Scalar(offset)
                            if super::super::call_convention::CONVENTION.pinned_homes()
                                .any(|(pinned, _)| pinned == *offset))
                            || !state[context.indices[&span]].holds(operand.vreg())
                    });
                    if retained {
                        node.operands[write] = operand;
                        write += 1;
                    }
                    retained
                });
                node.operands.drain(write..end);
            }
            if context.update(node, &mut state) {
                node.operation = Operation::LocalCopy;
                node.operands.clear();
                node.clobbers = regalloc2::PRegSet::empty();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86_64::compiler::graph::ir::BasicBlock;
    use regalloc2::{Block, Inst, InstRange, Operand, PRegSet, RegClass};

    fn node(operation: Scalar, operands: Vec<Operand>) -> Node {
        Node {
            operation: Operation::Scalar(operation),
            operands,
            clobbers: PRegSet::empty(),
        }
    }

    /// B0 loads X1 and enters the loop B1 with it as the parameter; B1 stores
    /// the parameter back to X1 and passes a new value on the back edge.
    fn graph(back_edge: bool) -> Ir {
        let value = |index| VReg::new(index, RegClass::Int);
        let jump = || Node {
            operation: Operation::Jump,
            operands: Vec::new(),
            clobbers: PRegSet::empty(),
        };
        let x1 = 8;
        let nodes = vec![
            node(Scalar::ContextArgument, vec![Operand::reg_def(value(0))]),
            node(
                Scalar::Load(x1),
                vec![Operand::reg_use(value(0)), Operand::reg_def(value(1))],
            ),
            jump(),
            node(
                Scalar::Store(x1),
                vec![Operand::reg_use(value(0)), Operand::reg_use(value(2))],
            ),
            node(
                Scalar::Load(16),
                vec![Operand::reg_use(value(0)), Operand::reg_def(value(3))],
            ),
            jump(),
        ];
        let block =
            |start, end, params, successors: Vec<usize>, arguments, predecessors: Vec<usize>| {
                BasicBlock {
                    range: InstRange::new(Inst::new(start), Inst::new(end)),
                    params,
                    successors: successors.into_iter().map(Block::new).collect(),
                    predecessors: predecessors.into_iter().map(Block::new).collect(),
                    arguments,
                }
            };
        let (successors, arguments, predecessors) = if back_edge {
            (vec![1], vec![vec![value(3)]], vec![0, 1])
        } else {
            (vec![], vec![], vec![0])
        };
        Ir {
            entry: 0x1000,
            nodes,
            blocks: vec![
                block(0, 3, vec![], vec![1], vec![vec![value(1)]], vec![]),
                block(3, 6, vec![value(2)], successors, arguments, predecessors),
            ],
            split_edges: Vec::new(),
            homes: Vec::new(),
            mutable_homes: None,
            locals: None,
            values: 4,
            events: Vec::new(),
            targets: Vec::new(),
            linked: true,
            bounded: false,
            polls: PollPublication::Stored,
            call_flags: Default::default(),
            native_memory: None,
        }
    }

    #[test]
    fn loop_parameter_store_survives_the_back_edge_rebinding() {
        let mut straight = graph(false);
        run(&mut straight, false, crate::x86_64::Abi::SystemV);
        assert!(matches!(straight.nodes[3].operation, Operation::LocalCopy));

        let mut looped = graph(true);
        run(&mut looped, false, crate::x86_64::Abi::SystemV);
        assert!(matches!(
            looped.nodes[3].operation,
            Operation::Scalar(Scalar::Store(8))
        ));
    }
}
