use super::{
    cfg::Terminator,
    global_memory::remove_unused_definitions,
    ir::{Opcode, Operation, Value},
    local_table::LocalTable,
    ssa::SsaGraph,
};
use std::collections::BTreeMap;

mod patterns;

/// Normalize the real SSA graph before and after resource transforms.
pub(super) fn prepare(graph: &mut SsaGraph) {
    patterns::xmad(graph);
    normalize(graph);
}

pub(super) fn fragment_coord(graph: &mut SsaGraph) {
    patterns::fragment_coord(graph);
}

pub(super) fn normalize(graph: &mut SsaGraph) {
    // Set when the previous round removed unused definitions and found no
    // redundant branches; repeating both on an unchanged graph changes nothing.
    let mut settled = false;
    loop {
        let before = size(graph);
        patterns::simplify_uses(graph);
        let mut copies = Copies::for_graph(graph);
        let mut folded = false;
        for block in &mut graph.graph.blocks {
            for operation in &mut block.operations {
                if let Some(value) = fold(operation).or_else(|| simplify(operation)) {
                    operation.opcode = Opcode::Copy;
                    operation.sources = Box::new([value]);
                    folded = true;
                }
                if matches!(operation.opcode, Opcode::Copy)
                    && let [Value::Local(destination)] = &*operation.destinations
                {
                    copies.insert(*destination, operation.sources[0]);
                }
            }
        }
        for phis in &graph.phis {
            for phi in phis {
                if let Some(&(_, value)) = phi.incoming.first()
                    && value != Value::Local(phi.destination)
                    && phi.incoming.iter().all(|&(_, other)| other == value)
                {
                    copies.insert(phi.destination, value);
                }
            }
        }
        if !copies.is_empty() {
            replace_copies(graph, &copies);
        }
        let derivatives = patterns::derivatives(graph);
        // Use simplification only rewrites operations into copies, so without
        // copies, folds or derivative rewrites this round left the graph unchanged.
        if settled && !folded && copies.is_empty() && !derivatives {
            break;
        }
        remove_unused_definitions(graph);
        let branches = eliminate_redundant_branches(graph);
        if size(graph) == before && copies.is_empty() && !branches {
            break;
        }
        settled = !branches;
    }
}

/// Copies keyed by destination local.
pub(super) struct Copies {
    sources: LocalTable<Value>,
    locals: Vec<u32>,
}

impl Copies {
    fn for_graph(graph: &SsaGraph) -> Self {
        Self::with_table(LocalTable::for_graph(graph))
    }
    pub(super) fn with_table(sources: LocalTable<Value>) -> Self {
        Self {
            sources,
            locals: Vec::new(),
        }
    }
    pub(super) fn insert(&mut self, local: u32, value: Value) {
        if self.sources.insert(local, value).is_none() {
            self.locals.push(local);
        }
    }
    fn get(&self, local: u32) -> Option<Value> {
        self.sources.get(local)
    }
    fn contains(&self, local: u32) -> bool {
        self.sources.contains(local)
    }
    fn is_empty(&self) -> bool {
        self.locals.is_empty()
    }
    /// Resolve each acyclic chain once. Malformed cycles keep the result of a
    /// walk bounded by `walk_limit` steps, so their handling stays unchanged.
    /// Results do not depend on insertion order.
    pub(super) fn resolve(&self, walk_limit: usize) -> LocalTable<Value> {
        let limit = self.sources.limit();
        let mut resolved = LocalTable::with_limit(limit);
        let mut cyclic = LocalTable::with_limit(limit);
        let mut seen = LocalTable::with_limit(limit);
        let mut cycles = Vec::new();
        let mut path = Vec::new();
        for (walk, &start) in self.locals.iter().enumerate() {
            if resolved.contains(start) || cyclic.contains(start) {
                continue;
            }
            path.clear();
            let mut value = Value::Local(start);
            let cycle = loop {
                let Value::Local(local) = value else {
                    break false;
                };
                let Some(next) = self.get(local) else {
                    break false;
                };
                if cyclic.contains(local) || seen.insert(local, walk) == Some(walk) {
                    break true;
                }
                if let Some(result) = resolved.get(local) {
                    value = result;
                    break false;
                }
                path.push(local);
                value = next;
            };
            if cycle {
                for &local in &path {
                    cyclic.insert(local, ());
                    cycles.push(local);
                }
            } else {
                for &local in &path {
                    resolved.insert(local, value);
                }
            }
        }
        for local in cycles {
            let mut value = Value::Local(local);
            for _ in 0..walk_limit {
                let Value::Local(index) = value else { break };
                let Some(next) = self.get(index) else {
                    break;
                };
                value = next;
            }
            resolved.insert(local, value);
        }
        resolved
    }
}

/// Rewrite uses of copied locals to their resolved values and drop the copies.
fn replace_copies(graph: &mut SsaGraph, copies: &Copies) {
    let resolved = copies.resolve(copies.locals.len());
    let source = |value| match value {
        Value::Local(local) => resolved.get(local).unwrap_or(value),
        _ => value,
    };
    for block in &mut graph.graph.blocks {
        for operation in &mut block.operations {
            for value in &mut operation.sources {
                *value = source(*value);
            }
        }
        if let Terminator::Branch { condition, .. } | Terminator::ReturnValue(condition) =
            &mut block.terminator
        {
            *condition = source(*condition);
        }
        block.operations.retain(|operation| {
            !matches!(operation.opcode, Opcode::Copy)
                || !matches!(&*operation.destinations,
                [Value::Local(local)] if copies.contains(*local))
        });
    }
    for phis in &mut graph.phis {
        phis.retain(|phi| !copies.contains(phi.destination));
        for phi in phis {
            for (_, value) in &mut phi.incoming {
                *value = source(*value);
            }
        }
    }
}

fn size(graph: &SsaGraph) -> usize {
    graph
        .graph
        .blocks
        .iter()
        .map(|block| block.operations.len())
        .sum::<usize>()
        + graph.phis.iter().map(Vec::len).sum::<usize>()
}

fn eliminate_redundant_branches(graph: &mut SsaGraph) -> bool {
    let mut changed = false;
    for index in 0..graph.graph.blocks.len() {
        let Terminator::Branch {
            when_true,
            when_false,
            ..
        } = graph.graph.blocks[index].terminator
        else {
            continue;
        };
        if when_true == when_false {
            continue;
        }
        let next = &graph.graph.blocks[when_false];
        if !next.operations.is_empty()
            || !graph.phis[when_false].is_empty()
            || next.terminator != Terminator::Jump(when_true)
        {
            continue;
        }
        // The empty path can still carry a different value into the join.
        if graph.phis[when_true].iter().any(|phi| {
            let direct = phi
                .incoming
                .iter()
                .find(|&&(predecessor, _)| predecessor == index);
            let indirect = phi
                .incoming
                .iter()
                .find(|&&(predecessor, _)| predecessor == when_false);
            match (direct, indirect) {
                (Some((_, direct)), Some((_, indirect))) => direct != indirect,
                _ => true,
            }
        }) {
            continue;
        }
        graph.graph.blocks[index].terminator = Terminator::Jump(when_false);
        for phi in &mut graph.phis[when_true] {
            phi.incoming
                .retain(|&(predecessor, _)| predecessor != index);
        }
        changed = true;
    }
    changed
}

fn simplify(operation: &Operation) -> Option<Value> {
    use Opcode::*;
    let s = &operation.sources;
    if matches!(operation.opcode, ConditionalSelect) {
        return if let Value::Constant(condition) = s[0] {
            Some(s[if condition != 0 { 1 } else { 2 }])
        } else {
            None
        };
    }
    let &[a, b] = &**s else { return None };
    simplify_binary(operation.opcode, a, b)
}

pub(super) fn simplify_binary(opcode: Opcode, a: Value, b: Value) -> Option<Value> {
    use Opcode::*;
    match opcode {
        Add | BitwiseOr | BitwiseExclusiveOr => match (a, b) {
            (Value::Constant(0), value) | (value, Value::Constant(0)) => Some(value),
            _ => None,
        },
        BitwiseAnd => match (a, b) {
            (Value::Constant(u32::MAX), value) | (value, Value::Constant(u32::MAX)) => Some(value),
            (Value::Constant(0), _) | (_, Value::Constant(0)) => Some(Value::Constant(0)),
            _ => None,
        },
        Multiply => match (a, b) {
            (Value::Constant(1), value) | (value, Value::Constant(1)) => Some(value),
            _ => None,
        },
        ShiftLeft | ShiftRightS32 | ShiftRightU32 | Subtract if b == Value::Constant(0) => Some(a),
        _ => None,
    }
    .or_else(|| {
        (matches!(opcode, BitwiseOr)
            && (a == Value::Constant(u32::MAX) || b == Value::Constant(u32::MAX)))
        .then_some(Value::Constant(u32::MAX))
    })
}

fn fold(operation: &Operation) -> Option<Value> {
    use Opcode::*;
    if operation.sources.is_empty() || operation.sources.len() > 3 {
        return None;
    }
    let mut words = [0; 3];
    for (word, source) in words.iter_mut().zip(&operation.sources) {
        let Value::Constant(value) = source else {
            return None;
        };
        *word = *value;
    }
    let [a, b, c] = words;
    let af = f32::from_bits(a);
    let bf = f32::from_bits(b);
    let cf = f32::from_bits(c);
    let predicate = |value| if value { u32::MAX } else { 0 };
    let value = match operation.opcode {
        Add => a.wrapping_add(b),
        Subtract => a.wrapping_sub(b),
        Multiply => a.wrapping_mul(b),
        Negate => a.wrapping_neg(),
        BitCount => a.count_ones(),
        BitwiseAnd => a & b,
        BitwiseOr => a | b,
        BitwiseExclusiveOr => a ^ b,
        BitwiseNot => !a,
        ShiftLeft => a.wrapping_shl(b),
        ShiftRightU32 => a.wrapping_shr(b),
        ShiftRightS32 => (a as i32).wrapping_shr(b) as u32,
        MinimumS32 => (a as i32).min(b as i32) as u32,
        MaximumS32 => (a as i32).max(b as i32) as u32,
        MinimumU32 => a.min(b),
        MaximumU32 => a.max(b),
        ClampS32 if (b as i32) <= (c as i32) => (a as i32).clamp(b as i32, c as i32) as u32,
        ClampU32 if b <= c => a.clamp(b, c),
        CompareEqual => predicate(a == b),
        CompareNotEqual => predicate(a != b),
        CompareLess => predicate((a as i32) < b as i32),
        CompareLessOrEqual => predicate((a as i32) <= b as i32),
        CompareGreater => predicate((a as i32) > b as i32),
        CompareGreaterOrEqual => predicate((a as i32) >= b as i32),
        CompareLessU32 => predicate(a < b),
        CompareLessOrEqualU32 => predicate(a <= b),
        CompareGreaterU32 => predicate(a > b),
        CompareGreaterOrEqualU32 => predicate(a >= b),
        BitfieldExtractU32 | BitfieldExtractS32 => {
            // Folding takes shift counts modulo 32, so a zero width extracts every bit from
            // the offset, as the recorded reference folds it.
            let value = a.wrapping_shr(b & 31) & u32::MAX.wrapping_shr(32u32.wrapping_sub(c));
            if operation.opcode == BitfieldExtractS32 {
                let shift = 32u32.wrapping_sub(c);
                (value.wrapping_shl(shift) as i32).wrapping_shr(shift) as u32
            } else {
                value
            }
        }
        AddF32 => (af + bf).to_bits(),
        MultiplyF32 => (af * bf).to_bits(),
        DivideF32 => (af / bf).to_bits(),
        NegateF32 => (-af).to_bits(),
        ClampF32 if bf <= cf => if af < bf {
            bf
        } else if af > cf {
            cf
        } else {
            af
        }
        .to_bits(),
        CompareEqualF32 => predicate(af == bf),
        // Folding treats != as unordered (true for NaN), as the recorded reference folds it;
        // the emitted SPIR-V comparison is ordered.
        CompareNotEqualF32 => predicate(af != bf),
        CompareLessF32 => predicate(af < bf),
        CompareLessOrEqualF32 => predicate(af <= bf),
        CompareGreaterF32 => predicate(af > bf),
        CompareGreaterOrEqualF32 => predicate(af >= bf),
        IsNanF32 => predicate(af.is_nan()),
        UnpackF16Low => half::f16::from_bits(a as u16).to_f32().to_bits(),
        RoundF32ToHalf => half::f16::from_f32(af).to_f32().to_bits(),
        UnpackF16High => half::f16::from_bits((a >> 16) as u16).to_f32().to_bits(),
        LoadConstantBuffer { slot } => {
            let packed = (u32::from(slot) << 27) | a;
            return Some(Value::ConstantBuffer {
                slot: ((packed >> 27) & 31) as u8,
                word: packed & 0x07ff_ffff,
            });
        }
        _ => return None,
    };
    Some(Value::Constant(value))
}

#[cfg(test)]
mod tests {
    use super::super::cfg::{Block, ControlFlowGraph};
    use super::*;

    #[test]
    fn resolve_copies_matches_bounded_walk_on_random_maps() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = |bound: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % bound
        };
        for _ in 0..20_000 {
            let n = 1 + next(12) as u32;
            let mut copies = BTreeMap::new();
            for local in 0..n {
                if next(4) != 0 {
                    let value = if next(5) == 0 {
                        Value::Argument(next(3) as u16)
                    } else {
                        Value::Local(next(u64::from(n) + 3) as u32)
                    };
                    copies.insert(local, value);
                }
            }
            let limit = if next(2) == 0 {
                copies.len()
            } else {
                copies.len() + next(4) as usize
            };
            // A small table limit stores some locals outside the dense range.
            let table = if next(2) == 0 { 4 } else { 1024 };
            let mut table = Copies::with_table(LocalTable::with_limit(table));
            // Insertion order differs from key order; resolution must not depend on it.
            for (&local, &value) in copies.iter().rev() {
                table.insert(local, value);
            }
            let resolved = table.resolve(limit);
            for local in 0..n + 3 {
                let mut value = Value::Local(local);
                for _ in 0..limit {
                    let Value::Local(index) = value else { break };
                    let Some(&following) = copies.get(&index) else {
                        break;
                    };
                    value = following;
                }
                let new = resolved.get(local).unwrap_or(Value::Local(local));
                assert_eq!(new, value, "copies={copies:?} limit={limit} local={local}");
            }
        }
    }

    #[test]
    fn long_copy_chain_preserves_the_value_at_every_effect() {
        let mut operations: Vec<_> = (0..4096)
            .map(|local| Operation {
                opcode: Opcode::Copy,
                destinations: Box::new([Value::Local(local)]),
                sources: Box::new([if local == 4095 {
                    Value::Argument(0)
                } else {
                    Value::Local(local + 1)
                }]),
            })
            .collect();
        for local in [0, 2048, 4095] {
            operations.push(Operation {
                opcode: Opcode::StoreStorage {
                    binding: 0,
                    volatility: crate::ir::Volatility::Plain,
                },
                destinations: Box::new([]),
                sources: Box::new([Value::Constant(local), Value::Local(local)]),
            });
        }
        let mut graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations,
                    terminator: Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        normalize(&mut graph);
        let operations = &graph.graph.blocks[0].operations;
        assert_eq!(operations.len(), 3);
        for (operation, offset) in operations.iter().zip([0, 2048, 4095]) {
            assert_eq!(
                &*operation.sources,
                &[Value::Constant(offset), Value::Argument(0)]
            );
        }
    }

    /// Copy propagation follows copy chains and the XOR-swap pattern counts uses. Resolving every
    /// copy chain once and counting uses once per graph keeps this pathological but valid graph
    /// near linear; repeated chain walks or whole-graph use scans per candidate make it quadratic.
    #[test]
    fn copy_chains_and_pattern_search_have_bounded_optimization() {
        const CHAIN: u32 = 50_000;
        const PATTERNS: u32 = 10_000;
        let op = |opcode, destination, sources: &[Value]| Operation {
            opcode,
            destinations: Box::new([Value::Local(destination)]),
            sources: sources.into(),
        };
        let store = |offset, value| Operation {
            opcode: Opcode::StoreStorage {
                binding: 0,
                volatility: crate::ir::Volatility::Plain,
            },
            destinations: Box::new([]),
            sources: Box::new([Value::Constant(offset), value]),
        };
        let cb = |slot, word| Value::ConstantBuffer { slot, word };
        let mut operations = Vec::new();
        // A copy chain whose every link is stored.
        for local in 0..CHAIN {
            let source = if local == 0 {
                Value::Argument(0)
            } else {
                Value::Local(local - 1)
            };
            operations.push(op(Opcode::Copy, local, &[source]));
            operations.push(store(local, Value::Local(local)));
        }
        let end = Value::Local(CHAIN - 1);
        for index in 0..PATTERNS {
            // XOR swap: x2 = a ^ b; y2 = x2 ^ b; x3 = x2 ^ y2.
            let x2 = CHAIN + 5 * index;
            let (y2, x3) = (x2 + 1, x2 + 2);
            operations.push(op(
                Opcode::BitwiseExclusiveOr,
                x2,
                &[cb(1, index), cb(2, index)],
            ));
            operations.push(op(
                Opcode::BitwiseExclusiveOr,
                y2,
                &[Value::Local(x2), cb(2, index)],
            ));
            operations.push(op(
                Opcode::BitwiseExclusiveOr,
                x3,
                &[Value::Local(x2), Value::Local(y2)],
            ));
            operations.push(store(CHAIN + 3 * index, Value::Local(y2)));
            operations.push(store(CHAIN + 3 * index + 1, Value::Local(x3)));
            // An XMAD candidate whose low add starts at the chain's end.
            let (low, high) = (x2 + 3, x2 + 4);
            operations.push(op(Opcode::Add, low, &[end, cb(3, index)]));
            operations.push(op(Opcode::Add, high, &[cb(4, index), Value::Local(low)]));
            operations.push(store(CHAIN + 3 * index + 2, Value::Local(high)));
        }
        let mut graph = SsaGraph {
            graph: ControlFlowGraph {
                blocks: vec![Block {
                    operations,
                    terminator: Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            prepare(&mut graph);
            sender.send((graph, start.elapsed())).unwrap();
        });
        let (graph, elapsed) = receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("optimization did not finish within 30 s");
        eprintln!("witness optimized in {elapsed:?}");
        let operations = &graph.graph.blocks[0].operations;
        // Every chain store reads the chain's source; no copy remains.
        assert!(operations.iter().all(|op| op.opcode != Opcode::Copy));
        for (index, operation) in operations[..CHAIN as usize].iter().enumerate() {
            assert_eq!(
                &*operation.sources,
                &[Value::Constant(index as u32), Value::Argument(0)]
            );
        }
        // Each swap stores y2 = a and x3 = b without XOR.
        let swaps = operations[CHAIN as usize..]
            .iter()
            .filter(|op| op.opcode == Opcode::BitwiseExclusiveOr)
            .count();
        assert_eq!(swaps, 0);
        let stored: std::collections::BTreeMap<_, _> = operations
            .iter()
            .filter_map(|op| match (&op.opcode, &*op.sources) {
                (Opcode::StoreStorage { .. }, [Value::Constant(offset), value]) => {
                    Some((*offset, *value))
                }
                _ => None,
            })
            .collect();
        for index in [0, PATTERNS - 1] {
            assert_eq!(stored[&(CHAIN + 3 * index)], cb(1, index));
            assert_eq!(stored[&(CHAIN + 3 * index + 1)], cb(2, index));
        }
    }
}
