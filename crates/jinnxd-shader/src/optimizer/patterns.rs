use super::*;

/// Defining operation of each local.
type Definitions<'a> = LocalTable<&'a Operation>;

fn definitions(graph: &SsaGraph) -> Definitions<'_> {
    let mut definitions = LocalTable::for_graph(graph);
    for operation in graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
    {
        for value in &operation.destinations {
            if let Value::Local(local) = *value {
                definitions.insert(local, operation);
            }
        }
    }
    definitions
}

fn operation<'a>(definitions: &Definitions<'a>, value: Value) -> Option<&'a Operation> {
    if let Value::Local(local) = value {
        definitions.get(local)
    } else {
        None
    }
}

fn copy_sources(definitions: &Definitions) -> LocalTable<Value> {
    let mut copies = Copies::with_table(LocalTable::for_size(definitions.len()));
    for (local, operation) in definitions.iter() {
        if matches!(operation.opcode, Opcode::Copy)
            || matches!(operation.opcode, Opcode::Add) && operation.sources[1] == Value::Constant(0)
        {
            copies.insert(local, operation.sources[0]);
        }
    }
    copies.resolve(definitions.len())
}
fn copy_source(copies: &LocalTable<Value>, value: Value) -> Value {
    if let Value::Local(local) = value {
        copies.get(local).unwrap_or(value)
    } else {
        value
    }
}

fn masked(definitions: &Definitions, value: Value) -> Option<Value> {
    let operation = operation(definitions, value)?;
    (operation.opcode == Opcode::BitwiseAnd && operation.sources[1] == Value::Constant(0xffff))
        .then_some(operation.sources[0])
}

fn shifted(definitions: &Definitions, value: Value, opcode: Opcode) -> Option<Value> {
    let operation = operation(definitions, value)?;
    (operation.opcode == opcode && operation.sources[1] == Value::Constant(16))
        .then_some(operation.sources[0])
}

fn low_product(definitions: &Definitions, value: Value) -> Option<(Value, Value, Option<Value>)> {
    let mut operation = operation(definitions, value)?;
    let addend = if operation.opcode == Opcode::Add {
        let addend = operation.sources[1];
        operation = self::operation(definitions, operation.sources[0])?;
        Some(addend)
    } else {
        None
    };
    if operation.opcode != Opcode::Multiply {
        return None;
    }
    Some((
        masked(definitions, operation.sources[0])?,
        masked(definitions, operation.sources[1])?,
        addend,
    ))
}

fn high_product(
    definitions: &Definitions,
    value: Value,
    x: Value,
    y: Value,
    packed: bool,
    copies: &LocalTable<Value>,
) -> bool {
    let Some(product) = shifted(definitions, value, Opcode::ShiftLeft)
        .and_then(|value| operation(definitions, value))
    else {
        return false;
    };
    if product.opcode != Opcode::Multiply
        || shifted(definitions, product.sources[0], Opcode::ShiftRightU32) != Some(x)
    {
        return false;
    }
    if packed {
        shifted(definitions, product.sources[1], Opcode::ShiftRightU32)
            .map(|value| copy_source(copies, value))
            == Some(y)
    } else {
        masked(definitions, product.sources[1]) == Some(y)
    }
}

fn xmad_match(
    definitions: &Definitions,
    add: &Operation,
    copies: &LocalTable<Value>,
) -> Option<(Value, Value, Option<Value>)> {
    if !matches!(add.opcode, Opcode::Add) {
        return None;
    }
    if let Some(low_add) = operation(definitions, add.sources[1])
        && low_add.opcode == Opcode::Add
        && let Some((x, y, addend)) =
            low_product(definitions, copy_source(copies, low_add.sources[0]))
        && let Some(shift) = shifted(definitions, low_add.sources[1], Opcode::ShiftLeft)
    {
        let packed = copy_source(copies, shift);
        if let Some(or) = operation(definitions, packed)
            && or.opcode == Opcode::BitwiseOr
            && let Some(product) = masked(definitions, or.sources[0])
                .map(|value| copy_source(copies, value))
                .and_then(|value| operation(definitions, value))
            && product.opcode == Opcode::Multiply
            && masked(definitions, product.sources[0]) == Some(x)
            && shifted(definitions, product.sources[1], Opcode::ShiftRightU32) == Some(y)
            && shifted(definitions, or.sources[1], Opcode::ShiftLeft) == Some(y)
            && high_product(definitions, add.sources[0], x, packed, true, copies)
        {
            return Some((x, y, addend));
        }
    }
    let (x, y, addend) = low_product(definitions, copy_source(copies, add.sources[1]))?;
    if matches!(y, Value::Constant(value) if value <= u16::MAX.into())
        && high_product(definitions, add.sources[0], x, y, false, copies)
    {
        Some((x, y, addend))
    } else {
        None
    }
}

pub(super) fn xmad(graph: &mut SsaGraph) {
    let definitions = definitions(graph);
    let mut next = definitions
        .iter()
        .map(|(local, _)| local)
        .chain(graph.phis.iter().flatten().map(|phi| phi.destination))
        .max()
        .unwrap_or(0);
    let copies = copy_sources(&definitions);
    let matches: Vec<_> = graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .map(|operation| xmad_match(&definitions, operation, &copies))
        .collect();
    let mut start = 0;
    for block in &mut graph.graph.blocks {
        let block_matches = &matches[start..start + block.operations.len()];
        start += block.operations.len();
        if block_matches.iter().all(Option::is_none) {
            continue;
        }
        let mut result = Vec::with_capacity(block.operations.len());
        for (mut operation, &found) in std::mem::take(&mut block.operations)
            .into_iter()
            .zip(block_matches)
        {
            if let Some((x, y, addend)) = found {
                if addend.is_some() && next.checked_add(1).is_none() {
                    result.push(operation);
                    continue;
                }
                operation.sources = Box::new([x, y]);
                operation.opcode = Opcode::Multiply;
                if let Some(addend) = addend {
                    next += 1;
                    let destination = std::mem::replace(
                        &mut operation.destinations,
                        Box::new([Value::Local(next)]),
                    );
                    result.push(operation);
                    result.push(Operation {
                        opcode: Opcode::Add,
                        destinations: destination,
                        sources: Box::new([Value::Local(next), addend]),
                    });
                    continue;
                }
            }
            result.push(operation);
        }
        block.operations = result;
    }
}

pub(super) fn simplify_uses(graph: &mut SsaGraph) {
    let mut candidates = false;
    let mut exclusive_or = false;
    for operation in graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
    {
        match operation.opcode {
            Opcode::UnpackF16Low | Opcode::UnpackF16High | Opcode::CompareNotEqual => {
                candidates = true;
            }
            Opcode::BitwiseExclusiveOr => exclusive_or = true,
            _ => {}
        }
    }
    if !candidates && !exclusive_or {
        return;
    }
    let definitions = definitions(graph);
    // Only the exclusive-or pattern reads use counts.
    let counts = if exclusive_or {
        use_counts(graph)
    } else {
        BTreeMap::new()
    };
    let mut replacements = BTreeMap::new();
    for operation in graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
    {
        let [Value::Local(destination)] = &*operation.destinations else {
            continue;
        };
        let value = match operation.opcode {
            Opcode::UnpackF16Low | Opcode::UnpackF16High => {
                self::operation(&definitions, operation.sources[0])
                    .filter(|pack| pack.opcode == Opcode::PackF16)
                    .map(|pack| {
                        pack.sources[usize::from(operation.opcode == Opcode::UnpackF16High)]
                    })
            }
            Opcode::CompareNotEqual => {
                let (a, b) = if matches!(operation.sources[0], Value::Constant(_)) {
                    (operation.sources[1], operation.sources[0])
                } else {
                    (operation.sources[0], operation.sources[1])
                };
                (b == Value::Constant(0))
                    .then(|| self::operation(&definitions, a))
                    .flatten()
                    .filter(|comparison| comparison_opcode(comparison.opcode))
                    .map(|_| a)
            }
            Opcode::BitwiseExclusiveOr => {
                let x = operation.sources[0];
                let y = operation.sources[1];
                if let Some(temp) = self::operation(&definitions, x)
                    && let Some(other) = self::operation(&definitions, y)
                    && x != y
                    && temp.opcode == Opcode::BitwiseExclusiveOr
                    && other.opcode == Opcode::BitwiseExclusiveOr
                    && other.sources[0] == x
                    && other.sources[1] == temp.sources[1]
                    && matches!(x, Value::Local(local) if counts.get(&local) == Some(&2))
                    && let [Value::Local(t)] = &*temp.destinations
                    && let [Value::Local(o)] = &*other.destinations
                {
                    replacements.insert(*t, temp.sources[1]);
                    replacements.insert(*o, temp.sources[0]);
                    Some(x)
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(value) = value {
            replacements.insert(*destination, value);
        }
    }
    for operation in graph
        .graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.operations)
    {
        if let [Value::Local(local)] = &*operation.destinations
            && let Some(&source) = replacements.get(local)
        {
            operation.opcode = Opcode::Copy;
            operation.sources = Box::new([source]);
        }
    }
}

fn comparison_opcode(opcode: Opcode) -> bool {
    use Opcode::*;
    matches!(
        opcode,
        CompareEqual
            | CompareNotEqual
            | CompareLess
            | CompareLessU32
            | CompareLessOrEqual
            | CompareLessOrEqualU32
            | CompareGreater
            | CompareGreaterU32
            | CompareGreaterOrEqual
            | CompareGreaterOrEqualU32
            | CompareEqualF32
            | CompareNotEqualF32
            | CompareLessF32
            | CompareLessOrEqualF32
            | CompareGreaterF32
            | CompareGreaterOrEqualF32
            | CompareEqualF64
            | CompareNotEqualF64
            | CompareLessF64
            | CompareLessOrEqualF64
            | CompareGreaterF64
            | CompareGreaterOrEqualF64
    )
}

fn use_counts(graph: &SsaGraph) -> BTreeMap<u32, usize> {
    fn add(
        counts: &mut BTreeMap<u32, usize>,
        seen: &mut std::collections::HashSet<u32>,
        sources: impl Iterator<Item = Value>,
    ) {
        seen.clear();
        for value in sources {
            if let Value::Local(local) = value
                && seen.insert(local)
            {
                *counts.entry(local).or_default() += 1;
            }
        }
    }
    let mut counts = BTreeMap::new();
    let mut seen = std::collections::HashSet::new();
    for block in &graph.graph.blocks {
        for operation in &block.operations {
            add(&mut counts, &mut seen, operation.sources.iter().copied());
        }
        if let Terminator::Branch { condition, .. } = block.terminator {
            add(&mut counts, &mut seen, std::iter::once(condition));
        }
    }
    for phi in graph.phis.iter().flatten() {
        add(
            &mut counts,
            &mut seen,
            phi.incoming.iter().map(|&(_, value)| value),
        );
    }
    counts
}

pub(super) fn fragment_coord(graph: &mut SsaGraph) {
    let definitions = definitions(graph);
    let input = |value, w_only: bool| {
        operation(&definitions, value).is_some_and(|operation| match operation.opcode {
            Opcode::LoadAttribute {
                attribute,
                component,
                output: false,
            } => {
                !w_only
                    || attribute == crate::ir::Attribute::BuiltIn(rspirv::spirv::BuiltIn::FragCoord)
                        && component == 3
            }
            _ => false,
        })
    };
    let replacements: Vec<_> = graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .map(|operation| {
            if !matches!(operation.opcode, Opcode::MultiplyF32) {
                return None;
            }
            let multiply = self::operation(&definitions, operation.sources[0])?;
            let divide = self::operation(&definitions, operation.sources[1])?;
            if multiply.opcode == Opcode::MultiplyF32
                && input(multiply.sources[0], false)
                && input(multiply.sources[1], true)
                && divide.opcode == Opcode::DivideF32
                && divide.sources[0] == Value::Constant(1f32.to_bits())
                && input(divide.sources[1], true)
            {
                Some(multiply.sources[0])
            } else {
                None
            }
        })
        .collect();
    for (operation, source) in graph
        .graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.operations)
        .zip(replacements)
    {
        if let Some(source) = source {
            operation.opcode = Opcode::Copy;
            operation.sources = Box::new([source]);
        }
    }
}

/// Returns whether any operation was rewritten.
pub(super) fn derivatives(graph: &mut SsaGraph) -> bool {
    if !graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|operation| matches!(operation.opcode, Opcode::SwizzleAdd))
    {
        return false;
    }
    let definitions = definitions(graph);
    let replacements: Vec<_> = graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .map(|operation| {
            if !matches!(operation.opcode, Opcode::SwizzleAdd) {
                return None;
            }
            let shuffle = self::operation(&definitions, operation.sources[0])?;
            if !matches!(
                shuffle.opcode,
                Opcode::ShuffleXor { .. }
                    | Opcode::WarpShuffle {
                        mode: crate::ir::ShuffleMode::Xor,
                        ..
                    }
            ) || shuffle.destinations.first() != Some(&operation.sources[0])
                || shuffle.sources[0] != operation.sources[1]
                || shuffle.sources[2] != Value::Constant(0x1c03)
            {
                return None;
            }
            let opcode = match (shuffle.sources[1], operation.sources[2]) {
                (Value::Constant(1), Value::Constant(0x99)) => Opcode::DerivativeX,
                (Value::Constant(2), Value::Constant(0xa5)) => Opcode::DerivativeY,
                _ => return None,
            };
            Some(opcode)
        })
        .collect();
    let mut changed = false;
    for (operation, opcode) in graph
        .graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.operations)
        .zip(replacements)
    {
        if let Some(opcode) = opcode {
            operation.opcode = opcode;
            operation.sources = Box::new([operation.sources[1]]);
            changed = true;
        }
    }
    changed
}
