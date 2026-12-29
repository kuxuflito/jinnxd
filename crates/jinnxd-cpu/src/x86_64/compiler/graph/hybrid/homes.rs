use super::*;

pub(super) struct Homes {
    pub(super) local_mode: bool,
    aliases: Option<Vec<usize>>,
    pub(super) classes: Vec<RegClass>,
    pub(super) uses: Vec<usize>,
    pub(super) requires_register: Vec<bool>,
    pub(super) global: Vec<bool>,
    pub(super) incoming: Vec<Allocation>,
    pub(super) homes: Vec<Allocation>,
    pub(super) edge_target: Vec<usize>,
    pub(super) mutable: storage::MutableLocals,
    pub(super) global_values: Vec<usize>,
}

impl Homes {
    #[inline]
    pub(super) fn id(&self, value: regalloc2::VReg) -> usize {
        canonical_id(value, &self.aliases)
    }
}

pub(super) fn collect(ir: &Ir, output: &mut Output) -> Homes {
    let local_mode = ir.locals.is_some();
    let aliases = local_mode.then(|| locals::aliases(ir));
    let id = |value| canonical_id(value, &aliases);
    let mut classes = vec![RegClass::Int; ir.values];
    let mut definitions = vec![usize::MAX; ir.values];
    let mut uses = vec![0usize; ir.values];
    let mut requires_register = vec![false; if local_mode { 0 } else { ir.values }];
    let mut global = vec![false; ir.values];
    let mut incoming = vec![Allocation::none(); if local_mode { 0 } else { ir.values }];
    let mut homes = vec![Allocation::none(); ir.values];
    let mut edge_target = vec![usize::MAX; if local_mode { 0 } else { ir.values }];
    if !local_mode {
        for (block_index, block) in ir.blocks.iter().enumerate() {
            for value in &block.params {
                definitions[id(*value)] = block_index;
                classes[id(*value)] = value.class();
            }
            for instruction in block.range.iter() {
                for operand in &ir.nodes[instruction.index()].operands {
                    classes[id(operand.vreg())] = operand.class();
                    if operand.kind() == Kind::Def {
                        definitions[id(operand.vreg())] = block_index;
                    }
                }
            }
        }
        for (block_index, block) in ir.blocks.iter().enumerate() {
            for instruction in block.range.iter() {
                for operand in &ir.nodes[instruction.index()].operands {
                    if operand.kind() == Kind::Use {
                        let value = id(operand.vreg());
                        uses[value] += 1;
                        requires_register[value] |= operand.constraint() != Constraint::Any;
                        global[value] |= definitions[value] != block_index;
                    }
                }
            }
            // SSA deconstruction uses each edge argument in its predecessor. It
            // does not make the argument itself a global variable.
            for (successor, arguments) in block.successors.iter().zip(&block.arguments) {
                for (value, parameter) in arguments.iter().zip(&ir.blocks[successor.index()].params)
                {
                    uses[id(*value)] += 1;
                    global[id(*value)] |= definitions[id(*value)] != block_index;
                    if edge_target[id(*value)] == usize::MAX {
                        edge_target[id(*value)] = id(*parameter);
                    }
                }
            }
        }
    } else {
        for (block_index, block) in ir.blocks.iter().enumerate() {
            for instruction in block.range.iter() {
                for operand in &ir.nodes[instruction.index()].operands {
                    let value = id(operand.vreg());
                    uses[value] += 1;
                    classes[value] = operand.class();
                    if definitions[value] == usize::MAX {
                        definitions[value] = block_index;
                    }
                    global[value] |= definitions[value] != block_index;
                }
            }
        }
    }
    let mutable =
        storage::MutableLocals::new(ir, &global, &mut incoming, &mut output.num_spillslots);
    assign_global_homes(
        &global,
        &classes,
        &incoming,
        &mut homes,
        &mut output.num_spillslots,
    );
    let global_values: Vec<_> = (0..ir.values)
        .filter(|&value| !local_mode && global[value])
        .collect();
    Homes {
        local_mode,
        aliases,
        classes,
        uses,
        requires_register,
        global,
        incoming,
        homes,
        edge_target,
        mutable,
        global_values,
    }
}

#[inline]
fn canonical_id(value: regalloc2::VReg, aliases: &Option<Vec<usize>>) -> usize {
    aliases
        .as_ref()
        .map_or(value.vreg(), |aliases| aliases[value.vreg()])
}

fn assign_global_homes(
    global: &[bool],
    classes: &[RegClass],
    incoming: &[Allocation],
    homes: &mut [Allocation],
    slots: &mut usize,
) {
    for (value, &global) in global.iter().enumerate() {
        if global {
            homes[value] = incoming
                .get(value)
                .copied()
                .filter(|place| !place.is_none())
                .unwrap_or_else(|| allocation_moves::slot(slots, classes[value]));
        }
    }
}
