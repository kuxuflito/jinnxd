use super::super::ir::{BasicBlock, Node};
use super::*;

const SPILL_TEMPORARIES_PER_CLASS: u32 = 4;

/// The order in which an operation's uses are placed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Fixed,
    Late,
    Early,
}

struct BlockRegisters {
    call_registers: [u32; 2],
    local_free: [u32; 2],
    temporary: [u32; 2],
}

pub(super) struct Placement {
    pub(super) output: Output,
    pub(super) preferred: [u32; 2],
    available: [u32; 2],
    live_slots: storage::LiveSlots,
    entry_moves: Vec<(Allocation, Allocation, RegClass)>,
    places: Vec<Allocation>,
    before: Vec<(Allocation, Allocation, RegClass)>,
    after: Vec<(Allocation, Allocation, RegClass)>,
    forced: Vec<bool>,
    released: Vec<bool>,
    free_slots: [Vec<Allocation>; 2],
    occupied: Occupied,
}

impl Placement {
    pub(super) fn new(ir: &Ir, environment: &MachineEnv, mut output: Output) -> Self {
        let available: [u32; 2] = std::array::from_fn(|class| {
            environment.preferred_regs_by_class[class]
                .into_iter()
                .chain(environment.non_preferred_regs_by_class[class])
                .fold(0, |bits, reg| bits | mask(reg))
        });
        let preferred: [u32; 2] = std::array::from_fn(|class| {
            environment.preferred_regs_by_class[class]
                .into_iter()
                .fold(0, |bits, reg| bits | mask(reg))
        });
        for node in &ir.nodes {
            output.inst_alloc_offsets.push(output.allocs.len() as u32);
            output
                .allocs
                .extend(node.operands.iter().map(|_| Allocation::none()));
        }
        Self {
            output,
            available,
            preferred,
            live_slots: storage::LiveSlots::default(),
            entry_moves: Vec::new(),
            places: Vec::new(),
            before: Vec::new(),
            after: Vec::new(),
            forced: Vec::new(),
            released: vec![false; ir.values],
            free_slots: Default::default(),
            occupied: Occupied::new(ir.values * if ir.locals.is_some() { 2 } else { 1 }),
        }
    }

    fn block_registers(&self, ir: &Ir, block: &BasicBlock) -> BlockRegisters {
        let mut fixed = [0u32; 2];
        let mut clobbered = [0u32; 2];
        for instruction in block.range.iter() {
            let node = &ir.nodes[instruction.index()];
            for operand in &node.operands {
                if let Constraint::FixedReg(register) = operand.constraint() {
                    fixed[register.class() as usize] |= mask(register);
                }
            }
            for register in node.clobbers {
                clobbered[register.class() as usize] |= mask(register);
            }
        }
        // Each block reserves four spill temporaries per class,
        // preferring caller-saved registers. Fixed operands remain available
        // to their instructions, rather than becoming runtime-pinned homes.
        let mut temporary = [0u32; 2];
        for class in 0..2 {
            for candidates in [
                clobbered[class] & !fixed[class],
                self.available[class] & !fixed[class],
                self.available[class],
            ] {
                let mut candidates = candidates & !temporary[class];
                while temporary[class].count_ones() < SPILL_TEMPORARIES_PER_CLASS && candidates != 0
                {
                    let bit = candidates & candidates.wrapping_neg();
                    temporary[class] |= bit;
                    candidates &= !bit;
                }
            }
        }
        let call_registers =
            std::array::from_fn(|class| self.available[class] & (fixed[class] | clobbered[class]));
        let local_free: [u32; 2] = std::array::from_fn(|class| {
            self.available[class] & !(fixed[class] | clobbered[class] | temporary[class])
        });
        BlockRegisters {
            call_registers,
            local_free,
            temporary,
        }
    }

    pub(super) fn place_block(
        &mut self,
        ir: &Ir,
        block: &BasicBlock,
        values: &mut Homes,
    ) -> Result<(), CompileError> {
        values.mutable.begin_block();
        self.live_slots.clear();
        for &value in &values.global_values {
            self.live_slots
                .assign(value, values.homes[value], values.classes[value]);
        }
        let mut registers = self.block_registers(ir, block);
        self.place_parameters(ir, block, values, &mut registers);
        for instruction in block.range.iter() {
            self.place_instruction(ir, instruction, values, &mut registers)?;
        }
        for value in block.arguments.iter().flatten() {
            let value = values.id(*value);
            values.uses[value] -= 1;
            if values.uses[value] == 0 {
                self.release(value, values, &mut registers.local_free);
            }
        }
        Ok(())
    }

    fn place_parameters(
        &mut self,
        ir: &Ir,
        block: &BasicBlock,
        values: &mut Homes,
        registers: &mut BlockRegisters,
    ) {
        self.entry_moves.clear();
        for value in &block.params {
            let id = values.id(*value);
            let class = value.class() as usize;
            if values.homes[id].is_none() {
                // Edge-only and cold Any inputs already have valid direct
                // storage. Loading them on entry would add hot traffic.
                values.homes[id] =
                    if values.requires_register[id] && registers.local_free[class] != 0 {
                        let register = PReg::new(
                            registers.local_free[class].trailing_zeros() as usize,
                            value.class(),
                        );
                        registers.local_free[class] &= !mask(register);
                        Allocation::reg(register)
                    } else {
                        values.incoming[id]
                    };
            }
            self.live_slots.assign(id, values.homes[id], value.class());
            if !values.global[id] {
                values
                    .mutable
                    .assign(ir, id, value.class(), values.homes[id]);
            }
            if values.homes[id] != values.incoming[id] {
                self.entry_moves
                    .push((values.incoming[id], values.homes[id], value.class()));
                if !values.global[id] {
                    // A local resident in a register does not need its incoming copy.
                    // Its slot can hold another local.
                    self.free_slots[class].push(values.incoming[id]);
                }
            }
        }
        // Incoming slots fill distinct local registers, so entry copies have
        // no transfer dependency and can be appended directly.
        debug_assert!(
            self.entry_moves
                .iter()
                .all(|(from, to, _)| from.as_stack().is_some() && to.as_reg().is_some())
        );
        local_moves(
            &self.entry_moves,
            || free_scratch(self.preferred, &self.entry_moves, &[]),
            ProgPoint::before(block.range.first()),
            &mut self.output,
        );
    }

    fn place_local_copy(
        &mut self,
        node: &Node,
        instruction: regalloc2::Inst,
        start: usize,
        values: &mut Homes,
        registers: &mut BlockRegisters,
    ) -> Result<(), CompileError> {
        let from = values.id(node.operands[0].vreg());
        let to = values.id(node.operands[1].vreg());
        let class = node.operands[1].class();
        if values.homes[from].is_none() {
            return Err(error("capture has no current local value"));
        }
        if values.homes[to].is_none() {
            values.homes[to] = if registers.local_free[class as usize] != 0 {
                let register = PReg::new(
                    registers.local_free[class as usize].trailing_zeros() as usize,
                    class,
                );
                registers.local_free[class as usize] &= !mask(register);
                Allocation::reg(register)
            } else {
                self.free_slots[class as usize].pop().unwrap_or_else(|| {
                    allocation_moves::slot(&mut self.output.num_spillslots, class)
                })
            };
            self.live_slots.assign(to, values.homes[to], class);
        }
        self.output.allocs[start] = values.homes[from];
        self.output.allocs[start + 1] = values.homes[to];
        if values.homes[from] != values.homes[to] {
            let moves = [(values.homes[from], values.homes[to], class)];
            local_moves(
                &moves,
                || {
                    free_scratch(
                        std::array::from_fn(|class| {
                            registers.temporary[class] | registers.local_free[class]
                        }),
                        &moves,
                        &[],
                    )
                },
                ProgPoint::before(instruction),
                &mut self.output,
            );
        }
        for value in [from, to] {
            values.uses[value] -= 1;
            if values.uses[value] == 0 {
                self.release(value, values, &mut registers.local_free);
            }
        }
        Ok(())
    }

    fn place_instruction(
        &mut self,
        ir: &Ir,
        instruction: regalloc2::Inst,
        values: &mut Homes,
        registers: &mut BlockRegisters,
    ) -> Result<(), CompileError> {
        let node = &ir.nodes[instruction.index()];
        let start = self.output.inst_alloc_offsets[instruction.index()] as usize;
        let end = start + node.operands.len();
        if values.local_mode && matches!(node.operation, super::super::ir::Operation::LocalCopy) {
            return self.place_local_copy(node, instruction, start, values, registers);
        }
        self.places.clear();
        self.places.resize(node.operands.len(), Allocation::none());
        self.occupied.clear();
        // Distinguish a clobber from an unused phase.
        for register in node.clobbers {
            self.occupied.clobber(register);
        }
        // Uses are placed before results. Reserve fixed result registers first,
        // so a use in an overlapping phase cannot select one as a temporary.
        for operand in &node.operands {
            if operand.kind() == Kind::Def
                && let Constraint::FixedReg(register) = operand.constraint()
            {
                let owner =
                    values.id(operand.vreg()) + if values.local_mode { ir.values } else { 0 };
                self.occupied
                    .assign(register, phase(operand.kind(), operand.pos()), owner)?;
            }
        }
        self.before.clear();
        self.after.clear();
        self.forced.clear();
        self.forced.resize(node.operands.len(), false);
        for operand in &node.operands {
            if let Constraint::Reuse(input) = operand.constraint() {
                self.forced[input] = true;
            }
        }
        self.place_uses(node, values, registers)?;
        self.release_early_uses(node, values, registers);
        self.place_definitions(ir, node, values, registers)?;
        self.emit_instruction_moves(instruction, registers);
        self.output.allocs[start..end].copy_from_slice(&self.places);
        for operand in &node.operands {
            let value = values.id(operand.vreg());
            if values.uses[value] == 0 {
                self.release(value, values, &mut registers.local_free);
            }
        }
        Ok(())
    }

    fn emit_instruction_moves(&mut self, instruction: regalloc2::Inst, registers: &BlockRegisters) {
        for (moves, point) in [
            (&self.before, ProgPoint::before(instruction)),
            (&self.after, ProgPoint::after(instruction)),
        ] {
            local_moves(
                moves,
                || {
                    free_scratch(
                        std::array::from_fn(|class| {
                            (registers.temporary[class] | registers.local_free[class])
                                & self.preferred[class]
                        }),
                        moves,
                        &self.places,
                    )
                },
                point,
                &mut self.output,
            );
        }
    }

    fn place_uses(
        &mut self,
        node: &Node,
        values: &Homes,
        registers: &BlockRegisters,
    ) -> Result<(), CompileError> {
        // Fixed uses must be placed before flexible uses consume scratch.
        // Late uses come next: they need a register free in both phases,
        // while an early use can also take one the operation clobbers.
        for pass in [Pass::Fixed, Pass::Late, Pass::Early] {
            for (operand_index, operand) in node.operands.iter().enumerate() {
                let operand_pass = match (operand.constraint(), operand.pos()) {
                    (Constraint::FixedReg(_), _) => Pass::Fixed,
                    (_, Position::Late) => Pass::Late,
                    (_, Position::Early) => Pass::Early,
                };
                if operand.kind() != Kind::Use || operand_pass != pass {
                    continue;
                }
                let value = values.id(operand.vreg());
                let home = values.homes[value];
                if home.is_none() {
                    return Err(error("use has no definition"));
                }
                let timing = phase(operand.kind(), operand.pos());
                let place = match operand.constraint() {
                    Constraint::FixedReg(register) => Allocation::reg(register),
                    Constraint::Any if !self.forced[operand_index] => home,
                    _ if home.as_reg().is_some()
                        && (!self.forced[operand_index]
                            || values.uses[value]
                                == node
                                    .operands
                                    .iter()
                                    .filter(|other| {
                                        other.kind() == Kind::Use
                                            && values.id(other.vreg()) == values.id(operand.vreg())
                                    })
                                    .count()) =>
                    {
                        home
                    }
                    _ => Allocation::reg(select_register(
                        operand.class(),
                        timing,
                        value,
                        registers.call_registers,
                        registers.local_free,
                        registers.temporary,
                        &self.occupied,
                    )?),
                };
                if let Some(register) = place.as_reg() {
                    self.occupied.assign(register, timing, value)?;
                }
                self.places[operand_index] = place;
                if place != home {
                    self.before.push((home, place, operand.class()));
                }
            }
        }
        Ok(())
    }

    fn release_early_uses(
        &mut self,
        node: &Node,
        values: &mut Homes,
        registers: &mut BlockRegisters,
    ) {
        // Last early uses release their block-local register before late
        // results are assigned. Late uses retain it through the operation.
        for operand in &node.operands {
            if operand.kind() == Kind::Use {
                let value = values.id(operand.vreg());
                values.uses[value] -= 1;
                if values.uses[value] == 0 && operand.pos() == Position::Early {
                    self.release(value, values, &mut registers.local_free);
                }
            }
        }
    }

    fn choose_home(
        &mut self,
        ir: &Ir,
        values: &Homes,
        value: usize,
        class: RegClass,
        usable: u32,
        local_free: &mut [u32; 2],
    ) -> Allocation {
        let edge_home = values
            .edge_target
            .get(value)
            .and_then(|target| values.incoming.get(*target))
            .copied()
            .unwrap_or(Allocation::none());
        if usable != 0 {
            let register = values
                .mutable
                .places(ir, value, class)
                .filter_map(|place| place.as_reg())
                .find(|&register| usable & mask(register) != 0)
                .unwrap_or_else(|| PReg::new(usable.trailing_zeros() as usize, class));
            local_free[class as usize] &= !mask(register);
            Allocation::reg(register)
        } else if !values.global[value] && self.live_slots.available(edge_home, class) {
            // An SSA value may remain in a register,
            // while its mutable incoming slot is free.
            edge_home
        } else if let Some(candidate) = values
            .mutable
            .places(ir, value, class)
            .find(|place| self.live_slots.available(*place, class))
        {
            candidate
        } else {
            // Canonical edge storage may hold an earlier
            // stack-resident value. Keep both until its last use.
            // Recycled incoming slots may be occupied by this
            // block's parameters, even if an earlier block freed them.
            std::iter::from_fn(|| self.free_slots[class as usize].pop())
                .find(|place| self.live_slots.available(*place, class))
                .unwrap_or_else(|| allocation_moves::slot(&mut self.output.num_spillslots, class))
        }
    }

    fn place_definitions(
        &mut self,
        ir: &Ir,
        node: &Node,
        values: &mut Homes,
        registers: &mut BlockRegisters,
    ) -> Result<(), CompileError> {
        for fixed_only in [true, false] {
            for (operand_index, operand) in node.operands.iter().enumerate() {
                if operand.kind() != Kind::Def
                    || matches!(operand.constraint(), Constraint::FixedReg(_)) != fixed_only
                {
                    continue;
                }
                let value = values.id(operand.vreg());
                let class = operand.class() as usize;
                let timing = phase(operand.kind(), operand.pos());
                let owner = value + if values.local_mode { ir.values } else { 0 };
                if values.homes[value].is_none() {
                    let usable = registers.local_free[class]
                        & self.occupied.free(operand.class(), timing, owner);
                    values.homes[value] = self.choose_home(
                        ir,
                        values,
                        value,
                        operand.class(),
                        usable,
                        &mut registers.local_free,
                    );
                }
                let home = values.homes[value];
                self.live_slots.assign(value, home, operand.class());
                if !values.global[value] {
                    values.mutable.assign(ir, value, operand.class(), home);
                }
                let place = match operand.constraint() {
                    Constraint::FixedReg(register) => Allocation::reg(register),
                    Constraint::Reuse(input) => self.places[input],
                    _ if home.as_reg().is_some_and(|register| {
                        self.occupied.free(operand.class(), timing, owner) & mask(register) != 0
                    }) =>
                    {
                        home
                    }
                    _ => Allocation::reg(select_register(
                        operand.class(),
                        timing,
                        owner,
                        registers.call_registers,
                        registers.local_free,
                        registers.temporary,
                        &self.occupied,
                    )?),
                };
                let register = place
                    .as_reg()
                    .ok_or_else(|| error("result requires a register"))?;
                // Fixed result registers are excluded from the node's clobbers
                // by the ordinary instruction contract.
                self.occupied.assign(register, timing, owner)?;
                self.places[operand_index] = place;
                if values.local_mode {
                    values.uses[value] -= 1;
                }
                if place != home {
                    self.after.push((place, home, operand.class()));
                }
            }
        }
        Ok(())
    }

    fn release(&mut self, value: usize, values: &Homes, local_free: &mut [u32; 2]) {
        if values.global[value] || self.released[value] {
            return;
        }
        self.released[value] = true;
        let class = values.classes[value] as usize;
        self.live_slots
            .release(value, values.homes[value], values.classes[value]);
        if let Some(register) = values.homes[value].as_reg() {
            local_free[class] |= mask(register);
        } else if !values.homes[value].is_none() {
            self.free_slots[class].push(values.homes[value]);
        }
    }
}
