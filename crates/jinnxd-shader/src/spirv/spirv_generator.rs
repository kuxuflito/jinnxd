//! Emits SPIR-V from the structured AST: blocks, assignments and expressions.
use super::super::ir::Opcode;
use super::aggregate_type::AggregateType;
use super::structured_program::*;

/// Labels of one tree block: the first is the block's entry; each later one starts the code after a
/// child block.
#[derive(Default)]
struct Labels {
    labels: Vec<u32>,
    entries: usize,
}

impl super::Emitter {
    fn tree_label(&mut self, labels: &mut [Labels], block: usize, index: usize) -> u32 {
        while labels[block].labels.len() <= index {
            let id = self.b.id();
            labels[block].labels.push(id);
        }
        labels[block].labels[index]
    }

    fn next_tree_label(&mut self, labels: &mut [Labels], block: usize) -> u32 {
        let entries = labels[block].entries;
        self.tree_label(labels, block, entries)
    }

    fn enter_tree_block(&mut self, labels: &mut [Labels], block: usize) {
        let label = self.next_tree_label(labels, block);
        labels[block].entries += 1;
        self.begin(label);
    }

    fn tree_condition(
        &mut self,
        tree: &StructuredFunction,
        expr: usize,
        flags: &[Option<u32>],
        constants: (u32, u32),
    ) -> u32 {
        // Postorder over the expression; conditions can chain many gotos.
        let mut values: Vec<u32> = Vec::new();
        let mut pending = vec![(expr, false)];
        while let Some((expr, ready)) = pending.pop() {
            let operands = match tree.exprs[expr] {
                Expr::Not(a) => vec![a],
                Expr::And(a, b) | Expr::Or(a, b) => vec![a, b],
                _ => Vec::new(),
            };
            if !ready && !operands.is_empty() {
                pending.push((expr, true));
                pending.extend(operands.iter().rev().map(|&operand| (operand, false)));
                continue;
            }
            let value = match tree.exprs[expr] {
                Expr::Value(value) => self.typed_value(value, AggregateType::BOOL),
                Expr::Constant(true) => constants.0,
                Expr::Constant(false) => constants.1,
                Expr::Flag(flag) => self
                    .b
                    .load(
                        self.boolean,
                        None,
                        flags[flag].expect("live goto flag has a variable"),
                        None,
                        [],
                    )
                    .unwrap(),
                Expr::Not(_) => {
                    let operand = values.pop().unwrap();
                    self.b.logical_not(self.boolean, None, operand).unwrap()
                }
                Expr::And(..) | Expr::Or(..) => {
                    let right = values.pop().unwrap();
                    let left = values.pop().unwrap();
                    if matches!(tree.exprs[expr], Expr::Or(..)) {
                        self.b.logical_or(self.boolean, None, left, right).unwrap()
                    } else {
                        self.b.logical_and(self.boolean, None, left, right).unwrap()
                    }
                }
            };
            values.push(value);
        }
        values.pop().unwrap()
    }

    /// Emits one function from its structured AST.
    pub(super) fn tree_function(&mut self, tree: &StructuredFunction) {
        use rspirv::spirv::{LoopControl, SelectionControl};
        let constants = (self.constant_bool(true), self.constant_bool(false));
        let flags: Vec<Option<u32>> = tree
            .flags
            .iter()
            .map(|&(_, local)| match self.locals[local as usize] {
                super::Storage::Variable(pointer) => Some(pointer),
                _ => None,
            })
            .collect();
        let mut labels: Vec<Labels> = (0..tree.nodes.len()).map(|_| Labels::default()).collect();
        // Loop header and continue target of each do-while.
        let mut loops = vec![(0, 0); tree.nodes.len()];
        let mut current = MAIN;
        labels[MAIN].labels.push(self.current_label);
        labels[MAIN].entries = 1;
        tree.walk(|event| match event {
            Event::Enter(block) => {
                let parent = tree.parent(block).unwrap_or(MAIN);
                match tree.block_kind(block) {
                    Some(BlockKind::If) => {
                        let otherwise = match tree.next(block) {
                            Some(next) if tree.is_block(next, BlockKind::Else) => next,
                            _ => parent,
                        };
                        let condition = tree.condition(block).unwrap();
                        let condition = self.tree_condition(tree, condition, &flags, constants);
                        let merge = self.next_tree_label(&mut labels, parent);
                        let yes = self.next_tree_label(&mut labels, block);
                        let no = self.next_tree_label(&mut labels, otherwise);
                        self.b
                            .selection_merge(merge, SelectionControl::NONE)
                            .unwrap();
                        self.b.branch_conditional(condition, yes, no, []).unwrap();
                    }
                    Some(BlockKind::DoWhile) => {
                        let continuing = self.b.id();
                        let header = self.b.id();
                        self.b.branch(header).unwrap();
                        self.begin(header);
                        loops[block] = (header, continuing);
                        let merge = self.next_tree_label(&mut labels, parent);
                        self.b
                            .loop_merge(merge, continuing, LoopControl::NONE, [])
                            .unwrap();
                        let body = self.tree_label(&mut labels, block, 0);
                        self.b.branch(body).unwrap();
                    }
                    _ => {}
                }
                current = block;
                self.enter_tree_block(&mut labels, block);
            }
            Event::Leave(block) => {
                let parent = tree.parent(block).unwrap_or(MAIN);
                let ends = tree.last(block).is_some_and(|last| {
                    matches!(
                        tree.nodes[last].kind,
                        Kind::Break
                            | Kind::Continue
                            | Kind::Return
                            | Kind::ReturnValue(_)
                            | Kind::Discard
                    )
                });
                if tree.is_block(block, BlockKind::DoWhile) {
                    let (header, continuing) = loops[block];
                    if ends {
                        // The loop body always branches to the continue block; after a
                        // terminator that branch needs its own block.
                        let label = self.b.id();
                        self.begin(label);
                    }
                    self.b.branch(continuing).unwrap();
                    self.begin(continuing);
                    let condition = tree.condition(block).unwrap();
                    let condition = self.tree_condition(tree, condition, &flags, constants);
                    let merge = self.next_tree_label(&mut labels, parent);
                    self.b
                        .branch_conditional(condition, header, merge, [])
                        .unwrap();
                } else if !ends {
                    let merge = self.next_tree_label(&mut labels, parent);
                    self.b.branch(merge).unwrap();
                }
                let has_else = tree
                    .next(block)
                    .is_some_and(|next| tree.is_block(next, BlockKind::Else));
                if !has_else {
                    current = parent;
                    self.enter_tree_block(&mut labels, parent);
                }
            }
            Event::Visit(node) => {
                match tree.nodes[node].kind {
                    Kind::Operation(index) => {
                        let operation = &tree.operations[index];
                        self.ast_statement(operation);
                    }
                    Kind::Assign { flag, value } => {
                        let value = self.tree_condition(tree, value, &flags, constants);
                        self.store(flags[flag].expect("live goto flag has a variable"), value);
                    }
                    Kind::Break | Kind::Continue => {
                        let mut block = current;
                        while !tree.is_block(block, BlockKind::DoWhile) {
                            block = tree.parent(block).unwrap();
                        }
                        let target = if tree.nodes[node].kind == Kind::Break {
                            let parent = tree.parent(block).unwrap();
                            self.next_tree_label(&mut labels, parent)
                        } else {
                            loops[block].1
                        };
                        self.b.branch(target).unwrap();
                    }
                    Kind::Return => self.return_outputs(),
                    Kind::ReturnValue(value) => {
                        let value = self.typed_value(value, FUNC_PARAMETER_TYPE);
                        self.b.ret_value(value).unwrap();
                    }
                    Kind::Discard => self.b.kill().unwrap(),
                    Kind::Goto | Kind::Block { .. } => unreachable!("eliminated goto or block"),
                }
                if matches!(
                    tree.nodes[node].kind,
                    Kind::Break
                        | Kind::Continue
                        | Kind::Return
                        | Kind::ReturnValue(_)
                        | Kind::Discard
                ) && tree.next(node).is_some()
                {
                    // Code after a terminator in the same block is unreachable.
                    let label = self.b.id();
                    self.begin(label);
                }
            }
        });
        // Functions must always end with a return.
        if !tree.main_ends_with_terminator() {
            self.return_outputs();
        }
    }
}

impl super::Emitter {
    fn ast_statement(&mut self, operation: &AstOperation) {
        let sources: Vec<u32> = operation
            .sources
            .iter()
            .zip(&operation.source_types)
            .map(|(&value, &ty)| {
                let ty = match operation.opcode {
                    AstOpcode::Instruction(
                        Opcode::Copy | Opcode::ConditionalSelect | Opcode::Call(_),
                    )
                    | AstOpcode::Logical(_)
                    | AstOpcode::VectorExtract(_) => ty,
                    _ if ty == AggregateType::F64 => ty,
                    _ => self.value_type(value),
                };
                self.typed_value(value, ty)
            })
            .collect();
        let values = self.ast_instruction(operation, &sources);
        for (&destination, value) in operation.destinations.iter().zip(values) {
            self.store_destination(destination, value);
        }
    }

    fn ast_instruction(&mut self, operation: &AstOperation, sources: &[u32]) -> Vec<u32> {
        let opcode = match operation.opcode {
            AstOpcode::VectorExtract(index) => {
                let ty = self.physical_type(operation.payload);
                return vec![
                    self.b
                        .composite_extract(ty, None, sources[0], [index])
                        .unwrap(),
                ];
            }
            AstOpcode::Logical(opcode) => {
                let result = match opcode {
                    Opcode::BitwiseNot => self.b.logical_not(self.boolean, None, sources[0]),
                    Opcode::BitwiseAnd => {
                        self.b
                            .logical_and(self.boolean, None, sources[0], sources[1])
                    }
                    Opcode::BitwiseOr => {
                        self.b
                            .logical_or(self.boolean, None, sources[0], sources[1])
                    }
                    _ => self
                        .b
                        .logical_not_equal(self.boolean, None, sources[0], sources[1]),
                }
                .unwrap();
                return vec![result];
            }
            AstOpcode::AddressProbe(opcode) => {
                let words: Vec<_> = sources
                    .iter()
                    .map(|&value| self.convert_value(value, AggregateType::U32))
                    .collect();
                return self.address_probe(opcode, &words);
            }
            AstOpcode::ResetExitCount => {
                self.reset_exit_count();
                return Vec::new();
            }
            AstOpcode::CountExit => {
                self.count_exit();
                return Vec::new();
            }
            AstOpcode::AllExited { invocations } => return vec![self.all_exited(invocations)],
            AstOpcode::Instruction(opcode) => opcode,
        };
        match opcode {
            Opcode::Comment => Vec::new(),
            Opcode::Call(function) => {
                let function = function as usize;
                let ty = self.result_types[function];
                let result = self
                    .b
                    .function_call(ty, None, self.function_ids[function], sources.to_vec())
                    .unwrap();
                let values = match operation.destinations.len() {
                    0 => Vec::new(),
                    1 => vec![result],
                    outputs => (0..outputs as u32)
                        .map(|index| {
                            self.b
                                .composite_extract(self.sint, None, result, [index])
                                .unwrap()
                        })
                        .collect(),
                };
                for &value in &values {
                    self.known_types.insert(value, self.sint);
                }
                values
            }
            Opcode::Copy => vec![sources[0]],
            Opcode::ConditionalSelect => {
                let ty = self.physical_type(operation.payload);
                vec![
                    self.b
                        .select(ty, None, sources[0], sources[1], sources[2])
                        .unwrap(),
                ]
            }
            opcode => {
                if operation.payload == AggregateType::S32
                    && let Some(result) =
                        self.integer_operation(opcode, sources, AggregateType::S32)
                {
                    return vec![result];
                }
                let words: Vec<_> = sources
                    .iter()
                    .zip(&operation.source_types)
                    .map(|(&value, &ty)| {
                        if ty == AggregateType::F64
                            || (ty == AggregateType::BOOL
                                && matches!(
                                    opcode,
                                    Opcode::VoteAll
                                        | Opcode::VoteAny
                                        | Opcode::VoteAllEqual
                                        | Opcode::Ballot { .. }
                                ))
                        {
                            value
                        } else {
                            self.convert_value(value, AggregateType::U32)
                        }
                    })
                    .collect();
                match opcode {
                    Opcode::WarpShuffle {
                        mode,
                        subgroup_size,
                    } => self.warp_shuffle(mode, subgroup_size, &words).to_vec(),
                    Opcode::LoadAddress { .. }
                    | Opcode::StoreAddress { .. }
                    | Opcode::AtomicAddress { .. }
                    | Opcode::CompareExchangeAddress => self.address_operation(opcode, &words),
                    Opcode::Texture(texture) => self.texture_operation(
                        texture,
                        &words,
                        if operation.destinations.is_empty() {
                            0
                        } else {
                            operation
                                .payload
                                .components()
                                .max(operation.destinations.len())
                        },
                    ),
                    _ => self
                        .operation_with_bool(
                            opcode,
                            &words,
                            operation.payload == AggregateType::BOOL,
                        )
                        .into_iter()
                        .collect(),
                }
            }
        }
    }
}
