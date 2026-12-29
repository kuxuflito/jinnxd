//! Chooses how the emitter holds each local and output argument of a function:
//! as the SPIR-V id of its one definition, or in a function variable.
//!
//! Drivers lower function variables back to SSA values, at a cost that grows
//! faster than the number of variables, so a function keeps variables only
//! for values that need them.
//!
//! A value is held as an id when it has one definition and that definition
//! dominates each of its uses in the control flow the emitter builds from the
//! tree. The statements of a block run in order, and the only paths that skip
//! a statement leave the block through a break, continue, return or discard.
//! A definition therefore dominates every later node of its block, nested
//! blocks included, until the block ends. The exception is a do-while
//! condition, which is evaluated in the loop's continue block: a continue
//! reaches that block without passing the definitions that follow it.
//!
//! Variables remain for values with several definitions (the copies that
//! replace phis), goto flags, values used where no definition dominates, and
//! output arguments that are not defined once before every return.
use super::super::ir::Value;
use super::structured_program::{BlockKind, Event, Expr, Kind, MAIN, StructuredFunction};

/// The locals and output arguments of one function that need a variable.
pub(super) struct Variables {
    locals: Vec<bool>,
    outputs: Vec<bool>,
}
impl Variables {
    pub(super) fn local(&self, local: u32) -> bool {
        self.locals[local as usize]
    }
    pub(super) fn output(&self, output: usize) -> bool {
        self.outputs[output]
    }
}

#[derive(Clone, Copy)]
enum State {
    Undefined,
    /// Defined once, in `block`, after `continues` continues of that block
    /// when it is a do-while.
    Defined {
        block: usize,
        continues: u32,
    },
    Variable,
}

struct Planner<'a> {
    tree: &'a StructuredFunction,
    locals: Vec<State>,
    outputs: Vec<State>,
    /// The blocks entered and not yet left, innermost last.
    open_blocks: Vec<usize>,
    /// Whether each block is in `open_blocks`, for constant-time lookup.
    open: Vec<bool>,
    /// Continues seen so far in each do-while.
    continues: Vec<u32>,
}

pub(super) fn plan(tree: &StructuredFunction) -> Variables {
    let mut planner = Planner {
        tree,
        locals: vec![State::Undefined; tree.local_count()],
        outputs: vec![State::Undefined; tree.outputs],
        open_blocks: vec![MAIN],
        open: vec![false; tree.nodes.len()],
        continues: vec![0; tree.nodes.len()],
    };
    planner.open[MAIN] = true;
    tree.walk(|event| planner.event(event));
    if !tree.main_ends_with_terminator() {
        planner.return_point();
    }
    let variable = |state: &State| matches!(state, State::Variable);
    Variables {
        locals: planner.locals.iter().map(variable).collect(),
        outputs: planner.outputs.iter().map(variable).collect(),
    }
}

impl Planner<'_> {
    fn event(&mut self, event: Event) {
        let tree = self.tree;
        match event {
            Event::Enter(block) => {
                if tree.is_block(block, BlockKind::If) {
                    self.use_condition(tree.condition(block), None);
                }
                self.open_blocks.push(block);
                self.open[block] = true;
            }
            Event::Leave(block) => {
                if tree.is_block(block, BlockKind::DoWhile) {
                    self.use_condition(tree.condition(block), Some(block));
                }
                self.open_blocks.pop();
                self.open[block] = false;
            }
            Event::Visit(node) => match tree.nodes[node].kind {
                Kind::Operation(index) => {
                    let operation = &tree.operations[index];
                    for &source in &operation.sources {
                        self.use_value(source, None);
                    }
                    for &destination in &operation.destinations {
                        self.define(destination);
                    }
                }
                Kind::Assign { flag, value } => {
                    self.locals[tree.flags[flag].1 as usize] = State::Variable;
                    self.use_condition(Some(value), None);
                }
                Kind::Return => self.return_point(),
                Kind::ReturnValue(value) => self.use_value(value, None),
                Kind::Continue => {
                    let innermost_loop = self
                        .open_blocks
                        .iter()
                        .rev()
                        .find(|&&block| tree.is_block(block, BlockKind::DoWhile));
                    if let Some(&block) = innermost_loop {
                        self.continues[block] += 1;
                    }
                }
                _ => {}
            },
        }
    }

    fn state(&mut self, value: Value) -> Option<&mut State> {
        match value {
            Value::Local(local) => Some(&mut self.locals[local as usize]),
            Value::Argument(argument) => {
                let inputs = self.tree.inputs;
                usize::from(argument)
                    .checked_sub(inputs)
                    .map(|output| &mut self.outputs[output])
            }
            _ => None,
        }
    }

    fn define(&mut self, value: Value) {
        let block = *self.open_blocks.last().unwrap_or(&MAIN);
        let continues = self.continues[block];
        if let Some(state) = self.state(value) {
            *state = match *state {
                State::Undefined => State::Defined { block, continues },
                _ => State::Variable,
            };
        }
    }

    /// A use in the current block, or in the condition of `loop_condition`.
    fn use_value(&mut self, value: Value, loop_condition: Option<usize>) {
        let Some(&mut state) = self.state(value) else {
            return;
        };
        let dominated = match state {
            State::Undefined => false,
            State::Defined { block, continues } => {
                self.open[block] && (loop_condition != Some(block) || continues == 0)
            }
            State::Variable => true,
        };
        if !dominated && let Some(state) = self.state(value) {
            *state = State::Variable;
        }
    }

    fn use_condition(&mut self, condition: Option<usize>, loop_condition: Option<usize>) {
        let mut pending: Vec<usize> = condition.into_iter().collect();
        while let Some(expr) = pending.pop() {
            match self.tree.exprs[expr] {
                Expr::Value(value) => self.use_value(value, loop_condition),
                Expr::Not(operand) => pending.push(operand),
                Expr::And(left, right) | Expr::Or(left, right) => {
                    pending.extend([left, right]);
                }
                Expr::Flag(flag) => {
                    self.locals[self.tree.flags[flag].1 as usize] = State::Variable;
                }
                Expr::Constant(_) => {}
            }
        }
    }

    /// A return reads every output argument.
    fn return_point(&mut self) {
        let inputs = self.tree.inputs;
        for output in 0..self.tree.outputs {
            let argument = u16::try_from(inputs + output).expect("validated argument index");
            self.use_value(Value::Argument(argument), None);
        }
    }
}
