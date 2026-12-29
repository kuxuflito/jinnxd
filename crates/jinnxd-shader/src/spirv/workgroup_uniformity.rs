//! Which nodes of a structured function the invocations of a workgroup reach
//! together, for the exits of [`super::exited_invocations`].
//!
//! A value is workgroup-uniform when every invocation of the workgroup holds
//! the same one. Constants, constant buffer words, the support, program
//! information and pushed blocks, and the built-ins that describe the
//! workgroup are uniform. So is a shared memory word read after a workgroup
//! barrier with no shared memory store between them in the same block, at a
//! uniform address. An operation that computes from its sources alone keeps
//! their uniformity. Everything else may differ between invocations: their
//! ids, subgroup exchanges, other memory reads and call results.
//!
//! The invocations reach a node together when each selection around it tests
//! a uniform condition and each loop around it repeats on a uniform condition
//! and has no break, continue or return under divergent control. A local is
//! uniform when each of its definitions computes a uniform value under
//! uniform control, and a goto flag likewise. The analysis starts with every
//! value uniform and demotes to a fixed point, so a value carried around a
//! loop stays uniform only if every step keeps it so.
use super::super::ir::{MemorySpace, Opcode, Value};
use super::exited_invocations::is_workgroup_barrier;
use super::structured_program::*;
use rspirv::spirv::BuiltIn;
use std::collections::BTreeSet;

/// The values and loops found to differ between invocations so far.
#[derive(Default)]
struct Divergence {
    locals: BTreeSet<u32>,
    flags: BTreeSet<usize>,
    loops: BTreeSet<usize>,
}

/// How an operation's result relates to the uniformity of its sources.
enum ResultUniformity {
    /// Uniform when its sources are.
    FollowsSources,
    /// Uniform when its sources are and a workgroup barrier precedes it.
    AfterBarrier,
    /// May differ between invocations.
    Divergent,
}

impl StructuredFunction {
    /// Per node: whether the invocations of a workgroup may disagree on
    /// reaching it.
    pub(super) fn divergent_control(&self) -> Vec<bool> {
        let mut divergence = Divergence::default();
        loop {
            let (control, changed) = self.demote(&mut divergence);
            if !changed {
                return control;
            }
        }
    }

    /// One pass over the function in tree order: records the divergent
    /// control of each node and demotes what it finds divergent.
    fn demote(&self, divergence: &mut Divergence) -> (Vec<bool>, bool) {
        let mut control = vec![false; self.nodes.len()];
        let mut stack = vec![false];
        let mut changed = false;
        self.walk(|event| {
            let outer = stack.last().copied().unwrap_or(false);
            match event {
                Event::Enter(block) => {
                    control[block] = outer;
                    let inner = outer || self.block_divergent(block, divergence);
                    stack.push(inner);
                }
                Event::Leave(_) => {
                    stack.pop();
                }
                Event::Visit(node) => {
                    control[node] = outer;
                    changed |= self.demote_node(node, outer, divergence);
                }
            }
        });
        (control, changed)
    }

    /// Whether the invocations that reach a block together may disagree on
    /// running its contents.
    fn block_divergent(&self, block: usize, divergence: &Divergence) -> bool {
        let condition = match self.block_kind(block) {
            Some(BlockKind::Else) => self.previous(block).and_then(|test| self.condition(test)),
            Some(BlockKind::DoWhile) if divergence.loops.contains(&block) => return true,
            _ => self.condition(block),
        };
        condition.is_some_and(|condition| !self.uniform_expression(condition, divergence))
    }

    fn demote_node(&self, node: usize, divergent: bool, divergence: &mut Divergence) -> bool {
        match self.nodes[node].kind {
            Kind::Break | Kind::Continue if divergent => {
                let target = self.enclosing_loops(node).first().copied();
                target.is_some_and(|target| divergence.loops.insert(target))
            }
            Kind::Return if divergent => self
                .enclosing_loops(node)
                .into_iter()
                .fold(false, |changed, target| {
                    divergence.loops.insert(target) | changed
                }),
            Kind::Assign { flag, value } => {
                (divergent || !self.uniform_expression(value, divergence))
                    && divergence.flags.insert(flag)
            }
            Kind::Operation(index) => {
                let operation = &self.operations[index];
                let uniform = !divergent && self.uniform_result(node, operation, divergence);
                operation.destinations.iter().fold(
                    false,
                    |changed, destination| match destination {
                        Value::Local(local) if !uniform => {
                            divergence.locals.insert(*local) | changed
                        }
                        _ => changed,
                    },
                )
            }
            _ => false,
        }
    }

    fn uniform_result(
        &self,
        node: usize,
        operation: &AstOperation,
        divergence: &Divergence,
    ) -> bool {
        let sources = operation
            .sources
            .iter()
            .all(|&value| divergence.uniform_value(value));
        let result = match operation.opcode {
            AstOpcode::Instruction(opcode) => result_uniformity(opcode),
            AstOpcode::Logical(_) | AstOpcode::VectorExtract(_) => ResultUniformity::FollowsSources,
            AstOpcode::AddressProbe(_)
            | AstOpcode::ResetExitCount
            | AstOpcode::CountExit
            | AstOpcode::AllExited { .. } => ResultUniformity::Divergent,
        };
        sources
            && match result {
                ResultUniformity::FollowsSources => true,
                ResultUniformity::AfterBarrier => self.follows_barrier(node),
                ResultUniformity::Divergent => false,
            }
    }

    /// Whether a workgroup barrier precedes the node in its block with no
    /// shared memory store or call between them.
    fn follows_barrier(&self, node: usize) -> bool {
        let mut current = self.previous(node);
        while let Some(sibling) = current {
            if let Kind::Operation(index) = self.nodes[sibling].kind
                && let AstOpcode::Instruction(opcode) = self.operations[index].opcode
                && is_workgroup_barrier(opcode)
            {
                return true;
            }
            if self.may_store_shared(sibling) {
                return false;
            }
            current = self.previous(sibling);
        }
        false
    }

    /// Whether the node or a node inside it stores to shared memory or calls
    /// a function, which may.
    fn may_store_shared(&self, node: usize) -> bool {
        let mut pending = vec![node];
        while let Some(node) = pending.pop() {
            match self.nodes[node].kind {
                Kind::Block { .. } => pending
                    .extend(std::iter::successors(self.first(node), |&child| {
                        self.next(child)
                    })),
                Kind::Operation(index) => {
                    if let AstOpcode::Instruction(
                        Opcode::Call(_)
                        | Opcode::StoreMemory {
                            space: MemorySpace::Shared,
                            ..
                        }
                        | Opcode::AtomicMemory {
                            space: MemorySpace::Shared,
                            ..
                        }
                        | Opcode::CompareExchangeMemory {
                            space: MemorySpace::Shared,
                            ..
                        },
                    ) = self.operations[index].opcode
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn uniform_expression(&self, expression: usize, divergence: &Divergence) -> bool {
        let mut pending = vec![expression];
        while let Some(expression) = pending.pop() {
            match self.exprs[expression] {
                Expr::Value(value) if !divergence.uniform_value(value) => return false,
                Expr::Flag(flag) if divergence.flags.contains(&flag) => return false,
                Expr::Not(a) => pending.push(a),
                Expr::And(a, b) | Expr::Or(a, b) => pending.extend([a, b]),
                _ => {}
            }
        }
        true
    }
}

impl Divergence {
    fn uniform_value(&self, value: Value) -> bool {
        match value {
            Value::Constant(_) | Value::ConstantBuffer { .. } => true,
            Value::Local(local) => !self.locals.contains(&local),
            Value::Undefined | Value::Argument(_) | Value::Register(_) => false,
        }
    }
}

/// Every opcode is listed, so that a new one must be classified here.
#[expect(
    clippy::too_many_lines,
    reason = "the match lists every opcode, so that a new one must be classified"
)]
fn result_uniformity(opcode: Opcode) -> ResultUniformity {
    use Opcode::*;
    match opcode {
        LoadInput { builtin, .. } => {
            if matches!(
                builtin,
                BuiltIn::WorkgroupId
                    | BuiltIn::NumWorkgroups
                    | BuiltIn::WorkgroupSize
                    | BuiltIn::SubgroupSize
            ) {
                ResultUniformity::FollowsSources
            } else {
                ResultUniformity::Divergent
            }
        }
        LoadMemory {
            space: MemorySpace::Shared,
        } => ResultUniformity::AfterBarrier,
        LoadMemory { .. }
        | Comment
        | StoreShadingRateIndex
        | Texture(_)
        | EmitVertex
        | EndPrimitive
        | LoadVertexAttribute { .. }
        | StoreVertexAttribute { .. }
        | LoadIndexedAttribute { .. }
        | StoreIndexedAttribute { .. }
        | LoadAttribute { .. }
        | StoreAttribute { .. }
        | LoadGlobal { .. }
        | StoreGlobal { .. }
        | AtomicGlobal { .. }
        | CompareExchangeGlobal
        | LoadAddress { .. }
        | StoreAddress { .. }
        | AtomicAddress { .. }
        | CompareExchangeAddress
        | AtomicStorage { .. }
        | LoadStorage { .. }
        | CompareExchangeMemory { .. }
        | CompareExchangeStorage { .. }
        | StoreStorage { .. }
        | AtomicMemory { .. }
        | StoreMemory { .. }
        | StoreMeshOutput { .. }
        | Synchronize { .. }
        | Shuffle
        | WarpShuffle { .. }
        | ShuffleXor { .. }
        | WarpReduce(_)
        | SwizzleAdd
        | MatrixMultiplyAdd { .. }
        | InterlockBegin
        | InterlockEnd
        | DerivativeX
        | DerivativeY
        | DerivativeXCoarse
        | DerivativeYCoarse
        | Ballot { .. }
        | VoteAll
        | VoteAny
        | VoteAllEqual
        | Call(_) => ResultUniformity::Divergent,
        LoadConstantBuffer { .. }
        | LoadSupport
        | LoadProgramInfo
        | LoadPushed(_)
        | Copy
        | Add
        | Negate
        | AbsoluteS32
        | ClampS32
        | ClampU32
        | BitwiseAnd
        | BitwiseOr
        | BitwiseExclusiveOr
        | BitwiseNot
        | CompareEqual
        | CompareNotEqual
        | CompareLess
        | CompareLessU32
        | CompareGreaterOrEqualU32
        | MinimumU32
        | MinimumS32
        | MaximumU32
        | MaximumS32
        | CompareLessOrEqual
        | CompareLessOrEqualU32
        | CompareGreater
        | CompareGreaterU32
        | CompareGreaterOrEqual
        | CompareEqualF32
        | CompareLessF32
        | CompareNotEqualF32
        | CompareLessOrEqualF32
        | CompareGreaterF32
        | CompareGreaterOrEqualF32
        | IsNanF32
        | CosineF32
        | SineF32
        | ExponentB2F32
        | LogarithmB2F32
        | DivideF32
        | ModuloF32
        | ReciprocalSquareRootF32
        | SquareRootF32
        | DivideF64
        | ReciprocalSquareRootF64
        | AddF32
        | MultiplyF32
        | FusedMultiplyAddF32
        | DotF16PairAddF32
        | AbsoluteF32
        | NegateF32
        | MinimumF32
        | MaximumF32
        | ClampF32
        | PackF16
        | UnpackF16Low
        | UnpackF16High
        | ConvertF64ToF32
        | ConvertF32ToS32
        | ConvertF32ToU32
        | ConvertF64ToS32
        | ConvertF64ToU32
        | ConvertS32ToF32
        | ConvertU32ToF32
        | ConvertS32ToF64
        | ConvertU32ToF64
        | RoundF32
        | RoundF32ToHalf
        | FloorF32
        | CeilF32
        | TruncateF32
        | RoundF64
        | FloorF64
        | CeilF64
        | TruncateF64
        | ClampF64
        | PackF64
        | UnpackF64Low
        | UnpackF64High
        | ConvertF32ToF64
        | AddF64
        | MultiplyF64
        | FusedMultiplyAddF64
        | AbsoluteF64
        | NegateF64
        | CompareEqualF64
        | CompareLessF64
        | CompareNotEqualF64
        | CompareLessOrEqualF64
        | CompareGreaterF64
        | CompareGreaterOrEqualF64
        | IsNanF64
        | MinimumF64
        | MaximumF64
        | ConditionalSelect
        | ShiftLeft
        | ShiftRightS32
        | ShiftRightU32
        | Multiply
        | MultiplyHighS32
        | MultiplyHighU32
        | Subtract
        | BitfieldExtractS32
        | BitfieldExtractU32
        | BitfieldInsert
        | BitfieldReverse
        | FindLSB
        | FindMSBS32
        | FindMSBU32
        | BitCount => ResultUniformity::FollowsSources,
    }
}
