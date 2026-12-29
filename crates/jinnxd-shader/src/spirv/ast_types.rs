//! Result and operand types of AST operations, and copy types inferred from their uses.
use super::aggregate_type::AggregateType;
use super::*;
use crate::resource_types::{TextureScalarType, texture_scalar_type};

pub(super) fn result(opcode: Opcode) -> AggregateType {
    use Opcode::*;
    match opcode {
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
        | IsNanF32
        | CompareEqualF64
        | CompareNotEqualF64
        | CompareLessF64
        | CompareLessOrEqualF64
        | CompareGreaterF64
        | CompareGreaterOrEqualF64
        | IsNanF64
        | VoteAll
        | VoteAny
        | VoteAllEqual => AggregateType::BOOL,
        PackF16
        | ShiftRightU32
        | MinimumU32
        | MaximumU32
        | ClampU32
        | MultiplyHighU32
        | BitfieldExtractU32
        | ConvertF32ToU32
        | ConvertF64ToU32
        | Ballot { .. }
        | WarpReduce(_)
        | CompareExchangeStorage { .. }
        | CompareExchangeMemory { .. }
        | CompareExchangeAddress => AggregateType::U32,
        LoadStorage { .. }
        | LoadAddress { .. }
        | LoadMemory { .. }
        | LoadConstantBuffer { .. }
        | LoadSupport
        | LoadProgramInfo
        | LoadPushed(_)
        | LoadAttribute { .. }
        | LoadInput { .. }
        | LoadVertexAttribute { .. }
        | LoadIndexedAttribute { .. } => AggregateType::F32,
        Texture(texture) => match texture.kind {
            ir::TextureKind::QuerySize
            | ir::TextureKind::QueryLevels
            | ir::TextureKind::QuerySamples
            | ir::TextureKind::Atomic(_) => AggregateType::S32,
            ir::TextureKind::Load => match texture_scalar_type(texture.format) {
                TextureScalarType::UnsignedInteger => AggregateType::U32,
                TextureScalarType::SignedInteger => AggregateType::S32,
                TextureScalarType::Float => AggregateType::F32,
            },
            _ => AggregateType::F32,
        },
        AtomicStorage { operation, .. }
        | AtomicMemory { operation, .. }
        | AtomicAddress { operation } => {
            if matches!(
                operation,
                ir::AtomicOperation::MinS32 | ir::AtomicOperation::MaxS32
            ) {
                AggregateType::S32
            } else {
                AggregateType::U32
            }
        }
        WarpShuffle { .. } | Shuffle | ShuffleXor { .. } => AggregateType::F32,
        opcode if double::float_result(opcode) || opcode == ConvertF64ToF32 => AggregateType::F32,
        opcode if double::signature(opcode).is_some_and(|(_, _, ty)| ty == AggregateType::F64) => {
            AggregateType::F64
        }
        _ => AggregateType::S32,
    }
}

pub(super) fn source(opcode: Opcode, index: usize, payload: AggregateType) -> AggregateType {
    use Opcode::*;
    match opcode {
        LoadStorage { .. }
        | StoreStorage { .. }
        | AtomicStorage { .. }
        | CompareExchangeStorage { .. }
        | CompareExchangeMemory { .. }
        | LoadMemory { .. }
        | StoreMemory { .. }
        | StoreMeshOutput { .. }
        | AtomicMemory { .. }
        | LoadAddress { .. }
        | StoreAddress { .. }
        | AtomicAddress { .. }
        | CompareExchangeAddress
        | LoadConstantBuffer { .. }
        | LoadSupport
        | LoadProgramInfo
        | LoadPushed(_)
        | LoadAttribute { .. }
        | LoadVertexAttribute { .. }
        | LoadIndexedAttribute { .. }
        | StoreAttribute { .. }
        | StoreVertexAttribute { .. }
        | StoreIndexedAttribute { .. }
        | LoadInput { .. }
        | Call(_) => AggregateType::S32,
        Texture(texture) => match texture.kind {
            ir::TextureKind::QuerySize
            | ir::TextureKind::QueryLevels
            | ir::TextureKind::QuerySamples => AggregateType::S32,
            _ => AggregateType::F32,
        },
        Copy => payload,
        ConditionalSelect if index == 0 => AggregateType::BOOL,
        ConditionalSelect => payload,
        Ballot { .. } | VoteAll | VoteAny | VoteAllEqual => AggregateType::BOOL,
        PackF64 | UnpackF16Low | UnpackF16High | FindMSBU32 => AggregateType::U32,
        DotF16PairAddF32 if index < 2 => AggregateType::U32,
        DotF16PairAddF32 => AggregateType::F32,
        SwizzleAdd if index == 2 => AggregateType::S32,
        WarpShuffle { .. } | Shuffle | ShuffleXor { .. } => {
            if index == 0 {
                AggregateType::F32
            } else {
                AggregateType::U32
            }
        }
        ConvertS32ToF64 => AggregateType::S32,
        ConvertU32ToF64 => AggregateType::U32,
        ConvertF32ToF64 => AggregateType::F32,
        UnpackF64Low
        | UnpackF64High
        | ConvertF64ToF32
        | ConvertF64ToS32
        | ConvertF64ToU32
        | CompareEqualF64
        | CompareNotEqualF64
        | CompareLessF64
        | CompareLessOrEqualF64
        | CompareGreaterF64
        | CompareGreaterOrEqualF64
        | IsNanF64 => AggregateType::F64,
        opcode
            if double::signature(opcode)
                .is_some_and(|(_, source, _)| source == AggregateType::F64) =>
        {
            AggregateType::F64
        }
        ConvertU32ToF32 => AggregateType::U32,
        ConvertS32ToF32 => AggregateType::S32,
        opcode if double::float_source(opcode) => AggregateType::F32,
        CompareLessU32
        | CompareGreaterU32
        | CompareLessOrEqualU32
        | CompareGreaterOrEqualU32
        | MinimumU32
        | MaximumU32
        | ClampU32
        | MultiplyHighU32
        | WarpReduce(_) => AggregateType::U32,
        BitfieldExtractU32 | ShiftRightU32 if index == 0 => AggregateType::U32,
        _ => AggregateType::S32,
    }
}

pub(super) fn assign(graph: &SsaGraph, types: &mut BTreeMap<u32, AggregateType>) {
    enum Use {
        Copy(Value),
        Operand(Opcode, usize),
        Branch,
        Return,
    }
    let mut uses: HashMap<Value, Vec<Use>> = HashMap::new();
    for body in &graph.graph.blocks {
        for operation in &body.operations {
            for (index, &value) in operation.sources.iter().enumerate() {
                let use_ = if operation.opcode == Opcode::Copy {
                    Use::Copy(operation.destinations[0])
                } else {
                    Use::Operand(operation.opcode, index)
                };
                uses.entry(value).or_default().push(use_);
            }
        }
        match body.terminator {
            Terminator::Branch { condition, .. } => {
                uses.entry(condition).or_default().push(Use::Branch)
            }
            Terminator::ReturnValue(value) => uses.entry(value).or_default().push(Use::Return),
            _ => {}
        }
    }
    for phis in &graph.phis {
        for phi in phis {
            for &(_, value) in &phi.incoming {
                uses.entry(value)
                    .or_default()
                    .push(Use::Copy(Value::Local(phi.destination)));
            }
        }
    }
    let infer = |destination| {
        let mut queue = std::collections::VecDeque::from([Value::Local(destination)]);
        let mut visited = HashSet::from([Value::Local(destination)]);
        while let Some(value) = queue.pop_front() {
            for use_ in uses.get(&value).into_iter().flatten() {
                match *use_ {
                    Use::Copy(Value::Local(local)) => {
                        let target = Value::Local(local);
                        if visited.insert(target) {
                            queue.push_back(target);
                            break;
                        }
                    }
                    Use::Copy(_) => return AggregateType::S32,
                    Use::Operand(opcode, index) => {
                        return source(opcode, index, AggregateType::S32);
                    }
                    Use::Branch => return AggregateType::BOOL,
                    Use::Return => return AggregateType::U32,
                }
            }
        }
        AggregateType::S32
    };
    for phi in graph.phis.iter().flatten() {
        if types.get(&phi.destination) != Some(&AggregateType::F64) {
            types.insert(phi.destination, infer(phi.destination));
        }
    }
    for body in &graph.graph.blocks {
        for operation in &body.operations {
            for (index, &destination) in operation.destinations.iter().enumerate() {
                let Value::Local(local) = destination else {
                    continue;
                };
                let ty = if matches!(operation.opcode, Opcode::Copy | Opcode::ConditionalSelect) {
                    infer(local)
                } else if matches!(operation.opcode, Opcode::WarpShuffle { .. }) && index == 1 {
                    AggregateType::BOOL
                } else {
                    result(operation.opcode)
                };
                if types.get(&local) != Some(&AggregateType::F64) {
                    types.insert(local, ty);
                }
            }
        }
    }
}
