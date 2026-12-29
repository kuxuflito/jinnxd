use super::ir::{Attribute, Opcode, Operation, TextureKind, Value, WarpReduction};
use super::spirv::VertexInputUsage;
use super::ssa::SsaGraph;
use std::collections::{BTreeMap, BTreeSet};

enum InputType {
    Float,
    Signed,
    Unsigned,
    IntegerAny,
}

enum Use<'a> {
    Phi(u32),
    Operation(&'a Operation, usize),
}

pub(super) fn analyze(graphs: &[SsaGraph], native_double: bool) -> VertexInputUsage {
    let mut result = VertexInputUsage::default();
    for graph in graphs {
        let mut uses: BTreeMap<u32, Vec<Use<'_>>> = BTreeMap::new();
        for phi in graph.phis.iter().flatten() {
            for &(_, source) in &phi.incoming {
                if let Value::Local(local) = source {
                    uses.entry(local)
                        .or_default()
                        .push(Use::Phi(phi.destination));
                }
            }
        }
        for operation in graph
            .graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
        {
            for (index, &source) in operation.sources.iter().enumerate() {
                if let Value::Local(local) = source {
                    uses.entry(local)
                        .or_default()
                        .push(Use::Operation(operation, index));
                }
            }
        }
        for operation in graph
            .graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
        {
            let location = match operation.opcode {
                Opcode::LoadAttribute {
                    attribute: Attribute::User(location),
                    output: false,
                    ..
                }
                | Opcode::LoadVertexAttribute {
                    attribute: Attribute::User(location),
                    output: false,
                    ..
                } if location < 32 => location,
                Opcode::LoadIndexedAttribute {
                    output: false,
                    vertex: false,
                } if matches!(operation.sources.first(), Some(Value::Constant(location)) if *location < 32) =>
                {
                    let Value::Constant(location) = operation.sources[0] else {
                        unreachable!();
                    };
                    location as u8
                }
                _ => continue,
            };
            let [Value::Local(destination)] = &*operation.destinations else {
                continue;
            };
            let mut visited = BTreeSet::new();
            let mut pending = vec![*destination];
            while let Some(local) = pending.pop() {
                if !visited.insert(local) {
                    continue;
                }
                for use_ in uses.get(&local).into_iter().flatten() {
                    match use_ {
                        Use::Phi(destination) => pending.push(*destination),
                        Use::Operation(operation, _)
                            if operation.opcode == Opcode::Copy
                                || (!native_double
                                    && matches!(
                                        operation.opcode,
                                        Opcode::ConvertF32ToF64 | Opcode::ConvertF64ToF32
                                    )) =>
                        {
                            if let [Value::Local(destination)] = &*operation.destinations {
                                pending.push(*destination);
                            }
                        }
                        Use::Operation(operation, index) => {
                            let bit = 1 << location;
                            match source_type(operation.opcode, *index, native_double) {
                                Some(InputType::Float) => result.float |= bit,
                                Some(InputType::Signed) => {
                                    result.integer |= bit;
                                    result.signed |= bit;
                                }
                                Some(InputType::Unsigned) => {
                                    result.integer |= bit;
                                    result.unsigned |= bit;
                                }
                                Some(InputType::IntegerAny) => result.integer |= bit,
                                None => {}
                            }
                        }
                    }
                }
            }
        }
    }
    result
}

// Memory loads and stores, calls, atomics, votes, ballots, warp shuffles, matrix multiply-adds, interlock,
// synchronization and vertex emission move opaque values. Other operations have typed operands.
// Texture sources count as floating point, including integer texel-fetch coordinates, except
// the operands of size, level and sample-count queries.
fn source_type(opcode: Opcode, index: usize, native_double: bool) -> Option<InputType> {
    use Opcode::*;
    match opcode {
        PackF64 | UnpackF64Low | UnpackF64High if !native_double => None,
        Comment
        | Copy
        | Call(_)
        | MatrixMultiplyAdd { .. }
        | LoadIndexedAttribute { .. }
        | StoreIndexedAttribute { .. }
        | LoadAttribute { .. }
        | LoadVertexAttribute { .. }
        | StoreAttribute { .. }
        | StoreShadingRateIndex
        | StoreVertexAttribute { .. }
        | LoadInput { .. }
        | LoadConstantBuffer { .. }
        | LoadSupport
        | LoadProgramInfo
        | LoadPushed(_)
        | LoadGlobal { .. }
        | StoreGlobal { .. }
        | LoadStorage { .. }
        | StoreStorage { .. }
        | LoadMemory { .. }
        | StoreMemory { .. }
        | StoreMeshOutput { .. }
        | AtomicGlobal { .. }
        | CompareExchangeGlobal
        | LoadAddress { .. }
        | StoreAddress { .. }
        | AtomicAddress { .. }
        | CompareExchangeAddress
        | AtomicStorage { .. }
        | AtomicMemory { .. }
        | CompareExchangeStorage { .. }
        | CompareExchangeMemory { .. }
        | InterlockBegin
        | InterlockEnd
        | Synchronize { .. }
        | EmitVertex
        | EndPrimitive
        | Ballot { .. }
        | VoteAll
        | VoteAny
        | WarpShuffle { .. }
        | VoteAllEqual => None,
        Texture(texture) => match texture.kind {
            TextureKind::QuerySize | TextureKind::QueryLevels => {
                (index < 2).then_some(InputType::IntegerAny)
            }
            TextureKind::QuerySamples => (index == 0).then_some(InputType::IntegerAny),
            _ => Some(InputType::Float),
        },
        Shuffle => (index < 2).then_some(if index == 0 {
            InputType::Float
        } else {
            InputType::IntegerAny
        }),
        ShuffleXor { .. } => (index < 3).then_some(if index == 0 {
            InputType::Float
        } else {
            InputType::IntegerAny
        }),
        SwizzleAdd => (index < 3).then_some(if index < 2 {
            InputType::Float
        } else {
            InputType::IntegerAny
        }),
        DotF16PairAddF32 => (index < 3).then_some(if index == 2 {
            InputType::Float
        } else {
            InputType::IntegerAny
        }),
        ConditionalSelect => (index > 0).then_some(InputType::IntegerAny),
        WarpReduce(reduction) => Some(match reduction {
            WarpReduction::MinimumS32 | WarpReduction::MaximumS32 => InputType::Signed,
            WarpReduction::MinimumU32 | WarpReduction::MaximumU32 => InputType::Unsigned,
            WarpReduction::Add
            | WarpReduction::BitwiseAnd
            | WarpReduction::BitwiseOr
            | WarpReduction::BitwiseExclusiveOr => InputType::IntegerAny,
        }),
        AddF32
        | DerivativeX
        | DerivativeY
        | DerivativeXCoarse
        | DerivativeYCoarse
        | MultiplyF32
        | FusedMultiplyAddF32
        | DivideF32
        | ModuloF32
        | AbsoluteF32
        | NegateF32
        | MinimumF32
        | MaximumF32
        | ClampF32
        | CosineF32
        | SineF32
        | ExponentB2F32
        | LogarithmB2F32
        | ReciprocalSquareRootF32
        | SquareRootF32
        | CompareEqualF32
        | CompareNotEqualF32
        | CompareLessF32
        | CompareLessOrEqualF32
        | CompareGreaterF32
        | CompareGreaterOrEqualF32
        | IsNanF32
        | PackF16
        | ConvertF32ToS32
        | ConvertF32ToU32
        | ConvertF32ToF64
        | RoundF32
        | RoundF32ToHalf
        | FloorF32
        | CeilF32
        | TruncateF32
        | AddF64
        | MultiplyF64
        | FusedMultiplyAddF64
        | DivideF64
        | AbsoluteF64
        | NegateF64
        | MinimumF64
        | MaximumF64
        | ClampF64
        | ReciprocalSquareRootF64
        | CompareEqualF64
        | CompareNotEqualF64
        | CompareLessF64
        | CompareLessOrEqualF64
        | CompareGreaterF64
        | CompareGreaterOrEqualF64
        | IsNanF64
        | ConvertF64ToS32
        | ConvertF64ToU32
        | ConvertF64ToF32
        | RoundF64
        | FloorF64
        | CeilF64
        | TruncateF64
        | UnpackF64Low
        | UnpackF64High => Some(InputType::Float),
        AbsoluteS32
        | ClampS32
        | CompareLess
        | CompareLessOrEqual
        | CompareGreater
        | CompareGreaterOrEqual
        | MinimumS32
        | MaximumS32
        | ShiftRightS32
        | MultiplyHighS32
        | BitfieldExtractS32
        | FindMSBS32
        | ConvertS32ToF32
        | ConvertS32ToF64 => Some(InputType::Signed),
        ClampU32
        | CompareLessU32
        | CompareLessOrEqualU32
        | CompareGreaterU32
        | CompareGreaterOrEqualU32
        | MinimumU32
        | MaximumU32
        | ShiftRightU32
        | MultiplyHighU32
        | BitfieldExtractU32
        | FindMSBU32
        | ConvertU32ToF32
        | ConvertU32ToF64 => Some(InputType::Unsigned),
        Add | Negate | BitwiseAnd | BitwiseOr | BitwiseExclusiveOr | BitwiseNot | CompareEqual
        | CompareNotEqual | ShiftLeft | Multiply | Subtract | BitfieldInsert | BitfieldReverse
        | FindLSB | BitCount | UnpackF16Low | UnpackF16High | PackF64 => {
            Some(InputType::IntegerAny)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_physical_location_tracks_value_interpretation() {
        let mut builder = super::super::ir::Builder::with_next_local(0);
        let value = builder.emit(
            Opcode::LoadIndexedAttribute {
                output: false,
                vertex: false,
            },
            [Value::Constant(2), Value::Constant(3)],
        );
        let value = builder.binary(Opcode::AddF32, value, Value::Constant(1f32.to_bits()));
        builder.effect(
            Opcode::StoreAttribute {
                attribute: super::super::ir::Attribute::User(0),
                component: 0,
            },
            [value],
        );
        let graph = SsaGraph {
            graph: super::super::cfg::ControlFlowGraph {
                blocks: vec![super::super::cfg::Block {
                    operations: builder.operations,
                    terminator: super::super::cfg::Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        assert_eq!(
            analyze(&[graph], true),
            VertexInputUsage {
                integer: 0,
                float: 1 << 2,
                signed: 0,
                unsigned: 0,
            }
        );
    }

    #[test]
    fn signed_unsigned_and_high_attribute_types() {
        let mut b = super::super::ir::Builder::with_next_local(0);
        let load = |b: &mut super::super::ir::Builder, loc: u8| {
            b.emit(
                Opcode::LoadAttribute {
                    attribute: Attribute::User(loc),
                    component: 0,
                    output: false,
                },
                [],
            )
        };
        let s = load(&mut b, 17);
        let s_out = b.binary(Opcode::CompareLess, s, Value::Constant(0));
        let u = load(&mut b, 18);
        let u_out = b.binary(Opcode::CompareLessU32, u, Value::Constant(1));
        let a = load(&mut b, 19);
        let a_out = b.binary(Opcode::Add, a, Value::Constant(1));
        let both = load(&mut b, 20);
        let b1 = b.binary(Opcode::ShiftRightS32, both, Value::Constant(1));
        let b2 = b.binary(Opcode::ShiftRightU32, both, Value::Constant(1));
        b.effect(
            Opcode::StoreAttribute {
                attribute: Attribute::User(0),
                component: 0,
            },
            [s_out],
        );
        b.effect(
            Opcode::StoreAttribute {
                attribute: Attribute::User(1),
                component: 0,
            },
            [u_out],
        );
        b.effect(
            Opcode::StoreAttribute {
                attribute: Attribute::User(2),
                component: 0,
            },
            [a_out],
        );
        b.effect(
            Opcode::StoreAttribute {
                attribute: Attribute::User(3),
                component: 0,
            },
            [b1],
        );
        b.effect(
            Opcode::StoreAttribute {
                attribute: Attribute::User(4),
                component: 0,
            },
            [b2],
        );
        let graph = SsaGraph {
            graph: super::super::cfg::ControlFlowGraph {
                blocks: vec![super::super::cfg::Block {
                    operations: b.operations,
                    terminator: super::super::cfg::Terminator::Return,
                }],
            },
            phis: vec![vec![]],
        };
        let usage = analyze(&[graph], true);
        assert_eq!(usage.integer, (1 << 17) | (1 << 18) | (1 << 19) | (1 << 20));
        assert_eq!(usage.signed, (1 << 17) | (1 << 20));
        assert_eq!(usage.unsigned, (1 << 18) | (1 << 20));
        let mut types = [0u8; 32];
        usage.apply_to_attribute_types(&mut types);
        assert_eq!(types[17], 1);
        assert_eq!(types[18], 2);
        assert_eq!(types[19], 2);
        assert_eq!(types[20], 2);
    }
}
