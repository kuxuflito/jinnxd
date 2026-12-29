#[path = "swizzle_expression.rs"]
mod swizzle_expression;
use crate::ir::{Opcode, Operation, Register, Value};
use serde_json::Value as Json;

pub fn operand(value: &Json) -> Value {
    let index = || value["index"].as_u64().unwrap();
    match value["kind"].as_str().unwrap() {
        "undefined" => Value::Undefined,
        "argument" => Value::Argument(index().try_into().unwrap()),
        "constant" => Value::Constant(value["value"].as_u64().unwrap() as u32),
        "Gpr" => Value::Register(Register::Gpr(index().try_into().unwrap())),
        "Predicate" => Value::Register(Register::Predicate(index().try_into().unwrap())),
        "Flag" => Value::Register(Register::Flag(index().try_into().unwrap())),
        "local" => Value::Local(index().try_into().unwrap()),
        "cb" => Value::ConstantBuffer {
            slot: value["slot"].as_u64().unwrap().try_into().unwrap(),
            word: value["word"].as_u64().unwrap().try_into().unwrap(),
        },
        other => panic!("unexpected scalar operand {other}"),
    }
}

pub fn opcode(name: &str) -> Opcode {
    match name {
        "Barrier" | "GroupMemoryBarrier" | "MemoryBarrier" => Opcode::Synchronize {
            execution_scope: (name == "Barrier").then_some(rspirv::spirv::Scope::Workgroup),
            memory_scope: if name == "MemoryBarrier" {
                rspirv::spirv::Scope::Device
            } else {
                rspirv::spirv::Scope::Workgroup
            },
            semantics: rspirv::spirv::MemorySemantics::from_bits_retain(if name == "Barrier" {
                264
            } else {
                3400
            }),
        },
        "Shuffle" => Opcode::Shuffle,
        "Copy" => Opcode::Copy,
        "VoteAll" => Opcode::VoteAll,
        "VoteAny" => Opcode::VoteAny,
        "VoteAllEqual" => Opcode::VoteAllEqual,
        "Absolute" => Opcode::AbsoluteS32,
        "Negate" => Opcode::Negate,
        "BitfieldExtractS32" => Opcode::BitfieldExtractS32,
        "BitfieldExtractU32" => Opcode::BitfieldExtractU32,
        "ClampU32" => Opcode::ClampU32,
        "Clamp" => Opcode::ClampS32,
        "Minimum" => Opcode::MinimumS32,
        "MinimumU32" => Opcode::MinimumU32,
        "Maximum" => Opcode::MaximumS32,
        "MaximumU32" => Opcode::MaximumU32,
        "ShiftLeft" => Opcode::ShiftLeft,
        "ShiftRightS32" => Opcode::ShiftRightS32,
        "ShiftRightU32" => Opcode::ShiftRightU32,
        "Multiply" => Opcode::Multiply,
        "MultiplyHighS32" => Opcode::MultiplyHighS32,
        "MultiplyHighU32" => Opcode::MultiplyHighU32,
        "BitfieldInsert" => Opcode::BitfieldInsert,
        "BitwiseAnd" => Opcode::BitwiseAnd,
        "BitwiseOr" => Opcode::BitwiseOr,
        "BitwiseExclusiveOr" => Opcode::BitwiseExclusiveOr,
        "BitwiseNot" => Opcode::BitwiseNot,
        "CompareEqual" => Opcode::CompareEqual,
        "CompareNotEqual" => Opcode::CompareNotEqual,
        "CompareLess" => Opcode::CompareLess,
        "CompareLessU32" => Opcode::CompareLessU32,
        "CompareLessOrEqual" => Opcode::CompareLessOrEqual,
        "CompareLessOrEqualU32" => Opcode::CompareLessOrEqualU32,
        "CompareGreater" => Opcode::CompareGreater,
        "CompareGreaterU32" => Opcode::CompareGreaterU32,
        "CompareGreaterOrEqual" => Opcode::CompareGreaterOrEqual,
        "CompareGreaterOrEqualU32" => Opcode::CompareGreaterOrEqualU32,
        "CompareEqual, FP32" => Opcode::CompareEqualF32,
        "CompareLess, FP32" => Opcode::CompareLessF32,
        "CompareNotEqual, FP32" => Opcode::CompareNotEqualF32,
        "CompareLessOrEqual, FP32" => Opcode::CompareLessOrEqualF32,
        "CompareGreater, FP32" => Opcode::CompareGreaterF32,
        "CompareGreaterOrEqual, FP32" => Opcode::CompareGreaterOrEqualF32,
        "IsNan, FP32" => Opcode::IsNanF32,
        "Add, FP32" => Opcode::AddF32,
        "Multiply, FP32" => Opcode::MultiplyF32,
        "FusedMultiplyAdd, FP32" => Opcode::FusedMultiplyAddF32,
        "Absolute, FP32" => Opcode::AbsoluteF32,
        "Negate, FP32" => Opcode::NegateF32,
        "Minimum, FP32" => Opcode::MinimumF32,
        "Maximum, FP32" => Opcode::MaximumF32,
        "Clamp, FP32" => Opcode::ClampF32,
        "ExponentB2, FP32" => Opcode::ExponentB2F32,
        "LogarithmB2, FP32" => Opcode::LogarithmB2F32,
        "Divide, FP32" => Opcode::DivideF32,
        "ReciprocalSquareRoot, FP32" => Opcode::ReciprocalSquareRootF32,
        "SquareRoot, FP32" => Opcode::SquareRootF32,
        "Divide, FP64" => Opcode::DivideF64,
        "ReciprocalSquareRoot, FP64" => Opcode::ReciprocalSquareRootF64,
        "PackHalf2x16" => Opcode::PackF16,
        "ConvertFP64ToFP32" => Opcode::ConvertF64ToF32,
        "ConvertFP32ToS32" => Opcode::ConvertF32ToS32,
        "ConvertFP32ToU32" => Opcode::ConvertF32ToU32,
        "ConvertFP64ToS32" => Opcode::ConvertF64ToS32,
        "ConvertFP64ToU32" => Opcode::ConvertF64ToU32,
        "ConvertS32ToFP32" => Opcode::ConvertS32ToF32,
        "ConvertU32ToFP32" => Opcode::ConvertU32ToF32,
        "ConvertS32ToFP64" => Opcode::ConvertS32ToF64,
        "ConvertU32ToFP64" => Opcode::ConvertU32ToF64,
        "Round, FP32" => Opcode::RoundF32,
        "Floor, FP32" => Opcode::FloorF32,
        "Ceiling, FP32" => Opcode::CeilF32,
        "Truncate, FP32" => Opcode::TruncateF32,
        "Round, FP64" => Opcode::RoundF64,
        "Floor, FP64" => Opcode::FloorF64,
        "Ceiling, FP64" => Opcode::CeilF64,
        "Truncate, FP64" => Opcode::TruncateF64,
        "Clamp, FP64" => Opcode::ClampF64,
        "PackDouble2x32" => Opcode::PackF64,
        "ConvertFP32ToFP64" => Opcode::ConvertF32ToF64,
        "Add, FP64" => Opcode::AddF64,
        "Multiply, FP64" => Opcode::MultiplyF64,
        "FusedMultiplyAdd, FP64" => Opcode::FusedMultiplyAddF64,
        "Absolute, FP64" => Opcode::AbsoluteF64,
        "Negate, FP64" => Opcode::NegateF64,
        "CompareEqual, FP64" => Opcode::CompareEqualF64,
        "CompareLess, FP64" => Opcode::CompareLessF64,
        "CompareNotEqual, FP64" => Opcode::CompareNotEqualF64,
        "CompareLessOrEqual, FP64" => Opcode::CompareLessOrEqualF64,
        "CompareGreater, FP64" => Opcode::CompareGreaterF64,
        "CompareGreaterOrEqual, FP64" => Opcode::CompareGreaterOrEqualF64,
        "IsNan, FP64" => Opcode::IsNanF64,
        "Minimum, FP64" => Opcode::MinimumF64,
        "Maximum, FP64" => Opcode::MaximumF64,
        "Add" => Opcode::Add,
        "Subtract" => Opcode::Subtract,
        "ConditionalSelect" => Opcode::ConditionalSelect,
        other => panic!("unexpected result operation {other}"),
    }
}

pub fn operation(op: &Json) -> Operation {
    if op["opcode"] == "Load" {
        assert_eq!(
            op["storage"], "Input",
            "only captured built-in inputs are supported"
        );
        use rspirv::spirv::BuiltIn;
        let builtin = match op["io"].as_str().unwrap() {
            "SubgroupLaneId" => BuiltIn::SubgroupLocalInvocationId,
            "ThreadId" => BuiltIn::LocalInvocationId,
            "CtaId" => BuiltIn::WorkgroupId,
            "InvocationId" => BuiltIn::InvocationId,
            "PatchVertices" => BuiltIn::PatchVertices,
            "ThreadKill" => BuiltIn::HelperInvocation,
            "SubgroupEqMask" => BuiltIn::SubgroupEqMask,
            "SubgroupLtMask" => BuiltIn::SubgroupLtMask,
            "SubgroupLeMask" => BuiltIn::SubgroupLeMask,
            "SubgroupGtMask" => BuiltIn::SubgroupGtMask,
            "SubgroupGeMask" => BuiltIn::SubgroupGeMask,
            other => panic!("uncaptured recorded input {other}"),
        };
        let component = op["component"].as_u64().unwrap().try_into().unwrap();
        let sources = op["sources"].as_array().unwrap();
        assert!(sources.len() == 1 || sources.len() == 2);
        assert!(sources.iter().all(|source| source["kind"] == "constant"));
        if sources.len() == 2 {
            assert_eq!(sources[1]["value"], u32::from(component));
        }
        return Operation {
            opcode: Opcode::LoadInput { builtin, component },
            destinations: if let Some(values) = op["destinations"].as_array() {
                values.iter().map(operand).collect()
            } else {
                Box::new([operand(&op["destination"])])
            },
            sources: Box::new([]),
        };
    }
    if op["opcode"] == "Call" {
        let sources = op["sources"].as_array().unwrap();
        return Operation {
            opcode: Opcode::Call(sources[0]["value"].as_u64().unwrap().try_into().unwrap()),
            destinations: op["destinations"]
                .as_array()
                .unwrap()
                .iter()
                .map(operand)
                .collect(),
            sources: sources[1..].iter().map(operand).collect(),
        };
    }
    Operation {
        opcode: if op["opcode"] == "Ballot" {
            Opcode::Ballot {
                component: op["component"].as_u64().unwrap().try_into().unwrap(),
            }
        } else if op["opcode"] == "UnpackDouble2x32" {
            match op["component"].as_u64().unwrap() {
                0 => Opcode::UnpackF64Low,
                1 => Opcode::UnpackF64High,
                other => panic!("unexpected double word {other}"),
            }
        } else if op["opcode"] == "UnpackHalf2x16" {
            match op["component"].as_u64().unwrap() {
                0 => Opcode::UnpackF16Low,
                1 => Opcode::UnpackF16High,
                other => panic!("unexpected half component {other}"),
            }
        } else {
            opcode(op["opcode"].as_str().unwrap())
        },
        destinations: if let Some(values) = op["destinations"].as_array() {
            values.iter().map(operand).collect()
        } else if op["destination"].is_null() {
            Box::new([])
        } else {
            Box::new([operand(&op["destination"])])
        },
        sources: op["sources"]
            .as_array()
            .unwrap()
            .iter()
            .map(operand)
            .collect(),
    }
}

pub fn operations(op: &Json, next_local: &mut u32) -> Vec<Operation> {
    use crate::ir::{AtomicOperation, MemoryLoadType, MemorySpace, MemoryWidth};
    let storage = op["storage"].as_str().unwrap_or("");
    if storage == "StorageBuffer" || storage.starts_with("GlobalMemory") {
        let sources = op["sources"].as_array().unwrap();
        let storage_buffer = storage == "StorageBuffer";
        let start = if storage_buffer { 2 } else { 0 };
        let opcode = if storage_buffer {
            assert_eq!(sources[0]["kind"], "constant");
            assert_eq!(sources[1]["kind"], "constant");
            assert_eq!(sources[1]["value"], 0);
            let binding = sources[0]["value"].as_u64().unwrap() as u32;
            match op["opcode"].as_str().unwrap() {
                "Load" => {
                    assert_eq!(sources.len(), 3);
                    Opcode::LoadStorage {
                        binding,
                        volatility: crate::ir::Volatility::Plain,
                    }
                }
                "Store" => {
                    assert_eq!(sources.len(), 4);
                    Opcode::StoreStorage {
                        binding,
                        volatility: crate::ir::Volatility::Plain,
                    }
                }
                "AtomicCompareAndSwap" => {
                    assert_eq!(sources.len(), 5);
                    Opcode::CompareExchangeStorage {
                        binding,
                        scope: rspirv::spirv::Scope::Device,
                        semantics: rspirv::spirv::MemorySemantics::empty(),
                    }
                }
                other => panic!("unknown storage operation {other}"),
            }
        } else if op["opcode"] == "Load" {
            assert_eq!(sources.len(), 2);
            Opcode::LoadGlobal {
                volatility: crate::ir::Volatility::Plain,
                data_type: match storage {
                    "GlobalMemoryU8" => MemoryLoadType::U8,
                    "GlobalMemoryS8" => MemoryLoadType::S8,
                    "GlobalMemoryU16" => MemoryLoadType::U16,
                    "GlobalMemoryS16" => MemoryLoadType::S16,
                    "GlobalMemory" => MemoryLoadType::Word,
                    other => panic!("unknown global storage {other}"),
                },
                words: 1,
            }
        } else {
            assert_eq!(op["opcode"], "Store");
            assert_eq!(sources.len(), 3);
            Opcode::StoreGlobal {
                width: match storage {
                    "GlobalMemoryU8" | "GlobalMemoryS8" => MemoryWidth::Byte,
                    "GlobalMemoryU16" | "GlobalMemoryS16" => MemoryWidth::Half,
                    "GlobalMemory" => MemoryWidth::Word,
                    other => panic!("unknown global storage {other}"),
                },
                volatility: crate::ir::Volatility::Plain,
                words: 1,
            }
        };
        vec![Operation {
            opcode,
            destinations: memory_destinations(op),
            sources: sources[start..].iter().map(operand).collect(),
        }]
    } else if matches!(
        storage,
        "LocalMemory" | "SharedMemory" | "SharedMemory8" | "SharedMemory16"
    ) {
        let sources = op["sources"].as_array().unwrap();
        assert_eq!(sources[0]["kind"], "constant");
        assert_eq!(sources[0]["value"], 0, "current stage memory ID");
        let space = if storage == "LocalMemory" {
            MemorySpace::Local(0)
        } else {
            MemorySpace::Shared
        };
        let opcode = if op["opcode"] == "Load" {
            assert_eq!(sources.len(), 2);
            Opcode::LoadMemory { space }
        } else if op["opcode"] == "Store" {
            assert_eq!(op["opcode"], "Store");
            assert_eq!(sources.len(), 3);
            Opcode::StoreMemory {
                space,
                width: match storage {
                    "SharedMemory8" => MemoryWidth::Byte,
                    "SharedMemory16" => MemoryWidth::Half,
                    _ => MemoryWidth::Word,
                },
            }
        } else {
            assert_eq!(sources.len(), 3);
            let operation = match op["opcode"].as_str().unwrap() {
                "AtomicAdd" => AtomicOperation::Add,
                "AtomicMinS32" => AtomicOperation::MinS32,
                "AtomicMinU32" => AtomicOperation::MinU32,
                "AtomicMaxS32" => AtomicOperation::MaxS32,
                "AtomicMaxU32" => AtomicOperation::MaxU32,
                "AtomicAnd" => AtomicOperation::And,
                "AtomicOr" => AtomicOperation::Or,
                "AtomicXor" => AtomicOperation::Xor,
                "AtomicSwap" => AtomicOperation::Exchange,
                other => panic!("unknown memory operation {other}"),
            };
            Opcode::AtomicMemory {
                space,
                operation,
                scope: rspirv::spirv::Scope::Device,
                semantics: rspirv::spirv::MemorySemantics::empty(),
            }
        };
        vec![Operation {
            opcode,
            destinations: memory_destinations(op),
            sources: sources[1..].iter().map(operand).collect(),
        }]
    } else if op["opcode"] == "SwizzleAdd" {
        swizzle_expression::expand(op, next_local)
    } else {
        vec![operation(op)]
    }
}

fn memory_destinations(op: &Json) -> Box<[Value]> {
    if let Some(destinations) = op["destinations"].as_array() {
        destinations.iter().map(operand).collect()
    } else if op["destination"].is_null() {
        Box::new([])
    } else {
        Box::new([operand(&op["destination"])])
    }
}

pub fn operations_with_constant_buffers(
    op: &Json,
    next_local: &mut u32,
    bindings: &std::collections::BTreeMap<u32, u8>,
) -> Vec<Operation> {
    if op["opcode"] != "Load" || op["storage"] != "ConstantBuffer" {
        return operations(op, next_local);
    }
    let sources = op["sources"].as_array().unwrap();
    assert_eq!(sources.len(), 4);
    assert_eq!(sources[0]["kind"], "constant");
    assert_eq!(sources[1]["kind"], "constant");
    assert_eq!(sources[1]["value"], 0);
    let slot = bindings[&(sources[0]["value"].as_u64().unwrap() as u32)];
    let vector = Value::Local(*next_local);
    *next_local += 1;
    let word = Value::Local(*next_local);
    *next_local += 1;
    let destinations = if let Some(values) = op["destinations"].as_array() {
        values.iter().map(operand).collect()
    } else {
        Box::new([operand(&op["destination"])]) as Box<[Value]>
    };
    vec![
        Operation {
            opcode: Opcode::ShiftLeft,
            destinations: Box::new([vector]),
            sources: Box::new([operand(&sources[2]), Value::Constant(2)]),
        },
        Operation {
            opcode: Opcode::Add,
            destinations: Box::new([word]),
            sources: Box::new([vector, operand(&sources[3])]),
        },
        Operation {
            opcode: Opcode::LoadConstantBuffer { slot },
            destinations,
            sources: Box::new([word]),
        },
    ]
}

pub fn next_local(operations: impl Iterator<Item = Json>) -> u32 {
    operations
        .flat_map(|operation| {
            let mut values = operation["sources"].as_array().unwrap().clone();
            if let Some(destinations) = operation["destinations"].as_array() {
                values.extend(destinations.iter().cloned());
            } else {
                values.push(operation["destination"].clone());
            }
            values
        })
        .filter(|value| value["kind"] == "local")
        .map(|value| value["index"].as_u64().unwrap() as u32 + 1)
        .max()
        .unwrap_or(0)
}

pub fn graph(blocks: &Json) -> crate::ssa::SsaGraph {
    graph_with_constant_buffers(blocks, &std::collections::BTreeMap::new())
}

pub fn graph_with_constant_buffers(
    blocks: &Json,
    bindings: &std::collections::BTreeMap<u32, u8>,
) -> crate::ssa::SsaGraph {
    use crate::cfg::{Block, ControlFlowGraph, Terminator};
    let mut next_local = next_local(
        blocks
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|block| block["operations"].as_array().unwrap().iter().cloned()),
    );
    let blocks: Vec<_> = blocks
        .as_array()
        .unwrap()
        .iter()
        .map(|block| {
            let next = || block["next"].as_u64().unwrap() as usize;
            let branch = || block["branch"].as_u64().unwrap() as usize;
            let terminator = match block["terminal"].as_str().unwrap() {
                "return" => Terminator::Return,
                "jump" => Terminator::Jump(branch()),
                "jump-next" => Terminator::Jump(next()),
                "branch" => Terminator::Branch {
                    condition: operand(&block["condition"]),
                    when_true: branch(),
                    when_false: next(),
                },
                "branch-not" => Terminator::Branch {
                    condition: operand(&block["condition"]),
                    when_true: next(),
                    when_false: branch(),
                },
                other => panic!("invalid original terminator {other}"),
            };
            Block {
                operations: block["operations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|op| operations_with_constant_buffers(op, &mut next_local, bindings))
                    .collect(),
                terminator,
            }
        })
        .collect();
    crate::ssa::SsaGraph {
        phis: vec![Vec::new(); blocks.len()],
        graph: ControlFlowGraph { blocks },
    }
}
