use crate::ir::{Opcode, Operation, Value};
use rspirv::{dr::Operand, spirv::Op};
use serde_json::Value as Json;
use std::collections::BTreeMap;

// Decode only the operations the recorded swizzle-add expressions contain.
pub fn expand(record: &Json, next_local: &mut u32) -> Vec<Operation> {
    let expression = &record["expression"];
    let words: Vec<_> = expression["words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_u64().unwrap() as u32)
        .collect();
    let module = rspirv::dr::load_words(&words).unwrap();
    assert_eq!(module.functions.len(), 1);
    assert_eq!(module.functions[0].blocks.len(), 1);
    let inputs = &expression["inputs"];
    let a = inputs["a"].as_u64().unwrap() as u32;
    let b = inputs["b"].as_u64().unwrap() as u32;
    let lane = inputs["lane"].as_u64().unwrap() as u32;
    let actual: Vec<_> = record["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(super::operand)
        .collect();
    assert_eq!(actual.len(), 3);
    let mut values = BTreeMap::<u32, Value>::new();
    let mut vectors = BTreeMap::<u32, Vec<Value>>::new();
    let mut bounds = BTreeMap::<u32, u32>::new();
    let mut result = Vec::new();
    let id = |operand: &Operand| match operand {
        Operand::IdRef(value) => *value,
        other => panic!("unexpected expression operand {other:?}"),
    };
    let mut emit = |opcode, sources: Vec<Value>| {
        let destination = Value::Local(*next_local);
        *next_local += 1;
        result.push(Operation {
            opcode,
            destinations: Box::new([destination]),
            sources: sources.into(),
        });
        destination
    };
    for instruction in module
        .types_global_values
        .iter()
        .chain(&module.functions[0].blocks[0].instructions)
    {
        let operands = &instruction.operands;
        let destination = instruction.result_id;
        match instruction.class.opcode {
            Op::TypeVoid
            | Op::TypeInt
            | Op::TypeFloat
            | Op::TypePointer
            | Op::TypeVector
            | Op::TypeFunction
            | Op::Variable
            | Op::Return => {}
            Op::Constant => {
                let [Operand::LiteralBit32(word)] = operands.as_slice() else {
                    panic!("unexpected swizzle constant")
                };
                values.insert(destination.unwrap(), Value::Constant(*word));
                bounds.insert(destination.unwrap(), *word);
            }
            Op::ConstantComposite => {
                vectors.insert(
                    destination.unwrap(),
                    operands
                        .iter()
                        .map(|operand| values[&id(operand)])
                        .collect(),
                );
            }
            Op::Load => {
                assert_eq!(operands.len(), 1);
                let pointer = id(&operands[0]);
                let value = if pointer == a {
                    actual[0]
                } else if pointer == b {
                    actual[1]
                } else {
                    assert_eq!(pointer, lane, "uncaptured swizzle expression input");
                    emit(
                        Opcode::LoadInput {
                            builtin: rspirv::spirv::BuiltIn::SubgroupLocalInvocationId,
                            component: 0,
                        },
                        vec![],
                    )
                };
                values.insert(destination.unwrap(), value);
            }
            Op::Bitcast => {
                assert_eq!(operands.len(), 1);
                values.insert(destination.unwrap(), values[&id(&operands[0])]);
            }
            Op::VectorExtractDynamic => {
                assert_eq!(operands.len(), 2);
                let vector = &vectors[&id(&operands[0])];
                assert_eq!(vector.len(), 4);
                let index = id(&operands[1]);
                assert!(
                    bounds[&index] < 4,
                    "expression vector index must be bounded"
                );
                let mut value = vector[0];
                for (component, &element) in vector.iter().enumerate().skip(1) {
                    let selected = emit(
                        Opcode::CompareEqual,
                        vec![values[&index], Value::Constant(component as u32)],
                    );
                    value = emit(Opcode::ConditionalSelect, vec![selected, element, value]);
                }
                values.insert(destination.unwrap(), value);
            }
            opcode => {
                let opcode = match opcode {
                    Op::BitwiseAnd => Opcode::BitwiseAnd,
                    Op::ShiftLeftLogical => Opcode::ShiftLeft,
                    Op::ShiftRightLogical => Opcode::ShiftRightU32,
                    Op::FMul => Opcode::MultiplyF32,
                    Op::FAdd => Opcode::AddF32,
                    other => panic!("operation outside captured swizzle expression {other:?}"),
                };
                assert_eq!(operands.len(), 2);
                let sources: Vec<_> = operands
                    .iter()
                    .map(|operand| values[&id(operand)])
                    .collect();
                if opcode == Opcode::BitwiseAnd {
                    let maximum = sources
                        .iter()
                        .filter_map(|value| {
                            if let Value::Constant(word) = value {
                                Some(*word)
                            } else {
                                None
                            }
                        })
                        .min();
                    if let Some(maximum) = maximum {
                        bounds.insert(destination.unwrap(), maximum);
                    }
                }
                values.insert(destination.unwrap(), emit(opcode, sources));
            }
        }
    }
    let root = expression["result"].as_u64().unwrap() as u32;
    let destinations = if let Some(destinations) = record["destinations"].as_array() {
        destinations.iter().map(super::operand).collect()
    } else {
        Box::new([super::operand(&record["destination"])]) as Box<[Value]>
    };
    assert_eq!(destinations.len(), 1);
    result.push(Operation {
        opcode: Opcode::Copy,
        destinations,
        sources: Box::new([values[&root]]),
    });
    result
}
