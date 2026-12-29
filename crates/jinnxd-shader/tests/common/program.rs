use crate::{
    cfg::Terminator,
    ir::{Opcode, Value},
    ssa::SsaGraph,
};
use std::collections::BTreeMap;

pub fn execute(graph: &SsaGraph, arguments: &[u32], output_count: usize) -> Vec<u32> {
    run(
        graph,
        arguments,
        output_count,
        None,
        (
            &|builtin, component| panic!("uncaptured input {builtin:?}[{component}]"),
            &|slot, word| panic!("uncaptured constant buffer {slot}[{word}]"),
        ),
        &mut |opcode| panic!("uncaptured effect {opcode:?}"),
        &mut |opcode, _| panic!("uncaptured memory {opcode:?}"),
    )
}

type Functions<'a> = (&'a [SsaGraph], &'a [(usize, usize)]);
type Reads<'a> = (
    &'a dyn Fn(rspirv::spirv::BuiltIn, u8) -> u32,
    &'a dyn Fn(u8, u32) -> u32,
);

pub fn complete_functions(
    graphs: Vec<SsaGraph>,
    counts: &[(usize, usize)],
    helpers: crate::HelperFunctionManager,
    host: &crate::HostCapabilities,
) -> (Vec<SsaGraph>, Vec<(usize, usize)>) {
    use crate::{context::FunctionRegisters, ir::Register};
    let registers = counts
        .iter()
        .map(|&(inputs, outputs)| FunctionRegisters {
            inputs: (0..inputs)
                .map(|index| Register::Gpr(index as u8))
                .collect(),
            outputs: (0..outputs)
                .map(|index| Register::Gpr((inputs + index) as u8))
                .collect(),
        })
        .collect();
    let functions = helpers.finish(graphs, registers, host).unwrap().functions;
    let counts = functions
        .iter()
        .map(|function| {
            (
                function.registers.inputs.len(),
                function.registers.outputs.len() + usize::from(function.returns_value),
            )
        })
        .collect();
    let graphs = functions
        .into_iter()
        .map(|function| function.graph)
        .collect();
    (graphs, counts)
}

pub fn execute_functions_with_inputs(
    graphs: &[SsaGraph],
    counts: &[(usize, usize)],
    input: impl Fn(rspirv::spirv::BuiltIn, u8) -> u32,
) -> Vec<u32> {
    execute_functions_with_effects(graphs, counts, input, |opcode| {
        panic!("uncaptured effect {opcode:?}")
    })
}

pub fn execute_functions_with_effects(
    graphs: &[SsaGraph],
    counts: &[(usize, usize)],
    input: impl Fn(rspirv::spirv::BuiltIn, u8) -> u32,
    mut effect: impl FnMut(Opcode),
) -> Vec<u32> {
    run(
        &graphs[0],
        &[],
        counts[0].1,
        Some((graphs, counts)),
        (&input, &|slot, word| {
            panic!("uncaptured constant buffer {slot}[{word}]")
        }),
        &mut effect,
        &mut |opcode, _| panic!("uncaptured memory {opcode:?}"),
    )
}

pub fn execute_functions_with_constant_buffers(
    graphs: &[SsaGraph],
    counts: &[(usize, usize)],
    cb: impl Fn(u8, u32) -> u32,
) -> Vec<u32> {
    run(
        &graphs[0],
        &[],
        counts[0].1,
        Some((graphs, counts)),
        (
            &|builtin, component| panic!("uncaptured input {builtin:?}[{component}]"),
            &cb,
        ),
        &mut |opcode| panic!("uncaptured effect {opcode:?}"),
        &mut |opcode, _| panic!("uncaptured memory {opcode:?}"),
    )
}

pub fn execute_functions_with_memory(
    graphs: &[SsaGraph],
    counts: &[(usize, usize)],
    memory: impl FnMut(Opcode, &[u32]) -> u32,
) -> Vec<u32> {
    execute_functions_with_memory_and_constant_buffers(
        graphs,
        counts,
        |slot, word| panic!("uncaptured constant buffer {slot}[{word}]"),
        memory,
    )
}

pub fn execute_functions_with_memory_and_constant_buffers(
    graphs: &[SsaGraph],
    counts: &[(usize, usize)],
    cb: impl Fn(u8, u32) -> u32,
    mut memory: impl FnMut(Opcode, &[u32]) -> u32,
) -> Vec<u32> {
    run(
        &graphs[0],
        &[],
        counts[0].1,
        Some((graphs, counts)),
        (
            &|builtin, component| panic!("uncaptured input {builtin:?}[{component}]"),
            &cb,
        ),
        &mut |opcode| panic!("uncaptured effect {opcode:?}"),
        &mut memory,
    )
}

fn run(
    graph: &SsaGraph,
    arguments: &[u32],
    output_count: usize,
    functions: Option<Functions<'_>>,
    reads: Reads<'_>,
    effect: &mut dyn FnMut(Opcode),
    memory: &mut dyn FnMut(Opcode, &[u32]) -> u32,
) -> Vec<u32> {
    let (input, cb) = reads;
    let mut locals = BTreeMap::new();
    let mut outputs = vec![0; output_count];
    let read = |locals: &BTreeMap<u32, u64>, value| match value {
        Value::Constant(value) => u64::from(value),
        Value::Argument(index) => u64::from(arguments[usize::from(index)]),
        Value::Undefined => 0,
        Value::ConstantBuffer { slot, word } => u64::from(cb(slot, word)),
        Value::Local(index) => *locals
            .get(&index)
            .expect("definition must precede executed use"),
        other => panic!("uncaptured program input {other:?}"),
    };
    let (mut current, mut previous) = (0, None);
    for _ in 0..1000 {
        let incoming: Vec<_> = graph.phis[current]
            .iter()
            .map(|phi| {
                let value = phi
                    .incoming
                    .iter()
                    .find(|(block, _)| Some(*block) == previous)
                    .unwrap()
                    .1;
                (phi.destination, read(&locals, value))
            })
            .collect();
        for (destination, value) in incoming {
            locals.insert(destination, value);
        }
        let block = &graph.graph.blocks[current];
        for operation in &block.operations {
            if operation.opcode == Opcode::Comment {
                continue;
            }
            if matches!(operation.opcode, Opcode::Synchronize { .. }) {
                assert!(operation.destinations.is_empty() && operation.sources.is_empty());
                effect(operation.opcode);
                continue;
            }
            let sources: Vec<_> = operation
                .sources
                .iter()
                .map(|&value| read(&locals, value))
                .collect();
            if matches!(
                operation.opcode,
                Opcode::StoreMemory { .. }
                    | Opcode::StoreGlobal { .. }
                    | Opcode::StoreStorage { .. }
            ) {
                assert!(operation.destinations.is_empty());
                memory(
                    operation.opcode,
                    &sources
                        .iter()
                        .map(|value| *value as u32)
                        .collect::<Vec<_>>(),
                );
                continue;
            }
            let values = if let Opcode::Call(index) = operation.opcode {
                let (graphs, counts) = functions.expect("calls require all function graphs");
                let index = index as usize;
                let (inputs, outputs) = counts[index];
                assert_eq!(inputs, sources.len());
                let arguments: Vec<_> = sources.iter().map(|&value| value as u32).collect();
                run(
                    &graphs[index],
                    &arguments,
                    inputs + outputs,
                    functions,
                    reads,
                    effect,
                    memory,
                )[inputs..]
                    .iter()
                    .copied()
                    .map(u64::from)
                    .collect()
            } else if matches!(
                operation.opcode,
                Opcode::LoadMemory { .. }
                    | Opcode::AtomicMemory { .. }
                    | Opcode::AtomicGlobal { .. }
                    | Opcode::AtomicStorage { .. }
                    | Opcode::LoadGlobal { .. }
                    | Opcode::LoadAddress { .. }
                    | Opcode::LoadStorage { .. }
                    | Opcode::CompareExchangeStorage { .. }
            ) {
                vec![u64::from(memory(
                    operation.opcode,
                    &sources
                        .iter()
                        .map(|value| *value as u32)
                        .collect::<Vec<_>>(),
                ))]
            } else if let Opcode::LoadInput { builtin, component } = operation.opcode {
                vec![u64::from(input(builtin, component))]
            } else if operation.opcode == Opcode::SwizzleAdd {
                vec![u64::from(super::scalar::swizzle_add(
                    &sources,
                    input(rspirv::spirv::BuiltIn::SubgroupLocalInvocationId, 0),
                ))]
            } else if let Opcode::LoadConstantBuffer { slot } = operation.opcode {
                assert_eq!(sources.len(), 1);
                vec![u64::from(cb(slot, sources[0] as u32))]
            } else {
                vec![super::scalar::apply_bits(operation.opcode, &sources)]
            };
            assert_eq!(values.len(), operation.destinations.len());
            for (&destination, value) in operation.destinations.iter().zip(values) {
                match destination {
                    Value::Local(index) => {
                        locals.insert(index, value);
                    }
                    Value::Argument(index) => outputs[usize::from(index)] = value as u32,
                    other => panic!("unresolved program destination {other:?}"),
                }
            }
        }
        let next = match block.terminator {
            Terminator::Jump(next) => next,
            Terminator::Branch {
                condition,
                when_true,
                when_false,
            } => {
                if read(&locals, condition) != 0 {
                    when_true
                } else {
                    when_false
                }
            }
            Terminator::Return => return outputs,
            Terminator::ReturnValue(value) => {
                let mut result = arguments.to_vec();
                result.push(read(&locals, value) as u32);
                return result;
            }
            Terminator::Discard => panic!("unexpected discard"),
        };
        previous = Some(current);
        current = next;
    }
    panic!("finite reference program did not return")
}
