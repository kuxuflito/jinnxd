//! Ordinary IR functions and the helper functions translation adds to a stage.
use super::{
    cfg::{Block, ControlFlowGraph, Terminator},
    context::FunctionRegisters,
    ir::{Builder, MemorySpace, MemoryWidth, Opcode, Register, Value},
    ssa::SsaGraph,
};
use std::collections::HashMap;

pub(crate) struct IrFunction {
    pub(crate) graph: SsaGraph,
    pub(crate) registers: FunctionRegisters,
    pub(crate) returns_value: bool,
}

pub(crate) struct ShaderIrProgram {
    pub(crate) functions: Vec<IrFunction>,
}
impl ShaderIrProgram {
    pub(super) fn single(graph: SsaGraph) -> Self {
        Self {
            functions: vec![IrFunction {
                graph,
                registers: FunctionRegisters {
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                },
                returns_value: false,
            }],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum HelperFunctionName {
    SharedStore8,
    SharedStore16,
    AddressStore8,
    AddressStore16,
    MatrixMultiplyAdd,
    TexelFetchScale,
    TextureSizeUnscale,
}

/// Helper signatures and scale indices belong to one guest shader stage.
pub(crate) struct HelperFunctionManager {
    guest_functions: usize,
    stage: super::Stage,
    fragment_movement: super::ampere::FragmentMovement,
    functions: Vec<IrFunction>,
    named_functions: HashMap<(HelperFunctionName, u32), u32>,
}
impl HelperFunctionManager {
    pub(crate) fn new(
        guest_functions: usize,
        stage: super::Stage,
        fragment_movement: super::ampere::FragmentMovement,
    ) -> Self {
        Self {
            guest_functions,
            stage,
            fragment_movement,
            functions: Vec::new(),
            named_functions: HashMap::new(),
        }
    }
    pub(super) fn add_function(&mut self, function: IrFunction) -> u32 {
        let index = (self.guest_functions + self.functions.len()) as u32;
        self.functions.push(function);
        index
    }
    fn shared_store(&mut self, width: MemoryWidth, memory_id: u32) -> u32 {
        let name = match width {
            MemoryWidth::Byte => HelperFunctionName::SharedStore8,
            MemoryWidth::Half => HelperFunctionName::SharedStore16,
            MemoryWidth::Word => unreachable!(),
        };
        self.small_store((name, memory_id), StoreTarget::Shared, width)
    }
    /// The helper storing a byte or halfword at a guest global address,
    /// whose inputs are the address words and the value.
    pub(super) fn address_store(&mut self, width: MemoryWidth) -> u32 {
        let name = match width {
            MemoryWidth::Byte => HelperFunctionName::AddressStore8,
            MemoryWidth::Half => HelperFunctionName::AddressStore16,
            MemoryWidth::Word => unreachable!(),
        };
        self.small_store(
            (name, 0),
            StoreTarget::Address {
                high: Value::Argument(1),
            },
            width,
        )
    }
    /// The helper of `key` storing a byte or halfword through `target`: its
    /// inputs are the byte address, the target's other address inputs, then
    /// the value.
    fn small_store(
        &mut self,
        key: (HelperFunctionName, u32),
        target: StoreTarget,
        width: MemoryWidth,
    ) -> u32 {
        if let Some(&id) = self.named_functions.get(&key) {
            return id;
        }
        let inputs = match target {
            StoreTarget::Storage(_) | StoreTarget::Shared => 2,
            StoreTarget::Address { .. } => 3,
        };
        let mut builder = Builder::new();
        let mut blocks = Vec::new();
        small_store_loop(
            &mut builder,
            &mut blocks,
            target,
            Value::Argument(0),
            Value::Argument(inputs - 1),
            width,
        );
        blocks.push(Block {
            operations: builder.operations,
            terminator: Terminator::Return,
        });
        let function = IrFunction {
            graph: SsaGraph {
                phis: vec![Vec::new(); blocks.len()],
                graph: ControlFlowGraph { blocks },
            },
            registers: FunctionRegisters {
                inputs: (0..inputs as u8).map(Register::Gpr).collect(),
                outputs: Vec::new(),
            },
            returns_value: false,
        };
        let id = self.add_function(function);
        self.named_functions.insert(key, id);
        id
    }
    pub(super) fn texel_fetch_scale(&mut self) -> u32 {
        let stage = self.stage;
        let key = (HelperFunctionName::TexelFetchScale, 0);
        if let Some(&id) = self.named_functions.get(&key) {
            return id;
        }
        let mut b = Builder::new();
        let scale = self.render_scale(&mut b, Value::Argument(1));
        let is_one = b.binary(
            Opcode::CompareEqualF32,
            scale,
            Value::Constant(1f32.to_bits()),
        );
        let mut blocks = vec![
            Block {
                operations: std::mem::take(&mut b.operations),
                terminator: Terminator::Branch {
                    condition: is_one,
                    when_true: 1,
                    when_false: 2,
                },
            },
            Block {
                operations: Vec::new(),
                terminator: Terminator::ReturnValue(Value::Argument(0)),
            },
        ];
        if stage == super::Stage::Fragment {
            let negative = b.binary(
                Opcode::CompareLessF32,
                scale,
                Value::Constant(0f32.to_bits()),
            );
            blocks.push(Block {
                operations: std::mem::take(&mut b.operations),
                terminator: Terminator::Branch {
                    condition: negative,
                    when_true: 3,
                    when_false: 4,
                },
            });
            let positive_scale = b.unary(Opcode::NegateF32, scale);
            let input = b.unary(Opcode::ConvertS32ToF32, Value::Argument(0));
            let scaled = b.binary(Opcode::MultiplyF32, input, positive_scale);
            let x = b.emit(
                Opcode::LoadAttribute {
                    attribute: super::ir::Attribute::BuiltIn(rspirv::spirv::BuiltIn::FragCoord),
                    component: 0,
                    output: false,
                },
                [],
            );
            let y = b.emit(
                Opcode::LoadAttribute {
                    attribute: super::ir::Attribute::BuiltIn(rspirv::spirv::BuiltIn::FragCoord),
                    component: 1,
                    output: false,
                },
                [],
            );
            let coordinate = b.emit(Opcode::ConditionalSelect, [Value::Argument(2), y, x]);
            let bias = b.binary(Opcode::ModuloF32, coordinate, positive_scale);
            let result = b.binary(Opcode::AddF32, scaled, bias);
            let result = b.unary(Opcode::ConvertF32ToS32, result);
            blocks.push(Block {
                operations: std::mem::take(&mut b.operations),
                terminator: Terminator::ReturnValue(result),
            });
        }
        let input = b.unary(Opcode::ConvertS32ToF32, Value::Argument(0));
        let scaled = b.binary(Opcode::MultiplyF32, input, scale);
        let result = b.unary(Opcode::ConvertF32ToS32, scaled);
        blocks.push(Block {
            operations: b.operations,
            terminator: Terminator::ReturnValue(result),
        });
        let inputs = if stage == super::Stage::Fragment {
            3
        } else {
            2
        };
        let id = self.add_function(IrFunction {
            graph: SsaGraph {
                phis: vec![Vec::new(); blocks.len()],
                graph: ControlFlowGraph { blocks },
            },
            registers: FunctionRegisters {
                inputs: (0..inputs).map(Register::Gpr).collect(),
                outputs: Vec::new(),
            },
            returns_value: true,
        });
        self.named_functions.insert(key, id);
        id
    }
    fn render_scale(&self, builder: &mut Builder, sampler: Value) -> Value {
        const FRAGMENT_RENDER_SCALE_COUNT_WORD: u32 = 176 / 4;
        const RENDER_SCALE_WORD: u32 = 192 / 4;
        const RENDER_SCALE_STRIDE_WORDS: u32 = 16 / 4;
        let sampler = if self.stage == super::Stage::Vertex {
            let count = builder.emit(
                Opcode::LoadSupport,
                [Value::Constant(FRAGMENT_RENDER_SCALE_COUNT_WORD)],
            );
            builder.binary(Opcode::Add, sampler, count)
        } else {
            sampler
        };
        let index = builder.binary(Opcode::Add, Value::Constant(1), sampler);
        let offset = builder.binary(
            Opcode::Multiply,
            index,
            Value::Constant(RENDER_SCALE_STRIDE_WORDS),
        );
        let offset = builder.binary(Opcode::Add, Value::Constant(RENDER_SCALE_WORD), offset);
        builder.emit(Opcode::LoadSupport, [offset])
    }
    pub(super) fn texture_size_unscale(&mut self) -> u32 {
        let key = (HelperFunctionName::TextureSizeUnscale, 0);
        if let Some(&id) = self.named_functions.get(&key) {
            return id;
        }
        let mut builder = Builder::new();
        let scale = self.render_scale(&mut builder, Value::Argument(1));
        let scale = builder.unary(Opcode::AbsoluteF32, scale);
        let is_one = builder.binary(
            Opcode::CompareEqualF32,
            scale,
            Value::Constant(1f32.to_bits()),
        );
        let mut blocks = vec![
            Block {
                operations: std::mem::take(&mut builder.operations),
                terminator: Terminator::Branch {
                    condition: is_one,
                    when_true: 1,
                    when_false: 2,
                },
            },
            Block {
                operations: Vec::new(),
                terminator: Terminator::ReturnValue(Value::Argument(0)),
            },
        ];
        let input = builder.unary(Opcode::ConvertS32ToF32, Value::Argument(0));
        let unscaled = builder.binary(Opcode::DivideF32, input, scale);
        let result = builder.unary(Opcode::ConvertF32ToS32, unscaled);
        blocks.push(Block {
            operations: builder.operations,
            terminator: Terminator::ReturnValue(result),
        });
        let id = self.add_function(IrFunction {
            graph: SsaGraph {
                phis: vec![Vec::new(); blocks.len()],
                graph: ControlFlowGraph { blocks },
            },
            registers: FunctionRegisters {
                inputs: vec![Register::Gpr(0), Register::Gpr(1)],
                outputs: Vec::new(),
            },
            returns_value: true,
        });
        self.named_functions.insert(key, id);
        id
    }
    fn transform_shared_stores(&mut self, graph: &mut SsaGraph) {
        for operation in graph
            .graph
            .blocks
            .iter_mut()
            .flat_map(|block| &mut block.operations)
        {
            if let Opcode::StoreMemory {
                space: MemorySpace::Shared,
                width: width @ (MemoryWidth::Byte | MemoryWidth::Half),
            } = operation.opcode
            {
                operation.opcode = Opcode::Call(self.shared_store(width, 0));
            }
        }
    }
    /// Replaces each matrix multiply-add with a call to the helper of its
    /// depth, built once per stage: a multiply-add expands to hundreds of
    /// operations, and a program may hold hundreds of them. The calls keep
    /// the module and global-memory legalization small; a driver that
    /// inlines them still compiles every expansion.
    fn call_matrix_multiply_adds(&mut self, graph: &mut SsaGraph, host: &super::HostCapabilities) {
        for operation in graph
            .graph
            .blocks
            .iter_mut()
            .flat_map(|block| &mut block.operations)
        {
            if let Opcode::MatrixMultiplyAdd { depth } = operation.opcode {
                let key = (HelperFunctionName::MatrixMultiplyAdd, u32::from(depth));
                let id = match self.named_functions.get(&key) {
                    Some(&id) => id,
                    None => {
                        let id = self.add_function(super::ampere::multiply_add(
                            depth,
                            self.fragment_movement,
                            super::ampere::Accumulation::of(host),
                            super::ampere::HalfRounding::of(host),
                        ));
                        self.named_functions.insert(key, id);
                        id
                    }
                };
                operation.opcode = Opcode::Call(id);
            }
        }
    }
    /// Apply per-guest texture/shared transforms and append ordinary helpers.
    pub(crate) fn finish(
        mut self,
        mut graphs: Vec<SsaGraph>,
        registers: Vec<FunctionRegisters>,
        host: &super::HostCapabilities,
    ) -> Result<ShaderIrProgram, super::spirv::ShaderError> {
        if graphs.len() != self.guest_functions || graphs.len() != registers.len() {
            return Err(super::spirv::ShaderError::Graph(
                super::cfg::GraphError::FunctionCount,
            ));
        }
        for graph in &mut graphs {
            super::texture::transform(graph, host, self.stage, &mut self)?;
            self.call_matrix_multiply_adds(graph, host);
            if self.stage == super::Stage::Compute {
                self.transform_shared_stores(graph);
            }
        }
        Ok(ShaderIrProgram {
            functions: graphs
                .into_iter()
                .zip(registers)
                .map(|(graph, registers)| IrFunction {
                    graph,
                    registers,
                    returns_value: false,
                })
                .chain(self.functions)
                .collect(),
        })
    }
}

pub(super) fn bit_offset(builder: &mut Builder, address: Value) -> Value {
    let byte = builder.binary(Opcode::BitwiseAnd, address, Value::Constant(3));
    builder.binary(Opcode::ShiftLeft, byte, Value::Constant(3))
}

pub(super) enum StoreTarget {
    Storage(u32),
    Shared,
    /// A guest global address whose high word is `high`; the store's
    /// address is the low word.
    Address {
        high: Value,
    },
}

pub(super) fn small_store_loop(
    builder: &mut Builder,
    blocks: &mut Vec<Block>,
    target: StoreTarget,
    address: Value,
    value: Value,
    width: MemoryWidth,
) {
    let (load, exchange, location) = match target {
        StoreTarget::Storage(binding) => (
            Opcode::LoadStorage {
                binding,
                volatility: crate::ir::Volatility::Plain,
            },
            Opcode::CompareExchangeStorage {
                binding,
                scope: rspirv::spirv::Scope::Device,
                semantics: rspirv::spirv::MemorySemantics::empty(),
            },
            vec![builder.binary(Opcode::ShiftRightU32, address, Value::Constant(2))],
        ),
        StoreTarget::Shared => (
            Opcode::LoadMemory {
                space: MemorySpace::Shared,
            },
            Opcode::CompareExchangeMemory {
                space: MemorySpace::Shared,
                scope: rspirv::spirv::Scope::Workgroup,
                semantics: rspirv::spirv::MemorySemantics::empty(),
            },
            vec![builder.binary(Opcode::ShiftRightU32, address, Value::Constant(2))],
        ),
        StoreTarget::Address { high } => (
            Opcode::LoadAddress {
                volatility: super::ir::Volatility::Plain,
                words: 1,
            },
            Opcode::CompareExchangeAddress,
            vec![
                builder.binary(Opcode::BitwiseAnd, address, Value::Constant(!3)),
                high,
            ],
        ),
    };
    let bit = bit_offset(builder, address);
    let head = blocks.len() + 1;
    blocks.push(Block {
        operations: std::mem::take(&mut builder.operations),
        terminator: Terminator::Jump(head),
    });
    let old = builder.emit(load, location.clone());
    let bits = Value::Constant(match width {
        MemoryWidth::Byte => 8,
        MemoryWidth::Half => 16,
        MemoryWidth::Word => unreachable!(),
    });
    let desired = builder.emit(Opcode::BitfieldInsert, [old, value, bit, bits]);
    let mut sources = location;
    sources.extend([old, desired]);
    let observed = builder.emit(exchange, sources);
    let failed = builder.binary(Opcode::CompareNotEqual, observed, old);
    blocks.push(Block {
        operations: std::mem::take(&mut builder.operations),
        terminator: Terminator::Branch {
            condition: failed,
            when_true: head,
            when_false: head + 1,
        },
    });
}
