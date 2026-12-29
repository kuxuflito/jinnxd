use super::*;
use crate::ir::{
    Builder as IrBuilder, MemorySpace, MemoryWidth, Operation, TextureBinding, TextureInstruction,
    TextureKind, TextureLod, TextureOffset,
};

pub(super) fn output_map(usage: &Usage, host: &HostCapabilities) -> Vec<(Attribute, u8)> {
    let mut map = (0..4)
        .map(|component| (Attribute::BuiltIn(spv::BuiltIn::Position), component))
        .collect::<Vec<_>>();
    map.push((Attribute::BuiltIn(spv::BuiltIn::PointSize), 0));
    for component in 0..8 {
        if usage.clip_distances_written & (1 << component) != 0 {
            map.push((Attribute::BuiltIn(spv::BuiltIn::ClipDistance), component));
        }
    }
    if usage.features & Usage::RT_LAYER != 0 {
        map.push((Attribute::BuiltIn(spv::BuiltIn::Layer), 0));
    }
    if usage.features & Usage::VIEWPORT_INDEX != 0 && host.viewport_index_vertex_tessellation {
        // The viewport index output-map entry reserves VertexIndex.
        map.push((Attribute::BuiltIn(spv::BuiltIn::VertexIndex), 0));
    }
    if usage.features & Usage::VIEWPORT_MASK != 0 && host.viewport_mask {
        map.push((Attribute::BuiltIn(spv::BuiltIn::ViewportMaskNV), 0));
    }
    for location in 0..32 {
        if usage.output_attributes & (1 << location) != 0 {
            map.extend((0..4).map(|component| (Attribute::User(location), component)));
        }
    }
    map
}

pub(super) struct VertexCompute {
    pub output: Vec<(Attribute, u8)>,
    data: MemorySpace,
    indices: MemorySpace,
    output_binding: u32,
}
impl VertexCompute {
    pub fn new(
        usage: &Usage,
        state: &GraphicsState,
        host: &HostCapabilities,
        registry: &mut ResourceRegistry,
    ) -> Self {
        let output = output_map(usage, host);
        let data = MemorySpace::Local(
            registry
                .local_memory(output.len() as u32 * 4, true)
                .unwrap(),
        );
        let indices = MemorySpace::Local(registry.local_memory(8, true).unwrap());
        registry.generated_resource(GeneratedResourceRole::VertexInfo, false);
        let output_binding = registry
            .generated_resource(GeneratedResourceRole::VertexOutput, true)
            .binding;
        registry.generated_resource(GeneratedResourceRole::Index, false);
        for location in 0..32 {
            if usage.input_attributes & (1 << location) != 0 {
                registry.generated_resource(GeneratedResourceRole::Attribute(location), false);
                let ty = state.attribute_types[usize::from(location)];
                let format = if ty & 128 != 0 {
                    // Packed Sscaled uses a signed texel view; packed
                    // Snorm/Sint use unsigned views before explicit sign extension.
                    if ty & 7 == 3 {
                        spv::ImageFormat::R32i
                    } else {
                        spv::ImageFormat::R32ui
                    }
                } else if ty & 8 != 0 {
                    match ty & 7 {
                        4 | 5 => spv::ImageFormat::R32ui,
                        _ => spv::ImageFormat::R32i,
                    }
                } else {
                    match ty & 7 {
                        1 | 3 => spv::ImageFormat::R32i,
                        2 | 4 => spv::ImageFormat::R32ui,
                        _ => spv::ImageFormat::Unknown,
                    }
                };
                registry.set_generated_attribute_format(location, format);
            }
        }
        Self {
            output,
            data,
            indices,
            output_binding,
        }
    }

    pub fn transform(
        &self,
        graph: &mut SsaGraph,
        state: &GraphicsState,
        main: bool,
    ) -> Result<(), ShaderError> {
        let next_local = graph
            .next_local()
            .ok_or(ShaderError::Graph(cfg::GraphError::ValueLimit))?;
        let mut b = IrBuilder::with_next_local(next_local);
        for block in &mut graph.graph.blocks {
            for operation in std::mem::take(&mut block.operations) {
                let operation = indexed_attribute(operation)?;
                match operation.opcode {
                    Opcode::LoadAttribute {
                        attribute,
                        component,
                        output: true,
                    } => {
                        let offset = self.offset(attribute, component)?;
                        let value = b.emit(
                            Opcode::LoadMemory { space: self.data },
                            [Value::Constant(offset)],
                        );
                        b.copy(operation.destinations[0], value);
                    }
                    Opcode::StoreAttribute {
                        attribute,
                        component,
                    } => {
                        let offset = self.offset(attribute, component)?;
                        b.effect(
                            Opcode::StoreMemory {
                                space: self.data,
                                width: MemoryWidth::Word,
                            },
                            [Value::Constant(offset), operation.sources[0]],
                        );
                    }
                    Opcode::LoadAttribute {
                        attribute: Attribute::User(location),
                        component,
                        output: false,
                    } => {
                        let value = self.attribute(&mut b, state, location, component);
                        b.copy(operation.destinations[0], value);
                    }
                    Opcode::LoadAttribute {
                        attribute: Attribute::BuiltIn(builtin),
                        component,
                        output: false,
                    }
                    | Opcode::LoadInput { builtin, component } => {
                        let value = match builtin {
                            spv::BuiltIn::BaseVertex => info(&mut b, 2),
                            spv::BuiltIn::BaseInstance => info(&mut b, 3),
                            spv::BuiltIn::VertexIndex | spv::BuiltIn::VertexId => {
                                let base = info(&mut b, 2);
                                let index = b.emit(
                                    Opcode::LoadMemory {
                                        space: self.indices,
                                    },
                                    [Value::Constant(0)],
                                );
                                b.binary(Opcode::Add, base, index)
                            }
                            spv::BuiltIn::InstanceIndex => {
                                let base = info(&mut b, 3);
                                let index = global(&mut b, 1);
                                b.binary(Opcode::Add, base, index)
                            }
                            spv::BuiltIn::InstanceId => global(&mut b, 1),
                            _ => {
                                b.operations.push(operation);
                                continue;
                            }
                        };
                        let _ = component;
                        b.copy(operation.destinations[0], value);
                    }
                    _ => b.operations.push(operation),
                }
            }
            if main && block.terminator == Terminator::Return {
                let count = info(&mut b, 0);
                let x = global(&mut b, 0);
                let y = global(&mut b, 1);
                let instance = b.binary(Opcode::Multiply, y, count);
                let vertex = b.binary(Opcode::Add, instance, x);
                let base = b.binary(
                    Opcode::Multiply,
                    vertex,
                    Value::Constant(self.output.len() as u32),
                );
                for offset in 0..self.output.len() as u32 {
                    let destination = b.binary(Opcode::Add, base, Value::Constant(offset));
                    let value = b.emit(
                        Opcode::LoadMemory { space: self.data },
                        [Value::Constant(offset)],
                    );
                    b.effect(
                        Opcode::StoreStorage {
                            binding: self.output_binding,
                            volatility: crate::ir::Volatility::Plain,
                        },
                        [destination, value],
                    );
                }
            }
            block.operations = std::mem::take(&mut b.operations);
        }
        let x = global(&mut b, 0);
        let count = info(&mut b, 0);
        let vertex_oob = b.binary(Opcode::CompareGreaterOrEqualU32, x, count);
        let vertex_check = std::mem::take(&mut b.operations);
        let y = global(&mut b, 1);
        let count = info(&mut b, 1);
        let first_vertex = info(&mut b, 2);
        let first_instance = info(&mut b, 3);
        let index_base = info(&mut b, 7);
        let instance_oob = b.binary(Opcode::CompareGreaterOrEqualU32, y, count);
        let instance_check = std::mem::take(&mut b.operations);
        let index_offset = b.binary(Opcode::Add, index_base, x);
        let index = fetch(&mut b, Binding { set: 2, binding: 0 }, index_offset, 0);
        let vertex = b.binary(Opcode::Add, first_vertex, index);
        let instance = b.binary(Opcode::Add, first_instance, y);
        b.effect(
            Opcode::StoreMemory {
                space: self.indices,
                width: MemoryWidth::Word,
            },
            [Value::Constant(0), vertex],
        );
        b.effect(
            Opcode::StoreMemory {
                space: self.indices,
                width: MemoryWidth::Word,
            },
            [Value::Constant(1), instance],
        );
        prepend_bounds(
            graph,
            vertex_check,
            vertex_oob,
            instance_check,
            instance_oob,
            b.operations,
        );
        Ok(())
    }

    fn offset(&self, attribute: Attribute, component: u8) -> Result<u32, ShaderError> {
        self.output
            .iter()
            .position(|entry| *entry == (attribute, component))
            .map(|offset| offset as u32)
            .ok_or(ShaderError::UnsupportedState("vertex compute output map"))
    }
    fn attribute(
        &self,
        b: &mut IrBuilder,
        state: &GraphicsState,
        location: u8,
        component: u8,
    ) -> Value {
        let vertex = b.emit(
            Opcode::LoadMemory {
                space: self.indices,
            },
            [Value::Constant(0)],
        );
        let instance = b.emit(
            Opcode::LoadMemory {
                space: self.indices,
            },
            [Value::Constant(1)],
        );
        let attribute = info(b, 136 + u32::from(location) * 4);
        let instance_rate = info(b, 137 + u32::from(location) * 4);
        let index = b.emit(Opcode::ConditionalSelect, [instance_rate, instance, vertex]);
        let stride = info(b, 8 + u32::from(location) * 4);
        let base = b.binary(Opcode::Multiply, index, stride);
        let base = b.binary(Opcode::Add, attribute, base);
        let ty = state.attribute_types[usize::from(location)];
        let packed = ty & 64 != 0;
        let offset = if packed || component == 0 {
            base
        } else {
            b.binary(Opcode::Add, base, Value::Constant(u32::from(component)))
        };
        let value = fetch(
            b,
            Binding {
                set: 2,
                binding: 2 + u32::from(location),
            },
            offset,
            if packed { component } else { 0 },
        );
        if packed && ty & 128 != 0 {
            let bits = if component == 3 { 2 } else { 10 };
            let shifted = b.binary(Opcode::ShiftLeft, value, Value::Constant(32 - bits));
            let signed = b.binary(Opcode::ShiftRightS32, shifted, Value::Constant(32 - bits));
            if ty & 63 == 1 {
                signed
            } else {
                let float = b.unary(Opcode::ConvertS32ToF32, signed);
                b.binary(
                    Opcode::MultiplyF32,
                    float,
                    Value::Constant((1.0f32 / (1 << (bits - 1)) as f32).to_bits()),
                )
            }
        } else if !packed && component != 0 {
            let exists = info(b, 8 + u32::from(location) * 4 + u32::from(component));
            b.emit(
                Opcode::ConditionalSelect,
                [
                    exists,
                    value,
                    Value::Constant(if component == 3 { 1.0f32.to_bits() } else { 0 }),
                ],
            )
        } else {
            value
        }
    }
}

pub(super) fn info(b: &mut IrBuilder, word: u32) -> Value {
    b.emit(Opcode::LoadProgramInfo, [Value::Constant(word)])
}

pub(super) struct GeometryCompute {
    pub input: Vec<(Attribute, u8)>,
    pub output: Vec<(Attribute, u8)>,
    data: MemorySpace,
    topology: MemorySpace,
    counters: MemorySpace,
    input_vertices: u32,
    max_vertices: u32,
    threads: u32,
    indices_per_invocation: u32,
    input_binding: u32,
    output_binding: u32,
    index_binding: u32,
}
impl GeometryCompute {
    pub fn new(
        usage: &Usage,
        vertex_usage: &Usage,
        definitions: GraphicsDefinitions<'_>,
        registry: &mut ResourceRegistry,
    ) -> Self {
        let input = output_map(vertex_usage, definitions.host);
        let output = output_map(usage, definitions.host);
        let input_vertices = definitions.state.topology.vertex_count();
        let data = MemorySpace::Local(
            registry
                .local_memory(output.len() as u32 * 4, true)
                .unwrap(),
        );
        let topology = MemorySpace::Local(registry.local_memory(input_vertices * 4, true).unwrap());
        let counters = MemorySpace::Local(registry.local_memory(8, true).unwrap());
        registry.generated_resource(GeneratedResourceRole::VertexInfo, false);
        let input_binding = registry
            .generated_resource(GeneratedResourceRole::VertexOutput, false)
            .binding;
        let output_binding = registry
            .generated_resource(GeneratedResourceRole::GeometryVertexOutput, true)
            .binding;
        let index_binding = registry
            .generated_resource(GeneratedResourceRole::GeometryIndexOutput, true)
            .binding;
        registry.generated_resource(GeneratedResourceRole::Topology, false);
        let max_vertices = definitions.header.max_output_vertices;
        let indices_per_invocation = max_vertices
            + match definitions.header.output_topology {
                6 => max_vertices / 2,
                7 => max_vertices / 3,
                _ => max_vertices,
            };
        Self {
            input,
            output,
            data,
            topology,
            counters,
            input_vertices,
            max_vertices,
            threads: definitions.header.threads_per_input_primitive,
            indices_per_invocation,
            input_binding,
            output_binding,
            index_binding,
        }
    }

    pub fn transform(&self, graph: &mut SsaGraph, main: bool) -> Result<(), ShaderError> {
        let next_local = graph
            .next_local()
            .ok_or(ShaderError::Graph(cfg::GraphError::ValueLimit))?;
        let mut b = IrBuilder::with_next_local(next_local);
        for block in &mut graph.graph.blocks {
            for operation in std::mem::take(&mut block.operations) {
                let operation = indexed_attribute(operation)?;
                match operation.opcode {
                    Opcode::LoadVertexAttribute {
                        attribute,
                        component,
                        output: false,
                    } => {
                        let offset = self
                            .input
                            .iter()
                            .position(|entry| *entry == (attribute, component))
                            .ok_or(ShaderError::UnsupportedState("geometry compute input map"))?;
                        let count = info(&mut b, 0);
                        let vertex = b.emit(
                            Opcode::LoadMemory {
                                space: self.topology,
                            },
                            [operation.sources[0]],
                        );
                        let instance = global(&mut b, 1);
                        let base = b.binary(Opcode::Multiply, instance, count);
                        let vertex = b.binary(Opcode::Add, base, vertex);
                        let base = b.binary(
                            Opcode::Multiply,
                            vertex,
                            Value::Constant(self.input.len() as u32),
                        );
                        let offset = b.binary(Opcode::Add, base, Value::Constant(offset as u32));
                        let value = b.emit(
                            Opcode::LoadStorage {
                                binding: self.input_binding,
                                volatility: crate::ir::Volatility::Plain,
                            },
                            [offset],
                        );
                        b.copy(operation.destinations[0], value);
                    }
                    Opcode::LoadAttribute {
                        attribute,
                        component,
                        output: true,
                    }
                    | Opcode::LoadVertexAttribute {
                        attribute,
                        component,
                        output: true,
                    } => {
                        let offset = self.output_offset(attribute, component)?;
                        let value = b.emit(
                            Opcode::LoadMemory { space: self.data },
                            [Value::Constant(offset)],
                        );
                        b.copy(operation.destinations[0], value);
                    }
                    Opcode::StoreAttribute {
                        attribute,
                        component,
                    } => {
                        let offset = self.output_offset(attribute, component)?;
                        b.effect(
                            Opcode::StoreMemory {
                                space: self.data,
                                width: MemoryWidth::Word,
                            },
                            [Value::Constant(offset), operation.sources[0]],
                        );
                    }
                    Opcode::LoadAttribute {
                        attribute: Attribute::BuiltIn(builtin),
                        output: false,
                        ..
                    }
                    | Opcode::LoadInput { builtin, .. }
                        if matches!(
                            builtin,
                            spv::BuiltIn::InvocationId | spv::BuiltIn::PrimitiveId
                        ) =>
                    {
                        let value = if builtin == spv::BuiltIn::InvocationId {
                            global(&mut b, 2)
                        } else {
                            self.primitive(&mut b)
                        };
                        b.copy(operation.destinations[0], value);
                    }
                    Opcode::EmitVertex => self.emit_vertex(&mut b),
                    Opcode::EndPrimitive => self.end_primitive(&mut b),
                    _ => b.operations.push(operation),
                }
            }
            block.operations = std::mem::take(&mut b.operations);
        }
        if main {
            self.fill_indices(graph, &mut b);
        }
        let x = global(&mut b, 0);
        let count = info(&mut b, 4);
        let vertex_oob = b.binary(Opcode::CompareGreaterOrEqualU32, x, count);
        let vertex_check = std::mem::take(&mut b.operations);
        let y = global(&mut b, 1);
        let count = info(&mut b, 1);
        let instance_oob = b.binary(Opcode::CompareGreaterOrEqualU32, y, count);
        let instance_check = std::mem::take(&mut b.operations);
        let base = b.binary(Opcode::Multiply, x, Value::Constant(self.input_vertices));
        for index in 0..self.input_vertices {
            let offset = b.binary(Opcode::Add, base, Value::Constant(index));
            let value = fetch(&mut b, Binding { set: 2, binding: 1 }, offset, 0);
            b.effect(
                Opcode::StoreMemory {
                    space: self.topology,
                    width: MemoryWidth::Word,
                },
                [Value::Constant(index), value],
            );
        }
        for counter in 0..2 {
            b.effect(
                Opcode::StoreMemory {
                    space: self.counters,
                    width: MemoryWidth::Word,
                },
                [Value::Constant(counter), Value::Constant(0)],
            );
        }
        prepend_bounds(
            graph,
            vertex_check,
            vertex_oob,
            instance_check,
            instance_oob,
            b.operations,
        );
        Ok(())
    }
    fn output_offset(&self, attribute: Attribute, component: u8) -> Result<u32, ShaderError> {
        self.output
            .iter()
            .position(|entry| *entry == (attribute, component))
            .map(|offset| offset as u32)
            .ok_or(ShaderError::UnsupportedState("geometry compute output map"))
    }
    fn primitive(&self, b: &mut IrBuilder) -> Value {
        let count = info(b, 0);
        let x = global(b, 0);
        let y = global(b, 1);
        let base = b.binary(Opcode::Multiply, y, count);
        b.binary(Opcode::Add, base, x)
    }
    fn base(&self, b: &mut IrBuilder, per_invocation: u32) -> Value {
        let primitive = self.primitive(b);
        let base = b.binary(
            Opcode::Multiply,
            primitive,
            Value::Constant(per_invocation * self.threads),
        );
        let invocation = global(b, 2);
        let offset = b.binary(
            Opcode::Multiply,
            invocation,
            Value::Constant(per_invocation),
        );
        b.binary(Opcode::Add, base, offset)
    }
    fn increment(&self, b: &mut IrBuilder, counter: u32) -> Value {
        let old = b.emit(
            Opcode::LoadMemory {
                space: self.counters,
            },
            [Value::Constant(counter)],
        );
        let next = b.binary(Opcode::Add, old, Value::Constant(1));
        b.effect(
            Opcode::StoreMemory {
                space: self.counters,
                width: MemoryWidth::Word,
            },
            [Value::Constant(counter), next],
        );
        old
    }
    fn emit_vertex(&self, b: &mut IrBuilder) {
        let count = self.increment(b, 0);
        let base = self.base(b, self.max_vertices);
        let vertex = b.binary(Opcode::Add, base, count);
        let count = self.increment(b, 1);
        let base = self.base(b, self.indices_per_invocation);
        let index = b.binary(Opcode::Add, base, count);
        b.effect(
            Opcode::StoreStorage {
                binding: self.index_binding,
                volatility: crate::ir::Volatility::Plain,
            },
            [index, vertex],
        );
        let base = b.binary(
            Opcode::Multiply,
            vertex,
            Value::Constant(self.output.len() as u32),
        );
        for offset in 0..self.output.len() as u32 {
            let destination = b.binary(Opcode::Add, base, Value::Constant(offset));
            let value = b.emit(
                Opcode::LoadMemory { space: self.data },
                [Value::Constant(offset)],
            );
            b.effect(
                Opcode::StoreStorage {
                    binding: self.output_binding,
                    volatility: crate::ir::Volatility::Plain,
                },
                [destination, value],
            );
        }
    }
    fn end_primitive(&self, b: &mut IrBuilder) {
        let count = self.increment(b, 1);
        let base = self.base(b, self.indices_per_invocation);
        let index = b.binary(Opcode::Add, base, count);
        b.effect(
            Opcode::StoreStorage {
                binding: self.index_binding,
                volatility: crate::ir::Volatility::Plain,
            },
            [index, Value::Constant(u32::MAX)],
        );
    }
    fn fill_indices(&self, graph: &mut SsaGraph, b: &mut IrBuilder) {
        const FILL_BLOCKS: usize = 3;
        let returns: Vec<_> = graph
            .graph
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(index, block)| (block.terminator == Terminator::Return).then_some(index))
            .collect();
        for index in returns.into_iter().rev() {
            for block in &mut graph.graph.blocks {
                match &mut block.terminator {
                    Terminator::Jump(target) => {
                        if *target > index {
                            *target += FILL_BLOCKS;
                        }
                    }
                    Terminator::Branch {
                        when_true,
                        when_false,
                        ..
                    } => {
                        if *when_true > index {
                            *when_true += FILL_BLOCKS;
                        }
                        if *when_false > index {
                            *when_false += FILL_BLOCKS;
                        }
                    }
                    _ => {}
                }
            }
            for phi in graph.phis.iter_mut().flatten() {
                for (predecessor, _) in &mut phi.incoming {
                    if *predecessor > index {
                        *predecessor += FILL_BLOCKS;
                    }
                }
            }
            let prefix = cfg::Block {
                operations: std::mem::take(&mut graph.graph.blocks[index].operations),
                terminator: Terminator::Jump(index + 1),
            };
            let written = b.emit(
                Opcode::LoadMemory {
                    space: self.counters,
                },
                [Value::Constant(1)],
            );
            let finished = b.binary(
                Opcode::CompareGreaterOrEqualU32,
                written,
                Value::Constant(self.indices_per_invocation),
            );
            let head = cfg::Block {
                operations: std::mem::take(&mut b.operations),
                terminator: Terminator::Branch {
                    condition: finished,
                    when_true: index + FILL_BLOCKS,
                    when_false: index + 2,
                },
            };
            self.end_primitive(b);
            let body = cfg::Block {
                operations: std::mem::take(&mut b.operations),
                terminator: Terminator::Jump(index + 1),
            };
            let end = cfg::Block {
                operations: Vec::new(),
                terminator: Terminator::Return,
            };
            graph
                .graph
                .blocks
                .splice(index..=index, [prefix, head, body, end]);
            let phis = std::mem::take(&mut graph.phis[index]);
            graph
                .phis
                .splice(index..=index, [phis, Vec::new(), Vec::new(), Vec::new()]);
        }
    }
}
fn indexed_attribute(mut operation: Operation) -> Result<Operation, ShaderError> {
    let (output, vertex, store) = match operation.opcode {
        Opcode::LoadIndexedAttribute { output, vertex } => (output, vertex, false),
        Opcode::StoreIndexedAttribute { vertex } => (true, vertex, true),
        _ => return Ok(operation),
    };
    let start = usize::from(vertex);
    if operation.sources.len() != start + 2 + usize::from(store) {
        return Err(ShaderError::UnsupportedState("indexed VTG operands"));
    }
    // The location and component come from the operand's encoded field: a constant's value,
    // an argument's index, a constant-buffer operand's packed slot and word, and zero for SSA
    // locals and undefined values.
    fn field(value: Value) -> Result<u32, ShaderError> {
        Ok(match value {
            Value::Constant(value) => value,
            Value::Local(_) | Value::Undefined => 0,
            Value::Argument(index) => u32::from(index),
            Value::ConstantBuffer { slot, word } => (u32::from(slot) << 27) | word,
            Value::Register(_) => {
                return Err(ShaderError::UnsupportedState(
                    "indexed VTG register operand",
                ));
            }
        })
    }
    let location = field(operation.sources[start])?;
    let component = field(operation.sources[start + 1])?;
    if location >= 32 || component >= 4 {
        return Err(ShaderError::UnsupportedState(
            "indexed VTG source attribute",
        ));
    }
    let attribute = Attribute::User(location as u8);
    let component = component as u8;
    operation.opcode = match (store, vertex) {
        (false, false) => Opcode::LoadAttribute {
            attribute,
            component,
            output,
        },
        (false, true) => Opcode::LoadVertexAttribute {
            attribute,
            component,
            output,
        },
        (true, false) => Opcode::StoreAttribute {
            attribute,
            component,
        },
        (true, true) => Opcode::StoreVertexAttribute {
            attribute,
            component,
        },
    };
    operation.sources = match (store, vertex) {
        (false, false) => Box::new([]),
        (false, true) => Box::new([operation.sources[0]]),
        (true, false) => Box::new([operation.sources[2]]),
        (true, true) => Box::new([operation.sources[0], operation.sources[3]]),
    };
    Ok(operation)
}

pub(super) fn global(b: &mut IrBuilder, component: u8) -> Value {
    b.emit(
        Opcode::LoadInput {
            builtin: spv::BuiltIn::GlobalInvocationId,
            component,
        },
        [],
    )
}
pub(super) fn fetch(b: &mut IrBuilder, binding: Binding, offset: Value, component: u8) -> Value {
    b.emit(
        Opcode::Texture(TextureInstruction {
            kind: TextureKind::Fetch,
            lod: TextureLod::Level,
            offset: TextureOffset::None,
            binding: TextureBinding::Resolved(binding),
            shape: Some(TextureShape {
                dimension: spv::Dim::DimBuffer,
                array: false,
                multisample: false,
                shadow: false,
            }),
            mask: 1 << component,
            format: spv::ImageFormat::Unknown,
            coherent: false,
            normalized: false,
            shader_comparison: None,
            shape_from_texture: false,
            scale_index: None,
        }),
        [offset],
    )
}
/// Blocks that `prepend_bounds` inserts before every transformed function.
const BOUNDS_BLOCKS: usize = 5;

fn prepend_bounds(
    graph: &mut SsaGraph,
    vertex: Vec<ir::Operation>,
    vertex_oob: Value,
    instance: Vec<ir::Operation>,
    instance_oob: Value,
    initialize: Vec<ir::Operation>,
) {
    for block in &mut graph.graph.blocks {
        match &mut block.terminator {
            Terminator::Jump(target) => *target += BOUNDS_BLOCKS,
            Terminator::Branch {
                when_true,
                when_false,
                ..
            } => {
                *when_true += BOUNDS_BLOCKS;
                *when_false += BOUNDS_BLOCKS;
            }
            _ => {}
        }
    }
    for phi in graph.phis.iter_mut().flatten() {
        for (incoming, _) in &mut phi.incoming {
            *incoming += BOUNDS_BLOCKS;
        }
    }
    let mut blocks = vec![
        cfg::Block {
            operations: vertex,
            terminator: Terminator::Branch {
                condition: vertex_oob,
                when_true: 1,
                when_false: 2,
            },
        },
        cfg::Block {
            operations: Vec::new(),
            terminator: Terminator::Return,
        },
        cfg::Block {
            operations: instance,
            terminator: Terminator::Branch {
                condition: instance_oob,
                when_true: 3,
                when_false: 4,
            },
        },
        cfg::Block {
            operations: Vec::new(),
            terminator: Terminator::Return,
        },
        cfg::Block {
            operations: initialize,
            terminator: Terminator::Jump(BOUNDS_BLOCKS),
        },
    ];
    blocks.append(&mut graph.graph.blocks);
    graph.graph.blocks = blocks;
    let mut phis = vec![Vec::new(); BOUNDS_BLOCKS];
    phis.append(&mut graph.phis);
    graph.phis = phis;
}
