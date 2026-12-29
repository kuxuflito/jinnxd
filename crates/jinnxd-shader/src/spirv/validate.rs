use super::*;
use crate::local_table::LocalTable;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn validate(
    functions: &[IrFunction],
    registry: &ResourceRegistry,
    local_memory_bytes: u32,
    shared_memory_bytes: u32,
    host: &HostCapabilities,
    graphics: Option<GraphicsDefinitions<'_>>,
) -> Result<(), ShaderError> {
    if functions.is_empty()
        || !functions[0].registers.inputs.is_empty()
        || !functions[0].registers.outputs.is_empty()
    {
        return Err(ShaderError::UnsupportedControl(
            "missing entry or invalid function context",
        ));
    }
    let cb: BTreeSet<_> = registry
        .constant_buffer_descriptors()
        .iter()
        .map(|d| d.slot)
        .collect();
    let storage: BTreeMap<_, _> = registry
        .storage_buffer_descriptors()
        .iter()
        .map(|d| (d.binding.binding, d.write))
        .chain(
            registry
                .generated_resources()
                .iter()
                .filter(|resource| {
                    matches!(
                        resource.role,
                        GeneratedResourceRole::TransformFeedback(_)
                            | GeneratedResourceRole::VertexOutput
                            | GeneratedResourceRole::GeometryVertexOutput
                            | GeneratedResourceRole::GeometryIndexOutput
                    )
                })
                .map(|resource| (resource.binding.binding, resource.write)),
        )
        .collect();
    let mut declarations = BTreeSet::new();
    for descriptor in registry.generated_resources().iter().filter(|resource| {
        matches!(
            resource.role,
            GeneratedResourceRole::VertexInfo
                | GeneratedResourceRole::TransformFeedback(_)
                | GeneratedResourceRole::VertexOutput
                | GeneratedResourceRole::GeometryVertexOutput
                | GeneratedResourceRole::GeometryIndexOutput
        )
    }) {
        if !declarations.insert((descriptor.binding.set, descriptor.binding.binding)) {
            return Err(ShaderError::UnsupportedControl(
                "overlapping generated resource bindings",
            ));
        }
    }
    // The block form reaches buffers and the support bytes through addresses, so they take no
    // binding.
    let buffer_bindings = registry.buffers() == crate::blocks::StageBuffers::Descriptors;
    for d in registry
        .constant_buffer_descriptors()
        .iter()
        .chain(registry.storage_buffer_descriptors())
        .filter(|_| buffer_bindings)
    {
        if !declarations.insert((d.binding.set, d.binding.binding)) {
            return Err(ShaderError::UnsupportedControl(
                "overlapping resource bindings",
            ));
        }
    }
    for (image, descriptor) in registry
        .texture_declarations(true)
        .into_iter()
        .map(|d| (false, d))
        .chain(
            registry
                .image_descriptors(true)
                .into_iter()
                .map(|d| (true, d)),
        )
    {
        let shape = descriptor.shape;
        let handle = descriptor.key.handle as u32;
        let indexed_key = handle == 0
            || handle == TextureKey::POOL_INDEXED.handle as u32
            || (!descriptor.separate && handle >> 28 == 1 && handle & 0x3fff == 0);
        if shape.is_some_and(|shape| !supported_shape(shape, image))
            || (shape.is_none() && (image || descriptor.separate || descriptor.array_length < 2))
            || descriptor.array_length == 0
            || (descriptor.separate
                && (image
                    || descriptor.array_length < 2
                    || shape.is_some_and(|shape| shape.dimension == spv::Dim::DimBuffer)))
            || (descriptor.array_length > 1
                && (descriptor.key.constant_buffer_slot < 0 || !indexed_key))
        {
            return Err(ShaderError::UnsupportedState(
                "texture descriptor dimensions or indexing",
            ));
        }
        if descriptor.array_length > 1 && !host.shader_non_uniform_indexing {
            return Err(ShaderError::UnsupportedState(
                "indexed texture nonuniform capability",
            ));
        }
        if !declarations.insert((descriptor.binding.set, descriptor.binding.binding)) {
            return Err(ShaderError::UnsupportedControl(
                "overlapping resource bindings",
            ));
        }
        if matches!(
            descriptor.format,
            spv::ImageFormat::R64ui | spv::ImageFormat::R64i
        ) {
            return Err(ShaderError::UnsupportedState("64-bit image format"));
        }
        if descriptor.format == spv::ImageFormat::Unknown
            && descriptor.usage.image_load
            && !host.image_load_formatted
        {
            return Err(ShaderError::UnsupportedState(
                "unformatted image load capability conversion",
            ));
        }
    }
    if buffer_bindings
        && texture::uses_support(functions.iter().map(|function| &function.graph))
        && !declarations.insert((0, 0))
    {
        return Err(ShaderError::UnsupportedControl(
            "overlapping support-buffer binding",
        ));
    }
    let mut calls = vec![Vec::new(); functions.len()];
    for (function, ir_function) in functions.iter().enumerate() {
        let graph = &ir_function.graph;
        let invalid = |block, reason| ShaderError::InvalidSsa {
            function,
            block,
            reason,
        };
        // A function returns its scalar or its output arguments, not both.
        if ir_function.returns_value && !ir_function.registers.outputs.is_empty() {
            return Err(ShaderError::UnsupportedControl(
                "scalar function with output arguments",
            ));
        }
        let order = graph.graph.order().map_err(ShaderError::Graph)?;
        if graph.phis.len() != graph.graph.blocks.len() || !graph.phis[0].is_empty() {
            return Err(invalid(0, "phi block count or entry phi"));
        }
        let dominance = cfg::dominance(&order);
        let mut definitions = LocalTable::for_graph(graph);
        for (block, body) in graph.graph.blocks.iter().enumerate() {
            for phi in &graph.phis[block] {
                if definitions.insert(phi.destination, (block, None)).is_some() {
                    return Err(invalid(block, "duplicate local definition"));
                }
                let predecessors: BTreeSet<_> = phi.incoming.iter().map(|(p, _)| *p).collect();
                if predecessors.len() != phi.incoming.len()
                    || predecessors != order.predecessors[block].iter().copied().collect()
                {
                    return Err(invalid(block, "phi inputs do not match predecessor edges"));
                }
            }
            for (index, operation) in body.operations.iter().enumerate() {
                if matches!(
                    operation.opcode,
                    Opcode::DerivativeX
                        | Opcode::DerivativeY
                        | Opcode::DerivativeXCoarse
                        | Opcode::DerivativeYCoarse
                ) && graphics.is_none_or(|definitions| definitions.stage() != Stage::Fragment)
                {
                    return Err(ShaderError::UnsupportedState("nonfragment derivative"));
                }
                for &destination in &operation.destinations {
                    match destination {
                        Value::Local(local) => {
                            if definitions.insert(local, (block, Some(index))).is_some() {
                                return Err(invalid(block, "duplicate local definition"));
                            }
                        }
                        Value::Argument(argument)
                            if matches!(operation.opcode, Opcode::Copy)
                                && usize::from(argument)
                                    >= functions[function].registers.inputs.len()
                                && usize::from(argument)
                                    < functions[function].registers.inputs.len()
                                        + functions[function].registers.outputs.len() => {}
                        _ => return Err(invalid(block, "unresolved or invalid destination")),
                    }
                }
            }
        }
        let use_value = |value: Value, block: usize, index: usize| -> Result<(), ShaderError> {
            match value {
                Value::Local(local) => {
                    let (definition, position) = definitions
                        .get(local)
                        .ok_or_else(|| invalid(block, "undefined local identity"))?;
                    if definition == block {
                        if position.is_some_and(|p| p >= index) {
                            return Err(invalid(block, "local used before definition"));
                        }
                    } else {
                        let mut current = block;
                        while current != definition && current != 0 {
                            current = dominance.immediate[current];
                        }
                        if current != definition {
                            return Err(invalid(block, "local definition does not dominate use"));
                        }
                    }
                }
                Value::Register(_) => return Err(invalid(block, "logical register survives SSA")),
                Value::Argument(argument)
                    if usize::from(argument) >= functions[function].registers.inputs.len() =>
                {
                    return Err(invalid(block, "invalid input argument"));
                }
                // Source operands pack five slot bits and 27 word-offset bits.
                Value::ConstantBuffer { slot, word }
                    if !cb.contains(&slot) || word > 0x07ff_ffff =>
                {
                    return Err(invalid(block, "undeclared or out-of-range constant buffer"));
                }
                _ => {}
            }
            Ok(())
        };
        for (block, body) in graph.graph.blocks.iter().enumerate() {
            for phi in &graph.phis[block] {
                for &(predecessor, value) in &phi.incoming {
                    use_value(
                        value,
                        predecessor,
                        graph.graph.blocks[predecessor].operations.len(),
                    )?;
                }
            }
            for (index, operation) in body.operations.iter().enumerate() {
                if !supported_memory_tuple(operation.opcode) {
                    return Err(ShaderError::Unsupported {
                        function,
                        block,
                        opcode: operation.opcode,
                    });
                }
                let arity = match operation.opcode {
                    Opcode::Comment => (0, 0),
                    Opcode::Texture(texture) => {
                        use crate::ir::{
                            ImageAtomicOperation, TextureBinding, TextureKind, TextureLod,
                            TextureOffset,
                        };
                        let (binding, indexed) = match texture.binding {
                            TextureBinding::Resolved(binding) => (binding, false),
                            TextureBinding::Indexed(binding) => (binding, true),
                            TextureBinding::SeparateIndexed { texture, .. } => (texture, true),
                            _ => return Err(invalid(block, "unresolved texture resource")),
                        };
                        let images = matches!(
                            texture.kind,
                            TextureKind::Load | TextureKind::Store | TextureKind::Atomic(_)
                        );
                        let descriptors = if images {
                            registry.image_descriptors(true)
                        } else {
                            registry.texture_declarations(true)
                        };
                        let descriptor = descriptors
                            .into_iter()
                            .find(|descriptor| descriptor.binding == binding)
                            .ok_or_else(|| invalid(block, "undeclared texture resource"))?;
                        let separate = if let TextureBinding::SeparateIndexed { sampler, .. } =
                            texture.binding
                        {
                            if images
                                || !descriptor.separate
                                || !host.separate_samplers
                                || !registry.texture_declarations(true).iter().any(|d| {
                                    d.binding == sampler
                                        && d.shape.is_none()
                                        && !d.separate
                                        && d.array_length > 1
                                })
                            {
                                return Err(invalid(
                                    block,
                                    "separate texture and sampler resources",
                                ));
                            }
                            true
                        } else {
                            false
                        };
                        if descriptor.separate != separate {
                            return Err(invalid(block, "separate texture source"));
                        }
                        if indexed != (descriptor.array_length > 1)
                            || (indexed && (!texture.normalized || texture.scale_index.is_some()))
                        {
                            return Err(invalid(block, "texture descriptor array source"));
                        }
                        if indexed && matches!(texture.kind, TextureKind::Atomic(_)) {
                            return Err(ShaderError::UnsupportedState(
                                "indexed image atomic source pointer",
                            ));
                        }
                        let query = matches!(
                            texture.kind,
                            TextureKind::QuerySize
                                | TextureKind::QueryLevels
                                | TextureKind::QuerySamples
                        );
                        if texture.mask & !15 != 0
                            || texture.declared_shape() != descriptor.shape
                            || texture.format != descriptor.format
                            || (texture.coherent && !descriptor.usage.coherent)
                        {
                            return Err(invalid(block, "texture operation descriptor mismatch"));
                        }
                        let count = operation.destinations.len();
                        let shape = texture
                            .declared_shape()
                            .ok_or_else(|| invalid(block, "missing texture instruction shape"))?;
                        if query && !supported_shape(shape, false) {
                            return Err(invalid(block, "texture query instruction shape"));
                        }
                        if (texture.lod != TextureLod::Level && texture.kind != TextureKind::Sample)
                            || (texture.offset != TextureOffset::None
                                && (!matches!(
                                    texture.kind,
                                    TextureKind::Sample
                                        | TextureKind::Fetch
                                        | TextureKind::Gather { .. }
                                ) || matches!(
                                    shape.dimension,
                                    spv::Dim::DimBuffer | spv::Dim::DimCube
                                ) || shape.multisample))
                            || (matches!(texture.offset, TextureOffset::ConstantFour(_))
                                && (!matches!(texture.kind, TextureKind::Gather { .. })
                                    || shape.dimension != spv::Dim::Dim2D))
                            || (matches!(texture.offset, TextureOffset::ConstantFour(_))
                                && !host.texture_gather_offsets)
                        {
                            return Err(invalid(block, "texture gradient or offset form"));
                        }
                        let spatial = shape.dimensions().map_err(ShaderError::Resource)? as usize;
                        let range = if matches!(texture.kind, TextureKind::Gather { .. }) {
                            host.texture_gather_offset_range
                        } else {
                            [-8, 7]
                        };
                        if range[0] > range[1] {
                            return Err(invalid(block, "texture gather offset limits"));
                        }
                        let legal_offset = |value: &i32| (range[0]..=range[1]).contains(value);
                        if let TextureOffset::Constant(offset) = texture.offset
                            && (!offset[..spatial].iter().all(legal_offset)
                                || offset[spatial..].iter().any(|&n| n != 0))
                        {
                            return Err(invalid(block, "texture constant offset range"));
                        }
                        if let TextureOffset::ConstantFour(offsets) = texture.offset
                            && !offsets.iter().flatten().all(legal_offset)
                        {
                            return Err(invalid(block, "texture constant offset range"));
                        }
                        if (texture.kind == TextureKind::Fetch
                            && (shape.dimension == spv::Dim::DimCube || shape.shadow))
                            || (texture.kind == TextureKind::Sample
                                && (shape.multisample || shape.dimension == spv::Dim::DimBuffer))
                            || (matches!(texture.kind, TextureKind::Gather { .. })
                                && (!matches!(
                                    shape.dimension,
                                    spv::Dim::Dim2D | spv::Dim::DimCube
                                ) || shape.multisample))
                            || (texture.kind == TextureKind::QueryLod
                                && (shape.multisample || shape.dimension == spv::Dim::DimBuffer))
                            || (texture.kind == TextureKind::QueryLevels
                                && (shape.multisample || shape.dimension == spv::Dim::DimBuffer))
                            || (texture.kind == TextureKind::QuerySamples && !shape.multisample)
                        {
                            return Err(invalid(block, "texture operation shape"));
                        }
                        if let TextureKind::Gather { component } = texture.kind
                            && (component.is_none() != texture.has_comparison_reference()
                                || component.is_some_and(|c| c > 3))
                        {
                            return Err(invalid(block, "texture gather component"));
                        }
                        if texture.kind == TextureKind::QueryLod
                            && graphics
                                .is_none_or(|definitions| definitions.stage() != Stage::Fragment)
                        {
                            return Err(ShaderError::UnsupportedState(
                                "nonfragment texture LOD query",
                            ));
                        }
                        let coordinates =
                            shape.coordinate_count().map_err(ShaderError::Resource)?;
                        let query_mask = match texture.kind {
                            TextureKind::QuerySize => {
                                Some((1 << shape.size_count().map_err(ShaderError::Resource)?) - 1)
                            }
                            TextureKind::QueryLevels | TextureKind::QuerySamples => Some(1),
                            TextureKind::QueryLod => Some(3),
                            _ => None,
                        };
                        if query_mask.is_some_and(|mask| {
                            texture.mask == 0
                                || texture.mask & !mask != 0
                                || count != texture.mask.count_ones() as usize
                        }) {
                            return Err(invalid(block, "texture query mask or destination count"));
                        }
                        let unnormalized = matches!(
                            texture.kind,
                            TextureKind::Sample | TextureKind::Gather { .. }
                        ) && !texture.normalized;
                        // Coordinate scaling, size unscale and normalization belong to the texture
                        // pass (`texture::transform`).
                        // QuerySize(None) is its raw-size query for bias/offset math.
                        let shader_sample_offset = texture.has_shader_sample_offset();
                        if unnormalized
                            || (!shader_sample_offset
                                && matches!(
                                    texture.offset,
                                    TextureOffset::Single | TextureOffset::Four
                                ))
                            || texture.scale_index.is_some()
                        {
                            return Err(invalid(block, "texture pass precondition"));
                        }
                        let arity = match texture.kind {
                            TextureKind::Sample => (
                                coordinates
                                    + if shader_sample_offset { spatial } else { 0 }
                                    + usize::from(texture.has_comparison_reference())
                                    + match texture.lod {
                                        TextureLod::Grad => 2 * spatial,
                                        TextureLod::Implicit => 0,
                                        _ => 1,
                                    },
                                count,
                            ),
                            TextureKind::Gather { .. } => (
                                coordinates + usize::from(texture.has_comparison_reference()),
                                count,
                            ),
                            TextureKind::QueryLod => {
                                let prefix = usize::from(indexed) + usize::from(separate);
                                let query_coordinates =
                                    if operation.sources.len() == prefix + spatial {
                                        spatial
                                    } else {
                                        coordinates
                                    };
                                (query_coordinates, count)
                            }
                            TextureKind::Fetch => (
                                coordinates + usize::from(shape.dimension != spv::Dim::DimBuffer),
                                count,
                            ),
                            TextureKind::QuerySize
                            | TextureKind::QueryLevels
                            | TextureKind::QuerySamples => (1, count),
                            TextureKind::Load if descriptor.usage.image_load => {
                                (coordinates, count)
                            }
                            TextureKind::Store if descriptor.usage.image_store => {
                                (coordinates + texture.mask.count_ones() as usize, 0)
                            }
                            TextureKind::Atomic(atomic)
                                if descriptor.usage.image_atomic
                                    && descriptor.usage.image_store =>
                            {
                                if !matches!(
                                    texture.format,
                                    spv::ImageFormat::R32i | spv::ImageFormat::R32ui
                                ) || count > 1
                                {
                                    return Err(ShaderError::UnsupportedState(
                                        "image atomic format",
                                    ));
                                }
                                (
                                    if atomic == ImageAtomicOperation::CompareExchange {
                                        coordinates + 2
                                    } else {
                                        coordinates + 1
                                    },
                                    count,
                                )
                            }
                            _ => return Err(invalid(block, "texture access requirements")),
                        };
                        let arity = (
                            arity.0 + usize::from(indexed) + usize::from(separate),
                            arity.1,
                        );
                        if count > texture.mask.count_ones() as usize {
                            return Err(invalid(block, "texture destination count"));
                        }
                        if texture.scale_index.is_some_and(|index| index >= 72) {
                            return Err(invalid(block, "texture scale index"));
                        }
                        arity
                    }
                    Opcode::Ballot { component } if component > 3 => {
                        return Err(invalid(block, "subgroup ballot component"));
                    }
                    Opcode::Call(callee) => {
                        let callee = callee as usize;
                        if callee == 0 || callee >= functions.len() {
                            return Err(invalid(block, "invalid ordinary call target"));
                        }
                        calls[function].push(callee);
                        (
                            functions[callee].registers.inputs.len(),
                            functions[callee].registers.outputs.len()
                                + usize::from(functions[callee].returns_value),
                        )
                    }
                    Opcode::LoadConstantBuffer { slot } => {
                        if !cb.contains(&slot) {
                            return Err(invalid(block, "undeclared constant buffer"));
                        }
                        (1, 1)
                    }
                    Opcode::LoadSupport => (1, 1),
                    Opcode::LoadPushed(_) => {
                        if registry.buffers() == crate::blocks::StageBuffers::Descriptors {
                            return Err(invalid(block, "pushed value outside the block form"));
                        }
                        (0, 1)
                    }
                    Opcode::LoadProgramInfo => {
                        if !registry
                            .generated_resources()
                            .iter()
                            .any(|resource| resource.role == GeneratedResourceRole::VertexInfo)
                        {
                            return Err(invalid(block, "undeclared vertex information"));
                        }
                        (1, 1)
                    }
                    Opcode::LoadStorage { binding, .. } => {
                        if !storage.contains_key(&binding) {
                            return Err(invalid(block, "undeclared storage buffer"));
                        }
                        (1, 1)
                    }
                    Opcode::StoreStorage { binding, .. } => {
                        if storage.get(&binding) != Some(&true) {
                            return Err(invalid(block, "undeclared storage buffer"));
                        }
                        (2, 0)
                    }
                    Opcode::AtomicStorage { binding, .. } => {
                        if storage.get(&binding) != Some(&true) {
                            return Err(invalid(block, "undeclared storage buffer"));
                        }
                        (2, 1)
                    }
                    Opcode::CompareExchangeStorage { binding, .. } => {
                        if storage.get(&binding) != Some(&true) {
                            return Err(invalid(block, "undeclared storage buffer"));
                        }
                        (3, 1)
                    }
                    Opcode::LoadAddress { .. }
                    | Opcode::StoreAddress { .. }
                    | Opcode::AtomicAddress { .. }
                    | Opcode::CompareExchangeAddress => {
                        if !host.device_addresses {
                            return Err(ShaderError::Unsupported {
                                function,
                                block,
                                opcode: operation.opcode,
                            });
                        }
                        match operation.opcode {
                            Opcode::LoadAddress { words, .. } => {
                                if !matches!(words, 1 | 2 | 4) {
                                    return Err(invalid(block, "address access width"));
                                }
                                (2, usize::from(words))
                            }
                            Opcode::StoreAddress { words, .. } => {
                                if !matches!(words, 1 | 2 | 4) {
                                    return Err(invalid(block, "address access width"));
                                }
                                (2 + usize::from(words), 0)
                            }
                            Opcode::AtomicAddress { .. } => (3, 1),
                            _ => (4, 1),
                        }
                    }
                    Opcode::CompareExchangeMemory { space, .. }
                    | Opcode::LoadMemory { space }
                    | Opcode::StoreMemory { space, .. }
                    | Opcode::AtomicMemory { space, .. } => {
                        let allocated = match space {
                            ir::MemorySpace::Local(id) => {
                                if registry.local_memories().is_empty() {
                                    id == 0 && local_memory_bytes != 0
                                } else {
                                    registry
                                        .local_memories()
                                        .iter()
                                        .any(|memory| memory.id == id && memory.words != 0)
                                }
                            }
                            ir::MemorySpace::Shared => shared_memory_bytes != 0,
                            ir::MemorySpace::TaskPayload => graphics.is_some_and(|definitions| {
                                matches!(definitions.stage(), Stage::Task | Stage::Mesh)
                            }),
                            ir::MemorySpace::MeshAttributes
                            | ir::MemorySpace::MeshMap
                            | ir::MemorySpace::MeshPrimitiveCount => graphics
                                .is_some_and(|definitions| definitions.stage() == Stage::Mesh),
                            ir::MemorySpace::FragmentExchange => graphics.is_none(),
                        };
                        if !allocated {
                            return Err(invalid(block, "memory instruction has no allocation"));
                        }
                        if matches!(
                            operation.opcode,
                            Opcode::AtomicMemory {
                                space: ir::MemorySpace::Local(_),
                                ..
                            }
                        ) {
                            return Err(ShaderError::Unsupported {
                                function,
                                block,
                                opcode: operation.opcode,
                            });
                        }
                        match operation.opcode {
                            Opcode::LoadMemory { .. } => (1, 1),
                            Opcode::StoreMemory { .. } => (2, 0),
                            Opcode::CompareExchangeMemory { .. } => (3, 1),
                            _ => (2, 1),
                        }
                    }
                    Opcode::InterlockBegin | Opcode::InterlockEnd => {
                        if host.fragment_shader_interlock
                            && (function != 0
                                || graphics.is_none_or(|definitions| {
                                    definitions.stage() != Stage::Fragment
                                }))
                        {
                            return Err(ShaderError::UnsupportedControl(
                                "fragment interlock requires the fragment entry function",
                            ));
                        }
                        (0, 0)
                    }
                    Opcode::Synchronize {
                        execution_scope, ..
                    } => {
                        if execution_scope.is_some()
                            && graphics.is_some_and(|definitions| {
                                definitions.stage() == Stage::TessellationControl
                            })
                        {
                            return Err(ShaderError::UnsupportedControl(
                                "tessellation control barrier uses unsupported workgroup memory scope",
                            ));
                        }
                        if execution_scope.is_some()
                            && graphics.is_some_and(|definitions| {
                                !matches!(definitions.stage(), Stage::Task | Stage::Mesh)
                            })
                        {
                            return Err(ShaderError::UnsupportedControl(
                                "workgroup control barrier requires compute stage",
                            ));
                        }
                        (0, 0)
                    }
                    Opcode::LoadInput { builtin, component } => {
                        if !interfaces::valid_attribute(
                            Attribute::BuiltIn(builtin),
                            component,
                            false,
                            graphics,
                        ) {
                            return Err(ShaderError::Unsupported {
                                function,
                                block,
                                opcode: operation.opcode,
                            });
                        }
                        (0, 1)
                    }
                    Opcode::LoadIndexedAttribute { output, vertex } => {
                        if !interfaces::valid_indexed_attribute(output, vertex, graphics) {
                            return Err(ShaderError::Unsupported {
                                function,
                                block,
                                opcode: operation.opcode,
                            });
                        }
                        (2 + usize::from(vertex), 1)
                    }
                    Opcode::StoreIndexedAttribute { vertex } => {
                        if !interfaces::valid_indexed_attribute(true, vertex, graphics) {
                            return Err(ShaderError::Unsupported {
                                function,
                                block,
                                opcode: operation.opcode,
                            });
                        }
                        (3 + usize::from(vertex), 0)
                    }
                    Opcode::LoadAttribute {
                        attribute,
                        component,
                        output,
                    }
                    | Opcode::LoadVertexAttribute {
                        attribute,
                        component,
                        output,
                    } => {
                        let indexed =
                            matches!(operation.opcode, Opcode::LoadVertexAttribute { .. });
                        if graphics.is_none()
                            || !interfaces::valid_attribute(attribute, component, output, graphics)
                            || graphics.is_some_and(|definitions| {
                                interfaces::per_vertex(attribute, output, definitions.stage())
                                    != indexed
                            })
                        {
                            return Err(ShaderError::Unsupported {
                                function,
                                block,
                                opcode: operation.opcode,
                            });
                        }
                        (usize::from(indexed), 1)
                    }
                    Opcode::StoreAttribute {
                        attribute,
                        component,
                    }
                    | Opcode::StoreVertexAttribute {
                        attribute,
                        component,
                    } => {
                        let indexed =
                            matches!(operation.opcode, Opcode::StoreVertexAttribute { .. });
                        if graphics.is_none()
                            || !interfaces::valid_attribute(attribute, component, true, graphics)
                            || graphics.is_some_and(|definitions| {
                                interfaces::per_vertex(attribute, true, definitions.stage())
                                    != indexed
                            })
                        {
                            return Err(ShaderError::Unsupported {
                                function,
                                block,
                                opcode: operation.opcode,
                            });
                        }
                        (1 + usize::from(indexed), 0)
                    }
                    Opcode::StoreMeshOutput { .. } => {
                        if graphics.is_none_or(|definitions| definitions.stage() != Stage::Mesh) {
                            return Err(ShaderError::Unsupported {
                                function,
                                block,
                                opcode: operation.opcode,
                            });
                        }
                        (2, 0)
                    }
                    Opcode::EmitVertex | Opcode::EndPrimitive => {
                        if graphics.is_none_or(|definitions| definitions.stage() != Stage::Geometry)
                        {
                            return Err(ShaderError::Unsupported {
                                function,
                                block,
                                opcode: operation.opcode,
                            });
                        }
                        (0, 0)
                    }
                    opcode => double::signature(opcode)
                        .map(|(sources, _, _)| (sources, 1))
                        .or_else(|| scalar::arity(opcode))
                        .ok_or(ShaderError::Unsupported {
                            function,
                            block,
                            opcode,
                        })?,
                };
                if (operation.sources.len(), operation.destinations.len()) != arity {
                    return Err(invalid(block, "operation arity"));
                }
                for &source in &operation.sources {
                    use_value(source, block, index)?;
                }
            }
            match body.terminator {
                Terminator::Branch { condition, .. } => {
                    use_value(condition, block, body.operations.len())?
                }
                Terminator::ReturnValue(_) if !functions[function].returns_value => {
                    return Err(ShaderError::UnsupportedControl(
                        "scalar return requires a scalar function signature",
                    ));
                }
                Terminator::ReturnValue(value) => {
                    use_value(value, block, body.operations.len())?;
                }
                Terminator::Return if functions[function].returns_value => {
                    return Err(ShaderError::UnsupportedControl(
                        "scalar function requires a return value",
                    ));
                }
                Terminator::Discard
                    if graphics
                        .is_none_or(|definitions| definitions.stage() != Stage::Fragment) =>
                {
                    return Err(ShaderError::UnsupportedControl("compute discard"));
                }
                _ => {}
            }
        }
    }
    // Callee-first order provides bounded call summaries and rejects recursion
    // without using the host stack for guest call depth.
    let mut state = vec![0u8; functions.len()];
    for entry in 0..functions.len() {
        if state[entry] != 0 {
            continue;
        }
        state[entry] = 1;
        let mut pending = vec![(entry, 0)];
        while let Some((function, index)) = pending.pop() {
            if let Some(&callee) = calls[function].get(index) {
                pending.push((function, index + 1));
                match state[callee] {
                    1 => {
                        return Err(ShaderError::UnsupportedControl(
                            "recursive shader functions",
                        ));
                    }
                    0 => {
                        state[callee] = 1;
                        pending.push((callee, 0));
                    }
                    _ => {}
                }
            } else {
                state[function] = 2;
            }
        }
    }
    Ok(())
}

fn supported_shape(shape: TextureShape, image: bool) -> bool {
    if shape.dimension == spv::Dim::DimBuffer {
        return !shape.array && !shape.multisample && !shape.shadow;
    }
    matches!(
        shape.dimension,
        spv::Dim::Dim1D | spv::Dim::Dim2D | spv::Dim::Dim3D | spv::Dim::DimCube
    ) && !(shape.dimension == spv::Dim::Dim3D && (shape.array || shape.shadow))
        && !(shape.multisample
            && (shape.dimension != spv::Dim::Dim2D || shape.shadow || shape.array))
        && !(image
            && (!matches!(shape.dimension, spv::Dim::Dim2D | spv::Dim::Dim3D)
                || shape.shadow
                || shape.multisample))
}

// The backend admits the synchronization forms lowering produces and
// validated relaxed word atomics. Arbitrary typed-IR scopes/orders are a
// separate backend boundary, not inferred from Vulkan capabilities.
fn supported_memory_tuple(opcode: Opcode) -> bool {
    use spv::{MemorySemantics as M, Scope};
    match opcode {
        Opcode::StoreMemory { width, .. } => width == ir::MemoryWidth::Word,
        Opcode::CompareExchangeMemory {
            scope, semantics, ..
        }
        | Opcode::CompareExchangeStorage {
            scope, semantics, ..
        }
        | Opcode::AtomicStorage {
            scope, semantics, ..
        }
        | Opcode::AtomicMemory {
            scope, semantics, ..
        } => matches!(scope, Scope::Device | Scope::Workgroup) && semantics.is_empty(),
        Opcode::Synchronize {
            execution_scope: Some(scope),
            memory_scope,
            semantics,
        } => match scope {
            Scope::Workgroup => {
                memory_scope == Scope::Workgroup
                    && semantics.difference(M::UNIFORM_MEMORY)
                        == (M::ACQUIRE_RELEASE | M::WORKGROUP_MEMORY)
            }
            Scope::Subgroup => {
                memory_scope == Scope::Subgroup
                    && semantics == (M::ACQUIRE_RELEASE | M::WORKGROUP_MEMORY)
            }
            _ => false,
        },
        Opcode::Synchronize {
            execution_scope: None,
            memory_scope,
            semantics,
        } => {
            matches!(memory_scope, Scope::Device | Scope::Workgroup)
                && semantics
                    == (M::ACQUIRE_RELEASE
                        | M::IMAGE_MEMORY
                        | M::ATOMIC_COUNTER_MEMORY
                        | M::WORKGROUP_MEMORY
                        | M::UNIFORM_MEMORY)
        }
        _ => true,
    }
}
