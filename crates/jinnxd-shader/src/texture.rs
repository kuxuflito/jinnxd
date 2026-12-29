use super::ir::{
    Opcode, Operation, TextureBinding, TextureInstruction, TextureKind, TextureOffset, Value,
};
use super::spirv::ShaderError;
use super::*;
use std::collections::BTreeMap;

mod pool_index;

/// A texture key's handle: the handle kind in its top bits, and the constant buffer words of
/// the texture and sampler handles in two word-index fields.
const HANDLE_KIND_SHIFT: u32 = 28;
const HANDLE_SAMPLER_SHIFT: u32 = 14;
const HANDLE_WORD_MASK: u32 = 0x3fff;
/// A texture handle: the texture pool index in its low bits, the sampler pool index above.
const TEXTURE_ID_MASK: u32 = 0xfffff;
const SAMPLER_ID_SHIFT: u32 = 20;
/// The texture pool indices a handle's texture field names.
pub(crate) const TEXTURE_POOL_INDICES: u32 = TEXTURE_ID_MASK + 1;
/// The sampler pool indices a handle's sampler field names.
pub(crate) const SAMPLER_POOL_INDICES: u32 = 1 << (u32::BITS - SAMPLER_ID_SHIFT);

/// Direct descriptors are allocated during raw emission, before SSA transformations.
pub(super) fn reserve_direct(
    mut texture: TextureInstruction,
    registry: &mut ResourceRegistry,
    allocator: &mut BindingAllocator,
    capture: &dyn super::queries::ResourceQueries,
    host: &HostCapabilities,
    pool_handles: Option<u8>,
) -> Result<(), ShaderError> {
    let TextureBinding::Guest(key) = texture.binding else {
        return Ok(());
    };
    // `resolve` gives a query without a shape the one the program states for its texture.
    if pool_handles.is_some() && (pool_indexed(&texture, host) || lacks_shape(&texture)) {
        return Ok(());
    }
    let state = capture.texture(key).map_err(ShaderError::Capture)?;
    texture.shape = Some(texture.shape.unwrap_or(state.shape()));
    specialize_comparison(&mut texture, capture, key)?;
    registry
        .texture(
            capture,
            allocator,
            TextureRequest {
                key,
                operation: scalar_texture_operation(texture),
                shape: texture.declared_shape(),
                format: image_format(texture, key, state, host, &mut Vec::new()),
                array_length: 1,
                separate: false,
                integer_coordinates: texture.kind == TextureKind::Fetch,
                queries_coordinate_normalization: matches!(
                    texture.kind,
                    TextureKind::Sample | TextureKind::Gather { .. }
                ),
                coherent: texture.coherent,
                comparison: false,
            },
        )
        .map_err(ShaderError::Resource)?;
    Ok(())
}

fn image_format(
    texture: TextureInstruction,
    key: TextureKey,
    state: TextureState,
    host: &HostCapabilities,
    warnings: &mut Vec<String>,
) -> rspirv::spirv::ImageFormat {
    use rspirv::spirv::ImageFormat;
    if texture.format != ImageFormat::Unknown
        || !matches!(
            texture.kind,
            TextureKind::Load | TextureKind::Store | TextureKind::Atomic(_)
        )
    {
        return texture.format;
    }
    if matches!(texture.kind, TextureKind::Atomic(_)) {
        if matches!(state.format, ImageFormat::R32i | ImageFormat::R32ui) {
            state.format
        } else {
            warnings.push(format!(
                "Unsupported format for texture {}: {}.",
                key.handle,
                texture_format_name(state.format)
            ));
            ImageFormat::R32i
        }
    } else if host.image_load_formatted {
        ImageFormat::Unknown
    } else if state.format == ImageFormat::Unknown {
        warnings.push(format!("Unknown format for texture {}.", key.handle));
        ImageFormat::Rgba8
    } else {
        state.format
    }
}

/// The texture format name of a SPIR-V image format, as format warnings print it.
fn texture_format_name(format: rspirv::spirv::ImageFormat) -> &'static str {
    use rspirv::spirv::ImageFormat as F;
    match format {
        F::R8 => "R8Unorm",
        F::R8Snorm => "R8Snorm",
        F::R8ui => "R8Uint",
        F::R8i => "R8Sint",
        F::R16f => "R16Float",
        F::R16 => "R16Unorm",
        F::R16Snorm => "R16Snorm",
        F::R16ui => "R16Uint",
        F::R16i => "R16Sint",
        F::R32f => "R32Float",
        F::R32ui => "R32Uint",
        F::R32i => "R32Sint",
        F::Rg8 => "R8G8Unorm",
        F::Rg8Snorm => "R8G8Snorm",
        F::Rg8ui => "R8G8Uint",
        F::Rg8i => "R8G8Sint",
        F::Rg16f => "R16G16Float",
        F::Rg16 => "R16G16Unorm",
        F::Rg16Snorm => "R16G16Snorm",
        F::Rg16ui => "R16G16Uint",
        F::Rg16i => "R16G16Sint",
        F::Rg32f => "R32G32Float",
        F::Rg32ui => "R32G32Uint",
        F::Rg32i => "R32G32Sint",
        F::Rgba8 => "R8G8B8A8Unorm",
        F::Rgba8Snorm => "R8G8B8A8Snorm",
        F::Rgba8ui => "R8G8B8A8Uint",
        F::Rgba8i => "R8G8B8A8Sint",
        F::Rgba16f => "R16G16B16A16Float",
        F::Rgba16 => "R16G16B16A16Unorm",
        F::Rgba16Snorm => "R16G16B16A16Snorm",
        F::Rgba16ui => "R16G16B16A16Uint",
        F::Rgba16i => "R16G16B16A16Sint",
        F::Rgba32f => "R32G32B32A32Float",
        F::Rgba32ui => "R32G32B32A32Uint",
        F::Rgba32i => "R32G32B32A32Sint",
        F::Rgb10A2 => "R10G10B10A2Unorm",
        F::Rgb10a2ui => "R10G10B10A2Uint",
        F::R11fG11fB10f => "R11G11B10Float",
        _ => "Unknown",
    }
}

fn fresh_local(next_local: &mut u32) -> Result<Value, ShaderError> {
    let destination = Value::Local(*next_local);
    *next_local = next_local
        .checked_add(1)
        .ok_or(ShaderError::Limit("texture SSA locals"))?;
    Ok(destination)
}

fn emit(
    operations: &mut Vec<Operation>,
    next_local: &mut u32,
    opcode: Opcode,
    sources: Vec<Value>,
) -> Result<Value, ShaderError> {
    let destination = fresh_local(next_local)?;
    operations.push(Operation {
        opcode,
        destinations: vec![destination].into(),
        sources: sources.into(),
    });
    Ok(destination)
}

pub(super) fn resolve(
    graph: &mut ssa::SsaGraph,
    registry: &mut ResourceRegistry,
    allocator: &mut BindingAllocator,
    capture: &dyn super::queries::ResourceQueries,
    host: &HostCapabilities,
    pool_handles: Option<u8>,
    declared: &DeclaredShapes,
) -> Result<Vec<String>, ShaderError> {
    let mut warnings = Vec::new();
    let mut next_local = graph
        .next_local()
        .ok_or(ShaderError::Limit("texture SSA locals"))?;
    if !graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|operation| matches!(operation.opcode, Opcode::Texture(_)))
    {
        return Ok(warnings);
    }
    let mut availability = ssa::Availability::new(graph).map_err(ShaderError::Graph)?;
    let mut missing = Vec::new();
    let definitions: BTreeMap<_, _> = graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .flat_map(|op| {
            op.destinations.iter().filter_map(move |value| match value {
                Value::Local(id) => Some((*id, op)),
                _ => None,
            })
        })
        .collect();
    let mut offsets = BTreeMap::new();
    let phis: BTreeMap<_, _> = graph
        .phis
        .iter()
        .enumerate()
        .flat_map(|(block, phis)| phis.iter().map(move |phi| (block, phi)))
        .map(|(block, phi)| {
            (
                phi.destination,
                super::global_memory::PlacedPhi::new(block, phi),
            )
        })
        .collect();
    let context = super::global_memory::Definitions::contextual(
        definitions.clone(),
        phis,
        &graph.graph,
        &availability,
    );
    let mut rewritten = Vec::with_capacity(graph.graph.blocks.len());
    for (block_index, block) in graph.graph.blocks.iter().enumerate() {
        let mut changed = Vec::new();
        for (index, original) in block.operations.iter().enumerate() {
            let Opcode::Texture(mut texture) = original.opcode else {
                continue;
            };
            let mut operation = original.clone();
            let mut operations = Vec::new();
            let bindless = texture.binding == TextureBinding::Bindless;
            if pool_handles.is_some() {
                take_declared_shape(&mut texture, declared);
            }
            let mut array_length = 1;
            if let Some(bound_slot) = pool_handles
                && pool_indexed(&texture, host)
            {
                let source = match texture.binding {
                    TextureBinding::Guest(key) => {
                        if texture.shape_from_texture {
                            registry.record_non_buffer_fetch(key);
                        }
                        let (handle, source) =
                            guest_handle(key, bound_slot, &mut operations, &mut next_local)?;
                        let mut sources = operation.sources.to_vec();
                        sources.insert(0, handle);
                        operation.sources = sources.into();
                        Some(source)
                    }
                    TextureBinding::Bindless => {
                        pool_index::index_source(operation.sources[0], &context, block_index)
                    }
                    _ => unreachable!("pool_indexed accepts guest and bindless handles"),
                };
                index_pools(
                    texture,
                    (operation, source),
                    &mut operations,
                    &mut next_local,
                    registry,
                    allocator,
                    capture,
                )?;
                changed.push((index, operations));
                continue;
            }
            let key = match texture.binding {
                TextureBinding::Guest(key) => key,
                TextureBinding::Bindless => {
                    let handle = *operation
                        .sources
                        .first()
                        .ok_or(ShaderError::UnsupportedState("missing bindless handle"))?;
                    if let Some(key) =
                        constant_key(handle, texture.kind, &definitions, &context, block_index)
                    {
                        operation.sources = operation.sources[1..].into();
                        key
                    } else {
                        let indexed =
                            indexed_key(handle, &definitions, &mut offsets, &context, block_index);
                        // Any other handle selects its texture and sampler from
                        // the pools by its index fields.
                        if indexed.is_none() && host.separate_samplers {
                            let source = pool_index::index_source(handle, &context, block_index);
                            index_pools(
                                texture,
                                (operation, source),
                                &mut operations,
                                &mut next_local,
                                registry,
                                allocator,
                                capture,
                            )?;
                            changed.push((index, operations));
                            continue;
                        }
                        let (key, slot, offset) = indexed.ok_or(ShaderError::UnsupportedState(
                            "dynamic bindless texture resources",
                        ))?;
                        // The handle search can follow a phi to a load on another
                        // branch with the same condition.
                        let offset = availability
                            .carry(offset, block_index, index, &mut next_local)
                            .map_err(ShaderError::Graph)?;
                        if matches!(texture.kind, TextureKind::Atomic(_)) {
                            return Err(ShaderError::UnsupportedState(
                                "indexed image atomic source pointer",
                            ));
                        }
                        // A handle is a word pair; a root table's size is fixed.
                        array_length = if crate::ROOT_TABLE_BANKS.contains(&u32::from(slot)) {
                            crate::ROOT_TABLE_BYTES / 8
                        } else {
                            capture
                                .constant_buffer_array_length(u32::from(slot))
                                .map_err(ShaderError::Capture)?
                                .max(2)
                        };
                        let index = Value::Local(next_local);
                        next_local = next_local
                            .checked_add(1)
                            .ok_or(ShaderError::Limit("texture SSA locals"))?;
                        operations.push(Operation {
                            opcode: Opcode::ShiftRightU32,
                            destinations: vec![index].into(),
                            sources: vec![offset, Value::Constant(1)].into(),
                        });
                        operation.sources[0] = index;
                        key
                    }
                }
                TextureBinding::Resolved(_)
                | TextureBinding::Indexed(_)
                | TextureBinding::SeparateIndexed { .. } => {
                    return Err(ShaderError::UnsupportedState(
                        "texture resource resolved twice",
                    ));
                }
            };
            if matches!(texture.offset, TextureOffset::Single | TextureOffset::Four) {
                let spatial = texture
                    .shape
                    .unwrap()
                    .dimensions()
                    .map_err(ShaderError::Resource)? as usize;
                let four = texture.offset == TextureOffset::Four;
                let start = operation.sources.len() - spatial * if four { 4 } else { 1 };
                let constant = operation.sources[start..]
                    .iter()
                    .map(|&source| constant_offset(source, &definitions, &mut offsets, 0))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .collect::<Option<Vec<_>>>();
                if let Some(values) = constant
                    && (!four || host.texture_gather_offsets)
                {
                    texture.offset = if four {
                        TextureOffset::ConstantFour(std::array::from_fn(|i| {
                            [values[2 * i] as i32, values[2 * i + 1] as i32]
                        }))
                    } else {
                        let mut offset = [0; 3];
                        for (lane, value) in offset.iter_mut().zip(values) {
                            *lane = value as i32;
                        }
                        TextureOffset::Constant(offset)
                    };
                    operation.sources = operation.sources[..start].into();
                }
            }
            if array_length > 1 {
                validate_native_offset(texture.offset, host)?;
                let shape = texture.shape.ok_or(ShaderError::UnsupportedState(
                    "indexed texture instruction shape",
                ))?;
                let binding = registry
                    .texture(
                        capture,
                        allocator,
                        TextureRequest {
                            key,
                            operation: texture_operation(texture.kind),
                            shape: Some(shape),
                            format: texture.format,
                            array_length,
                            separate: false,
                            integer_coordinates: texture.kind == TextureKind::Fetch,
                            queries_coordinate_normalization: matches!(
                                texture.kind,
                                TextureKind::Sample | TextureKind::Gather { .. }
                            ),
                            coherent: texture.coherent,
                            comparison: false,
                        },
                    )
                    .map_err(ShaderError::Resource)?;
                texture.binding = TextureBinding::Indexed(binding);
                // Indexed textures skip array coordinate normalization and resolution-scale
                // helpers.
                texture.normalized = true;
                operation.opcode = Opcode::Texture(texture);
                operations.push(operation);
                changed.push((index, operations));
                continue;
            }
            let state = match capture.texture(key) {
                Err(CaptureError::RequiredTextureWord {
                    stage,
                    key,
                    slot,
                    offset,
                }) => {
                    let word = (stage, key, slot, offset);
                    if !missing.contains(&word) {
                        missing.push(word);
                    }
                    continue;
                }
                Err(CaptureError::RequiredTextureWords(words)) => {
                    for word in words {
                        if !missing.contains(&word) {
                            missing.push(word);
                        }
                    }
                    continue;
                }
                result => result.map_err(ShaderError::Capture)?,
            };
            if bindless
                && texture
                    .shape
                    .is_some_and(|shape| shape.dimension == rspirv::spirv::Dim::DimBuffer)
                && state.dimension == rspirv::spirv::Dim::Dim1D
                && !state.array
            {
                // A bindless access first assumed to be a buffer is a 1D texture: it is widened
                // to 2D with a zero Y coordinate.
                let mut sources = operation.sources.to_vec();
                sources.insert(1, Value::Constant(0));
                if texture.kind == TextureKind::Fetch {
                    sources.insert(2, Value::Constant(0));
                }
                operation.sources = sources.into();
                texture.shape = Some(TextureShape {
                    dimension: rspirv::spirv::Dim::Dim2D,
                    array: false,
                    multisample: false,
                    shadow: false,
                });
            }
            if state.dimension == rspirv::spirv::Dim::DimBuffer
                && (matches!(
                    texture.kind,
                    TextureKind::Sample | TextureKind::Gather { .. } | TextureKind::QueryLod
                ) || (texture.kind == TextureKind::Fetch
                    && texture
                        .shape
                        .is_none_or(|shape| shape.dimension != rspirv::spirv::Dim::DimBuffer)))
            {
                return Err(ShaderError::UnsupportedState(
                    "filtered or LOD texel-buffer resources",
                ));
            }
            if texture.format == rspirv::spirv::ImageFormat::Unknown
                && matches!(
                    texture.kind,
                    TextureKind::Load | TextureKind::Store | TextureKind::Atomic(_)
                )
            {
                texture.format = image_format(texture, key, state, host, &mut warnings);
                if let TextureKind::Atomic(atomic) = texture.kind {
                    use super::ir::{AtomicOperation, ImageAtomicOperation};
                    let signed = texture.format == rspirv::spirv::ImageFormat::R32i;
                    texture.kind = TextureKind::Atomic(match atomic {
                        ImageAtomicOperation::Word(
                            AtomicOperation::MinS32 | AtomicOperation::MinU32,
                        ) => ImageAtomicOperation::Word(if signed {
                            AtomicOperation::MinS32
                        } else {
                            AtomicOperation::MinU32
                        }),
                        ImageAtomicOperation::Word(
                            AtomicOperation::MaxS32 | AtomicOperation::MaxU32,
                        ) => ImageAtomicOperation::Word(if signed {
                            AtomicOperation::MaxS32
                        } else {
                            AtomicOperation::MaxU32
                        }),
                        other => other,
                    });
                }
            }
            if bindless
                && matches!(
                    texture.kind,
                    TextureKind::QuerySize | TextureKind::QueryLevels | TextureKind::QuerySamples
                )
            {
                texture.shape = None;
            }
            let shape = texture.shape.unwrap_or(state.shape());
            texture.shape = Some(shape);
            specialize_comparison(&mut texture, capture, key)?;
            if !texture.has_shader_sample_offset() {
                validate_native_offset(texture.offset, host)?;
            }
            let binding = registry
                .texture(
                    capture,
                    allocator,
                    TextureRequest {
                        key,
                        operation: scalar_texture_operation(texture),
                        shape: texture.declared_shape(),
                        format: texture.format,
                        array_length: 1,
                        separate: false,
                        integer_coordinates: texture.kind == TextureKind::Fetch,
                        queries_coordinate_normalization: matches!(
                            texture.kind,
                            TextureKind::Sample | TextureKind::Gather { .. }
                        ),
                        coherent: texture.coherent,
                        comparison: false,
                    },
                )
                .map_err(ShaderError::Resource)?;
            if matches!(
                texture.kind,
                TextureKind::Sample | TextureKind::Gather { .. }
            ) && !state.normalized_coordinates
            {
                registry
                    .set_query_usage(binding.binding, shape)
                    .map_err(ShaderError::Resource)?;
            }
            texture.binding = TextureBinding::Resolved(binding);
            texture.normalized = state.normalized_coordinates;
            operation.opcode = Opcode::Texture(texture);
            operations.push(operation);
            changed.push((index, operations));
        }
        rewritten.push(changed);
    }
    availability.append_phis(&mut graph.phis);
    for (block, changed) in graph.graph.blocks.iter_mut().zip(rewritten) {
        if changed.is_empty() {
            continue;
        }
        let mut changed = changed.into_iter().peekable();
        let mut operations = Vec::with_capacity(block.operations.len());
        for (index, operation) in std::mem::take(&mut block.operations)
            .into_iter()
            .enumerate()
        {
            if changed
                .peek()
                .is_some_and(|(changed_index, _)| *changed_index == index)
            {
                operations.extend(changed.next().unwrap().1);
            } else {
                operations.push(operation);
            }
        }
        block.operations = operations;
    }
    if !missing.is_empty() {
        return Err(ShaderError::Capture(CaptureError::RequiredTextureWords(
            missing,
        )));
    }
    Ok(warnings)
}

fn validate_native_offset(
    offset: TextureOffset,
    host: &HostCapabilities,
) -> Result<(), ShaderError> {
    if host.non_constant_texture_offset
        && (offset == TextureOffset::Single
            || (offset == TextureOffset::Four && host.texture_gather_offsets))
    {
        return Err(ShaderError::UnsupportedState(
            "nonconstant native texture offsets",
        ));
    }
    Ok(())
}

/// Gives a comparison sample of `key` the shader comparison its texture requires.
fn specialize_comparison(
    texture: &mut TextureInstruction,
    capture: &dyn super::queries::ResourceQueries,
    key: TextureKey,
) -> Result<(), ShaderError> {
    if texture.has_comparison_reference()
        && let Some(TextureComparison::Shader(comparison)) = capture
            .texture_comparison(key)
            .map_err(ShaderError::Capture)?
    {
        texture.shader_comparison = Some(comparison);
    }
    Ok(())
}

fn scalar_texture_operation(texture: TextureInstruction) -> TextureOperation {
    if texture.has_comparison_reference() {
        TextureOperation::ComparisonSample
    } else {
        texture_operation(texture.kind)
    }
}

fn texture_operation(kind: TextureKind) -> TextureOperation {
    match kind {
        TextureKind::Sample
        | TextureKind::Fetch
        | TextureKind::Gather { .. }
        | TextureKind::QueryLod => TextureOperation::Sample,
        TextureKind::QuerySize | TextureKind::QueryLevels => TextureOperation::QuerySize,
        TextureKind::QuerySamples => TextureOperation::QuerySamples,
        TextureKind::Load => TextureOperation::ImageLoad,
        TextureKind::Store => TextureOperation::ImageStore,
        TextureKind::Atomic(_) => TextureOperation::ImageAtomic,
    }
}

fn copied_operation<'a>(
    mut value: Value,
    definitions: &BTreeMap<u32, &'a Operation>,
) -> Option<&'a Operation> {
    for _ in 0..=definitions.len() {
        let Value::Local(local) = value else {
            return None;
        };
        let op = definitions.get(&local)?;
        if op.opcode != Opcode::Copy {
            return Some(*op);
        }
        value = *op.sources.first()?;
    }
    None
}

/// Rewrites `operation`, whose first source is a texture handle, to select its texture and
/// sampler from the texture and sampler pools by the handle's index fields, and appends it to
/// `operations`. A storage image or buffer texture has no sampler: the handle's sampler field is
/// unread.
fn index_pools(
    mut texture: TextureInstruction,
    (mut operation, source): (Operation, Option<PoolTextureHandle>),
    operations: &mut Vec<Operation>,
    next_local: &mut u32,
    registry: &mut ResourceRegistry,
    allocator: &mut BindingAllocator,
    capture: &dyn super::queries::ResourceQueries,
) -> Result<(), ShaderError> {
    let handle = operation.sources[0];
    if matches!(texture.kind, TextureKind::Atomic(_)) {
        return Err(ShaderError::UnsupportedState(
            "indexed image atomic source pointer",
        ));
    }
    let shape = texture.shape.ok_or(ShaderError::UnsupportedState(
        "indexed texture instruction shape",
    ))?;
    let key = TextureKey::POOL_INDEXED;
    let image = matches!(texture.kind, TextureKind::Load | TextureKind::Store);
    let sampled = !image && shape.dimension != rspirv::spirv::Dim::DimBuffer;
    if texture.kind == TextureKind::Load && texture.format == rspirv::spirv::ImageFormat::Unknown {
        return Err(ShaderError::UnsupportedState(
            "indexed unformatted image load source capability",
        ));
    }
    // The block form declares heaps of every index a handle's field names, which the program's
    // compilation sizes within the device's limits once every stage is registered, and indexes
    // them by the handle's fields as they are; the descriptor form declares the bound pools'
    // lengths and clamps.
    let heaps = registry.buffers().uses_pool_heaps();
    let length = if heaps {
        TEXTURE_POOL_INDICES
    } else {
        capture.texture_pool_length().max(2)
    };
    let clamp = !heaps;
    let binding = registry
        .texture(
            capture,
            allocator,
            TextureRequest {
                key,
                operation: texture_operation(texture.kind),
                shape: Some(shape),
                format: texture.format,
                array_length: length,
                separate: sampled,
                integer_coordinates: texture.kind == TextureKind::Fetch,
                queries_coordinate_normalization: matches!(
                    texture.kind,
                    TextureKind::Sample | TextureKind::Gather { .. }
                ),
                coherent: texture.coherent,
                comparison: false,
            },
        )
        .map_err(ShaderError::Resource)?;
    registry.record_pool_read(binding, source);
    let texture_index = emit_pool_index(
        operations,
        next_local,
        handle,
        false,
        clamp.then_some(length),
    )?;
    operation.sources[0] = texture_index;
    texture.binding = if sampled {
        let comparison = heaps && shape.shadow;
        let length = if heaps {
            SAMPLER_POOL_INDICES
        } else {
            capture.sampler_pool_length().max(2)
        };
        let sampler = registry
            .texture(
                capture,
                allocator,
                TextureRequest {
                    key,
                    operation: texture_operation(texture.kind),
                    shape: None,
                    format: texture.format,
                    array_length: length,
                    separate: false,
                    integer_coordinates: texture.kind == TextureKind::Fetch,
                    queries_coordinate_normalization: matches!(
                        texture.kind,
                        TextureKind::Sample | TextureKind::Gather { .. }
                    ),
                    coherent: false,
                    comparison,
                },
            )
            .map_err(ShaderError::Resource)?;
        let sampler_index = emit_pool_index(
            operations,
            next_local,
            handle,
            true,
            clamp.then_some(length),
        )?;
        let mut sources = operation.sources.to_vec();
        sources.insert(1, sampler_index);
        operation.sources = sources.into();
        TextureBinding::SeparateIndexed {
            texture: binding,
            sampler,
        }
    } else {
        TextureBinding::Indexed(binding)
    };
    texture.normalized = true;
    operation.opcode = Opcode::Texture(texture);
    operations.push(operation);
    Ok(())
}

/// The shape a program's sampling and fetching instructions state for each bound texture; `None`
/// where two of them state different shapes.
pub(super) type DeclaredShapes = BTreeMap<TextureKey, Option<TextureShape>>;

pub(super) fn declared_shapes<'a>(
    functions: impl IntoIterator<Item = &'a super::cfg::ControlFlowGraph>,
) -> DeclaredShapes {
    let mut shapes = DeclaredShapes::new();
    let blocks = functions.into_iter().flat_map(|graph| &graph.blocks);
    for operation in blocks.flat_map(|block| &block.operations) {
        let Opcode::Texture(texture) = operation.opcode else {
            continue;
        };
        let (TextureBinding::Guest(key), Some(shape)) = (texture.binding, texture.shape) else {
            continue;
        };
        if !matches!(
            texture.kind,
            TextureKind::Sample | TextureKind::Gather { .. } | TextureKind::Fetch
        ) {
            continue;
        }
        let shape = TextureShape {
            shadow: false,
            ..shape
        };
        shapes
            .entry(key)
            .and_modify(|known| *known = known.filter(|known| *known == shape))
            .or_insert(Some(shape));
    }
    shapes
}

/// Whether `texture` is a size or level query that states no shape, as those of bound textures do.
fn lacks_shape(texture: &TextureInstruction) -> bool {
    texture.shape.is_none()
        && matches!(
            texture.kind,
            TextureKind::QuerySize | TextureKind::QueryLevels
        )
}

/// Gives a size or level query of a bound texture, which states no shape itself, the shape the
/// program's other instructions state for that texture. The query then selects from the pools as
/// they do, and the translation serves every texture the game binds there instead of the shape of
/// the one bound when it was made. A query of a size the stated shape does not have keeps
/// reading the bound texture's state.
fn take_declared_shape(texture: &mut TextureInstruction, declared: &DeclaredShapes) {
    let TextureBinding::Guest(key) = texture.binding else {
        return;
    };
    if !lacks_shape(texture) {
        return;
    }
    let Some(shape) = declared.get(&key).copied().flatten() else {
        return;
    };
    let answered = texture.kind == TextureKind::QueryLevels
        || shape
            .size_count()
            .is_ok_and(|sizes| u32::from(texture.mask) >> sizes == 0);
    if answered {
        texture.shape = Some(shape);
    }
}

/// Whether `texture` selects from the pools when handles index them: sampled and queried
/// textures of a known shape other than texel buffers, through a bound or bindless handle.
fn pool_indexed(texture: &TextureInstruction, host: &HostCapabilities) -> bool {
    host.separate_samplers
        && !matches!(
            texture.kind,
            TextureKind::Load | TextureKind::Store | TextureKind::Atomic(_)
        )
        && texture
            .shape
            .is_some_and(|shape| shape.dimension != rspirv::spirv::Dim::DimBuffer)
        && match texture.binding {
            TextureBinding::Guest(key) => (key.handle as u32) >> HANDLE_KIND_SHIFT <= 3,
            TextureBinding::Bindless => true,
            _ => false,
        }
}

/// The handle a bound texture key names, read from its constant buffer words on the GPU, and
/// where its texture pool index comes from. A key without a constant buffer slot reads bound
/// handles from `bound_slot`.
fn guest_handle(
    key: TextureKey,
    bound_slot: u8,
    operations: &mut Vec<Operation>,
    next_local: &mut u32,
) -> Result<(Value, PoolTextureHandle), ShaderError> {
    let slot = |slot: u32| {
        u8::try_from(slot).map_err(|_| ShaderError::UnsupportedState("texture handle slot"))
    };
    let (texture_slot, sampler_slot) = match u32::try_from(key.constant_buffer_slot) {
        Err(_) => (bound_slot, bound_slot),
        Ok(slots) => {
            let texture = slot(slots & 0xffff)?;
            let sampler = match slots >> 16 {
                0 => texture,
                high => slot(high - 1)?,
            };
            (texture, sampler)
        }
    };
    let handle = key.handle as u32;
    let texture = HandleWord {
        slot: texture_slot,
        word: handle & HANDLE_WORD_MASK,
    };
    let sampler = HandleWord {
        slot: sampler_slot,
        word: (handle >> HANDLE_SAMPLER_SHIFT) & HANDLE_WORD_MASK,
    };
    let value = |HandleWord { slot, word }| Value::ConstantBuffer { slot, word };
    let mut source = PoolTextureHandle::Word(texture);
    let sampler = match handle >> HANDLE_KIND_SHIFT {
        0 => return Ok((value(texture), source)),
        1 => {
            // An unshifted separate sampler word can contribute low texture-index bits.
            if sampler != texture {
                source = PoolTextureHandle::Combined([texture, sampler]);
            }
            value(sampler)
        }
        2 => emit(
            operations,
            next_local,
            Opcode::ShiftLeft,
            vec![value(sampler), Value::Constant(SAMPLER_ID_SHIFT)],
        )?,
        _ => Value::Constant(sampler.word << SAMPLER_ID_SHIFT),
    };
    let combined = emit(
        operations,
        next_local,
        Opcode::BitwiseOr,
        vec![value(texture), sampler],
    )?;
    Ok((combined, source))
}

/// The texture or `sampler` pool index of `handle`, clamped to the last of `clamp` elements
/// where given.
fn emit_pool_index(
    operations: &mut Vec<Operation>,
    next_local: &mut u32,
    handle: Value,
    sampler: bool,
    clamp: Option<u32>,
) -> Result<Value, ShaderError> {
    let id = emit(
        operations,
        next_local,
        if sampler {
            Opcode::ShiftRightU32
        } else {
            Opcode::BitwiseAnd
        },
        vec![
            handle,
            Value::Constant(if sampler {
                SAMPLER_ID_SHIFT
            } else {
                TEXTURE_ID_MASK
            }),
        ],
    )?;
    let Some(length) = clamp else {
        return Ok(id);
    };
    emit(
        operations,
        next_local,
        Opcode::MinimumU32,
        vec![id, Value::Constant(length - 1)],
    )
}

fn indexed_key(
    handle: Value,
    definitions: &BTreeMap<u32, &Operation>,
    constants: &mut BTreeMap<(u32, usize), Result<Option<u32>, ShaderError>>,
    context: &super::global_memory::Definitions<'_>,
    block: usize,
) -> Option<(TextureKey, u8, Value)> {
    let handle = context.value_in(handle, block);
    let mut loaded = handle;
    let mut secondary = None;
    if let Some(combine) = copied_operation(handle, definitions)
        && combine.opcode == Opcode::BitwiseOr
    {
        let first = copied_value(
            context.value_in(*combine.sources.first()?, block),
            definitions,
        );
        let second = copied_value(
            context.value_in(*combine.sources.get(1)?, block),
            definitions,
        );
        match (first, second) {
            (Value::ConstantBuffer { slot, word }, value)
            | (value, Value::ConstantBuffer { slot, word })
                if copied_operation(value, definitions).is_some() =>
            {
                loaded = value;
                secondary = Some((slot, word));
            }
            _ => return None,
        }
    }
    let (slot, offset) = indexed_load(loaded, definitions, constants)?;
    // Array indexing advances only the texture handle. The secondary CB word
    // remains the same sampler handle for every element.
    let key = if let Some((sampler_slot, sampler_word)) = secondary {
        TextureKey {
            constant_buffer_slot: (u32::from(slot) | ((u32::from(sampler_slot) + 1) << 16)) as i32,
            handle: ((sampler_word << 14) | (1 << 28)) as i32,
        }
    } else {
        TextureKey {
            constant_buffer_slot: i32::from(slot),
            handle: 0,
        }
    };
    Some((key, slot, offset))
}

fn indexed_load(
    handle: Value,
    definitions: &BTreeMap<u32, &Operation>,
    constants: &mut BTreeMap<(u32, usize), Result<Option<u32>, ShaderError>>,
) -> Option<(u8, Value)> {
    // Only fixed-slot, full-word LDC produces this load plus byte-to-word offset
    // in production lowering. Subword extraction and dynamic-slot selection do
    // not pass through this proof; direct CB operands retain constant_key.
    let op = copied_operation(handle, definitions)?;
    let Opcode::LoadConstantBuffer { slot } = op.opcode else {
        return None;
    };
    let offset = *op.sources.first()?;
    let mut shift = copied_operation(offset, definitions)?;
    // The second full word of LDC.B64 advances the flattened word offset by one.
    if shift.opcode == Opcode::Add && shift.sources.get(1) == Some(&Value::Constant(1)) {
        shift = copied_operation(*shift.sources.first()?, definitions)?;
    }
    if shift.opcode != Opcode::ShiftRightU32 || shift.sources.get(1) != Some(&Value::Constant(2)) {
        return None;
    }
    let address = *shift.sources.first()?;
    if !matches!(address, Value::Local(_))
        || constant_offset(address, definitions, constants, 0)
            .ok()?
            .is_some()
    {
        return None;
    }
    Some((slot, offset))
}

fn constant_offset(
    value: Value,
    definitions: &BTreeMap<u32, &Operation>,
    cache: &mut BTreeMap<(u32, usize), Result<Option<u32>, ShaderError>>,
    depth: usize,
) -> Result<Option<u32>, ShaderError> {
    if depth > 256 {
        return Err(ShaderError::UnsupportedState(
            "texture offset expression depth",
        ));
    }
    let Value::Local(local) = value else {
        return Ok(if let Value::Constant(value) = value {
            Some(value)
        } else {
            None
        });
    };
    // Depth remains part of the key so a cached shallow path cannot bypass the
    // expression-depth gate on another path to the same SSA local.
    if let Some(result) = cache.get(&(local, depth)) {
        return result.clone();
    }
    let result = (|| {
        let Some(op) = definitions.get(&local) else {
            return Ok(None);
        };
        if matches!(
            op.opcode,
            Opcode::Texture(_)
                | Opcode::Call(_)
                | Opcode::LoadAttribute { .. }
                | Opcode::LoadInput { .. }
                | Opcode::LoadGlobal { .. }
                | Opcode::LoadStorage { .. }
                | Opcode::LoadMemory { .. }
                | Opcode::LoadConstantBuffer { .. }
                | Opcode::AtomicMemory { .. }
                | Opcode::AtomicGlobal { .. }
                | Opcode::CompareExchangeGlobal
                | Opcode::LoadAddress { .. }
                | Opcode::AtomicAddress { .. }
                | Opcode::CompareExchangeAddress
                | Opcode::AtomicStorage { .. }
                | Opcode::CompareExchangeStorage { .. }
        ) {
            return Ok(None);
        }
        let sources = op
            .sources
            .iter()
            .map(|&source| constant_offset(source, definitions, cache, depth + 1))
            .collect::<Result<Vec<_>, _>>()?;
        let Some(s) = sources.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        let value = match op.opcode {
            Opcode::Copy => s[0],
            Opcode::BitwiseAnd => s[0] & s[1],
            Opcode::BitwiseOr => s[0] | s[1],
            Opcode::BitwiseExclusiveOr => s[0] ^ s[1],
            Opcode::Add => s[0].wrapping_add(s[1]),
            Opcode::Subtract => s[0].wrapping_sub(s[1]),
            Opcode::CompareLessU32 => {
                if s[0] < s[1] {
                    u32::MAX
                } else {
                    0
                }
            }
            Opcode::ShiftLeft => s[0].wrapping_shl(s[1]),
            Opcode::ShiftRightU32 => s[0].wrapping_shr(s[1]),
            Opcode::ShiftRightS32 => ((s[0] as i32).wrapping_shr(s[1])) as u32,
            Opcode::BitfieldExtractS32 | Opcode::BitfieldExtractU32 => {
                let width = s[2].min(32);
                let value = if s[1] >= 32 { 0 } else { s[0] >> s[1] };
                if width == 0 {
                    0
                } else if op.opcode == Opcode::BitfieldExtractS32 {
                    ((value << (32 - width)) as i32 >> (32 - width)) as u32
                } else {
                    value & (u32::MAX >> (32 - width))
                }
            }
            _ => {
                return Err(ShaderError::UnsupportedState(
                    "constant texture offset expression",
                ));
            }
        };
        Ok(Some(value))
    })();
    cache.insert((local, depth), result.clone());
    result
}

fn copied_value(mut value: Value, definitions: &BTreeMap<u32, &Operation>) -> Value {
    for _ in 0..=definitions.len() {
        let Value::Local(local) = value else { break };
        let Some(op) = definitions.get(&local) else {
            break;
        };
        if op.opcode != Opcode::Copy {
            break;
        }
        let Some(&source) = op.sources.first() else {
            break;
        };
        value = source;
    }
    value
}

fn constant_key(
    value: Value,
    kind: TextureKind,
    definitions: &BTreeMap<u32, &Operation>,
    context: &super::global_memory::Definitions<'_>,
    block: usize,
) -> Option<TextureKey> {
    let sampled = !matches!(
        kind,
        TextureKind::Load | TextureKind::Store | TextureKind::Atomic(_)
    );
    let mut value = copied_value(value, definitions);
    if sampled
        && let Some(op) = copied_operation(value, definitions)
        && (op.opcode == Opcode::Shuffle
            || matches!(
                op.opcode,
                Opcode::WarpShuffle {
                    mode: super::ir::ShuffleMode::Index,
                    ..
                }
            ) && op.destinations.first() == Some(&value))
    {
        value = copied_value(*op.sources.first()?, definitions);
    }
    value = copied_value(context.value_in(value, block), definitions);
    if let Value::ConstantBuffer { slot, word } = value {
        return Some(TextureKey {
            constant_buffer_slot: i32::from(slot),
            handle: word as i32,
        });
    }
    if !sampled {
        return None;
    }
    let combine = copied_operation(value, definitions)?;
    if combine.opcode != Opcode::BitwiseOr {
        return None;
    }
    let mut texture = copied_value(
        context.value_in(*combine.sources.first()?, block),
        definitions,
    );
    let mut sampler = copied_value(
        context.value_in(*combine.sources.get(1)?, block),
        definitions,
    );
    if matches!(texture, Value::Constant(_)) && !matches!(sampler, Value::Constant(_)) {
        std::mem::swap(&mut texture, &mut sampler);
    }
    let mut handle_type = 1u32;
    if let Some(texture_op) = copied_operation(texture, definitions) {
        if let Some(sampler_op) = copied_operation(sampler, definitions)
            && texture_op.opcode == Opcode::BitwiseAnd
            && sampler_op.opcode == Opcode::BitwiseAnd
        {
            let mask_source = |op: &Operation, mask| {
                let first = copied_value(*op.sources.first()?, definitions);
                let second = copied_value(*op.sources.get(1)?, definitions);
                if second == Value::Constant(mask) {
                    Some(first)
                } else if first == Value::Constant(mask) {
                    Some(second)
                } else {
                    None
                }
            };
            let pair = mask_source(texture_op, 0xfffff)
                .zip(mask_source(sampler_op, 0xfff00000))
                .or_else(|| {
                    mask_source(sampler_op, 0xfffff).zip(mask_source(texture_op, 0xfff00000))
                })?;
            texture = copied_value(pair.0, definitions);
            sampler = copied_value(pair.1, definitions);
        } else if texture_op.opcode == Opcode::ShiftLeft
            && constant_offset(
                *texture_op.sources.get(1)?,
                definitions,
                &mut BTreeMap::new(),
                0,
            )
            .ok()?
                == Some(20)
        {
            texture = sampler;
            sampler = copied_value(*texture_op.sources.first()?, definitions);
            handle_type = 2;
        }
    } else if let Some(sampler_op) = copied_operation(sampler, definitions) {
        if sampler_op.opcode == Opcode::ShiftLeft
            && constant_offset(
                *sampler_op.sources.get(1)?,
                definitions,
                &mut BTreeMap::new(),
                0,
            )
            .ok()?
                == Some(20)
        {
            sampler = copied_value(*sampler_op.sources.first()?, definitions);
            handle_type = 2;
        }
    } else if matches!(sampler, Value::Constant(value) if value & 0xfffff == 0) {
        handle_type = 3;
    }
    let Value::ConstantBuffer { slot, word } = texture else {
        return None;
    };
    let (sampler_slot, sampler_word) = if handle_type == 3 {
        let Value::Constant(value) = sampler else {
            return None;
        };
        (0u32, (value >> 20) & 0xfff)
    } else {
        let Value::ConstantBuffer { slot, word } = sampler else {
            return None;
        };
        (u32::from(slot), word)
    };
    Some(TextureKey {
        constant_buffer_slot: (u32::from(slot) | ((sampler_slot + 1) << 16)) as i32,
        handle: (word | (sampler_word << 14) | (handle_type << 28)) as i32,
    })
}

pub(super) fn descriptor_prefix(binding: TextureBinding) -> usize {
    match binding {
        TextureBinding::SeparateIndexed { .. } => 2,
        TextureBinding::Indexed(_) | TextureBinding::Bindless => 1,
        TextureBinding::Guest(_) | TextureBinding::Resolved(_) => 0,
    }
}

pub(super) fn spatial_axes(texture: &TextureInstruction) -> Result<usize, ShaderError> {
    texture
        .shape
        .ok_or(ShaderError::UnsupportedState(
            "missing texture instruction shape",
        ))?
        .dimensions()
        .map(|axes| axes as usize)
        .map_err(ShaderError::Resource)
}

fn texture_pass_kind(kind: TextureKind) -> bool {
    matches!(
        kind,
        TextureKind::Sample
            | TextureKind::Fetch
            | TextureKind::Load
            | TextureKind::Gather { .. }
            | TextureKind::QuerySize
    )
}

fn push_texture_size(
    operations: &mut Vec<Operation>,
    next_local: &mut u32,
    mut operation: Operation,
    helpers: &mut HelperFunctionManager,
    stage: Stage,
) -> Result<(), ShaderError> {
    let Opcode::Texture(mut texture) = operation.opcode else {
        unreachable!()
    };
    let Some(index) = texture.scale_index.filter(|_| {
        stage.supports_render_scale()
            && matches!(texture.binding, TextureBinding::Resolved(_))
            && texture
                .shape
                .is_some_and(|shape| shape.dimension == rspirv::spirv::Dim::Dim2D)
            && texture.mask & 3 != 0
    }) else {
        operations.push(operation);
        return Ok(());
    };
    spatial_axes(&texture)?;
    if texture.mask.count_ones() as usize != operation.destinations.len() {
        return Err(ShaderError::UnsupportedState(
            "texture size result operands",
        ));
    }
    let function = helpers.texture_size_unscale();
    let mut calls = Vec::new();
    let mut components = (0..4).filter(|component| texture.mask & (1 << component) != 0);
    for destination in operation.destinations.iter_mut().rev() {
        let component = components.next_back().ok_or(ShaderError::UnsupportedState(
            "texture size result operands",
        ))?;
        if component < 2 {
            let original = *destination;
            *destination = fresh_local(next_local)?;
            calls.push(Operation {
                opcode: Opcode::Call(function),
                destinations: vec![original].into(),
                sources: vec![*destination, Value::Constant(u32::from(index))].into(),
            });
        }
    }
    texture.scale_index = None;
    operation.opcode = Opcode::Texture(texture);
    operations.push(operation);
    operations.extend(calls.into_iter().rev());
    Ok(())
}

fn texture_size(
    operations: &mut Vec<Operation>,
    next_local: &mut u32,
    texture: TextureInstruction,
    prefix: &[Value],
    lod: Value,
    helpers: &mut HelperFunctionManager,
    stage: Stage,
) -> Result<Value, ShaderError> {
    let mut sources = prefix.to_vec();
    sources.push(lod);
    let destination = fresh_local(next_local)?;
    push_texture_size(
        operations,
        next_local,
        Operation {
            opcode: Opcode::Texture(TextureInstruction {
                kind: TextureKind::QuerySize,
                lod: ir::TextureLod::Level,
                offset: TextureOffset::None,
                ..texture
            }),
            destinations: vec![destination].into(),
            sources: sources.into(),
        },
        helpers,
        stage,
    )?;
    Ok(destination)
}

fn sample_coordinates(
    operations: &mut Vec<Operation>,
    next_local: &mut u32,
    texture: &mut TextureInstruction,
    sources: &mut [Value],
    precision: u32,
    helpers: &mut HelperFunctionManager,
    stage: Stage,
) -> Result<(), ShaderError> {
    let spatial = spatial_axes(texture)?;
    let axes = if texture
        .shape
        .is_some_and(|shape| shape.dimension == rspirv::spirv::Dim::DimCube)
    {
        2
    } else {
        spatial
    };
    let prefix = descriptor_prefix(texture.binding);
    sources
        .get(..prefix + axes)
        .ok_or(ShaderError::UnsupportedState("texture coordinate operands"))?;
    if !texture.normalized && matches!(texture.binding, TextureBinding::Resolved(_)) {
        for axis in 0..axes {
            let size = texture_size(
                operations,
                next_local,
                TextureInstruction {
                    mask: 1 << axis,
                    ..*texture
                },
                &sources[..prefix],
                Value::Constant(0),
                helpers,
                stage,
            )?;
            let size = emit(operations, next_local, Opcode::ConvertS32ToF32, vec![size])?;
            sources[prefix + axis] = emit(
                operations,
                next_local,
                Opcode::DivideF32,
                vec![sources[prefix + axis], size],
            )?;
        }
    }
    if matches!(texture.binding, TextureBinding::Resolved(_)) {
        texture.normalized = true;
        texture.scale_index = None;
    }
    if matches!(texture.kind, TextureKind::Gather { .. }) && precision != 0 {
        let precision = (1i32.wrapping_shl(precision.wrapping_add(1))) as f32;
        for axis in 0..axes {
            let size = texture_size(
                operations,
                next_local,
                TextureInstruction {
                    mask: 1 << axis,
                    shape_from_texture: false,
                    scale_index: None,
                    ..*texture
                },
                &sources[..prefix],
                Value::Constant(0),
                helpers,
                stage,
            )?;
            let size = emit(operations, next_local, Opcode::ConvertS32ToF32, vec![size])?;
            let size = emit(
                operations,
                next_local,
                Opcode::MultiplyF32,
                vec![size, Value::Constant(precision.to_bits())],
            )?;
            let bias = emit(
                operations,
                next_local,
                Opcode::DivideF32,
                vec![Value::Constant(1f32.to_bits()), size],
            )?;
            sources[prefix + axis] = emit(
                operations,
                next_local,
                Opcode::AddF32,
                vec![sources[prefix + axis], bias],
            )?;
        }
    }
    Ok(())
}

fn gather_offsets(
    operations: &mut Vec<Operation>,
    next_local: &mut u32,
    texture: TextureInstruction,
    destinations: &[Value],
    sources: &[Value],
    helpers: &mut HelperFunctionManager,
    stage: Stage,
) -> Result<(), ShaderError> {
    let spatial = spatial_axes(&texture)?;
    let prefix = descriptor_prefix(texture.binding);
    let start = sources
        .len()
        .checked_sub(spatial * 4)
        .filter(|&start| start >= prefix + spatial)
        .ok_or(ShaderError::UnsupportedState("texture offset operands"))?;
    let native_comparison =
        texture.has_comparison_reference() && texture.shader_comparison.is_none();
    if !native_comparison && destinations.len() != texture.mask.count_ones() as usize {
        return Err(ShaderError::UnsupportedState(
            "texture gather result operands",
        ));
    }
    let sizes = (0..spatial)
        .map(|axis| {
            texture_size(
                operations,
                next_local,
                TextureInstruction {
                    mask: 1 << axis,
                    shape_from_texture: false,
                    scale_index: None,
                    ..texture
                },
                &sources[..prefix],
                Value::Constant(0),
                helpers,
                stage,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut destination = destinations.iter();
    for lane in 0..if native_comparison { 1 } else { 4 } {
        if !native_comparison && texture.mask & (1 << lane) == 0 {
            continue;
        }
        let mut shifted = sources[..start].to_vec();
        for axis in 0..spatial {
            let offset = emit(
                operations,
                next_local,
                Opcode::ConvertS32ToF32,
                vec![sources[start + lane * spatial + axis]],
            )?;
            let size = emit(
                operations,
                next_local,
                Opcode::ConvertS32ToF32,
                vec![sizes[axis]],
            )?;
            let offset = emit(
                operations,
                next_local,
                Opcode::DivideF32,
                vec![offset, size],
            )?;
            shifted[prefix + axis] = emit(
                operations,
                next_local,
                Opcode::AddF32,
                vec![sources[prefix + axis], offset],
            )?;
        }
        operations.push(Operation {
            opcode: Opcode::Texture(TextureInstruction {
                offset: TextureOffset::None,
                mask: if native_comparison {
                    texture.mask
                } else {
                    1 << 3
                },
                ..texture
            }),
            destinations: if native_comparison {
                destinations.into()
            } else {
                vec![*destination.next().ok_or(ShaderError::UnsupportedState(
                    "texture gather result operands",
                ))?]
                .into()
            },
            sources: shifted.into(),
        });
    }
    Ok(())
}

fn single_offset(
    operations: &mut Vec<Operation>,
    next_local: &mut u32,
    texture: &mut TextureInstruction,
    sources: &mut Vec<Value>,
    stage: Stage,
    helpers: &mut HelperFunctionManager,
) -> Result<(), ShaderError> {
    let spatial = spatial_axes(texture)?;
    let prefix = descriptor_prefix(texture.binding);
    let start = sources
        .len()
        .checked_sub(spatial)
        .filter(|&start| start >= prefix + spatial)
        .ok_or(ShaderError::UnsupportedState("texture offset operands"))?;
    let fetch = texture.kind == TextureKind::Fetch;
    let gather = matches!(texture.kind, TextureKind::Gather { .. });
    let lod = if !fetch && !gather && stage == Stage::Fragment {
        Some(emit(
            operations,
            next_local,
            Opcode::Texture(TextureInstruction {
                kind: TextureKind::QueryLod,
                lod: ir::TextureLod::Level,
                offset: TextureOffset::None,
                mask: 1,
                shape_from_texture: false,
                scale_index: None,
                ..*texture
            }),
            sources[..prefix + spatial].to_vec(),
        )?)
    } else {
        None
    };
    let sizes = if fetch {
        Vec::new()
    } else {
        (0..spatial)
            .map(|axis| {
                let lod = if gather {
                    Value::Constant(0)
                } else {
                    emit(
                        operations,
                        next_local,
                        Opcode::ConvertF32ToS32,
                        vec![lod.unwrap_or(Value::Constant(0f32.to_bits()))],
                    )?
                };
                texture_size(
                    operations,
                    next_local,
                    TextureInstruction {
                        mask: 1 << axis,
                        shape_from_texture: false,
                        scale_index: None,
                        ..*texture
                    },
                    &sources[..prefix],
                    lod,
                    helpers,
                    stage,
                )
            })
            .collect::<Result<Vec<_>, ShaderError>>()?
    };
    for axis in 0..spatial {
        let offset = sources[start + axis];
        let offset = if fetch {
            offset
        } else {
            let offset = emit(
                operations,
                next_local,
                Opcode::ConvertS32ToF32,
                vec![offset],
            )?;
            let size = emit(
                operations,
                next_local,
                Opcode::ConvertS32ToF32,
                vec![sizes[axis]],
            )?;
            emit(
                operations,
                next_local,
                Opcode::DivideF32,
                vec![offset, size],
            )?
        };
        sources[prefix + axis] = emit(
            operations,
            next_local,
            if fetch { Opcode::Add } else { Opcode::AddF32 },
            vec![sources[prefix + axis], offset],
        )?;
    }
    sources.truncate(start);
    texture.offset = TextureOffset::None;
    Ok(())
}

/// The texture pass inserts fetch scaling and size unscale before normalization, bias and offsets.
pub(super) fn transform(
    graph: &mut ssa::SsaGraph,
    host: &HostCapabilities,
    stage: Stage,
    helpers: &mut HelperFunctionManager,
) -> Result<(), ShaderError> {
    let pass = |operation: &Operation| matches!(operation.opcode, Opcode::Texture(texture) if texture_pass_kind(texture.kind));
    if !graph
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(pass)
    {
        return Ok(());
    }
    let mut next_local = graph
        .next_local()
        .ok_or(ShaderError::Limit("texture SSA locals"))?;
    for block in &mut graph.graph.blocks {
        if !block.operations.iter().any(pass) {
            continue;
        }
        let mut operations = Vec::with_capacity(block.operations.len());
        for operation in std::mem::take(&mut block.operations) {
            let Opcode::Texture(mut texture) = operation.opcode else {
                operations.push(operation);
                continue;
            };
            if !texture_pass_kind(texture.kind) {
                operations.push(operation);
                continue;
            }
            spatial_axes(&texture)?;
            if texture.kind == TextureKind::QuerySize {
                push_texture_size(&mut operations, &mut next_local, operation, helpers, stage)?;
                continue;
            }
            let mut sources = operation.sources.into_vec();
            if stage.supports_render_scale()
                && matches!(texture.kind, TextureKind::Fetch | TextureKind::Load)
                && texture
                    .shape
                    .is_some_and(|shape| shape.dimension == rspirv::spirv::Dim::Dim2D)
                && let Some(index) = texture.scale_index
            {
                let function = helpers.texel_fetch_scale();
                let axes = spatial_axes(&texture)?;
                let prefix = descriptor_prefix(texture.binding);
                let coordinates = sources
                    .get_mut(prefix..prefix + axes)
                    .ok_or(ShaderError::UnsupportedState("texture coordinate operands"))?;
                for (axis, source) in coordinates.iter_mut().enumerate() {
                    let mut args = vec![*source, Value::Constant(u32::from(index))];
                    if stage == Stage::Fragment {
                        args.push(Value::Constant(axis as u32));
                    }
                    *source = emit(
                        &mut operations,
                        &mut next_local,
                        Opcode::Call(function),
                        args,
                    )?;
                }
                texture.scale_index = None;
            }
            if matches!(
                texture.kind,
                TextureKind::Sample | TextureKind::Gather { .. }
            ) {
                sample_coordinates(
                    &mut operations,
                    &mut next_local,
                    &mut texture,
                    &mut sources,
                    host.gather_bias_precision,
                    helpers,
                    stage,
                )?;
            }
            if texture.offset == TextureOffset::Four {
                gather_offsets(
                    &mut operations,
                    &mut next_local,
                    texture,
                    &operation.destinations,
                    &sources,
                    helpers,
                    stage,
                )?;
            } else {
                if texture.offset == TextureOffset::Single && !texture.has_shader_sample_offset() {
                    single_offset(
                        &mut operations,
                        &mut next_local,
                        &mut texture,
                        &mut sources,
                        stage,
                        helpers,
                    )?;
                }
                operations.push(Operation {
                    opcode: Opcode::Texture(texture),
                    destinations: operation.destinations,
                    sources: sources.into(),
                });
            }
        }
        block.operations = operations;
    }
    Ok(())
}

pub(super) fn assign_scales(
    graphs: &mut [ssa::SsaGraph],
    registry: &ResourceRegistry,
    stage: Stage,
) -> Result<(), ShaderError> {
    if !stage.supports_render_scale() {
        return Ok(());
    }
    let textures = registry.texture_descriptors(false);
    let images = registry.image_descriptors(false);
    for op in graphs
        .iter_mut()
        .flat_map(|graph| &mut graph.graph.blocks)
        .flat_map(|block| &mut block.operations)
    {
        let Opcode::Texture(mut texture) = op.opcode else {
            continue;
        };
        if matches!(
            texture.binding,
            TextureBinding::Indexed(_) | TextureBinding::SeparateIndexed { .. }
        ) {
            continue;
        }
        let TextureBinding::Resolved(binding) = texture.binding else {
            return Err(ShaderError::UnsupportedState("unresolved texture"));
        };
        let scaled = texture
            .shape
            .is_some_and(|shape| shape.dimension == rspirv::spirv::Dim::Dim2D)
            && (matches!(texture.kind, TextureKind::Fetch | TextureKind::Load)
                || (texture.kind == TextureKind::QuerySize && texture.mask & 3 != 0)
                || (matches!(
                    texture.kind,
                    TextureKind::Sample | TextureKind::Gather { .. }
                ) && !texture.normalized));
        if scaled {
            // The scale index is the descriptor's position among the textures, then the
            // images, found by binding.
            let index = if texture.kind == TextureKind::Load {
                textures.len()
                    + images
                        .iter()
                        .position(|d| d.binding.binding == binding.binding)
                        .ok_or(ShaderError::UnsupportedState("missing image scale"))?
            } else {
                textures
                    .iter()
                    .position(|d| d.binding.binding == binding.binding)
                    .ok_or(ShaderError::UnsupportedState("missing texture scale"))?
            };
            if index >= 72 {
                return Err(ShaderError::Limit("support-buffer input scales"));
            }
            texture.scale_index = Some(index as u8);
        }
        op.opcode = Opcode::Texture(texture);
    }
    Ok(())
}

/// Whether a program reads the support buffer: its words, the render
/// scales of its textures or, for address accesses, the table addresses
/// after them.
pub(super) fn uses_support<'a>(graphs: impl Iterator<Item = &'a ssa::SsaGraph>) -> bool {
    graphs
        .flat_map(|graph| &graph.graph.blocks)
        .flat_map(|block| &block.operations)
        .any(|operation| match operation.opcode {
            Opcode::LoadSupport
            | Opcode::LoadAddress { .. }
            | Opcode::StoreAddress { .. }
            | Opcode::AtomicAddress { .. }
            | Opcode::CompareExchangeAddress => true,
            Opcode::Texture(texture) => texture.scale_index.is_some(),
            _ => false,
        })
}

pub(super) fn effect(opcode: Opcode) -> bool {
    matches!(opcode, Opcode::Texture(texture) if matches!(texture.kind, TextureKind::Store | TextureKind::Atomic(_)))
}

#[cfg(test)]
mod tests {
    #[test]
    fn format_warnings_use_texture_format_names() {
        use rspirv::spirv::ImageFormat;
        assert_eq!(
            super::texture_format_name(ImageFormat::Rgba8),
            "R8G8B8A8Unorm"
        );
        assert_eq!(
            super::texture_format_name(ImageFormat::Rg16Snorm),
            "R16G16Snorm"
        );
        assert_eq!(
            super::texture_format_name(ImageFormat::R11fG11fB10f),
            "R11G11B10Float"
        );
        assert_eq!(super::texture_format_name(ImageFormat::Unknown), "Unknown");
    }
}
