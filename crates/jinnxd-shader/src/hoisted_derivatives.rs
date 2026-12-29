use super::{HostCapabilities, ir::*, local_table::LocalTable, spirv::ShaderError, ssa::SsaGraph};
use std::collections::BTreeMap;

pub(crate) fn run(graph: &mut SsaGraph, host: &HostCapabilities) -> Result<(), ShaderError> {
    if host.quad_divergent_implicit_lod {
        return Ok(());
    }
    let mut definitions = LocalTable::for_graph(graph);
    let mut next = 0u32;
    for (block, phis) in graph.phis.iter().enumerate() {
        for phi in phis {
            definitions.insert(phi.destination, (block, 0));
            next = next.max(
                phi.destination
                    .checked_add(1)
                    .ok_or(ShaderError::Limit("derivative SSA locals"))?,
            );
        }
    }
    for (block, body) in graph.graph.blocks.iter().enumerate() {
        for (index, operation) in body.operations.iter().enumerate() {
            for &value in operation.sources.iter().chain(&operation.destinations) {
                if let Value::Local(local) = value {
                    next = next.max(
                        local
                            .checked_add(1)
                            .ok_or(ShaderError::Limit("derivative SSA locals"))?,
                    );
                }
            }
            for &value in &operation.destinations {
                if let Value::Local(local) = value {
                    definitions.insert(local, (block, index + 1));
                }
            }
        }
    }
    let mut inserts: BTreeMap<(usize, usize), Vec<Operation>> = BTreeMap::new();
    let mut replacements = BTreeMap::new();
    let mut emit = |opcode, sources: Box<[Value]>| -> Result<(Value, Operation), ShaderError> {
        let value = Value::Local(next);
        next = next
            .checked_add(1)
            .ok_or(ShaderError::Limit("derivative SSA locals"))?;
        Ok((
            value,
            Operation {
                opcode,
                destinations: Box::new([value]),
                sources,
            },
        ))
    };
    for (block, body) in graph.graph.blocks.iter().enumerate() {
        for (index, operation) in body.operations.iter().enumerate() {
            let Opcode::Texture(mut texture) = operation.opcode else {
                continue;
            };
            let Some(shape) = texture.shape else { continue };
            if texture.kind != TextureKind::Sample
                || !matches!(texture.lod, TextureLod::Implicit | TextureLod::Bias)
                || shape.multisample
                || (shape.dimension == rspirv::spirv::Dim::DimCube
                    && shape.array
                    && texture.has_comparison_reference())
                || (!texture.normalized
                    && !matches!(
                        texture.binding,
                        TextureBinding::Bindless
                            | TextureBinding::Indexed(_)
                            | TextureBinding::SeparateIndexed { .. }
                    ))
            {
                continue;
            }
            let start = super::texture::descriptor_prefix(texture.binding);
            let count = super::texture::spatial_axes(&texture)?;
            let lod = start
                + count
                + usize::from(shape.array)
                + usize::from(texture.has_comparison_reference());
            if operation.sources.len() < lod + usize::from(texture.lod == TextureLod::Bias) {
                return Err(ShaderError::UnsupportedState(
                    "hoisted texture coordinate operands",
                ));
            }
            let coordinates = &operation.sources[start..start + count];
            if coordinates.iter().any(|coordinate| match coordinate {
                Value::Constant(_) => false,
                Value::Local(local) => definitions
                    .get(*local)
                    .is_none_or(|(definition, _)| definition == block),
                _ => true,
            }) {
                continue;
            }
            let mut dx = Vec::with_capacity(count);
            let mut dy = Vec::with_capacity(count);
            for &coordinate in coordinates {
                if matches!(coordinate, Value::Constant(_)) {
                    dx.push(Value::Constant(0));
                    dy.push(Value::Constant(0));
                    continue;
                }
                let Value::Local(local) = coordinate else {
                    unreachable!()
                };
                let position = definitions
                    .get(local)
                    .expect("checked coordinate definition");
                let (x, op_x) = emit(Opcode::DerivativeXCoarse, Box::new([coordinate]))?;
                let (y, op_y) = emit(Opcode::DerivativeYCoarse, Box::new([coordinate]))?;
                inserts.entry(position).or_default().extend([op_x, op_y]);
                dx.push(x);
                dy.push(y);
            }
            let mut sources = operation.sources.to_vec();
            if texture.lod == TextureLod::Bias {
                let bias = sources.remove(lod);
                let (scale, exponent) = emit(Opcode::ExponentB2F32, Box::new([bias]))?;
                inserts.entry((block, index)).or_default().push(exponent);
                for derivative in dx.iter_mut().chain(&mut dy) {
                    let (value, multiply) =
                        emit(Opcode::MultiplyF32, Box::new([*derivative, scale]))?;
                    inserts.entry((block, index)).or_default().push(multiply);
                    *derivative = value;
                }
            }
            sources.splice(lod..lod, dx.into_iter().chain(dy));
            texture.lod = TextureLod::Grad;
            replacements.insert(
                (block, index),
                Operation {
                    opcode: Opcode::Texture(texture),
                    destinations: operation.destinations.clone(),
                    sources: sources.into(),
                },
            );
        }
    }
    if inserts.is_empty() && replacements.is_empty() {
        return Ok(());
    }
    for (block, body) in graph.graph.blocks.iter_mut().enumerate() {
        let original = std::mem::take(&mut body.operations);
        let end = original.len();
        for (index, operation) in original.into_iter().enumerate() {
            if let Some(operations) = inserts.remove(&(block, index)) {
                body.operations.extend(operations);
            }
            body.operations
                .push(replacements.remove(&(block, index)).unwrap_or(operation));
        }
        if let Some(operations) = inserts.remove(&(block, end)) {
            body.operations.extend(operations);
        }
    }
    Ok(())
}
