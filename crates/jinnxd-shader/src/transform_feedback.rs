use super::ir::{Attribute, Builder, Opcode, Value};
use super::spirv::ShaderError;
use super::{GeneratedResourceRole, HostCapabilities, ResourceRegistry, TransformFeedback};
use rspirv::spirv::BuiltIn;

pub(crate) fn reserve(registry: &mut ResourceRegistry) {
    for buffer in 0..4 {
        registry.generated_resource(GeneratedResourceRole::TransformFeedback(buffer), true);
    }
}

fn support(b: &mut Builder, word: u32) -> Value {
    b.emit(Opcode::LoadSupport, [Value::Constant(word)])
}

fn input(b: &mut Builder, builtin: BuiltIn) -> Value {
    b.emit(
        Opcode::LoadInput {
            builtin,
            component: 0,
        },
        [],
    )
}

fn output(b: &mut Builder, location: u8, host: &HostCapabilities) -> Result<Value, ShaderError> {
    let offset = u32::from(location) * 4;
    let (attribute, component) = match offset {
        0x64 => (Attribute::BuiltIn(BuiltIn::Layer), 0),
        0x68 if host.viewport_index_vertex_tessellation => {
            (Attribute::BuiltIn(BuiltIn::ViewportIndex), 0)
        }
        0x6c => (Attribute::BuiltIn(BuiltIn::PointSize), 0),
        0x70..=0x7c => (
            Attribute::BuiltIn(BuiltIn::Position),
            ((offset - 0x70) / 4) as u8,
        ),
        0x80..=0x27c => (
            Attribute::User(((offset - 0x80) / 16) as u8),
            ((offset / 4) & 3) as u8,
        ),
        0x2c0..=0x2dc => (
            Attribute::BuiltIn(BuiltIn::ClipDistance),
            ((offset - 0x2c0) / 4) as u8,
        ),
        0x3a0 if host.viewport_mask => (Attribute::BuiltIn(BuiltIn::ViewportMaskNV), 0),
        0x280..=0x2bc | 0x2e8 | 0x300..=0x39c => {
            return Err(ShaderError::UnsupportedState(
                "fixed-function emulated feedback varying",
            ));
        }
        _ => {
            let name = match offset {
                0x60 => Some(("PrimitiveId", false)),
                0x68 => Some(("ViewportIndex", true)),
                0x2e0 | 0x2e4 => Some(("PointCoord", false)),
                0x2f0 | 0x2f4 => Some(("TessellationCoord", false)),
                0x2f8 => Some(("InstanceId", false)),
                0x2fc => Some(("VertexId", false)),
                0x3a0 => Some(("ViewportMask", true)),
                0x3fc => Some(("FrontFacing", false)),
                _ => None,
            };
            let message = match name {
                Some((name, false)) => {
                    format!("Attribute offset 0x{offset:X} ({name}) is not valid for stage Vertex.")
                }
                Some((name, true)) => format!(
                    "Attribute offset 0x{offset:X} ({name}) is not supported by the host for stage Vertex."
                ),
                None => format!("Attribute offset 0x{offset:X} is not valid."),
            };
            b.warnings.push(message);
            return Ok(Value::Constant(0));
        }
    };
    Ok(b.emit(
        Opcode::LoadAttribute {
            attribute,
            component,
            output: true,
        },
        [],
    ))
}

/// Append the transform feedback stores at vertex return, before position transformation.
pub(crate) fn append(
    b: &mut Builder,
    feedback: &TransformFeedback,
    host: &HostCapabilities,
    registry: &mut ResourceRegistry,
) -> Result<(), ShaderError> {
    let TransformFeedback::Enabled(buffers) = feedback else {
        return Ok(());
    };
    reserve(registry);
    let vertex_count = support(b, 344);
    for (index, buffer) in buffers.iter().enumerate() {
        let base_offset = support(b, 340 + index as u32);
        let base_vertex = input(b, BuiltIn::BaseVertex);
        let base_instance = input(b, BuiltIn::BaseInstance);
        let vertex_index = input(b, BuiltIn::VertexIndex);
        let instance_index = input(b, BuiltIn::InstanceIndex);
        let vertex = b.binary(Opcode::Subtract, vertex_index, base_vertex);
        let place = b.binary(Opcode::Subtract, instance_index, base_instance);
        let first_instance_id = support(b, crate::stage_program::FIRST_INSTANCE_ID);
        let instance = b.binary(Opcode::Add, place, first_instance_id);
        let instance_base = b.binary(Opcode::Multiply, instance, vertex_count);
        let output_vertex = b.binary(Opcode::Add, instance_base, vertex);
        let stride = Value::Constant(((buffer.stride() as i32) / 4) as u32);
        let vertex_offset = b.binary(Opcode::Multiply, output_vertex, stride);
        let base_offset = b.binary(Opcode::Add, base_offset, vertex_offset);
        let binding = registry
            .generated_resource(GeneratedResourceRole::TransformFeedback(index as u8), true);
        for (word, &location) in buffer.locations().iter().enumerate() {
            if location == 0xff {
                continue;
            }
            let offset = b.binary(Opcode::Add, base_offset, Value::Constant(word as u32));
            let value = output(b, location, host)?;
            b.effect(
                Opcode::StoreStorage {
                    binding: binding.binding,
                    volatility: crate::ir::Volatility::Plain,
                },
                [offset, value],
            );
        }
    }
    Ok(())
}
