//! Graphics stage input and output: `ALD`, `AST`, `IPA`, `OUT` and the stage
//! buffer accesses.
//!
//! Attribute offsets, per-patch addressing and the built-in attribute map are
//! those of Maxwell, so accesses lower through the shared attribute lowering.
//! `ALD` and `AST` hold the offset at bits 40..50, the word count less one at
//! 74..76, the per-patch flag at 76 and the physical-addressing flag at 77;
//! `IPA` holds the offset in words at 64..72.
use super::fields::Fields;
use super::integer::Destination;
use crate::cfg::Terminator;
use crate::ir::{Builder, Opcode, Value};
use crate::stage_program::{
    AccessKind, AttributeAccess, Interpolation, InvalidAttribute, ZERO_REGISTER,
};
use crate::{InstructionContext, Stage};

#[derive(Clone, Copy)]
pub(super) enum Instruction {
    Access(AttributeAccess),
    StageBuffer(super::stage_buffer::Access),
    /// `OUT` emits the current vertex, ends the primitive, or both, and
    /// returns the output handle that later `AST` and `OUT` instructions take.
    Output {
        destination: Destination,
        handle: Value,
        emit: bool,
        cut: bool,
    },
}

pub(super) fn load(fields: &mut Fields) -> Option<Instruction> {
    let register = fields.gpr(16);
    let index = fields.gpr(24);
    let vertex = fields.gpr(32);
    let output = fields.bit(79);
    access(fields, AccessKind::Load { output }, register, index, vertex)
}

pub(super) fn store(fields: &mut Fields) -> Option<Instruction> {
    let index = fields.gpr(24);
    let register = fields.gpr(32);
    let vertex = fields.gpr(64);
    access(fields, AccessKind::Store, register, index, vertex)
}

fn access(
    fields: &mut Fields,
    kind: AccessKind,
    register: u8,
    index: u8,
    vertex: u8,
) -> Option<Instruction> {
    let offset = fields.get(40..50) as u16;
    let count = fields.get(74..76) as u8 + 1;
    let patch = fields.bit(76);
    // Physical addressing names attribute storage rather than an attribute.
    fields.expect(77..78, 0)?;
    // A register index is legal only with `.P` or physical addressing, and
    // neither indexed form is supported.
    if index != ZERO_REGISTER {
        return None;
    }
    Some(Instruction::Access(AttributeAccess {
        kind,
        offset,
        count,
        patch,
        index: None,
        register,
        vertex,
    }))
}

/// `IPA` returns a perspective input divided by w, which the guest multiplies
/// by w itself. The header declares the input's interpolation. Bits 76..78
/// select the location, the default (0) or the centroid (1); the offset
/// location (2) is unsupported. Bits 78..80 select the frequency, pass,
/// constant or state (0 to 2), each of which reads the input the header
/// declares. The immediate form ignores bits 24..32; the uniform form (0x526)
/// adds a uniform register's byte address to the offset and sets bit 91, the
/// uniform datapath flag.
pub(super) fn interpolate(opcode: u32, fields: &mut Fields) -> Option<Instruction> {
    let register = fields.gpr(16);
    fields.expect(32..40, u32::from(ZERO_REGISTER))?;
    let offset = fields.get(64..72) as u16 * 4;
    let centroid = match fields.get(76..78) {
        0 => false,
        1 => true,
        _ => return None,
    };
    (fields.get(78..80) <= 2).then_some(())?;
    let index = if opcode == 0x526 {
        fields.expect(91..92, 1)?;
        let address = fields.uniform_value(24)?;
        (address != Value::Constant(0)).then_some(address)
    } else {
        fields.get(24..32);
        None
    };
    fields.expect(81..84, 7)?;
    Some(Instruction::Access(AttributeAccess {
        kind: AccessKind::Interpolate(Interpolation {
            multiplier: None,
            saturate: false,
            centroid,
        }),
        offset,
        count: 1,
        patch: false,
        index,
        register,
        vertex: ZERO_REGISTER,
    }))
}

/// `OUT` on stream zero, given as `RZ` or an immediate zero. The final form
/// (type 0) only marks the end of a geometry program.
pub(super) fn output(opcode: u32, fields: &mut Fields) -> Option<Instruction> {
    let destination = Destination::ordinary(fields.gpr(16));
    let handle = fields.gpr_value(24);
    match opcode {
        0x324 => fields.expect(32..40, u32::from(ZERO_REGISTER))?,
        _ => fields.expect(32..64, 0)?,
    }
    let kind = fields.get(78..80);
    Some(Instruction::Output {
        destination,
        handle,
        emit: kind & 1 != 0,
        cut: kind & 2 != 0,
    })
}

impl Instruction {
    /// The registers the instruction writes: a load's words, stopping at
    /// `RZ`, or a handle's destination.
    pub(super) fn written(self) -> Vec<crate::ir::Register> {
        let values = match self {
            Self::Access(AttributeAccess {
                kind: AccessKind::Store,
                ..
            }) => Vec::new(),
            Self::Access(access) => (0..access.count)
                .map(|word| Value::gpr(access.register.saturating_add(word)))
                .collect(),
            Self::StageBuffer(access) => access.written().into_iter().collect(),
            Self::Output { destination, .. } => vec![destination.value(0)],
        };
        values
            .into_iter()
            .filter_map(|value| match value {
                Value::Register(register) => Some(register),
                _ => None,
            })
            .collect()
    }

    /// Records the attributes the instruction reads or writes; an `IPA`
    /// indexed by a uniform register reads the `declared_inputs` of the
    /// fragment header.
    pub(super) fn usage(self, usage: &mut crate::Usage, stage: Stage, declared_inputs: u128) {
        match self {
            Self::Access(access) if access.uses_uniform_index() => {
                usage.uniform_indexed_input(access, declared_inputs);
            }
            Self::Access(access) => usage.attribute(access, stage),
            Self::StageBuffer(_) | Self::Output { .. } => {}
        }
    }

    pub(super) fn lower(
        self,
        builder: &mut Builder,
        context: Option<&InstructionContext<'_>>,
    ) -> Result<(), InvalidAttribute> {
        let context = context.ok_or(InvalidAttribute)?;
        match self {
            // Task and mesh programs reach their inputs and outputs only
            // through the stage buffer.
            Self::Access(_) if matches!(context.stage().stage(), Stage::Task | Stage::Mesh) => {
                Err(InvalidAttribute)
            }
            Self::Access(access) => crate::stage_program::lower_access(builder, access, context),
            Self::StageBuffer(access) => access.lower(builder, context),
            Self::Output {
                destination,
                handle,
                emit,
                cut,
            } => {
                if context.stage().stage() != Stage::Geometry {
                    return Err(InvalidAttribute);
                }
                if emit {
                    builder.effect(Opcode::EmitVertex, []);
                }
                if cut {
                    builder.effect(Opcode::EndPrimitive, []);
                }
                destination.write(builder, &[handle]);
                Ok(())
            }
        }
    }
}

/// `KILL` ends a fragment invocation without writing its outputs.
pub(super) fn kill(context: Option<&InstructionContext<'_>>) -> Option<Terminator> {
    context
        .is_some_and(|context| context.stage().stage() == Stage::Fragment)
        .then_some(Terminator::Discard)
}
