//! `ISBERD` and `ISBEWR`, the internal stage buffer accesses.
//!
//! Both hold the address register at bits 24..32 and a byte offset at
//! 40..64; `ISBERD` writes bits 16..24 and `ISBEWR` stores bits 32..40.
//! Bit 75 selects a word (`.32`) rather than a byte (`.U8`), bits 76..78 the
//! region (0 the vertex map, 3 the attributes), bit 78 is `.SKEW` and bit 79
//! `.O`, an output-region access. Every write uses `.O`. A task program
//! can read a word from its output attributes.
//!
//! Geometry and tessellation stages read their vertex map, whose entry for
//! vertex i is i in the shared vertex model. Task and mesh programs talk to
//! the stage buffer as [`crate::mesh`] describes; translation keeps its
//! regions in workgroup memory, and the mesh epilogue copies them to the
//! mesh outputs, unless the program's attribute stores are proven to go
//! straight to the outputs ([`crate::mesh::AttributeStores`]).
use super::fields::Fields;
use super::integer::Destination;
use crate::ir::{Builder, MemorySpace, MemoryWidth, Opcode, Value};
use crate::stage_program::{InvalidAttribute, ZERO_REGISTER};
use crate::{InstructionContext, Stage};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
    Map,
    Attributes,
}

#[derive(Clone, Copy)]
enum Kind {
    Read {
        destination: Destination,
        output: bool,
    },
    Write(Value),
}

#[derive(Clone, Copy)]
pub(super) struct Access {
    kind: Kind,
    address: Value,
    address_register: u8,
    offset: u32,
    word: bool,
    region: Region,
    skew: bool,
}

/// The region field's value for the attribute region.
const ATTRIBUTE_REGION: u32 = 3;
/// The map byte offset whose word write sets the primitive count.
const PRIMITIVE_COUNT_OFFSET: u32 = 3;

pub(super) fn read(fields: &mut Fields) -> Option<Access> {
    let destination = Destination::ordinary(fields.gpr(16));
    let output = fields.bit(79);
    decode(
        fields,
        Kind::Read {
            destination,
            output,
        },
    )
}

pub(super) fn write(fields: &mut Fields) -> Option<Access> {
    let data = fields.gpr_value(32);
    fields.expect(79..80, 1)?;
    decode(fields, Kind::Write(data))
}

fn decode(fields: &mut Fields, kind: Kind) -> Option<Access> {
    let address_register = fields.gpr(24);
    let offset = fields.get(40..64);
    let word = fields.bit(75);
    let region = match fields.get(76..78) {
        0 => Region::Map,
        ATTRIBUTE_REGION => Region::Attributes,
        _ => return None,
    };
    let skew = fields.bit(78);
    Some(Access {
        kind,
        address: Value::gpr(address_register),
        address_register,
        offset,
        word,
        region,
        skew,
    })
}

impl Access {
    pub(super) fn written(self) -> Option<Value> {
        match self.kind {
            Kind::Read { destination, .. } => Some(destination.value(0)),
            Kind::Write(_) => None,
        }
    }

    pub(super) fn lower(
        self,
        builder: &mut Builder,
        context: &InstructionContext<'_>,
    ) -> Result<(), InvalidAttribute> {
        let stage = context.stage().stage();
        match (stage, self.kind, self.region) {
            (
                Stage::Geometry | Stage::TessellationControl | Stage::TessellationEvaluation,
                Kind::Read {
                    destination,
                    output: false,
                },
                Region::Map,
            ) if self.offset == 0 && !self.skew => {
                destination.write(builder, &[self.address]);
                Ok(())
            }
            (
                Stage::Task | Stage::Mesh,
                Kind::Read {
                    destination,
                    output,
                },
                Region::Attributes,
            ) if destination.value(0) != Value::Constant(0)
                && (!output || stage == Stage::Task && self.word && !self.skew) =>
            {
                let value = if output {
                    let address = self.byte_address(builder);
                    payload_word(builder, address)
                } else {
                    self.read_input(builder, stage)
                };
                destination.write(builder, &[value]);
                Ok(())
            }
            (Stage::Task | Stage::Mesh, Kind::Write(value), Region::Attributes) if self.word => {
                let space = if stage == Stage::Task {
                    MemorySpace::TaskPayload
                } else {
                    MemorySpace::MeshAttributes
                };
                let address = self.byte_address(builder);
                let index = builder.binary(Opcode::ShiftRightU32, address, Value::Constant(2));
                store(builder, space, index, value);
                Ok(())
            }
            (Stage::Mesh, Kind::Write(value), Region::Map) if !self.word => {
                let index = self.byte_address(builder);
                let byte = builder.binary(Opcode::BitwiseAnd, value, Value::Constant(0xff));
                store(builder, MemorySpace::MeshMap, index, byte);
                Ok(())
            }
            (Stage::Mesh, Kind::Write(value), Region::Map)
                if self.address_register == ZERO_REGISTER
                    && self.offset == PRIMITIVE_COUNT_OFFSET =>
            {
                store(
                    builder,
                    MemorySpace::MeshPrimitiveCount,
                    Value::Constant(0),
                    value,
                );
                Ok(())
            }
            _ => Err(InvalidAttribute),
        }
    }

    fn byte_address(self, builder: &mut Builder) -> Value {
        match self.address {
            Value::Constant(base) => Value::Constant(base.wrapping_add(self.offset)),
            address => builder.binary(Opcode::Add, address, Value::Constant(self.offset)),
        }
    }

    /// A task program's input region holds only its workgroup index. A mesh
    /// workgroup reads its own index at byte 0 and the task's output region
    /// elsewhere.
    fn read_input(self, builder: &mut Builder, stage: Stage) -> Value {
        let workgroup = builder.emit(
            Opcode::LoadInput {
                builtin: rspirv::spirv::BuiltIn::WorkgroupId,
                component: 0,
            },
            [],
        );
        if stage == Stage::Task {
            return workgroup;
        }
        let address = self.byte_address(builder);
        if address == Value::Constant(0) {
            return workgroup;
        }
        let payload = payload_word(builder, address);
        if matches!(address, Value::Constant(_)) {
            return payload;
        }
        let first = builder.binary(Opcode::CompareEqual, address, Value::Constant(0));
        builder.emit(Opcode::ConditionalSelect, [first, workgroup, payload])
    }
}

fn payload_word(builder: &mut Builder, address: Value) -> Value {
    let index = builder.binary(Opcode::ShiftRightU32, address, Value::Constant(2));
    builder.emit(
        Opcode::LoadMemory {
            space: MemorySpace::TaskPayload,
        },
        [index],
    )
}

fn store(builder: &mut Builder, space: MemorySpace, index: Value, value: Value) {
    builder.effect(
        Opcode::StoreMemory {
            space,
            width: MemoryWidth::Word,
        },
        [index, value],
    );
}
