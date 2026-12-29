//! Special registers and transfers into uniform registers.
//!
//! Special-register indices share their numbering with Maxwell. The
//! registers with a host source in every stage are the lane, invocation,
//! workgroup and lane-mask registers. `S2R` also reads the fragment shading
//! rate, thread kill state, invocation ID (`0x11`), Y-direction (`0x12`) and
//! graphics invocation information (`0x1d`). Clocks and hardware identifiers
//! remain unsupported.
use super::Context;
use super::alu::File;
use super::fields::Fields;
use super::integer::Destination;
use super::memory::Width;
use crate::Stage;
use crate::ir::{Builder, Opcode, Value};
use rspirv::spirv::BuiltIn;

#[derive(Clone, Copy)]
pub(super) enum Instruction {
    Special {
        destination: Destination,
        register: u8,
    },
    /// `CS2R` of the zero register clears one register or an aligned pair.
    Clear { destination: Destination, count: u8 },
    /// A copy of one word or an aligned pair.
    Move {
        destination: Destination,
        sources: [Value; 2],
        count: u8,
    },
    /// `ULDC.U8`, `.S8`, `.U16` or `.S16`: the field of `width` at
    /// `bit_offset` in a constant word, zero- or sign-extended.
    ConstantField {
        destination: Destination,
        word: Value,
        bit_offset: u32,
        width: Width,
    },
    /// `R2UR` copies the first active invocation's register into a uniform
    /// register.
    ToUniform {
        destination: Destination,
        source: Value,
    },
}

pub(super) fn decode(opcode: u32, fields: &mut Fields) -> Option<Instruction> {
    Some(match opcode {
        0x919 | 0x9c3 => {
            let file = if opcode == 0x9c3 {
                File::Uniform
            } else {
                File::Ordinary
            };
            let destination = Destination::decode(fields, file)?;
            let register = fields.get(72..80) as u8;
            if !matches!(
                (opcode, register),
                (_, 0 | 0x12 | 0x1d | 32..=35 | 37..=39 | 56..=60)
                    | (0x919, 0x11 | 0x13 | 0x84)
            ) {
                return None;
            }
            Instruction::Special {
                destination,
                register,
            }
        }
        0x805 => {
            let destination = Destination::decode(fields, File::Ordinary)?;
            fields.expect(72..80, 255)?;
            let count = if fields.bit(80) { 2 } else { 1 };
            destination.is_aligned(count).then_some(())?;
            Instruction::Clear { destination, count }
        }
        0x882 | 0xc82 => {
            let destination = Destination::decode(fields, File::Uniform)?;
            let source = if opcode == 0x882 {
                Value::Constant(fields.get(32..64))
            } else {
                fields.expect(91..92, 1)?;
                fields.uniform_value(32)?
            };
            Instruction::Move {
                destination,
                sources: [source, Value::Constant(0)],
                count: 1,
            }
        }
        0xab9 => {
            let destination = Destination::decode(fields, File::Uniform)?;
            let width = Width::decode(fields.get(73..76))?;
            let offset = fields.get(38..54);
            let bank = fields.get(54..59);
            match width {
                Width::Words(count @ (1 | 2)) => {
                    destination.is_aligned(count).then_some(())?;
                    let source = super::fields::constant_word(bank, offset)?;
                    let Value::ConstantBuffer { slot, word } = source else {
                        return None;
                    };
                    if count == 2 && !word.is_multiple_of(2) {
                        return None;
                    }
                    Instruction::Move {
                        destination,
                        sources: [
                            source,
                            Value::ConstantBuffer {
                                slot,
                                word: word + 1,
                            },
                        ],
                        count,
                    }
                }
                Width::Words(_) => return None,
                // A byte or an aligned halfword of one word, extended to
                // 32 bits.
                Width::U8 | Width::S8 | Width::U16 | Width::S16 => {
                    let byte = offset % 4;
                    if matches!(width, Width::U16 | Width::S16) && !byte.is_multiple_of(2) {
                        return None;
                    }
                    Instruction::ConstantField {
                        destination,
                        word: super::fields::constant_word(bank, offset - byte)?,
                        bit_offset: byte * 8,
                        width,
                    }
                }
            }
        }
        0x3c2 => {
            let destination = Destination::decode(fields, File::Uniform)?;
            fields.expect(81..84, 7)?;
            Instruction::ToUniform {
                destination,
                source: fields.gpr_value(24),
            }
        }
        _ => return None,
    })
}

fn input(builder: &mut Builder, builtin: BuiltIn, component: u8) -> Value {
    builder.emit(Opcode::LoadInput { builtin, component }, [])
}

fn shading_rate(builder: &mut Builder, context: Context<'_>) -> Value {
    if !context.host.fragment_shading_rate
        || !context
            .graphics()
            .is_some_and(|graphics| graphics.stage().stage() == Stage::Fragment)
    {
        return Value::Constant(0x0001_0100);
    }
    let flags = input(builder, BuiltIn::ShadingRateKHR, 0);
    let width = builder.emit(
        Opcode::BitfieldExtractU32,
        [flags, Value::Constant(2), Value::Constant(2)],
    );
    let height = builder.binary(Opcode::BitwiseAnd, flags, Value::Constant(3));
    // The guest puts the dimensions in bytes 1 and 2.
    let width = builder.binary(Opcode::ShiftLeft, Value::Constant(1 << 8), width);
    let height = builder.binary(Opcode::ShiftLeft, Value::Constant(1 << 16), height);
    builder.binary(Opcode::BitwiseOr, width, height)
}

impl Instruction {
    pub(super) fn usage(self, stage: Stage) -> u32 {
        match self {
            Self::Special { register: 0x1d, .. }
                if matches!(stage, Stage::Vertex | Stage::Geometry) =>
            {
                crate::Usage::TOPOLOGY_CONSTANT
            }
            _ => 0,
        }
    }

    /// Whether the instruction reads the lane index, a lane mask or the
    /// first active lane's value.
    pub(super) fn reads_warp(self) -> bool {
        match self {
            Self::Special { register, .. } => matches!(register, 0 | 56..=60),
            Self::ToUniform { .. } => true,
            Self::Clear { .. } | Self::Move { .. } | Self::ConstantField { .. } => false,
        }
    }

    pub(super) fn lower(self, builder: &mut Builder, context: Context<'_>) {
        let subgroup_size = context.host.subgroup_size;
        match self {
            Self::Special {
                destination,
                register,
            } => {
                use BuiltIn::*;
                let value = match register {
                    0 => {
                        let lane = input(builder, SubgroupLocalInvocationId, 0);
                        if subgroup_size <= 32 {
                            lane
                        } else {
                            builder.binary(Opcode::BitwiseAnd, lane, Value::Constant(31))
                        }
                    }
                    0x11 => input(builder, InvocationId, 0),
                    0x12 => Value::Constant(1f32.to_bits()),
                    // Only surviving invocations execute `S2R` after `OpKill`.
                    0x13 => Value::Constant(0),
                    0x1d => context.graphics().map_or(Value::Constant(0), |graphics| {
                        graphics.invocation_info(builder)
                    }),
                    32 => {
                        let x = input(builder, LocalInvocationId, 0);
                        let y = input(builder, LocalInvocationId, 1);
                        let z = input(builder, LocalInvocationId, 2);
                        let y = builder.binary(Opcode::ShiftLeft, y, Value::Constant(16));
                        let z = builder.binary(Opcode::ShiftLeft, z, Value::Constant(26));
                        let yz = builder.binary(Opcode::BitwiseOr, y, z);
                        builder.binary(Opcode::BitwiseOr, x, yz)
                    }
                    33..=35 => input(builder, LocalInvocationId, register - 33),
                    37..=39 => input(builder, WorkgroupId, register - 37),
                    0x84 => shading_rate(builder, context),
                    _ => {
                        let builtin = [
                            SubgroupEqMask,
                            SubgroupLtMask,
                            SubgroupLeMask,
                            SubgroupGtMask,
                            SubgroupGeMask,
                        ][usize::from(register - 56)];
                        crate::subgroup_mask::subgroup_word(
                            builder,
                            subgroup_size,
                            |builder, component| input(builder, builtin, component),
                        )
                    }
                };
                destination.write(builder, &[value]);
            }
            Self::Clear { destination, count } => {
                destination.write(builder, &vec![Value::Constant(0); usize::from(count)]);
            }
            Self::Move {
                destination,
                sources,
                count,
            } => destination.write(builder, &sources[..usize::from(count)]),
            Self::ConstantField {
                destination,
                word,
                bit_offset,
                width,
            } => {
                let value =
                    super::memory::extract_field(builder, word, Value::Constant(bit_offset), width);
                destination.write(builder, &[value]);
            }
            Self::ToUniform {
                destination,
                source,
            } => {
                let value = super::subgroup::first_active(builder, source, subgroup_size);
                destination.write(builder, &[value]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_invocation_info_and_marks_topology_usage() {
        // Exact S2R R0, SR_INVOCATION_INFO (0x1d) observed in Donkey Kong Bananza.
        let mut fields = Fields::new([0x0000_0000_0000_7919, 0x001e_2200_0000_1d00]);
        let opcode = fields.get(0..12);
        fields.predicate(12, 15);
        let instruction = decode(opcode, &mut fields).expect("SR_INVOCATION_INFO must decode");
        assert_eq!(
            instruction.usage(Stage::Geometry),
            crate::Usage::TOPOLOGY_CONSTANT
        );
        assert_eq!(
            instruction.usage(Stage::Vertex),
            crate::Usage::TOPOLOGY_CONSTANT
        );
        assert_eq!(instruction.usage(Stage::Fragment), 0);

        for sr in [0x11u64, 0x12, 0x1d] {
            let mut f = Fields::new([0x0000_0000_0000_7919, sr << 8]);
            let op = f.get(0..12);
            f.predicate(12, 15);
            assert!(decode(op, &mut f).is_some(), "S2R SR {sr:#x} must decode");
        }
    }
}
