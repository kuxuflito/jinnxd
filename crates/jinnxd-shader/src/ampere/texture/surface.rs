//! Surface loads, stores and atomics.
use super::{
    Form, Handle, Instruction, Kind, Operands, SurfaceLayout, ZERO_REGISTER, binding, register,
    shape, texture,
};
use crate::ampere::fields::Fields;
use crate::ampere::integer::Destination;
use crate::ir::{
    AtomicOperation, Builder, ImageAtomicOperation, Opcode, TextureBinding, TextureInstruction,
    TextureKind, Value,
};
use rspirv::spirv::{Dim, ImageFormat};

/// The surface dimension field at bits 61..64.
fn surface_dimension(code: u32) -> Option<(Dim, u8, bool)> {
    Some(match code {
        0 => (Dim::Dim2D, 1, false),
        1 => (Dim::DimBuffer, 1, false),
        2 => (Dim::Dim2D, 1, true),
        3 => (Dim::Dim2D, 2, false),
        4 => (Dim::Dim2D, 2, true),
        5 => (Dim::Dim3D, 3, false),
        _ => return None,
    })
}

/// Formats of sized accesses by memory type; the x coordinate of a
/// byte-addressed access is shifted by the element size.
const SIZED: [(ImageFormat, u32); 7] = [
    (ImageFormat::R8ui, 0),
    (ImageFormat::R8i, 0),
    (ImageFormat::R16ui, 1),
    (ImageFormat::R16i, 1),
    (ImageFormat::R32ui, 2),
    (ImageFormat::Rg32ui, 3),
    (ImageFormat::Rgba32ui, 4),
];

pub(super) fn decode(opcode: u32, fields: &mut Fields) -> Option<Instruction> {
    let (base, binding, handle) = surface_binding(opcode, fields)?;
    let (dimension, coordinates, array) = surface_dimension(fields.get(61..64))?;
    // `.TRAP` faults an out-of-bounds access and `.IGN` drops it; the host
    // drops it in both cases.
    fields.bit(60);
    // Any ordering executes as a coherent access; eviction is a hint.
    let order = fields.get(77..81);
    matches!(order, 0 | 4 | 5 | 7 | 10).then_some(())?;
    (fields.get(84..87) <= 5).then_some(())?;
    let mut texture = texture(TextureKind::Load, binding, 1);
    texture.shape = Some(shape(dimension, array));
    texture.coherent = order != 0;
    let mut layout = SurfaceLayout {
        coordinates,
        array,
        handle,
        byte_shift: None,
        widened: coordinates == 1 && dimension != Dim::DimBuffer,
    };
    let kind = match base {
        0x998 | 0x99a | 0x99c | 0x99e => access(base, fields, &mut texture, &mut layout)?,
        0x394 | 0x396 | 0x3a0 => atomic_kind(base, fields, &mut texture, &mut layout)?,
        _ => return None,
    };
    Some(Instruction {
        kind,
        texture,
        operands: Operands::new(
            fields.gpr(24),
            ZERO_REGISTER,
            [u8::from(array) + coordinates, 0],
            false,
            Handle::Bound,
            0,
        )?,
    })
}

/// The bindless opcode of a surface instruction, its surface and, unless
/// bound, its handle: the register at bits 64..72 of a bindless form or the
/// uniform register of a uniform form.
fn surface_binding(
    opcode: u32,
    fields: &mut Fields,
) -> Option<(u32, TextureBinding, Option<Value>)> {
    let base = match opcode {
        0x593 | 0xf93 => 0x394,
        0x595 | 0xf95 => 0x396,
        0x59f | 0xf9f => 0x3a0,
        0xb97..=0xb9d => opcode - 0x1ff,
        0xf97..=0xf9d => opcode - 0x5ff,
        other => {
            fields.expect(40..60, 0)?;
            return Some((
                other,
                TextureBinding::Bindless,
                Some(register(fields.gpr(64), 0)),
            ));
        }
    };
    let form = if opcode >> 9 == 7 {
        Form::Uniform
    } else {
        Form::Bound
    };
    let (binding, handle) = binding(fields, form)?;
    fields.expect(64..72, 0)?;
    let handle = match handle {
        Handle::Uniform(index) => Some(Value::uniform(index)),
        Handle::Bound | Handle::Register => None,
    };
    Some((base, binding, handle))
}

/// `SULD` and `SUST`, formatted (`.P`) or sized (`.D`).
fn access(
    base: u32,
    fields: &mut Fields,
    texture: &mut TextureInstruction,
    layout: &mut SurfaceLayout,
) -> Option<Kind> {
    let (count, narrow) = if matches!(base, 0x998 | 0x99c) {
        // Formatted accesses name the first one, two or four components.
        texture.mask = fields.get(72..76) as u8;
        matches!(texture.mask, 0x1 | 0x3 | 0xf).then_some(())?;
        (texture.mask.count_ones() as u8, None)
    } else {
        sized(fields, texture, layout)?
    };
    if matches!(base, 0x998 | 0x99a) {
        fields.expect(81..84, 7)?;
        let destination = fields.gpr(16);
        Destination::ordinary(destination)
            .is_aligned(count)
            .then_some(())?;
        return Some(Kind::SurfaceLoad {
            destination,
            narrow,
            layout: *layout,
        });
    }
    no_result(fields)?;
    texture.kind = TextureKind::Store;
    let data = fields.gpr(32);
    Destination::ordinary(data)
        .is_aligned(count)
        .then_some(())?;
    Some(Kind::SurfaceStore {
        data,
        count,
        layout: *layout,
    })
}

/// An access without a result names the zero register or register 0.
fn no_result(fields: &mut Fields) -> Option<()> {
    fields
        .expect(16..24, 0)
        .or_else(|| fields.expect(16..24, 255))
}

fn image_atomic(code: u32, signed: bool) -> Option<ImageAtomicOperation> {
    use AtomicOperation::*;
    use ImageAtomicOperation::*;
    Some(match code {
        0 => Word(Add),
        1 => Word(if signed { MinS32 } else { MinU32 }),
        2 => Word(if signed { MaxS32 } else { MaxU32 }),
        5 => Word(And),
        6 => Word(Or),
        7 => Word(Xor),
        8 => Word(Exchange),
        _ => return None,
    })
}

/// The word count and narrowing of a sized access, from its memory type.
fn sized(
    fields: &mut Fields,
    texture: &mut TextureInstruction,
    layout: &mut SurfaceLayout,
) -> Option<(u8, Option<(u32, bool)>)> {
    let byte_address = fields.bit(72);
    let size = fields.get(73..76) as usize;
    let &(format, shift) = SIZED.get(size)?;
    texture.format = format;
    let count = [1, 1, 1, 1, 1, 2, 4][size];
    texture.mask = (1 << count) - 1;
    layout.byte_shift = byte_address.then_some(shift);
    let narrow = (size < 4).then_some((if size < 2 { 8 } else { 16 }, size & 1 != 0));
    Some((count, narrow))
}

/// `SUATOM` and `SURED`: a word atomic, a compare-and-swap, or a reduction
/// without a result.
fn atomic_kind(
    base: u32,
    fields: &mut Fields,
    texture: &mut TextureInstruction,
    layout: &mut SurfaceLayout,
) -> Option<Kind> {
    let byte_address = fields.bit(72);
    let signed = match fields.get(73..76) {
        0 => false,
        1 => true,
        _ => return None,
    };
    layout.byte_shift = byte_address.then_some(2);
    texture.format = if signed {
        ImageFormat::R32i
    } else {
        ImageFormat::R32ui
    };
    let compare = base == 0x396;
    let operation = if compare {
        ImageAtomicOperation::CompareExchange
    } else {
        let width = if base == 0x3a0 { 3 } else { 4 };
        image_atomic(fields.get(87..87 + width), signed)?
    };
    texture.kind = TextureKind::Atomic(operation);
    let destination = if base == 0x3a0 {
        no_result(fields)?;
        None
    } else {
        fields.expect(81..84, 7)?;
        Some(fields.gpr(16))
    };
    // A compare-and-swap reads the comparison and value as a pair.
    let data = fields.gpr(32);
    Destination::ordinary(data)
        .is_aligned(if compare { 2 } else { 1 })
        .then_some(())?;
    Some(Kind::SurfaceAtomic {
        destination,
        data,
        compare,
        layout: *layout,
    })
}

pub(super) fn load(
    builder: &mut Builder,
    texture: TextureInstruction,
    destination: u8,
    narrow: Option<(u32, bool)>,
    layout: SurfaceLayout,
    next: &mut impl FnMut() -> Value,
) {
    let sources = surface_sources(builder, layout, next);
    let count = texture.mask.count_ones() as usize;
    let mut results = builder.emit_many(Opcode::Texture(texture), count, sources);
    if let Some((bits, signed)) = narrow {
        let opcode = if signed {
            Opcode::BitfieldExtractS32
        } else {
            Opcode::BitfieldExtractU32
        };
        results[0] = builder.emit(
            opcode,
            [results[0], Value::Constant(0), Value::Constant(bits)],
        );
    }
    Destination::ordinary(destination).write(builder, &results);
}

pub(super) fn store(
    builder: &mut Builder,
    texture: TextureInstruction,
    data: u8,
    count: u8,
    layout: SurfaceLayout,
    next: &mut impl FnMut() -> Value,
) {
    let mut sources = surface_sources(builder, layout, next);
    sources.extend((0..count).map(|offset| register(data, offset)));
    builder.effect(Opcode::Texture(texture), sources);
}

pub(super) fn atomic(
    builder: &mut Builder,
    texture: TextureInstruction,
    destination: Option<u8>,
    data: u8,
    compare: bool,
    layout: SurfaceLayout,
    next: &mut impl FnMut() -> Value,
) {
    let mut sources = surface_sources(builder, layout, next);
    sources.push(register(data, 0));
    if compare {
        sources.push(register(data, 1));
    }
    let value = builder.emit(Opcode::Texture(texture), sources);
    if let Some(destination) = destination {
        Destination::ordinary(destination).write(builder, &[value]);
    }
}

fn surface_sources(
    builder: &mut Builder,
    layout: SurfaceLayout,
    next: &mut impl FnMut() -> Value,
) -> Vec<Value> {
    let mut sources = Vec::new();
    sources.extend(layout.handle);
    let first = sources.len();
    sources.extend((0..layout.coordinates).map(|_| next()));
    if layout.widened {
        sources.push(Value::Constant(0));
    }
    if layout.array {
        sources.push(next());
    }
    if let Some(shift) = layout.byte_shift {
        sources[first] = builder.binary(
            Opcode::ShiftRightS32,
            sources[first],
            Value::Constant(shift),
        );
    }
    sources
}
