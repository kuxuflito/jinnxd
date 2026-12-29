//! Sampling, fetches, gathers, gradients and LOD and size queries.
use super::{
    Context, Form, Instruction, Kind, Layout, Operands, ZERO_REGISTER, binding, destination_pair,
    dimension, half_results, hints, shape, texture, write_pair,
};
use crate::TextureShape;
use crate::ampere::fields::Fields;
use crate::ampere::integer::Destination;
use crate::ir::{
    Builder, Opcode, TextureBinding, TextureInstruction, TextureKind, TextureLod, TextureOffset,
    Value,
};
use rspirv::spirv::Dim;

/// LOD queries return fixed-point values with eight fraction bits.
const LOD_SCALE: f32 = 256.0;

/// A sampling instruction as the fields of its family refine it.
struct Sampling {
    texture: TextureInstruction,
    layout: Layout,
    dimension: Dim,
    multisample: bool,
    half: bool,
}

pub(super) fn decode(
    opcode: u32,
    fields: &mut Fields,
    context: Context<'_>,
) -> Option<Instruction> {
    let (binding, handle) = binding(fields, Form::of(opcode)?)?;
    let bindless = handle.is_operand();
    let mask = fields.get(72..76) as u8;
    let scalar = fields.bit(60);
    let (dimension, coordinates, array) = dimension(fields.get(61..64))?;
    let first = fields.gpr(24);
    let second = fields.gpr(32);
    let mut sampling = Sampling {
        texture: texture(TextureKind::Sample, binding, mask),
        layout: Layout {
            coordinates,
            array,
            bindless,
            level: false,
            clamp_level: false,
            sample: false,
            offsets: 0,
            reference: false,
            gradients: false,
        },
        dimension,
        multisample: false,
        half: false,
    };
    match opcode & 0x1ff {
        0x160 | 0x161 => sampling.sample(fields)?,
        0x166 | 0x167 => sampling.fetch(fields, context)?,
        0x163 | 0x164 => sampling.gather(fields)?,
        0x169 | 0x16a => {
            let destinations = destination_pair(fields, mask, false)?;
            let leading = u8::from(array) + coordinates;
            let counts = [leading, u8::from(bindless)];
            let operands = Operands::new(first, second, counts, scalar, handle, leading)?;
            return sampling.query_lod(fields, destinations, operands);
        }
        _ => sampling.gradient(fields, scalar)?,
    }
    hints(fields)?;
    let destinations = destination_pair(fields, mask, sampling.half)?;
    let counts = sampling.layout.counts();
    // The handle leads a gradient list and follows the coordinates otherwise.
    let position = if sampling.layout.gradients {
        0
    } else {
        counts[0]
    };
    let operands = Operands::new(first, second, counts, scalar, handle, position)?;
    let mut texture = sampling.texture;
    texture.shape = Some(TextureShape {
        dimension: sampling.dimension,
        array,
        multisample: sampling.multisample,
        shadow: sampling.layout.reference,
    });
    Some(Instruction {
        kind: Kind::Sample {
            destinations,
            layout: sampling.layout,
            half: sampling.half,
        },
        texture,
        operands,
    })
}

impl Sampling {
    /// `TEX`: an implicit, explicit or biased LOD and an optional depth
    /// reference.
    fn sample(&mut self, fields: &mut Fields) -> Option<()> {
        let offset = fields.bit(76);
        // The derivative hint changes no result.
        fields.bit(77);
        self.layout.reference = fields.bit(78);
        let lod = fields.get(87..90);
        self.texture.lod = match lod {
            0 => TextureLod::Implicit,
            1 | 3 => TextureLod::Level,
            2 => TextureLod::Bias,
            _ => return None,
        };
        self.layout.level = matches!(lod, 2 | 3);
        self.half = half_results(fields)?;
        self.single_offset(offset)
    }

    /// `TLD`: an explicit level or a multisample fetch; a one-dimensional
    /// fetch from a buffer texture becomes a texel buffer fetch.
    fn fetch(&mut self, fields: &mut Fields, context: Context<'_>) -> Option<()> {
        let offset = fields.bit(76);
        // `.CL` clamps the level to the texture's levels, which level zero
        // already satisfies.
        let clamp = fields.bit(77);
        self.multisample = fields.bit(78);
        self.half = half_results(fields)?;
        self.texture.kind = TextureKind::Fetch;
        let lod = fields.get(87..90);
        if !matches!(lod, 1 | 3) {
            return None;
        }
        self.texture.lod = TextureLod::Level;
        self.layout.level = lod == 3;
        self.layout.clamp_level = clamp && lod == 3;
        if self.multisample && (lod != 1 || self.dimension != Dim::Dim2D) {
            return None;
        }
        self.layout.sample = self.multisample;
        self.single_offset(offset)?;
        let layout = self.layout;
        let takes_buffer =
            layout.coordinates == 1 && !layout.array && lod == 1 && !self.multisample && !offset;
        self.texture.shape_from_texture = takes_buffer && !layout.bindless;
        if takes_buffer && (layout.bindless || captured_buffer(context, self.texture.binding)) {
            self.dimension = Dim::DimBuffer;
        }
        Some(())
    }

    /// `TLD4`: one component, or the depth comparison, of four texels.
    fn gather(&mut self, fields: &mut Fields) -> Option<()> {
        let offsets = fields.get(76..78);
        if offsets == 3
            || (offsets != 0 && self.dimension == Dim::DimCube)
            || self.dimension == Dim::Dim3D
        {
            return None;
        }
        self.layout.offsets = offsets as u8;
        self.texture.offset = match offsets {
            0 => TextureOffset::None,
            1 => TextureOffset::Single,
            _ => TextureOffset::Four,
        };
        self.layout.reference = fields.bit(78);
        self.half = half_results(fields)?;
        let component = fields.get(87..89) as u8;
        fields.expect(89..90, 0)?;
        self.texture.kind = TextureKind::Gather {
            component: (!self.layout.reference).then_some(component),
        };
        Some(())
    }

    /// `TXD`: explicit gradients; it has no scalar form.
    fn gradient(&mut self, fields: &mut Fields, scalar: bool) -> Option<()> {
        // Only 1D and 2D textures, arrayed or not, take gradients.
        if scalar || self.dimension != Dim::Dim2D {
            return None;
        }
        let offset = fields.bit(76);
        self.layout.gradients = true;
        self.texture.lod = TextureLod::Grad;
        self.single_offset(offset)
    }

    /// One packed texel offset, which cube textures do not take.
    fn single_offset(&mut self, offset: bool) -> Option<()> {
        if !offset {
            return Some(());
        }
        if self.dimension == Dim::DimCube {
            return None;
        }
        self.layout.offsets = 1;
        self.texture.offset = TextureOffset::Single;
        Some(())
    }

    /// `TMML`: the LOD a sample at the coordinates would use.
    fn query_lod(
        self,
        fields: &mut Fields,
        destinations: [u8; 2],
        operands: Operands,
    ) -> Option<Instruction> {
        fields.bit(77);
        if self.dimension == Dim::DimBuffer {
            return None;
        }
        fields.bit(90);
        Some(Instruction {
            kind: Kind::QueryLod {
                destinations,
                layout: self.layout,
            },
            texture: TextureInstruction {
                kind: TextureKind::QueryLod,
                shape: Some(shape(self.dimension, self.layout.array)),
                ..self.texture
            },
            operands,
        })
    }
}

impl Layout {
    /// Operand counts of the two vectors before any scalar split.
    fn counts(self) -> [u8; 2] {
        if self.gradients {
            // TXD packs the array index and offset into one register after
            // the coordinates and reads interleaved gradients second.
            let packed = u8::from(self.array || self.offsets != 0);
            return [
                u8::from(self.bindless) + self.coordinates + packed,
                2 * self.coordinates,
            ];
        }
        [
            u8::from(self.array) + self.coordinates,
            u8::from(self.bindless)
                + u8::from(self.level || self.sample)
                + self.offsets
                + u8::from(self.reference),
        ]
    }
}

fn captured_buffer(context: Context<'_>, binding: TextureBinding) -> bool {
    let TextureBinding::Guest(key) = binding else {
        return false;
    };
    context
        .resources
        .texture(key)
        .is_ok_and(|state| state.dimension == Dim::DimBuffer)
}

pub(super) fn query(opcode: u32, fields: &mut Fields) -> Option<Instruction> {
    let (binding, handle) = binding(fields, Form::of(opcode)?)?;
    let bindless = handle.is_operand();
    // Only the dimension query is supported.
    fields.expect(62..64, 0)?;
    let mask = fields.get(72..76) as u8;
    let destinations = destination_pair(fields, mask, false)?;
    fields.bit(90);
    let mut texture = texture(TextureKind::QuerySize, binding, mask);
    texture.shape = bindless.then_some(shape(
        if mask & 4 == 0 {
            Dim::Dim2D
        } else {
            Dim::Dim3D
        },
        false,
    ));
    Some(Instruction {
        kind: Kind::QuerySize { destinations },
        texture,
        operands: Operands::new(
            fields.gpr(24),
            ZERO_REGISTER,
            [u8::from(bindless) + 1, 0],
            false,
            handle,
            0,
        )?,
    })
}

/// Signed offsets of `width` bits packed from `start` in steps of `stride`.
fn unpack_offsets(
    builder: &mut Builder,
    sources: &mut Vec<Value>,
    packed: &[Value],
    count: usize,
    stride: u32,
    width: u32,
) {
    for index in 0..count {
        let word = packed[index / 4];
        sources.push(builder.emit(
            Opcode::BitfieldExtractS32,
            [
                word,
                Value::Constant((index as u32 % 4) * stride),
                Value::Constant(width),
            ],
        ));
    }
}

pub(super) fn lower(
    builder: &mut Builder,
    texture: TextureInstruction,
    destinations: [u8; 2],
    layout: Layout,
    half: bool,
    next: &mut impl FnMut() -> Value,
) {
    let sources = if layout.gradients {
        gradient_sources(builder, layout, next)
    } else {
        sample_sources(builder, texture, layout, next)
    };
    let count = texture.mask.count_ones() as usize;
    if count == 0 {
        return;
    }
    let results = builder.emit_many(Opcode::Texture(texture), count, sources);
    if !half {
        write_pair(builder, destinations, &results);
        return;
    }
    // Each register holds two components, the first in its low half.
    for (register, lanes) in destinations.into_iter().zip(results.chunks(2)) {
        let high = lanes.get(1).copied().unwrap_or(Value::Constant(0));
        let packed = builder.emit(Opcode::PackF16, [lanes[0], high]);
        Destination::ordinary(register).write(builder, &[packed]);
    }
}

/// The shared operand order of a `TXD`: its array index and offsets are
/// packed into one register and its gradients interleaved.
fn gradient_sources(
    builder: &mut Builder,
    layout: Layout,
    next: &mut impl FnMut() -> Value,
) -> Vec<Value> {
    let mut sources = Vec::new();
    if layout.bindless {
        sources.push(next());
    }
    sources.extend((0..layout.coordinates).map(|_| next()));
    if layout.coordinates == 1 {
        sources.push(Value::Constant(0));
    }
    let packed = (layout.array || layout.offsets != 0).then(&mut *next);
    if layout.array {
        let packed = packed.expect("an array index is packed");
        sources.push(builder.binary(Opcode::BitwiseAnd, packed, Value::Constant(0xffff)));
    }
    // The guest interleaves the gradients by axis: dP/dx then dP/dy of each
    // coordinate. The shared order is every dP/dx, then every dP/dy.
    let gradients: Vec<_> = (0..2 * layout.coordinates).map(|_| next()).collect();
    for derivative in 0..2 {
        sources.extend(gradients.iter().skip(derivative).step_by(2));
        if layout.coordinates == 1 {
            sources.push(Value::Constant(0));
        }
    }
    if layout.offsets != 0 {
        let packed = packed.expect("an offset is packed");
        let shifted = builder.binary(Opcode::ShiftRightU32, packed, Value::Constant(16));
        let count = usize::from(layout.coordinates);
        unpack_offsets(builder, &mut sources, &[shifted], count, 4, 4);
        if count == 1 {
            sources.push(Value::Constant(0));
        }
    }
    sources
}

/// The shared operand order of a sample, fetch or gather.
fn sample_sources(
    builder: &mut Builder,
    texture: TextureInstruction,
    layout: Layout,
    next: &mut impl FnMut() -> Value,
) -> Vec<Value> {
    let mut sources = Vec::new();
    let layer = layout.array.then(&mut *next);
    let coordinates: Vec<_> = (0..layout.coordinates).map(|_| next()).collect();
    if layout.bindless {
        sources.push(next());
    }
    sources.extend(coordinates);
    let buffer = texture
        .shape
        .is_some_and(|shape| shape.dimension == Dim::DimBuffer);
    if layout.coordinates == 1 && !buffer {
        sources.push(Value::Constant(0));
    }
    sources.extend(layer);
    let mut level = (layout.level || layout.sample).then(&mut *next);
    if layout.clamp_level
        && let Some(requested) = level
    {
        level = Some(clamped_level(builder, texture, layout, &sources, requested));
    }
    let packed: Vec<_> = (0..layout.offsets).map(|_| next()).collect();
    if layout.reference {
        sources.push(next());
    }
    let gather = matches!(texture.kind, TextureKind::Gather { .. });
    if !buffer && !gather && texture.lod != TextureLod::Implicit {
        sources.push(level.unwrap_or(Value::Constant(0)));
    }
    if !packed.is_empty() {
        let spatial = usize::from(layout.coordinates);
        // A gather reads four offset vectors of six bits from two registers;
        // other forms one vector of four bits.
        let (vectors, stride, width) = if gather && packed.len() == 2 {
            (4, 8, 6)
        } else if gather {
            (1, 8, 6)
        } else {
            (1, 4, 4)
        };
        unpack_offsets(
            builder,
            &mut sources,
            &packed,
            spatial * vectors,
            stride,
            width,
        );
        if spatial == 1 {
            sources.extend((0..vectors).map(|_| Value::Constant(0)));
        }
    }
    sources
}

/// A fetch level clamped to the levels of the texture, whose handle, when it
/// is an operand, leads `sources`.
fn clamped_level(
    builder: &mut Builder,
    texture: TextureInstruction,
    layout: Layout,
    sources: &[Value],
    level: Value,
) -> Value {
    let query = TextureInstruction {
        kind: TextureKind::QueryLevels,
        lod: TextureLod::Level,
        offset: TextureOffset::None,
        mask: 1,
        ..texture
    };
    let handle = layout.bindless.then(|| sources[0]);
    let levels = builder.emit(
        Opcode::Texture(query),
        handle
            .into_iter()
            .chain([Value::Constant(0)])
            .collect::<Vec<_>>(),
    );
    let last = builder.binary(Opcode::Add, levels, Value::Constant(u32::MAX));
    builder.emit(Opcode::ClampS32, [level, Value::Constant(0), last])
}

/// Writes each requested LOD component: the host's two LODs in fixed point
/// and in swapped order, and zero for the third and fourth.
pub(super) fn lower_query_lod(
    builder: &mut Builder,
    texture: TextureInstruction,
    destinations: [u8; 2],
    layout: Layout,
    next: &mut impl FnMut() -> Value,
) {
    let layer = layout.array.then(&mut *next);
    let mut sources: Vec<_> = (0..layout.coordinates).map(|_| next()).collect();
    if layout.bindless {
        sources.insert(0, next());
    }
    if layout.coordinates == 1 {
        sources.push(Value::Constant(0));
    }
    sources.extend(layer);
    let mut results = Vec::new();
    for component in (0..4u8).filter(|component| texture.mask & (1 << component) != 0) {
        if component >= 2 {
            results.push(Value::Constant(0));
            continue;
        }
        let query = TextureInstruction {
            mask: 1 << (component ^ 1),
            ..texture
        };
        let value = builder.emit(Opcode::Texture(query), sources.clone());
        let scaled = builder.binary(
            Opcode::MultiplyF32,
            value,
            Value::Constant(LOD_SCALE.to_bits()),
        );
        results.push(builder.unary(Opcode::ConvertF32ToS32, scaled));
    }
    write_pair(builder, destinations, &results);
}

/// Writes each requested size component, with the level count fourth.
pub(super) fn lower_query_size(
    builder: &mut Builder,
    texture: TextureInstruction,
    destinations: [u8; 2],
    next: &mut impl FnMut() -> Value,
) {
    let mut sources = Vec::new();
    if matches!(texture.binding, TextureBinding::Bindless) {
        sources.push(next());
    }
    sources.push(next());
    let mut results = Vec::new();
    for component in (0..4u8).filter(|component| texture.mask & (1 << component) != 0) {
        let (kind, mask) = if component == 3 {
            (TextureKind::QueryLevels, 1)
        } else {
            (TextureKind::QuerySize, 1 << component)
        };
        let query = TextureInstruction {
            kind,
            mask,
            ..texture
        };
        results.push(builder.emit(Opcode::Texture(query), sources.clone()));
    }
    write_pair(builder, destinations, &results);
}
