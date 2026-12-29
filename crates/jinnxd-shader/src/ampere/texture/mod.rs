//! Texture sampling, fetches, gathers, LOD and size queries, and surface
//! loads, stores and atomics.
//!
//! A texture instruction reads two register vectors, at bits 24..32 and
//! 32..40, and writes its first two components from bits 16..24 and the rest
//! from bits 64..72. The operands form one logical list: the first vector
//! holds the array index and coordinates, the second the bindless handle,
//! then the LOD, bias or multisample sample index in one slot, packed
//! offsets and the depth reference, in that order. The scalar form (bit 60)
//! splits a list of at most four register operands after its first one or
//! two. The operand form (bits 9..12) places the handle: bound forms (5) name
//! its constant-bank word at bits 40..59, bindless forms (1, with bit 59) read
//! it as an operand and uniform forms (7, with bit 91) read it from the
//! uniform register at bits 40..46, at the operand's place in the list. All
//! lower to the shared texture operation with the shared operand order, so
//! binding resolution and emission are those of Maxwell.
mod sample;
mod surface;

use super::Context;
use super::fields::Fields;
use super::integer::Destination;
use crate::ir::{
    Builder, TextureBinding, TextureInstruction, TextureKind, TextureLod, TextureOffset, Value,
};
use crate::{TextureKey, TextureShape};
use rspirv::spirv::{Dim, ImageFormat};

const ZERO_REGISTER: u8 = 255;

#[derive(Clone, Copy)]
pub(super) struct Instruction {
    kind: Kind,
    texture: TextureInstruction,
    operands: Operands,
}

#[derive(Clone, Copy)]
enum Kind {
    /// Sampling, fetches and gathers: one operation whose components fill the
    /// destination pair.
    Sample {
        destinations: [u8; 2],
        layout: Layout,
        /// Results are half precision, two components per register.
        half: bool,
    },
    /// `TMML`: each requested component is a separate LOD query.
    QueryLod {
        destinations: [u8; 2],
        layout: Layout,
    },
    /// `TXQ` dimensions: width, height, depth and level count.
    QuerySize { destinations: [u8; 2] },
    SurfaceLoad {
        destination: u8,
        /// Bits of a sized load narrower than a word, and its signedness.
        narrow: Option<(u32, bool)>,
        layout: SurfaceLayout,
    },
    SurfaceStore {
        data: u8,
        count: u8,
        layout: SurfaceLayout,
    },
    SurfaceAtomic {
        destination: Option<u8>,
        data: u8,
        compare: bool,
        layout: SurfaceLayout,
    },
}

/// The registers of the two operand vectors and how many each holds.
#[derive(Clone, Copy)]
struct Operands {
    first: u8,
    second: u8,
    counts: [u8; 2],
    /// A handle read from a uniform register: its position in the logical
    /// list and the register.
    uniform: Option<(u8, u8)>,
}

/// Where an instruction's handle comes from.
#[derive(Clone, Copy)]
enum Handle {
    Bound,
    Register,
    Uniform(u8),
}

impl Handle {
    /// Whether the handle is an operand of the shared texture operation.
    fn is_operand(self) -> bool {
        !matches!(self, Self::Bound)
    }
}

impl Operands {
    /// The split of a logical list between the two vectors. `counts` include
    /// the handle; a uniform handle at `position` in the list takes no
    /// register.
    fn new(
        first: u8,
        second: u8,
        mut counts: [u8; 2],
        scalar: bool,
        handle: Handle,
        position: u8,
    ) -> Option<Self> {
        let uniform = match handle {
            Handle::Uniform(register) => {
                let vector = usize::from(position >= counts[0]);
                counts[vector] = counts[vector].checked_sub(1)?;
                Some((position, register))
            }
            Handle::Bound | Handle::Register => None,
        };
        let counts = if scalar {
            let total = counts[0] + counts[1];
            let leading = [0, 1, 1, 2, 2].get(usize::from(total)).copied()?;
            [leading, total - leading]
        } else {
            counts
        };
        // A vector that holds no operand is the zero register.
        if counts[1] == 0 && second != ZERO_REGISTER {
            return None;
        }
        Some(Self {
            first,
            second,
            counts,
            uniform,
        })
    }

    /// The operands in logical order.
    fn read(self) -> std::vec::IntoIter<Value> {
        let vector = |start: u8, count: u8| {
            (0..count).map(move |offset| {
                let index = u16::from(start) + u16::from(offset);
                if start == ZERO_REGISTER || index >= u16::from(ZERO_REGISTER) {
                    Value::Constant(0)
                } else {
                    Value::gpr(index as u8)
                }
            })
        };
        let mut values: Vec<_> = vector(self.first, self.counts[0])
            .chain(vector(self.second, self.counts[1]))
            .collect();
        if let Some((position, register)) = self.uniform {
            values.insert(usize::from(position), Value::uniform(register));
        }
        values.into_iter()
    }
}

/// Which optional operands a sampling instruction carries.
#[derive(Clone, Copy)]
struct Layout {
    coordinates: u8,
    array: bool,
    bindless: bool,
    /// An LOD, bias or sample-index operand.
    level: bool,
    /// The explicit level is clamped to the texture's levels (`TLD.CL`).
    clamp_level: bool,
    /// A multisample fetch's sample index takes the level's place.
    sample: bool,
    /// Packed offset registers: one for a single offset, two for four.
    offsets: u8,
    reference: bool,
    gradients: bool,
}

#[derive(Clone, Copy)]
struct SurfaceLayout {
    coordinates: u8,
    array: bool,
    /// The handle of a bindless or uniform-handle surface.
    handle: Option<Value>,
    /// Byte addressing: the x coordinate is in bytes of this power of two.
    byte_shift: Option<u32>,
    widened: bool,
}

/// The destination pair of an instruction writing the components in `mask`:
/// up to two from the first register and the rest from the second, each an
/// aligned run. Half-precision results take one register for each two.
fn destination_pair(fields: &mut Fields, mask: u8, half: bool) -> Option<[u8; 2]> {
    let count = mask.count_ones() as u8;
    let pair = [fields.gpr(16), fields.gpr(64)];
    if half {
        return Some(pair);
    }
    let aligned = Destination::ordinary(pair[0]).is_aligned(count.min(2))
        && Destination::ordinary(pair[1]).is_aligned(count.saturating_sub(2).max(1));
    aligned.then_some(pair)
}

/// The result precision at bits 79..81: single precision, or half precision
/// rounded to nearest. Rounding toward zero (2) is unsupported, as for
/// conversions.
fn half_results(fields: &mut Fields) -> Option<bool> {
    match fields.get(79..81) {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// The texture dimension field at bits 61..64.
fn dimension(code: u32) -> Option<(Dim, u8, bool)> {
    Some(match code {
        0 => (Dim::Dim2D, 1, false),
        1 => (Dim::Dim2D, 2, false),
        2 => (Dim::Dim3D, 3, false),
        3 => (Dim::DimCube, 3, false),
        4 => (Dim::Dim2D, 1, true),
        5 => (Dim::Dim2D, 2, true),
        7 => (Dim::DimCube, 3, true),
        _ => return None,
    })
}

fn shape(dimension: Dim, array: bool) -> TextureShape {
    TextureShape {
        dimension,
        array,
        multisample: false,
        shadow: false,
    }
}

/// Where a texture or surface instruction takes its handle from: the
/// operand form at bits 9..12 of a texture opcode.
#[derive(Clone, Copy)]
enum Form {
    /// A word of a constant bank the instruction names.
    Bound,
    /// A general register.
    Bindless,
    /// A uniform register.
    Uniform,
}

impl Form {
    fn of(opcode: u32) -> Option<Self> {
        match opcode >> 9 {
            5 => Some(Self::Bound),
            1 => Some(Self::Bindless),
            7 => Some(Self::Uniform),
            _ => None,
        }
    }
}

/// The texture reference from the operand form: a bound constant-bank word,
/// a bindless operand or a uniform register.
fn binding(fields: &mut Fields, form: Form) -> Option<(TextureBinding, Handle)> {
    match form {
        Form::Bound => {
            let word = fields.get(40..54);
            let slot = fields.get(54..59);
            crate::readable_constant_word(slot, word).then_some(())?;
            Some((
                TextureBinding::Guest(TextureKey {
                    constant_buffer_slot: slot as i32,
                    handle: word as i32,
                }),
                Handle::Bound,
            ))
        }
        Form::Bindless => {
            fields.expect(40..59, 0)?;
            fields.expect(59..60, 1)?;
            Some((TextureBinding::Bindless, Handle::Register))
        }
        Form::Uniform => {
            // Bits 46..54 are an immediate that `ptxas` leaves zero and whose
            // meaning is not established.
            let register = fields.uniform(40)?;
            fields.expect(48..60, 0)?;
            // `nvdisasm` decodes the uniform forms only with bit 91 set.
            fields.expect(91..92, 1)?;
            Some((TextureBinding::Bindless, Handle::Uniform(register)))
        }
    }
}

fn texture(kind: TextureKind, binding: TextureBinding, mask: u8) -> TextureInstruction {
    TextureInstruction {
        kind,
        lod: TextureLod::Level,
        offset: TextureOffset::None,
        binding,
        shape: None,
        mask,
        format: ImageFormat::Unknown,
        coherent: false,
        normalized: true,
        shader_comparison: None,
        shape_from_texture: false,
        scale_index: None,
    }
}

/// Memory-access hints common to texture instructions: the fault predicate
/// is discarded, eviction priorities are hints and bit 90 orders nothing.
fn hints(fields: &mut Fields) -> Option<()> {
    fields.expect(81..84, 7)?;
    (fields.get(84..87) <= 5).then_some(())?;
    fields.bit(90);
    Some(())
}

pub(super) fn decode(
    opcode: u32,
    fields: &mut Fields,
    context: Context<'_>,
) -> Option<Instruction> {
    match opcode & 0x1ff {
        0x160 | 0x161 | 0x163 | 0x164 | 0x166 | 0x167 | 0x169 | 0x16a | 0x16c | 0x16d => {
            sample::decode(opcode, fields, context)
        }
        0x16f | 0x170 => sample::query(opcode, fields),
        _ => surface::decode(opcode, fields),
    }
}

/// Writes components to the destination pair: two from the first register,
/// the rest from the second.
fn write_pair(builder: &mut Builder, [first, second]: [u8; 2], values: &[Value]) {
    let (leading, trailing) = values.split_at(values.len().min(2));
    Destination::ordinary(first).write(builder, leading);
    Destination::ordinary(second).write(builder, trailing);
}

fn register(index: u8, offset: u8) -> Value {
    let index = u16::from(index) + u16::from(offset);
    if index >= u16::from(ZERO_REGISTER) {
        Value::Constant(0)
    } else {
        Value::gpr(index as u8)
    }
}

impl Instruction {
    /// The stage features the texture operation needs.
    pub(super) fn usage(&self) -> u32 {
        let bindless = if self.texture.binding == TextureBinding::Bindless {
            crate::Usage::BINDLESS
        } else {
            0
        };
        let store = match self.kind {
            Kind::SurfaceStore { .. } | Kind::SurfaceAtomic { .. } => crate::Usage::STORE,
            _ => 0,
        };
        bindless | store
    }

    pub(super) fn lower(self, builder: &mut Builder) {
        let mut operands = self.operands.read();
        let mut next = || operands.next().expect("operand counts match the layout");
        let texture = self.texture;
        match self.kind {
            Kind::Sample {
                destinations,
                layout,
                half,
            } => sample::lower(builder, texture, destinations, layout, half, &mut next),
            Kind::QueryLod {
                destinations,
                layout,
            } => sample::lower_query_lod(builder, texture, destinations, layout, &mut next),
            Kind::QuerySize { destinations } => {
                sample::lower_query_size(builder, texture, destinations, &mut next);
            }
            Kind::SurfaceLoad {
                destination,
                narrow,
                layout,
            } => surface::load(builder, texture, destination, narrow, layout, &mut next),
            Kind::SurfaceStore {
                data,
                count,
                layout,
            } => surface::store(builder, texture, data, count, layout, &mut next),
            Kind::SurfaceAtomic {
                destination,
                data,
                compare,
                layout,
            } => surface::atomic(
                builder,
                texture,
                destination,
                data,
                compare,
                layout,
                &mut next,
            ),
        }
    }
}
