use super::InstructionContext;
use crate::blocks::PushedValue;
use crate::ir::{Attribute, Builder, Opcode, Register, Value};
use crate::{FixedFunctionAttributes, GraphicsHeader, GraphicsState, Stage, StageParameters};
use rspirv::spirv::BuiltIn;

/// One attribute load, store or interpolation in the form shared by the
/// instruction sets: attribute offsets, per-patch and indexed addressing and
/// the built-in and fixed-function attribute map are the same on Maxwell and
/// Ampere.
#[derive(Clone, Copy)]
pub(crate) struct AttributeAccess {
    pub(crate) kind: AccessKind,
    pub(crate) offset: u16,
    /// Consecutive words, from one to four.
    pub(crate) count: u8,
    pub(crate) patch: bool,
    /// The register holding a byte address added to `offset`.
    pub(crate) index: Option<Value>,
    /// The first destination or source register.
    pub(crate) register: u8,
    /// The register naming an input or output vertex; `RZ` names the
    /// invocation's own.
    pub(crate) vertex: u8,
}

impl AttributeAccess {
    pub(crate) fn uses_uniform_index(self) -> bool {
        matches!(self.index, Some(Value::Register(Register::Uniform(_))))
    }
}

#[derive(Clone, Copy)]
pub(crate) enum AccessKind {
    Load { output: bool },
    Store,
    Interpolate(Interpolation),
}

#[derive(Clone, Copy)]
pub(crate) struct Interpolation {
    /// The register multiplying the result.
    pub(crate) multiplier: Option<u8>,
    pub(crate) saturate: bool,
    /// The input is read at the primitive's centroid in the pixel rather
    /// than at the pixel centre.
    pub(crate) centroid: bool,
}

/// An access the stage, header or attribute map does not admit.
pub(crate) struct InvalidAttribute;

/// The register that names the invocation's own vertex.
pub(crate) const ZERO_REGISTER: u8 = 255;

/// Lowers an access in a graphics stage.
pub(crate) fn lower_access(
    b: &mut Builder,
    access: AttributeAccess,
    context: &InstructionContext<'_>,
) -> Result<(), InvalidAttribute> {
    let StageParameters::Graphics { header, state } = context.stage().parameters() else {
        return Err(InvalidAttribute);
    };
    let interpolation = match access.kind {
        AccessKind::Interpolate(interpolation) => Some(interpolation),
        _ => None,
    };
    if interpolation.is_some() && header.stage != Stage::Fragment {
        return Err(InvalidAttribute);
    }
    let fallback = FixedFunctionAttributes::new(0, 0, false, context.host());
    let store = matches!(access.kind, AccessKind::Store);
    let output = store || matches!(access.kind, AccessKind::Load { output: true });
    let input_vertex = (!access.patch
        && !output
        && matches!(
            header.stage,
            Stage::Geometry | Stage::TessellationControl | Stage::TessellationEvaluation
        )
        && !matches!(access.offset, 0x60 | 0x2f0 | 0x2f4))
    .then(|| b.unary(Opcode::Copy, Value::gpr(access.vertex)));
    // A tessellation-control output load names the vertex whose output it
    // reads, or its own with the zero register.
    let output_vertex = (header.stage == Stage::TessellationControl
        && output
        && !store
        && !access.patch
        && access.vertex != ZERO_REGISTER)
        .then(|| b.unary(Opcode::Copy, Value::gpr(access.vertex)));
    let lowering = Lowering {
        context,
        header,
        state,
        fixed_attributes: context.fixed_function().unwrap_or(&fallback),
        access,
        interpolation,
        store,
        output,
        own_vertex: access.vertex == ZERO_REGISTER || access.patch,
        input_vertex,
        output_vertex,
    };
    for word in 0..access.count {
        // The zero register reads zero in every word of a store; a load
        // into it discards the remaining words.
        let register = if access.register == ZERO_REGISTER {
            ZERO_REGISTER
        } else {
            access.register.saturating_add(word)
        };
        if register == ZERO_REGISTER && !store {
            break;
        }
        let offset = access.offset + u16::from(word) * 4;
        if let Some(index) = access.index {
            lowering.indexed(b, index, offset, register)?;
        } else if !store || lowering.fixed_attributes.output_used(offset) {
            lowering.word(b, offset, register)?;
        }
    }
    Ok(())
}

/// What every word of one access shares.
struct Lowering<'a> {
    context: &'a InstructionContext<'a>,
    header: &'a GraphicsHeader,
    state: &'a GraphicsState,
    fixed_attributes: &'a FixedFunctionAttributes,
    access: AttributeAccess,
    interpolation: Option<Interpolation>,
    store: bool,
    output: bool,
    /// The access names the invocation's own vertex or its patch, so vertex
    /// inputs read the fetched vertex rather than an output of another stage.
    own_vertex: bool,
    /// The input vertex of a stage that reads arrays of vertices.
    input_vertex: Option<Value>,
    /// The vertex a tessellation-control output load names.
    output_vertex: Option<Value>,
}

/// The Ampere output offset of the variable pixel rate shading table index.
const SHADING_RATE_TABLE_INDEX: u16 = 0x5c;

impl Lowering<'_> {
    fn stage(&self) -> Stage {
        self.header.stage
    }

    /// Lowers the word at `offset` past the address in register `index`.
    fn indexed(
        &self,
        b: &mut Builder,
        index: Value,
        offset: u16,
        register: u8,
    ) -> Result<(), InvalidAttribute> {
        let base = if offset == 0 {
            index
        } else {
            b.binary(Opcode::Add, index, Value::Constant(offset.into()))
        };
        let address = b.binary(Opcode::Subtract, base, Value::Constant(0x80));
        let location = b.binary(Opcode::ShiftRightU32, address, Value::Constant(4));
        let element = b.binary(Opcode::ShiftRightU32, address, Value::Constant(2));
        let component = b.binary(Opcode::BitwiseAnd, element, Value::Constant(3));
        if self.store {
            return self.store_indexed(b, location, component, register);
        }
        let output = self.output;
        let mut value = if self.access.uses_uniform_index() {
            self.load_uniform_indexed(b, element)
        } else if let Some(vertex) = self.input_vertex {
            b.emit(
                Opcode::LoadIndexedAttribute {
                    output,
                    vertex: true,
                },
                [vertex, location, component],
            )
        } else {
            b.emit(
                Opcode::LoadIndexedAttribute {
                    output,
                    vertex: false,
                },
                [location, component],
            )
        };
        if let Some(interpolation) = self.interpolation {
            value = self.adjust_indexed_interpolation(b, value, location);
            value = interpolate(b, interpolation, value, false);
        }
        b.copy(Value::gpr(register), value);
        Ok(())
    }

    fn adjust_indexed_interpolation(
        &self,
        b: &mut Builder,
        value: Value,
        location: Value,
    ) -> Value {
        if !self.access.uses_uniform_index() {
            return multiply_by_w(b, value);
        }
        let perspective = self
            .header
            .interpolation
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, modes)| perspective_input(modes))
            .map(|(location, _)| location)
            .fold(0, |mask, index| mask | (1 << index));
        if perspective == 0 {
            return value;
        }
        let scaled = multiply_by_w(b, value);
        if perspective == u32::MAX {
            return scaled;
        }
        let bit = b.binary(Opcode::BitwiseAnd, location, Value::Constant(u32::BITS - 1));
        let mode = b.binary(Opcode::ShiftRightU32, Value::Constant(perspective), bit);
        let perspective = b.binary(Opcode::BitwiseAnd, mode, Value::Constant(1));
        b.emit(Opcode::ConditionalSelect, [perspective, scaled, value])
    }

    /// Selects word `element` of the user inputs from individually declared
    /// inputs, so each input has the same interpolation as a fixed read.
    /// Only the components the header's input map declares are loaded: the
    /// map names every input the fragment stage receives, so the guest has
    /// no value to read elsewhere, and a word outside them, like one outside
    /// the user inputs, reads zero.
    fn load_uniform_indexed(&self, b: &mut Builder, element: Value) -> Value {
        let declared = self.header.declared_input_components();
        let mut value = Value::Constant(0);
        for word in (0..u128::BITS).filter(|word| declared & 1 << word != 0) {
            let input = load(
                b,
                Attribute::User((word / 4) as u8),
                (word % 4) as u8,
                false,
                None,
            );
            let selected = b.binary(Opcode::CompareEqual, element, Value::Constant(word));
            value = b.emit(Opcode::ConditionalSelect, [selected, input, value]);
        }
        value
    }

    fn store_indexed(
        &self,
        b: &mut Builder,
        location: Value,
        component: Value,
        register: u8,
    ) -> Result<(), InvalidAttribute> {
        match self.stage() {
            Stage::Fragment => return Err(InvalidAttribute),
            Stage::TessellationControl => {
                let vertex = invocation_id(b);
                b.effect(
                    Opcode::StoreIndexedAttribute { vertex: true },
                    [vertex, location, component, Value::gpr(register)],
                );
            }
            _ => b.effect(
                Opcode::StoreIndexedAttribute { vertex: false },
                [location, component, Value::gpr(register)],
            ),
        }
        Ok(())
    }

    /// Lowers the word at a fixed offset.
    fn word(&self, b: &mut Builder, offset: u16, register: u8) -> Result<(), InvalidAttribute> {
        let fixed_interpolation =
            self.interpolation.is_some() && crate::fixed_function::ipa_fixed(offset);
        if let Some(interpolation) = self.interpolation
            && let Some(value) = crate::fixed_function::ipa_default(offset)
        {
            let value = interpolate(b, interpolation, Value::Constant(value), true);
            b.copy(Value::gpr(register), value);
            return Ok(());
        }
        let Some(mapped) = self.fixed_attributes.map(offset, self.output) else {
            return self.unmapped(b, offset, register);
        };
        if mapped == SHADING_RATE_TABLE_INDEX
            && self.store
            && !self.access.patch
            && self.context.stage().isa() == crate::ShaderIsa::Ampere
        {
            b.effect(Opcode::StoreShadingRateIndex, [Value::gpr(register)]);
            return Ok(());
        }
        let output = self.output && (self.store || !matches!(mapped, 0x2f0 | 0x2f4));
        let (attribute, component) = if self.access.patch {
            patch_attribute(mapped)
        } else {
            self.vertex_attribute(mapped, output)
        }
        .ok_or(InvalidAttribute)?;
        let admitted = self.admitted(b, attribute, mapped, output);
        if self.store && !admitted {
            return Ok(());
        }
        let vertex = self.vertex(b, attribute, output);
        if self.store {
            return self.store_word(b, attribute, component, vertex, register);
        }
        let value = if admitted {
            load(b, attribute, component, output, vertex)
        } else {
            Value::Constant(0)
        };
        let value = self.adjust_load(b, value, mapped, attribute, component, fixed_interpolation);
        b.copy(Value::gpr(register), value);
        Ok(())
    }

    /// Handles an offset the fixed-function attribute map leaves without a
    /// location: a patch or vertex input reads zero with a warning, anything
    /// else is invalid.
    fn unmapped(&self, b: &mut Builder, offset: u16, register: u8) -> Result<(), InvalidAttribute> {
        b.warnings.push(format!(
            "No enough user attributes for fixed attribute offset 0x{offset:X}."
        ));
        if !self.access.patch && (self.output || self.stage() != Stage::Vertex) {
            return Err(InvalidAttribute);
        }
        let name = match offset {
            _ if self.access.patch => None,
            0x280..=0x28f => Some("FrontColorDiffuse"),
            0x290..=0x29f => Some("FrontColorSpecular"),
            0x2a0..=0x2af => Some("BackColorDiffuse"),
            0x2b0..=0x2bf => Some("BackColorSpecular"),
            0x2e8 => Some("FogCoord"),
            0x300..=0x30f => Some("TextureCoord"),
            _ => None,
        };
        b.warnings.push(match name {
            Some(name) => format!(
                "Attribute offset 0x{offset:X} ({name}) is not valid for stage {:?}.",
                self.stage()
            ),
            None => format!("Attribute offset 0x{offset:X} is not valid."),
        });
        if !self.store {
            b.copy(Value::gpr(register), Value::Constant(0));
        }
        Ok(())
    }

    /// The attribute and component at a mapped per-vertex offset.
    fn vertex_attribute(&self, offset: u16, output: bool) -> Option<(Attribute, u8)> {
        let aligned = offset.is_multiple_of(4);
        let vertex_input = !output && self.stage() == Stage::Vertex && self.own_vertex;
        let builtin = |builtin| Some((Attribute::BuiltIn(builtin), 0));
        match offset {
            0x80..=0x27c if aligned => Some((
                Attribute::User(((offset - 0x80) / 16) as u8),
                ((offset / 4) & 3) as u8,
            )),
            0x70..=0x7c if aligned => Some((
                Attribute::BuiltIn(if self.stage() == Stage::Fragment && !output {
                    BuiltIn::FragCoord
                } else {
                    BuiltIn::Position
                }),
                ((offset / 4) & 3) as u8,
            )),
            0x6c => builtin(BuiltIn::PointSize),
            0x64 => builtin(BuiltIn::Layer),
            0x68 => builtin(BuiltIn::ViewportIndex),
            0x60 => builtin(BuiltIn::PrimitiveId),
            0x2c0..=0x2dc if aligned => Some((
                Attribute::BuiltIn(BuiltIn::ClipDistance),
                ((offset - 0x2c0) / 4) as u8,
            )),
            0x2e0..=0x2e4 if aligned => Some((
                Attribute::BuiltIn(BuiltIn::PointCoord),
                ((offset - 0x2e0) / 4) as u8,
            )),
            0x3a0 => builtin(BuiltIn::ViewportMaskNV),
            0x2f0..=0x2f4 => Some((
                Attribute::BuiltIn(BuiltIn::TessCoord),
                ((offset - 0x2f0) / 4) as u8,
            )),
            0x2fc if vertex_input => builtin(BuiltIn::VertexIndex),
            0x2fc => builtin(BuiltIn::VertexId),
            0x2f8 if vertex_input => builtin(BuiltIn::InstanceIndex),
            0x2f8 => builtin(BuiltIn::InstanceId),
            0x3fc => builtin(BuiltIn::FrontFacing),
            _ => None,
        }
    }

    /// Whether the stage and host admit the attribute; warns when they do
    /// not.
    fn admitted(&self, b: &mut Builder, attribute: Attribute, offset: u16, output: bool) -> bool {
        let Some((name, valid)) = attribute_validity(attribute, output, self.stage()) else {
            return true;
        };
        let host = self.context.host();
        let supported = match attribute {
            Attribute::BuiltIn(BuiltIn::ViewportIndex)
                if !matches!(self.stage(), Stage::Geometry | Stage::Fragment) =>
            {
                host.viewport_index_vertex_tessellation
            }
            Attribute::BuiltIn(BuiltIn::ViewportMaskNV) => host.viewport_mask,
            _ => true,
        };
        if valid && supported {
            return true;
        }
        let message = if valid {
            "is not supported by the host for"
        } else {
            "is not valid for"
        };
        b.warnings.push(format!(
            "Attribute offset 0x{offset:X} ({name}) {message} stage {:?}.",
            self.stage()
        ));
        false
    }

    /// The vertex an arrayed attribute access names, if the attribute is
    /// arrayed in this stage.
    fn vertex(&self, b: &mut Builder, attribute: Attribute, output: bool) -> Option<Value> {
        if self.access.patch {
            return None;
        }
        if output {
            return (self.stage() == Stage::TessellationControl)
                .then(|| self.output_vertex.unwrap_or_else(|| invocation_id(b)));
        }
        let arrayed_stage = matches!(
            self.stage(),
            Stage::Geometry | Stage::TessellationControl | Stage::TessellationEvaluation
        );
        let arrayed_attribute = matches!(
            attribute,
            Attribute::User(_) | Attribute::BuiltIn(BuiltIn::Position | BuiltIn::ClipDistance)
        );
        (arrayed_stage && arrayed_attribute)
            .then_some(self.input_vertex)
            .flatten()
    }

    fn store_word(
        &self,
        b: &mut Builder,
        attribute: Attribute,
        component: u8,
        vertex: Option<Value>,
        register: u8,
    ) -> Result<(), InvalidAttribute> {
        if self.stage() == Stage::Fragment {
            return Err(InvalidAttribute);
        }
        if let Some(vertex) = vertex {
            b.effect(
                Opcode::StoreVertexAttribute {
                    attribute,
                    component,
                },
                [vertex, Value::gpr(register)],
            );
        } else {
            b.effect(
                Opcode::StoreAttribute {
                    attribute,
                    component,
                },
                [Value::gpr(register)],
            );
        }
        Ok(())
    }

    /// Applies what the guest expects of a loaded word on top of the host
    /// value: fragment coordinate scaling and flipping, primitive identifier
    /// halving, the instance index base, vertex format conversion and
    /// interpolation.
    fn adjust_load(
        &self,
        b: &mut Builder,
        mut value: Value,
        offset: u16,
        attribute: Attribute,
        component: u8,
        fixed_interpolation: bool,
    ) -> Value {
        if self.interpolation.is_some() && matches!(offset, 0x70 | 0x74) {
            value = self.fragment_coordinate(b, value, offset);
        }
        if offset == 0x60 && (self.interpolation.is_some() || self.own_vertex) {
            value = self.halve_primitive_id(b, value);
        }
        if attribute == Attribute::BuiltIn(BuiltIn::InstanceIndex) {
            value = guest_instance_id(b, value);
        }
        if let Attribute::User(location) = attribute {
            value = self.adjust_user(b, value, location, component, fixed_interpolation);
        }
        let Some(interpolation) = self.interpolation else {
            return value;
        };
        if offset == 0x3fc && self.context.host().front_facing_bug {
            value = front_facing_from_float(b, value);
        }
        interpolate(b, interpolation, value, fixed_interpolation)
    }

    /// The primitive id `value` halved where the draw's quads are drawn as pairs of triangles:
    /// by the pushed flag in the block form, by the graphics state otherwise.
    fn halve_primitive_id(&self, b: &mut Builder, value: Value) -> Value {
        if !self.context.pushes_values() {
            return if self.state.halve_primitive_id {
                b.binary(Opcode::ShiftRightS32, value, Value::Constant(1))
            } else {
                value
            };
        }
        // The flag is bit 0, so the masked flags are the shift.
        const _: () = assert!(crate::blocks::HALVE_PRIMITIVE_ID == 1);
        let flags = b.emit(Opcode::LoadPushed(PushedValue::Flags), []);
        let shift = b.binary(
            Opcode::BitwiseAnd,
            flags,
            Value::Constant(crate::blocks::HALVE_PRIMITIVE_ID),
        );
        b.binary(Opcode::ShiftRightS32, value, shift)
    }

    /// The guest's fragment x (`offset` 0x70) or y (0x74), in window pixels:
    /// unscaled by the render scale and counted from the window offsets in
    /// support words 40 and 41, with y counting up from its offset in a
    /// lower-left window origin, as on the console.
    fn fragment_coordinate(&self, b: &mut Builder, value: Value, offset: u16) -> Value {
        let scale = b.emit(Opcode::LoadSupport, [Value::Constant(48)]);
        let value = b.binary(Opcode::DivideF32, value, scale);
        let word = if offset == 0x70 { 40 } else { 41 };
        let origin = b.emit(Opcode::LoadSupport, [Value::Constant(word)]);
        let (lhs, rhs) = if offset == 0x74 && self.state.y_negate {
            (origin, value)
        } else {
            (value, origin)
        };
        let negative = b.unary(Opcode::NegateF32, rhs);
        b.binary(Opcode::AddF32, lhs, negative)
    }

    /// Converts a vertex input to the format the guest declared and scales an
    /// interpolated perspective input by the fragment's 1/w: `IPA` returns
    /// the screen-linear value, which the guest multiplies by w itself.
    fn adjust_user(
        &self,
        b: &mut Builder,
        mut value: Value,
        location: u8,
        component: u8,
        fixed_interpolation: bool,
    ) -> Value {
        if self.stage() == Stage::Vertex && !self.output && self.own_vertex {
            let format = self.state.attribute_types[usize::from(location)];
            value = convert_vertex_input(b, value, format, component, self.context.host());
        }
        let interpolated = self.interpolation.is_some();
        let perspective = perspective_input(self.header.interpolation[usize::from(location)]);
        if interpolated && !fixed_interpolation && perspective {
            value = multiply_by_w(b, value);
        }
        value
    }
}

fn perspective_input(modes: [u8; 4]) -> bool {
    modes.into_iter().find(|&mode| mode != 0) == Some(2)
}

/// The attribute and component at a mapped per-patch offset.
fn patch_attribute(offset: u16) -> Option<(Attribute, u8)> {
    if !offset.is_multiple_of(4) {
        return None;
    }
    match offset {
        0..=0xc => Some((
            Attribute::BuiltIn(BuiltIn::TessLevelOuter),
            (offset / 4) as u8,
        )),
        0x10..=0x14 => Some((
            Attribute::BuiltIn(BuiltIn::TessLevelInner),
            ((offset - 0x10) / 4) as u8,
        )),
        0x18..=0x1fc => Some((
            Attribute::PatchUser(((offset - 0x18) / 16) as u8),
            (((offset - 0x18) / 4) & 3) as u8,
        )),
        _ => None,
    }
}

fn load(
    b: &mut Builder,
    attribute: Attribute,
    component: u8,
    output: bool,
    vertex: Option<Value>,
) -> Value {
    match vertex {
        Some(vertex) => b.emit(
            Opcode::LoadVertexAttribute {
                attribute,
                component,
                output,
            },
            [vertex],
        ),
        None => b.emit(
            Opcode::LoadAttribute {
                attribute,
                component,
                output,
            },
            [],
        ),
    }
}

/// Support word holding the guest instance ID of the draw's first instance,
/// nonzero when the draw continues a run of instances that earlier draws
/// began.
pub(crate) const FIRST_INSTANCE_ID: u32 = 42;

/// The guest instance ID of host instance `instance`: its place in the draw
/// after the draw's first instance ID. The draw's first host instance is the
/// guest's base instance.
fn guest_instance_id(b: &mut Builder, instance: Value) -> Value {
    let base = load(b, Attribute::BuiltIn(BuiltIn::BaseInstance), 0, false, None);
    let place = b.binary(Opcode::Subtract, instance, base);
    let first = b.emit(Opcode::LoadSupport, [Value::Constant(FIRST_INSTANCE_ID)]);
    b.binary(Opcode::Add, place, first)
}

fn invocation_id(b: &mut Builder) -> Value {
    b.emit(
        Opcode::LoadInput {
            builtin: BuiltIn::InvocationId,
            component: 0,
        },
        [],
    )
}

/// Converts an integer vertex input to the float the guest's attribute
/// format declares. Bits 0..3 of `format` are the component type, bit 3
/// marks an integer source the host fetched unconverted, and bits 4..6 are
/// the component count minus one.
fn convert_vertex_input(
    b: &mut Builder,
    value: Value,
    format: u8,
    component: u8,
    host: &crate::HostCapabilities,
) -> Value {
    let kind = format & 7;
    if format & 8 == 0 {
        if host.scaled_vertex_formats {
            return value;
        }
        return match kind {
            3 => b.unary(Opcode::ConvertS32ToF32, value),
            4 => b.unary(Opcode::ConvertU32ToF32, value),
            _ => value,
        };
    }
    let components = ((format >> 4) & 3) + 1;
    if component >= components {
        return Value::Constant(if component == 3 { 1f32.to_bits() } else { 0 });
    }
    let convert = if matches!(kind, 4 | 5) {
        Opcode::ConvertU32ToF32
    } else {
        Opcode::ConvertS32ToF32
    };
    let converted = b.unary(convert, value);
    match kind {
        3 | 4 => converted,
        5 => b.binary(
            Opcode::MultiplyF32,
            converted,
            Value::Constant((1.0f32 / 4294967295.0).to_bits()),
        ),
        _ => {
            let scaled = b.binary(
                Opcode::MultiplyF32,
                converted,
                Value::Constant((1.0f32 / 2147483647.0).to_bits()),
            );
            b.binary(
                Opcode::MaximumF32,
                scaled,
                Value::Constant((-1f32).to_bits()),
            )
        }
    }
}

/// Rebuilds the front-facing boolean on hosts whose interpolated
/// front-facing input arrives as a float.
fn front_facing_from_float(b: &mut Builder, value: Value) -> Value {
    let number = b.emit(
        Opcode::ConditionalSelect,
        [value, Value::Constant(1f32.to_bits()), Value::Constant(0)],
    );
    let integer = b.unary(Opcode::ConvertF32ToS32, number);
    let negative = b.unary(Opcode::Negate, integer);
    b.binary(Opcode::CompareLess, negative, Value::Constant(0))
}

fn interpolate(
    b: &mut Builder,
    interpolation: Interpolation,
    mut value: Value,
    fixed: bool,
) -> Value {
    if let Some(multiplier) = interpolation.multiplier
        && !fixed
    {
        value = b.binary(Opcode::MultiplyF32, value, Value::gpr(multiplier));
    }
    if interpolation.saturate {
        value = b.emit(
            Opcode::ClampF32,
            [value, Value::Constant(0), Value::Constant(1f32.to_bits())],
        );
    }
    value
}

fn multiply_by_w(b: &mut Builder, value: Value) -> Value {
    let w = b.emit(
        Opcode::LoadAttribute {
            attribute: Attribute::BuiltIn(BuiltIn::FragCoord),
            component: 3,
            output: false,
        },
        [],
    );
    b.binary(Opcode::MultiplyF32, value, w)
}

fn attribute_validity(
    attribute: Attribute,
    output: bool,
    stage: Stage,
) -> Option<(&'static str, bool)> {
    use BuiltIn::*;
    let graphics_output = matches!(
        stage,
        Stage::Vertex
            | Stage::TessellationControl
            | Stage::TessellationEvaluation
            | Stage::Geometry
    );
    let primitive_input = matches!(
        stage,
        Stage::TessellationControl
            | Stage::TessellationEvaluation
            | Stage::Geometry
            | Stage::Fragment
    );
    let valid = match attribute {
        Attribute::User(_) => (
            "UserDefined",
            if output {
                graphics_output
            } else {
                stage != Stage::Compute
            },
        ),
        Attribute::PatchUser(_) => (
            "UserDefined",
            if output {
                stage == Stage::TessellationControl
            } else {
                stage == Stage::TessellationEvaluation
            },
        ),
        Attribute::BuiltIn(PrimitiveId) => (
            "PrimitiveId",
            if output {
                stage == Stage::Geometry
            } else {
                primitive_input
            },
        ),
        Attribute::BuiltIn(Layer) => (
            "Layer",
            if output {
                graphics_output
            } else {
                stage == Stage::Fragment
            },
        ),
        Attribute::BuiltIn(ViewportIndex) => (
            "ViewportIndex",
            if output {
                graphics_output
            } else {
                stage == Stage::Fragment
            },
        ),
        Attribute::BuiltIn(ViewportMaskNV) => (
            "ViewportMask",
            if output {
                graphics_output
            } else {
                stage == Stage::Fragment
            },
        ),
        Attribute::BuiltIn(PointSize) => ("PointSize", output && graphics_output),
        Attribute::BuiltIn(Position | ClipDistance) => (
            if matches!(attribute, Attribute::BuiltIn(Position)) {
                "Position"
            } else {
                "ClipDistance"
            },
            if output {
                graphics_output
            } else {
                primitive_input
            },
        ),
        Attribute::BuiltIn(PointCoord) => ("PointCoord", !output && stage == Stage::Fragment),
        Attribute::BuiltIn(FrontFacing) => ("FrontFacing", !output && stage == Stage::Fragment),
        Attribute::BuiltIn(VertexId | InstanceId) => (
            if matches!(attribute, Attribute::BuiltIn(VertexId)) {
                "VertexId"
            } else {
                "InstanceId"
            },
            !output && stage == Stage::Vertex,
        ),
        Attribute::BuiltIn(TessCoord) => (
            "TessellationCoord",
            !output && stage == Stage::TessellationEvaluation,
        ),
        Attribute::BuiltIn(TessLevelOuter | TessLevelInner) => (
            if matches!(attribute, Attribute::BuiltIn(TessLevelOuter)) {
                "TessellationLevelOuter"
            } else {
                "TessellationLevelInner"
            },
            if output {
                stage == Stage::TessellationControl
            } else {
                stage == Stage::TessellationEvaluation
            },
        ),
        _ => return None,
    };
    Some(valid)
}
