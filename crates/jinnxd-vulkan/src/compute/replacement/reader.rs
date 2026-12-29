//! Reads what a stage's SPIR-V module declares to its pipeline and which memory its code writes,
//! from rspirv's data representation. A global variable the reader cannot classify, and a write
//! it cannot attribute, fail the read, so a module is never compared on less than it declares.
mod addresses;

use super::{
    cooperative_matrix::MatrixUses,
    declarations::{Declarations, FLOAT_CONTROL_MODES, Mismatch, SHAPE_MODES},
};
pub(super) use addresses::AddressRoot;
use addresses::Addresses;
use rspirv::{
    dr::{Instruction, Module, Operand},
    spirv::{AddressingModel, BuiltIn, Decoration, Dim, ExecutionMode, Op, StorageClass},
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
    ops::Range,
};

/// Instructions that write the memory their first operand points to.
const POINTER_WRITES: [Op; 24] = [
    Op::Store,
    Op::CopyMemory,
    Op::CopyMemorySized,
    Op::AtomicStore,
    Op::AtomicExchange,
    Op::AtomicCompareExchange,
    Op::AtomicCompareExchangeWeak,
    Op::AtomicIIncrement,
    Op::AtomicIDecrement,
    Op::AtomicIAdd,
    Op::AtomicISub,
    Op::AtomicSMin,
    Op::AtomicUMin,
    Op::AtomicSMax,
    Op::AtomicUMax,
    Op::AtomicAnd,
    Op::AtomicOr,
    Op::AtomicXor,
    Op::AtomicFlagTestAndSet,
    Op::AtomicFlagClear,
    Op::AtomicFAddEXT,
    Op::AtomicFMinEXT,
    Op::AtomicFMaxEXT,
    Op::CooperativeMatrixStoreKHR,
];
/// Instructions whose result points into the memory their first operand points to or names.
const DERIVED_POINTERS: [Op; 6] = [
    Op::AccessChain,
    Op::InBoundsAccessChain,
    Op::PtrAccessChain,
    Op::InBoundsPtrAccessChain,
    Op::CopyObject,
    Op::ImageTexelPointer,
];

/// An input or output location: its location, component and fragment output index, and whether
/// it is a patch or per-primitive variable, whose locations are counted apart from per-vertex
/// ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Slot {
    location: u32,
    component: u32,
    index: u32,
    patch: bool,
    per_primitive: bool,
}
impl fmt::Display for Slot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "at location {}", self.location)?;
        if self.component != 0 {
            write!(formatter, " component {}", self.component)?;
        }
        if self.index != 0 {
            write!(formatter, " index {}", self.index)?;
        }
        if self.patch {
            formatter.write_str(" (patch)")?;
        }
        if self.per_primitive {
            formatter.write_str(" (per primitive)")?;
        }
        Ok(())
    }
}

/// How a fragment input is interpolated: its interpolation decorations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Interpolation {
    flat: bool,
    no_perspective: bool,
    centroid: bool,
    sample: bool,
}
impl Interpolation {
    /// The decorations of both `self` and `other`, as a block member takes its own and its
    /// variable's.
    fn with(self, other: Self) -> Self {
        Self {
            flat: self.flat || other.flat,
            no_perspective: self.no_perspective || other.no_perspective,
            centroid: self.centroid || other.centroid,
            sample: self.sample || other.sample,
        }
    }
}

/// A user input as the checks compare it: its type without integer signedness, which interface
/// matching ignores, and its interpolation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Input {
    shape: Shape,
    interpolation: Interpolation,
}

/// A type as the checks compare it: its structure, without ids, names or layout decorations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Shape {
    Bool,
    Int {
        width: u32,
        signed: bool,
    },
    Float(u32),
    Vector(Box<Shape>, u32),
    Matrix(Box<Shape>, u32),
    /// An array of the length a constant gives; none for a runtime array.
    Array(Box<Shape>, Option<u32>),
    Struct(Vec<Shape>),
    Image {
        sampled_type: Box<Shape>,
        dim: Dim,
        arrayed: u32,
        multisampled: u32,
        sampled: u32,
        format: rspirv::spirv::ImageFormat,
    },
    Sampler,
    SampledImage(Box<Shape>),
    AccelerationStructure,
    /// A pointer, by its storage class; the pointee is not followed, since a physical pointer can
    /// point to a structure that holds it.
    Pointer(StorageClass),
    /// A type the checks do not take apart, by its opcode.
    Other(Op),
}
impl Shape {
    /// The shape with every integer signed.
    fn without_signedness(&self) -> Self {
        let inner = |shape: &Self| Box::new(shape.without_signedness());
        match self {
            Self::Int { width, .. } => Self::Int {
                width: *width,
                signed: true,
            },
            Self::Vector(element, count) => Self::Vector(inner(element), *count),
            Self::Matrix(column, count) => Self::Matrix(inner(column), *count),
            Self::Array(element, length) => Self::Array(inner(element), *length),
            Self::Struct(members) => {
                Self::Struct(members.iter().map(Self::without_signedness).collect())
            }
            shape => shape.clone(),
        }
    }
}

/// The kind of descriptor a resource variable takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DescriptorKind {
    UniformBuffer,
    StorageBuffer,
    SampledImage,
    StorageImage,
    UniformTexelBuffer,
    StorageTexelBuffer,
    Sampler,
    CombinedImageSampler,
    InputAttachment,
    AccelerationStructure,
}

/// One descriptor binding a module declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Resource {
    pub(super) kind: DescriptorKind,
    /// The array length; none for a runtime array, one for a single descriptor.
    pub(super) count: Option<u32>,
    /// The image type of an image, sampler or texel buffer descriptor.
    pub(super) image: Option<Shape>,
}

/// The memory a module's code writes beyond its invocations' own variables, its workgroup's
/// memory and its task payload, and the outputs it writes.
#[derive(Debug, Default)]
pub(super) struct Writes {
    /// The roots of the device addresses it stores through.
    pub(super) addresses: BTreeSet<AddressRoot>,
    /// The buffer and image descriptors it writes through, by set and binding.
    pub(super) descriptors: BTreeSet<(u32, u32)>,
    /// The output variables it stores to, with the block members it stores to; none where a
    /// store covers the whole variable.
    outputs: BTreeMap<u32, Option<BTreeSet<u32>>>,
}
impl Writes {
    /// Whether the code stores to member `member` of output variable `variable`, or to the
    /// variable where `member` is none.
    fn output(&self, variable: u32, member: Option<u32>) -> bool {
        match (self.outputs.get(&variable), member) {
            (None, _) => false,
            (Some(None), _) | (Some(Some(_)), None) => true,
            (Some(Some(members)), Some(member)) => members.contains(&member),
        }
    }
}

/// The decorations of one id or structure member that the reader uses.
#[derive(Default)]
struct Decorations {
    set: Option<u32>,
    binding: Option<u32>,
    location: Option<u32>,
    component: Option<u32>,
    index: Option<u32>,
    built_in: Option<BuiltIn>,
    patch: bool,
    per_primitive: bool,
    interpolation: Interpolation,
    buffer_block: bool,
    offset: Option<u32>,
    array_stride: Option<u32>,
    matrix_stride: Option<u32>,
}

/// The slot of an interface variable or block member at `location` with `decorations`, its own
/// and, for a member, its variable's.
fn slot(location: u32, decorations: [Option<&Decorations>; 2]) -> Slot {
    let any = |flag: fn(&Decorations) -> bool| decorations.into_iter().flatten().any(flag);
    let first = |value: fn(&Decorations) -> Option<u32>| {
        decorations
            .into_iter()
            .flatten()
            .find_map(value)
            .unwrap_or(0)
    };
    Slot {
        location,
        component: first(|decorations| decorations.component),
        index: first(|decorations| decorations.index),
        patch: any(|decorations| decorations.patch),
        per_primitive: any(|decorations| decorations.per_primitive),
    }
}

/// A loaded module with its instructions and decorations by id.
pub(super) struct Reader<'a> {
    module: &'a Module,
    /// Every instruction with a result id, global or in a function.
    definitions: HashMap<u32, &'a Instruction>,
    decorations: HashMap<u32, Decorations>,
    members: HashMap<(u32, u32), Decorations>,
}

impl<'a> Reader<'a> {
    pub(super) fn new(module: &'a Module) -> Self {
        let definitions = module
            .types_global_values
            .iter()
            .chain(Self::function_instructions(module))
            .filter_map(|instruction| Some((instruction.result_id?, instruction)))
            .collect();
        let mut reader = Self {
            module,
            definitions,
            decorations: HashMap::new(),
            members: HashMap::new(),
        };
        for annotation in &module.annotations {
            match (annotation.class.opcode, annotation.operands.as_slice()) {
                (
                    Op::Decorate,
                    [
                        Operand::IdRef(target),
                        Operand::Decoration(decoration),
                        rest @ ..,
                    ],
                ) => {
                    let decorations = reader.decorations.entry(*target).or_default();
                    record(decorations, *decoration, rest);
                }
                (
                    Op::MemberDecorate,
                    [
                        Operand::IdRef(target),
                        Operand::LiteralBit32(member),
                        Operand::Decoration(decoration),
                        rest @ ..,
                    ],
                ) => {
                    let decorations = reader.members.entry((*target, *member)).or_default();
                    record(decorations, *decoration, rest);
                }
                _ => {}
            }
        }
        reader
    }

    /// The parameters and block instructions of the functions of `module`.
    fn function_instructions(module: &Module) -> impl Iterator<Item = &Instruction> {
        module.functions.iter().flat_map(|function| {
            function
                .parameters
                .iter()
                .chain(function.blocks.iter().flat_map(|block| &block.instructions))
        })
    }

    /// Every global and function instruction of the module.
    pub(super) fn instructions(&self) -> impl Iterator<Item = &'a Instruction> {
        self.module
            .types_global_values
            .iter()
            .chain(Self::function_instructions(self.module))
    }

    /// The instruction whose result is `id`.
    pub(super) fn definition(&self, id: u32) -> Option<&'a Instruction> {
        self.definitions.get(&id).copied()
    }

    pub(super) fn declarations(&self) -> Result<Declarations, Mismatch> {
        let module = self.module;
        let strings = |instructions: &[Instruction]| {
            instructions
                .iter()
                .filter_map(|instruction| match instruction.operands.first() {
                    Some(Operand::LiteralString(text)) => Some(text.clone()),
                    _ => None,
                })
                .collect()
        };
        let mut addresses = Addresses::new(self);
        let mut declarations = Declarations {
            version: module
                .header
                .as_ref()
                .map_or((0, 0), |header| header.version()),
            entry_points: module
                .entry_points
                .iter()
                .filter_map(|entry| match entry.operands.as_slice() {
                    [
                        Operand::ExecutionModel(model),
                        _,
                        Operand::LiteralString(name),
                        ..,
                    ] => Some((*model, name.clone())),
                    _ => None,
                })
                .collect(),
            capabilities: module
                .capabilities
                .iter()
                .filter_map(|instruction| match instruction.operands.first() {
                    Some(Operand::Capability(capability)) => Some(*capability),
                    _ => None,
                })
                .collect(),
            extensions: strings(&module.extensions),
            instruction_sets: strings(&module.ext_inst_imports),
            physical_addresses: module.memory_model.as_ref().is_some_and(|instruction| {
                matches!(
                    instruction.operands.first(),
                    Some(Operand::AddressingModel(
                        AddressingModel::PhysicalStorageBuffer64
                    ))
                )
            }),
            resources: BTreeMap::new(),
            push_constants: None,
            inputs: BTreeMap::new(),
            outputs: BTreeMap::new(),
            built_in_inputs: BTreeSet::new(),
            built_in_outputs: BTreeMap::new(),
            payload: None,
            payload_bytes: 0,
            workgroup_bytes: 0,
            modes: BTreeSet::new(),
            float_controls: BTreeSet::new(),
            local_size: None,
            matrices: MatrixUses::read(self)?,
            writes: self.writes(&mut addresses)?,
            block_stages: addresses.block_stages(),
        };
        for variable in &module.types_global_values {
            if variable.class.opcode == Op::Variable {
                self.add_variable(&mut declarations, variable)?;
            }
        }
        self.read_modes(&mut declarations);
        Ok(declarations)
    }

    /// Adds the global variable `variable` to `declarations`.
    fn add_variable(
        &self,
        declarations: &mut Declarations,
        variable: &Instruction,
    ) -> Result<(), Mismatch> {
        let id = variable.result_id.unwrap_or(0);
        let unread = |problem| Mismatch::Variable { id, problem };
        let class = match variable.operands.first() {
            Some(Operand::StorageClass(class)) => *class,
            _ => return Err(unread("has no storage class")),
        };
        let pointee = match variable
            .result_type
            .and_then(|pointer| self.operands(pointer))
        {
            Some([Operand::StorageClass(_), Operand::IdRef(pointee)]) => *pointee,
            _ => return Err(unread("is not of a pointer type")),
        };
        let decorations = self.decorations.get(&id);
        match class {
            StorageClass::Input | StorageClass::Output => {
                self.add_interface(declarations, id, class == StorageClass::Input, pointee)?;
            }
            StorageClass::PushConstant => {
                // A block whose size the reader cannot tell fails against any translation.
                let span = self.span(pointee).unwrap_or(0..u32::MAX);
                let joined = match declarations.push_constants.take() {
                    Some(known) => known.start.min(span.start)..known.end.max(span.end),
                    None => span,
                };
                declarations.push_constants = Some(joined);
            }
            StorageClass::TaskPayloadWorkgroupEXT => {
                declarations.payload = Some(self.shape(pointee));
                declarations.payload_bytes = self
                    .natural_size(pointee)
                    .ok_or(unread("has a type whose size the checks cannot tell"))?
                    .0;
            }
            StorageClass::Uniform | StorageClass::StorageBuffer | StorageClass::UniformConstant => {
                let (Some(set), Some(binding)) = (
                    decorations.and_then(|decorations| decorations.set),
                    decorations.and_then(|decorations| decorations.binding),
                ) else {
                    return Err(unread("has no descriptor set or binding"));
                };
                let resource = self
                    .resource(class, pointee)
                    .ok_or(unread("has a descriptor type the checks do not read"))?;
                declarations.resources.insert((set, binding), resource);
            }
            StorageClass::Workgroup => {
                let bytes = self
                    .natural_size(pointee)
                    .ok_or(unread("has a type whose size the checks cannot tell"))?
                    .0;
                declarations.workgroup_bytes = declarations.workgroup_bytes.saturating_add(bytes);
            }
            StorageClass::Private | StorageClass::Function => {}
            _ => return Err(unread("is in a storage class the checks do not read")),
        }
        Ok(())
    }

    /// Adds the input or output variable `id` of type `pointee` to `declarations`: as a built-in,
    /// at its location, or as a block whose members carry the built-ins or locations, inside the
    /// arrays of arrayed stages.
    fn add_interface(
        &self,
        declarations: &mut Declarations,
        id: u32,
        input: bool,
        pointee: u32,
    ) -> Result<(), Mismatch> {
        let variable = self.decorations.get(&id);
        let writes = &declarations.writes;
        let mut add = |built_in: Option<BuiltIn>,
                       location: Option<u32>,
                       member: Option<(u32, &Decorations)>,
                       shape: Shape| {
            let written = writes.output(id, member.map(|(index, _)| index));
            let member = member.map(|(_, decorations)| decorations);
            let interpolation = [variable, member]
                .into_iter()
                .flatten()
                .fold(Interpolation::default(), |interpolation, decorations| {
                    interpolation.with(decorations.interpolation)
                });
            match (built_in, location, input) {
                (Some(built_in), _, true) => {
                    declarations.built_in_inputs.insert(built_in);
                }
                // A built-in output the code does not store to has no effect.
                (Some(built_in), _, false) => {
                    if written {
                        declarations.built_in_outputs.insert(built_in, shape);
                    }
                }
                (None, Some(location), true) => {
                    declarations.inputs.insert(
                        slot(location, [variable, member]),
                        Input {
                            shape: shape.without_signedness(),
                            interpolation,
                        },
                    );
                }
                (None, Some(location), false) => {
                    declarations
                        .outputs
                        .insert(slot(location, [variable, member]), shape);
                }
                (None, None, _) => return false,
            }
            true
        };
        if variable.is_some_and(|decorations| {
            decorations.built_in.is_some() || decorations.location.is_some()
        }) {
            add(
                variable.and_then(|decorations| decorations.built_in),
                variable.and_then(|decorations| decorations.location),
                None,
                self.shape(pointee),
            );
            return Ok(());
        }
        let block = self.element(pointee);
        let members = match (self.opcode(block), self.operands(block)) {
            (Some(Op::TypeStruct), Some(members)) => members,
            _ => {
                return Err(Mismatch::Variable {
                    id,
                    problem: "has neither a location nor a built-in",
                });
            }
        };
        for (index, member) in members.iter().enumerate() {
            let decorations = self.members.get(&(block, index as u32));
            let shape = match member {
                Operand::IdRef(member) => self.arrayed(pointee, self.shape(*member)),
                _ => Shape::Other(Op::Nop),
            };
            if !add(
                decorations.and_then(|decorations| decorations.built_in),
                decorations.and_then(|decorations| decorations.location),
                decorations.map(|decorations| (index as u32, decorations)),
                shape,
            ) {
                return Err(Mismatch::Variable {
                    id,
                    problem: "has a block member with neither a location nor a built-in",
                });
            }
        }
        Ok(())
    }

    /// `element` inside the arrays that type `ty` wraps its element type in.
    fn arrayed(&self, ty: u32, element: Shape) -> Shape {
        match (self.opcode(ty), self.operands(ty)) {
            (Some(Op::TypeArray), Some([Operand::IdRef(next), Operand::IdRef(length)])) => {
                let length = self.constant(*length).unwrap_or(u32::MAX);
                Shape::Array(Box::new(self.arrayed(*next, element)), Some(length))
            }
            (Some(Op::TypeRuntimeArray), Some([Operand::IdRef(next)])) => {
                Shape::Array(Box::new(self.arrayed(*next, element)), None)
            }
            _ => element,
        }
    }

    /// The descriptor that a variable of `class` with type `pointee` takes.
    fn resource(&self, class: StorageClass, pointee: u32) -> Option<Resource> {
        let (element, count) = match (self.opcode(pointee)?, self.operands(pointee)?) {
            (Op::TypeArray, [Operand::IdRef(element), Operand::IdRef(length)]) => {
                (*element, Some(self.constant(*length)?))
            }
            (Op::TypeRuntimeArray, [Operand::IdRef(element)]) => (*element, None),
            _ => (pointee, Some(1)),
        };
        let decorations = self.decorations.get(&element);
        let (kind, image) = match (class, self.opcode(element)?) {
            (StorageClass::StorageBuffer, _) => (DescriptorKind::StorageBuffer, None),
            (StorageClass::Uniform, _) if decorations.is_some_and(|d| d.buffer_block) => {
                (DescriptorKind::StorageBuffer, None)
            }
            (StorageClass::Uniform, _) => (DescriptorKind::UniformBuffer, None),
            (_, Op::TypeSampler) => (DescriptorKind::Sampler, None),
            (_, Op::TypeAccelerationStructureKHR) => (DescriptorKind::AccelerationStructure, None),
            (_, Op::TypeSampledImage) => (
                DescriptorKind::CombinedImageSampler,
                Some(self.shape(element)),
            ),
            (_, Op::TypeImage) => {
                let shape = self.shape(element);
                let Shape::Image { dim, sampled, .. } = &shape else {
                    return None;
                };
                let kind = match (dim, sampled) {
                    (Dim::DimSubpassData, _) => DescriptorKind::InputAttachment,
                    (Dim::DimBuffer, 2) => DescriptorKind::StorageTexelBuffer,
                    (Dim::DimBuffer, _) => DescriptorKind::UniformTexelBuffer,
                    (_, 2) => DescriptorKind::StorageImage,
                    _ => DescriptorKind::SampledImage,
                };
                (kind, Some(shape))
            }
            _ => return None,
        };
        Some(Resource { kind, count, image })
    }

    /// The memory and outputs the module's code writes. Fails for a write through a buffer or
    /// image pointer the reader cannot trace to its variable, or through a device address it
    /// cannot trace to its root.
    fn writes(&self, addresses: &mut Addresses) -> Result<Writes, Mismatch> {
        let mut writes = Writes::default();
        for instruction in Self::function_instructions(self.module) {
            let Some(Operand::IdRef(target)) = instruction.operands.first() else {
                continue;
            };
            let pointer = match instruction.class.opcode {
                opcode if POINTER_WRITES.contains(&opcode) => *target,
                // The image operand is loaded from the image variable it writes.
                Op::ImageWrite => self
                    .definition(*target)
                    .filter(|load| load.class.opcode == Op::Load)
                    .and_then(|load| match load.operands.first() {
                        Some(Operand::IdRef(pointer)) => Some(*pointer),
                        _ => None,
                    })
                    .ok_or(Mismatch::UntracedWrite)?,
                _ => continue,
            };
            match self.pointer_class(pointer) {
                Some(StorageClass::PhysicalStorageBuffer) => {
                    let roots = addresses.roots(pointer).ok_or(Mismatch::UntracedWrite)?;
                    writes.addresses.extend(roots);
                }
                Some(
                    StorageClass::StorageBuffer
                    | StorageClass::Uniform
                    | StorageClass::UniformConstant
                    | StorageClass::Image,
                ) => {
                    let binding = self.descriptor(pointer).ok_or(Mismatch::UntracedWrite)?;
                    writes.descriptors.insert(binding);
                }
                Some(StorageClass::Output) => {
                    let (variable, member) =
                        self.output_member(pointer).ok_or(Mismatch::UntracedWrite)?;
                    let members = writes
                        .outputs
                        .entry(variable)
                        .or_insert(Some(BTreeSet::new()));
                    match (members, member) {
                        (Some(members), Some(member)) => {
                            members.insert(member);
                        }
                        (members, _) => *members = None,
                    }
                }
                Some(_) => {}
                None => return Err(Mismatch::UntracedWrite),
            }
        }
        Ok(writes)
    }

    /// The storage class of the pointer `pointer`.
    fn pointer_class(&self, pointer: u32) -> Option<StorageClass> {
        match self.operands(self.definition(pointer)?.result_type?)? {
            [Operand::StorageClass(class), ..] => Some(*class),
            _ => None,
        }
    }

    /// The set and binding of the descriptor variable that `pointer` points into.
    fn descriptor(&self, pointer: u32) -> Option<(u32, u32)> {
        let decorations = self.decorations.get(&self.variable(pointer)?)?;
        Some((decorations.set?, decorations.binding?))
    }

    /// The output variable `pointer` points into, with the block member it points into; none
    /// where it points to the whole block or to a variable that is not a block.
    fn output_member(&self, pointer: u32) -> Option<(u32, Option<u32>)> {
        let mut indices = Vec::new();
        let mut at = pointer;
        let variable = loop {
            let instruction = self.definition(at)?;
            match (instruction.class.opcode, instruction.operands.as_slice()) {
                (Op::Variable, _) => break at,
                (Op::AccessChain | Op::InBoundsAccessChain, [Operand::IdRef(base), rest @ ..]) => {
                    indices.splice(0..0, rest.iter().cloned());
                    at = *base;
                }
                (Op::CopyObject, [Operand::IdRef(base)]) => at = *base,
                _ => return None,
            }
        };
        let pointee = match self.operands(self.definition(variable)?.result_type?)? {
            [Operand::StorageClass(_), Operand::IdRef(pointee)] => *pointee,
            _ => return None,
        };
        // The member index follows one index per array the block is in.
        let mut arrays = 0;
        let mut ty = pointee;
        while let Some((Op::TypeArray | Op::TypeRuntimeArray, [Operand::IdRef(element), ..])) = self
            .definition(ty)
            .map(|instruction| (instruction.class.opcode, instruction.operands.as_slice()))
        {
            arrays += 1;
            ty = *element;
        }
        if self.opcode(ty) != Some(Op::TypeStruct) {
            return Some((variable, None));
        }
        let member = match indices.get(arrays) {
            Some(Operand::IdRef(index)) => Some(self.constant(*index)?),
            _ => None,
        };
        Some((variable, member))
    }

    /// The bytes a push constant block of type `block` spans, from its first member's offset to
    /// its last member's end; none when a member's size cannot be told.
    fn span(&self, block: u32) -> Option<Range<u32>> {
        let members = self.operands(block)?;
        let mut span: Option<Range<u32>> = None;
        for (index, member) in members.iter().enumerate() {
            let Operand::IdRef(member) = member else {
                return None;
            };
            let decorations = self.members.get(&(block, index as u32))?;
            let start = decorations.offset?;
            let end = start.checked_add(self.size(*member, decorations.matrix_stride)?)?;
            span = Some(match span {
                Some(known) => known.start.min(start)..known.end.max(end),
                None => start..end,
            });
        }
        span
    }

    /// The bytes a value of type `ty` occupies in a block, with `matrix_stride` for a matrix.
    fn size(&self, ty: u32, matrix_stride: Option<u32>) -> Option<u32> {
        match (self.opcode(ty)?, self.operands(ty)?) {
            (Op::TypeInt | Op::TypeFloat, [Operand::LiteralBit32(width), ..]) => Some(width / 8),
            (Op::TypeBool, _) => Some(4),
            (Op::TypeVector, [Operand::IdRef(component), Operand::LiteralBit32(count)]) => {
                self.size(*component, None)?.checked_mul(*count)
            }
            (Op::TypeMatrix, [_, Operand::LiteralBit32(columns)]) => {
                matrix_stride?.checked_mul(*columns)
            }
            (Op::TypeArray, [Operand::IdRef(_), Operand::IdRef(length)]) => {
                let stride = self.decorations.get(&ty)?.array_stride?;
                stride.checked_mul(self.constant(*length)?)
            }
            (Op::TypeStruct, _) => self.span(ty).map(|span| span.end),
            (Op::TypePointer, _) => Some(8),
            _ => None,
        }
    }

    /// The bytes and alignment of a value of type `ty` laid out with each scalar at its own
    /// alignment: the least memory a variable of the type occupies.
    fn natural_size(&self, ty: u32) -> Option<(u32, u32)> {
        match (self.opcode(ty)?, self.operands(ty)?) {
            (Op::TypeInt | Op::TypeFloat, [Operand::LiteralBit32(width), ..]) => {
                Some((width / 8, width / 8))
            }
            (Op::TypeBool, _) => Some((4, 4)),
            (
                Op::TypeVector | Op::TypeMatrix,
                [Operand::IdRef(part), Operand::LiteralBit32(count)],
            ) => {
                let (size, align) = self.natural_size(*part)?;
                Some((size.checked_mul(*count)?, align))
            }
            (Op::TypeArray, [Operand::IdRef(element), Operand::IdRef(length)]) => {
                let (size, align) = self.natural_size(*element)?;
                let stride = size.checked_next_multiple_of(align)?;
                Some((stride.checked_mul(self.constant(*length)?)?, align))
            }
            (Op::TypeStruct, members) => {
                members
                    .iter()
                    .try_fold((0u32, 1u32), |(end, align), member| {
                        let Operand::IdRef(member) = member else {
                            return None;
                        };
                        let (size, member_align) = self.natural_size(*member)?;
                        let start = end.checked_next_multiple_of(member_align)?;
                        Some((start.checked_add(size)?, align.max(member_align)))
                    })
            }
            _ => None,
        }
    }

    /// The structure of type `ty`.
    fn shape(&self, ty: u32) -> Shape {
        let shape = |id: &u32| Box::new(self.shape(*id));
        let Some(instruction) = self.definition(ty) else {
            return Shape::Other(Op::Nop);
        };
        match (instruction.class.opcode, instruction.operands.as_slice()) {
            (Op::TypeBool, _) => Shape::Bool,
            (Op::TypeInt, [Operand::LiteralBit32(width), Operand::LiteralBit32(signed)]) => {
                Shape::Int {
                    width: *width,
                    signed: *signed != 0,
                }
            }
            (Op::TypeFloat, [Operand::LiteralBit32(width), ..]) => Shape::Float(*width),
            (Op::TypeVector, [Operand::IdRef(component), Operand::LiteralBit32(count)]) => {
                Shape::Vector(shape(component), *count)
            }
            (Op::TypeMatrix, [Operand::IdRef(column), Operand::LiteralBit32(count)]) => {
                Shape::Matrix(shape(column), *count)
            }
            (Op::TypeArray, [Operand::IdRef(element), Operand::IdRef(length)]) => Shape::Array(
                shape(element),
                Some(self.constant(*length).unwrap_or(u32::MAX)),
            ),
            (Op::TypeRuntimeArray, [Operand::IdRef(element)]) => Shape::Array(shape(element), None),
            (Op::TypeStruct, members) => Shape::Struct(
                members
                    .iter()
                    .map(|member| match member {
                        Operand::IdRef(member) => self.shape(*member),
                        _ => Shape::Other(Op::Nop),
                    })
                    .collect(),
            ),
            (
                Op::TypeImage,
                [
                    Operand::IdRef(sampled_type),
                    Operand::Dim(dim),
                    Operand::LiteralBit32(_depth),
                    Operand::LiteralBit32(arrayed),
                    Operand::LiteralBit32(multisampled),
                    Operand::LiteralBit32(sampled),
                    Operand::ImageFormat(format),
                    ..,
                ],
            ) => Shape::Image {
                sampled_type: shape(sampled_type),
                dim: *dim,
                arrayed: *arrayed,
                multisampled: *multisampled,
                sampled: *sampled,
                format: *format,
            },
            (Op::TypeSampler, _) => Shape::Sampler,
            (Op::TypeSampledImage, [Operand::IdRef(image)]) => Shape::SampledImage(shape(image)),
            (Op::TypeAccelerationStructureKHR, _) => Shape::AccelerationStructure,
            (Op::TypePointer | Op::TypeForwardPointer, [Operand::StorageClass(class), ..]) => {
                Shape::Pointer(*class)
            }
            (opcode, _) => Shape::Other(opcode),
        }
    }

    /// Reads the execution modes and local size of the module's entry points.
    fn read_modes(&self, declarations: &mut Declarations) {
        let literals = |operands: &[Operand]| -> Vec<u32> {
            operands
                .iter()
                .map(|operand| match operand {
                    Operand::LiteralBit32(value) => *value,
                    _ => u32::MAX,
                })
                .collect()
        };
        for instruction in &self.module.execution_modes {
            let [_, Operand::ExecutionMode(mode), rest @ ..] = instruction.operands.as_slice()
            else {
                continue;
            };
            match (instruction.class.opcode, mode) {
                (Op::ExecutionMode, ExecutionMode::LocalSize) => {
                    declarations.local_size = literals(rest).try_into().ok();
                }
                (_, ExecutionMode::LocalSizeId) => {
                    declarations.local_size = rest
                        .iter()
                        .map(|operand| match operand {
                            Operand::IdRef(id) => self.constant(*id).unwrap_or(u32::MAX),
                            _ => u32::MAX,
                        })
                        .collect::<Vec<_>>()
                        .try_into()
                        .ok();
                }
                (_, mode) if SHAPE_MODES.contains(mode) => {
                    declarations.modes.insert((*mode, literals(rest)));
                }
                (_, mode) if FLOAT_CONTROL_MODES.contains(mode) => {
                    declarations.float_controls.insert((*mode, literals(rest)));
                }
                _ => {}
            }
        }
        // A WorkgroupSize built-in constant overrides the local size modes.
        let workgroup_size = self.decorations.iter().find_map(|(id, decorations)| {
            (decorations.built_in == Some(BuiltIn::WorkgroupSize)).then_some(*id)
        });
        if let Some(Some([Operand::IdRef(x), Operand::IdRef(y), Operand::IdRef(z)])) =
            workgroup_size.map(|id| self.operands(id))
        {
            declarations.local_size = [*x, *y, *z]
                .map(|id| self.constant(id).unwrap_or(u32::MAX))
                .into();
        }
    }

    /// The value of the 32-bit integer constant `id`.
    fn constant(&self, id: u32) -> Option<u32> {
        let instruction = self.definition(id)?;
        match (instruction.class.opcode, instruction.operands.as_slice()) {
            (Op::Constant | Op::SpecConstant, [Operand::LiteralBit32(value)]) => Some(*value),
            _ => None,
        }
    }

    /// The element type of `ty` with its arrays removed.
    fn element(&self, mut ty: u32) -> u32 {
        while let Some((Op::TypeArray | Op::TypeRuntimeArray, [Operand::IdRef(element), ..])) = self
            .definition(ty)
            .map(|instruction| (instruction.class.opcode, instruction.operands.as_slice()))
        {
            ty = *element;
        }
        ty
    }

    fn opcode(&self, id: u32) -> Option<Op> {
        Some(self.definition(id)?.class.opcode)
    }

    fn operands(&self, id: u32) -> Option<&'a [Operand]> {
        Some(self.definition(id)?.operands.as_slice())
    }
}

/// Records `decoration` with its literal operands `rest` in `decorations`.
fn record(decorations: &mut Decorations, decoration: Decoration, rest: &[Operand]) {
    let literal = || match rest.first() {
        Some(Operand::LiteralBit32(value)) => Some(*value),
        _ => None,
    };
    match decoration {
        Decoration::DescriptorSet => decorations.set = literal(),
        Decoration::Binding => decorations.binding = literal(),
        Decoration::Location => decorations.location = literal(),
        Decoration::Component => decorations.component = literal(),
        Decoration::Index => decorations.index = literal(),
        Decoration::Offset => decorations.offset = literal(),
        Decoration::ArrayStride => decorations.array_stride = literal(),
        Decoration::MatrixStride => decorations.matrix_stride = literal(),
        Decoration::BuiltIn => {
            if let Some(Operand::BuiltIn(built_in)) = rest.first() {
                decorations.built_in = Some(*built_in);
            }
        }
        Decoration::Patch => decorations.patch = true,
        Decoration::PerPrimitiveEXT => decorations.per_primitive = true,
        Decoration::Flat => decorations.interpolation.flat = true,
        Decoration::NoPerspective => decorations.interpolation.no_perspective = true,
        Decoration::Centroid => decorations.interpolation.centroid = true,
        Decoration::Sample => decorations.interpolation.sample = true,
        Decoration::BufferBlock => decorations.buffer_block = true,
        _ => {}
    }
}
