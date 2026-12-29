use super::*;
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
pub(super) struct InterfaceResource {
    variable: u32,
    pointer: u32,
    scalar: u32,
    components: u8,
    first_component: u8,
    vertex_array: bool,
    component_array: bool,
    location_index: Option<u8>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Scalar {
    Word,
    Signed,
    Float,
    Boolean,
}

fn attribute_type(
    attribute: Attribute,
    output: bool,
    capture: Option<GraphicsDefinitions<'_>>,
) -> Option<(Scalar, u8)> {
    let stage = capture.map_or(Stage::Compute, |definitions| definitions.stage());
    match attribute {
        Attribute::User(location)
            if location < 32
                && !matches!(stage, Stage::Compute | Stage::Task | Stage::Mesh)
                && !(stage == Stage::Fragment && output) =>
        {
            if stage == Stage::Vertex && !output {
                let state = capture?.state;
                let ty = state.attribute_types[usize::from(location)];
                let scalar = if ty & 8 != 0 {
                    match ty & 7 {
                        4 | 5 => Scalar::Word,
                        _ => Scalar::Signed,
                    }
                } else {
                    match ty & 7 {
                        0 => Scalar::Float,
                        1 => Scalar::Signed,
                        2 => Scalar::Word,
                        3 if !capture?.host.scaled_vertex_formats => Scalar::Signed,
                        4 if !capture?.host.scaled_vertex_formats => Scalar::Word,
                        3 | 4 => Scalar::Float,
                        _ => return None,
                    }
                };
                Some((scalar, 4))
            } else {
                Some((Scalar::Float, 4))
            }
        }
        Attribute::Color(location) if output && stage == Stage::Fragment && location < 8 => {
            let state = capture?.state;
            let scalar = match state.fragment_output_types[usize::from(location)] & 0x3f {
                0 => Scalar::Float,
                1 => Scalar::Signed,
                2 => Scalar::Word,
                _ => return None,
            };
            Some((scalar, 4))
        }
        Attribute::PatchUser(location)
            if location < 31
                && ((stage == Stage::TessellationControl && output)
                    || (stage == Stage::TessellationEvaluation && !output)) =>
        {
            Some((Scalar::Float, 4))
        }
        Attribute::BuiltIn(builtin) => {
            use spv::BuiltIn::*;
            match (stage, output, builtin) {
                (_, false, SubgroupLocalInvocationId) => Some((Scalar::Word, 1)),
                (
                    _,
                    false,
                    SubgroupEqMask | SubgroupLtMask | SubgroupLeMask | SubgroupGtMask
                    | SubgroupGeMask,
                ) => Some((Scalar::Word, 4)),
                (
                    Stage::Compute | Stage::Task | Stage::Mesh,
                    false,
                    LocalInvocationId | WorkgroupId | GlobalInvocationId | NumWorkgroups,
                ) => Some((Scalar::Word, 3)),
                (Stage::Compute, false, SubgroupId | SubgroupSize) => Some((Scalar::Word, 1)),
                (Stage::Vertex, true, Position) => Some((Scalar::Float, 4)),
                (Stage::Vertex, true, PointSize) => Some((Scalar::Float, 1)),
                (Stage::Vertex, true, ClipDistance) | (Stage::Fragment, false, ClipDistance) => {
                    Some((Scalar::Float, 8))
                }
                (Stage::Geometry, true, Layer) => Some((Scalar::Signed, 1)),
                (Stage::Fragment, false, Layer | ViewportIndex) => Some((Scalar::Signed, 1)),
                (Stage::Fragment, false, PointCoord) => Some((Scalar::Float, 2)),
                (Stage::Geometry, true, ViewportIndex) => Some((Scalar::Signed, 1)),
                (Stage::Vertex | Stage::TessellationEvaluation, true, ViewportIndex)
                    if capture?.host.viewport_index_vertex_tessellation =>
                {
                    Some((Scalar::Signed, 1))
                }
                (
                    Stage::Vertex
                    | Stage::TessellationControl
                    | Stage::TessellationEvaluation
                    | Stage::Geometry,
                    true,
                    ViewportMaskNV,
                )
                | (Stage::Fragment, false, ViewportMaskNV)
                    if capture?.host.viewport_mask =>
                {
                    Some((Scalar::Signed, 1))
                }
                (Stage::Vertex | Stage::TessellationEvaluation, true, Layer)
                    if capture?.host.layer_vertex_tessellation =>
                {
                    Some((Scalar::Signed, 1))
                }
                (
                    Stage::TessellationControl | Stage::TessellationEvaluation | Stage::Geometry,
                    _,
                    Position,
                ) => Some((Scalar::Float, 4)),
                (
                    Stage::TessellationControl | Stage::TessellationEvaluation | Stage::Geometry,
                    true,
                    PointSize,
                ) => Some((Scalar::Float, 1)),
                (
                    Stage::TessellationControl | Stage::TessellationEvaluation | Stage::Geometry,
                    _,
                    ClipDistance,
                ) => Some((Scalar::Float, 8)),
                (Stage::TessellationControl | Stage::Geometry, false, InvocationId) => {
                    Some((Scalar::Signed, 1))
                }
                (
                    Stage::TessellationControl | Stage::TessellationEvaluation,
                    false,
                    PatchVertices,
                ) => Some((Scalar::Signed, 1)),
                (
                    Stage::TessellationControl | Stage::TessellationEvaluation | Stage::Geometry,
                    false,
                    PrimitiveId,
                )
                | (Stage::Geometry, true, PrimitiveId) => Some((Scalar::Signed, 1)),
                (Stage::Fragment, false, PrimitiveId) if capture?.host.geometry_shaders => {
                    Some((Scalar::Signed, 1))
                }
                (Stage::TessellationEvaluation, false, TessCoord) => Some((Scalar::Float, 3)),
                (Stage::TessellationControl, true, TessLevelOuter)
                | (Stage::TessellationEvaluation, false, TessLevelOuter) => {
                    Some((Scalar::Float, 4))
                }
                (Stage::TessellationControl, true, TessLevelInner)
                | (Stage::TessellationEvaluation, false, TessLevelInner) => {
                    Some((Scalar::Float, 2))
                }
                (
                    Stage::Vertex,
                    false,
                    VertexIndex | InstanceIndex | BaseInstance | BaseVertex | DrawIndex,
                ) => Some((Scalar::Signed, 1)),
                (Stage::Fragment, false, FragCoord) => Some((Scalar::Float, 4)),
                (Stage::Fragment, false, ShadingRateKHR) if capture?.host.fragment_shading_rate => {
                    Some((Scalar::Word, 1))
                }
                (Stage::Fragment, false, FrontFacing | HelperInvocation) => {
                    Some((Scalar::Boolean, 1))
                }
                (Stage::Fragment, true, FragDepth) => Some((Scalar::Float, 1)),
                (Stage::Fragment, true, SampleMask) => Some((Scalar::Signed, 1)),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(super) fn per_vertex(attribute: Attribute, output: bool, stage: Stage) -> bool {
    matches!(
        attribute,
        Attribute::User(_)
            | Attribute::BuiltIn(
                spv::BuiltIn::Position | spv::BuiltIn::PointSize | spv::BuiltIn::ClipDistance
            )
    ) && if output {
        stage == Stage::TessellationControl
    } else {
        matches!(
            stage,
            Stage::TessellationControl | Stage::TessellationEvaluation | Stage::Geometry
        )
    }
}

pub(super) fn valid_attribute(
    attribute: Attribute,
    component: u8,
    output: bool,
    capture: Option<GraphicsDefinitions<'_>>,
) -> bool {
    attribute_type(attribute, output, capture).is_some_and(|(_, count)| component < count)
}

pub(super) fn valid_indexed_attribute(
    output: bool,
    vertex: bool,
    capture: Option<GraphicsDefinitions<'_>>,
) -> bool {
    let Some(definitions) = capture else {
        return false;
    };
    definitions.stage() != Stage::Compute
        && !(output && definitions.stage() == Stage::Fragment)
        && vertex == per_vertex(Attribute::User(0), output, definitions.stage())
        && if output {
            definitions.output_indexed
        } else {
            definitions.input_indexed
        }
}

/// Whether translation captures output word `word` of the last stage of the vertex pipeline:
/// the point size, the position, the generic outputs and the clip distances.
pub fn captures_output_word(word: u8) -> bool {
    matches!(word, 27..=159 | 176..=183)
}

/// Whether translation captures into a buffer of `stride` bytes: a nonzero multiple of a word.
pub fn captures_with_stride(stride: u32) -> bool {
    stride != 0 && stride.is_multiple_of(4)
}

pub(super) fn feedback_layout(
    stage: &StageCapture,
    host: &HostCapabilities,
) -> Result<Option<TransformFeedbackLayout>, ShaderError> {
    let Some(layout) = stage
        .resources()
        .transform_feedback()
        .native_layout(host.transform_feedback)
    else {
        return Ok(None);
    };
    for (word, outputs) in layout.outputs.iter().enumerate() {
        for output in outputs {
            if !u8::try_from(word).is_ok_and(captures_output_word) {
                return Err(ShaderError::UnsupportedState(
                    "transform feedback attribute",
                ));
            }
            if !captures_with_stride(output.stride)
                || output
                    .offset
                    .checked_add(4)
                    .is_none_or(|end| end > output.stride)
            {
                return Err(ShaderError::UnsupportedState("transform feedback stride"));
            }
        }
    }
    Ok(Some(layout))
}

/// The longest run of the `components` words from `word` that one buffer
/// captures in order, each word at the 4 bytes after the previous one: the
/// run's first capture and its length in words. Of equal runs, the one in
/// the lowest buffer wins.
fn feedback_run(
    layout: &TransformFeedbackLayout,
    word: usize,
    components: u8,
) -> Option<(TransformFeedbackOutput, u8)> {
    let mut longest: Option<(TransformFeedbackOutput, u8)> = None;
    for &first in &layout.outputs[word] {
        let mut length = 1;
        while length < components
            && layout.outputs[word + usize::from(length)].contains(&TransformFeedbackOutput {
                offset: first.offset + 4 * u32::from(length),
                ..first
            })
        {
            length += 1;
        }
        if longest.is_none_or(|(_, longest)| length > longest) {
            longest = Some((first, length));
        }
    }
    longest
}

fn feedback_word(attribute: Attribute) -> Option<usize> {
    match attribute {
        Attribute::BuiltIn(spv::BuiltIn::PointSize) => Some(27),
        Attribute::BuiltIn(spv::BuiltIn::Position) => Some(28),
        Attribute::BuiltIn(spv::BuiltIn::ClipDistance) => Some(176),
        Attribute::User(location) => Some(32 + usize::from(location) * 4),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct InterfaceDeclaration {
    attribute: Attribute,
    output: bool,
    scalar: Scalar,
    components: u8,
    first_component: u8,
    indexed: bool,
    vertex_array: bool,
    location: Option<u32>,
    feedback: Option<TransformFeedbackOutput>,
}

/// An output that only stream output reads. It copies output components
/// whose captures their own declarations can't take: a component captured
/// into several places, or a built-in captured in part or out of order.
/// Each store to a source component also stores to its copy.
struct FeedbackCopy {
    location: u32,
    first_component: u8,
    /// The output component each word copies, in capture order.
    sources: Vec<(Attribute, u8)>,
    feedback: TransformFeedbackOutput,
}

/// The copies that take the captures `declarations` leave, placed by
/// `place_feedback_copies`.
fn feedback_copies(
    declarations: &[InterfaceDeclaration],
    layout: Option<&TransformFeedbackLayout>,
    stage: Stage,
    linkage: Option<&StageLinkage>,
) -> Result<Vec<FeedbackCopy>, ShaderError> {
    let Some(layout) = layout.filter(|_| {
        matches!(
            stage,
            Stage::Vertex | Stage::TessellationEvaluation | Stage::Geometry
        ) && !linkage.is_some_and(|linkage| linkage.geometry_follows)
    }) else {
        return Ok(Vec::new());
    };
    let mut taken = BTreeSet::new();
    let next_input_locations = linkage.map_or(0, |linkage| linkage.next_input_locations);
    for location in (0..32).filter(|location| next_input_locations & (1 << location) != 0) {
        taken.extend((0..4).map(|component| (location, component)));
    }
    let mut captures = Vec::new();
    for declaration in declarations.iter().filter(|declaration| declaration.output) {
        let InterfaceDeclaration {
            attribute,
            components,
            first_component,
            feedback,
            ..
        } = *declaration;
        let declared = first_component..first_component + components;
        if let Attribute::User(location) = attribute {
            taken.extend(
                declared
                    .clone()
                    .map(|component| (u32::from(location), component)),
            );
        }
        let Some(base) = feedback_word(attribute) else {
            continue;
        };
        for component in declared {
            for &capture in &layout.outputs[base + usize::from(component)] {
                let own = feedback.is_some_and(|own| {
                    capture
                        == TransformFeedbackOutput {
                            offset: own.offset + 4 * u32::from(component - first_component),
                            ..own
                        }
                });
                if !own {
                    captures.push((capture, (attribute, component)));
                }
            }
        }
    }
    captures.sort_by_key(|(capture, _)| (capture.buffer, capture.offset));
    let mut copies = Vec::<FeedbackCopy>::new();
    for (capture, source) in captures {
        match copies.last_mut() {
            Some(copy)
                if copy.feedback.buffer == capture.buffer
                    && copy.sources.len() < 4
                    && copy.feedback.offset + 4 * copy.sources.len() as u32 == capture.offset =>
            {
                copy.sources.push(source);
            }
            _ => copies.push(FeedbackCopy {
                location: 0,
                first_component: 0,
                sources: vec![source],
                feedback: capture,
            }),
        }
    }
    place_feedback_copies(&mut copies, taken)?;
    Ok(copies)
}

/// Places each copy at output components no declaration uses and the next
/// stage can't read: `taken`, as (location, component). Copies only use the
/// guest's 32 attribute locations, so a program never declares more output
/// locations than a guest program can.
fn place_feedback_copies(
    copies: &mut [FeedbackCopy],
    mut taken: BTreeSet<(u32, u8)>,
) -> Result<(), ShaderError> {
    for copy in copies {
        let width = copy.sources.len() as u8;
        let (location, first_component) = (0..32)
            .flat_map(|location| (0..=4 - width).map(move |component| (location, component)))
            .find(|&(location, first)| {
                (first..first + width).all(|component| !taken.contains(&(location, component)))
            })
            .ok_or(ShaderError::UnsupportedState(
                "transform feedback copy location",
            ))?;
        taken.extend((first_component..first_component + width).map(|c| (location, c)));
        copy.location = location;
        copy.first_component = first_component;
    }
    Ok(())
}

/// One component of a stream output copy: the copy's variable and, for a
/// vector, the component's index in it.
#[derive(Clone, Copy)]
pub(super) struct CopyComponent {
    variable: u32,
    index: Option<u32>,
}

pub(super) struct InterfacePlan {
    declarations: Vec<InterfaceDeclaration>,
    copies: Vec<FeedbackCopy>,
    pub(super) feedback: Vec<TransformFeedbackDeclaration>,
    pub(super) io: GraphicsIo,
    pub(super) dual_source_blend: bool,
}

fn operation_interface(opcode: Opcode, stage: Stage) -> Option<(Attribute, bool, u8)> {
    Some(match opcode {
        Opcode::ShuffleXor { .. } | Opcode::WarpShuffle { .. } | Opcode::SwizzleAdd => (
            Attribute::BuiltIn(spv::BuiltIn::SubgroupLocalInvocationId),
            false,
            0,
        ),
        Opcode::LoadInput { builtin, component } => (Attribute::BuiltIn(builtin), false, component),
        Opcode::LoadAttribute {
            attribute,
            output,
            component,
        }
        | Opcode::LoadVertexAttribute {
            attribute,
            output,
            component,
        } => (attribute, output, component),
        Opcode::StoreAttribute {
            attribute,
            component,
        }
        | Opcode::StoreVertexAttribute {
            attribute,
            component,
        } => (attribute, true, component),
        Opcode::Texture(texture) if texture.scale_index.is_some() && stage == Stage::Fragment => {
            (Attribute::BuiltIn(spv::BuiltIn::FragCoord), false, 0)
        }
        _ => return None,
    })
}
fn interface_components(
    attribute: Attribute,
    output: bool,
    requested_component: u8,
    capture: Option<GraphicsDefinitions<'_>>,
    linkage: Option<&StageLinkage>,
) -> (Scalar, u8, u8) {
    let (scalar, mut components) = attribute_type(attribute, output, capture).unwrap();
    let mut first_component = 0;
    if let Attribute::User(location) = attribute {
        let grouping = capture
            .filter(|definitions| {
                (!output && definitions.stage() == Stage::Fragment)
                    || (output && linkage.is_some_and(|linkage| linkage.last_in_vertex_pipeline))
            })
            .and_then(|definitions| {
                definitions
                    .feedback
                    .native_layout(definitions.host.transform_feedback)
            });
        if let Some(grouping) = grouping {
            let base = 32 + usize::from(location) * 4;
            let prefix = feedback_run(&grouping, base, 4).map_or(1, |(_, length)| length);
            if requested_component < prefix {
                components = prefix;
            } else {
                components = 1;
                first_component = requested_component;
            }
        }
    }
    (scalar, components, first_component)
}
/// The capture an output declaration takes itself: one buffer capturing all
/// its components in order. Other captures of its components go to copies.
fn interface_feedback(
    attribute: Attribute,
    output: bool,
    components: u8,
    first_component: u8,
    stage: Stage,
    layout: Option<&TransformFeedbackLayout>,
) -> Option<TransformFeedbackOutput> {
    if !output
        || !matches!(
            stage,
            Stage::Vertex | Stage::TessellationEvaluation | Stage::Geometry
        )
    {
        return None;
    }
    let word = feedback_word(attribute)? + usize::from(first_component);
    feedback_run(layout?, word, components)
        .filter(|&(_, length)| length == components)
        .map(|(first, _)| first)
}
fn interface_usage(
    declarations: &[InterfaceDeclaration],
    copies: &[FeedbackCopy],
    stage: Stage,
) -> (GraphicsIo, Vec<TransformFeedbackDeclaration>) {
    let mut feedback = BTreeMap::<u32, TransformFeedbackDeclaration>::new();
    let mut capture = |value: TransformFeedbackOutput, words: u32| {
        let data_size = value.offset + words * 4;
        feedback
            .entry(value.buffer)
            .and_modify(|d| d.data_size = d.data_size.max(data_size))
            .or_insert(TransformFeedbackDeclaration {
                buffer: value.buffer,
                stride: value.stride,
                data_size,
            });
    };
    let mut io = GraphicsIo::default();
    for declaration in declarations {
        let InterfaceDeclaration {
            attribute,
            output,
            components,
            location,
            ..
        } = *declaration;
        let locations = if declaration.indexed { 16 } else { 1 };
        if let Some(location) = location {
            let extent = if output {
                &mut io.output_locations
            } else {
                &mut io.input_locations
            };
            *extent = (*extent).max(location + locations);
        }
        let patch = matches!(
            attribute,
            Attribute::PatchUser(_)
                | Attribute::BuiltIn(spv::BuiltIn::TessLevelOuter | spv::BuiltIn::TessLevelInner)
        );
        if !output
            && !patch
            && matches!(
                stage,
                Stage::TessellationControl | Stage::TessellationEvaluation
            )
            && !declaration.vertex_array
        {
            continue;
        }
        let count = match (output, patch) {
            (false, false) => &mut io.input,
            (true, false) => &mut io.output,
            (false, true) => &mut io.patch_input,
            (true, true) => &mut io.patch_output,
        };
        *count += u32::from(components) * locations;
        io.point_size |= attribute == Attribute::BuiltIn(spv::BuiltIn::PointSize);
        io.clip_distance |= attribute == Attribute::BuiltIn(spv::BuiltIn::ClipDistance);
        if let Some(value) = declaration.feedback {
            capture(value, u32::from(components));
        }
    }
    for copy in copies {
        let words = copy.sources.len() as u32;
        io.output += words;
        io.output_locations = io.output_locations.max(copy.location + 1);
        capture(copy.feedback, words);
    }
    (io, feedback.into_values().collect())
}
impl InterfacePlan {
    pub(super) fn new<'a>(
        graphs: impl Iterator<Item = &'a SsaGraph> + Clone,
        capture: Option<GraphicsDefinitions<'_>>,
        linkage: Option<&StageLinkage>,
    ) -> Result<Self, ShaderError> {
        let stage = capture.map_or(Stage::Compute, GraphicsDefinitions::stage);
        let layout = capture
            .filter(|_| linkage.is_some_and(|linkage| linkage.last_in_vertex_pipeline))
            .and_then(|definitions| {
                definitions
                    .feedback
                    .native_layout(definitions.host.transform_feedback)
            });
        let mut declarations = Vec::<InterfaceDeclaration>::new();
        let mut occupied = BTreeSet::new();
        let mut indexed = BTreeSet::new();
        for output in [false, true] {
            if capture.is_some_and(|definitions| if output { definitions.output_indexed } else { definitions.input_indexed })
                && graphs.clone().flat_map(|graph| &graph.graph.blocks).flat_map(|block| &block.operations).any(|operation| {
                matches!(operation.opcode, Opcode::LoadIndexedAttribute { output: side, .. } if side == output)
                    || output && matches!(operation.opcode, Opcode::StoreIndexedAttribute { .. })
                    || matches!(operation.opcode, Opcode::LoadAttribute { attribute: Attribute::User(_), output: side, .. } | Opcode::LoadVertexAttribute { attribute: Attribute::User(_), output: side, .. } if side == output)
                    || output && matches!(operation.opcode, Opcode::StoreAttribute { attribute: Attribute::User(_), .. } | Opcode::StoreVertexAttribute { attribute: Attribute::User(_), .. })
            }) {
                let definitions = capture.unwrap();
                if definitions.feedback.native_layout(definitions.host.transform_feedback).is_some()
                    && ((!output && stage == Stage::Fragment)
                        || (output && linkage.is_some_and(|linkage| linkage.last_in_vertex_pipeline))) {
                    return Err(ShaderError::UnsupportedState("indexed transform feedback interface (invalid SPIR-V)"));
                }
                declarations.push(InterfaceDeclaration {
                    attribute: Attribute::User(0), output, scalar: Scalar::Float,
                    components: 4, first_component: 0, indexed: true,
                    vertex_array: per_vertex(Attribute::User(0), output, stage),
                    location: Some(0), feedback: None,
                });
                for location in 0..16 {
                    for component in 0..4 {
                        occupied.insert((output, Attribute::User(location), component));
                    }
                }
                indexed.insert(output);
            }
        }
        for operation in graphs
            .clone()
            .flat_map(|g| &g.graph.blocks)
            .flat_map(|b| &b.operations)
        {
            let Some((attribute, output, requested_component)) =
                operation_interface(operation.opcode, stage)
            else {
                continue;
            };
            if indexed.contains(&output)
                && matches!(attribute, Attribute::User(location) if location >= 16)
            {
                return Err(ShaderError::UnsupportedState("indexed attribute location"));
            }
            if occupied.contains(&(output, attribute, requested_component)) {
                continue;
            }
            let (scalar, components, first_component) =
                interface_components(attribute, output, requested_component, capture, linkage);
            let feedback = interface_feedback(
                attribute,
                output,
                components,
                first_component,
                stage,
                layout.as_ref(),
            );

            let location = match attribute {
                Attribute::User(location) => Some(u32::from(location)),
                Attribute::Color(location) => Some(
                    if location == 1 && capture.is_some_and(|d| d.state.dual_source_blend) {
                        0
                    } else {
                        u32::from(location)
                    },
                ),
                Attribute::PatchUser(location) => {
                    Some(u32::from(linkage.unwrap().per_patch_location(location)))
                }
                _ => None,
            };
            declarations.push(InterfaceDeclaration {
                attribute,
                output,
                scalar,
                components,
                first_component,
                indexed: false,
                vertex_array: per_vertex(attribute, output, stage),
                location,
                feedback,
            });
            for component in first_component..first_component + components {
                occupied.insert((output, attribute, component));
            }
        }
        // The task and mesh prologues store the initial count from the first
        // invocation, and the mesh epilogue copies the elements of each
        // invocation by its local index.
        let invocation = Attribute::BuiltIn(spv::BuiltIn::LocalInvocationId);
        if matches!(stage, Stage::Task | Stage::Mesh) && !occupied.contains(&(false, invocation, 0))
        {
            let (scalar, components, first_component) =
                interface_components(invocation, false, 0, capture, linkage);
            declarations.push(InterfaceDeclaration {
                attribute: invocation,
                output: false,
                scalar,
                components,
                first_component,
                indexed: false,
                vertex_array: false,
                location: None,
                feedback: None,
            });
        }
        let copies = feedback_copies(&declarations, layout.as_ref(), stage, linkage)?;
        let (io, feedback) = interface_usage(&declarations, &copies, stage);
        Ok(Self {
            dual_source_blend: capture.is_some_and(|d| d.state.dual_source_blend)
                && occupied.contains(&(true, Attribute::Color(1), 0)),
            declarations,
            copies,
            feedback,
            io,
        })
    }
}

impl Emitter {
    pub(super) fn declare_interfaces<'a>(
        &mut self,
        graphs: impl Iterator<Item = &'a SsaGraph> + Clone,
        capture: Option<GraphicsDefinitions<'_>>,
        linkage: Option<&StageLinkage>,
        plan: &InterfacePlan,
    ) {
        let subgroup_uniform_address = self
            .addresses
            .as_ref()
            .is_some_and(|addresses| addresses.subgroup_uniform);
        if let Some(requirements) =
            subgroup_requirements(graphs.clone(), 0, subgroup_uniform_address)
        {
            self.b.capability(spv::Capability::GroupNonUniform);
            if requirements.vote {
                self.b.capability(spv::Capability::GroupNonUniformVote);
            }
            // `in_active_lanes` takes a ballot for each vote.
            if requirements.ballot || (requirements.vote && self.ballots_include_inactive_lanes) {
                self.b.capability(spv::Capability::GroupNonUniformBallot);
            }
            if requirements.shuffle {
                self.b.capability(spv::Capability::GroupNonUniformShuffle);
            }
            if requirements.clustered {
                self.b.capability(spv::Capability::GroupNonUniformClustered);
            }
        }
        for declaration in &plan.declarations {
            let InterfaceDeclaration {
                attribute,
                output,
                scalar,
                components,
                first_component,
                ..
            } = *declaration;
            if declaration.indexed {
                self.declare_indexed_interface(output, capture.unwrap());
                continue;
            }
            let integer = matches!(scalar, Scalar::Word | Scalar::Signed);
            let scalar = match scalar {
                Scalar::Word => self.uint,
                Scalar::Signed => self.sint,
                Scalar::Float => self.float,
                Scalar::Boolean => self.boolean,
            };
            let component_array = matches!(
                attribute,
                Attribute::BuiltIn(
                    spv::BuiltIn::ClipDistance
                        | spv::BuiltIn::SampleMask
                        | spv::BuiltIn::TessLevelOuter
                        | spv::BuiltIn::TessLevelInner
                        | spv::BuiltIn::ViewportMaskNV
                )
            );
            let mut ty = if component_array {
                let count = self.constant(u32::from(components));
                self.b.type_array(scalar, count)
            } else if components == 1 {
                scalar
            } else {
                self.b.type_vector(scalar, u32::from(components))
            };
            let vertex_array = declaration.vertex_array;
            if vertex_array {
                let GraphicsDefinitions { header, state, .. } = capture.unwrap();
                let count = if output {
                    header.threads_per_input_primitive
                } else if self.stage == Stage::Geometry {
                    state.topology.vertex_count()
                } else {
                    32
                };
                let count = self.constant(count);
                ty = self.b.type_array(ty, count);
            }
            let class = if output {
                spv::StorageClass::Output
            } else {
                spv::StorageClass::Input
            };
            let pointer = self.b.type_pointer(None, class, ty);
            let variable = self.b.variable(pointer, None, class, None);
            match attribute {
                Attribute::User(location) | Attribute::Color(location) => {
                    let index = if matches!(attribute, Attribute::Color(1))
                        && capture.is_some_and(|definitions| definitions.state.dual_source_blend)
                    {
                        1
                    } else {
                        0
                    };
                    let location = if index == 1 { 0 } else { location };
                    if matches!(attribute, Attribute::Color(_)) {
                        self.b.decorate(
                            variable,
                            spv::Decoration::Index,
                            [Operand::LiteralBit32(index)],
                        );
                    }
                    if first_component != 0
                        || components == 1 && matches!(attribute, Attribute::User(_))
                    {
                        self.b.decorate(
                            variable,
                            spv::Decoration::Component,
                            [Operand::LiteralBit32(u32::from(first_component))],
                        );
                    }
                    self.b.decorate(
                        variable,
                        spv::Decoration::Location,
                        [Operand::LiteralBit32(u32::from(location))],
                    );
                    if !output
                        && capture.is_some_and(|definitions| definitions.stage() == Stage::Fragment)
                    {
                        let header = capture.unwrap().header;
                        match header.interpolation[usize::from(location)]
                            .iter()
                            .copied()
                            .find(|&ty| ty != 0)
                        {
                            Some(1) => self.b.decorate(variable, spv::Decoration::Flat, []),
                            Some(3) => {
                                self.b
                                    .decorate(variable, spv::Decoration::NoPerspective, [])
                            }
                            _ => {}
                        }
                        if capture.unwrap().centroid_inputs & (1 << location) != 0 {
                            self.b.decorate(variable, spv::Decoration::Centroid, []);
                        }
                        if capture.unwrap().per_primitive_inputs & (1 << location) != 0 {
                            self.b.extension("SPV_EXT_mesh_shader");
                            self.b.capability(spv::Capability::MeshShadingEXT);
                            self.b
                                .decorate(variable, spv::Decoration::PerPrimitiveEXT, []);
                        }
                    }
                }
                Attribute::PatchUser(location) => {
                    let location = linkage.unwrap().per_patch_location(location);
                    self.b.decorate(
                        variable,
                        spv::Decoration::Location,
                        [Operand::LiteralBit32(u32::from(location))],
                    );
                    self.b.decorate(variable, spv::Decoration::Patch, []);
                }
                Attribute::BuiltIn(builtin) => {
                    if builtin == spv::BuiltIn::Layer
                        && matches!(self.stage, Stage::Vertex | Stage::TessellationEvaluation)
                    {
                        self.b.capability(spv::Capability::ShaderLayer);
                        self.b.extension("SPV_EXT_shader_viewport_index_layer");
                    }
                    if builtin == spv::BuiltIn::ViewportIndex && output {
                        self.b.capability(spv::Capability::MultiViewport);
                        if matches!(self.stage, Stage::Vertex | Stage::TessellationEvaluation) {
                            self.b.capability(spv::Capability::ShaderViewportIndex);
                            self.b.extension("SPV_EXT_shader_viewport_index_layer");
                        }
                    }
                    if builtin == spv::BuiltIn::ViewportMaskNV {
                        self.b.capability(spv::Capability::ShaderViewportMaskNV);
                        self.b.extension("SPV_NV_viewport_array2");
                    }
                    if builtin == spv::BuiltIn::ShadingRateKHR {
                        self.b.capability(spv::Capability::FragmentShadingRateKHR);
                        self.b.extension("SPV_KHR_fragment_shading_rate");
                    }
                    // Vulkan requires Flat on integer fragment inputs, built-ins
                    // included (VUID-StandaloneSpirv-Flat-04744), so all of them are
                    // declared Flat.
                    if !output && self.stage == Stage::Fragment && integer {
                        self.b.decorate(variable, spv::Decoration::Flat, []);
                    }
                    if matches!(
                        builtin,
                        spv::BuiltIn::BaseInstance
                            | spv::BuiltIn::BaseVertex
                            | spv::BuiltIn::DrawIndex
                    ) {
                        self.b.capability(spv::Capability::DrawParameters);
                    }
                    if builtin == spv::BuiltIn::PrimitiveId && self.stage == Stage::Fragment {
                        self.b.capability(spv::Capability::Geometry);
                    }
                    if matches!(
                        builtin,
                        spv::BuiltIn::TessLevelOuter | spv::BuiltIn::TessLevelInner
                    ) {
                        self.b.decorate(variable, spv::Decoration::Patch, []);
                    }
                    if builtin == spv::BuiltIn::ClipDistance {
                        self.b.capability(spv::Capability::ClipDistance);
                    }
                    if builtin == spv::BuiltIn::PointSize {
                        match self.stage {
                            Stage::Geometry => {
                                self.b.capability(spv::Capability::GeometryPointSize)
                            }
                            Stage::TessellationControl | Stage::TessellationEvaluation => {
                                self.b.capability(spv::Capability::TessellationPointSize)
                            }
                            _ => {}
                        }
                    }
                    self.b.decorate(
                        variable,
                        spv::Decoration::BuiltIn,
                        [Operand::BuiltIn(builtin)],
                    );
                }
            }
            if let Some(feedback) = declaration.feedback {
                self.decorate_feedback(variable, feedback);
            }
            let pointer = self.b.type_pointer(None, class, scalar);
            let resource = InterfaceResource {
                variable,
                pointer,
                scalar,
                components,
                first_component,
                vertex_array,
                component_array,
                location_index: None,
            };
            for component in first_component..first_component + components {
                self.io.insert((output, attribute, component), resource);
            }
            self.interfaces.push(variable);
        }
        for copy in &plan.copies {
            self.declare_feedback_copy(copy);
        }
    }
    fn decorate_feedback(&mut self, variable: u32, feedback: TransformFeedbackOutput) {
        for (decoration, value) in [
            (spv::Decoration::XfbBuffer, feedback.buffer),
            (spv::Decoration::XfbStride, feedback.stride),
            (spv::Decoration::Offset, feedback.offset),
        ] {
            self.b
                .decorate(variable, decoration, [Operand::LiteralBit32(value)]);
        }
    }
    fn declare_feedback_copy(&mut self, copy: &FeedbackCopy) {
        let width = copy.sources.len() as u32;
        let ty = if width == 1 {
            self.uint
        } else {
            self.b.type_vector(self.uint, width)
        };
        let class = spv::StorageClass::Output;
        let pointer = self.b.type_pointer(None, class, ty);
        let variable = self.b.variable(pointer, None, class, None);
        for (decoration, value) in [
            (spv::Decoration::Location, copy.location),
            (spv::Decoration::Component, u32::from(copy.first_component)),
        ] {
            self.b
                .decorate(variable, decoration, [Operand::LiteralBit32(value)]);
        }
        self.decorate_feedback(variable, copy.feedback);
        self.interfaces.push(variable);
        for (index, &source) in (0..).zip(&copy.sources) {
            let index = (width > 1).then(|| self.constant(index));
            self.feedback_copies
                .entry(source)
                .or_default()
                .push(CopyComponent { variable, index });
        }
    }
    fn declare_indexed_interface(&mut self, output: bool, definitions: GraphicsDefinitions<'_>) {
        let vector = self.b.type_vector(self.float, 4);
        let length = self.constant(16);
        let mut ty = self.b.type_array(vector, length);
        let vertex_array = per_vertex(Attribute::User(0), output, self.stage);
        if vertex_array {
            let length = if output {
                definitions.header.threads_per_input_primitive
            } else if self.stage == Stage::Geometry {
                definitions.state.topology.vertex_count()
            } else {
                32
            };
            let length = self.constant(length);
            ty = self.b.type_array(ty, length);
        }
        let class = if output {
            spv::StorageClass::Output
        } else {
            spv::StorageClass::Input
        };
        let pointer = self.b.type_pointer(None, class, ty);
        let variable = self.b.variable(pointer, None, class, None);
        self.b.decorate(
            variable,
            spv::Decoration::Location,
            [Operand::LiteralBit32(0)],
        );
        if !output && self.stage == Stage::Fragment {
            match definitions.header.interpolation[0]
                .iter()
                .copied()
                .find(|&ty| ty != 0)
            {
                Some(1) => self.b.decorate(variable, spv::Decoration::Flat, []),
                Some(3) => self
                    .b
                    .decorate(variable, spv::Decoration::NoPerspective, []),
                _ => {}
            }
            // One array holds every location, so a centroid read of any of
            // them declares it `Centroid`.
            if definitions.centroid_inputs != 0 {
                self.b.decorate(variable, spv::Decoration::Centroid, []);
            }
        }
        let pointer = self.b.type_pointer(None, class, self.float);
        for location in 0..16 {
            let resource = InterfaceResource {
                variable,
                pointer,
                scalar: self.float,
                components: 4,
                first_component: 0,
                vertex_array,
                component_array: false,
                location_index: Some(location),
            };
            for component in 0..4 {
                self.io
                    .insert((output, Attribute::User(location), component), resource);
            }
        }
        self.interfaces.push(variable);
    }
    fn indexed_attribute_pointer(
        &mut self,
        output: bool,
        vertex: Option<u32>,
        location: u32,
        component: u32,
    ) -> (u32, InterfaceResource) {
        let resource = self.io[&(output, Attribute::User(0), 0)];
        let mut indices = Vec::with_capacity(3);
        if resource.vertex_array {
            indices.push(vertex.unwrap());
        }
        indices.extend([location, component]);
        let pointer = self
            .b
            .access_chain(resource.pointer, None, resource.variable, indices)
            .unwrap();
        (pointer, resource)
    }
    pub(super) fn load_indexed_attribute(
        &mut self,
        output: bool,
        vertex: Option<u32>,
        location: u32,
        component: u32,
    ) -> u32 {
        let (pointer, resource) =
            self.indexed_attribute_pointer(output, vertex, location, component);
        let value = self
            .b
            .load(resource.scalar, None, pointer, None, [])
            .unwrap();
        self.cast(self.uint, value)
    }
    pub(super) fn store_indexed_attribute(
        &mut self,
        vertex: Option<u32>,
        location: u32,
        component: u32,
        word: u32,
    ) {
        let (pointer, resource) = self.indexed_attribute_pointer(true, vertex, location, component);
        let value = self.cast(resource.scalar, word);
        self.b.store(pointer, value, None, []).unwrap();
    }
    fn attribute_pointer(
        &mut self,
        resource: InterfaceResource,
        component: u8,
        vertex: Option<u32>,
    ) -> u32 {
        let mut indices = Vec::new();
        if resource.vertex_array {
            indices.push(vertex.unwrap());
        }
        if let Some(location) = resource.location_index {
            indices.push(self.constant(u32::from(location)));
        }
        if resource.components > 1 || resource.component_array {
            indices.push(self.constant(u32::from(component - resource.first_component)));
        }
        if indices.is_empty() {
            resource.variable
        } else {
            self.b
                .access_chain(resource.pointer, None, resource.variable, indices)
                .unwrap()
        }
    }
    pub(super) fn load_attribute(
        &mut self,
        attribute: Attribute,
        component: u8,
        output: bool,
    ) -> u32 {
        self.load_vertex_attribute(attribute, component, output, None)
    }
    pub(super) fn load_vertex_attribute(
        &mut self,
        attribute: Attribute,
        component: u8,
        output: bool,
        vertex: Option<u32>,
    ) -> u32 {
        let resource = self.io[&(output, attribute, component)];
        let pointer = self.attribute_pointer(resource, component, vertex);
        let value = self
            .b
            .load(resource.scalar, None, pointer, None, [])
            .unwrap();
        if resource.scalar == self.uint {
            value
        } else if resource.scalar == self.boolean {
            let yes = self.constant(u32::MAX);
            let no = self.constant(0);
            self.b.select(self.uint, None, value, yes, no).unwrap()
        } else {
            self.cast(self.uint, value)
        }
    }
    pub(super) fn store_attribute(&mut self, attribute: Attribute, component: u8, word: u32) {
        self.store_vertex_attribute(attribute, component, None, word);
    }
    pub(super) fn store_vertex_attribute(
        &mut self,
        attribute: Attribute,
        component: u8,
        vertex: Option<u32>,
        word: u32,
    ) {
        let resource = self.io[&(true, attribute, component)];
        let pointer = self.attribute_pointer(resource, component, vertex);
        let value = if resource.scalar == self.uint {
            word
        } else {
            self.cast(resource.scalar, word)
        };
        self.b.store(pointer, value, None, []).unwrap();
        let copies = self.feedback_copies.get(&(attribute, component)).cloned();
        for CopyComponent { variable, index } in copies.into_iter().flatten() {
            let pointer = match index {
                Some(index) => {
                    let pointer = self
                        .b
                        .type_pointer(None, spv::StorageClass::Output, self.uint);
                    self.b
                        .access_chain(pointer, None, variable, [index])
                        .unwrap()
                }
                None => variable,
            };
            self.b.store(pointer, word, None, []).unwrap();
        }
    }
}
