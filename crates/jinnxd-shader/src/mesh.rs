//! Switch 2 task and mesh programs: the mesh state, the stage buffer layout
//! a program is translated with and the host limits it must fit.
//!
//! The vertex B bank holds the task program and the tessellation evaluation
//! bank the mesh program; with the latter disabled, the vertex B bank holds
//! the mesh program. The geometry bank holds only a pass-through header.
//!
//! The stage buffer has a map region, an attribute region and the task output
//! region. A mesh program's map region holds the primitive count and the
//! triangles' vertex indices. Its attribute region holds groups of 32
//! vertices, then groups of 32 primitives, with one 32-word line per
//! attribute in address order: the vertex lines are the attributes its output
//! map enables, the primitive lines those of the pass-through header.
use crate::spirv::ShaderError;
use crate::{GRAPHICS_HEADER_WORDS, Stage};

mod attribute_stores;

/// The mesh methods of a draw with `SET_MESH_CONTROL` enabled.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshState {
    /// `SET_MESH_SHADER_A`: output topology (bits 3:0), maximum vertex count
    /// (12:4) and maximum primitive count (22:13).
    pub shader_a: u32,
    /// `SET_MESH_SHADER_B`: mesh thread count (bits 25:20).
    pub shader_b: u32,
    /// `SET_MESH_INIT_SHADER`: task thread count (bits 5:0), local buffer
    /// lines (20:12) and the lines passed to the mesh stage (30:22).
    pub init_shader: u32,
}

/// A program of a mesh pipeline, by the bank it is bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshStage {
    Task,
    /// A mesh program, with the first 80 bytes of the geometry bank's
    /// pass-through header, which names its per-primitive outputs; `None`
    /// when that bank is disabled and there are none.
    Mesh {
        primitive_header: Option<[u64; GRAPHICS_HEADER_WORDS]>,
    },
}
impl MeshStage {
    pub(crate) fn stage(self) -> Stage {
        match self {
            Self::Task => Stage::Task,
            Self::Mesh { .. } => Stage::Mesh,
        }
    }
}

/// Bytes in a stage buffer line.
const LINE_BYTES: u32 = 128;
/// Bytes in a stage buffer word.
const WORD_BYTES: u32 = 4;
/// Elements, and words of a line, in a stage buffer group.
pub(crate) const GROUP_ELEMENTS: u32 = 32;
/// The map byte where the vertex indices start, after the primitive count.
pub(crate) const MAP_INDICES: u32 = 4;

/// The output map of a version 3 or 4 program header: system values B
/// (attributes 0x60 to 0x7c) at byte 0x35, the generic vectors at 0x36,
/// four bits each, and system values C at 0x48.
const OUTPUT_SYSTEM_VALUES_B: usize = 0x35;
const OUTPUT_GENERICS: usize = 0x36;
const OUTPUT_SYSTEM_VALUES_C: usize = 0x48;
/// The first attribute system values B name, `PRIMITIVE_ARRAY_ID`.
const SYSTEM_VALUES_B_ATTRIBUTE: u16 = 0x60;
/// The first generic attribute.
const GENERIC_ATTRIBUTE: u16 = 0x80;
const GENERICS: u16 = 32;
const PRIMITIVE_ID: u16 = 0x60;
const LAYER: u16 = 0x64;
const VIEWPORT_INDEX: u16 = 0x68;
const POINT_SIZE: u16 = 0x6c;
pub(crate) const POSITION: u16 = 0x70;

/// The output a mesh program's attribute line is written to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum MeshOutput {
    /// Generic vector `n`, at attributes 0x80 + 16`n` to 0x8c + 16`n`.
    Generic(u16),
    Position,
    PointSize,
    PrimitiveId,
    Layer,
    ViewportIndex,
}
impl MeshOutput {
    /// The output of attribute `line`, per vertex or per primitive, and the
    /// line's component within it if the output is a vector. Lines without
    /// an output give `None`.
    pub(crate) fn of(line: u16, per_primitive: bool) -> Option<(Self, Option<u32>)> {
        let component = Some(u32::from(line % 16 / 4));
        if let Some(generic) = generic_vector(line) {
            return Some((Self::Generic(generic), component));
        }
        let output = match (line, per_primitive) {
            (POSITION..GENERIC_ATTRIBUTE, false) => return Some((Self::Position, component)),
            (POINT_SIZE, false) => Self::PointSize,
            (PRIMITIVE_ID, true) => Self::PrimitiveId,
            (LAYER, true) => Self::Layer,
            (VIEWPORT_INDEX, true) => Self::ViewportIndex,
            _ => return None,
        };
        Some((output, None))
    }
    pub(crate) fn float(self) -> bool {
        matches!(self, Self::Generic(_) | Self::Position | Self::PointSize)
    }
    /// Whether the output is a four-component vector; the others are
    /// scalars.
    pub(crate) fn vector(self) -> bool {
        matches!(self, Self::Generic(_) | Self::Position)
    }
    fn components(self) -> u32 {
        if self.vector() { 4 } else { 1 }
    }
}

/// The generic vector attribute `line` belongs to, if it is a generic
/// attribute.
fn generic_vector(line: u16) -> Option<u16> {
    line.checked_sub(GENERIC_ATTRIBUTE)
        .map(|offset| offset / 16)
}

/// The generic vectors a mesh program outputs, one bit each.
///
/// Each vector takes its rank among these vectors in attribute order as its
/// location. For per-vertex vectors that is the observed numbering of the
/// fragment stage's inputs; the place of per-primitive vectors in it is
/// jinnxd's choice, as no observed program outputs one.
#[derive(Clone, Copy)]
pub(crate) struct MeshGenerics {
    per_vertex: u32,
    per_primitive: u32,
}
impl MeshGenerics {
    fn new(vertex_lines: &[u16], primitive_lines: &[u16]) -> Self {
        Self {
            per_vertex: generic_vectors(vertex_lines),
            per_primitive: generic_vectors(primitive_lines),
        }
    }
    /// The fragment input location that reads generic vector `generic`.
    pub(crate) fn location(self, generic: u16) -> u32 {
        let lower = (1 << generic) - 1;
        ((self.per_vertex | self.per_primitive) & lower).count_ones()
    }
    /// The fragment input locations that read the per-primitive vectors, one
    /// bit each.
    fn per_primitive_locations(self) -> u32 {
        (0..GENERICS)
            .filter(|generic| self.per_primitive & (1 << generic) != 0)
            .fold(0, |locations, generic| {
                locations | 1 << self.location(generic)
            })
    }
}

/// The generic vectors `lines` hold a component of, one bit each.
fn generic_vectors(lines: &[u16]) -> u32 {
    lines
        .iter()
        .filter_map(|&line| generic_vector(line))
        .fold(0, |vectors, generic| vectors | 1 << generic)
}

/// The host's task and mesh shader limits (`VkPhysicalDeviceMeshShaderPropertiesEXT`).
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshLimits {
    /// `maxMeshOutputVertices`.
    pub output_vertices: u32,
    /// `maxMeshOutputPrimitives`.
    pub output_primitives: u32,
    /// The task payload a task program may declare: the smaller of
    /// `maxTaskPayloadSize` and `maxTaskPayloadAndSharedMemorySize`, in bytes.
    pub task_payload_bytes: u32,
    /// `maxMeshSharedMemorySize`, in bytes.
    pub mesh_shared_bytes: u32,
    /// `maxMeshPayloadAndSharedMemorySize`, in bytes.
    pub mesh_payload_and_shared_bytes: u32,
    /// The mesh workgroups one task workgroup may launch: the smaller of
    /// `maxMeshWorkGroupCount[0]` and `maxMeshWorkGroupTotalCount`.
    pub mesh_workgroups: u32,
    /// `maxMeshOutputMemorySize`, in bytes.
    pub output_memory_bytes: u32,
    /// `meshOutputPerVertexGranularity`.
    pub vertex_granularity: u32,
    /// `meshOutputPerPrimitiveGranularity`.
    pub primitive_granularity: u32,
    /// `maxMeshOutputComponents`.
    pub output_components: u32,
}

/// The program a layout is built for.
pub(crate) enum MeshProgram<'a> {
    Task,
    /// A mesh program with its header and its pass-through header, if any,
    /// and whether a task program runs before it.
    Mesh {
        header: &'a [u64; GRAPHICS_HEADER_WORDS],
        primitive_header: Option<&'a [u64; GRAPHICS_HEADER_WORDS]>,
        task: bool,
    },
}

/// A translated output topology in `SET_MESH_SHADER_A`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MeshTopology {
    Points,
    Triangles,
}
impl MeshTopology {
    pub(crate) fn vertices_per_primitive(self) -> u32 {
        match self {
            Self::Points => 1,
            Self::Triangles => 3,
        }
    }
}

/// How the task output region passes from a task workgroup to the mesh
/// workgroups it launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TaskPayload {
    /// No task program writes it: a mesh program keeps the region in private
    /// memory, which no stage writes.
    None,
    /// In task payload memory, with which the task stage launches the mesh
    /// workgroups.
    Launched,
    /// Through memory: the task program, run as compute, stores it at its
    /// workgroup's slot, and each mesh workgroup loads the slot of its draw.
    Stored,
}

/// How a mesh program's attribute stores reach its outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttributeStores {
    /// Through the attribute region in workgroup memory, which the stage's
    /// end copies to the outputs.
    Staged,
    /// Straight to the outputs, each store as an
    /// [`crate::ir::Opcode::StoreMeshOutput`]. The program declares its
    /// maximum counts before any store and culls the primitives past the
    /// count it writes.
    Direct,
}

/// The sizes and lines a task or mesh program is translated with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MeshLayout {
    /// The task output region, which the mesh stage reads as its input, in
    /// words.
    pub(crate) payload_words: u32,
    /// How the region passes from a task program to the mesh program.
    pub(crate) payload: TaskPayload,
    pub(crate) threads: u32,
    pub(crate) max_vertices: u32,
    pub(crate) max_primitives: u32,
    pub(crate) topology: MeshTopology,
    /// The mesh workgroups a task program may launch.
    pub(crate) max_mesh_workgroups: u32,
    /// The attribute address of each per-vertex line, from the mesh
    /// program's output map; empty for a task program.
    pub(crate) vertex_lines: Vec<u16>,
    /// The attribute address of each per-primitive line, from the
    /// pass-through header; empty for a task program.
    pub(crate) primitive_lines: Vec<u16>,
    /// How a mesh program's attribute stores reach its outputs; staged
    /// for a task program.
    pub(crate) attribute_stores: AttributeStores,
}
impl MeshLayout {
    /// The layout of `program` under the mesh state `state`, which must fit
    /// the host's `limits`.
    pub(crate) fn new(
        state: &MeshState,
        program: &MeshProgram<'_>,
        limits: Option<&MeshLimits>,
        task_stage: crate::TaskStage,
    ) -> Result<Self, ShaderError> {
        let limits = limits.ok_or(ShaderError::UnsupportedState(
            "task and mesh programs on a host without mesh shaders",
        ))?;
        let lines = ((state.init_shader >> 12) & 0x1ff).max((state.init_shader >> 22) & 0x1ff);
        let threads = match program {
            MeshProgram::Task => state.init_shader & 0x3f,
            MeshProgram::Mesh { .. } => (state.shader_b >> 20) & 0x3f,
        };
        let mut layout = Self {
            payload_words: lines.max(1) * LINE_BYTES / 4,
            payload: match (program, task_stage) {
                (MeshProgram::Mesh { task: false, .. }, _) => TaskPayload::None,
                (_, crate::TaskStage::Native) => TaskPayload::Launched,
                (_, crate::TaskStage::Compute) => TaskPayload::Stored,
            },
            threads: threads.max(1),
            max_vertices: (state.shader_a >> 4) & 0x1ff,
            max_primitives: (state.shader_a >> 13) & 0x3ff,
            topology: MeshTopology::Triangles,
            max_mesh_workgroups: limits.mesh_workgroups,
            vertex_lines: Vec::new(),
            primitive_lines: Vec::new(),
            attribute_stores: AttributeStores::Staged,
        };
        if let MeshProgram::Mesh {
            header,
            primitive_header,
            ..
        } = program
        {
            // SPIR-V arrays and the mesh execution modes need at least one
            // element.
            if layout.max_vertices == 0 || layout.max_primitives == 0 {
                return Err(ShaderError::UnsupportedState(
                    "mesh program without vertices or primitives",
                ));
            }
            layout.topology = match state.shader_a & 0xf {
                0 => MeshTopology::Points,
                4 => MeshTopology::Triangles,
                _ => return Err(ShaderError::UnsupportedState("mesh output topology")),
            };
            layout.vertex_lines = output_lines(header)?;
            if let Some(primitive_header) = primitive_header {
                layout.primitive_lines = output_lines(primitive_header)?;
            }
            let generics = layout.generics();
            if generics.per_vertex & generics.per_primitive != 0 {
                return Err(ShaderError::UnsupportedState(
                    "generic vector both per vertex and per primitive",
                ));
            }
        }
        layout.check(program, limits)?;
        Ok(layout)
    }
    /// Rejects a layout past the host's limits.
    fn check(&self, program: &MeshProgram<'_>, limits: &MeshLimits) -> Result<(), ShaderError> {
        let payload_bytes = match self.payload {
            TaskPayload::None => 0,
            TaskPayload::Launched | TaskPayload::Stored => self.payload_words * 4,
        };
        let fits = match program {
            MeshProgram::Task => payload_bytes <= limits.task_payload_bytes,
            MeshProgram::Mesh { .. } => {
                // A mesh program that loads a stored payload keeps it in workgroup memory.
                let workgroup_bytes = self.workgroup_words() * 4;
                let (shared_bytes, payload_bytes) = match self.payload {
                    TaskPayload::Stored => (workgroup_bytes + payload_bytes, 0),
                    TaskPayload::None | TaskPayload::Launched => (workgroup_bytes, payload_bytes),
                };
                self.max_vertices <= limits.output_vertices
                    && self.max_primitives <= limits.output_primitives
                    && shared_bytes <= limits.mesh_shared_bytes
                    && shared_bytes + payload_bytes <= limits.mesh_payload_and_shared_bytes
                    && self.output_memory_bytes(limits) <= u64::from(limits.output_memory_bytes)
                    && self.generic_components() <= limits.output_components
            }
        };
        if fits {
            Ok(())
        } else {
            Err(ShaderError::UnsupportedState(
                "task or mesh program past the host's mesh shader limits",
            ))
        }
    }
    /// The word of the attribute region where per-primitive groups start.
    pub(crate) fn primitive_base(&self) -> u32 {
        group_words(self.max_vertices, self.vertex_lines.len())
    }
    /// The attribute region's size in words, at least one.
    pub(crate) fn attribute_words(&self) -> u32 {
        (self.primitive_base() + group_words(self.max_primitives, self.primitive_lines.len()))
            .max(1)
    }
    /// The map region's size in bytes, each held in a word: the primitive
    /// count's word, then the vertex indices.
    pub(crate) fn map_bytes(&self) -> u32 {
        MAP_INDICES + self.topology.vertices_per_primitive() * self.max_primitives
    }
    /// Vulkan without maintenance5 requires a point size for every point.
    pub(crate) fn uses_default_point_size(&self) -> bool {
        self.topology == MeshTopology::Points && !self.vertex_lines.contains(&POINT_SIZE)
    }
    /// The output memory of a mesh program as `maxMeshOutputMemorySize`
    /// counts it: the vertex and primitive counts, each rounded up to its
    /// granularity, times four bytes per output component of an element, the
    /// primitive's vertex indices and cull flag included.
    fn output_memory_bytes(&self, limits: &MeshLimits) -> u64 {
        let rounded =
            |count: u32, granularity: u32| u64::from(count.next_multiple_of(granularity.max(1)));
        let vertex_bytes = 4 * u64::from(
            output_components(&self.vertex_lines, false)
                + u32::from(self.uses_default_point_size()),
        );
        let primitive_bytes = 4 * u64::from(
            output_components(&self.primitive_lines, true)
                + self.topology.vertices_per_primitive()
                + u32::from(self.attribute_stores == AttributeStores::Direct),
        );
        rounded(self.max_vertices, limits.vertex_granularity) * vertex_bytes
            + rounded(self.max_primitives, limits.primitive_granularity) * primitive_bytes
    }
    /// The generic vectors the program outputs.
    pub(crate) fn generics(&self) -> MeshGenerics {
        MeshGenerics::new(&self.vertex_lines, &self.primitive_lines)
    }
    /// The components of the generic outputs, per vertex and per primitive,
    /// which `maxMeshOutputComponents` bounds.
    fn generic_components(&self) -> u32 {
        [(&self.vertex_lines, false), (&self.primitive_lines, true)]
            .into_iter()
            .flat_map(|(lines, per_primitive)| outputs(lines, per_primitive))
            .filter(|output| matches!(output, MeshOutput::Generic(_)))
            .map(MeshOutput::components)
            .sum()
    }
    /// The words of a mesh program's workgroup memory: the attribute region,
    /// the map region and the primitive count.
    fn workgroup_words(&self) -> u32 {
        self.attribute_words() + self.map_bytes() + 1
    }
}

/// The distinct outputs `lines` are written to.
fn outputs(lines: &[u16], per_primitive: bool) -> std::collections::BTreeSet<MeshOutput> {
    lines
        .iter()
        .filter_map(|&line| MeshOutput::of(line, per_primitive))
        .map(|(output, _)| output)
        .collect()
}

/// The components of each element's outputs that `lines` are written to.
fn output_components(lines: &[u16], per_primitive: bool) -> u32 {
    outputs(lines, per_primitive)
        .into_iter()
        .map(MeshOutput::components)
        .sum()
}

/// Words of the groups holding `elements` elements of `lines` lines each.
fn group_words(elements: u32, lines: usize) -> u32 {
    elements.div_ceil(GROUP_ELEMENTS) * lines as u32 * GROUP_ELEMENTS
}

/// The attribute address of each line an output map enables, in address
/// order: the system values from 0x60 to 0x7c, then the generic components.
/// Clip distances, point sprites, fog, tessellation coordinates and the
/// vertex and instance identifiers have no line.
fn output_lines(header: &[u64; GRAPHICS_HEADER_WORDS]) -> Result<Vec<u16>, ShaderError> {
    let byte = |index: usize| (header[index / 8] >> ((index % 8) * 8)) as u8;
    if byte(OUTPUT_SYSTEM_VALUES_C) != 0 || byte(OUTPUT_SYSTEM_VALUES_C + 1) != 0 {
        return Err(ShaderError::UnsupportedState(
            "mesh outputs past the generic attributes",
        ));
    }
    let system = byte(OUTPUT_SYSTEM_VALUES_B);
    let mut lines: Vec<u16> = (0..8)
        .filter(|bit| system & (1 << bit) != 0)
        .map(|bit| SYSTEM_VALUES_B_ATTRIBUTE + bit * 4)
        .collect();
    for generic in 0..GENERICS {
        let mask = byte(OUTPUT_GENERICS + usize::from(generic / 2)) >> ((generic % 2) * 4);
        lines.extend(
            (0..4)
                .filter(|component| mask & (1 << component) != 0)
                .map(|component| GENERIC_ATTRIBUTE + generic * 16 + component * 4),
        );
    }
    Ok(lines)
}

/// The generic locations the fragment stage reads per primitive after a mesh
/// program with header `header` and pass-through header `primitive_header`,
/// one bit each.
pub(crate) fn fragment_per_primitive_locations(
    header: &[u64; GRAPHICS_HEADER_WORDS],
    primitive_header: &[u64; GRAPHICS_HEADER_WORDS],
) -> Result<u32, ShaderError> {
    let generics = MeshGenerics::new(&output_lines(header)?, &output_lines(primitive_header)?);
    Ok(generics.per_primitive_locations())
}
