//! Inputs and bindings for direct draws using vertex and geometry compute programs.
mod context;
use crate::{
    BufferBounds, GpuAddressSpace, GuestDraw, GuestResources, ThreedError, ThreedSnapshot,
    buffers::BufferStage, vertex_scalar_format,
};
use ash::vk;
pub(crate) use context::VtgContext;
use jinnxd_shader::{GeneratedResourceRole, Stage};
use jinnxd_vulkan::{
    compute::LinkedProgram,
    gal::{Binding as DescriptorElement, BufferRange, DescriptorBinding, Draw, GalProducer},
    graphics::ProgramMetadata,
};
use std::sync::Arc;

#[derive(Clone)]
pub(crate) enum GeneratedBuffer {
    Range(BufferRange),
    Empty(Option<jinnxd_vulkan::gal::BufferHandle>),
}
impl GeneratedBuffer {
    pub(crate) fn binding(self, write: bool) -> DescriptorElement {
        match self {
            Self::Range(mut range) => {
                range.write = write;
                DescriptorElement::Buffer(range)
            }
            Self::Empty(Some(buffer)) => DescriptorElement::EmptyBuffer { buffer, write },
            Self::Empty(None) => DescriptorElement::NullBuffer,
        }
    }
    pub(crate) fn bind_index(&self, gal: &GalProducer) -> jinnxd_vulkan::Result<()> {
        match self {
            Self::Range(range) => gal
                .pipeline()
                .set_index_buffer(*range, vk::IndexType::UINT32),
            Self::Empty(buffer) => gal
                .pipeline()
                .set_empty_index_buffer(*buffer, vk::IndexType::UINT32),
        }
    }
}

pub(crate) struct GraphicsComputeContext<'a> {
    pub resources: GuestResources<'a>,
    pub buffer_maps: &'a GpuAddressSpace,
    pub state: &'a ThreedSnapshot<'a>,
    pub(crate) vtg: &'a mut VtgContext,
}

pub(crate) struct GraphicsComputeDraw {
    pub output: GeneratedBuffer,
    pub command: Draw,
    pub topology: Option<vk::PrimitiveTopology>,
    pub skip_fragment: bool,
    pub geometry_index: Option<GeneratedBuffer>,
}

/// Binds the children's guest textures, compared with the texture
/// specialization of `specialization`; without it they are not compared.
pub(crate) fn bind_child_textures(
    commit: &mut crate::shader_textures::BindingCommit<'_, '_>,
    state: &ThreedSnapshot<'_>,
    program: &LinkedProgram,
    specialization: Option<&jinnxd_vulkan::compute::ProgramSource>,
    config: crate::PoolConfig,
) -> Result<bool, ThreedError> {
    let vertex = program
        .vertex_as_compute()
        .ok_or_else(|| ThreedError::Invalid("missing vertex-as-compute program"))?;
    let child = ChildTexturesRequest {
        state,
        specialization,
        config,
    };
    let mut specialized = child.bind(
        commit,
        vertex.metadata(),
        Stage::Vertex,
        crate::guest_resources::texture_scale_count(program.metadata(), Stage::Fragment),
    )?;
    if let Some(geometry) = program.geometry_as_compute() {
        specialized &= child.bind(commit, geometry.metadata(), Stage::Geometry, 0)?;
    }
    Ok(specialized)
}

struct ChildTexturesRequest<'a> {
    state: &'a ThreedSnapshot<'a>,
    specialization: Option<&'a jinnxd_vulkan::compute::ProgramSource>,
    config: crate::PoolConfig,
}
impl ChildTexturesRequest<'_> {
    /// Bind a child compute program's guest textures using its guest graphics
    /// stage's constant buffer bank, selected pools and binding state.
    fn bind(
        &self,
        commit: &mut crate::shader_textures::BindingCommit<'_, '_>,
        program: &Arc<ProgramMetadata>,
        guest_stage: Stage,
        scale_base: usize,
    ) -> Result<bool, ThreedError> {
        let bank = if guest_stage == Stage::Vertex { 0 } else { 3 };
        let uniforms = &self.state.captured_uniforms[bank];
        commit.stage(crate::shader_textures::BindingRequest {
            specialization: self
                .specialization
                .and_then(|source| source.captured_input())
                .and_then(|input| {
                    input
                        .stages()
                        .iter()
                        .find(|capture| capture.stage() == guest_stage)
                })
                .map(|capture| capture.resources()),
            program,
            stage: Stage::Compute,
            captured: uniforms,
            config: self.config,
            render_target_size: None,
            scale_stage: guest_stage,
            scale_base,
        })
    }
}

/// Prepare compute dispatches and output buffers for the graphics stages.
/// Guest bindings retain their stage namespaces; generated resources use
/// the bindings assigned during translation.
pub(crate) fn prepare(
    mut context: GraphicsComputeContext<'_>,
    program: &Arc<LinkedProgram>,
    draw: &GuestDraw,
) -> Result<GraphicsComputeDraw, ThreedError> {
    let direct = DirectDraw::new(draw)?;
    let vertex = program
        .vertex_as_compute()
        .ok_or_else(|| ThreedError::Invalid("missing vertex-as-compute program"))?;
    let metadata = vertex
        .guest_metadata(Stage::Compute)
        .ok_or_else(|| ThreedError::Invalid("missing transformed vertex metadata"))?;
    let transform = metadata
        .graphics_transform
        .ok_or_else(|| ThreedError::Invalid("missing transformed vertex output layout"))?;
    let vertex_output = context.vtg.vertex_data.ensure(
        &context.resources.renderer_resources.gal,
        output_size(&[
            transform.output_words_per_invocation,
            4,
            direct.count,
            direct.instances,
        ]),
    )?;
    context
        .resources
        .renderer_resources
        .gal
        .pipeline()
        .set_program(vertex.program())?;
    run_vertex_inputs(&mut context, vertex.metadata(), direct)?;
    set_generated(
        &context.resources.renderer_resources.gal,
        vertex.metadata(),
        GeneratedResourceRole::VertexOutput,
        vertex_output.clone().binding(true),
    )?;
    context
        .vtg
        .vertex_info
        .commit(&context.resources.renderer_resources.gal)?;
    context
        .resources
        .renderer_resources
        .gal
        .pipeline()
        .dispatch_compute([direct.count.div_ceil(32), direct.instances.div_ceil(32), 1])?;
    let mut output = vertex_output.clone();
    let mut topology = None;
    let mut command = Draw::Direct {
        vertices: direct.count,
        instances: direct.instances,
        first_vertex: 0,
        first_instance: 0,
    };
    let mut geometry_index = None;
    if let Some(geometry) = program.geometry_as_compute() {
        let stage = run_geometry(&mut context, geometry, direct, vertex_output)?;
        topology = Some(stage.topology);
        output = stage.output;
        geometry_index = Some(stage.indices);
        command = Draw::Indexed {
            count: stage.index_count,
            instances: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        };
    }
    let skip_fragment = context.state.registers.read(0x37c)? & 1 == 0
        && (context.state.registers.read(0x744)? & 1 == 0
            || !context
                .resources
                .renderer_resources
                .gal
                .device()
                .capabilities()
                .shader_host()
                .transform_feedback);
    Ok(GraphicsComputeDraw {
        output,
        command,
        topology,
        skip_fragment,
        geometry_index,
    })
}

/// Parameters of a direct draw executed through compute programs.
#[derive(Clone, Copy)]
struct DirectDraw {
    count: u32,
    instances: u32,
    first: u32,
    first_vertex: u32,
    first_instance: u32,
    /// The guest instance ID of the first instance; instance-rate attributes
    /// start that many elements in.
    first_instance_id: u32,
    indexed: bool,
}
impl DirectDraw {
    fn new(draw: &GuestDraw) -> Result<Self, ThreedError> {
        let GuestDraw::Direct {
            count,
            instances,
            first,
            vertex_offset,
            first_instance,
            first_instance_id,
            indexed,
            inline_index_count: _,
        } = *draw
        else {
            // Indirect draws are not supported by this path.
            return Err(ThreedError::Invalid(
                "graphics-as-compute requires a direct draw",
            ));
        };
        Ok(Self {
            count,
            instances,
            first,
            first_vertex: if indexed { vertex_offset as u32 } else { first },
            first_instance,
            first_instance_id,
            indexed,
        })
    }
}
struct GeometryStage {
    topology: vk::PrimitiveTopology,
    output: GeneratedBuffer,
    indices: GeneratedBuffer,
    index_count: u32,
}

/// Set vertex counts, attribute buffer textures and the index buffer texture.
/// The caller binds the output and commits the info buffer before dispatch.
fn run_vertex_inputs(
    context: &mut GraphicsComputeContext<'_>,
    program: &ProgramMetadata,
    direct: DirectDraw,
) -> Result<(), ThreedError> {
    context.vtg.vertex_info.set_vertex_counts(
        direct.count,
        direct.instances,
        direct.first_vertex,
        direct.first_instance,
    );
    context
        .vtg
        .vertex_info
        .set_geometry_counts(primitive_count(context.state.primitive, direct.count));
    let texel_alignment = context
        .resources
        .renderer_resources
        .gal
        .device()
        .limits()
        .min_texel_buffer_offset_alignment
        .max(1);
    for location in 0..32u32 {
        let input = attribute_input(context, direct, location, texel_alignment)?;
        context.vtg.bind(
            context.resources.buffers,
            location as usize,
            input.range,
            input.format,
            program.generated_binding(GeneratedResourceRole::Attribute(location as u8)),
        )?;
    }
    let input = index_input(context, direct, texel_alignment)?;
    context.vtg.bind(
        context.resources.buffers,
        context::INDEX_SLOT,
        input.range,
        input.format,
        program.generated_binding(GeneratedResourceRole::Index),
    )?;
    set_generated(
        &context.resources.renderer_resources.gal,
        program,
        GeneratedResourceRole::VertexInfo,
        context
            .vtg
            .vertex_info
            .range()
            .cloned()
            .map_or(DescriptorElement::NullBuffer, DescriptorElement::Buffer),
    )?;
    Ok(())
}

struct TexelInput {
    range: Option<BufferRange>,
    format: vk::Format,
}

/// Select an attribute's buffer texture and record its stride and offset
/// in the vertex info buffer.
fn attribute_input(
    context: &mut GraphicsComputeContext<'_>,
    direct: DirectDraw,
    location: u32,
    texel_alignment: u64,
) -> Result<TexelInput, ThreedError> {
    let index = location as usize;
    let attribute = context.state.registers.read(0x1160 + location * 4)?;
    let (format, scalar_bytes, components) = vertex_scalar_format(attribute);
    let binding = attribute & 31;
    let constant = attribute & 64 != 0;
    if !constant && binding >= 16 {
        return Err(ThreedError::Invalid(
            "vertex attribute buffer index exceeds vertex register bank",
        ));
    }
    let (control, address) = if constant || binding >= 16 {
        (0, 0)
    } else {
        (
            context.state.registers.read(0x1c00 + binding * 16)?,
            context.state.registers.address(0x1c04 + binding * 16)?,
        )
    };
    let mapped = control & 0x1000 != 0 && context.buffer_maps.translate(address).is_ok();
    if !mapped {
        context
            .vtg
            .vertex_info
            .set_vertex_stride(index, 0, components);
        context.vtg.vertex_info.set_vertex_offset(index, 0, 0);
        let range = context
            .vtg
            .dummy_range(&context.resources.renderer_resources.gal)?;
        return Ok(TexelInput {
            range: Some(range),
            format,
        });
    }
    let stride = control & 0xfff;
    let instanced = context.state.registers.read(0x1880 + binding * 4)? & 1 != 0;
    let attribute_offset = u64::from((attribute >> 7) & 0x3fff);
    let start = address
        .checked_add(attribute_offset)
        .ok_or_else(|| ThreedError::Invalid("transformed attribute address overflow"))?;
    let misalignment = start % texel_alignment;
    context
        .vtg
        .vertex_info
        .set_vertex_stride(index, stride / scalar_bytes, components);
    let skipped = if instanced {
        u64::from(direct.first_instance_id) * u64::from(stride)
    } else {
        0
    };
    context.vtg.vertex_info.set_vertex_offset(
        index,
        ((misalignment + skipped) / u64::from(scalar_bytes)) as u32,
        if instanced {
            context.state.registers.read(0x1c0c + binding * 16)?
        } else {
            0
        },
    );
    let size = vertex_buffer_size(context, direct, binding, address, stride, instanced)?;
    let size = size
        .checked_sub(attribute_offset)
        .and_then(|n| n.checked_add(misalignment))
        .ok_or_else(|| ThreedError::Invalid("transformed attribute range underflow"))?;
    let size = size
        .div_ceil(u64::from(scalar_bytes))
        .checked_mul(u64::from(scalar_bytes))
        .ok_or_else(|| ThreedError::Invalid("transformed attribute range overflow"))?;
    let range = guest_texel(
        context,
        start - misalignment,
        size,
        BufferStage::VERTEX_BUFFER,
    )?;
    Ok(TexelInput { range, format })
}

/// Limit the vertex buffer extent using the draw parameters.
fn vertex_buffer_size(
    context: &GraphicsComputeContext<'_>,
    direct: DirectDraw,
    binding: u32,
    address: u64,
    stride: u32,
    instanced: bool,
) -> Result<u64, ThreedError> {
    let full_size = match context.state.architecture {
        crate::GpuArchitecture::Maxwell => context
            .state
            .registers
            .address(0x1f00 + binding * 8)?
            .checked_sub(address)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| ThreedError::Invalid("invalid transformed vertex buffer bounds"))?,
        crate::GpuArchitecture::Ampere => {
            crate::threed_buffers::ampere_vertex_stream_size(context.state.registers, binding)?
        }
    };
    let index_type = context.state.registers.read(0x17d8)?;
    let size = if direct.indexed || stride == 0 || instanced {
        if direct.indexed && !instanced && stride != 0 && index_type <= 1 {
            full_size.min(product(&[
                if index_type == 0 { 0x100 } else { 0x10000 }
                    + u64::from(context.state.registers.read(0x1434)?),
                u64::from(stride),
            ])?)
        } else {
            full_size
        }
    } else {
        let size = (context.state.registers.read(0x1438)? as i32)
            .wrapping_add(direct.first_vertex as i32)
            .wrapping_add(direct.count as i32)
            .wrapping_mul(stride as i32) as u64;
        full_size.min(size)
    };
    Ok(size)
}

/// Select the guest or generated sequential index buffer texture and
/// record its element offset.
fn index_input(
    context: &mut GraphicsComputeContext<'_>,
    direct: DirectDraw,
    texel_alignment: u64,
) -> Result<TexelInput, ThreedError> {
    if direct.indexed {
        let width = match context.state.registers.read(0x17d8)? {
            1 => 2u64,
            2 => 4,
            _ => 1,
        };
        let address = context.state.registers.address(0x17c8)?;
        // Calculate alignment from the guest buffer base before adding the first index.
        let misalignment = address % texel_alignment;
        context
            .vtg
            .vertex_info
            .set_index_buffer_offset((misalignment / width) as u32);
        let format = match width {
            1 => vk::Format::R8_UINT,
            2 => vk::Format::R16_UINT,
            _ => vk::Format::R32_UINT,
        };
        let range = guest_texel(
            context,
            address
                .checked_add(u64::from(direct.first) * width)
                .and_then(|n| n.checked_sub(misalignment))
                .ok_or_else(|| ThreedError::Invalid("transformed index address overflow"))?,
            u64::from(direct.count) * width + misalignment,
            BufferStage::INDEX_BUFFER,
        )?;
        return Ok(TexelInput { range, format });
    }
    context.vtg.vertex_info.set_index_buffer_offset(0);
    let range = context
        .vtg
        .sequential_range(&context.resources.renderer_resources.gal, direct.count)?;
    Ok(TexelInput {
        range,
        format: vk::Format::R32_UINT,
    })
}

/// Dispatch the geometry compute program and prepare its vertex and index
/// outputs for the fragment draw. Guest bindings retain their stage namespaces.
fn run_geometry(
    context: &mut GraphicsComputeContext<'_>,
    geometry: &Arc<LinkedProgram>,
    direct: DirectDraw,
    vertex_output: GeneratedBuffer,
) -> Result<GeometryStage, ThreedError> {
    let primitive = context.state.primitive;
    let metadata = geometry
        .guest_metadata(Stage::Compute)
        .ok_or_else(|| ThreedError::Invalid("missing transformed geometry metadata"))?;
    let transform = metadata
        .graphics_transform
        .ok_or_else(|| ThreedError::Invalid("missing transformed geometry output layout"))?;
    let total_primitives = primitive_count(primitive, direct.count.wrapping_mul(direct.instances));
    let threads = metadata.threads_per_input_primitive;
    let vertices = total_primitives
        .wrapping_mul(metadata.geometry_max_output_vertices)
        .wrapping_mul(threads);
    let max_strips = metadata
        .geometry_max_output_vertices
        .checked_div(metadata.geometry_vertices_per_primitive)
        .ok_or_else(|| ThreedError::Invalid("zero geometry vertices per primitive"))?;
    let index_count = vertices.wrapping_add(total_primitives.wrapping_mul(max_strips));
    let output = context.vtg.geometry_vertex_data.ensure(
        &context.resources.renderer_resources.gal,
        output_size(&[vertices, transform.output_words_per_invocation, 4]),
    )?;
    let index_output = context.vtg.geometry_index_data.ensure(
        &context.resources.renderer_resources.gal,
        index_count.wrapping_mul(4) as i32,
    )?;
    let remap = context.vtg.topology_range(
        &context.resources.renderer_resources.gal,
        primitive,
        direct.count,
    )?;
    let gal = &context.resources.renderer_resources.gal;
    set_generated(
        gal,
        geometry.metadata(),
        GeneratedResourceRole::VertexInfo,
        context
            .vtg
            .vertex_info
            .range()
            .cloned()
            .map_or(DescriptorElement::NullBuffer, DescriptorElement::Buffer),
    )?;
    gal.pipeline().compute_barrier()?;
    gal.pipeline().set_program(geometry.program())?;
    context.vtg.bind(
        context.resources.buffers,
        context::TOPOLOGY_SLOT,
        Some(remap),
        vk::Format::R32_UINT,
        geometry
            .metadata()
            .generated_binding(GeneratedResourceRole::Topology),
    )?;
    set_generated(
        gal,
        geometry.metadata(),
        GeneratedResourceRole::VertexOutput,
        vertex_output.binding(false),
    )?;
    set_generated(
        gal,
        geometry.metadata(),
        GeneratedResourceRole::GeometryVertexOutput,
        output.clone().binding(true),
    )?;
    set_generated(
        gal,
        geometry.metadata(),
        GeneratedResourceRole::GeometryIndexOutput,
        index_output.clone().binding(true),
    )?;
    let primitives = primitive_count(primitive, direct.count);
    gal.pipeline().dispatch_compute([
        primitives.div_ceil(32),
        direct.instances.div_ceil(32),
        threads,
    ])?;
    Ok(GeometryStage {
        topology: match metadata.geometry_vertices_per_primitive {
            3 => vk::PrimitiveTopology::TRIANGLE_STRIP,
            2 => vk::PrimitiveTopology::LINE_STRIP,
            _ => vk::PrimitiveTopology::POINT_LIST,
        },
        output,
        indices: index_output,
        index_count,
    })
}

/// A generated resource setter uses the binding assigned by the shader's
/// reservations. Guest bindings in the other stage ranges stay untouched.
pub(crate) fn set_generated(
    gal: &GalProducer,
    program: &ProgramMetadata,
    role: GeneratedResourceRole,
    element: DescriptorElement,
) -> jinnxd_vulkan::Result<()> {
    let binding = program.generated_binding(role);
    gal.pipeline().update_binding(DescriptorBinding {
        set: binding.set,
        binding: binding.binding,
        elements: smallvec::smallvec![element],
    })
}

/// Translate a guest texel range and synchronize it for the buffer usage stage.
fn guest_texel(
    context: &mut GraphicsComputeContext<'_>,
    address: u64,
    size: u64,
    stage: BufferStage,
) -> Result<Option<BufferRange>, ThreedError> {
    crate::BufferCache::back_if_written(context.buffer_maps, address, size, stage);
    let selected = if size == 0 {
        crate::BufferCache::translate_buffer(context.buffer_maps, address, size)
    } else {
        crate::BufferCache::translate_multi_buffers(context.buffer_maps, address, size)
    }
    .map_err(ThreedError::backend)?;
    let range = BufferBounds::new(selected)
        .buffer_range(
            context.resources.buffers,
            &mut context.resources.renderer_resources.gal,
            stage,
            false,
        )
        .map_err(ThreedError::backend)?;
    Ok(range)
}

fn output_size(values: &[u32]) -> i32 {
    values
        .iter()
        .fold(1i32, |size, value| size.wrapping_mul(*value as i32))
}

fn product(values: &[u64]) -> Result<u64, ThreedError> {
    values.iter().try_fold(1u64, |value, next| {
        value
            .checked_mul(*next)
            .ok_or_else(|| ThreedError::Invalid("transformed draw allocation overflow"))
    })
}

fn primitive_count(topology: u32, count: u32) -> u32 {
    match topology {
        1 => count / 2,
        10 => count / 4,
        2 => {
            if count > 1 {
                count
            } else {
                0
            }
        }
        3 => count.saturating_sub(1),
        11 => count.saturating_sub(3),
        4 => count / 3,
        12 => count / 6,
        5 | 6 | 9 => count.saturating_sub(2),
        13 => count.saturating_sub(2) / 2,
        7 => (count / 4) * 2,
        8 => count.saturating_sub(2) / 2 * 2,
        _ => count,
    }
}
fn topology_remap_length(topology: u32, count: u32) -> Result<usize, ThreedError> {
    let vertices = match topology {
        1..=3 => 2,
        10..=11 => 4,
        4..=9 => 3,
        12..=13 => 6,
        _ => 1,
    };
    Ok(primitive_count(topology, count)
        .checked_mul(vertices)
        .ok_or_else(|| ThreedError::Invalid("topology remap overflow"))?
        .max(1) as usize)
}
fn topology_remap(topology: u32, count: u32) -> Result<Vec<u32>, ThreedError> {
    let length = topology_remap_length(topology, count)?;
    let mut data = staging::<u32>(length)?;
    data.resize(length, 0);
    match topology {
        0 | 1 | 4 | 10 | 12 | 14 => {
            for (i, value) in data.iter_mut().enumerate() {
                *value = i as u32;
            }
        }
        // Line-loop and line-strip remaps retain a zeroed final pair. The expected
        // terminal indices are unvalidated, so preserve the generated sequence
        // until the terminal-edge and cached-prefix behavior are checked together.
        2 | 3 => {
            for i in (0..data.len().saturating_sub(1) & !1).step_by(2) {
                data[i] = (i / 2) as u32;
                data[i + 1] = (i / 2 + 1) as u32;
            }
        }
        5 => {
            for tri in 0..data.len() / 3 {
                let v = tri as u32;
                data[tri * 3..tri * 3 + 3].copy_from_slice(&if tri % 2 == 0 {
                    [v, v + 1, v + 2]
                } else {
                    [v + 1, v, v + 2]
                });
            }
        }
        6 | 9 => {
            for tri in 0..data.len() / 3 {
                data[tri * 3..tri * 3 + 3].copy_from_slice(&[0, tri as u32 + 1, tri as u32 + 2]);
            }
        }
        7 | 8 => {
            for quad in 0..data.len() / 6 {
                let v = if topology == 7 { quad * 4 } else { quad * 2 } as u32;
                let values = if topology == 7 || quad == 0 {
                    [v, v + 1, v + 2, v, v + 2, v + 3]
                } else {
                    [v + 1, v, v + 2, v + 1, v + 2, v + 3]
                };
                data[quad * 6..quad * 6 + 6].copy_from_slice(&values);
            }
        }
        11 => {
            for i in (0..data.len().saturating_sub(3) & !3).step_by(4) {
                let v = (i / 4) as u32;
                data[i..i + 4].copy_from_slice(&[v, v + 1, v + 2, v + 3]);
            }
        }
        13 => {
            for tri in 0..data.len() / 6 {
                let v = tri as u32 * 2;
                data[tri * 6..tri * 6 + 6].copy_from_slice(&if tri % 2 == 0 {
                    [v, v + 1, v + 2, v + 3, v + 4, v + 5]
                } else {
                    [v + 2, v + 3, v, v + 1, v + 4, v + 5]
                });
            }
        }
        _ => {}
    }
    Ok(data)
}

fn staging<T>(length: usize) -> Result<Vec<T>, ThreedError> {
    let mut data = Vec::new();
    data.try_reserve_exact(length)
        .map_err(ThreedError::backend)?;
    Ok(data)
}
fn word_bytes(values: &[u32]) -> Result<Vec<u8>, ThreedError> {
    let length = values
        .len()
        .checked_mul(4)
        .ok_or_else(|| ThreedError::Invalid("draw staging byte count overflow"))?
        .max(4);
    let mut bytes = staging::<u8>(length)?;
    for word in values {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.resize(length, 0);
    Ok(bytes)
}
