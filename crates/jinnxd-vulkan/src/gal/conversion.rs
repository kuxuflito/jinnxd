//! Native topology and vertex-stride conversions on the rendering consumer.
use crate::{
    Device, Error, Queue, Result,
    graphics::{self, *},
};
use ash::vk;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimitiveTopology {
    Native(vk::PrimitiveTopology),
    Quads,
    QuadStrip,
    LineLoop,
}
impl From<vk::PrimitiveTopology> for PrimitiveTopology {
    fn from(value: vk::PrimitiveTopology) -> Self {
        Self::Native(value)
    }
}
impl PrimitiveTopology {
    pub(crate) fn native(self) -> vk::PrimitiveTopology {
        match self {
            Self::Native(value) => value,
            Self::Quads | Self::QuadStrip => vk::PrimitiveTopology::TRIANGLE_LIST,
            Self::LineLoop => vk::PrimitiveTopology::LINE_STRIP,
        }
    }
    pub(crate) fn pattern(self, device: &crate::Device) -> Option<IndexPattern> {
        match self {
            Self::Quads => Some(IndexPattern::Quads),
            Self::QuadStrip => Some(IndexPattern::QuadStrip),
            Self::Native(vk::PrimitiveTopology::TRIANGLE_FAN)
                if !device.capabilities().portability.triangle_fans =>
            {
                Some(IndexPattern::TriangleFan)
            }
            _ => None,
        }
    }
}
/// The device limit a mesh draw's workgroup count is clamped to.
const MESH_WORKGROUPS: &str = "maxTaskWorkGroupCount and maxMeshWorkGroupCount";
#[derive(Default)]
pub(super) struct ConversionState {
    index: Option<IndexConversions>,
    stride: Option<BufferConversions>,
    index_ticket: Option<IndexConversionTicket>,
    stride_ticket: Option<BufferConversionTicket>,
    patterns: [RepeatingBuffer; 3],
    line_loop: Option<(u32, BufferRange)>,
    reported_limits: Vec<&'static str>,
}
/// Records draw-input conversions into the renderer's current command buffer,
/// opening a recording on demand.
pub(super) struct DrawRecording<'a> {
    pub(super) queue: &'a mut Queue,
    pub(super) recorder: &'a mut Option<RenderRecorder>,
    pub(super) main_queries: &'a mut Option<graphics::MainQueries>,
    pub(super) staging: &'a Arc<MemoryAllocationDomain>,
}
impl DrawRecording<'_> {
    fn recorder(&mut self) -> Result<&mut RenderRecorder> {
        RenderRecorder::open_main(self.recorder, self.main_queries, self.queue)
    }
    /// A conversion reads `range`: an open recording first writes the
    /// range's pending data.
    fn access(&mut self, range: &BufferRange) -> Result<()> {
        match self.recorder {
            Some(recorder) => recorder.access_buffer(self.staging, range),
            None => Ok(()),
        }
    }
}
impl HelperCommands for DrawRecording<'_> {
    fn device(&self) -> &Arc<Device> {
        self.queue.device()
    }
    fn record(&mut self, command: RenderCommand) -> Result<()> {
        let recorder = RenderRecorder::open_main(self.recorder, self.main_queries, self.queue)?;
        recorder.record_command(&command, self.staging)
    }
    fn finish_helper(&mut self) {
        graphics::finish_main_helper(self.recorder.as_mut(), self.queue);
    }
    fn parameters(&mut self, words: &[u32]) -> Result<BufferRange> {
        let staging = self.staging;
        self.recorder()?.parameters(staging, words)
    }
    fn render_access(&mut self) -> Option<&mut graphics::RenderAccess> {
        graphics::render_access(self.recorder.as_mut(), self.queue)
    }
}
/// The closing segment of an indexed line loop: a two-index strip from the
/// last index back to the first.
pub(super) struct ClosingDraw {
    last: BufferRange,
    first: BufferRange,
    index_type: vk::IndexType,
    instances: u32,
    vertex_offset: i32,
    first_instance: u32,
}
/// Two index copies, each a (source, destination) range pair.
type IndexCopies = [(BufferRange, BufferRange); 2];
impl ClosingDraw {
    /// Space for two indices of up to four bytes each.
    pub(super) const SEGMENT_BYTES: u64 = 8;
    /// The copies of the last and first index into `segment`, and the draw
    /// that reads them.
    pub(super) fn commands(
        self,
        segment: &BufferRange,
    ) -> Result<(IndexCopies, DrawCommand<BufferRange>)> {
        let width = self.last.size;
        let slot = |index: u64| {
            BufferRange::new(
                segment.buffer.clone(),
                segment.offset + index * width,
                width,
            )
        };
        let copies = [(self.last, slot(0)?), (self.first, slot(1)?)];
        let command = DrawCommand::Indexed {
            indices: BufferRange::new(segment.buffer.clone(), segment.offset, 2 * width)?,
            index_type: self.index_type,
            count: 2,
            instances: self.instances,
            first_index: 0,
            vertex_offset: self.vertex_offset,
            first_instance: self.first_instance,
        };
        Ok((copies, command))
    }
}
pub(super) struct TopologyDraw {
    pub(super) command: DrawCommand<BufferRange>,
    pub(super) topology: vk::PrimitiveTopology,
    pub(super) closing: Option<ClosingDraw>,
}
fn width(kind: vk::IndexType) -> u64 {
    match kind {
        vk::IndexType::UINT8_EXT => 1,
        vk::IndexType::UINT16 => 2,
        _ => 4,
    }
}
fn converted_draw(
    output: ConvertedIndices,
    instances: u32,
    vertex_offset: i32,
    first_instance: u32,
    empty_first_vertex: u32,
) -> DrawCommand<BufferRange> {
    if let Some(indices) = output.range {
        DrawCommand::Indexed {
            indices,
            index_type: vk::IndexType::UINT32,
            count: output.count,
            instances,
            first_index: 0,
            vertex_offset,
            first_instance,
        }
    } else {
        DrawCommand::Direct {
            vertices: 0,
            instances,
            first_vertex: empty_first_vertex,
            first_instance,
        }
    }
}
impl ConversionState {
    pub(super) fn new(index: IndexConversionTicket, stride: BufferConversionTicket) -> Self {
        Self {
            index_ticket: Some(index),
            stride_ticket: Some(stride),
            ..Default::default()
        }
    }
    /// Drops the index buffers, which grew to an ended producer's largest draws, and forgets the
    /// limits reported for its draws. The conversion programs stay.
    pub(super) fn release_producer(&mut self) {
        self.patterns = Default::default();
        self.line_loop = None;
        self.reported_limits.clear();
    }
    fn index_helper(&mut self) -> Result<&mut IndexConversions> {
        if let Some(ticket) = self.index_ticket.take() {
            self.index = Some(ticket.wait()?);
        }
        self.index
            .as_mut()
            .ok_or(Error::Unsupported("index helper missing"))
    }
    fn stride_helper(&mut self) -> Result<&BufferConversions> {
        if let Some(ticket) = self.stride_ticket.take() {
            self.stride = Some(ticket.wait()?);
        }
        self.stride
            .as_ref()
            .ok_or(Error::Unsupported("stride helper missing"))
    }
    pub(super) fn restride(
        &mut self,
        commands: &mut DrawRecording<'_>,
        binding: &mut VertexBinding<BufferRange>,
        scalar_alignment: u32,
    ) -> Result<bool> {
        let helper = self.stride_helper()?;
        commands.access(&binding.range)?;
        helper.restride_vertex_buffer(commands, binding, scalar_alignment)
    }
    /// Binds 8-bit indices from a 16-bit copy of the whole bound index range.
    fn widen_byte_indices(
        &mut self,
        commands: &mut DrawRecording<'_>,
        mut command: DrawCommand<BufferRange>,
        restart: IndexRestart,
    ) -> Result<DrawCommand<BufferRange>> {
        let (DrawCommand::Indexed {
            indices,
            index_type,
            ..
        }
        | DrawCommand::IndexedIndirect {
            indices,
            index_type,
            ..
        }
        | DrawCommand::IndexedIndirectCount {
            indices,
            index_type,
            ..
        }) = &mut command
        else {
            return Ok(command);
        };
        if *index_type != vk::IndexType::UINT8_EXT {
            return Ok(command);
        }
        commands.access(indices)?;
        *indices = self
            .stride_helper()?
            .convert_i8_to_i16(commands, indices, restart)?;
        *index_type = vk::IndexType::UINT16;
        Ok(command)
    }
    pub(super) fn prepare(
        &mut self,
        commands: &mut DrawRecording<'_>,
        staging: &MemoryAllocationDomain,
        requested: PrimitiveTopology,
        command: DrawCommand<BufferRange>,
        restart: bool,
    ) -> Result<TopologyDraw> {
        let restart = if restart {
            IndexRestart::Enabled
        } else {
            IndexRestart::Disabled
        };
        let result = self.convert(commands, staging, requested, command, restart);
        if let Err(Error::DeviceLimit(limit)) = &result {
            if !self.reported_limits.contains(limit) {
                self.reported_limits.push(limit);
                log::warn!(target: "Gpu", "Draw skipped: its index conversion exceeds a device limit ({limit})");
            }
            return Ok(TopologyDraw {
                command: DrawCommand::Direct {
                    vertices: 0,
                    instances: 0,
                    first_vertex: 0,
                    first_instance: 0,
                },
                topology: if requested.pattern(staging.device()).is_some() {
                    vk::PrimitiveTopology::TRIANGLE_LIST
                } else {
                    requested.native()
                },
                closing: None,
            });
        }
        result
    }
    fn direct_pattern(
        &mut self,
        commands: &mut DrawRecording<'_>,
        staging: &MemoryAllocationDomain,
        pattern: IndexPattern,
        vertices: u32,
    ) -> Result<ConvertedIndices> {
        let count = pattern.converted(vertices)?;
        let range = if count == 0 {
            None
        } else {
            Some(self.patterns[pattern as usize].get(commands, pattern, staging, vertices)?)
        };
        Ok(ConvertedIndices { range, count })
    }
    fn indexed_pattern(
        &mut self,
        commands: &mut DrawRecording<'_>,
        pattern: IndexPattern,
        indices: BufferRange,
        index_type: vk::IndexType,
        count: u32,
        first_index: u32,
    ) -> Result<ConvertedIndices> {
        let helper = self.index_helper()?;
        let width = width(index_type);
        let source = BufferRange::new(
            indices.buffer,
            indices.offset + u64::from(first_index) * width,
            u64::from(count) * width,
        )?;
        commands.access(&source)?;
        // Convert raw indices without interpreting restart markers.
        // The draw applies the host's list-restart capability.
        helper.convert(commands, &source, pattern, width as u32, false)
    }
    fn indirect_pattern(
        &mut self,
        commands: &mut DrawRecording<'_>,
        request: IndirectIndexRequest,
    ) -> Result<ConvertedIndirectIndices> {
        let helper = self.index_helper()?;
        commands.access(&request.indices)?;
        commands.access(&request.commands)?;
        if let Some(count) = &request.count {
            commands.access(count)?;
        }
        helper.convert_indirect(commands, request)
    }
    fn line_loop_indices(
        &mut self,
        staging: &MemoryAllocationDomain,
        vertices: u32,
    ) -> Result<BufferRange> {
        if self
            .line_loop
            .as_ref()
            .is_none_or(|(count, _)| *count != vertices)
        {
            let count = vertices
                .checked_add(1)
                .ok_or(Error::Unsupported("line-loop index count overflow"))?;
            let size = u64::from(count) * 4;
            if size > u64::from(staging.device().limits().max_storage_buffer_range) {
                return Err(Error::DeviceLimit("line-loop index size"));
            }
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(size as usize)
                .map_err(|error| Error::Message(error.to_string()))?;
            for index in 0..vertices {
                bytes.extend_from_slice(&index.to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes());
            let range = BufferRange::new(staging.upload(&bytes)?, 0, size)?;
            self.line_loop = Some((vertices, range));
        }
        Ok(self.line_loop.as_ref().unwrap().1.clone())
    }
    fn line_loop_closing(
        command: &DrawCommand<BufferRange>,
        device: &Device,
    ) -> Result<Option<ClosingDraw>> {
        let mut closing = None;
        if let DrawCommand::Indexed {
            indices,
            index_type,
            count,
            instances,
            first_index,
            vertex_offset,
            first_instance,
        } = command
            && *count > 1
            && (*index_type != vk::IndexType::UINT8_EXT || device.capabilities().index_type_uint8)
        {
            let width = width(*index_type);
            let first = indices.offset + u64::from(*first_index) * width;
            let last = first + u64::from(count - 1) * width;
            closing = Some(ClosingDraw {
                last: BufferRange::new(indices.buffer.clone(), last, width)?,
                first: BufferRange::new(indices.buffer.clone(), first, width)?,
                index_type: *index_type,
                instances: *instances,
                vertex_offset: *vertex_offset,
                first_instance: *first_instance,
            });
        }
        Ok(closing)
    }
    fn convert(
        &mut self,
        commands: &mut DrawRecording<'_>,
        staging: &MemoryAllocationDomain,
        requested: PrimitiveTopology,
        command: DrawCommand<BufferRange>,
        restart: IndexRestart,
    ) -> Result<TopologyDraw> {
        // A mesh draw has no input assembly to convert; it launches at
        // most the host's workgroup limit.
        if let DrawCommand::MeshTasks { groups } = command {
            let [mesh, task] = staging.device().capabilities().mesh_draw_limits();
            let limit = mesh.min(task);
            if groups > limit && !self.reported_limits.contains(&MESH_WORKGROUPS) {
                self.reported_limits.push(MESH_WORKGROUPS);
                log::warn!(target: "Gpu", "Mesh draws launch at most {limit} workgroups ({MESH_WORKGROUPS}); this draw asked for {groups}");
            }
            return Ok(TopologyDraw {
                command: DrawCommand::MeshTasks {
                    groups: groups.min(limit),
                },
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                closing: None,
            });
        }
        let pattern = requested.pattern(staging.device());
        let topology = if pattern.is_some() {
            vk::PrimitiveTopology::TRIANGLE_LIST
        } else {
            requested.native()
        };
        let (command, closing) = if let Some(pattern) = pattern {
            (
                self.convert_pattern(commands, staging, pattern, command)?,
                None,
            )
        } else if requested == PrimitiveTopology::LineLoop {
            self.convert_line_loop(staging, command, restart)?
        } else {
            (command, None)
        };
        // Topology conversion has read 8-bit indices itself, and the closing
        // segment above follows the bound 8-bit type.
        let command = if staging.device().capabilities().index_type_uint8 {
            command
        } else {
            self.widen_byte_indices(commands, command, restart)?
        };
        Ok(TopologyDraw {
            command,
            topology,
            closing,
        })
    }
    fn convert_pattern(
        &mut self,
        commands: &mut DrawRecording<'_>,
        staging: &MemoryAllocationDomain,
        pattern: IndexPattern,
        command: DrawCommand<BufferRange>,
    ) -> Result<DrawCommand<BufferRange>> {
        Ok(match command {
            DrawCommand::MeshTasks { .. } | DrawCommand::MeshTasksIndirect { .. } => command,
            DrawCommand::Direct {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => {
                let output = self.direct_pattern(commands, staging, pattern, vertices)?;
                converted_draw(
                    output,
                    instances,
                    first_vertex as i32,
                    first_instance,
                    first_vertex,
                )
            }
            DrawCommand::Indexed {
                indices,
                index_type,
                count,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                let output = self.indexed_pattern(
                    commands,
                    pattern,
                    indices,
                    index_type,
                    count,
                    first_index,
                )?;
                converted_draw(output, instances, vertex_offset, first_instance, 0)
            }
            DrawCommand::IndexedIndirect {
                indices,
                index_type,
                commands: draws,
                count,
                stride,
            } => {
                let output = self.indirect_pattern(
                    commands,
                    IndirectIndexRequest {
                        indices,
                        commands: draws,
                        count: None,
                        pattern,
                        index_width: width(index_type) as u32,
                        max_count: count,
                        stride,
                        primitive_restart: false,
                    },
                )?;
                DrawCommand::IndexedIndirect {
                    indices: output.indices,
                    index_type: vk::IndexType::UINT32,
                    commands: output.commands,
                    count,
                    stride,
                }
            }
            DrawCommand::IndexedIndirectCount {
                indices,
                index_type,
                commands: draws,
                count,
                max_count,
                stride,
            } => {
                let output = self.indirect_pattern(
                    commands,
                    IndirectIndexRequest {
                        indices,
                        commands: draws,
                        count: Some(count.clone()),
                        pattern,
                        index_width: width(index_type) as u32,
                        max_count,
                        stride,
                        primitive_restart: false,
                    },
                )?;
                DrawCommand::IndexedIndirectCount {
                    indices: output.indices,
                    index_type: vk::IndexType::UINT32,
                    commands: output.commands,
                    count,
                    max_count,
                    stride,
                }
            }
            // Non-indexed indirect draws retain their command data with the
            // remapped topology; their vertices are not converted.
            command @ (DrawCommand::Indirect { .. } | DrawCommand::IndirectCount { .. }) => command,
        })
    }
    fn convert_line_loop(
        &mut self,
        staging: &MemoryAllocationDomain,
        command: DrawCommand<BufferRange>,
        restart: IndexRestart,
    ) -> Result<(DrawCommand<BufferRange>, Option<ClosingDraw>)> {
        let mut closing = None;
        let command = match command {
            DrawCommand::Direct {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } if vertices > 1 => {
                let indices = self.line_loop_indices(staging, vertices)?;
                DrawCommand::Indexed {
                    indices,
                    index_type: vk::IndexType::UINT32,
                    count: vertices + 1,
                    instances,
                    first_index: 0,
                    vertex_offset: first_vertex as i32,
                    first_instance,
                }
            }
            command @ DrawCommand::Indexed { .. } if restart == IndexRestart::Disabled => {
                closing = Self::line_loop_closing(&command, staging.device())?;
                command
            }
            command => command,
        };
        Ok((command, closing))
    }
}
