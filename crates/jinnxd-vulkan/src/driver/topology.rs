//! Index buffers for primitive topologies assembled as native triangles or lines.
use super::{BufferIndex, DriverRange, Recorder, draw::HELPER_BUFFERS};
use crate::{
    Error, Result,
    graphics::{
        BufferRange, DrawCommand, IndexConversionTicket, IndexConversions, IndexPattern,
        IndirectIndexRequest,
    },
};
use ash::vk;

/// Per-topology repeating buffers precede the two scratch slots for a converted indexed draw.
const INDEX_SLOT: u32 = HELPER_BUFFERS + IndexPattern::COUNT as u32;
const COMMAND_SLOT: u32 = INDEX_SLOT + 1;
/// The first buffer index after the topology conversions' slots.
pub(super) const RESERVED_BUFFERS: u32 = COMMAND_SLOT + 1;

fn index_width(index_type: vk::IndexType) -> u32 {
    match index_type {
        vk::IndexType::UINT8_EXT => 1,
        vk::IndexType::UINT16 => 2,
        _ => 4,
    }
}

impl Recorder {
    pub(super) fn convert_pattern(
        &mut self,
        pattern: IndexPattern,
        mut draw: DrawCommand<DriverRange>,
    ) -> Result<DrawCommand<DriverRange>> {
        match &mut draw {
            DrawCommand::MeshTasks { .. } | DrawCommand::MeshTasksIndirect { .. } => (),
            DrawCommand::Direct {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => {
                return self.array_pattern(
                    pattern,
                    *vertices,
                    *instances,
                    *first_vertex,
                    *first_instance,
                );
            }
            DrawCommand::Indexed {
                indices,
                index_type,
                count,
                first_index,
                ..
            } if *count != 0 => {
                let width = index_width(*index_type);
                let source = self.native_range(&DriverRange {
                    buffer: indices.buffer,
                    offset: indices.offset + u64::from(*first_index) * u64::from(width),
                    size: u64::from(*count) * u64::from(width),
                });
                let restart = self.state.restart;
                let mut helper = self.take_index_helper()?;
                let converted = helper.convert(self, &source, pattern, width, restart);
                self.index_helper = Some(helper);
                let converted = converted?;
                *count = converted.count;
                if let Some(range) = converted.range {
                    *indices = self.converted_range(INDEX_SLOT, range);
                    *index_type = vk::IndexType::UINT32;
                    *first_index = 0;
                }
            }
            DrawCommand::Indexed { .. } => (),
            DrawCommand::IndexedIndirect {
                indices,
                index_type,
                commands,
                count,
                stride,
            } => {
                self.indirect_pattern(
                    pattern,
                    (indices, index_type),
                    commands,
                    None,
                    *count,
                    *stride,
                )?;
            }
            DrawCommand::IndexedIndirectCount {
                indices,
                index_type,
                commands,
                count,
                max_count,
                stride,
            } => {
                self.indirect_pattern(
                    pattern,
                    (indices, index_type),
                    commands,
                    Some(*count),
                    *max_count,
                    *stride,
                )?;
            }
            DrawCommand::Indirect { .. } | DrawCommand::IndirectCount { .. } => {
                return Err(Error::Unsupported(
                    "nonindexed indirect topology conversion",
                ));
            }
        }
        Ok(draw)
    }

    fn converted_range(&mut self, slot: u32, range: BufferRange) -> DriverRange {
        self.buffers.replace_shared(slot, &range.buffer);
        DriverRange {
            buffer: BufferIndex::new(slot),
            offset: range.offset,
            size: range.size,
        }
    }

    /// Places the line list indices of a line loop of `vertices` vertices, two per edge, at
    /// buffer slot `slot`, and returns their offset there. The indices are staged with the open
    /// part, once per vertex count: the closing edge depends on the count, so no one buffer
    /// serves every count.
    fn line_loop_indices(&mut self, slot: u32, vertices: u32) -> Result<u64> {
        const RUN_EDGES: usize = 64;
        let staged = match self
            .line_loops
            .iter()
            .position(|staged| staged.0 == vertices)
        {
            Some(index) => index,
            None => {
                let (buffer, offset) = self.staging_space(u64::from(vertices) * 8)?;
                let mut run = [0u8; RUN_EDGES * 8];
                let mut first = 0;
                while first < vertices {
                    let edges = (vertices - first).min(RUN_EDGES as u32);
                    for (bytes, edge) in run.chunks_exact_mut(8).zip(first..first + edges) {
                        bytes[..4].copy_from_slice(&edge.to_ne_bytes());
                        bytes[4..].copy_from_slice(&((edge + 1) % vertices).to_ne_bytes());
                    }
                    let at = offset + u64::from(first) * 8;
                    buffer.inner.write_at(at, &run[..edges as usize * 8])?;
                    first += edges;
                }
                self.line_loops.push((vertices, buffer, offset));
                self.line_loops.len() - 1
            }
        };
        let (_, buffer, offset) = &self.line_loops[staged];
        self.buffers.replace_shared(slot, buffer);
        Ok(*offset)
    }

    fn take_index_helper(&mut self) -> Result<IndexConversions> {
        match self.index_helper.take() {
            Some(helper) => Ok(helper),
            None => IndexConversionTicket::prepare(&self.compiler, self.domain.clone())
                .map_err(|_| Error::Unsupported("index conversion shader admission"))?
                .wait()
                .and_then(IndexConversions::reuse_outputs),
        }
    }

    fn indirect_pattern(
        &mut self,
        pattern: IndexPattern,
        (indices, index_type): (&mut DriverRange, &mut vk::IndexType),
        commands: &mut DriverRange,
        count: Option<DriverRange>,
        max_count: u32,
        stride: u32,
    ) -> Result<()> {
        let request = IndirectIndexRequest {
            indices: self.native_range(indices),
            commands: self.native_range(commands),
            count: count.map(|range| self.native_range(&range)),
            pattern,
            index_width: index_width(*index_type),
            max_count,
            stride,
            primitive_restart: self.state.restart,
        };
        let mut helper = self.take_index_helper()?;
        let converted = helper.convert_indirect(self, request);
        self.index_helper = Some(helper);
        let converted = converted?;
        *indices = self.converted_range(INDEX_SLOT, converted.indices);
        *index_type = vk::IndexType::UINT32;
        *commands = self.converted_range(COMMAND_SLOT, converted.commands);
        Ok(())
    }

    fn array_pattern(
        &mut self,
        pattern: IndexPattern,
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Result<DrawCommand<DriverRange>> {
        let count = pattern.converted(vertices)?;
        if count == 0 {
            return Ok(DrawCommand::Direct {
                vertices: 0,
                instances,
                first_vertex,
                first_instance,
            });
        }
        let slot = HELPER_BUFFERS + pattern as u32;
        let offset = if pattern == IndexPattern::LineLoop {
            self.line_loop_indices(slot, vertices)?
        } else {
            if !self.patterns[pattern as usize].holds(count) {
                let mut buffer = std::mem::take(&mut self.patterns[pattern as usize]);
                let staging = self.domain.clone();
                let range = buffer.get(self, pattern, &staging, vertices)?;
                self.buffers.replace(slot, range.buffer);
                self.patterns[pattern as usize] = buffer;
            }
            0
        };
        Ok(DrawCommand::Indexed {
            indices: DriverRange {
                buffer: BufferIndex::new(slot),
                offset,
                size: u64::from(count) * 4,
            },
            index_type: vk::IndexType::UINT32,
            count,
            instances,
            first_index: 0,
            vertex_offset: first_vertex as i32,
            first_instance,
        })
    }
}
