use crate::{BufferCache, ThreedError, buffers::BufferUpdater};
use ash::vk;
use jinnxd_vulkan::gal::{BufferAccess, BufferRange, GalProducer, OwnedBuffer, OwnedBufferTexture};
use std::collections::HashMap;

pub(super) const INDEX_SLOT: usize = 32;
pub(super) const TOPOLOGY_SLOT: usize = INDEX_SLOT + 1;
const SLOT_COUNT: usize = TOPOLOGY_SLOT + 1;

/// Per-channel helper textures, generated indices, suballocated output
/// buffers and vertex info. Each texture format retains its current
/// native backing view.
pub(crate) struct VtgContext {
    views: [HashMap<vk::Format, OwnedBufferTexture>; SLOT_COUNT],
    dummy: Option<OwnedBuffer>,
    sequential: Option<GeneratedIndex>,
    topology: HashMap<u32, GeneratedIndex>,
    pub(super) vertex_data: OutputBuffer,
    pub(super) geometry_vertex_data: OutputBuffer,
    pub(super) geometry_index_data: OutputBuffer,
    pub(super) vertex_info: VertexInfo,
}
struct GeneratedIndex {
    buffer: OwnedBuffer,
    count: u32,
}
impl GeneratedIndex {
    fn range(&self, size: u64) -> BufferRange {
        BufferRange::new(*self.buffer, 0, size as i32)
    }
    fn upload(gal: &GalProducer, values: &[u32], count: u32) -> Result<Self, ThreedError> {
        let bytes = super::word_bytes(values)?;
        let buffer = gal
            .create_owned_buffer(bytes.len() as i32, BufferAccess::DEVICE_MEMORY)
            .map_err(ThreedError::backend)?;
        gal.set_buffer_data(*buffer, 0, &bytes)
            .map_err(ThreedError::backend)?;
        Ok(Self { buffer, count })
    }
}
impl Default for VtgContext {
    fn default() -> Self {
        Self {
            views: std::array::from_fn(|_| HashMap::new()),
            dummy: None,
            sequential: None,
            topology: HashMap::new(),
            vertex_data: OutputBuffer::default(),
            geometry_vertex_data: OutputBuffer::default(),
            geometry_index_data: OutputBuffer::default(),
            vertex_info: VertexInfo::default(),
        }
    }
}
impl VtgContext {
    pub(super) fn bind(
        &mut self,
        buffers: &BufferCache,
        slot: usize,
        range: impl Into<Option<BufferRange>>,
        format: vk::Format,
        binding: jinnxd_shader::Binding,
    ) -> Result<(), ThreedError> {
        let formats = self
            .views
            .get_mut(slot)
            .ok_or_else(|| ThreedError::Invalid("transformed texel slot is out of range"))?;
        let texture = match formats.entry(format) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => entry.insert(
                buffers
                    .renderer()
                    .create_buffer_texture(format)
                    .map_err(ThreedError::backend)?,
            ),
        };
        texture
            .set_binding(binding, range.into())
            .map_err(ThreedError::backend)
    }

    /// Grow the sequential index buffer only when the requested count grows.
    /// Bind the requested prefix rather than the full capacity.
    pub(super) fn sequential_range(
        &mut self,
        gal: &GalProducer,
        count: u32,
    ) -> Result<Option<BufferRange>, ThreedError> {
        if self.sequential.as_ref().map_or(0, |buffer| buffer.count) < count {
            if let Some(previous) = self.sequential.take() {
                previous.buffer.dispose().map_err(ThreedError::backend)?;
            }
            let mut values = super::staging::<u32>(count as usize)?;
            values.extend(0..count);
            self.sequential = Some(GeneratedIndex::upload(gal, &values, count)?);
        }
        Ok(self
            .sequential
            .as_ref()
            .map(|buffer| buffer.range(u64::from(count) * 4)))
    }

    /// Cache by guest topology and input capacity. Smaller requests bind a
    /// prefix of the existing buffer to avoid reallocation and upload. For line
    /// loops this also retains indices beyond the smaller loop's final vertex;
    /// terminal-edge and cached-prefix behavior need validation together.
    pub(super) fn topology_range(
        &mut self,
        gal: &GalProducer,
        topology: u32,
        count: u32,
    ) -> Result<BufferRange, ThreedError> {
        let size = super::topology_remap_length(topology, count)? as u64 * 4;
        if self
            .topology
            .get(&topology)
            .is_none_or(|buffer| buffer.count < count)
        {
            if let Some(previous) = self.topology.remove(&topology) {
                previous.buffer.dispose().map_err(ThreedError::backend)?;
            }
            let values = super::topology_remap(topology, count)?;
            self.topology
                .insert(topology, GeneratedIndex::upload(gal, &values, count)?);
        }
        Ok(self.topology[&topology].range(size))
    }

    /// One zeroed sixteen-byte device buffer shared by constant and unmapped
    /// attribute helper textures.
    pub(super) fn dummy_range(&mut self, gal: &GalProducer) -> Result<BufferRange, ThreedError> {
        if let Some(buffer) = &self.dummy {
            return Ok(BufferRange::new(**buffer, 0, 16));
        }
        let buffer = gal
            .create_owned_buffer(16, BufferAccess::DEVICE_MEMORY)
            .map_err(ThreedError::backend)?;
        let range = BufferRange::new(*buffer, 0, 16);
        gal.pipeline()
            .clear_buffer(range, 0)
            .map_err(ThreedError::backend)?;
        self.dummy = Some(buffer);
        Ok(range)
    }

    /// Reset output suballocation offsets after each draw.
    pub(crate) fn free_buffers(&mut self) {
        self.vertex_data.offset = 0;
        self.geometry_vertex_data.offset = 0;
        self.geometry_index_data.offset = 0;
    }
}

/// A retained output buffer, replaced by a larger buffer when a draw
/// needs more space.
#[derive(Default)]
pub(super) struct OutputBuffer {
    buffer: Option<OwnedBuffer>,
    offset: i32,
    size: i32,
}
impl OutputBuffer {
    /// Suballocate `size` bytes and align the next offset to the storage
    /// buffer offset alignment. Empty requests retain the existing backing
    /// or return a null binding.
    pub(super) fn ensure(
        &mut self,
        gal: &GalProducer,
        size: i32,
    ) -> Result<super::GeneratedBuffer, ThreedError> {
        let end = self.offset.wrapping_add(size);
        if self.size < end {
            if let Some(previous) = self.buffer.take() {
                previous.dispose().map_err(ThreedError::backend)?;
            }
            let buffer = gal
                .create_owned_buffer(end, BufferAccess::DEVICE_MEMORY)
                .map_err(ThreedError::backend)?;
            self.buffer = Some(buffer);
            self.size = end;
        }
        let offset = self.offset;
        let alignment = gal
            .device()
            .capabilities()
            .storage_buffer_offset_alignment
            .max(1);
        let mask = (alignment as i32).wrapping_sub(1);
        self.offset = end.wrapping_add(mask) & !mask;
        Ok(match (&self.buffer, size) {
            (None, _) => super::GeneratedBuffer::Empty(None),
            (Some(buffer), 0) => super::GeneratedBuffer::Empty(Some(**buffer)),
            (Some(buffer), _) => {
                super::GeneratedBuffer::Range(BufferRange::new(**buffer, offset, size))
            }
        })
    }
}

/// Vertex and geometry counts followed by 32 vertex strides and 32 vertex
/// offsets, with one vector per attribute.
const VERTEX_INFO_SIZE: usize = 1056;
const VERTEX_STRIDES: usize = 32;
const VERTEX_OFFSETS: usize = 544;

/// Buffered vertex input parameters uploaded when their data changes.
#[derive(Default)]
pub(super) struct VertexInfo(BufferUpdater<VERTEX_INFO_SIZE>);
impl VertexInfo {
    pub(super) fn set_vertex_counts(
        &mut self,
        count: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        self.0.set(0, count);
        self.0.set(4, instances);
        self.0.set(8, first_vertex);
        self.0.set(12, first_instance);
    }
    pub(super) fn set_geometry_counts(&mut self, primitives: u32) {
        self.0.set(16, primitives);
    }
    pub(super) fn set_vertex_stride(&mut self, index: usize, stride: u32, components: u32) {
        let base = VERTEX_STRIDES + index * 16;
        self.0.set(base, stride);
        for component in 1..4 {
            self.0.set(
                base + component * 4,
                u32::from(component < components as usize),
            );
        }
    }
    pub(super) fn set_vertex_offset(&mut self, index: usize, offset: u32, divisor: u32) {
        let base = VERTEX_OFFSETS + index * 16;
        self.0.set(base, offset);
        self.0.set(base + 4, divisor);
    }
    pub(super) fn set_index_buffer_offset(&mut self, offset: u32) {
        self.0.set(28, offset);
    }
    pub(super) fn commit(&mut self, gal: &GalProducer) -> Result<(), ThreedError> {
        self.0.commit(gal).map_err(ThreedError::backend)
    }
    /// The buffer; `None` until a commit with changed data created it.
    pub(super) fn range(&self) -> Option<&BufferRange> {
        self.0.range()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/vtg_context.rs"]
mod tests;
