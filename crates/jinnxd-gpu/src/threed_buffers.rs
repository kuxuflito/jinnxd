//! The 3D engine's vertex, index and shader buffer bindings.
use crate::buffers::{BufferSelection, BufferStage};
use crate::shader_buffers::BufferBindingMode;
use crate::{
    BufferBounds, BufferCache, BufferDrawState, GpuAddressSpace, ThreedError, ThreedSnapshot,
};
use ash::vk;
use jinnxd_vulkan::gal::VertexAttribute;
use jinnxd_vulkan::gal::{DescriptorBinding, GalProducer};

/// The vertex binding of the zero buffer read by constant attributes and
/// attributes whose buffers are disabled.
pub(super) const ZERO_VERTEX_BINDING: u32 = 16;
/// Number of vertex attributes in the register file.
const VERTEX_ATTRIBUTES: usize = 32;

pub(super) struct VertexBuffer {
    pub(super) selection: BufferSelection,
    pub bounds: BufferBounds,
    pub stride: u32,
    pub divisor: u32,
}
pub(super) struct IndexBuffer {
    pub(super) selection: BufferSelection,
    pub bounds: BufferBounds,
    pub index_type: vk::IndexType,
}
/// Selected vertex and index buffers with the generations of their register
/// groups.
#[derive(Default)]
pub(super) struct OrdinaryBuffers {
    vertex_generation: Option<u64>,
    /// The vertex attribute group is clean for this register generation.
    attribute_generation: Option<u64>,
    index_generation: Option<u64>,
    /// Enabled, mapped vertex buffers.
    enable_mask: u32,
    /// Whether the last draw was indexed and used engine-state parameters.
    previous_draw: (bool, bool),
    /// Whether the last draw was indirect.
    previous_indirect: bool,
    /// The index type and base vertex of the last indexed draw.
    previous_indexed: (u32, u32),
    vertices: [Option<VertexBuffer>; 16],
    index: Option<IndexBuffer>,
}
impl OrdinaryBuffers {
    pub(crate) fn vertices(&mut self) -> &mut [Option<VertexBuffer>; 16] {
        &mut self.vertices
    }
    pub(crate) fn index(&mut self) -> Option<&mut IndexBuffer> {
        self.index.as_mut()
    }
    /// Force selection of the vertex buffers, attributes and index buffer.
    pub(crate) fn force_update(&mut self) {
        self.vertex_generation = None;
        self.attribute_generation = None;
        self.index_generation = None;
    }
    /// Force selection of the index buffer.
    pub(crate) fn force_index_update(&mut self) {
        self.index_generation = None;
    }
    /// Force vertex buffer selection when the draw kind or indexed range changes.
    /// Return whether indexed or engine-state usage changed, which also forces
    /// primitive restart state to update.
    pub(crate) fn force_draw_changes(
        &mut self,
        state: &ThreedSnapshot,
    ) -> Result<bool, ThreedError> {
        let r = &state.registers;
        let draw = state.buffer_draw;
        let mut force = false;
        let kind = (draw.indexed, draw.uses_engine_state);
        let kind_changed = kind != self.previous_draw;
        if kind_changed {
            force = true;
            self.previous_draw = kind;
        }
        if draw.indirect != self.previous_indirect {
            force = true;
            self.previous_indirect = draw.indirect;
        }
        let indexed = (r.read(0x17d8)?, r.read(0x1434)?);
        if draw.indexed && indexed != self.previous_indexed {
            force = true;
            self.previous_indexed = indexed;
        }
        if force {
            self.vertex_generation = None;
        }
        Ok(kind_changed)
    }
    /// Select vertex buffers when their register group is dirty. Changes to the
    /// enabled, mapped buffers also dirty the attributes. Return whether the
    /// buffer selections were updated.
    pub(crate) fn update_vertices(
        &mut self,
        cache: &mut BufferCache,
        gal: &mut GalProducer,
        maps: &GpuAddressSpace,
        state: &ThreedSnapshot,
        draw: BufferDrawState,
    ) -> Result<bool, ThreedError> {
        if self.vertex_generation == Some(state.vertex_buffer_generation) {
            return Ok(false);
        }
        let mut enable_mask = 0;
        for index in 0..16u32 {
            let selection = self.vertices[index as usize]
                .as_ref()
                .map(|vertex| vertex.selection)
                .unwrap_or_default();
            let vertex = vertex_buffer(cache, gal, maps, state, draw, index, selection)?;
            if vertex
                .as_ref()
                .is_some_and(|vertex| !vertex.bounds.is_unmapped())
            {
                enable_mask |= 1 << index;
            }
            self.vertices[index as usize] = vertex;
        }
        if enable_mask != self.enable_mask {
            self.enable_mask = enable_mask;
            self.attribute_generation = None;
        }
        self.vertex_generation = Some(state.vertex_buffer_generation);
        Ok(true)
    }
    /// Send all 32 attributes when their register group is dirty. Constant
    /// attributes and attributes with disabled buffers read the zero buffer.
    pub(crate) fn update_attributes(
        &mut self,
        gal: &GalProducer,
        state: &ThreedSnapshot,
    ) -> Result<(), ThreedError> {
        if self.attribute_generation == Some(state.vertex_attribute_generation) {
            return Ok(());
        }
        let mut words = [0; VERTEX_ATTRIBUTES];
        for (location, word) in (0u32..).zip(&mut words) {
            *word = state.registers.read(0x1160 + location * 4)?;
        }
        let device = gal.device();
        let host = device.capabilities().shader_host();
        let attributes: [VertexAttribute; VERTEX_ATTRIBUTES] = std::array::from_fn(|location| {
            let attribute = words[location];
            let binding = attribute & 31;
            let enabled = self.enable_mask & (1 << binding) != 0;
            let constant = attribute & 64 != 0 || !enabled;
            let format = if enabled {
                crate::threed_formats::vertex_input(attribute, &host).0
            } else {
                jinnxd_vulkan::Format::R32G32B32A32Float
            };
            VertexAttribute {
                location: location as u32,
                binding: if constant {
                    ZERO_VERTEX_BINDING
                } else {
                    binding
                },
                format,
                offset: if enabled {
                    (attribute >> 7) & 0x3fff
                } else {
                    0
                },
            }
        });
        gal.pipeline().set_vertex_attributes(&attributes)?;
        self.attribute_generation = Some(state.vertex_attribute_generation);
        Ok(())
    }
    /// Select the index buffer when its register group is dirty and the index
    /// count is nonzero. Return whether the selection was updated.
    pub(crate) fn update_index(
        &mut self,
        cache: &mut BufferCache,
        gal: &mut GalProducer,
        maps: &GpuAddressSpace,
        state: &ThreedSnapshot,
    ) -> Result<bool, ThreedError> {
        if self.index_generation == Some(state.index_buffer_generation) {
            return Ok(false);
        }
        // A zero index count leaves the previous binding untouched.
        let update = state.buffer_draw.index_count != 0;
        if update {
            let selection = self
                .index
                .as_ref()
                .map(|index| index.selection)
                .unwrap_or_default();
            self.index = Some(index_buffer(cache, gal, maps, state, selection)?);
        }
        self.index_generation = Some(state.index_buffer_generation);
        Ok(update)
    }
}
/// The 40-bit byte size of an Ampere register pair: the upper 8 bits at
/// `offset` and the lower 32 at `offset + 4`.
fn ampere_size(r: &crate::RegisterState, offset: u32) -> Result<u64, crate::RegisterError> {
    Ok(r.address(offset)? & 0xff_ffff_ffff)
}
/// The byte size of Ampere vertex stream `index`
/// (`SET_VERTEX_STREAM_SIZE_A/B`, 0x600 + 8 * index). Ampere sizes streams
/// where Maxwell gives their end address.
pub(crate) fn ampere_vertex_stream_size(
    r: &crate::RegisterState,
    index: u32,
) -> Result<u64, crate::RegisterError> {
    ampere_size(r, 0x600 + index * 8)
}
/// The byte size of the Ampere index buffer (`SET_INDEX_BUFFER_SIZE_A/B`).
pub(crate) fn ampere_index_buffer_size(
    r: &crate::RegisterState,
) -> Result<u64, crate::RegisterError> {
    ampere_size(r, 0x238)
}
/// Translate and select an enabled vertex buffer; return `None` if disabled.
fn vertex_buffer(
    cache: &mut BufferCache,
    gal: &mut GalProducer,
    maps: &GpuAddressSpace,
    state: &ThreedSnapshot,
    draw: BufferDrawState,
    index: u32,
    mut selection: BufferSelection,
) -> Result<Option<VertexBuffer>, ThreedError> {
    let r = &state.registers;
    let base = 0x1c00 + index * 16;
    let control = r.read(base)?;
    if control & (1 << 12) == 0 {
        return Ok(None);
    }
    let address = r.address(base + 4)?;
    let full_size = match state.architecture {
        crate::GpuArchitecture::Maxwell => r
            .address(0x1f00 + index * 8)?
            .wrapping_sub(address)
            .wrapping_add(1),
        crate::GpuArchitecture::Ampere => ampere_vertex_stream_size(r, index)?,
    };
    let stride = control & 0xfff;
    let instanced = r.read(0x1880 + index * 4)? & 1 != 0;
    let divisor = if instanced { r.read(base + 12)? } else { 0 };
    let size = if draw.has_inline_indices || draw.indexed || stride == 0 || instanced {
        let index_type = r.read(0x17d8)?;
        if stride != 0 && draw.indexed && !draw.indirect && !instanced && index_type <= 1 {
            let first_vertex = r.read(0x1434)?;
            let indices = if index_type == 0 { 0x100u64 } else { 0x10000 };
            full_size.min((indices + u64::from(first_vertex)) * u64::from(stride))
        } else if full_size > 256 * 1024 * 1024 {
            maps.mapped_size(address, full_size)
                .map_err(ThreedError::backend)?
        } else {
            full_size
        }
    } else {
        // The byte extent wraps as a signed 32-bit value before conversion to u64.
        let count = r
            .read(0x1438)?
            .wrapping_add(draw.first_vertex)
            .wrapping_add(draw.vertex_count);
        full_size.min(count.wrapping_mul(stride) as i32 as u64)
    };
    let bounds = BufferBounds::new(
        cache
            .translate_and_create_buffer(
                gal,
                maps,
                address,
                size,
                BufferStage::VERTEX_BUFFER,
                Some(&mut selection),
            )
            .map_err(ThreedError::backend)?,
    );
    Ok(Some(VertexBuffer {
        selection,
        bounds,
        stride,
        divisor,
    }))
}
/// Translate and select the index range for the draw.
fn index_buffer(
    cache: &mut BufferCache,
    gal: &mut GalProducer,
    maps: &GpuAddressSpace,
    state: &ThreedSnapshot,
    mut selection: BufferSelection,
) -> Result<IndexBuffer, ThreedError> {
    let r = &state.registers;
    let draw = state.buffer_draw;
    // Range sizing and the native enum conversion have distinct unknown-value
    // defaults: one byte versus native UInt16.
    let (width, index_type): (u32, vk::IndexType) = match r.read(0x17d8)? {
        0 => (1, vk::IndexType::UINT8_EXT),
        1 => (2, vk::IndexType::UINT16),
        2 => (4, vk::IndexType::UINT32),
        _ => (1, vk::IndexType::UINT16),
    };
    let count = draw.first_index.wrapping_add(draw.index_count) as i32 as u64;
    let size = count.wrapping_mul(u64::from(width));
    let size = match state.architecture {
        crate::GpuArchitecture::Maxwell => size,
        crate::GpuArchitecture::Ampere => size.min(ampere_index_buffer_size(r)?),
    };
    let bounds = BufferBounds::new(
        cache
            .translate_and_create_buffer(
                gal,
                maps,
                r.address(0x17c8)?,
                size,
                BufferStage::INDEX_BUFFER,
                Some(&mut selection),
            )
            .map_err(ThreedError::backend)?,
    );
    Ok(IndexBuffer {
        selection,
        bounds,
        index_type,
    })
}

/// What a commit did with the transform feedback buffer group.
pub(crate) enum FeedbackCommit {
    /// Bound when dirty: natively, or as a linked program's emulated
    /// bindings.
    Bound,
    /// Without native transform feedback, a draw without a linked program
    /// has no binding layout for the emulated buffers. Keep the group dirty
    /// so the next linked draw binds the selected buffers.
    Deferred,
}
/// Graphics buffer binding state owned by the executing GPU channel.
pub(super) struct GraphicsBufferState {
    pub(crate) vertex_dirty: bool,
    pub(crate) index_dirty: bool,
    pub(crate) uniform_dirty: bool,
    pub(crate) uniform_stamp: Option<u64>,
    pub(crate) storage_dirty: bool,
    pub(crate) feedback_dirty: bool,
    pub(crate) feedback_outputs: bool,
    pub(crate) emulated_feedback: Vec<DescriptorBinding>,
    pub(crate) storage: [crate::shader_buffers::StorageBindings; 5],
    /// Buffer replacement count at the last commit. A changed count forces
    /// all buffer groups to bind again. A new channel starts with every group dirty.
    buffers_modified: u64,
}
impl Default for GraphicsBufferState {
    fn default() -> Self {
        Self {
            vertex_dirty: true,
            index_dirty: true,
            uniform_dirty: true,
            uniform_stamp: None,
            storage_dirty: true,
            feedback_dirty: true,
            feedback_outputs: false,
            emulated_feedback: Vec::new(),
            storage: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            buffers_modified: 0,
        }
    }
}
impl GraphicsBufferState {
    pub(crate) fn rebind(&mut self) {
        self.vertex_dirty = true;
        self.index_dirty = true;
        self.uniform_dirty = true;
        self.storage_dirty = true;
        self.feedback_dirty = true;
    }
    pub(crate) fn feedback_mode(&self) -> BufferBindingMode {
        if self.feedback_dirty {
            BufferBindingMode::Bind
        } else {
            BufferBindingMode::Update
        }
    }
    /// After the cache replaces buffers, bind every buffer group again.
    pub(crate) fn update_rebind(&mut self, buffers_modified: u64) {
        if self.buffers_modified != buffers_modified {
            self.rebind();
        }
    }
    /// Finish a commit that bound both fixed-function and shader buffers.
    pub(crate) fn commit(&mut self, indexed: bool, buffers_modified: u64) {
        self.commit_fixed_function(indexed, buffers_modified, FeedbackCommit::Bound);
        self.uniform_dirty = false;
        self.storage_dirty = false;
    }
    /// The end of a commit that bound the index and vertex buffers but no
    /// shader buffers: those stay dirty, and the transform feedback buffers
    /// as `feedback` says.
    pub(crate) fn commit_fixed_function(
        &mut self,
        indexed: bool,
        buffers_modified: u64,
        feedback: FeedbackCommit,
    ) {
        self.buffers_modified = buffers_modified;
        self.vertex_dirty = false;
        if indexed {
            self.index_dirty = false;
        }
        if matches!(feedback, FeedbackCommit::Bound) {
            self.feedback_dirty = false;
        }
    }
}
