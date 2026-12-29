//! The vertex buffers and vertex input of the following draws. A setter stores them; a draw
//! emits the vertex input only after it changed, after the emitted state forgot it, or for a
//! program with other vertex inputs, and binds the buffers only after they changed or a part
//! began.
use super::{DriverRange, Recorder};
use crate::{
    gal,
    graphics::{self, ShaderProgram, VertexBinding},
};
use ash::vk;

/// A vertex buffer binding.
#[derive(Clone, Copy)]
pub struct DriverVertexBuffer {
    pub binding: u32,
    pub range: DriverRange,
    pub stride: u32,
    pub rate: vk::VertexInputRate,
    /// The instances that share an element, for a per-instance buffer.
    pub divisor: u32,
}
/// What changed in the vertex buffers set for the following draws.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum VertexChange {
    /// Only the buffers' ranges.
    Ranges,
    /// The attributes, or the buffers' strides and rates.
    Input,
}

/// The vertex buffers and vertex input set for the following draws, and the buffers bound in the
/// open part.
pub(super) struct Vertices {
    buffers: Vec<DriverVertexBuffer>,
    bindings: Vec<VertexBinding<()>>,
    attributes: Vec<graphics::VertexAttribute>,
    /// The locations of the set attributes whose binding has no buffer, one bit each.
    unbound_attributes: u32,
    /// Monotonic generation bumped when `bindings` or `attributes` change; starts at one so zero
    /// marks an empty vertex-input cache slot.
    input_generation: u64,
    /// The vertex input changed since a draw emitted it.
    input_changed: bool,
    /// Each binding's buffer, offset and size bound in the open part.
    bound: Vec<Option<(vk::Buffer, u64, u64)>>,
    /// The bound buffers are the ones set.
    bound_current: bool,
    run: Run,
}
impl Default for Vertices {
    fn default() -> Self {
        Self {
            buffers: Vec::new(),
            bindings: Vec::new(),
            attributes: Vec::new(),
            unbound_attributes: 0,
            input_generation: 1,
            input_changed: false,
            bound: Vec::new(),
            bound_current: false,
            run: Run::default(),
        }
    }
}
/// A run of consecutive bindings to bind with one command.
#[derive(Default)]
struct Run {
    buffers: Vec<vk::Buffer>,
    offsets: Vec<u64>,
    sizes: Vec<u64>,
}
impl Vertices {
    /// Forgets the buffers bound in the part that ended.
    pub(super) fn part_started(&mut self) {
        self.bound.clear();
        self.bound_current = false;
    }
    /// A helper's draw emitted its own vertex input: the next draw emits the set one again.
    pub(super) fn input_overwritten(&mut self) {
        self.input_changed = true;
    }
}

impl Recorder {
    /// Sets the vertex buffers and attributes of the following draws; `change` says whether
    /// the vertex input changed or only the buffers' ranges.
    pub(super) fn set_vertices(
        &mut self,
        buffers: &[DriverVertexBuffer],
        attributes: &[gal::VertexAttribute],
        change: VertexChange,
    ) {
        let vertices = &mut self.vertices;
        vertices.buffers.clear();
        vertices.buffers.extend_from_slice(buffers);
        vertices.bound_current = false;
        if change == VertexChange::Ranges {
            return;
        }
        let divisor_of = |buffer: &DriverVertexBuffer| match buffer.rate {
            vk::VertexInputRate::INSTANCE => self.device.host_vertex_divisor(buffer.divisor),
            _ => 1,
        };
        let same_bindings = vertices.bindings.len() == buffers.len()
            && vertices.bindings.iter().zip(buffers).all(|(old, new)| {
                old.binding == new.binding
                    && old.stride == new.stride
                    && old.rate == new.rate
                    && old.divisor == divisor_of(new)
            });
        let same_attributes = vertices.attributes.len() == attributes.len()
            && vertices
                .attributes
                .iter()
                .zip(attributes)
                .all(|(old, new)| {
                    old.location == new.location
                        && old.binding == new.binding
                        && old.format == new.format.vulkan()
                        && old.offset == new.offset
                });
        if same_bindings && same_attributes {
            return;
        }
        vertices.bindings.clear();
        vertices
            .bindings
            .extend(buffers.iter().map(|buffer| VertexBinding {
                binding: buffer.binding,
                range: (),
                stride: buffer.stride,
                rate: buffer.rate,
                divisor: divisor_of(buffer),
            }));
        vertices.attributes.clear();
        vertices.attributes.extend(
            attributes
                .iter()
                .map(|attribute| graphics::VertexAttribute {
                    location: attribute.location,
                    binding: attribute.binding,
                    format: attribute.format.vulkan(),
                    offset: attribute.offset,
                }),
        );
        let bound = buffers.iter().fold(0u64, |mask, buffer| {
            mask | 1u64.checked_shl(buffer.binding).unwrap_or(0)
        });
        vertices.unbound_attributes = attributes
            .iter()
            .filter(|attribute| bound & 1u64.checked_shl(attribute.binding).unwrap_or(0) == 0)
            .fold(0, |mask, attribute| {
                mask | 1u32.checked_shl(attribute.location).unwrap_or(0)
            });
        vertices.input_generation += 1;
        vertices.input_changed = true;
    }

    /// Emits the vertex input for `program` and binds the vertex buffers, where the open
    /// part does not hold them. Fails where `program` reads an attribute whose binding has no
    /// buffer.
    ///
    /// # Safety
    /// The rendering instance is open in `command`, the open part's command buffer.
    pub(super) unsafe fn bind_vertices(
        &mut self,
        command: vk::CommandBuffer,
        program: &ShaderProgram,
    ) -> crate::Result<()> {
        let vertices = &mut self.vertices;
        if vertices.input_changed || !self.emitted.vertex_input_serves(program) {
            if program.vertex_inputs & vertices.unbound_attributes != 0 {
                return Err(crate::Error::Unsupported(
                    "a vertex attribute read from a binding without a buffer",
                ));
            }
            vertices.input_changed = false;
            // SAFETY: The caller's contract.
            unsafe {
                self.emitted.emit_cached_vertex_input(
                    &self.device,
                    command,
                    program,
                    vertices.input_generation,
                    &vertices.bindings,
                    &vertices.attributes,
                );
            }
        }
        if !vertices.bound_current {
            vertices.bound_current = true;
            // SAFETY: The caller's contract.
            unsafe { self.bind_vertex_buffers(command) };
        }
        Ok(())
    }

    /// Binds each set vertex buffer whose range differs from the one bound at its binding, runs
    /// of consecutive bindings with one command.
    ///
    /// # Safety
    /// The rendering instance is open in `command`, the open part's command buffer.
    unsafe fn bind_vertex_buffers(&mut self, command: vk::CommandBuffer) {
        let vendor = self.device.capabilities().vendor;
        let part = self.epoch;
        let Vertices {
            buffers,
            bound,
            run,
            ..
        } = &mut self.vertices;
        let mut next = None;
        for buffer in buffers.iter() {
            let native = self.buffers.used(buffer.range.buffer.index(), part);
            let available = native.size().saturating_sub(buffer.range.offset);
            let size =
                graphics::bound_vertex_size(vendor, buffer.range.size, buffer.stride, available);
            let range = (native.inner.handle, buffer.range.offset, size);
            let slot = buffer.binding as usize;
            if bound.len() <= slot {
                bound.resize(slot + 1, None);
            }
            if bound[slot] == Some(range) {
                continue;
            }
            bound[slot] = Some(range);
            if next != Some(buffer.binding) && !run.buffers.is_empty() {
                let first = next.unwrap() - run.buffers.len() as u32;
                // SAFETY: The caller's contract; the table keeps the buffers until the
                // part completes.
                unsafe { run.bind(&self.device, command, first) };
            }
            run.buffers.push(range.0);
            run.offsets.push(range.1);
            run.sizes.push(range.2);
            next = Some(buffer.binding + 1);
        }
        if let Some(next) = next
            && !run.buffers.is_empty()
        {
            let first = next - run.buffers.len() as u32;
            // SAFETY: As above.
            unsafe { run.bind(&self.device, command, first) };
        }
    }
}

impl Run {
    /// Binds the run from binding `first` and empties it.
    ///
    /// # Safety
    /// The rendering instance is open in `command`; the buffers outlive its execution.
    unsafe fn bind(&mut self, device: &crate::Device, command: vk::CommandBuffer, first: u32) {
        // SAFETY: The caller's contract; offsets and sizes lie inside their buffers.
        unsafe {
            device.shaders.cmd_bind_vertex_buffers2(
                command,
                first,
                &self.buffers,
                &self.offsets,
                Some(&self.sizes),
                None,
            );
        }
        self.buffers.clear();
        self.offsets.clear();
        self.sizes.clear();
    }
}
