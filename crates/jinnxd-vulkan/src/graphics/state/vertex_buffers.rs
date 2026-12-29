use crate::{Device, Error, Result, graphics::NativeBuffer};
use ash::vk;
use std::sync::Arc;

struct EmittedVertex {
    buffer: Arc<NativeBuffer>,
    offset: u64,
    size: u64,
    logical_size: u64,
    source: crate::graphics::VertexBinding<crate::graphics::BufferRange>,
    source_size: u64,
}
#[derive(Default)]
pub(super) struct VertexBuffers {
    slots: Vec<Option<EmittedVertex>>,
    changed: Vec<usize>,
    buffers: Vec<vk::Buffer>,
    offsets: Vec<u64>,
    sizes: Vec<u64>,
}
impl VertexBuffers {
    pub(super) fn needs_access(
        &self,
        binding: &crate::graphics::VertexBinding<crate::graphics::BufferRange>,
    ) -> bool {
        self.slots
            .get(binding.binding as usize)
            .and_then(Option::as_ref)
            .is_none_or(|slot| {
                !Arc::ptr_eq(&slot.buffer, &binding.range.buffer)
                    || slot.offset != binding.range.offset
                    || slot.logical_size != binding.range.size
            })
    }
    pub(super) fn reset(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
    }
    pub(super) fn rebind_buffer(
        &mut self,
        buffer: &NativeBuffer,
        offset: u64,
        size: u64,
        mut vertices: Option<&mut crate::graphics::VertexBufferStates>,
    ) -> bool {
        let mut changed = false;
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if slot.as_ref().is_some_and(|slot| {
                slot.buffer
                    .overlaps_ranges(slot.offset, slot.size, buffer, offset, size)
                    || slot.source.range.buffer.overlaps_ranges(
                        slot.source.range.offset,
                        slot.source_size,
                        buffer,
                        offset,
                        size,
                    )
            }) {
                if let Some(vertices) = vertices.as_deref_mut() {
                    vertices.rebind(index, buffer, offset, size);
                }
                *slot = None;
                changed = true;
            }
        }
        changed
    }
    pub(super) unsafe fn emit(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        bindings: crate::graphics::VertexBindingsRef<'_>,
    ) -> Result<()> {
        if matches!(
            bindings,
            crate::graphics::VertexBindingsRef::Descriptions(_)
        ) {
            return Ok(());
        }
        self.changed.clear();
        self.changed
            .try_reserve(bindings.len())
            .map_err(|_| Error::Unsupported("vertex binding metadata"))?;
        for (index, binding) in bindings.iter().enumerate() {
            let source = bindings.source_at(index);
            let selection_changed = self
                .slots
                .get(binding.binding as usize)
                .and_then(Option::as_ref)
                .is_none_or(|slot| {
                    !Arc::ptr_eq(&slot.source.range.buffer, &source.range.buffer)
                        || slot.source.range.offset != source.range.offset
                        || slot.source.range.size != source.range.size
                        || slot.source.stride != source.stride
                        || slot.source.rate != source.rate
                        || slot.source.divisor != source.divisor
                });
            let size = binding.bound_size(device.capabilities().vendor);
            let unchanged = self
                .slots
                .get(binding.binding as usize)
                .and_then(Option::as_ref)
                .is_some_and(|slot| {
                    Arc::ptr_eq(&slot.buffer, &binding.range.buffer)
                        && slot.offset == binding.range.offset
                        && slot.size == size
                });
            if !unchanged {
                self.changed.push(index);
            } else if let Some(slot) = &mut self.slots[binding.binding as usize] {
                slot.logical_size = binding.range.size;
                if selection_changed {
                    slot.source.clone_from(source);
                    slot.source_size = source.bound_size(device.capabilities().vendor);
                }
            }
        }
        if self.changed.is_empty() {
            return Ok(());
        }
        let slots = bindings
            .iter()
            .map(|binding| binding.binding as usize + 1)
            .max()
            .unwrap_or(0);
        if slots > self.slots.len() {
            self.slots
                .try_reserve(slots - self.slots.len())
                .map_err(|_| Error::Unsupported("vertex binding metadata"))?;
            self.slots.resize_with(slots, || None);
        }
        self.buffers.clear();
        self.offsets.clear();
        self.sizes.clear();
        self.buffers
            .try_reserve(self.changed.len())
            .and_then(|()| self.offsets.try_reserve(self.changed.len()))
            .and_then(|()| self.sizes.try_reserve(self.changed.len()))
            .map_err(|_| Error::Unsupported("vertex binding metadata"))?;
        self.changed
            .sort_unstable_by_key(|index| bindings.at(*index).binding);
        let mut cursor = 0;
        while cursor < self.changed.len() {
            let start = cursor;
            let first = bindings.at(self.changed[start]).binding;
            self.buffers.clear();
            self.offsets.clear();
            self.sizes.clear();
            while cursor < self.changed.len()
                && bindings.at(self.changed[cursor]).binding == first + (cursor - start) as u32
            {
                let binding = &bindings.at(self.changed[cursor]);
                self.buffers.push(binding.range.buffer.inner.handle);
                self.offsets.push(binding.range.offset);
                self.sizes
                    .push(binding.bound_size(device.capabilities().vendor));
                cursor += 1;
            }
            // SAFETY: BufferRange::new bounds every range to its buffer, ordinary
            // buffers carry vertex usage (resource::destination_usage). The caller
            // supplies bindings within the device's vertex buffer slot limit.
            // The recorder captures every used range; this command-buffer owner
            // tracks emitted native buffers and only coalesces adjacent slots.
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
            for &index in &self.changed[start..cursor] {
                let binding = &bindings.at(index);
                let source = bindings.source_at(index);
                self.slots[binding.binding as usize] = Some(EmittedVertex {
                    buffer: binding.range.buffer.clone(),
                    offset: binding.range.offset,
                    size: binding.bound_size(device.capabilities().vendor),
                    logical_size: binding.range.size,
                    source: source.clone(),
                    source_size: source.bound_size(device.capabilities().vendor),
                });
            }
        }
        Ok(())
    }
}
