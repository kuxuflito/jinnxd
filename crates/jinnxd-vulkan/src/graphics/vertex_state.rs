//! Indexed source states; compact vertex input descriptions are owned separately.
use super::{BufferRange, NativeBuffer, VertexBinding};
use std::sync::Arc;

pub(crate) enum VertexSource {
    /// The native owner is temporarily in the current binding batch.
    Binding {
        buffer: usize,
        offset: u64,
        size: u64,
    },
    Direct(VertexBinding<BufferRange>),
    Logical(crate::gal::VertexBuffer),
}
#[derive(Clone, Copy)]
pub(crate) struct ConvertedVertex(usize);
impl ConvertedVertex {
    pub(crate) const NONE: Self = Self(0);
    // NativeBuffer has pointer alignment, so this cannot be an allocation identity.
    pub(crate) const UNCACHED: Self = Self(1);
    pub(crate) fn cached(buffer: &NativeBuffer) -> Self {
        Self(buffer as *const NativeBuffer as usize)
    }
    pub(crate) fn is_uncached(self) -> bool {
        self.0 == Self::UNCACHED.0
    }
    fn matches(self, buffer: &NativeBuffer) -> bool {
        self.0 == buffer as *const NativeBuffer as usize
    }
}
pub(crate) struct VertexState {
    pub(crate) source: VertexSource,
    pub(crate) descriptor: usize,
    // Cached identities are cleared before cache release; uncached selection
    // carries no address. Neither disposition owns or dereferences an allocation.
    pub(crate) converted: ConvertedVertex,
}
impl VertexState {
    pub(crate) fn matches(
        &self,
        buffer: &NativeBuffer,
        descriptor: usize,
        offset: u64,
        size: u64,
        stride: u32,
    ) -> bool {
        matches!(&self.source, VertexSource::Direct(old)
            if self.descriptor == descriptor
                && std::ptr::eq(Arc::as_ptr(&old.range.buffer), buffer)
                && old.range.offset == offset
                && old.range.size == size
                && old.stride == stride)
    }
    fn bound_equals(&self, buffer: &NativeBuffer) -> bool {
        let pointer = buffer as *const NativeBuffer;
        match &self.source {
            VertexSource::Direct(source) => {
                std::ptr::eq(Arc::as_ptr(&source.range.buffer), pointer)
            }
            VertexSource::Binding { buffer, .. } => *buffer == pointer as usize,
            VertexSource::Logical(_) => self.converted.matches(buffer),
        }
    }
}
pub(crate) struct VertexBufferStates {
    pub(crate) slots: [Option<VertexState>; 17],
    pub(crate) dirty: u32,
}
impl Default for VertexBufferStates {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            dirty: (1 << 17) - 1,
        }
    }
}
impl VertexBufferStates {
    pub(crate) fn dirty_all(&mut self) {
        self.dirty = (1 << 17) - 1;
    }
    pub(crate) fn dirty(&mut self, binding: usize) {
        self.dirty |= 1 << binding;
    }
    pub(crate) fn rebind(&mut self, index: usize, buffer: &NativeBuffer, offset: u64, size: u64) {
        let Some(state) = self.slots.get(index).and_then(Option::as_ref) else {
            return;
        };
        // The caller has already matched the emitted source or selected range.
        // Uncached copies have no cache-removal callback to repeat that event.
        if state.converted.is_uncached() {
            self.dirty(index);
            return;
        }
        let (start, bytes) = match &state.source {
            VertexSource::Binding { offset, size, .. } => (*offset, *size),
            VertexSource::Direct(source) => (source.range.offset, source.range.size),
            VertexSource::Logical(source) => (source.range.offset as u64, source.range.size as u64),
        };
        if state.bound_equals(buffer) && offset < start + bytes && start < offset + size {
            self.dirty(index);
        }
    }
    pub(crate) fn dirty_buffer(&mut self, buffer: &NativeBuffer) {
        let mut dirty = 0;
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if slot.as_ref().is_some_and(|slot| slot.bound_equals(buffer)) {
                dirty |= 1 << index;
                if let Some(slot) = slot {
                    slot.converted = ConvertedVertex::NONE;
                }
            }
        }
        self.dirty |= dirty;
    }
}
