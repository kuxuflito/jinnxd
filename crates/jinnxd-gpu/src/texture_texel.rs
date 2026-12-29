use crate::{BufferBounds, BufferCache, TextureCacheError, buffers::BufferStage};
use ash::vk;
use jinnxd_vulkan::gal::{BufferRange, BufferView, ElementSlot, GalProducer};
use std::sync::{Arc, Mutex};

struct CachedView {
    range: BufferRange,
    format: vk::Format,
    view: BufferView,
}
impl CachedView {
    fn matches(&self, range: &BufferRange, format: vk::Format) -> bool {
        self.range.buffer == range.buffer
            && self.range.offset == range.offset
            && self.range.size == range.size
            && self.format == format
    }
}

/// One buffer view cached across storage selections by its texture.
#[derive(Default)]
pub(crate) struct TexelView {
    current: Mutex<Option<CachedView>>,
}
impl TexelView {
    pub(crate) fn clear(&self) {
        let retired = self.current.lock().unwrap().take();
        drop(retired);
    }
    pub(crate) fn get(
        &self,
        buffers: &BufferCache,
        range: BufferRange,
        format: vk::Format,
    ) -> Result<BufferView, TextureCacheError> {
        let retired = {
            let mut current = self.current.lock().unwrap();
            if let Some(current) = current
                .as_ref()
                .filter(|current| current.matches(&range, format))
            {
                return Ok(current.view.clone());
            }
            current.take()
        };
        // Release the previous view before creating its replacement. Releasing
        // it can enter the renderer, so unlock first.
        drop(retired);
        let candidate = buffers.renderer().create_buffer_view(range, format)?;
        let (view, retired) = {
            let mut current = self.current.lock().unwrap();
            if let Some(current) = current
                .as_ref()
                .filter(|current| current.matches(&range, format))
            {
                (current.view.clone(), None)
            } else {
                let retired = current.replace(CachedView {
                    range,
                    format,
                    view: candidate.clone(),
                });
                (candidate.clone(), retired)
            }
        };
        // Both a previous storage view and a competing creator's loser retire
        // outside the state guard; their GAL release can enter the renderer.
        drop(retired);
        drop(candidate);
        Ok(view)
    }
}

/// A buffer texture's format and the bounds of its buffer. The buffer cache
/// owns the buffers and their synchronization.
#[derive(Clone)]
pub(crate) struct GuestTexelSelection {
    bounds: Arc<BufferBounds>,
    format: vk::Format,
    view: Arc<TexelView>,
}
impl GuestTexelSelection {
    pub(crate) fn new(bounds: BufferBounds, format: vk::Format, view: Arc<TexelView>) -> Self {
        Self {
            bounds: Arc::new(bounds),
            format,
            view,
        }
    }
    pub(crate) fn same_selection(&self, other: &Self) -> bool {
        self.bounds == other.bounds && self.format == other.format
    }
    pub(crate) fn bounds(&self) -> &BufferBounds {
        &self.bounds
    }
    /// Selects the bounded buffer range as texture storage, signalling it
    /// modified for a store.
    pub(crate) fn bind(
        &self,
        buffers: &BufferCache,
        gal: &mut GalProducer,
        stage: BufferStage,
        store: bool,
    ) -> Result<Option<ElementSlot>, TextureCacheError> {
        let Some(range) = self.bounds.buffer_range(buffers, gal, stage, store)? else {
            return Ok(None);
        };
        Ok(Some(ElementSlot::TexelBuffer(self.view.get(
            buffers,
            range,
            self.format,
        )?)))
    }
}
