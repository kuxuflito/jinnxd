//! A host buffer with a CPU copy; commits upload the range marked dirty.
use jinnxd_vulkan::gal::{BufferAccess, BufferRange, GalProducer, OwnedBuffer};
use std::ops::Range;

pub(crate) struct BufferUpdater<const SIZE: usize> {
    data: [u8; SIZE],
    dirty: Option<Range<usize>>,
    /// The whole buffer, created by the first commit with dirty data.
    buffer: Option<(OwnedBuffer, BufferRange)>,
}
impl<const SIZE: usize> Default for BufferUpdater<SIZE> {
    fn default() -> Self {
        Self {
            data: [0; SIZE],
            dirty: None,
            buffer: None,
        }
    }
}
impl<const SIZE: usize> BufferUpdater<SIZE> {
    /// The buffer's bytes and whether they changed since the last call, for a caller that
    /// places them itself.
    pub(crate) fn take_bytes(&mut self) -> (&[u8], bool) {
        let changed = self.dirty.take().is_some();
        (&self.data, changed)
    }
    pub(crate) fn word(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.data[offset..offset + 4].try_into().unwrap())
    }

    fn mark_dirty(&mut self, range: Range<usize>) {
        self.dirty = Some(match self.dirty.take() {
            Some(dirty) => dirty.start.min(range.start)..dirty.end.max(range.end),
            None => range,
        });
    }

    /// Writes the word at `offset` and marks it dirty when it changes.
    pub(crate) fn set(&mut self, offset: usize, value: u32) {
        if self.word(offset) != value {
            self.data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            self.mark_dirty(offset..offset + 4);
        }
    }

    /// Writes the words from `offset` and marks them dirty, changed or not.
    pub(crate) fn write(&mut self, offset: usize, words: &[u32]) {
        let end = offset + words.len() * 4;
        for (index, word) in words.iter().enumerate() {
            let at = offset + index * 4;
            self.data[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        self.mark_dirty(offset..end);
    }

    /// Uploads the dirty range, creating and clearing the buffer if needed.
    pub(crate) fn commit(&mut self, renderer: &GalProducer) -> jinnxd_vulkan::Result<()> {
        self.commit_created(renderer, |_| Ok(()))
    }
    /// Binds the buffer when creating it, before uploading the dirty range.
    pub(crate) fn commit_bound(
        &mut self,
        renderer: &GalProducer,
        binding: jinnxd_shader::Binding,
    ) -> jinnxd_vulkan::Result<()> {
        self.commit_created(renderer, |range| {
            renderer
                .pipeline()
                .update_binding(jinnxd_vulkan::gal::DescriptorBinding {
                    set: binding.set,
                    binding: binding.binding,
                    elements: smallvec::smallvec![jinnxd_vulkan::gal::Binding::Buffer(*range)],
                })
        })
    }
    fn commit_created(
        &mut self,
        renderer: &GalProducer,
        created: impl FnOnce(&BufferRange) -> jinnxd_vulkan::Result<()>,
    ) -> jinnxd_vulkan::Result<()> {
        let Some(dirty) = self.dirty.clone() else {
            return Ok(());
        };
        let buffer = match self.buffer.take() {
            Some(buffer) => buffer,
            None => {
                let handle = renderer.create_owned_buffer(SIZE as i32, BufferAccess::STREAM)?;
                let buffer = BufferRange::new(*handle, 0, SIZE as i32);
                renderer.pipeline().clear_buffer(buffer, 0)?;
                created(&buffer)?;
                (handle, buffer)
            }
        };
        let (_, buffer) = self.buffer.insert(buffer);
        renderer.set_buffer_data(buffer.buffer, dirty.start as u64, &self.data[dirty])?;
        self.dirty = None;
        Ok(())
    }

    /// The whole buffer; `None` before the first commit with dirty data.
    pub(crate) fn range(&self) -> Option<&BufferRange> {
        self.buffer.as_ref().map(|(_, range)| range)
    }
}
