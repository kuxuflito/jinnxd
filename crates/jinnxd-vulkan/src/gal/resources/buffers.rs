//! Renderer buffers: ids for commands, blocking lookup for other threads.
use super::*;
use crate::gal::{
    BufferHandle,
    slab::{Creation, NativeCell},
};

/// Shared blocking lookup for background readback. The render thread resolves
/// through its own table without this lock.
#[derive(Default)]
pub(in crate::gal) struct BufferMap {
    entries: Mutex<Vec<Option<Registration>>>,
}
struct Registration {
    generation: u32,
    native: Arc<NativeCell<NativeBuffer>>,
}
impl BufferMap {
    /// Allocates a buffer id and its queued creation completion.
    pub(in crate::gal) fn create(
        &self,
        ids: &IdAllocator<kind::Buffer>,
    ) -> (BufferHandle, Creation<NativeBuffer>) {
        let handle = ids.allocate();
        let native = NativeCell::new();
        let creation = Creation::new(&native);
        let mut entries = self.entries.lock().unwrap();
        if entries.len() <= handle.index() {
            entries.resize_with(handle.index() + 1, || None);
        }
        entries[handle.index()] = Some(Registration {
            generation: handle.generation(),
            native,
        });
        (handle, creation)
    }
    /// Removes the matching registration when the render thread deletes a buffer.
    pub(in crate::gal) fn remove(&self, handle: BufferHandle) {
        let mut entries = self.entries.lock().unwrap();
        if let Some(entry) = entries.get_mut(handle.index())
            && entry
                .as_ref()
                .is_some_and(|entry| entry.generation == handle.generation())
        {
            *entry = None;
        }
    }
    /// Waits for the render thread to create the native buffer.
    pub(in crate::gal) fn native(&self, handle: BufferHandle) -> Result<Arc<NativeBuffer>> {
        let native = self
            .entries
            .lock()
            .unwrap()
            .get(handle.index())
            .and_then(Option::as_ref)
            .filter(|entry| entry.generation == handle.generation())
            .map(|entry| entry.native.clone())
            .ok_or_else(|| Arc::new(crate::Error::GalResourceRendererMismatch))?;
        native.get()
    }
}

/// A buffer over imported guest memory pages and its device address.
/// Deleting the buffer releases the import once the submissions that use it
/// complete.
pub struct ImportedGuestMemory {
    pub buffer: OwnedBuffer,
    pub device_address: u64,
}

/// A buffer in host memory that shaders reach through its device address
/// and the producer reads and writes in place, for records that GPU work
/// makes and the producer reads once that work completed. The memory is
/// host-coherent, and every submission ends with a barrier that makes its
/// writes visible to the host; host writes are visible to later submissions.
pub struct MappedBuffer {
    pub buffer: OwnedBuffer,
    pub device_address: u64,
    pub(in crate::gal) native: Arc<NativeBuffer>,
}
impl MappedBuffer {
    /// Copies the bytes at `offset` into `output`.
    pub fn read(&self, offset: u64, output: &mut [u8]) -> crate::Result<()> {
        self.native.inner.read_range_into(offset, output)
    }
    /// Copies `bytes` into the buffer at `offset`.
    pub fn write(&self, offset: u64, bytes: &[u8]) -> crate::Result<()> {
        self.native.inner.write_at(offset, bytes)
    }
    /// Hands the index of each bit set in the mapped little-endian bitmap of `size` bytes at
    /// `offset` to `visit`, in ascending order, and clears the bits. `size` is a multiple of 8.
    ///
    /// # Safety
    /// No other CPU or pending GPU access may overlap the range during this call.
    pub unsafe fn take_bits(
        &mut self,
        offset: u64,
        size: u64,
        visit: impl FnMut(usize),
    ) -> crate::Result<()> {
        // SAFETY: The caller owns the range for this operation.
        unsafe { self.native.inner.take_mapped_bits(offset, size, visit) }
    }
}

/// A buffer owner's creation/deletion lifetime; ranges copy only its id.
pub struct OwnedBuffer {
    handle: BufferHandle,
    size: i32,
    renderer: Weak<Shared>,
    release: bool,
}
impl OwnedBuffer {
    pub(in crate::gal) fn new(handle: BufferHandle, size: i32, renderer: &Arc<Shared>) -> Self {
        Self {
            handle,
            size,
            renderer: Arc::downgrade(renderer),
            release: true,
        }
    }
    #[inline]
    pub fn size(&self) -> i32 {
        self.size
    }
    /// Transfer deletion responsibility to an explicit logical-buffer owner.
    pub fn into_handle(mut self) -> BufferHandle {
        self.release = false;
        self.handle
    }
    /// Delete at an explicit replacement boundary, propagating enqueue failure.
    pub fn dispose(mut self) -> crate::Result<()> {
        self.release = false;
        self.delete()
    }
    fn delete(&self) -> crate::Result<()> {
        self.renderer
            .upgrade()
            .map_or(Ok(()), |renderer| renderer.release(self.handle))
    }
}
impl std::ops::Deref for OwnedBuffer {
    type Target = BufferHandle;
    #[inline]
    fn deref(&self) -> &BufferHandle {
        &self.handle
    }
}
impl Drop for OwnedBuffer {
    fn drop(&mut self) {
        if self.release
            && let Err(error) = self.delete()
        {
            // A closed consumer retains its table until teardown; rejection
            // then transfers no resource lifetime back to this owner.
            if self
                .renderer
                .upgrade()
                .is_some_and(|renderer| !renderer.is_closed())
            {
                log::error!(target: "Gpu", "Buffer deletion failed: {error}");
            }
        }
    }
}
