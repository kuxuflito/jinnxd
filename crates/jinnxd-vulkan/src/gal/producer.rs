use super::{
    BufferHandle, ThreadedRenderer,
    command::{ColdCommand, Command},
};
use std::sync::atomic::Ordering;

/// The GPU thread's command producer: the renderer whose ring it writes. The
/// GPU thread's executor owns the renderer's one producer and lends it to
/// every channel and buffer cache. Only `ThreadedRenderer::with_domains` and
/// `RenderLoop::retire_producer` create one, and the latter only after the
/// previous producer dropped, so a renderer never has two.
pub struct GalProducer {
    renderer: ThreadedRenderer,
}
impl std::ops::Deref for GalProducer {
    type Target = ThreadedRenderer;
    fn deref(&self) -> &ThreadedRenderer {
        &self.renderer
    }
}
impl Drop for GalProducer {
    fn drop(&mut self) {
        // Its commands may still be queued; the render loop runs them before
        // it mints the next producer.
        self.renderer
            .shared
            .producer_live
            .store(false, Ordering::Release);
    }
}
impl GalProducer {
    /// The renderer's only producer: a new renderer has none, and
    /// `retire_producer` checks that the previous one dropped.
    pub(super) fn new(renderer: ThreadedRenderer) -> Self {
        let previous = renderer.shared.producer_live.swap(true, Ordering::AcqRel);
        debug_assert!(!previous, "a second GAL producer for one renderer");
        Self { renderer }
    }
    /// Gives the buffers this producer's guest creates from here on device
    /// addresses, where the device supports them. A guest whose programs
    /// reach memory through device addresses asks before it creates any
    /// buffer; others keep buffers without addresses and the memory they
    /// bind without the device-address flag.
    pub fn address_guest_buffers(&self) -> crate::Result<()> {
        self.renderer
            .shared
            .send_cold(ColdCommand::AddressGuestBuffers)
    }
    pub fn set_buffer_data(
        &self,
        buffer: BufferHandle,
        offset: u64,
        bytes: &[u8],
    ) -> crate::Result<()> {
        self.renderer
            .shared
            .send_copy(bytes, |bytes| Command::SetBufferData {
                buffer,
                offset,
                bytes,
            })
    }
    /// Copies one fully initializing source into the command's span.
    pub fn set_buffer_data_from<E>(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        source: impl jinnxd_memory::copy::ByteSource,
    ) -> Result<(), E>
    where
        E: From<crate::Error> + From<jinnxd_memory::GuestMemoryError>,
    {
        let count = source.byte_len();
        let fill =
            |bytes: &mut [std::mem::MaybeUninit<u8>]| source.initialize(bytes).map_err(E::from);
        let build = |bytes| Command::SetBufferData {
            buffer,
            offset,
            bytes,
        };
        // SAFETY: a `ByteSource` initializes every requested byte when it
        // returns `Ok`.
        unsafe { self.renderer.shared.stream.send_span(count, fill, build) }
    }
}
