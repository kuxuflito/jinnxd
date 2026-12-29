//! The executor's mapped upload ring. Bindings can use an upload for the rest of their epoch,
//! including parts recorded after its chunk fills. A full chunk can be overwritten once the
//! timeline reaches the end of that epoch. Bytes that only transfers read go through the transfer
//! staging (`staging`), whose chunks return sooner.
use super::{BufferIndex, DriverRange, DriverRecorder};
use crate::{Error, Result, gal::OwnedBuffer, graphics::NativeBuffer};
use std::{collections::VecDeque, sync::Arc};

/// The bytes of one chunk, and so of the largest single upload.
const CHUNK_BYTES: u64 = 1 << 24;
/// The full chunks past which the ring releases completed ones instead of keeping them for
/// reuse; full chunks whose epoch has not completed stay whatever their number.
const MAX_RETAINED_CHUNKS: usize = 4;

/// A chunk: the renderer's buffer, its mapped native buffer and its index in the driver's
/// table, which holds it for the recorder's life.
type Chunk = (OwnedBuffer, Arc<NativeBuffer>, BufferIndex);
/// The chunk being filled and the full chunks in the order they can be reused.
#[derive(Default)]
pub(super) struct UploadRing {
    current: Option<(Chunk, u64)>,
    full: VecDeque<(u64, Chunk)>,
}

impl DriverRecorder {
    /// Writes `bytes` to the ring at an offset aligned for any buffer binding. The range is
    /// valid for the current epoch.
    pub fn upload(&mut self, bytes: &[u8]) -> Result<DriverRange> {
        self.upload_with(bytes.len(), |out| {
            out.copy_from_slice(bytes);
            Ok(())
        })
    }

    /// Fills an aligned slice of the upload ring before making the range available to commands.
    pub fn upload_with<E: From<Error>>(
        &mut self,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> std::result::Result<(), E>,
    ) -> std::result::Result<DriverRange, E> {
        let (range, native) = self.reserve_upload(len as u64)?;
        // SAFETY: Only the executor fills this range. The ring advances before returning it,
        // and a chunk's previous recording epoch has completed before the chunk is reused.
        unsafe {
            native
                .inner
                .with_owned_mapped_range_mut(range.offset, range.size, fill)??
        }
        Ok(range)
    }
    /// The alignment of an offset where any buffer binding can start.
    pub(super) fn upload_alignment(&self) -> u64 {
        self.device
            .capabilities()
            .min_resource_alignment
            .max(crate::graphics::BLOCK_LINEAR_SOURCE_ALIGNMENT)
    }

    fn reserve_upload(&mut self, size: u64) -> Result<(DriverRange, &NativeBuffer)> {
        if size > CHUNK_BYTES {
            return Err(Error::Unsupported("an upload larger than an upload chunk"));
        }
        let alignment = self.upload_alignment();
        let fits =
            self.uploads.current.as_ref().is_some_and(|(_, offset)| {
                offset.next_multiple_of(alignment) + size <= CHUNK_BYTES
            });
        if !fits {
            self.next_chunk()?;
        }
        let ((_, native, buffer), offset) =
            self.uploads.current.as_mut().expect("a chunk is current");
        let start = offset.next_multiple_of(alignment);
        *offset = start + size;
        self.recorded = true;
        Ok((
            DriverRange {
                buffer: *buffer,
                offset: start,
                size,
            },
            native,
        ))
    }
    #[cold]
    fn next_chunk(&mut self) -> Result<()> {
        let full = &mut self.uploads.full;
        let completed = self.parts.completed();
        let mapped = if full.front().is_some_and(|(epoch, _)| *epoch <= completed) {
            full.pop_front().expect("the oldest chunk completed").1
        } else {
            let (owned, native) = self.renderer.create_host_buffer(CHUNK_BYTES as i32)?;
            let index = BufferIndex::new(self.buffers.allocate());
            let table = native.clone();
            self.send(move |recorder| {
                recorder.add_buffer(index, table);
                Ok(())
            });
            (owned, native, index)
        };
        while self.uploads.full.len() > MAX_RETAINED_CHUNKS
            && self
                .uploads
                .full
                .front()
                .is_some_and(|(epoch, _)| *epoch <= completed)
        {
            let (_, (_, _, index)) = self.uploads.full.pop_front().expect("checked");
            self.release_buffer(index);
        }
        if let Some((full, _)) = self.uploads.current.replace((mapped, 0)) {
            self.uploads.full.push_back((self.epoch, full));
        }
        Ok(())
    }
}
