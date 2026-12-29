//! The transfer staging: mapped memory for bytes that only transfers read. The parts whose commands
//! read a chunk keep it. It returns when the recorder thread frees the last of them: as it begins a
//! later part, or because the executor waits for a chunk. So a load of any size inside one epoch
//! uses the same few chunks again. The upload ring (`upload`) holds what bindings read for a whole
//! epoch.
use super::{DriverRange, DriverRecorder, Kept, Recorder};
use crate::{
    Error, Result,
    gal::BufferAccess,
    graphics::{BufferRange, NativeBuffer},
};
use std::{
    ops::Range,
    sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc},
    time::Duration,
};

/// The bytes of one chunk the executor stages into, and so of its largest single request: a full
/// 1440p render target for a block-linear load.
const CHUNK_BYTES: u64 = 1 << 24;
/// The chunks the executor stages into at most, 256 MiB. With all of them in use it waits for the
/// oldest part that reads some.
const MAX_CHUNKS: usize = 16;
/// The chunks a part reads before further texture work begins the next part. A quarter of
/// `MAX_CHUNKS` lets the executor fill chunks while the GPU reads those of earlier parts. Copies
/// between buffers go past it: they can record before the part inside an open render pass, which
/// ending the part would break.
const CHUNKS_PER_PART: usize = MAX_CHUNKS / 4;
/// The free chunks the executor's pool keeps for the next load.
const RETAINED_CHUNKS: usize = 4;
/// How long the executor waits for the recorder thread before it checks that the thread still
/// runs.
const ANSWER_CHECK: Duration = Duration::from_millis(100);

/// Chunks of one size that are leased to parts and return for reuse.
pub(super) struct ChunkPool {
    /// The free chunks past which a returned one is dropped.
    retained: usize,
    chunks: Mutex<Chunks>,
}
#[derive(Default)]
struct Chunks {
    free: Vec<Arc<NativeBuffer>>,
    leased: usize,
}
impl ChunkPool {
    pub(super) fn new(retained: usize) -> Arc<Self> {
        Arc::new(Self {
            retained,
            chunks: Mutex::default(),
        })
    }
    fn lock(&self) -> MutexGuard<'_, Chunks> {
        self.chunks.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// A free chunk, or one that `allocate` makes.
    pub(super) fn lease(
        self: &Arc<Self>,
        allocate: impl FnOnce() -> Result<Arc<NativeBuffer>>,
    ) -> Result<StagingLease> {
        let free = self.lock().free.pop();
        let buffer = match free {
            Some(buffer) => buffer,
            None => allocate()?,
        };
        self.lock().leased += 1;
        Ok(StagingLease {
            buffer,
            pool: Some(self.clone()),
        })
    }
    /// Takes `buffer` back, or drops it when the pool keeps enough.
    fn take_back(&self, buffer: &Arc<NativeBuffer>) {
        let mut chunks = self.lock();
        chunks.leased -= 1;
        if chunks.free.len() < self.retained {
            chunks.free.push(buffer.clone());
        }
    }
}

/// A staging buffer in use. The last holder returns a pool's chunk to the pool; a buffer of its
/// own is dropped.
pub(super) struct StagingLease {
    buffer: Arc<NativeBuffer>,
    pool: Option<Arc<ChunkPool>>,
}
impl StagingLease {
    /// A lease of `buffer`, which belongs to no pool.
    pub(super) fn own(buffer: Arc<NativeBuffer>) -> Self {
        Self { buffer, pool: None }
    }
    pub(super) fn buffer(&self) -> &Arc<NativeBuffer> {
        &self.buffer
    }
}
impl Drop for StagingLease {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            pool.take_back(&self.buffer);
        }
    }
}

/// The chunk being filled, and the pool of the others.
pub(super) struct ChunkRing {
    chunk_bytes: u64,
    current: Option<(Arc<StagingLease>, u64)>,
    pool: Arc<ChunkPool>,
}
impl ChunkRing {
    /// A ring of `chunk_bytes` chunks that keeps `retained` free ones.
    pub(super) fn new(chunk_bytes: u64, retained: usize) -> Self {
        Self {
            chunk_bytes,
            current: None,
            pool: ChunkPool::new(retained),
        }
    }
    /// Whether the current chunk has `size` free bytes at a multiple of `alignment`.
    pub(super) fn fits(&self, size: u64, alignment: u64) -> bool {
        (self.current.as_ref())
            .is_some_and(|(_, used)| used.next_multiple_of(alignment) + size <= self.chunk_bytes)
    }
    /// The current chunk and the offset of its next `size` bytes, which [`Self::fits`] found.
    pub(super) fn take(&mut self, size: u64, alignment: u64) -> (&Arc<StagingLease>, u64) {
        let (chunk, used) = self.current.as_mut().expect("a chunk is current");
        let offset = used.next_multiple_of(alignment);
        *used = offset + size;
        (chunk, offset)
    }
    /// Makes a free chunk current, or one that `allocate` makes.
    pub(super) fn advance(
        &mut self,
        allocate: impl FnOnce() -> Result<Arc<NativeBuffer>>,
    ) -> Result<()> {
        self.current = None;
        self.current = Some((Arc::new(self.pool.lease(allocate)?), 0));
        Ok(())
    }
    /// The chunks in use, the current one included.
    fn leased(&self) -> usize {
        self.pool.lock().leased
    }
}

/// Bytes the executor staged for transfers. They stay valid while a `StagedBytes` of their chunk
/// or a part whose commands read them lives.
#[derive(Clone)]
pub struct StagedBytes {
    chunk: Arc<StagingLease>,
    offset: u64,
    size: u64,
}
impl StagedBytes {
    /// The first byte's offset in the chunk, which the source offsets of `copy_staged_regions`
    /// count from the start of.
    pub fn offset(&self) -> u64 {
        self.offset
    }
    /// The bytes `range` of these.
    #[must_use]
    pub fn slice(&self, range: Range<u64>) -> Self {
        debug_assert!(range.start <= range.end && range.end <= self.size);
        Self {
            chunk: self.chunk.clone(),
            offset: self.offset + range.start,
            size: range.end - range.start,
        }
    }
}

/// The buffer side of a transfer: a range of a buffer in the driver's table, or staged bytes, which
/// a transfer only reads.
#[derive(Clone)]
pub enum TransferBytes {
    Buffer(DriverRange),
    Staged(StagedBytes),
}
impl TransferBytes {
    /// The bytes from byte `skipped` on.
    #[must_use]
    pub fn skip(&self, skipped: u64) -> Self {
        match self {
            Self::Buffer(range) => Self::Buffer(DriverRange {
                offset: range.offset + skipped,
                size: range.size - skipped,
                ..*range
            }),
            Self::Staged(bytes) => Self::Staged(bytes.slice(skipped..bytes.size)),
        }
    }
    /// The first byte's offset in the buffer that a copy names.
    pub fn offset(&self) -> u64 {
        match self {
            Self::Buffer(range) => range.offset,
            Self::Staged(bytes) => bytes.offset,
        }
    }
    /// The range a transfer writes.
    ///
    /// # Errors
    /// Returns `Unsupported` for staged bytes, which commands only read.
    pub fn written(&self) -> Result<DriverRange> {
        match self {
            Self::Buffer(range) => Ok(*range),
            Self::Staged(_) => Err(Error::Unsupported("a transfer into staged bytes")),
        }
    }
    /// The range of the driver's table; none for staged bytes, which no command writes.
    pub(super) fn buffer_range(&self) -> Option<&DriverRange> {
        match self {
            Self::Buffer(range) => Some(range),
            Self::Staged(_) => None,
        }
    }
}
impl From<DriverRange> for TransferBytes {
    fn from(range: DriverRange) -> Self {
        Self::Buffer(range)
    }
}
impl From<StagedBytes> for TransferBytes {
    fn from(bytes: StagedBytes) -> Self {
        Self::Staged(bytes)
    }
}

/// The chunks the executor stages into.
pub(super) fn transfer_staging() -> ChunkRing {
    ChunkRing::new(CHUNK_BYTES, RETAINED_CHUNKS)
}

impl DriverRecorder {
    /// The largest single request [`Self::stage_with`] takes.
    pub fn max_staged_bytes(&self) -> u64 {
        CHUNK_BYTES
    }
    /// The largest single request [`Self::stage_texels`] takes for texels of `texel` bytes.
    pub fn max_staged_texel_bytes(&self, texel: u32) -> u64 {
        CHUNK_BYTES - texel_alignment(texel)
    }
    /// `bytes` staged for transfers, at an offset aligned for any buffer binding.
    ///
    /// # Errors
    /// As [`Self::stage_with`].
    pub fn stage(&mut self, bytes: &[u8]) -> Result<StagedBytes> {
        self.stage_with(bytes.len(), |out| {
            out.copy_from_slice(bytes);
            Ok(())
        })
    }
    /// `len` bytes that `fill` writes, staged for transfers at an offset aligned for any buffer
    /// binding.
    ///
    /// # Errors
    /// Returns the error of `fill`, allocation failures, and the first error the recorder or
    /// submit thread met when the staging waits for them.
    pub fn stage_with<E: From<Error>>(
        &mut self,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> std::result::Result<(), E>,
    ) -> std::result::Result<StagedBytes, E> {
        let staged = self.take_staging(len as u64)?;
        fill_staged(&staged, fill)?;
        Ok(staged)
    }
    /// `bytes` staged at an offset where a copy to an image with blocks of `texel` bytes can
    /// start: a multiple of four of them. The alignment of [`Self::stage`] is a power of two,
    /// which 12-byte texels do not divide.
    ///
    /// # Errors
    /// As [`Self::stage_with`].
    pub fn stage_texels(&mut self, bytes: &[u8], texel: u32) -> Result<StagedBytes> {
        let alignment = texel_alignment(texel);
        let size = bytes.len() as u64;
        let reserved = self.take_staging(size + alignment)?;
        let skipped = reserved.offset.next_multiple_of(alignment) - reserved.offset;
        let staged = reserved.slice(skipped..skipped + size);
        fill_staged(&staged, |out| {
            out.copy_from_slice(bytes);
            Ok::<_, Error>(())
        })?;
        Ok(staged)
    }

    /// Waits until requests of `len` bytes in all, sent next, need no wait for the GPU. A caller
    /// that stages under a lock reserves before it takes the lock.
    ///
    /// # Errors
    /// Returns the first error the recorder or submit thread met.
    pub fn reserve_staging(&mut self, len: u64) -> Result<()> {
        if self.transfer_staging.fits(len, self.upload_alignment()) {
            return Ok(());
        }
        // Requests that do not fit a chunk's end leave it unused: at most half a chunk, as those
        // that share a chunk are at most half as large.
        self.free_staging_chunks((len / (CHUNK_BYTES / 2) + 1) as usize)
    }
    fn take_staging(&mut self, size: u64) -> Result<StagedBytes> {
        if size > CHUNK_BYTES {
            return Err(Error::Unsupported("staged bytes larger than a chunk"));
        }
        let alignment = self.upload_alignment();
        if !self.transfer_staging.fits(size, alignment) {
            self.next_staging_chunk()?;
        }
        let (chunk, offset) = self.transfer_staging.take(size, alignment);
        Ok(StagedBytes {
            chunk: chunk.clone(),
            offset,
            size,
        })
    }
    #[cold]
    fn next_staging_chunk(&mut self) -> Result<()> {
        self.free_staging_chunks(1)?;
        let domain = self.renderer.buffer_domain();
        self.transfer_staging
            .advance(|| domain.allocate_gal_buffer(CHUNK_BYTES, BufferAccess::HOST_MEMORY))
    }
    /// Waits for parts that read staged bytes until `chunks` more stay within `MAX_CHUNKS`. The
    /// caller goes past the limit when no part it can wait for reads any: the executor holds the
    /// bytes itself, or the open part is its epoch's last.
    #[cold]
    fn free_staging_chunks(&mut self, chunks: usize) -> Result<()> {
        while self.transfer_staging.leased() + chunks > MAX_CHUNKS
            && self.complete_staging_part()?
        {}
        Ok(())
    }
    /// Has the recorder thread complete the oldest part that reads staged bytes, and waits for it.
    /// Returns whether there was one.
    fn complete_staging_part(&mut self) -> Result<bool> {
        let (answer, completed) = mpsc::sync_channel(1);
        self.queue.send(move |recorder| {
            let result = recorder.complete_staging_part();
            // After a failure the executor asks once more, which returns the thread's error.
            let found = *result.as_ref().unwrap_or(&true);
            answer
                .send(found)
                .map_err(|_| Error::Unsupported("staging without an executor"))?;
            result.map(drop)
        });
        self.queue.publish();
        loop {
            match completed.recv_timeout(ANSWER_CHECK) {
                Ok(found) => return Ok(found),
                Err(mpsc::RecvTimeoutError::Timeout) if !self.queue.ended() => {}
                // A failed thread drops the call unrun, and one that ended never reads it.
                Err(_) => {
                    self.queue.failure()?;
                    return Err(Error::Unsupported("staging without a recorder thread"));
                }
            }
        }
    }
}
fn texel_alignment(texel: u32) -> u64 {
    4 * u64::from(texel)
}
/// Writes the bytes of `staged`, which `DriverRecorder::take_staging` just returned.
fn fill_staged<E: From<Error>>(
    staged: &StagedBytes,
    fill: impl FnOnce(&mut [u8]) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    // SAFETY: Only the executor writes staging, and each range once: a chunk hands out rising
    // offsets while it is current, and returns to the pool only after the last `StagedBytes` of it
    // was dropped and every part that reads it completed.
    unsafe {
        (staged.chunk.buffer.inner).with_owned_mapped_range_mut(staged.offset, staged.size, fill)?
    }
}

impl Recorder {
    /// The renderer's range of `source`. The caller calls [`Self::keep_source`] once it recorded
    /// the commands that read it.
    pub(super) fn source_range(&mut self, source: &TransferBytes) -> BufferRange {
        match source {
            TransferBytes::Buffer(range) => self.native_range(range),
            TransferBytes::Staged(bytes) => BufferRange {
                buffer: bytes.chunk.buffer.clone(),
                offset: bytes.offset,
                size: bytes.size,
            },
        }
    }
    /// Keeps the chunk of staged bytes with the open part, whose commands read them. The table keeps
    /// the buffer of a range.
    pub(super) fn keep_source(&mut self, source: TransferBytes) {
        let TransferBytes::Staged(StagedBytes { chunk, .. }) = source else {
            return;
        };
        let kept = &mut self.kept().transfer_staging;
        if !kept.last().is_some_and(|last| Arc::ptr_eq(last, &chunk)) {
            kept.push(chunk);
        }
    }
    /// Whether the GPU ran the oldest part in flight that reads staged bytes.
    pub(super) fn staging_part_ran(&self) -> bool {
        (self.in_flight.iter())
            .find(|(_, part)| !part.resources.transfer_staging.is_empty())
            .is_some_and(|&(value, _)| self.submitter.parts.ran(value))
    }
    /// Whether the open part reads as many staged chunks as one part should.
    pub(super) fn part_read_its_staging(&self) -> bool {
        (self.open.as_ref())
            .is_some_and(|part| part.resources.transfer_staging.len() >= CHUNKS_PER_PART)
    }
    /// Waits for the oldest part that reads staged bytes and drops what it kept, after ending the
    /// open part when no earlier one does. Returns whether there was one.
    fn complete_staging_part(&mut self) -> Result<bool> {
        let reads = |part: &Kept| !part.resources.transfer_staging.is_empty();
        if !self.in_flight.iter().any(|(_, part)| reads(part))
            && self.open.as_ref().is_some_and(reads)
            && !self.cuts.at_last_place()
        {
            self.cut()?;
        }
        let oldest = self.in_flight.iter().find(|(_, part)| reads(part));
        let Some(&(value, _)) = oldest else {
            return Ok(false);
        };
        self.submitter.parts.wait_through(value)?;
        self.free_parts_through(value);
        Ok(true)
    }
}
